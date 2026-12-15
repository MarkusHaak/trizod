#!/usr/bin/env python3
"""TriZOD scoring run: the chain table, the filter tiers and the run itself.

* ``filter_defaults`` -- the per-tier filter settings (``unfiltered``,
  ``tolerant``, ``moderate``, ``strict``) that ``--filter-defaults`` selects;
  ``docs/filtering.md`` documents every one.
* ``create_peptide_dataframe`` / ``fill_row_data`` -- one row per chain
  (shift table, entity assembly, entity) with its conditions, shift counts and
  the keyword, cosolvent and sample-state flags the filters read, matched by
  the token rules defined here (``COSOLVENT_TOKENS``, ``KEYWORD_NEGATIONS``, ...).
* ``compute_scores_row`` -- scores one row through ``pipeline.compute_scores``.
* ``output_dataset`` -- writes the rows that passed as CSV or JSON Lines.
* ``run_scoring_pipeline`` -- the whole run behind the ``trizod`` command
  (``docs/pipeline.md``).

Also re-exports the ``trizod.pipeline`` and ``trizod.cache`` names that
scripts import from here. ``python -m trizod.trizod`` runs the CLI.
"""

import logging
import re
import time

import numpy as np
import pandas as pd
from pandarallel import pandarallel
from tqdm import tqdm

from trizod.bmrb import bmrb, membrane
from trizod.bmrb.sample_state import (
    COSOLVENT_PATTERNS,
    COSOLVENT_SPELLINGS,
    ORGANIC_SOLVENT_TOKENS,
    ORGANIC_SOLVENT_WORD_TOKENS,
    PHYSICAL_STATE_MODERATE_DENY,
    PHYSICAL_STATE_STRICT_DENY,
    PHYSICAL_STATE_TOLERANT_DENY,
    entry_sample_state,
    has_cosolvent_evidence,
    resolve_physical_state,
)
from trizod.cache import (
    _potenci_cache_key,  # noqa: F401  (re-exported for backward compatibility)
    load_potenci_cache,  # noqa: F401
    save_potenci_cache,  # noqa: F401
)
from trizod.constants import BACKBONE_ATOMS
from trizod.offsets import (
    OFFSET_COLUMNS,
    lacs_off_ppm_col,
    off_sigma_col,
    offset_value,
    total_off_ppm_col,
    total_offset_ppm,
)
from trizod.pipeline import (
    ZscoreComputationError,
    compute_scores,
    failure_report,
    find_bmrb_files,
    flag_column,
    load_bmrb_entries,
    postfilter_dataframe,
    prefilter_dataframe,
    print_filter_losses,
)
from trizod.provenance import pipeline_version

_LOG = logging.getLogger("trizod")

#: Keywords that must match as whole words rather than as substrings.
#: ``bound`` is the only one: 22 moderate rows match it exclusively through
#: ``unbound`` / ``boundaries`` ("Unbound Med25ACID", "Human Pdx1 Homeodomain in
#: the Unbound State"), i.e. exactly the free-state depositions the strict tier
#: wants to KEEP. Prefix keywords such as ``denatur`` and ``unfold`` deliberately
#: stay substring matches -- see ``KEYWORD_NEGATIONS`` for the phrases they
#: must not read.
WORD_BOUNDARY_KEYWORDS = frozenset({"bound"})

#: Phrases removed from the free text before a keyword prefix is matched,
#: because in them the prefix says the opposite of what the keyword tests.
#: "intrinsically/natively unfolded" is IDP vocabulary -- the signal the dataset
#: exists to capture (bmr6436 Xc4149, the synucleins 15298/16300/16301) -- and
#: "non-denaturing" is a negation (bmr27021 medin, "in non-denaturing
#: conditions"). Only these phrases go: "pressure unfolded" or "cold-denatured"
#: still match. The keywords are deliberately NOT gated on cosolvent evidence:
#: in free text "unfolded" usually describes a genuinely non-native sample with
#: no cosolvent (pressure-, cold-, acid-unfolded), and gating re-admitted 33
#: such moderate chains in the 2026-10 audit's what-if, against +4 for this rule.
KEYWORD_NEGATIONS = {
    "unfold": re.compile(r"(?:intrinsically|natively)[\s-]+unfold\w*"),
    # ... and a denaturant named as absent: bmr5076 (YB1 cold shock domain,
    # "unfolded states ... No denaturants are added"), bmr17513 ("in the
    # abscence of denaturant", sic). "absence and presence of denaturant" stays.
    "denatur": re.compile(
        r"non[\s-]?denatur\w*"
        r"|(?<![a-z0-9])(?:no|without|absence\s+of|abscence\s+of)\s+denaturants?"
        r"(?![a-z0-9])"
    ),
}

# Membrane mimetics (detergents, lipids, bicelles, nanodiscs) are not perturbing
# cosolvents: they have their own class rule in ``trizod.bmrb.membrane`` and
# their own filter, ``exclude-membrane-mimetic`` (moderate and strict). Until
# 2026-11 they were only annotated, on the argument that removing them would be
# "a one-sided removal of ordered examples". The removal IS one-sided because
# the bias is: micelle- and bilayer-induced order is a mislabelled positive,
# the same failure mode the cosolvent filter removes for TFE -- and sub-CMC SDS
# already induces helix in disordered chains. The usable disorder share barely
# moves (moderate 15.94 -> 15.98 %, strict 12.53 -> 12.58 % at G > 0.40).

#: Cosolvent tokens that must match as whole words rather than as substrings.
#: ``urea`` is the fix: as a substring it fires on ``palmitate, laureate, and
#: stearate`` (la-UREA-te, bmr50434) and on ``bis-pyridylurea inhibitor``
#: (bmr26598), and word-boundary matching readmits exactly those two entries
#: (+2 tolerant rows, +2 moderate, +1 strict). ``hfip`` is insurance rather than
#: a fix -- all 14 corpus components containing it are genuine HFIP, so the
#: boundary costs nothing -- but a four-letter acronym is precisely the token
#: class where a substring match goes wrong. So must every alcohol and organic
#: solvent (``sample_state.ORGANIC_SOLVENT_WORD_TOKENS``): ``acn`` sits inside
#: NaCN, ``isopropanol`` inside hexafluoroisopropanol, ``etoh`` inside
#: 'acetohydroxamic acid'. The bare alcohols, the propanols, acetonitrile, the
#: alkanes and dioxane need more than a word boundary (``ethanol`` would still
#: fire on '2-mercapto ethanol', ``pentane`` on 'sila-pentane' DSS), so they are
#: matched by ``COSOLVENT_PATTERN_RES`` instead, which ``_token_matches`` checks
#: first. The rest stay substring matches: ``guanidin`` must reach
#: ``guanidinium``, ``tfe`` must reach ``TFE-d2``.
WORD_BOUNDARY_COSOLVENTS = frozenset({"urea", "hfip", *ORGANIC_SOLVENT_WORD_TOKENS})

#: Cosolvent tokens matched by a pattern, which takes precedence over the
#: substring / word-boundary rule: the spelling-tolerant ``trifluoroethanol``
#: and ``acetonitrile``, the substituent-guarded alcohols and propanols, the
#: DSS-guarded alkanes and the percentage-gated ``dioxane``. One definition,
#: shared with the ``cosolvent_evidence`` annotation
#: (``sample_state.COSOLVENT_PATTERNS``).
COSOLVENT_PATTERN_RES = {
    token: re.compile(pattern) for token, pattern in COSOLVENT_PATTERNS.items()
}

#: Token prefixes of the denaturant family. A denaturant named in free text that
#: narrates a refolding protocol is not a sample component: bmr19377 (a pinned
#: test chain, IL-10) dissolves inclusion bodies in 6 M GdmCl and refolds them
#: before an NMR sample in phosphate buffer, and bmr50471 describes "a mild
#: unfolding-refolding step using guanidine hydrochloride" for H/D back-exchange.
#: Helix inducers (TFE, HFIP, DMSO, alcohols) play no part in refolding, so the
#: guard is limited to this family, and it never applies to a component name.
DENATURANT_TOKEN_PREFIXES = ("guanid", "gdm", "gdn", "urea")

#: A cosolvent named right after "no" / "without" in free text is absent, not
#: present: bmr15936's 0 % point of a TFE titration has Details "no TFE
#: (2,2,2-trifluoroehtanol)". Only the one negated word is removed, so "no salt
#: added, 30 % TFE" still reads TFE.
_NEGATED_MENTION_RE = re.compile(r"(?<![a-z0-9])(?:no|without)\s+\S+")

_WORD_BOUNDARY_PATTERNS = {}


def _word_boundary_pattern(token):
    """Cached "not flanked by [a-z0-9]" pattern for a lower-cased ``token``.

    Deliberately not ``\\b``: ``_`` is a word character to ``\\b`` but a separator
    in deposited names (``dmso_d6``), while ``-`` must stay a boundary so that
    ``urea-d4`` and ``HFIP-d2`` still match.
    """
    pattern = _WORD_BOUNDARY_PATTERNS.get(token)
    if pattern is None:
        pattern = _WORD_BOUNDARY_PATTERNS[token] = re.compile(
            rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
        )
    return pattern


def _token_matches(token, texts, word_boundary, patterns=None):
    """Does ``token`` occur in any of ``texts`` (all lower-cased already)?

    ``word_boundary`` is the set of tokens that must match as whole words --
    ``WORD_BOUNDARY_KEYWORDS`` for the state keywords scanned over the
    sample-descriptive free text, ``WORD_BOUNDARY_COSOLVENTS`` for the cosolvent
    tokens scanned over the sample's component names, solvent system and
    details. ``patterns`` maps tokens to a compiled regex that replaces both
    rules (``COSOLVENT_PATTERN_RES``). Which fields are searched is the
    caller's business; the matching rule is the same one.
    """
    if patterns and token in patterns:
        return any(patterns[token].search(text) for text in texts)
    if token in word_boundary:
        pattern = _word_boundary_pattern(token)
        return any(pattern.search(text) for text in texts)
    return any(token in text for text in texts)


# WHY `perturbing-cosolvents` AND NOT `chemical-denaturants` (renamed 2026-08;
# the deprecated CLI alias `--chemical-denaturants` was removed in 0.4.3).
#
# 1. The real predicate is not denaturation. What this list tests is "the sample
#    is NOT aqueous buffer, so POTENCI and LACS are both out of domain":
#    POTENCI is parameterised on aqueous random-coil data and the LACS reference
#    tables are Wishart's aqueous random-coil shifts, so neither has anything to
#    say about a peptide in 50 % TFE. Every token below satisfies that; only
#    urea and the guanidinium salts are denaturants.
# 2. The direction of the error is OPPOSITE within this one filter. Urea and
#    GdmCl inflate apparent DISORDER; TFE, HFIP and DMSO drive helix formation
#    and so inflate apparent ORDER -- a mislabelled positive, which is the worse
#    failure for a disorder dataset. Calling the whole family "denaturants"
#    invites the reader to assume every excluded entry would otherwise have
#    scored spuriously disordered, which is wrong for three of the five.
# 3. It removes a live name collision with `cosolvent_evidence` (formerly
#    `denaturant_evidence`), the tier-independent column from
#    `sample_state.has_cosolvent_evidence`, which corroborates an ambiguous
#    deposited `denatured`/`unfolded` physical state. That is a different thing
#    under what used to be a near-identical name.
#
# "Cosolvent" is the umbrella term the protein-folding literature already uses
# for all five; "perturbing" is what separates them from the stabilising
# osmolytes (TMAO, glycerol) this filter deliberately does NOT exclude. The
# argument is emphatically NOT "TFE is not a denaturant" -- Buck 1998 (Q Rev
# Biophys 31:297) opens by noting that alcohol cosolvents "have been used for
# many decades to denature proteins".
#
#: Tokens searched in the samples the scored shift table references:
#: ``_Sample_component.Mol_common_name`` of non-polymer components,
#: ``_Sample.Solvent_system`` and ``_Sample.Details`` (the last two with the
#: refolding-protocol and negation guards above). Identical at tolerant,
#: moderate and strict (``unfiltered`` filters nothing). Matched as substrings
#: except for those in ``WORD_BOUNDARY_COSOLVENTS`` and ``COSOLVENT_PATTERN_RES``.
COSOLVENT_TOKENS = (
    # Denaturants and helix inducers: sample_state.COSOLVENT_SPELLINGS, shared
    # with the cosolvent_evidence annotation. By family:
    #
    # Guanidinium (`guanidin`, `GdmCl`, `Gdn-Hcl`). `guanidin` carries the
    # filter: it uniquely removes 2 rows, bmr11329 ('Guanidine oxalate', 75 mM)
    # and bmr6236 ('Guanidinium Chloride', 300 mM) -- both an order of magnitude
    # below any denaturing concentration, i.e. both false positives. The two
    # acronyms remove ZERO rows that another filter does not already remove, at
    # every tier (the entries that deposit them -- 15918/15934 at 4-6 M Gdn-Hcl,
    # 27701-3 at 1.6-3.2 M GdmCl -- fail other criteria anyway). They are kept
    # as insurance against a future deposition spelled without the word
    # 'guanidine'; do not claim in print that this family removes denatured
    # chains from the release, because at row level it currently removes nothing
    # but two dilute additives.
    #
    # Urea. Word-boundary matched -- see WORD_BOUNDARY_COSOLVENTS.
    #
    # TFE (`TFE`, `trifluoroethanol`). Ungated by concentration on purpose:
    # Shiraki, Nishikawa & Goto 1995 (JMB 245:180) put the cooperative helix
    # transition at 10-20 % v/v, while Thanabal 1994 (J Biomol NMR 4:47) had to
    # publish separate 13C random-coil tables for 10/20/30 % TFE -- the
    # reference itself moves with [TFE], and dG(helix) is linear in TFE mole
    # fraction, so no threshold is principled. `trifluoroethanol` does not
    # contain `tfe`, so both are needed; the second is the spelling-tolerant
    # sample_state.TRIFLUOROETHANOL_PATTERN (the deposited spellings and their
    # entries are listed there). It also reaches 'Trifluoro Ethanol D2OH', so
    # the former literal `trifluoro ethanol` token is gone.
    #
    # HFIP (`hexafluoroisopropanol`, `hexafluoro-2-propanol`, `HFIP`) -- a
    # STRONGER helix inducer than TFE (Hirota, Mizuno & Goto 1998, JMB 275:365).
    # 22 entries deposit it and not one is below 25 % v/v, so six strict rows
    # were being admitted at 25-40 % HFIP while 5 % TFE was excluded. Three
    # tokens rather than a bare `hexafluoro`, which also matches bmr7375's
    # 'tetrakis(acetonitrile)copper(I) hexafluorophosphate' (1.8 mM, a Cu(I)
    # source): -24 tolerant / -18 moderate / -7 strict rows, vs one more row
    # each at tolerant and moderate for the false positive.
    #
    # DMSO (`DMSO`, `dimethyl sulfoxide`, `dimethylsulfoxide`), at tolerant and
    # above rather than moderate and above. Not because of the ~10 % v/v
    # threshold of Bhattacharjya & Balaram 1997 (Proteins 29:492) but because
    # 46 % of the percent-unit DMSO components deposited corpus-wide (66/143)
    # are >= 95 % v/v: neat DMSO, referenced against DMSO-d6 rather than DSS, of
    # which 23 rows were shipping in the tolerant tier. Ungated by concentration
    # all the same: only 16 tolerant rows sit below 5 % v/v, 11 of them already
    # dropped as bound complexes at dataset-build time, so a 5 % gate would buy
    # back 4/2/1 rows for a much more fragile rule. Never add a bare `dimethyl`:
    # it matches DSS, the shift reference standard.
    *COSOLVENT_SPELLINGS,
    # Alcohols and organic solvents (sample_state.ORGANIC_SOLVENT_TOKENS, where
    # the deposits behind each spelling are listed). Methanol and ethanol are
    # the classic alcohol cosolvents of Buck 1998 (above) and were in no list;
    # acetonitrile, chloroform, the propanols, the alkanes and dioxane (NMR-STAR
    # audit I-07) still passed every tier after the alcohols went in, among them
    # the pinned test chains 50871, 50900 and 36521 and the CheZOD117 chain
    # 18578. Neither POTENCI nor the LACS tables say anything about them. Each
    # is a whole word or a guarded pattern (WORD_BOUNDARY_COSOLVENTS,
    # COSOLVENT_PATTERN_RES). Ungated by concentration like the rest, so the few
    # dilute deposits (bmr19921, 0.5 % methanol from an oleate stock) go too --
    # except dioxane: at 1-13 mM it is the 1H/13C shift reference (bmr4831,
    # 15447, 15565, 15973), so it counts only written as >= 1 % of the solvent.
    *ORGANIC_SOLVENT_TOKENS,
)


#: The filter settings of each tier: one row per tier, one column per option
#: (its CLI flag without the leading ``--``). ``--filter-defaults`` picks the
#: row, and each flag given on the command line overrides its cell
#: (``trizod.cli.main.score``). ``docs/filtering.md`` gives the reasons.
filter_defaults = pd.DataFrame(
    {
        "temperature-range": [
            [-np.inf, +np.inf],
            [263.0, 333.0],
            [273.0, 323.0],
            [273.0, 313.0],
        ],
        # Strict: 0.5 M since 2026-11 (was 3 M). A convention, not a correction:
        # POTENCI's only ionic-strength term is a Debye-Hueckel screening of the
        # side-chain charges, and same-sequence replicates at 0.5-5 M show no
        # G-score difference from low-salt ones (median dG 0.000, n = 43). The
        # cap keeps the highest-confidence tier in the dilute-buffer regime
        # where that treatment is physically reasonable. Deposited values are
        # used as they are. The tolerant 7 M cap is inert (no chain exceeds 5 M).
        "ionic-strength-range": [[0.0, np.inf], [0.0, 7.0], [0.0, 5.0], [0.0, 0.5]],
        "pH-range": [[-np.inf, np.inf], [2.0, 12.0], [4.0, 10.0], [6.0, 8.0]],
        "unit-assumptions": [True, True, True, False],
        "unit-corrections": [True, True, False, False],
        "default-conditions": [True, True, True, False],
        "peptide-length-range": [[5], [5], [10], [15]],
        "min-backbone-shift-types": [1, 2, 3, 4],
        "min-backbone-shift-positions": [3, 3, 8, 12],
        "min-backbone-shift-fraction": [0.0, 0.0, 0.6, 0.8],
        "max-noncanonical-fraction": [1.0, 0.1, 0.025, 0.0],
        "max-x-fraction": [1.0, 0.2, 0.05, 0.0],
        "keywords-blacklist": [
            [],
            ["denatur"],
            ["denatur", "unfold", "misfold"],
            [
                "denatur",
                "unfold",
                "misfold",
                "bound",
                "in complex with",
                "complexed with",
            ],
        ],
        # 'interacti[on/ng]' removed: all 46 of its strict hits came from
        # _Citation_keyword/_Struct_keywords -- paper-topic labels such as
        # "protein-protein interaction" on free monomers -- and only 41 % had an
        # independent detect_bound() signal. The two complex phrases replace it
        # on sample-descriptive fields only (261 strict rows, 94 % corroborated).
        "keyword-search-scope": ["sample", "sample", "sample", "sample"],
        "physical-state-blacklist": [
            [],
            list(PHYSICAL_STATE_TOLERANT_DENY),
            list(PHYSICAL_STATE_MODERATE_DENY),
            list(PHYSICAL_STATE_STRICT_DENY),
        ],
        "perturbing-cosolvents": [
            [],
            list(COSOLVENT_TOKENS),
            list(COSOLVENT_TOKENS),
            list(COSOLVENT_TOKENS),
        ],
        # 'TFA' removed (57 percent-unit components, median 0.1 %, 56/57 <= 0.2 %:
        # an HPLC counterion, and its acidification pathway is already covered by
        # the pH filter) and 'Potassium Pyrophosphate' removed (a buffer, added in
        # an unreviewed grab-bag commit). Net data impact of both: +1 strict row.
        # 'TFE' is genuinely new -- 'trifluoroethanol' does not contain 'tfe'.
        # 'structure', not 'structures': the PDB-style subtype is also written
        # in the singular ('NMR, 1 STRUCTURE'). Neither 'X-RAY DIFFRACTION' nor
        # 'THEORETICAL' contains it.
        "exp-method-whitelist": [
            ["", "."],
            ["", "solution", "structure"],
            ["", "solution", "structure"],
            ["solution", "structure"],
        ],
        "exp-method-blacklist": [
            [],
            ["solid"],
            ["solid"],
            ["solid"],
        ],
        # What to do about the 4,103 entries whose _Entry.Experimental_method_subtype
        # tag is simply ABSENT -- 90.8 % of everything the strict method filter
        # rejects, 90.7 % of them deposited before 2006 when the tag was not
        # routinely filled in. 'off' keeps unfiltered = the raw corpus.
        "method-fallback": ["off", "reject-solid", "reject-solid", "require-solution"],
        "exclude-paramagnetic": [False, True, True, True],
        # Sample pressure ceiling in bar (2026-11): a chain whose condition list
        # records >= 400 bar is excluded; an unrecorded pressure passes as
        # ambient. Kilobar pressure populates lower-volume, less ordered states
        # (ubiquitin at 2,500 bar, bmr52344: G 0.68 vs 0.12 at ambient), so the
        # labels describe a perturbed ensemble. Applied from tolerant up, like
        # the perturbing cosolvents and on the same "non-ambient ensemble"
        # logic. See bmrb.HIGH_PRESSURE_BAR.
        "max-pressure-bar": [
            np.inf,
            bmrb.HIGH_PRESSURE_BAR,
            bmrb.HIGH_PRESSURE_BAR,
            bmrb.HIGH_PRESSURE_BAR,
        ],
        # Membrane-mimetic samples (2026-11), by the class rule of
        # trizod.bmrb.membrane: bilayer lipids/assemblies and dedicated micelle
        # formers at any concentration, additive-class detergents only at or
        # above their CMC (or with no concentration), CnEm alignment media
        # exempt. Read from the `membrane_mimetic_sample` column; the chains
        # stay in tolerant and remain identifiable by `membrane_mimetic`.
        "exclude-membrane-mimetic": [False, False, True, True],
        "max-offset": [np.inf, 3.0, 3.0, 2.0],
        "reject-shift-type-only": [True, True, False, False],
    },
    index=["unfiltered", "tolerant", "moderate", "strict"],
)


def fill_row_data(
    row,
    perturbing_cosolvents,
    keywords,
    return_default=True,
    assume_si=True,
    fix_outliers=True,
    include_shifts=False,
    no_shift_averaging=False,
    keyword_search_scope="all",
    bmrb_entries=None,
):
    """Fill in one peptide row's metadata, keyword flags and state columns.

    The entry is the row's ``entry`` (left out of the returned row), else
    looked up in ``bmrb_entries``. ``keyword_search_scope`` defaults to
    ``"all"`` -- the historical behaviour of this function -- while the shipped
    tier defaults resolve it to ``"sample"`` through ``filter_defaults``, like
    every other filter policy.
    """
    entry = _row_entry(row, bmrb_entries)
    peptide_shifts = entry.get_peptide_shifts()
    shifts, condID, assemID, sampleIDs = peptide_shifts[
        (row["stID"], row["entity_assemID"], row["entityID"])
    ]
    row["citation_title"] = entry.citation_title
    row["citation_DOI"] = entry.citation_DOI
    row["exp_method"] = entry.exp_method or pd.NA
    row["exp_method_subtype"] = entry.exp_method_subtype or pd.NA
    row["entity_name"] = entry.entities[row["entityID"]].name
    conditions = entry.conditions[condID]
    units = {"assume_si": assume_si, "fix_outliers": fix_outliers}
    # Each with a `<name>_imputed` flag: the value is the default imputed for
    # one not deposited (see _condition_with_flag).
    row["ionic_strength"], row["ionic_strength_imputed"] = _condition_with_flag(
        conditions.get_ionic_strength, return_default, **units
    )
    row["pH"], row["pH_imputed"] = _condition_with_flag(
        conditions.get_pH, return_default
    )
    row["temperature"], row["temperature_imputed"] = _condition_with_flag(
        conditions.get_temperature, return_default, **units
    )
    # The deposited temperature was the 273 K placeholder and was read as not
    # deposited: `temperature` is then the 298 K default (temperature_imputed),
    # or NaN where the tier imputes nothing (strict). The flag says why.
    row["temperature_placeholder"] = bool(conditions.is_temperature_placeholder())
    # From the same condition list as pH/temperature: bar, NaN when not
    # recorded and never a default. The max-pressure-bar filter reads it.
    row["pressure_bar"] = conditions.get_pressure_bar()
    seq = entry.entities[row["entityID"]].seq
    row["seq"] = seq
    total_bbshifts, bbshift_types, bbshift_positions, bbshifts_arr = (
        _backbone_shift_counts(shifts, seq, include_shifts, no_shift_averaging)
    )
    row["total_bbshifts"] = total_bbshifts
    row["bbshift_types"] = bbshift_types
    row["bbshift_positions"] = bbshift_positions
    if include_shifts:
        row["bbshifts"] = bbshifts_arr
    # check if entry is paramagnetic (assembly or entity level)
    assembly = entry.assemblies[assemID]
    entity = entry.entities[row["entityID"]]
    row["paramagnetic"] = (
        assembly.paramagnetic and assembly.paramagnetic.lower() == "yes"
    ) or (entity.paramagnetic and entity.paramagnetic.lower() == "yes")
    # _Entity_assembly.Physical_state, resolved to THIS row's entity assembly.
    # An entry-wide OR over-filters by 10-28 rows per tier. Emitted at every
    # tier; the per-tier exact-match deny list is applied in prefilter_dataframe.
    physical_state = resolve_physical_state(
        assembly, row["entity_assemID"], row["entityID"]
    )
    row["physical_state"] = physical_state or pd.NA
    # Multi-sample entries: the samples searched are the ones THIS row's shift
    # table references (_Chem_shift_experiment.Sample_ID, else the Sample_ID of
    # the experiments it lists -- see BmrbEntry.get_peptide_shifts), so a TFE
    # titration's 0 % shift table is judged on its own aqueous sample. A shift
    # table that references no sample is searched against every sample of the
    # entry -- the entry-level fallback, since nothing says which one was used.
    # Resolved once, here, so the cosolvent evidence below and the cosolvent
    # scan further down see the same sample set.
    if len(sampleIDs) == 0 and entry.samples:
        sampleIDs = list(entry.samples.keys())
    # `denatured`/`unfolded` are ambiguous depositor vocabulary -- alpha-synuclein
    # (bmr6968) is deposited as `denatured`. Those states are only denied when the
    # entry independently names a perturbing cosolvent, so record that evidence
    # here, where the sample components are in reach. Tier-independent by design.
    #
    # One walk over the samples for all three consumers below. `.get()`: bmrb.py
    # strips sample IDs only AFTER the membership test, so a whitespace-padded ID
    # yields a key that is no longer in entry.samples.
    base_fields = [
        entry.title,
        entry.details,
        assembly.name,
        assembly.details,
        entity.name,
        entity.details,
    ]
    sample_texts, framecodes = [], []
    all_component_names, component_names = [], []
    # _Sample.Solvent_system, and with _Sample.Details the free text searched for
    # perturbing cosolvents beside the component names
    solvent_systems, solvent_texts = [], []
    samples = []
    for sID in sampleIDs:
        sample = entry.samples.get(sID)
        if sample is None:
            continue
        samples.append(sample)
        sample_texts.extend([sample.name, sample.details])
        solvent_systems.append(sample.solvent_system)
        solvent_texts.extend([sample.solvent_system, sample.details])
        framecodes.append(sample.framecode)
        for comp in sample.components:
            all_component_names.append(comp[3])
            # _Sample_component.Mol_common_name (comp[3]) is only meaningful for
            # components that are not the studied polymer itself
            # (_Sample_component.Entity_ID, comp[2], unset).
            if comp[3] and not comp[2]:
                component_names.append(comp[3].lower())
    row["cosolvent_evidence"] = has_cosolvent_evidence(
        base_fields + sample_texts + solvent_systems + all_component_names
    )
    # Is this solution NMR or solid-state NMR, judging by _Sample.Type,
    # _Experiment.Sample_state and the experiment names?
    row["sample_state_evidence"] = entry_sample_state(entry, sampleIDs)
    # check if keywords are present.
    # Sample-descriptive fields describe what is in the NMR tube; the paper-topic
    # fields (citation title/keywords, struct keywords) describe what the
    # *publication* is about. Matching a state keyword on the latter drops good
    # data -- e.g. bmr51322, an Abeta(1-42) deposition whose own Physical_state
    # is 'intrinsically disordered', on a citation title about amyloid fibrils.
    sample_fields = base_fields + sample_texts + framecodes
    fields = _keyword_search_fields(entry, sample_fields, keyword_search_scope)
    for keyword in keywords:
        keyword_lower = keyword.lower()
        negation = KEYWORD_NEGATIONS.get(keyword_lower)
        texts = fields if negation is None else [negation.sub(" ", f) for f in fields]
        row[flag_column("keyword", keyword)] = _token_matches(
            keyword_lower, texts, WORD_BOUNDARY_KEYWORDS
        )
    # check if perturbing cosolvents are present (`cosolvent:urea`, ...)
    free_texts = [
        _NEGATED_MENTION_RE.sub(" ", text.lower()) for text in solvent_texts if text
    ]
    # a refolding protocol names its denaturant without it being in the tube
    protocol_free_texts = [text for text in free_texts if "refold" not in text]
    for token in perturbing_cosolvents:
        token_lower = token.lower()
        texts = component_names + (
            protocol_free_texts
            if token_lower.startswith(DENATURANT_TOKEN_PREFIXES)
            else free_texts
        )
        row[flag_column("cosolvent", token)] = _token_matches(
            token_lower, texts, WORD_BOUNDARY_COSOLVENTS, COSOLVENT_PATTERN_RES
        )
    # Membrane mimetics, judged on the same samples: the bool is the class rule
    # the exclude-membrane-mimetic filter reads; the string names every class
    # recognised (counted or not, e.g. a sub-CMC CHAPS), so an SDS micelle stays
    # distinguishable from DDM solubilisation.
    # Reviewed title-only entries come from trizod/dataset/data/
    # membrane_overrides.tsv, keyed by entry or by this chain's ID.
    chain_id = "_".join(
        str(row[k]) for k in ("entryID", "stID", "entity_assemID", "entityID")
    )
    mimetic_labels, is_mimetic = membrane.classify_chain(entry, samples, chain_id)
    row["membrane_mimetic"] = ";".join(mimetic_labels) if mimetic_labels else pd.NA
    row["membrane_mimetic_sample"] = bool(is_mimetic)
    _add_score_placeholders(row)
    return _without_entry(row)


def _condition_with_flag(getter, return_default, **kwargs):
    """``(value, imputed)`` of one sample condition.

    ``value`` is ``getter(return_default=return_default, **kwargs)``;
    ``imputed`` is whether it is the default imputed for a value not
    deposited (absent, or a placeholder read as absent): read without the
    default, the condition is missing, but the value is not. An invalid
    deposited value is missing either way, so it is not imputed, and nothing
    is without ``return_default``.
    """
    value = getter(return_default=return_default, **kwargs)
    if not return_default:
        return value, False
    deposited = getter(return_default=False, **kwargs)
    return value, bool(pd.isna(deposited) and not pd.isna(value))


def _backbone_shift_counts(shifts, seq, include_shifts, no_shift_averaging):
    """The backbone shifts of one chain: ``(total_bbshifts, bbshift_types,
    bbshift_positions, bbshifts_arr)``.

    ``bmrb.get_valid_bbshifts`` gives a residue x atom-type mask of the
    ``BACKBONE_ATOMS`` shifts. ``total_bbshifts`` counts the shifts of every
    residue but the two terminal ones, ``bbshift_types`` the atom types and
    ``bbshift_positions`` the residues with at least one shift. With
    ``include_shifts``, ``bbshifts_arr`` holds the shifts (ppm, NaN where none;
    with ``no_shift_averaging`` the degenerate protons in extra columns).
    All four are None when there is no sequence or no valid shift table, and
    the counts 0 (``bbshifts_arr`` None) for a chain of fewer than 2 residues.
    """
    total_bbshifts, bbshift_types, bbshift_positions, bbshifts_arr = (
        None,
        None,
        None,
        None,
    )
    if seq:
        ret = bmrb.get_valid_bbshifts(shifts, seq)
        if ret:
            bbshifts_arr, bbshifts_mask = ret
            if len(bbshifts_mask) >= 2:
                # backbone shift of terminal amino acids are not counted
                total_bbshifts = np.sum(bbshifts_mask[1:-1])  # total backbone shifts
                bbshift_types = np.any(
                    bbshifts_mask, axis=0
                ).sum()  # different backbone shifts
                bbshift_positions = np.any(
                    bbshifts_mask, axis=1
                ).sum()  # positions with backbone shifts
                if include_shifts:
                    if no_shift_averaging:
                        bbshifts_arr, bbshifts_mask = bmrb.get_valid_bbshifts(
                            shifts, seq, averaging=False
                        )
                    bbshifts_arr[~bbshifts_mask] = np.nan
            else:
                total_bbshifts = 0
                bbshifts_arr = None
                bbshift_types = 0
                bbshift_positions = 0
    return total_bbshifts, bbshift_types, bbshift_positions, bbshifts_arr


def _keyword_search_fields(entry, sample_fields, keyword_search_scope):
    """The lower-cased texts ``--keywords-blacklist`` searches: the
    sample-descriptive ``sample_fields``, and unless ``keyword_search_scope``
    is ``"sample"`` also the paper-topic fields (citation title, citation and
    struct keywords). Empty and None fields are dropped."""
    topic_fields = [entry.citation_title]
    # issue #23: these are lists of STRINGS. The former `fields.extend(el)` on a
    # str exploded it into single characters, so no multi-character keyword could
    # ever match _Citation_keyword.Keyword or _Struct_keywords.
    for kw_field in (entry.citation_keywords, entry.struct_keywords):
        if kw_field is None:
            continue
        if isinstance(kw_field, list):
            topic_fields.extend(kw_field)
        else:
            topic_fields.append(kw_field)
    fields = (
        sample_fields
        if keyword_search_scope == "sample"
        else sample_fields + topic_fields
    )
    return [field.lower() for field in fields if field]  # field can be None


def _add_score_placeholders(row):
    """Add the columns ``compute_scores_row`` fills, empty, so that a row that
    is never scored carries them too (``output_dataset`` selects them)."""
    row["scores"] = None
    row["k"] = None
    row["total_bbshifts_post"] = np.nan
    row["bbshift_types_post"] = np.nan
    row["bbshift_positions_post"] = np.nan
    for column in OFFSET_COLUMNS:
        row[column] = pd.NA
    row["bbshift_atoms"] = None
    row["lacs_fitted_atoms"] = None


def _row_entry(row, bmrb_entries):
    """The ``BmrbEntry`` of ``row``: its ``entry`` field, else the one in
    ``bmrb_entries``."""
    if "entry" in row.index:
        return row["entry"]
    return bmrb_entries.loc[row["entryID"], "entry"]


def _without_entry(row):
    """``row`` without its ``entry``, which must not travel back from a worker.

    A new Series: ``row.pop`` would change the row object that ``apply``
    reuses for the next row."""
    return row.drop("entry") if "entry" in row.index else row


def _with_entries(df, bmrb_entries, rows=None):
    """``df`` with each row's ``BmrbEntry`` in column ``entry`` (``None`` outside
    ``rows``). A ``parallel_apply`` then sends every worker the entries of its
    own rows only; as a keyword argument the whole table is pickled once per
    worker."""
    entries = df["entryID"].map(bmrb_entries["entry"])
    if rows is not None:
        entries = [entry if keep else None for entry, keep in zip(entries, rows)]
    return df.assign(entry=entries)


def create_peptide_dataframe(
    bmrb_entries,
    perturbing_cosolvents,
    keywords,
    return_default=True,
    assume_si=True,
    fix_outliers=True,
    include_shifts=False,
    no_shift_averaging=False,
    keyword_search_scope="all",
    progress=False,
):
    """The chain table: one row per chain of ``bmrb_entries``, filled by
    :func:`fill_row_data` in pandarallel workers.

    A chain is a shift table, entity assembly and entity of an entry
    (``entryID``, ``stID``, ``entity_assemID``, ``entityID``), in the order of
    ``bmrb_entries`` and of each entry's ``get_peptide_shifts()``. The keyword
    arguments are passed on to :func:`fill_row_data`; ``progress`` shows a
    progress bar over the entries. Raises ``ValueError`` for an empty keyword
    or cosolvent name, which would match every text.
    """
    for kind, names in (("keyword", keywords), ("cosolvent", perturbing_cosolvents)):
        if any(not name for name in names):
            raise ValueError(f"empty {kind}: it would match every text")
    data = []
    columns = [
        "entryID",
        "stID",
        "entity_assemID",
        "entityID",
    ]
    row_iter = tqdm(bmrb_entries.iterrows()) if progress else bmrb_entries.iterrows()
    for id_, row in row_iter:
        peptide_shifts = row.entry.get_peptide_shifts()
        for stID, entity_assemID, entityID in peptide_shifts:
            data.append([id_, stID, entity_assemID, entityID])
    df = _with_entries(pd.DataFrame(data, columns=columns), bmrb_entries)
    df = df.parallel_apply(
        fill_row_data,
        axis=1,
        args=(perturbing_cosolvents, keywords),
        return_default=return_default,
        assume_si=assume_si,
        fix_outliers=fix_outliers,
        include_shifts=include_shifts,
        no_shift_averaging=no_shift_averaging,
        keyword_search_scope=keyword_search_scope,
    )
    return df.astype(
        dict.fromkeys(
            [
                "entryID",
                "citation_title",
                "citation_DOI",
                "exp_method",
                "exp_method_subtype",
                "entity_name",
                "seq",
                "physical_state",
                "membrane_mimetic",
                "sample_state_evidence",
            ],
            "string",
        )
    )


def compute_scores_row(
    row,
    score_types=None,
    offset_correction=True,
    max_offset=np.inf,
    reject_shift_type_only=False,
    cache_dir=None,
    rereference_mode="both",
    bmrb_entries=None,
):
    """Score one row of the chain table, if it passed the pre-filter.

    Fills the ``score_types`` columns (per-residue arrays), ``k``, the offset
    columns of ``trizod.offsets.OFFSET_COLUMNS`` (``off_<atom>_sigma`` as
    scored, NaN where ``max_offset`` rejected it), ``bbshift_atoms``,
    ``lacs_fitted_atoms``, the ``*_post`` shift counts and the timings. The
    keyword arguments are those of :func:`trizod.pipeline.compute_scores`; the
    entry is the row's ``entry``, else looked up in ``bmrb_entries``. A row
    whose scoring fails (``ZscoreComputationError``) is returned unscored.
    Returns the row without its ``entry``.
    """
    if score_types is None:
        score_types = ["zscores"]
    if not row["pass_pre"]:
        return _without_entry(row)
    entry = _row_entry(row, bmrb_entries)
    try:
        start_time = time.time()
        (
            scores,
            k,
            cmp_mask,
            offsets,
            exe_times,
            lacs_offsets,
            kept_atoms,
            lacs_fitted,
        ) = compute_scores(
            entry,
            row["stID"],
            row["entity_assemID"],
            row["entityID"],
            row["seq"],
            row["ionic_strength"],
            row["pH"],
            row["temperature"],
            score_types=score_types,
            offset_correction=offset_correction,
            max_offset=max_offset,
            reject_shift_type_only=reject_shift_type_only,
            cache_dir=cache_dir,
            rereference_mode=rereference_mode,
        )
        for score_type, score_array in zip(score_types, scores):
            row[score_type] = score_array
        row["k"] = k
        for atom_type in BACKBONE_ATOMS:
            # `offsets` is in sigma units, `lacs_offsets` in ppm -- the column
            # names carry the difference, and total_offset_ppm() is the one
            # place that combines them. Store the two raw values unconverted:
            # --max-offset is compared against the sigma one.
            row[off_sigma_col(atom_type)] = offsets[atom_type]
            row[lacs_off_ppm_col(atom_type)] = lacs_offsets[atom_type]
            row[total_off_ppm_col(atom_type)] = total_offset_ppm(
                atom_type, lacs_offsets[atom_type], offsets[atom_type]
            )
        # which of those offsets are estimates: an offset of an atom type the
        # scorer kept no value of, or LACS fitted none for, is 0.0 by default
        row["bbshift_atoms"] = list(kept_atoms)
        row["lacs_fitted_atoms"] = list(lacs_fitted)
        row["total_bbshifts_post"] = np.sum(cmp_mask)
        row["bbshift_types_post"] = np.any(cmp_mask, axis=0).sum()
        row["bbshift_positions_post"] = np.any(cmp_mask, axis=1).sum()
        row["tpotenci"] = exe_times[0]
        row["ttrizod"] = exe_times[1]
        row["tscores"] = exe_times[2]
        row["ttotal"] = time.time() - start_time
    except ZscoreComputationError:
        pass
    return _without_entry(row)


def output_dataset(
    df,
    output_prefix,
    output_format,
    score_types,
    precision,
    include_shifts,
    no_shift_averaging,
):
    """Write the rows of ``df`` that passed every filter (``pass_post``).

    ``output_format`` ``"csv"`` writes ``<output_prefix>.csv``, one line per
    residue; ``"json"`` writes ``<output_prefix>.json``, JSON Lines with one
    record per chain, which the dataset build reads. The ``score_types``
    columns (and with ``include_shifts`` one column per backbone atom, the
    degenerate protons split with ``no_shift_averaging``) are rounded to
    ``precision`` decimals. Raises ``ValueError`` for another format.

    Modifies ``df``: adds ``ID`` (``<entryID>_<stID>_<entity_assemID>_<entityID>``)
    and the shift columns, rounds the passing rows' scores and shifts, and for
    CSV turns their ``seq`` into a list of residues.
    """
    df["ID"] = (
        df["entryID"]
        + "_"
        + df["stID"]
        + "_"
        + df["entity_assemID"]
        + "_"
        + df["entityID"]
    )
    for score_type in score_types:
        df.loc[df.pass_post, score_type] = df.loc[df.pass_post, score_type].apply(
            np.round, args=(precision,)
        )
    shifts = []
    if include_shifts:
        # Column i of bbshifts holds bmrb.get_valid_bbshifts()'s atom i: that is
        # BACKBONE_ATOMS when averaging, plus the split methylene/methyl protons
        # when not. Copy the list -- BACKBONE_ATOMS is a module global.
        shifts = list(BACKBONE_ATOMS)
        if no_shift_averaging:
            shifts += bmrb.BB_EXTRA_ATOM_IDS
        for i, atom_type in enumerate(shifts):
            df.loc[df.pass_post, atom_type] = df.loc[df.pass_post, "bbshifts"].apply(
                lambda x, i=i: x[:, i]
            )
            df.loc[df.pass_post, atom_type] = df.loc[df.pass_post, atom_type].apply(
                np.round, args=(precision,)
            )
    if output_format == "csv":
        df["seq"] = df["seq"].astype(object)
        df.loc[df.pass_post, "seq"] = df[df.pass_post].seq.apply(list)
        dout = df.loc[df.pass_post].reset_index()[
            [
                "ID",
                "entryID",
                "stID",
                "entity_assemID",
                "entityID",
                "entity_name",
                "seq",
                "k",
            ]
            + score_types
            + shifts
        ]
        dout["seq"] = dout.seq.apply(list)
        dout["seq_index"] = dout.seq.apply(lambda x: list(range(1, len(x) + 1)))
        dout = dout.explode(["seq_index", "seq", "k"] + score_types + shifts)
        dout[
            [
                "ID",
                "entryID",
                "stID",
                "entity_assemID",
                "entityID",
                "entity_name",
                "seq_index",
                "seq",
                "k",
            ]
            + score_types
            + shifts
        ].to_csv(
            output_prefix.parent / f"{output_prefix.name}.csv",
            float_format=f"%.{precision}f",
        )
    elif output_format == "json":
        dout = df.loc[df.pass_post].reset_index()[
            [
                "ID",
                "entryID",
                "stID",
                "entity_assemID",
                "entityID",
                "entity_name",
                "exp_method",
                "exp_method_subtype",
                "sample_state_evidence",
                "physical_state",
                "cosolvent_evidence",
                "membrane_mimetic",
                "membrane_mimetic_sample",
                "citation_DOI",
                "citation_title",
                "ionic_strength",
                "ionic_strength_imputed",
                "pH",
                "pH_imputed",
                "temperature",
                "temperature_imputed",
                "temperature_placeholder",
                "pressure_bar",
            ]
            + OFFSET_COLUMNS
            + [
                "bbshift_atoms",
                "lacs_fitted_atoms",
                "bbshift_positions_post",
                "bbshift_types_post",
                "total_bbshifts",
                "seq",
                "k",
            ]
            + score_types
            + shifts
        ]
        dout.to_json(
            output_prefix.parent / f"{output_prefix.name}.json",
            orient="records",
            lines=True,
        )
    else:
        raise ValueError(f"Unknown output format: {output_format}")


def run_scoring_pipeline(args):
    """Run one scoring pass with the resolved CLI options ``args``.

    ``args`` is the namespace ``trizod.cli.main.score`` builds, with the
    attribute names of the former argparse interface. The stages are those of
    ``docs/pipeline.md``: load the BMRB entries, build and pre-filter the chain
    table, score it in pandarallel workers, post-filter, write re-referenced
    NMR-STAR files (``--emit-str``), print the filter-loss report to stdout and
    write the dataset. Raises ``SystemExit`` when no BMRB file is found or none
    can be loaded.
    """
    if args.processes is None:
        pandarallel.initialize(verbose=0, progress_bar=args.progress)
    else:
        pandarallel.initialize(
            verbose=0, nb_workers=args.processes, progress_bar=args.progress
        )
    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s : %(message)s")
    # reject most logging messages for sub-routines like parsing database files:
    logging.getLogger("trizod.bmrb").setLevel(logging.CRITICAL)
    logging.getLogger("trizod.scoring").setLevel(logging.CRITICAL)

    _LOG.info("Loading BMRB files.")
    bmrb_files = find_bmrb_files(args.input_dir, args.BMRB_file_pattern)
    if not bmrb_files:
        raise SystemExit(
            f"No BMRB file matching {args.BMRB_file_pattern} in {args.input_dir} "
            "or its subdirectories."
        )
    bmrb_entries, failed = load_bmrb_entries(bmrb_files, cache_dir=args.cache_dir)
    print()  # noqa: T201  stdout layout of the run, which build logs keep
    if failed:
        # scripts/manuscript/make_numbers.py reads the counts from build logs
        _LOG.warning(
            "Failed loading %d of %d BMRB files:\n  %s",
            len(failed),
            len(bmrb_files),
            "\n  ".join(failure_report(failed)),
        )
    if bmrb_entries.empty:
        raise SystemExit("No BMRB file could be loaded.")
    _LOG.info("Parsing and filtering relevant information.")
    df = create_peptide_dataframe(
        bmrb_entries,
        perturbing_cosolvents=args.perturbing_cosolvents,
        keywords=args.keywords_blacklist,
        return_default=args.default_conditions,
        assume_si=args.unit_assumptions,
        fix_outliers=args.unit_corrections,
        include_shifts=args.include_shifts,
        no_shift_averaging=args.no_shift_averaging,
        keyword_search_scope=args.keyword_search_scope,
        progress=args.progress,
    )
    df, missing_vals, sels_pre, sels_kws, sels_cosolvent, sels_paramag, sels_all_pre = (
        prefilter_dataframe(
            df,
            method_whitelist=args.exp_method_whitelist,
            method_blacklist=args.exp_method_blacklist,
            temperature_range=args.temperature_range,
            ionic_strength_range=args.ionic_strength_range,
            pH_range=args.pH_range,
            peptide_length_range=args.peptide_length_range,
            min_backbone_shift_types=args.min_backbone_shift_types,
            min_backbone_shift_positions=args.min_backbone_shift_positions,
            min_backbone_shift_fraction=args.min_backbone_shift_fraction,
            max_noncanonical_fraction=args.max_noncanonical_fraction,
            max_x_fraction=args.max_x_fraction,
            keywords=args.keywords_blacklist,
            perturbing_cosolvents=args.perturbing_cosolvents,
            exclude_paramagnetic=args.exclude_paramagnetic,
            physical_state_blacklist=args.physical_state_blacklist,
            method_fallback=args.method_fallback,
            max_pressure_bar=args.max_pressure_bar,
            exclude_membrane_mimetic=args.exclude_membrane_mimetic,
        )
    )
    print()  # noqa: T201  stdout layout of the run, which build logs keep
    _LOG.info("Computing scores for each remaining entry.")
    df = _with_entries(df, bmrb_entries, rows=df["pass_pre"]).parallel_apply(
        compute_scores_row,
        axis=1,
        score_types=args.score_types,
        offset_correction=args.offset_correction,
        max_offset=args.max_offset,
        reject_shift_type_only=args.reject_shift_type_only,
        cache_dir=args.cache_dir,
        rereference_mode=args.rereference_mode,
    )
    if args.progress:
        print()  # noqa: T201  keeps the last progress bar from being overwritten
    for score_type in args.score_types:
        if score_type not in df:
            # compute_scores_row only creates the score columns for rows that
            # passed the pre-filter, so a run where nothing passes used to reach
            # postfilter_dataframe with no `zscores` column at all and die on a
            # KeyError instead of writing an empty dataset.
            df[score_type] = None
    _LOG.info("Filtering results.")
    sels_post, sels_off, sels_all_post = postfilter_dataframe(
        df,
        min_backbone_shift_types=args.min_backbone_shift_types,
        min_backbone_shift_positions=args.min_backbone_shift_positions,
        min_backbone_shift_fraction=args.min_backbone_shift_fraction,
        reject_shift_type_only=args.reject_shift_type_only,
        score_types=args.score_types,
    )
    if args.emit_str is not None:
        _emit_rereferenced_str(df, bmrb_entries, args)

    _LOG.info("Output filtering results.")
    print_filter_losses(
        df,
        missing_vals,
        sels_pre,
        sels_kws,
        sels_cosolvent,
        sels_paramag,
        sels_all_pre,
        sels_post,
        sels_off,
        sels_all_post,
    )
    _LOG.info("Writing dataset to file.")
    output_dataset(
        df,
        args.output_prefix,
        args.output_format,
        args.score_types,
        args.precision,
        args.include_shifts,
        args.no_shift_averaging,
    )


def _emit_rereferenced_str(df, bmrb_entries, args):
    """Write one re-referenced NMR-STAR file per chain that passed
    (``pass_post``) into ``args.emit_str``: its backbone shifts with the LACS
    offsets subtracted, and the offsets in a ``trizod_rereferencing``
    saveframe (``trizod.io.str_writer``). A chain without valid backbone
    shifts is skipped."""
    from trizod.io.str_writer import write_rereferenced_str

    _LOG.info("Emitting re-referenced .str files to %s", args.emit_str)
    passed = df[df["pass_post"]]
    for _, row in tqdm(passed.iterrows(), total=len(passed), disable=not args.progress):
        entry = bmrb_entries.loc[row["entryID"], "entry"]
        peptide_shifts = entry.get_peptide_shifts()
        shifts, cond_id, _, _ = peptide_shifts[
            (row["stID"], row["entity_assemID"], row["entityID"])
        ]
        seq = row["seq"]
        # averaged also under --no-shift-averaging: the writer has one column
        # per BACKBONE_ATOMS, and these are the shifts that were scored
        ret = bmrb.get_valid_bbshifts(shifts, seq)
        if ret is None:
            continue
        bbshifts_arr, bbshifts_mask = ret
        # The corrected shifts emitted are post-LACS. Subtract per-atom
        # LACS offsets so the file reflects the re-referenced state. The
        # POTENCI residual offsets live on the weighted-diff side and are
        # captured in the aux saveframe rather than subtracted from raw shifts.
        # offset_value(), not `row.get(col) or 0.0`: an offset rejected by
        # --max-offset arrives as NaN, and with --reject-shift-type-only the
        # row still passes, so the zero default published "measured, and
        # perfectly referenced" for an atom TriZOD had thrown out. None
        # keeps the two apart all the way into the emitted file, where it
        # becomes an NMR-STAR null.
        lacs_offsets = {
            atom: offset_value(row, lacs_off_ppm_col(atom)) for atom in BACKBONE_ATOMS
        }
        potenci_offsets = {
            atom: offset_value(row, off_sigma_col(atom)) for atom in BACKBONE_ATOMS
        }
        for j, atom in enumerate(BACKBONE_ATOMS):
            # Only the LACS term was ever subtracted from the raw array; a
            # null one means nothing was, which is a subtraction of zero.
            bbshifts_arr[bbshifts_mask[:, j], j] -= lacs_offsets[atom] or 0.0
        out_path = args.emit_str / (
            f"bmr{row['entryID']}_{row['stID']}_{row['entity_assemID']}"
            f"_{row['entityID']}_rereferenced.str"
        )
        write_rereferenced_str(
            out_path,
            entry_id=row["entryID"],
            seq=seq,
            bbshifts_arr=bbshifts_arr,
            bbshifts_mask=bbshifts_mask,
            lacs_offsets_ppm=lacs_offsets,
            potenci_residual_offsets_sigma=potenci_offsets,
            rereference_mode=args.rereference_mode,
            pipeline_version=pipeline_version(),
            entity_assembly_id=row["entity_assemID"],
            entity_id=row["entityID"],
            shift_list_id=row["stID"],
            sample_condition_list_id=cond_id,
            chem_shift_reference_id=getattr(
                entry.shift_tables.get(row["stID"]), "chem_shift_reference", None
            )
            or None,
        )


if __name__ == "__main__":
    from trizod.cli.main import app

    app()

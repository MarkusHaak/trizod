"""TriZOD scoring pipeline — importable orchestration logic.

The stateless pipeline functions extracted from ``trizod.trizod`` so the
pipeline can be imported and tested without the CLI. Covers BMRB file discovery
and loading, pre/post filtering, score computation, and the filter-loss report.
``trizod.trizod`` re-exports these names for backward compatibility. The
DataFrame builders (``fill_row_data``, ``create_peptide_dataframe``,
``compute_scores_row``) stay in ``trizod.trizod``.
"""

import hashlib
import logging
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import trizod.bmrb.bmrb as bmrb
import trizod.potenci.potenci as potenci
import trizod.scoring.scoring as scoring
from trizod.bmrb.sample_state import (
    denied_physical_states,
    warn_unseen_physical_states,
)
from trizod.cache import load_potenci_cache, save_potenci_cache
from trizod.constants import BACKBONE_ATOMS, CANONICAL_AA_MASK
from trizod.io.atomic import atomic_write
from trizod.offsets import OFFSET_COLUMNS, off_sigma_col
from trizod.provenance import (
    bmrb_parser_version,
    file_sha256,
    scoring_cache_version,
)


class ZscoreComputationError(Exception):
    pass


#: The loss report's name for the gate of :func:`prefilter_dataframe` that
#: rejects a row missing a required value (method, temperature, ionic strength,
#: pH, sequence or backbone-shift count). Reserved: no keyword or cosolvent may
#: take it (:func:`check_filter_names`).
MISSING_VALUES = "missing values"


#: Every column of the peptide frame besides the keyword and cosolvent ones:
#: written by ``trizod.trizod.fill_row_data``, ``compute_scores_row``, the two
#: filters and ``output_dataset`` (the shift columns of ``--include-shifts``),
#: and the ``entry`` a row carries to a worker. A keyword or cosolvent token may
#: not be spelled like one of them (:func:`check_filter_names`).
PEPTIDE_FRAME_COLUMNS = (
    *("ID", "entryID", "stID", "entity_assemID", "entityID", "entry"),
    *("citation_title", "citation_DOI", "exp_method", "exp_method_subtype"),
    *("entity_name", "ionic_strength", "pH", "temperature"),
    *("temperature_placeholder", "pressure_bar", "seq"),
    *("total_bbshifts", "bbshift_types", "bbshift_positions", "bbshifts"),
    *("paramagnetic", "physical_state", "cosolvent_evidence"),
    *("sample_state_evidence", "membrane_mimetic", "membrane_mimetic_sample"),
    *("scores", "k", "zscores", "gscores"),
    *("total_bbshifts_post", "bbshift_types_post", "bbshift_positions_post"),
    *OFFSET_COLUMNS,
    *("tpotenci", "ttrizod", "tscores", "ttotal", "pass_pre", "pass_post"),
    *BACKBONE_ATOMS,
    *bmrb.BB_EXTRA_ATOM_IDS,
)


def find_bmrb_files(input_dir, pattern=r"bmr(\d+)_3\.str", exclude_withdrawn=True):
    """
    If the given path contains at least one bmr<id>_3.str file, only files in this directory are returned.
    Else, all subdirectories are searched for bmr<id>_3.str files.

    Entries BMRB no longer lists (``trizod/dataset/data/withdrawn_entries.tsv``)
    are skipped unless ``exclude_withdrawn`` is False, so a withdrawn deposition
    is never scored and reaches no artefact of the release.
    """
    bmrb_files = _find_bmrb_files(input_dir, pattern)
    if exclude_withdrawn:
        from trizod.dataset.withdrawn import load_withdrawn

        # matched on the entry number, so a custom pattern that captures more
        # than the bare ID ('bmr36170') still skips the withdrawn entry
        withdrawn_ids = set(load_withdrawn())
        withdrawn = sorted(
            (k for k in bmrb_files if _entry_number(k) in withdrawn_ids),
            key=lambda k: (len(_entry_number(k)), _entry_number(k)),
        )
        for entry_id in withdrawn:
            del bmrb_files[entry_id]
        if withdrawn:
            logging.getLogger("trizod").info(
                f"skipping {len(withdrawn)} withdrawn BMRB entries: {', '.join(withdrawn)}"
            )
    return bmrb_files


def _entry_number(file_id):
    """The BMRB entry number in an ID the file pattern captured ('36170' for
    '36170' or 'bmr36170'); the ID itself when it holds no digits."""
    match = re.search(r"\d+", str(file_id))
    return match.group() if match else str(file_id)


def _find_bmrb_files(input_dir, pattern):
    bmrb_files = {}
    input_dir = Path(input_dir)
    for p in input_dir.iterdir():
        match = re.fullmatch(pattern, p.name)
        if match is not None:
            bmrb_files[match.group(1)] = input_dir / match.group(0)
    if not bmrb_files:
        # try finding BMRB files in subdirectories instead
        for d in [p for p in input_dir.iterdir() if p.is_dir()]:
            for p in d.iterdir():
                match = re.fullmatch(pattern, p.name)
                if match is not None:
                    bmrb_files[match.group(1)] = d / match.group(0)
    return bmrb_files


def parse_bmrb_file(row, cache_dir=None):
    """Parse BMRB entry ``row.name`` from ``row.dir``; with ``cache_dir`` also
    pickle it to ``row.cache_fp``, stamped with the SHA-256 of its file.

    Returns the ``BmrbEntry``, or on failure a string giving the reason (the
    exception), which :func:`load_bmrb_entries` reports.
    """
    try:
        entry = bmrb.BmrbEntry(row.name, row.dir)
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    entry.source_sha256 = file_sha256(entry.source)
    if cache_dir:
        with atomic_write(Path(row.cache_fp)) as f:
            pickle.dump(entry, f)
    return entry


def load_cached_entry(cache_fp, source=None):
    """Unpickle a cached ``BmrbEntry``, or ``None`` if absent, corrupt or stale.

    Stale means stamped by other parsing code (or by none: pickles written
    before the stamp existed). Such an entry may lack a field the parser has
    since learned -- ``_Sample.Solvent_system``, which the cosolvent filter
    reads -- so it is a cache miss and gets re-parsed (and re-pickled). With
    ``source`` (the entry's ``.str`` file) so is an entry parsed from a file
    with other contents, e.g. after the snapshot was refreshed in place, and
    one that does not record the contents of its file.
    """
    cache_fp = Path(cache_fp)
    if not cache_fp.exists():
        return None
    try:
        with cache_fp.open("rb") as f:
            entry = pickle.load(f)
    except Exception:
        logging.getLogger("trizod.bmrb").debug(
            f"cache file {cache_fp} corrupt or formatted wrong"
        )
        return None
    if getattr(entry, "parser_version", None) != bmrb_parser_version():
        logging.getLogger("trizod.bmrb").debug(
            f"cache file {cache_fp} written by other parsing code, re-parsing"
        )
        return None
    if source is not None:
        recorded = getattr(entry, "source_sha256", None)
        try:
            current = recorded and file_sha256(source)
        except OSError:
            current = None
        if recorded is None or recorded != current:
            logging.getLogger("trizod.bmrb").debug(
                f"cache file {cache_fp} not parsed from {source} as it is, re-parsing"
            )
            return None
    return entry


def wscs_cache_path(
    cache_dir, entry_id, stID, entity_assemID, entityID, rereference_mode, inputs=""
):
    """``<cache_dir>/wSCS/<chain>_<mode>_v<scoring>_p<parser>_i<inputs>.npz``.

    Both code versions are part of the key, so stale entries are invalidated by
    construction. The scoring version covers the LACS/scoring/POTENCI math and
    tables (issue #20: a key without it silently reused offsets computed by
    different code). The parser version and ``inputs``
    (:func:`wscs_inputs_digest`) cover the inputs: the chain's IDs say nothing
    about the file they were read from or the conditions, which the unit and
    default options also change, so a refreshed deposition, a parser change (a
    pH* read as pH) or a run with other options must miss the cache too.
    """
    return (
        Path(cache_dir)
        / "wSCS"
        / f"{entry_id}_{stID}_{entity_assemID}_{entityID}_{rereference_mode}"
        f"_v{scoring_cache_version()}_p{bmrb_parser_version()}_i{inputs}.npz"
    )


def wscs_inputs_digest(entry, seq, ion, pH, temperature):
    """Digest of the contents of the entry's file (``source_sha256``, stamped by
    :func:`parse_bmrb_file`), the sequence and the conditions."""
    raw = f"{getattr(entry, 'source_sha256', None)}|{seq}|{ion}|{pH}|{temperature}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def load_bmrb_entries(bmrb_files, cache_dir=None):
    """Parse (or load from the pickle cache) the entries of ``bmrb_files``.

    Returns the frame of loaded entries (index: entry ID; column ``entry``) and
    a dict mapping each entry that could not be parsed to the reason.
    """
    entries = {}
    columns = ["entry", "dir"]
    # read cached data
    if cache_dir:
        columns.append("cache_fp")
        cache_base = Path(cache_dir) / "bmrb_entries"
        for id_, fp in bmrb_files.items():
            cache_fp = cache_base / f"{id_}.pkl"
            entries[id_] = (load_cached_entry(cache_fp, fp), fp.parent, cache_fp)
    else:
        for id_, fp in bmrb_files.items():
            entries[id_] = (None, fp.parent)
    df = pd.DataFrame(entries.values(), index=entries.keys(), columns=columns)
    sel = pd.isna(df.entry)
    if not df.loc[sel].empty:
        df.loc[sel, "entry"] = df.loc[sel].parallel_apply(
            parse_bmrb_file, axis=1, cache_dir=cache_dir
        )
    sel = df.entry.map(lambda entry: entry is None or isinstance(entry, str))
    failed = {id_: reason or "not parsed" for id_, reason in df.entry[sel].items()}
    return df.loc[~sel], failed


def failure_report(failed):
    """Lines that group the entries ``failed`` (ID -> reason, as returned by
    :func:`load_bmrb_entries`) by reason, most frequent first."""
    by_reason = {}
    for id_, reason in failed.items():
        by_reason.setdefault(str(reason).replace(str(id_), "<id>"), []).append(id_)
    lines = []
    for reason, ids in sorted(by_reason.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ids = sorted(ids, key=lambda i: (len(str(i)), str(i)))
        lines.append(f"{len(ids)} x {reason}: {', '.join(map(str, ids))}")
    return lines


def prefilter_dataframe(
    df,
    method_whitelist,
    method_blacklist,
    temperature_range,
    ionic_strength_range,
    pH_range,
    peptide_length_range,
    min_backbone_shift_types,
    min_backbone_shift_positions,
    min_backbone_shift_fraction,
    max_noncanonical_fraction,
    max_x_fraction,
    keywords,
    perturbing_cosolvents,
    exclude_paramagnetic=False,
    physical_state_blacklist=(),
    method_fallback="off",
    max_pressure_bar=np.inf,
    exclude_membrane_mimetic=False,
):
    if method_fallback not in ("off", "reject-solid", "require-solution"):
        raise ValueError(f"Unknown method fallback: {method_fallback}")
    missing_vals = ~df[
        ["exp_method", "temperature", "ionic_strength", "pH", "seq", "total_bbshifts"]
    ].isna().any(axis=1)
    method_sel = df.exp_method.str.lower().str.contains("nmr")
    # "" is a SENTINEL meaning "accept a MISSING subtype" and must never reach
    # str.contains(): the empty alternative in e.g. "|solution|structures" matches
    # EVERY string, which silently turned the tolerant/moderate whitelists into
    # no-ops so that only the blacklist did any work.
    whitelist_lower = [entry.lower() for entry in method_whitelist]
    whitelist_terms = [entry for entry in whitelist_lower if entry]
    if whitelist_terms:
        method_sel &= df.exp_method_subtype.str.lower().str.contains(
            "|".join(whitelist_terms), regex=True
        )
    else:
        method_sel = False
    blacklist_lower = [entry.lower() for entry in method_blacklist]
    blacklist_terms = [entry for entry in blacklist_lower if entry]
    if blacklist_terms:
        method_sel &= ~df.exp_method_subtype.str.lower().str.contains(
            "|".join(blacklist_terms), regex=True
        )
    subtype_missing = pd.isna(df.exp_method_subtype)
    # The subtype tag is simply ABSENT on 4,103 entries -- 90.8 % of everything
    # the strict method filter rejects, and 90.7 % of them pre-2006, when the tag
    # was not routinely filled in. `sample_state_evidence` decides those rows on
    # what the deposition actually says about the sample. Resolved BEFORE the
    # whitelist block because a re-admitted row must also stop counting as a
    # "missing value" -- otherwise it is admitted by the method filter and vetoed
    # one line later.
    evidence = df.get("sample_state_evidence")
    if evidence is None:
        evidence = pd.Series("unknown", index=df.index)
    evidence = evidence.fillna("unknown")
    if method_fallback == "require-solution":
        # Restricted to a NULL subtype: applying the fallback to
        # present-but-uninformative subtypes re-admits 'X-RAY DIFFRACTION' and
        # 'THEORETICAL' rows and cancels half of the whitelist fix above.
        readmitted = (
            df.exp_method.str.lower().str.contains("nmr").fillna(False)
            & subtype_missing
            & (evidence == "solution")
        )
    else:
        readmitted = pd.Series(False, index=df.index)
    # `require-solution` OUTRANKS the "" sentinel, which is the contradictory
    # half of the same question: "" says admit ANY missing subtype, the fallback
    # says admit one only on positive solution evidence. Taking the sentinel
    # branch there admits every null-subtype NMR row regardless of evidence and
    # leaves `readmitted` dead, so the flag silently degraded to `reject-solid`.
    # Routing to the else branch instead is a no-op for every shipped tier
    # (strict, the only require-solution tier, has no "" in its whitelist) and
    # is the NA-safe path that also tightens `missing_vals`.
    if (
        "" in whitelist_lower
        and "" not in blacklist_lower
        and method_fallback != "require-solution"
    ):
        method_sel |= df.exp_method.str.lower().str.contains("nmr") & subtype_missing
    else:
        # `& ~subtype_missing` first, then `| readmitted`: str.contains() on a
        # missing subtype yields NA, and NA | True is True while NA & True is NA.
        method_sel = (method_sel & ~subtype_missing) | readmitted
        missing_vals &= ~subtype_missing | readmitted
    if method_fallback in ("reject-solid", "require-solution"):
        # The refined solid veto: solid evidence disqualifies a row whatever its
        # declared subtype says. This is what removes bmr25289 (Abeta fibrils,
        # MAS/DARR/PAIN, subtype "NMR, 20 STRUCTURES") and bmr27211 (P. horikoshii
        # TET2, all five samples _Sample.Type=solid, subtype "solution"). Until
        # v0.4.0 `reject-solid` vetoed only a NULL subtype, which left 27211 as a
        # moderate-tier training chain.
        method_sel &= evidence != "solid"
    sels_pre = {
        ("method (sub-)type", ""): method_sel,
        ("temperature", f"{list(temperature_range)}"): (
            df.temperature >= temperature_range[0]
        )
        & (df.temperature <= temperature_range[1]),
        ("ionic strength", f"{list(ionic_strength_range)}"): (
            df.ionic_strength >= ionic_strength_range[0]
        )
        & (df.ionic_strength <= ionic_strength_range[1]),
        ("pH", f"{list(pH_range)}"): (df.pH >= pH_range[0]) & (df.pH <= pH_range[1]),
        ("peptide length", f"{list(peptide_length_range)}"): (
            df.seq.str.len() >= peptide_length_range[0]
        )
        & (df.seq.str.len() <= peptide_length_range[1]),
        ("bb shift types", f"[{min_backbone_shift_types}, inf]"): (
            df.bbshift_types >= min_backbone_shift_types
        ),
        ("bb shift positions", f"[{min_backbone_shift_positions}, inf]"): (
            df.bbshift_positions >= min_backbone_shift_positions
        ),
        ("bb shift fraction", f"[{min_backbone_shift_fraction}, inf]"): (
            (df.bbshift_positions / df.seq.str.len()) >= min_backbone_shift_fraction
        ),
        # (length - canonical) / length, not 1 - canonical / length: the
        # latter is 0.025000000000000022 for 1 in 40, above an inclusive 0.025
        ("non-canonical frac", f"[0, {max_noncanonical_fraction}]"): (
            (df.seq.str.len() - df.seq.str.translate(CANONICAL_AA_MASK).str.count("#"))
            / df.seq.str.len()
            <= max_noncanonical_fraction
        ),
        ("X fraction", f"[0, {max_x_fraction}]"): (
            df.seq.str.count("X") / df.seq.str.len() <= max_x_fraction
        ),
    }
    if len(physical_state_blacklist) and "physical_state" in df:
        # EXACT match, case-insensitive -- never a substring: 'denatured' must not
        # fire on 'partially denatured' or 'not denatured', and the values that
        # signal an IDP ('intrinsically disordered', 'partially disordered') are
        # protected by never appearing in any deny list.
        warn_unseen_physical_states(df.physical_state)
        # The ambiguous states (`denatured`, `unfolded`, ...) are denied only
        # where the entry independently names a perturbing cosolvent; see
        # trizod.bmrb.sample_state.PHYSICAL_STATE_AMBIGUOUS.
        # Absent evidence would silently KEEP every ambiguous state, quietly
        # weakening a filter that gates a published dataset. fill_row_data always
        # sets the column beside `physical_state`, so its absence is a bug in the
        # caller, not a case to tolerate.
        if "cosolvent_evidence" not in df:
            raise ValueError(
                "physical_state is present but cosolvent_evidence is missing; "
                "the ambiguous states (denatured/unfolded/...) cannot be judged "
                "without it. Build the frame with fill_row_data()."
            )
        corroborated = df.cosolvent_evidence.fillna(False).astype(bool)
        denied = pd.Series(
            denied_physical_states(
                df.physical_state, physical_state_blacklist, corroborated=corroborated
            ),
            index=df.index,
        )
        sels_pre[
            ("physical state", f"[{len(physical_state_blacklist)} denied]")
        ] = ~denied
    if max_pressure_bar is not None and not np.isinf(max_pressure_bar):
        # A finite ceiling with no column would silently keep every
        # high-pressure chain; fill_row_data always emits it.
        if "pressure_bar" not in df:
            raise ValueError(
                "max_pressure_bar is finite but the frame has no pressure_bar "
                "column. Build the frame with fill_row_data()."
            )
        pressure = pd.to_numeric(df.pressure_bar, errors="coerce")
        # `~(p >= cap)`, not `p < cap`: an unrecorded pressure (NaN) is ambient
        # and passes.
        sels_pre[("pressure", f"[0, {max_pressure_bar:g}) bar")] = ~(
            pressure >= max_pressure_bar
        )
    if exclude_membrane_mimetic:
        if "membrane_mimetic_sample" not in df:
            raise ValueError(
                "exclude_membrane_mimetic is set but the frame has no "
                "membrane_mimetic_sample column. Build the frame with "
                "fill_row_data()."
            )
        mimetic = df.membrane_mimetic_sample.astype("boolean").fillna(False)
        sels_pre[("membrane mimetic", "")] = ~mimetic.astype(bool)
    check_filter_names(keywords, perturbing_cosolvents, [k[0] for k in sels_pre])
    sels_kws = {keyword: ~df[keyword] for keyword in keywords}
    sels_cosolvent = {token: ~df[token] for token in perturbing_cosolvents}
    sels_paramag = {}
    if exclude_paramagnetic:
        sels_paramag = {"paramagnetic": ~df["paramagnetic"].astype(bool)}
    sels_all_pre = (
        {k[0]: v for k, v in sels_pre.items()}
        | sels_kws
        | sels_cosolvent
        | sels_paramag
    )

    passing = missing_vals.copy()
    for _filter, sel in sels_all_pre.items():
        passing &= sel  # passes all filters

    df["pass_pre"] = False
    df.loc[passing, "pass_pre"] = True
    return (
        df,
        missing_vals,
        sels_pre,
        sels_kws,
        sels_cosolvent,
        sels_paramag,
        sels_all_pre,
    )


def check_filter_names(keywords, perturbing_cosolvents, filter_names=()):
    """Raise ``ValueError`` if a keyword or cosolvent token cannot be a filter
    of its own.

    Each keyword and token is a column of the peptide frame and a key of the
    prefilter's merged selection dict, so one spelled like another, like a
    filter (``pressure``) or like a column the frame already has (``pH``,
    ``paramagnetic``) would replace it and silently loosen the dataset.
    """
    taken = {name.lower() for name in (*filter_names, "paramagnetic", MISSING_VALUES)}
    taken |= {name.lower() for name in PEPTIDE_FRAME_COLUMNS}
    seen = set()
    for kind, names in (("keyword", keywords), ("cosolvent", perturbing_cosolvents)):
        for name in names:
            if not name:
                raise ValueError(f"empty {kind}: it would match every text")
            if name.lower() in taken or name.lower() in seen:
                raise ValueError(
                    f"{kind} {name!r} is spelled like a filter, a column or "
                    "another keyword or cosolvent; choose another spelling"
                )
            seen.add(name.lower())


def postfilter_dataframe(
    df,
    min_backbone_shift_types,
    min_backbone_shift_positions,
    min_backbone_shift_fraction,
    reject_shift_type_only,
    score_types,
):
    comp_error = np.full((len(df),), False)
    for score_type in score_types:
        comp_error |= pd.isna(df[score_type])
    sels_post = {
        ("bb shift types", f"[{min_backbone_shift_types}, inf]"): (
            df.bbshift_types_post >= min_backbone_shift_types
        ),
        ("bb shift positions", f"[{min_backbone_shift_positions}, inf]"): (
            df.bbshift_positions_post >= min_backbone_shift_positions
        ),
        ("bb shift fraction", f"[{min_backbone_shift_fraction}, inf]"): (
            (df.bbshift_positions_post / df.seq.str.len())
            >= min_backbone_shift_fraction
        ),
        ("error in computation", ""): (~comp_error),
    }
    if not reject_shift_type_only:
        # index=df.index: OR-ing a fresh RangeIndex against index-aligned columns
        # silently misaligns whenever a caller passes a filtered subset.
        any_offsets_too_large = pd.Series(
            np.full((df.shape[0],), False), index=df.index
        )
        for atom_type in scoring.BACKBONE_ATOMS:
            # off_<atom>_sigma, not the ppm column: --max-offset (3/3/2) is a
            # threshold in sigma units, applied in compute_scores() which NaNs
            # the offset it rejects. Reading the ppm column here would silently
            # change what the filter means.
            any_offsets_too_large |= pd.isna(df[off_sigma_col(atom_type)])
        sels_post.update({("rejected due to any offset", ""): ~any_offsets_too_large})

    sels_off = {
        off_sigma_col(atom_type): ~pd.isna(df[off_sigma_col(atom_type)])
        for atom_type in BACKBONE_ATOMS
    }
    sels_all_post = {k[0]: v for k, v in sels_post.items()}

    passing = df["pass_pre"].copy()
    for _filter, sel in sels_all_post.items():
        passing &= sel  # passes all filters

    df["pass_post"] = False
    df.loc[passing, "pass_post"] = True

    return sels_post, sels_off, sels_all_post


def _passes(sel, index):
    """``sel`` as a bool Series on ``index``. A row the criterion cannot judge
    (NA, e.g. no method recorded) fails, as it does in the filters."""
    if np.ndim(sel) == 0:
        return pd.Series(bool(sel), index=index)
    return pd.Series(sel, index=index).astype("boolean").fillna(False).astype(bool)


def _uniquely_filtered(name, sel, sels_all):
    """Rows that fail ``sel`` (the criterion ``name``) and no other of ``sels_all``."""
    others = pd.Series(False, index=sel.index)
    for other_name, other_sel in sels_all.items():
        if other_name != name:
            others |= ~other_sel
    return ~sel & ~others


def print_filter_losses(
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
):
    # sels_pre / sels_post are keyed by (filter, criterion); the keyword,
    # cosolvent and paramagnetic dicts by a bare name, which `.*<name>.*` frames.
    # 'unique' counts the rows that pass once that one criterion is dropped, so
    # the missing-value gate is one more criterion, and NA fails (_passes).
    index = df.index
    missing_vals = _passes(missing_vals, index)
    sels_pre = {k: _passes(v, index) for k, v in sels_pre.items()}
    sels_kws = {k: _passes(v, index) for k, v in sels_kws.items()}
    sels_cosolvent = {k: _passes(v, index) for k, v in sels_cosolvent.items()}
    sels_paramag = {k: _passes(v, index) for k, v in sels_paramag.items()}
    sels_all_pre = {MISSING_VALUES: missing_vals} | {
        k: _passes(v, index) for k, v in sels_all_pre.items()
    }
    sels_post = {k: _passes(v, index) for k, v in sels_post.items()}
    sels_off = {k: _passes(v, index) for k, v in sels_off.items()}
    sels_all_post = {k: _passes(v, index) for k, v in sels_all_post.items()}
    names = [*sels_kws, *sels_cosolvent, *sels_paramag]
    w_str, w_num = (
        max(
            [len(name) + len(crit) + 5 for name, crit in sels_pre]
            + [len(name) + 4 + 5 for name in names]
            + [len(name) + len(crit) + 4 for name, crit in sels_post]
            + [40]
        ),
        10,
    )
    total_width = w_str + 2 * w_num + 7 + 8
    print("\nPre-computation filtering results")
    print("=" * total_width)
    print(f"{'criterium':>{w_str}} : {'filtered':<{w_num}} {'unique':<{w_num}}")
    for (filter, crit), sel in {(MISSING_VALUES, ""): missing_vals, **sels_pre}.items():
        uniq = _uniquely_filtered(filter, sel, sels_all_pre)
        s = f"{filter}{'':<{w_str - (len(filter) + len(crit))}}{crit}"
        print(f"{s} : {(~sel).sum():>{w_num}} {uniq.sum():>{w_num}}")
    if sels_kws:
        print()
        print(f"{'keyword':>{w_str}} : {'filtered':<{w_num}} {'unique':<{w_num}}")
        for filter, sel in sels_kws.items():
            uniq = _uniquely_filtered(filter, sel, sels_all_pre)
            print(
                f"{'.*' + filter + '.*':<{w_str}} : {(~sel).sum():>{w_num}} {uniq.sum():>{w_num}}"
            )
    if sels_cosolvent:
        print()
        print(
            f"{'perturbing cosolvent':>{w_str}} : {'filtered':<{w_num}} {'unique':<{w_num}}"
        )
        for filter, sel in sels_cosolvent.items():
            uniq = _uniquely_filtered(filter, sel, sels_all_pre)
            print(
                f"{'.*' + filter + '.*':<{w_str}} : {(~sel).sum():>{w_num}} {uniq.sum():>{w_num}}"
            )

    if sels_paramag:
        print()
        for filter, sel in sels_paramag.items():
            uniq = _uniquely_filtered(filter, sel, sels_all_pre)
            print(f"{filter:<{w_str}} : {(~sel).sum():>{w_num}} {uniq.sum():>{w_num}}")
    print("-" * total_width)
    passing_pre = df["pass_pre"].copy()
    print(
        f"{'total filtered':<{w_str}} : {(~passing_pre).sum():>{w_num}} of {len(df):>{w_num - 3}} ({(~passing_pre).sum() / len(df) * 100.0:>{6}.2f} %)"
    )
    print("=" * total_width)
    print()
    print(
        f"{'remaining for scores computation':<{w_str}} : {(passing_pre).sum():>{w_num}} of {len(df):>{w_num - 3}} ({(passing_pre).sum() / len(df) * 100.0:>{6}.2f} %)"
    )
    print()
    print("\nRejected offsets stats")
    print("=" * total_width)
    print(
        f"{'backbone atom identifier':>{w_str}} : {'rejected':<{w_num}} {'unique':<{w_num}}"
    )
    for filter, sel in sels_off.items():
        uniq = _uniquely_filtered(filter, sel, sels_off) & passing_pre
        # sels_off is keyed by column name (off_<atom>_sigma); the report wants
        # the bare atom, so strip both the prefix and the unit suffix.
        atom = filter.removeprefix("off_").removesuffix("_sigma")
        print(
            f"{atom:<{w_str}} : {(~sel & passing_pre).sum():>{w_num}} {uniq.sum():>{w_num}}"
        )
    print("=" * total_width)
    print()
    print("\nPost-computation filtering results")
    print("=" * total_width)
    print(f"{'criterium':>{w_str}} : {'filtered':<{w_num}} {'unique':<{w_num}}")
    for (filter, crit), sel in sels_post.items():
        uniq = _uniquely_filtered(filter, sel, sels_all_post) & passing_pre
        s = f"{filter}{'':<{w_str - (len(filter) + len(crit))}}{crit}"
        print(f"{s} : {(~sel & passing_pre).sum():>{w_num}} {uniq.sum():>{w_num}}")
    print("-" * total_width)
    passing_post = df["pass_post"]
    print(
        f"{'total filtered':<{w_str}} : {(~passing_post & passing_pre).sum():>{w_num}} of {passing_pre.sum():>{w_num - 3}} ({(~passing_post & passing_pre).sum() / passing_pre.sum() * 100.0:>{6}.2f} %)"
    )
    print("=" * total_width)
    print()
    print(
        f"{'final dataset entries':<{w_str}} : {(passing_post).sum():>{w_num}} of {len(df):>{w_num - 3}} ({(passing_post).sum() / len(df) * 100.0:>{6}.2f} %)"
    )


def compute_scores(
    entry,
    stID,
    entity_assemID,
    entityID,
    seq,
    ion,
    pH,
    temperature,
    score_types=None,
    offset_correction=True,
    max_offset=np.inf,
    reject_shift_type_only=False,
    cache_dir=None,
    rereference_mode="both",
):
    """Scores of one chain: ``(scores, k, cmp_mask, offsets, exe_times,
    lacs_offsets)``, one score array per ``score_types``.

    ``rereference_mode`` chooses LACS and the POTENCI/AIC offset (see
    ``scoring.get_offset_corrected_shifts``). ``offset_correction=False`` drops
    the POTENCI/AIC offset only; LACS is applied as ``rereference_mode`` says
    (the CLI's ``--no-offset-correction`` therefore implies mode ``none``).
    An offset larger than ``max_offset`` (sigma) becomes NaN, which the
    post-filter reads as "reject the chain", or with ``reject_shift_type_only``
    its atom type is left out of the scores.
    """
    if score_types is None:
        score_types = ["zscores"]
    exe_times = [np.nan, np.nan, np.nan]
    shifts_cache_path = (
        wscs_cache_path(
            cache_dir,
            entry.id,
            stID,
            entity_assemID,
            entityID,
            rereference_mode,
            wscs_inputs_digest(entry, seq, ion, pH, temperature),
        )
        if cache_dir
        else None
    )
    if cache_dir and shifts_cache_path.exists():
        try:
            with np.load(str(shifts_cache_path)) as cached:
                abs_weighted_diffs_final = cached["ashwi"]
                abs_weighted_diffs_initial = cached["ashwi0"]
                cmp_mask = cached["cmp_mask"]
                offsets_final = dict(zip(BACKBONE_ATOMS, cached["offf"]))
                offsets_initial = dict(zip(BACKBONE_ATOMS, cached["off0"]))
                lacs_offsets = dict(zip(BACKBONE_ATOMS, cached["lacs"]))
        except Exception:
            logging.getLogger("trizod").debug(
                f"cache file {shifts_cache_path} corrupt, delete and repeat computation"
            )
            shifts_cache_path.unlink()
    if not (cache_dir and shifts_cache_path.exists()):
        peptide_shifts = entry.get_peptide_shifts()
        shifts, condID, assemID, sampleIDs = peptide_shifts[
            (stID, entity_assemID, entityID)
        ]

        try:
            # predict random coil chemical shifts using POTENCI
            # the rule lives in trizod/potenci, which both cache versions hash
            use_ph_corr = potenci.uses_ph_corr(pH)
            start_time = time.time()
            predshiftdct = load_potenci_cache(
                cache_dir, seq, temperature, pH, ion, use_ph_corr
            )
            if predshiftdct is None:
                predshiftdct = potenci.get_pred_shifts(
                    seq, temperature, pH, ion, use_ph_corr
                )
                save_potenci_cache(
                    cache_dir, seq, temperature, pH, ion, predshiftdct, use_ph_corr
                )
            exe_times[0] = time.time() - start_time
        except Exception as err:
            logging.getLogger("trizod").error(
                f"POTENCI failed for {(entry.id, stID, entity_assemID, entityID)} due to the following error:",
                exc_info=True,
            )
            raise ZscoreComputationError from err
        start_time = time.time()
        ret = scoring.get_offset_corrected_shifts(
            seq, shifts, predshiftdct, rereference_mode=rereference_mode
        )
        if ret is None:
            logging.getLogger("trizod").error(
                f"TriZOD failed for {(entry.id, stID, entity_assemID, entityID)} due to an error in computation of corrected weighted shifts."
            )
            raise ZscoreComputationError
        else:
            exe_times[1] = time.time() - start_time
        # the signed differences and the outlier masks are not scored
        (
            _,
            abs_weighted_diffs_final,
            cmp_mask,
            _,
            offsets_final,
            _,
            abs_weighted_diffs_initial,
            _,
            offsets_initial,
            lacs_offsets,
        ) = ret
        if cache_dir:
            with atomic_write(shifts_cache_path, "wb") as _cache_fh:
                np.savez(
                    _cache_fh,
                    ashwi=abs_weighted_diffs_final,
                    ashwi0=abs_weighted_diffs_initial,
                    cmp_mask=cmp_mask,
                    **{
                        key: np.array([offsets[atom] for atom in BACKBONE_ATOMS])
                        for key, offsets in (
                            ("offf", offsets_final),
                            ("off0", offsets_initial),
                            ("lacs", lacs_offsets),
                        )
                    },
                )
    offsets = dict(offsets_final)
    if not offset_correction:
        abs_weighted_diffs_final = abs_weighted_diffs_initial
        offsets = offsets_initial
    elif not (max_offset is None or np.isinf(max_offset)):
        # check if any offsets are too large
        for i, atom_type in enumerate(BACKBONE_ATOMS):
            if np.abs(offsets_final[atom_type]) > max_offset:
                offsets[atom_type] = np.nan
                if reject_shift_type_only:
                    # mask this backbone shift type, excluding it from scores computation
                    cmp_mask[:, i] = False
    if np.any(cmp_mask):
        start_time = time.time()
        triplet_diffs, triplet_dof = scoring.convert_to_triplet_data(
            abs_weighted_diffs_final, cmp_mask
        )
        scores = []
        for score_type in score_types:
            if score_type == "zscores":
                scores.append(
                    scoring.compute_zscores(triplet_diffs, triplet_dof, cmp_mask)
                )
            elif score_type == "gscores":
                scores.append(
                    scoring.compute_gscores(triplet_diffs, triplet_dof, cmp_mask)
                )
            else:
                raise ValueError
        k = triplet_dof
        exe_times[2] = time.time() - start_time
    else:
        scores, k = (
            [np.full((cmp_mask.shape[0],), np.nan) for i in range(len(score_types))],
            np.full((cmp_mask.shape[0],), np.nan),
        )
    return scores, k, cmp_mask, offsets, exe_times, lacs_offsets

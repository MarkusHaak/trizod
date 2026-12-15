"""Build the single-file Parquet release of the TriZOD dataset.

Consolidates the multi-file staged release bundle (per-tier FASTA + per-tier
``scores.json`` JSONL + ``clusters_best.tsv`` + test FASTAs) into ONE
self-contained Parquet table, one row per scored protein chain.

Design (see docs): the per-tier ``scores.json`` files nest (strict subset
moderate subset tolerant subset unfiltered), and so do the per-tier
training-representative sets and clustering pools, so a single row per chain
plus a handful of ordinal/categorical columns encodes every published view's
membership:

  * ``split``       one of train / redundant / test_chezod117 / test_trizod /
                    excluded
  * ``train_tier``  strictest tier at which the chain is a training representative
  * ``pool_tier``   strictest tier whose redundancy-reduction pool contains the chain

``sequence_group`` / ``sequence_group_size`` link every chain, in every split,
to the chains with an identical sequence (:func:`sequence_group_id`, a hash of
the sequence alone, so stable across releases), for overlaying replicates.

A chain's per-tier *records* are NOT interchangeable, though (audit issue I-01).
Tolerant is the only tier that combines a finite ``--max-offset`` (3 sigma) with
``--reject-shift-type-only``: it masks an over-limit atom type out of the score
and nulls that type's ``off_<a>_sigma`` / ``total_off_<a>_ppm``, where the
unfiltered run applies the offset and scores the type -- 1,073 of the 15,073
tolerant records of release 2026-10 differ from the unfiltered run, 478 of them
training representatives. Moderate and strict reject such a chain outright, so
their records equal the unfiltered ones. Each row is therefore read, labels and
offsets alike, from ONE record: that of the tier that selected the chain, named
in ``label_tier_source`` -- its ``train_tier`` if it is a training
representative, otherwise the strictest tier whose ``scores.json`` holds it
(``LABEL_SOURCE_RULE`` in ``trizod.dataset.tiers``, shared with
``trizod.dataset.deploy_fasta`` so the deploy FASTA agrees chain for chain,
and published as the ``label_source`` metadata key).
``tests/test_release_label_consistency.py`` checks a built Parquet against the
bundle's per-tier files.

With ``--uniprot-source`` (the dated folder of
``scripts/fetch_uniprot_sequences.py``) every candidate UniProt accession of a
chain's evidence tiers (``trizod.bmrb.xrefs.uniprot_tiers``) is aligned to the
chain, the first tier with a matching one gives ``uniprot_ids``, and the
chains left without one are searched against the same file, once
(:class:`UniProtMapping`); ``uniprot_identity``, ``uniprot_coverage`` and
``uniprot_positions`` describe the alignment to ``uniprot_ids[0]``. Accessions
the file lacks are listed in ``<out stem>.uniprot_missing.txt`` beside the
output.

Per-residue labels are stored as equal-length list columns aligned 1:1 to the
sequence; unscored positions are NaN in the score columns and False in the
explicit boolean ``mask`` (no magic sentinel that could leak into a regression
loss).

The companion shift table (``--shifts-out``) is a second, flat long Parquet
holding every assigned chemical shift **on a canonical residue** of every
released chain — backbone and side chain (``bmrb.get_deposited_shifts``, which
drops the ~0.14 % of deposited values sitting on a non-canonical residue).
It joins on ``id`` with the main table,
ships ``val_ppm`` exactly as deposited, and adds ``val_corrected_ppm`` wherever
a referencing offset is known and transfers (``trizod.shifts.annotate_offsets``,
which reads from the scores record which offsets are estimates and which
defaults); that column is NULL, never a copy of the raw value, where
none does. Every C,
CA, CB and N row also carries the far-outlier flag ``mad_z`` / ``is_far_outlier``
against the frozen median/MAD reference (``trizod.shifts.outliers``).

The main table's physical layout (sort order, row groups) is ``SORT_KEYS`` /
``ROW_GROUP_SIZE``; ``sort_order_doc`` is its published explanation.

Every column is declared once, in ``COLUMNS`` below, together with the record it
is read from. ``tests/test_parquet_columns.py`` asserts that declaration against
the two upstream producers (``trizod.trizod.output_dataset`` and
``trizod.dataset.composition.detect_bound``), so a column added upstream fails a
test here instead of silently never reaching the deposit — which is exactly how
the C1b/C3/C4 annotations came to stop one step short of the Parquet.
``COLUMN_DOCS`` documents every column (meaning, null/NaN rule);
``--write-column-dictionary`` renders it to ``docs/dataset/columns.md`` and
``tests/test_column_dictionary.py`` fails when the two disagree.

The table metadata (:func:`table_metadata`) carries the release identity
(``trizod.dataset.release_info``, :func:`release_keys`): ``dataset_version``,
the data and code licences, ``code_commit`` (the commit that built the file),
``scoring_commit`` (the commit that scored the entries: ``--scoring-commit``,
else the bundle MANIFEST's ``scoring`` stamp), ``dataset_chain_commit`` (the
commit that ran the dataset chain into the bundle: its ``pipeline_version``),
the ``bmrb_snapshot`` (name, n_entries,
entry_list_sha256), the ``test_set`` name and counts, the ``cuts`` with their
rule and the k >= 10 note, and -- with ``--calibration`` -- the threshold
framework's ``calibration`` summary (prevalence, likelihood ratios at the cuts,
per-split prevalence, framework commit, results.json SHA-256). The shift
table gets the same release keys plus ``counts`` computed from its rows
(:class:`trizod.shifts.ShiftTableStats`); ``--restamp-shifts`` refreshes the
metadata of an existing shift table without rebuilding it.

Usage:
    uv run --with pyarrow python scripts/build_parquet_dataset.py \
        --in-bundle     <path to the package bundle, trizod-dataset-<version>/> \
        --out           <path to trizod_dataset.parquet> \
        [--composition-csv <path to _composition_cache.csv>] \
        [--uniprot-source <data/external/uniprot/<date>>] \
        [--shifts-out <path to trizod_shifts.parquet>] \
        [--calibration <threshold-framework output dir with results.json>] \
        [--scoring-commit <sha>]

    uv run --with pyarrow python scripts/build_parquet_dataset.py \
        --in-bundle <bundle> --restamp-shifts <trizod_shifts.parquet> \
        --pkl-dir <the build's tmp/bmrb_entries> --bmrb-dir <snapshot> \
        [--shifts-out <restamped copy>]

    uv run python scripts/build_parquet_dataset.py \
        --write-column-dictionary docs/dataset/columns.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from trizod import align as al
from trizod import paths
from trizod.bmrb import uniprot_map as um
from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xref_sources as xs
from trizod.bmrb import xrefs as xr
from trizod.bmrb.bmrb import (
    BB_EXTRA_ATOM_IDS,
    PD_TO_PH_STAR_OFFSET,
)
from trizod.constants import BACKBONE_ATOMS, REFINED_WEIGHTS
from trizod.dataset import chezod_overlap as co
from trizod.dataset import release_info as ri
from trizod.dataset.designed import (
    DESIGN_SEMANTICS,
    DesignedEntity,
    design_class_problem,
    load_designed,
)
from trizod.dataset.mmseqs import (
    LEAKAGE_MIN_BITS,
    LEAKAGE_MIN_SEQ_ID,
    LEAKAGE_MIN_TEST_COV,
    describe_rule,
    warn_mmseqs_version,
)
from trizod.dataset.paths import resolve_paths as resolve_dataset_paths
from trizod.dataset.tiers import (
    LABEL_SOURCE_RULE,
    TIER_ORDER,
    label_source_tier,
    strictest_tier,
)
from trizod.dataset.uniprot_search import MappingReport, UniProtMapping
from trizod.io.atomic import atomic_write
from trizod.io.fasta import fasta_ids
from trizod.offsets import (
    lacs_off_ppm_col,
    legacy_lacs_off_col,
    legacy_off_col,
    off_sigma_col,
    total_off_ppm_col,
)
from trizod.provenance import pipeline_version
from trizod.shifts import (
    PARQUET_METADATA,
    ShiftTableStats,
    annotate_mad,
    annotate_offsets,
    chain_offsets,
    iter_file_frames,
    iter_shift_frames,
    load_mad_reference,
    restamp_shift_parquet,
    write_shift_parquet,
)
from trizod.shifts.correct import largest_unit_error, unit_error_text
from trizod.shifts.outliers import MadReference, mad_mismatches
from trizod.shifts.parquet import (
    correction_formula,
    field_metadata_mismatches,
    import_pyarrow,
)

# Publication order of the per-atom offset columns. Deliberately NOT
# ``BACKBONE_ATOMS`` (whose order is the internal shift-array column order):
# these columns are published, so their order is frozen at what v0.3.0 shipped.
BACKBONE = ["C", "CA", "CB", "H", "HA", "HB", "N"]
if set(BACKBONE) != set(BACKBONE_ATOMS):
    raise ValueError(
        f"BACKBONE {BACKBONE} names other atoms than BACKBONE_ATOMS {BACKBONE_ATOMS}"
    )
# Three offset columns per atom, in three DIFFERENT units -- the names say which:
# off_<a>_sigma is a multiple of the per-atom POTENCI RMSD, lacs_off_<a>_ppm and
# total_off_<a>_ppm are ppm. total_off is the one to subtract from a deposited
# shift; adding the first two together is a unit error (offset_columns_doc
# states the largest in the release).
OFF_FIELDS = [off_sigma_col(a) for a in BACKBONE]
LACS_FIELDS = [lacs_off_ppm_col(a) for a in BACKBONE]
TOTAL_OFF_FIELDS = [total_off_ppm_col(a) for a in BACKBONE]


def offset_columns_doc(unit_error: dict | None = None) -> str:
    """Table-level documentation of the 21 offset columns (the
    ``offset_columns`` key), mirroring the ``correction_formula`` key of
    ``trizod_shifts.parquet``. Everything a consumer needs to convert is stated
    here, REFINED_WEIGHTS included. ``unit_error`` is
    :func:`trizod.shifts.correct.largest_unit_error` of the release."""
    return (
        "Three referencing-offset columns per backbone atom A in "
        + "/".join(BACKBONE)
        + ", in TWO DIFFERENT UNITS. "
        "off_A_sigma: the POTENCI/AIC residual offset, in multiples of the "
        "per-atom POTENCI RMSD REFINED_WEIGHTS[A] -- NOT ppm. --max-offset "
        "(3/3/2 per tier) is compared against this column, which is why it "
        "stays in sigma. lacs_off_A_ppm: the LACS offset applied, in ppm (LACS: "
        "BMRB's MATLAB program, ported); it is subtracted straight off the "
        "deposited shift. The C, CA, CB, HA, N and H offsets are applied as "
        "fitted, with no size limit; lacs_off_HB_ppm is always 0.0 (LACS is not "
        "applied to HB). "
        "total_off_A_ppm: derived, in ppm, and the ONLY one to use downstream -- "
        "total_off_A_ppm = lacs_off_A_ppm + off_A_sigma * REFINED_WEIGHTS[A], so "
        "that corrected_ppm = deposited_ppm - total_off_A_ppm reproduces the "
        "shift TriZOD scored. ADDING off_A_sigma AND lacs_off_A_ppm TOGETHER IS "
        + unit_error_text(unit_error)
        + ". REFINED_WEIGHTS (ppm) = "
        + ", ".join(f"{a}:{REFINED_WEIGHTS[a]:g}" for a in BACKBONE)
        + ". ZERO AND NULL: 0.0 means no offset was applied for that atom -- the "
        "estimator returned zero or had too few values (LACS needs enough "
        "residues with both CA and CB, the POTENCI offset at least 4 values of "
        "the atom), or the chain has "
        "no shift of that atom at all, in which case all three of its columns "
        "read 0.0 (nothing to correct, not a measured zero). "
        "trizod_shifts.parquet tells these cases apart value by value "
        "(offset_source). lacs_off_A_ppm is never null for a scored chain. "
        "off_A_sigma and total_off_A_ppm are null together, with lacs_off_A_ppm "
        "still set, where the row's record (label_tier_source tolerant, which "
        "combines --max-offset with --reject-shift-type-only) rejected atom type "
        "A by --max-offset and masked it out of the score; see the label_source "
        "key. Per-value corrected shifts, including the side-chain transfer "
        "policy, are published in trizod_shifts.parquet (val_ppm / "
        "val_corrected_ppm / offset_applied_ppm / offset_source)."
    )


def unit_error_of(cols: dict) -> dict | None:
    """:func:`~trizod.shifts.correct.largest_unit_error` over the
    ``off_<atom>_sigma`` columns of the collected ``cols``."""
    return largest_unit_error(
        (cid, {a: cols[off_sigma_col(a)][i] for a in BACKBONE})
        for i, cid in enumerate(cols["id"])
    )


#: The molecular-composition cache ``trizod dataset build`` writes into
#: ``<work-dir>/final_dataset/`` (the default of ``--composition-csv``).
COMPOSITION_CACHE_NAME = "_composition_cache.csv"

#: Physical layout of the main table, requested by David Wagemann for his web
#: viewer, which reads the deposit over HTTP range requests: sorted rows in small
#: row groups with statistics, so a filter on ``entry_id`` reads one ~400 kB
#: group instead of the whole file. Explained to consumers by ``sort_order_doc``.
SORT_KEYS = [("entry_id", "ascending"), ("id", "ascending")]
ROW_GROUP_SIZE = 500


def straddling_entries(cols: dict, row_group_size: int) -> list[str]:
    """Entry IDs whose rows cross a row-group boundary of the sorted table
    (``SORT_KEYS``; Python's string order equals Arrow's byte order here)."""
    keys = sorted(zip(*(cols[name] for name, _ in SORT_KEYS)))
    return sorted(
        {
            keys[i][0]
            for i in range(row_group_size, len(keys), row_group_size)
            if keys[i][0] == keys[i - 1][0]
        }
    )


def sort_order_doc(row_group_size: int, straddling: list[str] | None = None) -> str:
    """The ``sort_order`` table metadata: the layout, in the consumer's terms.
    ``straddling`` (:func:`straddling_entries`) names the entries whose rows
    cross a row-group boundary; None when not computed."""
    keys = ",".join(name for name, _ in SORT_KEYS)
    first = SORT_KEYS[0][0]
    if straddling is None:
        groups = "one row group, or two where the entry crosses a group boundary"
    elif straddling:
        groups = (
            f"one row group, except the {len(straddling)} entries whose rows "
            f"cross a group boundary ({', '.join(straddling)}), which touch two"
        )
    else:
        groups = "one row group (no entry crosses a group boundary)"
    return (
        f"{keys} ascending, in string (byte) order: {first} is a string, so "
        f"'10001' sorts before '979'. Written in row groups of {row_group_size} "
        f"rows with min/max statistics on every column, so a filter on {first} "
        f"touches {groups}. id is sorted within each entry but is not "
        f"globally monotone ('1000_1_1_1' follows '10000_1_1_1'), so filter on "
        f"{first} when pruning matters."
    )


def read_jsonl(path: Path) -> list[dict]:
    """The records of a JSON-lines file (a ``scores.json``), blank lines skipped."""
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def read_composition_cache(path: Path) -> dict[str, dict[str, str]]:
    """``entryID -> raw composition row`` from ``_composition_cache.csv``.

    Written by ``trizod dataset build`` from
    :func:`trizod.dataset.composition.detect_bound`, keyed on the BMRB entry ID
    (not the chain ID), and covering every parsed entry — including the ones
    that never reach a tier.
    """
    rows: dict[str, dict[str, str]] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            entry_id = clean_str(row.get("entryID"))
            if entry_id is not None:
                rows[entry_id] = row
    return rows


def read_cluster_map(path: Path) -> dict[str, str]:
    """Member -> best representative of a ``clusters_best.tsv``."""
    with open(path) as fh:
        return {
            row["member"]: row["best_repr"]
            for row in csv.DictReader(fh, delimiter="\t")
        }


def as_float(value) -> float | None:
    """A number (JSON) or numeric text (CSV) -> float; unset, unparsable or NaN
    -> None, so a missing value is a null in the Parquet, never NaN."""
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except (ValueError, TypeError):
        return None
    return f if not math.isnan(f) else None


def as_int(value) -> int | None:
    """:func:`as_float`, truncated to an int (``"2.0"`` -> 2); unset -> None."""
    f = as_float(value)
    return int(f) if f is not None else None


def clean_str(value) -> str | None:
    """``str(value)`` without surrounding whitespace; None or blank -> None."""
    if value is None:
        return None
    s = str(value).strip()
    return s or None


#: Spellings of "unset" that reach the composition cache as text: NMR-STAR nulls
#: and pandas nulls stringified by ``to_csv``. Never coerced to a value.
_NULL_TEXT = frozenset({"", "nan", "none", "<na>", "null", "."})


def as_bool(value) -> bool | None:
    """Truthy text (CSV) or a real bool (JSON) -> bool; unset -> None.

    Deliberately returns None rather than False for anything unrecognised: a
    silent False here would read downstream as "classified, and negative".
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in _NULL_TEXT:
        return None
    if s in ("true", "t", "1", "yes", "y"):
        return True
    if s in ("false", "f", "0", "no", "n"):
        return False
    return None


def as_str_list(value) -> list[str] | None:
    """``"CA;ZN"`` -> ``["CA", "ZN"]``; ``""`` -> ``[]``; unset -> None.

    ``detect_bound`` emits these three fields as ``";".join(sorted(...))``, so
    splitting on ``;`` recovers exactly what it encoded — a list column beats a
    delimiter-joined string for consumers, and the round trip is the classifier's
    own convention rather than a new one invented here. An entry with no ligands
    is an empty list (a measured absence); an entry with no composition record at
    all is null (unknown).
    """
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return []
    if s.lower() in _NULL_TEXT:
        return None
    return [part.strip() for part in s.split(";") if part.strip()]


# --------------------------------------------------------------------------- #
# column contract
# --------------------------------------------------------------------------- #

#: Arrow type per token. Tokens (not ``pa`` objects) so ``COLUMNS`` can be
#: imported without pyarrow installed: pyarrow is deliberately not a project
#: dependency (nothing in the pipeline or the dataset chain needs it), so it is
#: imported lazily (``import_pyarrow``) and the column contract stays
#: importable, and testable, without it.
ARROW_TYPES = {
    "string": lambda pa: pa.string(),
    "bool": lambda pa: pa.bool_(),
    "int32": lambda pa: pa.int32(),
    "float32": lambda pa: pa.float32(),
    "float64": lambda pa: pa.float64(),
    "list<bool>": lambda pa: pa.list_(pa.bool_()),
    "list<int32>": lambda pa: pa.list_(pa.int32()),
    "list<float32>": lambda pa: pa.list_(pa.float32()),
    "list<float64>": lambda pa: pa.list_(pa.float64()),
    "list<string>": lambda pa: pa.list_(pa.string()),
    # one UniProt/PDB link per element, fields from trizod.bmrb.xrefs.XREF_FIELDS
    "list<xref>": lambda pa: pa.list_(
        pa.struct([(n, ARROW_TYPES[t](pa)) for n, t in xr.XREF_FIELDS])
    ),
}

#: Where a column's value comes from. ``scores`` = one ``scores.json`` record,
#: ``composition`` = the ``_composition_cache.csv`` row for the chain's entry ID,
#: ``derived`` = computed from the bundle's FASTAs / cluster TSVs / other columns.
ORIGINS = ("scores", "composition", "derived")


@dataclass(frozen=True)
class Column:
    """One Parquet column: its name, its Arrow type, and where its value is read.

    ``convert`` maps the raw value of ``source`` in the ``origin`` record;
    ``derive`` instead computes the value from the per-row context (and takes
    precedence). A column may set both ``source`` and ``derive`` — ``source``
    then only records which upstream key the column consumes, which is what the
    coverage tests check.
    """

    name: str
    arrow: str
    origin: str = "derived"
    source: str | None = None
    convert: Callable | None = None
    derive: Callable | None = None

    def __post_init__(self):
        if self.arrow not in ARROW_TYPES:
            raise ValueError(f"{self.name}: unknown arrow type {self.arrow!r}")
        if self.origin not in ORIGINS:
            raise ValueError(f"{self.name}: unknown origin {self.origin!r}")
        if self.derive is None and self.convert is None:
            raise ValueError(f"{self.name}: needs a derive or a convert function")
        if self.derive is None and self.source is None:
            raise ValueError(f"{self.name}: a converted column needs a source key")


def _xref_col(ctx: dict, fn: Callable):
    """Apply ``fn`` to the chain's links, or null when the entry was not read."""
    links = ctx["xrefs"]
    return None if links is None else fn(links)


def _mapped(ctx: dict, attr: str, convert: Callable | None = None):
    """``attr`` of the chain's alignment to ``uniprot_ids[0]``, or null when
    there is none."""
    mapping = ctx["uniprot_mapping"]
    if mapping is None:
        return None
    value = getattr(mapping, attr)
    return value if convert is None else convert(value)


#: Table metadata explaining the cross-reference columns.
XREFS_DOC = (
    "xrefs: list of UniProt/PDB links per chain, each a struct "
    "(db, accession, source, identity, coverage, origin, raw_db, raw_accession, "
    "details). origin is where the link was read: an NMR-STAR loop of the "
    "snapshot (Entity_db_link, Assembly_db_link, Related_entries) or a dated "
    "external file (bmrb_pdb_match = BMRB's adit_nmr_matched_pdb_bmrb_entry_ids"
    ".csv; sifts = SIFTS pdb_chain_uniprot, see xref_sources). source: 'exact' = "
    "the PDB entry deposited together with this BMRB entry (_Related_entries "
    "BMRB Entry Tracking System, or the BMRB match file, both for BMRB IDs "
    "> 15000); "
    "'author' = depositor-supplied (_Entity_db_link / _Assembly_db_link "
    "Author_supplied=yes, other _Related_entries PDB rows); 'sifts' = UniProt "
    "accession of a chain of a high-confidence structure (exact, BMRB-matched "
    "or author PDB entry) whose SEQRES sequence matches this chain: local "
    "Smith-Waterman as for uniprot_ids below (ends not trimmed); matched "
    "residues are the identical pairs, and a modified residue, X in the chain, "
    "matches its parent letter in SEQRES while such X are no more than the "
    "identical residues; coverage = matched residues / chain length (>= "
    f"{xs.MIN_COVERAGE:g} %), identity = matched residues / the longer span "
    f"from the first to the last matched residue (>= {xs.MIN_IDENTITY:g} %) "
    "-- the identity / coverage of the link; only accessions whose SIFTS "
    "residue range holds at least half of the matched residues, or of which "
    "at least half is matched; "
    "'unspecified' = db link with no Author_supplied value "
    "(legacy entries), or a BMRB Entry Tracking System row or BMRB match-file "
    "row for BMRB IDs <= 15000 (author- or annotator-supplied); 'blast' = "
    "BMRB annotator BLAST hit "
    "(Author_supplied=no), which includes homologs -- check identity "
    "(Seq_identity, %) and coverage (Seq_query_to_submitted_percent, share of "
    "this chain aligned, %). _Entity_db_link and sifts links are per chain; "
    "_Related_entries, _Assembly_db_link and bmrb_pdb_match links are per entry "
    "and repeated on every chain of it. accession is the normalised accession "
    "(UniProt base accession without isoform/version, upper-case 4-character "
    "PDB ID) or null when the deposited value holds no accession (e.g. a "
    "Swiss-Prot entry name like B2MG_HUMAN); an accession written inside a "
    "longer value (a TrEMBL entry name such as Q9U556_BOMMO, P9WKD3[43 - 307]) "
    "is read; raw_accession keeps the value. uniprot_ids: the chain's "
    "own UniProt accessions at the best evidence level whose accession matches "
    "the chain's sequence. The candidate tiers, in order: the author-supplied "
    "accessions of its own entity (_Entity_db_link; only those SIFTS also "
    "names, when it names any; when it names none of them, they are listed "
    "with the best sifts ones and the tier stays 'author'), the sifts ones "
    "with the best coverage and identity, the entry-level author-supplied "
    "ones (_Assembly_db_link, _Related_entries; only for an entry with one "
    "polypeptide entity), and every remaining accession with identity = 100 "
    "and coverage = 100. Each candidate is aligned to its canonical sequence "
    "in the dated UniProt file (metadata uniprot_sequences; an inactive "
    "accession stands for its active successors, a deleted one for none): "
    "local Smith-Waterman, BLOSUM62, gap open "
    f"{-al.GAP_OPEN:g} / extend {-al.GAP_EXTEND:g}, the mismatch-dominated "
    "ends trimmed. A linked accession is kept at >= "
    f"{um.MIN_IDENTITY:g} % identity (identical residues over aligned pairs; "
    "X counts neither way, gaps cost none) over >= "
    f"{um.MIN_COVERAGE:g} % of the chain or >= {um.MIN_ALIGNED} aligned "
    "residues (the linked part of a fusion). The first tier with a kept "
    "accession gives uniprot_ids: every kept one, most identical residues "
    "first. A chain with none is searched against the same file (MMseqs2, "
    "metadata uniprot_search) and keeps the hits at >= "
    f"{um.SEARCH_MIN_IDENTITY:g} % identity over >= {um.MIN_COVERAGE:g} % of "
    "the chain tied at the most identical residues (one sequence in several "
    f"species), reviewed first, at most {um.MAX_SEARCH_IDS}. uniprot_source "
    "names the tier (author / sifts / unspecified / blast; "
    f"'{um.SEARCH_SOURCE}' = a search hit). uniprot_identity and "
    "uniprot_coverage (%): the alignment of the chain to uniprot_ids[0] "
    "(coverage = share of the chain's residues aligned); uniprot_positions: "
    "for each residue of sequence, its 1-based position in the canonical "
    "sequence of uniprot_ids[0], null for a tag, a linker or an insertion (a "
    "substituted residue keeps its position). Built without a UniProt file "
    "(uniprot_sequences 'none'), uniprot_ids is the first tier unchecked and "
    "the three are null. pdb_ids: distinct PDB IDs from 'exact' and 'author' "
    "links and from BMRB Entry Tracking System rows of any BMRB ID (the "
    "entry's own structure first; other PDB links stay in xrefs); an author "
    "link may name "
    "another construct, a complex or a homolog. xrefs, uniprot_ids, "
    "uniprot_source and pdb_ids are null when the entry was not read. When it "
    "declares no link, xrefs and pdb_ids are empty, and uniprot_ids / "
    "uniprot_source are empty/null unless the search found a hit "
    f"('{um.SEARCH_SOURCE}'); uniprot_identity, uniprot_coverage and "
    "uniprot_positions are null when uniprot_ids is empty or null."
)


#: The same-sequence link (2026-11-17): ``seq-`` + the first
#: ``SEQUENCE_GROUP_HEX`` hex characters of the SHA-256 of the upper-case
#: sequence. A function of the sequence alone, so a sequence keeps its ID in
#: every release; changing either constant renames every group.
SEQUENCE_GROUP_PREFIX = "seq-"
SEQUENCE_GROUP_HEX = 16


def sequence_group_id(seq: str) -> str:
    """The ``sequence_group`` of a sequence (:data:`SEQUENCE_GROUP_PREFIX`)."""
    digest = hashlib.sha256(seq.upper().encode("utf-8")).hexdigest()
    return SEQUENCE_GROUP_PREFIX + digest[:SEQUENCE_GROUP_HEX]


def sequence_groups(
    seqs, group_id: Callable[[str], str] = sequence_group_id
) -> dict[str, tuple[str, int]]:
    """``sequence -> (sequence_group, sequence_group_size)`` for the chain
    sequences ``seqs`` of a release, one element per chain. Fails the build
    when two distinct sequences get the same ID."""
    counts = Counter(seqs)
    ids = {seq: group_id(seq) for seq in counts}
    by_id: dict[str, list[str]] = {}
    for seq, gid in ids.items():
        by_id.setdefault(gid, []).append(seq)
    clashes = {gid: members for gid, members in by_id.items() if len(members) > 1}
    if clashes:
        shown = {gid: [s[:30] for s in m] for gid, m in list(clashes.items())[:5]}
        raise SystemExit(
            f"sequence_group collision: {len(clashes)} IDs are shared by distinct "
            f"sequences ({shown}); lengthen SEQUENCE_GROUP_HEX"
        )
    return {seq: (ids[seq], n) for seq, n in counts.items()}


#: Table metadata explaining the same-sequence link.
SEQUENCE_GROUP_DOC = (
    "sequence_group: '"
    + SEQUENCE_GROUP_PREFIX
    + f"' + the first {SEQUENCE_GROUP_HEX} hex characters of the SHA-256 of the "
    "chain's sequence (upper-case, UTF-8), shared by every chain of the release "
    "whose sequence is identical, in every split. A function of the sequence "
    "alone, so a sequence keeps its ID across releases; the build fails if two "
    "distinct sequences ever get the same ID. sequence_group_size: the number of "
    "chains of this release, across every split, in the group (1 = no other "
    "chain has this sequence). Use: overlay replicate measurements of one "
    "sequence (repeat depositions, other conditions) with "
    "df.groupby('sequence_group'); their per-residue lists align position by "
    "position. The group spans train and test: check split before mixing them. "
    "Identity is exact, so other constructs of the same protein (a tag, a "
    "truncation, a point mutant) usually share uniprot_ids but not "
    "sequence_group; overlaying them needs a residue alignment: "
    "uniprot_positions places each residue in the sequence of uniprot_ids[0]. "
    "Never null"
)


def _scores(name, arrow, source, convert):
    """A column copied from the ``scores.json`` key ``source`` by ``convert``."""
    return Column(name, arrow, origin="scores", source=source, convert=convert)


def _composition(name, arrow, convert):
    """A column copied from the composition cache by ``convert``."""
    # source == name: the cache column is the classifier's own key
    return Column(name, arrow, origin="composition", source=name, convert=convert)


#: THE column contract: every column the release carries, with its source and
#: type. Names and types of published columns never change silently; the
#: Parquet column order is RELEASE_ORDER below (the order here is history).
COLUMNS: list[Column] = [
    _scores("id", "string", "ID", clean_str),
    _scores("entry_id", "string", "entryID", clean_str),
    _scores("entity_id", "string", "entityID", clean_str),
    _scores("entity_assem_id", "string", "entity_assemID", clean_str),
    _scores("st_id", "string", "stID", clean_str),
    _scores("entity_name", "string", "entity_name", clean_str),
    Column("sequence", "string", "scores", "seq", derive=lambda c: c["seq"]),
    Column("length", "int32", derive=lambda c: len(c["seq"])),
    # float64 since v0.4.3: G is scored to 4 decimals, and a value at a cut
    # (0.35, 0.70) must compare G >= cut exactly in any precision
    Column("gscores", "list<float64>", "scores", "gscores", derive=lambda c: c["g"]),
    Column("zscores", "list<float32>", "scores", "zscores", derive=lambda c: c["z"]),
    Column("k", "list<int32>", "scores", "k", derive=lambda c: c["k"]),
    Column("mask", "list<bool>", derive=lambda c: c["mask"]),
    Column("n_scored", "int32", derive=lambda c: sum(c["mask"])),
    Column("split", "string", derive=lambda c: c["split"]),
    Column("train_tier", "string", derive=lambda c: c["train_tier"]),
    Column("pool_tier", "string", derive=lambda c: c["pool_tier"]),
    Column("cluster_repr", "string", derive=lambda c: c["cluster_repr"]),
    _scores("exp_method_subtype", "string", "exp_method_subtype", clean_str),
    _scores("ph", "float32", "pH", as_float),
    _scores("temperature", "float32", "temperature", as_float),
    _scores("ionic_strength", "float32", "ionic_strength", as_float),
    _scores("total_bbshifts", "int32", "total_bbshifts", as_int),
    _scores("bbshift_positions_post", "int32", "bbshift_positions_post", as_int),
    _scores("bbshift_types_post", "int32", "bbshift_types_post", as_int),
    _scores("citation_title", "string", "citation_title", clean_str),
    _scores("citation_doi", "string", "citation_DOI", clean_str),
    *[_scores(f, "float32", f, as_float) for f in OFF_FIELDS],
    *[_scores(f, "float32", f, as_float) for f in LACS_FIELDS],
    # float64: total_off is what a consumer subtracts from a deposited ppm shift,
    # so it must not lose precision relative to the shifts themselves
    *[_scores(f, "float64", f, as_float) for f in TOTAL_OFF_FIELDS],
    # --- appended in v0.4.0 --------------------------------------------------
    # Sample-state annotations (plan §3.1/§3.2). Emitted at every tier; the
    # per-tier physical_state deny list and (since 2026-11) the moderate/strict
    # membrane-mimetic filter, through membrane_mimetic_sample below, read them.
    _scores("physical_state", "string", "physical_state", clean_str),
    _scores("cosolvent_evidence", "bool", "cosolvent_evidence", as_bool),
    _scores("sample_state_evidence", "string", "sample_state_evidence", clean_str),
    _scores("membrane_mimetic", "string", "membrane_mimetic", clean_str),
    # Composition labels (plan §3.3/§3.4), joined on the BMRB entry ID, so every
    # chain of an entry carries its entry's composition. ``n_entities`` keeps its
    # published meaning: distinct ``_Entity`` records, NOT the copy count — a
    # homodimer is one Entity referenced twice, which is what ``n_copies``
    # describes.
    _composition("n_entities", "int32", as_int),
    _composition("has_non_polymer", "bool", as_bool),
    _composition("has_nucleic", "bool", as_bool),
    _composition("has_metal", "bool", as_bool),
    _composition("has_metal_ion", "bool", as_bool),
    _composition("has_metal_cofactor", "bool", as_bool),
    _composition("has_water", "bool", as_bool),
    _composition("has_other_ligand", "bool", as_bool),
    _composition("metal_comp_ids", "list<string>", as_str_list),
    _composition("ligand_comp_ids", "list<string>", as_str_list),
    _composition("ligand_names", "list<string>", as_str_list),
    _composition("multi_protein_assembly", "bool", as_bool),
    # NA, never 1, when the classifier errored on the entry: build.py's except
    # branch writes {"is_bound": True, "error": ...} and nothing else.
    _composition("n_copies", "int32", as_int),
    _composition("has_conformational_isomer", "bool", as_bool),
    _composition("is_bound", "bool", as_bool),
    # --- appended 2026-10 ----------------------------------------------------
    # Sample pressure in bar from the scored shift table's own condition list,
    # like ph/temperature. Since 2026-11 the tolerant, moderate and strict
    # tiers exclude >= 400 bar.
    _scores("pressure_bar", "float32", "pressure_bar", as_float),
    # --- appended 2026-11 ----------------------------------------------------
    # Tier whose scores.json record supplied every "scores" column of the row,
    # labels and offsets included (LABEL_SOURCE_RULE; audit I-01).
    Column("label_tier_source", "string", derive=lambda c: c["label_tier_source"]),
    # UniProt / PDB cross-references (2026-11-13), read from the NMR-STAR
    # snapshot by trizod.bmrb.xrefs and joined on (entry_id, entity_id). Null
    # when the entry was not read (no --bmrb-dir / missing file), an empty list
    # when it was and declares no link.
    Column("xrefs", "list<xref>", derive=lambda c: _xref_col(c, xr.xref_records)),
    Column(
        "uniprot_ids",
        "list<string>",
        derive=lambda c: None if c["uniprot"] is None else c["uniprot"][0],
    ),
    Column(
        "uniprot_source",
        "string",
        derive=lambda c: None if c["uniprot"] is None else c["uniprot"][1],
    ),
    Column(
        "pdb_ids", "list<string>", derive=lambda c: _xref_col(c, xr.confident_pdb_ids)
    ),
    # --- appended 2026-11: tier-rule provenance -------------------------------
    # One flag per condition rule, so a consumer sees why a chain sits in a
    # looser tier than its quality would suggest. Null, never False, when the
    # scores.json record predates the rule.
    # The class-rule verdict the moderate/strict membrane filter reads; the
    # descriptive membrane_mimetic string above names the classes found.
    _scores("membrane_mimetic_sample", "bool", "membrane_mimetic_sample", as_bool),
    # The deposited temperature was the 273 K placeholder and was read as not
    # deposited: temperature is then the 298 K default (strict excludes it).
    _scores("temperature_placeholder", "bool", "temperature_placeholder", as_bool),
    # --- appended 2026-11-17: release audit E23/E24 ---------------------------
    # Does the chain's sequence meet the leakage criterion (>= 30 % identity
    # over >= 80 % of either chain, >= 27 bits, either search direction)
    # against CheZOD117 (released + original sequences), CheZOD1325 or
    # CheZOD1174? Null when the overlap was not computed.
    *[
        Column(
            co.overlap_column(name),
            "bool",
            derive=lambda c, name=name: (
                None if c["chezod"] is None else c["id"] in c["chezod"][name]
            ),
        )
        for name in co.CHEZOD_SETS
    ],
    # --- appended 2026-11-17: the same-sequence link --------------------------
    # One ID per distinct sequence (sequence_group_id), shared by every chain of
    # the release whose sequence is identical, in every split, and the number of
    # such chains: replicate measurements a viewer can overlay residue by residue.
    Column("sequence_group", "string", derive=lambda c: c["sequence_group"][0]),
    Column("sequence_group_size", "int32", derive=lambda c: c["sequence_group"][1]),
    # --- appended 2026-11-24: designed proteins -------------------------------
    # Hand-curated design annotation (trizod.dataset.designed), per BMRB ENTITY:
    # an entry may pair a designed chain with a natural binding partner.
    Column("design_class", "string", derive=lambda c: c["design_class"]),
    # --- appended 2026-11-29: the test set's resampling unit ------------------
    # Homology components of the TriZOD test chains under the leakage rule
    # (trizod.dataset.residual_similarity.test_components): the unit to resample
    # for confidence intervals, in the table rather than a side file.
    Column("test_component", "string", derive=lambda c: c["test_component"]),
    # --- appended 2026-12-02: the chain-to-UniProt alignment (v0.4.3) ---------
    # The alignment of the chain to uniprot_ids[0] (UniProtMapping, with
    # --uniprot-source): identity and coverage in %, and each residue's 1-based
    # UniProt position (null for a tag, linker or insertion). Null when
    # uniprot_ids is empty or null, or the build had no UniProt file.
    Column("uniprot_identity", "float32", derive=lambda c: _mapped(c, "identity")),
    Column("uniprot_coverage", "float32", derive=lambda c: _mapped(c, "coverage")),
    Column(
        "uniprot_positions",
        "list<int32>",
        derive=lambda c: _mapped(c, "positions", list),
    ),
    # --- appended 2026-12-15: imputed conditions -----------------------------
    # Is ph / temperature / ionic_strength the default a tier imputes for a
    # value not deposited (7.0, 298 K, 0.1 M; strict imputes nothing)? Null,
    # never False, when the scores.json record predates the flags.
    _scores("ph_imputed", "bool", "pH_imputed", as_bool),
    _scores("temperature_imputed", "bool", "temperature_imputed", as_bool),
    _scores("ionic_strength_imputed", "bool", "ionic_strength_imputed", as_bool),
]

#: The column order of the release (v0.4.1): identity and the columns a browser
#: index reads together first (trizoddb reads them by name with range requests,
#: which merge for neighbouring columns), then the other scalars, the offsets,
#: and the large per-residue lists and structs last.
RELEASE_ORDER: tuple[str, ...] = (
    "id", "entry_id", "entity_name", "uniprot_ids", "split", "train_tier",
    "sequence_group",
    "ph", "ph_imputed", "temperature", "temperature_imputed",
    "temperature_placeholder", "ionic_strength", "ionic_strength_imputed",
    "pressure_bar", "physical_state", "sample_state_evidence",
    "membrane_mimetic", "membrane_mimetic_sample", "cosolvent_evidence",
    "exp_method_subtype",
    "n_entities", "n_copies", "multi_protein_assembly", "is_bound",
    "has_non_polymer", "has_nucleic", "has_metal", "has_metal_ion",
    "has_metal_cofactor", "has_other_ligand", "has_water",
    "has_conformational_isomer", "metal_comp_ids", "ligand_comp_ids",
    "ligand_names",
    "entity_id", "entity_assem_id", "st_id", "pool_tier", "cluster_repr",
    "label_tier_source", "test_component", "chezod117_overlap",
    "chezod1325_overlap", "chezod1174_overlap", "sequence_group_size",
    "design_class", "length", "n_scored", "total_bbshifts",
    "bbshift_positions_post", "bbshift_types_post", "uniprot_source",
    "uniprot_identity", "uniprot_coverage", "uniprot_positions",
    "pdb_ids", "citation_title", "citation_doi",
    *(off_sigma_col(a) for a in BACKBONE),
    *(lacs_off_ppm_col(a) for a in BACKBONE),
    *(total_off_ppm_col(a) for a in BACKBONE),
    "sequence", "gscores", "zscores", "k", "mask", "xrefs",
)  # fmt: skip
_BY_NAME = {c.name: c for c in COLUMNS}
if sorted(_BY_NAME) != sorted(RELEASE_ORDER) or len(set(RELEASE_ORDER)) != len(
    RELEASE_ORDER
):
    raise ValueError(
        "RELEASE_ORDER out of step with the column definitions: missing "
        f"{sorted(set(_BY_NAME) - set(RELEASE_ORDER))}, extra "
        f"{sorted(set(RELEASE_ORDER) - set(_BY_NAME))}"
    )
COLUMNS = [_BY_NAME[name] for name in RELEASE_ORDER]

#: ``scores.json`` keys carried into the Parquet, derived from ``COLUMNS`` so
#: the two can never disagree.
SCORES_JSON_SOURCES = frozenset(c.source for c in COLUMNS if c.origin == "scores")
#: ``detect_bound()`` keys carried into the Parquet.
COMPOSITION_SOURCES = frozenset(c.source for c in COLUMNS if c.origin == "composition")
#: ``scores.json`` keys deliberately NOT carried: ``--include-shifts`` adds one
#: column per backbone atom holding re-referenced shifts, while the deposit ships
#: every shift, raw and corrected, in ``trizod_shifts.parquet``. The release is
#: generated without that flag, so these keys are normally absent entirely.
SCORES_JSON_NOT_CARRIED = frozenset(BACKBONE + BB_EXTRA_ATOM_IDS) | {
    # constant in the release (NMR, in two spellings): the experimental-method
    # filter of the pipeline already selected it (v0.4.1 schema revision)
    "exp_method",
    # which offsets are estimates, not defaults: the shift table's
    # offset_source and NULL corrected values state it per row
    "bbshift_atoms",
    "lacs_fitted_atoms",
}

# --------------------------------------------------------------------------- #
# column dictionary
# --------------------------------------------------------------------------- #

NEVER_NULL = "never"
_POOL_NULL = "in no pool"
_COMP_NULL = "unclassified"
_NOT_READ = "entry not read; empty: none"
_NO_ALIGNMENT = "`uniprot_ids` empty or null, or built without a UniProt file"
_NO_FIELD = "record lacks it"
_NOT_DEPOSITED = "not deposited nor imputed"
#: Backbone atoms as the dictionary's header names them.
_ATOM_NAMES = {"C": "C carbonyl"}


def _leakage_short() -> str:
    """The leakage criterion in short (``describe_rule`` has every option)."""
    return (
        f"≥ {LEAKAGE_MIN_SEQ_ID * 100:g} % identity over "
        f"≥ {LEAKAGE_MIN_TEST_COV * 100:g} % of either chain, "
        f"≥ {LEAKAGE_MIN_BITS:g} bits"
    )


@dataclass(frozen=True)
class ColumnDoc:
    """What a column means and when it is null (or NaN)."""

    nullable: bool
    meaning: str
    null_rule: str


def _doc(
    meaning: str, null_rule: str = NEVER_NULL, nullable: bool | None = None
) -> ColumnDoc:
    """A :class:`ColumnDoc`, nullable unless ``null_rule`` is ``never``.
    ``nullable`` overrides that, e.g. for ``gscores``, whose rule names its NaN
    elements although the column itself is never null."""
    if nullable is None:
        nullable = null_rule != NEVER_NULL
    return ColumnDoc(nullable, meaning, null_rule)


def _lacs_meaning(atom: str) -> str:
    """What ``lacs_off_<atom>_ppm`` holds."""
    if atom == "HB":
        return "Always 0: LACS is not applied to HB"
    return "LACS offset applied, as fitted"


def _offset_docs() -> dict[str, ColumnDoc]:
    """The 21 offset columns; their shared rules (units, 0.0, the
    ``--max-offset`` null) are stated once in the dictionary's header."""
    docs = {}
    for a in BACKBONE:
        w = f"{REFINED_WEIGHTS[a]:g}"
        docs[off_sigma_col(a)] = _doc(
            f"Offset in σ = {w} ppm", "rejected by `--max-offset`"
        )
        docs[lacs_off_ppm_col(a)] = _doc(_lacs_meaning(a), _NO_FIELD)
        docs[total_off_ppm_col(a)] = _doc(
            f"`lacs_off_{a}_ppm + off_{a}_sigma × {w}`", f"as `off_{a}_sigma`"
        )
    return docs


def _overlap_docs() -> dict[str, ColumnDoc]:
    """The ``<set>_overlap`` flags, one per CheZOD set."""
    what = {
        "chezod117": "CheZOD117 (released chains + SETH's 117 originals)",
        "chezod1325": "CheZOD1325 (allseqs1325, ODiNPred's training set)",
        "chezod1174": "CheZOD1174 (SETH and ADOPT training set)",
    }
    return {
        co.overlap_column(name): _doc(
            f"Leakage criterion met against {what[name]}", "not computed"
        )
        for name in co.CHEZOD_SETS
    }


#: Meaning and null/NaN rule of every column in ``COLUMNS``, keyed by name.
#: ``tests/test_column_dictionary.py`` fails when a column lacks an entry, and
#: when ``docs/dataset/columns.md`` differs from :func:`column_dictionary_markdown`.
#: Rules shared by many columns are stated once in that function's header.
COLUMN_DOCS: dict[str, ColumnDoc] = {
    "id": _doc(
        "Chain ID `entryID_stID_entityAssemID_entityID`, unique; joins "
        "`trizod_shifts.parquet`"
    ),
    "entry_id": _doc("BMRB entry ID, a string (sort key: '10001' < '979')"),
    "entity_id": _doc("BMRB `_Entity.ID`"),
    "entity_assem_id": _doc("BMRB `_Entity_assembly.ID`"),
    "st_id": _doc("BMRB `_Assigned_chem_shift_list.ID` the labels come from"),
    "entity_name": _doc("`_Entity.Name`", "not named"),
    "sequence": _doc(
        "Sequence as scored: 20 standard residues + X, U, Z (metadata "
        "`sequence_alphabet`)"
    ),
    "length": _doc("Length of `sequence`"),
    "gscores": _doc(
        "G-score, 0–1, higher = more disordered: the label, to 4 decimals. "
        f"Ordered G < {ri.ORDERED_CUT:.2f}, disordered ≥ {ri.DISORDER_CUT:.2f}, "
        f"confidently disordered ≥ {ri.CONFIDENT_DISORDER_CUT:.2f} (metadata "
        "`cuts`); float64, so a value at a cut compares exactly",
        "NaN where not `mask`",
        nullable=False,
    ),
    "zscores": _doc(
        "CheZOD Z-score; unbounded, grows with k",
        "NaN where not `mask`",
        nullable=False,
    ),
    "k": _doc(
        "Backbone shifts behind the score (own + neighbours'); "
        f"k ≥ {ri.K_MIN_RELIABLE}: conventional reliability cut"
    ),
    "mask": _doc("Scored: G (and Z) finite. Mask on this, not on k"),
    "n_scored": _doc("`sum(mask)`"),
    "split": _doc("train / redundant / test_trizod / test_chezod117 / excluded"),
    "train_tier": _doc(
        "Strictest tier with the chain as training representative; tier T "
        "trains on `split == 'train'` with `train_tier` T or stricter",
        "not train",
    ),
    "pool_tier": _doc(
        "Strictest tier whose redundancy pool holds the chain",
        _POOL_NULL,
    ),
    "cluster_repr": _doc("Representative of its 50 %/80 % mmseqs cluster", _POOL_NULL),
    "exp_method_subtype": _doc(
        "`_Entry.Experimental_method_subtype`, e.g. SOLUTION", "not declared"
    ),
    "ph": _doc(
        "Sample pH; a pH* (meter) reading is used as is, a pD becomes "
        f"pD − {PD_TO_PH_STAR_OFFSET:g}. 7.0 imputed if absent, except at strict "
        "(`ph_imputed`)",
        f"{_NOT_DEPOSITED}, or out of range",
    ),
    "ph_imputed": _doc(
        "`ph` is the imputed 7.0, not a deposited value; false at strict, "
        "which imputes nothing (metadata `conditions_imputed_semantics`)",
        _NO_FIELD,
    ),
    "temperature": _doc(
        "K; 298 imputed if absent or a 273 K placeholder, except at strict "
        "(`temperature_imputed`)",
        _NOT_DEPOSITED,
    ),
    "temperature_imputed": _doc(
        "`temperature` is the imputed 298 K: not deposited, or a 273 K "
        "placeholder (every `temperature_placeholder` row); false at strict",
        _NO_FIELD,
    ),
    "ionic_strength": _doc(
        "M; 0.1 imputed if absent, except at strict (`ionic_strength_imputed`)",
        f"{_NOT_DEPOSITED}, or negative",
    ),
    "ionic_strength_imputed": _doc(
        "`ionic_strength` is the imputed 0.1 M: not deposited, or 0 without a "
        "unit; false at strict",
        _NO_FIELD,
    ),
    "total_bbshifts": _doc(
        "Backbone shifts deposited on the chain, termini excluded",
        "not mappable to `sequence`",
    ),
    "bbshift_positions_post": _doc(
        "Residues with a backbone shift used in the score", "not scored"
    ),
    "bbshift_types_post": _doc(
        "Backbone atom types used in the score (≤ 7)", "not scored"
    ),
    "citation_title": _doc(
        "Title of the entry citation (`_Citation.Class`), else of the first citation",
        "none",
    ),
    "citation_doi": _doc(
        "DOI of the entry citation (`_Citation.Class`), else of the first citation",
        "none",
    ),
    **_offset_docs(),
    "physical_state": _doc(
        "`_Entity_assembly.Physical_state`, lower-cased; tiers from tolerant up "
        "deny non-native states",
        "not deposited",
    ),
    "cosolvent_evidence": _doc(
        "Entry names a perturbing cosolvent (urea, guanidinium, TFE, DMSO, SDS, …)",
        _NO_FIELD,
    ),
    "sample_state_evidence": _doc(
        "solution / solid / unknown, from sample type, state and experiment names",
        _NO_FIELD,
    ),
    "membrane_mimetic": _doc(
        "';'-joined mimetic classes found, counted or not; descriptive: filter "
        "on `membrane_mimetic_sample` (metadata `membrane_mimetic_semantics`)",
        "none found",
    ),
    "n_entities": _doc(
        "Distinct `_Entity` records of the entry (homodimer = 1)", _COMP_NULL
    ),
    "has_non_polymer": _doc(
        "Entry has a non-polymer entity other than a terminal cap (ACE, NH2)",
        _COMP_NULL,
    ),
    "has_nucleic": _doc("Entry has a DNA/RNA entity", _COMP_NULL),
    "has_metal": _doc("Entry has a metal (ion or cofactor)", _COMP_NULL),
    "has_metal_ion": _doc("Entry has a free metal ion", _COMP_NULL),
    "has_metal_cofactor": _doc("Entry has a metal-containing cofactor", _COMP_NULL),
    "has_water": _doc("Entry lists a water entity (not a member)", _COMP_NULL),
    "has_other_ligand": _doc(
        "Entry has a saccharide or untyped ligand entity with a component ID "
        "(other ligands: `has_non_polymer`)",
        _COMP_NULL,
    ),
    "metal_comp_ids": _doc("Metal component IDs; empty = none", _COMP_NULL),
    "ligand_comp_ids": _doc("Ligand component IDs; empty = none", _COMP_NULL),
    "ligand_names": _doc("Ligand names; empty = none", _COMP_NULL),
    "multi_protein_assembly": _doc(
        "An assembly holds > 1 distinct entity, protein or not (water and terminal "
        "caps aside)",
        _COMP_NULL,
    ),
    "n_copies": _doc(
        "Lower bound on a polymer entity's copies, max over the entry (metadata "
        "`n_copies_semantics`)",
        f"{_COMP_NULL} or classifier error",
    ),
    "has_conformational_isomer": _doc(
        "An assembly row deposits `Conformational_isomer` yes; genuine "
        "oligomers set it too, so it does not lower `n_copies`",
        _COMP_NULL,
    ),
    "is_bound": _doc(
        "Entry has a non-polymer (metal, cofactor, ligand; a terminal cap is part "
        "of the chain) or nucleic-acid entity, or `multi_protein_assembly`; "
        "homo-oligomers are not bound; or set after review (known issue `is_bound_set_by_review`). "
        "In no training pool",
        _COMP_NULL,
    ),
    "pressure_bar": _doc(
        "Bar, from the deposited unit; '1 Pa' / '1.013 Pa' kept (≈ 1e-5 bar), "
        "900–1100 'bar' read as hPa (metadata `pressure_bar_semantics`)",
        "not recorded or unit unknown (passes as ambient)",
    ),
    "label_tier_source": _doc(
        "Tier whose record supplied labels and offsets (metadata `label_source`)"
    ),
    "xrefs": _doc("UniProt / PDB links (metadata `xrefs_semantics`)", _NOT_READ),
    "uniprot_ids": _doc(
        "The chain's own UniProt accessions: the first evidence tier "
        "(own-entity author, best sifts match, entry-level author in "
        "one-polypeptide entries, 100 %/100 % hits) with one whose sequence "
        f"matches (≥ {um.MIN_IDENTITY:g} % identity over ≥ "
        f"{um.MIN_COVERAGE:g} % of the chain or ≥ {um.MIN_ALIGNED} residues), "
        f"else sequence-search hits (≥ {um.SEARCH_MIN_IDENTITY:g} % over ≥ "
        f"{um.MIN_COVERAGE:g} %); metadata `xrefs_semantics`",
        _NOT_READ,
    ),
    "uniprot_source": _doc(
        "Evidence level of `uniprot_ids`: author / sifts / unspecified / "
        f"blast / {um.SEARCH_SOURCE} (a search hit)",
        "`uniprot_ids` empty or not read",
    ),
    "uniprot_identity": _doc(
        "Identity (%) of the chain to `uniprot_ids[0]`: identical residues "
        "over aligned pairs",
        _NO_ALIGNMENT,
    ),
    "uniprot_coverage": _doc(
        "Share (%) of the chain's residues aligned to `uniprot_ids[0]`",
        _NO_ALIGNMENT,
    ),
    "uniprot_positions": _doc(
        "Per residue: 1-based position in the canonical sequence of "
        "`uniprot_ids[0]` (metadata `uniprot_sequences`); null element: a tag, "
        "linker or insertion",
        _NO_ALIGNMENT,
    ),
    "pdb_ids": _doc(
        "PDB IDs of `exact`, `author` and BMRB tracking links (author: may be "
        "another construct, a complex or a homolog)",
        _NOT_READ,
    ),
    "membrane_mimetic_sample": _doc(
        "Class rule: the sample is a membrane mimetic (LPS counts; false if "
        "unreadable); excluded at moderate and strict (metadata "
        "`membrane_mimetic_sample_semantics`)",
        _NO_FIELD,
    ),
    "temperature_placeholder": _doc(
        "Exactly 273 K, no 0 °C stated: read as absent, scored at 298 K; "
        "excluded at strict",
        _NO_FIELD,
    ),
    **_overlap_docs(),
    "sequence_group": _doc(
        f"`{SEQUENCE_GROUP_PREFIX}` + {SEQUENCE_GROUP_HEX} hex of SHA-256 of the "
        "upper-case `sequence`: identical sequences, any split; stable across "
        "releases. Other constructs usually share `uniprot_ids`; their "
        "alignment: `uniprot_positions` (metadata `sequence_group_semantics`)"
    ),
    "sequence_group_size": _doc(
        "Chains in the `sequence_group`, all splits (1 = unique)"
    ),
    "design_class": _doc(
        "`de_novo` / `redesigned`, hand-curated (metadata `design_semantics`)",
        "not identified as designed",
    ),
    "test_component": _doc(
        "Homology component of a `test_trizod` chain under the leakage rule, "
        "named after its smallest member: resample components, not chains, for "
        "confidence intervals",
        "not test_trizod",
    ),
}


def arrow_type_doc(token: str) -> str:
    """The Arrow type of a column token, spelled out (``list<xref>`` -> its
    struct)."""
    if token == "list<xref>":
        fields = ", ".join(f"{n}: {t}" for n, t in xr.XREF_FIELDS)
        return f"list<struct<{fields}>>"
    return token


#: Topics of the column dictionary, in reading order. Every column is in exactly
#: one; a row's ``#`` is still its position in the Parquet.
COLUMN_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Identity and source",
        ("id", "entry_id", "entity_id", "entity_assem_id", "st_id", "entity_name",
         "citation_title", "citation_doi"),
    ),
    (
        "Sequence and labels",
        ("sequence", "length", "gscores", "zscores", "k", "mask", "n_scored"),
    ),
    (
        "Splits, tiers and test sets",
        ("split", "train_tier", "pool_tier", "cluster_repr",
         "label_tier_source", "test_component",
         *(f"{name}_overlap" for name in co.CHEZOD_SETS)),
    ),
    (
        "Conditions and sample state",
        ("exp_method_subtype", "ph", "ph_imputed", "temperature",
         "temperature_imputed", "temperature_placeholder", "ionic_strength",
         "ionic_strength_imputed", "pressure_bar",
         "physical_state", "cosolvent_evidence",
         "sample_state_evidence", "membrane_mimetic", "membrane_mimetic_sample"),
    ),
    (
        "Shift coverage",
        ("total_bbshifts", "bbshift_positions_post", "bbshift_types_post"),
    ),
    (
        "Re-referencing offsets (one per backbone atom and unit)",
        tuple(f(a) for f in (off_sigma_col, lacs_off_ppm_col, total_off_ppm_col)
              for a in BACKBONE),
    ),
    (
        "Assembly, ligands and binding",
        ("n_entities", "has_non_polymer", "has_nucleic", "has_metal",
         "has_metal_ion", "has_metal_cofactor", "has_water", "has_other_ligand",
         "metal_comp_ids", "ligand_comp_ids", "ligand_names",
         "multi_protein_assembly", "n_copies",
         "has_conformational_isomer", "is_bound"),
    ),
    (
        "Cross-references, replicates and design",
        ("xrefs", "uniprot_ids", "uniprot_source", "uniprot_identity",
         "uniprot_coverage", "uniprot_positions", "pdb_ids", "sequence_group",
         "sequence_group_size", "design_class"),
    ),
)  # fmt: skip


def column_dictionary_markdown() -> str:
    """The column dictionary (``docs/dataset/columns.md``), from ``COLUMNS``
    and ``COLUMN_DOCS``. Every Arrow field is declared nullable in the schema;
    the table's null cell starts with ``never`` exactly where the release
    holds no null (:func:`trizod.dataset.croissant.read_columns` reads it)."""
    missing = [c.name for c in COLUMNS if c.name not in COLUMN_DOCS]
    extra = sorted(set(COLUMN_DOCS) - {c.name for c in COLUMNS})
    if missing or extra:
        raise ValueError(f"COLUMN_DOCS out of step: missing {missing}, extra {extra}")
    atoms = ", ".join(_ATOM_NAMES.get(a, a) for a in BACKBONE)
    lines = [
        "# TriZOD dataset: column dictionary",
        "",
        "<!-- Generated by scripts/build_parquet_dataset.py "
        "--write-column-dictionary; do not edit. -->",
        "",
        f"`trizod_dataset.parquet`: one row per chain, {len(COLUMNS)} columns, "
        "grouped by topic (`#` = position in the Parquet).",
        "",
        "- Per-residue lists align 1:1 to `sequence`; `gscores` and `zscores` "
        "are NaN exactly where `mask` is false (k > 0 does not imply a score).",
        "- Null = not recorded, never a default; *never* = no null in this "
        "release. *Record* = the per-tier score record the row comes from "
        "(`label_tier_source`).",
        f"- Offsets per atom ({atoms}): `off_<atom>_sigma` in POTENCI σ units, "
        "`lacs_off_<atom>_ppm` in ppm (LACS: BMRB's MATLAB program, ported); "
        "subtract `total_off_<atom>_ppm` from a deposited shift to get the "
        "scored one. Never add the first two (metadata `offset_columns`).",
        f"- `*_overlap`: {_leakage_short()}. *metadata `key`* = full semantics in "
        "`pyarrow.parquet.read_schema(path).metadata`.",
    ]
    position = {col.name: i for i, col in enumerate(COLUMNS, 1)}
    grouped = [name for _, names in COLUMN_GROUPS for name in names]
    if sorted(grouped) != sorted(position) or len(set(grouped)) != len(grouped):
        raise ValueError(
            "COLUMN_GROUPS out of step: missing "
            f"{sorted(set(position) - set(grouped))}, extra "
            f"{sorted(set(grouped) - set(position))}"
        )
    by_name = {col.name: col for col in COLUMNS}
    for title, names in COLUMN_GROUPS:
        lines += [
            "",
            f"## {title}",
            "",
            "| # | Column | Arrow type | Meaning | Null / NaN |",
            "|--:|---|---|---|---|",
        ]
        for name in names:
            lines.append(_dictionary_row(position[name], by_name[name]))
    return "\n".join(lines) + "\n"


def _dictionary_row(i: int, col) -> str:
    """One row of the column dictionary."""
    doc = COLUMN_DOCS[col.name]
    if doc.nullable and doc.null_rule.startswith(NEVER_NULL):
        # croissant.read_columns reads "never..." as not nullable
        raise ValueError(f"{col.name}: a nullable column's rule says never")
    if not doc.nullable and doc.null_rule != NEVER_NULL:
        null = f"{NEVER_NULL}; {doc.null_rule}"
    else:
        null = doc.null_rule
    cells = [
        str(i),
        f"`{col.name}`",
        f"`{arrow_type_doc(col.arrow)}`",
        doc.meaning,
        null,
    ]
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


#: Pre-rename offset keys. A ``scores.json`` staged before the offset columns
#: were renamed for unit safety spells them ``off_CA`` / ``lacs_off_CA``; those
#: files must still build, and must produce the same numbers.
LEGACY_OFFSET_KEYS = frozenset(
    [legacy_off_col(a) for a in BACKBONE] + [legacy_lacs_off_col(a) for a in BACKBONE]
)


def normalize_offset_keys(record: dict) -> dict:
    """Return ``record`` with the offset block in the current spelling.

    Reads whichever spelling is present and writes ``off_<a>_sigma`` /
    ``lacs_off_<a>_ppm`` / ``total_off_<a>_ppm``. The sigma->ppm conversion is
    never done here: :func:`trizod.shifts.chain_offsets` defers to
    :func:`trizod.offsets.total_offset_ppm`, the single place it is written.
    """
    if not LEGACY_OFFSET_KEYS & set(record):
        return record
    offsets = chain_offsets(record)
    out = {k: v for k, v in record.items() if k not in LEGACY_OFFSET_KEYS}
    for atom in BACKBONE:
        out[off_sigma_col(atom)] = offsets.sigma[atom]
        out[lacs_off_ppm_col(atom)] = offsets.lacs_ppm[atom]
        out[total_off_ppm_col(atom)] = offsets.total_ppm[atom]
    return out


def load_tier_scores(in_bundle: Path) -> dict[str, dict[str, dict]]:
    """``tier -> {chain ID: record}`` for all four tiers' ``scores.json``.

    All four are required: falling back to the unfiltered record for a missing
    tier would silently re-introduce I-01. Every tier must also nest inside the
    unfiltered superset, which is what the rows are enumerated from.
    """
    scores: dict[str, dict[str, dict]] = {}
    for tier in TIER_ORDER:
        path = in_bundle / "scores" / tier / "scores.json"
        if not path.is_file():
            raise SystemExit(
                f"missing {path}: every tier's scores.json is needed, because a "
                f"chain's labels come from the tier that selected it ({tier} "
                "records are not interchangeable with the unfiltered ones)"
            )
        scores[tier] = {
            rec["ID"]: normalize_offset_keys(rec) for rec in read_jsonl(path)
        }
    for tier in TIER_ORDER[1:]:
        stray = sorted(set(scores[tier]) - set(scores["unfiltered"]))
        if stray:
            raise SystemExit(
                f"{len(stray)} {tier} chains are not in the unfiltered "
                f"scores.json, which must be the superset: {stray[:10]}"
            )
    return scores


def read_train_reps(in_bundle: Path) -> dict[str, set[str]]:
    """``tier -> training-representative IDs`` from ``train_<tier>_best.fasta``."""
    return {
        t: set(fasta_ids(in_bundle / "train" / t / f"train_{t}_best.fasta"))
        for t in TIER_ORDER
    }


def label_records(
    in_bundle: Path, reps: dict[str, set[str]] | None = None
) -> dict[str, tuple[str, dict]]:
    """``chain ID -> (label_tier_source, that tier's scores.json record)``.

    One entry per chain of the unfiltered superset, in its file order; the
    tier follows ``LABEL_SOURCE_RULE``. Both the main table and the shift table
    read a chain from here, so their labels and offsets are the same record.
    """
    scores = load_tier_scores(in_bundle)
    if reps is None:
        reps = read_train_reps(in_bundle)
    out: dict[str, tuple[str, dict]] = {}
    absent = []
    for rid in scores["unfiltered"]:
        tier = label_source_tier(rid, reps, scores)
        rec = scores[tier].get(rid)
        if rec is None:
            absent.append(f"{rid} ({tier})")
            continue
        out[rid] = (tier, rec)
    if absent:
        raise SystemExit(
            f"{len(absent)} training representatives are missing from their "
            f"train_tier's scores.json -- the bundle is inconsistent: {absent[:10]}"
        )
    return out


def arrow_schema(pa):
    """The Parquet schema, built from ``COLUMNS`` (needs an imported pyarrow)."""
    return pa.schema([(c.name, ARROW_TYPES[c.arrow](pa)) for c in COLUMNS])


def missing_accessions_path(out_path: Path) -> Path:
    """Where a build lists the accessions its UniProt file lacks."""
    return out_path.with_name(out_path.stem + ".uniprot_missing.txt")


def collect_columns(
    in_bundle: Path,
    composition_csv: Path | None = None,
    labelled: dict[str, tuple[str, dict]] | None = None,
    xrefs: dict[str, xr.EntryXrefs] | None = None,
    external: xs.ExternalSources | None = None,
    chezod_overlaps: dict[str, set[str]] | None = None,
    designed: dict[tuple[str, str], DesignedEntity] | None = None,
    uniprot: UniProtMapping | None = None,
) -> dict:
    """The columns of :func:`collect`, without the UniProt mapping's report."""
    cols, _ = collect(
        in_bundle,
        composition_csv,
        labelled,
        xrefs,
        external,
        chezod_overlaps,
        designed,
        uniprot,
    )
    return cols


def collect(
    in_bundle: Path,
    composition_csv: Path | None = None,
    labelled: dict[str, tuple[str, dict]] | None = None,
    xrefs: dict[str, xr.EntryXrefs] | None = None,
    external: xs.ExternalSources | None = None,
    chezod_overlaps: dict[str, set[str]] | None = None,
    designed: dict[tuple[str, str], DesignedEntity] | None = None,
    uniprot: UniProtMapping | None = None,
) -> tuple[dict, MappingReport | None]:
    """Assemble every ``COLUMNS`` entry into a name -> list-of-values dict;
    with ``uniprot``, also return the report of its run (else None).

    Pure Python, no pyarrow: the join/null behaviour is the part worth testing,
    and pyarrow is an optional extra. ``labelled`` is
    ``label_records(in_bundle)``, when already loaded. ``xrefs`` maps a BMRB
    entry ID to its parsed links (``trizod.bmrb.xrefs.load_xrefs``); None
    leaves every cross-reference column null. ``external`` adds the links of
    the dated sources (``trizod.bmrb.xref_sources``) to every chain whose
    entry was read. ``chezod_overlaps`` (``{set name: chain IDs}``, from
    ``trizod.dataset.chezod_overlap.chezod_overlaps``) fills the
    ``<set>_overlap`` flags; None leaves them null. ``designed`` is the
    curated design list (default: the committed ``load_designed()``).
    ``uniprot`` checks every chain's candidate accessions against their
    sequences and searches the chains without one (:class:`UniProtMapping`);
    None keeps the first tier unchecked and the alignment columns null.
    """
    if designed is None:
        designed = load_designed()
    reps = read_train_reps(in_bundle)
    if labelled is None:
        labelled = label_records(in_bundle, reps)
    print(f"loaded {len(labelled)} scored chains (unfiltered = superset)")
    pool = {
        t: read_cluster_map(in_bundle / "train" / t / "clusters_best.tsv")
        for t in TIER_ORDER
    }
    # unfiltered pool covers every pooled chain (pools nest); use it as canonical
    best_repr_map = pool["unfiltered"]

    test_chezod = set(fasta_ids(in_bundle / "test" / "CheZOD117_test_set.fasta"))
    test_trizod = set(fasta_ids(in_bundle / "test" / "TriZOD_test_set.fasta"))

    composition = _load_composition(composition_csv)

    if xrefs is None:
        print("  WARNING: --skip-xrefs — every cross-reference column will be null")

    # every row of the release, every split: the group is the release's own
    groups = sequence_groups([rec["seq"] for _, rec in labelled.values()])
    # the TriZOD test set's homology components (one all-vs-all search)
    test_component = testset_components(labelled, test_trizod - test_chezod)

    # every chain's links first: the UniProt mapping searches all chains at once
    links_of = _links_by_chain(labelled, xrefs, external)
    choices: dict[str, um.Choice] = {}
    report = None
    if uniprot is not None:
        choices, report = uniprot.choose_all(
            {
                rid: (labelled[rid][1]["seq"], entry_xrefs, links)
                for rid, (entry_xrefs, links) in links_of.items()
                if links is not None
            }
        )

    cols: dict[str, list] = {c.name: [] for c in COLUMNS}
    n_comp_hits = 0

    for rid, (source_tier, rec) in labelled.items():
        seq = rec["seq"]
        raw_g = rec.get("gscores") or []
        raw_z = rec.get("zscores") or []
        raw_k = rec.get("k") or []
        mask = [g is not None for g in raw_g]

        train_tier = strictest_tier(rid, reps)
        pool_tier = strictest_tier(rid, pool)
        split = _chain_split(rid, test_chezod, test_trizod, train_tier, pool_tier)

        entry_id = clean_str(rec.get("entryID"))
        entry_xrefs, chain_links = links_of[rid]
        choice = choices.get(rid)
        uniprot_ids = _chain_uniprot_ids(entry_xrefs, chain_links, choice)
        design = designed.get((entry_id, clean_str(rec.get("entityID"))))
        comp_row = composition.get(entry_id)
        n_comp_hits += comp_row is not None
        records = {
            "scores": rec,
            "composition": comp_row,
        }
        ctx = {
            "id": rid,
            "chezod": chezod_overlaps,
            "seq": seq,
            "g": [float(g) if g is not None else float("nan") for g in raw_g],
            "z": [float(z) if z is not None else float("nan") for z in raw_z],
            "k": [int(x) if x is not None else 0 for x in raw_k],
            "mask": mask,
            "split": split,
            "train_tier": train_tier,
            "pool_tier": pool_tier,
            "cluster_repr": best_repr_map.get(rid),
            "label_tier_source": source_tier,
            "xrefs": chain_links,
            "uniprot": uniprot_ids,
            "uniprot_mapping": None if choice is None else choice.mapping,
            "sequence_group": groups[seq],
            "design_class": None if design is None else design.design_class,
            "test_component": test_component.get(rid),
        }
        _append_row(cols, ctx, records)

    print(
        f"composition joined for {n_comp_hits}/{len(labelled)} chains; "
        f"test chains {sum(x == 'test_trizod' for x in cols['split'])}"
    )
    print(
        "designed chains:",
        dict(Counter(x for x in cols["design_class"] if x is not None)),
        f"(curated list: {len(designed)} entities)",
    )
    print(
        "labels by selecting tier (label_tier_source):",
        dict(Counter(cols["label_tier_source"])),
    )
    if xrefs is not None:
        print_xref_coverage(cols)
    if uniprot is not None:
        print_uniprot_positions(cols)
    return cols, report


def _load_composition(composition_csv: Path | None) -> dict[str, dict[str, str]]:
    """The composition cache by entry ID (:func:`read_composition_cache`), or
    empty without one; warns when the cache lacks a carried column."""
    composition = {}
    if composition_csv is not None:
        composition = read_composition_cache(composition_csv)
        print(f"loaded composition for {len(composition)} BMRB entries")
        missing_cols = COMPOSITION_SOURCES - set(next(iter(composition.values()), {}))
        if missing_cols:
            print(
                f"  WARNING: {composition_csv} predates "
                f"{sorted(missing_cols)} — those columns will be null. "
                "Re-run `trizod dataset build` to refresh it."
            )
    else:
        print("  WARNING: --skip-composition — every composition column will be null")
    return composition


def _links_by_chain(
    labelled: dict[str, tuple[str, dict]],
    xrefs: dict[str, xr.EntryXrefs] | None,
    external: xs.ExternalSources | None,
) -> dict[str, tuple[xr.EntryXrefs | None, list[xr.Xref] | None]]:
    """``chain ID -> (its entry's links, the chain's links)``; both None when
    the entry was not read (:func:`trizod.bmrb.xref_sources.chain_links`)."""
    links_of: dict[str, tuple[xr.EntryXrefs | None, list[xr.Xref] | None]] = {}
    for rid, (_, rec) in labelled.items():
        entry_id = clean_str(rec.get("entryID"))
        entry_xrefs = (xrefs or {}).get(entry_id)
        chain_links = None
        if entry_xrefs is not None:
            chain_links = xs.chain_links(
                entry_xrefs,
                clean_str(rec.get("entityID")),
                entry_id,
                rec["seq"],
                external,
            )
        links_of[rid] = (entry_xrefs, chain_links)
    return links_of


def _chain_split(
    rid: str,
    test_chezod: set[str],
    test_trizod: set[str],
    train_tier: str | None,
    pool_tier: str | None,
) -> str:
    """The ``split`` of chain ``rid``: a test set first (CheZOD117 before the
    TriZOD test set), else ``train`` for a training representative at any
    tier, ``redundant`` for a chain in a redundancy pool, else ``excluded``."""
    if rid in test_chezod:
        return "test_chezod117"
    if rid in test_trizod:
        return "test_trizod"
    if train_tier is not None:
        return "train"
    if pool_tier is not None:
        return "redundant"
    return "excluded"


def _chain_uniprot_ids(
    entry_xrefs: xr.EntryXrefs | None,
    chain_links: list[xr.Xref] | None,
    choice: um.Choice | None,
) -> tuple[list[str], str | None] | None:
    """``(uniprot_ids, uniprot_source)`` of a chain: the UniProt mapping's
    choice when it ran, else the first evidence tier unchecked; None when the
    entry was not read."""
    if chain_links is None:
        return None
    if choice is not None:
        return (choice.accessions, choice.source)
    return entry_xrefs.uniprot_ids(chain_links)


def _append_row(cols: dict[str, list], ctx: dict, records: dict) -> None:
    """Append one chain's value to every column of ``cols``: a derived column
    from the row context ``ctx``, any other from its ``origin`` record in
    ``records`` (``scores`` / ``composition``, None when absent)."""
    for col in COLUMNS:
        if col.derive is not None:
            cols[col.name].append(col.derive(ctx))
            continue
        # An absent upstream record yields null, never a default: "unknown"
        # and "measured negative" must stay distinguishable downstream.
        record = records[col.origin]
        cols[col.name].append(
            None if record is None else col.convert(record.get(col.source))
        )


def print_uniprot_positions(cols: dict) -> None:
    """Residues with a UniProt position, over all chains and over the chains
    with a UniProt accession."""
    lists = [p for p in cols["uniprot_positions"] if p is not None]
    mapped = sum(x is not None for p in lists for x in p)
    in_mapped = sum(len(p) for p in lists)
    total = sum(len(s) for s in cols["sequence"]) or 1
    print(
        f"  uniprot_positions: {mapped} residues mapped, {100 * mapped / total:.1f} % "
        f"of all, {100 * mapped / (in_mapped or 1):.1f} % of the chains with an "
        "accession"
    )


def testset_components(labelled: dict, test_ids: set[str]) -> dict[str, str]:
    """``id -> component`` of the TriZOD test chains under the leakage rule
    (:func:`trizod.dataset.residual_similarity.test_components`)."""
    from trizod.dataset import residual_similarity as rsim

    rows = [
        {"id": rid, "sequence": rec["seq"], "split": rsim.TEST_SPLIT}
        for rid, (_, rec) in labelled.items()
        if rid in test_ids
    ]
    comp = rsim.test_components(rows)
    print(
        f"test components: {comp['n']} over {len(rows)} test chains "
        f"({comp['singletons']} singletons, largest {comp['largest']})"
    )
    return comp["ids"]


def xref_coverage(cols: dict) -> dict:
    """Share of chains with each kind of link (the release coverage summary)."""
    n = len(cols["id"])
    read = [x for x in cols["xrefs"] if x is not None]

    def has(pred):
        return sum(any(pred(link) for link in links) for links in read)

    def uni(link):
        return link["db"] == xr.UNIPROT and link["accession"] is not None

    def pdb(link):
        return link["db"] == xr.PDB and link["accession"] is not None

    return {
        "chains": n,
        "chains_read": len(read),
        "uniprot_author": has(lambda x: uni(x) and x["source"] == "author"),
        "uniprot_sifts": has(lambda x: uni(x) and x["source"] == "sifts"),
        "uniprot_any": has(uni),
        "uniprot_ids": sum(bool(v) for v in cols["uniprot_ids"] if v is not None),
        "uniprot_ids_multiple": sum(
            len(v) > 1 for v in cols["uniprot_ids"] if v is not None
        ),
        "uniprot_source": dict(
            Counter(v for v in cols["uniprot_source"] if v is not None)
        ),
        "pdb_exact": has(lambda x: pdb(x) and x["source"] == "exact"),
        "pdb_exact_or_author": sum(bool(v) for v in cols["pdb_ids"] if v is not None),
        "pdb_any": has(pdb),
        "any_link": has(lambda x: uni(x) or pdb(x)),
    }


def print_xref_coverage(cols: dict) -> None:
    """:func:`xref_coverage`, as counts and shares of all chains."""
    cov = xref_coverage(cols)
    n = cov["chains"] or 1
    print(f"cross-references read for {cov['chains_read']}/{cov['chains']} chains")
    for key, value in cov.items():
        if isinstance(value, int) and key not in ("chains", "chains_read"):
            print(f"  {key:22s} {value:6d}  ({100 * value / n:5.1f} %)")
    print(f"  uniprot_ids by source: {cov['uniprot_source']}")


def _null_note(cols: dict, name: str) -> str:
    """How many rows of ``name`` are null in this build, in words."""
    n = sum(1 for v in cols[name] if v is None)
    if n == 0:
        return "Never null in this release"
    return f"Null on {n} rows, whose scores.json record lacks the field"


def _null_notes(cols: dict, names) -> str:
    """:func:`_null_note` of columns read from one scores.json record: one
    note when they agree, else one per column."""
    notes = [_null_note(cols, name) for name in names]
    if len(set(notes)) == 1:
        return notes[0]
    return "; ".join(f"{name}: {note}" for name, note in zip(names, notes))


#: The flags of the imputed conditions, in column order.
IMPUTED_FLAGS = ("ph_imputed", "temperature_imputed", "ionic_strength_imputed")
#: Table metadata of the three flags (the null note is added per build).
CONDITIONS_IMPUTED_DOC = (
    "ph_imputed / temperature_imputed / ionic_strength_imputed: true when ph, "
    "temperature or ionic_strength holds the default a tier imputes for a value "
    "the entry does not deposit: pH 7.0, 298 K, 0.1 M. Not deposited: absent "
    "from the sample condition list of the scored shift table, or a placeholder "
    "read as absent: a temperature of exactly 273 K with no 0 C stated "
    "(temperature_placeholder; every such row has temperature_imputed) or an "
    "ionic strength of 0 without a unit. False for a deposited value, also one "
    "equal to the default. The strict tier imputes nothing and excludes a chain "
    "missing a condition, so every row whose record is strict "
    "(label_tier_source) has all three false. A deposited value that is invalid "
    "(pH or temperature out of range, a negative ionic strength) is missing, "
    "not imputed, and no tier keeps the chain. "
)


def _commit_key(block: dict | None, missing: str) -> str:
    """A commit block as metadata, or ``not recorded: <missing>``."""
    if block is None or block.get("pipeline_version") is None:
        return f"not recorded: {missing}"
    return json.dumps(block, sort_keys=True)


def release_keys(
    version: str = ri.DATASET_VERSION,
    snapshot: dict | None = None,
    commit: dict | None = None,
    scoring: dict | None = None,
    chain: dict | None = None,
) -> dict[str, str]:
    """The release identity both Parquet files carry: version, licences, the
    commit that wrote the file (``code_commit``), the commit that scored the
    entries (``scoring``, :func:`~trizod.dataset.release_info.scoring_block`),
    the commit that ran the dataset chain into the bundle (``chain``,
    :func:`~trizod.dataset.release_info.chain_block`) and the BMRB snapshot.
    ``trizod dataset finalize`` compares the same keys. ``commit`` defaults to
    this checkout's."""
    if commit is None:
        commit = ri.code_commit()
    return {
        "dataset_version": version,
        "license": ri.LICENSE_STATEMENT,
        "data_license": ri.DATA_LICENSE,
        "code_license": ri.CODE_LICENSE,
        "code_commit": json.dumps(
            {
                **(commit or {"commit": "unknown", "dirty": None}),
                "pipeline_version": pipeline_version(),
                "repository": ri.REPOSITORY,
                "scope": "built this file from the package bundle "
                "(scripts/build_parquet_dataset.py)",
            },
            sort_keys=True,
        ),
        "scoring_commit": _commit_key(
            scoring,
            "the package bundle has no scoring stamp (bundles before v0.4.3) "
            "and no --scoring-commit was given",
        ),
        "dataset_chain_commit": _commit_key(
            chain, "the package bundle states no pipeline_version"
        ),
        "bmrb_snapshot": (
            json.dumps(snapshot, sort_keys=True)
            if snapshot is not None
            else "not recorded: no BMRB_SNAPSHOT.json in the snapshot directory"
        ),
    }


def table_metadata(
    cols: dict,
    row_group_size: int = ROW_GROUP_SIZE,
    xrefs: dict[str, xr.EntryXrefs] | None = None,
    xrefs_snapshot: str | None = None,
    external: xs.ExternalSources | None = None,
    *,
    version: str = ri.DATASET_VERSION,
    snapshot: dict | None = None,
    calibration: dict | None = None,
    commit: dict | None = None,
    scoring: dict | None = None,
    chain: dict | None = None,
    uniprot: MappingReport | None = None,
) -> dict[bytes, bytes]:
    """The Parquet key-value metadata for the collected ``cols``.

    Pure Python (no pyarrow), so every key is testable without the optional
    extra. ``snapshot`` is :func:`trizod.dataset.release_info.snapshot_block`
    of the BMRB snapshot, ``calibration`` :func:`~trizod.dataset.release_info.
    read_calibration` of a threshold-framework run, ``commit``
    :func:`~trizod.dataset.release_info.code_commit` of this checkout (default:
    looked up), ``scoring`` :func:`~trizod.dataset.release_info.
    scoring_block` of the commit that scored the entries and ``chain``
    :func:`~trizod.dataset.release_info.chain_block` of the commit that ran the
    dataset chain; ``uniprot`` the report of the UniProt mapping that ran
    (:class:`~trizod.dataset.uniprot_search.MappingReport`).
    A missing snapshot, calibration or commit is recorded as such, never left
    out silently.
    """
    test_set = ri.testset_block(cols["split"])
    metadata = {
        b"dataset": b"TriZOD",
        b"description": b"Per-residue protein-disorder labels from re-referenced BMRB NMR backbone chemical shifts. One row per scored chain; per-residue arrays aligned 1:1 to sequence.",
        b"tier_order_loose_to_strict": b"unfiltered,tolerant,moderate,strict",
        b"split_values": b"train,redundant,test_chezod117,test_trizod,excluded",
        b"mask_semantics": b"mask[i] is true iff residue i is scored, i.e. gscores[i] (and zscores[i]) is finite; they are NaN exactly where mask is false (999 in the UdonPred view and the deploy FASTA). A shift count k[i] > 0 does not imply a score: mask on mask, never on k",
        b"null_semantics": b"null means unknown/not recorded, never a default: an absent composition record leaves every composition column null; train_tier is null unless split is train; pool_tier and cluster_repr are null for a chain in no tier's pool, test_component for every row but test_trizod, and the <set>_overlap flags when the overlap was not computed. Per-row rules: the column dictionary",
        b"sequence_alphabet": b"sequence holds the 20 standard residues plus X (unknown or non-standard; also an internal non-letter of the deposited sequence), U (selenocysteine) and Z (Glx). A trailing non-letter of the deposited sequence (a translation-stop '*', a typed apostrophe) is no residue and is not part of the chain; the per-residue arrays are aligned 1:1 to sequence",
        b"chezod_overlap_semantics": (
            "chezod117_overlap / chezod1325_overlap / chezod1174_overlap: the "
            "chain's sequence meets the leakage criterion against at least one "
            "sequence of CheZOD117 (the released CheZOD117 chains plus the 117 "
            "original sequences SETH published), CheZOD1325 (allseqs1325) or "
            "CheZOD1174 (the SETH training set): "
            + describe_rule("either")
            + " (mmseqs2, no prefilter). Training and redundant rows never "
            "overlap CheZOD117 (a leakage target); use the CheZOD1325/CheZOD1174 "
            "flags to benchmark a predictor trained on those sets on its clean "
            "subset. Null when not computed"
        ).encode(),
        b"composition_join": (
            "composition columns ("
            + ", ".join(c.name for c in COLUMNS if c.origin == "composition")
            + ") are per BMRB ENTRY, joined on entry_id, from "
            "trizod.dataset.composition.detect_bound; n_entities counts distinct "
            "_Entity records, so a homodimer is 1 -- see n_copies for stoichiometry"
        ).encode(),
        b"composition_list_columns": b"metal_comp_ids, ligand_comp_ids and ligand_names are list<string>; an empty list is a measured absence, null is an unclassified entry",
        b"n_copies_semantics": b"conservative lower bound on copies of one entity in an assembly (magnetic-equivalence groups, then physical state, then conformer naming); null where the classifier errored",
        b"membrane_mimetic_semantics": b"';'-joined membrane-mimetic classes (trizod.bmrb.membrane: phospholipid, bicelle, nanodisc, liposome, LPS (lipopolysaccharide micelles and bilayers), membrane, SDS, DPC, DHPC, LMPG, LDAO, CHAPS, DDM, ...; 'unnamed mimetic' only from a reviewed override: an integral membrane protein measured by solution NMR whose deposition names no mimetic) recognised in the samples the scored shift table references -- among their components (a non-polymer one by the whole class table, one linked to a polymer entity only by an explicit mimetic name), in _Sample.Type, or as explicit mimetic words in _Sample.Details / Solvent_system / Name -- or set by the reviewed override table trizod/dataset/data/membrane_overrides.tsv; counted or not (a sub-CMC CHAPS is named), null when none. Descriptive; the moderate/strict filter reads membrane_mimetic_sample",
        b"membrane_mimetic_sample_semantics": b"true when the chain's sample is a membrane mimetic by the class rule: a component that is a bilayer lipid or assembly (phospholipid, bicelle, nanodisc, liposome, lipopolysaccharide (LPS) micelles and bilayers) or a dedicated micelle former (SDS, alkylphosphocholines, lysophospholipids, short-chain phosphocholines, LDAO, lauroyl sarcosine, CnEm) at any concentration, or an additive-class detergent (CHAPS, CHAPSO, octyl glucoside/maltoside, DM, DDM, Triton X-100, Tween-20) at or above its CMC in water or with no convertible concentration (digitonin always), CnEm/n-alkanol alignment media not counted; or a sample whose _Sample.Type (micelle, bicelle, liposome, membrane, nanodisc; not reverse micelle) or free text (Details, Solvent_system, Name) names an explicit mimetic, unless it serves only anisotropic (RDC alignment) experiments; or an entry/chain listed, after review of its raw file, in trizod/dataset/data/membrane_overrides.tsv (evidence outside the fields the rule reads, a detergent outside the class table, or an integral membrane protein measured by solution NMR whose deposition names no mimetic: class 'unnamed mimetic'); or not, when a reviewed 'aqueous' row of membrane_overrides.tsv clears the verdict (bicelle samples that serve only RDC experiments in entries without _Experiment.Sample_state, or a sample type naming a bicelle with no lipid deposited). Lipopolysaccharide (LPS) micelles and bilayers count as membrane mimetics. Excluded from the moderate and strict tiers. "
        + _null_note(cols, "membrane_mimetic_sample").encode(),
        b"conditions_imputed_semantics": (
            CONDITIONS_IMPUTED_DOC + _null_notes(cols, IMPUTED_FLAGS)
        ).encode(),
        b"temperature_placeholder_semantics": b"true when the deposited temperature was exactly 273 K (the text '273' or '273.0', unit K or none) with no statement of 0 C in the entry's own text, and was read as not deposited: temperature then holds the 298 K default and the strict tier excludes the chain. "
        + _null_note(cols, "temperature_placeholder").encode(),
        b"label_source": (
            LABEL_SOURCE_RULE + " (scores.json: the build-internal per-tier score "
            "file each row is read from; it is not shipped.)"
        ).encode(),
        b"pressure_bar_semantics": b"sample pressure in bar from the scored shift table's own sample condition list, converted from the deposited unit (bar, atm, Pa, kPa, MPa, hPa, mbar, mmHg, Torr, psi; 'ambient' = 1 atm; 900-1100 deposited as 'bar' is read as hPa, i.e. one atmosphere: known issue pressure_hpa_as_bar); a deposited '1 Pa' or '1.013 Pa' (almost certainly one atmosphere) is stored as deposited, about 1e-5 bar (known issue pressure_placeholder_pa; far below the cap, so no tier is affected); null when not recorded or the unit is missing/unknown. The tolerant, moderate and strict tiers exclude >= 400 bar; an unrecorded pressure passes as ambient (filter with pressure_bar >= 400 and treat null as ambient)",
        b"offset_columns": offset_columns_doc(unit_error_of(cols)).encode(),
        b"sort_order": sort_order_doc(
            row_group_size, straddling_entries(cols, row_group_size)
        ).encode(),
        b"xrefs_semantics": XREFS_DOC.encode(),
        b"sequence_group_semantics": SEQUENCE_GROUP_DOC.encode(),
        b"design_semantics": DESIGN_SEMANTICS.encode(),
        b"xrefs_snapshot": (
            (xrefs_snapshot or "unknown") if xrefs is not None else "not read"
        ).encode(),
        b"xref_sources": (
            json.dumps(external.provenance(), sort_keys=True)
            if external is not None
            else "none: NMR-STAR snapshot only"
        ).encode(),
        b"uniprot_sequences": (
            json.dumps(uniprot.sequences_record(), sort_keys=True)
            if uniprot is not None
            else "none: uniprot_ids is the first evidence tier, not checked "
            "against a sequence; uniprot_identity, uniprot_coverage and "
            "uniprot_positions are null"
        ).encode(),
        b"uniprot_search": (
            json.dumps(uniprot.search_record(), sort_keys=True)
            if uniprot is not None
            else "none: no sequence search"
        ).encode(),
    }
    release = {
        **release_keys(version, snapshot, commit, scoring, chain),
        "test_set": json.dumps(test_set, sort_keys=True),
        "cuts": json.dumps(ri.cut_block(), sort_keys=True),
        "cut_rule": ri.CUT_RULE,
        "k_reliability_note": ri.K_NOTE,
        "calibration": (
            json.dumps(calibration, sort_keys=True)
            if calibration is not None
            else "not recorded: built without --calibration"
        ),
        "column_dictionary": ri.COLUMN_DICTIONARY,
    }
    metadata.update({k.encode(): v.encode() for k, v in release.items()})
    return metadata


def build(
    in_bundle: Path,
    out_path: Path,
    composition_csv: Path | None = None,
    row_group_size: int = ROW_GROUP_SIZE,
    labelled: dict[str, tuple[str, dict]] | None = None,
    xrefs: dict[str, xr.EntryXrefs] | None = None,
    xrefs_snapshot: str | None = None,
    external: xs.ExternalSources | None = None,
    chezod_overlaps: dict[str, set[str]] | None = None,
    *,
    version: str = ri.DATASET_VERSION,
    snapshot: dict | None = None,
    calibration: dict | None = None,
    commit: dict | None = None,
    scoring: dict | None = None,
    chain: dict | None = None,
    uniprot: UniProtMapping | None = None,
) -> None:
    """Write the main table. ``scoring`` and ``chain`` default to the
    bundle's scoring stamp and its ``pipeline_version``. With ``uniprot``,
    the accessions its file lacks go to :func:`missing_accessions_path`."""
    if scoring is None:
        scoring = ri.scoring_block(ri.bundle_scoring_version(in_bundle))
    if chain is None:
        chain = ri.chain_block(ri.bundle_pipeline_version(in_bundle))
    cols, uniprot_report = collect(
        in_bundle,
        composition_csv,
        labelled,
        xrefs=xrefs,
        external=external,
        chezod_overlaps=chezod_overlaps,
        uniprot=uniprot,
    )
    # finalize refuses such a table; stop before writing it
    problem = design_class_problem(
        {"id": i, "sequence": seq, "design_class": d}
        for i, seq, d in zip(cols["id"], cols["sequence"], cols["design_class"])
    )
    if problem:
        raise SystemExit(problem)

    pa, pq = import_pyarrow()
    schema = arrow_schema(pa)
    table = pa.table({name: cols[name] for name in schema.names}, schema=schema)
    table = table.sort_by(SORT_KEYS)

    metadata = table_metadata(
        cols,
        row_group_size,
        xrefs,
        xrefs_snapshot,
        external,
        version=version,
        snapshot=snapshot,
        calibration=calibration,
        commit=commit,
        scoring=scoring,
        chain=chain,
        uniprot=uniprot_report,
    )
    table = table.replace_schema_metadata(metadata)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # promoted only when complete: an interrupted write must not replace an
    # earlier file with a broken one
    with atomic_write(out_path, "wb") as fh:
        pq.write_table(
            table,
            fh,
            compression="zstd",
            compression_level=19,
            row_group_size=row_group_size,
            write_statistics=True,
            sorting_columns=pq.SortingColumn.from_ordering(table.schema, SORT_KEYS),
        )
    if uniprot_report is not None:
        uniprot_report.write_missing(missing_accessions_path(out_path))
    else:  # an earlier build's list does not describe this file
        missing_accessions_path(out_path).unlink(missing_ok=True)
    print_build_summary(out_path, table, cols, row_group_size)


def print_build_summary(out_path: Path, table, cols: dict, row_group_size: int) -> None:
    """The written main table: size, shape, layout, split and tier counts and
    the largest sequence groups."""
    split_counts = Counter(cols["split"])
    tier_counts = Counter(t for t in cols["train_tier"] if t is not None)
    n_groups = math.ceil(table.num_rows / row_group_size)
    print(f"\nwrote {out_path}  ({out_path.stat().st_size / 1e6:.2f} MB)")
    print(f"rows: {table.num_rows}   columns: {table.num_columns}")
    sort_keys = ",".join(name for name, _ in SORT_KEYS)
    print(f"sorted by {sort_keys}; {n_groups} row groups of <= {row_group_size}")
    print("split counts:", dict(split_counts))
    print("train_tier counts (strictest):", dict(tier_counts))
    print_sequence_groups(cols)


def print_sequence_groups(cols: dict, top: int = 5) -> None:
    """Groups, groups of two or more chains, and the largest groups."""
    size = dict(zip(cols["sequence_group"], cols["sequence_group_size"]))
    name = {}
    for gid, entity in zip(cols["sequence_group"], cols["entity_name"]):
        name.setdefault(gid, entity)
    multi = [g for g, n in size.items() if n > 1]
    print(
        f"sequence groups: {len(size)}, {len(multi)} with >= 2 chains "
        f"({sum(size[g] for g in multi)} chains)"
    )
    for gid in sorted(size, key=lambda g: (-size[g], g))[:top]:
        print(f"  {gid}  {size[gid]:4d} chains  e.g. {name[gid]}")


def shift_release_metadata(
    stats, release: dict[str, str], unit_error: dict | None = None
) -> dict[str, str]:
    """Every table-metadata key a release shift table gets on top of the
    writer's: the current static text (:data:`trizod.shifts.PARQUET_METADATA`,
    so a restamp also refreshes it), the release identity ``release``
    (:func:`release_keys`), the counts of ``stats`` and the correction formula
    with the largest unit error of the release (``unit_error``,
    :func:`~trizod.shifts.correct.largest_unit_error`)."""
    static = {k.decode(): v.decode() for k, v in PARQUET_METADATA.items()}
    return {
        **static,
        **release,
        **stats.metadata(),
        "correction_formula": correction_formula(unit_error),
    }


def records_unit_error(labelled: dict, ids=None) -> dict | None:
    """:func:`~trizod.shifts.correct.largest_unit_error` over the selecting
    records of ``labelled`` (all chains, or those in ``ids``): the same records,
    so the same number, as the main table's ``offset_columns``."""
    keep = None if ids is None else set(ids)
    return largest_unit_error(
        (rid, chain_offsets(rec).sigma)
        for rid, (_, rec) in labelled.items()
        if keep is None or rid in keep
    )


def build_shifts(
    in_bundle: Path,
    out_path: Path,
    pkl_dir: Path,
    labelled: dict[str, tuple[str, dict]] | None = None,
    release: dict[str, str] | None = None,
    bmrb_dir: Path | None = None,
) -> None:
    """Write the chemical-shift table for the bundle's chains.

    Every assigned shift on a canonical residue of every released chain,
    backbone and side chain (shifts on non-canonical residues are excluded --
    see :func:`trizod.bmrb.bmrb.get_deposited_shifts`), with ``val_ppm`` as
    deposited and ``val_corrected_ppm`` beside it. Each chain's offsets come
    from the same record as its main-table row (:func:`label_records`, the
    ``label_tier_source`` tier), so an atom type the tolerant tier masked, and
    whose offset it therefore nulled, is not corrected here either: its rows
    get ``offset_source`` ``none`` and a NULL ``val_corrected_ppm``. Every
    chain of the main table is enumerated, and a chain without shift rows stops
    the build, so the two join on ``id`` with no orphans on either side.
    ``labelled`` is ``label_records(in_bundle)``, when already loaded.

    The record's ``bbshift_atoms`` and ``lacs_fitted_atoms`` tell an offset
    estimate of zero from a default. ``bmrb_dir`` is the snapshot an entry is
    parsed from when its pickle in ``pkl_dir`` is absent or stale.

    The table is streamed out with a fast codec while its counts accumulate
    (:class:`trizod.shifts.ShiftTableStats`), then restamped at zstd-19 into
    ``out_path`` with the release keys ``release`` (:func:`release_keys`;
    default: this checkout and the bundle's scoring and chain commits) and the
    counts, so no number in its metadata is typed by hand. Nothing is written
    to ``out_path`` unless every step succeeds.
    """
    if labelled is None:
        labelled = label_records(in_bundle)
    if release is None:
        release = release_keys(
            scoring=ri.scoring_block(ri.bundle_scoring_version(in_bundle)),
            chain=ri.chain_block(ri.bundle_pipeline_version(in_bundle)),
        )
    records = {rid: rec for rid, (_, rec) in labelled.items()}
    unmarked = sorted(
        rid
        for rid, rec in records.items()
        if "bbshift_atoms" not in rec or "lacs_fitted_atoms" not in rec
    )
    if unmarked:
        raise SystemExit(
            f"{len(unmarked)} scores records (e.g. {unmarked[:3]}) do not say which "
            "atoms the scorer kept and LACS fitted (bbshift_atoms, "
            "lacs_fitted_atoms): they were scored by older code; score again"
        )
    print(f"\nbuilding shift table for {len(records)} chains from {pkl_dir} ...")
    if not pkl_dir.is_dir():
        raise SystemExit(f"BMRB pickle cache not found: {pkl_dir}")
    # per-chain rejections (AA mismatch, unparsable Seq_ID) are expected in bulk
    # and would emit thousands of lines; the summary below counts them instead
    logging.getLogger("trizod.bmrb").setLevel(logging.CRITICAL)
    reference = load_mad_reference()
    missing = reference.missing_groups()
    if missing:
        raise SystemExit(
            f"far-outlier reference {reference.source!r} lacks {len(missing)} "
            f"residue x atom groups, e.g. {missing[:3]}: their shifts would be "
            "silently unassessed. Regenerate it with scripts/build_mad_reference.py."
        )
    print(f"far-outlier reference: {reference.source}")
    stats = ShiftTableStats()
    written = []

    def frames():
        chains = iter_shift_frames(list(records), pkl_dir, bmrb_dir, stats=stats)
        for cid, df in chains:
            written.append(cid)
            yield cid, annotate_mad(annotate_offsets(df, records[cid]), reference)

    level1 = out_path.with_name(out_path.name + ".level1")
    try:
        write_shift_parquet(
            frames(), level1, compression_level=1, mad_reference=reference, stats=stats
        )
        missing = sorted(set(records) - set(written))
        if missing:
            raise SystemExit(
                f"{len(missing)} released chains have no shift rows (their shift "
                f"table fails the sequence guard): {missing[:10]}"
            )
        restamp_shift_parquet(
            level1,
            shift_release_metadata(stats, release, records_unit_error(labelled)),
            out_path=out_path,
        )
    finally:
        level1.unlink(missing_ok=True)
    print_shift_counts(out_path, stats, len(records))


def print_shift_counts(path: Path, stats, n_chains_released: int) -> None:
    """The written shift table: its row and chain counts and the counts of
    ``stats`` (:class:`trizod.shifts.ShiftTableStats`)."""
    c = stats.counts()
    print(f"wrote {path}  ({path.stat().st_size / 1e6:.2f} MB)")
    print(f"rows: {c['rows']}   chains: {c['chains']} / {n_chains_released}")
    print(f"  backbone: {c['backbone_rows']}   side chain: {c['sidechain_rows']}")
    print(
        f"  corrected: {c['corrected_rows']}   raw only (NULL): "
        f"{c['rows'] - c['corrected_rows']}"
    )
    print("  offset_source:", c["offset_source"])
    print("  side-chain carbons:", c["sidechain_carbon"])
    far = c["far_outlier"]
    print(
        f"  far outliers: {far['flagged']} of {far['assessed']} assessed shifts "
        f"in {far['chains']} chains"
    )
    dup = c["duplicate_keys"]
    print(
        f"  repeated keys: {dup['same_value']} same value, "
        f"{dup['different_value']} two values"
    )
    nc = c["not_covered"]
    if isinstance(nc, dict):
        print(
            f"  not covered: {nc['values']} of {nc['deposited_values']} values "
            f"on {nc['comp_ids']} Comp_IDs in {nc['chains']} chains"
        )


def restamp_shifts(
    shifts_in: Path,
    out_path: Path,
    pkl_dir: Path | None,
    release: dict[str, str],
    labelled: dict[str, tuple[str, dict]] | None = None,
    bmrb_dir: Path | None = None,
) -> None:
    """Restamp an existing shift table's metadata (release keys, counts, the
    current static text) without rebuilding it: the counts come from the file
    itself, the excluded non-canonical values from the raw shifts of its
    chains in ``pkl_dir`` (counted as not read when None; ``bmrb_dir`` parses
    an entry whose pickle is absent or stale) and the largest unit error from
    the chains' records in ``labelled``. The data are checked unchanged
    (:func:`trizod.shifts.restamp_shift_parquet`).

    The current text must describe the file: a file whose columns carry other
    field metadata (written under other column definitions), or whose
    ``mad_z`` / ``is_far_outlier`` is not what the far-outlier rule gives with
    its embedded reference, is refused."""
    import pyarrow.parquet as pq

    from trizod.shifts.extract import iter_chains

    stale = field_metadata_mismatches(shifts_in)
    if stale:
        raise SystemExit(
            f"{shifts_in} was written under other column definitions ({stale}); "
            "rebuild it with --shifts-out instead of restamping"
        )
    reference = MadReference.from_metadata(pq.read_schema(shifts_in).metadata)
    stats = ShiftTableStats()
    ids = []
    off_rule = 0
    for cid, df in iter_file_frames(shifts_in):
        stats.add_frame(cid, df)
        off_rule += mad_mismatches(df, reference)
        ids.append(cid)
    print(f"read {stats.rows} rows over {stats.chains} chains from {shifts_in}")
    if off_rule:
        raise SystemExit(
            f"{off_rule} rows of {shifts_in} have a mad_z or is_far_outlier the "
            "current far-outlier rule does not give; rebuild with --shifts-out"
        )
    if pkl_dir is not None:
        if not pkl_dir.is_dir():
            raise SystemExit(f"BMRB pickle cache not found: {pkl_dir}")
        logging.getLogger("trizod.bmrb").setLevel(logging.CRITICAL)
        for cid, _seq, shifts in iter_chains(ids, pkl_dir, bmrb_dir):
            stats.add_raw(cid, shifts)
    unit_error = None if labelled is None else records_unit_error(labelled, ids)
    restamp_shift_parquet(
        shifts_in,
        shift_release_metadata(stats, release, unit_error),
        out_path=out_path,
    )
    print_shift_counts(out_path, stats, len(ids))


def snapshot_label(bmrb_dir: Path) -> str:
    """Name the snapshot the links were read from: the retrieval time recorded in
    its ``BMRB_SNAPSHOT.json`` when present, else the resolved directory."""
    meta = Path(bmrb_dir) / "BMRB_SNAPSHOT.json"
    try:
        retrieved = json.loads(meta.read_text()).get("retrieved")
    except (OSError, ValueError):
        retrieved = None
    resolved = Path(bmrb_dir).resolve().name
    return f"{resolved} (retrieved {retrieved})" if retrieved else resolved


def build_main_table(
    args: argparse.Namespace,
    labelled: dict[str, tuple[str, dict]],
    composition_csv: Path | None,
    snapshot: dict | None,
    scoring: dict,
    chain: dict,
) -> None:
    """Read the main table's inputs named by the command line ``args`` and
    write it (:func:`build`)."""
    xrefs, xrefs_snapshot, external = _read_cross_references(args, labelled)
    uniprot = _load_uniprot_mapping(args)
    leakage = ri.bundle_manifest(args.in_bundle).get("leakage", {})
    warn_mmseqs_version(leakage.get("mmseqs_version"))
    overlaps = _search_chezod_overlaps(args, labelled)
    calibration = _read_calibration(args)
    build(
        args.in_bundle,
        args.out,
        composition_csv,
        labelled=labelled,
        xrefs=xrefs,
        xrefs_snapshot=xrefs_snapshot,
        external=external,
        chezod_overlaps=overlaps,
        version=args.version,
        snapshot=snapshot,
        calibration=calibration,
        scoring=scoring,
        chain=chain,
        uniprot=uniprot,
    )


def _read_cross_references(
    args: argparse.Namespace, labelled: dict[str, tuple[str, dict]]
) -> tuple[dict[str, xr.EntryXrefs] | None, str | None, xs.ExternalSources | None]:
    """``(xrefs, xrefs_snapshot, external)``: the chains' entries' links read
    from ``--bmrb-dir`` and the name of that snapshot (both None with
    ``--skip-xrefs``), and the dated ``--xref-sources`` (None without)."""
    xrefs = xrefs_snapshot = None
    if not args.skip_xrefs:
        entry_ids = {clean_str(rec.get("entryID")) for _, rec in labelled.values()}
        print(f"reading cross-references for {len(entry_ids)} entries ...")
        xrefs = xr.load_xrefs(args.bmrb_dir, entry_ids)
        xrefs_snapshot = snapshot_label(args.bmrb_dir)
    external = None
    if xrefs is not None and args.xref_sources is not None:
        print(f"reading dated cross-reference sources from {args.xref_sources}")
        external = xs.ExternalSources.load_for(args.xref_sources, xrefs, entry_ids)
    return xrefs, xrefs_snapshot, external


def _load_uniprot_mapping(args: argparse.Namespace) -> UniProtMapping | None:
    """The UniProt mapping of ``--uniprot-source``, or None (with a warning)."""
    uniprot = None
    if args.uniprot_source is not None:
        print(f"reading the UniProt sequences from {args.uniprot_source}")
        uniprot = UniProtMapping.load(args.uniprot_source)
        print(
            f"  UniProt release {uniprot.seqs.manifest.get('release')}: "
            f"{len(uniprot.seqs.entries)} accessions"
        )
    else:
        print(
            "  WARNING: no --uniprot-source -- uniprot_ids is not checked "
            "against the sequences and the alignment columns are null"
        )
    return uniprot


def _search_chezod_overlaps(
    args: argparse.Namespace, labelled: dict[str, tuple[str, dict]]
) -> dict[str, set[str]] | None:
    """``{CheZOD set: chain IDs meeting the leakage criterion}``
    (:func:`trizod.dataset.chezod_overlap.chezod_overlaps`), or None with
    ``--skip-chezod-overlap``."""
    overlaps = None
    if args.skip_chezod_overlap:
        print("  WARNING: --skip-chezod-overlap — the overlap flags will be null")
    else:
        chains = {rid: rec["seq"] for rid, (_, rec) in labelled.items()}
        sets = co.load_chezod_sets(root=args.root)
        print(
            "searching CheZOD overlaps: "
            + ", ".join(f"{k} {len(v)}" for k, v in sets.items())
        )
        with tempfile.TemporaryDirectory(prefix="trizod_chezod_") as td:
            overlaps = co.chezod_overlaps(chains, sets, Path(td))
        for name, ids in overlaps.items():
            print(f"  {co.overlap_column(name)}: {len(ids)} chains")
    return overlaps


def _read_calibration(args: argparse.Namespace) -> dict | None:
    """The ``calibration`` metadata of ``--calibration``
    (:func:`trizod.dataset.release_info.read_calibration`), or None."""
    calibration = None
    if args.calibration is not None:
        fw_commit = (
            {"commit": args.calibration_commit, "dirty": None}
            if args.calibration_commit
            else None
        )
        calibration = ri.read_calibration(args.calibration, fw_commit)
        print(
            f"calibration: pi {calibration['prevalence']['value']} "
            f"{calibration['prevalence']['ci95']}, results.json "
            f"{calibration['results_json_sha256'][:12]}"
        )
    else:
        print("  WARNING: no --calibration -- the calibration metadata is empty")
    return calibration


def _parser() -> argparse.ArgumentParser:
    """The command line; the module docstring is its description."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--in-bundle",
        type=Path,
        default=None,
        help="package bundle written by `trizod dataset package` "
        "(trizod-dataset-<version>/)",
    )
    ap.add_argument("--out", type=Path, default=None, help="output .parquet path")
    ap.add_argument(
        "--composition-csv",
        type=Path,
        default=None,
        help=(
            "molecular-composition cache written by `trizod dataset build` "
            "(default: <work-dir>/final_dataset/" + COMPOSITION_CACHE_NAME + ")"
        ),
    )
    ap.add_argument(
        "--skip-composition",
        action="store_true",
        help="write the composition columns as all-null instead of joining them",
    )
    ap.add_argument(
        "--bmrb-dir",
        type=Path,
        default=paths.RAW_BMRB,
        help=(
            "BMRB NMR-STAR snapshot the UniProt/PDB cross-references are read "
            "from (default: data/raw/bmrb_entries)"
        ),
    )
    ap.add_argument(
        "--skip-xrefs",
        action="store_true",
        help="write the cross-reference columns as all-null instead of reading them",
    )
    ap.add_argument(
        "--xref-sources",
        type=Path,
        default=None,
        help=(
            "dated directory written by scripts/fetch_xref_sources.py (BMRB-PDB "
            "match list, wwPDB SEQRES, SIFTS); adds same-deposition PDB entries "
            "and per-chain SIFTS UniProt accessions. Without it the "
            "cross-references come from the NMR-STAR snapshot only"
        ),
    )
    ap.add_argument(
        "--uniprot-source",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "dated UniProt folder written by scripts/fetch_uniprot_sequences.py "
            "(e.g. data/external/uniprot/2026-12-02): checks every candidate "
            "accession against the chain's sequence, searches the chains without "
            "one (MMseqs2 on PATH, the release's 18-8cc5c), and fills "
            "uniprot_identity / uniprot_coverage / uniprot_positions. Without it "
            "uniprot_ids is the first evidence tier, unchecked, and the three are "
            "null"
        ),
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "repository root whose data/external holds the CheZOD sequence sets "
            "(default: auto-detected)"
        ),
    )
    ap.add_argument(
        "--skip-chezod-overlap",
        action="store_true",
        help="write the <set>_overlap columns as all-null instead of searching",
    )
    ap.add_argument(
        "--shifts-out",
        type=Path,
        default=None,
        help="also write the complete chemical-shift table here",
    )
    ap.add_argument(
        "--pkl-dir",
        type=Path,
        default=paths.PKL_DIR,
        help="BMRB pickle cache read by --shifts-out and --restamp-shifts "
        "(default: tmp/bmrb_entries)",
    )
    ap.add_argument(
        "--restamp-shifts",
        type=Path,
        default=None,
        metavar="SHIFTS_PARQUET",
        help="restamp an existing trizod_shifts.parquet instead of rebuilding it: "
        "release keys, counts (from the file; the excluded non-canonical values "
        "from --pkl-dir) and the current metadata text; written to --shifts-out "
        "(default: in place). The data are checked unchanged",
    )
    ap.add_argument(
        "--scoring-commit",
        default=None,
        help="commit (or trizod-<sha> pipeline_version) that scored the entries "
        "(default: the scoring stamp in the bundle MANIFEST); finalize must be "
        "given the same",
    )
    ap.add_argument(
        "--version",
        default=ri.DATASET_VERSION,
        help="dataset version written into the metadata (default: %(default)s)",
    )
    ap.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help=(
            "threshold-framework output directory (or its results.json): its "
            "prevalence, likelihood ratios at the cuts, per-split prevalence, "
            "SHA-256 and framework commit go into the `calibration` metadata key"
        ),
    )
    ap.add_argument(
        "--calibration-commit",
        default=None,
        help=(
            "commit of the threshold framework that produced --calibration "
            "(default: the last commit of " + ri.FRAMEWORK_PATH + " here)"
        ),
    )
    ap.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help=(
            "BMRB snapshot directory whose BMRB_SNAPSHOT.json identifies the "
            "snapshot in the metadata (default: --bmrb-dir)"
        ),
    )
    ap.add_argument(
        "--write-column-dictionary",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the column dictionary (Markdown) to PATH, e.g. "
        "docs/dataset/columns.md",
    )
    return ap


def main(argv=None) -> None:
    """Write the column dictionary, restamp a shift table, and build the main
    table and/or the shift table, as the command line asks."""
    ap = _parser()
    args = ap.parse_args(argv)
    if args.write_column_dictionary is not None:
        args.write_column_dictionary.write_text(column_dictionary_markdown())
        print(f"wrote {args.write_column_dictionary} ({len(COLUMNS)} columns)")
        if not (args.out or args.shifts_out or args.restamp_shifts):
            return
    if args.in_bundle is None:
        ap.error("--in-bundle is required to build")
    if not args.out and not args.shifts_out and not args.restamp_shifts:
        ap.error("nothing to do: pass --out, --shifts-out and/or --restamp-shifts")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    scoring = ri.scoring_block(
        args.scoring_commit or ri.bundle_scoring_version(args.in_bundle)
    )
    chain = ri.chain_block(ri.bundle_pipeline_version(args.in_bundle))
    print(f"scoring commit: {scoring['commit']} ({scoring['pipeline_version']})")
    print(f"dataset chain commit: {chain['commit']} ({chain['pipeline_version']})")
    snapshot = ri.snapshot_block(args.snapshot_dir or args.bmrb_dir)
    if snapshot is None:
        print(
            "  WARNING: no BMRB_SNAPSHOT.json in "
            f"{args.snapshot_dir or args.bmrb_dir} -- the bmrb_snapshot "
            "metadata will say 'not recorded'"
        )
    # parses an entry whose pickle is absent or stale (other parsing code)
    bmrb_dir = args.bmrb_dir if args.bmrb_dir.is_dir() else None
    # the four tiers' scores.json, loaded once for both tables and the restamp
    labelled = label_records(args.in_bundle)
    if args.restamp_shifts:
        restamp_shifts(
            args.restamp_shifts,
            args.shifts_out or args.restamp_shifts,
            args.pkl_dir,
            release_keys(args.version, snapshot, scoring=scoring, chain=chain),
            labelled,
            bmrb_dir,
        )
        if not args.out:
            return
    if args.out:
        composition_csv = _main_table_inputs(ap, args)
        # its cross-references, sources and UniProt file are freed on return,
        # before the shift table is built
        build_main_table(args, labelled, composition_csv, snapshot, scoring, chain)
    if args.shifts_out and not args.restamp_shifts:
        build_shifts(
            args.in_bundle,
            args.shifts_out,
            args.pkl_dir,
            labelled,
            release=release_keys(args.version, snapshot, scoring=scoring, chain=chain),
            bmrb_dir=bmrb_dir,
        )


def _main_table_inputs(
    ap: argparse.ArgumentParser, args: argparse.Namespace
) -> Path | None:
    """The composition cache the main table joins (None with
    ``--skip-composition``); stops with a usage error when it, the BMRB
    snapshot or the UniProt source the command line asks for is missing."""
    # The composition cache lives in the build work dir, not in the bundle
    # (package_release.py stages only the published artefacts). Missing it is
    # an error rather than a silent all-null block: these annotations are the
    # deliverable, and a Parquet that quietly lacks them looks identical.
    composition_csv = args.composition_csv
    if args.skip_composition:
        composition_csv = None
    elif composition_csv is None:
        composition_csv = resolve_dataset_paths().final_dataset / COMPOSITION_CACHE_NAME
    if composition_csv is not None and not composition_csv.is_file():
        ap.error(
            f"composition cache not found: {composition_csv}\n"
            "run `trizod dataset build` first, pass --composition-csv, or "
            "pass --skip-composition to accept null composition columns"
        )
    if not args.skip_xrefs and not args.bmrb_dir.is_dir():
        ap.error(
            f"BMRB snapshot not found: {args.bmrb_dir}\n"
            "pass --bmrb-dir, or --skip-xrefs to accept null cross-references"
        )
    if args.uniprot_source is not None:
        if args.skip_xrefs:
            ap.error(
                "--uniprot-source maps the chains' cross-references: drop --skip-xrefs"
            )
        if not (args.uniprot_source / us.MANIFEST).is_file():
            ap.error(
                f"no UniProt source in {args.uniprot_source} (no {us.MANIFEST}): "
                "pass the dated folder of scripts/fetch_uniprot_sequences.py"
            )
    return composition_csv


if __name__ == "__main__":
    main()

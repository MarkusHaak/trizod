#!/usr/bin/env python3
"""Assemble the TriZOD deposit: the files to upload, in one folder.

``trizod dataset finalize`` is the last step of a release. It takes the
release Parquet built by ``scripts/build_parquet_dataset.py`` (with
``--calibration``), the package bundle it was built from (``trizod dataset
package``), the shift table and the BMRB snapshot, and writes into ``--out``
exactly what is uploaded. Zenodo has no folders, so the tables and documents
are flat and the build record is packed into one archive::

    trizod_dataset.parquet          the canonical table (copied); the test sets
                                    are its rows split == test_trizod /
                                    test_chezod117, the resampling unit its
                                    column test_component
    trizod_shifts.parquet           the chemical-shift companion (copied)
    README.md, datasheet.md,        rendered from the docs/dataset/ templates
    CHANGELOG.md                    with the counts of this build
    columns.md                      the column dictionary
    known_issues.tsv                per-chain known issues of the released
                                    chains (chain_id, issue, evidence)
    LICENSE.md
    croissant.json                  MLCommons Croissant 1.0 + RAI 1.0: the
                                    uploaded files with SHA-256, the Parquet's
                                    columns, the splits
    SHA256SUMS                      ``sha256sum -c`` over every uploaded file
    trizod_provenance_v<version>.zip
                                    provenance/: MANIFEST.json (every file with
                                    SHA-256, bytes and counts; commits,
                                    snapshot and xref-source hashes, cuts,
                                    calibration, leakage rule),
                                    bmrb_files.sha256, class_balance.tsv,
                                    test_set/ (the pin record, the CheZOD117
                                    sequences as SETH published them),
                                    crosswalk/ (earlier test sets against this
                                    release), the test-set similarity audits,
                                    known_issues_inputs/ and, with
                                    --validation, VALIDATION.json/.md

The views one predictor trains on (UdonPred's JSONL, the SETH/ODiNPred-style
FASTA) are not part of the deposit: ``trizod dataset export-jsonl`` and
``trizod dataset deploy`` make them.

Three commits are recorded apart: the **scoring commit** scored the entries
(the scored tiers' ``SCORED_BY.json``, copied into the bundle MANIFEST as
``scoring``, or ``--scoring-commit``), the **dataset-chain commit** ran
``trizod dataset build`` to ``package`` (the bundle's ``pipeline_version``),
and the **build/finalize commit** built the Parquet and assembled the deposit.
``scripts/build_dataset.sh`` runs all of it from one commit. The scoring and
dataset-chain commits are checked against what the Parquet records (keys
``scoring_commit`` and ``dataset_chain_commit``); the build commit is read from
its ``code_commit``. No shipped file names a path of the machine it was
built on: paths are deposit-, bundle- or repo-relative, or a file name, and
finalize refuses to finish otherwise.

The deposit describes the release as it is: the CHANGELOG compares it with the
previous published version only, and ``known_issues.tsv`` lists properties of
the released chains, never changes against another build. Both are computed
(:mod:`trizod.dataset.known_issues`) from the release, the package bundle and,
when given, the build's BMRB pickle cache (``--pkl-dir``: pH* / pD, temperature
and pressure units), the construct-caveat and ionic-driver tables
(``--construct-caveats``, ``--ionic-drivers``) and the reviewed table
``docs/dataset/known_issues_reviewed.tsv``. A missing input is stated as not
assessed, never silently left out.

The step is deterministic: the same inputs and output path give byte-identical
files. The archive is byte-identical with the same zlib build; another zlib
version may deflate it differently, with the same members. Nothing is uploaded.

Usage
-----
    uv run --with pyarrow python -m trizod.dataset.finalize \\
        --parquet <trizod_dataset.parquet> --shifts <trizod_shifts.parquet> \\
        --bundle <work-dir>/release_bundle/trizod-dataset-<version> \\
        --bmrb-dir <data/raw/bmrb_entries_YYYY-MM-DD> --out <release dir> \\
        [--pkl-dir <the build's tmp/bmrb_entries>] \\
        [--construct-caveats <TSV>] [--ionic-drivers <TSV>] \\
        [--scoring-commit <sha>] [--calibration-input <calibrated Parquet>] \\
        [--crosswalk-root <checkout holding data/>] [--set NAME=SPEC ...] \\
        [--xref-sources <dir>] [--validation <VALIDATION.json>] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from trizod import paths as repo_paths
from trizod.dataset import class_balance as cb
from trizod.dataset import (
    construct_span,
    croissant,
    export_jsonl,
    testset_crosswalk,
)
from trizod.dataset import known_issues as ki
from trizod.dataset import mmseqs as mm
from trizod.dataset import release_info as ri
from trizod.dataset import residual_similarity as rsim
from trizod.dataset import shared_constructs as sc
from trizod.dataset.bound_overrides import BOUND_OVERRIDES_TSV
from trizod.dataset.designed import design_class_problem
from trizod.dataset.excluded import EXCLUDED_TSV
from trizod.dataset.export_jsonl import decoded_metadata, meta_json
from trizod.dataset.mmseqs import describe_rule
from trizod.dataset.tiers import TIER_ORDER, training_representatives
from trizod.io.fasta import count_fasta, read_fasta
from trizod.offsets import total_off_ppm_col

#: Docs templates (``docs/dataset/``) -> deposit file.
TEMPLATES = {
    "bundle-README.md": "README.md",
    "datasheet.md": "datasheet.md",
    "CHANGELOG.md": "CHANGELOG.md",
}
COLUMNS_DOC = "columns.md"
#: The human decisions of the final audit, rendered into the deposit's
#: VALIDATION.md beside VALIDATION.json.
VALIDATION_DECISIONS = "VALIDATION_decisions.md"
#: Release Parquet columns finalize reads.
_READ = (
    "id",
    "entry_id",
    "st_id",
    "entity_assem_id",
    "entity_id",
    "sequence",
    "split",
    "train_tier",
    "length",
    "gscores",
    "mask",
    "k",
    "temperature_placeholder",
    "cosolvent_evidence",
    "is_bound",
    "physical_state",
    "uniprot_ids",
    "uniprot_source",
    "xrefs",
    "test_component",
    "design_class",
)
#: What ``total_bytes`` of MANIFEST.json covers.
TOTAL_BYTES_COVERS = (
    "the files listed under files: every file of the deposit, archive members "
    "under their path in the archive, except MANIFEST.json itself and the "
    "files written after it (croissant.json, SHA256SUMS)"
)
#: Folders finalize packs into one archive each (Zenodo has no folders).
ARCHIVES = {ri.PROVENANCE_DIR: ri.PROVENANCE_ARCHIVE}
#: The bundle's test files that ship, in ``provenance/test_set/``: how the pin
#: resolved, and the CheZOD117 leakage targets as SETH published them.
TEST_SET_RECORD = ("TriZOD_test_set_labels.tsv", "CheZOD117_original_sequences.fasta")
#: Fixed member timestamp, so the same files give the same archive (byte for
#: byte with the same zlib build).
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z0-9_]+)\s*\}\}")
#: The maintainer note at the top of a template, dropped when rendering.
_TEMPLATE_NOTE = re.compile(r"<!-- Template:.*?-->\n*", re.DOTALL)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _copy(src: Path, dst: Path) -> None:
    """Copy the bytes of ``src`` to ``dst``, creating the parent folder."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _json(path: Path, obj) -> None:
    """Write ``obj`` as indented JSON with sorted keys."""
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _fmt(n) -> str:
    """A count as the documents print it, with thousands separators."""
    return f"{n:,}"


def render_template(text: str, values: dict[str, str], name: str = "template") -> str:
    """Fill every ``{{ name }}`` of ``text`` from ``values``; an unknown name is
    an error, so a template can never ship half-rendered."""
    text = _TEMPLATE_NOTE.sub("", text)
    unknown = sorted({m.group(1) for m in _PLACEHOLDER.finditer(text)} - set(values))
    if unknown:
        raise ValueError(f"{name}: no value for {unknown}")
    out = _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), text)
    if "{{" in out:
        raise ValueError(f"{name}: unrendered '{{{{' left after rendering")
    return out


# --------------------------------------------------------------------------- #
# the Parquet
# --------------------------------------------------------------------------- #


def read_parquet(path: Path) -> tuple[list[dict], dict[str, str], list[str]]:
    """Rows (``_READ`` columns), key-value metadata and column names."""
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    rows, meta = export_jsonl.read_release(
        path, columns=tuple(c for c in _READ if c in names)
    )
    return rows, meta, names


def summarise_rows(rows: list[dict], names: list[str]) -> dict:
    """Counts the docs and the MANIFEST state, all from the Parquet."""
    splits = Counter(r["split"] for r in rows)
    return {
        "rows": len(rows),
        "columns": len(names),
        "split_counts": dict(sorted(splits.items())),
        "train_reps": {t: len(training_representatives(rows, t)) for t in TIER_ORDER},
    }


# --------------------------------------------------------------------------- #
# the BMRB snapshot (B4)
# --------------------------------------------------------------------------- #

_ENTRY_DIR = re.compile(r"bmr(\d+)")


def snapshot_entry_files(bmrb_dir: Path) -> list[tuple[int, Path]]:
    """``(entry ID, path)`` of every ``bmr<ID>/bmr<ID>_3.str`` of a snapshot,
    sorted by numeric entry ID."""
    files = []
    for d in Path(bmrb_dir).iterdir():
        m = _ENTRY_DIR.fullmatch(d.name)
        if m and d.is_dir():
            f = d / f"{d.name}_3.str"
            if f.is_file():
                files.append((int(m.group(1)), f))
    return sorted(files)


def snapshot_files_table(files, out: Path) -> tuple[dict, dict[str, str]]:
    """Write ``sha256sum -c``-format hashes of the snapshot's entry files
    (:func:`snapshot_entry_files`; paths relative to the snapshot root); return
    their count and the table's own SHA-256, and each file's SHA-256 by entry
    ID."""

    def digest(item):
        return ri.sha256_file(item[1])

    with ThreadPoolExecutor(8) as ex:
        hashes = list(ex.map(digest, files))
    with out.open("w") as fh:
        for (eid, _), sha in zip(files, hashes):
            fh.write(f"{sha}  bmr{eid}/bmr{eid}_3.str\n")
    summary = {"n_files": len(files), "files_table_sha256": ri.sha256_file(out)}
    return summary, {str(eid): sha for (eid, _), sha in zip(files, hashes)}


# --------------------------------------------------------------------------- #
# MANIFEST (G35)
# --------------------------------------------------------------------------- #


def _count_lines(path: Path) -> int:
    """Number of non-blank lines of a file."""
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def far_outlier_counts(shifts: Path) -> dict:
    """The far-outlier counts of a shift table, from its ``counts`` metadata."""
    import pyarrow.parquet as pq

    meta = pq.read_schema(shifts).metadata or {}
    counts = json.loads(meta.get(b"counts", b"{}"))
    _check("far_outlier" in counts, f"{shifts} states no far-outlier counts")
    return counts["far_outlier"]


def file_entry(path: Path) -> dict:
    """SHA-256, size and the row / record / sequence count of one file."""
    entry = {"bytes": path.stat().st_size, "sha256": ri.sha256_file(path)}
    suffix = path.suffix
    if suffix == ".parquet":
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        entry["n_rows"] = pf.metadata.num_rows
        if "id" in pf.schema_arrow.names:
            ids = pq.read_table(path, columns=["id"]).column("id")
            entry["n_chains"] = pc.count_distinct(ids).as_py()
    elif suffix == ".fasta":
        entry["n_sequences"] = count_fasta(path)
    elif suffix == ".jsonl":
        entry["n_records"] = _count_lines(path)
    elif suffix == ".tsv":
        entry["n_rows"] = max(_count_lines(path) - 1, 0)
    elif suffix == ".sha256":
        entry["n_files"] = _count_lines(path)
    return entry


def pack(out: Path) -> dict[str, list[str]]:
    """Zip every folder of :data:`ARCHIVES` into its archive in ``out`` and
    remove the folder; returns ``{archive: members}``. Members are sorted, with
    fixed timestamps and modes, so the same files give the same members; the
    archive is byte-identical only with the same zlib build, since deflate
    output can differ between zlib versions."""
    packed = {}
    for folder, name in ARCHIVES.items():
        src = out / folder
        if not src.is_dir():
            continue
        members = sorted(p for p in src.rglob("*") if p.is_file())
        with zipfile.ZipFile(out / name, "w") as zf:
            for path in members:
                info = zipfile.ZipInfo(path.relative_to(out).as_posix(), _ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o644 << 16
                zf.writestr(info, path.read_bytes(), compresslevel=9)
        packed[name] = [p.relative_to(out).as_posix() for p in members]
        shutil.rmtree(src)
    return packed


def write_checksums(out: Path, skip=("SHA256SUMS",)) -> Path:
    """``SHA256SUMS`` (``sha256sum -c`` format) over every file under ``out``."""
    lines = []
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and rel not in skip:
            lines.append(f"{ri.sha256_file(p)}  {rel}")
    path = out / "SHA256SUMS"
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# no machine paths in the deposit (G35)
# --------------------------------------------------------------------------- #

#: A JSON string value that is an absolute path, optionally behind a set-spec
#: scheme (``fasta:``, ``parquet:``): the whole value, never a path inside prose.
_ABS_VALUE = re.compile(r"^(?P<scheme>[a-z]+:)?(?P<path>/(?!/)[^\s]+)$")
#: The start of a stray absolute path of a build machine (not inside a
#: relative path or a URL: no path character before it).
_MACHINE_PATH = re.compile(
    r"(?<![\w.~/-])/(?:Users|home|private/var|private/tmp|var/folders|tmp)/"
)
#: Suffixes of the deposit files :func:`machine_paths` reads as text ("": none).
_TEXT_SUFFIXES = (".json", ".md", ".tsv", ".cff", ".txt", "")


def _anchor_prefixes(anchors) -> list[tuple[str, str]]:
    """``(absolute directory + "/", label)`` of every anchor, deepest first."""
    out = []
    for a in anchors:
        d, label = a if isinstance(a, tuple) else (a, "")
        if d is not None:
            out.append((str(Path(d).resolve()).rstrip("/") + "/", label))
    return sorted(out, key=lambda x: len(x[0]), reverse=True)


def _portable(value: str, anchors) -> str:
    """``value`` with every absolute path relative to the deepest anchor that
    holds it (a whole-value path outside every anchor becomes its file name)."""
    prefixes = _anchor_prefixes(anchors)
    m = _ABS_VALUE.match(value)
    if m:
        deepest = [(Path(prefix), label) for prefix, label in prefixes]
        return (m.group("scheme") or "") + ri.portable_path(m.group("path"), deepest)
    # a path inside prose or an embedded JSON string: relative to its anchor
    for prefix, label in prefixes:
        value = value.replace(prefix, label)
    return value


def _scrub(obj, anchors):
    """``obj`` (parsed JSON) with every string made :func:`_portable`."""
    if isinstance(obj, dict):
        return {k: _scrub(v, anchors) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v, anchors) for v in obj]
    if isinstance(obj, str):
        return _portable(obj, anchors)
    return obj


def scrub_json_paths(path: Path, anchors) -> bool:
    """Rewrite every string value of a JSON file that is an absolute path as a
    path relative to the first of ``anchors`` holding it (the deposit, the
    package bundle, the data root, the checkout), else its file name. Returns
    whether the file changed. Used on files other modules write (the
    crosswalk, VALIDATION.json)."""
    text = path.read_text()
    data = json.loads(text)
    clean = _scrub(data, anchors)
    if clean == data:
        return False
    path.write_text(json.dumps(clean, indent=2) + "\n")
    return True


def machine_paths(out: Path, anchors) -> list[str]:
    """``file: path`` of every absolute path of this machine left in a text
    file of ``out`` or the key-value metadata of a Parquet there."""
    needles = sorted(
        {str(Path(a).resolve()) for a in anchors if a is not None} | {str(Path.home())},
        key=len,
        reverse=True,
    )
    hits = []
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out).as_posix()
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            meta = pq.read_schema(p).metadata or {}
            text = "\n".join(v.decode(errors="replace") for v in meta.values())
        elif p.suffix in _TEXT_SUFFIXES or p.name == "SHA256SUMS":
            text = p.read_text(errors="replace")
        else:
            continue
        hit = next((n for n in needles if n and n in text), None)
        if hit is None:
            m = _MACHINE_PATH.search(text)
            hit = m.group(0) if m else None
        if hit is not None:
            hits.append(f"{rel}: {hit}")
    return hits


# --------------------------------------------------------------------------- #
# documents
# --------------------------------------------------------------------------- #


def _calibration_set(calibration: dict | None) -> str:
    """The chains the cuts were calibrated on, in words."""
    if not calibration:
        return "not recorded (the Parquet was built without --calibration)"
    cs = calibration.get("calibration_set", {})
    if not cs.get("chains"):
        return "not recorded"
    return (
        f"the unbound, solution-state {cs.get('tier', '?')}-tier chains "
        f"without denaturant or cosolvent ({_fmt(cs['chains'])} chains)"
    )


def known_issues(
    rows: list[dict],
    root: Path,
    *,
    pkl_dir: Path | None = None,
    bmrb_dir: Path | None = None,
    construct_caveats: Path | None = None,
    reviewed: Path | None = None,
    ionic_drivers: Path | None = None,
    xref_sources: Path | None = None,
    extra_issues: list[tuple[str, str, str]] | None = None,
    excluded: Path | None = None,
    source_sha256: dict[str, str] | None = None,
    bound_overrides: Path | None = None,
) -> tuple[dict[str, str], list[tuple[str, str, str]], dict]:
    """The document values of the known issues, the rows of
    ``known_issues.tsv`` and a summary for MANIFEST (:mod:`known_issues`):
    properties of the released chains, never changes against another build.
    ``xref_sources`` measures the outside-span construct caveat at residue
    level (:mod:`trizod.dataset.construct_span`); ``extra_issues`` are rows
    computed elsewhere (the residual-similarity rows), counted with the
    rest; ``excluded`` is the exclusion table (default: the committed
    ``trizod/dataset/data/excluded_chains.tsv``); ``source_sha256`` the SHA-256
    of each snapshot file by entry ID, where hashed already; ``bound_overrides``
    the ``is_bound`` override table (default: the committed
    ``trizod/dataset/data/bound_overrides.tsv``)."""
    rows_by_id = {r["id"]: r for r in rows}
    issues: list[tuple[str, str, str]] = list(extra_issues or [])
    assessed = {}
    not_assessed = []
    issues += ki.temperature_placeholder_rows(rows)
    if pkl_dir is not None:
        cond_rows = ki.condition_issues(rows, pkl_dir, bmrb_dir, source_sha256)
        issues += cond_rows
        unread = {cid for cid, issue, _ in cond_rows if issue == "conditions_unread"}
        assessed["conditions"] = f"BmrbEntry pickles, {len(unread)} chains unread"
    else:
        not_assessed.append("pH* and pD readings, temperature and pressure units")
    if construct_caveats is not None:
        residue_counts = {}
        if xref_sources is not None:
            residue_counts["outside_uniprot_span_sifts"] = construct_span.outside_span(
                rows, xref_sources
            )
            assessed["construct_caveats_residue_level"] = (
                "outside_uniprot_span_sifts measured against the xref sources "
                f"{Path(xref_sources).name} (trizod.dataset.construct_span)"
            )
        else:
            not_assessed.append("residue-level UniProt span")
        caveats = ki.construct_caveats(construct_caveats, rows, residue_counts)
        issues += caveats["rows"]
        assessed["construct_caveats"] = Path(construct_caveats).name
        if caveats["dropped"]:
            assessed["construct_caveats_listed_without_labelled_residue"] = {
                cls: len(ids) for cls, ids in caveats["dropped"].items()
            }
    else:
        not_assessed.append("construct and sample caveats")
    reviewed_path = Path(reviewed) if reviewed is not None else root / ki.REVIEWED_TSV
    _check(reviewed_path.is_file(), f"no reviewed known-issue table {reviewed_path}")
    issues += ki.reviewed_issues(reviewed_path, rows_by_id)
    excluded_path = Path(excluded) if excluded is not None else EXCLUDED_TSV
    issues += ki.excluded_chains(excluded_path, rows_by_id)
    assessed["excluded_chains"] = excluded_path.name
    overrides_path = (
        Path(bound_overrides) if bound_overrides is not None else BOUND_OVERRIDES_TSV
    )
    issues += ki.bound_overrides(overrides_path, rows_by_id)
    assessed["bound_overrides"] = overrides_path.name
    issues += ki.chezod117_conditions(rows)
    if ionic_drivers is not None:
        issues += ki.ionic_drivers(ionic_drivers, rows_by_id)
        assessed["ionic_drivers"] = Path(ionic_drivers).name
    else:
        not_assessed.append("ionic strengths against the sample components")
    issues += ki.few_scored_training(rows)
    by_issue = dict(sorted(Counter(i for _, i, _ in set(issues)).items()))
    values = {
        "n_known_issues": _fmt(len(set(issues))),
        "not_assessed": (
            f"Not assessed for this deposit: {'; '.join(not_assessed)}."
            if not_assessed
            else ""
        ),
    }
    summary = {"file": "known_issues.tsv", "by_issue": by_issue, "inputs": assessed}
    return values, issues, summary


def read_construct_review(rows: list[dict], path: Path | None = None) -> dict:
    """The shared-construct review (default: the committed table), checked
    against the release (:func:`residual_similarity.shared_construct_issues`);
    read before the output folder is touched."""
    path = Path(path) if path else sc.REVIEW_TSV
    review = sc.read_review(path)
    return {
        "path": path,
        "review": review,
        **rsim.shared_construct_issues(review, rows),
    }


def residual_outputs(rows: list[dict], prov_out: Path, constructs: dict) -> dict:
    """What remains below the leakage rule (:mod:`residual_similarity`):
    checks the Parquet's ``test_component`` (the resampling unit) against a
    fresh search, and writes ``test_training_shared_accessions.tsv``,
    ``test_residual_similarity.tsv`` and ``shared_construct_review.tsv``
    (``constructs``: :func:`read_construct_review`) into ``prov_out``; returns
    the doc values, the known-issue rows and the MANIFEST block."""
    n_test = sum(1 for r in rows if r["split"] == "test_trizod")
    comp = rsim.test_components(rows)
    shipped = {r["id"]: r.get("test_component") for r in rows}
    _check(
        all(shipped.get(cid) == c for cid, c in comp["ids"].items())
        and sum(v is not None for v in shipped.values()) == len(comp["ids"]),
        "the Parquet's test_component disagrees with the homology components "
        "of its test chains: rebuild it with scripts/build_parquet_dataset.py",
    )
    acc = rsim.shared_accessions(rows)
    rsim.write_table(
        acc,
        rsim.SHARED_ACCESSION_COLUMNS,
        prov_out / "test_training_shared_accessions.tsv",
    )
    acc_summary = rsim.shared_accession_summary(
        acc, reviewed={(r["test_id"], r["training_id"]) for r in constructs["review"]}
    )
    _check(
        acc_summary["pairs_meeting_rule"] == 0,
        "a test x training pair sharing a UniProt accession meets the leakage "
        "rule: the release gate should have failed",
    )
    remote = rsim.remote_homologs(rows)
    closest = rsim.closest_training_chains(rows, remote=set(remote["best"]))
    rsim.write_table(
        closest["table"],
        rsim.SIMILARITY_COLUMNS,
        prov_out / Path(rsim.SIMILARITY_TABLE).name,
    )
    _copy(constructs["path"], prov_out / "shared_construct_review.tsv")
    values = {
        "n_remote_homolog_test": _fmt(len(remote["best"])),
        "test_components": rsim.components_text(comp, n_test),
        "shared_accessions": rsim.shared_accession_text(acc_summary),
        "shared_constructs": constructs["text"],
    }
    issue_rows = (
        rsim.shared_accession_rows(acc)
        + rsim.remote_homolog_rows(remote)
        + constructs["rows"]
    )
    manifest = {
        "test_components": {
            "column": "test_component",
            "rule": describe_rule("either"),
            "components": comp["n"],
            "singletons": comp["singletons"],
            "largest": comp["largest"],
        },
        "shared_accessions": acc_summary,
        "remote_homologs": {
            "issue": "remote_homolog_profile",
            "search": (
                f"mmseqs2 search, test chains as queries, --num-iterations "
                f"{rsim.PROFILE_ITERATIONS} -s 7.5 -a -e {rsim.PROFILE_EVALUE:g}, "
                "against the tolerant training representatives; a hit at > "
                f"{rsim.PROFILE_MIN_ID:g} % identity over >= "
                f"{rsim.PROFILE_MIN_COV * 100:g} % of either chain"
            ),
            "test_chains": len(remote["best"]),
            "test_chains_searched": remote["n_test"],
            "scored_residues_in_hit_chains": remote["hit_scored"],
            "scored_residues": remote["n_scored"],
        },
        "closest_training_chain": {
            "table": rsim.SIMILARITY_TABLE,
            **{
                k: closest["summary"][k]
                for k in (
                    "search",
                    "best_hit",
                    "test_chains",
                    "training_representatives",
                    "remote_homolog_chains",
                )
            },
            "test_chains_aligned": closest["summary"]["any_alignment"]["chains"],
            "best_identity_median": closest["summary"]["any_alignment"][
                "best_identity_median"
            ],
            "histogram_best_identity": closest["summary"]["any_alignment"][
                "histogram_best_identity"
            ],
            "closest_hit_meets": closest["summary"]["closest_hit_meets"],
        },
        "shared_constructs": {
            "file": "provenance/shared_construct_review.tsv",
            "criterion": (
                f"a test chain that, after tag stripping, shares an identical run "
                f"of >= {sc.RUN_MIN} residues with a training chain over >= "
                f"{sc.COVERAGE_MIN * 100:g} % of its scored residues is no valid "
                "test chain: the release is refused (the test set needs a new "
                "version)"
            ),
            **{
                k: v
                for k, v in constructs["summary"].items()
                if k in ("pairs", "test_chains", "failing")
            },
        },
    }
    return {"values": values, "rows": issue_rows, "manifest": manifest}


#: ``finalize`` option -> the file name its table ships under in
#: ``known_issues_inputs/`` (every input known_issues.tsv cites ships).
KNOWN_ISSUE_INPUTS = {
    "construct_caveats": "construct_caveats.tsv",
    "ionic_drivers": "ionic_drivers.tsv",
}


def ship_known_issue_inputs(out: Path, given: dict[str, Path | None]) -> dict:
    """Copy every per-chain table finalize was given into
    ``known_issues_inputs/``; returns ``{role: {"file", "source", "sha256"}}``."""
    shipped = {}
    for role, src in given.items():
        if src is None:
            continue
        dst = out / ki.INPUTS_DIR / KNOWN_ISSUE_INPUTS[role]
        _copy(Path(src), dst)
        shipped[role] = {
            "file": dst.relative_to(out).as_posix(),
            "source": Path(src).name,
            "sha256": ri.sha256_file(dst),
        }
    return shipped


def doc_values(
    meta: dict[str, str],
    summary: dict,
    bundle_manifest: dict,
    calibration: dict | None,
    shifts: dict,
    snapshot: dict | None,
    *,
    scoring: dict | None = None,
    chain: dict | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Every ``{{placeholder}}`` value of the docs templates, from this build."""
    test_set = meta_json(meta, "test_set") or {}
    commit = meta_json(meta, "code_commit") or {}
    scoring, chain = scoring or {}, chain or {}
    rule = bundle_manifest.get("leakage", {}).get("rule")
    split = summary["split_counts"]
    snap = snapshot or {}
    values = {
        "version": meta.get("dataset_version", "unknown"),
        "previous_version": ri.PREVIOUS_VERSION,
        "previous_version_date": ri.PREVIOUS_VERSION_DATE,
        "concept_doi": ri.CONCEPT_DOI,
        "repository": ri.REPOSITORY,
        "data_license": ri.DATA_LICENSE_NAME,
        "code_license": ri.CODE_LICENSE,
        "bmrb_acknowledgement": ri.BMRB_ACKNOWLEDGEMENT,
        "test_set_name": ri.TEST_SET_NAME,
        "test_set_short_name": ri.testset_short_name(split.get("test_trizod", 0)),
        "provenance_archive": ri.PROVENANCE_ARCHIVE,
        "test_set_label": test_set.get(
            "label", ri.testset_label(split.get("test_trizod", 0))
        ),
        "n_test": _fmt(split.get("test_trizod", 0)),
        "n_chezod117": _fmt(split.get("test_chezod117", 0)),
        "n_rows": _fmt(summary["rows"]),
        "n_columns": _fmt(summary["columns"]),
        "n_shifts": _fmt(shifts["n_rows"]),
        "cut_ordered": ri.cut_label(ri.ORDERED_CUT),
        "cut_disordered": ri.cut_label(ri.DISORDER_CUT),
        "cut_confident": ri.cut_label(ri.CONFIDENT_DISORDER_CUT),
        "calibration_set": _calibration_set(calibration),
        "code_commit": commit.get("commit", "unknown")
        + ("-dirty" if commit.get("dirty") else ""),
        "scoring_commit": (scoring.get("commit") or "not recorded")
        + ("-dirty" if scoring.get("dirty") else ""),
        "chain_commit": (chain.get("commit") or "not recorded")
        + ("-dirty" if chain.get("dirty") else ""),
        "snapshot_name": snap.get("name", "not recorded"),
        "snapshot_n_entries": (
            _fmt(snap["n_entries"]) if "n_entries" in snap else "not recorded"
        ),
        "snapshot_retrieved": snap.get("retrieved", "not recorded"),
        "leakage_rule": describe_rule(rule) if rule else "not recorded",
        "leakage_rule_short": (
            f"≥ {mm.LEAKAGE_MIN_SEQ_ID * 100:g} % identity over "
            f"≥ {mm.LEAKAGE_MIN_TEST_COV * 100:g} % of either chain "
            f"(≥ {mm.LEAKAGE_MIN_BITS:g} bits)"
        ),
    }
    values.update(extra or {})
    return values


def license_text(doi: str | None = None) -> str:
    """``LICENSE.md``. Credit is a citation of the record's DOI: ``doi``, the
    version DOI, when it is known; the deposit ships no ``CITATION.cff``."""
    cite = (
        f"cite this version's DOI, {doi}"
        if doi
        else "cite the version DOI shown on this record's Zenodo page"
    )
    return (
        f"# Licence\n\n"
        f"**Data** (every file of this deposit): {ri.DATA_LICENSE_NAME}, "
        f"{ri.DATA_LICENSE_URL}. You may share and adapt the data for any "
        f"purpose, provided you give appropriate credit ({cite}; the concept DOI "
        f"{ri.CONCEPT_DOI} names every version), link to the licence and "
        "indicate if changes were made.\n\n"
        f"**Code** that builds it: {ri.CODE_LICENSE}, {ri.REPOSITORY}.\n\n"
        f"**Source data.** {ri.BMRB_ACKNOWLEDGEMENT}\n"
    )


# --------------------------------------------------------------------------- #
# consistency checks
# --------------------------------------------------------------------------- #


def _check(cond: bool, msg: str) -> None:
    """Stop finalize with ``msg`` unless ``cond`` holds."""
    if not cond:
        raise SystemExit(f"finalize: {msg}")


def check_test_fastas(test_dir: Path, rows: list[dict]) -> None:
    """The bundle's test FASTAs list exactly the Parquet's test rows."""
    by_split: dict[str, set[str]] = {}
    for r in rows:
        by_split.setdefault(r["split"], set()).add(r["id"])
    for fasta, split in (
        ("TriZOD_test_set.fasta", "test_trizod"),
        ("CheZOD117_test_set.fasta", "test_chezod117"),
    ):
        path = test_dir / fasta
        ids = set(read_fasta(path)) if path.exists() else set()
        want = by_split.get(split, set())
        _check(
            ids == want,
            f"{path} lists {len(ids)} chains, the Parquet has {len(want)} "
            f"{split} rows ({len(ids ^ want)} differ, e.g. "
            f"{sorted(ids ^ want)[:5]}): the Parquet was not built from this bundle",
        )


def check_replaceable(out: Path, inputs, force: bool) -> None:
    """``out`` may be replaced: it is empty, or ``force`` is given, and it
    holds none of the ``inputs``."""
    inside = [
        str(p)
        for p in inputs
        if p is not None and Path(p).resolve().is_relative_to(out)
    ]
    _check(not inside, f"{out} holds inputs of this run: {inside}")
    _check(
        force or not out.exists() or not any(out.iterdir()),
        f"{out} is not empty (pass --force to replace it)",
    )


def check_commits(parquet: Path, meta: dict, scoring: dict, chain: dict) -> None:
    """The Parquet records the scoring and dataset-chain commits this deposit
    names (scripts/build_parquet_dataset.py writes both keys from the same
    sources): a deposit must not name commits other than those its tables
    were built from. A key the Parquet states as 'not recorded' names no
    commit; a key it lacks (``dataset_chain_commit`` before v0.4.3) is not
    checked."""
    for key, block, source in (
        (
            "scoring_commit",
            scoring,
            "--scoring-commit, else the bundle's scoring stamp",
        ),
        ("dataset_chain_commit", chain, "the bundle's pipeline_version"),
    ):
        if key not in meta:
            continue
        recorded = meta_json(meta, key) or {"commit": None, "pipeline_version": None}
        stated = recorded.get("pipeline_version") or recorded.get("commit") or "none"
        _check(
            ri.same_commit(recorded, block),
            f"{parquet} records {key} {stated}, the deposit would name "
            f"{block.get('pipeline_version') or 'none'} (from {source}): the "
            "Parquet was not built from this bundle, or pass the commit that "
            "scored it",
        )


def check_design_classes(rows: list[dict]) -> None:
    """Identical sequences carry one ``design_class`` (the curated list is per
    entity, so a designed peptide deposited again can be missed), apart from
    the chains of ``trizod/dataset/data/design_class_exceptions.tsv``."""
    problem = design_class_problem(rows)
    _check(problem is None, problem)


#: Metadata keys that the two tables of one release state alike.
SHARED_RELEASE_KEYS = (
    "dataset_version",
    "scoring_commit",
    "dataset_chain_commit",
    "bmrb_snapshot",
)


def check_shifts(shifts: Path, meta: dict[str, str], ids: set[str]) -> None:
    """The shift table belongs to the Parquet with metadata ``meta``: the same
    version, scoring commit and snapshot, and no chain outside ``ids``."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    stated = decoded_metadata(pq.read_schema(shifts))
    differ = [
        k for k in SHARED_RELEASE_KEYS if k in stated and stated[k] != meta.get(k)
    ]
    _check(not differ, f"{shifts} and the Parquet differ in {', '.join(differ)}")
    found = set(
        pc.unique(pq.read_table(shifts, columns=["id"]).column("id")).to_pylist()
    )
    unknown, absent = sorted(found - ids), sorted(ids - found)
    _check(
        not unknown,
        f"{shifts} holds {len(unknown)} chains the Parquet lacks, e.g. {unknown[:5]}",
    )
    _check(
        not absent,
        f"{shifts} lacks {len(absent)} chains of the Parquet, e.g. {absent[:5]}",
    )


def _offset_agrees(applied, stated) -> bool:
    """One shift-table row against the Parquet's offset of its chain. A null
    ``applied`` is a slot the scorer read no value of; the scorer then states
    0.0 (or null) for it."""

    def null(x):
        return x is None or x != x  # NaN

    if null(applied):
        return null(stated) or stated == 0.0
    return not null(stated) and abs(applied - stated) <= 1e-9


def check_shift_offsets(shifts: Path, parquet: Path) -> None:
    """The shift table subtracted the offsets the Parquet states: for every
    chain, the ``offset_applied_ppm`` of its backbone CA rows equals the
    Parquet's ``total_off_CA_ppm``. A null row (the scorer read no value of
    the slot, e.g. every value failed its error cut) agrees with a null or 0.0
    in the Parquet. One atom is enough to catch a shift table of another
    build. Skipped when either table lacks the column."""
    import pyarrow.parquet as pq

    col = total_off_ppm_col("CA")
    if "offset_applied_ppm" not in pq.read_schema(shifts).names:
        return
    if col not in pq.read_schema(parquet).names:
        return
    table = pq.read_table(parquet, columns=["id", col])
    want = dict(zip(table["id"].to_pylist(), table[col].to_pylist()))
    rows = pq.read_table(
        shifts,
        columns=["id", "offset_applied_ppm", "is_backbone"],
        filters=[("atom_id", "=", "CA")],
    )
    differ = sorted(
        {
            cid
            for cid, off, bb in zip(
                rows["id"].to_pylist(),
                rows["offset_applied_ppm"].to_pylist(),
                rows["is_backbone"].to_pylist(),
            )
            if bb and not _offset_agrees(off, want.get(cid))
        }
    )
    _check(
        not differ,
        f"{shifts}: the CA offset of {len(differ)} chains differs from the "
        f"Parquet's {col}, e.g. {differ[:5]}: the shift table is of another build",
    )


def _arrow_doc(t) -> str:
    """An Arrow type as the column dictionary writes it."""
    import pyarrow as pa

    if pa.types.is_list(t):
        return f"list<{_arrow_doc(t.value_type)}>"
    if pa.types.is_struct(t):
        fields = ", ".join(f"{f.name}: {_arrow_doc(f.type)}" for f in t)
        return f"struct<{fields}>"
    return {"float": "float32", "double": "float64"}.get(str(t), str(t))


def check_columns(columns_md: str, parquet: Path) -> None:
    """The column dictionary lists the Parquet's columns, in their order and
    with their Arrow types (``croissant.json`` is written from it)."""
    import pyarrow.parquet as pq

    have = [(f.name, _arrow_doc(f.type)) for f in pq.read_schema(parquet)]
    documented = [
        (c["name"], c["arrow_type"]) for c in croissant.read_columns(columns_md)
    ]
    differ = sorted({name for name, _ in set(have) ^ set(documented)})
    _check(
        have == documented,
        f"{COLUMNS_DOC} does not describe the columns of {parquet} (differing: "
        f"{differ[:10] or 'their order'}): build it with this checkout",
    )


#: Columns the release may drop after the calibration (v0.4.1 schema revision):
#: constant, derivable or build-internal, so no calibrated value depends on
#: them; the data of every other input column must stay identical.
CALIBRATION_DROPPED_COLUMNS = frozenset(
    {
        "exp_method",
        "quality",
        "label_tier",
        "high_pressure",
        "n_entity_assembly_rows",
        "is_designed",
    }
)
#: Release columns that may postdate the Parquet the threshold framework
#: calibrated on, none of which the framework reads: the same-sequence link (a
#: function of ``sequence`` alone), the designed-protein annotation (from the
#: hand-curated list ``trizod/dataset/data/designed_entities.tsv``) and the
#: test set's resampling unit. A release that adds them still carries the
#: calibrated data, which is checked on every column the input has.
CALIBRATION_NEUTRAL_COLUMNS = frozenset(
    {
        "sequence_group",
        "sequence_group_size",
        "design_class",
        "test_component",
    }
)


def parquet_columns(path: Path) -> list[str]:
    """Column names of a Parquet, in order."""
    import pyarrow.parquet as pq

    return pq.read_schema(path).names


def data_fingerprint(path: Path, columns: list[str] | None = None) -> str:
    """SHA-256 of a Parquet's data alone: every column (or ``columns``, in that
    order) and row serialised as one Arrow IPC batch, the key-value metadata
    dropped. Equal for two builds that differ only in metadata or row-group
    layout (NaN compares by its bits, which ``Table.equals`` would not)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns)
    if columns is not None:
        table = table.select(list(columns))
    table = table.replace_schema_metadata(None).combine_chunks()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def locate_calibration_input(recorded, explicit=None) -> Path | None:
    """The Parquet the threshold framework calibrated on: ``explicit``
    (``--calibration-input``), else the recorded path -- absolute (older
    builds), or relative to the data root (``$TRIZOD_DATA_ROOT``) or this
    checkout. None when it is not on this machine."""
    if explicit is not None:
        return Path(explicit)
    if not recorded:
        return None
    p = Path(recorded)
    candidates = (
        [p]
        if p.is_absolute()
        else [
            repo_paths.data_root() / p,
            repo_paths.repo_root() / p,
        ]
    )
    return next((c for c in candidates if c.is_file()), None)


def check_calibration_input(
    parquet: Path,
    calibration: dict | None,
    allow_mismatch: bool = False,
    input_path: Path | None = None,
) -> dict | None:
    """The threshold framework calibrates on the release Parquet before its
    metadata is stamped, so the final Parquet's bytes differ from the input it
    records. Check that their data are identical (every column of the input
    and every row; the key-value metadata ignored). The release may add only
    :data:`CALIBRATION_NEUTRAL_COLUMNS`, recorded as
    ``columns_added_after_calibration``, and drop only
    :data:`CALIBRATION_DROPPED_COLUMNS`, recorded as
    ``columns_removed_after_calibration``. ``data_identical`` is None when the
    input is not on this machine (pass ``input_path``, ``--calibration-input``)."""
    if not calibration:
        return None
    recorded = calibration.get("input_parquet")
    src = locate_calibration_input(recorded, input_path)
    out = {
        "input_parquet": recorded,
        "data_identical": None,
        "columns_added_after_calibration": None,
        "columns_removed_after_calibration": None,
    }
    if src is None or not src.is_file():
        print(
            f"  note: calibration input {recorded} not found (pass "
            "--calibration-input) -- data identity not checked"
        )
        return out
    release_cols, input_cols = parquet_columns(parquet), parquet_columns(src)
    added = [c for c in release_cols if c not in input_cols]
    undeclared = [c for c in added if c not in CALIBRATION_NEUTRAL_COLUMNS]
    removed = [c for c in input_cols if c not in release_cols]
    lacking = [c for c in removed if c not in CALIBRATION_DROPPED_COLUMNS]
    shared = [c for c in input_cols if c in release_cols]
    out["columns_added_after_calibration"] = added
    out["columns_removed_after_calibration"] = removed
    out["data_identical"] = (
        not undeclared
        and not lacking
        and data_fingerprint(parquet, shared) == data_fingerprint(src, shared)
    )
    detail = ""
    if undeclared:
        detail += (
            f"; it adds {undeclared}, and only "
            f"{sorted(CALIBRATION_NEUTRAL_COLUMNS)} may be added after the calibration"
        )
    if lacking:
        detail += f"; it lacks the input's {lacking}"
    _check(
        out["data_identical"] or allow_mismatch,
        f"the calibration was computed on {src}, whose data differ from "
        f"{parquet}{detail}: rebuild the Parquet with the inputs of the calibrated "
        "build, or pass --allow-calibration-mismatch for a dry run",
    )
    return out


#: The placeholder CITATION.cff carries until the Zenodo draft reserves the
#: version DOI.
DOI_PLACEHOLDER = "RESERVE-AT-DRAFT"
_CFF_DOI = re.compile(
    r"-\s*type:\s*doi\s*\n\s*value:\s*(?P<doi>\S+)\s*\n\s*description:\s*"
    r"\"?(?P<desc>[^\n\"]*)"
)


def version_doi(cff_text: str, version: str) -> str | None:
    """The version DOI ``CITATION.cff`` lists for ``version``; None while it is
    the placeholder or absent."""
    for m in _CFF_DOI.finditer(cff_text):
        if f"v{version}" in m.group("desc").split():
            doi = m.group("doi")
            return None if DOI_PLACEHOLDER in doi else doi
    return None


def check_repo_metadata(version: str, root: Path) -> None:
    """``CITATION.cff``, ``.zenodo.json`` and ``pyproject.toml`` state the
    release's version and the data licence (G36)."""
    cff = (root / "CITATION.cff").read_text()
    _check(f'version: "{version}"' in cff, f"CITATION.cff does not state {version}")
    _check(
        f"license: {ri.DATA_LICENSE}" in cff,
        f"CITATION.cff does not state the data licence {ri.DATA_LICENSE}",
    )
    zen = json.loads((root / ".zenodo.json").read_text())
    _check(zen.get("version") == version, f".zenodo.json version != {version}")
    _check(
        str(zen.get("license", "")).lower() == ri.DATA_LICENSE.lower(),
        f".zenodo.json licence != {ri.DATA_LICENSE}",
    )
    pyproject = (root / "pyproject.toml").read_text()
    _check(f'version = "{version}"' in pyproject, f"pyproject.toml != {version}")


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #


def _check_parquet_metadata(
    parquet: Path, meta: dict[str, str], allow_uncalibrated: bool, allow_unmapped: bool
) -> tuple[str, dict | None]:
    """The Parquet's ``dataset_version`` and ``calibration``. A Parquet
    without a version is refused, as is one without a calibration or a UniProt
    mapping unless the dry-run flag allows it."""
    version = meta.get("dataset_version")
    _check(
        version is not None,
        f"{parquet} has no dataset_version metadata: rebuild it with "
        "scripts/build_parquet_dataset.py from this checkout",
    )
    calibration = meta_json(meta, "calibration")
    _check(
        calibration is not None or allow_uncalibrated,
        f"{parquet} carries no calibration (build it with --calibration "
        "<framework dir>), or pass --allow-uncalibrated for a dry run",
    )
    _check(
        meta_json(meta, "uniprot_sequences") is not None or allow_unmapped,
        f"{parquet} carries no UniProt mapping (build it with --uniprot-source "
        "<dated UniProt folder>), or pass --allow-unmapped for a dry run",
    )
    return version, calibration


def _deposit_doi(version: str, root: Path) -> str | None:
    """The version DOI ``CITATION.cff`` of ``root`` lists (:func:`version_doi`);
    None, with a warning, while the Zenodo draft has not reserved it."""
    doi = version_doi((root / "CITATION.cff").read_text(), version)
    if doi is None:
        print(
            f"  WARNING: CITATION.cff lists no version DOI for v{version} (still "
            f"{DOI_PLACEHOLDER}): reserve it on the Zenodo draft "
            "(scripts/release/zenodo_draft.py new-version), write it into "
            "CITATION.cff, and re-run finalize; LICENSE.md, croissant.json and "
            "MANIFEST.json then name it"
        )
    return doi


def _check_training_reps(tiers: dict, summary: dict) -> None:
    """Every tier has as many training representatives in the Parquet
    (:func:`summarise_rows`) as the bundle MANIFEST's ``tiers`` records."""
    for t in TIER_ORDER:
        n = tiers.get(t, {}).get("training_reps")
        _check(
            n is None or n == summary["train_reps"][t],
            f"{t}: {n} training representatives in the bundle MANIFEST, "
            f"{summary['train_reps'][t]} in the Parquet",
        )


def _copy_test_set_record(bundle: Path, prov_out: Path) -> None:
    """Copy the bundle's :data:`TEST_SET_RECORD` files it holds into
    ``provenance/test_set/``."""
    for name in TEST_SET_RECORD:
        if (bundle / "test" / name).exists():
            _copy(bundle / "test" / name, prov_out / "test_set" / name)


def _ship_validation(validation: Path | None, prov_out: Path, anchors) -> dict | None:
    """Copy the final audit's ``VALIDATION.json`` into the provenance folder,
    its machine paths made relative (:func:`scrub_json_paths`); returns its
    MANIFEST entry, None without ``validation``."""
    validation_entry = None
    if validation is not None:
        _copy(Path(validation), prov_out / "VALIDATION.json")
        validation_entry = {
            "file": f"{ri.PROVENANCE_DIR}/VALIDATION.json",
            "source_sha256": ri.sha256_file(validation),
            "paths_rewritten": scrub_json_paths(prov_out / "VALIDATION.json", anchors),
            "decisions": f"{ri.PROVENANCE_DIR}/VALIDATION.md",
        }
    return validation_entry


def _write_documents(
    docs: Path,
    out: Path,
    prov_out: Path,
    values: dict[str, str],
    columns: str,
    doi: str | None,
    *,
    decisions: bool,
) -> None:
    """Write the rendered :data:`TEMPLATES`, the column dictionary and
    ``LICENSE.md`` into ``out``; with ``decisions`` (a validation was given)
    also ``VALIDATION.md`` into the provenance folder."""
    for template, name in TEMPLATES.items():
        text = (docs / template).read_text()
        (out / name).write_text(render_template(text, values, template))
    if decisions:
        text = (docs / VALIDATION_DECISIONS).read_text()
        (prov_out / "VALIDATION.md").write_text(
            render_template(text, values, VALIDATION_DECISIONS)
        )
    (out / COLUMNS_DOC).write_text(columns)
    (out / "LICENSE.md").write_text(license_text(doi))


def _threshold_protocol(
    calibration: dict | None, calibration_input: dict | None
) -> dict | None:
    """The MANIFEST's ``threshold_protocol``: the framework run behind the
    cuts and whether its input holds the release's data
    (:func:`check_calibration_input`); None without a calibration."""
    return (
        {
            "framework": calibration.get("framework"),
            "framework_commit": calibration.get("framework_commit"),
            "results_json_sha256": calibration.get("results_json_sha256"),
            "input_parquet_sha256": calibration.get("input_parquet_sha256"),
            "input_data_identical_to_release": (calibration_input or {}).get(
                "data_identical"
            ),
            "columns_added_after_calibration": (calibration_input or {}).get(
                "columns_added_after_calibration"
            ),
            "columns_removed_after_calibration": (calibration_input or {}).get(
                "columns_removed_after_calibration"
            ),
            "cuts": list(ri.CUTS),
            "rule": calibration.get("rule"),
        }
        if calibration
        else None
    )


def _seal(out: Path, final: Path, *, version: str, doi: str | None, root: Path) -> None:
    """Pack the archives, write and check ``croissant.json``, write
    ``SHA256SUMS``, then move the complete deposit ``out`` to ``final``."""
    pack(out)
    croissant_path = croissant.write(out, version=version, doi=doi, root=root)
    problems = croissant.check(croissant_path)
    _check(not problems, f"croissant.json does not match the deposit: {problems[:5]}")
    write_checksums(out)
    if final.exists():
        shutil.rmtree(final)
    out.rename(final)


def assemble(
    parquet: Path,
    bundle: Path,
    out: Path,
    *,
    shifts: Path,
    bmrb_dir: Path,
    crosswalk_specs: list[tuple[str, str, str]] | None = None,
    crosswalk_root: Path | None = None,
    validation: Path | None = None,
    root: Path | None = None,
    allow_uncalibrated: bool = False,
    allow_calibration_mismatch: bool = False,
    allow_unmapped: bool = False,
    force: bool = False,
    pkl_dir: Path | None = None,
    construct_caveats: Path | None = None,
    scoring_commit: str | None = None,
    calibration_input: Path | None = None,
    reviewed: Path | None = None,
    ionic_drivers: Path | None = None,
    xref_sources: Path | None = None,
    construct_review: Path | None = None,
) -> dict:
    """Assemble the deposit into ``out``; returns the MANIFEST. ``reviewed`` is
    the hand-reviewed known-issue table (default:
    ``docs/dataset/known_issues_reviewed.tsv`` of ``root``);
    ``construct_review`` the shared-construct review (default: the committed
    ``trizod/dataset/data/shared_construct_review.tsv``)."""
    parquet, bundle, out = Path(parquet), Path(bundle), Path(out).resolve()
    inputs = [
        parquet,
        bundle,
        shifts,
        bmrb_dir,
        validation,
        pkl_dir,
        construct_caveats,
        calibration_input,
        reviewed,
        ionic_drivers,
        xref_sources,
        construct_review,
    ]
    root = Path(root) if root is not None else repo_paths.repo_root()
    docs = root / "docs" / "dataset"

    rows, meta, names = read_parquet(parquet)
    version, calibration = _check_parquet_metadata(
        parquet, meta, allow_uncalibrated, allow_unmapped
    )
    check_repo_metadata(version, root)
    doi = _deposit_doi(version, root)
    calibration_input = check_calibration_input(
        parquet, calibration, allow_calibration_mismatch, calibration_input
    )
    bundle_manifest = json.loads((bundle / "MANIFEST.json").read_text())
    scoring = ri.scoring_block(
        scoring_commit or ri.bundle_scoring_version(bundle_manifest), root
    )
    chain = ri.chain_block(bundle_manifest.get("pipeline_version"), root)
    if scoring["pipeline_version"] is None:
        print(
            "  WARNING: the bundle records no scoring stamp and no --scoring-commit "
            "was given: the deposit names no scoring commit"
        )
    check_commits(parquet, meta, scoring, chain)
    check_design_classes(rows)
    check_test_fastas(bundle / "test", rows)
    summary = summarise_rows(rows, names)
    tiers = bundle_manifest.get("tiers", {})
    _check_training_reps(tiers, summary)

    check_shifts(shifts, meta, {r["id"] for r in rows})
    check_shift_offsets(shifts, parquet)
    far_outlier = far_outlier_counts(shifts)
    columns = (docs / COLUMNS_DOC).read_text()
    check_columns(columns, parquet)
    if crosswalk_specs is None:
        crosswalk_specs = testset_crosswalk.default_set_specs(crosswalk_root or root)
    sets = testset_crosswalk.load_sets(crosswalk_specs)
    snapshot = meta_json(meta, "bmrb_snapshot")
    entry_files = snapshot_entry_files(bmrb_dir)
    if snapshot and "n_entries" in snapshot:
        _check(
            len(entry_files) == snapshot["n_entries"],
            f"{bmrb_dir} holds {len(entry_files)} entry files, the snapshot the "
            f"Parquet names records {snapshot['n_entries']}",
        )

    constructs = read_construct_review(rows, construct_review)
    mm.warn_mmseqs_version(bundle_manifest.get("leakage", {}).get("mmseqs_version"))

    # assembled in a folder beside the output folder, which is replaced only by
    # a complete deposit
    final, out = out, out.with_name(out.name + ".partial")
    inputs += testset_crosswalk.local_files(crosswalk_specs)
    inputs += [root, repo_paths.data_root(), crosswalk_root]
    check_replaceable(final, inputs, force)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. the tables
    _copy(parquet, out / "trizod_dataset.parquet")
    _copy(shifts, out / "trizod_shifts.parquet")
    shifts_entry = file_entry(out / "trizod_shifts.parquet")

    # 2. the build record (PROVENANCE_ARCHIVE). The test chains are rows of the
    # Parquet; of the bundle's test files only the pin record and the 117
    # CheZOD sequences as SETH published them (two have no BMRB chain), the
    # leakage targets, add anything
    prov_out = out / ri.PROVENANCE_DIR
    _copy_test_set_record(bundle, prov_out)
    # the pin's provenance (trizod/dataset/pinned/) records how the pin was
    # drawn and trimmed across development builds: it stays in the code
    # repository, the deposit describes the test set as released
    residual = residual_outputs(rows, prov_out, constructs)

    # 3. the test-set crosswalk (the views one predictor trains on are made from
    # the Parquet by `trizod dataset export-jsonl` / `deploy`, not shipped)
    testset_crosswalk.run_on_parquet(
        sets,
        out / "trizod_dataset.parquet",
        prov_out / "crosswalk",
        release_path="trizod_dataset.parquet",
    )
    # testset_crosswalk records the paths it read and wrote; no path of this
    # machine may ship (G35)
    anchors = [
        out,
        (bundle, "<package bundle>/"),
        crosswalk_root,
        repo_paths.data_root(),
        root,
    ]
    crosswalk_json = out / ri.PROVENANCE_DIR / "crosswalk" / "test_set_crosswalk.json"
    if crosswalk_json.is_file():
        scrub_json_paths(crosswalk_json, anchors)

    # 4. provenance tables
    files_table, entry_sha256 = snapshot_files_table(
        entry_files, prov_out / "bmrb_files.sha256"
    )
    cb.write_tsv(cb.compute(rows, calibration), prov_out / "class_balance.tsv")
    validation_entry = _ship_validation(validation, prov_out, anchors)
    issue_values, issue_rows, issues_summary = known_issues(
        rows,
        root,
        pkl_dir=pkl_dir,
        bmrb_dir=bmrb_dir,
        construct_caveats=construct_caveats,
        reviewed=reviewed,
        ionic_drivers=ionic_drivers,
        xref_sources=xref_sources,
        extra_issues=residual["rows"],
        source_sha256=entry_sha256,
    )
    ki.write_tsv(issue_rows, out / "known_issues.tsv")
    issues_summary["inputs_shipped"] = ship_known_issue_inputs(
        out,
        {
            "construct_caveats": construct_caveats,
            "ionic_drivers": ionic_drivers,
        },
    )
    issue_values.update(residual["values"])

    # 5. documents
    values = doc_values(
        meta,
        summary,
        bundle_manifest,
        calibration,
        shifts_entry,
        snapshot,
        scoring=scoring,
        chain=chain,
        extra=issue_values,
    )
    _write_documents(
        docs, out, prov_out, values, columns, doi, decisions=validation is not None
    )

    # 6. MANIFEST (in the provenance archive): every file of the deposit with
    # its archive path, before packing
    files = {
        p.relative_to(out).as_posix(): file_entry(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    manifest = {
        "dataset": "TriZOD",
        "version": version,
        "license": {
            "data": ri.DATA_LICENSE,
            "code": ri.CODE_LICENSE,
            "statement": ri.LICENSE_STATEMENT,
        },
        "version_doi": doi,
        "concept_doi": ri.CONCEPT_DOI,
        "test_set": {
            **(meta_json(meta, "test_set") or {}),
            "bootstrap_unit": (
                "the homology components of the test set under the leakage rule "
                f"({residual['manifest']['test_components']['components']} "
                "components; column test_component): resample "
                "components, not chains or residues"
            ),
        },
        "cuts": meta_json(meta, "cuts"),
        "code": {
            "scoring": scoring,
            "dataset_chain": chain,
            "build": meta_json(meta, "code_commit"),
            "finalize": ri.code_commit(root),
            "roles": (
                "scoring: scored the entries (labels, offsets, tier membership); "
                "dataset_chain: ran trizod dataset build to package into the "
                "package bundle (exclusions, deduplication, test set, leakage "
                "removal, clusters, splits); build: built trizod_dataset.parquet "
                "from that bundle; finalize: assembled this deposit and "
                "regenerated its documents"
            ),
        },
        "threshold_protocol": _threshold_protocol(calibration, calibration_input),
        "calibration": calibration,
        "bmrb_snapshot": {
            **(snapshot or {}),
            "files_table": f"{ri.PROVENANCE_DIR}/bmrb_files.sha256",
            **files_table,
        },
        "xref_sources": meta_json(meta, "xref_sources"),
        "uniprot_sequences": meta_json(meta, "uniprot_sequences"),
        "uniprot_search": meta_json(meta, "uniprot_search"),
        "leakage": bundle_manifest.get("leakage"),
        "residual_similarity": residual["manifest"],
        "parquet": {
            "data_sha256": data_fingerprint(out / "trizod_dataset.parquet"),
            "data_sha256_definition": "SHA-256 of the table's data alone "
            "(one Arrow IPC batch, key-value metadata dropped)",
            "rows": summary["rows"],
            "columns": summary["columns"],
            "split_counts": summary["split_counts"],
            "training_representatives": summary["train_reps"],
            "tier_scored_records": {
                t: tiers.get(t, {}).get("scored_records") for t in TIER_ORDER
            },
        },
        "shift_table": {"far_outlier": far_outlier},
        "known_issues": issues_summary,
        "validation": validation_entry,
        "croissant": {
            "file": croissant.CROISSANT,
            "conforms_to": list(croissant.CONFORMS_TO),
            "distribution_excludes": list(croissant.SELF_DESCRIBING),
            "record_sets": ["splits", "chains"],
        },
        "archives": {name: f"{folder}/" for folder, name in ARCHIVES.items()},
        "n_files": len(files),
        "total_bytes": sum(f["bytes"] for f in files.values()),
        "total_bytes_covers": TOTAL_BYTES_COVERS,
        "files": files,
    }
    manifest = _scrub(manifest, anchors)
    _json(prov_out / "MANIFEST.json", manifest)
    stray = machine_paths(
        out,
        [
            out,
            bundle,
            crosswalk_root,
            repo_paths.data_root(),
            root,
            parquet.parent,
            Path(shifts).parent,
            Path(bmrb_dir),
        ],
    )
    _check(
        not stray,
        f"absolute paths of this machine in the deposit: {stray[:10]} -- rebuild "
        "the Parquet with this checkout, or make the writer record a relative path",
    )

    # 7. the archives, then Croissant (G41: the uploaded files, the Parquet's
    # columns, the splits, the datasheet's RAI answers) and the checksums of
    # every uploaded file
    _seal(out, final, version=version, doi=doi, root=root)
    return manifest


def main(argv=None) -> None:
    """``trizod dataset finalize``: assemble the deposit (:func:`assemble`)
    and print what it holds."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--parquet", type=Path, required=True, help="release Parquet")
    ap.add_argument("--shifts", type=Path, required=True, help="trizod_shifts.parquet")
    ap.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="package bundle the Parquet was built from (trizod dataset package)",
    )
    ap.add_argument(
        "--bmrb-dir",
        type=Path,
        required=True,
        help="BMRB snapshot directory (bmr<ID>/bmr<ID>_3.str) for bmrb_files.sha256",
    )
    ap.add_argument("--out", type=Path, required=True, help="release folder")
    ap.add_argument(
        "--crosswalk-root",
        type=Path,
        default=None,
        help="checkout holding data/ for the default earlier test sets "
        "(default: this repository)",
    )
    ap.add_argument(
        "--set",
        dest="sets",
        action="append",
        metavar="NAME=SPEC",
        help="replace the crosswalk's earlier test sets; SPEC is fasta:PATH, "
        "parquet:PATH or git:REV:PATH (repeatable)",
    )
    ap.add_argument(
        "--validation",
        type=Path,
        default=None,
        help="VALIDATION.json of the final audit, shipped as is",
    )
    ap.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help="assemble a Parquet built without --calibration (dry runs only)",
    )
    ap.add_argument(
        "--allow-calibration-mismatch",
        action="store_true",
        help="accept a Parquet whose data differ from the calibration's input "
        "(dry runs only)",
    )
    ap.add_argument(
        "--allow-unmapped",
        action="store_true",
        help="assemble a Parquet built without --uniprot-source (dry runs only)",
    )
    ap.add_argument(
        "--pkl-dir",
        type=Path,
        default=None,
        help="the build's BmrbEntry pickle cache (tmp/bmrb_entries): pH* / pD, "
        "temperature and pressure-unit issues per chain",
    )
    ap.add_argument(
        "--construct-caveats",
        type=Path,
        default=None,
        help="construct / sample caveat table (class, id)",
    )
    ap.add_argument(
        "--ionic-drivers",
        type=Path,
        default=None,
        help="ionic-strength driver log (chain, flag, I_deposited_strict_M, "
        "I_implied_M, implied_parts)",
    )
    ap.add_argument(
        "--xref-sources",
        type=Path,
        default=None,
        help="the dated cross-reference sources (SEQRES, SIFTS): the "
        "outside-UniProt-span caveat is then measured at residue level",
    )
    ap.add_argument(
        "--construct-review",
        type=Path,
        default=None,
        help="the shared-construct review (default: the committed "
        "trizod/dataset/data/shared_construct_review.tsv)",
    )
    ap.add_argument(
        "--scoring-commit",
        default=None,
        help="commit that scored the entries (default: the scoring stamp in the "
        "bundle MANIFEST); must match the Parquet's scoring_commit",
    )
    ap.add_argument(
        "--calibration-input",
        type=Path,
        default=None,
        help="the Parquet the threshold framework calibrated on, when its "
        "recorded path does not resolve here",
    )
    ap.add_argument("--force", action="store_true", help="replace a non-empty --out")
    args = ap.parse_args(argv)
    specs = (
        [testset_crosswalk.parse_set_spec(s) for s in args.sets] if args.sets else None
    )
    manifest = assemble(
        args.parquet,
        args.bundle,
        args.out,
        shifts=args.shifts,
        bmrb_dir=args.bmrb_dir,
        crosswalk_specs=specs,
        crosswalk_root=args.crosswalk_root,
        validation=args.validation,
        allow_uncalibrated=args.allow_uncalibrated,
        allow_calibration_mismatch=args.allow_calibration_mismatch,
        allow_unmapped=args.allow_unmapped,
        force=args.force,
        pkl_dir=args.pkl_dir,
        construct_caveats=args.construct_caveats,
        ionic_drivers=args.ionic_drivers,
        scoring_commit=args.scoring_commit,
        calibration_input=args.calibration_input,
        xref_sources=args.xref_sources,
        construct_review=args.construct_review,
    )
    print(f"\nAssembled TriZOD v{manifest['version']} -> {args.out}")
    print(
        f"  files: {manifest['n_files']}, {manifest['total_bytes'] / 1e6:.1f} MB "
        "(without MANIFEST.json and SHA256SUMS)"
    )
    print(f"  scoring commit: {manifest['code']['scoring']['commit']}")
    print(f"  known issues: {manifest['known_issues']['by_issue']}")
    ts = manifest["test_set"] or {}
    print(f"  test set: {ts.get('label', 'unknown')}")
    print("  check: (cd <out> && sha256sum -c SHA256SUMS)")
    print("Nothing uploaded.")


if __name__ == "__main__":
    main()

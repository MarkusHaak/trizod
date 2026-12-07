"""Regression: the scoring CLI on the BMRB subset reproduces the references.

* ``reference/unfiltered.json``: the output of an unfiltered ``potenci-only``
  run, as written.
* ``reference/both_offsets.json``: per chain of an unfiltered run in the
  released mode ``both``, :func:`summary` of the record (the offsets, the shift
  counts, and the sums of k, Z and G).
* ``reference/bmrb_files.sha256``: the deposited files both were scored from.
  BMRB revises entries, so a chain of an entry whose file differs in the
  snapshot at hand is not compared.

A difference fails with "references stale: regenerate". After an intended
change of the scores (or of the subset), regenerate all three from the
snapshot of the release::

    TRIZOD_DATA_ROOT=<checkout> \\
    TRIZOD_BMRB_DIR=<checkout>/data/raw/bmrb_entries_2026-11-11 \\
        uv run python -m tests.test_pipeline_regression

and commit them with the change, saying why the scores moved.
"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests.conftest import BMRB_DIR, SUBSET_DIR, requires_bmrb_data, subprocess_env
from trizod.offsets import OFFSET_COLUMNS
from trizod.provenance import file_sha256

REFERENCE = Path(__file__).resolve().parent / "reference"
#: What mode ``both`` can change; the inputs are compared once, in the other run.
SCORED = ("bbshift_positions_post", "bbshift_types_post", *OFFSET_COLUMNS)
INPUTS = ("seq", "temperature", "pH", "ionic_strength", "total_bbshifts")
SCORES = ("k", "zscores", "gscores")
MODES = ("potenci-only", "both")
STALE = (
    "references stale: regenerate with `python -m tests.test_pipeline_regression` "
    "if the scores were meant to change (see the module docstring)"
)


def load_jsonl(path):
    with Path(path).open() as fh:
        return {rec["ID"]: rec for rec in map(json.loads, fh)}


def summary(record):
    out = {"ID": record["ID"], **{f: record[f] for f in SCORED}}
    for field in SCORES:
        out[field] = round(math.fsum(v for v in record[field] if v is not None), 6)
    return out


def score_subset(out_dir, mode, cache_dir):
    """Run the scoring CLI on the subset; return the path of its JSON output."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "trizod.trizod",
            *("--input-dir", str(SUBSET_DIR)),
            *("--filter-defaults", "unfiltered"),
            *("--rereference-mode", mode),
            *("--output-prefix", str(Path(out_dir) / mode)),
            *("--output-format", "json"),
            "--no-progress",
            *("--cache-dir", str(cache_dir)),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env=subprocess_env(),
        check=False,
    )
    assert result.returncode == 0, f"Pipeline failed:\n{result.stderr}"
    return Path(out_dir) / f"{mode}.json"


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """The records of both runs; the second reuses the first's POTENCI cache."""
    tmp = tmp_path_factory.mktemp("regression")
    return {mode: load_jsonl(score_subset(tmp, mode, tmp / "cache")) for mode in MODES}


@pytest.fixture(scope="module")
def revised():
    """Entries whose deposited file is not the one the references were made from."""
    lines = (REFERENCE / "bmrb_files.sha256").read_text().splitlines()
    out = set()
    for digest, name in map(str.split, lines):
        entry = name.removeprefix("bmr").removesuffix("_3.str")
        path = BMRB_DIR / f"bmr{entry}" / name
        if not path.exists() or file_sha256(path) != digest:
            out.add(entry)
    assert len(out) <= len(lines) // 10, f"{BMRB_DIR} is another snapshot: {out}"
    return out


def _same(got, want, tol):
    if isinstance(want, list):
        return len(got) == len(want) and all(map(_same, got, want, [tol] * len(want)))
    if isinstance(want, float):
        return got == pytest.approx(want, abs=tol, rel=0, nan_ok=True)
    return got == want


def differences(actual, reference, fields, revised, tol=1e-6):
    def comparable(records):
        return {i: r for i, r in records.items() if i.split("_")[0] not in revised}

    actual, reference = comparable(actual), comparable(reference)
    out = [f"{i}: only in one of the two" for i in actual.keys() ^ reference.keys()]
    for id_ in sorted(actual.keys() & reference.keys()):
        for field in fields:
            got, want = actual[id_][field], reference[id_][field]
            if not _same(got, want, tol):
                out.append(f"{id_} {field}: {got} != {want}")
    return out


def _report(diffs, limit=20):
    shown = "\n".join(diffs[:limit])
    more = f"\n... and {len(diffs) - limit} more" if len(diffs) > limit else ""
    return f"{STALE}\n{len(diffs)} differences:\n{shown}{more}"


@requires_bmrb_data
def test_unfiltered_matches_reference(outputs, revised):
    reference = load_jsonl(REFERENCE / "unfiltered.json")
    fields = (*INPUTS, *SCORED, *SCORES)
    diffs = differences(outputs["potenci-only"], reference, fields, revised)
    assert not diffs, _report(diffs)


@requires_bmrb_data
def test_the_released_mode_matches_reference(outputs, revised):
    """Mode ``both``: the only default run whose chains carry LACS offsets."""
    reference = load_jsonl(REFERENCE / "both_offsets.json")
    assert sum(r["lacs_off_CA_ppm"] != 0.0 for r in reference.values()) > 100
    actual = {i: summary(r) for i, r in outputs["both"].items()}
    diffs = differences(actual, reference, (*SCORED, *SCORES), revised, tol=1e-4)
    assert not diffs, _report(diffs)


def regenerate():
    """Write the three references from the subset of the current BMRB snapshot."""
    with tempfile.TemporaryDirectory() as tmp:
        written = {mode: score_subset(tmp, mode, Path(tmp) / "cache") for mode in MODES}
        shutil.copyfile(written["potenci-only"], REFERENCE / "unfiltered.json")
        with (REFERENCE / "both_offsets.json").open("w") as fh:
            for record in load_jsonl(written["both"]).values():
                fh.write(json.dumps(summary(record)) + "\n")
    files = sorted(
        SUBSET_DIR.glob("bmr*/bmr*_3.str"), key=lambda p: (len(p.name), p.name)
    )
    (REFERENCE / "bmrb_files.sha256").write_text(
        "".join(f"{file_sha256(p)}  {p.name}\n" for p in files)
    )
    print(f"wrote {REFERENCE} from {BMRB_DIR} ({len(files)} files)")


if __name__ == "__main__":
    regenerate()

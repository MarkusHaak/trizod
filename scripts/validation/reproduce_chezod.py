#!/usr/bin/env python3
"""Reproduce CheZOD1325 Z-scores with TriZOD's CheZOD-equivalent pipeline.

KEY POINT: CheZOD never used LACS. TriZOD's `--rereference-mode potenci-only`
IS the CheZOD-equivalent method (POTENCI random-coil + AIC offset correction +
CheZOD Z-score, as the CheZOD program computes them). LACS is a TriZOD-only
step and must be EXCLUDED when reproducing CheZOD. This script compares CheZOD's published
Z-scores against TriZOD potenci-only (the reproduction) and, for contrast,
against the LACS "both" release.

The alignment/classification helpers live in ``trizod.figures.chezod``.

Score and compare (``--score``: the BMRB entries of CheZOD1325 in SUBSET, one
``bmr<ID>`` folder each, are scored with LACS off into <run dir>/trizod_potenci_only.json,
with an empty cache, before the comparison):
    uv run python scripts/validation/reproduce_chezod.py --score <subset dir> \
        [--run-dir <run dir>] [--released <released unfiltered scores.json>]
Compare only (the scores of an earlier ``--score`` run): the same without ``--score``.
The run dir defaults to data/interim/chezod_verification, the released labels to
data/interim/scored/unfiltered/scores.json.

Outputs (gitignored): reproduce_summary.json, reproduce_genuine.csv, and with ``--score``
RUN_INFO.json (updated, other keys kept): the code that scored, ``scoring_cache_version``
and ``bmrb_parser_version`` (``trizod.provenance``), with the date and commit, and the
SHA-256 of the scores it wrote (``potenci_only_sha256``). Only the scoring step writes
them, so a later comparison by other code does not re-stamp the scores.
``scripts/manuscript/make_numbers.py`` counts the run as release code (STABLE) only when
both versions are the current code's.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from trizod import paths, provenance
from trizod.figures.chezod import load_chezod, load_trizod, summarize

CHEZOD = paths.EXT_CHEZOD_1325
PO = paths.INTERIM_CHEZOD_VERIFICATION / "trizod_potenci_only.json"
BOTH = paths.INTERIM_SCORED / "unfiltered" / "scores.json"
OUT = paths.INTERIM_CHEZOD_VERIFICATION
# a genuine discrepancy counts as driven by the offset correction above either value
OFFSET_DRIVEN_SHIFT_Z = 0.8  # |mean Z shift TriZOD - CheZOD|
OFFSET_DRIVEN_POTENCI_SIGMA = 2.0  # largest POTENCI offset, in sigma
N_GENUINE_SHOWN = 12
# columns of reproduce_genuine.csv when there is no genuine discrepancy to take them from
GENUINE_FIELDS = [
    "bmrb_id",
    "pearson",
    "mae",
    "mean_shift_tz_minus_cz",
    "max_potenci_off",
    "seq_match",
    "n",
]


def _run_info_file(po: Path) -> Path:
    """``RUN_INFO.json`` next to the scores ``po``."""
    return Path(po).parent / "RUN_INFO.json"


def _read_run_info(f: Path) -> dict:
    """The run record ``f``; {} when there is none."""
    return json.loads(f.read_text()) if f.is_file() else {}


def record_run_info(po: Path) -> Path:
    """Stamp ``RUN_INFO.json`` next to the scores ``po`` (other keys kept) with the code
    that scored them and their SHA-256. Called right after scoring, by the same code."""
    f = _run_info_file(po)
    info = _read_run_info(f)
    info.update(
        scoring_cache_version=provenance.scoring_cache_version(),
        bmrb_parser_version=provenance.bmrb_parser_version(),
        potenci_only_sha256=provenance.file_sha256(po),
        date=datetime.date.today().isoformat(),
        code={**info.get("code", {}), "commit": provenance.git_revision()},
    )
    f.write_text(json.dumps(info, indent=2) + "\n")
    return f


def score(subset: Path, po: Path, processes: int) -> Path:
    """Score the entries of ``subset`` with LACS off (potenci-only, unfiltered) into
    ``po``, with an empty cache, and stamp RUN_INFO.json (:func:`record_run_info`)."""
    po.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        subprocess.run(
            [
                sys.executable, "-m", "trizod.trizod", "--input-dir", str(subset),
                "--filter-defaults", "unfiltered", "--rereference-mode", "potenci-only",
                "--output-prefix", str(po.with_suffix("")), "--output-format", "json",
                "--no-progress", "--processes", str(processes), "--cache-dir", cache,
            ],
            check=True,
        )  # fmt: skip
    return record_run_info(po)


def stamped(po: Path) -> bool:
    """Whether RUN_INFO.json next to ``po`` was written by the scoring of this file."""
    info = _read_run_info(_run_info_file(po))
    return info.get("potenci_only_sha256") == provenance.file_sha256(po)


def main(argv=None):
    """Optionally score the subset, then compare both runs with CheZOD and write
    reproduce_summary.json and reproduce_genuine.csv to the run dir."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--score", type=Path, help="score this subset of CheZOD entries first"
    )
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument(
        "--run-dir", type=Path, help="the run folder: scores, RUN_INFO.json, outputs"
    )
    ap.add_argument(
        "--released", type=Path, help="the released unfiltered scores.json (LACS on)"
    )
    args = ap.parse_args(argv)
    global PO, OUT, BOTH
    if args.run_dir:
        OUT, PO = args.run_dir, args.run_dir / "trizod_potenci_only.json"
    if args.released:
        BOTH = args.released
    if args.score:
        score(args.score, PO, args.processes)
    elif not stamped(PO):
        print(
            f"NOTE: RUN_INFO.json does not describe {PO} (not scored by --score, or "
            "changed since): the code that scored it is unknown"
        )
    chezod = load_chezod(CHEZOD)
    po = load_trizod(PO)
    both = load_trizod(BOTH)

    po_sum, po_genuine = summarize(chezod, po, "potenci-only (CheZOD reproduction)")
    both_sum, _ = summarize(chezod, both, "both (LACS applied — TriZOD dataset)")

    # mean shift in Z units; max_potenci_off is the largest POTENCI offset in
    # sigma (trizod.figures.chezod.load_trizod), not in ppm
    off_driven = sum(
        1
        for g in po_genuine
        if abs(g["mean_shift_tz_minus_cz"]) > OFFSET_DRIVEN_SHIFT_Z
        or g["max_potenci_off"] >= OFFSET_DRIVEN_POTENCI_SIGMA
    )
    summary = {
        "potenci_only_reproduction": po_sum,
        "lacs_both_for_contrast": both_sum,
        "n_genuine_potenci_only": len(po_genuine),
        "genuine_offset_correction_driven": off_driven,
        "genuine": po_genuine,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reproduce_summary.json").write_text(json.dumps(summary, indent=2))
    # A faithful reproduction can legitimately yield zero genuine discrepancies,
    # so fall back to the known field schema rather than indexing po_genuine[0].
    genuine_fields = list(po_genuine[0].keys()) if po_genuine else GENUINE_FIELDS
    with (OUT / "reproduce_genuine.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=genuine_fields)
        w.writeheader()
        w.writerows(po_genuine)

    print("=== CheZOD reproduction via TriZOD potenci-only (LACS excluded) ===")
    for k, v in po_sum.items():
        print(f"  {k}: {v}")
    print("\n=== Contrast: LACS 'both' mode (the TriZOD dataset) ===")
    for k in ("n", "categories", "mae_median", "consistent_frac"):
        print(f"  {k}: {both_sum[k]}")
    print(
        f"\nGenuine (potenci-only): {len(po_genuine)}; "
        f"offset-correction-driven (|mean shift|>0.8 or POTENCI off>=2 sigma): {off_driven}"
    )
    for g in po_genuine[:N_GENUINE_SHOWN]:
        print(
            f"  bmr{g['bmrb_id']}: r={g['pearson']} mae={g['mae']} "
            f"shift={g['mean_shift_tz_minus_cz']:+.2f} "
            f"potenci_off={g['max_potenci_off']} sigma"
        )
    print(f"\nWrote {OUT / 'reproduce_summary.json'} and reproduce_genuine.csv")


if __name__ == "__main__":
    main()

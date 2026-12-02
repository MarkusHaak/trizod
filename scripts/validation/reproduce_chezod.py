#!/usr/bin/env python3
"""Reproduce CheZOD1325 Z-scores with TriZOD's CheZOD-equivalent pipeline.

KEY POINT: CheZOD never used LACS. TriZOD's `--rereference-mode potenci-only`
IS the CheZOD-equivalent method (POTENCI random-coil + AIC offset correction +
CheZOD Z-score, as the CheZOD program computes them). LACS is a TriZOD-only
step and must be EXCLUDED when reproducing CheZOD. This script compares CheZOD's published
Z-scores against TriZOD potenci-only (the reproduction) and, for contrast,
against the LACS "both" release.

The alignment/classification helpers live in ``trizod.figures.chezod``.

Regenerate the potenci-only scores first (LACS is not run):
    # subset dir of CheZOD BMRB entries already built at tmp/chezod_subset/
    uv run python -m trizod.trizod --input-dir tmp/chezod_subset \
        --filter-defaults unfiltered --rereference-mode potenci-only \
        --output-prefix data/interim/chezod_verification/trizod_potenci_only \
        --output-format json --no-progress --processes 8 --cache-dir tmp

Outputs (gitignored): reproduce_summary.json, reproduce_genuine.csv, and RUN_INFO.json
(updated, other keys kept): the code versions of the run, ``scoring_cache_version`` and
``bmrb_parser_version`` (``trizod.provenance``), with the date and commit.
``scripts/manuscript/make_numbers.py`` counts the run as release code (STABLE) only when
both are the current code's. Run this script right after the scoring, with the same code:
it records the code it runs with.

Run: uv run python scripts/validation/reproduce_chezod.py
"""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path

from trizod import paths, provenance
from trizod.figures.chezod import load_chezod, load_trizod, summarize

CHEZOD = paths.EXT_CHEZOD_1325
PO = paths.INTERIM_CHEZOD_VERIFICATION / "trizod_potenci_only.json"
BOTH = paths.INTERIM_SCORED / "unfiltered" / "scores.json"
OUT = paths.INTERIM_CHEZOD_VERIFICATION


def record_run_info(out: Path) -> Path:
    """Add the code versions of this run to ``<out>/RUN_INFO.json`` (other keys kept)."""
    f = Path(out) / "RUN_INFO.json"
    info = json.loads(f.read_text()) if f.is_file() else {}
    info.update(
        scoring_cache_version=provenance.scoring_cache_version(),
        bmrb_parser_version=provenance.bmrb_parser_version(),
        date=datetime.date.today().isoformat(),
        code={**info.get("code", {}), "commit": provenance.git_revision()},
    )
    f.write_text(json.dumps(info, indent=2) + "\n")
    return f


def main():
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
        if abs(g["mean_shift_tz_minus_cz"]) > 0.8 or g["max_potenci_off"] >= 2.0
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
    genuine_fields = (
        list(po_genuine[0].keys())
        if po_genuine
        else [
            "bmrb_id",
            "pearson",
            "mae",
            "mean_shift_tz_minus_cz",
            "max_potenci_off",
            "seq_match",
            "n",
        ]
    )
    with (OUT / "reproduce_genuine.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=genuine_fields)
        w.writeheader()
        w.writerows(po_genuine)
    record_run_info(OUT)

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
    for g in po_genuine[:12]:
        print(
            f"  bmr{g['bmrb_id']}: r={g['pearson']} mae={g['mae']} "
            f"shift={g['mean_shift_tz_minus_cz']:+.2f} "
            f"potenci_off={g['max_potenci_off']} sigma"
        )
    print(
        f"\nWrote {OUT / 'reproduce_summary.json'}, reproduce_genuine.csv and RUN_INFO.json"
    )


if __name__ == "__main__":
    main()

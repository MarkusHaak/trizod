#!/usr/bin/env python3
"""Measure how faithfully a TriZOD potenci-only scores.json reproduces CheZOD1325.

Reports the legacy bit-equal verdict (per-residue max|diff| <= atol, the
assert_allclose(atol=0.1) criterion from the 2023 test_chezod_equality.py) plus
bit-exact counts and median MAE, after sequence-offset alignment.

Usage: uv run python scripts/validation/chezod_faithful_measure.py <scores.json> [label]
"""

from __future__ import annotations

import sys

import numpy as np

from trizod import paths
from trizod.figures.chezod import best, load_chezod, load_trizod

MIN_COMPARED = 5  # fewer co-scored residues: the entry is not compared


def main():
    """Compare every CheZOD1325 entry with its best TriZOD record and print the counts."""
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    # offsets=False: older runs lack the offset columns, and none are needed here
    chez, tz = load_chezod(paths.EXT_CHEZOD_1325), load_trizod(path, offsets=False)
    maxdiffs, maes, n = [], [], 0
    for eid, cz in chez.items():
        recs = tz.get(eid)
        if not recs:
            continue
        rec, off = best(cz, recs)
        a, b = [], []
        for k, cv in enumerate(cz["z"]):
            m = k + off
            if 0 <= m < len(rec["z"]) and cv is not None and rec["z"][m] is not None:
                a.append(cv)
                b.append(rec["z"][m])
        if len(a) < MIN_COMPARED:
            continue
        d = np.abs(np.array(b) - np.array(a))
        maxdiffs.append(float(d.max()))
        maes.append(float(d.mean()))
        n += 1
    maxdiffs, maes = np.array(maxdiffs), np.array(maes)
    print(f"=== {label} ===")
    print(f"  entries compared: {n}")
    print(
        f"  LEGACY VERDICT (all residues within atol): "
        f"<=0.1: {int((maxdiffs <= 0.1).sum())}  "
        f"<=0.01: {int((maxdiffs <= 0.01).sum())}  "
        f"<=1e-4: {int((maxdiffs <= 1e-4).sum())}"
    )
    print(
        f"  per-entry MAE bit-exact (<0.01): {int((maes < 0.01).sum())}  "
        f"| <0.1: {int((maes < 0.1).sum())}"
    )
    print(
        f"  median MAE: {np.median(maes):.4f}  Q3: {np.percentile(maes, 75):.4f}  "
        f"p95: {np.percentile(maes, 95):.4f}"
    )


if __name__ == "__main__":
    main()

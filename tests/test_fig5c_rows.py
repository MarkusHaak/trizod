"""Fig. 5c source rows (``scripts/figures/paper/supp_s10_baselines.py``), on synthetic data.

The like-for-like ridge rows and the gap rows are scored on exactly the residue pairs
behind the replicate ceiling, so they must report the same residue count as the ceiling.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def s10():
    pytest.importorskip("matplotlib")
    path = str(REPO / "scripts/figures/paper")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("supp_s10_baselines")


def _toy(s10):
    """Two test chains per test set: A with two replicate pairs, B with one."""
    rng = np.random.default_rng(0)
    scored = np.arange(10)
    preds, pairs = {}, {}
    for name in s10.TESTS.values():
        y = {c: rng.random(10) for c in "AB"}
        p = {c: rng.random(10) for c in "AB"}
        for t in s10.sp.TIERS:
            preds[(t, "one-hot ridge", name)] = {
                "ids": ["A", "B"],
                "chains": [(y["A"], p["A"]), (y["B"], p["B"])],
                "scored": [scored, scored],
            }
        pairs[name] = [
            # replicates agree with the label (a positive rho, as in the data)
            (tid, rep, y[tid][pos], y[tid][pos] + 0.1 * rng.random(len(pos)), pos)
            for tid, rep, pos in (
                ("A", "r1", np.arange(0, 6)),
                ("A", "r2", np.arange(2, 9)),
                ("B", "r3", np.arange(0, 10)),
            )
        ]
    return preds, pairs


def test_replicate_rows_count_residues(s10):
    preds, pairs = _toy(s10)
    ceil = s10.main_panel_data(preds, pairs, n_boot=20)
    ceil = ceil[ceil.kind == "replicate ceiling"]
    assert (ceil.n_res == 6 + 7 + 10).all() and (ceil.n_pairs == 3).all()
    for rows in (
        s10.ridge_on_replicate_rows(preds, pairs, n_boot=20),
        s10.ceiling_gap_rows(preds, pairs, n_boot=20),
    ):
        assert len(rows) == len(s10.TESTS) * len(s10.sp.TIERS)
        assert (rows.n_res == 23).all(), rows.n_res.tolist()  # residues, not pairs
        assert (rows.n_pairs == 3).all() and (rows.n_chains == 2).all()

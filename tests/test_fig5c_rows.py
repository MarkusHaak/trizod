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
# the replicate pairs of _toy: chain A has two (residues 0-5 and 2-8), chain B one (0-9)
REPLICATE_RESIDUES = 6 + 7 + 10
REPLICATE_PAIRS = 3
TEST_CHAINS_WITH_REPLICATES = 2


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


@pytest.fixture
def rows(s10):
    """The rows of :func:`replicate_rows` for the toy predictions and pairs."""
    preds, pairs = _toy(s10)
    return s10.replicate_rows(preds, pairs, n_boot=20)


def test_ceiling_rows_count_every_replicate_residue(rows):
    ceil = rows[rows.kind == "replicate ceiling"]
    assert (ceil.n_res == REPLICATE_RESIDUES).all()
    assert (ceil.n_pairs == REPLICATE_PAIRS).all()


@pytest.mark.parametrize("kind", ["REP_KIND", "GAP_KIND"], ids=["like-for-like", "gap"])
def test_ridge_rows_count_the_ceilings_residues(s10, rows, kind):
    r = rows[rows.kind == getattr(s10, kind)]
    assert len(r) == len(s10.TESTS) * len(s10.sp.TIERS)
    # residues, not pairs
    assert (r.n_res == REPLICATE_RESIDUES).all(), r.n_res.tolist()
    assert (r.n_pairs == REPLICATE_PAIRS).all()
    assert (r.n_chains == TEST_CHAINS_WITH_REPLICATES).all()

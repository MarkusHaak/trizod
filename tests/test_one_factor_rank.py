"""Ranking of the single-study one-factor pairs (Fig. 4c, Supplementary Table 14).

``scripts/figures/paper/fig3_replicates.py``: a pair ranks by its longest run of crossing
residues measured with at least ``RANK_K_MIN`` shifts in both chains, if the chains'
median shift counts differ by at most ``RANK_DK_MAX``. How much the rest of the chain
differs is reported, not used to rank.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fr():
    pytest.importorskip("matplotlib")
    path = str(REPO / "scripts/figures/paper")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("fig3_replicates")


def _profiles(n=20, run=(5, 11)):
    """Chain a disordered (G 0.9) and chain b ordered (G 0.05) over ``run``; equal elsewhere."""
    ga = np.full(n, 0.10)
    gb = np.full(n, 0.10)
    ga[run[0] : run[1]] = 0.9
    gb[run[0] : run[1]] = 0.05
    return ga, gb


def test_rank_k_min_is_the_release_reliability_cut(fr):
    from trizod.dataset.release_info import K_MIN_RELIABLE

    assert fr.RANK_K_MIN == K_MIN_RELIABLE


def test_crossing_residues_with_few_shifts_do_not_count(fr):
    ga, gb = _profiles()
    ka = np.full(20, 15.0)
    kb = np.full(20, 15.0)
    kb[6:8] = 2.0  # two sparse residues inside the 6-residue crossing 5-10
    L, s, e, side = fr.crossing_run(ga, gb, ka, kb)
    assert (L, s, e, side) == (3, 8, 10, "a")  # 5 alone, then 8-10


def test_every_crossing_residue_is_reported_only_well_measured_ones_rank(fr):
    """``crossing_masks`` (n_cross_residues, the Fig. 4c shading) counts every crossing
    residue; ``crossing_run`` (the rank) only those with k >= RANK_K_MIN in both chains."""
    ga, gb = _profiles()
    gb[15], ga[15] = 0.9, 0.05  # one residue crossing the other way
    ga[2] = np.nan  # unscored: crosses in neither direction
    ka = np.full(20, 15.0)
    kb = np.full(20, 15.0)
    kb[6:8] = 2.0
    cross_a, cross_b = fr.crossing_masks(ga, gb)
    assert np.flatnonzero(cross_a).tolist() == [5, 6, 7, 8, 9, 10]
    assert np.flatnonzero(cross_b).tolist() == [15]
    assert fr.crossing_run(ga, gb, ka, kb) == (3, 8, 10, "a")


def test_a_crossing_measured_in_one_chain_only_does_not_rank(fr):
    ga, gb = _profiles(run=(5, 8))
    ka = np.full(20, 12.0)
    ka[5:8] = 1.0  # the "disordered" residues have one shift each
    kb = np.full(20, 12.0)
    L, *_ = fr.crossing_run(ga, gb, ka, kb)
    assert L == 0


def test_well_measured_crossing_keeps_its_full_length(fr):
    ga, gb = _profiles()
    k = np.full(20, 10.0)  # exactly at the cut counts
    assert fr.crossing_run(ga, gb, k, k)[:3] == (6, 5, 10)


def test_rank_ignores_how_much_the_rest_of_the_chain_differs(fr):
    assert fr.ranks(run_len=7, medk_a=15.0, medk_b=16.0)
    assert not fr.ranks(run_len=0, medk_a=15.0, medk_b=16.0)
    assert not fr.ranks(run_len=7, medk_a=12.0, medk_b=18.0)
    assert not hasattr(fr, "RANK_REST_MAX")

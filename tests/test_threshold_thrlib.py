"""The isotonic likelihood ratio of the threshold framework
(``scripts/validation/threshold_calibration/framework/thrlib.py``).

An empty G bin between two blocks takes the interpolation of its neighbours,
not the log ratio of the whole positive and negative counts (bug124).
"""

import sys

import numpy as np

from trizod import paths

sys.path.insert(
    0,
    str(paths.ROOT / "scripts" / "validation" / "threshold_calibration" / "framework"),
)
import thrlib as tl


def test_empty_bin_between_blocks_is_not_a_block():
    hp = np.zeros(tl.NB)
    hn = np.zeros(tl.NB)
    # low G: mostly negatives; high G: mostly positives; bin 50 empty
    hn[10:50] = 10
    hp[10:50] = 1
    hp[51:90] = 10
    hn[51:90] = 1
    # N/P far from the neighbouring blocks' ratios
    hn[5] = 1000
    out = tl.iso_loglr(hp, hn)
    lo, hi = out[49], out[51]
    assert lo <= out[50] <= hi
    P, N = hp.sum(), hn.sum()
    assert not np.isclose(out[50], np.log(N / P))
    assert np.isclose(out[50], (lo + hi) / 2)


def test_occupied_bins_are_the_block_ratio_with_a_running_maximum():
    rng = np.random.default_rng(1)
    hp = rng.integers(1, 20, tl.NB).astype(float) * np.linspace(0.1, 2, tl.NB)
    hn = rng.integers(1, 20, tl.NB).astype(float) * np.linspace(2, 0.1, tl.NB)
    out = tl.iso_loglr(hp, hn)
    assert np.all(np.diff(out) >= -1e-12)
    w = hp + hn
    fit = tl.pav(hp / w, w)
    brk = np.flatnonzero(np.abs(np.diff(fit)) > 1e-12) + 1
    P, N = hp.sum(), hn.sum()
    ref = np.empty(tl.NB)
    for s, e in zip(np.r_[0, brk], np.r_[brk, tl.NB]):
        ref[s:e] = np.log((hp[s:e].sum() + 0.5) / P) - np.log((hn[s:e].sum() + 0.5) / N)
    assert np.allclose(out, np.maximum.accumulate(ref))


def test_gbin_keeps_float32_multiples_of_a_bin_in_their_bin():
    # the 1e-6 guard covers float32 0.35 (34.9999994 bins) and 0.29; 0.70 is 1.2e-6
    # below 70 bins, so G is also rounded on read (test below)
    g = np.array([0.35, 0.15, 0.29, 0.0, 1.0], np.float32)
    assert tl.gbin(g).tolist() == [35, 15, 29, 0, 99]
    assert tl.gbin(np.round(np.float32(0.70).astype(float), 4)).tolist() == 70
    # four-decimal values just below a bin edge stay below it
    assert tl.gbin([0.3499, 0.6999]).tolist() == [34, 69]


def test_interpolation_knots_are_the_midpoints_of_occupied_blocks():
    # block 1: bins 0-9, bin 10 empty, block 2: bins 11-99. The empty bin is no
    # knot of the interpolated estimator: between the block midpoints the log
    # LR is the straight line (review finding on thrlib.interp_loglr).
    hp = np.zeros(tl.NB)
    hn = np.zeros(tl.NB)
    hn[0:10], hp[0:10] = 50, 1
    hp[11:], hn[11:] = 5, 5
    step = tl.iso_loglr(hp, hn)
    x = np.array([0.05, 0.105, 0.2, 0.3, 0.555, 0.9])
    got = tl.interp_loglr(step, x, hp + hn > 0)
    mid1, mid2 = (tl.XC[0] + tl.XC[9]) / 2, (tl.XC[11] + tl.XC[99]) / 2
    want = np.interp(x, [mid1, mid2], [step[5], step[50]])
    assert np.allclose(got, want)
    # without empty bins, the occupied mask changes nothing
    full = np.ones(tl.NB, bool)
    hp2, hn2 = hp.copy(), hn.copy()
    hp2[10], hn2[10] = 1, 50
    s2 = tl.iso_loglr(hp2, hn2)
    assert np.allclose(tl.interp_loglr(s2, x, full), tl.interp_loglr(s2, x))


def test_the_bootstrap_interpolates_over_occupied_bins_only():
    hp = np.zeros(tl.NB)
    hn = np.zeros(tl.NB)
    hn[0:10], hp[0:10] = 50, 1
    hp[11:], hn[11:] = 5, 5
    comps = {
        "A": (["c1"], hp[None, :], hn[None, :]),
        "PI": (["c1"], (hp + hn)[None, :], np.ones((1, len(tl.LX)))),
    }
    b = tl.Boot(comps, nboot=0, seed=1)
    step = tl.iso_loglr(hp, hn)
    want = tl.interp_loglr(step, tl.FINE, hp + hn > 0)
    assert np.allclose(b.Lfine["A"][0], want)


def test_binary_calls_count_g_at_or_above_the_cut_as_disordered():
    # one replicate row: 2 positives and 1 negative in the bin of the cut itself (G = 0.35),
    # 1 positive and 3 negatives at G = 0.10; the call is G >= 0.35
    hp = np.zeros((1, tl.NB))
    hn = np.zeros((1, tl.NB))
    hp[0, 35], hn[0, 35] = 2, 1
    hp[0, 10], hn[0, 10] = 1, 3
    tp, fp, fn, tn = tl.binary_counts(hp, hn, hp.sum(1), hn.sum(1), 0.35)
    assert (tp.tolist(), fp.tolist(), fn.tolist(), tn.tolist()) == (
        [2.0],
        [1.0],
        [1.0],
        [3.0],
    )
    want = (2 * 3 - 1 * 1) / np.sqrt(3 * 3 * 4 * 4)
    assert tl.mcc(tp, fp, fn, tn).tolist() == [want]


def test_mcc_is_nan_when_a_margin_is_empty():
    # no negative calls at all: the MCC is undefined, not an error
    one = np.array([1.0])
    zero = np.array([0.0])
    assert np.isnan(tl.mcc(one, one, zero, zero)).all()

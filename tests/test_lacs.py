"""Tests for the LACS (Linear Analysis of Chemical Shifts) module.

* Offset recovery from synthetic shifts, the LACS random-coil values with
  Gaussian noise, corrupted with known referencing offsets (Reid Alderson's
  benchmark idea).
* The ``_NCORR`` table against its source, ordN.m (issue #17).
* The port against what BMRB's MATLAB program wrote for 2m07_1_A, and its
  ``robustfit`` against MATLAB's.
* The input rules, outlier passes and slope rule of ord.m and ordN.m.
"""

from pathlib import Path

import numpy as np
import pytest

from trizod.lacs import compute_lacs_offsets, lacs
from trizod.lacs.lacs import _robustfit

# A realistic 80-residue sequence (ubiquitin-like)
_SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
_SEQ_NUMS = np.arange(1, len(_SEQ) + 1)

# Random coil shifts of the LACS reference table: CA, CB, HA, C', H, N. A copy
# of lacs._RC_SHIFTS on purpose: the synthetic data must not move with an edit
# to the table under test.
_RC = {
    "A": (52.5, 19.1, 4.32, 177.8, 8.24, 123.8),
    "C": (58.2, 28.0, 4.55, 174.6, 8.32, 118.8),
    "D": (54.2, 41.1, 4.64, 176.3, 8.34, 120.4),
    "E": (56.6, 29.9, 4.35, 176.6, 8.42, 120.2),
    "F": (57.7, 39.6, 4.62, 175.8, 8.30, 120.3),
    "G": (45.1, 0.0, 3.96, 174.9, 8.33, 108.8),
    "H": (55.0, 29.0, 4.73, 174.1, 8.42, 118.2),
    "I": (61.1, 38.8, 4.17, 176.4, 8.00, 119.9),
    "K": (56.2, 33.1, 4.32, 176.6, 8.29, 120.4),
    "L": (55.1, 42.4, 4.34, 177.6, 8.16, 121.8),
    "M": (55.4, 32.9, 4.48, 176.3, 8.28, 119.6),
    "N": (53.1, 38.9, 4.74, 175.2, 8.40, 118.7),
    "P": (63.3, 32.1, 4.42, 177.3, 0.00, 0.0),
    "Q": (55.7, 29.4, 4.34, 176.0, 8.32, 119.8),
    "R": (56.0, 30.9, 4.34, 176.3, 8.23, 120.5),
    "S": (58.3, 63.8, 4.47, 174.6, 8.31, 115.7),
    "T": (61.8, 69.8, 4.35, 174.7, 8.15, 113.6),
    "V": (62.2, 32.9, 4.12, 176.3, 8.03, 119.2),
    "W": (57.5, 29.6, 4.66, 176.1, 8.25, 121.3),
    "Y": (57.9, 38.8, 4.55, 175.9, 8.12, 120.3),
}


def _generate_shifts(seq, secondary_noise_std=0.0, rng=None):
    """Generate synthetic shifts from random coil + optional Gaussian noise.

    The noise has standard deviation ``secondary_noise_std`` (ppm), a tenth of
    it for HA and a twentieth for H. Gly gets no CB and Pro no H or N.
    Returns dict of arrays keyed by atom type.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    def noisy(value, scale=1.0):
        if not secondary_noise_std:
            return value
        return value + rng.normal(0, secondary_noise_std * scale)

    n = len(seq)
    ca = np.full(n, np.nan)
    cb = np.full(n, np.nan)
    ha = np.full(n, np.nan)
    co = np.full(n, np.nan)
    h = np.full(n, np.nan)
    n_arr = np.full(n, np.nan)

    # one draw per shift, in this order: the data depend on it
    for i, aa in enumerate(seq):
        if aa not in _RC:
            continue
        rc = _RC[aa]
        ca[i] = noisy(rc[0])
        if aa != "G":  # Gly has no CB
            cb[i] = noisy(rc[1])
        ha[i] = noisy(rc[2], 0.1)
        co[i] = noisy(rc[3])
        if aa != "P":  # Pro has no HN
            h[i] = noisy(rc[4], 0.05)
            n_arr[i] = noisy(rc[5])

    return {"CA": ca, "CB": cb, "HA": ha, "C": co, "H": h, "N": n_arr}


def _corrupt_shifts(shifts, offsets):
    """Add known offsets to shifts (simulating referencing error)."""
    corrupted = {}
    for atom, arr in shifts.items():
        if atom in offsets:
            corrupted[atom] = arr + offsets[atom]
        else:
            corrupted[atom] = arr.copy()
    return corrupted


class TestLacsBasic:
    """Basic sanity tests."""

    def test_correctly_referenced_returns_near_zero(self):
        """Correctly referenced shifts with realistic spread → offsets near zero."""
        # LACS needs secondary shift variance to work; pure random coil has
        # zero spread on the X-axis (CA-CB secondary).  Use small noise to
        # simulate a typical protein's secondary shift distribution.
        shifts = _generate_shifts(
            _SEQ, secondary_noise_std=1.5, rng=np.random.default_rng(42)
        )
        offsets = compute_lacs_offsets(_SEQ, _SEQ_NUMS, shifts)

        for atom in ["CA", "CB", "C", "HA"]:
            assert offsets[atom] is not None, f"Expected offset for {atom}"
            assert abs(offsets[atom]) < 1.0, (
                f"{atom} offset {offsets[atom]} too large for correct reference"
            )

    def test_too_few_residues_returns_none(self):
        """Short sequence should return None for all offsets."""
        short_seq = "ACDEF"
        short_nums = np.arange(1, 6)
        shifts = _generate_shifts(short_seq)
        offsets = compute_lacs_offsets(short_seq, short_nums, shifts)

        for atom in ["CA", "CB", "C", "HA", "H", "N"]:
            assert offsets[atom] is None

    def test_missing_ca_cb_returns_none(self):
        """If CA or CB missing, all offsets should be None."""
        shifts = _generate_shifts(_SEQ)
        del shifts["CB"]
        offsets = compute_lacs_offsets(_SEQ, _SEQ_NUMS, shifts)

        for atom in offsets:
            assert offsets[atom] is None


class TestLacsSyntheticBenchmark:
    """Reid Alderson's synthetic benchmark: corrupt and recover offsets."""

    @pytest.mark.parametrize(
        "corrupt_offsets",
        [
            {"CA": 2.0, "CB": 2.0, "C": 2.0, "HA": 0.0},
            {"CA": -1.8, "CB": -1.8, "C": 0.6, "HA": -0.1},
            {"CA": 4.5, "CB": 4.5, "C": 1.5, "HA": 0.3},
        ],
        ids=["moderate-13C", "mixed-offsets", "large-13C"],
    )
    def test_13c_offset_recovery_clean(self, corrupt_offsets):
        """Recover known 13C offsets from shifts with mild secondary spread."""
        shifts = _generate_shifts(
            _SEQ, secondary_noise_std=1.0, rng=np.random.default_rng(42)
        )
        corrupted = _corrupt_shifts(shifts, corrupt_offsets)
        recovered = compute_lacs_offsets(_SEQ, _SEQ_NUMS, corrupted)

        for atom in ["CA", "CB", "C", "HA"]:
            if atom in corrupt_offsets:
                expected = corrupt_offsets[atom]
                assert recovered[atom] is not None, f"No offset recovered for {atom}"
                assert abs(recovered[atom] - expected) < 0.5, (
                    f"{atom}: expected ~{expected}, got {recovered[atom]}"
                )

    @pytest.mark.parametrize(
        "corrupt_offsets",
        [
            {"CA": 2.0, "CB": 2.0, "C": 2.0, "HA": 0.0},
            {"CA": -1.8, "CB": -1.8, "C": 0.6, "HA": -0.1},
        ],
        ids=["moderate-13C", "mixed-offsets"],
    )
    def test_13c_offset_recovery_noisy(self, corrupt_offsets):
        """Recover offsets with Gaussian noise simulating secondary structure."""
        shifts = _generate_shifts(
            _SEQ, secondary_noise_std=2.0, rng=np.random.default_rng(123)
        )
        corrupted = _corrupt_shifts(shifts, corrupt_offsets)
        recovered = compute_lacs_offsets(_SEQ, _SEQ_NUMS, corrupted)

        for atom in ["CA", "CB"]:
            if atom in corrupt_offsets:
                expected = corrupt_offsets[atom]
                assert recovered[atom] is not None, f"No offset recovered for {atom}"
                # Wider tolerance for noisy data
                assert abs(recovered[atom] - expected) < 1.5, (
                    f"{atom}: expected ~{expected}, got {recovered[atom]}"
                )

    def test_ca_cb_offsets_equal(self):
        """CA and CB offsets should be identical (shared 13C reference)."""
        shifts = _generate_shifts(
            _SEQ, secondary_noise_std=1.0, rng=np.random.default_rng(42)
        )
        corrupted = _corrupt_shifts(shifts, {"CA": 1.5, "CB": 1.5})
        recovered = compute_lacs_offsets(_SEQ, _SEQ_NUMS, corrupted)

        assert recovered["CA"] is not None
        assert recovered["CB"] is not None
        assert abs(recovered["CA"] - recovered["CB"]) < 0.3, (
            f"CA ({recovered['CA']}) and CB ({recovered['CB']}) should be near-equal"
        )

    def test_hb_gets_no_offset(self):
        """No LACS relation covers HB: the key is there, the value is None."""
        shifts = _generate_shifts(
            _SEQ, secondary_noise_std=1.0, rng=np.random.default_rng(42)
        )
        recovered = compute_lacs_offsets(_SEQ, _SEQ_NUMS, shifts)

        assert recovered["HA"] is not None
        assert "HB" in recovered and recovered["HB"] is None

    def test_zero_offset_detected(self):
        """No corruption → offset near zero (false positive check)."""
        shifts = _generate_shifts(
            _SEQ, secondary_noise_std=1.5, rng=np.random.default_rng(99)
        )
        recovered = compute_lacs_offsets(_SEQ, _SEQ_NUMS, shifts)

        for atom in ["CA", "CB"]:
            assert recovered[atom] is not None
            assert abs(recovered[atom]) < 1.0, (
                f"{atom} offset {recovered[atom]} too large for zero corruption"
            )


# ordN.m preceding-residue correction ``Ncorr`` table, exactly as published in
# the BMRB LACS source (github.com/bmrb-io/LACS/ordN.m), AA order
# ACDEFGHIKLMNPQRSTVWY.  Columns are the RAW (N, HN) values; ordN.m then applies
# ``Ncorr_N -= 1.486`` and ``Ncorr_HN -= 0.005`` before use.
_ORDN_RAW = {
    "A": (0.0, 0.00), "C": (3.5, 0.17), "D": (1.6, 0.04), "E": (2.0, 0.10),
    "F": (3.2, 0.04), "G": (0.8, -0.04), "H": (2.6, 0.13), "I": (5.0, 0.13),
    "K": (2.4, 0.08), "L": (1.8, 0.02), "M": (1.9, 0.06), "N": (1.5, 0.04),
    "P": (1.2, 0.16), "Q": (2.1, 0.10), "R": (2.2, 0.10), "S": (2.7, 0.08),
    "T": (3.2, 0.09), "V": (4.7, 0.14), "W": (3.6, -0.08), "Y": (3.6, 0.01),
}  # fmt: skip
_ORDN_NCORR_N = {aa: raw_n - 1.486 for aa, (raw_n, _) in _ORDN_RAW.items()}
_ORDN_NCORR_HN = {aa: raw_hn - 0.005 for aa, (_, raw_hn) in _ORDN_RAW.items()}


def _inject_ncorr_effect(shifts, seq, table_n, table_hn):
    """Add a preceding-residue (i-1) effect to N/HN, simulating the real effect
    that ordN.m's Ncorr correction is meant to remove."""
    out = {atom: arr.copy() for atom, arr in shifts.items()}
    for i in range(1, len(seq)):
        prev = seq[i - 1]
        if not np.isnan(out["N"][i]):
            out["N"][i] += table_n.get(prev, 0.0)
        if not np.isnan(out["H"][i]):
            out["H"][i] += table_hn.get(prev, 0.0)
    return out


class TestNCorrProvenance:
    """Issue #17: the _NCORR preceding-residue table must match its cited
    source, BMRB ordN.m (raw Ncorr minus the documented 1.486 / 0.005)."""

    def test_ncorr_matches_ordn_source(self):
        for aa in _ORDN_RAW:
            got_hn, got_n = lacs._NCORR[aa]
            assert got_n == pytest.approx(_ORDN_NCORR_N[aa], abs=1e-6), (
                f"{aa} N: {got_n} != ordN.m {_ORDN_NCORR_N[aa]}"
            )
            assert got_hn == pytest.approx(_ORDN_NCORR_HN[aa], abs=1e-6), (
                f"{aa} HN: {got_hn} != ordN.m {_ORDN_NCORR_HN[aa]}"
            )


class TestNOffsetCompositionIndependence:
    """The recovered 15N offset must not depend on amino-acid composition once
    the (ordN.m) preceding-residue effect has been correctly subtracted.  A
    wrong Ncorr table leaves a composition-dependent residual (issue #17)."""

    def _n_offset(self, seq, rng_seed):
        seq_nums = np.arange(1, len(seq) + 1)
        base = _generate_shifts(
            seq, secondary_noise_std=1.0, rng=np.random.default_rng(rng_seed)
        )
        shifts = _inject_ncorr_effect(base, seq, _ORDN_NCORR_N, _ORDN_NCORR_HN)
        return compute_lacs_offsets(seq, seq_nums, shifts)["N"]

    def test_n_offset_independent_of_preceding_composition(self):
        # Two correctly-referenced proteins carrying the true ordN.m preceding
        # effect but with opposite-extreme preceding residues (Ala vs Ile: the
        # min/max Ncorr_N entries).  Same rng seed for both so composition is the
        # only difference between the two recovered offsets.
        off_ala = self._n_offset("A" * 50, rng_seed=7)
        off_ile = self._n_offset("I" * 50, rng_seed=7)

        assert off_ala is not None and off_ile is not None
        # With the faithful table the effect cancels and both recover the same
        # offset; the wrong table gives a >4 ppm composition-dependent split.
        assert abs(off_ala - off_ile) < 0.5, (
            f"N offset depends on composition: Ala-rich={off_ala}, "
            f"Ile-rich={off_ile} (Δ={off_ala - off_ile:.2f})"
        )

    def test_n_offset_zero_for_heterogeneous_composition(self):
        # Homopolymers only exercise a *constant* preceding effect.  A mixed
        # sequence exercises the composition-*varying* case the Ncorr table
        # actually targets: with the faithful table the per-residue effect
        # cancels position-by-position, so a correctly-referenced protein still
        # recovers ~0.  (Gly/His are excluded as preceding residues and Pro has
        # no amide, so they are left out of the repeat unit.)
        seq = "ADEFIKLMNQRSTVWY" * 4
        off = self._n_offset(seq, rng_seed=7)
        assert off is not None
        assert abs(off) < 0.5, f"N offset for correctly-referenced protein: {off}"


# A real 13C fit from BMRB entry 10157 (42-residue peptide, 33 CA / 28 CB
# assignments). The solver used up to v0.4.2 needed 101 iterations here, and
# its old 50-iteration cap left the intercept 0.13 ppm from the converged value
# (issue #22). The MATLAB robustfit port settles in under 10.
_SLOW_X = np.array([
    0.18700000000000117, -1.573999999999998, -1.1880000000000024,
    2.1579999999999977, 2.9379999999999953, 4.147999999999996,
    -3.4310000000000045, -3.6950000000000003, 1.8539999999999957,
    3.7509999999999977, 4.942999999999994, 4.947000000000003,
    5.493999999999993, 5.300999999999998, 4.192999999999998,
    5.193000000000001, 3.228999999999999, 3.2279999999999944,
    3.117999999999995, 0.20700000000000074, 0.6610000000000014,
    0.04000000000000625,
])  # fmt: skip

_SLOW_Y = np.array([
    0.46000000000000085, -0.4540000000000006, -0.41799999999999926,
    1.9059999999999988, 2.354999999999997, 2.9549999999999983,
    -0.8719999999999999, -0.3400000000000034, 2.1899999999999977,
    2.6060000000000016, 3.3589999999999947, 3.1230000000000047,
    2.9919999999999973, 3.9919999999999973, 3.1370000000000005,
    4.371000000000002, 3.067999999999998, 2.4069999999999965,
    1.9450000000000003, 0.1769999999999996, 0.757000000000005,
    0.21100000000000563,
])  # fmt: skip


# The CA points with X > -1 of BMRB entry 10084 (chain 1), to the printed
# 0.001 ppm. Here the bisquare iterations never settle: the intercept jumps
# between about 0.0375 and 0.0400 ppm from one iteration to the next. So the
# iteration limit decides the result, and MATLAB's is 50.
_OSC_X = np.array([
    -0.205, 0.176, -0.418, -0.351, 0.408, 5.704, 0.967, 0.519, 0.745, 2.708,
    -0.996, 0.783, 3.341, 3.166, 1.620, -0.393, 2.709, 6.810, 3.912, -0.164,
    -0.995, 1.595, -0.240, 0.328, 4.790, 1.122, 1.978, -0.220, 0.844, 2.689,
    1.659, -0.436, 0.752, -0.079, 0.145, 0.186, 0.500, 0.458, 0.028, -0.351,
    -0.222, 0.619, 0.389, 0.501, 0.468, 0.624, 0.025, 0.914, 0.885, 0.877,
    1.212, 0.821, 1.184, 0.592, 0.355, 0.212, 0.119, -0.337, 0.007, -0.285,
])  # fmt: skip

_OSC_Y = np.array([
    0.008, 0.278, -0.122, -0.018, 0.247, 4.251, -0.847, 0.297, 0.224, 1.228,
    1.885, 0.860, 3.122, 2.045, 2.061, -0.464, 3.310, 5.689, 2.818, 1.018,
    -0.581, 1.024, 0.040, 1.828, 2.329, -0.998, 0.498, -1.035, 0.985, 2.312,
    0.941, -0.351, 0.665, -0.042, 0.236, 0.163, 0.314, 0.244, -0.047, -0.301,
    -0.106, 0.303, 0.311, 0.521, 0.217, 0.460, 0.173, 0.345, 0.756, 0.441,
    1.039, 0.444, 0.902, 0.457, 0.264, 0.263, 0.092, -0.070, 0.044, 0.103,
])  # fmt: skip


class TestRobustFitIterationLimit:
    """_robustfit stops after 50 iterations, as MATLAB's robustfit (iterlim)."""

    def test_stops_where_matlab_stops(self):
        # MATLAB's result after 50 iterations, from a line-by-line translation
        # of statrobustfit (the review of December 2026).
        intercept, slope, _ = _robustfit(_OSC_X, _OSC_Y)
        assert intercept == pytest.approx(0.0374820, abs=1e-6)
        assert slope == pytest.approx(0.7170302, abs=1e-6)

    def test_the_limit_decides_this_fit(self):
        a50 = _robustfit(_OSC_X, _OSC_Y)[0]
        for n in (49, 51, 200):
            assert abs(_robustfit(_OSC_X, _OSC_Y, max_iter=n)[0] - a50) > 5e-4, n

    def test_the_issue_22_fit_converges_within_the_limit(self):
        # The 10157 fit, cut short by the old solver (issue #22), reaches the
        # value of a far tighter and longer run.
        intercept, slope, _ = _robustfit(_SLOW_X, _SLOW_Y)
        ref_intercept, ref_slope, _ = _robustfit(
            _SLOW_X, _SLOW_Y, max_iter=100_000, tol=1e-14
        )
        assert intercept == pytest.approx(ref_intercept, abs=1e-6)
        assert slope == pytest.approx(ref_slope, abs=1e-6)


# ---------------------------------------------------------------------------
# The port against the BMRB MATLAB program (ord.m, ordN.m)
# ---------------------------------------------------------------------------

# Input/output pair shipped with the BMRB LACS source (github.com/bmrb-io/LACS).
# 2m07_1_A.lacs_in is the input matrix (seq, residue code, CA, CB, HA, C, H, N,
# pH; -100 = missing); 2m07_1_A.lacs_out is what LACS.m wrote for it.
_LACS_REF = Path(__file__).parent / "reference" / "lacs"
_MATLAB_AA = "ACDEFGHIKLMNPQRSTVWY"  # residue codes 1-20 of the input matrix
_OUT_ATOM = {"CA": "CA", "CB": "CB", "HA": "HA", "CO": "C", "HN": "H", "NH": "N"}
_ATOMS = ["CA", "CB", "HA", "C", "H", "N"]  # input columns 3-8 and OFFVALUES order


def _read_lacs_in(path):
    rows = np.loadtxt(path)
    seq = "".join(_MATLAB_AA[int(c) - 1] if 1 <= c <= 20 else "X" for c in rows[:, 1])
    vals = np.where(rows[:, 2:8] <= -90, np.nan, rows[:, 2:8])
    obs = {atom: vals[:, j].copy() for j, atom in enumerate(_ATOMS)}
    return seq, rows[:, 0].astype(int), obs


def _read_lacs_out(path):
    """Points (code 0 outlier, 1 normal), line end points (2, 3), offsets."""
    points, ends, offsets = {}, {}, {}
    for line in path.read_text().splitlines():
        f = line.split()
        if f and f[0] == "OFFVALUES:":
            for atom, v in zip(_ATOMS, f[1:]):
                offsets[atom] = (
                    None if v.startswith("-") and set(v) == {"-"} else float(v)
                )
        elif len(f) == 7 and f[2] == "CA-CB":
            atom = _OUT_ATOM[f[3]]
            seq_no, x, y, code = int(f[0]), float(f[4]), float(f[5]), int(f[6])
            if code in (0, 1):
                points.setdefault(atom, {})[seq_no] = (x, y, code)
            else:
                ends.setdefault(atom, {}).setdefault(code, []).append((x, y))
    return points, ends, offsets


def _as_printed(fit, nums):
    """{seq number: (x, y, code)} as LACS.m prints the points of one fit."""
    return {
        int(nums[i]): (x, y, 0 if out else 1)
        for i, x, y, out in zip(fit.index, fit.x, fit.y, fit.outlier)
    }


_13C_FITS = [
    ("CA", lacs._RC_CA, 1.0),
    ("CB", lacs._RC_CB, 1.0),
    ("C", lacs._RC_CO, 6.0),
]


class TestMatlabReference:
    """The port reproduces what LACS.m wrote for 2m07_1_A (pH 7)."""

    @pytest.fixture(scope="class")
    def ref(self):
        seq, nums, obs = _read_lacs_in(_LACS_REF / "2m07_1_A.lacs_in")
        points, ends, offsets = _read_lacs_out(_LACS_REF / "2m07_1_A.lacs_out")
        return seq, nums, obs, points, ends, offsets

    def test_13c_offsets(self, ref):
        # MATLAB prints -intercept, TriZOD keeps +intercept.
        seq, nums, obs, _, _, matlab = ref
        ours = compute_lacs_offsets(seq, nums, obs)
        for atom in ("CA", "CB", "C"):
            assert ours[atom] == pytest.approx(-matlab[atom], abs=1e-9), atom
        assert matlab["HA"] is None and ours["HA"] is None  # no HA in the input

    @pytest.mark.parametrize(("atom", "col", "thr"), _13C_FITS)
    def test_13c_points_and_outliers(self, ref, atom, col, thr):
        seq, nums, obs, points, _, _ = ref
        fit = lacs._fit_13c(
            seq, nums, obs["CA"], obs["CB"], obs[atom], col, two_line_threshold=thr
        )
        ours = _as_printed(fit, nums)
        assert ours.keys() == points[atom].keys()
        for k, (x, y, code) in points[atom].items():
            assert ours[k][0] == pytest.approx(x, abs=0.0051), k
            assert ours[k][1] == pytest.approx(y, abs=0.0051), k
            assert ours[k][2] == code, k

    @pytest.mark.parametrize(("atom", "col", "thr"), _13C_FITS)
    def test_13c_lines(self, ref, atom, col, thr):
        """Both lines pass through MATLAB's printed end points (code 2: the
        line through X < t, code 3: the line through X > -t)."""
        seq, nums, obs, _, ends, _ = ref
        fit = lacs._fit_13c(
            seq, nums, obs["CA"], obs["CB"], obs[atom], col, two_line_threshold=thr
        )
        for code, line in ((2, fit.lines[0]), (3, fit.lines[1])):
            intercept, slope = line
            for x, y in ends[atom][code]:
                assert intercept + slope * x == pytest.approx(y, abs=0.01)

    @pytest.mark.parametrize("atom", ["H", "N"])
    def test_n_points_and_outliers(self, ref, atom):
        """Same points, and the same ones removed before the final fit."""
        seq, nums, obs, points, _, _ = ref
        fit = lacs._fit_n(seq, nums, obs["CA"], obs["CB"], obs[atom], atom)
        ours = _as_printed(fit, nums)
        assert ours.keys() == points[atom].keys()
        for k, (x, y, code) in points[atom].items():
            assert ours[k][0] == pytest.approx(x, abs=0.0051), k
            assert ours[k][1] == pytest.approx(y, abs=0.0051), k
            assert ours[k][2] == code, k

    def test_hn_line(self, ref):
        """The HN slope lies in its band: the robust fit itself."""
        seq, nums, obs, _, ends, matlab = ref
        fit = lacs._fit_n(seq, nums, obs["CA"], obs["CB"], obs["H"], "H")
        assert not fit.constrained
        intercept, slope = fit.lines[0]
        for x, y in ends["H"][2]:
            assert intercept + slope * x == pytest.approx(y, abs=0.01)
        # MATLAB's printed offset is -intercept - 0.049 (dropped here, issue #20)
        assert -intercept - 0.049 == pytest.approx(matlab["H"], abs=0.005 + 1e-9)

    def test_n_line(self, ref):
        """MATLAB holds the N slope at its bound and refits on the points it
        had before its last Mahalanobis pass, low-weight points still in. The
        port refits on the points it kept instead (a documented departure):
        on those last-pass points it gives MATLAB's line, and its own line
        stays within 0.1 ppm of it."""
        seq, nums, obs, _, ends, matlab = ref
        fit = lacs._fit_n(seq, nums, obs["CA"], obs["CB"], obs["N"], "N")
        assert fit.constrained
        bounds = lacs._N_SLOPE["N"][2]
        _, last_pass = lacs._trim_ordn(fit.x, fit.y)
        a_m, b_m = lacs._bounded_line_fit(fit.x[last_pass], fit.y[last_pass], bounds)
        for xe, ye in ends["N"][2]:
            assert a_m + b_m * xe == pytest.approx(ye, abs=0.01)
        # MATLAB's printed offset is -intercept - 0.465 (dropped here, issue #20)
        assert -a_m - 0.465 == pytest.approx(matlab["N"], abs=0.005 + 1e-9)
        intercept, slope = fit.lines[0]
        kept = ~fit.outlier
        assert (intercept, slope) == pytest.approx(
            lacs._bounded_line_fit(fit.x[kept], fit.y[kept], bounds), abs=1e-12
        )
        for xe, ye in ends["N"][2]:
            assert intercept + slope * xe == pytest.approx(ye, abs=0.1)


class TestRobustfitMatlab:
    """_robustfit is MATLAB's robustfit (statrobustfit) with the bisquare."""

    def test_mathworks_example(self):
        """MathWorks' robustfit example: x = 1:10, y = 10 - 2x + randn(10, 1)
        after rng('default'), y(10) = 0. Documented results: regress 7.8518 /
        -1.3644, robustfit 8.4504 / -1.5278."""
        noise = np.array(
            [0.5377, 1.8339, -2.2588, 0.8622, 0.3188,
             -1.3077, -0.4336, 0.3426, 3.5784, 2.7694]
        )  # fmt: skip
        x = np.arange(1.0, 11.0)
        y = 10 - 2 * x + noise
        y[9] = 0.0
        design = np.column_stack([np.ones(10), x])
        ols = np.linalg.lstsq(design, y, rcond=None)[0]
        assert ols == pytest.approx([7.8518, -1.3644], abs=1e-4)  # MATLAB's data

        intercept, slope, _ = _robustfit(x, y)

        assert intercept == pytest.approx(8.4504, abs=2e-4)
        assert slope == pytest.approx(-1.5278, abs=2e-4)

    def test_weights_follow_statrobustfit(self):
        """w = bisquare(r_adj / (4.685 s)): r_adj = r / sqrt(1 - h) with h from
        the unweighted design (at most 0.9999), s = median of |r_adj| without
        its smallest value, over 0.6745."""
        intercept, slope, w = _robustfit(_SLOW_X, _SLOW_Y)

        design = np.column_stack([np.ones(len(_SLOW_X)), _SLOW_X])
        h = np.minimum(
            0.9999, np.diag(design @ np.linalg.inv(design.T @ design) @ design.T)
        )
        r_adj = (_SLOW_Y - intercept - slope * _SLOW_X) / np.sqrt(1 - h)
        s = np.median(np.sort(np.abs(r_adj))[1:]) / 0.6745
        u = r_adj / (4.685 * s)
        expected = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)
        assert w == pytest.approx(expected, abs=1e-6)


def _chain_13c(points):
    """(residue, x, y) per residue -> seq, seq_nums, CA, CB, C' whose LACS C'
    points are exactly (x, y)."""
    rc = lacs._RC_SHIFTS
    seq = "".join(aa for aa, _, _ in points)
    ca = np.array([rc[aa][lacs._RC_CA] + x / 2 for aa, x, _ in points])
    cb = np.array([rc[aa][lacs._RC_CB] - x / 2 for aa, x, _ in points])
    co = np.array([rc[aa][lacs._RC_CO] + y for aa, _, y in points])
    return seq, np.arange(1, len(seq) + 1), ca, cb, co


def _line_points(n, intercept=0.3, slope=0.25, x_range=(-5.0, 5.0), seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(*x_range, n)
    return x, intercept + slope * x + rng.normal(0, 0.2, n)


def _fit_c(points, threshold=6.0):
    seq, nums, ca, cb, co = _chain_13c(points)
    return lacs._fit_13c(
        seq, nums, ca, cb, co, lacs._RC_CO, two_line_threshold=threshold
    )


class TestInputRules13C:
    """ord.m's input checks, |X| filter, line rule; no outlier removal."""

    def test_x_filter(self):
        x, y = _line_points(30)
        x[3] = -10.0  # kept: |X| <= 10
        pts = [("A", xi, yi) for xi, yi in zip(x, y)]
        folded = pts + [("A", 10.5, 30.0)]  # a folded CA peak, far off

        fit, fit_folded = _fit_c(pts), _fit_c(folded)

        assert -10.0 in fit_folded.x and 10.5 not in fit_folded.x
        assert fit_folded.offset == fit.offset

    @pytest.mark.parametrize(
        ("n_ala", "n_cys", "fitted"),
        [(21, 0, True), (20, 0, False), (20, 1, True), (19, 2, False)],
    )
    def test_minimum_counts(self, n_ala, n_cys, fitted):
        """More than 20 residues with CA, CB and the target shift, Cys, Gly and
        Pro included; at least 20 once those are dropped."""
        x, y = _line_points(n_ala)
        pts = [("A", xi, yi) for xi, yi in zip(x, y)] + [("C", 0.5, 0.5)] * n_cys
        fit = _fit_c(pts)
        assert (fit is not None and fit.offset is not None) == fitted

    def test_line_needs_more_than_ten_points(self):
        """A line is fitted only with more than 10 points; the offset is the
        mean of the lines that exist."""
        rng = np.random.default_rng(1)
        strand = [("A", -3.0 + 0.1 * i, -0.5 + rng.normal(0, 0.1)) for i in range(10)]
        helix = [("A", 2.0 + 0.2 * i, 0.8 + rng.normal(0, 0.1)) for i in range(15)]

        fit = _fit_c(strand + helix, threshold=1.0)
        assert fit.lines[0] is None and fit.lines[1] is not None
        hx = np.array([p[1] for p in helix])
        hy = np.array([p[2] for p in helix])
        intercept, _, _ = _robustfit(hx, hy)
        assert fit.offset == pytest.approx(round(intercept, 2), abs=1e-9)

        fit11 = _fit_c(strand + [("A", -1.5, -0.4)] + helix, threshold=1.0)
        assert fit11.lines[0] is not None and fit11.lines[1] is not None

    def test_no_line_no_offset(self):
        rng = np.random.default_rng(2)
        pts = [("A", -3 + rng.normal(0, 0.3), -0.5) for _ in range(10)]
        pts += [("A", 3 + rng.normal(0, 0.3), 0.5) for _ in range(10)]
        pts += [("C", 0.0, 0.0)]  # 21 residues, 20 after Cys goes
        fit = _fit_c(pts, threshold=1.0)
        assert fit is not None and fit.offset is None
        assert fit.lines == (None, None)

    def test_outliers_stay_in_the_fit(self):
        """ord.m only marks Mahalanobis outliers; both lines see every point."""
        x, y = _line_points(40, seed=3)
        y[5] += 6.0
        fit = _fit_c([("A", xi, yi) for xi, yi in zip(x, y)], threshold=1.0)
        assert fit.outlier[5]

        a1, _, _ = _robustfit(x[x < 1.0], y[x < 1.0])
        a2, _, _ = _robustfit(x[x > -1.0], y[x > -1.0])
        assert fit.offset == pytest.approx(round((a1 + a2) / 2, 2), abs=1e-9)

    def test_outlier_flag_uses_squared_distance(self):
        rng = np.random.default_rng(4)
        x, y = rng.normal(size=(2, 60))
        x[:4] = [4.0, 3.6, 3.3, 3.1]
        fit = _fit_c([("A", xi, yi) for xi, yi in zip(x, y)])

        data = np.column_stack([x, y])
        diff = data - data.mean(axis=0)
        d2 = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(np.cov(data.T)), diff)
        assert lacs._mahal_sq(x, y) == pytest.approx(d2, rel=1e-9)
        squared = d2 > 0.8 * d2.max()
        unsquared = np.sqrt(d2) > 0.8 * np.sqrt(d2.max())
        assert squared.sum() < unsquared.sum()  # the data tell the two apart
        assert list(fit.outlier) == list(squared)


def _chain_n(x, y, atom="N"):
    """All-Ala chain whose N (or HN) pairs are exactly (x, y): residue i carries
    x in its CA - CB, residue i + 1 carries y in N or HN."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x) + 1
    col = lacs._RC_N if atom == "N" else lacs._RC_H
    ncol = lacs._NCORR_N if atom == "N" else lacs._NCORR_H
    cacb = x + lacs._RC_CACB["A"]
    ca, cb, target = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ca[:-1], cb[:-1] = 60 + cacb / 2, 60 - cacb / 2
    target[1:] = lacs._RC_SHIFTS["A"][col] + lacs._NCORR["A"][ncol] + y
    return "A" * n, np.arange(1, n + 1), ca, cb, target


class TestNFit:
    """ordN.m: > 20 pairs, own CA-CB column, repeated Mahalanobis passes,
    weight-based removal, slope band."""

    def test_x_uses_ordn_cacb_column(self):
        seq, nums, ca, cb, target = _chain_n(np.linspace(-4, 4, 25), np.zeros(25))
        fit = lacs._fit_n(seq, nums, ca, cb, target, "N")
        assert fit.x == pytest.approx(np.linspace(-4, 4, 25), abs=1e-9)
        assert lacs._RC_CACB["A"] == 33.6  # ordN.m; CA - CB of the table is 33.4

    def test_another_preceding_residue_table_is_passed_not_patched(self):
        """``ncorr`` replaces ``_NCORR`` for one call: the same table gives the
        same offset, one whose N corrections are 0.5 ppm higher one 0.5 ppm
        lower, and ``_NCORR`` is left as it is."""
        x, y = _line_points(25, intercept=0.2, slope=-0.4)
        seq, nums, ca, cb, target = _chain_n(x, y)
        obs = {"CA": ca, "CB": cb, "N": target}
        table = dict(lacs._NCORR)
        default = lacs.compute_lacs_offsets(seq, nums, obs)["N"]
        assert lacs.compute_lacs_offsets(seq, nums, obs, ncorr=table)["N"] == default
        raised = {aa: (h, n + 0.5) for aa, (h, n) in lacs._NCORR.items()}
        shifted = lacs.compute_lacs_offsets(seq, nums, obs, ncorr=raised)["N"]
        assert shifted == pytest.approx(default - 0.5, abs=1e-9)
        assert table == lacs._NCORR

    @pytest.mark.parametrize(("n_pairs", "fitted"), [(21, True), (20, False)])
    def test_minimum_pairs(self, n_pairs, fitted):
        x, y = _line_points(n_pairs, intercept=0.2, slope=-0.4)
        seq, nums, ca, cb, target = _chain_n(x, y)
        offset = lacs._compute_n_offset(seq, nums, ca, cb, target, "N")
        assert (offset is not None) == fitted

    def test_mahalanobis_passes_repeat_past_two_percent(self):
        """One pass at a time (squared distance > 0.99 of the largest) until
        more than 2 % of the points are gone: 3 of 100. The second mask holds
        the points at the start of the last pass (ordN.m's X, Y)."""
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(2, 100))
        far = [11, 29, 53, 71, 97]
        x[far] = [50.0, 51.0, 52.0, 53.0, 54.0]

        keep, last_pass = lacs._trim_ordn(x, y)

        assert sorted(np.where(~keep)[0]) == [53, 71, 97]
        assert sorted(np.where(~last_pass)[0]) == [71, 97]

    def test_constrained_refit_uses_the_points_kept(self):
        """With 21 pairs, one goes in the Mahalanobis pass and one by its
        weight; the robust line is fitted on the 19 left. Its slope, far
        outside the band, is then held there, and the bounded refit runs on
        the same 19 points. ordN.m runs it on its X, Y from the start of the
        last Mahalanobis pass, here all 21: the point 25 ppm off the line
        would be back in (the free NTAIL chain 6566_1_1_1: N 0.47 -> 1.32 ppm
        from one wrong Gly N shift)."""
        rng = np.random.default_rng(5)
        x = np.linspace(-4, 4, 21)
        y = 0.5 - 1.5 * x + rng.normal(0, 0.05, 21)
        y[0] += 25.0  # far off: the Mahalanobis pass takes it
        y[10] += 1.5  # off the line: weight below 0.2

        intercept, slope, keep, constrained = lacs._fit_ordn_line(x, y, "N")

        assert keep.sum() == 19 and not keep[0] and not keep[10]
        assert constrained
        a, b = lacs._bounded_line_fit(x[keep], y[keep], (-0.45, -0.35))
        assert (intercept, slope) == pytest.approx((a, b), abs=1e-12)
        assert slope == pytest.approx(-0.45, abs=1e-12)
        a_all, _ = lacs._bounded_line_fit(x, y, (-0.45, -0.35))
        assert a_all - intercept > 1.0  # what the far point would add

    def test_unconstrained_line_is_the_robust_fit_on_the_points_left(self):
        rng = np.random.default_rng(8)
        x = np.linspace(-6, 6, 80)
        y = 0.3 - 0.4 * x + rng.normal(0, 0.05, 80)
        y[3] += 20.0

        intercept, slope, keep, constrained = lacs._fit_ordn_line(x, y, "N")

        assert not constrained
        a, b, _ = _robustfit(x[keep], y[keep])
        assert (intercept, slope) == pytest.approx((a, b), abs=1e-12)

    @pytest.mark.parametrize(
        ("slope", "n", "helix_share", "constrained"),
        [
            (-0.40, 40, 0.5, False),  # inside the band
            (-0.80, 40, 0.5, True),  # outside, fewer than 66 points
            (-0.80, 100, 0.5, False),  # outside, enough points on both sides
            (-0.80, 100, 0.1, True),  # outside, under 15 % helix points
        ],
    )
    def test_constraint_rule(self, slope, n, helix_share, constrained):
        n_helix = int(n * helix_share)
        x = np.concatenate(
            [np.linspace(-6, -2.5, n - n_helix), np.linspace(2.5, 6, n_helix)]
        )
        y = 0.3 + slope * x + np.random.default_rng(6).normal(0, 0.05, n)
        assert lacs._fit_ordn_line(x, y, "N")[3] == constrained

    def test_bounded_fit_is_exact(self):
        from scipy.optimize import lsq_linear

        rng = np.random.default_rng(7)
        x = rng.uniform(-6, 6, 50)
        y = 0.7 - 0.9 * x + rng.normal(0, 0.3, 50)
        a, b = lacs._bounded_line_fit(x, y, (-0.45, -0.35))
        ref = lsq_linear(
            np.column_stack([np.ones(50), x]), y, bounds=([-10, -0.45], [10, -0.35])
        )
        assert (a, b) == pytest.approx(tuple(ref.x), abs=1e-8)

        y_far = y + 30.0  # the intercept bound of lsqcurvefit (+-10) is active
        a, b = lacs._bounded_line_fit(x, y_far, (-0.45, -0.35))
        ref = lsq_linear(
            np.column_stack([np.ones(50), x]), y_far, bounds=([-10, -0.45], [10, -0.35])
        )
        assert (a, b) == pytest.approx(tuple(ref.x), abs=1e-8)


def test_offsets_round_half_away_from_zero():
    """MATLAB's round(): 0.125 -> 0.13 and -0.125 -> -0.13 (Python's round
    gives 0.12)."""
    assert lacs._round_offset(0.125) == 0.13
    assert lacs._round_offset(-0.125) == -0.13
    assert lacs._round_offset(0.1249) == 0.12

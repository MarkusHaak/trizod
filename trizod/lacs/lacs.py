"""
LACS — Linear Analysis of Chemical Shifts, a port of the BMRB MATLAB program.

Detects and quantifies chemical shift referencing errors by exploiting
the linear relationship between secondary shifts.  The reference-independent
quantity (δCA − δCB)_obs − (δCA − δCB)_rc is plotted on the X-axis; the
secondary shift of each target atom on the Y-axis.  A non-zero Y-intercept
reveals the referencing offset.

Port of ord.m (13C, 1HA) and ordN.m (15N, 1HN) of github.com/bmrb-io/LACS,
with MATLAB's ``robustfit`` and ``mahal``. Three differences remain, each with
its reason in docs/lacs.md:

* the pH >= 4 random-coil table at every pH;
* no post-fit constant for 15N and 1HN (issue #20);
* a constrained 15N/1HN line is refitted on the points left after outlier
  removal, not on ordN.m's copy from the start of its last Mahalanobis pass.

The offset keeps TriZOD's sign (+intercept: subtract it to correct). Where
MATLAB stops with an error (a non-standard residue in the 13C input, too few
points left), the port skips the residue or returns no offset.

Based on:
  Wang L et al. (2005) J Biomol NMR 32:13-22  (13C, 1HA)
  Wang L & Markley JL (2009) J Biomol NMR 44:95-99  (15N, 1HN)
  MATLAB source: github.com/bmrb-io/LACS
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------

# Random coil shifts at pH >= 4 (Wishart et al. 1995), the `refCACACB` table of
# ord.m / ordN.m. ordN.m also lists Cys (reduced), Gly and Pro. The pH < 4 set of
# the MATLAB program is not used (docs/lacs.md).
# fmt: off
_RC_SHIFTS = {
    #       CA     CB     HA     CO      H      N
    "A": (52.5,  19.1,  4.32, 177.8,  8.24, 123.8),
    "C": (58.2,  28.0,  4.55, 174.6,  8.32, 118.8),
    "D": (54.2,  41.1,  4.64, 176.3,  8.34, 120.4),
    "E": (56.6,  29.9,  4.35, 176.6,  8.42, 120.2),
    "F": (57.7,  39.6,  4.62, 175.8,  8.30, 120.3),
    "G": (45.1,   0.0,  3.96, 174.9,  8.33, 108.8),
    "H": (55.0,  29.0,  4.73, 174.1,  8.42, 118.2),
    "I": (61.1,  38.8,  4.17, 176.4,  8.00, 119.9),
    "K": (56.2,  33.1,  4.32, 176.6,  8.29, 120.4),
    "L": (55.1,  42.4,  4.34, 177.6,  8.16, 121.8),
    "M": (55.4,  32.9,  4.48, 176.3,  8.28, 119.6),
    "N": (53.1,  38.9,  4.74, 175.2,  8.40, 118.7),
    "P": (63.3,  32.1,  4.42, 177.3,  0.00,   0.0),
    "Q": (55.7,  29.4,  4.34, 176.0,  8.32, 119.8),
    "R": (56.0,  30.9,  4.34, 176.3,  8.23, 120.5),
    "S": (58.3,  63.8,  4.47, 174.6,  8.31, 115.7),
    "T": (61.8,  69.8,  4.35, 174.7,  8.15, 113.6),
    "V": (62.2,  32.9,  4.12, 176.3,  8.03, 119.2),
    "W": (57.5,  29.6,  4.66, 176.1,  8.25, 121.3),
    "Y": (57.9,  38.8,  4.55, 175.9,  8.12, 120.3),
}
# fmt: on

_RC_CA = 0
_RC_CB = 1
_RC_HA = 2
_RC_CO = 3
_RC_H = 4
_RC_N = 5

# The (CA-CB) random-coil column of ordN.m's table (column 8). ordN.m takes the
# 15N/1HN regressor from it, not from CA minus CB of the table above; the two
# differ by up to 0.5 ppm (Trp 27.4 against 27.9). ord.m builds its 13C/1HA
# regressor from the CA and CB columns, so this column serves 15N/1HN only.
# fmt: off
_RC_CACB = {
    "A": 33.6, "C": 30.2, "D": 13.3, "E": 26.6, "F": 18.4, "G": 45.1, "H": 26.1,
    "I": 22.4, "K": 23.4, "L": 13.0, "M": 23.0, "N": 14.5, "P": 31.1, "Q": 26.6,
    "R": 25.5, "S": -5.2, "T": -8.0, "V": 29.4, "W": 27.4, "Y": 19.3,
}
# fmt: on

# Pre-proline corrections (`procorr` of ord.m / ordN.m), added to residue i
# when residue i+1 is Pro. ord.m's table lacks Cys, Gly and Pro, which its 13C
# analysis drops anyway. Columns: CA, CB, HA, CO, H, N
# fmt: off
_PRE_PRO = {
    "A": ( 2.0,  1.0, -0.30,  1.9,  0.05, -1.2),
    "C": ( 1.8,  0.9, -0.26,  1.6,  0.02, -1.1),
    "D": ( 2.0,  0.2, -0.29,  1.3,  0.03, -1.0),
    "E": ( 2.4,  0.7, -0.28,  1.7,  0.08, -1.5),
    "F": ( 2.1,  0.5, -0.27,  1.4,  0.17, -0.6),
    "G": ( 0.6,  0.0, -0.17,  0.4,  0.12, -0.3),
    "H": ( 1.7,  0.0, -0.30,  1.5,  0.05,  0.0),
    "I": ( 2.4,  0.1, -0.28,  1.4, -0.06, -1.8),
    "K": ( 2.0,  0.5, -0.29,  1.8,  0.11, -1.2),
    "L": ( 2.0,  0.7, -0.34,  1.9,  0.02, -0.8),
    "M": ( 2.1,  0.5, -0.26,  1.7,  0.03, -1.1),
    "N": ( 1.8,  0.2, -0.31,  1.6,  0.03, -0.3),
    "P": ( 1.8,  1.2, -0.31,  5.9,  0.00,  0.0),
    "Q": ( 2.0,  0.6, -0.31,  1.6,  0.03, -0.8),
    "R": ( 2.0,  0.7, -0.31,  1.8,  0.03, -0.8),
    "S": ( 1.9,  0.5, -0.31,  1.5,  0.05, -0.9),
    "T": ( 2.0,  0.0, -0.26,  1.5,  0.00, -2.4),
    "V": ( 2.4,  0.3, -0.32,  1.4,  0.01, -1.3),
    "W": ( 1.8,  0.7, -0.33,  1.3,  0.16, -0.9),
    "Y": ( 2.1,  0.5, -0.29,  1.1,  0.02, -0.5),
}
# fmt: on

# Preceding-residue correction for 15N / 1HN, the `Ncorr` table of ordN.m.
# ordN.m subtracts a fixed amount from the raw table before use
# (Ncorr_N -= 1.486, Ncorr_HN -= 0.005); `_NCORR` does that subtraction in code,
# so the raw published values are the single source of truth (issue #17: a
# hand-transcribed table had Ala N = +1.114 instead of -1.486). An independent
# transcription is checked against `_NCORR` in
# tests/test_lacs.py::TestNCorrProvenance.
#
# This table is not the post-fit constant of ordN.m (+0.465 ppm N, +0.049 ppm
# HN), which TriZOD drops (issue #20, see `_fit_n`).
_NCORR_SYSTEMATIC_N = 1.486
_NCORR_SYSTEMATIC_HN = 0.005
# Raw ordN.m Ncorr table, AA order ACDEFGHIKLMNPQRSTVWY. Columns: (N_raw, HN_raw).
# fmt: off
_ORDN_NCORR_RAW = {
    "A": (0.0, 0.00), "C": (3.5, 0.17), "D": (1.6, 0.04), "E": (2.0, 0.10),
    "F": (3.2, 0.04), "G": (0.8, -0.04), "H": (2.6, 0.13), "I": (5.0, 0.13),
    "K": (2.4, 0.08), "L": (1.8, 0.02), "M": (1.9, 0.06), "N": (1.5, 0.04),
    "P": (1.2, 0.16), "Q": (2.1, 0.10), "R": (2.2, 0.10), "S": (2.7, 0.08),
    "T": (3.2, 0.09), "V": (4.7, 0.14), "W": (3.6, -0.08), "Y": (3.6, 0.01),
}
# fmt: on
# _NCORR columns are (H_corr, N_corr) to match _NCORR_H / _NCORR_N below.
_NCORR = {
    aa: (hn_raw - _NCORR_SYSTEMATIC_HN, n_raw - _NCORR_SYSTEMATIC_N)
    for aa, (n_raw, hn_raw) in _ORDN_NCORR_RAW.items()
}

_NCORR_H = 0
_NCORR_N = 1

# Minimum counts (ord.m, ordN.m). 13C/1HA: more than _MIN_RESIDUES residues
# with CA, CB and the target shift (Cys, Gly and Pro included), and at least
# _MIN_RESIDUES once those three are dropped. 15N/1HN: more than _MIN_RESIDUES
# residue pairs. No count is checked after the |X| filter or outlier removal.
_MIN_RESIDUES = 20
# ord.m fits a line only through more than 10 points.
_MIN_POINTS_PER_LINE = 11
# Points with |X| above this are dropped (ord.m, ordN.m).
_MAX_ABS_X = 10.0

# Residues dropped from the 13C/1HA analysis (ord.m).
_EXCLUDE_13C = {"C", "G", "P"}
# Gly and His are not used as the preceding residue for 15N/1HN (ordN.m).
_EXCLUDE_PRECEDING_N = {"G", "H"}

# Mahalanobis rules. ord.m marks points whose squared distance exceeds 0.80 of
# the largest (reported only). ordN.m removes points above 0.99 of the largest,
# pass after pass, until more than 2 % of the points are gone.
_MAHAL_FRAC_13C = 0.80
_MAHAL_FRAC_N = 0.99
_MAHAL_STOP_FRAC_N = 0.02
# ordN.m drops the lowest-weight point while its robust weight is below this.
_LOW_WEIGHT = 0.2

# ordN.m slope rule: (expected slope, tolerance, bounds of the constrained fit).
_N_SLOPE = {
    "N": (-0.4, 0.1, (-0.45, -0.35)),
    "H": (-0.07, 0.02, (-0.08, -0.06)),
}
_INTERCEPT_BOUNDS = (-10.0, 10.0)  # lsqcurvefit bounds of ordN.m
_STRAND_HELIX_X = 2.0  # points with X < -2 (strand) and X > 2 (helix)
_MIN_SIDE_SHARE = 0.15  # constrain if either side holds under 15 % of the points
_MIN_POINTS_FREE_SLOPE = 66  # constrain if fewer points than this


def _round_offset(value: float) -> float:
    """Round to 0.01 ppm, halves away from zero, as MATLAB's round()."""
    return float(np.sign(value) * np.floor(abs(value) * 100 + 0.5) / 100)


# ---------------------------------------------------------------------------
# Robust regression: MATLAB robustfit (statrobustfit), bisquare
# ---------------------------------------------------------------------------


# Relative coefficient tolerance, MATLAB statrobustfit's ``D``.
_ROBUSTFIT_TOL = float(np.sqrt(np.finfo(float).eps))
_BISQUARE_TUNE = 4.685
# MATLAB robustfit's iteration limit (``iterlim``).
_ROBUSTFIT_ITERLIM = 50


def _robustfit(
    x: np.ndarray,
    y: np.ndarray,
    max_iter: int = _ROBUSTFIT_ITERLIM,
    tol: float = _ROBUSTFIT_TOL,
) -> tuple[float, float, np.ndarray]:
    """MATLAB ``robustfit(x, y)`` with the default bisquare weight function.

    Returns (intercept, slope, weights). Follows MATLAB's statrobustfit:

    1. ordinary least squares start;
    2. leverage h from the unweighted design, at most 0.9999, computed once;
    3. per iteration, residuals adjusted by 1 / sqrt(1 - h);
    4. scale s = median of the absolute adjusted residuals without the
       smallest (rank - 1) of them, over 0.6745, but at least 1e-6 * std(y);
    5. bisquare weights of r_adj / (4.685 s), weighted least squares refit;
    6. stop once every coefficient moved by at most ``tol`` relative to its
       size, or after ``max_iter`` iterations (MATLAB: 50). ``weights`` are
       those of the last refit (MATLAB's ``stats.w``).

    Most fits converge within ten iterations. A fit whose iterations never
    settle returns its 50th iterate, as MATLAB does.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    design = np.column_stack([np.ones(n), x])
    if n < 3:
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        return float(beta[0]), float(beta[1]), np.ones(n)

    q, r = np.linalg.qr(design)
    if abs(r[1, 1]) <= abs(r[0, 0]) * n * np.finfo(float).eps:
        # All x equal: no slope to fit (MATLAB warns of a rank-deficient fit).
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        return float(beta[0]), float(beta[1]), np.ones(n)
    beta = np.linalg.solve(r, q.T @ y)

    hat = np.minimum(0.9999, np.sum(q**2, axis=1))
    adjust = 1.0 / np.sqrt(1.0 - hat)
    tiny_s = 1e-6 * np.std(y, ddof=1)
    if tiny_s == 0:
        tiny_s = 1.0

    rank = 2
    weights = np.ones(n)
    for _ in range(max_iter):
        r_adj = (y - design @ beta) * adjust
        abs_sorted = np.sort(np.abs(r_adj))
        s = np.median(abs_sorted[max(1, rank) - 1 :]) / 0.6745
        u = r_adj / (max(s, tiny_s) * _BISQUARE_TUNE)
        weights = np.where(np.abs(u) < 1, (1 - u**2) ** 2, 0.0)
        # Weighted least squares: rows scaled by sqrt(w) minimise sum(w r^2).
        sqrt_w = np.sqrt(weights)
        beta_prev = beta
        beta, _, rank, _ = np.linalg.lstsq(
            design * sqrt_w[:, None], sqrt_w * y, rcond=None
        )
        if np.all(
            np.abs(beta - beta_prev)
            <= tol * np.maximum(np.abs(beta), np.abs(beta_prev))
        ):
            break

    return float(beta[0]), float(beta[1]), weights


# ---------------------------------------------------------------------------
# Mahalanobis distance (MATLAB mahal of a sample to itself)
# ---------------------------------------------------------------------------


def _mahal_sq(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of each (x, y) to the sample's mean, with
    the sample covariance (n - 1), as MATLAB ``mahal([x y], [x y])``.

    Returns zeros when the covariance is singular (MATLAB would warn).
    """
    data = np.column_stack([x, y]).astype(float)
    n = len(data)
    if n < 3:
        return np.zeros(n)
    centred = data - data.mean(axis=0)
    _, r = np.linalg.qr(centred)
    if abs(r[1, 1]) <= abs(r[0, 0]) * n * np.finfo(float).eps:
        return np.zeros(n)
    solved = np.linalg.solve(r.T, centred.T)
    return np.sum(solved**2, axis=0) * (n - 1)


def _trim_ordn(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ordN.m's outlier passes. Each pass removes the points whose squared
    Mahalanobis distance exceeds 0.99 of the largest, with mean and covariance
    recomputed from the points left; passes repeat until more than 2 % of the
    points are gone.

    Returns two masks: the points kept, and the points at the start of the
    last pass. ordN.m copies its points to ``X, Y`` at the start of each pass
    and never again, so the second mask is the ``X, Y`` it hands to its
    bounded refit; TriZOD's refit uses the first (``_fit_ordn_line``)."""
    n = len(x)
    keep = np.ones(n, dtype=bool)
    last_pass = keep.copy()
    removed = 0
    while removed <= _MAHAL_STOP_FRAC_N * n:
        last_pass = keep.copy()
        idx = np.where(keep)[0]
        d2 = _mahal_sq(x[idx], y[idx])
        if not np.all(np.isfinite(d2)) or d2.max() <= 0:
            break  # degenerate points: MATLAB would stop with an error
        out = idx[d2 > _MAHAL_FRAC_N * d2.max()]
        keep[out] = False
        removed += len(out)
    return keep, last_pass


# ---------------------------------------------------------------------------
# Shared input handling
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LacsFit:
    """One LACS fit, with what LACS.m prints for it.

    ``x``, ``y`` and ``index`` (0-based residue position) hold every point that
    passed the input filters. ``outlier``: 13C/1HA, the Mahalanobis flag, which
    ord.m only reports; 15N/1HN, the points ordN.m removes (Mahalanobis passes
    and low weights) before its robust fit; the bounded refit leaves them out too
    (see ``_fit_ordn_line``).
    ``lines``: 13C/1HA, (intercept, slope) of the line through X < t and of the
    line through X > -t, None where a line has too few points; 15N/1HN, the one
    line. ``offset``: rounded to 0.01 ppm, positive = observed too high, None
    without a line.
    """

    x: np.ndarray
    y: np.ndarray
    index: np.ndarray
    outlier: np.ndarray
    lines: tuple
    constrained: bool
    offset: float | None


def _apply_pre_pro(
    seq: str,
    seq_nums: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    target: np.ndarray,
    target_rc_col: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copies of CA, CB and the target shifts with the pre-proline correction
    added to each residue directly followed by Pro (ord.m, ordN.m)."""
    ca, cb, target = ca.copy(), cb.copy(), target.copy()
    for i in range(len(seq) - 1):
        corr = _PRE_PRO.get(seq[i])
        if corr is None or seq[i + 1] != "P" or seq_nums[i + 1] != seq_nums[i] + 1:
            continue
        # NaN stays NaN, as ord.m resets its missing values to -100
        ca[i] += corr[_RC_CA]
        cb[i] += corr[_RC_CB]
        target[i] += corr[target_rc_col]
    return ca, cb, target


# ---------------------------------------------------------------------------
# 13C / 1HA offset: two lines (ord.m)
# ---------------------------------------------------------------------------


def _two_line_fit(
    x: np.ndarray, y: np.ndarray, threshold: float
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """ord.m `twolines`: one robust line through X < t, one through X > -t,
    each only with more than 10 points. Returns (intercept, slope) of each,
    None for a line with too few points."""
    lines = []
    for sel in (x < threshold, x > -threshold):
        if sel.sum() >= _MIN_POINTS_PER_LINE:
            intercept, slope, _ = _robustfit(x[sel], y[sel])
            lines.append((intercept, slope))
        else:
            lines.append(None)
    return tuple(lines)


def _fit_13c(
    seq: str,
    seq_nums: np.ndarray,
    obs_ca: np.ndarray,
    obs_cb: np.ndarray,
    obs_target: np.ndarray,
    target_rc_col: int,
    two_line_threshold: float = 1.0,
) -> LacsFit | None:
    """ord.m for one 13C or 1HA atom type; None if too few residues.

    X = (CA - CB)_obs - (CA - CB)_rc, Y = target_obs - target_rc. Residues that
    are not one of the 20 standard amino acids are skipped (MATLAB cannot take
    them). The two-line split ``two_line_threshold`` is ord.m's ``ths``: 1 ppm
    for CA and CB, 6 ppm for HA and C'.
    """
    ca, cb, target = _apply_pre_pro(
        seq, seq_nums, obs_ca, obs_cb, obs_target, target_rc_col
    )
    known = np.array([aa in _RC_SHIFTS for aa in seq], dtype=bool)
    present = known & ~(np.isnan(ca) | np.isnan(cb) | np.isnan(target))
    if present.sum() <= _MIN_RESIDUES:
        logger.debug(
            "LACS: %d residues, more than %d needed", present.sum(), _MIN_RESIDUES
        )
        return None
    used = present & np.array([aa not in _EXCLUDE_13C for aa in seq], dtype=bool)
    if used.sum() < _MIN_RESIDUES:
        logger.debug("LACS: %d residues without Cys/Gly/Pro", used.sum())
        return None

    idx = np.where(used)[0]
    rc = np.array([_RC_SHIFTS[seq[i]] for i in idx])
    # ord.m's order of operations, so a point at exactly +-t or +-10 ppm falls
    # on the same side as in MATLAB
    x = ca[idx] - cb[idx] - rc[:, _RC_CA] + rc[:, _RC_CB]
    y = target[idx] - rc[:, target_rc_col]
    inside = np.abs(x) <= _MAX_ABS_X
    x, y, idx = x[inside], y[inside], idx[inside]

    d2 = _mahal_sq(x, y)
    outlier = d2 > _MAHAL_FRAC_13C * d2.max() if len(d2) else np.zeros(0, bool)

    lines = _two_line_fit(x, y, two_line_threshold)
    intercepts = [line[0] for line in lines if line is not None]
    # Positive offset = observed too high; subtract it to correct.
    offset = _round_offset(np.mean(intercepts)) if intercepts else None
    return LacsFit(x, y, idx, outlier, lines, False, offset)


def _compute_13c_offset(
    seq: str,
    seq_nums: np.ndarray,
    obs_ca: np.ndarray,
    obs_cb: np.ndarray,
    obs_target: np.ndarray,
    target_rc_col: int,
    two_line_threshold: float = 1.0,
) -> float | None:
    """Referencing offset of a 13C or 1HA atom type (ord.m), or None."""
    fit = _fit_13c(
        seq, seq_nums, obs_ca, obs_cb, obs_target, target_rc_col, two_line_threshold
    )
    return None if fit is None else fit.offset


# ---------------------------------------------------------------------------
# 15N / 1HN offset: one line, slope held in a band (ordN.m)
# ---------------------------------------------------------------------------


def _bounded_line_fit(
    x: np.ndarray,
    y: np.ndarray,
    slope_bounds: tuple[float, float],
    intercept_bounds: tuple[float, float] = _INTERCEPT_BOUNDS,
) -> tuple[float, float]:
    """Least-squares line with box bounds on intercept and slope, solved
    exactly: ordN.m's ``lsqcurvefit(@myLine, ...)``. The objective is a convex
    quadratic, so the optimum lies in the interior, on an edge or in a corner
    of the box; every candidate is checked."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    a_lo, a_hi = intercept_bounds
    b_lo, b_hi = slope_bounds
    candidates = []
    design = np.column_stack([np.ones(len(x)), x])
    candidates.append(tuple(np.linalg.lstsq(design, y, rcond=None)[0]))
    for b in (b_lo, b_hi):
        candidates.append((float(np.mean(y - b * x)), b))
    sxx = float(np.sum(x * x))
    for a in (a_lo, a_hi):
        if sxx > 0:
            candidates.append((a, float(np.sum((y - a) * x) / sxx)))
        candidates.extend([(a, b_lo), (a, b_hi)])
    tol = 1e-12
    feasible = [
        (float(a), float(b))
        for a, b in candidates
        if a_lo - tol <= a <= a_hi + tol and b_lo - tol <= b <= b_hi + tol
    ]
    return min(feasible, key=lambda ab: float(np.sum((y - ab[0] - ab[1] * x) ** 2)))


def _fit_ordn_line(
    x: np.ndarray, y: np.ndarray, target_type: str
) -> tuple[float, float, np.ndarray, bool] | None:
    """ordN.m `findoffset` on its points: Mahalanobis passes, then the lowest
    robust weight removed while it is below 0.2 (refit each time), then the
    slope rule. Returns (intercept, slope, keep, constrained), or None if the
    removal would leave fewer than three points (MATLAB's robustfit would
    fail).

    The slope rule counts the points left at the end, and the bounded refit
    runs on them. ordN.m runs it on its copy from the start of the last
    Mahalanobis pass, with the points that pass removed and the low-weight
    points still in. With fewer than 50 points the first removal ends the passes,
    so that copy is every point and one wrong shift can move the offset by
    ppm (the free NTAIL chain 6566_1_1_1: 0.47 -> 1.32 ppm from one Gly N).
    """
    keep, _ = _trim_ordn(x, y)
    while True:
        idx = np.where(keep)[0]
        intercept, slope, weights = _robustfit(x[idx], y[idx])
        worst = int(np.argmin(weights))
        if weights[worst] >= _LOW_WEIGHT:
            break
        if len(idx) <= 3:
            return None
        keep[idx[worst]] = False

    expected, tolerance, bounds = _N_SLOPE[target_type]
    x_kept = x[keep]
    n_kept = len(x_kept)
    n_strand = int(np.sum(x_kept < -_STRAND_HELIX_X))
    n_helix = int(np.sum(x_kept > _STRAND_HELIX_X))
    constrained = bool(
        abs(slope - expected) > tolerance
        and (
            min(n_strand, n_helix) < _MIN_SIDE_SHARE * n_kept
            or n_kept < _MIN_POINTS_FREE_SLOPE
        )
    )
    if constrained:
        intercept, slope = _bounded_line_fit(x_kept, y[keep], bounds)
    return intercept, slope, keep, constrained


def _fit_n(
    seq: str,
    seq_nums: np.ndarray,
    obs_ca: np.ndarray,
    obs_cb: np.ndarray,
    obs_target: np.ndarray,
    target_type: str,
    ncorr: dict | None = None,
) -> LacsFit | None:
    """ordN.m for 15N (``target_type`` "N") or 1HN ("H"); None if too few
    residue pairs.

    X: CA - CB of the preceding residue minus ordN.m's (CA-CB) random-coil
    value of that residue. Y: the target's secondary shift minus the
    preceding-residue correction ``ncorr`` (default ``_NCORR``; same layout,
    ``{residue: (H_corr, N_corr)}``). A pair needs consecutive residue
    numbers, CA and CB before, the target shift, a current residue other than
    Pro, a preceding residue other than Gly and His, and |X| <= 10.
    """
    target_rc_col = _RC_H if target_type == "H" else _RC_N
    ncorr_col = _NCORR_H if target_type == "H" else _NCORR_N
    if ncorr is None:
        ncorr = _NCORR
    ca, cb, target = _apply_pre_pro(
        seq, seq_nums, obs_ca, obs_cb, obs_target, target_rc_col
    )

    xs, ys, index = [], [], []
    for i in range(1, len(seq)):
        prev, curr = seq[i - 1], seq[i]
        if seq_nums[i] != seq_nums[i - 1] + 1:
            continue
        if prev not in _RC_SHIFTS or curr not in _RC_SHIFTS or curr == "P":
            continue
        if prev in _EXCLUDE_PRECEDING_N:
            continue
        if np.isnan(ca[i - 1]) or np.isnan(cb[i - 1]) or np.isnan(target[i]):
            continue
        x_val = ca[i - 1] - cb[i - 1] - _RC_CACB[prev]
        if abs(x_val) > _MAX_ABS_X:
            continue
        xs.append(x_val)
        ys.append(target[i] - _RC_SHIFTS[curr][target_rc_col] - ncorr[prev][ncorr_col])
        index.append(i)

    if len(xs) <= _MIN_RESIDUES:
        logger.debug("LACS N/HN: %d pairs, more than %d needed", len(xs), _MIN_RESIDUES)
        return None
    x, y = np.array(xs), np.array(ys)
    result = _fit_ordn_line(x, y, target_type)
    if result is None:
        return None
    intercept, slope, keep, constrained = result
    # Positive offset = observed too high; subtract it to correct. ordN.m adds
    # +0.465 ppm (N) / +0.049 ppm (HN) after the fit; that constant appears in
    # no LACS publication and biased N against PANAV, so it is dropped (#20).
    return LacsFit(
        x,
        y,
        np.array(index),
        ~keep,
        ((intercept, slope),),
        constrained,
        _round_offset(intercept),
    )


def _compute_n_offset(
    seq: str,
    seq_nums: np.ndarray,
    obs_ca: np.ndarray,
    obs_cb: np.ndarray,
    obs_target: np.ndarray,
    target_type: str,
    ncorr: dict | None = None,
) -> float | None:
    """Referencing offset of 15N or 1HN (ordN.m), or None; ``ncorr`` as in
    :func:`_fit_n`."""
    fit = _fit_n(seq, seq_nums, obs_ca, obs_cb, obs_target, target_type, ncorr)
    return None if fit is None else fit.offset


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_lacs_offsets(
    seq: str,
    seq_nums: np.ndarray,
    obs_shifts: dict[str, np.ndarray],
    *,
    ncorr: dict | None = None,
) -> dict[str, float | None]:
    """Compute LACS referencing offsets for all available atom types.

    Parameters
    ----------
    seq : str
        Protein sequence (single-letter amino acid codes, length n).
    seq_nums : np.ndarray
        Residue numbers (shape (n,)). Residues count as neighbours only where
        the numbers differ by one.
    obs_shifts : dict
        Observed chemical shifts keyed by atom type.  Each value is a
        float array of shape (n,) with NaN for missing assignments.
        Expected keys: any subset of {"CA", "CB", "C", "HA", "H", "N"}.
    ncorr : dict, optional
        The preceding-residue correction of the H and N fits, ``{residue:
        (H_corr, N_corr)}``; default ``_NCORR`` (ordN.m). For comparisons with
        another table only: the scorer always uses the default.

    Returns
    -------
    dict mapping atom type ("CA", "CB", "C", "HA", "H", "N", "HB") to
    offset in ppm (positive = observed too high), or None if insufficient
    data.  The offset should be **subtracted** from observed shifts to
    correct them. Every offset is returned as fitted; which of them the
    scorer applies is decided in ``trizod.scoring``.

    Notes
    -----
    CA and CB offsets are nearly equal (shared 13C reference and regressor).
    HB is always None: no LACS relation covers HB. The key stays for callers.
    The pH >= 4 random-coil table is used at every pH.

    Examples
    --------
    >>> offsets = compute_lacs_offsets(seq, seq_nums, {
    ...     "CA": ca_arr, "CB": cb_arr, "C": co_arr,
    ...     "HA": ha_arr, "H": h_arr, "N": n_arr,
    ... })
    >>> offsets["CA"]  # e.g., -0.13 means CA shifts are 0.13 ppm too low
    """
    ca = obs_shifts.get("CA")
    cb = obs_shifts.get("CB")

    offsets = {
        "CA": None,
        "CB": None,
        "C": None,
        "HA": None,
        "H": None,
        "N": None,
        "HB": None,
    }

    # Every LACS regressor needs both CA and CB
    if ca is None or cb is None:
        logger.debug("LACS: CA and CB both required; skipping entry")
        return offsets

    offsets["CA"] = _compute_13c_offset(seq, seq_nums, ca, cb, ca, _RC_CA)
    offsets["CB"] = _compute_13c_offset(seq, seq_nums, ca, cb, cb, _RC_CB)

    # C' and HA: two-line split at 6 ppm (ord.m `ths`)
    co = obs_shifts.get("C")
    if co is not None:
        offsets["C"] = _compute_13c_offset(
            seq, seq_nums, ca, cb, co, _RC_CO, two_line_threshold=6.0
        )
    ha = obs_shifts.get("HA")
    if ha is not None:
        offsets["HA"] = _compute_13c_offset(
            seq, seq_nums, ca, cb, ha, _RC_HA, two_line_threshold=6.0
        )

    # H (amide) and N: preceding-residue regressor (ordN.m)
    for atom in ("H", "N"):
        shifts = obs_shifts.get(atom)
        if shifts is not None:
            offsets[atom] = _compute_n_offset(
                seq, seq_nums, ca, cb, shifts, atom, ncorr
            )

    return offsets

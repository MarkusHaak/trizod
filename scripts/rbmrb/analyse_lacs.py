#!/usr/bin/env python3
"""LACS vs LACS: rBMRB (makeshift 0.2.0 LACS) against TriZOD (port of BMRB ord.m/ordN.m).

Reads the match tables of ``build_match.py`` and compares, per atom (CA, CB, C, N, H),
the per-shift-list LACS offset of rBMRB with the per-chain ``lacs_off_<A>_ppm`` (and
``total_off_<A>_ppm``) of the TriZOD release (rbmrb_common.REL).

Everything is put in TriZOD's sign convention: offset = raw - corrected (subtract it
from the deposited shift). rBMRB stores ``add`` (corrected = raw + add), so
``rb_sub = -add``. Both conventions are verified from the per-residue values first.

To tell design differences from disagreement, the comparison is decomposed with two
re-runs on one and the same input (the rBMRB raw ``noref`` arrays of each list):

* ``ms``      a clean-room re-implementation of makeshift.reref.lacs.reref_lacs (read,
              not executed, from github.com/WaymentSteeleLab/makeshift @1bee3eb, file
              makeshift/reref/lacs.py and its data tables). Validated against the
              published rBMRB offsets; ``ms_raw`` is the same fit without the dead band
              that makeshift applies (|offset| <= 0.10 ppm for 13C, 0.70 N, 0.12 H -> 0).
* ``tzr``     TriZOD's own ``trizod.lacs.compute_lacs_offsets`` on the rBMRB input.
* ``tzr_msb`` the same, with TriZOD's preceding-residue N/HN table swapped for the one
              makeshift uses (N: Wishart 1995 Table 8 relative to Gly 124.0 ppm; HN: none).
              The swap is done on the imported module at run time; no library file changes.

and two re-runs of TriZOD's LACS on TriZOD's values of the matched lists:

* ``tzs``     the scorer's input: the list's chain read from the snapshot (SNAP) the way
              the scorer read it (:func:`run_scorer_reruns`). Reproduces the release.
* ``tzt``     the chain's deposited values on rBMRB's residue frame, without the
              scorer's filters (Val_err above 1.3 ppm, ambiguity codes other than 1, 2 or
              none). A diagnostic of the input only: a single dropped value moves an offset
              (11149_1, one CB with Val_err 4.7 ppm: C by 0.04 ppm).

Also triangulates N against two PANAV runs: the makeshift PANAV in rBMRB and BMRB's
panav.jar run of TriZOD (rbmrb_common.JAR, loops mapped to st_id on the release's
snapshot by rbmrb_common.panav_loop_map, the traversal of fig2b_panav.py).

A list where TriZOD's LACS was not fitted carries lacs_off_<A>_ppm = 0.0 in the
release; pairs.parquet holds NaN there (tz_<A>; rbmrb_common.tz_lacs_fitted), as for
rBMRB's unfitted lists, so neither enters a comparison as an offset of zero. Every
other released value is the fit: TriZOD applies every fitted offset, N and HN included.
That reading needs the release built by this checkout's LACS code from SNAP: the script
stops when the release and ``tzs_<A>`` disagree on a matched list, or a matched chain
cannot be read (:func:`fit_disagreements`). Paths and release: rbmrb_common.py.

Run (worktree root, serial; about 10 min the first time; the re-runs are cached and
redone when the match tables, the snapshot, TriZOD's LACS or parser code or this code
change):
    uv run --with pyarrow --with scipy --with scikit-learn --with matplotlib \
        python scripts/rbmrb/analyse_lacs.py [--force]
Outputs: $RBMRB_OUT/lacs/
    results.json, results.md, reruns.parquet, pairs.parquet, outliers.csv, *.png
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rbmrb_common import (
    BASE,
    JAR,
    MATCH,
    REL,
    SNAP,
    cache_key,
    cached,
    code_digest,
    panav_loop_map,
    snapshot_digest,
    stamp,
    tz_lacs_fitted,
)
from scipy import stats
from scipy.optimize import minimize_scalar

from trizod.provenance import bmrb_parser_version, file_sha256, scoring_cache_version
from trizod.shifts.extract import entry_chains

OUT = BASE / "lacs"
ATOMS = ["CA", "CB", "C", "N", "H"]
DEADBAND = {
    "CA": 0.10,
    "CB": 0.10,
    "C": 0.10,
    "N": 0.70,
    "H": 0.12,
}  # makeshift _THRESH_*
WINDOW = {
    "CA": 4.0,
    "CB": 4.0,
    "C": 4.0,
    "N": 6.0,
    "H": 1.0,
}  # plotted/robust window (ppm)
DIS_G = 0.35  # TriZOD cut: disordered G >= 0.35
ORD_G = 0.15  # TriZOD cut: ordered G < 0.15
FIT_TOL = 0.005  # ppm: a released LACS offset and its re-run agree within this
# ppm: TriZOD's N table minus makeshift's, the same for every preceding residue
# (1.486 - (124.0 - 123.2); results.json n_baseline_table_constant)
N_TABLE_GAP = 0.686

# ------------------------------------------------------------------------------------
# makeshift 0.2.0 tables (makeshift/data/*.csv @1bee3eb), transcribed
# ------------------------------------------------------------------------------------
# random_coil.csv: CA, CB, N, H (NaN = empty cell)
MS_RC = {
    "A": (52.5, 19.1, 123.8, 8.24), "R": (56.0, 30.9, 120.5, 8.23), "N": (53.1, 38.9, 118.7, 8.40),
    "D": (54.2, 41.1, 120.4, 8.34), "C": (58.2, 28.0, 118.8, 8.32), "Q": (55.7, 29.4, 119.8, 8.32),
    "E": (56.6, 29.9, 120.2, 8.42), "G": (45.1, np.nan, 108.8, 8.33), "H": (55.0, 29.0, 118.2, 8.42),
    "I": (61.1, 38.8, 119.9, 8.00), "L": (55.1, 42.4, 121.8, 8.16), "K": (56.2, 33.1, 120.4, 8.29),
    "M": (55.4, 32.9, 119.6, 8.28), "F": (57.7, 39.6, 120.3, 8.30), "P": (63.3, 32.1, np.nan, np.nan),
    "S": (58.3, 63.8, 115.7, 8.31), "T": (61.8, 69.8, 113.6, 8.15), "W": (57.5, 29.6, 121.3, 8.25),
    "Y": (57.9, 38.8, 120.3, 8.12), "V": (62.2, 32.9, 119.2, 8.03),
}  # fmt: skip
# c_prime_rc.csv
MS_RC_C = {
    "A": 177.8, "R": 176.3, "N": 175.2, "D": 176.3, "C": 174.6, "Q": 176.0, "E": 176.6, "G": 174.9,
    "H": 174.1, "I": 176.4, "L": 177.6, "K": 176.6, "M": 176.3, "F": 175.8, "P": 177.3, "S": 174.6,
    "T": 174.7, "W": 176.1, "Y": 175.9, "V": 176.3,
}  # fmt: skip
# rc_pre_pro.csv (Wishart 1995 Table 5): CA, CB, C (Gly has no CB row -> None)
MS_PRE_PRO = {
    "A": (50.5, 18.1, 175.9), "R": (54.0, 30.2, 174.5), "N": (51.3, 38.7, 173.6), "D": (52.2, 40.9, 175.0),
    "C": (56.4, 27.1, 173.0), "Q": (53.7, 28.8, 174.4), "E": (54.2, 29.2, 174.9), "G": (44.5, None, 174.5),
    "H": (53.3, 29.0, 172.6), "I": (58.7, 38.7, 175.0), "L": (53.1, 41.7, 175.7), "K": (54.2, 32.6, 174.8),
    "M": (53.3, 32.4, 174.6), "F": (55.6, 39.1, 174.4), "P": (61.5, 30.9, 171.4), "S": (56.4, 63.3, 173.1),
    "T": (59.8, 69.8, 173.2), "W": (55.7, 28.9, 174.8), "Y": (55.8, 38.3, 174.8), "V": (59.8, 32.6, 174.9),
}  # fmt: skip
# rc_n_prev.csv (Wishart 1995 Table 8, 15N of Ala preceded by X); makeshift subtracts (v - GLY)
MS_N_PREV = {
    "A": 123.2, "R": 125.4, "N": 124.7, "D": 124.8, "C": 126.7, "Q": 125.3, "E": 125.2, "G": 124.0,
    "H": 125.8, "I": 128.2, "L": 125.0, "K": 125.6, "M": 125.1, "F": 126.4, "P": 124.4, "S": 125.9,
    "T": 126.4, "W": 126.8, "Y": 126.8, "V": 127.9,
}  # fmt: skip
MS_EXCLUDE = {"G", "C", "P"}


# ------------------------------------------------------------------------------------
# makeshift LACS, re-implemented (array form of makeshift/reref/lacs.py)
# ------------------------------------------------------------------------------------
def _huber(x, y):
    from sklearn.linear_model import HuberRegressor

    if len(x) < 3:
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = HuberRegressor(fit_intercept=True, max_iter=300).fit(x.reshape(-1, 1), y)
    return float(m.coef_[0]), float(m.intercept_)


def ms_lacs(
    seq: str, vals: dict[str, np.ndarray], split: float = 0.0
) -> dict[str, tuple[float, float]]:
    """{atom: (raw intercept-offset in TriZOD 'sub' convention, dead-banded)}; NaN = not fitted.

    makeshift returns add = -v; here v itself (= raw - corrected) is returned.
    split = 0 is makeshift (CA/CB segments x >= 0 and x < 0); split > 0 is the diagnostic
    variant with TriZOD/ord.m's overlapping segments x < split and x > -split.
    """
    n = len(seq)
    present = np.zeros(n, bool)
    for a in ATOMS:
        present |= np.isfinite(vals[a])
    comp = [seq[i] if present[i] else None for i in range(n)]
    nxt = [comp[i + 1] if i + 1 < n else None for i in range(n)]
    prv = [comp[i - 1] if i >= 1 else None for i in range(n)]

    sec = {a: np.full(n, np.nan) for a in ATOMS}
    for i, aa in enumerate(seq):
        if aa not in MS_RC:
            continue
        rc_ca, rc_cb, rc_n, rc_h = MS_RC[aa]
        pp = MS_PRE_PRO.get(aa)
        for a, rc, j in (("CA", rc_ca, 0), ("CB", rc_cb, 1), ("C", MS_RC_C[aa], 2)):
            v = vals[a][i]
            if not np.isfinite(v):
                continue
            if nxt[i] == "P" and pp is not None and pp[j] is not None:
                sec[a][i] = v - pp[j]
            elif np.isfinite(rc):
                sec[a][i] = v - rc
        v = vals["N"][i]
        if np.isfinite(v) and np.isfinite(rc_n):
            base = v - rc_n
            p = prv[i]
            sec["N"][i] = (
                base
                if p is None or p not in MS_N_PREV
                else base - (MS_N_PREV[p] - MS_N_PREV["G"])
            )
        v = vals["H"][i]
        if np.isfinite(v) and np.isfinite(rc_h):
            sec["H"][i] = v - rc_h
    csi = sec["CA"] - sec["CB"]  # NaN unless both present and finite
    csi_prev = np.concatenate([[np.nan], csi[:-1]])

    own_ok = np.array([aa not in MS_EXCLUDE for aa in seq])
    prev_ok = np.array([p is None or p not in MS_EXCLUDE for p in prv])
    out = {}
    for a in ("CA", "CB"):
        x, y = csi[own_ok], sec[a][own_ok]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        v = np.nan
        if len(x) >= 10:
            segs = (x >= 0, x < 0) if split == 0 else (x < split, x > -split)
            ics = [b for s in segs for _, b in [_huber(x[s], y[s])] if b is not None]
            if ics:
                v = float(np.mean(ics))
        out[a] = (v, v if not np.isfinite(v) else (0.0 if abs(v) <= DEADBAND[a] else v))
    x, y = csi[own_ok], sec["C"][own_ok]
    m = np.isfinite(x) & np.isfinite(y)
    v = np.nan
    if m.sum() >= 20:
        _, b = _huber(x[m], y[m])
        v = np.nan if b is None else b
    out["C"] = (v, v if not np.isfinite(v) else (0.0 if abs(v) <= DEADBAND["C"] else v))
    for a, (k0, kt, slope_tol) in {
        "N": (-0.4, 0.05, 0.1),
        "H": (-0.07, 0.01, 0.02),
    }.items():
        x, y = csi_prev[prev_ok], sec[a][prev_ok]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        v = np.nan
        slope, b = _huber(x, y)
        if slope is not None:
            if abs(slope - k0) <= slope_tol:
                v = b
            elif len(x) < 66 or np.sum(np.abs(x) > 2) / len(x) < 0.15:
                xc, yc = x - x.mean(), y - y.mean()
                r = minimize_scalar(
                    lambda s: float(np.sum((yc - s * xc) ** 2)),  # noqa: B023
                    bounds=(k0 - kt, k0 + kt),
                    method="bounded",
                )
                v = float(y.mean() - float(r.x) * x.mean())
            else:
                v = b
        out[a] = (v, v if not np.isfinite(v) else (0.0 if abs(v) <= DEADBAND[a] else v))
    return out


# ------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------
def deming(x, y, lam=1.0):
    """Deming regression of y on x with error-variance ratio ``lam``: (slope,
    intercept); NaN when x and y do not covary."""
    mx, my = x.mean(), y.mean()
    sxx, syy, sxy = (
        np.mean((x - mx) ** 2),
        np.mean((y - my) ** 2),
        np.mean((x - mx) * (y - my)),
    )
    if sxy == 0:
        return float("nan"), float("nan")
    s = (syy - lam * sxx + math.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)) / (
        2 * sxy
    )
    return float(s), float(my - s * mx)


def agree(x, y) -> dict:
    """x = TriZOD (reference axis), y = rBMRB; d = y - x. Both in the TriZOD convention."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = int(len(x))
    if n < 3:
        return {"n": n}
    d = y - x
    med = float(np.median(d))
    sd = float(np.std(d, ddof=1))
    ols = stats.linregress(x, y) if np.ptp(x) > 0 else None
    dem = deming(x, y)
    out = {
        "n": n,
        "pearson_r": float(np.corrcoef(x, y)[0, 1])
        if np.ptp(x) > 0 and np.ptp(y) > 0
        else None,
        "spearman_rho": float(stats.spearmanr(x, y).statistic)
        if np.ptp(x) > 0 and np.ptp(y) > 0
        else None,
        "median_diff": med,
        "mad_diff": float(np.median(np.abs(d - med))),
        "mean_diff_bias": float(np.mean(d)),
        "sd_diff": sd,
        "loa_low": float(np.mean(d) - 1.96 * sd),
        "loa_high": float(np.mean(d) + 1.96 * sd),
        "frac_within_0.1": float(np.mean(np.abs(d) <= 0.1 + 1e-9)),
        "frac_within_0.25": float(np.mean(np.abs(d) <= 0.25 + 1e-9)),
        "frac_within_0.5": float(np.mean(np.abs(d) <= 0.5 + 1e-9)),
        "ols_slope": float(ols.slope) if ols else None,
        "ols_intercept": float(ols.intercept) if ols else None,
        "deming_slope": dem[0],
        "deming_intercept": dem[1],
    }
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def agree_sets(x, y, atom) -> dict:
    """all pairs / both nonzero / inside the window (|x|,|y| <= WINDOW)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fin = np.isfinite(x) & np.isfinite(y)
    nz = fin & (x != 0) & (y != 0)
    win = fin & (np.abs(x) <= WINDOW[atom]) & (np.abs(y) <= WINDOW[atom])
    return {
        "all": agree(x[fin], y[fin]),
        "both_nonzero": agree(x[nz], y[nz]),
        "window": agree(x[win], y[win]),
        "both_nonzero_window": agree(x[nz & win], y[nz & win]),
    }


# ------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------
def load_residue_arrays(keys: set[str]) -> pd.DataFrame:
    """The residue table's rows of the 5 LACS atoms on the lists ``keys``."""
    cols = ["key", "rb_idx", "atom", "rb_noref", "rb_lacs", "rb_panav",
            "tz_val_ppm", "tz_val_corrected_ppm", "tz_offset_applied_ppm"]  # fmt: skip
    t = pq.read_table(MATCH / "residues.parquet", columns=cols)
    df = t.to_pandas()
    return df[df.atom.isin(ATOMS) & df.key.isin(keys)]


def build_inputs(R: pd.DataFrame, L: pd.DataFrame) -> dict:
    seqs = L.set_index("key")["rbmrb_sequence"].to_dict()
    inputs = {}
    for key, g in R.groupby("key", sort=False):
        n = len(seqs[key])
        vals = {a: np.full(n, np.nan) for a in ATOMS}
        tzv = {a: np.full(n, np.nan) for a in ATOMS}
        for a, ga in g.groupby("atom"):
            idx = ga.rb_idx.to_numpy() - 1
            vals[a][idx] = ga.rb_noref.to_numpy()
            tzv[a][idx] = ga.tz_val_ppm.to_numpy()
        inputs[key] = (seqs[key], vals, tzv)
    return inputs


def run_reruns(inputs: dict) -> pd.DataFrame:
    import trizod.lacs.lacs as tl

    orig = tl._NCORR
    # makeshift baseline: N corr = Table8(prev) - Table8(Gly) = ordN raw - 0.8 ; HN corr = 0
    msb = {
        aa: (0.0, n_raw - (MS_N_PREV["G"] - MS_N_PREV["A"]))
        for aa, (n_raw, _h) in tl._ORDN_NCORR_RAW.items()
    }
    rows = []
    t0 = time.time()
    try:
        for i, (key, (seq, vals, tzv)) in enumerate(inputs.items()):
            row = {"key": key}
            ms = ms_lacs(seq, vals)
            for a in ATOMS:
                row[f"ms_raw_{a}"], row[f"ms_{a}"] = ms[a]
            row["ms_raw_split1_CA"] = ms_lacs(seq, vals, split=1.0)["CA"][0]
            obs = {a: vals[a] for a in ATOMS}
            nums = np.arange(1, len(seq) + 1)
            tl._NCORR = orig
            r1 = tl.compute_lacs_offsets(seq, nums, obs)
            tl._NCORR = msb
            r2 = tl.compute_lacs_offsets(
                seq, nums, {a: obs[a] for a in ("CA", "CB", "N", "H")}
            )
            tl._NCORR = orig
            # TriZOD algorithm on the representative chain's deposited values, unfiltered
            # (the scorer's filtered input is tzs: run_scorer_reruns)
            r3 = (
                tl.compute_lacs_offsets(seq, nums, {a: tzv[a] for a in ATOMS})
                if np.isfinite(tzv["CA"]).any()
                else {}
            )
            for a in ATOMS:
                row[f"tzr_{a}"] = np.nan if r1.get(a) is None else r1[a]
                row[f"tzt_{a}"] = np.nan if r3.get(a) is None else r3[a]
            for a in ("N", "H"):
                row[f"tzr_msb_{a}"] = np.nan if r2.get(a) is None else r2[a]
            # counts that gate the fits
            own = np.array([aa not in MS_EXCLUDE for aa in seq])
            both = np.isfinite(vals["CA"]) & np.isfinite(vals["CB"])
            row["n_cacb_noGCP_rb"] = int((both & own).sum())
            bt = np.isfinite(tzv["CA"]) & np.isfinite(tzv["CB"])
            row["n_cacb_noGCP_tz"] = int((bt & own).sum())
            rows.append(row)
            if (i + 1) % 500 == 0:
                print(
                    f"  re-runs {i + 1:,}/{len(inputs):,}  {time.time() - t0:.0f}s",
                    flush=True,
                )
    finally:
        tl._NCORR = orig
    return pd.DataFrame(rows)


def run_scorer_reruns(L: pd.DataFrame) -> pd.DataFrame:
    """TriZOD's LACS on each matched list's chain as the scorer read it: ``tzs_<A>`` (NaN
    where LACS fitted no offset) and ``scorer_input_read`` (False: the chain could not be
    read).

    The chain (``trizod_id``) is read from SNAP by TriZOD's parser and taken through the
    steps of ``trizod.pipeline.compute_scores`` up to LACS: ``BmrbEntry.get_peptide_shifts``
    (``trizod.shifts.extract.entry_chains``),
    ``bmrb.get_valid_bbshifts`` on the entity's sequence (drops Val_err above 1.3 ppm and
    ambiguity codes other than 1, 2 or none, averages degenerate partners), then
    ``scoring.apply_lacs_correction``. The shift Parquet cannot stand in for it: it
    stores an invalid ambiguity code (27967_1_1_1, C of Lys 120: '11') as null, which
    the scorer drops."""
    from trizod.bmrb import bmrb
    from trizod.scoring import scoring

    rows = []
    t0 = time.time()
    M = L[L.match_status == "matched"]
    # per-chain parser notes off (an unread chain is counted: scorer_input_read), and back
    # to the caller's level however the loop ends
    before = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        for i, (entry_id, g) in enumerate(M.groupby("entry_id", sort=False)):
            try:
                entry = bmrb.BmrbEntry(str(entry_id), SNAP / f"bmr{entry_id}")
                chains = {c: (s, sh) for c, s, sh in entry_chains(entry, set(g.trizod_id))}  # fmt: skip
            except Exception:  # an unread chain is reported by fit_disagreements
                chains = {}
            for r in g.itertuples():
                row = {"key": r.key, "scorer_input_read": False}
                row.update({f"tzs_{a}": np.nan for a in ATOMS})
                seq, shifts = chains.get(r.trizod_id, (None, None))
                bb = None if seq is None else bmrb.get_valid_bbshifts(shifts, seq)
                if bb is not None:
                    _, offsets, fitted = scoring.apply_lacs_correction(*bb, seq)
                    row["scorer_input_read"] = True
                    row.update({f"tzs_{a}": offsets[a] for a in ATOMS if a in fitted})
                rows.append(row)
            if (i + 1) % 1000 == 0:
                print(f"  scorer-input re-runs, entries {i + 1:,}  {time.time() - t0:.0f}s", flush=True)  # fmt: skip
    finally:
        logging.disable(before)
    return pd.DataFrame(rows)


def load_jar(L: pd.DataFrame) -> pd.DataFrame:
    """panav.jar's offsets per (entry_id, st_id) in TriZOD's convention (``jar_<A>`` =
    -p); a loop that maps to no or to an ambiguous st_id is dropped."""
    pan = json.loads(JAR.read_text())
    loops = panav_loop_map(
        {e for e, v in pan.items() if v} & set(L.entry_id.astype(str))
    )
    rows = []
    for e, v in pan.items():
        if not v or e not in loops or loops[e] is None:
            continue
        for idx, sl in v["shift_lists"].items():
            i = int(idx)
            if (
                i >= len(loops[e])
                or loops[e][i] is None
                or str(loops[e][i]).startswith("MISMATCH")
            ):
                continue
            o = sl["offsets"]
            rows.append({"entry_id": e, "st_id": str(loops[e][i]),
                         **{f"jar_{a}": (np.nan if o.get(k) is None else -float(o[k]))
                            for a, k in (("CA", "CA"), ("CB", "CB"), ("C", "CO"), ("N", "N"))}})  # fmt: skip
    J = pd.DataFrame(rows)
    # ambiguous loop -> st_id (several loops on one list): drop every copy
    return J.drop_duplicates(["entry_id", "st_id"], keep=False)


def fit_disagreements(X: pd.DataFrame) -> dict:
    """``{atom: [key, ...]}`` of the lists in ``X`` where the release (``tz_lacs_off_<A>_ppm``)
    and the re-run of TriZOD's LACS on the scorer's input (``tzs_<A>``,
    :func:`run_scorer_reruns`) disagree: a released 0.0 (not fitted) beside a re-run
    offset beyond FIT_TOL, or a released offset that the re-run does not reproduce within
    FIT_TOL (or does not fit); ``"unread"``: the lists whose chain could not be read.
    Lists without a released value are skipped."""
    out = {}
    unread = ~X.scorer_input_read.astype("boolean").fillna(False).astype(bool)
    if unread.any():
        out["unread"] = sorted(X.loc[unread, "key"])
    for a in ATOMS:
        rel = X[f"tz_lacs_off_{a}_ppm"].astype(float)
        tzs = X[f"tzs_{a}"].astype(float)
        bad = ((rel == 0) & (tzs.abs() > FIT_TOL)) | (
            (rel != 0) & rel.notna() & ~((rel - tzs).abs() <= FIT_TOL)
        )
        if bad.any():
            out[a] = sorted(X.loc[bad, "key"])
    return out


def nonzero(s: pd.Series) -> pd.Series:
    """Fitted (not NaN) and not zero."""
    return s.notna() & (s != 0)


def frac_abs_le(s: pd.Series, t: float) -> float:
    """Share of the fitted values (NaN left out) with ``|value| <= t``."""
    return float((s.dropna().abs() <= t).mean())


# ------------------------------------------------------------------------------------
# the analysis, section by section
# ------------------------------------------------------------------------------------
def sign_check(R: pd.DataFrame, L: pd.DataFrame) -> dict:
    """1. Both sign conventions, empirically, per atom: rBMRB lacs - noref == add, and
    TriZOD raw - corrected == offset_applied == total_off."""
    sign = {}
    lists_a = L.set_index("key")
    for a in ATOMS:
        Ra = R[R.atom == a]
        # rBMRB: lacs - noref == add ?
        m = Ra.rb_lacs.notna() & Ra.rb_noref.notna()
        d_rb = (Ra.rb_lacs - Ra.rb_noref)[m]
        add = lists_a.loc[Ra.key[m], f"rbmrb_lacs_add_{a}_ppm"].to_numpy()
        # TriZOD: raw - corrected == offset_applied == total_off ?
        mt = Ra.tz_val_ppm.notna() & Ra.tz_val_corrected_ppm.notna()
        d_tz = (Ra.tz_val_ppm - Ra.tz_val_corrected_ppm)[mt]
        tot = lists_a.loc[Ra.key[mt], f"tz_total_off_{a}_ppm"].to_numpy()
        app = Ra.tz_offset_applied_ppm[mt].to_numpy()
        # per-list applied correction (corrected - raw), both sides: same direction?
        gl_rb = (Ra.rb_lacs - Ra.rb_noref)[m].groupby(Ra.key[m]).median()
        gl_tz = (
            (Ra.tz_val_corrected_ppm - Ra.tz_val_ppm)[mt].groupby(Ra.key[mt]).median()
        )
        j = pd.concat([gl_rb.rename("rb"), gl_tz.rename("tz")], axis=1).dropna()
        j = j[(j.rb != 0) & (j.tz != 0)]
        sign[a] = {
            "rb_n_residues": int(m.sum()),
            "rb_max_abs(lacs-noref-add)": float(np.nanmax(np.abs(d_rb.to_numpy() - add))),
            "tz_n_residues": int(mt.sum()),
            "tz_max_abs(raw-corrected-offset_applied)": float(np.nanmax(np.abs(d_tz.to_numpy() - app))),
            "tz_frac_offset_applied_eq_total_off(|d|<1e-4)": float(np.mean(np.abs(app - tot) < 1e-4)),
            "lists_both_corrected_n": int(len(j)),
            "pearson_r_applied_correction(corrected-raw)_rb_vs_tz": float(np.corrcoef(j.rb, j.tz)[0, 1]) if len(j) > 2 else None,
        }  # fmt: skip
    return sign


def load_reruns(R: pd.DataFrame, L: pd.DataFrame, force: bool) -> pd.DataFrame:
    """2. The re-runs on the rBMRB input (run_reruns) and on the scorer's input
    (run_scorer_reruns), one row per list; cached in reruns.parquet, keyed by the match
    tables, the snapshot and the code."""
    rr_path = OUT / "reruns.parquet"
    rr_key = cache_key(
        lists=file_sha256(MATCH / "lists.parquet"),
        residues=file_sha256(MATCH / "residues.parquet"),
        snapshot=str(SNAP),
        snapshot_digest=snapshot_digest(SNAP),
        trizod_lacs=scoring_cache_version(),
        bmrb_parser=bmrb_parser_version(),
        code=code_digest(
            run_reruns,
            run_scorer_reruns,
            entry_chains,
            build_inputs,
            ms_lacs,
            _huber,
            load_residue_arrays,
        ),
    )
    if cached(rr_path, rr_key) and not force:
        RR = pd.read_parquet(rr_path)
    else:
        inputs = build_inputs(R, L)
        print(
            f"re-running makeshift-LACS and TriZOD-LACS on {len(inputs):,} lists (serial)"
        )
        RR = run_reruns(inputs)
        print(
            f"re-running TriZOD-LACS on the scorer's input of the matched lists ({SNAP})"
        )
        RR = RR.merge(run_scorer_reruns(L), on="key", how="left")
        RR.to_parquet(rr_path, index=False)
        stamp(rr_path, rr_key)
    return RR


def offsets_table(L: pd.DataFrame, RR: pd.DataFrame) -> pd.DataFrame:
    """One row per list: the lists table, the re-runs and, per atom, every offset in
    TriZOD's convention (``rb_``, ``rbp_``, ``tz_`` NaN where not fitted, ``tztot_``).
    Stops when the release and the re-run on the scorer's input disagree."""
    D = L.merge(RR, on="key", how="left")
    for a in ATOMS:
        D[f"rb_{a}"] = -D[f"rbmrb_lacs_add_{a}_ppm"]
        D.loc[D[f"rb_{a}"] == 0, f"rb_{a}"] = 0.0  # -0.0 -> 0.0
        D[f"rbp_{a}"] = -D[f"rbmrb_panav_add_{a}_ppm"]
        D[f"tz_{a}"] = D[f"tz_lacs_off_{a}_ppm"].astype(float)
        D[f"tz_{a}"] = tz_lacs_fitted(D, a)  # NaN where TriZOD's LACS was not fitted
        D[f"tztot_{a}"] = D[f"tz_total_off_{a}_ppm"].astype(float)
    bad = fit_disagreements(D[D.match_status == "matched"])
    if bad:
        raise SystemExit(
            f"the release ({REL}) and the re-run of this checkout's LACS on the chains as "
            f"the scorer read them ({SNAP}) disagree, so a released 0.0 cannot be read as "
            "'not fitted' (was the release built by other LACS code or from another "
            "snapshot? set RBMRB_RELEASE to one built by this checkout, RBMRB_SNAPSHOT to "
            "its snapshot): "
            + "; ".join(f"{a} {len(k)} ({', '.join(k[:5])})" for a, k in bad.items())
        )
    return D


def reimpl_validation(D: pd.DataFrame) -> dict:
    """3. The makeshift re-implementation (``ms_``) against the published rBMRB LACS
    offsets, per atom."""
    val = {}
    for a in ATOMS:
        s = D.in_lacs_v1
        pub, mine = D.loc[s, f"rb_{a}"], D.loc[s, f"ms_{a}"]
        both = pub.notna() & mine.notna()
        dd = (pub - mine)[both].abs()
        val[a] = {
            "lists_lacs_v1": int(s.sum()),
            "published_fitted": int(pub.notna().sum()),
            "reimpl_fitted": int(mine.notna().sum()),
            "fitted_status_agree": int((pub.notna() == mine.notna()).sum()),
            "both_fitted": int(both.sum()),
            "frac_abs_diff_le_0.001": float((dd <= 1e-3).mean()),
            "frac_abs_diff_le_0.01": float((dd <= 1e-2).mean()),
            "median_abs_diff": float(dd.median()),
            "zero_status_agree": float(((pub[both] == 0) == (mine[both] == 0)).mean()),
        }
    return val


def n_baseline_constant() -> dict:
    """4. The N/HN baseline constant between the two preceding-residue tables."""
    import trizod.lacs.lacs as tl

    const = {}
    for aa in tl._ORDN_NCORR_RAW:
        ms_corr = MS_N_PREV[aa] - MS_N_PREV["G"]
        tz_corr = tl._NCORR[aa][tl._NCORR_N]
        const[aa] = round(ms_corr - tz_corr, 6)
    return {
        "per_prev_residue(ms_corr - tz_corr)": const,
        "unique_values": sorted(set(const.values())),
        "meaning": "TriZOD Y_N = makeshift Y_N + c for every preceding residue type, so TriZOD's N "
        "offset (subtract) = makeshift's + c with identical fits; c = 1.486 - (124.0 - 123.2).",
        "tz_hn_corr_mean_over_20aa": float(
            np.mean([tl._NCORR[aa][tl._NCORR_H] for aa in tl._NCORR])
        ),
        "makeshift_post_fit_constant": "none (makeshift/reref/lacs.py returns -fit intercept; no 0.465)",
        "trizod_post_fit_constant": "none (removed, issue #20)",
    }


def comparisons(D: pd.DataFrame, v1: pd.Series, v2: pd.Series) -> dict:
    """5. rBMRB LACS against TriZOD's LACS and total offsets on the matched lacs_v1 and
    lacs_v2 lists."""
    comps = {}
    sets = {"matched_lacs_v1": v1, "matched_lacs_v2": v2}
    for sname, s in sets.items():
        comps[sname] = {}
        for a in ATOMS:
            X = D.loc[s]
            comps[sname][a] = {
                "rb_lacs_vs_tz_lacs": agree_sets(X[f"tz_{a}"], X[f"rb_{a}"], a),
                "rb_lacs_vs_tz_total": agree_sets(X[f"tztot_{a}"], X[f"rb_{a}"], a),
            }
    return comps


def fit_contingency(D: pd.DataFrame, matched: pd.Series) -> dict:
    """5. Fitted / zero / nonzero status of both sides on the matched lists (incl. those
    not in lacs_v1), before and after makeshift's dead band, and the decision agreement
    (apply an offset or not) under the dead band."""
    cont = {}
    for a in ATOMS:
        X = D.loc[matched]
        rbcat = np.select(
            [~X.in_lacs_v1, X[f"rb_{a}"].isna(), X[f"rb_{a}"] == 0],
            ["list_not_in_lacs_v1", "not_fitted", "zero_deadband"],
            "nonzero",
        )
        # the released value (0.0 also where TriZOD's LACS was not fitted)
        tzrel = X[f"tz_lacs_off_{a}_ppm"].astype(float)
        tzcat = np.select([tzrel.isna(), tzrel == 0], ["null", "zero"], "nonzero")
        tzdb = np.where(
            tzrel.abs() > DEADBAND[a] + 1e-9,
            "nonzero",
            np.where(tzrel.isna(), "null", "zero"),
        )
        ct = pd.crosstab(pd.Series(rbcat, name="rb"), pd.Series(tzcat, name="tz"))
        ct2 = pd.crosstab(
            pd.Series(rbcat, name="rb"), pd.Series(tzdb, name="tz_deadbanded")
        )
        # TriZOD zero split by whether TriZOD's LACS fits on the scorer's input (tzs);
        # how many released offsets the unfiltered deposited values (tzt) reproduce
        tzs_none = X[f"tzs_{a}"].isna()
        z = tzrel == 0
        cont[a] = {
            "rb_x_tz": {r: {c: int(ct.loc[r, c]) for c in ct.columns} for r in ct.index},
            "rb_x_tz_after_makeshift_deadband": {r: {c: int(ct2.loc[r, c]) for c in ct2.columns} for r in ct2.index},
            "tz_zero_not_fitted(tzs none)": int((z & tzs_none).sum()),
            "tz_zero_fitted_as_zero(tzs value)": int((z & ~tzs_none).sum()),
            f"tz_nonzero_reproduced_by_unfiltered_values_frac(tzt,|d|<={FIT_TOL})": float(
                ((tzrel - X[f"tzt_{a}"]).abs() <= FIT_TOL)[~z & X[f"tzt_{a}"].notna()].mean()),
        }  # fmt: skip
        # decision agreement after applying makeshift's dead band to TriZOD
        fit = X.in_lacs_v1 & X[f"rb_{a}"].notna()
        rb_apply = X[f"rb_{a}"][fit] != 0
        tz_apply = tzrel[fit].abs() > DEADBAND[a] + 1e-9
        cont[a]["decision_agreement_deadband"] = {
            "n": int(fit.sum()),
            "both_apply": int((rb_apply & tz_apply).sum()),
            "neither": int((~rb_apply & ~tz_apply).sum()),
            "rb_only": int((rb_apply & ~tz_apply).sum()),
            "tz_only": int((~rb_apply & tz_apply).sum()),
            "frac_agree": float((rb_apply == tz_apply).mean()),
            "cohen_kappa": _kappa(rb_apply.to_numpy(), tz_apply.to_numpy()),
        }
    return cont


def decomposition(D: pd.DataFrame, matched: pd.Series) -> dict:
    """6. The comparison decomposed on identical input: algorithm (tzr vs ms_raw),
    segments (CA, CB), input (release vs tzr, tzt) and the N/HN table (tzr_msb)."""
    dec = {}
    s_all = D.in_noref_v1  # every rBMRB list, matched or not, for the re-runs
    for a in ATOMS:
        X = D.loc[s_all]
        dec[a] = {
            "algorithms_same_input:tzr_vs_ms_raw(no deadband)": agree_sets(
                X[f"tzr_{a}"], X[f"ms_raw_{a}"], a
            ),
            "algorithms_same_input:tzr_vs_ms(published-style)": agree_sets(
                X[f"tzr_{a}"], X[f"ms_{a}"], a
            ),
        }
        if a in ("CA", "CB"):
            dec[a]["segments_only:ms_raw_split1_vs_ms_raw"] = agree_sets(
                X[f"ms_raw_{a}"], X["ms_raw_split1_CA"], a
            )
            dec[a]["algorithms_same_input:tzr_vs_ms_raw_split1"] = agree_sets(
                X[f"tzr_{a}"], X["ms_raw_split1_CA"], a
            )
        Xm = D.loc[matched]
        dec[a]["input_effect:tz_release_vs_tzr(TriZOD alg, rBMRB input)"] = agree_sets(
            Xm[f"tz_{a}"], Xm[f"tzr_{a}"], a
        )
        dec[a][
            "input_effect:tz_release_vs_tzt(TriZOD alg, TriZOD values unfiltered)"
        ] = agree_sets(Xm[f"tz_{a}"], Xm[f"tzt_{a}"], a)
        if a in ("N", "H"):
            dec[a]["fit_only:tzr_msbaseline_vs_ms_raw"] = agree_sets(
                X[f"tzr_msb_{a}"], X[f"ms_raw_{a}"], a
            )
            dec[a]["baseline_only:tzr_vs_tzr_msbaseline"] = agree_sets(
                X[f"tzr_msb_{a}"], X[f"tzr_{a}"], a
            )
    return dec


def panav_triangulation(D: pd.DataFrame, v1: pd.Series) -> dict:
    """7. Every LACS variant against the two PANAV runs (makeshift's, panav.jar's)."""
    tri = {}
    for a in ATOMS:
        X = D.loc[v1]
        t = {}
        refs = [("rb_panav(makeshift)", f"rbp_{a}")] + (
            [("panav_jar", f"jar_{a}")] if a != "H" else []
        )
        for rname, rcol in refs:
            for oname, ocol in (("rb_lacs", f"rb_{a}"), ("rb_lacs_nodeadband(reimpl)", f"ms_raw_{a}"),
                                ("tz_lacs", f"tz_{a}"), ("tz_total", f"tztot_{a}"), ("tz_alg_on_rb_input", f"tzr_{a}")):  # fmt: skip
                t[f"{oname}_vs_{rname}"] = agree_sets(X[rcol], X[ocol], a)
        tri[a] = t
    return tri


def by_disorder(D: pd.DataFrame, v1: pd.Series) -> dict:
    """8. rBMRB vs TriZOD LACS on disordered (chain mean G >= DIS_G), not disordered and
    ordered (< ORD_G) lists; for N also the same-input and PANAV comparisons."""
    dis = {}
    for a in ATOMS:
        X = D.loc[v1]
        g = X.tz_mean_g
        dis[a] = {
            "disordered(mean_g>=0.35)": agree_sets(
                X[f"tz_{a}"][g >= DIS_G], X[f"rb_{a}"][g >= DIS_G], a
            ),
            "not_disordered(mean_g<0.35)": agree_sets(
                X[f"tz_{a}"][g < DIS_G], X[f"rb_{a}"][g < DIS_G], a
            ),
            "ordered(mean_g<0.15)": agree_sets(
                X[f"tz_{a}"][g < ORD_G], X[f"rb_{a}"][g < ORD_G], a
            ),
            "n_disordered_lists": int((g >= DIS_G).sum()),
            "n_rb_fitted_disordered": int(((g >= DIS_G) & X[f"rb_{a}"].notna()).sum()),
            "n_tz_nonzero_disordered": int(
                ((g >= DIS_G) & nonzero(X[f"tz_{a}"])).sum()
            ),
        }
        # N with the baseline constant removed, by disorder
        if a == "N":
            for lab, sel in (("disordered", g >= DIS_G), ("not_disordered", g < DIS_G)):
                dis[a][f"algorithms_same_input_{lab}:tzr_vs_ms_raw"] = agree(
                    X.loc[sel, "tzr_N"], X.loc[sel, "ms_raw_N"]
                )
                dis[a][f"tz_vs_panav_jar_{lab}"] = agree(
                    X.loc[sel, "jar_N"], X.loc[sel, "tz_N"]
                )
                dis[a][f"rb_lacs_vs_panav_jar_{lab}"] = agree(
                    X.loc[sel, "jar_N"], X.loc[sel, "rb_N"]
                )
    return dis


def n_offset_summary(D: pd.DataFrame, matched: pd.Series) -> dict:
    """9. rBMRB's quoted N summary (add convention), with the re-implementation and
    TriZOD next to it."""
    nsum = {}
    for sname, s in (("lacs_v1_all", D.in_lacs_v1), ("lacs_v2_all", D.in_lacs_v2)):
        v = D.loc[s, "rbmrb_lacs_add_N_ppm"].dropna()
        nsum[sname] = {"n": int(len(v)), "mean_add": float(v.mean()), "sd_add": float(v.std()),
                       "n_zero": int((v == 0).sum()), "n_pos": int((v > 0).sum()), "n_neg": int((v < 0).sum()),
                       "mean_abs_add": float(v.abs().mean())}  # fmt: skip
        vr = -D.loc[s, "ms_raw_N"].dropna()
        nsum[sname]["reimpl_no_deadband_mean_add"] = float(vr.mean())
        nsum[sname]["reimpl_no_deadband_median_add"] = float(vr.median())
        vt = D.loc[s & matched, "tz_N"].dropna()
        nsum[sname]["tz_lacs_N_mean_sub"] = float(vt.mean())
        nsum[sname]["tz_lacs_N_median_sub"] = float(vt.median())
    return nsum


def n_rb_corrected_lists(D: pd.DataFrame, v2: pd.Series) -> dict:
    """9. rBMRB lists whose N was actually shifted (released v2, matched): what do the
    others say?"""
    s = v2 & D.rb_N.notna() & (D.rb_N != 0)
    X = D.loc[s]
    return {
        "n": int(s.sum()),
        "n_rb_sub_negative(N raised)": int((X.rb_N < 0).sum()),
        "median_rb_N_sub": float(X.rb_N.median()),
        "tz_n": int(X.tz_N.notna().sum()),
        "median_tz_lacs_N": float(X.tz_N.median()),
        "frac_tz_abs_le_0.25": frac_abs_le(X.tz_N, 0.25),
        "frac_tz_abs_le_0.70": frac_abs_le(X.tz_N, 0.70),
        "jar_n": int(X.jar_N.notna().sum()),
        "median_jar_N": float(X.jar_N.median()),
        "frac_jar_abs_le_0.25": frac_abs_le(X.jar_N, 0.25),
        "median_rb_panav_N": float(X.rbp_N.median()),
        "frac_rb_panav_abs_le_0.25": frac_abs_le(X.rbp_N, 0.25),
    }


def outliers(D: pd.DataFrame, v1: pd.Series, res: dict) -> None:
    """10. The 10 largest rBMRB - TriZOD differences per atom with their cause
    (outliers.csv, res["outliers_top10_per_atom"]) and the causes of every |d| > 1 ppm
    (res["large_diff_gt1ppm"])."""
    ol = []
    for a in ATOMS:
        X = D.loc[v1 & D[f"rb_{a}"].notna() & D[f"tz_{a}"].notna()].copy()
        X["absd"] = (X[f"rb_{a}"] - X[f"tz_{a}"]).abs()
        for _, r in X.nlargest(10, "absd").iterrows():
            cause = _cause(r, a)
            ol.append({"atom": a, "key": r.key, "trizod_id": r.trizod_id, "rb_lacs": r[f"rb_{a}"],
                       "tz_lacs": r[f"tz_{a}"], "tz_total": r[f"tztot_{a}"], "rb_panav": r[f"rbp_{a}"],
                       "panav_jar": r.get(f"jar_{a}", np.nan), "ms_reimpl_raw": r[f"ms_raw_{a}"],
                       "tz_alg_on_rb_input": r[f"tzr_{a}"], "tz_alg_on_tz_values_unfiltered": r[f"tzt_{a}"],
                       "n_cacb_noGCP_rb": r.n_cacb_noGCP_rb, "n_cacb_noGCP_tz": r.n_cacb_noGCP_tz,
                       "n_rb_noref": r[f"n_rb_noref_{a}"], "tz_mean_g": r.tz_mean_g,
                       "content_flag": r.content_flag, "cause": cause})  # fmt: skip
        # how many |d| > 1 ppm and their causes
        Xb = X[X.absd > 1.0]
        res.setdefault("large_diff_gt1ppm", {})[a] = {
            "n": int(len(Xb)), "of": int(len(X)),
            "causes": pd.Series([_cause(r, a) for _, r in Xb.iterrows()], dtype=object).value_counts().to_dict(),
        }  # fmt: skip
    OL = pd.DataFrame(ol)
    OL.to_csv(OUT / "outliers.csv", index=False)
    res["outliers_top10_per_atom"] = OL.round(4).to_dict(orient="records")


def write_pairs(D: pd.DataFrame) -> None:
    """pairs.parquet: one row per list with every offset column of the comparison."""
    keep = ["ms_raw_split1_CA", "key", "entry_id", "k", "st_id", "trizod_id", "match_status", "in_lacs_v1", "in_lacs_v2",
            "tz_mean_g", "tz_split", "content_flag", "n_cacb_noGCP_rb", "n_cacb_noGCP_tz"]  # fmt: skip
    for a in ATOMS:
        keep += [
            f"rb_{a}",
            f"ms_{a}",
            f"ms_raw_{a}",
            f"tz_{a}",
            f"tztot_{a}",
            f"tzr_{a}",
            f"tzt_{a}",
            f"tzs_{a}",
            f"rbp_{a}",
        ]
        keep += [f"jar_{a}"] if a != "H" else []
        keep += [f"tzr_msb_{a}"] if a in ("N", "H") else []
    D[keep].to_parquet(OUT / "pairs.parquet", index=False)


# ------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute the re-runs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"inputs": {"lists": str(MATCH / "lists.parquet"), "residues": str(MATCH / "residues.parquet"),
                            "panav_jar": str(JAR), "panav_loops": f"rbmrb_common.panav_loop_map on {SNAP}"}}  # fmt: skip

    L = pd.read_parquet(MATCH / "lists.parquet")
    L["st_id"] = L["st_id"].astype("string")
    R = load_residue_arrays(set(L.key))
    print(f"lists {len(L):,}; residue rows (5 atoms) {len(R):,}")

    # ---------------- 1. sign conventions, empirically ---------------------------------
    sign = sign_check(R, L)
    res["sign_check"] = sign
    res["sign_convention"] = (
        "rBMRB: corrected = raw + add (verified: max|lacs-noref-add| ~1e-14). TriZOD: corrected = raw - "
        "offset_applied, offset_applied == total_off_<A>_ppm. All offsets here are in TriZOD's "
        "convention: rb_sub = -add (positive = deposited shifts too high)."
    )
    print(json.dumps(sign, indent=1))

    # ---------------- 2. re-runs on the rBMRB input ---------------------------------------
    D = offsets_table(L, load_reruns(R, L, args.force))
    J = load_jar(L)
    D = D.merge(J, on=["entry_id", "st_id"], how="left")
    res["panav_jar_lists_mapped"] = int(D.jar_N.notna().sum())

    matched = D.match_status == "matched"
    v1 = matched & D.in_lacs_v1
    v2 = matched & D.in_lacs_v2
    res["counts"] = {"lists": len(D), "matched": int(matched.sum()), "matched_lacs_v1": int(v1.sum()),
                     "matched_lacs_v2": int(v2.sum()), "matched_panav_v1": int((matched & D.in_panav_v1).sum())}  # fmt: skip

    # ---------------- 3. validation of the makeshift re-implementation --------------------
    val = reimpl_validation(D)
    res["makeshift_reimpl_validation"] = val
    print("validation", json.dumps(val, indent=1))

    # ---------------- 4.-10. ---------------------------------------------------------------
    res["n_baseline_table_constant"] = n_baseline_constant()
    res["comparison"] = comparisons(D, v1, v2)
    res["contingency"] = fit_contingency(D, matched)
    res["decomposition"] = decomposition(D, matched)
    res["panav_triangulation"] = panav_triangulation(D, v1)
    res["by_disorder"] = by_disorder(D, v1)
    res["n_offset_summary_add_convention"] = n_offset_summary(D, matched)
    res["n_rb_corrected_lists_v2"] = n_rb_corrected_lists(D, v2)
    outliers(D, v1, res)
    write_pairs(D)

    (OUT / "results.json").write_text(json.dumps(_clean(res), indent=1))
    plots(D, v1)
    write_md(res)
    print("wrote", OUT)


def _kappa(a, b):
    """Cohen's kappa of two boolean decisions; None when chance agreement is 1."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def _cause(r, a):
    """The most likely cause of a large rBMRB - TriZOD LACS difference of atom ``a`` in
    the pairs row ``r``."""
    rb, tz = r[f"rb_{a}"], r[f"tz_{a}"]
    msr, tzr = r[f"ms_raw_{a}"], r[f"tzr_{a}"]
    if r.content_flag != "exact":
        return f"input_version({r.content_flag})"
    if not np.isfinite(tz):  # tz_lacs_fitted: TriZOD's LACS not fitted
        return "tz_not_fitted(<20 obs)"
    if r.n_cacb_noGCP_rb < 0.8 * r.n_cacb_noGCP_tz:
        return "rb_5sd_mask_removed_CA/CB(input)"
    if (
        a == "N"
        and np.isfinite(tzr)
        and np.isfinite(msr)
        and abs((tzr - N_TABLE_GAP) - msr) <= 0.5
    ):
        return "n_baseline_constant(+deadband)"
    if rb == 0 and np.isfinite(msr) and abs(msr) <= DEADBAND[a]:
        return "rb_deadband"
    if np.isfinite(tzr) and np.isfinite(tz) and abs(tzr - tz) > 0.5:
        return "input_difference(tz values != rb values)"
    return "fit_procedure(same input)"


def _clean(o):
    """``o`` with str keys and JSON-safe values (non-finite floats as None)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ------------------------------------------------------------------------------------
def plots(D, v1):
    """scatter_lacs.png (per atom: release and same input) and n_offset.png (N)."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    X = D.loc[v1]
    fig, axs = plt.subplots(2, 5, figsize=(17, 7))
    for j, a in enumerate(ATOMS):
        ax = axs[0, j]
        w = WINDOW[a]
        x, y = X[f"tz_{a}"], X[f"rb_{a}"]
        m = x.notna() & y.notna()
        ax.scatter(x[m].clip(-w, w), y[m].clip(-w, w), s=3, alpha=0.3, c="k", lw=0)
        ax.plot([-w, w], [-w, w], c="tab:red", lw=0.7)
        ax.axhspan(-DEADBAND[a], DEADBAND[a], color="tab:blue", alpha=0.1)
        ax.set(
            xlim=(-w, w),
            ylim=(-w, w),
            xlabel=f"TriZOD lacs_off_{a} (ppm)",
            ylabel=f"rBMRB LACS {a} (-add, ppm)",
        )
        ax.set_title(f"{a}: n={int(m.sum())}")
        ax = axs[1, j]
        x2, y2 = X[f"tzr_{a}"], X[f"ms_raw_{a}"]
        m2 = x2.notna() & y2.notna()
        ax.scatter(x2[m2].clip(-w, w), y2[m2].clip(-w, w), s=3, alpha=0.3, c="k", lw=0)
        ax.plot([-w, w], [-w, w], c="tab:red", lw=0.7)
        if a == "N":
            ax.plot(
                [-w, w],
                [-w - N_TABLE_GAP, w - N_TABLE_GAP],
                c="tab:orange",
                lw=0.7,
                ls="--",
                label="y = x - 0.686",
            )
            ax.legend(fontsize=7)
        ax.set(
            xlim=(-w, w),
            ylim=(-w, w),
            xlabel=f"TriZOD alg on rBMRB input {a}",
            ylabel=f"makeshift reimpl, no dead band {a}",
        )
        ax.set_title(f"same input: n={int(m2.sum())}")
    fig.tight_layout()
    fig.savefig(OUT / "scatter_lacs.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(-3, 3, 241)
    for lab, col, c in (("rBMRB LACS (published)", "rb_N", "tab:blue"), ("makeshift reimpl, no dead band", "ms_raw_N", "tab:orange"),
                        ("TriZOD LACS (release)", "tz_N", "k")):  # fmt: skip
        v = X[col].dropna()
        axs[0].hist(
            v.clip(-3, 3),
            bins=bins,
            histtype="step",
            label=f"{lab} n={len(v)}",
            color=c,
        )
    axs[0].set(
        xlabel="N offset, TriZOD convention (ppm)",
        yscale="log",
        title="N offset distributions",
    )
    axs[0].legend(fontsize=7)
    for lab, d, c in (("ms_raw - tzr (same input)", X.ms_raw_N - X.tzr_N, "tab:orange"),
                      ("ms_raw - tzr_msbaseline (same input, same table)", X.ms_raw_N - X.tzr_msb_N, "tab:green"),
                      ("rb_lacs - jar PANAV", X.rb_N - X.jar_N, "tab:blue"),
                      ("tz_lacs - jar PANAV", X.tz_N - X.jar_N, "k")):  # fmt: skip
        d = d.dropna()
        axs[1].hist(
            d.clip(-3, 3),
            bins=bins,
            histtype="step",
            label=f"{lab} (med {d.median():.3f})",
            color=c,
        )
    axs[1].axvline(-N_TABLE_GAP, c="tab:red", lw=0.6, ls="--")
    axs[1].set(xlabel="difference (ppm)", title="N differences")
    axs[1].legend(fontsize=7)
    x, y = X.tz_N, X.rb_N
    m = x.notna() & y.notna()
    mean, d = ((x + y) / 2)[m], (y - x)[m]
    axs[2].scatter(mean.clip(-6, 6), d.clip(-6, 6), s=3, alpha=0.3, c="k", lw=0)
    b, sd = d.mean(), d.std()
    for v in (b, b - 1.96 * sd, b + 1.96 * sd):
        axs[2].axhline(v, c="tab:red", lw=0.6)
    axs[2].set(
        xlabel="mean of rBMRB and TriZOD N (ppm)",
        ylabel="rBMRB - TriZOD (ppm)",
        title="Bland-Altman N (clipped +-6)",
    )
    fig.tight_layout()
    fig.savefig(OUT / "n_offset.png", dpi=130)
    plt.close(fig)


def _f(x, nd=2):
    """A float with ``nd`` decimals, ``NA`` for None."""
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_md(res):
    """results.md: the reading and the main tables, from ``res``."""
    lines = [f"# LACS vs LACS: rBMRB (makeshift) vs TriZOD ({REL.name})", "",
             "Offsets in TriZOD's convention (subtract from the deposited shift). d = rBMRB - TriZOD.",
             "Generated by scripts/rbmrb/analyse_lacs.py; every number is in results.json.", ""]  # fmt: skip
    nb, nc = (
        res["n_offset_summary_add_convention"]["lacs_v2_all"],
        res["n_rb_corrected_lists_v2"],
    )
    dv = res["decomposition"]
    lines += [
        "## Reading", "",
        "- 13C (CA, CB, C): the two LACS agree. On the same input the only systematic CA/CB difference "
        f"({_f(dv['CA']['algorithms_same_input:tzr_vs_ms_raw(no deadband)']['all']['median_diff'], 3)} ppm) disappears "
        f"({_f(dv['CA']['algorithms_same_input:tzr_vs_ms_raw_split1']['all']['median_diff'], 3)} ppm) when makeshift's "
        "segments (x>=0 | x<0) are replaced by ord.m's overlapping ones (x<1 | x>-1).",
        "- N: makeshift adds no post-fit constant (no 0.465), but its preceding-residue table is anchored at Gly "
        "(Table 8 minus 124.0) while TriZOD's is ordN.m's raw table minus 1.486; the two differ by exactly 0.686 ppm "
        "for every residue type. With the table swapped, the same-input N median difference goes from "
        f"{_f(dv['N']['algorithms_same_input:tzr_vs_ms_raw(no deadband)']['all']['median_diff'], 3)} to "
        f"{_f(dv['N']['fit_only:tzr_msbaseline_vs_ms_raw']['all']['median_diff'], 3)} ppm. Both PANAV runs side with "
        "TriZOD (median N - PANAV ~0) and against rBMRB LACS (~ -0.55 to -0.66).",
        f"- Consequence: rBMRB LACS shifted N in {nc['n']} of the {nb['n']} released lists that have an N fit, "
        f"{nc['n_rb_sub_negative(N raised)']} of them upwards (median {_f(-nc['median_rb_N_sub'], 3)} ppm added); "
        f"for those lists TriZOD's median N offset is {_f(nc['median_tz_lacs_N'], 3)} and panav.jar's {_f(nc['median_jar_N'], 3)}.",
        "- H: same story at 0.06 ppm scale (TriZOD subtracts ordN.m's HN table, makeshift none).",
        "- The 0.10/0.70/0.12 ppm dead band of makeshift zeroes small offsets; TriZOD applies every fitted offset "
        "(rounded to 0.01 ppm) and returns none below 20 residues (makeshift: 10 CA/CB points, 20 C, 3 N/H).", ""]  # fmt: skip
    lines += ["## Released rBMRB lists (lacs_v2, matched): rBMRB LACS vs TriZOD lacs_off", "",
              "| atom | set | n | r | rho | median d | MAD d | bias | LoA | <=0.1 | <=0.25 | <=0.5 | Deming |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in ATOMS:
        for s in ("all", "both_nonzero", "window"):
            m = res["comparison"]["matched_lacs_v2"][a]["rb_lacs_vs_tz_lacs"][s]
            if m.get("n", 0) < 3:
                continue
            lines.append(
                f"| {a} | {s} | {m['n']} | {_f(m['pearson_r'])} | {_f(m['spearman_rho'])} | {_f(m['median_diff'], 3)} | "
                f"{_f(m['mad_diff'], 3)} | {_f(m['mean_diff_bias'], 3)} | [{_f(m['loa_low'])}, {_f(m['loa_high'])}] | "
                f"{_f(m['frac_within_0.1'])} | {_f(m['frac_within_0.25'])} | {_f(m['frac_within_0.5'])} | {_f(m['deming_slope'])} |"
            )
    lines += ["", "## Same input (rBMRB raw values): TriZOD algorithm vs makeshift re-implementation without dead band", "",
              "| atom | n | r | median d | MAD d | <=0.1 | <=0.25 |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in ATOMS:
        m = res["decomposition"][a]["algorithms_same_input:tzr_vs_ms_raw(no deadband)"][
            "all"
        ]
        lines.append(f"| {a} | {m['n']} | {_f(m['pearson_r'])} | {_f(m['median_diff'], 3)} | {_f(m['mad_diff'], 3)} | "
                     f"{_f(m['frac_within_0.1'])} | {_f(m['frac_within_0.25'])} |")  # fmt: skip
    for a in ("N", "H"):
        m = res["decomposition"][a]["fit_only:tzr_msbaseline_vs_ms_raw"]["all"]
        lines.append(f"| {a} (TriZOD with makeshift's N/HN table) | {m['n']} | {_f(m['pearson_r'])} | {_f(m['median_diff'], 3)} | "
                     f"{_f(m['mad_diff'], 3)} | {_f(m['frac_within_0.1'])} | {_f(m['frac_within_0.25'])} |")  # fmt: skip
    lines += [
        "",
        "## rBMRB LACS vs TriZOD TOTAL offset (LACS + POTENCI residual), lacs_v2 matched, all pairs",
        "",
    ]
    for a in ATOMS:
        m = res["comparison"]["matched_lacs_v2"][a]["rb_lacs_vs_tz_total"]["all"]
        lines.append(f"- {a}: n={m['n']}, r {_f(m['pearson_r'])}, median d {_f(m['median_diff'], 3)}, "
                     f"<=0.25 {_f(m['frac_within_0.25'])}")  # fmt: skip
    lines += [
        "",
        "## Against PANAV (lacs_v1 matched, window; median of (method - PANAV), r)",
        "",
    ]
    for a in ("CA", "CB", "C", "N"):
        for k in ("rb_lacs_vs_panav_jar", "rb_lacs_nodeadband(reimpl)_vs_panav_jar", "tz_lacs_vs_panav_jar",
                  "rb_lacs_vs_rb_panav(makeshift)", "rb_lacs_nodeadband(reimpl)_vs_rb_panav(makeshift)", "tz_lacs_vs_rb_panav(makeshift)"):  # fmt: skip
            m = res["panav_triangulation"][a][k]["window"]
            lines.append(
                f"- {a} {k}: n={m['n']}, median {_f(m['median_diff'], 3)}, r {_f(m['pearson_r'])}"
            )
    lines += ["", "## Large differences (|d| > 1 ppm, lacs_v1 matched) by cause", ""]
    for a in ATOMS:
        x = res["large_diff_gt1ppm"][a]
        lines.append(f"- {a}: {x['n']} of {x['of']}: {x['causes']}")
    v = res["makeshift_reimpl_validation"]
    lines += [
        "",
        "## Re-implementation check (published rBMRB offset reproduced within 0.01 ppm)",
        "",
    ]
    lines += [f"- {a}: {v[a]['both_fitted']} lists, {_f(v[a]['frac_abs_diff_le_0.01'], 4)}; fitted status agrees "
              f"{v[a]['fitted_status_agree']}/{v[a]['lists_lacs_v1']}" for a in ATOMS]  # fmt: skip
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

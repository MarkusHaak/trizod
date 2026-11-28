#!/usr/bin/env python3
"""rBMRB PANAV (makeshift Python port) vs BMRB panav.jar vs TriZOD offsets and flags.

Three questions, all on the same BMRB shift lists:

(i)  Is makeshift-PANAV (the offsets shipped in rBMRB ``panav_v1``) a faithful
     reimplementation of BMRB's panav.jar? Compared with TriZOD's own jar run
     (``data/external/panav_offsets.json``, ``scripts/fetch_panav_bmrb.py``).
(ii) rBMRB PANAV offsets vs TriZOD total and LACS-only offsets per atom, with the
     manuscript's metric set (Pearson r over all lists, r inside the plotted window
     |offset| <= 4 ppm 13C / 6 ppm 15N on BOTH axes, Spearman rho), next to the same
     metrics for TriZOD vs jar -- recomputed here on the v0.4.1 release with the
     ``scripts/figures/paper/fig2b_panav.py`` matching, and on the common lists.
(iii) Do rBMRB's PANAV deviant/suspicious flags coincide with TriZOD's
     ``is_far_outlier`` flag or with what TriZOD masks?

Sign conventions (all verified empirically below, ``sign_checks``):
  * rBMRB:  corrected = raw + add            (``rbmrb_panav_add_*``)
  * jar:    corrected = raw + p              (PANAV "Reference offsets"; fig2b plots -p)
  * TriZOD: corrected = raw - offset         (``total_off_*``, ``lacs_off_*``)
  so  rBMRB add ~ jar p  and  -add (``rbmrb_panav_sub_*``) ~ TriZOD offset.

Inputs (read-only): ``match/lists.parquet`` and ``match/residues.parquet`` from
``scripts/rbmrb/build_match.py``; the jar JSON; the v0.4.1 ``trizod_dataset.parquet``;
the two BMRB snapshots, parsed with pynmrstar (serial):
  * ``data/raw/bmrb_entries`` -- the files the jar ran on (its loop index refers to
    them), also the pre-2026-11-11 snapshot;
  * ``data/raw/bmrb_entries_2026-11-11`` -- the files of v0.4.1 and of the match.

Run (code worktree root)::

    uv run --with pyarrow --with scipy --with matplotlib python scripts/rbmrb/analyse_panav.py

Outputs: ``data/interim/rbmrb-compare-2026-11-27/panav/`` -- results.json (every
number), results.md, lists_panav.parquet (one row per rBMRB panav_v1 list with all
three offsets), loop_map.json (cache of the pynmrstar loop scan), PNG diagnostics.
"""

from __future__ import annotations

import os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from trizod.offsets import lacs_off_ppm_col, total_off_ppm_col

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
MATCH = ROOT / "data/interim/rbmrb-compare-2026-11-27/match"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/panav"
JAR = ROOT / "data/interim/rebuild-2026-11-24/root/data/external/panav_offsets.json"
MAIN = ROOT / "data/release/trizod-dataset-v0.4.1/trizod_dataset.parquet"
SNAP_OLD = ROOT / "data/raw/bmrb_entries"
SNAP_NEW = ROOT / "data/raw/bmrb_entries_2026-11-11"

ATOMS = ["CA", "CB", "C", "N"]
JAR_KEY = {"CA": "CA", "CB": "CB", "C": "CO", "N": "N"}
LIMS = {"CA": 4.0, "CB": 4.0, "C": 4.0, "N": 6.0}  # manuscript window (ppm, +/-)
MANUSCRIPT = {  # TriZOD vs jar, as quoted in the manuscript (S18)
    "all": {"CA": 0.80, "CB": 0.68, "C": 0.38, "N": 0.50},
    "window": {"CA": 0.87, "CB": 0.87, "C": 0.90, "N": 0.73},
}

R: dict = {}  # every number, -> results.json


def log(m: str) -> None:
    print(m, flush=True)


# ----------------------------------------------------------------------------------
# loop index -> st_id (same traversal as fig2b_panav._loop_st_ids)
# ----------------------------------------------------------------------------------
def loop_st_ids(snap: Path, entry_id: str):
    import pynmrstar

    f = snap / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    if not f.exists():
        return None, None
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    try:
        ent = pynmrstar.Entry.from_file(str(f))
    except Exception:  # noqa: BLE001
        return None, sha
    out = []
    for sf in ent.frame_list:
        for lp in sf.loops:
            if lp.category.lower() != "_atom_chem_shift":
                continue
            sid = sf.get_tag("ID")
            col = sorted(set(lp.get_tag("Assigned_chem_shift_list_ID")) - {".", "?"})
            st = sid[0] if sid else (col[0] if col else None)
            if sid and col and col != [sid[0]]:
                st = f"MISMATCH:{sid[0]}|{','.join(col)}"
            out.append(st)
    return out, sha


def build_loop_map(entries: list[str], refresh: bool) -> dict:
    cache = OUT / "loop_map.json"
    if cache.exists() and not refresh:
        m = json.loads(cache.read_text())
        if set(entries) <= set(m):
            return m
    m = {}
    for i, e in enumerate(sorted(entries)):
        lo, so = loop_st_ids(SNAP_OLD, e)
        ln, sn = loop_st_ids(SNAP_NEW, e)
        m[e] = {"old": lo, "new": ln, "sha_old": so, "sha_new": sn}
        if (i + 1) % 2000 == 0:
            log(f"  loop scan {i + 1:,}/{len(entries):,}")
    cache.write_text(json.dumps(m, sort_keys=True))
    return m


# ----------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------
def pear(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def spear(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(stats.spearmanr(x[m], y[m]).statistic)


def manuscript_metrics(x, y, L) -> dict:
    """fig2b metric set: r all, r inside |x|,|y| <= L, Spearman, counts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    win = m & (np.abs(x) <= L) & (np.abs(y) <= L)
    d = (y - x)[m]
    gross = m & (((np.abs(x) > 20) & (y == 0)) | ((np.abs(y) > 20) & (x == 0)))
    return {
        "n": int(m.sum()),
        "pearson_all": pear(x[m], y[m]),
        "pearson_window": pear(x[win], y[win]),
        "n_window": int(win.sum()),
        "n_outside_window": int((m & ~win).sum()),
        "spearman_all": spear(x[m], y[m]),
        "spearman_window": spear(x[win], y[win]),
        "mean_y_minus_x": float(np.mean(d)) if len(d) else float("nan"),
        "median_y_minus_x": float(np.median(d)) if len(d) else float("nan"),
        "median_abs_diff": float(np.median(np.abs(d))) if len(d) else float("nan"),
        "n_gross_one_gt20_other_0": int(gross.sum()),
        "n_y_eq_0": int((m & (y == 0)).sum()),
        # sensitivity: drop lists where the y method applied no offset at all (exact 0)
        "pearson_all_y_ne_0": pear(x[m & (y != 0)], y[m & (y != 0)]),
        "pearson_window_y_ne_0": pear(x[win & (y != 0)], y[win & (y != 0)]),
        "n_x_eq_0": int((m & (x == 0)).sum()),
    }


def agreement_metrics(x, y, L) -> dict:
    """Reimplementation check: x = jar p, y = makeshift add (same convention)."""
    out = manuscript_metrics(x, y, L)
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    ad = np.abs(y - x)[m]
    for t in (0.005, 0.015, 0.05, 0.1, 0.25, 0.5, 1.0):
        out[f"frac_absdiff_le_{t:g}"] = (
            float(np.mean(ad <= t + 1e-9)) if len(ad) else float("nan")
        )
    out["p95_abs_diff"] = float(np.quantile(ad, 0.95)) if len(ad) else float("nan")
    out["max_abs_diff"] = float(ad.max()) if len(ad) else float("nan")
    if m.sum() >= 3:
        lr = stats.linregress(x[m], y[m])
        out["ols_slope_y_on_x"] = float(lr.slope)
        out["ols_intercept"] = float(lr.intercept)
        # robust: Theil-Sen inside the window (a few gross jar offsets dominate OLS)
        w = m & (np.abs(x) <= L) & (np.abs(y) <= L)
        ts = stats.theilslopes(y[w], x[w])
        out["theilsen_slope_window"] = float(ts.slope)
        out["theilsen_intercept_window"] = float(ts.intercept)
    return out


def contingency(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(bool), b.astype(bool)
    n11 = int((a & b).sum())
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    n00 = int((~a & ~b).sum())
    out = {
        "n": int(len(a)),
        "n_a": n11 + n10,
        "n_b": n11 + n01,
        "n_both": n11,
        "n_a_only": n10,
        "n_b_only": n01,
        "n_neither": n00,
        "p_b_given_a": n11 / (n11 + n10) if n11 + n10 else float("nan"),
        "p_b_given_not_a": n01 / (n01 + n00) if n01 + n00 else float("nan"),
        "p_a_given_b": n11 / (n11 + n01) if n11 + n01 else float("nan"),
        "jaccard": n11 / (n11 + n10 + n01) if n11 + n10 + n01 else float("nan"),
    }
    if min(n11, n10, n01, n00) > 0:
        out["odds_ratio"] = (n11 * n00) / (n10 * n01)
        out["fisher_p"] = float(stats.fisher_exact([[n11, n10], [n01, n00]])[1])
    else:
        out["odds_ratio"] = float("nan")
    return out


# ----------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------
def main() -> int:
    refresh = "--refresh" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)

    L = pd.read_parquet(MATCH / "lists.parquet")
    jar = json.loads(JAR.read_text())
    R["inputs"] = {
        "lists_parquet_rows": len(L),
        "jar_entries": len(jar),
        "jar_entries_with_result": sum(1 for v in jar.values() if v),
        "jar_lists": sum(len(v["shift_lists"]) for v in jar.values() if v),
        "jar_offset_key_sets": {},
    }
    ks = {}
    for v in jar.values():
        if v:
            for s in v["shift_lists"].values():
                k = ",".join(sorted(s["offsets"]))
                ks[k] = ks.get(k, 0) + 1
                for a in s["offsets"].values():
                    if a is None:
                        ks["has_null"] = ks.get("has_null", 0) + 1
    R["inputs"]["jar_offset_key_sets"] = ks

    # ---- loop maps: every jar entry (for the manuscript replication) + rBMRB entries
    want = sorted(set(e for e, v in jar.items() if v) | set(L.entry_id.astype(str)))
    log(f"loop scan for {len(want):,} entries (two snapshots) ...")
    LM = build_loop_map(want, refresh)

    # ======================================================================
    # (i) rBMRB makeshift-PANAV vs jar, per rBMRB panav_v1 list
    # ======================================================================
    P = L[L.in_panav_v1].copy()
    P["entry_id"] = P.entry_id.astype(str)
    P["st_id"] = P.st_id.astype("string")
    rows = []
    for r in P.itertuples(index=False):
        e, st = r.entry_id, r.st_id
        lm = LM.get(e, {})
        old, new = lm.get("old"), lm.get("new")
        row = {"key": r.key, "jar_status": None, "jar_loop": None}
        row["file_identical"] = lm.get("sha_old") is not None and lm.get(
            "sha_old"
        ) == lm.get("sha_new")
        v = jar.get(e)
        if pd.isna(st):
            row["jar_status"] = "no_st_id"
        elif old is None:
            row["jar_status"] = "entry_not_in_old_snapshot"
        else:
            idx = [i for i, s in enumerate(old) if s == st]
            if len(idx) == 0:
                row["jar_status"] = "st_id_not_in_old_snapshot"
            elif len(idx) > 1:
                row["jar_status"] = "ambiguous_st_id"
            else:
                i = idx[0]
                row["jar_loop"] = i
                row["loop_index_same_in_new"] = bool(
                    new is not None and i < len(new) and new[i] == st
                )
                if not v:
                    row["jar_status"] = "jar_entry_no_result"
                elif str(i) not in v["shift_lists"]:
                    row["jar_status"] = "jar_list_no_result"
                else:
                    row["jar_status"] = "jar_matched"
                    sl = v["shift_lists"][str(i)]
                    for a in ATOMS:
                        p = sl["offsets"].get(JAR_KEY[a])
                        row[f"jar_add_{a}"] = np.nan if p is None else float(p)
                    row["jar_n_deviants"] = sl["n_deviants"]
                    row["jar_n_suspicious"] = sl["n_suspicious"]
        rows.append(row)
    J = pd.DataFrame(rows)
    P = P.merge(J, on="key", how="left")
    st_counts = P.jar_status.value_counts().to_dict()
    R["i_jar_vs_makeshift"] = {
        "rbmrb_panav_v1_lists": int(len(P)),
        "jar_status": {k: int(v) for k, v in st_counts.items()},
        "file_identical_old_vs_new_snapshot": {
            str(k): int(v) for k, v in P.file_identical.value_counts().to_dict().items()
        },
        "jar_matched_file_identical": int(
            (P.jar_status.eq("jar_matched") & P.file_identical).sum()
        ),
        "loop_index_same_in_new_snapshot": {
            str(k): int(v)
            for k, v in P.loop_index_same_in_new.value_counts(dropna=False)
            .to_dict()
            .items()
        },
    }
    # rBMRB noref lists that makeshift PANAV dropped ("no N/CA/CB/C offset fitted" or
    # the 9 hand-removed): did the jar fit them?
    NP = L[L.in_noref_v1 & ~L.in_panav_v1].copy()
    nst = []
    for r in NP.itertuples(index=False):
        e, st = str(r.entry_id), r.st_id
        old = LM.get(e, {}).get("old")
        v = jar.get(e)
        if old is None or pd.isna(st) or old.count(st) != 1:
            nst.append("unmapped")
            continue
        i = old.index(st)
        nst.append(
            "jar_fitted" if v and str(i) in v["shift_lists"] else "jar_no_result"
        )
    R["i_jar_vs_makeshift"]["noref_lists_not_in_panav_v1"] = int(len(NP))
    R["i_jar_vs_makeshift"]["noref_not_panav_jar_status"] = (
        pd.Series(nst).value_counts().to_dict()
    )

    M = P[P.jar_status.eq("jar_matched")]
    per = {}
    fitted = {}
    for a in ATOMS:
        x = M[f"jar_add_{a}"].to_numpy(float)
        y = M[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float)
        per[a] = {
            "all_matched": agreement_metrics(x, y, LIMS[a]),
            "file_identical_only": agreement_metrics(
                x[M.file_identical.to_numpy()], y[M.file_identical.to_numpy()], LIMS[a]
            ),
            "v2_only": agreement_metrics(
                x[M.in_panav_v2.to_numpy()], y[M.in_panav_v2.to_numpy()], LIMS[a]
            ),
        }
        fitted[a] = {
            "jar_fit_makeshift_fit": int((np.isfinite(x) & np.isfinite(y)).sum()),
            "jar_fit_makeshift_none": int((np.isfinite(x) & ~np.isfinite(y)).sum()),
            "jar_none_makeshift_fit": int((~np.isfinite(x) & np.isfinite(y)).sum()),
            "jar_none_makeshift_none": int((~np.isfinite(x) & ~np.isfinite(y)).sum()),
            "jar_exact_zero": int((x == 0).sum()),
            "makeshift_exact_zero": int((y == 0).sum()),
            "jar_abs_gt_20": int((np.abs(x) > 20).sum()),
            "makeshift_abs_gt_20": int((np.abs(y) > 20).sum()),
            "jar_max_abs": float(np.nanmax(np.abs(x))),
            "makeshift_max_abs": float(np.nanmax(np.abs(y))),
        }
    R["i_jar_vs_makeshift"]["per_atom"] = per
    R["i_jar_vs_makeshift"]["fitted_status"] = fitted
    # The jar reports a default when a list has no shifts of an atom: 0.0 for CA, C, N
    # and 0.80 for CB. rBMRB "no data" = no raw, kept or flagged value of the atom.
    nod = {}
    for a in ATOMS:
        nodata = (
            M[f"n_rb_noref_{a}"].fillna(0)
            + M[f"n_rb_panav_{a}"].fillna(0)
            + M[f"n_rb_panav_flag_{a}"].fillna(0)
        ).to_numpy() == 0
        x = M[f"jar_add_{a}"].to_numpy(float)
        y = M[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float)
        vals, cnt = np.unique(np.round(x[nodata], 2), return_counts=True)
        nod[a] = {
            "lists_no_data_in_rbmrb": int(nodata.sum()),
            "jar_values_on_no_data_lists": {
                f"{v:g}": int(c) for v, c in zip(vals, cnt)
            },
            "makeshift_fitted_on_no_data_lists": int(np.isfinite(y[nodata]).sum()),
            "makeshift_none_with_data": int((~np.isfinite(y) & ~nodata).sum()),
            "makeshift_none_with_data_jar_values_abs_gt_4": int(
                (~np.isfinite(y) & ~nodata & (np.abs(x) > 4)).sum()
            ),
            "makeshift_none_with_data_jar_eq_0": int(
                (~np.isfinite(y) & ~nodata & (x == 0)).sum()
            ),
        }
    R["i_jar_vs_makeshift"]["jar_default_when_no_data"] = nod
    cb_all = [
        round(s["offsets"]["CB"], 2)
        for v in jar.values()
        if v
        for s in v["shift_lists"].values()
    ]
    cb_all = np.array(cb_all)
    R["i_jar_vs_makeshift"]["jar_CB_value_frequency_all_jar_lists"] = {
        f"{t:.2f}": int((cb_all == t).sum())
        for t in (0.0, 0.77, 0.78, 0.79, 0.80, 0.81, 0.82, 0.83)
    }
    # flag-count agreement per list (jar: n deviants + n suspicious over all atoms it
    # tests; makeshift: number of flagged (residue, atom) cells over H,N,CA,CB,C,HA)
    fl_cols = [c for c in M.columns if c.startswith("n_rb_panav_flag_")]
    nflag = M[fl_cols].sum(axis=1).to_numpy(float)
    njar = (M.jar_n_deviants + M.jar_n_suspicious).to_numpy(float)
    R["i_jar_vs_makeshift"]["flag_counts_per_list"] = {
        "n_lists": int(len(M)),
        "makeshift_flag_cols": fl_cols,
        "makeshift_total_flags": int(nflag.sum()),
        "jar_total_deviant_plus_suspicious": int(njar.sum()),
        "jar_total_deviants": int(M.jar_n_deviants.sum()),
        "jar_total_suspicious": int(M.jar_n_suspicious.sum()),
        "pearson": pear(njar, nflag),
        "spearman": spear(njar, nflag),
        "frac_lists_equal_count": float(np.mean(njar == nflag)),
        "frac_lists_both_zero": float(np.mean((njar == 0) & (nflag == 0))),
        "median_makeshift_per_list": float(np.median(nflag)),
        "median_jar_per_list": float(np.median(njar)),
    }

    # sign checks: same sign expected for makeshift add vs jar p; opposite vs TriZOD
    sc = {}
    for a in ATOMS:
        sc[a] = {
            "pearson_makeshift_add_vs_jar_p": pear(
                M[f"jar_add_{a}"].to_numpy(float),
                M[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float),
            ),
            "pearson_makeshift_add_vs_trizod_total": pear(
                M[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float),
                M[f"tz_total_off_{a}_ppm"].to_numpy(float),
            ),
            "pearson_jar_p_vs_trizod_total": pear(
                M[f"jar_add_{a}"].to_numpy(float),
                M[f"tz_total_off_{a}_ppm"].to_numpy(float),
            ),
        }
        if a in ("CA", "CB", "C", "N"):
            sc[a]["pearson_makeshift_add_vs_rbmrb_lacs_add"] = pear(
                P[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float),
                P[f"rbmrb_lacs_add_{a}_ppm"].to_numpy(float),
            )
    # sub == -add exactly?
    sc["sub_eq_neg_add_maxabs"] = float(
        np.nanmax(
            [
                np.nanmax(
                    np.abs(
                        L[f"rbmrb_panav_sub_{a}_ppm"] + L[f"rbmrb_panav_add_{a}_ppm"]
                    )
                )
                for a in ATOMS
            ]
        )
    )
    R["sign_checks"] = sc

    # residue-level sign check (rBMRB): panav - noref == add where both present and
    # the cell is not flagged
    res = pd.read_parquet(
        MATCH / "residues.parquet",
        columns=[
            "key",
            "atom",
            "rb_noref",
            "rb_panav",
            "rb_panav_flag",
            "tz_val_ppm",
            "tz_val_corrected_ppm",
            "tz_mad_z",
            "tz_far_outlier_any",
            "tz_amb_max",
            "tz_val_err_ppm",
            "tz_scored",
            "tz_gscore",
            "trizod_id",
        ],
    )
    addmap = P.set_index("key")[[f"rbmrb_panav_add_{a}_ppm" for a in ATOMS]]
    rr = res[res.key.isin(P.key) & res.atom.isin(ATOMS)].copy()
    rr["add"] = np.nan
    for a in ATOMS:
        m = rr.atom.eq(a)
        rr.loc[m, "add"] = (
            rr.loc[m, "key"].map(addmap[f"rbmrb_panav_add_{a}_ppm"]).to_numpy()
        )
    both = rr.rb_noref.notna() & rr.rb_panav.notna() & rr["add"].notna()
    R["sign_checks"]["residue_panav_minus_noref_minus_add_maxabs"] = float(
        np.abs(rr.rb_panav[both] - rr.rb_noref[both] - rr["add"][both]).max()
    )
    R["sign_checks"]["residue_pairs_checked"] = int(both.sum())

    # ======================================================================
    # (ii) offsets vs TriZOD, side by side with TriZOD vs jar
    # ======================================================================
    T = P[P.match_status.eq("matched")].copy()
    ii = {
        "n_lists_matched_panav_v1": int(len(T)),
        "n_lists_matched_panav_v2": int(T.in_panav_v2.sum()),
    }
    blocks = {}
    for a in ATOMS:
        x = T[f"rbmrb_panav_sub_{a}_ppm"].to_numpy(float)
        yt = T[f"tz_total_off_{a}_ppm"].to_numpy(float)
        yl = T[f"tz_lacs_off_{a}_ppm"].to_numpy(float)
        v2 = T.in_panav_v2.to_numpy()
        xj = -T[f"jar_add_{a}"].to_numpy(float)
        xl = T[f"rbmrb_lacs_sub_{a}_ppm"].to_numpy(float)
        common = np.isfinite(x) & np.isfinite(xj) & np.isfinite(yt)
        blocks[a] = {
            "makeshift_vs_trizod_total": manuscript_metrics(x, yt, LIMS[a]),
            "makeshift_vs_trizod_lacs": manuscript_metrics(x, yl, LIMS[a]),
            "makeshift_vs_trizod_total_v2": manuscript_metrics(x[v2], yt[v2], LIMS[a]),
            "jar_vs_trizod_total_on_rbmrb_lists": manuscript_metrics(xj, yt, LIMS[a]),
            "common_lists": {
                "n": int(common.sum()),
                "makeshift_vs_trizod_total": manuscript_metrics(
                    x[common], yt[common], LIMS[a]
                ),
                "jar_vs_trizod_total": manuscript_metrics(
                    xj[common], yt[common], LIMS[a]
                ),
                "makeshift_vs_jar": manuscript_metrics(xj[common], x[common], LIMS[a]),
            },
            "rbmrb_panav_vs_rbmrb_lacs": manuscript_metrics(x, xl, LIMS[a]),
            "rbmrb_lacs_vs_trizod_lacs": manuscript_metrics(xl, yl, LIMS[a]),
        }
    ii["per_atom"] = blocks
    # is the jar-covered subset representative? makeshift vs TriZOD on both halves
    jm = T.jar_status.eq("jar_matched").to_numpy()
    ii["makeshift_vs_trizod_total_by_jar_coverage"] = {
        a: {
            "jar_matched": manuscript_metrics(
                T[f"rbmrb_panav_sub_{a}_ppm"].to_numpy(float)[jm],
                T[f"tz_total_off_{a}_ppm"].to_numpy(float)[jm],
                LIMS[a],
            ),
            "jar_missing": manuscript_metrics(
                T[f"rbmrb_panav_sub_{a}_ppm"].to_numpy(float)[~jm],
                T[f"tz_total_off_{a}_ppm"].to_numpy(float)[~jm],
                LIMS[a],
            ),
        }
        for a in ATOMS
    }

    # per-chain shift counts of the four atoms (to drop jar "no data" defaults)
    sh = pq.read_table(
        MAIN.parent / "trizod_shifts.parquet",
        columns=["id", "atom_id"],
        filters=[("atom_id", "in", ATOMS)],
    ).to_pandas()
    cnt = sh.groupby(["id", "atom_id"]).size().unstack(fill_value=0)
    del sh

    # Replicate the manuscript's TriZOD-vs-jar numbers on v0.4.1 (fig2b match_st logic)
    D = pq.read_table(
        MAIN,
        columns=["id", "entry_id", "st_id", "total_bbshifts"]
        + [total_off_ppm_col(a) for a in ATOMS]
        + [lacs_off_ppm_col(a) for a in ATOMS],
    ).to_pandas()
    D["entry_id"] = D.entry_id.astype(str)
    D["st_id"] = D.st_id.astype(str)
    by = {k: g for k, g in D.groupby(["entry_id", "st_id"])}  # noqa: C416
    rep = {}
    for snapname in ("old", "new"):
        rows, stt = (
            [],
            {"lists": 0, "unmapped": 0, "mismatch": 0, "unscored": 0, "multi": 0},
        )
        for e, v in jar.items():
            if not v:
                continue
            loops = LM.get(e, {}).get(snapname)
            for idx, sl in v["shift_lists"].items():
                stt["lists"] += 1
                i = int(idx)
                if loops is None or i >= len(loops) or loops[i] is None:
                    stt["unmapped"] += 1
                    continue
                st = loops[i]
                if st.startswith("MISMATCH"):
                    stt["mismatch"] += 1
                    continue
                g = by.get((e, st))
                if g is None:
                    stt["unscored"] += 1
                    continue
                if len(g) > 1:
                    stt["multi"] += 1
                    g = g.sort_values(["total_bbshifts", "id"], ascending=[False, True])
                rw = g.iloc[0]
                row = {"entry_id": e, "st_id": st, "chain": rw.id}
                for a in ATOMS:
                    p = sl["offsets"].get(JAR_KEY[a])
                    row[f"neg_jar_{a}"] = np.nan if p is None else -float(p)
                    row[f"tz_total_{a}"] = rw[total_off_ppm_col(a)]
                    row[f"tz_lacs_{a}"] = rw[lacs_off_ppm_col(a)]
                    row[f"n_{a}"] = int(cnt.at[rw.id, a]) if rw.id in cnt.index else 0
                rows.append(row)
        MM = pd.DataFrame(rows)
        pa = {}
        for a in ATOMS:
            x = MM[f"neg_jar_{a}"].to_numpy(float)
            y = MM[f"tz_total_{a}"].to_numpy(float)
            has = MM[f"n_{a}"].to_numpy() > 0
            pa[a] = {
                "total": manuscript_metrics(x, y, LIMS[a]),
                "lacs_only": manuscript_metrics(
                    x, MM[f"tz_lacs_{a}"].to_numpy(float), LIMS[a]
                ),
                # sensitivity: drop lists whose chain has no shift of the atom (jar
                # then reports its default, 0.0 or CB 0.80; TriZOD reports 0.0)
                "total_chain_has_atom": manuscript_metrics(x[has], y[has], LIMS[a]),
                "n_chain_without_atom": int((~has).sum()),
                "jar_values_chain_without_atom": {
                    f"{v:g}": int(c)
                    for v, c in zip(
                        *np.unique(
                            np.round(-x[~has & np.isfinite(x)], 2), return_counts=True
                        )
                    )
                    if c >= 5
                },
            }
        rep[snapname] = {"match_stats": stt, "n_matched": int(len(MM)), "per_atom": pa}
        if snapname == "old":
            MM.to_parquet(OUT / "trizod_vs_jar_all_lists.parquet", index=False)
    ii["trizod_vs_jar_all_jar_lists_v041"] = rep
    ii["manuscript_quoted_trizod_vs_jar"] = MANUSCRIPT
    R["ii_vs_trizod"] = ii

    # ======================================================================
    # (iii) flags vs TriZOD far-outlier flag and masking
    # ======================================================================
    iii = {}
    rm = res[res.key.isin(T.key)].copy()  # matched panav_v1 lists, all 6 atoms
    flag = rm.rb_panav_flag.fillna(False).astype(bool)
    iii["n_cells_matched_panav_lists"] = int(len(rm))
    iii["n_flagged_cells"] = int(flag.sum())
    iii["flagged_by_atom"] = rm[flag].atom.value_counts().to_dict()
    iii["flagged_have_rb_panav_null"] = int((flag & rm.rb_panav.isna()).sum())
    iii["flagged_have_rb_noref"] = int((flag & rm.rb_noref.notna()).sum())
    iii["flagged_have_tz_value"] = int((flag & rm.tz_val_ppm.notna()).sum())
    elig = (rm.tz_amb_max.isna() | rm.tz_amb_max.isin([1, 2])) & (
        rm.tz_val_err_ppm.isna() | (rm.tz_val_err_ppm <= 1.3)
    )
    per = {}
    for a in ["N", "CA", "CB", "C", "H", "HA"]:
        s = rm[rm.atom.eq(a)]
        f = s.rb_panav_flag.fillna(False).astype(bool).to_numpy()
        has_tz = s.tz_val_ppm.notna().to_numpy()
        # PANAV runs on the UNmasked stage-2 shifts (Screening_3 applies no 5-SD
        # mask; only LACS and NOREF do), so "PANAV judged this shift" = it kept it
        # (rb_panav value) or flagged it. rb_noref is the 5-SD-masked raw value.
        has_rb = (s.rb_panav.notna().to_numpy()) | f
        has_noref = s.rb_noref.notna().to_numpy()
        base = has_tz & has_rb  # both sides carry the shift
        d = {
            "n_cells_both_sides": int(base.sum()),
            "n_flagged": int(f.sum()),
            "n_flagged_both_sides": int((f & base).sum()),
            "flag_rate": float(f[base].mean()) if base.any() else float("nan"),
        }
        e = elig[rm.atom.eq(a)].to_numpy()
        sc_ = s.tz_scored.fillna(False).astype(bool).to_numpy()
        d["flagged_residue_scored_by_trizod"] = (
            float(sc_[f & base].mean()) if (f & base).any() else float("nan")
        )
        d["unflagged_residue_scored_by_trizod"] = float(sc_[~f & base].mean())
        d["flagged_shift_eligible_and_scored"] = (
            float((sc_ & e)[f & base].mean()) if (f & base).any() else float("nan")
        )
        g = s.tz_gscore.to_numpy(float)
        gf, gu = g[f & base & np.isfinite(g)], g[~f & base & np.isfinite(g)]
        d["mean_g_flagged"] = float(gf.mean()) if len(gf) else float("nan")
        d["mean_g_unflagged"] = float(gu.mean()) if len(gu) else float("nan")
        gb = base & np.isfinite(g)
        d["flag_rate_disordered_G_ge_0.35"] = (
            float(f[gb & (g >= 0.35)].mean())
            if (gb & (g >= 0.35)).any()
            else float("nan")
        )
        d["flag_rate_ordered_G_lt_0.15"] = (
            float(f[gb & (g < 0.15)].mean())
            if (gb & (g < 0.15)).any()
            else float("nan")
        )
        if a in ATOMS:
            fo = s.tz_far_outlier_any.to_numpy(float)
            fb = base & np.isfinite(fo)
            d["far_outlier_vs_flag"] = contingency(f[fb], fo[fb] > 0.5)
            mz = np.abs(s.tz_mad_z.to_numpy(float))
            mb = base & np.isfinite(mz)
            d["median_abs_mad_z_flagged"] = (
                float(np.median(mz[mb & f])) if (mb & f).any() else float("nan")
            )
            d["median_abs_mad_z_unflagged"] = float(np.median(mz[mb & ~f]))
            for t in (3, 4, 6, 8):
                d[f"frac_flagged_abs_mad_z_gt_{t}"] = (
                    float(np.mean(mz[mb & f] > t)) if (mb & f).any() else float("nan")
                )
                d[f"frac_unflagged_abs_mad_z_gt_{t}"] = float(np.mean(mz[mb & ~f] > t))
            # AUC of |mad_z| for separating flagged vs unflagged
            if (mb & f).any():
                u = stats.mannwhitneyu(mz[mb & f], mz[mb & ~f], alternative="two-sided")
                d["auc_abs_mad_z_flag"] = float(
                    u.statistic / ((mb & f).sum() * (mb & ~f).sum())
                )
            # where do TriZOD far outliers go on the rBMRB side?
            far = has_tz & (np.nan_to_num(fo) > 0.5)
            d["trizod_far_outliers"] = {
                "n": int(far.sum()),
                "panav_flagged": int((far & f).sum()),
                "panav_kept_value": int(
                    (far & ~f & s.rb_panav.notna().to_numpy()).sum()
                ),
                "panav_null_not_flagged(atom_not_fitted_or_absent)": int(
                    (far & ~has_rb).sum()
                ),
                "noref_5sd_masked(rb_noref_null)": int((far & ~has_noref).sum()),
                "noref_5sd_masked_and_panav_flagged": int((far & ~has_noref & f).sum()),
                "noref_5sd_masked_and_panav_kept": int(
                    (far & ~has_noref & ~f & s.rb_panav.notna().to_numpy()).sum()
                ),
            }
        # rBMRB noref 5-SD mask vs PANAV flag (both rBMRB-internal), on cells PANAV
        # judged (noref carries no HA, so not for HA)
        if a != "HA":
            nm = base & ~has_noref
            d["noref_5sd_masked_cells"] = int(nm.sum())
            d["noref_5sd_masked_cells_panav_flagged"] = int((nm & f).sum())
        per[a] = d
    iii["per_atom"] = per
    # list level: does PANAV flag count track TriZOD far-outlier count?
    g = rm.groupby("key")
    lv = pd.DataFrame(
        {
            "n_flag": g.rb_panav_flag.sum(),
            "n_far": g.tz_far_outlier_any.apply(lambda s: float((s > 0.5).sum())),
        }
    )
    iii["list_level"] = {
        "n_lists": int(len(lv)),
        "spearman_nflag_vs_nfar": spear(
            lv.n_flag.to_numpy(float), lv.n_far.to_numpy(float)
        ),
        "lists_with_any_far": int((lv.n_far > 0).sum()),
        "lists_with_any_flag": int((lv.n_flag > 0).sum()),
        "lists_with_both": int(((lv.n_far > 0) & (lv.n_flag > 0)).sum()),
    }
    R["iii_flags"] = iii

    # ---- write
    keep = (
        [
            "key",
            "entry_id",
            "k",
            "st_id",
            "match_status",
            "trizod_id",
            "in_panav_v2",
            "jar_status",
            "jar_loop",
            "file_identical",
        ]
        + [f"rbmrb_panav_add_{a}_ppm" for a in ATOMS]
        + [f"jar_add_{a}" for a in ATOMS]
        + [f"tz_total_off_{a}_ppm" for a in ATOMS]
        + [f"tz_lacs_off_{a}_ppm" for a in ATOMS]
        + [f"rbmrb_lacs_add_{a}_ppm" for a in ATOMS]
        + [
            "jar_n_deviants",
            "jar_n_suspicious",
        ]
    )
    P[keep].to_parquet(OUT / "lists_panav.parquet", index=False)
    (OUT / "results.json").write_text(
        json.dumps(R, indent=1, default=float, sort_keys=False)
    )
    plots(P, T)
    write_md()
    log(json.dumps(R, indent=1, default=float)[:20000])
    return 0


def plots(P, T) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = P[P.jar_status.eq("jar_matched")]
    fig, axs = plt.subplots(2, 4, figsize=(14, 7))
    for j, a in enumerate(ATOMS):
        Lm = LIMS[a]
        for row, (x, y, xl, yl) in enumerate(
            [
                (
                    M[f"jar_add_{a}"],
                    M[f"rbmrb_panav_add_{a}_ppm"],
                    "jar PANAV p (ppm)",
                    "makeshift PANAV add (ppm)",
                ),
                (
                    T[f"rbmrb_panav_sub_{a}_ppm"],
                    T[f"tz_total_off_{a}_ppm"],
                    "-makeshift PANAV add (ppm)",
                    "TriZOD total offset (ppm)",
                ),
            ]
        ):
            ax = axs[row, j]
            x, y = x.to_numpy(float), y.to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            ax.scatter(
                np.clip(x[m], -Lm, Lm),
                np.clip(y[m], -Lm, Lm),
                s=2,
                alpha=0.3,
                lw=0,
                color="k",
            )
            ax.plot([-Lm, Lm], [-Lm, Lm], color="r", lw=0.6, ls="--")
            ax.set_xlim(-Lm * 1.05, Lm * 1.05)
            ax.set_ylim(-Lm * 1.05, Lm * 1.05)
            ax.set_aspect("equal")
            ax.set_title(
                f"{a}: r={pear(x, y):.2f} rho={spear(x, y):.2f} n={m.sum()}", fontsize=9
            )
            ax.set_xlabel(xl, fontsize=8)
            ax.set_ylabel(yl, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "scatter_offsets.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    for j, a in enumerate(ATOMS):
        d = (M[f"rbmrb_panav_add_{a}_ppm"] - M[f"jar_add_{a}"]).dropna().to_numpy()
        axs[j].hist(np.clip(d, -2, 2), bins=161, color="k")
        axs[j].set_yscale("log")
        axs[j].set_title(f"{a}: makeshift - jar (ppm), clipped +/-2", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "hist_makeshift_minus_jar.png", dpi=130)
    plt.close(fig)


def f2(v):
    return (
        "nan"
        if v is None or (isinstance(v, float) and not np.isfinite(v))
        else f"{v:.3f}"
    )


def write_md() -> None:
    i = R["i_jar_vs_makeshift"]
    ii = R["ii_vs_trizod"]
    iii = R["iii_flags"]
    L = [
        "# rBMRB PANAV vs BMRB panav.jar vs TriZOD (v0.4.1)",
        "",
        "Script: `scripts/rbmrb/analyse_panav.py`; every number is in `results.json`.",
        "Conventions: rBMRB and jar corrected = raw + offset; TriZOD corrected = raw - offset.",
        "",
        "## (i) makeshift-PANAV (rBMRB) vs panav.jar, same shift list",
        "",
        f"rBMRB panav_v1 lists: {i['rbmrb_panav_v1_lists']}; jar status: {i['jar_status']}.",
        "",
        "| atom | n | Pearson | Spearman | r window | median abs diff | frac abs diff <= 0.05 | <= 0.25 | Theil-Sen slope (window) | mean (ms - jar) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in ATOMS:
        m = i["per_atom"][a]["all_matched"]
        L.append(
            f"| {a} | {m['n']} | {f2(m['pearson_all'])} | {f2(m['spearman_all'])} | {f2(m['pearson_window'])} | "
            f"{f2(m['median_abs_diff'])} | {f2(m['frac_absdiff_le_0.05'])} | {f2(m['frac_absdiff_le_0.25'])} | "
            f"{f2(m['theilsen_slope_window'])} | {f2(m['mean_y_minus_x'])} |"
        )
    fc = i["flag_counts_per_list"]
    L += [
        "",
        f"Flag counts per list: makeshift total {fc['makeshift_total_flags']}, jar deviant+suspicious "
        f"{fc['jar_total_deviant_plus_suspicious']}; Spearman {f2(fc['spearman'])}.",
        "",
        "Jar default when a list has no shift of the atom (rBMRB side): "
        + "; ".join(
            f"{a}: {d['lists_no_data_in_rbmrb']} lists, jar values {d['jar_values_on_no_data_lists']}"
            for a, d in i["jar_default_when_no_data"].items()
        ),
        f"Jar CB value frequency over all jar lists: {i['jar_CB_value_frequency_all_jar_lists']}.",
        "",
        "## (ii) offsets vs TriZOD (manuscript metric set)",
        "",
        "| atom | comparison | n | r all | r window | Spearman |",
        "|---|---|---|---|---|---|",
    ]
    for a in ATOMS:
        b = ii["per_atom"][a]
        for name, m in [
            ("makeshift vs TriZOD total", b["makeshift_vs_trizod_total"]),
            ("makeshift vs TriZOD LACS", b["makeshift_vs_trizod_lacs"]),
            (
                "jar vs TriZOD total (rBMRB lists)",
                b["jar_vs_trizod_total_on_rbmrb_lists"],
            ),
            (
                "common: makeshift vs TriZOD total",
                b["common_lists"]["makeshift_vs_trizod_total"],
            ),
            ("common: jar vs TriZOD total", b["common_lists"]["jar_vs_trizod_total"]),
            (
                "jar vs TriZOD total (all jar lists, v0.4.1, old-snapshot loop map)",
                ii["trizod_vs_jar_all_jar_lists_v041"]["old"]["per_atom"][a]["total"],
            ),
            (
                "jar vs TriZOD total (all jar lists, chain has the atom)",
                ii["trizod_vs_jar_all_jar_lists_v041"]["old"]["per_atom"][a][
                    "total_chain_has_atom"
                ],
            ),
            (
                "makeshift vs TriZOD total, jar-covered lists",
                ii["makeshift_vs_trizod_total_by_jar_coverage"][a]["jar_matched"],
            ),
            (
                "makeshift vs TriZOD total, jar-missing lists",
                ii["makeshift_vs_trizod_total_by_jar_coverage"][a]["jar_missing"],
            ),
            ("rBMRB PANAV vs rBMRB LACS", b["rbmrb_panav_vs_rbmrb_lacs"]),
            ("rBMRB LACS vs TriZOD LACS", b["rbmrb_lacs_vs_trizod_lacs"]),
        ]:
            L.append(
                f"| {a} | {name} | {m['n']} | {f2(m['pearson_all'])} | {f2(m['pearson_window'])} | {f2(m['spearman_all'])} |"
            )
    L += [
        "",
        f"Manuscript (TriZOD vs jar): all {MANUSCRIPT['all']}; window {MANUSCRIPT['window']}.",
        "",
        "## (iii) PANAV flags vs TriZOD far-outlier flag",
        "",
        "| atom | flagged | TriZOD far outliers | both | P(far given flag) | P(flag given far) | odds ratio | flagged residue scored by TriZOD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in ATOMS:
        c = iii["per_atom"][a]["far_outlier_vs_flag"]
        L.append(
            f"| {a} | {c['n_a']} | {c['n_b']} | {c['n_both']} | {f2(c['p_b_given_a'])} | {f2(c['p_a_given_b'])} | "
            f"{f2(c['odds_ratio'])} | {f2(iii['per_atom'][a]['flagged_residue_scored_by_trizod'])} |"
        )
    L += ["", "TriZOD far outliers on the rBMRB side:"]
    for a in ATOMS:
        L.append(f"- {a}: {iii['per_atom'][a]['trizod_far_outliers']}")
    (OUT / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

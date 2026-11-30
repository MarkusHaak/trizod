"""Adversarial verification (#1) of scripts/rbmrb/analyse_lacs.py (rBMRB LACS vs TriZOD LACS).

Independent recomputation from the RAW inputs only:
  * rBMRB Zenodo JSONs (noref_v1, lacs_v1, lacs_v2, panav_v1) -- JSON only, never the pickle
  * TriZOD v0.4.1 trizod_dataset.parquet / trizod_shifts.parquet
  * BMRB NMR-STAR snapshot 2026-11-11 (plain-text line scan, not the analysis' mapping)
  * data/external/panav_offsets.json (panav.jar), mapped to lists by an own loop scan
  * makeshift @1bee3eb reref/lacs.py + data CSVs, fetched from GitHub into the scratchpad
    and READ (CSV values loaded; the .py is not imported/executed). A clean-room
    re-implementation of reref_lacs is written below from that source.

Nothing from analyse_lacs.py / build_match.py / match/*.parquet is imported or used,
except in the final `compare_with_analysis` block, which only reads the analysis'
results.json / lists.parquet to report agreement.

Run (from the worktree):
  uv run --with pyarrow --with scipy --with scikit-learn python scripts/rbmrb/verify_lacs_1.py
Outputs: data/interim/rbmrb-compare-2026-11-27/verify_lacs_1/{results.json,lists.parquet,reruns.parquet}
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from trizod.offsets import lacs_off_ppm_col, total_off_ppm_col

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
PANAV_JAR = ROOT / "data/external/panav_offsets.json"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_lacs_1"
MS = ROOT / "data/interim/rbmrb-compare-2026-11-27/makeshift_src/verify1"
ANALYSIS = ROOT / "data/interim/rbmrb-compare-2026-11-27"
LIMIT = int(os.environ.get("VLIMIT", "0"))  # debug: limit #lists in reruns

ATOMS = ["CA", "CB", "C", "N", "H"]
WIN = {"CA": 4.0, "CB": 4.0, "C": 4.0, "N": 6.0, "H": 1.0}
THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU",
    "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE",
    "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}  # fmt: skip

OUT.mkdir(parents=True, exist_ok=True)
POSTHOC_ONLY = bool(os.environ.get("VPOSTHOC"))
R: dict = {}


def log(*a):
    print(*a, flush=True)


def fnum(x):
    return None if x is None or not np.isfinite(x) else float(x)


# ----------------------------------------------------------------------------------
# statistics helpers
# ----------------------------------------------------------------------------------
def deming(x, y):
    """Orthogonal (delta=1) Deming slope."""
    mx, my = x.mean(), y.mean()
    sxx = ((x - mx) ** 2).mean()
    syy = ((y - my) ** 2).mean()
    sxy = ((x - mx) * (y - my)).mean()
    if sxy == 0:
        return float("nan")
    return float((syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy**2)) / (2 * sxy))


def pair_stats(rb, tz):
    rb = np.asarray(rb, float)
    tz = np.asarray(tz, float)
    ok = np.isfinite(rb) & np.isfinite(tz)
    rb, tz = rb[ok], tz[ok]
    n = int(ok.sum())
    if n < 3:
        return {"n": n}
    d = rb - tz
    return {
        "n": n,
        "r": float(np.corrcoef(rb, tz)[0, 1])
        if rb.std() > 0 and tz.std() > 0
        else None,
        "median_d": float(np.median(d)),
        "mad_d": float(np.median(np.abs(d - np.median(d)))),
        "bias": float(d.mean()),
        "loa": [
            float(d.mean() - 1.96 * d.std(ddof=1)),
            float(d.mean() + 1.96 * d.std(ddof=1)),
        ],
        "frac_le_0.1": float((np.abs(d) <= 0.1 + 1e-9).mean()),
        "frac_le_0.25": float((np.abs(d) <= 0.25 + 1e-9).mean()),
        "frac_le_0.5": float((np.abs(d) <= 0.5 + 1e-9).mean()),
        "deming_slope_tz_to_rb": deming(tz, rb),
    }


# ----------------------------------------------------------------------------------
# 1. rBMRB JSONs
# ----------------------------------------------------------------------------------
def load_rb(name, cols):
    t0 = time.time()
    d = json.load(open(RB / f"bmrb_cs_data_withoffset_{name}.json"))
    out = {}
    for row, key in d["entry_ID"].items():
        out[key] = {c: d[c][row] for c in cols if c in d}
    log(f"loaded {name}: {len(out)} rows in {time.time() - t0:.1f}s")
    return out


# ----------------------------------------------------------------------------------
# 15. post-hoc checks (run with VPOSTHOC=1 after a full run; reads only this script's
#     own outputs + the TriZOD shifts parquet, and the analysis outputs for comparison)
# ----------------------------------------------------------------------------------
def posthoc():
    R2 = json.load(open(OUT / "results.json"))
    Lp = pd.read_parquet(OUT / "lists.parquet")
    M2p = Lp[(Lp.status == "matched") & Lp.in_lacs_v2]
    M1p = Lp[(Lp.status == "matched") & Lp.in_lacs_v1]
    nzp = M2p[M2p.rb_lacs2_add_N.notna() & (M2p.rb_lacs2_add_N != 0)]
    upp = nzp[nzp.rb_lacs2_add_N > 0]
    R2["lacs6_recipe_variants"] = {
        "nonzero_all(3086)": {
            "n": len(nzp),
            "median_add": float(nzp.rb_lacs2_add_N.median()),
            "median_tz": float(nzp.tz_lacs_N.median()),
            "jar_n": int(nzp.jar_N.notna().sum()),
            "median_jar": float(nzp.jar_N.median()),
        },
        "raised_only": {
            "n": len(upp),
            "median_add": float(upp.rb_lacs2_add_N.median()),
            "median_tz": float(upp.tz_lacs_N.median()),
            "jar_n": int(upp.jar_N.notna().sum()),
            "median_jar": float(upp.jar_N.median()),
        },
        "matched_v2_with_N_fit": int(M2p.rb_lacs2_add_N.notna().sum()),
        "all_v2_with_N_fit": R2["n_add_summary_v2_all"]["n"],
    }
    # applied-correction r restricted to lists corrected on both sides
    sh = pq.read_table(
        REL / "trizod_shifts.parquet",
        columns=["id", "atom_id", "val_ppm", "val_corrected_ppm"],
        filters=[("atom_id", "in", ATOMS), ("id", "in", list(set(M1p.chain)))],
    ).to_pandas()
    tzc = (
        (sh.val_corrected_ppm - sh.val_ppm)
        .groupby([sh.id, sh.atom_id])
        .median()
        .unstack()
    )
    app = {}
    for a in ATOMS:
        rb = M1p[f"rb_lacs_add_{a}"].to_numpy()
        t = M1p.chain.map(tzc[a]).to_numpy(float)
        ok = np.isfinite(rb) & np.isfinite(t) & (rb != 0) & (np.abs(t) > 1e-9)
        app[a] = {
            "n_both_corrected": int(ok.sum()),
            "r": float(np.corrcoef(rb[ok], t[ok])[0, 1]),
        }
    R2["applied_correction_r_both_corrected"] = app
    # comparison with the analysis' match table
    an = pd.read_parquet(ANALYSIS / "match/lists.parquet")
    R2["analysis_lists_columns"] = list(an.columns)[:40]
    am = an[an.match_status == "matched"].copy()
    am["_k"] = (
        am["key"].astype(str).map(lambda s: s if s.startswith("bmr") else f"bmr{s}")
    )
    mine = Lp[Lp.status == "matched"]
    jj = mine.merge(
        am,
        left_on="key",
        right_on="_k",
        how="outer",
        indicator=True,
        suffixes=("", "_an"),
    )
    chcol = next(
        (
            c
            for c in (
                "tz_id",
                "chain_an",
                "tz_chain",
                "trizod_id",
                "rep_id",
                "tz_rep_id",
            )
            if c in jj.columns
        ),
        None,
    )
    both = jj[jj._merge == "both"]
    R2["compare_analysis_match"] = {
        "both": len(both),
        "mine_only": int((jj._merge == "left_only").sum()),
        "analysis_only": int((jj._merge == "right_only").sum()),
        "chain_col": chcol,
        "same_chain": int((both.chain == both[chcol]).sum()) if chcol else None,
    }
    # deltas vs analysis lacs results.json headline cells
    ar = json.load(open(ANALYSIS / "lacs/results.json"))
    R2["analysis_v2_all_cells"] = {
        a: ar["comparison"]["matched_lacs_v2"][a]["rb_lacs_vs_tz_lacs"]["all"]
        for a in ATOMS
    }
    json.dump(R2, open(OUT / "results.json", "w"), indent=1, default=str)
    for k in (
        "lacs6_recipe_variants",
        "applied_correction_r_both_corrected",
        "compare_analysis_match",
    ):
        log(k, R2[k])


if POSTHOC_ONLY:
    posthoc()
    sys.exit(0)

noref = load_rb("noref_v1", ["sequence", "H", "N", "CA", "CB", "C"])
lacs1 = load_rb("lacs_v1", ["sequence", "H", "N", "CA", "CB", "C", "offset"])
lacs2 = load_rb("lacs_v2", ["offset"])
panav1 = load_rb("panav_v1", ["offset"])
R["n_keys"] = {
    "noref_v1": len(noref),
    "lacs_v1": len(lacs1),
    "lacs_v2": len(lacs2),
    "panav_v1": len(panav1),
}

# v2 offsets identical to v1?
same = sum(
    1 for k, v in lacs2.items() if k in lacs1 and lacs1[k]["offset"] == v["offset"]
)
R["lacs_v2_offsets_identical_to_v1"] = same

# --- sign check: lacs_v1 corrected = noref raw + offset -------------------------------
mx = 0.0
nres = 0
for k, v in lacs1.items():
    raw = noref[k]
    for a in ATOMS:
        off = (v["offset"] or {}).get(a)
        cor = v.get(a)
        if cor is None:
            continue
        for x, y in zip(raw[a], cor):
            if x is None or y is None:
                continue
            nres += 1
            o = 0.0 if off is None else off
            mx = max(mx, abs(y - x - o))
R["sign_check_rbmrb"] = {"residue_values": nres, "max_abs(lacs - noref - offset)": mx}
log("rBMRB sign check", R["sign_check_rbmrb"])


# ----------------------------------------------------------------------------------
# 2. own NMR-STAR scan: list of assigned_chemical_shifts saveframe IDs (file order) and
#    owner-ID of every _Atom_chem_shift loop (file order)
# ----------------------------------------------------------------------------------
TAG_CAT = re.compile(r"^\s*_Assigned_chem_shift_list\.Sf_category\s+(\S+)")
TAG_ID = re.compile(r"^\s*_Assigned_chem_shift_list\.ID\s+(\S+)")


def scan_entry(eid):
    f = SNAP / f"bmr{eid}" / f"bmr{eid}_3.str"
    if not f.exists():
        return None
    sf_ids, loop_ids = [], []
    in_sf = False
    cat = sid = None
    n_acs_loops = 0
    prev_loop = False
    for line in open(f, errors="replace"):
        s = line.strip()
        if s.startswith("save_"):
            if s == "save_":
                if in_sf and cat == "assigned_chemical_shifts":
                    sf_ids.append(sid)
                    loop_ids.extend([sid] * n_acs_loops)
                in_sf = False
            else:
                in_sf, cat, sid, n_acs_loops = True, None, None, 0
            prev_loop = False
            continue
        if not in_sf:
            continue
        m = TAG_CAT.match(line)
        if m:
            cat = m.group(1)
        m = TAG_ID.match(line)
        if m:
            sid = m.group(1)
        if prev_loop and s.startswith("_Atom_chem_shift."):
            n_acs_loops += 1
        if s == "loop_":
            prev_loop = True
        elif s:
            prev_loop = False
    return {"sf": sf_ids, "loops": loop_ids}


pan_jar = json.load(open(PANAV_JAR))
entries = sorted(
    {k.split("_")[0][3:] for k in noref} | {e for e, v in pan_jar.items() if v}
)
t0 = time.time()
scan = {e: scan_entry(e) for e in entries}
log(f"scanned {len(scan)} NMR-STAR files in {time.time() - t0:.0f}s")

# ----------------------------------------------------------------------------------
# 3. TriZOD main table, representative chain per (entry, st_id)
# ----------------------------------------------------------------------------------
cols = ["id", "entry_id", "st_id", "sequence", "gscores", "total_bbshifts"]
cols += [lacs_off_ppm_col(a) for a in ATOMS] + [total_off_ppm_col(a) for a in ATOMS]
tz = pq.read_table(REL / "trizod_dataset.parquet", columns=cols).to_pandas()
tz["mean_g"] = [
    np.nanmean(np.asarray(g, float))
    if np.isfinite(np.asarray(g, float)).any()
    else np.nan
    for g in tz.gscores
]
tz = tz.drop(columns="gscores")
grp_sizes = tz.groupby(["entry_id", "st_id"]).size()
tz_sorted = tz.assign(_tb=tz.total_bbshifts.fillna(-1)).sort_values(
    ["_tb", "id"], ascending=[False, True]
)
rep = tz_sorted.drop_duplicates(["entry_id", "st_id"]).set_index(["entry_id", "st_id"])
# do LACS offsets differ among chains of one list?
multi = tz[
    tz.set_index(["entry_id", "st_id"]).index.isin(grp_sizes[grp_sizes > 1].index)
]
ndiff = 0
for _, g in multi.groupby(["entry_id", "st_id"]):
    vals = g[[lacs_off_ppm_col(a) for a in ATOMS]].round(4).drop_duplicates()
    ndiff += len(vals) > 1
R["trizod_lists_multi_chain"] = {
    "lists_with_gt1_chain": int((grp_sizes > 1).sum()),
    "of_which_lacs_differs": int(ndiff),
}

# ----------------------------------------------------------------------------------
# 4. match rBMRB keys -> (entry, st_id) -> TriZOD chain
# ----------------------------------------------------------------------------------
rows = []
tz_entries = set(tz.entry_id)
for key in noref:
    eid, k = key[3:].split("_")
    k = int(k)
    sc = scan.get(eid)
    st = None
    status = "matched"
    if sc is None:
        status = "entry_not_in_snapshot"
    elif k > len(sc["sf"]):
        status = "k_out_of_range"
    else:
        st = sc["sf"][k - 1]
        if (eid, st) not in rep.index:
            status = (
                "entry_not_in_trizod" if eid not in tz_entries else "list_not_in_trizod"
            )
    row = {
        "key": key,
        "entry_id": eid,
        "k": k,
        "st_id": st,
        "status": status,
        "in_lacs_v1": key in lacs1,
        "in_lacs_v2": key in lacs2,
        "in_panav_v1": key in panav1,
    }
    if status == "matched":
        r = rep.loc[(eid, st)]
        row["chain"] = r.id
        row["seq_equal"] = r.sequence == noref[key]["sequence"]
        row["tz_mean_g"] = r.mean_g
        for a in ATOMS:
            row[f"tz_lacs_{a}"] = r[lacs_off_ppm_col(a)]
            row[f"tz_total_{a}"] = r[total_off_ppm_col(a)]
    for a in ATOMS:
        o1 = (lacs1.get(key, {}).get("offset") or {}).get(a)
        o2 = (lacs2.get(key, {}).get("offset") or {}).get(a)
        op = (panav1.get(key, {}).get("offset") or {}).get(a)
        row[f"rb_lacs_add_{a}"] = np.nan if o1 is None else o1
        row[f"rb_lacs2_add_{a}"] = np.nan if o2 is None else o2
        row[f"rb_panav_add_{a}"] = np.nan if op is None else op
    rows.append(row)
L = pd.DataFrame(rows)
R["match_status"] = L.status.value_counts().to_dict()
R["matched_by_variant"] = {
    v: int((L[f"in_{v}"] & (L.status == "matched")).sum())
    for v in ["lacs_v1", "lacs_v2", "panav_v1"]
}
R["matched_seq_equal_frac"] = float(L.loc[L.status == "matched", "seq_equal"].mean())
log("match", R["match_status"], R["matched_by_variant"])

# ---- panav.jar: own loop index -> st_id, joined to lists ------------------------------
jar_rows = {}
jar_stats = {"lists": 0, "unmapped": 0}
for e, v in pan_jar.items():
    if not v:
        continue
    sc = scan.get(e)
    for idx, sl in v["shift_lists"].items():
        jar_stats["lists"] += 1
        i = int(idx)
        if sc is None or i >= len(sc["loops"]) or sc["loops"][i] is None:
            jar_stats["unmapped"] += 1
            continue
        st = sc["loops"][i]
        if (e, st) in jar_rows:
            jar_rows[(e, st)] = None  # ambiguous: two loops -> same st
            continue
        jar_rows[(e, st)] = sl["offsets"]
R["panav_jar_map"] = jar_stats | {
    "ambiguous": sum(v is None for v in jar_rows.values())
}
JK = {"CA": "CA", "CB": "CB", "C": "CO", "N": "N"}
for a in ["CA", "CB", "C", "N"]:
    vals = []
    for e, st in zip(L.entry_id, L.st_id):
        o = jar_rows.get((e, st))
        p = None if o is None else o.get(JK[a])
        vals.append(np.nan if p is None else -float(p))
    L[f"jar_{a}"] = vals  # TriZOD (subtract) convention
L.to_parquet(OUT / "lists.parquet")

# ----------------------------------------------------------------------------------
# 5. lacs-1 / lacs-3: released lists (lacs_v2 & matched)
# ----------------------------------------------------------------------------------
M2 = L[(L.status == "matched") & L.in_lacs_v2]
M1 = L[(L.status == "matched") & L.in_lacs_v1]
comp = {}
for a in ATOMS:
    rb = -M2[f"rb_lacs2_add_{a}"].to_numpy()
    t = M2[f"tz_lacs_{a}"].to_numpy(float)
    win = (np.abs(rb) <= WIN[a]) & (np.abs(t) <= WIN[a])
    nz = (rb != 0) & (t != 0)
    comp[a] = {
        "all": pair_stats(rb, t),
        "window": pair_stats(np.where(win, rb, np.nan), t),
        "both_nonzero": pair_stats(np.where(nz, rb, np.nan), t),
        "vs_total_all": pair_stats(rb, M2[f"tz_total_{a}"].to_numpy(float)),
    }
R["released_v2_matched"] = comp
for a in ATOMS:
    c = comp[a]["all"]
    log(
        f"v2 {a}: n={c['n']} r={c['r']:.3f} med={c['median_d']:.3f} le.25={c['frac_le_0.25']:.3f} dem={c['deming_slope_tz_to_rb']:.2f} | win r={comp[a]['window']['r']:.3f}"
    )

# ----------------------------------------------------------------------------------
# 6. lacs-4: tables
# ----------------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trizod.lacs import lacs as tzl  # noqa: E402

t8 = {}
with open(MS / "rc_n_prev.csv") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("prev_residue"):
            continue
        r3, v = line.strip().split(",")
        t8[r3] = float(v)
inv3 = {v: k for k, v in THREE.items()}
tab = {}
for r3, v in t8.items():
    aa = inv3[r3]
    raw_n = tzl._ORDN_NCORR_RAW[aa][0]
    ms_corr = v - t8["GLY"]
    tz_corr = tzl._NCORR[aa][tzl._NCORR_N]
    tab[aa] = {
        "T8_minus_raw": round(v - raw_n, 6),
        "tz_corr_minus_ms_corr": round(tz_corr - ms_corr, 6),
    }
R["n_table"] = {
    "T8_minus_raw_unique": sorted({x["T8_minus_raw"] for x in tab.values()}),
    "tz_minus_ms_unique": sorted({x["tz_corr_minus_ms_corr"] for x in tab.values()}),
    "n_aa": len(tab),
    "hn_table_tz_mean": float(
        np.mean([tzl._NCORR[aa][tzl._NCORR_H] for aa in tzl._NCORR])
    ),
}
log("table", R["n_table"])

# ----------------------------------------------------------------------------------
# 7. clean-room makeshift reref_lacs re-implementation (from @1bee3eb source)
# ----------------------------------------------------------------------------------
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import HuberRegressor  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def rcsv(name):
    with open(MS / name) as fh:
        return [
            r for r in csv.DictReader(line for line in fh if not line.startswith("#"))
        ]


MS_RC = {}
for r in rcsv("random_coil.csv"):
    MS_RC.setdefault(r["residue"], {})[r["atom"]] = (
        float(r["value"]) if r["value"] not in ("", "nan") else np.nan
    )
MS_PP = {}
for r in rcsv("rc_pre_pro.csv"):
    MS_PP.setdefault(r["residue"], {})[r["atom"]] = float(r["value"])
MS_CP = {r["residue"]: float(r["value"]) for r in rcsv("c_prime_rc.csv")}
MS_ST = {}
for r in rcsv("bmrb_stats.csv"):
    MS_ST.setdefault(r["residue"], {})[r["atom"]] = (float(r["mean"]), float(r["std"]))
EXCL = {"GLY", "CYS", "PRO"}


def huber(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 3:
        return None, None
    h = HuberRegressor(fit_intercept=True, max_iter=300).fit(x.reshape(-1, 1), y)
    return float(h.coef_[0]), float(h.intercept_)


def ms_lacs(seq, vals, split="zero"):
    """Return makeshift intercepts (TriZOD subtract convention, NO dead band)."""
    n = len(seq)
    s3 = [THREE.get(c) for c in seq]
    present = [any(vals[a][i] is not None for a in ATOMS) for i in range(n)]
    comp = [s3[i] if present[i] else None for i in range(n)]
    V = {
        a: np.array([np.nan if v is None else v for v in vals[a]], float) for a in ATOMS
    }
    mask = {}
    for a in ATOMS:
        m = np.ones(n, bool)
        for i in range(n):
            if np.isnan(V[a][i]):
                continue
            stt = MS_ST.get(s3[i] or "", {}).get(a)
            m[i] = stt is not None and abs(V[a][i] - stt[0]) <= 4 * stt[1]
        mask[a] = m
    nxt = [comp[i + 1] if i + 1 < n else None for i in range(n)]
    prv = [comp[i - 1] if i > 0 else None for i in range(n)]
    sec = {a: np.full(n, np.nan) for a in ATOMS}
    for i in range(n):
        aa = s3[i]
        for a in ("CA", "CB"):
            v = V[a][i]
            if np.isnan(v):
                continue
            if nxt[i] == "PRO" and MS_PP.get(aa, {}).get(a) is not None:
                sec[a][i] = v - MS_PP[aa][a]
                continue
            rc = MS_RC.get(aa, {}).get(a, np.nan)
            sec[a][i] = v - rc
        v = V["C"][i]
        if not np.isnan(v):
            if nxt[i] == "PRO" and MS_PP.get(aa, {}).get("C") is not None:
                sec["C"][i] = v - MS_PP[aa]["C"]
            else:
                sec["C"][i] = v - MS_CP.get(aa, np.nan)
        v = V["N"][i]
        if not np.isnan(v):
            rc = MS_RC.get(aa, {}).get("N", np.nan)
            base = v - rc
            p = prv[i]
            if p is not None and p in t8:
                base -= t8[p] - t8["GLY"]
            sec["N"][i] = base
        v = V["H"][i]
        if not np.isnan(v):
            sec["H"][i] = v - MS_RC.get(aa, {}).get("H", np.nan)
    csi = np.where(present, sec["CA"] - sec["CB"], np.nan)
    csi_prev = np.concatenate([[np.nan], csi[:-1]])
    out = {}
    own_ok = np.array([s3[i] not in EXCL for i in range(n)])
    prev_ok = np.array([prv[i] not in EXCL for i in range(n)])
    for a in ("CA", "CB"):
        sel = (~np.isnan(V[a])) & own_ok & mask[a]
        x, y = csi[sel], sec[a][sel]
        m = ~(np.isnan(x) | np.isnan(y))
        x, y = x[m], y[m]
        if len(x) < 10:
            out[a] = np.nan
            continue
        segs = (x >= 0, x < 0) if split == "zero" else (x < 1, x > -1)
        ic = [huber(x[s], y[s])[1] for s in segs]
        ic = [c for c in ic if c is not None]
        out[a] = float(np.mean(ic)) if ic else np.nan
    sel = (~np.isnan(V["C"])) & own_ok & mask["C"]
    x, y = csi[sel], sec["C"][sel]
    m = ~(np.isnan(x) | np.isnan(y))
    out["C"] = np.nan if m.sum() < 20 else huber(x[m], y[m])[1]
    for a, (es, st) in {"N": (-0.4, 0.05), "H": (-0.07, 0.01)}.items():
        tol = {"N": 0.1, "H": 0.02}[a]
        sel = (~np.isnan(V[a])) & prev_ok & mask[a]
        x, y = csi_prev[sel], sec[a][sel]
        m = ~(np.isnan(x) | np.isnan(y))
        x, y = x[m], y[m]
        slope, ic = huber(x, y)
        if slope is None:
            out[a] = np.nan
            continue
        if abs(slope - es) <= tol:
            off = ic
        else:
            nw = int(np.sum(np.abs(x) > 2))
            if len(x) < 66 or nw / len(x) < 0.15:
                xc, yc = x - x.mean(), y - y.mean()
                res = minimize_scalar(
                    lambda s: float(np.sum((yc - s * xc) ** 2)),
                    bounds=(es - st, es + st),
                    method="bounded",
                )
                off = float(y.mean() - float(res.x) * x.mean())
            else:
                off = ic
        out[a] = off
    return out


DB = {"CA": 0.10, "CB": 0.10, "C": 0.10, "N": 0.70, "H": 0.12}


def deadband(a, v):
    return v if not np.isfinite(v) else (0.0 if abs(v) <= DB[a] else v)


# ----------------------------------------------------------------------------------
# 8. reruns on identical input (rBMRB noref values of every lacs_v1 list)
# ----------------------------------------------------------------------------------
MS_TABLE = {aa: (0.0, tzl._ORDN_NCORR_RAW[aa][0] - 0.8) for aa in tzl._ORDN_NCORR_RAW}
ORIG_NCORR = dict(tzl._NCORR)
keys = list(lacs1)
if LIMIT:
    keys = keys[:LIMIT]
rr = []
t0 = time.time()
for j, key in enumerate(keys):
    v = noref[key]
    seq = v["sequence"]
    n = len(seq)
    nums = np.arange(1, n + 1)
    arr = {
        a: np.array([np.nan if x is None else x for x in v[a]], float) for a in ATOMS
    }
    row = {"key": key}
    o = tzl.compute_lacs_offsets(seq, nums, arr)
    for a in ATOMS:
        row[f"tzr_{a}"] = np.nan if o[a] is None else o[a]
    for a, col in (("CA", tzl._RC_CA), ("CB", tzl._RC_CB)):
        x = tzl._compute_13c_offset(
            seq, nums, arr["CA"], arr["CB"], arr[a], col, two_line_threshold=1e-9
        )
        row[f"tzr_split0_{a}"] = np.nan if x is None else x
    tzl._NCORR = MS_TABLE
    try:
        for a in ("N", "H"):
            x = tzl._compute_n_offset(seq, nums, arr["CA"], arr["CB"], arr[a], a)
            row[f"tzr_mstable_{a}"] = np.nan if x is None else x
    finally:
        tzl._NCORR = ORIG_NCORR
    m0 = ms_lacs(seq, v, "zero")
    m1 = ms_lacs(seq, v, "pm1")
    for a in ATOMS:
        row[f"ms_{a}"] = m0[a]
    for a in ("CA", "CB"):
        row[f"ms_split1_{a}"] = m1[a]
    rr.append(row)
    if (j + 1) % 500 == 0:
        log(f"  reruns {j + 1}/{len(keys)} {time.time() - t0:.0f}s")
RR = pd.DataFrame(rr)
RR.to_parquet(OUT / "reruns.parquet")
X = (
    M1.merge(RR, on="key", how="inner")
    if not LIMIT
    else L.merge(RR, on="key", how="inner")
)
A1 = L.merge(RR, on="key", how="inner")  # all lacs_v1 lists (matched or not)

# reimplementation validation vs published offsets
val = {}
for a in ATOMS:
    pub = -A1[f"rb_lacs_add_{a}"].to_numpy()  # subtract convention
    mine = np.array([deadband(a, x) for x in A1[f"ms_{a}"]])
    fit_pub = np.isfinite(pub)
    fit_me = np.isfinite(mine)
    both = fit_pub & fit_me
    val[a] = {
        "lists_both_fitted": int(both.sum()),
        "frac_within_0.01": float((np.abs(pub[both] - mine[both]) <= 0.01).mean()),
        "fitted_status_agree": int((fit_pub == fit_me).sum()),
        "of": len(A1),
    }
R["makeshift_reimpl_validation"] = val
log("reimpl validation", val)

same_in = {}
for a in ATOMS:
    d = {"tzr_vs_ms(no deadband)": pair_stats(X[f"ms_{a}"], X[f"tzr_{a}"])}
    if a in ("CA", "CB"):
        d["tzr_vs_ms_split1"] = pair_stats(X[f"ms_split1_{a}"], X[f"tzr_{a}"])
        d["tzr_split0_vs_tzr"] = pair_stats(X[f"tzr_split0_{a}"], X[f"tzr_{a}"])
        d["published_rb_vs_tzr_split0(both nonzero)"] = pair_stats(
            np.where(X[f"rb_lacs_add_{a}"] != 0, -X[f"rb_lacs_add_{a}"], np.nan),
            X[f"tzr_split0_{a}"],
        )
        d["published_rb_vs_tzr(both nonzero)"] = pair_stats(
            np.where(X[f"rb_lacs_add_{a}"] != 0, -X[f"rb_lacs_add_{a}"], np.nan),
            X[f"tzr_{a}"],
        )
    if a in ("N", "H"):
        d["tzr_mstable_vs_ms(no deadband)"] = pair_stats(
            X[f"ms_{a}"], X[f"tzr_mstable_{a}"]
        )
        d["tzr_mstable_vs_tzr"] = pair_stats(X[f"tzr_mstable_{a}"], X[f"tzr_{a}"])
        d["published_rb_nonzero_vs_tzr_mstable"] = pair_stats(
            np.where(X[f"rb_lacs_add_{a}"] != 0, -X[f"rb_lacs_add_{a}"], np.nan),
            X[f"tzr_mstable_{a}"],
        )
    if "tz_lacs_" + a in X:
        d["tz_release_vs_tzr(released minus rerun on rBMRB input)"] = pair_stats(
            X[f"tz_lacs_{a}"].astype(float), X[f"tzr_{a}"]
        )
    same_in[a] = d
R["same_input"] = same_in
for a in ATOMS:
    for k2, s in same_in[a].items():
        if s.get("n", 0) >= 3:
            log(
                f"same-input {a} {k2}: n={s['n']} med={s['median_d']:.3f} mad={s['mad_d']:.3f} le0.1={s['frac_le_0.1']:.3f}"
            )

if LIMIT:
    json.dump(R, open(OUT / "results_debug.json", "w"), indent=1, default=str)
    sys.exit(0)

# ----------------------------------------------------------------------------------
# 9. lacs-5 PANAV triangulation (lacs_v1 & matched, window |.|<=6 both)
# ----------------------------------------------------------------------------------
tri = {}
for a in ["CA", "CB", "C", "N"]:
    tz_a = M1[f"tz_lacs_{a}"].to_numpy(float)
    rb_a = -M1[f"rb_lacs_add_{a}"].to_numpy()
    jar = M1[f"jar_{a}"].to_numpy()
    msp = -M1[f"rb_panav_add_{a}"].to_numpy()
    res = {}
    for nm, meth in (("tz_lacs", tz_a), ("rb_lacs", rb_a)):
        for pn, pv in (("panav_jar", jar), ("ms_panav", msp)):
            ok = np.isfinite(meth) & np.isfinite(pv)
            w = ok & (np.abs(meth) <= 6) & (np.abs(pv) <= 6)
            d = meth[w] - pv[w]
            nz = w & (meth != 0)
            res[f"{nm}_vs_{pn}"] = {
                "n_window": int(w.sum()),
                "median_window": float(np.median(d)),
                "r_window": float(np.corrcoef(meth[w], pv[w])[0, 1]),
                "n_all": int(ok.sum()),
                "median_all": float(np.median(meth[ok] - pv[ok])),
                "n_window_method_nonzero": int(nz.sum()),
                "median_window_method_nonzero": float(np.median(meth[nz] - pv[nz])),
            }
    tri[a] = res
R["panav_triangulation"] = tri
log("panav N", json.dumps(tri["N"], indent=0))

# ----------------------------------------------------------------------------------
# 10. lacs-6: N corrections applied by rBMRB on released lists
# ----------------------------------------------------------------------------------
addN = M2["rb_lacs2_add_N"]
fit = M2[addN.notna()]
nz = fit[fit.rb_lacs2_add_N != 0]
up = nz[nz.rb_lacs2_add_N > 0]
allv2 = np.array([(v["offset"] or {}).get("N") for v in lacs2.values()], dtype=object)
allv2 = np.array([x for x in allv2 if x is not None], float)
R["n_rb_corrected_v2_matched"] = {
    "lists_with_N_fit": len(fit),
    "nonzero": len(nz),
    "raised(add>0)": len(up),
    "median_add_raised": float(up.rb_lacs2_add_N.median()),
    "raised_median_tz_lacs_off_N": float(up.tz_lacs_N.median()),
    "raised_with_jar_n": int(up.jar_N.notna().sum()),
    "raised_median_jar_N(subtract conv)": float(up.jar_N.median()),
    "raised_median_tz_lacs_off_N_on_jar_subset": float(
        up.loc[up.jar_N.notna(), "tz_lacs_N"].median()
    ),
}
noband = -A1.loc[A1.key.isin(lacs2.keys()), "ms_N"]  # add convention, no dead band
R["n_add_summary_v2_all"] = {
    "n": len(allv2),
    "mean": float(allv2.mean()),
    "sd": float(allv2.std(ddof=1)),
    "reimpl_no_deadband_mean": float(np.nanmean(noband)),
    "reimpl_no_deadband_n": int(np.isfinite(noband).sum()),
}
log("lacs-6", R["n_rb_corrected_v2_matched"], R["n_add_summary_v2_all"])

# ----------------------------------------------------------------------------------
# 11. lacs-7: disorder split (lacs_v1 & matched, mean G >= 0.35)
# ----------------------------------------------------------------------------------
dis = {}
Xd = X.copy()
for grp, sel in (
    ("disordered", Xd.tz_mean_g >= 0.35),
    ("rest", ~(Xd.tz_mean_g >= 0.35)),
):
    g = Xd[sel]
    dis[grp] = {"n_lists": int(len(g))}
    for a in ATOMS:
        rb = -g[f"rb_lacs_add_{a}"].to_numpy()
        t = g[f"tz_lacs_{a}"].to_numpy(float)
        s = pair_stats(rb, t)
        nzs = pair_stats(np.where((rb != 0) & (t != 0), rb, np.nan), t)
        dis[grp][a] = {
            "n": s["n"],
            "median_d": s.get("median_d"),
            "frac_le_0.25": s.get("frac_le_0.25"),
            "both_nonzero_r": nzs.get("r"),
            "both_nonzero_n": nzs["n"],
        }
    s = pair_stats(g["ms_N"], g["tzr_N"])
    dis[grp]["same_input_N_ms_minus_tzr_median"] = s.get("median_d")
R["by_disorder"] = dis
log("disorder", json.dumps(dis, indent=0, default=str))

# ----------------------------------------------------------------------------------
# 12. dead band / not-fitted contingency + lists without any LACS fit
# ----------------------------------------------------------------------------------
cont = {}
for a in ATOMS:
    rb = M1[f"rb_lacs_add_{a}"]
    t = M1[f"tz_lacs_{a}"].astype(float)
    cont[a] = {
        "rb_zero": int((rb == 0).sum()),
        "rb_zero_tz_nonzero": int(((rb == 0) & (t != 0)).sum()),
        "rb_nonzero_tz_zero": int(((rb != 0) & rb.notna() & (t == 0)).sum()),
    }
nofit = L[(L.status == "matched") & ~L.in_lacs_v1]
allzero = (nofit[[f"tz_lacs_{a}" for a in ATOMS]].astype(float) == 0).all(axis=1)
R["contingency"] = cont
R["matched_not_in_lacs_v1"] = {"n": len(nofit), "tz_all_zero": int(allzero.sum())}
log("contingency", cont, R["matched_not_in_lacs_v1"])

# examples
ex = {}
for key, a in (
    ("bmr50299_1", "CA"),
    ("bmr25598_1", "CA"),
    ("bmr15873_1", "CB"),
    ("bmr15874_1", "CB"),
):
    r = L[L.key == key]
    if len(r):
        r = r.iloc[0]
        ex[f"{key}:{a}"] = {
            "rb(subtract conv)": fnum(-r[f"rb_lacs_add_{a}"]),
            "tz_lacs": fnum(float(r.get(f"tz_lacs_{a}", np.nan))),
            "jar": fnum(r.get(f"jar_{a}", np.nan)) if a != "H" else None,
            "n_rb_cb_values": int(sum(x is not None for x in noref[key]["CB"])),
        }
R["examples"] = ex

# ----------------------------------------------------------------------------------
# 13. lacs-8: TriZOD sign check on backbone rows and per-list applied corrections
# ----------------------------------------------------------------------------------
chains = set(M1.chain)
tbl = pq.read_table(
    REL / "trizod_shifts.parquet",
    columns=[
        "id",
        "seq_id",
        "atom_id",
        "val_ppm",
        "val_corrected_ppm",
        "offset_applied_ppm",
    ],
    filters=[("atom_id", "in", ATOMS)],
)
sh = tbl.to_pandas()
ok = sh.val_corrected_ppm.notna()
resid = (sh.val_ppm - sh.val_corrected_ppm - sh.offset_applied_ppm)[ok].abs()
tot = tz.set_index("id")
eq = 0
nn = 0
for a in ATOMS:
    s = sh[(sh.atom_id == a)]
    ref = s.id.map(tot[total_off_ppm_col(a)].astype(float))
    m = s.offset_applied_ppm.notna()
    nn += int(m.sum())
    eq += int((np.abs(s.offset_applied_ppm[m] - ref[m]) < 1e-6).sum())
R["sign_check_trizod"] = {
    "rows_backbone_corrected": int(ok.sum()),
    "max_abs(raw-corr-applied)": float(resid.max()),
    "offset_applied_eq_total_off_frac": eq / nn,
    "rows_with_offset": nn,
}
# per-list applied corrections, TriZOD corrected-raw vs rBMRB lacs-noref
sh = sh[sh.id.isin(chains)]
tzcorr = (
    (sh.val_corrected_ppm - sh.val_ppm).groupby([sh.id, sh.atom_id]).median().unstack()
)
app = {}
for a in ATOMS:
    rbadd = M1[f"rb_lacs_add_{a}"].fillna(0.0).to_numpy()
    tzc = M1.chain.map(tzcorr[a]).to_numpy(float)
    okk = np.isfinite(tzc)
    app[a] = {"n": int(okk.sum()), "r": float(np.corrcoef(rbadd[okk], tzc[okk])[0, 1])}
R["applied_correction_r"] = app
log("sign trizod", R["sign_check_trizod"], app)

# TriZOD's own input re-run: compute_lacs_offsets on mean deposited values of the chain
piv = sh.groupby(["id", "seq_id", "atom_id"]).val_ppm.mean().unstack()
seqmap = tz.set_index("id").sequence
rep2 = []
for cid, g in piv.groupby(level=0):
    seq = seqmap[cid]
    n = len(seq)
    arr = {}
    for a in ATOMS:
        v = np.full(n, np.nan)
        if a in g:
            idx = g.index.get_level_values(1).to_numpy() - 1
            v[idx] = g[a].to_numpy()
        arr[a] = v
    o = tzl.compute_lacs_offsets(seq, np.arange(1, n + 1), arr)
    rep2.append(
        {"chain": cid}
        | {f"tzself_{a}": (np.nan if o[a] is None else o[a]) for a in ATOMS}
    )
RS = pd.DataFrame(rep2).merge(
    M1[["chain"] + [f"tz_lacs_{a}" for a in ATOMS]], on="chain"
)
selfrep = {}
for a in ATOMS:
    rel = RS[f"tz_lacs_{a}"].astype(float)
    me = RS[f"tzself_{a}"].fillna(0.0)
    selfrep[a] = {
        "n": len(RS),
        "frac_exact(<=0.005)": float((np.abs(rel - me) <= 0.005).mean()),
        "frac_le_0.1": float((np.abs(rel - me) <= 0.1).mean()),
    }
R["trizod_self_reproduction(own deposited values, mean per cell)"] = selfrep
log("self repro", selfrep)

# ----------------------------------------------------------------------------------
# 14. compare with the analysis (read-only, at the end)
# ----------------------------------------------------------------------------------
try:
    an = pd.read_parquet(ANALYSIS / "match/lists.parquet")
    kcol = next(c for c in an.columns if c in ("key", "entry_ID", "rb_key", "list_key"))
    am = an[an.match_status == "matched"]
    mine = L[L.status == "matched"]
    jj = mine.merge(am, left_on="key", right_on=kcol, how="outer", indicator=True)
    chcol = next(
        (c for c in an.columns if c in ("tz_id", "chain", "tz_chain", "trizod_id")),
        None,
    )
    R["compare_analysis_match"] = {
        "key_col": kcol,
        "both": int((jj._merge == "both").sum()),
        "mine_only": int((jj._merge == "left_only").sum()),
        "analysis_only": int((jj._merge == "right_only").sum()),
        "same_chain": int(
            (
                jj.loc[jj._merge == "both", "chain"]
                == jj.loc[jj._merge == "both", chcol]
            ).sum()
        )
        if chcol
        else None,
    }
except Exception as exc:  # noqa: BLE001
    R["compare_analysis_match"] = f"failed: {exc!r}"
log("compare", R.get("compare_analysis_match"))

json.dump(R, open(OUT / "results.json", "w"), indent=1, default=str)
log("wrote", OUT / "results.json")

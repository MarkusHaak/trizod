#!/usr/bin/env python3
"""Independent adversarial re-check (#2) of the rBMRB-PANAV vs TriZOD / panav.jar analysis.

Starts from the raw inputs only:
  * rBMRB Zenodo JSON (panav_v1, noref_v1, panav_v2 entry list)  -- no pickle
  * TriZOD v0.4.1 release parquet (dataset + shifts)
  * NMR-STAR snapshots: 2026-11-11 (for rBMRB _k -> st_id) and the pre-11-11
    snapshot data/raw/bmrb_entries (the files panav.jar ran on, for loop index -> st_id)
  * data/external/panav_offsets.json (panav.jar run)

The NMR-STAR files are scanned with a small text scanner written here (NOT pynmrstar,
NOT build_match.py / fig2b_panav.py), so the mapping is an independent re-implementation.
The k -> st_id mapping is then validated empirically: rBMRB raw shift values
(panav value - offset) must equal TriZOD val_ppm of the matched chain at the same seq_id.

Run (worktree root):
    uv run --with pyarrow --with scipy python scripts/rbmrb/verify_panav_2.py
Output: data/interim/rbmrb-compare-2026-11-27/verify_panav_2/results.json
"""

from __future__ import annotations

import os
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu, spearmanr

from trizod.offsets import lacs_off_ppm_col, total_off_ppm_col

BASE = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = BASE / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = BASE / "data/release/trizod-dataset-v0.4.1"
SNAP_NEW = BASE / "data/raw/bmrb_entries_2026-11-11"
SNAP_OLD = BASE / "data/raw/bmrb_entries"
JAR = BASE / "data/external/panav_offsets.json"
OUT = BASE / "data/interim/rbmrb-compare-2026-11-27/verify_panav_2"
OUT.mkdir(parents=True, exist_ok=True)

ATOMS = ["CA", "CB", "C", "N"]
JAR_KEY = {"CA": "CA", "CB": "CB", "C": "CO", "N": "N"}
LIM = {"CA": 4.0, "CB": 4.0, "C": 4.0, "N": 6.0}

R: dict = {}


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------
# own NMR-STAR text scanner
# ----------------------------------------------------------------------------
def scan_star(path: Path):
    """Return (acs_frame_ids_in_order, atom_chem_shift_loop_parent_ids_in_order).

    acs frames = saveframes whose Sf_category is assigned_chemical_shifts.
    Loop parent id = _Assigned_chem_shift_list.ID of the enclosing frame (or None).
    """
    frames = []  # list of dict(cat, id)
    loops = []  # list of frame dicts (parent of each _Atom_chem_shift loop)
    cur = None
    in_text = False
    expect_tag = False
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith(";"):
                in_text = not in_text
                continue
            if in_text:
                continue
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("save_"):
                if s == "save_":
                    cur = None
                else:
                    cur = {"cat": None, "id": None, "id_col": set()}
                    frames.append(cur)
                expect_tag = False
                continue
            if s == "loop_":
                expect_tag = True
                continue
            if expect_tag:
                expect_tag = False
                if s.lower().startswith("_atom_chem_shift.") and cur is not None:
                    loops.append(cur)
            if cur is not None and s.startswith("_Assigned_chem_shift_list."):
                parts = s.split(None, 1)
                if len(parts) == 2:
                    tag, val = parts
                    val = val.strip().strip("'\"")
                    if tag == "_Assigned_chem_shift_list.Sf_category":
                        cur["cat"] = val
                    elif tag == "_Assigned_chem_shift_list.ID":
                        cur["id"] = val
    acs = [f["id"] for f in frames if f["cat"] == "assigned_chemical_shifts"]
    return acs, [lp["id"] for lp in loops]


def star_file(snap: Path, eid: str):
    d = snap / f"bmr{eid}"
    if not d.is_dir():
        return None
    fs = sorted(d.glob("*.str"))
    return fs[0] if fs else None


# ----------------------------------------------------------------------------
def pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan"), int(m.sum())
    return float(np.corrcoef(x[m], y[m])[0, 1]), int(m.sum())


def stats_xy(x, y, L):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    w = m & (np.abs(x) <= L) & (np.abs(y) <= L)
    r_all, n_all = pearson(x[m], y[m])
    r_w, n_w = pearson(x[w], y[w])
    rho = float(spearmanr(x[m], y[m]).statistic) if m.sum() > 3 else float("nan")
    return {
        "r_all": round(r_all, 4),
        "n_all": n_all,
        "r_win": round(r_w, 4),
        "n_win": n_w,
        "spearman": round(rho, 4),
    }


# ----------------------------------------------------------------------------
# 1. rBMRB JSON
# ----------------------------------------------------------------------------
def load_rb(name, cols):
    log(f"loading {name} ...")
    d = json.loads((RB / name).read_text())
    out = {c: d[c] for c in cols if c in d}
    log(f"  columns: {sorted(d.keys())}")
    del d
    return out


pv = load_rb(
    "bmrb_cs_data_withoffset_panav_v1.json",
    ["entry_ID", "sequence", "offset"]
    + ATOMS
    + ["H", "HA"]
    + [a + "_flag" for a in ATOMS + ["H", "HA"]],
)
rows = list(pv["entry_ID"].keys())
R["n_panav_v1_rows"] = len(rows)
# offset dict keys
okeys = Counter()
for r in rows:
    okeys.update(k for k, v in (pv["offset"][r] or {}).items())
R["panav_offset_keys"] = dict(okeys)

nr = load_rb("bmrb_cs_data_withoffset_noref_v1.json", ["entry_ID"] + ATOMS)
nr_by_key = {v: r for r, v in nr["entry_ID"].items()}
# NB: panav_v2_flags_only.json is derived from panav_v1 (Screening_3 last cell) and holds all
# 6,902 rows; the released 6,123-entry v2 set is panav_v2.json.
_fo = json.loads((RB / "bmrb_cs_data_withoffset_panav_v2_flags_only.json").read_text())[
    "entry_ID"
]
R["n_panav_v2_flags_only_file"] = len(_fo)
del _fo
v2 = json.loads((RB / "bmrb_cs_data_withoffset_panav_v2.json").read_text())["entry_ID"]
v2_keys = {("bmr" + v) if not str(v).startswith("bmr") else v for v in v2.values()}
R["n_panav_v2"] = len(v2_keys)
del v2

# --- sign check rBMRB: panav - noref vs offset
diffs = []
nsign = 0
for r in rows:
    key = pv["entry_ID"][r]
    rr = nr_by_key.get(key)
    if rr is None:
        continue
    off = pv["offset"][r] or {}
    for a in ATOMS:
        o = off.get(a)
        if o is None:
            continue
        p = pv[a][r]
        q = nr[a][rr]
        if len(p) != len(q):
            continue
        for pi, qi in zip(p, q):
            if pi is not None and qi is not None:
                diffs.append(pi - qi - o)
                nsign += 1
diffs = np.abs(np.array(diffs))
R["sign_rb_panav_minus_noref_minus_offset"] = {
    "n": int(nsign),
    "max_abs": float(diffs.max()),
    "share_lt_1e-6": float((diffs < 1e-6).mean()),
}
log("rBMRB sign check", R["sign_rb_panav_minus_noref_minus_offset"])
del nr, nr_by_key, diffs

# ----------------------------------------------------------------------------
# 2. k -> st_id (new snapshot), own scanner
# ----------------------------------------------------------------------------
rb = []
for r in rows:
    key = pv["entry_ID"][r]
    eid, k = key[3:].split("_")
    rb.append(
        {"row": r, "key": key, "entry_id": eid, "k": int(k), "in_v2": key in v2_keys}
    )
rb = pd.DataFrame(rb)
log("scanning new snapshot for rBMRB entries ...")
new_scan = {}
for eid in sorted(rb.entry_id.unique()):
    f = star_file(SNAP_NEW, eid)
    new_scan[eid] = scan_star(f) if f else None


def k_to_st(row):
    s = new_scan.get(row.entry_id)
    if s is None:
        return None
    acs = s[0]
    if row.k - 1 < len(acs):
        return acs[row.k - 1]
    return "K_OUT_OF_RANGE"


rb["st_id"] = rb.apply(k_to_st, axis=1)
R["rb_k_to_st"] = {
    "no_file": int(rb.st_id.isna().sum()),
    "k_out_of_range": int((rb.st_id == "K_OUT_OF_RANGE").sum()),
    "k_equals_st_id": int((rb.st_id == rb.k.astype(str)).sum()),
}

# ----------------------------------------------------------------------------
# 3. TriZOD dataset
# ----------------------------------------------------------------------------
cols = (
    ["id", "entry_id", "st_id", "sequence", "total_bbshifts", "mask", "gscores"]
    + [total_off_ppm_col(a) for a in ATOMS]
    + [lacs_off_ppm_col(a) for a in ATOMS]
)
tz = pq.read_table(REL / "trizod_dataset.parquet", columns=cols).to_pandas()
tz["entry_id"] = tz.entry_id.astype(str)
tz["st_id"] = tz.st_id.astype(str)
tz = tz.sort_values(
    ["entry_id", "st_id", "total_bbshifts", "id"], ascending=[True, True, False, True]
)
grp = tz.groupby(["entry_id", "st_id"])
rep = grp.head(1).set_index(["entry_id", "st_id"])
nchains = grp.size()
# within-list offset spread
spread = {}
for a in ATOMS:
    c = total_off_ppm_col(a)
    s = grp[c].agg(
        lambda v: np.nanmax(v) - np.nanmin(v) if np.isfinite(v).any() else 0.0
    )
    spread[a] = {
        "lists_multi": int((nchains > 1).sum()),
        "lists_spread_gt_0.01": int((s[nchains > 1] > 0.01).sum()),
    }
R["trizod_within_list_offset_spread"] = spread


def attach(df, ekey="entry_id", skey="st_id", prefix="tz_"):
    idx = list(zip(df[ekey], df[skey].astype(str)))
    ok = [i in rep.index for i in idx]
    df = df.copy()
    df["tz_matched"] = ok
    sub = rep.reindex(idx)
    df[prefix + "id"] = sub["id"].to_numpy()
    df[prefix + "nchains"] = nchains.reindex(idx).to_numpy()
    for a in ATOMS:
        df[prefix + "tot_" + a] = sub[total_off_ppm_col(a)].to_numpy()
        df[prefix + "lacs_" + a] = sub[lacs_off_ppm_col(a)].to_numpy()
    return df


rb = attach(rb)
R["rb_tz_match"] = {
    "matched": int(rb.tz_matched.sum()),
    "unmatched": int((~rb.tz_matched).sum()),
}
log("rBMRB lists matched to TriZOD:", R["rb_tz_match"])

# rBMRB offsets (rBMRB convention: corrected = raw + o)
for a in ATOMS:
    rb["rb_" + a] = [(pv["offset"][r] or {}).get(a) for r in rb.row]
    rb["rb_" + a] = rb["rb_" + a].astype(float)

# ----------------------------------------------------------------------------
# 4. jar: loop index -> st_id in OLD snapshot, own scanner
# ----------------------------------------------------------------------------
jar = json.loads(JAR.read_text())
R["jar_entries_total"] = len(jar)
R["jar_entries_null"] = int(sum(1 for v in jar.values() if not v))
log("scanning old snapshot for jar entries ...")
jrows = []
for eid, v in jar.items():
    if not v:
        continue
    f = star_file(SNAP_OLD, eid)
    loops = scan_star(f)[1] if f else None
    for idx, sl in v["shift_lists"].items():
        i = int(idx)
        st = loops[i] if loops is not None and i < len(loops) else None
        d = {
            "entry_id": eid,
            "loop": i,
            "st_id": st,
            "nD": sl.get("n_deviants"),
            "nS": sl.get("n_suspicious"),
        }
        for a in ATOMS:
            p = sl["offsets"].get(JAR_KEY[a])
            d["jar_" + a] = np.nan if p is None else float(p)
        jrows.append(d)
jd = pd.DataFrame(jrows)
R["jar_lists"] = len(jd)
R["jar_lists_unmapped"] = int(jd.st_id.isna().sum())
dup = jd.dropna(subset=["st_id"]).duplicated(["entry_id", "st_id"]).sum()
R["jar_duplicate_entry_st"] = int(dup)

# ----------------------------------------------------------------------------
# 5. TriZOD shifts for all chains we need
# ----------------------------------------------------------------------------
jd_m = attach(jd.dropna(subset=["st_id"]))
need_ids = set(rb.tz_id.dropna()) | set(jd_m.tz_id.dropna())
log(f"reading TriZOD shifts for {len(need_ids):,} chains ...")
ds = pads.dataset(REL / "trizod_shifts.parquet")
flt = pads.field("atom_id").isin(
    ["CA", "CB", "C", "N", "H", "HA", "HA2", "HA3"]
) & pads.field("id").isin(sorted(need_ids))
sh = ds.to_table(
    columns=[
        "id",
        "seq_id",
        "comp_id",
        "atom_id",
        "val_ppm",
        "val_corrected_ppm",
        "offset_applied_ppm",
        "mad_z",
        "is_far_outlier",
        "ambiguity_code",
        "val_err_ppm",
    ],
    filter=flt,
).to_pandas()
sh["atom"] = sh.atom_id.replace({"HA2": "HA", "HA3": "HA"})
log(f"  {len(sh):,} rows")

# TriZOD sign check: corrected = val - offset_applied; offset_applied == total_off
chk = sh[sh.atom.isin(ATOMS) & sh.val_corrected_ppm.notna()]
d1 = (chk.val_ppm - chk.offset_applied_ppm - chk.val_corrected_ppm).abs()
tot_long = tz.melt(
    id_vars="id",
    value_vars=[total_off_ppm_col(a) for a in ATOMS],
    var_name="atom",
    value_name="tot",
)
tot_long["atom"] = tot_long.atom.str[len("total_off_") : -len("_ppm")]
chk = chk.merge(tot_long, on=["id", "atom"], how="left")
d2 = np.abs(chk.offset_applied_ppm.to_numpy() - chk.tot.to_numpy())
R["sign_trizod"] = {
    "n": int(len(chk)),
    "max_abs_val_minus_off_minus_corr": float(d1.max()),
    "share_offset_applied_eq_total_off": float(np.nanmean(d2 < 1e-6)),
}
log("TriZOD sign check", R["sign_trizod"])

# per chain atom presence
has_atom = sh.groupby(["id", "atom"]).size().unstack(fill_value=0)

# ----------------------------------------------------------------------------
# 6. empirical validation of the rBMRB key -> chain mapping (raw values)
# ----------------------------------------------------------------------------
_b = sh[sh.atom.isin(ATOMS)].copy()
_b["farf"] = _b.is_far_outlier.astype("float").fillna(0.0)
_b["amz"] = _b.mad_z.abs()
tzv = _b.groupby(["id", "seq_id", "atom"]).agg(
    val=("val_ppm", "mean"), far=("farf", "max"), madz=("amz", "max")
)
tzv["far"] = tzv.far > 0.5
tzv_d = {}
for (i, s, a), r_ in zip(tzv.index, tzv.itertuples(index=False)):
    tzv_d[(i, s, a)] = r_
tz_seq = tz.set_index("id")["sequence"].to_dict()
tz_mask = tz.set_index("id")["mask"].to_dict()
tz_g = tz.set_index("id")["gscores"].to_dict()
# H/HA presence
hpres = set(
    zip(
        sh.loc[sh.atom.isin(["H", "HA"]), "id"],
        sh.loc[sh.atom.isin(["H", "HA"]), "seq_id"],
        sh.loc[sh.atom.isin(["H", "HA"]), "atom"],
    )
)

val_frac = []
seq_eq = []
for t in rb.itertuples():
    if not t.tz_matched:
        val_frac.append(np.nan)
        seq_eq.append(None)
        continue
    seq_rb = pv["sequence"][t.row].upper()
    seq_eq.append(seq_rb == tz_seq[t.tz_id])
    n = m = 0
    off = pv["offset"][t.row] or {}
    for a in ATOMS:
        o = off.get(a)
        if o is None:
            continue
        for j, v in enumerate(pv[a][t.row]):
            if v is None:
                continue
            q = tzv_d.get((t.tz_id, j + 1, a))
            n += 1
            if q is not None and abs((v - o) - q.val) < 0.006:
                m += 1
    val_frac.append(m / n if n else np.nan)
rb["seq_equal"] = seq_eq
rb["raw_match_frac"] = val_frac
mm = rb[rb.tz_matched]
R["rb_mapping_validation"] = {
    "matched": int(len(mm)),
    "seq_equal": int((mm.seq_equal == True).sum()),  # noqa: E712
    "raw_match_frac_ge_0.95": int((mm.raw_match_frac >= 0.95).sum()),
    "raw_match_frac_lt_0.5": int((mm.raw_match_frac < 0.5).sum()),
    "raw_match_frac_nan": int(mm.raw_match_frac.isna().sum()),
    "median_raw_match_frac": float(mm.raw_match_frac.median()),
}
log("mapping validation", R["rb_mapping_validation"])

# ----------------------------------------------------------------------------
# 7. panav-1: makeshift vs jar on same (entry, st_id)
# ----------------------------------------------------------------------------
jidx = (
    jd.dropna(subset=["st_id"])
    .drop_duplicates(["entry_id", "st_id"])
    .set_index(["entry_id", "st_id"])
)
jar_entry_null = {e for e, v in jar.items() if not v}
st_status = []
for t in rb.itertuples():
    if t.entry_id in jar_entry_null or t.entry_id not in jar:
        st_status.append("jar_entry_null_or_absent")
    elif t.st_id is None or t.st_id == "K_OUT_OF_RANGE":
        st_status.append("no_st")
    elif (t.entry_id, t.st_id) in jidx.index:
        st_status.append("jar_matched")
    else:
        st_status.append("jar_list_missing")
rb["jar_status"] = st_status
R["rb_jar_status"] = dict(Counter(st_status))
for a in ATOMS:
    rb["jar_" + a] = [
        jidx.at[(e, s), "jar_" + a] if js == "jar_matched" else np.nan
        for e, s, js in zip(rb.entry_id, rb.st_id, rb.jar_status)
    ]
jm = rb[rb.jar_status == "jar_matched"]
p1 = {}
for a in ATOMS:
    x = jm["rb_" + a].to_numpy(float)
    y = jm["jar_" + a].to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    d = x[m] - y[m]
    p1[a] = {
        "n": int(m.sum()),
        "r": round(pearson(x, y)[0], 4),
        "spearman": round(float(spearmanr(x[m], y[m]).statistic), 4),
        "median_abs_diff": round(float(np.median(np.abs(d))), 4),
        "share_within_0.25": round(float((np.abs(d) <= 0.25).mean()), 4),
        "share_within_0.005": round(float((np.abs(d) <= 0.005).mean()), 4),
        "mean_diff": round(float(d.mean()), 4),
        "max_abs_diff": round(float(np.abs(d).max()), 3),
        # same after rounding makeshift to 2 decimals
        "share_equal_after_round2": round(
            float((np.abs(np.round(x[m], 2) - y[m]) < 1e-9).mean()), 4
        ),
    }
    # jar value when rBMRB None
    nn = np.isnan(x) & np.isfinite(y)
    p1[a]["n_rb_none_jar_value"] = int(nn.sum())
    p1[a]["jar_values_when_rb_none_top"] = Counter(
        np.round(y[nn], 2).tolist()
    ).most_common(5)
R["panav1_makeshift_vs_jar"] = {"n_lists": int(len(jm)), "per_atom": p1}
log(json.dumps(R["panav1_makeshift_vs_jar"], indent=1, default=str))

# ----------------------------------------------------------------------------
# 8. panav-3: S18 replication (all jar lists -> TriZOD)
# ----------------------------------------------------------------------------
S = jd_m[jd_m.tz_matched].copy()
R["s18_n_matched_lists"] = int(len(S))
s18 = {}
for a in ATOMS:
    x = -S["jar_" + a].to_numpy(float)
    y = S["tz_tot_" + a].to_numpy(float)
    yl = S["tz_lacs_" + a].to_numpy(float)
    s18[a] = stats_xy(x, y, LIM[a])
    s18[a]["lacs_only"] = stats_xy(x, yl, LIM[a])
    hv = np.array(
        [
            has_atom.at[i, a] if i in has_atom.index and a in has_atom.columns else 0
            for i in S.tz_id
        ]
    )
    s18[a]["n_chain_without_atom"] = int(
        ((hv == 0) & np.isfinite(x) & np.isfinite(y)).sum()
    )
    s18[a]["jar_values_chain_without_atom"] = Counter(
        np.round(-x[(hv == 0) & np.isfinite(x)], 2).tolist()
    ).most_common(3)
    s18[a]["tz_values_chain_without_atom"] = Counter(
        np.round(y[(hv == 0) & np.isfinite(y)], 2).tolist()
    ).most_common(3)
    s18[a]["chain_has_atom"] = stats_xy(x[hv > 0], y[hv > 0], LIM[a])
    # lists dropped because TriZOD total offset null
    s18[a]["n_tz_total_null"] = int((np.isfinite(x) & ~np.isfinite(y)).sum())
    s18[a]["both_exact_zero"] = int(((x == 0) & (y == 0)).sum())
    s18[a]["tz_exact_zero"] = int((np.isfinite(x) & (y == 0)).sum())
    s18[a]["excl_both_zero"] = stats_xy(
        x[~((x == 0) & (y == 0))], y[~((x == 0) & (y == 0))], LIM[a]
    )
R["panav3_s18"] = s18
cbv = np.round(jd["jar_CB"].dropna().to_numpy(), 2)
c = Counter(cbv.tolist())
R["jar_CB_freq"] = {
    "0.80": c.get(0.8, 0),
    "0.79": c.get(0.79, 0),
    "0.81": c.get(0.81, 0),
}
log(json.dumps(R["panav3_s18"], indent=1, default=str))

# ----------------------------------------------------------------------------
# 9. panav-5/6: rBMRB vs TriZOD
# ----------------------------------------------------------------------------
M = rb[rb.tz_matched].copy()
p5 = {}
for a in ATOMS:
    x = -M["rb_" + a].to_numpy(float)  # into TriZOD convention
    y = M["tz_tot_" + a].to_numpy(float)
    yl = M["tz_lacs_" + a].to_numpy(float)
    v2m = M.in_v2.to_numpy()
    e = {
        "total": stats_xy(x, y, LIM[a]),
        "lacs_only": stats_xy(x, yl, LIM[a]),
        "v2_total": stats_xy(x[v2m], y[v2m], LIM[a]),
    }
    fin = np.isfinite(x)
    e["n_rb_fit_tz_total_null"] = int((fin & ~np.isfinite(y)).sum())
    e["rb_abs_on_tz_null_median"] = (
        float(np.nanmedian(np.abs(x[fin & ~np.isfinite(y)])))
        if (fin & ~np.isfinite(y)).any()
        else None
    )
    e["n_tz_total_exact_zero"] = int((fin & (y == 0)).sum())
    e["n_tz_lacs_exact_zero"] = int((fin & (yl == 0)).sum())
    nz = y != 0
    e["total_excl_tz_zero"] = stats_xy(x[nz], y[nz], LIM[a])
    nzl = yl != 0
    e["lacs_excl_tz_zero"] = stats_xy(x[nzl], yl[nzl], LIM[a])
    e["max_abs_rb"] = float(np.nanmax(np.abs(x)))
    # within-chain vs representative: only single-chain lists
    sc = M.tz_nchains.to_numpy() == 1
    e["single_chain_lists_total"] = stats_xy(x[sc], y[sc], LIM[a])
    # mapping-validated only
    ok = M.raw_match_frac.to_numpy() >= 0.95
    e["validated_lists_total"] = stats_xy(x[ok], y[ok], LIM[a])
    # common lists with jar
    j = -M["jar_" + a].to_numpy(float)
    cm = np.isfinite(x) & np.isfinite(y) & np.isfinite(j)
    e["common"] = {
        "n": int(cm.sum()),
        "makeshift": stats_xy(x[cm], y[cm], LIM[a]),
        "jar": stats_xy(j[cm], y[cm], LIM[a]),
    }
    jo = np.isfinite(j) & np.isfinite(y)
    e["jar_vs_tz_all_jar_matched_rb_lists"] = stats_xy(j[jo], y[jo], LIM[a])
    e["max_abs_jar_on_rb_lists"] = float(np.nanmax(np.abs(j)))
    e["max_abs_rb_on_jar_matched_lists"] = float(np.nanmax(np.abs(x[np.isfinite(j)])))
    e["n_v2_lists_matched"] = int(v2m.sum())
    # coverage split
    js = M.jar_status.to_numpy()
    e["makeshift_by_jar_coverage"] = {
        "jar_matched": stats_xy(x[js == "jar_matched"], y[js == "jar_matched"], LIM[a]),
        "jar_entry_null": stats_xy(
            x[js == "jar_entry_null_or_absent"],
            y[js == "jar_entry_null_or_absent"],
            LIM[a],
        ),
    }
    p5[a] = e
R["panav5_6_rb_vs_tz"] = {"n_lists": int(len(M)), "per_atom": p5}
log(json.dumps(R["panav5_6_rb_vs_tz"], indent=1, default=str))

# ----------------------------------------------------------------------------
# 10. panav-7/8: flags vs far outliers, residue level
# ----------------------------------------------------------------------------
cells = []
for t in M.itertuples():
    if t.seq_equal is not True:
        continue
    off = pv["offset"][t.row] or {}
    seq = tz_seq[t.tz_id]
    mask = tz_mask[t.tz_id]
    g = tz_g[t.tz_id]
    for a in ATOMS + ["H", "HA"]:
        fitted = off.get(a) is not None
        vals = pv[a][t.row]
        flags = pv[a + "_flag"][t.row]
        L = len(seq)
        for j in range(min(L, len(vals))):
            v = vals[j]
            fl = bool(flags[j])
            if a in ATOMS:
                q = tzv_d.get((t.tz_id, j + 1, a))
                tzp = q is not None and np.isfinite(q.val)
                far = bool(q.far) if q is not None else False
                mz = q.madz if q is not None else np.nan
            else:
                tzp = (t.tz_id, j + 1, a) in hpres
                far = False
                mz = np.nan
            if not tzp and not fl and v is None:
                continue
            cells.append(
                (
                    t.key,
                    a,
                    j + 1,
                    fitted,
                    v is not None,
                    fl,
                    tzp,
                    far,
                    mz,
                    bool(mask[j]) if mask is not None else False,
                    float(g[j]) if g is not None and g[j] is not None else np.nan,
                )
            )
C = pd.DataFrame(
    cells,
    columns=[
        "key",
        "atom",
        "seq_id",
        "fitted",
        "rb_val",
        "flag",
        "tz_present",
        "far",
        "madz",
        "scored",
        "g",
    ],
)
R["residue_level_lists_used"] = int((M.seq_equal == True).sum())  # noqa: E712
p7 = {}
for a in ATOMS + ["H", "HA"]:
    c_ = C[C.atom == a]
    # base A (analysis's): TriZOD present & (rb value or flag)
    bA = c_[c_.tz_present & (c_.rb_val | c_.flag)]
    # base B (stricter): additionally the atom was fitted by makeshift
    bB = bA[bA.fitted]
    e = {}
    for nm, b in (("base_A", bA), ("base_B_fitted", bB)):
        n_flag = int(b.flag.sum())
        x = {
            "n_cells": int(len(b)),
            "n_flag": n_flag,
            "flag_rate": round(float(b.flag.mean()), 5) if len(b) else None,
        }
        if a in ATOMS:
            n_far = int(b.far.sum())
            both = int((b.far & b.flag).sum())
            x.update(
                {
                    "n_far": n_far,
                    "far_and_flag": both,
                    "share_far_flagged": round(both / n_far, 4) if n_far else None,
                    "share_flag_far": round(both / n_flag, 4) if n_flag else None,
                }
            )
            fm = b.loc[b.flag, "madz"].abs().dropna()
            um = b.loc[~b.flag, "madz"].abs().dropna()
            if len(fm) and len(um):
                u = mannwhitneyu(fm, um).statistic
                x.update(
                    {
                        "median_madz_flag": round(float(fm.median()), 2),
                        "median_madz_unflag": round(float(um.median()), 2),
                        "auc": round(float(u / (len(fm) * len(um))), 4),
                    }
                )
        fl = b[b.flag]
        x["flag_scored_share"] = round(float(fl.scored.mean()), 4) if len(fl) else None
        x["mean_g_flag"] = round(float(fl.g.mean()), 4) if len(fl) else None
        x["mean_g_unflag"] = round(float(b.loc[~b.flag, "g"].mean()), 4)
        hi = b[b.g >= 0.35]
        lo = b[b.g < 0.15]
        x["flag_rate_g_ge_0.35"] = round(float(hi.flag.mean()), 5) if len(hi) else None
        x["flag_rate_g_lt_0.15"] = round(float(lo.flag.mean()), 5) if len(lo) else None
        e[nm] = x
    # base C (symmetric): every TriZOD-present cell of the list, flag or not, fitted or not
    if a in ATOMS:
        bC = c_[c_.tz_present]
        nf, nfl = int(bC.far.sum()), int(bC.flag.sum())
        both = int((bC.far & bC.flag).sum())
        fm = bC.loc[bC.flag, "madz"].abs().dropna()
        um = bC.loc[~bC.flag, "madz"].abs().dropna()
        e["base_C_all_tz_cells"] = {
            "n_cells": int(len(bC)),
            "n_flag": nfl,
            "n_far": nf,
            "far_and_flag": both,
            "share_far_flagged": round(both / nf, 4),
            "share_flag_far": round(both / nfl, 4),
            "auc": round(
                float(mannwhitneyu(fm, um).statistic / (len(fm) * len(um))), 4
            ),
        }
        uf = c_[c_.tz_present & ~c_.fitted]
        e["unfitted_atom_cells"] = {
            "n_cells": int(len(uf)),
            "n_flag": int(uf.flag.sum()),
            "n_far": int(uf.far.sum()),
            "n_far_flag": int((uf.far & uf.flag).sum()),
            "n_lists": int(uf.key.nunique()),
        }
    # far outliers anywhere (TriZOD present), irrespective of PANAV judgement
    if a in ATOMS:
        e["n_far_all_tz_cells"] = int(c_[c_.tz_present].far.sum())
        e["n_flag_in_unfitted_atom"] = int(c_[~c_.fitted].flag.sum())
    p7[a] = e
R["panav7_8_flags"] = p7
log(json.dumps(R["panav7_8_flags"], indent=1, default=str))

# far-outlier thresholds actually used
thr = {}
for a in ATOMS:
    s_ = sh[(sh.atom_id == a) & (sh.is_far_outlier == True)]  # noqa: E712
    thr[a] = float(s_.mad_z.abs().min()) if len(s_) else None
R["far_outlier_min_abs_madz"] = thr

# ---- end-only comparison with the analysis under test (S18 list set) ----
try:
    A = pd.read_parquet(
        BASE
        / "data/interim/rbmrb-compare-2026-11-27/panav/trizod_vs_jar_all_lists.parquet"
    )
    R["cmp_analysis_s18_columns"] = list(A.columns)[:30]
    ek = [c for c in A.columns if c in ("entry_id",)]
    lk = ["st_id"]
    if ek and lk:
        mine = set(zip(S.entry_id, S.st_id.astype(str)))
        theirs = set(zip(A[ek[0]].astype(str), A[lk[0]].astype(str)))
        extra = sorted(mine - theirs)
        R["cmp_analysis_s18"] = {
            "n_mine": len(mine),
            "n_theirs": len(theirs),
            "only_mine": [list(map(str, t)) for t in extra][:20],
            "only_theirs": [list(map(str, t)) for t in sorted(theirs - mine)][:20],
        }
        sub = S[
            [(e, lp) in set(extra) for e, lp in zip(S.entry_id, S.st_id.astype(str))]
        ]
        R["cmp_analysis_s18"]["only_mine_rows"] = (
            sub[["entry_id", "loop", "st_id", "tz_id"] + ["jar_" + a for a in ATOMS]]
            .astype(str)
            .values.tolist()
        )
except Exception as ex:  # noqa: BLE001
    R["cmp_analysis_s18_error"] = repr(ex)

(OUT / "results.json").write_text(json.dumps(R, indent=1, default=str))
rb.drop(columns=["row"]).to_parquet(OUT / "rb_lists.parquet")
S.to_parquet(OUT / "s18_jar_lists.parquet")
log(f"wrote {OUT / 'results.json'}")
sys.exit(0)

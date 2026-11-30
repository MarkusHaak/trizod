#!/usr/bin/env python3
"""Adversarial verifier #2 for the rBMRB-vs-TriZOD LACS comparison.

Independent recomputation from RAW inputs only:
  * rBMRB JSON (lacs_v1/v2, noref_v1, panav_v1) -- JSON only, never the pickle;
  * TriZOD v0.4.1 release parquet (dataset + shifts);
  * the 2026-11-11 NMR-STAR snapshot (text scan for saveframe order / IDs);
  * data/external/panav_offsets.json (BMRB panav.jar run).
It does NOT import analyse_lacs.py or read the match/ foundation parquet,
except a final optional cross-check of the list mapping.

Mapping rBMRB 'bmrNNNNN_k' -> TriZOD st_id: k-th saveframe of category
assigned_chemical_shifts in file order -> its _Assigned_chem_shift_list.ID.
The mapping is VALIDATED by exact equality of deposited CA/N values
(rBMRB noref vs TriZOD val_ppm) with a per-list sequence register shift.

Run (worktree root):
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_lacs_2.py
Output: data/interim/rbmrb-compare-2026-11-27/verify_lacs_2/{results.json,lists.parquet,log}
"""

from __future__ import annotations

import os
import collections
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import pyarrow.parquet as pq
from scipy import stats as sst

from trizod.offsets import lacs_off_ppm_col, total_off_ppm_col

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
RAW = ROOT / "data/raw/bmrb_entries_2026-11-11"
PANAV_JAR = ROOT / "data/external/panav_offsets.json"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_lacs_2"
OUT.mkdir(parents=True, exist_ok=True)
MS_TABLE = ROOT / "data/interim/rbmrb-compare-2026-11-27/makeshift_src/rc_n_prev.csv"
ATOMS = ["CA", "CB", "C", "N", "H"]
DEADBAND = {"CA": 0.10, "CB": 0.10, "C": 0.10, "N": 0.70, "H": 0.12}
T0 = time.time()
R: dict = {}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ stats
def pstats(rb, tz, win=None):
    rb = np.asarray(rb, float)
    tz = np.asarray(tz, float)
    m = np.isfinite(rb) & np.isfinite(tz)
    rb, tz = rb[m], tz[m]
    out = {"n": int(m.sum())}
    if out["n"] < 3:
        return out
    d = rb - tz
    out.update(
        pearson=float(np.corrcoef(rb, tz)[0, 1]),
        spearman=float(sst.spearmanr(rb, tz).statistic),
        median_d=float(np.median(d)),
        mean_d=float(d.mean()),
        sd_d=float(d.std(ddof=1)),
        mad_d=float(np.median(np.abs(d - np.median(d)))),
        frac_within_0p25=float(np.mean(np.abs(d) <= 0.25)),
        frac_within_0p10=float(np.mean(np.abs(d) <= 0.10)),
        n_both_zero=int(np.sum((rb == 0) & (tz == 0))),
        n_rb_zero=int(np.sum(rb == 0)),
        n_tz_zero=int(np.sum(tz == 0)),
    )
    # Deming (orthogonal, lambda=1) slope tz -> rb
    sx, sy = np.var(tz, ddof=1), np.var(rb, ddof=1)
    sxy = np.cov(tz, rb)[0, 1]
    out["deming_slope"] = float(
        (sy - sx + np.sqrt((sy - sx) ** 2 + 4 * sxy**2)) / (2 * sxy)
    )
    if win is not None:
        w = (np.abs(rb) <= win) & (np.abs(tz) <= win)
        out[f"pearson_within_{win}"] = float(np.corrcoef(rb[w], tz[w])[0, 1])
        out[f"n_within_{win}"] = int(w.sum())
    return out


# ------------------------------------------------------------------ rBMRB
def load_rb(name, want_values=False):
    log("loading", name)
    d = json.load(open(RB / f"bmrb_cs_data_withoffset_{name}.json"))
    cols = list(d.keys())
    rows = {}
    for ix, eid in d["entry_ID"].items():
        r = {"seq": d["sequence"][ix]}
        if "offset" in d:
            r["offset"] = d["offset"][ix]
        if want_values:
            for a in ATOMS:
                r[a] = d[a][ix]
                r[a + "_mask"] = d[a + "_mask"][ix]
            if "reref_mask" in d:
                r["reref_mask"] = d["reref_mask"].get(ix)
        rows[eid] = r
    del d
    gc.collect()
    return rows, cols


lacs2, cols2 = load_rb("lacs_v2", want_values=True)
lacs1, _ = load_rb("lacs_v1")
noref, colsn = load_rb("noref_v1", want_values=True)
R["rb_counts"] = {"lacs_v2": len(lacs2), "lacs_v1": len(lacs1), "noref_v1": len(noref)}
R["rb_columns"] = {"lacs_v2": cols2, "noref_v1": colsn}
log(R["rb_counts"])

# ---- sign check on rBMRB: lacs_v2 value - noref value == offset[A]
sc = {a: [] for a in ATOMS}
for eid, r2 in lacs2.items():
    rn = noref.get(eid)
    if rn is None:
        continue
    off = r2["offset"] or {}
    for a in ATOMS:
        if a not in off:
            continue
        v2, vn = r2[a], rn[a]
        diffs = [x - y for x, y in zip(v2, vn) if x is not None and y is not None]
        if diffs:
            sc[a].append(np.max(np.abs(np.asarray(diffs) - off[a])))
R["rb_sign_check_max_abs(lacs - noref - offset)"] = {
    a: float(np.max(v)) if v else None for a, v in sc.items()
}
log("rb sign check", R["rb_sign_check_max_abs(lacs - noref - offset)"])

# noref mask semantics: values present but mask False?
mstat = collections.Counter()
for r in noref.values():
    for a in ATOMS:
        for v, m in zip(r[a], r[a + "_mask"]):
            mstat[(a, v is not None, bool(m))] += 1
R["noref_value_vs_mask_counts"] = {
    f"{k[0]}|val={k[1]}|mask={k[2]}": v for k, v in mstat.items()
}


# ------------------------------------------------------------------ NMR-STAR scan
def scan_star(path: Path):
    """Return list of frames in file order: dict(cat, id, n_acs_loops)."""
    frames, cur, semi = [], None, False
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith(";"):
                semi = not semi
                continue
            if semi:
                continue
            s = line.strip()
            if s.startswith("save_"):
                if s == "save_":
                    cur = None
                else:
                    cur = {"cat": None, "id": None, "acs": 0, "name": s[5:]}
                    frames.append(cur)
                continue
            if cur is None:
                continue
            if s.startswith("_Assigned_chem_shift_list.Sf_category"):
                cur["cat"] = s.split()[1].strip("'\"")
            elif s.startswith("_Assigned_chem_shift_list.ID"):
                p = s.split()
                if len(p) > 1:
                    cur["id"] = p[1].strip("'\"")
            elif (
                s.startswith("_Atom_chem_shift.ID")
                and s.split()[0] == "_Atom_chem_shift.ID"
            ):
                cur["acs"] += 1
    return frames


entries = sorted({e.split("_")[0][3:] for e in noref})
log("scanning", len(entries), "NMR-STAR files")
acs_frames, loop_st = {}, {}
missing_files = 0
for e in entries + []:
    p = RAW / f"bmr{e}" / f"bmr{e}_3.str"
    if not p.exists():
        missing_files += 1
        continue
    fr = scan_star(p)
    acs_frames[e] = [f["id"] for f in fr if f["cat"] == "assigned_chemical_shifts"]
    loop_st[e] = [f["id"] for f in fr for _ in range(f["acs"])]
R["star_scan"] = {"entries": len(entries), "missing_files": missing_files}
log(R["star_scan"])

# ------------------------------------------------------------------ TriZOD
dcols = [
    "id",
    "entry_id",
    "st_id",
    "entity_assem_id",
    "entity_id",
    "sequence",
    "gscores",
    "total_bbshifts",
    "physical_state",
    "n_entities",
]
dcols += [lacs_off_ppm_col(a) for a in ATOMS] + [total_off_ppm_col(a) for a in ATOMS]
tzd = pq.read_table(REL / "trizod_dataset.parquet", columns=dcols).to_pandas()
tzd["entry_id"] = tzd["entry_id"].astype(str)
tzd["st_id"] = tzd["st_id"].astype(str)
tzd["mean_g"] = [
    np.nanmean(np.asarray(g, float)) if g is not None and len(g) else np.nan
    for g in tzd["gscores"]
]
by_list = {k: g for k, g in tzd.groupby(["entry_id", "st_id"])}
log("TriZOD chains", len(tzd), "lists", len(by_list))

# candidate chains per rBMRB list
cand = {}
stat_map = collections.Counter()
for eid in noref:
    e, k = eid[3:].split("_")
    k = int(k)
    fr = acs_frames.get(e)
    if fr is None:
        stat_map["no_file"] += 1
        continue
    if k > len(fr):
        stat_map["k_out_of_range"] += 1
        continue
    st = fr[k - 1]
    g = by_list.get((e, str(st)))
    if g is None:
        stat_map["no_trizod_chain"] += 1
        continue
    stat_map["has_candidates"] += 1
    cand[eid] = (st, list(g["id"]))
R["map_status_noref_lists"] = dict(stat_map)
log(R["map_status_noref_lists"])

# value validation with deposited CA and N
need_ids = sorted({i for _, ids in cand.values() for i in ids})
log("reading shifts for", len(need_ids), "chains")
dset = pds.dataset(REL / "trizod_shifts.parquet")
flt = pds.field("atom_id").isin(["CA", "N"]) & pds.field("id").isin(need_ids)
sh = dset.to_table(
    columns=[
        "id",
        "seq_id",
        "atom_id",
        "val_ppm",
        "val_corrected_ppm",
        "offset_applied_ppm",
    ],
    filter=flt,
).to_pandas()
log("shift rows", len(sh))
# TriZOD sign check
dd = sh.dropna(subset=["val_corrected_ppm"])
R["tz_sign_check_max_abs(val - corr - applied)"] = float(
    np.max(np.abs(dd.val_ppm - dd.val_corrected_ppm - dd.offset_applied_ppm))
)
tot = tzd.set_index("id")
for a in ["CA", "N"]:
    x = dd[dd.atom_id == a]
    t = tot.loc[x["id"], total_off_ppm_col(a)].to_numpy()
    R[f"tz_offset_applied_eq_total_off_{a}_frac"] = float(
        np.mean(np.isclose(x.offset_applied_ppm.to_numpy(), t, atol=1e-6))
    )
shd = {}
for (cid, a), g in sh.groupby(["id", "atom_id"]):
    shd[(cid, a)] = dict(zip(g.seq_id.to_numpy(), g.val_ppm.to_numpy()))
del sh, dd
gc.collect()


def match_score(eid, cid):
    """Best register shift s (tz_seq_id = rb_idx+1+s) and #exact CA/N value matches."""
    r = noref[eid]
    diffs = collections.Counter()
    tot_vals = 0
    for a in ["CA", "N"]:
        tzv = shd.get((cid, a), {})
        inv = collections.defaultdict(list)
        for sid, v in tzv.items():
            inv[round(v, 3)].append(sid)
        for i, v in enumerate(r[a]):
            if v is None:
                continue
            tot_vals += 1
            for sid in inv.get(round(v, 3), []):
                diffs[sid - (i + 1)] += 1
    if not diffs:
        return 0, None, tot_vals
    s, n = diffs.most_common(1)[0]
    return n, s, tot_vals


rows = []
for eid, (st, ids) in cand.items():
    best = None
    for cid in ids:
        n, s, tv = match_score(eid, cid)
        if best is None or n > best[1]:
            best = (cid, n, s, tv)
    g = by_list[(eid[3:].split("_")[0], str(st))]
    lacs_spread = {
        a: float(g[lacs_off_ppm_col(a)].max() - g[lacs_off_ppm_col(a)].min())
        for a in ATOMS
    }
    rows.append(
        {
            "entry_ID": eid,
            "st_id": st,
            "chain": best[0],
            "n_cand": len(ids),
            "n_match": best[1],
            "shift": best[2],
            "n_rb_vals": best[3],
            "frac_match": best[1] / best[3] if best[3] else np.nan,
            "max_lacs_spread_across_cands": max(lacs_spread.values()),
        }
    )
L = pd.DataFrame(rows)
L["validated"] = L["frac_match"] >= 0.8
R["mapping_validation"] = {
    "lists_with_candidates": int(len(L)),
    "validated_frac_match>=0.8": int(L.validated.sum()),
    "frac_match_quantiles": [
        float(q) for q in L.frac_match.quantile([0.01, 0.05, 0.5]).to_numpy()
    ],
    "n_multi_candidate_lists": int((L.n_cand > 1).sum()),
    "n_multi_cand_with_lacs_spread>0.005": int(
        ((L.n_cand > 1) & (L.max_lacs_spread_across_cands > 0.005)).sum()
    ),
    "nonzero_register_shift": int((L["shift"].fillna(0) != 0).sum()),
}
log(R["mapping_validation"])

# attach offsets
tzi = tzd.set_index("id")
for a in ATOMS:
    L[f"tz_{a}"] = tzi.loc[L.chain, lacs_off_ppm_col(a)].astype(float).to_numpy()
    L[f"tztot_{a}"] = tzi.loc[L.chain, total_off_ppm_col(a)].astype(float).to_numpy()


def rb_sub(dct, eid, a):
    """rBMRB offset in TriZOD (subtract) convention; NaN if not fitted."""
    r = dct.get(eid)
    if (
        r is None
        or not r.get("offset")
        or a not in r["offset"]
        or r["offset"][a] is None
    ):
        return np.nan
    return -float(r["offset"][a])


for a in ATOMS:
    L[f"rb2_{a}"] = [rb_sub(lacs2, e, a) for e in L.entry_ID]
    L[f"rb1_{a}"] = [rb_sub(lacs1, e, a) for e in L.entry_ID]
L["in_v2"] = L.entry_ID.isin(lacs2.keys())
L["in_v1"] = L.entry_ID.isin(lacs1.keys())
L["mean_g"] = tzi.loc[L.chain, "mean_g"].to_numpy()

# ------------------------------------------------------------------ headline comparison
V = L[L.in_v2 & L.validated]
R["n_v2_validated_lists"] = int(len(V))
R["n_v2_lists_total"] = len(lacs2)
R["n_v2_lists_with_candidates"] = int(L.in_v2.sum())
comp = {}
for a in ATOMS:
    win = 6.0 if a == "N" else (1.0 if a == "H" else 4.0)
    rb, tz = V[f"rb2_{a}"].to_numpy(), V[f"tz_{a}"].to_numpy()
    nz = (rb != 0) & (tz != 0)
    comp[a] = {
        "all": pstats(rb, tz, win),
        "both_nonzero": pstats(rb[nz], tz[nz], win),
        "rb_nonzero_only": pstats(rb[rb != 0], tz[rb != 0], win),
        "tz_nonzero_only": pstats(rb[tz != 0], tz[tz != 0], win),
        "neither_zero_by_default_excl_both_zero": pstats(
            rb[~((rb == 0) & (tz == 0))], tz[~((rb == 0) & (tz == 0))], win
        ),
    }
    # TriZOD with makeshift dead band applied (apples-to-apples decision)
    tzdb = np.where(np.abs(tz) <= DEADBAND[a], 0.0, tz)
    comp[a]["tz_with_makeshift_deadband"] = pstats(rb, tzdb, win)
    # TriZOD total (LACS+POTENCI) vs rBMRB LACS
    comp[a]["rb_vs_tz_total"] = pstats(rb, V[f"tztot_{a}"].to_numpy(), win)
R["comparison_v2_validated"] = comp
for a in ATOMS:
    c = comp[a]["all"]
    log(a, {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})

# ------------------------------------------------------------------ lacs-6
v = V[np.isfinite(V.rb2_N)]
add = -v.rb2_N
R["lacs6"] = {
    "n_v2_with_N_fit_validated": int(len(v)),
    "n_nonzero": int((add != 0).sum()),
    "n_raised(add>0)": int((add > 0).sum()),
    "median_add_raised": float(np.median(add[add > 0])),
    "median_tz_lacs_off_N_raised": float(np.median(v.tz_N[add > 0])),
}
alladd = np.array(
    [r["offset"]["N"] for r in lacs2.values() if r["offset"] and "N" in r["offset"]]
)
R["lacs6"]["all_v2_N_fit_add_mean"] = float(alladd.mean())
R["lacs6"]["all_v2_N_fit_add_sd"] = float(alladd.std(ddof=1))
R["lacs6"]["all_v2_N_fit_n"] = int(len(alladd))
log("lacs6", R["lacs6"])

# ------------------------------------------------------------------ N table constant
ms = pd.read_csv(MS_TABLE, comment="#")
three = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
ms_corr = {
    three[r]: float(v) - float(ms.loc[ms.prev_residue == "GLY", "N_ala"].iloc[0])
    for r, v in zip(ms.prev_residue, ms.N_ala)
}
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trizod.lacs import lacs as TL  # noqa: E402

tz_corr = {aa: TL._NCORR[aa][1] for aa in TL._NCORR}
tdiff = {aa: round(ms_corr[aa] - tz_corr[aa], 6) for aa in tz_corr}
R["n_table_diff_ms_minus_tz(per prev aa)"] = tdiff
log("table diff unique:", sorted(set(tdiff.values())))


# ------------------------------------------------------------------ same-input reruns
def arr(lst):
    return np.array([np.nan if x is None else float(x) for x in lst])


ORIG_NCORR = dict(TL._NCORR)
MS_NCORR = {aa: (0.0, ms_corr[aa]) for aa in ORIG_NCORR}
rer = []
todo = [e for e in V.entry_ID if e in lacs1]
log("same-input reruns on", len(todo), "lists")
for i, eid in enumerate(todo):
    r = noref[eid]
    seq = r["seq"]
    n = len(seq)
    sn = np.arange(1, n + 1)
    obs = {}
    for a in ATOMS:
        x = arr(r[a])
        m = np.asarray(r[a + "_mask"], bool)
        x[~m] = np.nan
        obs[a] = x
    row = {"entry_ID": eid}
    try:
        TL._NCORR = ORIG_NCORR
        o = TL.compute_lacs_offsets(seq, sn, obs)
        for a in ATOMS:
            row[f"tzalg_{a}"] = np.nan if o[a] is None else o[a]
        for a in ["CA", "CB"]:
            v0 = TL._compute_13c_offset(
                seq,
                sn,
                obs["CA"],
                obs["CB"],
                obs[a],
                TL._RC_CA if a == "CA" else TL._RC_CB,
                two_line_threshold=0.0,
            )
            row[f"tzalg_split0_{a}"] = np.nan if v0 is None else v0
        TL._NCORR = MS_NCORR
        for a in ["N", "H"]:
            v0 = TL._compute_n_offset(seq, sn, obs["CA"], obs["CB"], obs[a], a)
            row[f"tzalg_mstable_{a}"] = np.nan if v0 is None else v0
    finally:
        TL._NCORR = ORIG_NCORR
    rer.append(row)
    if (i + 1) % 1000 == 0:
        log(f"  {i + 1}/{len(todo)}")
RR = pd.DataFrame(rer)
VR = V.merge(RR, on="entry_ID", how="inner")
same = {}
for a in ATOMS:
    rb = VR[f"rb1_{a}"].to_numpy()
    ent = {
        "input_effect: tz_release vs tzalg(rb input)": pstats(
            VR[f"tz_{a}"], VR[f"tzalg_{a}"]
        ),
        "rb vs tzalg(rb input), all": pstats(rb, VR[f"tzalg_{a}"]),
        "rb vs tzalg(rb input), rb nonzero": pstats(
            rb[rb != 0], VR[f"tzalg_{a}"].to_numpy()[rb != 0]
        ),
    }
    tzdb = VR[f"tzalg_{a}"].to_numpy()
    tzdb = np.where(np.abs(tzdb) <= DEADBAND[a], 0.0, tzdb)
    ent["rb vs tzalg+makeshift deadband"] = pstats(rb, tzdb)
    if a in ("CA", "CB"):
        x = VR[f"tzalg_split0_{a}"].to_numpy()
        ent["rb vs tzalg_split0, rb nonzero"] = pstats(rb[rb != 0], x[rb != 0])
        ent["tzalg_split0 - tzalg (pure algorithm effect)"] = pstats(
            x, VR[f"tzalg_{a}"]
        )
    if a in ("N", "H"):
        x = VR[f"tzalg_mstable_{a}"].to_numpy()
        ent["rb vs tzalg_mstable, all"] = pstats(rb, x)
        ent["rb vs tzalg_mstable, rb nonzero"] = pstats(rb[rb != 0], x[rb != 0])
        xdb = np.where(np.abs(x) <= DEADBAND[a], 0.0, x)
        ent["rb vs tzalg_mstable+deadband, all"] = pstats(rb, xdb)
        ent["tzalg_mstable - tzalg (pure table effect)"] = pstats(x, VR[f"tzalg_{a}"])
    same[a] = ent
R["same_input"] = same
for a in ATOMS:
    for k, v in same[a].items():
        log(
            a,
            k,
            {
                kk: round(vv, 3) if isinstance(vv, float) else vv
                for kk, vv in v.items()
                if kk
                in (
                    "n",
                    "pearson",
                    "median_d",
                    "mad_d",
                    "frac_within_0p25",
                    "frac_within_0p10",
                )
            },
        )

# ------------------------------------------------------------------ PANAV triangulation
log("panav jar")
pj = json.load(open(PANAV_JAR))
jar = {}
amb = 0
for e, v in pj.items():
    if not v or e not in loop_st:
        continue
    loops = loop_st[e]
    for idx, sl in v["shift_lists"].items():
        i = int(idx)
        if i >= len(loops) or loops[i] is None:
            continue
        key = (e, str(loops[i]))
        if key in jar:
            amb += 1
            jar[key] = None
            continue
        p = sl["offsets"].get("N")
        jar[key] = None if p is None else -float(p)
R["panav_jar_ambiguous_keys"] = amb
del pj
log("panav makeshift (panav_v1)")
d = json.load(open(RB / "bmrb_cs_data_withoffset_panav_v1.json"))
pms = {}
for ix, eid in d["entry_ID"].items():
    o = d["offset"][ix] if "offset" in d else None
    pms[eid] = np.nan if (not o or o.get("N") is None) else -float(o["N"])
del d
gc.collect()
W = L[L.in_v1 & L.validated].copy()
W["e"] = W.entry_ID.str[3:].str.split("_").str[0]
W["jarN"] = [jar.get((e, str(s))) for e, s in zip(W.e, W.st_id)]
W["jarN"] = W["jarN"].astype(float)
W["pmsN"] = [pms.get(e, np.nan) for e in W.entry_ID]
tri = {}
for ref in ["jarN", "pmsN"]:
    for meth in ["tz_N", "rb1_N"]:
        x, y = W[meth].to_numpy(), W[ref].to_numpy()
        m = np.isfinite(x) & np.isfinite(y) & (np.abs(x) <= 6) & (np.abs(y) <= 6)
        # exclude unfitted TriZOD zeros / rb not fitted consistently: require method fitted
        tri[f"{meth}_minus_{ref}_window6"] = pstats(x[m], y[m])
        m2 = m & (x != 0)
        tri[f"{meth}_minus_{ref}_window6_method_nonzero"] = pstats(x[m2], y[m2])
R["panav_triangulation_N"] = tri
for k, v in tri.items():
    log(
        k,
        {
            kk: round(vv, 3) if isinstance(vv, float) else vv
            for kk, vv in v.items()
            if kk in ("n", "pearson", "median_d")
        },
    )
# lacs-6 panav.jar for raised lists
v6 = W[W.in_v2 & np.isfinite(W.rb2_N) & (W.rb2_N < 0)]
m = np.isfinite(v6.jarN)
R["lacs6"]["raised_lists_with_jar_n"] = int(m.sum())
R["lacs6"]["median_jar_N_tzconv_raised"] = float(np.median(v6.jarN[m]))
R["lacs6"]["median_tz_N_same_lists"] = float(np.median(v6.tz_N[m]))

# ------------------------------------------------------------------ disorder split
dis = {}
for a in ["CA", "C", "N"]:
    for lab, sel in [("disordered", W.mean_g >= 0.35), ("rest", W.mean_g < 0.35)]:
        dis[f"{a}_{lab}"] = pstats(W.loc[sel, f"rb1_{a}"], W.loc[sel, f"tz_{a}"])
R["by_disorder_v1"] = dis

# ------------------------------------------------------------------ write
L.to_parquet(OUT / "lists.parquet")
RR.to_parquet(OUT / "reruns.parquet")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


(OUT / "results.json").write_text(json.dumps(clean(R), indent=1))
log("done ->", OUT / "results.json")

"""Independent verifier #1 of the deposited-shift parity claims (TriZOD vs rBMRB).

Starts from raw inputs only:
  - rBMRB JSON (noref_v1, lacs_v1, panav_v1)
  - TriZOD v0.4.1 trizod_dataset.parquet + trizod_shifts.parquet
  - BMRB snapshot 2026-11-11 NMR-STAR files (text scan for the list map; pynmrstar
    for the per-cell re-read of non-exact lists)
  - makeshift 0.2.0 bmrb_stats.csv (data only)

Does NOT import analyse_deposited.py / build_match.py or read match/*.parquet, except
the final optional comparison with deposited/results.json.

Run: uv run --with pyarrow --with scipy python scripts/rbmrb/verify_deposited_1.py
Out: data/interim/rbmrb-compare-2026-11-27/verify_deposited_1/
"""

from __future__ import annotations

import os
import collections
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
STATS = ROOT / "data/interim/rbmrb-compare-2026-11-27/makeshift_src/bmrb_stats.csv"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_deposited_1"
OUT.mkdir(parents=True, exist_ok=True)

ATOMS5 = ["H", "N", "CA", "CB", "C"]
EXACT = 1e-6
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- rBMRB
def load_rb(name, atoms, extra=()):
    d = json.load(open(RB / f"bmrb_cs_data_withoffset_{name}.json"))
    out = {}
    for r, eid in d["entry_ID"].items():
        rec = {"seq": d["sequence"][r]}
        for a in atoms:
            rec[a] = np.array([np.nan if v is None else float(v) for v in d[a][r]])
        for e in extra:
            rec[e] = d[e][r]
        if eid in out:
            raise SystemExit(f"duplicate entry_ID {eid} in {name}")
        out[eid] = rec
    del d
    return out


log("loading rBMRB noref_v1")
noref = load_rb("noref_v1", ATOMS5)
log(f"noref lists: {len(noref)}")

# ----------------------------------------------------------------------------- snapshot list map
SF_RE = re.compile(r"^\s*_Assigned_chem_shift_list\.Sf_category\s+(\S+)")
ID_RE = re.compile(r"^\s*_Assigned_chem_shift_list\.ID\s+(\S+)")


def acs_ids(path: Path):
    """IDs of assigned_chemical_shifts saveframes in file order (text scan)."""
    ids = []
    in_acs = False
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if s.startswith("save_"):
            in_acs = False
            continue
        m = SF_RE.match(line)
        if m:
            in_acs = m.group(1) == "assigned_chemical_shifts"
            continue
        if in_acs:
            m = ID_RE.match(line)
            if m:
                ids.append(m.group(1))
                in_acs = False
    return ids


log("scanning snapshot for list maps")
key_st = {}
missing_entry = []
k_out_of_range = []
for key in noref:
    m = re.fullmatch(r"bmr(\d+)_(\d+)", key)
    eid, k = m.group(1), int(m.group(2))
    p = SNAP / f"bmr{eid}" / f"bmr{eid}_3.str"
    if not p.exists():
        missing_entry.append(key)
        continue
    ids = acs_ids(p)
    if k > len(ids):
        k_out_of_range.append(key)
        continue
    key_st[key] = (eid, ids[k - 1], k)
log(
    f"mapped {len(key_st)}; entries missing from snapshot: {len(missing_entry)} "
    f"({len(set(k.split('_')[0] for k in missing_entry))} entries); k out of range: {len(k_out_of_range)}"
)

# ----------------------------------------------------------------------------- TriZOD chains
ds = pq.read_table(
    REL / "trizod_dataset.parquet", columns=["id", "entry_id", "st_id", "sequence"]
).to_pandas()
by_prefix = collections.defaultdict(list)
for i, e, s, seq in ds.itertuples(index=False):
    by_prefix[(e, s)].append((i, seq))

key_chains = {}
no_chain = []
prefix_but_seqdiff = []
for key, (eid, st, k) in key_st.items():
    cands = by_prefix.get((eid, st), [])
    same = [i for i, seq in cands if seq == noref[key]["seq"]]
    if same:
        key_chains[key] = sorted(same)
    elif cands:
        prefix_but_seqdiff.append(key)
    else:
        no_chain.append(key)
log(
    f"matched lists: {len(key_chains)}; prefix present but no identical sequence: {len(prefix_but_seqdiff)}; "
    f"no chain at prefix: {len(no_chain)}"
)
chain_key = {c: k for k, cs in key_chains.items() for c in cs}

# ----------------------------------------------------------------------------- TriZOD shifts
log("reading TriZOD shifts")
want_atoms = ATOMS5 + ["HA", "HA2", "HA3"]
tab = pq.read_table(
    REL / "trizod_shifts.parquet",
    columns=["id", "seq_id", "comp_id", "atom_id", "val_ppm"],
    filters=[("atom_id", "in", want_atoms)],
)
tab = tab.filter(pc.is_in(tab["id"], value_set=pa.array(sorted(chain_key))))
sh = tab.to_pandas()
del tab
sh["atom"] = sh["atom_id"].replace({"HA2": "HA", "HA3": "HA"})
sh["key"] = sh["id"].map(chain_key)
log(f"shift rows: {len(sh)}")
# per-chain mean, then mean over the list's chains (the analysis' tz_listmean)
chain_mean = sh.groupby(["key", "id", "seq_id", "atom"], sort=False).agg(
    v=("val_ppm", "mean"), comp=("comp_id", "first")
)
chain_mean = chain_mean.reset_index()
tz_lm = (
    chain_mean.groupby(["key", "seq_id", "atom"], sort=False)
    .agg(tz=("v", "mean"), comp=("comp", "first"), nchain=("v", "size"))
    .reset_index()
)
# pooled mean over all rows of the list's chains (closest to makeshift rule)
tz_pool = (
    sh.groupby(["key", "seq_id", "atom"], sort=False)["val_ppm"]
    .mean()
    .rename("tz_pool")
    .reset_index()
)
# representative chain = first chain id (sorted)
rep = {k: cs[0] for k, cs in key_chains.items()}
cm_rep = chain_mean[chain_mean["id"] == chain_mean["key"].map(rep)][
    ["key", "seq_id", "atom", "v"]
]
cm_rep = cm_rep.rename(columns={"v": "tz_rep"})
tz = tz_lm.merge(tz_pool, on=["key", "seq_id", "atom"], how="left").merge(
    cm_rep, on=["key", "seq_id", "atom"], how="left"
)


# ----------------------------------------------------------------------------- rBMRB long
def rb_long(src, atoms, keys):
    rows = []
    for key in keys:
        rec = src.get(key)
        if rec is None:
            continue
        for a in atoms:
            arr = rec[a]
            idx = np.nonzero(~np.isnan(arr))[0]
            for i in idx:
                rows.append((key, int(i) + 1, a, float(arr[i])))
    return pd.DataFrame(rows, columns=["key", "seq_id", "atom", "rb"])


keys = sorted(key_chains)
rb5 = rb_long(noref, ATOMS5, keys)
m5 = rb5.merge(tz[tz["atom"].isin(ATOMS5)], on=["key", "seq_id", "atom"], how="outer")
m5["d"] = (m5["rb"] - m5["tz"]).abs()


def tally(m, col="tz"):
    both = m["rb"].notna() & m[col].notna()
    d = (m["rb"] - m[col]).abs()
    return {
        "both": int(both.sum()),
        "exact": int((both & (d < EXACT)).sum()),
        "mid_1e6_5e4": int((both & (d >= EXACT) & (d < 5e-4)).sum()),
        "ge_5e4": int((both & (d >= 5e-4)).sum()),
        "rb_only": int((m["rb"].notna() & m[col].isna()).sum()),
        "tz_only": int((m["rb"].isna() & m[col].notna()).sum()),
    }


res = {
    "n_noref": len(noref),
    "n_mapped": len(key_st),
    "n_missing_entry_lists": len(missing_entry),
    "missing_entries": sorted(set(k.split("_")[0] for k in missing_entry)),
    "n_matched": len(key_chains),
    "n_prefix_seqdiff": len(prefix_but_seqdiff),
    "n_no_chain": len(no_chain),
}
res["totals_5atoms_listmean"] = tally(m5)
res["totals_5atoms_pool"] = tally(m5, "tz_pool")
res["totals_5atoms_repchain"] = tally(m5, "tz_rep")
res["per_atom_listmean"] = {}
for a in ATOMS5:
    t = tally(m5[m5["atom"] == a])
    t["pct_exact"] = round(100 * t["exact"] / t["both"], 4)
    res["per_atom_listmean"][a] = t
log("totals", res["totals_5atoms_listmean"])
log("per atom", {a: v["pct_exact"] for a, v in res["per_atom_listmean"].items()})

# ----------------------------------------------------------------------------- 5-SD rule
stats = {}
with open(STATS) as f:
    for r in csv.DictReader(f):
        stats[(r["residue"].upper(), r["atom"].upper())] = (
            float(r["mean"]),
            float(r["std"]),
        )
res["stats_rows_N"] = sorted(r for r, a in stats if a == "N")
res["stats_has_PRO_N"] = ("PRO", "N") in stats
res["stats_has_PRO_H"] = ("PRO", "H") in stats


def five_sd(comp, atom, v):
    s = stats.get((str(comp).upper(), atom))
    if s is None:
        return True
    return abs(v - s[0]) > 5 * s[1]


m5["comp"] = m5["comp"]
has_tz = m5["tz"].notna()
m5["rule"] = False
m5.loc[has_tz, "rule"] = [
    five_sd(c, a, v)
    for c, a, v in zip(
        m5.loc[has_tz, "comp"], m5.loc[has_tz, "atom"], m5.loc[has_tz, "tz"]
    )
]
# also on rBMRB values
has_rb = m5["rb"].notna()
seqmap = {k: noref[k]["seq"] for k in keys}
one2three = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}
rb_comp = [
    one2three.get(seqmap[k][s - 1].upper(), "UNK")
    for k, s in zip(m5.loc[has_rb, "key"], m5.loc[has_rb, "seq_id"])
]
rb_rule = [
    five_sd(c, a, v)
    for c, a, v in zip(rb_comp, m5.loc[has_rb, "atom"], m5.loc[has_rb, "rb"])
]
res["rbmrb_noref_values_violating_rule"] = int(np.sum(rb_rule))
tzonly = m5["rb"].isna() & m5["tz"].notna()
res["rule_hits_on_tz"] = {
    a: int((m5["rule"] & (m5["atom"] == a)).sum()) for a in ATOMS5
}
res["rule_hits_on_tz_total"] = int(m5["rule"].sum())
res["rule_hits_where_rb_has_value"] = int((m5["rule"] & m5["rb"].notna()).sum())
res["tz_only_total"] = int(tzonly.sum())
res["tz_only_and_rule"] = int((tzonly & m5["rule"]).sum())
res["tz_only_not_rule"] = int((tzonly & ~m5["rule"]).sum())
pro_n_rule = m5["rule"] & (m5["comp"] == "PRO") & (m5["atom"] == "N")
pro_h_rule = m5["rule"] & (m5["comp"] == "PRO") & (m5["atom"] == "H")
res["rule_breakdown"] = {
    "PRO_N": int(pro_n_rule.sum()),
    "PRO_H": int(pro_h_rule.sum()),
    "true_outlier": int((m5["rule"] & ~pro_n_rule & ~pro_h_rule).sum()),
    "n_lists": int(m5.loc[m5["rule"], "key"].nunique()),
}
log(
    "5SD",
    res["rule_hits_on_tz"],
    "tz_only",
    res["tz_only_total"],
    "tz_only&rule",
    res["tz_only_and_rule"],
    "rule&rb",
    res["rule_hits_where_rb_has_value"],
    "rb violating",
    res["rbmrb_noref_values_violating_rule"],
)

# ----------------------------------------------------------------------------- PANAV + LACS
log("loading panav_v1")
panav = load_rb("panav_v1", ATOMS5 + ["HA"], extra=("offset", "HA_flag"))
off_keysets = collections.Counter(
    tuple(sorted((r["offset"] or {}).keys())) for r in panav.values()
)
res["panav_offset_keysets"] = {"|".join(k): v for k, v in off_keysets.items()}
res["n_panav"] = len(panav)
# PANAV raw = panav - offset[a]
pv_rows = []
for key in keys:
    r = panav.get(key)
    if r is None:
        continue
    off = r["offset"] or {}
    for a in ATOMS5:
        o = off.get(a)
        o = 0.0 if o is None else float(o)
        arr = r[a] - o
        for i in np.nonzero(~np.isnan(arr))[0]:
            pv_rows.append((key, int(i) + 1, a, float(arr[i])))
pv = pd.DataFrame(pv_rows, columns=["key", "seq_id", "atom", "pv_raw"])
x = m5.merge(pv, on=["key", "seq_id", "atom"], how="left")
sel = x["rb"].isna() & x["pv_raw"].notna() & x["tz"].notna()
res["panav_crosscheck"] = {
    "noref_null_panav_present_tz_present": int(sel.sum()),
    "equal_tz_1e6": int((sel & ((x["pv_raw"] - x["tz"]).abs() < EXACT)).sum()),
    "equal_tz_1e4": int((sel & ((x["pv_raw"] - x["tz"]).abs() < 1e-4)).sum()),
    "flagged_by_rule": int((sel & x["rule"]).sum()),
}
log("panav crosscheck", res["panav_crosscheck"])

# HA
ha_rows = []
ha_flag = {}
for key in keys:
    r = panav.get(key)
    if r is None:
        continue
    arr = r["HA"]
    fl = r["HA_flag"]
    for i in range(len(arr)):
        if fl[i]:
            ha_flag[(key, i + 1)] = True
        if not np.isnan(arr[i]):
            ha_rows.append((key, i + 1, "HA", float(arr[i])))
rbha = pd.DataFrame(ha_rows, columns=["key", "seq_id", "atom", "rb"])
pkeys = {k for k in keys if k in panav}
tzha = tz[(tz["atom"] == "HA") & tz["key"].isin(pkeys)]
mha = rbha.merge(tzha, on=["key", "seq_id", "atom"], how="outer")
res["HA"] = tally(mha)
res["HA"]["n_lists"] = len(pkeys)
gly = mha["comp"] == "GLY"
res["HA_gly"] = tally(mha[gly])
mha["flag"] = [ha_flag.get((k, s), False) for k, s in zip(mha["key"], mha["seq_id"])]
tzo = mha["rb"].isna() & mha["tz"].notna()
res["HA_tz_only_flagged"] = int((tzo & mha["flag"]).sum())
res["HA_tz_only_unflagged"] = int((tzo & ~mha["flag"]).sum())
res["HA_flag_total_in_matched"] = int(sum(ha_flag.values()))
log(
    "HA",
    res["HA"],
    "gly",
    res["HA_gly"],
    "tz_only flagged",
    res["HA_tz_only_flagged"],
    "unflagged",
    res["HA_tz_only_unflagged"],
)

# Proline N counts
log("loading lacs_v1")
lacs = load_rb("lacs_v1", ATOMS5)


def count_pro(src, atom):
    n = 0
    nl = set()
    for key in keys:
        r = src.get(key)
        if r is None:
            continue
        seq = r["seq"]
        arr = r[atom]
        for i, ch in enumerate(seq):
            if ch.upper() == "P" and i < len(arr) and not np.isnan(arr[i]):
                n += 1
                nl.add(key)
    return n, len(nl)


tz_pro_n = tz[(tz["atom"] == "N") & (tz["comp"] == "PRO")]
tz_pro_h = tz[(tz["atom"] == "H") & (tz["comp"] == "PRO")]
res["proline"] = {
    "noref_N": count_pro(noref, "N"),
    "lacs_N": count_pro(lacs, "N"),
    "panav_N": count_pro(panav, "N"),
    "noref_H": count_pro(noref, "H"),
    "trizod_N": (len(tz_pro_n), int(tz_pro_n["key"].nunique())),
    "trizod_H": len(tz_pro_h),
    "lacs_any_pro_N_anywhere": sum(
        int(
            np.sum(
                [
                    (c.upper() == "P") and not np.isnan(r["N"][i])
                    for i, c in enumerate(r["seq"])
                ]
            )
        )
        for r in lacs.values()
    ),
    "noref_any_pro_N_anywhere": sum(
        int(
            np.sum(
                [
                    (c.upper() == "P") and not np.isnan(r["N"][i])
                    for i, c in enumerate(r["seq"])
                ]
            )
        )
        for r in noref.values()
    ),
}
log("proline", res["proline"])
del lacs

# ----------------------------------------------------------------------------- per-list + snapshot re-read
both = m5["rb"].notna() & m5["tz"].notna()
m5["cell"] = np.where(
    both & (m5["d"] < EXACT),
    "exact",
    np.where(both, "differ", np.where(m5["rb"].notna(), "rb_only", "tz_only")),
)
pl = m5.groupby("key")["cell"].value_counts().unstack(fill_value=0)
for c in ["exact", "differ", "rb_only", "tz_only"]:
    if c not in pl:
        pl[c] = 0
res["per_list"] = {
    "fully_exact": int(
        ((pl["differ"] == 0) & (pl["rb_only"] == 0) & (pl["tz_only"] == 0)).sum()
    ),
    "with_tz_only": int((pl["tz_only"] > 0).sum()),
    "with_differ": int((pl["differ"] > 0).sum()),
    "with_rb_only": int((pl["rb_only"] > 0).sum()),
    "lists_with_differ": sorted(pl.index[pl["differ"] > 0].tolist()),
    "lists_with_rb_only": sorted(pl.index[pl["rb_only"] > 0].tolist()),
}
log("per list", {k: v for k, v in res["per_list"].items() if not k.startswith("lists")})
log(
    "differ lists",
    res["per_list"]["lists_with_differ"],
    "rb_only lists",
    res["per_list"]["lists_with_rb_only"],
)

# re-read every list that has any non-exact cell (5 atoms) + HA differ/rb_only lists
mha["cell"] = np.where(
    mha["rb"].notna() & mha["tz"].notna() & ((mha["rb"] - mha["tz"]).abs() < EXACT),
    "exact",
    np.where(
        mha["rb"].notna() & mha["tz"].notna(),
        "differ",
        np.where(mha["rb"].notna(), "rb_only", "tz_only"),
    ),
)
bad5 = m5[m5["cell"] != "exact"]
badha = mha[mha["cell"] != "exact"]
reread = sorted(
    set(bad5["key"]) | set(badha["key"]) | set(res["per_list"]["lists_with_differ"])
)
log(f"re-reading {len(reread)} lists with pynmrstar")
import pynmrstar  # noqa: E402

snap = {}  # key -> {(seq, atom): [(val, assem, amb)]}
for n, key in enumerate(reread):
    eid, st, k = key_st[key]
    ent = pynmrstar.Entry.from_file(str(SNAP / f"bmr{eid}" / f"bmr{eid}_3.str"))
    frames = ent.get_saveframes_by_category("assigned_chemical_shifts")
    fr = frames[k - 1]
    assert str(fr.get_tag("ID")[0]) == st, (key, st)
    lp = fr.get_loop("_Atom_chem_shift")
    cols = lp.get_tag(
        ["Seq_ID", "Atom_ID", "Val", "Entity_assembly_ID", "Ambiguity_code", "Comp_ID"]
    )
    dd = collections.defaultdict(list)
    for s, a, v, ea, amb, comp in cols:
        a2 = {"HA2": "HA", "HA3": "HA"}.get(a, a)
        if a2 not in ("H", "N", "CA", "CB", "C", "HA"):
            continue
        try:
            dd[(int(s), a2)].append((float(v), ea, amb))
        except ValueError:
            continue
    snap[key] = dd
    if n % 200 == 0:
        log(f"  {n}/{len(reread)}")

# list-level reproduction: fraction of rBMRB noref values equal to snapshot all-row mean
repro = {}
for key in reread:
    dd = snap[key]
    sub = m5[(m5["key"] == key) & m5["rb"].notna()]
    ok = sum(
        1
        for s, a, v in zip(sub["seq_id"], sub["atom"], sub["rb"])
        if (s, a) in dd and abs(np.mean([t[0] for t in dd[(s, a)]]) - v) < EXACT
    )
    repro[key] = ok / max(len(sub), 1)
drift = sorted(k for k, f in repro.items() if f < 0.95)
res["snapshot_repro_lt95"] = {k: round(repro[k], 4) for k in drift}
log("lists where snapshot reproduces <95% of rBMRB:", res["snapshot_repro_lt95"])

key_assems = {k: {c.split("_")[2] for c in cs} for k, cs in key_chains.items()}


def classify(row, is_ha=False):
    key, s, a = row.key, int(row.seq_id), row.atom
    if key in drift:
        return "drift"
    rows = snap[key].get((s, a), [])
    smean = np.mean([t[0] for t in rows]) if rows else np.nan
    assems = {t[1] for t in rows}
    if row.cell == "tz_only":
        if is_ha:
            return (
                "panav_flag" if ha_flag.get((key, s), False) else "unexplained_tz_only"
            )
        if row.rule:
            # the rule on the snapshot all-row mean should flag too
            return (
                "rbmrb_5sd_mask"
                if five_sd(row.comp, a, smean)
                else "rule_on_tz_not_on_snap"
            )
        return "unexplained_tz_only"
    if row.cell == "differ":
        if abs(smean - row.rb) < EXACT and len(rows) > 1 and len(assems) > 1:
            return "multi_value_atom_multiassembly"
        if abs(smean - row.rb) < EXACT and len(rows) > 1:
            return "multi_value_atom_same_assembly"
        return "unexplained_differ"
    if row.cell == "rb_only":
        if rows and abs(smean - row.rb) < EXACT and not (assems & key_assems[key]):
            return "rows_only_on_non_trizod_assembly"
        return "unexplained_rb_only"
    return "?"


bad5 = bad5.copy()
bad5["cause"] = [classify(r) for r in bad5.itertuples()]
badha = badha.copy()
badha["cause"] = [classify(r, True) for r in badha.itertuples()]
res["causes_5atoms"] = {
    f"{c}|{cause}": int(n)
    for (c, cause), n in bad5.groupby(["cell", "cause"]).size().items()
}
res["causes_HA"] = {
    f"{c}|{cause}": int(n)
    for (c, cause), n in badha.groupby(["cell", "cause"]).size().items()
}
log("causes 5", res["causes_5atoms"])
log("causes HA", res["causes_HA"])

# after removing drift lists
nd = m5[~m5["key"].isin(drift)]
res["same_version"] = tally(nd)
res["same_version"]["n_lists"] = int(nd["key"].nunique())
log("same version", res["same_version"])

mv = bad5[bad5["cause"].str.startswith("multi_value")]
mvha = badha[badha["cause"].str.startswith("multi_value")]
allmv = pd.concat([mv, mvha])
res["multi_value"] = {
    "n": len(allmv),
    "per_list": allmv.groupby("key").size().to_dict(),
    "median_absdiff": float(allmv["d"].median())
    if "d" in allmv and len(allmv)
    else None,
    "max_absdiff": float((allmv["rb"] - allmv["tz"]).abs().max())
    if len(allmv)
    else None,
}
allmv = allmv.assign(absd=(allmv["rb"] - allmv["tz"]).abs())
res["multi_value"]["median_absdiff"] = (
    float(allmv["absd"].median()) if len(allmv) else None
)
log("multi_value", res["multi_value"])

# specific cells
for key, s, a in [
    ("bmr15711_1", 65, "CA"),
    ("bmr15714_1", 64, "N"),
    ("bmr15714_1", 65, "H"),
    ("bmr15714_1", 65, "N"),
    ("bmr15714_1", 65, "CA"),
]:
    if key in snap:
        r = m5[(m5["key"] == key) & (m5["seq_id"] == s) & (m5["atom"] == a)]
        res.setdefault("examples", {})[f"{key}:{s}:{a}"] = {
            "snap_rows": snap[key].get((s, a)),
            "rb": None if r.empty else r["rb"].iloc[0],
            "tz": None if r.empty else r["tz"].iloc[0],
            "chains": key_chains[key],
        }

bad5.drop(columns=[], errors="ignore").to_csv(
    OUT / "nonexact_cells_5.tsv", sep="\t", index=False
)
badha.to_csv(OUT / "nonexact_cells_HA.tsv", sep="\t", index=False)


def conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


json.dump(res, open(OUT / "results.json", "w"), indent=1, default=conv)
log("wrote", OUT / "results.json")

# ----------------------------------------------------------------------------- extra checks
ex = {}
# drift lists: does TriZOD (pooled) equal the snapshot all-row mean?
true_drift = [k for k in drift if (m5[m5["key"] == k]["rb"].notna().sum() > 0)]
ex["true_drift_lists"] = true_drift
for key in true_drift:
    sub = m5[(m5["key"] == key) & m5["tz_pool"].notna()]
    dd = snap[key]
    eq = sum(
        1
        for s, a, v in zip(sub["seq_id"], sub["atom"], sub["tz_pool"])
        if (s, a) in dd and abs(np.mean([t[0] for t in dd[(s, a)]]) - v) < EXACT
    )
    sub_rb = m5[(m5["key"] == key) & m5["rb"].notna()]
    ex[f"drift_{key}"] = {
        "tz_cells": len(sub),
        "tz_eq_snapshot": eq,
        "rb_cells": len(sub_rb),
        "rb_repro_by_snapshot": round(repro[key], 4),
        "nonexact_5": int((bad5["key"] == key).sum()),
        "nonexact_HA": int((badha["key"] == key).sum()),
    }
ex["drift_cells_5"] = int(bad5["key"].isin(true_drift).sum())
ex["drift_cells_HA"] = int(badha["key"].isin(true_drift).sum())
ex["lists_with_zero_rb_values_misflagged_by_repro"] = [
    k for k in drift if k not in true_drift
]
ex["mask_cells_corrected"] = int(
    (bad5["cell"] == "tz_only").sum()
    - bad5[(bad5["cell"] == "tz_only") & bad5["key"].isin(true_drift)].shape[0]
)
ex["mask_cells_rule_true"] = int(
    ((bad5["cell"] == "tz_only") & ~bad5["key"].isin(true_drift) & bad5["rule"]).sum()
)
# same version with true drift only
nd2 = m5[~m5["key"].isin(true_drift)]
ex["same_version_true_drift"] = tally(nd2)
ex["same_version_true_drift"]["n_lists"] = int(nd2["key"].nunique())
# rep-chain vs listmean
both_lm = m5["rb"].notna() & m5["tz"].notna() & (m5["d"] < EXACT)
rep_bad = ~(
    m5["rb"].notna() & m5["tz_rep"].notna() & ((m5["rb"] - m5["tz_rep"]).abs() < EXACT)
)
x2 = m5[both_lm & rep_bad]
ex["exact_listmean_but_not_repchain"] = {
    "cells": len(x2),
    "lists": int(x2["key"].nunique()),
}
# 15711 details
e15711 = pynmrstar.Entry.from_file(str(SNAP / "bmr15711/bmr15711_3.str"))
ex["15711_entity_assembly"] = [
    list(r)
    for r in e15711.get_loops_by_category("_Entity_assembly")[0].get_tag(
        ["ID", "Entity_assembly_name", "Entity_ID"]
    )
]
ex["15711_seq65"] = noref["bmr15711_1"]["seq"][64]
ex["15714_seq63_65"] = noref["bmr15714_1"]["seq"][62:65]
ds2 = pq.read_table(
    REL / "trizod_dataset.parquet", columns=["id", "split", "entity_assem_id"]
).to_pandas()
ex["trizod_15711_15714_chains"] = ds2[
    ds2["id"].str.match(r"^1571[14]_")
].values.tolist()
lv2 = json.load(open(RB / "bmrb_cs_data_withoffset_lacs_v2.json"))["entry_ID"]
ex["15711_1_in_lacs_v2"] = "bmr15711_1" in set(lv2.values())
ex["15714_1_in_lacs_v2"] = "bmr15714_1" in set(lv2.values())
ex["n_lacs_v2"] = len(lv2)
mv15711 = bad5[(bad5["key"] == "bmr15711_1") & bad5["cause"].str.startswith("multi")]
amb = collections.Counter(
    t[2]
    for (s, a), rows in snap["bmr15711_1"].items()
    for t in rows
    if (s, a) in set(zip(mv15711["seq_id"], mv15711["atom"]))
)
ex["15711_multi_cells_ambiguity_codes"] = dict(amb)
ex["15711_multi_cells_max_dist_rb_to_each_value"] = float(
    max(
        min(abs(t[0] - rb) for t in snap["bmr15711_1"][(s, a)])
        for s, a, rb in zip(mv15711["seq_id"], mv15711["atom"], mv15711["rb"])
    )
)
res["extra"] = ex
for k, v in ex.items():
    log(k, v)
json.dump(res, open(OUT / "results.json", "w"), indent=1, default=conv)

# final comparison with the analysis' results.json (read only at the end)
try:
    theirs = json.load(
        open(ROOT / "data/interim/rbmrb-compare-2026-11-27/deposited/results.json")
    )
    log("their top-level keys:", list(theirs)[:40])
    for k in ("totals_5atoms", "same_version", "HA", "proline", "per_list"):
        if k in theirs:
            log("THEIRS", k, json.dumps(theirs[k])[:600])
except Exception as e:  # noqa: BLE001
    log("could not read theirs", e)

# Gly HA cells where the TriZOD list has both HA2 and HA3 rows
g = sh[(sh["comp_id"] == "GLY") & sh["atom_id"].isin(["HA2", "HA3"])]
two = g.groupby(["key", "seq_id"])["atom_id"].nunique()
two = set(two[two == 2].index)
mg = mha[(mha["comp"] == "GLY") & mha["rb"].notna() & mha["tz"].notna()]
mg2 = mg[[(k, s) in two for k, s in zip(mg["key"], mg["seq_id"])]]
res["extra"]["gly_two_rows"] = {
    "pairs": len(mg2),
    "exact": int(((mg2["rb"] - mg2["tz"]).abs() < EXACT).sum()),
}
log("gly_two_rows", res["extra"]["gly_two_rows"])
json.dump(res, open(OUT / "results.json", "w"), indent=1, default=conv)

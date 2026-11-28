"""Independent adversarial re-computation of the TriZOD-vs-rBMRB coverage claims (verifier #2).

Starts from the raw inputs only:
  * rBMRB JSON (bmrb_cs_data_withoffset_{noref_v1,panav_v1,lacs_v1,lacs_v2}.json)
  * TriZOD v0.4.1 trizod_dataset.parquet / trizod_shifts.parquet
  * the 2026-11-11 NMR-STAR snapshot (parsed with pynmrstar)

It does NOT import analyse_coverage.py / build_match.py and does not read their outputs,
except in the final "compare" step, which loads analyse_coverage's results.json to diff numbers.

The rBMRB filters are re-implemented here from the curation notebooks (Screening_1/2/5) and
makeshift 0.2.0 semantics (read, never executed).

Run:  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_coverage_2.py [--refresh]
Out:  data/interim/rbmrb-compare-2026-11-27/verify_coverage_2/
"""

from __future__ import annotations

import os
import argparse
import json
import math
import pickle  # only for our OWN cache written by this script
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pynmrstar

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_coverage_2"
OTHER = ROOT / "data/interim/rbmrb-compare-2026-11-27/coverage/results.json"

STD3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}
STD1 = set("ACDEFGHIKLMNPQRSTVWY")
DENAT = (
    "urea",
    "carbamide",
    "gdnhcl",
    "gdmhcl",
    "guanidinium chloride",
    "guanidine hydrochloride",
    "guanidinium hydrochloride",
    "guanidine hcl",
    "guanidin",
    "gdncl",
    "gdnscn",
    "guhcl",
    "gu-hcl",
)
NULLM = (".", "?", "", "n/a", "na", "<na>", "nan", "none")
NULL_PH = {".", "", "none", "nan", "na", "n/a", "n.a"}
KEEP_COLS = [
    "Entity_ID",
    "Seq_ID",
    "Auth_seq_ID",
    "Comp_ID",
    "Atom_ID",
    "Atom_type",
    "Val",
]
BB5 = ["H", "N", "CA", "CB", "C"]
MISMATCH9 = {
    "bmr52649_1",
    "bmr50824_1",
    "bmr26648_1",
    "bmr51689_1",
    "bmr50825_1",
    "bmr27587_1",
    "bmr50826_1",
    "bmr18265_1",
    "bmr19825_1",
}
TIERS = ["unfiltered", "tolerant", "moderate", "strict"]


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- snapshot parse
def tagval(sf, tag):
    try:
        v = sf.get_tag(tag)
    except Exception:
        return None
    if not v:
        return None
    return v[0]


def loop_rows(sf, cat):
    try:
        lp = sf.get_loop(cat)
    except Exception:
        return None
    return lp


def ms_num(val):
    """makeshift NMRStarEntry._num"""
    val = (val or "").strip().strip("'\"")
    if not val or val in (".", "?", "N/A"):
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return val


def parse_ph(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in NULL_PH:
        return None
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def parse_temp(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in NULL_PH:
        return None
    if "k" in s.lower():
        s = s.lower().replace("k", "").strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def kw(v, keys):
    if v is None:
        return False
    s = str(v).strip().lower()
    return s not in NULLM and any(k in s for k in keys)


def entry_features(path: Path, eid: str):
    e = pynmrstar.Entry.from_file(str(path))
    rec = {"entry_id": eid}
    # release
    dates = []
    for sf in e.get_saveframes_by_category("entry_information"):
        lp = loop_rows(sf, "_Release")
        if lp is not None and "Date" in lp.tags:
            dates += [d for d in lp.get_tag("Date") if d not in (".", "?", None)]
    if not dates:
        for sf in e.get_saveframes_by_category("entry_information"):
            d = tagval(sf, "Original_release_date")
            if d not in (None, ".", "?"):
                dates.append(d)
    rec["release"] = min(dates) if dates else None
    # entities
    ents = []
    for sf in e.get_saveframes_by_category("entity"):
        seq = tagval(sf, "Polymer_seq_one_letter_code")
        if seq in (".", "?"):
            seq_c = seq  # makeshift keeps '.' as the literal value -> non-standard
        elif seq is None:
            seq_c = None
        else:
            seq_c = seq.replace("\n", "")
        ents.append(
            {
                "ID": tagval(sf, "ID"),
                "ptype": tagval(sf, "Polymer_type"),
                "seq": seq_c,
                "seq_ws": (seq_c is not None and seq_c != seq_c.strip()),
            }
        )
    rec["entities"] = ents
    # assigned shift lists, file order
    lists = []
    cs_fail = False
    for sf in e.get_saveframes_by_category("assigned_chemical_shifts"):
        L = {
            "sf_id": tagval(sf, "ID"),
            "framecode": sf.name,
            "cond_label": tagval(sf, "Sample_condition_list_label"),
        }
        lp = loop_rows(sf, "_Atom_chem_shift")
        rows = None
        if lp is not None and len(lp.data) > 0:
            tags = lp.tags
            missing = [c for c in KEEP_COLS if c not in tags]
            if missing:
                cs_fail = True
            else:
                idx = [tags.index(c) for c in ["Seq_ID", "Comp_ID", "Atom_ID", "Val"]]
                rows = [(r[idx[0]], r[idx[1]], r[idx[2]], r[idx[3]]) for r in lp.data]
                for r in rows:
                    try:
                        int(r[0])
                    except (ValueError, TypeError):
                        cs_fail = True
                        break
        L["rows"] = rows
        lists.append(L)
    rec["lists"] = lists
    rec["has_any_loop"] = any(L["rows"] is not None for L in lists)
    rec["cs_fail"] = cs_fail
    # experimental methods
    meth = []
    sub = None
    for i, sf in enumerate(e.get_saveframes_by_category("entry_information")):
        lp = loop_rows(sf, "_Entry_experimental_methods")
        if lp is not None:
            for r in lp.data:
                d = dict(zip(lp.tags, r))
                meth.append(f"{d.get('Method', '') or ''} {d.get('Subtype', '') or ''}")
        if i == 0:
            sub = tagval(sf, "Experimental_method_subtype")
    rec["methods"] = meth
    rec["exp_subtype"] = sub
    # samples
    comps = []
    for sf in e.get_saveframes_by_category("sample"):
        lp = loop_rows(sf, "_Sample_component")
        if lp is None:
            continue
        for r in lp.data:
            d = dict(zip(lp.tags, r))
            comps.append(
                (d.get("Sample_ID"), d.get("Mol_common_name"), d.get("Entity_ID"))
            )
    rec["components"] = comps
    phys = []
    for sf in e.get_saveframes_by_category("assembly"):
        lp = loop_rows(sf, "_Entity_assembly")
        if lp is not None and "Physical_state" in lp.tags:
            phys += lp.get_tag("Physical_state")
    rec["phys"] = phys
    # sample conditions
    conds = {}
    for sf in e.get_saveframes_by_category("sample_conditions"):
        row = {}
        lp = loop_rows(sf, "_Sample_condition_variable")
        if lp is not None:
            for r in lp.data:
                d = dict(zip(lp.tags, r))
                t = (d.get("Type") or "").strip("*")
                if not t or t in (".", "?"):
                    continue
                row[t] = ms_num(d.get("Val"))
        conds[sf.name] = row
    rec["conds"] = conds
    return rec


def parse_snapshot(refresh: bool):
    cache = OUT / "snapshot_features.pkl"
    if cache.exists() and not refresh:
        with open(cache, "rb") as f:
            return pickle.load(f)
    dirs = sorted(p for p in SNAP.iterdir() if p.is_dir() and p.name.startswith("bmr"))
    feats, errs = {}, []
    t0 = time.time()
    for i, d in enumerate(dirs):
        eid = d.name[3:]
        f = d / f"bmr{eid}_3.str"
        try:
            feats[eid] = entry_features(f, eid)
        except Exception as ex:  # noqa: BLE001
            errs.append((eid, repr(ex)[:200]))
        if i % 2000 == 0:
            log(f"  parsed {i}/{len(dirs)} in {time.time() - t0:.0f}s")
    out = {"feats": feats, "errors": errs}
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out


# ----------------------------------------------------------------------------- rBMRB filters
ENTRY_FILTERS = [
    "multi_entity",
    "no_polypeptide",
    "cs_read_fail",
    "modified_residue",
    "nonstd_sequence",
    "no_backbone",
    "solid_state",
    "denatured",
    "too_long",
]
LIST_FILTERS = [
    "ph_missing",
    "ph_out",
    "temp_missing",
    "temp_out",
    "noref_empty",
    "mismatch9",
]


def entry_flags(r):
    f = {}
    ids = {x["ID"] for x in r["entities"]}
    f["multi_entity"] = len(ids) > 1
    f["no_polypeptide"] = not any(
        x["ptype"] and "polypeptide" in x["ptype"] for x in r["entities"]
    )
    f["cs_read_fail"] = (not r["has_any_loop"]) or r["cs_fail"]
    allrows = [row for L in r["lists"] if L["rows"] for row in L["rows"]]
    f["modified_residue"] = any(row[1] not in STD3 for row in allrows)
    seqs = [x["seq"] for x in r["entities"] if x["seq"] is not None]
    f["nonstd_sequence"] = any(not set(s) <= STD1 for s in seqs)
    f["no_backbone"] = not any(
        row[2] in ("H", "HA", "N", "CA", "CB", "C") or str(row[2]).startswith("HA")
        for row in allrows
    )
    solid = any("solid" in m.lower() for m in r["methods"])
    if not solid:
        solid = "solid" in str(r["exp_subtype"]).lower()
    f["solid_state"] = solid
    # denatured: per Sample_ID keyword in any component, for samples with a real entity
    per_sample = defaultdict(bool)
    for sid, name, _ent in r["components"]:
        if sid is None:
            continue
        per_sample[sid] |= kw(name, DENAT)
    kwd = any(
        per_sample.get(sid, False)
        for sid, _n, ent in r["components"]
        if ent is not None and str(ent).strip().lower() not in NULLM and sid is not None
    )
    physd = any(p is not None and "denatur" in str(p).lower() for p in r["phys"])
    f["denatured"] = kwd or physd
    f["too_long"] = any(len(s) > 500 for s in seqs)
    return f


def list_records(r):
    """One record per assigned_chemical_shifts saveframe (k = 1-based, file order)."""
    conds = r["conds"]
    out = []
    for k, L in enumerate(r["lists"], start=1):
        lab = L["cond_label"]
        if lab is None:
            lab = "."
        if lab == ".":
            cands = list(conds.keys())
            if len(cands) != 1:
                ph_raw = t_raw = None
                cands = None
        else:
            cands = [lab.split("$")[-1]]
        if cands is not None:
            rows = [conds[c] for c in cands if c in conds]
            ph_raw = rows[0].get("pH") if rows else None
            t_raw = rows[0].get("temperature") if rows else None
            if isinstance(ph_raw, float) and math.isnan(ph_raw):
                ph_raw = None
            if isinstance(t_raw, float) and math.isnan(t_raw):
                t_raw = None
        ph = parse_ph(ph_raw)
        tmp = parse_temp(t_raw)
        rows = L["rows"] or []
        has5 = any(row[2] in BB5 for row in rows)
        key = f"bmr{r['entry_id']}_{k}"
        out.append(
            {
                "key": key,
                "entry_id": r["entry_id"],
                "k": k,
                "st_id": L["sf_id"],
                "ph": ph,
                "temp": tmp,
                "ph_missing": ph is None,
                "ph_out": ph is not None and (ph < 4.5 or ph > 8.5),
                "temp_missing": tmp is None,
                "temp_out": tmp is not None and (tmp < 293 or tmp > 313),
                "noref_empty": not has5,
                "mismatch9": key in MISMATCH9,
            }
        )
    return out


# ----------------------------------------------------------------------------- main
def boot_share(ndis, nsc, rng, B=1000):
    n = len(nsc)
    if n == 0:
        return [float("nan")] * 2
    vals = np.empty(B)
    for b in range(B):
        ii = rng.integers(0, n, n)
        vals[b] = ndis[ii].sum() / nsc[ii].sum()
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R: dict = {}

    # ---- rBMRB
    rb = {}
    rbseq = {}
    noref_vals = {}
    for name in ["noref_v1", "panav_v1", "lacs_v1", "lacs_v2", "panav_v2"]:
        log("loading", name)
        with open(RB / f"bmrb_cs_data_withoffset_{name}.json") as f:
            d = json.load(f)
        ids = d["entry_ID"]
        rb[name] = set(ids.values())
        R.setdefault("rbmrb_counts", {})[name] = {
            "rows": len(ids),
            "unique_keys": len(rb[name]),
        }
        if name == "noref_v1":
            for ri, key in ids.items():
                rbseq[key] = d["sequence"][ri]
                noref_vals[key] = {a_: d[a_][ri] for a_ in BB5}
        if name == "lacs_v2":
            for ri, key in ids.items():
                if key in rbseq and rbseq[key] != d["sequence"][ri]:
                    R.setdefault("v2_seq_differs_from_noref", []).append(key)
        del d
    R["v2_subset_of_noref"] = len(rb["lacs_v2"] - rb["noref_v1"])
    R["v2_lacs_eq_panav_keys"] = rb["lacs_v2"] == rb["panav_v2"]
    R["v2_eq_panav1_and_lacs1"] = rb["lacs_v2"] == (rb["panav_v1"] & rb["lacs_v1"])
    R["noref_minus_(panav1|lacs1)"] = len(
        rb["noref_v1"] - (rb["panav_v1"] | rb["lacs_v1"])
    )

    # ---- snapshot
    log("parsing snapshot")
    S = parse_snapshot(a.refresh)
    feats = S["feats"]
    R["snapshot"] = {
        "entries_dirs": len(list(SNAP.glob("bmr*"))),
        "parsed": len(feats),
        "parse_errors": len(S["errors"]),
        "parse_error_examples": S["errors"][:5],
    }

    # ---- release dates & dump bound
    rel = {eid: r["release"] for eid, r in feats.items()}
    noref_eids = {k.split("_")[0][3:] for k in rb["noref_v1"]}
    missing_eids = sorted(e for e in noref_eids if e not in feats)
    bound = max(rel[e] for e in noref_eids if e in feats and rel[e])
    R["dump"] = {
        "bound_max_release_of_noref_entries": bound,
        "noref_entries": len(noref_eids),
        "noref_entries_missing_from_snapshot": missing_eids,
        "snapshot_le_bound": sum(1 for v in rel.values() if v and v <= bound),
        "snapshot_gt_bound": sum(1 for v in rel.values() if v and v > bound),
        "snapshot_no_date": sum(1 for v in rel.values() if not v),
    }
    v2_eids = {k.split("_")[0][3:] for k in rb["lacs_v2"]}
    R["dump"]["v2_entries_missing_from_snapshot"] = sorted(
        e for e in v2_eids if e not in feats
    )

    # ---- reproduce rBMRB filters
    log("applying rBMRB filters")
    eflags = {eid: entry_flags(r) for eid, r in feats.items()}
    lrec = []
    for eid, r in feats.items():
        for L in list_records(r):
            L["release"] = rel[eid]
            L.update({f"e_{k}": v for k, v in eflags[eid].items()})
            lrec.append(L)
    LT = pd.DataFrame(lrec)
    LT["entry_pass"] = ~LT[[f"e_{k}" for k in ENTRY_FILTERS]].any(axis=1)
    LT["list_pass"] = ~LT[LIST_FILTERS].any(axis=1)
    LT["pred"] = LT.entry_pass & LT.list_pass
    LT["in_noref"] = LT.key.isin(rb["noref_v1"])
    LT["in_v2"] = LT.key.isin(rb["lacs_v2"])
    LT["pre"] = LT.release.notna() & (LT.release <= bound)
    # entry-level waterfall (pre-dump)
    ef = pd.DataFrame.from_dict(eflags, orient="index")
    ef["release"] = pd.Series(rel)
    pre_e = ef[ef.release <= bound]
    alive = pd.Series(True, index=pre_e.index)
    wf = {"start": int(len(pre_e))}
    for k in ENTRY_FILTERS:
        hit = alive & pre_e[k]
        wf[k] = int(hit.sum())
        alive &= ~pre_e[k]
    wf["left"] = int(alive.sum())
    R["entry_waterfall_pre_dump"] = wf
    P = LT[LT.pre & LT.entry_pass]
    lw = {"lists": int(len(P))}
    alive = pd.Series(True, index=P.index)
    for k in [
        "ph_missing",
        "ph_out",
        "temp_missing",
        "temp_out",
        "noref_empty",
        "mismatch9",
    ]:
        hit = alive & P[k]
        lw[k] = int(hit.sum())
        alive &= ~P[k]
    lw["left"] = int(alive.sum())
    R["list_waterfall_pre_dump"] = lw
    pre = LT[LT.pre]
    R["confusion_pre_dump"] = {
        "TP": int((pre.pred & pre.in_noref).sum()),
        "FP": int((pre.pred & ~pre.in_noref).sum()),
        "FN": int((~pre.pred & pre.in_noref).sum()),
        "TN": int((~pre.pred & ~pre.in_noref).sum()),
        "noref_keys_in_snapshot": int(LT.in_noref.sum()),
        "noref_keys_not_in_snapshot_lists": sorted(rb["noref_v1"] - set(LT.key)),
    }
    fp = pre[pre.pred & ~pre.in_noref]
    fn = pre[~pre.pred & pre.in_noref]
    R["confusion_pre_dump"]["FP_examples"] = fp.key.head(20).tolist()
    R["confusion_pre_dump"]["FN_examples"] = fn.key.head(20).tolist()
    fnr = Counter()
    for _, row in fn.iterrows():
        for k in ENTRY_FILTERS:
            if row[f"e_{k}"]:
                fnr[k] += 1
                break
        else:
            for k in LIST_FILTERS:
                if row[k]:
                    fnr[k] += 1
                    break
    R["confusion_pre_dump"]["FN_first_reason"] = dict(fnr)
    post = LT[~LT.pre]
    R["post_dump_lists"] = {
        "n": int(len(post)),
        "pred_pass": int(post.pred.sum()),
        "in_noref": int(post.in_noref.sum()),
    }
    # sensitivity: does the result depend on the 9 hard-coded keys and on the date cut?
    R["sensitivity"] = {
        "FP_if_mismatch9_not_removed": int(
            (pre.entry_pass & ~pre[LIST_FILTERS[:-1]].any(axis=1) & ~pre.in_noref).sum()
        ),
        "pred_pass_all_snapshot": int(LT.pred.sum()),
        "pred_pass_and_in_noref_all_snapshot": int((LT.pred & LT.in_noref).sum()),
        "seq_with_edge_whitespace_entries": int(
            sum(any(x["seq_ws"] for x in r["entities"]) for r in feats.values())
        ),
    }

    # ---- TriZOD
    log("loading TriZOD")
    cols = [
        "id",
        "entry_id",
        "st_id",
        "entity_id",
        "entity_assem_id",
        "sequence",
        "gscores",
        "n_scored",
        "split",
        "train_tier",
        "ph",
        "temperature",
        "temperature_placeholder",
        "physical_state",
        "is_bound",
        "n_entities",
    ]
    T = pq.read_table(REL / "trizod_dataset.parquet", columns=cols).to_pandas()
    R["trizod"] = {
        "chains": len(T),
        "unique_ids": int(T.id.nunique()),
        "unique_lists": int(T[["entry_id", "st_id"]].drop_duplicates().shape[0]),
    }
    # map each TriZOD chain to the snapshot list with ID == st_id -> k -> key
    st2k = {}
    for _, row in LT[["entry_id", "st_id", "k", "key"]].iterrows():
        st2k.setdefault((row.entry_id, row.st_id), []).append(row.key)
    dup_st = sum(1 for v in st2k.values() if len(v) > 1)
    R["snapshot_lists_with_duplicate_st_id"] = dup_st
    T["key"] = [(st2k.get((e, s)) or [None])[0] for e, s in zip(T.entry_id, T.st_id)]
    R["trizod"]["chains_without_snapshot_list"] = int(T.key.isna().sum())
    T["in_noref"] = T.key.isin(rb["noref_v1"])
    T["in_v2"] = T.key.isin(rb["lacs_v2"])

    # ---- rBMRB -> TriZOD
    key2chains = T.groupby("key").id.apply(list).to_dict()
    key2seq = T.groupby("key").sequence.apply(list).to_dict()
    side = {}
    for name in ["noref_v1", "lacs_v2", "panav_v1", "lacs_v1"]:
        st = Counter()
        seqrel = Counter()
        for key in rb[name]:
            eid = key.split("_")[0][3:]
            if eid not in feats:
                st["entry_not_in_snapshot"] += 1
            elif key not in key2chains:
                st[
                    "entry_in_trizod"
                    if eid in set(T.entry_id)
                    else "entry_not_in_trizod"
                ] += 1
            else:
                st["matched"] += 1
                if name == "noref_v1":
                    seqs = key2seq[key]
                    rs = rbseq[key]
                    if all(s == rs for s in seqs):
                        seqrel["identical"] += 1
                    elif all(s.upper() == rs.upper() for s in seqs):
                        seqrel["case_only"] += 1
                    else:
                        seqrel["differs"] += 1
                        R.setdefault("seq_differs_examples", []).append(key)
        side[name] = {"keys": len(rb[name]), "status": dict(st)}
        if seqrel:
            side[name]["seq_relation"] = dict(seqrel)
    R["rbmrb_side"] = side
    # unmatched v2 keys: why?
    tz_eids = set(T.entry_id)
    um = []
    for key in sorted(rb["lacs_v2"]):
        if key in key2chains:
            continue
        eid = key.split("_")[0][3:]
        um.append(
            {"key": key, "in_snapshot": eid in feats, "entry_in_trizod": eid in tz_eids}
        )
    R["v2_unmatched"] = {
        "n": len(um),
        "not_in_snapshot": sum(not x["in_snapshot"] for x in um),
        "in_snapshot_entry_not_in_trizod": sum(
            x["in_snapshot"] and not x["entry_in_trizod"] for x in um
        ),
        "entry_in_trizod_list_not": sum(x["entry_in_trizod"] for x in um),
        "keys": [x["key"] for x in um],
    }

    # ---- chain coverage
    R["chains"] = {
        "in_noref": int(T.in_noref.sum()),
        "in_v2": int(T.in_v2.sum()),
        "frac_noref": float(T.in_noref.mean()),
        "frac_v2": float(T.in_v2.mean()),
        "lists_in_noref": int(T[T.in_noref].key.nunique()),
        "lists_in_v2": int(T[T.in_v2].key.nunique()),
    }
    multi = {k: v for k, v in key2chains.items() if len(v) > 1 and k in rb["noref_v1"]}
    R["chains"]["noref_keys_with_multiple_chains"] = len(multi)
    R["chains"]["extra_chains"] = sum(len(v) - 1 for v in multi.values())
    R["chains"]["multi_chain_examples"] = dict(list(multi.items())[:5])

    # first-reason waterfall for TriZOD chains (rBMRB order)
    LTi = LT.set_index("key")
    reasons = []
    for _, row in T.iterrows():
        if row.in_v2:
            reasons.append("in_v2")
            continue
        if row.in_noref:
            inp, inl = row.key in rb["panav_v1"], row.key in rb["lacs_v1"]
            reasons.append(
                "noref_lacs_dropped"
                if inp and not inl
                else "noref_panav_dropped"
                if inl and not inp
                else "noref_both_dropped"
            )
            continue
        if pd.isna(row.key):
            reasons.append("no_snapshot_list")
            continue
        L = LTi.loc[row.key]
        if not (L.release and L.release <= bound):
            reasons.append("after_dump")
            continue
        for k in ENTRY_FILTERS:
            if L[f"e_{k}"]:
                reasons.append(k)
                break
        else:
            for k in LIST_FILTERS:
                if L[k]:
                    reasons.append(k)
                    break
            else:
                reasons.append("UNEXPLAINED")
    T["reason"] = reasons
    R["chain_first_reason"] = T.reason.value_counts().to_dict()
    # alternative order: filters first, after_dump only for chains passing all filters
    alt = []
    for _, row in T.iterrows():
        if row.reason in (
            "in_v2",
            "noref_lacs_dropped",
            "noref_panav_dropped",
            "noref_both_dropped",
            "no_snapshot_list",
        ):
            alt.append(row.reason)
            continue
        L = LTi.loc[row.key]
        r_ = None
        for k in ENTRY_FILTERS:
            if L[f"e_{k}"]:
                r_ = k
                break
        if r_ is None:
            for k in LIST_FILTERS:
                if L[k]:
                    r_ = k
                    break
        alt.append(
            r_
            or (
                "after_dump"
                if not (L.release and L.release <= bound)
                else "UNEXPLAINED"
            )
        )
    T["reason_filters_first"] = alt
    R["chain_first_reason_filters_first"] = (
        T.reason_filters_first.value_counts().to_dict()
    )
    R["after_dump_chains_pass_all_filters"] = int(
        ((T.reason == "after_dump") & (T.reason_filters_first == "after_dump")).sum()
    )
    me = T[T.reason == "multi_entity"]
    R["multi_entity_chains"] = {
        "n": len(me),
        "is_bound": int(me.is_bound.fillna(False).sum()),
        "n_entities_vc": me.n_entities.value_counts().head(5).to_dict(),
        "train_reps": int((me.split == "train").sum()),
    }
    to = T[T.reason == "temp_out"]
    R["temp_out_chains"] = {
        "n": len(to),
        "placeholder_true": int(to.temperature_placeholder.fillna(False).sum()),
    }
    tempmap = LTi["temp"].to_dict()
    phmap = LTi["ph"].to_dict()
    T["rb_temp"] = T.key.map(tempmap)
    T["rb_ph"] = T.key.map(phmap)
    to = T[T.reason == "temp_out"]
    R["temp_out_chains"]["rb_temp_eq_273"] = int((to.rb_temp == 273).sum())
    R["temp_out_chains"]["below_293"] = int((to.rb_temp < 293).sum())
    R["temp_out_chains"]["above_313"] = int((to.rb_temp > 313).sum())
    both = T.rb_temp.notna() & T.temperature.notna()
    R["temp_agree_0p5K"] = [
        int(((T.rb_temp - T.temperature).abs() <= 0.5)[both].sum()),
        int(both.sum()),
    ]
    both = T.rb_ph.notna() & T.ph.notna()
    R["ph_agree_0p01"] = [
        int(((T.rb_ph - T.ph).abs() <= 0.01)[both].sum()),
        int(both.sum()),
    ]
    po = T[T.reason == "ph_out"]
    R["ph_out_chains"] = {
        "n": len(po),
        "trizod_ph_outside_too": int(((po.ph < 4.5) | (po.ph > 8.5)).sum()),
        "below": int((po.rb_ph < 4.5).sum()),
    }

    # ---- tiers / groups
    def tier_set(t):
        ok = TIERS[TIERS.index(t) :]
        return (T.split == "train") & T.train_tier.isin(ok)

    grp = {}
    for t in TIERS:
        m = tier_set(t)
        grp[f"train_{t}"] = {
            "n": int(m.sum()),
            "in_noref": int((m & T.in_noref).sum()),
            "in_v2": int((m & T.in_v2).sum()),
            "frac_noref": float((m & T.in_noref).sum() / m.sum()),
            "top_reasons": T[m & ~T.in_noref].reason.value_counts().head(6).to_dict(),
        }
    m = T.split == "test_trizod"
    grp["test_trizod"] = {
        "n": int(m.sum()),
        "in_noref": int((m & T.in_noref).sum()),
        "in_v2": int((m & T.in_v2).sum()),
    }
    R["groups"] = grp

    # ---- disorder
    nsc = np.array(
        [
            np.isfinite(np.asarray(g, dtype=float)).sum() if g is not None else 0
            for g in T.gscores
        ]
    )
    ndis = np.array(
        [
            (np.asarray(g, dtype=float) >= 0.35).sum() if g is not None else 0
            for g in T.gscores
        ]
    )
    T["nsc"], T["ndis"] = nsc, ndis
    R["n_scored_col_equals_finite_g"] = bool((T.n_scored.values == nsc).all())
    rng = np.random.default_rng(12345)
    dis = {}

    def share(mask, ci=False):
        s = {
            "n_chains": int(mask.sum()),
            "n_sc": int(nsc[mask].sum()),
            "frac_dis": float(ndis[mask].sum() / max(nsc[mask].sum(), 1)),
        }
        if ci:
            s["ci95"] = boot_share(ndis[mask], nsc[mask], rng)
        return s

    dis["all"] = share(np.ones(len(T), bool), True)
    dis["in_noref"] = share(T.in_noref.values, True)
    dis["in_v2"] = share(T.in_v2.values)
    dis["not_in_noref"] = share(~T.in_noref.values, True)
    # representative only (one chain per key) to avoid double counting
    first = ~T.duplicated("key") | T.key.isna()
    dis["in_noref_one_chain_per_key"] = share((T.in_noref & first).values)
    for rsn in [
        "denatured",
        "temp_out",
        "after_dump",
        "multi_entity",
        "solid_state",
        "ph_out",
    ]:
        dis[f"reason={rsn}"] = share((T.reason == rsn).values)
    for t in ["moderate", "strict"]:
        m = tier_set(t).values
        dis[f"train_{t}_in"] = share(m & T.in_noref.values)
        dis[f"train_{t}_out"] = share(m & ~T.in_noref.values)
    # selection check: how much of the in/out gap is the post-dump version difference?
    pre_out = (~T.in_noref & (T.reason != "after_dump")).values
    dis["not_in_noref_pre_dump_only"] = share(pre_out, True)
    for t in ["moderate", "strict"]:
        m = tier_set(t).values
        dis[f"train_{t}_out_pre_dump_only"] = share(m & pre_out)
        dis[f"train_{t}_out_after_dump"] = share(m & (T.reason == "after_dump").values)
    R["disorder"] = dis

    # ---- residue overlap + alignment check against deposited shifts
    log("residue overlap")
    matched_keys = [k for k in rb["noref_v1"] if k in key2chains]
    idmap = T.set_index("id")
    nres = nres_v2 = nres_rb = 0
    for key in matched_keys:
        vals = noref_vals[key]
        L = len(rbseq[key])
        has = np.zeros(L, bool)
        for a_ in BB5:
            v = vals[a_]
            has |= np.array([x is not None for x in v], bool)
        sc = np.zeros(L, bool)
        for cid in key2chains[key]:
            g = np.asarray(idmap.at[cid, "gscores"], dtype=float)
            if len(g) == L:
                sc |= np.isfinite(g)
        c = int((has & sc).sum())
        nres += c
        nres_rb += int(has.sum())
        if key in rb["lacs_v2"]:
            nres_v2 += c
    R["overlap"] = {
        "matched_keys": len(matched_keys),
        "res_rb_and_g": nres,
        "res_rb_and_g_v2": nres_v2,
        "res_rb": nres_rb,
        "trizod_scored_total": int(nsc.sum()),
        "frac_res_rb_and_g_over_total": nres / nsc.sum(),
        "frac_scored_on_noref_chains": float(nsc[T.in_noref.values].sum() / nsc.sum()),
        "frac_scored_on_v2_chains": float(nsc[T.in_v2.values].sum() / nsc.sum()),
    }

    # value check: rBMRB noref value vs TriZOD deposited val_ppm at the same (seq_id, atom)
    log("value alignment check")
    ids_needed = sorted({cid for k in matched_keys for cid in key2chains[k]})
    tab = pq.read_table(
        REL / "trizod_shifts.parquet",
        columns=["id", "seq_id", "atom_id", "val_ppm"],
        filters=[("atom_id", "in", BB5)],
    )
    tab = tab.filter(
        pc.is_in(tab["id"], value_set=__import__("pyarrow").array(ids_needed))
    )
    sh = tab.to_pandas()
    sh = sh.groupby(["id", "seq_id", "atom_id"], as_index=False).val_ppm.mean()
    shd = defaultdict(dict)
    for cid, s, at, v in zip(sh.id, sh.seq_id, sh.atom_id, sh.val_ppm):
        shd[cid][(int(s), at)] = v
    n_cmp = n_eq = 0
    keys_bad = []
    for key in matched_keys:
        cid = key2chains[key][0]
        dd = shd.get(cid, {})
        kc = ke = 0
        for a_ in BB5:
            for i, v in enumerate(noref_vals[key][a_]):
                if v is None:
                    continue
                tv = dd.get((i + 1, a_))
                if tv is None:
                    continue
                kc += 1
                ke += abs(tv - v) < 1e-3
        n_cmp += kc
        n_eq += ke
        if kc and ke / kc < 0.95:
            keys_bad.append((key, kc, ke))
    R["value_check"] = {
        "pairs": n_cmp,
        "equal_1e-3": n_eq,
        "frac_equal": n_eq / max(n_cmp, 1),
        "keys_lt95pct_equal": len(keys_bad),
        "bad_examples": keys_bad[:15],
    }

    # ---- compare with the analysis under test
    if OTHER.exists():
        o = json.load(open(OTHER))
        R["compare_other"] = {
            "other_chains_noref_v2": [
                o["trizod_chains"]["chains_in_rbmrb_noref"],
                o["trizod_chains"]["chains_in_rbmrb_v2"],
            ],
            "other_first_reason": o["trizod_chains"]["waterfall_first_reason"],
            "other_overlap": o["overlap"],
        }
    T.drop(columns=["gscores"]).to_parquet(OUT / "chains_verify2.parquet")
    with open(OUT / "results.json", "w") as f:
        json.dump(
            R, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)
        )
    log(
        json.dumps(
            R, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)
        )[:20000]
    )


if __name__ == "__main__":
    sys.exit(main())

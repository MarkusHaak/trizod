"""Adversarial verifier #1 for the rBMRB coverage analysis (analyse_coverage.py).

Independent recomputation from raw files only:
  * rBMRB JSON (noref_v1, lacs_v1, panav_v1, lacs_v2),
  * TriZOD v0.4.1 trizod_dataset.parquet,
  * the NMR-STAR snapshot 2026-11-11 (parsed with an own re-implementation of
    makeshift 0.2.0's line parser ``NMRStarEntry._parse``, NOT pynmrstar, so the
    tag/loop/quoting semantics are makeshift's).

Does not import analyse_coverage.py / build_match.py and does not read their
outputs, except at the very end (``compare``) where its numbers are diffed
against coverage/results.json.

Run: uv run --with pyarrow --with scipy python scripts/rbmrb/verify_coverage_1.py
Out: data/interim/rbmrb-compare-2026-11-27/verify_coverage_1/
"""

from __future__ import annotations

import os
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
DS = ROOT / "data/release/trizod-dataset-v0.4.1/trizod_dataset.parquet"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_coverage_1"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "snapshot_parsed.pkl"  # own cache (written by this script only)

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
KEEP = ["Entity_ID", "Seq_ID", "Auth_seq_ID", "Comp_ID", "Atom_ID", "Atom_type", "Val"]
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
VALUE_RE = re.compile(
    r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+"""
)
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


# --------------------------------------------------------------------------- parser
def ms_parse(path: Path) -> dict:
    """Own re-implementation of makeshift 0.2.0 NMRStarEntry._parse + _restructure."""
    with open(path, errors="replace") as f:
        lines = f.readlines()
    data: dict = {}
    name = None
    insf = False
    tags: dict = {}
    loops: dict = defaultdict(list)

    def flush():
        if insf and name:
            data[name] = {**tags, **loops}

    i, n = 0, len(lines)
    while i < n:
        line = lines[i].strip()
        if line.startswith("save_"):
            flush()
            name = line[5:].strip() or None
            tags, loops = {}, defaultdict(list)
            insf = bool(name)
            i += 1
            continue
        if not insf:
            i += 1
            continue
        if line == "loop_":
            ltags = []
            i += 1
            while i < n and lines[i].strip().startswith("_"):
                ltags.append(lines[i].strip())
                i += 1
            cat = ltags[0].split(".")[0] if ltags else ""
            pre = cat + "."
            keys = [t[len(pre) :] if t.startswith(pre) else t for t in ltags]
            nc = len(ltags)
            buf: list = []
            while i < n:
                dl = lines[i].strip()
                if dl == "stop_":
                    break
                if dl.startswith(";"):
                    text = []
                    after = dl[1:]
                    if after.strip():
                        text.append(after)
                    i += 1
                    while i < n and not lines[i].lstrip().startswith(";"):
                        text.append(lines[i].rstrip("\n"))
                        i += 1
                    buf.append("".join(text))
                    if i < n:
                        tr = lines[i].strip()[1:]
                        if tr.strip():
                            buf.extend(v.strip('"') for v in VALUE_RE.findall(tr))
                        i += 1
                else:
                    if dl:
                        buf.extend(v.strip('"') for v in VALUE_RE.findall(dl))
                    i += 1
                while nc and len(buf) >= nc:
                    vals, buf = buf[:nc], buf[nc:]
                    loops[cat].append(dict(zip(keys, vals)))
            i += 1
            continue
        if line == "stop_":
            i += 1
            continue
        if line.startswith("_"):
            key = line.split()[0].split(".")[-1]
            if len(line.split()) == 1 and i + 1 < n and lines[i + 1].strip() == ";":
                i += 2
                vl = []
                while i < n and lines[i].strip() != ";":
                    vl.append(lines[i].rstrip("\n"))
                    i += 1
                tags[key] = "".join(vl)
                i += 1
            else:
                parts = line.split(None, 1)
                tags[key] = parts[1].strip("\"'") if len(parts) > 1 else ""
                i += 1
            continue
        i += 1
    flush()
    out: dict = {}
    for v in data.values():
        if "Sf_category" in v and "Sf_framecode" in v:
            out.setdefault(v["Sf_category"], {})[v["Sf_framecode"]] = v
    return out


def ms_num(v):
    v = (v or "").strip().strip("'\"")
    if not v or v in (".", "?", "N/A"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return v


def to_num(v):
    """pd.to_numeric(errors='coerce') on a string value."""
    try:
        x = float(v)
        return x
    except (TypeError, ValueError):
        return np.nan


def features(eid: str, d: dict) -> dict:
    """Everything the rBMRB filters need, per entry."""
    f: dict = {"entry_id": eid}
    ents = list(d.get("entity", {}).values())
    f["ent_ids"] = [e.get("ID") for e in ents]
    f["ent_ptype"] = [e.get("Polymer_type") for e in ents]
    f["ent_seq"] = [e.get("Polymer_seq_one_letter_code") for e in ents]
    # assigned chemical shift frames, file order (= makeshift dict order)
    cs = []
    for fc, sf in d.get("assigned_chemical_shifts", {}).items():
        loop = sf.get("_Atom_chem_shift") or []
        rec = {
            "framecode": fc,
            "ID": sf.get("ID"),
            "cond": sf.get("Sample_condition_list_label", "."),
            "has_loop": bool(loop),
        }
        if loop:
            cols = list(loop[0].keys())
            rec["keep_ok"] = all(c in cols for c in KEEP)
            seq_bad = False
            comps = set()
            bb6 = bb5 = False
            for r in loop:
                sv = to_num(r.get("Seq_ID"))
                # Seq_ID -> Int64 -> astype(int): NaN or non-integer raises
                if not np.isfinite(sv) or sv != int(sv):
                    seq_bad = True
                comps.add(r.get("Comp_ID"))
                a = r.get("Atom_ID") or ""
                if a in ("H", "N", "CA", "CB", "C"):
                    bb5 = True
                if a in ("H", "HA", "N", "CA", "CB", "C") or a.startswith("HA"):
                    bb6 = True
            rec.update(seq_bad=seq_bad, comps=comps, bb6=bb6, bb5=bb5)
        cs.append(rec)
    f["cs"] = cs
    # entry information
    ei = list(d.get("entry_information", {}).values())
    meth = []
    for sf in ei:
        for r in sf.get("_Entry_experimental_methods", []):
            meth.append(
                ((r.get("Method") or "") + " " + (r.get("Subtype") or "")).lower()
            )
    f["methods_text"] = meth
    f["exp_subtype"] = ei[0].get("Experimental_method_subtype", ".") if ei else "."
    rel = []
    for sf in ei:
        for r in sf.get("_Release", []):
            rel.append(r.get("Date"))
    f["release_dates"] = rel
    f["orig_release"] = ei[0].get("Original_release_date") if ei else None
    # samples
    comps = []
    for fc, sf in d.get("sample", {}).items():
        for r in sf.get("_Sample_component", []):
            comps.append(
                (fc, r.get("Sample_ID"), r.get("Mol_common_name"), r.get("Entity_ID"))
            )
    f["sample_comps"] = comps
    ps = []
    for sf in d.get("assembly", {}).values():
        for r in sf.get("_Entity_assembly", []):
            if "Physical_state" in r:
                ps.append(r.get("Physical_state"))
    f["phys"] = ps
    f["has_phys_col"] = any(
        "Physical_state" in r
        for sf in d.get("assembly", {}).values()
        for r in sf.get("_Entity_assembly", [])[:1]
    )
    conds = {}
    for fc, sf in d.get("sample_conditions", {}).items():
        row = {}
        for var in sf.get("_Sample_condition_variable", []):
            ct = (var.get("Type") or "").strip("*")
            if not ct or ct in (".", "?"):
                continue
            row[ct] = ms_num(var.get("Val"))
        conds[fc] = row
    f["conds"] = conds
    return f


def parse_snapshot() -> dict:
    if CACHE.exists():
        with open(CACHE, "rb") as fh:  # own cache, written below
            return pickle.load(fh)
    feats = {}
    dirs = sorted(p for p in SNAP.iterdir() if p.is_dir() and p.name.startswith("bmr"))
    for j, p in enumerate(dirs):
        eid = p.name[3:]
        fp = p / f"bmr{eid}_3.str"
        if not fp.exists():
            continue
        feats[eid] = features(eid, ms_parse(fp))
        if j % 2000 == 0:
            print("parsed", j, file=sys.stderr)
    with open(CACHE, "wb") as fh:
        pickle.dump(feats, fh)
    return feats


# --------------------------------------------------------------------------- filters
def has_kw(v):
    if v is None:
        return False
    s = str(v).strip().lower()
    return s not in NULLM and any(k in s for k in DENAT)


def real_ent(v):
    return v is not None and str(v).strip().lower() not in NULLM


def entry_reason(f: dict) -> str | None:
    """First Screening_1 filter that removes the entry (None = passes)."""
    ids = f["ent_ids"]
    # sequences(): ID astype Int64 ('.' would raise; treat as NA)
    uniq = set()
    for x in ids:
        try:
            uniq.add(int(x))
        except (TypeError, ValueError):
            uniq.add("NA")
    if len(uniq) > 1:
        return "multi_entity"
    if not any(pt is not None and "polypeptide" in pt for pt in f["ent_ptype"]):
        return "no_polypeptide"
    frames = [c for c in f["cs"] if c["has_loop"]]
    if not frames or any(not c["keep_ok"] or c["seq_bad"] for c in frames):
        return "no_cs"
    comps = set().union(*(c["comps"] for c in frames))
    if comps - STD3:
        return "modified_residue"
    if any(not set(s) <= STD1 for s in f["ent_seq"] if s is not None):
        return "nonstd_sequence"
    bb = any(c["bb6"] for c in frames)
    if not bb:
        return "no_backbone"
    solid = any("solid" in t for t in f["methods_text"])
    if not solid:
        solid = "solid" in str(f["exp_subtype"]).lower()
    if solid:
        return "solid_state"
    # is_denatured(): per Sample_ID any keyword; mapped onto rows with a real entity
    per = defaultdict(bool)
    for _, sid, mol, _e in f["sample_comps"]:
        if sid is None:
            continue
        per[sid] = per[sid] or has_kw(mol)
    kw = any(
        per.get(sid, False)
        for _, sid, _m, e in f["sample_comps"]
        if real_ent(e) and sid is not None
    )
    phys = any("denatur" in str(p).lower() for p in f["phys"])
    if kw or phys:
        return "denatured"
    if any(len(s) > 500 for s in f["ent_seq"] if s is not None):
        return "too_long"
    return None


NULLV = {".", "", "none", "nan", "na", "n/a", "n.a"}


def p_ph(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in NULLV:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def p_temp(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in NULLV:
        return None
    if "k" in s.lower():
        s = s.lower().replace("k", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def list_records(f: dict):
    """Screening_2 + noref step, per assigned_chemical_shifts frame (k 1-based)."""
    conds = f["conds"]
    allcols = set()
    for r in conds.values():
        allcols |= set(r)
    out = []
    for k, c in enumerate(f["cs"], start=1):
        lab = c["cond"]
        if lab == ".":
            cands = list(conds)
            ok = len(cands) == 1
        else:
            cands = [lab.split("$")[-1]]
            ok = True
        ph = tp = None
        if ok and conds:
            rows = [conds[x] for x in conds if x in cands]  # cond_df order
            if rows:
                ph = rows[0].get("pH", np.nan) if "pH" in allcols else None
                tp = (
                    rows[0].get("temperature", np.nan)
                    if "temperature" in allcols
                    else None
                )
        ph, tp = p_ph(ph), p_temp(tp)
        bb5 = bool(c["has_loop"] and c["bb5"])
        out.append({"k": k, "st_id": c["ID"], "ph": ph, "temp": tp, "bb5": bb5})
    return out


def list_reason(rec: dict, key: str) -> str | None:
    if rec["ph"] is None:
        return "ph_missing"
    if rec["ph"] < 4.5 or rec["ph"] > 8.5:
        return "ph_out"
    if rec["temp"] is None:
        return "temp_missing"
    if rec["temp"] < 293 or rec["temp"] > 313:
        return "temp_out"
    if not rec["bb5"]:
        return "noref_empty"
    if key in MISMATCH9:
        return "mismatch9"
    return None


def release(f: dict):
    ds = sorted(x for x in f["release_dates"] if x and re.match(r"\d{4}-\d\d-\d\d", x))
    if ds:
        return ds[0]
    o = f["orig_release"]
    return o if o and re.match(r"\d{4}-\d\d-\d\d", o) else None


# --------------------------------------------------------------------------- main
def load_rb(name):
    with open(RB / f"bmrb_cs_data_withoffset_{name}.json") as fh:
        return json.load(fh)


def main():
    res: dict = {}
    feats = parse_snapshot()
    print("snapshot entries parsed:", len(feats))
    res["n_snapshot_entries"] = len(feats)

    rb = {}
    for nm in ("noref_v1", "lacs_v1", "panav_v1", "lacs_v2"):
        d = load_rb(nm)
        rb[nm] = d
    keys = {nm: set(rb[nm]["entry_ID"].values()) for nm in rb}
    res["rb_sizes"] = {nm: len(v) for nm, v in keys.items()}
    print(res["rb_sizes"])
    noref = keys["noref_v1"]
    v2 = keys["lacs_v2"]
    noref_seq = {
        rb["noref_v1"]["entry_ID"][i]: rb["noref_v1"]["sequence"][i]
        for i in rb["noref_v1"]["entry_ID"]
    }
    v2_seq = {
        rb["lacs_v2"]["entry_ID"][i]: rb["lacs_v2"]["sequence"][i]
        for i in rb["lacs_v2"]["entry_ID"]
    }
    res["v2_subset_of_noref"] = len(v2 - noref)

    # ---- release dates / dump bound
    rel = {e: release(f) for e, f in feats.items()}
    rb_entries = {k.split("_")[0][3:] for k in noref}
    present = rb_entries & set(feats)
    withdrawn = sorted(rb_entries - set(feats))
    bound = max(rel[e] for e in present if rel[e])
    n_le = sum(1 for e in feats if rel[e] and rel[e] <= bound)
    n_gt = sum(1 for e in feats if rel[e] and rel[e] > bound)
    n_none = sum(1 for e in feats if not rel[e])
    res["dump"] = {
        "bound": bound,
        "n_le": n_le,
        "n_gt": n_gt,
        "n_no_date": n_none,
        "rb_entries": len(rb_entries),
        "rb_entries_withdrawn": len(withdrawn),
        "withdrawn_ids": withdrawn,
    }
    # alternative: Original_release_date only
    orel = {e: f["orig_release"] for e, f in feats.items()}
    b2 = max(orel[e] for e in present if orel[e] and orel[e] != ".")
    res["dump"]["bound_orig_release_only"] = b2
    res["dump"]["n_gt_orig_release_only"] = sum(
        1 for e in feats if orel[e] and orel[e] != "." and orel[e] > b2
    )
    print(res["dump"])

    # ---- reproduce filters
    ereason = {e: entry_reason(f) for e, f in feats.items()}
    lrecs = {e: list_records(f) for e, f in feats.items()}
    pred = set()
    lreason = {}  # (eid, k) -> reason
    for e, f in feats.items():
        for r in lrecs[e]:
            key = f"bmr{e}_{r['k']}"
            rs = ereason[e] or list_reason(r, key)
            lreason[(e, r["k"])] = rs
            if rs is None:
                pred.add(key)
    pre = {e for e in feats if rel[e] and rel[e] <= bound}
    pred_pre = {k for k in pred if k.split("_")[0][3:] in pre}
    noref_present = {k for k in noref if k.split("_")[0][3:] in feats}
    noref_pre = {k for k in noref_present if k.split("_")[0][3:] in pre}
    fp = sorted(pred_pre - noref)
    fn = sorted(noref_pre - pred_pre)
    res["reproduction"] = {
        "pred_pre": len(pred_pre),
        "noref_present_pre": len(noref_pre),
        "tp": len(pred_pre & noref),
        "fp": len(fp),
        "fn": len(fn),
        "fp_examples": fp[:30],
        "fn_examples": fn[:30],
        "fn_reasons": Counter(
            lreason.get((k.split("_")[0][3:], int(k.split("_")[1])), "no_such_frame")
            or "pass"
            for k in fn
        ),
        "noref_post_bound": len(noref_present - noref_pre),
    }
    # entry waterfall on pre-dump entries (+ all)
    wf_pre = Counter(ereason[e] or "pass" for e in pre)
    wf_all = Counter(ereason[e] or "pass" for e in feats)
    res["entry_waterfall_pre"] = dict(wf_pre)
    res["entry_waterfall_all"] = dict(wf_all)
    # list waterfall (pre-dump, entry-pass)
    lw = Counter()
    for e in pre:
        if ereason[e] is None:
            for r in lrecs[e]:
                lw[list_reason(r, f"bmr{e}_{r['k']}") or "pass"] += 1
    res["list_waterfall_pre"] = dict(lw)
    print(json.dumps(res["reproduction"], default=str)[:1500])
    print(res["entry_waterfall_pre"], res["list_waterfall_pre"])

    # ---- TriZOD
    tz = pq.read_table(
        DS,
        columns=[
            "id",
            "entry_id",
            "st_id",
            "entity_id",
            "entity_assem_id",
            "sequence",
            "gscores",
            "split",
            "train_tier",
            "is_bound",
            "n_entities",
            "physical_state",
        ],
    ).to_pandas()
    tz["key2"] = list(zip(tz.entry_id, tz.st_id))
    by2 = tz.groupby("key2").indices
    res["n_trizod"] = len(tz)

    def match(keyset, seqmap):
        st = Counter()
        matched = {}
        rel_seq = Counter()
        unmatched = []
        for key in keyset:
            e, k = key.split("_")[0][3:], int(key.split("_")[1])
            if e not in feats:
                st["withdrawn"] += 1
                unmatched.append((key, "withdrawn"))
                continue
            cs = feats[e]["cs"]
            if k > len(cs):
                st["no_frame"] += 1
                unmatched.append((key, "no_frame"))
                continue
            sid = cs[k - 1]["ID"]
            idx = by2.get((e, sid))
            if idx is None:
                if (tz.entry_id == e).any():
                    st["list_not_in_trizod"] += 1
                    unmatched.append((key, "list_not_in_trizod"))
                else:
                    st["entry_not_in_trizod"] += 1
                    unmatched.append((key, "entry_not_in_trizod"))
                continue
            st["matched"] += 1
            matched[key] = (e, sid, list(idx))
            rs = seqmap[key]
            tseqs = set(tz.sequence.iloc[list(idx)])
            rel_seq[
                "identical"
                if rs in tseqs
                else (
                    "upper_identical"
                    if rs.upper() in {s.upper() for s in tseqs}
                    else "differs"
                )
            ] += 1
        return st, matched, rel_seq, unmatched

    st_n, m_n, rs_n, un_n = match(noref, noref_seq)
    st_v, m_v, rs_v, un_v = match(v2, v2_seq)
    res["match_noref"] = {**st_n, "seq": dict(rs_n)}
    res["match_v2"] = {**st_v, "seq": dict(rs_v)}
    res["v2_unmatched"] = Counter(r for _, r in un_v)
    # are the unmatched present lists predicted-pass by my filters?
    res["noref_unmatched_present_pred_pass"] = sum(
        1 for k, r in un_n if r != "withdrawn" and k in pred
    )
    pd.DataFrame(un_n, columns=["key", "reason"]).to_csv(
        OUT / "noref_unmatched.tsv", sep="\t", index=False
    )
    print("match noref", res["match_noref"], "v2", res["match_v2"], res["v2_unmatched"])

    # ---- chain coverage
    in_n = set()
    for e, sid, idx in m_n.values():
        in_n.update(idx)
    in_v = set()
    for e, sid, idx in m_v.values():
        in_v.update(idx)
    tz["in_rbmrb"] = [i in in_n for i in range(len(tz))]
    tz["in_v2"] = [i in in_v for i in range(len(tz))]
    res["chains_in_noref"] = int(tz.in_rbmrb.sum())
    res["chains_in_v2"] = int(tz.in_v2.sum())
    res["lists_multi_candidate"] = sum(1 for v in m_n.values() if len(v[2]) > 1)

    # first reason for chains not in v2
    def chain_reason(row):
        if row.in_v2:
            return "in_v2"
        if row.in_rbmrb:
            return "noref_dropped_by_reref"
        e = row.entry_id
        if e not in feats:
            return "entry_not_in_snapshot"
        if rel[e] and rel[e] > bound:
            return "after_dump"
        if ereason[e]:
            return ereason[e]
        ks = [r for r in lrecs[e] if r["st_id"] == row.st_id]
        if not ks:
            return "no_list_with_st_id"
        r = ks[0]
        return list_reason(r, f"bmr{e}_{r['k']}") or "unexplained_pred_pass"

    tz["reason"] = [chain_reason(r) for r in tz.itertuples()]
    res["chain_waterfall"] = dict(Counter(tz.reason))
    print(res["chains_in_noref"], res["chains_in_v2"], res["chain_waterfall"])
    # dropped by which reref
    drop = Counter()
    for key, (e, sid, idx) in m_n.items():
        if key in v2:
            continue
        lab = ("L" if key not in keys["lacs_v1"] else "") + (
            "P" if key not in keys["panav_v1"] else ""
        )
        for i in idx:
            if not tz.in_v2.iloc[i]:
                drop[lab or "neither?"] += 1
    res["reref_drop_chains"] = dict(drop)
    # after-dump chains that would pass every filter today
    ad = tz[tz.reason == "after_dump"]
    npass = 0
    for r in ad.itertuples():
        e = r.entry_id
        ks = [x for x in lrecs[e] if x["st_id"] == r.st_id]
        if (
            ereason[e] is None
            and ks
            and list_reason(ks[0], f"bmr{e}_{ks[0]['k']}") is None
        ):
            npass += 1
    res["after_dump_pred_pass"] = npass
    res["multi_entity_is_bound"] = int(
        tz[tz.reason == "multi_entity"].is_bound.fillna(False).sum()
    )

    # ---- tiers
    order = ["unfiltered", "tolerant", "moderate", "strict"]
    tiers = {}
    for t in order:
        ok = order[order.index(t) :]
        sub = tz[(tz.split == "train") & tz.train_tier.isin(ok)]
        tiers[t] = {
            "n": len(sub),
            "in_noref": int(sub.in_rbmrb.sum()),
            "in_v2": int(sub.in_v2.sum()),
            "pct": round(100 * sub.in_rbmrb.mean(), 1),
            "reasons_out": dict(Counter(sub[~sub.in_rbmrb].reason)),
        }
    sub = tz[tz.split == "test_trizod"]
    tiers["test_trizod"] = {
        "n": len(sub),
        "in_noref": int(sub.in_rbmrb.sum()),
        "in_v2": int(sub.in_v2.sum()),
    }
    res["tiers"] = tiers

    # ---- disorder
    g = tz.gscores.map(lambda a: np.asarray(a, dtype=float))
    tz["n_sc"] = g.map(lambda a: int(np.isfinite(a).sum()))
    tz["n_dis"] = g.map(lambda a: int((a >= 0.35).sum()))
    rng = np.random.default_rng(20261127)

    def share(mask, boot=True):
        s = tz[mask]
        v = s.n_dis.sum() / s.n_sc.sum()
        out = {
            "share": round(100 * v, 2),
            "n_chains": int(len(s)),
            "n_sc": int(s.n_sc.sum()),
        }
        if boot and len(s):
            a, b = s.n_dis.to_numpy(), s.n_sc.to_numpy()
            bs = []
            for _ in range(1000):
                ii = rng.integers(0, len(s), len(s))
                bs.append(a[ii].sum() / b[ii].sum())
            out["ci"] = [
                round(100 * float(np.percentile(bs, 2.5)), 2),
                round(100 * float(np.percentile(bs, 97.5)), 2),
            ]
        return out

    dis = {
        "all": share(np.ones(len(tz), bool)),
        "in_rbmrb": share(tz.in_rbmrb.values),
        "in_v2": share(tz.in_v2.values),
        "not_in_rbmrb": share(~tz.in_rbmrb.values),
    }
    for rsn in ("denatured", "temp_out", "after_dump", "multi_entity", "solid_state"):
        dis[f"reason={rsn}"] = share((tz.reason == rsn).values, boot=False)
    for t in ("moderate", "strict"):
        ok = order[order.index(t) :]
        base = (tz.split == "train") & tz.train_tier.isin(ok)
        dis[f"{t}_in"] = share((base & tz.in_rbmrb).values, boot=False)
        dis[f"{t}_out"] = share((base & ~tz.in_rbmrb).values, boot=False)
    res["disorder"] = dis

    # ---- residue overlap
    tot_sc = int(tz.n_sc.sum())
    res["scored_total"] = tot_sc
    res["scored_share_in_rbmrb"] = round(100 * tz[tz.in_rbmrb].n_sc.sum() / tot_sc, 2)
    res["scored_share_in_v2"] = round(100 * tz[tz.in_v2].n_sc.sum() / tot_sc, 2)
    nr = rb["noref_v1"]
    idx_of = {nr["entry_ID"][i]: i for i in nr["entry_ID"]}
    atoms = ["H", "N", "CA", "CB", "C"]
    cnt_n = cnt_v = 0
    for key, (e, sid, idx) in m_n.items():
        i = idx_of[key]
        seq = nr["sequence"][i]
        has = np.zeros(len(seq), bool)
        for a in atoms:
            arr = nr[a][i]
            has |= np.array([x is not None for x in arr], bool)
        sc = np.zeros(len(seq), bool)
        for j in idx:
            if tz.sequence.iloc[j] == seq:
                sc |= np.isfinite(g.iloc[j])
        c = int((has & sc).sum())
        cnt_n += c
        if key in v2:
            cnt_v += c
    res["overlap_residues_noref"] = cnt_n
    res["overlap_residues_v2"] = cnt_v

    # ---- secondary claims (disagreement table)
    ex = {}
    tz2 = pq.read_table(
        DS, columns=["ph", "temperature", "temperature_placeholder"]
    ).to_pandas()
    for c in tz2:
        tz[c] = tz2[c].values

    def lrec(row):
        ks = [x for x in lrecs.get(row.entry_id, []) if x["st_id"] == row.st_id]
        return ks[0] if ks else None

    t_out = tz[tz.reason == "temp_out"]
    rt = np.array([lrec(r)["temp"] for r in t_out.itertuples()], float)
    ex["temp_out_below_293"] = int((rt < 293).sum())
    ex["temp_out_above_313"] = int((rt > 313).sum())
    ex["temp_out_eq_273"] = int((rt == 273).sum())
    ex["temp_out_lt_100"] = int((rt < 100).sum())
    ex["temp_out_top_values"] = Counter(rt.tolist()).most_common(6)
    p_out = tz[tz.reason == "ph_out"]
    rp = np.array([lrec(r)["ph"] for r in p_out.itertuples()], float)
    ex["ph_out_below"] = int((rp < 4.5).sum())
    ex["ph_out_above"] = int((rp > 8.5).sum())
    tph = p_out.ph.to_numpy(float)
    ex["ph_out_trizod_ph_also_out"] = int(((tph < 4.5) | (tph > 8.5)).sum())
    ex["ph_out_trizod_ph_null"] = int(np.isnan(tph).sum())
    ex["ph_out_(3,4]"] = int(((rp > 3) & (rp <= 4)).sum())
    ex["ph_out_<=3"] = int((rp <= 3).sum())
    pm = tz[tz.reason == "ph_missing"]
    ex["ph_missing_trizod_ph_7"] = int((pm.ph == 7.0).sum())
    ns = tz[tz.reason == "nonstd_sequence"]
    ex["nonstd_seq_chains_with_X_in_bmrb_seq"] = int(
        sum(any("X" in (q or "") for q in feats[e]["ent_seq"]) for e in ns.entry_id)
    )
    # both-read agreement
    both_t = [
        (lrec(r)["temp"], r.temperature)
        for r in tz.itertuples()
        if lrec(r) and lrec(r)["temp"] is not None and not pd.isna(r.temperature)
    ]
    ex["temp_both_read"] = len(both_t)
    ex["temp_agree_0.5K"] = int(sum(abs(a - b) <= 0.5 for a, b in both_t))
    both_p = [
        (lrec(r)["ph"], r.ph)
        for r in tz.itertuples()
        if lrec(r) and lrec(r)["ph"] is not None and not pd.isna(r.ph)
    ]
    ex["ph_both_read"] = len(both_p)
    ex["ph_agree_0.01"] = int(sum(abs(a - b) <= 0.01 for a, b in both_p))
    ex["after_dump_lists"] = int(tz[tz.reason == "after_dump"].key2.nunique())
    ex["noref_unmatched_present_pred_pass"] = res["noref_unmatched_present_pred_pass"]
    ex["entries_released_on_bound"] = sum(1 for e in feats if rel[e] == bound)
    res["extras"] = ex
    print(json.dumps(ex, indent=1, default=str))

    # ---- final comparison with the analysis' results.json (read only now)
    try:
        with open(OUT.parent / "coverage/results.json") as fh:
            theirs = json.load(fh)
        res["their_top_keys"] = sorted(theirs)[:50]
    except FileNotFoundError:
        pass

    with open(OUT / "results.json", "w") as fh:
        json.dump(
            res,
            fh,
            indent=1,
            default=lambda o: dict(o) if isinstance(o, Counter) else str(o),
        )
    tz.drop(columns=["gscores", "key2"]).to_parquet(OUT / "chains.parquet")
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "tiers",
                    "disorder",
                    "overlap_residues_noref",
                    "overlap_residues_v2",
                    "scored_total",
                    "scored_share_in_rbmrb",
                    "scored_share_in_v2",
                    "reref_drop_chains",
                    "after_dump_pred_pass",
                    "multi_entity_is_bound",
                )
            },
            indent=1,
            default=str,
        )
    )


if __name__ == "__main__":
    main()

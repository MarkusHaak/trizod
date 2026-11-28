"""Adversarial verifier #2 for the deposited-shift parity claims (rBMRB noref vs TriZOD).

Independent of analyse_deposited.py / build_match.py: starts from the raw files only.
  * rBMRB: noref_v1 / lacs_v1 / panav_v1 JSON (column-oriented pandas JSON).
  * TriZOD: trizod_dataset.parquet + trizod_shifts.parquet (pyarrow pushdown).
  * Snapshot: data/raw/bmrb_entries_2026-11-11/bmr<ID>/bmr<ID>_3.str via pynmrstar.

The only piece reused from the earlier analysis is makeshift's bmrb_stats.csv (data, the
5-SD table); it is cross-checked against rBMRB's own nulls here.

Run from the worktree root:
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_deposited_2.py
Outputs: data/interim/rbmrb-compare-2026-11-27/verify_deposited_2/{results.json,cells.tsv}
"""

from __future__ import annotations

import os
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pynmrstar

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_deposited_2"
STATS = (
    ROOT / "data/interim/rbmrb-compare-2026-11-27/deposited/makeshift_bmrb_stats.csv"
)
OUT.mkdir(parents=True, exist_ok=True)

BB = ["H", "N", "CA", "CB", "C"]
ALL6 = BB + ["HA"]
EXACT = 1e-6
T2O = {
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
O2T = {v: k for k, v in T2O.items()}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_json(name, cols):
    with open(RB / name) as f:
        d = json.load(f)
    out = {c: d[c] for c in cols if c in d}
    del d
    return out


def isnum(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


# ---------------------------------------------------------------- rBMRB
log("loading noref_v1")
noref = load_json(
    "bmrb_cs_data_withoffset_noref_v1.json", ["entry_ID", "sequence"] + BB
)
rb = {}  # key 'bmrID_k' -> dict
for r, key in noref["entry_ID"].items():
    rb[key] = {"seq": noref["sequence"][r], **{a: noref[a][r] for a in BB}}
del noref
assert len(rb) == 7758, len(rb)
log("rBMRB noref lists", len(rb))

log("loading lacs_v1")
lacs = load_json("bmrb_cs_data_withoffset_lacs_v1.json", ["entry_ID", "N"])
lacs_N = {lacs["entry_ID"][r]: lacs["N"][r] for r in lacs["entry_ID"]}
del lacs
log("loading panav_v1")
pan = load_json(
    "bmrb_cs_data_withoffset_panav_v1.json",
    ["entry_ID", "sequence", "offset", "HA", "HA_flag"] + BB,
)
panav = {}
for r, key in pan["entry_ID"].items():
    panav[key] = {
        "seq": pan["sequence"][r],
        "offset": pan["offset"][r],
        "HA_flag": pan["HA_flag"][r],
        **{a: pan[a][r] for a in BB + ["HA"]},
    }
del pan
log("panav_v1 lists", len(panav))

# ---------------------------------------------------------------- stats table (5-SD rule)
stats = {}
with open(STATS) as f:
    for row in csv.DictReader(f):
        stats[(row["residue"], row["atom"])] = (float(row["mean"]), float(row["std"]))


def rule_flag(res1, atom, v):
    st = stats.get((O2T.get(res1, "?"), atom))
    if st is None:
        return True
    return abs(v - st[0]) > 5 * st[1]


# ---------------------------------------------------------------- TriZOD
log("loading TriZOD dataset")
ds = pq.read_table(
    REL / "trizod_dataset.parquet",
    columns=[
        "id",
        "entry_id",
        "st_id",
        "entity_assem_id",
        "entity_id",
        "sequence",
        "split",
    ],
).to_pylist()
by_entry_st = defaultdict(list)
by_entry = defaultdict(list)
for row in ds:
    by_entry_st[(row["entry_id"], row["st_id"])].append(row)
    by_entry[row["entry_id"]].append(row)

rb_entries = {k.split("_")[0][3:] for k in rb}
want_ids = sorted({row["id"] for e in rb_entries for row in by_entry.get(e, [])})
log("TriZOD chains in rBMRB entries (any st_id)", len(want_ids))

log("loading TriZOD shifts (pushdown)")
t = pq.read_table(
    REL / "trizod_shifts.parquet",
    columns=["id", "seq_id", "atom_id", "val_ppm"],
    filters=[("atom_id", "in", BB + ["HA", "HA2", "HA3"])],
)
t = t.filter(pc.is_in(t["id"], value_set=__import__("pyarrow").array(want_ids)))
log("shift rows kept", t.num_rows)
# chain -> atom -> seq_id -> [values]
tz_rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for cid, sid, at, v in zip(
    t["id"].to_pylist(),
    t["seq_id"].to_pylist(),
    t["atom_id"].to_pylist(),
    t["val_ppm"].to_pylist(),
):
    if v is None:
        continue
    a = "HA" if at in ("HA2", "HA3") else at
    tz_rows[cid][a][sid].append(v)
del t
n_dup_within_chain = Counter()
for cid, d in tz_rows.items():
    for a, m in d.items():
        for sid, vs in m.items():
            if a != "HA" and len(vs) > 1:
                n_dup_within_chain[a] += 1
log(
    "TriZOD within-chain duplicate (seq_id, atom) for BB atoms",
    dict(n_dup_within_chain),
)


def chain_mean(cid, a, sid):
    vs = tz_rows.get(cid, {}).get(a, {}).get(sid)
    return sum(vs) / len(vs) if vs else None


# ---------------------------------------------------------------- snapshot
def read_snapshot(bmrid):
    p = SNAP / f"bmr{bmrid}" / f"bmr{bmrid}_3.str"
    if not p.exists():
        return None
    e = pynmrstar.Entry.from_file(str(p))
    lists = []
    for sf in e.get_saveframes_by_category("assigned_chemical_shifts"):
        sfid = sf.get_tag("ID")
        sfid = sfid[0] if sfid else None
        try:
            lp = sf.get_loop("_Atom_chem_shift")
        except KeyError:
            lists.append({"st_id": sfid, "rows": None})
            continue
        tags = [t_.lower() for t_ in lp.tags]
        need = [
            "entity_assembly_id",
            "entity_id",
            "seq_id",
            "comp_id",
            "atom_id",
            "val",
            "ambiguity_code",
        ]
        idx = {n: (tags.index(n) if n in tags else None) for n in need}
        rows = []
        for d in lp.data:
            rows.append({n: (d[i] if i is not None else None) for n, i in idx.items()})
        lists.append({"st_id": sfid, "rows": rows})
    seqs = []
    for sf in e.get_saveframes_by_category("entity"):
        s = sf.get_tag("Polymer_seq_one_letter_code")
        seqs.append("".join(s[0].split()) if s and s[0] not in (".", "?") else None)
    return {"lists": lists, "entity_seqs": seqs}


def tofloat(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def snap_arrays(rows):
    """makeshift-style: all rows pooled per (Seq_ID, atom) ignoring assembly; HA2/HA3->HA.
    Also per-assembly pooled arrays."""
    pooled = defaultdict(lambda: defaultdict(list))
    per_asm = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    comp = {}
    for r in rows:
        at = r["atom_id"]
        a = "HA" if at in ("HA2", "HA3") else at
        if a not in ALL6:
            continue
        v = tofloat(r["val"])
        try:
            sid = int(r["seq_id"])
        except (TypeError, ValueError):
            continue
        if v is None:
            continue
        pooled[a][sid].append((v, r["entity_assembly_id"], r["ambiguity_code"]))
        per_asm[r["entity_assembly_id"]][a][sid].append(v)
        comp[sid] = r["comp_id"]
    return pooled, per_asm, comp


# ---------------------------------------------------------------- main loop
res = {"n_rb_lists": len(rb)}
mapping = Counter()
cells = []  # non-exact rows for the TSV
views = ["listmean", "pooled", "rep"]
cnt = {v: {a: Counter() for a in ALL6} for v in views}
cnt_rb_snap = {a: Counter() for a in ALL6}  # rBMRB vs snapshot (makeshift-style + rule)
cnt_tz_snap = {a: Counter() for a in ALL6}  # TriZOD per-chain vs snapshot per-assembly
per_list = {}
offset_raw_keys = Counter()
unmatched_other_st = {}
pro = Counter()
pro_lists = set()
panav_sign = Counter()
offset_keys = Counter()
zero_vals = Counter()
best_st_check = Counter()
k_skipnoloop = Counter()
gly_ha = Counter()
seq_checks = Counter()
rule_vs_null = Counter()
panav_x = Counter()
diff_bins = Counter()

for p in panav.values():
    offset_keys[
        tuple(sorted(k for k, v in (p["offset"] or {}).items() if v is not None))
    ] += 1
    offset_raw_keys[tuple(sorted((p["offset"] or {}).keys()))] += 1

t0 = time.time()
for i, (key, R) in enumerate(sorted(rb.items())):
    if i % 1000 == 0:
        log(f"list {i}/{len(rb)} {time.time() - t0:.0f}s")
    bmrid, k = key[3:].split("_")
    k = int(k)
    seq = R["seq"]
    L = len(seq)
    for a in BB:
        for v in R[a]:
            if v == 0:
                zero_vals["rb_" + a] += 1
    snap = read_snapshot(bmrid)
    if snap is None:
        mapping["not_in_snapshot"] += 1
        continue
    lists = snap["lists"]
    if k > len(lists):
        mapping["k_beyond_snapshot_lists"] += 1
        continue
    # alternative index ignoring saveframes without a shift loop (makeshift skips them in
    # ChemicalShifts, but Screening_2 enumerates entry_data keys)
    if any(x["rows"] is None for x in lists):
        k_skipnoloop["entries_with_loopless_shift_frames"] += 1
    L_k = lists[k - 1]
    st = L_k["st_id"]
    if L_k["rows"] is None:
        mapping["kth_list_has_no_loop"] += 1
        continue
    pooled, per_asm, comp = snap_arrays(L_k["rows"])
    # sequence checks vs snapshot
    es = snap["entity_seqs"]
    seq_checks["rb_seq_eq_snapshot_entity1"] += int(
        bool(es) and es[0] is not None and es[0].upper() == seq.upper()
    )
    cands_all = by_entry_st.get((bmrid, st), [])
    cands = [c for c in cands_all if c["sequence"] == seq]
    if not cands_all:
        mapping["no_trizod_chain_for_entry_st"] += 1
        # is there ANY TriZOD chain for the entry?
        if by_entry.get(bmrid):
            mapping["  ...but entry has TriZOD chains on other st_id"] += 1
            best = {}
            for c in by_entry[bmrid]:
                ex = tot = 0
                if c["sequence"] != seq:
                    best[c["id"]] = "seq_differs"
                    continue
                for a in BB:
                    for pos in range(L):
                        rv = R[a][pos]
                        tv_ = chain_mean(c["id"], a, pos + 1)
                        if rv is None or tv_ is None:
                            continue
                        tot += 1
                        ex += abs(rv - tv_) < EXACT
                best[c["id"]] = f"{ex}/{tot}"
            unmatched_other_st[key] = {"kth_st_id": st, "chains": best}
        continue
    if not cands:
        mapping["trizod_chain_but_sequence_differs"] += 1
        c0 = cands_all[0]["sequence"]
        cells.append(
            {
                "key": key,
                "kind": "seq_mismatch",
                "atom": "",
                "pos": "",
                "rb": len(seq),
                "tz": len(c0),
                "note": f"{seq[:30]}|{c0[:30]}",
            }
        )
        continue
    mapping["matched"] += 1
    if len(cands) < len(cands_all):
        mapping["matched_but_some_candidates_seq_differ"] += 1
    cands = sorted(
        cands, key=lambda c: (int(c["entity_assem_id"]), int(c["entity_id"]))
    )
    rep = cands[0]["id"]
    cids = [c["id"] for c in cands]
    if len(cids) > 1:
        mapping["matched_multi_chain"] += 1

    # mapping sanity: does another st_id of this entry fit rBMRB better than the k-th one?
    others = defaultdict(list)
    for c in by_entry.get(bmrid, []):
        if c["sequence"] == seq:
            others[c["st_id"]].append(c["id"])
    if len(others) > 1:
        score = {}
        for s_, ids in others.items():
            ex = tot = 0
            for a in BB:
                for pos in range(L):
                    rv = R[a][pos]
                    if rv is None:
                        continue
                    tv = chain_mean(ids[0], a, pos + 1)
                    if tv is None:
                        continue
                    tot += 1
                    ex += abs(rv - tv) < EXACT
            score[s_] = ex / tot if tot else 0
        best = max(score, key=score.get)
        if score[best] > score.get(st, 0) + 1e-9:
            best_st_check["other_st_fits_better"] += 1
            cells.append(
                {
                    "key": key,
                    "kind": "st_better_elsewhere",
                    "atom": "",
                    "pos": "",
                    "rb": st,
                    "tz": best,
                    "note": json.dumps(score),
                }
            )
        else:
            best_st_check["kth_st_is_best"] += 1

    pl = Counter()
    P = panav.get(key)
    for a in ALL6:
        rbarr = R[a] if a in BB else (P["HA"] if P else None)
        if rbarr is None:
            continue
        assert len(rbarr) == L
        for pos in range(L):
            sid = pos + 1
            rv = rbarr[pos]
            # TriZOD views
            per = [chain_mean(c, a, sid) for c in cids]
            per_ok = [x for x in per if x is not None]
            tv = {
                "rep": per[0],
                "listmean": sum(per_ok) / len(per_ok) if per_ok else None,
            }
            allv = [v for c in cids for v in tz_rows.get(c, {}).get(a, {}).get(sid, [])]
            tv["pooled"] = sum(allv) / len(allv) if allv else None
            for vname in views:
                x = tv[vname]
                if rv is None and x is None:
                    continue
                if rv is None:
                    kind = "tz_only"
                elif x is None:
                    kind = "rb_only"
                else:
                    d = abs(rv - x)
                    kind = "exact" if d < EXACT else "differ"
                    if vname == "listmean" and kind == "differ":
                        diff_bins["(1e-6,5e-4)" if d < 5e-4 else ">=5e-4"] += 1
                cnt[vname][a][kind] += 1
                if vname == "listmean":
                    pl[kind if a in BB else "HA_" + kind] += 1
                if kind != "exact":
                    # snapshot diagnosis
                    sp = pooled[a].get(sid, [])
                    spm = sum(v for v, _, _ in sp) / len(sp) if sp else None
                    flag5 = (
                        rule_flag(seq[pos], a, x)
                        if (a in BB and x is not None)
                        else None
                    )
                    haflag = (
                        P["HA_flag"][pos]
                        if (a == "HA" and P and P["HA_flag"])
                        else None
                    )
                    cells.append(
                        {
                            "key": key,
                            "kind": f"{vname}:{kind}",
                            "atom": a,
                            "pos": sid,
                            "res": seq[pos],
                            "rb": rv,
                            "tz": x,
                            "snap_pooled_mean": spm,
                            "snap_n": len(sp),
                            "snap_asm": ",".join(sorted({str(s) for _, s, _ in sp})),
                            "snap_amb": ",".join(sorted({str(s) for _, _, s in sp})),
                            "rule5sd": flag5,
                            "panav_HA_flag": haflag,
                            "rb_eq_snap": (
                                rv is not None
                                and spm is not None
                                and abs(rv - spm) < EXACT
                            ),
                            "tz_eq_snap": (
                                x is not None
                                and spm is not None
                                and abs(x - spm) < EXACT
                            ),
                            "n_chains": len(cids),
                        }
                    )
            # rBMRB vs snapshot reproduced with the makeshift recipe (+5-SD rule on BB)
            sp = pooled[a].get(sid, [])
            spm = sum(v for v, _, _ in sp) / len(sp) if sp else None
            pred = spm
            if a in BB and spm is not None and rule_flag(seq[pos], a, spm):
                pred = None
                rule_vs_null["rule_flags_snap_value"] += 1
                rule_vs_null[
                    "...and_rb_null" if rv is None else "...but_rb_has_value"
                ] += 1
            if rv is None and pred is None:
                pass
            elif rv is None:
                cnt_rb_snap[a]["snap_only"] += 1
            elif pred is None:
                cnt_rb_snap[a]["rb_only"] += 1
            else:
                cnt_rb_snap[a]["exact" if abs(rv - pred) < EXACT else "differ"] += 1
                if a in BB:
                    pl["rbsnap_pairs"] += 1
                    pl["rbsnap_exact"] += abs(rv - pred) < EXACT
            # proline N
            if a == "N" and seq[pos] == "P":
                pro["noref"] += rv is not None
                pro["lacs_v1"] += (
                    isnum(lacs_N.get(key, [None] * L)[pos]) if lacs_N.get(key) else 0
                )
                pro["panav_v1"] += isnum(P["N"][pos]) if P else 0
                pro["tz_rep"] += tv["rep"] is not None
                pro["tz_listmean"] += tv["listmean"] is not None
                pro["snapshot"] += spm is not None
                if tv["listmean"] is not None:
                    pro_lists.add(key)
            if a == "H" and seq[pos] == "P":
                pro["H_noref"] += rv is not None
                pro["H_tz_listmean"] += tv["listmean"] is not None
            # Gly HA
            if (
                a == "HA"
                and seq[pos] == "G"
                and rv is not None
                and tv["listmean"] is not None
            ):
                gly_ha["pairs"] += 1
                gly_ha["exact"] += abs(rv - tv["listmean"]) < EXACT
            # PANAV raw cross-check / sign
            if a in BB and P is not None and isnum(P[a][pos]):
                off = (P["offset"] or {}).get(a)
                off = 0.0 if off is None else off
                if rv is not None:
                    panav_sign["minus_eq_noref"] += abs(P[a][pos] - off - rv) < 1e-4
                    panav_sign["plus_eq_noref"] += abs(P[a][pos] + off - rv) < 1e-4
                    panav_sign["pairs"] += 1
                elif tv["listmean"] is not None:
                    panav_x["noref_null_panav_present_tz_present"] += 1
                    panav_x["...raw_eq_tz"] += (
                        abs(P[a][pos] - off - tv["listmean"]) < 1e-4
                    )
                    panav_x["...rule_flags"] += rule_flag(seq[pos], a, tv["listmean"])
        # TriZOD per chain vs snapshot (by the chain's own assembly)
    for c in cands:
        asm = c["entity_assem_id"]
        arr = per_asm.get(asm, {})
        for a in ALL6:
            sids = set(arr.get(a, {}).keys()) | set(
                tz_rows.get(c["id"], {}).get(a, {}).keys()
            )
            for sid in sids:
                sv = arr.get(a, {}).get(sid)
                sm = sum(sv) / len(sv) if sv else None
                tm = chain_mean(c["id"], a, sid)
                if sm is None:
                    cnt_tz_snap[a]["tz_only"] += 1
                elif tm is None:
                    cnt_tz_snap[a]["snap_only"] += 1
                else:
                    cnt_tz_snap[a]["exact" if abs(sm - tm) < EXACT else "differ"] += 1
    per_list[key] = pl

log("loop done", f"{time.time() - t0:.0f}s")


def summ(c):
    pairs = c["exact"] + c["differ"]
    return {
        "pairs": pairs,
        "exact": c["exact"],
        "differ": c["differ"],
        "exact_pct": round(100 * c["exact"] / pairs, 4) if pairs else None,
        "rb_only": c["rb_only"],
        "tz_only": c["tz_only"],
    }


for vname in views:
    res[f"view_{vname}"] = {a: summ(cnt[vname][a]) for a in ALL6}
    tot = Counter()
    for a in BB:
        tot.update(cnt[vname][a])
    res[f"view_{vname}"]["5atoms"] = summ(tot)
res["mapping"] = dict(mapping)
res["k_frame_note"] = dict(k_skipnoloop)
res["best_st_check"] = dict(best_st_check)
res["seq_checks"] = dict(seq_checks)
res["within_chain_dup_BB"] = dict(n_dup_within_chain)
res["diff_bins_listmean"] = dict(diff_bins)
res["rb_vs_snapshot_makeshift_recipe"] = {a: dict(c) for a, c in cnt_rb_snap.items()}
res["tz_chain_vs_snapshot_assembly"] = {a: dict(c) for a, c in cnt_tz_snap.items()}
res["rule_vs_null"] = dict(rule_vs_null)
res["proline"] = {
    **dict(pro),
    "lists_with_tz_proN": len(pro_lists),
    "stats_has_PRO_N": ("PRO", "N") in stats,
    "stats_has_PRO_H": ("PRO", "H") in stats,
}
res["panav_sign"] = dict(panav_sign)
res["panav_raw_crosscheck"] = dict(panav_x)
res["panav_offset_keysets"] = {"+".join(k): v for k, v in offset_keys.items()}
res["gly_ha_listmean"] = dict(gly_ha)
res["zero_values"] = dict(zero_vals)

# list-level
full = sum(
    1
    for pl in per_list.values()
    if all(pl[k] == 0 for k in ("differ", "rb_only", "tz_only"))
)
res["lists_fully_exact_5atoms_listmean"] = full
DRIFT = {"bmr50751_1", "bmr52108_2", "bmr52977_1"}
sv = Counter()
for k_, pl in per_list.items():
    if k_ not in DRIFT:
        sv["lists"] += 1
        sv["pairs"] += pl["exact"] + pl["differ"]
        sv["exact"] += pl["exact"]
        sv["differ"] += pl["differ"]
        sv["rb_only"] += pl["rb_only"]
        sv["tz_only"] += pl["tz_only"]
res["same_version_5atoms"] = dict(sv)
res["rb_vs_snap_fraction_by_list_lt_1"] = {
    k_: f"{pl['rbsnap_exact']}/{pl['rbsnap_pairs']}"
    for k_, pl in per_list.items()
    if pl["rbsnap_pairs"] and pl["rbsnap_exact"] < pl["rbsnap_pairs"]
}
res["unmatched_entries_with_other_st_chains"] = unmatched_other_st
res["panav_offset_raw_keysets"] = {"+".join(k): v for k, v in offset_raw_keys.items()}
res["lists_with"] = {
    k: sum(1 for pl in per_list.values() if pl[k] > 0)
    for k in ("differ", "rb_only", "tz_only")
}

# classify non-exact listmean cells
cls = Counter()
cls_lists = defaultdict(set)
for c in cells:
    if not c["kind"].startswith("listmean:"):
        continue
    kind = c["kind"].split(":")[1]
    a = c["atom"]
    if kind == "tz_only":
        if a in BB and c["rule5sd"]:
            why = "rule5sd"
        elif a == "HA" and c["panav_HA_flag"]:
            why = "panav_HA_flag"
        elif c["tz_eq_snap"]:
            why = "tz_eq_snap_rb_null_unexplained"
        else:
            why = "tz_ne_snap"
    elif kind == "rb_only":
        why = "rb_eq_snap" if c["rb_eq_snap"] else "rb_ne_snap"
    else:
        if c["rb_eq_snap"] and not c["tz_eq_snap"]:
            why = "rb_eq_snapPooled_tz_not" + (
                "_multiasm" if "," in c["snap_asm"] else ""
            )
        elif c["tz_eq_snap"] and not c["rb_eq_snap"]:
            why = "tz_eq_snap_rb_not(drift?)"
        else:
            why = "neither_eq_snap"
    cls[f"{a}|{kind}|{why}"] += 1
    cls_lists[f"{kind}|{why}"].add(c["key"])
res["listmean_nonexact_classes"] = dict(sorted(cls.items()))
res["listmean_nonexact_lists"] = {
    k: sorted(v) if len(v) <= 20 else len(v) for k, v in cls_lists.items()
}
# rep-chain view differences, by list
rep_lists = Counter(c["key"] for c in cells if c["kind"] == "rep:differ")
res["rep_differ_lists"] = dict(rep_lists.most_common(40))
res["rep_differ_n_lists"] = len(rep_lists)

with open(OUT / "results.json", "w") as f:
    json.dump(res, f, indent=1, default=str)
cols = [
    "key",
    "kind",
    "atom",
    "pos",
    "res",
    "rb",
    "tz",
    "snap_pooled_mean",
    "snap_n",
    "snap_asm",
    "snap_amb",
    "rule5sd",
    "panav_HA_flag",
    "rb_eq_snap",
    "tz_eq_snap",
    "n_chains",
    "note",
]
with open(OUT / "cells.tsv", "w") as f:
    w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
    w.writeheader()
    for c in cells:
        w.writerow(c)
log("wrote", OUT)
json.dump(res, sys.stdout, indent=1, default=str)

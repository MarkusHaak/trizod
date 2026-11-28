#!/usr/bin/env python3
"""Independent verification (#1) of the rBMRB-PANAV vs panav.jar vs TriZOD analysis.

Starts from the raw files only:
  * rBMRB JSON (panav_v1, panav_v2, noref_v1) -- never the pickle;
  * TriZOD v0.4.1 trizod_dataset.parquet / trizod_shifts.parquet;
  * NMR-STAR files of both snapshots, read with an own line scanner (not pynmrstar);
  * data/external/panav_offsets.json (the BMRB panav.jar run).

It does not import analyse_panav.py, build_match.py or their outputs.

Run (worktree root):
    uv run --with pyarrow --with scipy python scripts/rbmrb/verify_panav_1.py
Output: data/interim/rbmrb-compare-2026-11-27/verify_panav_1/results.json (+ cache)
"""

from __future__ import annotations

import os
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu, spearmanr, theilslopes

from trizod.offsets import lacs_off_ppm_col, total_off_ppm_col

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
OLD = ROOT / "data/raw/bmrb_entries"
NEW = ROOT / "data/raw/bmrb_entries_2026-11-11"
JAR = ROOT / "data/external/panav_offsets.json"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_panav_1"
OUT.mkdir(parents=True, exist_ok=True)

ATOMS = ["CA", "CB", "C", "N"]
JARKEY = {"CA": "CA", "CB": "CB", "C": "CO", "N": "N"}
LIM = {"CA": 4.0, "CB": 4.0, "C": 4.0, "N": 6.0}
TOK = re.compile(r"'(?:[^']|'(?=\S))*'|\"[^\"]*\"|\S+")


# ----------------------------------------------------------------------------
# own NMR-STAR scanner
# ----------------------------------------------------------------------------
def _unq(v: str) -> str:
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    return v


def scan(path: Path) -> list[dict]:
    """Saveframes in file order: category, ID, and per _Atom_chem_shift loop the
    number of rows with Atom_ID CA/CB/C/N."""
    frames: list[dict] = []
    cur = None
    in_text = False
    in_loop = False
    loop_tags: list[str] = []
    loop_is_acs = False
    loop_tokens: list[str] = []
    reading_tags = False
    text_buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if in_text:
                if line.startswith(";"):
                    in_text = False
                    if in_loop and loop_is_acs and not reading_tags:
                        loop_tokens.append("<text>")
                continue
            if line.startswith(";"):
                in_text = True
                if in_loop and reading_tags:
                    reading_tags = False
                continue
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if in_loop:
                if reading_tags and s.startswith("_"):
                    loop_tags.append(s.split()[0])
                    continue
                if reading_tags:
                    reading_tags = False
                    loop_is_acs = any(
                        t.lower().startswith("_atom_chem_shift.") for t in loop_tags
                    )
                if s == "stop_":
                    if loop_is_acs and cur is not None:
                        names = [t.split(".", 1)[1].lower() for t in loop_tags]
                        nc = len(names)
                        ia = names.index("atom_id")
                        cnt = Counter()
                        for j in range(ia, len(loop_tokens), nc):
                            cnt[loop_tokens[j]] += 1
                        cur["acs_loops"].append({a: cnt.get(a, 0) for a in ATOMS})
                    in_loop = False
                    loop_tags, loop_tokens = [], []
                    continue
                if loop_is_acs:
                    loop_tokens.extend(TOK.findall(s))
                continue
            if s == "loop_":
                in_loop, reading_tags, loop_tags, loop_tokens = True, True, [], []
                loop_is_acs = False
                continue
            if s.startswith("save_"):
                if s == "save_":
                    cur = None
                else:
                    cur = {
                        "name": s[5:],
                        "cat": None,
                        "id": None,
                        "pref": None,
                        "acs_loops": [],
                    }
                    frames.append(cur)
                continue
            if cur is not None and s.startswith("_"):
                parts = s.split(None, 1)
                tag = parts[0]
                val = _unq(parts[1].strip()) if len(parts) > 1 else None
                pref, _, field = tag.partition(".")
                if field == "Sf_category":
                    cur["cat"], cur["pref"] = val, pref
                elif (
                    field == "ID"
                    and cur["id"] is None
                    and (cur["pref"] is None or cur["pref"] == pref)
                ):
                    cur["id"] = val
    return frames


def summarise(path: Path) -> dict | None:
    try:
        fr = scan(path)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    acs = [f["id"] for f in fr if f["cat"] == "assigned_chemical_shifts"]
    loops = []  # one item per _Atom_chem_shift loop in file order
    for f in fr:
        for lp in f["acs_loops"]:
            loops.append({"st": f["id"], **lp})
    return {"acs": acs, "loops": loops}


def snapshot_map(base: Path, entries: list[str], cache: Path) -> dict:
    c = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [e for e in entries if e not in c]
    t = time.time()
    for i, e in enumerate(todo):
        p = base / f"bmr{e}" / f"bmr{e}_3.str"
        c[e] = summarise(p) if p.exists() else None
        if (i + 1) % 2000 == 0:
            print(
                f"  {base.name}: {i + 1}/{len(todo)} ({time.time() - t:.0f}s)",
                flush=True,
            )
    if todo:
        cache.write_text(json.dumps(c))
    return c


# ----------------------------------------------------------------------------
def pear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return None, int(m.sum())
    return float(np.corrcoef(x[m], y[m])[0, 1]), int(m.sum())


def spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[m], y[m]).statistic)


def win(x, y, L):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (np.abs(x) <= L) & (np.abs(y) <= L)
    return pear(x[m], y[m])


def load_rb(name):
    return json.loads((RB / f"bmrb_cs_data_withoffset_{name}.json").read_text())


def main() -> None:
    R: dict = {}
    jar = json.loads(JAR.read_text())
    R["jar_entries"] = {"total": len(jar), "nonnull": sum(1 for v in jar.values() if v)}

    pv1 = load_rb("panav_v1")
    pv2 = load_rb("panav_v2")
    keys1 = {v: k for k, v in pv1["entry_ID"].items()}
    v2_ids = set(pv2["entry_ID"].values())
    v2_ids = {x if x.startswith("bmr") else "bmr" + x for x in v2_ids}
    R["n_panav_v1"] = len(keys1)
    R["n_panav_v2"] = len(v2_ids)
    rb_entries = sorted({k.split("_")[0][3:] for k in keys1})

    # snapshots
    jar_entries = sorted(e for e, v in jar.items() if v)
    new_map = snapshot_map(NEW, rb_entries, OUT / "cache_new_scan.json")
    old_map = snapshot_map(
        OLD, sorted(set(jar_entries) | set(rb_entries)), OUT / "cache_old_scan.json"
    )

    # rBMRB key -> st_id (k-th assigned_chemical_shifts saveframe, new snapshot)
    rbst = {}
    miss_new = 0
    for key in keys1:
        e, k = key[3:].split("_")
        m = new_map.get(e)
        if not m or "acs" not in m or int(k) > len(m["acs"]):
            rbst[key] = None
            miss_new += 1
        else:
            rbst[key] = m["acs"][int(k) - 1]
    R["rb_key_without_st_id_new_snapshot"] = miss_new
    # also old snapshot
    rbst_old = {}
    for key in keys1:
        e, k = key[3:].split("_")
        m = old_map.get(e)
        rbst_old[key] = (
            m["acs"][int(k) - 1]
            if m and "acs" in m and int(k) <= len(m["acs"])
            else None
        )
    R["rb_st_id_old_vs_new"] = dict(
        Counter(
            "same"
            if rbst[k] == rbst_old[k]
            else (
                "new_none"
                if rbst[k] is None
                else ("old_none" if rbst_old[k] is None else "diff")
            )
            for k in keys1
        )
    )

    # jar list -> st_id via OLD snapshot loop index
    jar_rows = []  # entry, idx, st, offsets, counts
    jstat = Counter()
    for e in jar_entries:
        m = old_map.get(e)
        for idx, sl in jar[e]["shift_lists"].items():
            i = int(idx)
            jstat["lists"] += 1
            if not m or "loops" not in m or i >= len(m["loops"]):
                jstat["unmapped"] += 1
                continue
            lp = m["loops"][i]
            jar_rows.append(
                {
                    "entry": e,
                    "idx": i,
                    "st": lp["st"],
                    "off": sl["offsets"],
                    "cnt": {a: lp[a] for a in ATOMS},
                    "nd": sl.get("n_deviants"),
                    "ns": sl.get("n_suspicious"),
                }
            )
    R["jar_lists"] = dict(jstat)
    jar_by = defaultdict(list)
    for r in jar_rows:
        jar_by[(r["entry"], r["st"])].append(r)
    R["jar_dup_entry_st"] = sum(1 for v in jar_by.values() if len(v) > 1)

    # ---------------- TriZOD main table
    tz = pq.read_table(
        REL / "trizod_dataset.parquet",
        columns=[
            "id",
            "entry_id",
            "st_id",
            "total_bbshifts",
            "sequence",
            "gscores",
            "mask",
        ]
        + [total_off_ppm_col(a) for a in ATOMS]
        + [lacs_off_ppm_col(a) for a in ATOMS],
    ).to_pandas()
    tz = tz.sort_values(
        ["total_bbshifts", "id"], ascending=[False, True], na_position="last"
    )
    rep = tz.drop_duplicates(["entry_id", "st_id"], keep="first").set_index(
        ["entry_id", "st_id"]
    )
    R["tz_chains"] = len(tz)

    # ======================= panav-3: S18 replication (jar vs TriZOD)
    s18 = []
    for r in jar_rows:
        key = (r["entry"], r["st"])
        if key not in rep.index:
            continue
        t = rep.loc[key]
        row = {"id": t["id"]}
        for a in ATOMS:
            p = r["off"].get(JARKEY[a])
            row[f"x_{a}"] = np.nan if p is None else -float(p)
            row[f"y_{a}"] = t[total_off_ppm_col(a)]
            row[f"yl_{a}"] = t[lacs_off_ppm_col(a)]
        s18.append(row)
    s18 = pd.DataFrame(s18)
    R["panav3_matched_lists"] = len(s18)
    # chain shift counts per atom
    sh = ds.dataset(REL / "trizod_shifts.parquet")
    tb = sh.to_table(
        columns=["id", "atom_id"], filter=ds.field("atom_id").isin(ATOMS)
    ).to_pandas()
    chain_cnt = tb.groupby(["id", "atom_id"]).size().unstack(fill_value=0)
    del tb
    p3 = {}
    for a in ATOMS:
        x, y, yl = s18[f"x_{a}"], s18[f"y_{a}"], s18[f"yl_{a}"]
        has = s18["id"].map(chain_cnt[a]).fillna(0).to_numpy() > 0
        ra, n = pear(x, y)
        rw, nw = win(x, y, LIM[a])
        ra2, n2 = pear(x[has], y[has])
        rw2, nw2 = win(x[has], y[has], LIM[a])
        p3[a] = {
            "r_all": ra,
            "n": n,
            "r_win": rw,
            "n_win": nw,
            "spearman": spear(x, y),
            "r_lacs_all": pear(x, yl)[0],
            "r_lacs_win": win(x, yl, LIM[a])[0],
            "n_pairs_chain_without_atom": int(
                (np.isfinite(x) & np.isfinite(y) & ~has).sum()
            ),
            "jar_values_chain_without_atom": dict(
                Counter(np.round(-x[~has & np.isfinite(x)], 2).tolist()).most_common(3)
            ),
            "r_all_chain_has_atom": ra2,
            "r_win_chain_has_atom": rw2,
        }
    R["panav3_s18"] = p3

    # ======================= panav-4: jar placeholder when no shift in the loop
    p4 = {}
    for a in ATOMS:
        vals = [r["off"].get(JARKEY[a]) for r in jar_rows if r["cnt"][a] == 0]
        p4[a] = {
            "n_lists_no_atom": len(vals),
            "values": dict(Counter(vals).most_common(4)),
        }
    allcb = Counter(r["off"].get("CB") for r in jar_rows)
    p4["CB_value_freq_all_jar_lists"] = {
        str(v): allcb.get(v, 0) for v in (0.79, 0.8, 0.81)
    }
    p4["CB_eq_0.80_all_jar_lists_including_unmapped"] = sum(
        1
        for e in jar_entries
        for sl in jar[e]["shift_lists"].values()
        if sl["offsets"].get("CB") == 0.8
    )
    R["panav4_jar_default"] = p4

    # ======================= rBMRB lists: match jar + TriZOD
    lists = []
    cov = Counter()
    for key, ridx in keys1.items():
        e = key[3:].split("_")[0]
        st = rbst[key]
        off = pv1["offset"][ridx]
        row = {"key": key, "ridx": ridx, "entry": e, "st": st, "in_v2": key in v2_ids}
        for a in ATOMS:
            v = off.get(a)
            row[f"ms_{a}"] = np.nan if v is None else float(v)
        # jar
        if st is None:
            cov["no_st_id"] += 1
            jr = None
        elif not jar.get(e):
            cov["jar_entry_null"] += 1
            jr = None
        else:
            js = jar_by.get((e, st))
            if not js:
                cov["jar_list_missing"] += 1
                jr = None
            else:
                cov["jar_matched"] += 1
                jr = js[0]
        row["jar_ok"] = jr is not None
        for a in ATOMS:
            p = jr["off"].get(JARKEY[a]) if jr else None
            row[f"jar_{a}"] = np.nan if p is None else float(p)
        row["jar_nflag"] = (jr["nd"] or 0) + (jr["ns"] or 0) if jr else np.nan
        for a in ATOMS:
            row[f"jcnt_{a}"] = jr["cnt"][a] if jr else np.nan
        # TriZOD
        if st is not None and (e, st) in rep.index:
            t = rep.loc[(e, st)]
            row["tz_id"] = t["id"]
            for a in ATOMS:
                row[f"tz_{a}"] = t[total_off_ppm_col(a)]
                row[f"tzl_{a}"] = t[lacs_off_ppm_col(a)]
        else:
            row["tz_id"] = None
        lists.append(row)
    L = pd.DataFrame(lists)
    R["rb_jar_coverage"] = dict(cov)
    R["rb_tz_matched"] = int(L.tz_id.notna().sum())

    # ======================= panav-1: makeshift vs jar
    J = L[L.jar_ok]
    p1 = {"n_lists": len(J)}
    for a in ATOMS:
        x, y = J[f"jar_{a}"].to_numpy(), J[f"ms_{a}"].to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        d = y[m] - x[m]
        w = m & (np.abs(x) <= LIM[a]) & (np.abs(y) <= LIM[a])
        ts_ms_on_jar = theilslopes(y[w], x[w])[0]
        ts_jar_on_ms = theilslopes(x[w], y[w])[0]
        p1[a] = {
            "n": int(m.sum()),
            "pearson": pear(x, y)[0],
            "spearman": spear(x, y),
            "median_abs_diff": float(np.median(np.abs(d))),
            "share_within_0.25": float(np.mean(np.abs(d) <= 0.25)),
            "share_within_0.005": float(np.mean(np.abs(d) <= 0.005)),
            "share_within_0.0051": float(np.mean(np.abs(d) < 0.0051)),
            "mean_diff_ms_minus_jar": float(d.mean()),
            "max_abs_diff": float(np.abs(d).max()),
            "theilsen_ms_on_jar_win": float(ts_ms_on_jar),
            "theilsen_jar_on_ms_win": float(ts_jar_on_ms),
            "n_ms_none_jar_val": int((~np.isfinite(y) & np.isfinite(x)).sum()),
            "max_abs_ms_all_rb": float(np.nanmax(np.abs(L[f"ms_{a}"]))),
            "max_abs_jar_on_rb_lists": float(np.nanmax(np.abs(J[f"jar_{a}"]))),
            "n_ms_none_and_abs_jar_gt4": int((~np.isfinite(y) & (np.abs(x) > 4)).sum()),
            "n_ms_none_and_abs_jar_gt20": int(
                (~np.isfinite(y) & (np.abs(x) > 20)).sum()
            ),
        }
    R["panav1_ms_vs_jar"] = p1
    # placeholder on the rBMRB-matched jar lists (atom count from the jar's own loop)
    R["panav4_on_rb_matched_lists"] = {
        a: {
            "n_no_atom": int((J[f"jcnt_{a}"] == 0).sum()),
            "values": dict(
                Counter(J.loc[J[f"jcnt_{a}"] == 0, f"jar_{a}"]).most_common(3)
            ),
        }
        for a in ATOMS
    }
    R["max_abs_makeshift"] = {
        a: {
            "all_v1": float(np.nanmax(np.abs(L[f"ms_{a}"]))),
            "jar_matched": float(np.nanmax(np.abs(J[f"ms_{a}"]))),
            "tz_matched": float(np.nanmax(np.abs(L.loc[L.tz_id.notna(), f"ms_{a}"]))),
        }
        for a in ATOMS
    }
    # flag counts
    R["flag_counts_note"] = "computed below with residue data"

    # ======================= panav-5/6: rBMRB vs TriZOD
    T = L[L.tz_id.notna()]
    p5 = {"n_lists": len(T), "n_v2": int(T.in_v2.sum())}
    for a in ATOMS:
        x = -T[f"ms_{a}"].to_numpy()
        y = T[f"tz_{a}"].to_numpy(float)
        yl = T[f"tzl_{a}"].to_numpy(float)
        v2 = T.in_v2.to_numpy()
        ra, n = pear(x, y)
        rw, nw = win(x, y, LIM[a])
        m = np.isfinite(x) & np.isfinite(y)
        p5[a] = {
            "r_all": ra,
            "n": n,
            "r_win": rw,
            "n_win": nw,
            "spearman": spear(x, y),
            "r_lacs_all": pear(x, yl)[0],
            "r_lacs_win": win(x, yl, LIM[a])[0],
            "r_v2_all": pear(x[v2], y[v2])[0],
            "n_tz_total_eq0_ms_fitted": int((m & (y == 0)).sum()),
            "n_tz_lacs_eq0_ms_fitted": int(
                (np.isfinite(x) & np.isfinite(yl) & (yl == 0)).sum()
            ),
            "r_all_y_ne_0": pear(x[y != 0], y[y != 0])[0],
            "r_lacs_y_ne_0": pear(x[yl != 0], yl[yl != 0])[0],
            "raw_sign_r_ms_vs_tztotal": pear(-x, y)[0],
        }
        # panav-6 common lists
        jx = -T[f"jar_{a}"].to_numpy()
        c = np.isfinite(x) & np.isfinite(jx) & np.isfinite(y)
        p5[a]["common"] = {
            "n": int(c.sum()),
            "ms_vs_tz_all": pear(x[c], y[c])[0],
            "jar_vs_tz_all": pear(jx[c], y[c])[0],
            "ms_vs_tz_win": win(x[c], y[c], LIM[a])[0],
            "jar_vs_tz_win": win(jx[c], y[c], LIM[a])[0],
        }
        jo = np.isfinite(jx) & np.isfinite(y)
        p5[a]["jar_vs_tz_on_rb_lists"] = {
            "r_all": pear(jx[jo], y[jo])[0],
            "n": int(jo.sum()),
            "r_win": win(jx[jo], y[jo], LIM[a])[0],
        }
        jok = T.jar_ok.to_numpy()
        p5[a]["ms_vs_tz_by_jar_cov"] = {
            "covered": pear(x[jok], y[jok])[0],
            "missing": pear(x[~jok], y[~jok])[0],
        }
        p5[a]["sign_r_ms_vs_jar_raw"] = pear(T[f"ms_{a}"], T[f"jar_{a}"])[0]
        p5[a]["sign_r_jar_vs_tz_raw"] = pear(T[f"jar_{a}"], y)[0]
    R["panav5_6_rb_vs_tz"] = p5

    # ======================= residue level: sign check (panav-2) and flags (7/8)
    nr = load_rb("noref_v1")
    nkeys = {v: k for k, v in nr["entry_ID"].items()}
    sign_max, sign_n = 0.0, 0
    for key, ridx in keys1.items():
        nidx = nkeys.get(key)
        if nidx is None:
            continue
        off = pv1["offset"][ridx]
        for a in ["H", "N", "CA", "CB", "C"]:
            o = off.get(a)
            if o is None:
                continue
            pa, na = pv1[a][ridx], nr[a][nidx]
            if len(pa) != len(na):
                continue
            for u, v in zip(pa, na):
                if u is not None and v is not None:
                    sign_max = max(sign_max, abs(u - v - o))
                    sign_n += 1
    R["panav2_sign"] = {
        "max_abs_panav_minus_noref_minus_off": sign_max,
        "n_pairs": sign_n,
    }

    # TriZOD shifts for the representative chains
    ids = sorted(set(T.tz_id))
    want_atoms = ATOMS + ["H", "HA", "HA2", "HA3"]
    st_ = sh.to_table(
        columns=["id", "seq_id", "atom_id", "val_ppm", "mad_z", "is_far_outlier"],
        filter=ds.field("id").isin(ids) & ds.field("atom_id").isin(want_atoms),
    ).to_pandas()
    st_["atom"] = st_.atom_id.replace({"HA2": "HA", "HA3": "HA"})
    st_["absz"] = st_.mad_z.abs()
    agg = (
        st_.groupby(["id", "seq_id", "atom"])
        .agg(
            val=("val_ppm", "mean"), absz=("absz", "max"), far=("is_far_outlier", "max")
        )
        .reset_index()
    )
    del st_
    tzd = {k: g for k, g in agg.groupby("id")}
    tzseq = tz.set_index("id")

    cells = []
    seq_ok = Counter()
    val_check = []
    for _, row in T.iterrows():
        ridx, tid = row.ridx, row.tz_id
        rseq = pv1["sequence"][ridx].upper()
        t = tzseq.loc[tid]
        if t["sequence"].upper() != rseq:
            seq_ok["diff"] += 1
            continue
        seq_ok["same"] += 1
        g = tzd.get(tid)
        if g is None:
            continue
        G = np.asarray(t["gscores"], float)
        M = np.asarray(t["mask"], bool)
        nidx = nkeys.get(row.key)
        for a, ga in g.groupby("atom"):
            if a not in pv1:
                continue
            pa, pf = pv1[a][ridx], pv1[f"{a}_flag"][ridx]
            na = nr[a][nidx] if (nidx is not None and a in nr) else None
            for sid, val, absz, far in zip(ga.seq_id, ga.val, ga.absz, ga.far):
                i = int(sid) - 1
                if i < 0 or i >= len(pa):
                    continue
                judged = (pa[i] is not None) or bool(pf[i])
                if na is not None and na[i] is not None and len(val_check) < 2_000_000:
                    val_check.append(abs(na[i] - val))
                if not judged:
                    continue
                cells.append(
                    (
                        a,
                        bool(pf[i]),
                        absz,
                        bool(far) if far == far else False,
                        bool(M[i]),
                        G[i],
                    )
                )
    C = pd.DataFrame(cells, columns=["atom", "flag", "absz", "far", "scored", "g"])
    vc = np.array(val_check)
    R["residue_alignment"] = {
        "seq_same": seq_ok["same"],
        "seq_diff": seq_ok["diff"],
        "noref_vs_tz_val_n": int(len(vc)),
        "share_abs_diff_lt_0.01": float(np.mean(vc < 0.01)),
        "median_abs_diff": float(np.median(vc)),
    }
    p7 = {}
    for a in ["CA", "CB", "C", "N", "H", "HA"]:
        c = C[C.atom == a]
        f, far = c.flag.to_numpy(), c.far.to_numpy()
        d = {
            "n_judged": len(c),
            "n_flag": int(f.sum()),
            "flag_rate": float(f.mean()),
            "scored_share_flagged": float(c.scored[f].mean()) if f.any() else None,
            "meanG_flag": float(np.nanmean(c.g[f])),
            "meanG_unflag": float(np.nanmean(c.g[~f])),
        }
        g = c.g.to_numpy()
        d["flagrate_G_ge_0.35"] = float(f[g >= 0.35].mean())
        d["flagrate_G_lt_0.15"] = float(f[g < 0.15].mean())
        if a in ATOMS:
            d.update(
                {
                    "n_far": int(far.sum()),
                    "far_and_flag": int((far & f).sum()),
                    "share_far_flagged": float((far & f).sum() / far.sum()),
                    "share_flag_far": float((far & f).sum() / f.sum()),
                    "flag_not_far": int((f & ~far).sum()),
                    "far_not_flag": int((far & ~f).sum()),
                }
            )
            z = c.absz.to_numpy()
            zf, zu = z[f & np.isfinite(z)], z[~f & np.isfinite(z)]
            d["median_absz_flag"] = float(np.median(zf))
            d["median_absz_unflag"] = float(np.median(zu))
            u = mannwhitneyu(zf, zu, alternative="two-sided").statistic
            d["auc"] = float(u / (len(zf) * len(zu)))
        p7[a] = d
    R["panav7_8_flags"] = p7

    # makeshift flagged-cell counts vs jar n_deviants+n_suspicious
    fc = []
    for _, row in J.iterrows():
        ridx = row.ridx
        n = sum(
            sum(bool(v) for v in pv1[f"{a}_flag"][ridx])
            for a in ["H", "HA", "N", "CA", "CB", "C"]
        )
        fc.append((n, row.jar_nflag))
    fc = np.array(fc, float)
    R["flag_counts_per_list"] = {
        "n": len(fc),
        "ms_total": float(fc[:, 0].sum()),
        "jar_total": float(fc[:, 1].sum()),
        "spearman": float(spearmanr(fc[:, 0], fc[:, 1]).statistic),
        "share_equal": float(np.mean(fc[:, 0] == fc[:, 1])),
    }

    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())

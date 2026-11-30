"""Adversarial verifier #1 for analyse_corrected.py (TriZOD vs rBMRB corrected shifts + G).

Independent recomputation from RAW inputs only:
  * rBMRB JSON (noref_v1, lacs_v1, lacs_v2, panav_v1)    -- never the .pkl
  * TriZOD v0.4.1 trizod_dataset.parquet / trizod_shifts.parquet
  * NMR-STAR snapshot 2026-11-11 (regex scan for _Assigned_chem_shift_list.ID order)

Does NOT import analyse_corrected.py nor read its outputs / the foundation parquet,
except in the final `compare` stage (reads results.json and match/lists.parquet only
to put the two side by side).

Stages (run from the worktree root):
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_corrected_1.py prepare
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_corrected_1.py score
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_corrected_1.py compare
Outputs: data/interim/rbmrb-compare-2026-11-27/verify_corrected_1/
"""

import os
import json
import math
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trizod.offsets import lacs_off_ppm_col, off_sigma_col, total_off_ppm_col

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_corrected_1"
OUT.mkdir(parents=True, exist_ok=True)
CMP_DIR = ROOT / "data/interim/rbmrb-compare-2026-11-27"

ATOMS5 = ["H", "N", "CA", "CB", "C"]
BB7 = ["C", "CA", "CB", "HA", "H", "N", "HB"]  # trizod.constants.BACKBONE_ATOMS order
RAW_TOL = 5e-4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stats(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {"n": 0}
    med = float(np.median(r))
    return {
        "n": int(r.size),
        "median": round(med, 6),
        "mad": round(float(np.median(np.abs(r - med))), 6),
        "mean": round(float(r.mean()), 6),
        "rmsd": round(float(np.sqrt(np.mean(r**2))), 6),
        "frac_within_0.1": round(float(np.mean(np.abs(r) <= 0.1 + 1e-9)), 5),
        "frac_within_0.3": round(float(np.mean(np.abs(r) <= 0.3 + 1e-9)), 5),
    }


# --------------------------------------------------------------------------- #
# prepare
# --------------------------------------------------------------------------- #
def load_rb(name, cols):
    log("load", name)
    d = json.load(open(RB / f"bmrb_cs_data_withoffset_{name}.json"))
    out = {c: d[c] for c in cols if c in d}
    del d
    return out


def snapshot_lists(entry):
    p = SNAP / f"bmr{entry}" / f"bmr{entry}_3.str"
    if not p.exists():
        return None
    txt = p.read_text(errors="replace")
    return re.findall(r"^\s*_Assigned_chem_shift_list\.ID\s+(\S+)", txt, flags=re.M)


def prepare():
    import pyarrow.parquet as pq

    noref = load_rb("noref_v1", ATOMS5 + ["entry_ID", "sequence"])
    key_of = {r: k for r, k in noref["entry_ID"].items()}
    rows_by_key = {k: r for r, k in key_of.items()}
    log("noref lists", len(rows_by_key))

    # ---- map key -> (entry, st_id) via k-th assigned_chemical_shifts saveframe
    keymap = {}
    n_snapfail = 0
    for k in rows_by_key:
        m = re.fullmatch(r"bmr(\d+)_(\d+)", k)
        entry, kk = m.group(1), int(m.group(2))
        ids = snapshot_lists(entry)
        if ids is None or kk > len(ids):
            n_snapfail += 1
            continue
        keymap[k] = (entry, ids[kk - 1])
    log("mapped keys", len(keymap), "unmapped", n_snapfail)

    # ---- TriZOD main table
    dcols = (
        [
            "id",
            "entry_id",
            "st_id",
            "entity_assem_id",
            "entity_id",
            "sequence",
            "gscores",
            "ph",
            "temperature",
            "ionic_strength",
        ]
        + [lacs_off_ppm_col(a) for a in BB7]
        + [off_sigma_col(a) for a in BB7]
        + [total_off_ppm_col(a) for a in BB7]
    )
    ds = pq.read_table(REL / "trizod_dataset.parquet", columns=dcols).to_pandas()
    ds_idx = ds.groupby(["entry_id", "st_id"]).indices

    match = {}
    stat = {"no_trizod_list": 0, "seq_differs": 0, "multi_candidates": 0}
    for k, (entry, st) in keymap.items():
        ii = ds_idx.get((entry, st))
        if ii is None:
            stat["no_trizod_list"] += 1
            continue
        cand = ds.iloc[ii]
        rbseq = noref["sequence"][rows_by_key[k]]
        same = cand[cand["sequence"] == rbseq]
        if len(cand) > 1:
            stat["multi_candidates"] += 1
        if len(same) == 0:
            stat["seq_differs"] += 1
            continue
        same = same.assign(_ea=same["entity_assem_id"].astype(int)).sort_values("_ea")
        match[k] = same["id"].iloc[0]
    log("matched (identical sequence)", len(match), stat)

    # ---- shifts for matched chains
    ids = sorted(set(match.values()))
    log("reading shifts for", len(ids), "chains")
    sh = pq.read_table(
        REL / "trizod_shifts.parquet",
        columns=[
            "id",
            "seq_id",
            "comp_id",
            "atom_id",
            "atom_type",
            "val_ppm",
            "val_err_ppm",
            "ambiguity_code",
            "val_corrected_ppm",
            "is_backbone",
        ],
        filters=[("is_backbone", "=", True), ("id", "in", ids)],
    ).to_pandas()
    log("backbone rows", len(sh))

    # ---- residue-level table
    agg = (
        sh[sh["atom_id"].isin(ATOMS5)]
        .groupby(["id", "seq_id", "atom_id"])
        .agg(tz_raw=("val_ppm", "mean"), tz_corr=("val_corrected_ppm", "mean"))
        .reset_index()
    )
    lacs = load_rb("lacs_v1", ATOMS5 + ["entry_ID", "offset"])
    panav = load_rb("panav_v1", ATOMS5 + ["entry_ID", "offset"])
    lacs_v2 = load_rb("lacs_v2", ["entry_ID"])
    panav_v2 = load_rb("panav_v2", ["entry_ID"])
    lrow = {k: r for r, k in lacs["entry_ID"].items()}
    prow = {k: r for r, k in panav["entry_ID"].items()}
    v2keys = set(lacs_v2["entry_ID"].values()) & set(panav_v2["entry_ID"].values())
    log(
        "v2 keys (both)",
        len(v2keys),
        "lacs_v2",
        len(lacs_v2["entry_ID"]),
        "panav_v2",
        len(panav_v2["entry_ID"]),
    )

    recs = []
    for k, tid in match.items():
        r0 = rows_by_key[k]
        lr, pr = lrow.get(k), prow.get(k)
        for a in ATOMS5:
            raw = noref[a][r0]
            lv = lacs[a][lr] if lr is not None else None
            pv = panav[a][pr] if pr is not None else None
            for i, x in enumerate(raw):
                y = lv[i] if lv is not None else None
                z = pv[i] if pv is not None else None
                if x is None and y is None and z is None:
                    continue
                recs.append((k, tid, i + 1, a, x, y, z))
    rb = pd.DataFrame(
        recs,
        columns=["key", "id", "seq_id", "atom_id", "rb_raw", "rb_lacs", "rb_panav"],
    )
    for c in ["rb_raw", "rb_lacs", "rb_panav"]:
        rb[c] = pd.to_numeric(rb[c])
    res = rb.merge(agg, on=["id", "seq_id", "atom_id"], how="left")
    res["raw_identical"] = (res["rb_raw"] - res["tz_raw"]).abs() < RAW_TOL
    res.to_parquet(OUT / "residues.parquet")
    log("residue cells", len(res))

    # ---- per-list identity, to find snapshot_differs lists
    g = (
        res.dropna(subset=["rb_raw", "tz_raw"])
        .groupby("key")["raw_identical"]
        .agg(["mean", "size"])
    )
    low_identity = sorted(g.index[g["mean"] < 0.5])
    log(
        "lists with <50% raw-identical cells (mostly multi-assembly averaging)",
        low_identity,
    )
    # Exclusion set: the 3 lists the analysis under test calls snapshot_differs
    # (rBMRB raw values not reproduced by the snapshot's k-th list). Hard-coded so
    # the per-list / G chain sets are comparable; low_identity is reported too.
    snapshot_differs = ["bmr50751_1", "bmr52108_2", "bmr52977_1"]

    # ---- check sign convention corrected = raw + offset
    sign_chk = {}
    for name, src, rowmap in [("lacs", lacs, lrow), ("panav", panav, prow)]:
        diffs = []
        for k in list(match)[:2000]:
            r = rowmap.get(k)
            if r is None:
                continue
            off = src["offset"][r] or {}
            for a in ATOMS5:
                if off.get(a) is None:
                    continue
                raw = np.array(
                    [np.nan if v is None else v for v in noref[a][rows_by_key[k]]]
                )
                cor = np.array([np.nan if v is None else v for v in src[a][r]])
                d = cor - raw - off[a]
                diffs.extend(d[np.isfinite(d)].tolist())
        diffs = np.abs(np.array(diffs))
        sign_chk[name] = {
            "n": int(diffs.size),
            "frac_lt_1e-6": float(np.mean(diffs < 1e-6)),
            "max": float(diffs.max()),
        }
    log("sign check corrected-raw-offset", sign_chk)

    # ---- per-list offsets (TriZOD sign)
    pl = []
    dsi = ds.set_index("id")
    for k, tid in match.items():
        row = dsi.loc[tid]
        lr, pr = lrow.get(k), prow.get(k)
        rec = {
            "key": k,
            "id": tid,
            "in_lacs": lr is not None,
            "in_panav": pr is not None,
            "in_v2": k in v2keys,
        }
        lo = (lacs["offset"][lr] or {}) if lr is not None else {}
        po = (panav["offset"][pr] or {}) if pr is not None else {}
        for a in ATOMS5:
            rec[f"rbl_{a}"] = -lo[a] if lo.get(a) is not None else np.nan
            rec[f"rbp_{a}"] = -po[a] if po.get(a) is not None else np.nan
            rec[f"tzl_{a}"] = row[lacs_off_ppm_col(a)]
            rec[f"tzt_{a}"] = row[total_off_ppm_col(a)]
        pl.append(rec)
    pl = pd.DataFrame(pl)
    pl["snapshot_differs"] = pl["key"].isin(snapshot_differs)
    pl.to_parquet(OUT / "per_list.parquet")

    # ---- residue-level results
    resA = {
        "raw_identical_tol": RAW_TOL,
        "sign_check": sign_chk,
        "match_stats": {
            **stat,
            "n_noref": len(rows_by_key),
            "n_mapped": len(keymap),
            "n_matched": len(match),
        },
        "snapshot_differs": snapshot_differs,
        "low_identity_lists": low_identity,
    }
    for meth in ["lacs", "panav"]:
        resA[meth] = {}
        for a in ATOMS5:
            s = res[(res["atom_id"] == a)].dropna(subset=[f"rb_{meth}", "tz_corr"])
            r_all = s[f"rb_{meth}"] - s["tz_corr"]
            s2 = s[s["raw_identical"]]
            r_id = s2[f"rb_{meth}"] - s2["tz_corr"]
            resA[meth][a] = {
                "all_pairs": stats(r_all),
                "raw_identical_pairs": stats(r_id),
            }
    # per-list cross check (lists in both, excluding snapshot_differs)
    b = pl[pl["in_lacs"] & pl["in_panav"] & ~pl["snapshot_differs"]]
    cc = {"n_lists": int(len(b))}
    for a in ATOMS5:
        cc[a] = {
            "rb_lacs_minus_tz_lacs": stats(b[f"rbl_{a}"] - b[f"tzl_{a}"]),
            "rb_lacs_minus_rb_panav": stats(b[f"rbl_{a}"] - b[f"rbp_{a}"]),
            "tz_lacs_minus_rb_panav": stats(b[f"tzl_{a}"] - b[f"rbp_{a}"]),
        }
    # all lacs lists (not only both)
    bl = pl[pl["in_lacs"] & ~pl["snapshot_differs"]]
    cc["lacs_all_lists"] = {a: stats(bl[f"rbl_{a}"] - bl[f"tzl_{a}"]) for a in ATOMS5}
    resA["per_list_method_crosscheck"] = cc
    json.dump(resA, open(OUT / "results_A.json", "w"), indent=1)
    log("A written")

    # ---- package scoring jobs (own pickle, trusted)
    shg = sh.groupby("id")
    jobs = []
    for k, tid in match.items():
        if k in snapshot_differs:
            continue
        lr, pr = lrow.get(k), prow.get(k)
        if lr is None and pr is None:
            continue
        row = dsi.loc[tid]
        rows = shg.get_group(tid)
        jobs.append(
            {
                "key": k,
                "id": tid,
                "seq": row["sequence"],
                "in_v2": k in v2keys,
                "ea": row["entity_assem_id"],
                "ent": row["entity_id"],
                "rows": rows[
                    [
                        "seq_id",
                        "comp_id",
                        "atom_id",
                        "atom_type",
                        "val_ppm",
                        "val_err_ppm",
                        "ambiguity_code",
                    ]
                ].to_numpy(object),
                "ph": None if pd.isna(row["ph"]) else float(str(np.float32(row["ph"]))),
                "T": None
                if pd.isna(row["temperature"])
                else float(str(np.float32(row["temperature"]))),
                "ion": None
                if pd.isna(row["ionic_strength"])
                else float(str(np.float32(row["ionic_strength"]))),
                "total": {
                    a: (
                        None
                        if pd.isna(row[total_off_ppm_col(a)])
                        else float(row[total_off_ppm_col(a)])
                    )
                    for a in BB7
                },
                "masked": [a for a in BB7 if pd.isna(row[off_sigma_col(a)])],
                "lacs": None
                if lr is None
                else {
                    a: v for a, v in (lacs["offset"][lr] or {}).items() if v is not None
                },
                "panav": None
                if pr is None
                else {
                    a: v
                    for a, v in (panav["offset"][pr] or {}).items()
                    if v is not None
                },
                "g_rel": np.asarray(row["gscores"], float),
            }
        )
    pickle.dump(jobs, open(OUT / "jobs.pkl", "wb"))
    log("jobs", len(jobs))


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #
def single_atom(comp, atom):
    if comp == "GLY" and atom in ("HA2", "HA3"):
        return "HA"
    if atom in ("HB1", "HB2", "HB3") and (comp == "ALA" or atom != "HB1"):
        return "HB"
    return atom


def score():
    from trizod.potenci import potenci
    from trizod.scoring import scoring

    jobs = pickle.load(open(OUT / "jobs.pkl", "rb"))
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if limit:
        jobs = jobs[:limit]
    out = {}
    problems = []
    t0 = time.time()
    for n, j in enumerate(jobs):
        seq = j["seq"]
        ph = 7.0 if j["ph"] is None else j["ph"]
        T = 298.0 if j["T"] is None else j["T"]
        ion = 0.1 if j["ion"] is None else j["ion"]
        try:
            pred = potenci.get_pred_shifts(seq, T, ph, ion, ph != 7.0)
        except Exception as e:  # noqa
            problems.append((j["id"], "potenci", repr(e)))
            continue
        rows = j["rows"]
        singles = [single_atom(c, a) for c, a in zip(rows[:, 1], rows[:, 2])]
        masked = set(j["masked"])

        def run(offs, mode):
            shifts = []
            for (sid, comp, atom, at, val, err, amb), sa in zip(rows, singles):
                o = offs.get(sa, 0.0) or 0.0
                shifts.append(
                    (
                        j["ea"],
                        j["ent"],
                        str(sid),
                        comp,
                        atom,
                        at,
                        float(val) - o,
                        None
                        if err is None or (isinstance(err, float) and math.isnan(err))
                        else err,
                        "."
                        if amb is None or (isinstance(amb, float) and math.isnan(amb))
                        else str(int(amb)),
                    )
                )
            ret = scoring.get_offset_corrected_shifts(
                seq, shifts, pred, rereference_mode=mode
            )
            if ret is None:
                return None
            awd, cmp_mask = ret[1], ret[2].copy()
            for i, a in enumerate(BB7):
                if a in masked:
                    cmp_mask[:, i] = False
            if not cmp_mask.any():
                return np.full(len(seq), np.nan)
            td, tdof = scoring.convert_to_triplet_data(awd, cmp_mask)
            return scoring.compute_gscores(td, tdof, cmp_mask)

        tot = {a: (v or 0.0) for a, v in j["total"].items()}
        sc = {}
        sc["release_both"] = run({}, "both")
        sc["ctrl_tz"] = run(tot, "none")
        sc["raw_none"] = run({}, "none")
        sc["tz_potonly"] = run({}, "potenci-only")
        for name in ["lacs", "panav"]:
            o = j[name]
            if o is None:
                continue
            hyb = dict(tot)
            pot = {}
            for a, v in o.items():
                hyb[a] = -v
                pot[a] = -v
            sc[f"{name}_hyb"] = run(hyb, "none")
            sc[f"{name}_pot"] = run(pot, "potenci-only")
        out[j["id"]] = {"key": j["key"], "in_v2": j["in_v2"], "g_rel": j["g_rel"], **sc}
        if n % 250 == 0:
            log(n, len(jobs), f"{time.time() - t0:.0f}s")
    pickle.dump(
        {"scores": out, "problems": problems, "seconds": time.time() - t0},
        open(OUT / "scores.pkl", "wb"),
    )
    log("scored", len(out), "problems", len(problems), f"{time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- #
# analyse G
# --------------------------------------------------------------------------- #
def cls(g):
    return np.where(g < 0.15, 0, np.where(g < 0.35, 1, 2))


def compare_g(S, a, b, ids):
    from scipy import stats as ss

    da, db, ma, mb = [], [], [], []
    n_ch = 0
    for i in ids:
        ga, gb = S[i].get(a), S[i].get(b)
        if ga is None or gb is None:
            continue
        ok = np.isfinite(ga) & np.isfinite(gb)
        if not ok.any():
            continue
        n_ch += 1
        da.append(ga[ok])
        db.append(gb[ok])
        ma.append(ga[ok].mean())
        mb.append(gb[ok].mean())
    A, B = np.concatenate(da), np.concatenate(db)
    d = A - B
    ma, mb = np.array(ma), np.array(mb)
    return (
        {
            "n_chains": n_ch,
            "n_res": int(A.size),
            "median_abs_dG": round(float(np.median(np.abs(d))), 5),
            "p90_abs_dG": round(float(np.quantile(np.abs(d), 0.9)), 4),
            "p99_abs_dG": round(float(np.quantile(np.abs(d), 0.99)), 4),
            "mean_signed_dG": round(float(d.mean()), 5),
            "frac_class_change": round(float(np.mean(cls(A) != cls(B))), 5),
            "frac_cross_0.35": round(float(np.mean((A >= 0.35) != (B >= 0.35))), 5),
            "chain_meanG_pearson": round(float(ss.pearsonr(ma, mb)[0]), 4),
            "chain_meanG_spearman": round(float(ss.spearmanr(ma, mb)[0]), 4),
        },
        ma,
        mb,
    )


def analyse_g():
    D = pickle.load(open(OUT / "scores.pkl", "rb"))
    S = D["scores"]
    ids = list(S)
    R = {
        "n_chains_scored": len(ids),
        "problems": len(D["problems"]),
        "seconds": round(D["seconds"]),
    }

    # validation vs released gscores
    for sc in ["release_both", "ctrl_tz"]:
        tot = within = big = 0
        mask_mismatch = 0
        big_chains = set()
        mx = 0.0
        for i in ids:
            g, rel = S[i][sc], S[i]["g_rel"]
            if g is None:
                mask_mismatch += int(np.isfinite(rel).sum())
                continue
            fa, fb = np.isfinite(g), np.isfinite(rel)
            mask_mismatch += int((fa != fb).sum())
            ok = fa & fb
            d = np.abs(g[ok] - rel[ok])
            tot += d.size
            within += int((d <= 1e-4).sum())
            nb = int((d > 1e-3).sum())
            big += nb
            if nb:
                big_chains.add(i)
            if d.size:
                mx = max(mx, float(d.max()))
        R[f"validation_{sc}"] = {
            "n_res": tot,
            "frac_within_1e-4": round(within / tot, 6),
            "n_gt_1e-3": big,
            "chains_gt_1e-3": sorted(big_chains),
            "max_abs": round(mx, 4),
            "n_mask_mismatch": mask_mismatch,
        }

    v2 = [i for i in ids if S[i]["in_v2"]]
    R["vs_ctrl_tz"] = {}
    chain_tabs = {}
    for sc in [
        "lacs_hyb",
        "panav_hyb",
        "raw_none",
        "tz_potonly",
        "lacs_pot",
        "panav_pot",
    ]:
        r, ma, mb = compare_g(S, sc, "ctrl_tz", ids)
        R["vs_ctrl_tz"][sc] = {"all": r}
        if sc.startswith("lacs"):
            R["vs_ctrl_tz"][sc]["v2"] = compare_g(S, sc, "ctrl_tz", v2)[0]
    R["lacs_hyb_vs_panav_hyb"] = compare_g(S, "lacs_hyb", "panav_hyb", ids)[0]

    # by chain disorder (meanG of ctrl over residues finite in both)
    bd = {}
    for sc in ["lacs_hyb", "panav_hyb", "lacs_pot", "panav_pot"]:
        rows = []
        for i in ids:
            ga, gc = S[i].get(sc), S[i].get("ctrl_tz")
            if ga is None or gc is None:
                continue
            ok = np.isfinite(ga) & np.isfinite(gc)
            if not ok.any():
                continue
            rows.append((gc[ok].mean(), ga[ok].mean() - gc[ok].mean()))
        a = np.array(rows)
        bd[sc] = {}
        for lab, sel in [("lt0.2", a[:, 0] < 0.2), ("ge0.5", a[:, 0] >= 0.5)]:
            x = a[sel, 1]
            bd[sc][lab] = {
                "n": int(sel.sum()),
                "median_d": round(float(np.median(x)), 4),
                "frac_lt_-0.05": round(float(np.mean(x < -0.05)), 4),
            }
    R["by_chain_disorder"] = bd
    json.dump(R, open(OUT / "results_B.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


# --------------------------------------------------------------------------- #
# compare with the analysis under test (only here)
# --------------------------------------------------------------------------- #
def compare():
    import pyarrow.parquet as pq

    A = json.load(open(OUT / "results_A.json"))
    theirs = json.load(open(CMP_DIR / "corrected/results.json"))["A_corrected_shifts"]
    lines = []
    for m in ["lacs", "panav"]:
        for a in ATOMS5:
            mine = A[m][a]["raw_identical_pairs"]
            th = theirs[m][a]["raw_identical_pairs"]
            lines.append(
                f"{m} {a}: mine n={mine['n']} med={mine['median']} rmsd={mine['rmsd']} "
                f"w0.3={mine['frac_within_0.3']} w0.1={mine['frac_within_0.1']} | theirs n={th['n']} "
                f"med={th['median']} rmsd={th['rmsd']} w0.3={th.get('frac_within_0.3')} w0.1={th.get('frac_within_0.1')}"
            )
    for a in ATOMS5:
        for q in [
            "rb_lacs_minus_tz_lacs",
            "rb_lacs_minus_rb_panav",
            "tz_lacs_minus_rb_panav",
        ]:
            mine = A["per_list_method_crosscheck"][a][q]
            th = theirs["per_list_method_crosscheck"].get(a, {}).get(q)
            lines.append(
                f"perlist {a} {q}: mine n={mine['n']} med={mine.get('median')} | theirs "
                + (f"n={th['n']} med={th.get('median')}" if th else "-")
            )
    # matching agreement
    pl = pd.read_parquet(OUT / "per_list.parquet")
    pl["key"] = pl["key"].str.replace("bmr", "", regex=False)
    lm = pq.read_table(
        CMP_DIR / "match/lists.parquet",
        columns=["key", "match_status", "trizod_id", "content_flag"],
    ).to_pandas()
    mm = lm[lm.match_status == "matched"].merge(
        pl[["key", "id"]], on="key", how="outer", indicator=True
    )
    lines.append("match merge: " + str(mm["_merge"].value_counts().to_dict()))
    both = mm[mm["_merge"] == "both"]
    lines.append(f"same chain id: {(both.trizod_id == both.id).sum()} of {len(both)}")
    lines.append(
        "their snapshot_differs: "
        + str(lm[lm.content_flag == "snapshot_differs"].key.tolist())
    )
    txt = "\n".join(lines)
    (OUT / "compare.txt").write_text(txt)
    print(txt)


# --------------------------------------------------------------------------- #
# mechanism: test the "ordN.m post-fit constant" explanation against the
# makeshift LACS source found in the session scratchpad (provenance: not
# verified to be the exact makeshift 0.2.0+patch rBMRB used). That source has
# NO post-fit constant; it references the Table-8 i-1 15N correction to Gly
# (124.0 - 123.2 = 0.8 ppm) where ordN.m/TriZOD subtract 1.486 ppm, and it
# zeroes |offset| <= 0.70 (N), 0.12 (H), 0.10 (CA/CB/C).
# --------------------------------------------------------------------------- #
HN_RAW = {
    "A": 0.00,
    "C": 0.17,
    "D": 0.04,
    "E": 0.10,
    "F": 0.04,
    "G": -0.04,
    "H": 0.13,
    "I": 0.13,
    "K": 0.08,
    "L": 0.02,
    "M": 0.06,
    "N": 0.04,
    "P": 0.16,
    "Q": 0.10,
    "R": 0.10,
    "S": 0.08,
    "T": 0.09,
    "V": 0.14,
    "W": -0.08,
    "Y": 0.01,
}


def mechanism():
    pl = pd.read_parquet(OUT / "per_list.parquet")
    pl = pl[pl["in_lacs"] & ~pl["snapshot_differs"]]
    R = {"n_lists": int(len(pl))}
    thr = {"N": 0.70, "H": 0.12, "CA": 0.10, "CB": 0.10, "C": 0.10}
    for a in ATOMS5:
        v = pl[f"rbl_{a}"].dropna().abs()
        R[f"rb_lacs_{a}_fingerprint"] = {
            "n_fitted": int(v.size),
            "n_exact_zero": int((v == 0).sum()),
            "n_0_lt_abs_le_thr": int(((v > 0) & (v <= thr[a] + 1e-9)).sum()),
            "threshold": thr[a],
            "min_nonzero_abs": float(v[v > 0].min()),
        }
    # N: expected rb_sub - tz = -0.686 (baseline) vs -0.465 (post-fit constant)
    d = pl["rbl_N"] - pl["tzl_N"]
    nz = pl["rbl_N"].notna() & (pl["rbl_N"] != 0)
    tz_big = pl["tzl_N"].abs() > 0.70 + 0.686  # both would be non-thresholded
    R["N_diff_all"] = stats(d)
    R["N_diff_rb_nonzero"] = stats(d[nz])
    R["N_diff_rb_nonzero_plus_0.686"] = stats(d[nz] + 0.686)
    R["N_diff_rb_nonzero_plus_0.465"] = stats(d[nz] + 0.465)
    R["N_diff_tz_abs_gt_1.386"] = stats(d[nz & tz_big])
    R["N_frac_rb_zero"] = round(float((pl["rbl_N"] == 0).mean()), 4)
    # H: makeshift applies no i-1 HN correction; TriZOD subtracts (hn_raw - 0.005).
    # Expected rb_sub - tz ~= mean over fitted i of (hn_raw[prev] - 0.005);
    # approximated from the sequence (prev not G/H/C/P, curr not P).
    seqs = pd.read_parquet(OUT / "residues.parquet", columns=["key"]).drop_duplicates()
    del seqs
    import pyarrow.parquet as pq

    ds = (
        pq.read_table(REL / "trizod_dataset.parquet", columns=["id", "sequence"])
        .to_pandas()
        .set_index("id")["sequence"]
    )
    exp_h = []
    for tid in pl["id"]:
        s = ds[tid]
        c = [
            HN_RAW[s[i - 1]] - 0.005
            for i in range(1, len(s))
            if s[i] != "P" and s[i - 1] in HN_RAW and s[i - 1] not in "GHCP"
        ]
        exp_h.append(np.mean(c) if c else np.nan)
    pl = pl.assign(exp_h=exp_h)
    dh = pl["rbl_H"] - pl["tzl_H"]
    nzh = pl["rbl_H"].notna() & (pl["rbl_H"] != 0)
    R["H_diff_rb_nonzero"] = stats(dh[nzh])
    R["H_expected_from_seq"] = stats(pl.loc[nzh, "exp_h"])
    R["H_diff_minus_expected"] = stats((dh - pl["exp_h"])[nzh])
    R["H_diff_minus_0.049"] = stats((dh + 0.049)[nzh])
    json.dump(R, open(OUT / "results_mechanism.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


def extras():
    pl = pd.read_parquet(OUT / "per_list.parquet")
    ok = ~pl["snapshot_differs"]
    R = {}
    b = pl[ok & pl["in_lacs"] & pl["in_panav"]]
    for a in ["CA", "CB", "C", "N", "H"]:
        d = (b[f"rbl_{a}"] - b[f"tzl_{a}"]).dropna()
        R[f"lists_both_rbl_minus_tzl_{a}_within0.3"] = (
            round(float((d.abs() <= 0.3 + 1e-9).mean()), 4),
            int(d.size),
        )
    L = pl[ok & pl["in_lacs"]]
    P = pl[ok & pl["in_panav"]]
    R["lacs_C_unfitted_lists"] = int(L["rbl_C"].isna().sum())
    R["panav_C_unfitted_lists"] = int(P["rbp_C"].isna().sum())
    R["lacs_lists"] = int(len(L))
    R["panav_lists"] = int(len(P))
    for a in ["CA", "C", "N"]:
        d = (L[f"rbl_{a}"] - L[f"tzt_{a}"]).dropna().abs()
        R[f"q95_abs_rbl_minus_tz_total_{a}"] = round(float(d.quantile(0.95)), 3)
    for k in ["bmr51597_2", "bmr30591_1"]:
        r = pl[pl["key"] == k].iloc[0]
        R[k] = {a: round(float(r[f"rbl_{a}"] - r[f"tzt_{a}"]), 3) for a in ATOMS5}
    json.dump(R, open(OUT / "results_extras.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    {
        "prepare": prepare,
        "score": score,
        "analyse": analyse_g,
        "compare": compare,
        "mechanism": mechanism,
        "extras": extras,
    }[sys.argv[1]]()

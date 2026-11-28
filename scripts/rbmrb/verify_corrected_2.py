"""Adversarial verifier #2 for analyse_corrected.py (TriZOD vs rBMRB corrected shifts / G).

Independent recomputation from RAW inputs only:
  * rBMRB JSON (noref_v1, lacs_v1, panav_v1)  -- never the .pkl
  * NMR-STAR snapshot (k-th assigned_chemical_shifts saveframe -> _Assigned_chem_shift_list.ID)
  * trizod_dataset.parquet / trizod_shifts.parquet (v0.4.1)
The analysis script and the match/foundation parquet are NOT imported or read here; the
numbers are compared by hand with corrected/results.json|md and match/lists.parquet.

Stages (argv[1]):
  partA   mapping + residue/per-list corrected-shift statistics + null baselines -> partA.json, pairs
  score   G-score re-scoring on a seeded random subsample of chains (serial)   -> scores.pkl
  partA2  exact-zero (thresholded) rBMRB LACS offsets, N constant test         -> partA2.json
  partB   G statistics from scores.pkl                                         -> partB.json

Run from the worktree root:
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_corrected_2.py partA
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_corrected_2.py score [N]
  uv run --with pyarrow --with scipy python scripts/rbmrb/verify_corrected_2.py partB
"""

import os
import json
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from trizod.offsets import lacs_off_ppm_col, off_sigma_col, total_off_ppm_col

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = ROOT / "data/release/trizod-dataset-v0.4.1"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_corrected_2"
OUT.mkdir(parents=True, exist_ok=True)

ATOMS = ["H", "N", "CA", "CB", "C"]
BB7 = [
    "C",
    "CA",
    "CB",
    "H",
    "HA",
    "HB",
    "N",
]  # TriZOD column order is BACKBONE_ATOMS; checked at runtime


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- #
# rBMRB loading
# --------------------------------------------------------------------------- #
def load_rb(name, cols):
    d = json.load(open(RB / f"bmrb_cs_data_withoffset_{name}.json"))
    out = {}
    for row, eid in d["entry_ID"].items():
        rec = {"sequence": d["sequence"][row]}
        for c in cols:
            v = d[c].get(row)
            rec[c] = (
                None
                if v is None
                else np.array([np.nan if x is None else float(x) for x in v])
            )
        if "offset" in d:
            rec["offset"] = d["offset"].get(row) or {}
        if eid in out:
            raise RuntimeError(f"duplicate entry_ID {eid} in {name}")
        out[eid] = rec
    del d
    return out


# --------------------------------------------------------------------------- #
# NMR-STAR: ordered list IDs of assigned_chemical_shifts saveframes
# --------------------------------------------------------------------------- #
_ID_RE = re.compile(r"^\s*_Assigned_chem_shift_list\.ID\s+(\S+)")
_CAT_RE = re.compile(r"^\s*_Assigned_chem_shift_list\.Sf_category\s+(\S+)")


def list_ids(entry):
    p = SNAP / f"bmr{entry}" / f"bmr{entry}_3.str"
    if not p.exists():
        return None
    ids, ncat = [], 0
    with open(p, errors="replace") as fh:
        for line in fh:
            m = _ID_RE.match(line)
            if m:
                ids.append(m.group(1).strip("'\""))
            elif _CAT_RE.match(line):
                ncat += 1
    if ncat != len(ids):
        raise RuntimeError(f"{entry}: {ncat} categories vs {len(ids)} IDs")
    return ids


def stats(r, thr):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {"n": 0}
    med = float(np.median(r))
    o = {
        "n": int(r.size),
        "median": round(med, 6),
        "MAD": round(float(np.median(np.abs(r - med))), 6),
        "RMSD": round(float(np.sqrt(np.mean(r**2))), 6),
        "mean": round(float(np.mean(r)), 6),
    }
    for t in thr:
        o[f"within_{t}"] = round(float(np.mean(np.abs(r) <= t + 1e-9)), 6)
    return o


# --------------------------------------------------------------------------- #
# Part A
# --------------------------------------------------------------------------- #
def part_a():
    import pyarrow.parquet as pq

    t0 = time.time()
    noref = load_rb("noref_v1", ATOMS)
    lacs = load_rb("lacs_v1", ATOMS)
    panav = load_rb("panav_v1", ATOMS + ["HA"])
    log(
        f"loaded rBMRB noref={len(noref)} lacs={len(lacs)} panav={len(panav)} ({time.time() - t0:.0f}s)"
    )
    # sanity: same sequence across files for the same key
    nseqdiff = sum(
        1 for k in lacs if k in noref and lacs[k]["sequence"] != noref[k]["sequence"]
    )
    nseqdiff += sum(
        1 for k in panav if k in noref and panav[k]["sequence"] != noref[k]["sequence"]
    )
    not_in_noref = [k for k in list(lacs) + list(panav) if k not in noref]

    ds = pq.read_table(
        REL / "trizod_dataset.parquet",
        columns=[
            "id",
            "entry_id",
            "st_id",
            "entity_id",
            "entity_assem_id",
            "sequence",
            "gscores",
            "mask",
            "ph",
            "temperature",
            "ionic_strength",
            "label_tier_source",
        ]
        + [
            f"{p}_{a}_{s}"
            for a in BB7
            for (p, s) in [("lacs_off", "ppm"), ("total_off", "ppm"), ("off", "sigma")]
        ],
    ).to_pandas()
    ds_by_list = defaultdict(list)
    for i, r in enumerate(ds.itertuples(index=False)):
        ds_by_list[(r.entry_id, r.st_id)].append(i)

    # mapping
    rows = []
    idcache = {}
    for key, rec in noref.items():
        m = re.fullmatch(r"bmr(\d+)_(\d+)", key)
        entry, k = m.group(1), int(m.group(2))
        if entry not in idcache:
            idcache[entry] = list_ids(entry)
        ids = idcache[entry]
        st = None if ids is None or k > len(ids) else ids[k - 1]
        cands = ds_by_list.get((entry, st), []) if st is not None else []
        rows.append(
            {
                "key": key,
                "entry": entry,
                "k": k,
                "n_lists": None if ids is None else len(ids),
                "st_id": st,
                "cands": cands,
            }
        )
    mp = pd.DataFrame(rows)
    mp["status"] = np.where(
        mp.st_id.isna(),
        "no_snapshot_list",
        np.where(mp.cands.str.len() == 0, "no_trizod_chain", "candidate"),
    )
    log(
        mp.status.value_counts().to_dict(),
        "multi-candidate lists:",
        int((mp.cands.str.len() > 1).sum()),
    )

    # load the shifts of all candidate chains
    cand_ids = sorted({ds.id.iloc[i] for c in mp.cands for i in c})
    t0 = time.time()
    sh = pq.read_table(
        REL / "trizod_shifts.parquet",
        columns=["id", "seq_id", "comp_id", "atom_id", "val_ppm", "val_corrected_ppm"],
        filters=[("atom_id", "in", ATOMS + ["HA", "HA2", "HA3"])],
    ).to_pandas()
    sh = sh[sh.id.isin(set(cand_ids))]
    log(f"shift rows {len(sh)} ({time.time() - t0:.0f}s)")
    sh["atomx"] = sh.atom_id.replace({"HA2": "HA", "HA3": "HA"})
    g = sh.groupby(["id", "seq_id", "atomx"], sort=False).agg(
        raw=("val_ppm", "mean"),
        cor=("val_corrected_ppm", "mean"),
        ncor=("val_corrected_ppm", "count"),
        nrow=("val_ppm", "size"),
        comp=("comp_id", "first"),
    )
    # corrected mean must not average over a partially-null group
    g.loc[g.ncor < g.nrow, "cor"] = np.nan
    g = g.reset_index()
    per_chain = {cid: sub for cid, sub in g.groupby("id", sort=False)}
    del sh

    def tz_arrays(cid, L):
        sub = per_chain.get(cid)
        out = {}
        for a in ATOMS + ["HA"]:
            raw = np.full(L, np.nan)
            cor = np.full(L, np.nan)
            if sub is not None:
                s = sub[sub.atomx == a]
                pos = s.seq_id.to_numpy() - 1
                ok = (pos >= 0) & (pos < L)
                raw[pos[ok]] = s.raw.to_numpy()[ok]
                cor[pos[ok]] = s.cor.to_numpy()[ok]
            out[a] = (raw, cor)
        return out

    # choose one TriZOD chain per list (no double counting): identical sequence and
    # the most raw-identical cells; record ties
    chosen, seq_rel, nexact_l, nrb_l, tie_l = [], [], [], [], []
    tzcache = {}
    for r in mp.itertuples():
        rb = noref[r.key]
        best = None
        ties = 0
        for i in r.cands:
            cid = ds.id.iloc[i]
            seq = ds.sequence.iloc[i]
            L = len(rb["sequence"])
            if seq != rb["sequence"]:
                continue
            arr = tz_arrays(cid, L)
            ne = 0
            nrb = 0
            for a in ATOMS:
                v = rb[a]
                f = np.isfinite(v)
                nrb += int(f.sum())
                ne += int((np.abs(v[f] - arr[a][0][f]) < 5e-4).sum())
            if best is None or ne > best[1]:
                best, ties = (i, ne, nrb, arr), 0
            elif ne == best[1]:
                ties += 1
        if best is None:
            chosen.append(-1)
            seq_rel.append("differs" if r.cands else "")
            nexact_l.append(0)
            nrb_l.append(0)
            tie_l.append(0)
        else:
            chosen.append(best[0])
            seq_rel.append("identical")
            nexact_l.append(best[1])
            nrb_l.append(best[2])
            tie_l.append(ties)
            tzcache[r.key] = best[3]
    mp["chosen"] = chosen
    mp["seq_rel"] = seq_rel
    mp["n_exact"] = nexact_l
    mp["n_rb"] = nrb_l
    mp["frac_exact"] = mp.n_exact / mp.n_rb.replace(0, np.nan)
    mp["ties"] = tie_l
    mp.loc[(mp.status == "candidate") & (mp.chosen < 0), "status"] = "seq_differs"
    mp.loc[(mp.status == "candidate"), "status"] = "matched"
    # low raw identity = wrong list or snapshot changed
    mp.loc[(mp.status == "matched") & (mp.frac_exact < 0.9), "status"] = (
        "matched_lowexact"
    )
    log(mp.status.value_counts().to_dict())
    log(
        "frac_exact quantiles (matched):",
        mp.loc[mp.status == "matched", "frac_exact"]
        .quantile([0, 0.01, 0.05, 0.5])
        .round(4)
        .to_dict(),
    )

    M = mp[mp.status == "matched"].copy()
    M["tzid"] = [ds.id.iloc[i] for i in M.chosen]

    res = {
        "mapping": {
            "n_noref": len(noref),
            "n_lacs": len(lacs),
            "n_panav": len(panav),
            "rb_seq_differs_across_files": nseqdiff,
            "lacs_or_panav_not_in_noref": len(not_in_noref),
            "status_counts": mp.status.value_counts().to_dict(),
            "n_multi_candidate_lists": int((mp.cands.str.len() > 1).sum()),
            "n_matched_with_tied_best_candidate": int((M.ties > 0).sum()),
            "n_distinct_trizod_chains_matched": int(M.tzid.nunique()),
            "frac_exact_matched_q": M.frac_exact.quantile([0, 0.01, 0.05, 0.5])
            .round(5)
            .to_dict(),
            "lowexact_examples": mp.loc[
                mp.status == "matched_lowexact", ["key", "st_id", "frac_exact"]
            ]
            .head(10)
            .to_dict("records"),
        }
    }

    # ---------- residue-level corrected residuals ----------
    resid = {}
    pairs_out = []
    for meth, src, atoms in [("lacs", lacs, ATOMS), ("panav", panav, ATOMS + ["HA"])]:
        resid[meth] = {}
        for a in atoms:
            rr, rr_nofilter, base_rb_vs_raw, base_tz_vs_raw = [], [], [], []
            tz_zero, n_rb_without_tz, n_rawdiff = 0, 0, 0
            for r in M.itertuples():
                if r.key not in src:
                    continue
                v = src[r.key][a]
                if v is None:
                    continue
                raw_rb = noref[r.key][a] if a != "HA" else src[r.key]["HA"]
                tzraw, tzcor = tzcache[r.key][a]
                both = np.isfinite(v) & np.isfinite(tzcor)
                n_rb_without_tz += int((np.isfinite(v) & ~np.isfinite(tzcor)).sum())
                ident = both & (np.abs(raw_rb - tzraw) < 5e-4)
                n_rawdiff += int((both & ~ident).sum())
                d = v[ident] - tzcor[ident]
                rr.append(d)
                rr_nofilter.append(v[both] - tzcor[both])
                base_rb_vs_raw.append(v[ident] - tzraw[ident])  # rBMRB correction alone
                base_tz_vs_raw.append(
                    tzcor[ident] - tzraw[ident]
                )  # TriZOD correction alone
                tz_zero += int((np.abs(tzcor[ident] - tzraw[ident]) < 1e-9).sum())
                if a in ("N", "CA", "C") and meth == "lacs":
                    pairs_out.append(
                        pd.DataFrame(
                            {
                                "key": r.key,
                                "atom": a,
                                "pos": np.where(ident)[0],
                                "rb": v[ident],
                                "tz": tzcor[ident],
                                "raw": tzraw[ident],
                            }
                        )
                    )
            rr = np.concatenate(rr) if rr else np.array([])
            thr = (0.02, 0.05) if a in ("H", "HA") else (0.1, 0.3)
            resid[meth][a] = {
                "raw_identical": stats(rr, thr),
                "no_rawfilter": stats(np.concatenate(rr_nofilter), thr),
                "baseline_rbmrb_correction_alone(rb_cor-raw)": stats(
                    np.concatenate(base_rb_vs_raw), thr
                ),
                "baseline_trizod_correction_alone(tz_cor-raw)": stats(
                    np.concatenate(base_tz_vs_raw), thr
                ),
                "n_pairs_trizod_offset_exactly_zero": tz_zero,
                "n_rb_cells_without_tz_corrected": n_rb_without_tz,
                "n_pairs_removed_by_rawfilter": n_rawdiff,
            }
            log(meth, a, resid[meth][a]["raw_identical"])
    res["residue_residual_rb_minus_tz"] = resid
    pd.concat(pairs_out).to_parquet(OUT / "pairs_lacs_N_CA_C.parquet")

    # ---------- per-list offset comparisons (TriZOD sign: subtractive) ----------
    pl = []
    for r in M.itertuples():
        i = r.chosen
        row = {
            "key": r.key,
            "tzid": r.tzid,
            "in_lacs": r.key in lacs,
            "in_panav": r.key in panav,
        }
        for a in BB7:
            row[f"tz_lacs_{a}"] = ds[lacs_off_ppm_col(a)].iloc[i]
            row[f"tz_total_{a}"] = ds[total_off_ppm_col(a)].iloc[i]
            row[f"tz_sigma_{a}"] = ds[off_sigma_col(a)].iloc[i]
        for meth, src in [("lacs", lacs), ("panav", panav)]:
            off = src[r.key]["offset"] if r.key in src else {}
            for a in ATOMS:
                v = off.get(a)
                row[f"rb_{meth}_sub_{a}"] = np.nan if v is None else -float(v)
        # number of rBMRB CA cells (for LACS firing threshold check)
        row["n_rb_CA"] = int(np.isfinite(noref[r.key]["CA"]).sum())
        pl.append(row)
    pl = pd.DataFrame(pl)
    pl.to_parquet(OUT / "per_list.parquet")
    perlist = {}
    for a in ATOMS:
        o = {}
        both = pl[pl.in_lacs & pl.in_panav]
        L = pl[pl.in_lacs]
        P = pl[pl.in_panav]
        o["rb_lacs_minus_tz_lacs"] = stats(
            L[f"rb_lacs_sub_{a}"] - L[f"tz_lacs_{a}"], (0.1, 0.3)
        )
        o["rb_lacs_minus_tz_total"] = stats(
            L[f"rb_lacs_sub_{a}"] - L[f"tz_total_{a}"], (0.1, 0.3)
        )
        o["rb_panav_minus_tz_total"] = stats(
            P[f"rb_panav_sub_{a}"] - P[f"tz_total_{a}"], (0.1, 0.3)
        )
        o["both:rb_lacs_minus_rb_panav"] = stats(
            both[f"rb_lacs_sub_{a}"] - both[f"rb_panav_sub_{a}"], (0.1, 0.3)
        )
        o["both:tz_lacs_minus_rb_panav"] = stats(
            both[f"tz_lacs_{a}"] - both[f"rb_panav_sub_{a}"], (0.1, 0.3)
        )
        o["both:tz_total_minus_rb_panav"] = stats(
            both[f"tz_total_{a}"] - both[f"rb_panav_sub_{a}"], (0.1, 0.3)
        )
        o["both:rb_lacs_minus_tz_lacs"] = stats(
            both[f"rb_lacs_sub_{a}"] - both[f"tz_lacs_{a}"], (0.1, 0.3)
        )
        # default-zero artifact checks
        o["rb_lacs_exact_zero_frac"] = round(
            float((L[f"rb_lacs_sub_{a}"].abs() == 0).mean()), 4
        )
        o["rb_lacs_null_frac"] = round(float(L[f"rb_lacs_sub_{a}"].isna().mean()), 4)
        o["tz_lacs_exact_zero_frac(lacs lists)"] = round(
            float((L[f"tz_lacs_{a}"] == 0).mean()), 4
        )
        o["tz_total_null_frac(lacs lists)"] = round(
            float(L[f"tz_total_{a}"].isna().mean()), 4
        )
        nz = L[(L[f"rb_lacs_sub_{a}"].abs() > 0) & (L[f"tz_lacs_{a}"] != 0)]
        o["rb_lacs_minus_tz_lacs|both_nonzero"] = stats(
            nz[f"rb_lacs_sub_{a}"] - nz[f"tz_lacs_{a}"], (0.1, 0.3)
        )
        o["pearson_rb_lacs_vs_tz_lacs|both_nonzero"] = (
            round(
                float(np.corrcoef(nz[f"rb_lacs_sub_{a}"], nz[f"tz_lacs_{a}"])[0, 1]), 4
            )
            if len(nz) > 2
            else None
        )
        o["null_baseline:|rb_lacs_sub|"] = stats(L[f"rb_lacs_sub_{a}"], (0.1, 0.3))
        o["null_baseline:|tz_total|(lacs lists)"] = stats(
            L[f"tz_total_{a}"], (0.1, 0.3)
        )
        o["rb_panav_null_frac"] = round(float(P[f"rb_panav_sub_{a}"].isna().mean()), 4)
        perlist[a] = o
        log(
            "per-list",
            a,
            {
                k: (v.get("median"), v.get("n"), v.get("within_0.3"))
                if isinstance(v, dict)
                else v
                for k, v in o.items()
            },
        )
    res["per_list"] = perlist
    # does TriZOD fire LACS at all when n_CA < 20?
    res["tz_lacs_CA_zero_frac_by_nCA"] = {
        "nCA<20": round(float((pl.loc[pl.n_rb_CA < 20, "tz_lacs_CA"] == 0).mean()), 4)
        if (pl.n_rb_CA < 20).any()
        else None,
        "nCA>=20": round(
            float((pl.loc[pl.n_rb_CA >= 20, "tz_lacs_CA"] == 0).mean()), 4
        ),
    }
    M[
        ["key", "entry", "k", "st_id", "tzid", "n_exact", "n_rb", "frac_exact", "ties"]
    ].to_parquet(OUT / "match.parquet")
    json.dump(res, open(OUT / "partA.json", "w"), indent=1, default=float)
    log("wrote", OUT / "partA.json")


# --------------------------------------------------------------------------- #
# Scoring (subsample)
# --------------------------------------------------------------------------- #
def score(nsample):
    import importlib

    import pyarrow.parquet as pq

    from trizod import potenci

    scoring = importlib.import_module("trizod.scoring.scoring")
    from trizod.constants import BACKBONE_ATOMS

    assert set(BACKBONE_ATOMS) == set(BB7), (
        BACKBONE_ATOMS
    )  # scoring indexes by BACKBONE_ATOMS order
    M = pd.read_parquet(OUT / "match.parquet")
    pl = pd.read_parquet(OUT / "per_list.parquet").set_index("key")
    M = M[M.key.isin(pl.index[pl.in_lacs | pl.in_panav])]
    rng = np.random.default_rng(20261127)
    pick = M.iloc[np.sort(rng.choice(len(M), size=min(nsample, len(M)), replace=False))]
    ids = set(pick.tzid)
    ds = pq.read_table(REL / "trizod_dataset.parquet").to_pandas().set_index("id")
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
            "is_backbone",
        ],
        filters=[("is_backbone", "=", True)],
    ).to_pandas()
    sh = sh[sh.id.isin(ids)]
    shg = {k: v for k, v in sh.groupby("id", sort=False)}
    slot = {"HA2": "HA", "HA3": "HA", "HB1": "HB", "HB2": "HB", "HB3": "HB"}

    def to_rows(df, O):
        rows = []
        for r in df.itertuples(index=False):
            s = slot.get(r.atom_id, r.atom_id)
            val = r.val_ppm - O.get(s, 0.0)
            err = np.nan if pd.isna(r.val_err_ppm) else float(r.val_err_ppm)
            amb = "." if pd.isna(r.ambiguity_code) else str(int(r.ambiguity_code))
            rows.append(
                (
                    "1",
                    "1",
                    str(int(r.seq_id)),
                    r.comp_id,
                    r.atom_id,
                    r.atom_type,
                    repr(float(val)),
                    err,
                    amb,
                )
            )
        return rows

    def g_of(seq, df, O, pred, mode, maskatoms):
        ret = scoring.get_offset_corrected_shifts(
            seq, to_rows(df, O), pred, rereference_mode=mode
        )
        if ret is None:
            return None
        absw, cmp_mask = ret[1], ret[2].copy()
        for j, a in enumerate(BACKBONE_ATOMS):
            if a in maskatoms:
                cmp_mask[:, j] = False
        if not cmp_mask.any():
            return np.full(len(seq), np.nan)
        return scoring.compute_gscores(
            *scoring.convert_to_triplet_data(absw, cmp_mask), cmp_mask
        )

    out = {}
    t0 = time.time()
    for n, r in enumerate(pick.itertuples()):
        d = ds.loc[r.tzid]
        seq = d.sequence
        pH = 7.0 if pd.isna(d.ph) else float(str(d.ph))
        T = 298.0 if pd.isna(d.temperature) else float(str(d.temperature))
        ion = 0.1 if pd.isna(d.ionic_strength) else float(str(d.ionic_strength))
        pred = potenci.get_pred_shifts(seq, T, pH, ion, pH != 7.0)
        maskatoms = {a for a in BACKBONE_ATOMS if pd.isna(d[off_sigma_col(a)])}
        tz = {
            a: (
                0.0
                if pd.isna(d[total_off_ppm_col(a)])
                else float(d[total_off_ppm_col(a)])
            )
            for a in BACKBONE_ATOMS
        }
        p = pl.loc[r.key]
        sc = {}
        df = shg.get(r.tzid)
        sc["released"] = np.array(d.gscores, float)
        sc["both_deposited"] = g_of(seq, df, {}, pred, "both", maskatoms)
        sc["ctrl_tz"] = g_of(seq, df, tz, pred, "none", maskatoms)
        sc["raw_none"] = g_of(seq, df, {}, pred, "none", maskatoms)
        for meth in ("lacs", "panav"):
            if not p[f"in_{meth}"]:
                continue
            O = dict(tz)
            for a in ATOMS:
                v = p[f"rb_{meth}_sub_{a}"]
                if np.isfinite(v):
                    O[a] = float(v)
            sc[f"{meth}_hyb"] = g_of(seq, df, O, pred, "none", maskatoms)
        out[r.tzid] = sc
        if n % 100 == 0:
            log(n, len(pick), f"{time.time() - t0:.0f}s")
    pickle.dump(
        {"keys": list(pick.key), "tzids": list(pick.tzid), "scores": out},
        open(OUT / "scores.pkl", "wb"),
    )
    log("scored", len(out), f"{time.time() - t0:.0f}s")


def classes(g):
    c = np.full(g.shape, -1)
    c[g < 0.15] = 0
    c[(g >= 0.15) & (g < 0.35)] = 1
    c[g >= 0.35] = 2
    return c


def cmp(ref, alt):
    a = np.concatenate([ref[k] for k in ref])
    b = np.concatenate([alt[k] for k in ref])
    f = np.isfinite(a) & np.isfinite(b)
    a, b = a[f], b[f]
    d = b - a
    ma = np.array(
        [
            np.nanmean(
                np.where(np.isfinite(alt[k]) & np.isfinite(ref[k]), ref[k], np.nan)
            )
            for k in ref
        ]
    )
    mb = np.array(
        [
            np.nanmean(
                np.where(np.isfinite(alt[k]) & np.isfinite(ref[k]), alt[k], np.nan)
            )
            for k in ref
        ]
    )
    ok = np.isfinite(ma) & np.isfinite(mb)
    from scipy.stats import pearsonr, spearmanr

    o = {
        "chains": int(ok.sum()),
        "residues": int(f.sum()),
        "median_abs_dG": round(float(np.median(np.abs(d))), 6),
        "q90_abs_dG": round(float(np.quantile(np.abs(d), 0.9)), 6),
        "q99_abs_dG": round(float(np.quantile(np.abs(d), 0.99)), 6),
        "mean_signed_dG": round(float(np.mean(d)), 6),
        "class_change": round(float(np.mean(classes(a) != classes(b))), 6),
        "cross_0.35": round(float(np.mean((a >= 0.35) != (b >= 0.35))), 6),
        "chain_meanG_pearson": round(float(pearsonr(ma[ok], mb[ok])[0]), 4),
        "chain_meanG_spearman": round(float(spearmanr(ma[ok], mb[ok])[0]), 4),
    }
    dm = mb[ok] - ma[ok]
    bins = {}
    for lo, hi in [(0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 1.01)]:
        s = (ma[ok] >= lo) & (ma[ok] < hi)
        if s.sum():
            bins[f"[{lo},{hi})"] = {
                "n": int(s.sum()),
                "median_d_meanG": round(float(np.median(dm[s])), 4),
                "frac_drop_gt_0.05": round(float(np.mean(dm[s] < -0.05)), 4),
            }
    o["by_chain_meanG"] = bins
    return o


def part_b():
    S = pickle.load(open(OUT / "scores.pkl", "rb"))["scores"]
    res = {"n_chains_sampled": len(S)}
    # validation
    for name in ("both_deposited", "ctrl_tz"):
        diffs, mask_mismatch = [], 0
        for k, sc in S.items():
            a, b = sc["released"], sc[name]
            if b is None:
                mask_mismatch += 1
                continue
            mask_mismatch += int(np.any(np.isfinite(a) != np.isfinite(b)))
            f = np.isfinite(a) & np.isfinite(b)
            diffs.append(np.abs(a[f] - b[f]))
        dd = np.concatenate(diffs)
        res[f"validation_{name}_vs_released"] = {
            "residues": int(dd.size),
            "frac_within_1e-4": round(float(np.mean(dd <= 1e-4)), 6),
            "max": round(float(dd.max()), 5),
            "n_gt_1e-3": int((dd > 1e-3).sum()),
            "chains_with_scored_set_mismatch_or_fail": mask_mismatch,
        }
    ok = {k: v for k, v in S.items() if v["ctrl_tz"] is not None}
    ref = {k: v["ctrl_tz"] for k, v in ok.items()}
    for sc in ("lacs_hyb", "panav_hyb", "raw_none"):
        ks = [k for k in ok if ok[k].get(sc) is not None]
        res[f"{sc}_vs_ctrl_tz"] = cmp(
            {k: ref[k] for k in ks}, {k: ok[k][sc] for k in ks}
        )
    ks = [
        k
        for k in ok
        if ok[k].get("lacs_hyb") is not None and ok[k].get("panav_hyb") is not None
    ]
    res["lacs_hyb_vs_panav_hyb"] = cmp(
        {k: ok[k]["lacs_hyb"] for k in ks}, {k: ok[k]["panav_hyb"] for k in ks}
    )
    # released gscores as reference instead of ctrl_tz (robustness)
    ks = [k for k in ok if ok[k].get("lacs_hyb") is not None]
    res["lacs_hyb_vs_released"] = cmp(
        {k: ok[k]["released"] for k in ks}, {k: ok[k]["lacs_hyb"] for k in ks}
    )
    json.dump(res, open(OUT / "partB.json", "w"), indent=1)
    log(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- #
# Part A2: exact-zero rBMRB LACS offsets and the N post-fit-constant hypothesis
# --------------------------------------------------------------------------- #
def part_a2():
    pl = pd.read_parquet(OUT / "per_list.parquet")
    L = pl[pl.in_lacs].copy()
    res = {}
    for a in ATOMS:
        rb, tzl, tzt = L[f"rb_lacs_sub_{a}"], L[f"tz_lacs_{a}"], L[f"tz_total_{a}"]
        z = rb.abs() == 0
        nz = rb.notna() & ~z
        o = {
            "n_lists": int(rb.notna().sum()),
            "frac_rb_exact_zero": round(float(z.mean()), 4),
        }
        o["median_|tz_lacs|_where_rb_zero"] = round(float(tzl[z].abs().median()), 4)
        o["median_|tz_lacs|_where_rb_nonzero"] = round(float(tzl[nz].abs().median()), 4)
        o["median_tz_lacs_where_rb_zero"] = round(float(tzl[z].median()), 4)
        o["median_rb_sub_where_nonzero"] = round(float(rb[nz].median()), 4)
        o["min_|rb_sub|_where_nonzero"] = round(float(rb[nz].abs().min()), 5)
        o["q05_|rb_sub|_where_nonzero"] = round(float(rb[nz].abs().quantile(0.05)), 5)
        d = (rb - tzl)[nz & tzl.notna()]
        o["nonzero: d=rb-tz_lacs median/IQR"] = [
            round(float(d.median()), 4),
            round(float(d.quantile(0.25)), 4),
            round(float(d.quantile(0.75)), 4),
        ]
        d0 = (rb - tzl)[z & tzl.notna()]
        o["zero: d median"] = round(float(d0.median()), 4)
        o["zero: within_0.3 (rb-tz_total)"] = round(
            float(((rb - tzt)[z].abs() <= 0.3).mean()), 4
        )
        o["nonzero: within_0.3 (rb-tz_total)"] = round(
            float(((rb - tzt)[nz].abs() <= 0.3).mean()), 4
        )
        if nz.sum() > 10:
            x, y = tzl[nz & tzl.notna()], rb[nz & tzl.notna()]
            b, c = np.polyfit(x, y, 1)
            o["nonzero: OLS rb_sub = c + b*tz_lacs"] = {
                "b": round(float(b), 4),
                "c": round(float(c), 4),
            }
        res[a] = o
    # N: hypothesised constant 0.465 ppm. TriZOD sign (subtractive): if makeshift added +0.465
    # to its fitted additive offset... test which constant best aligns nonzero lists.
    rb, tzl = L["rb_lacs_sub_N"], L["tz_lacs_N"]
    nz = rb.notna() & (rb.abs() > 0) & tzl.notna()
    for cst in (0.0, -0.465, -0.6):
        dd = rb[nz] - (tzl[nz] + cst)
        res[f"N_nonzero_after_const_{cst}"] = {
            "median": round(float(dd.median()), 4),
            "within_0.1": round(float((dd.abs() <= 0.1).mean()), 4),
            "within_0.3": round(float((dd.abs() <= 0.3).mean()), 4),
        }
    # CA/CB zero together?
    res["CA_zero_and_CB_zero_same_lists"] = round(
        float(((L.rb_lacs_sub_CA.abs() == 0) == (L.rb_lacs_sub_CB.abs() == 0)).mean()),
        4,
    )
    res["N_zero_and_H_zero_same_lists"] = round(
        float(((L.rb_lacs_sub_N.abs() == 0) == (L.rb_lacs_sub_H.abs() == 0)).mean()), 4
    )
    # PANAV agreement split by whether rBMRB LACS N is zero
    B = pl[pl.in_lacs & pl.in_panav]
    zN = B.rb_lacs_sub_N.abs() == 0
    for lab, s in (("rbN_zero", zN), ("rbN_nonzero", B.rb_lacs_sub_N.notna() & ~zN)):
        res[f"N_{lab}"] = {
            "n": int(s.sum()),
            "median_rb_lacs_minus_rb_panav": round(
                float((B.rb_lacs_sub_N - B.rb_panav_sub_N)[s].median()), 4
            ),
            "median_tz_lacs_minus_rb_panav": round(
                float((B.tz_lacs_N - B.rb_panav_sub_N)[s].median()), 4
            ),
            "median_rb_panav_sub_N": round(float(B.rb_panav_sub_N[s].median()), 4),
            "median_tz_lacs_N": round(float(B.tz_lacs_N[s].median()), 4),
        }
    json.dump(res, open(OUT / "partA2.json", "w"), indent=1)
    log(json.dumps(res, indent=1))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "partA":
        part_a()
    elif stage == "score":
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 1500)
    elif stage == "partA2":
        part_a2()
    elif stage == "partB":
        part_b()

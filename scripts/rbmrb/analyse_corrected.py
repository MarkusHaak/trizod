#!/usr/bin/env python3
"""TriZOD vs rBMRB: final corrected shifts and what the offsets mean for G-scores.

Two analyses on the lists matched by ``build_match.py``:

A. **Corrected shifts.** Per atom, the rBMRB-LACS and rBMRB-PANAV corrected values
   (v1 files; v2 is byte-identical for every v2 key) against TriZOD
   ``val_corrected_ppm`` on matched residues. Residual = rBMRB - TriZOD (ppm):
   median, MAD (raw and x1.4826), mean, RMSD, fraction within 0.1 / 0.3 ppm (13C, 15N)
   or 0.02 / 0.05 ppm (1H). Stratified by: all pairs; pairs whose raw value is
   identical on both sides (|noref - val_ppm| < 5e-4 ppm, isolates the offsets); and for
   PANAV, whether rBMRB fitted an offset for that atom in that list. Per-list
   (chain-level) offset differences are also summarised.

B. **G-score sensitivity.** Every matched chain with an rBMRB LACS or PANAV record is
   re-scored with TriZOD's released scoring functions (read-only; serial; in a
   pyarrow-free subprocess, like supp_s6_rereferencing.py) from its deposited backbone
   shifts (``trizod_shifts.parquet``, ``is_backbone``) under several offset scenarios.
   An offset vector O (ppm, TriZOD sign: scored = deposited - O) is subtracted from the
   deposited shifts, then scored with ``rereference_mode='none'`` (no further
   re-referencing) unless stated:

   * ``release_both``  : O = 0, mode ``both`` (the released pipeline) -> must reproduce
     the released ``gscores``.
   * ``ctrl_tz``       : O = TriZOD total offset (``total_off_<A>_ppm``) -> control,
     must reproduce the released ``gscores`` too.
   * ``<m>_hyb``       : O_A = rBMRB method m offset where m fitted atom A, else TriZOD's
     total offset (HA, HB, and every unfitted atom keep TriZOD's). PRIMARY scenario =
     "TriZOD with rBMRB's offsets instead of its own", d_A = O_rb - O_tz per atom.
   * ``<m>_pure``      : O_A = rBMRB offset where fitted, else 0 (exactly the shifts
     rBMRB hands over, without dropping unfitted atoms).
   * ``<m>_pot``       : O as ``<m>_pure``, then mode ``potenci-only``: TriZOD's own
     POTENCI/AIC residual stage on top of rBMRB's re-referencing (i.e. rBMRB replaces
     TriZOD's LACS stage).
   * ``<m>_only_<A>``  : O = TriZOD total, except atom A from rBMRB (attribution).
   * ``raw_none``      : O = 0, mode ``none`` (no re-referencing at all; context scale).
   * ``tz_potonly``    : O = 0, mode ``potenci-only`` (TriZOD without LACS; context).

   Atom types the release masked out of the score (``off_<A>_sigma`` null: tolerant
   ``--max-offset`` with ``--reject-shift-type-only``) are masked in every scenario.
   ``--max-offset`` is not re-applied to the ``*_pot`` scenarios (counted instead).
   Lists whose shifts changed in BMRB since the rBMRB dump (``content_flag ==
   snapshot_differs``) are excluded from B.

Run (code worktree root)::

    uv run --with pyarrow --with scipy --with matplotlib python scripts/rbmrb/analyse_corrected.py

Stages: ``prepare`` (pyarrow) -> ``score`` (subprocess ``uv run python``, no pyarrow,
imports trizod) -> ``analyse`` (pyarrow). ``all`` (default) runs the three; ``score``
is skipped when scores.npz was made from the same job files with the same scoring code
(key in scores.npz.key.json), unless ``--rescore``. ``analyse`` stops on a stale
scores.npz. Paths and release: ``rbmrb_common.py``.

Outputs: ``$RBMRB_OUT/corrected/``: results.json (every
number), results.md, residual_hist.png, gscore_delta.png, job_*.npz/json and
scores.npz (re-scoring inputs/outputs), chains.parquet (per-chain summary),
analyse_corrected.log.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from rbmrb_common import BASE, MATCH, REL, cache_key, cached, code_digest, log, stamp

from trizod.offsets import off_sigma_col, total_off_ppm_col
from trizod.provenance import file_sha256

if TYPE_CHECKING:  # imported inside the stages: score must not load pandas or pyarrow
    import pandas as pd

OUT = Path(os.environ.get("RBMRB_CORRECTED_OUT") or BASE / "corrected")  # env: testing
WT = Path(__file__).resolve().parents[2]

ATOMS7 = [
    "C",
    "CA",
    "CB",
    "HA",
    "H",
    "N",
    "HB",
]  # trizod.constants.BACKBONE_ATOMS order
RB_FIT = [
    "C",
    "CA",
    "CB",
    "H",
    "N",
]  # atoms either rBMRB method can carry an offset for
RES_ATOMS = ["H", "N", "CA", "CB", "C", "HA"]
THR = {"H": (0.02, 0.05), "HA": (0.02, 0.05)}
THR_DEFAULT = (0.1, 0.3)
RAW_TOL = 5e-4
METHODS = ["lacs", "panav"]
ORDER_CUT, DIS_CUT = 0.15, 0.35


# =====================================================================================
# stage: prepare (pyarrow)
# =====================================================================================
def stage_prepare() -> None:
    """Write the re-scoring job: job_chains.json (per chain: sequence, conditions,
    TriZOD's total offsets, masked atoms, rBMRB's offsets per method) and
    job_shifts.npz (the chains' deposited backbone shifts, in job order)."""
    import pandas as pd
    import pyarrow.parquet as pq

    OUT.mkdir(parents=True, exist_ok=True)
    L = pd.read_parquet(MATCH / "lists.parquet")
    sel = (
        (L.match_status == "matched")
        & (L.in_lacs_v1 | L.in_panav_v1)
        & (L.content_flag != "snapshot_differs")
    )
    S = L[sel].copy()
    log(
        f"[prepare] lists matched with a LACS or PANAV record, excl. snapshot_differs: {len(S)}"
    )
    ids = sorted(S.trizod_id.unique())
    assert len(ids) == len(S), "one chain per list expected"
    dcols = [
        "id",
        "sequence",
        "ph",
        "temperature",
        "ionic_strength",
        "label_tier_source",
    ]
    dcols += [total_off_ppm_col(a) for a in ATOMS7] + [off_sigma_col(a) for a in ATOMS7]
    D = pq.read_table(
        REL / "trizod_dataset.parquet", columns=dcols, filters=[("id", "in", ids)]
    ).to_pandas()
    D = D.set_index("id").loc[ids]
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
        ],
        filters=[("id", "in", ids), ("is_backbone", "==", True)],
    ).to_pandas()
    sh = sh.sort_values(["id", "seq_id", "atom_id"], kind="stable").reset_index(
        drop=True
    )
    log(f"[prepare] backbone shift rows: {len(sh)}")
    starts = sh.groupby("id", sort=True).indices
    key_of = dict(zip(S.trizod_id, S.key))
    chains = []
    order = []
    for cid in ids:
        idx = starts.get(cid)
        if idx is None:
            continue
        order.append(idx)
        r = D.loc[cid]
        lrow = S[S.trizod_id == cid].iloc[0]
        tz = {
            a: (
                None
                if pd.isna(r[total_off_ppm_col(a)])
                else float(r[total_off_ppm_col(a)])
            )
            for a in ATOMS7
        }
        masked = [a for a in ATOMS7 if pd.isna(r[off_sigma_col(a)])]
        rb = {}
        for m in METHODS:
            if not bool(lrow[f"in_{m}_v1"]):
                rb[m] = None
                continue
            rb[m] = {
                a: (
                    None
                    if pd.isna(lrow[f"rbmrb_{m}_sub_{a}_ppm"])
                    else float(lrow[f"rbmrb_{m}_sub_{a}_ppm"])
                )
                for a in RB_FIT
            }
        chains.append(
            {
                "id": cid,
                "key": key_of[cid],
                "seq": r.sequence,
                # the same imputation as supp_s6_rereferencing.recovery_sample
                "T": 298.0
                if pd.isna(r.temperature)
                else float(np.float32(r.temperature).item()),
                "pH": 7.0 if pd.isna(r.ph) else float(str(np.float32(r.ph))),
                "ion": 0.1
                if pd.isna(r.ionic_strength)
                else float(str(np.float32(r.ionic_strength))),
                "tz_total": tz,
                "masked_atoms": masked,
                "rb": rb,
                "label_tier_source": r.label_tier_source,
                "n_rows": int(len(idx)),
            }
        )
    order = np.concatenate(order)
    sh = sh.iloc[order].reset_index(drop=True)
    np.savez(
        OUT / "job_shifts.npz",
        seq_id=sh.seq_id.to_numpy(np.int32),
        comp_id=sh.comp_id.to_numpy().astype("U4"),
        atom_id=sh.atom_id.to_numpy().astype("U4"),
        atom_type=sh.atom_type.to_numpy().astype("U2"),
        val=sh.val_ppm.to_numpy(np.float64),
        err=sh.val_err_ppm.to_numpy(np.float64),
        amb=sh.ambiguity_code.astype("float64").to_numpy(),
    )
    (OUT / "job_chains.json").write_text(json.dumps(chains))
    log(f"[prepare] wrote {len(chains)} chains")


# =====================================================================================
# stage: score (NO pyarrow; imports trizod read-only)
# =====================================================================================
def _single(atom_id: str) -> str:
    """The offset slot of an atom: HA2/HA3 -> HA, HB1-3 -> HB, else itself."""
    if atom_id in ("HA2", "HA3"):
        return "HA"
    if atom_id in ("HB1", "HB2", "HB3"):
        return "HB"
    return atom_id


def scenarios(c: dict) -> list[tuple[str, dict, str]]:
    """(name, offsets over ATOMS7 in ppm to subtract, rereference_mode)."""
    tz = {a: (0.0 if c["tz_total"][a] is None else c["tz_total"][a]) for a in ATOMS7}
    zero = dict.fromkeys(ATOMS7, 0.0)
    out = [
        ("release_both", zero, "both"),
        ("raw_none", zero, "none"),
        ("tz_potonly", zero, "potenci-only"),
        ("ctrl_tz", tz, "none"),
    ]
    for m in METHODS:
        rb = c["rb"][m]
        if rb is None:
            continue
        hyb = dict(tz)
        pure = dict(zero)
        for a in RB_FIT:
            if rb[a] is not None:
                hyb[a] = rb[a]
                pure[a] = rb[a]
        out += [
            (f"{m}_hyb", hyb, "none"),
            (f"{m}_pure", pure, "none"),
            (f"{m}_pot", pure, "potenci-only"),
        ]
        for a in RB_FIT:
            if rb[a] is not None:
                one = dict(tz)
                one[a] = rb[a]
                out.append((f"{m}_only_{a}", one, "none"))
    return out


def stage_score() -> None:
    import logging
    import warnings

    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    assert "pyarrow" not in sys.modules
    from trizod.constants import BACKBONE_ATOMS
    from trizod.potenci import potenci
    from trizod.scoring.scoring import (
        compute_gscores,
        compute_zscores,
        convert_to_triplet_data,
        get_offset_corrected_shifts,
    )

    assert list(BACKBONE_ATOMS) == ATOMS7
    assert "pyarrow" not in sys.modules, "scoring must run without pyarrow"
    chains = json.loads((OUT / "job_chains.json").read_text())
    limit = int(os.environ.get("RBMRB_SCORE_LIMIT", "0"))  # testing only
    if limit:
        chains = chains[:limit]
    with np.load(OUT / "job_shifts.npz") as z:
        seq_id, comp_id, atom_id, atom_type = (
            z["seq_id"],
            z["comp_id"],
            z["atom_id"],
            z["atom_type"],
        )
        val, err, amb = z["val"], z["err"], z["amb"]
    single = np.array([_single(a) for a in atom_id])
    res_g, res_z, res_k, res_off = {}, {}, {}, {}
    status = {}
    t0 = time.time()
    pos = 0
    for n, c in enumerate(chains):
        sl = slice(pos, pos + c["n_rows"])
        pos += c["n_rows"]
        seq = c["seq"]
        try:
            pred = potenci.get_pred_shifts(
                seq, c["T"], c["pH"], c["ion"], c["pH"] != 7.0
            )
        except Exception as e:  # any POTENCI failure is recorded per chain
            status[c["id"]] = f"potenci_failed: {e!r}"
            continue
        base_v = val[sl]
        sing = single[sl]
        masked_idx = [ATOMS7.index(a) for a in c["masked_atoms"]]
        for name, off, mode in scenarios(c):
            ov = np.array([off[a] for a in sing]) if len(sing) else np.zeros(0)
            vv = base_v - ov
            rows = [
                [
                    "1",
                    "1",
                    str(int(seq_id[sl][i])),
                    str(comp_id[sl][i]),
                    str(atom_id[sl][i]),
                    str(atom_type[sl][i]),
                    float(vv[i]),
                    None if np.isnan(err[sl][i]) else float(err[sl][i]),
                    "." if np.isnan(amb[sl][i]) else str(int(amb[sl][i])),
                ]
                for i in range(len(vv))
            ]
            ret = get_offset_corrected_shifts(seq, rows, pred, rereference_mode=mode)
            key = (c["id"], name)
            if ret is None:
                status[f"{c['id']}|{name}"] = "scoring_returned_none"
                continue
            absw, cmp = ret[1], ret[2].copy()
            for i in masked_idx:
                cmp[:, i] = False
            if not cmp.any():
                g = np.full(len(seq), np.nan)
                zs = np.full(len(seq), np.nan)
                k = np.zeros(len(seq))
            else:
                td, tdof = convert_to_triplet_data(absw, cmp)
                g = compute_gscores(td, tdof, cmp)
                zs = compute_zscores(td, tdof, cmp)
                k = tdof
            res_g[key] = np.asarray(g, float)
            res_z[key] = np.asarray(zs, float)
            res_k[key] = np.asarray(k, float)
            res_off[key] = [float(ret[4][a]) for a in ATOMS7] + [
                float(ret[9][a]) for a in ATOMS7
            ]
        if (n + 1) % 250 == 0:
            log(f"[score] {n + 1}/{len(chains)} chains, {time.time() - t0:.0f} s")
    log(
        f"[score] done: {len(chains)} chains, {time.time() - t0:.0f} s, problems: {len(status)}"
    )
    names = sorted({k[1] for k in res_g})
    ids = [c["id"] for c in chains]
    lens = np.array([len(c["seq"]) for c in chains])
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    tot = int(lens.sum())
    out = {
        "ids": np.array(ids),
        "lens": lens,
        "starts": starts,
        "names": np.array(names),
    }
    for nm in names:
        G = np.full(tot, np.nan)
        Z = np.full(tot, np.nan)
        K = np.full(tot, np.nan)
        OFF = np.full((len(ids), 14), np.nan)
        have = np.zeros(len(ids), bool)
        for j, cid in enumerate(ids):
            key = (cid, nm)
            if key in res_g:
                s = starts[j]
                G[s : s + lens[j]] = res_g[key]
                Z[s : s + lens[j]] = res_z[key]
                K[s : s + lens[j]] = res_k[key]
                OFF[j] = res_off[key]
                have[j] = True
        out[f"G_{nm}"] = G
        out[f"Z_{nm}"] = Z
        out[f"K_{nm}"] = K
        out[f"OFF_{nm}"] = OFF
        out[f"HAVE_{nm}"] = have
    np.savez_compressed(OUT / "scores.npz", **out)
    (OUT / "score_status.json").write_text(json.dumps(status, indent=1))
    if not limit:
        stamp(OUT / "scores.npz", score_key())


def score_key() -> dict:
    """What scores.npz depends on: the job files of ``prepare``, the scoring code
    (trizod.provenance.scoring_cache_version) and the scenarios."""
    from trizod.provenance import scoring_cache_version

    return cache_key(
        job_chains=file_sha256(OUT / "job_chains.json"),
        job_shifts=file_sha256(OUT / "job_shifts.npz"),
        scoring=scoring_cache_version(),
        code=code_digest(scenarios, stage_score),
    )


# =====================================================================================
# stage: analyse (pyarrow)
# =====================================================================================
def _f(x) -> float | None:
    """``x`` rounded to 6 decimals for results.json, None when not finite."""
    x = float(x)
    return None if not np.isfinite(x) else round(x, 6)


def resid_stats(r: np.ndarray, atom: str) -> dict:
    """Location, spread and within-threshold shares (THR) of the finite residuals ``r``
    (ppm)."""
    r = r[np.isfinite(r)]
    t1, t2 = THR.get(atom, THR_DEFAULT)
    if len(r) == 0:
        return {"n": 0}
    med = np.median(r)
    mad = np.median(np.abs(r - med))
    return {
        "n": int(len(r)),
        "median": _f(med),
        "mad": _f(mad),
        "mad_x1.4826": _f(1.4826 * mad),
        "mean": _f(r.mean()),
        "rmsd": _f(np.sqrt(np.mean(r**2))),
        "median_abs": _f(np.median(np.abs(r))),
        "q95_abs": _f(np.quantile(np.abs(r), 0.95)),
        f"frac_within_{t1}": _f(np.mean(np.abs(r) <= t1 + 1e-9)),
        f"frac_within_{t2}": _f(np.mean(np.abs(r) <= t2 + 1e-9)),
    }


def part_a(L: pd.DataFrame, results: dict) -> pd.DataFrame:
    """A. Corrected shifts: results["A_corrected_shifts"]. Returns the matched residue
    table with ``snap_diff`` and ``raw_same`` (for residual_plot)."""
    import pandas as pd

    R = pd.read_parquet(
        MATCH / "residues.parquet",
        columns=[
            "key",
            "atom",
            "rb_noref",
            "rb_lacs",
            "rb_panav",
            "tz_val_ppm",
            "tz_val_corrected_ppm",
            "tz_offset_applied_ppm",
            "trizod_id",
        ],
    )
    Lm = L[L.match_status == "matched"].set_index("key")
    R = R[R.key.isin(Lm.index)]
    R["snap_diff"] = R.key.map(Lm.content_flag).eq("snapshot_differs")
    # raw identity: rBMRB noref (H, N, CA, CB, C) or, for HA, the PANAV HA, which rBMRB
    # never offset-corrects (noref carries no HA)
    rb_raw = R.rb_noref.where(R.atom != "HA", R.rb_panav)
    R["raw_same"] = (rb_raw - R.tz_val_ppm).abs() < RAW_TOL
    A = {
        "definition": "residual = rBMRB corrected - TriZOD val_corrected_ppm (ppm); v1 files; matched lists only",
        "raw_identical_tol_ppm": RAW_TOL,
    }
    for m in METHODS:
        inm = R.key.map(Lm[f"in_{m}_v1"]).astype(bool)
        A[m] = {}
        for atom in RES_ATOMS:
            s = R[inm & (R.atom == atom)]
            if s[f"rb_{m}"].notna().sum() == 0:
                continue
            both = s[f"rb_{m}"].notna() & s.tz_val_corrected_ppm.notna()
            d = (s[f"rb_{m}"] - s.tz_val_corrected_ppm).to_numpy()
            ent = {
                "n_rb_values": int(s[f"rb_{m}"].notna().sum()),
                "n_rb_values_tz_corrected_null": int(
                    (
                        s[f"rb_{m}"].notna()
                        & s.tz_val_corrected_ppm.isna()
                        & s.tz_val_ppm.notna()
                    ).sum()
                ),
                "all_pairs": resid_stats(d[both.to_numpy()], atom),
                "raw_identical_pairs": resid_stats(
                    d[(both & s.raw_same).to_numpy()], atom
                ),
                "all_pairs_excl_snapshot_differs": resid_stats(
                    d[(both & ~s.snap_diff).to_numpy()], atom
                ),
            }
            # context: how big the corrections themselves are on the same pairs
            p = (both & s.raw_same).to_numpy()
            ent["context_raw_identical_pairs"] = {
                "rms_tz_offset_applied": _f(
                    np.sqrt(np.nanmean(s.tz_offset_applied_ppm.to_numpy()[p] ** 2))
                ),
                "rms_rb_correction": _f(
                    np.sqrt(np.nanmean((s[f"rb_{m}"] - s.rb_noref).to_numpy()[p] ** 2))
                )
                if atom != "HA"
                else 0.0,
            }
            if atom in RB_FIT:
                fitted = s.key.map(Lm[f"rbmrb_{m}_add_{atom}_ppm"].notna()).astype(bool)
                ent["rb_fitted_atom_pairs"] = resid_stats(
                    d[(both & s.raw_same & fitted).to_numpy()], atom
                )
                ent["rb_unfitted_atom_pairs"] = resid_stats(
                    d[(both & s.raw_same & ~fitted).to_numpy()], atom
                )
            A[m][atom] = ent
    # per-list offset difference (chain level): rBMRB sub (TriZOD sign) - TriZOD total
    per_list = {}
    for m in METHODS:
        s = Lm[Lm[f"in_{m}_v1"] & (Lm.content_flag != "snapshot_differs")]
        per_list[m] = {}
        for a in RB_FIT:
            d = (s[f"rbmrb_{m}_sub_{a}_ppm"] - s[f"tz_total_off_{a}_ppm"]).to_numpy(
                float
            )
            per_list[m][a] = resid_stats(d, a)
            per_list[m][a]["n_lists_rb_offset_null"] = int(
                s[f"rbmrb_{m}_sub_{a}_ppm"].isna().sum()
            )
    A["per_list_offset_difference_rb_minus_tz_total"] = per_list
    # cross-checks per list (TriZOD sign): rBMRB LACS vs rBMRB PANAV, TriZOD LACS stage vs
    # rBMRB LACS and vs rBMRB PANAV. Lists with both records, excl. snapshot_differs.
    s = Lm[Lm.in_lacs_v1 & Lm.in_panav_v1 & (Lm.content_flag != "snapshot_differs")]
    xc = {"n_lists": int(len(s))}
    for a in ["C", "CA", "CB", "N"]:
        rl, rp = s[f"rbmrb_lacs_sub_{a}_ppm"], s[f"rbmrb_panav_sub_{a}_ppm"]
        tl, tt = s[f"tz_lacs_off_{a}_ppm"], s[f"tz_total_off_{a}_ppm"]
        xc[a] = {
            "rb_lacs_minus_rb_panav": resid_stats((rl - rp).to_numpy(float), a),
            "tz_lacs_minus_rb_panav": resid_stats((tl - rp).to_numpy(float), a),
            "tz_total_minus_rb_panav": resid_stats((tt - rp).to_numpy(float), a),
            "rb_lacs_minus_tz_lacs": resid_stats((rl - tl).to_numpy(float), a),
            "rb_lacs_minus_tz_lacs_where_tz_lacs_nonzero": resid_stats(
                (rl - tl)[tl != 0].to_numpy(float), a
            ),
        }
    s2 = Lm[Lm.in_lacs_v1 & (Lm.content_flag != "snapshot_differs")]
    xc["H"] = {
        "rb_lacs_minus_tz_lacs": resid_stats(
            (s2.rbmrb_lacs_sub_H_ppm - s2.tz_lacs_off_H_ppm).to_numpy(float), "H"
        )
    }
    A["per_list_method_crosscheck"] = xc
    results["A_corrected_shifts"] = A
    return R


def classes(g: np.ndarray) -> np.ndarray:
    """G -> 0 ordered (< ORDER_CUT), 1 intermediate, 2 disordered (>= DIS_CUT), -1 NaN."""
    c = np.full(g.shape, -1)
    c[g < ORDER_CUT] = 0
    c[(g >= ORDER_CUT) & (g < DIS_CUT)] = 1
    c[g >= DIS_CUT] = 2
    c[~np.isfinite(g)] = -1
    return c


def cmp_g(G0, G1, starts, lens, sel_chain) -> dict:
    """Residue- and chain-level comparison of two G arrays (concatenated by chain)."""
    from scipy import stats

    resmask = np.zeros(len(G0), bool)
    cidx = np.full(len(G0), -1)
    for j in np.where(sel_chain)[0]:
        resmask[starts[j] : starts[j] + lens[j]] = True
        cidx[starts[j] : starts[j] + lens[j]] = j
    both = resmask & np.isfinite(G0) & np.isfinite(G1)
    only0 = resmask & np.isfinite(G0) & ~np.isfinite(G1)
    only1 = resmask & ~np.isfinite(G0) & np.isfinite(G1)
    d = np.abs(G1[both] - G0[both])
    c0, c1 = classes(G0[both]), classes(G1[both])
    conf = {
        f"{a}->{b}": int(((c0 == i) & (c1 == j)).sum())
        for i, a in enumerate("OID")
        for j, b in enumerate("OID")
    }
    # binary disordered (G >= 0.35) flips
    b0, b1 = G0[both] >= DIS_CUT, G1[both] >= DIS_CUT
    # chain level
    ch = []
    for j in np.where(sel_chain)[0]:
        s = slice(starts[j], starts[j] + lens[j])
        m = np.isfinite(G0[s]) & np.isfinite(G1[s])
        if m.sum() == 0:
            continue
        ch.append(
            (
                G0[s][m].mean(),
                G1[s][m].mean(),
                np.abs(G1[s][m] - G0[s][m]).mean(),
                np.abs(G1[s][m] - G0[s][m]).max(),
                np.mean(classes(G0[s][m]) != classes(G1[s][m])),
            )
        )
    ch = np.array(ch)
    out = {
        "n_chains": int(len(ch)),
        "n_residues_both_scored": int(both.sum()),
        "n_residues_scored_only_ref": int(only0.sum()),
        "n_residues_scored_only_alt": int(only1.sum()),
        "absdG_median": _f(np.median(d)),
        "absdG_mean": _f(d.mean()),
        "absdG_q90": _f(np.quantile(d, 0.9)),
        "absdG_q99": _f(np.quantile(d, 0.99)),
        "absdG_max": _f(d.max()),
        "frac_absdG_gt_0.01": _f(np.mean(d > 0.01)),
        "frac_absdG_gt_0.05": _f(np.mean(d > 0.05)),
        "frac_absdG_gt_0.1": _f(np.mean(d > 0.1)),
        "signed_dG_mean_alt_minus_ref": _f(np.mean(G1[both] - G0[both])),
        "frac_class_changed_3class": _f(np.mean(c0 != c1)),
        "n_class_changed_3class": int((c0 != c1).sum()),
        "frac_disordered_flip_G0.35": _f(np.mean(b0 != b1)),
        "class_confusion_ref_to_alt": conf,
        "frac_disordered_ref": _f(np.mean(b0)),
        "frac_disordered_alt": _f(np.mean(b1)),
        "frac_ordered_ref": _f(np.mean(c0 == 0)),
        "frac_ordered_alt": _f(np.mean(c1 == 0)),
    }
    if len(ch) > 2:
        out.update(
            {
                "chain_meanG_pearson": _f(stats.pearsonr(ch[:, 0], ch[:, 1])[0]),
                "chain_meanG_spearman": _f(stats.spearmanr(ch[:, 0], ch[:, 1])[0]),
                "chain_meanG_absdiff_median": _f(
                    np.median(np.abs(ch[:, 1] - ch[:, 0]))
                ),
                "chain_meanG_absdiff_q90": _f(
                    np.quantile(np.abs(ch[:, 1] - ch[:, 0]), 0.9)
                ),
                "chain_mean_absdG_median": _f(np.median(ch[:, 2])),
                "frac_chains_mean_absdG_gt_0.05": _f(np.mean(ch[:, 2] > 0.05)),
                "frac_chains_max_absdG_gt_0.1": _f(np.mean(ch[:, 3] > 0.1)),
                "frac_chains_any_class_change": _f(np.mean(ch[:, 4] > 0)),
                "frac_chains_class_change_gt_10pct": _f(np.mean(ch[:, 4] > 0.10)),
            }
        )
    return out


def validation_vs_released(
    z: dict, Grel: np.ndarray, starts: np.ndarray, lens: np.ndarray
) -> dict:
    """release_both and ctrl_tz against the released gscores (float32): both must
    reproduce them."""
    val = {}
    for nm in ("release_both", "ctrl_tz"):
        G = z[f"G_{nm}"]
        fin = np.isfinite(G) & np.isfinite(Grel)
        val[nm] = {
            "n_res_both": int(fin.sum()),
            "n_res_nan_mismatch": int((np.isfinite(G) != np.isfinite(Grel)).sum()),
            "max_abs_diff_vs_released": _f(np.max(np.abs(G[fin] - Grel[fin]))),
            "frac_abs_diff_le_1e-4": _f(np.mean(np.abs(G[fin] - Grel[fin]) <= 1e-4)),
            "n_res_abs_diff_gt_1e-3": int((np.abs(G[fin] - Grel[fin]) > 1e-3).sum()),
            "n_chains_with_res_diff_gt_1e-3": int(
                sum(
                    np.any(
                        np.abs(G[s : s + n] - Grel[s : s + n])[
                            np.isfinite(G[s : s + n]) & np.isfinite(Grel[s : s + n])
                        ]
                        > 1e-3
                    )
                    for s, n in zip(starts, lens)
                )
            ),
        }
    return val


def potenci_residuals(z: dict, names: list, have: dict, D: pd.DataFrame) -> dict:
    """Max-offset exceedance in the *_pot scenarios (POTENCI residual in sigma units,
    against the chain's tier ``--max-offset``)."""
    tier_max = {"unfiltered": np.inf, "tolerant": 3.0, "moderate": 3.0, "strict": 2.0}
    mx = np.array([tier_max[t] for t in D.label_tier_source])
    exc = {}
    for nm in ("lacs_pot", "panav_pot", "tz_potonly"):
        if nm not in names:
            continue
        OFF = z[f"OFF_{nm}"][:, :7]
        h = have[nm]
        over = (np.abs(OFF) > mx[:, None]).any(axis=1) & h
        exc[nm] = {
            "n_chains": int(h.sum()),
            "n_chains_any_residual_offset_over_tier_max_offset": int(over.sum()),
            "residual_offset_sigma_median_abs_nonzero": {
                a: _f(np.median(np.abs(OFF[h, i][OFF[h, i] != 0])))
                if np.any(OFF[h, i] != 0)
                else None
                for i, a in enumerate(ATOMS7)
            },
            "frac_chains_nonzero_residual": {
                a: _f(np.mean(OFF[h, i] != 0)) for i, a in enumerate(ATOMS7)
            },
        }
    return exc


def chain_table(
    z: dict,
    ref: np.ndarray,
    have: dict,
    names: list,
    chains: list[dict],
    D: pd.DataFrame,
) -> pd.DataFrame:
    """One row per chain: mean G and mean |dG| per scenario against ctrl_tz, and the
    offset difference rBMRB - TriZOD per method and atom (ppm); chains.parquet."""
    import pandas as pd

    ids, lens, starts = z["ids"], z["lens"], z["starts"]
    rows = []
    for j, cid in enumerate(ids):
        s = slice(starts[j], starts[j] + lens[j])
        r = {
            "trizod_id": cid,
            "key": chains[j]["key"],
            "split": D.split.iloc[j],
            "label_tier_source": D.label_tier_source.iloc[j],
        }
        g0 = ref[s]
        for nm in (
            "release_both",
            "raw_none",
            "tz_potonly",
            "lacs_hyb",
            "panav_hyb",
            "lacs_pot",
            "panav_pot",
            "lacs_pure",
            "panav_pure",
        ):
            if nm not in names or not have[nm][j]:
                continue
            g1 = z[f"G_{nm}"][s]
            m = np.isfinite(g0) & np.isfinite(g1)
            r[f"meanG_ctrl_{nm}"] = float(np.mean(g0[m])) if m.any() else np.nan
            r[f"meanG_{nm}"] = float(np.mean(g1[m])) if m.any() else np.nan
            r[f"mean_absdG_{nm}"] = (
                float(np.mean(np.abs(g1[m] - g0[m]))) if m.any() else np.nan
            )
            r[f"frac_class_changed_{nm}"] = (
                float(np.mean(classes(g0[m]) != classes(g1[m]))) if m.any() else np.nan
            )
        for m in METHODS:
            for a in RB_FIT:
                rb = chains[j]["rb"][m]
                tzv = chains[j]["tz_total"][a]
                r[f"d_{m}_{a}_ppm"] = (
                    np.nan
                    if rb is None or rb[a] is None or tzv is None
                    else rb[a] - tzv
                )
        rows.append(r)
    P = pd.DataFrame(rows)
    P.to_parquet(OUT / "chains.parquet", index=False)
    return P


def by_chain_disorder(P: pd.DataFrame) -> dict:
    """The effect by how disordered the chain is (chain mean G under TriZOD's own
    offsets, in bins)."""
    bins = [(0.0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 1.01)]
    strat = {}
    for nm in (
        "lacs_hyb",
        "panav_hyb",
        "lacs_pot",
        "panav_pot",
        "raw_none",
        "tz_potonly",
    ):
        if f"meanG_{nm}" not in P:
            continue
        strat[nm] = {}
        for lo, hi in bins:
            q = P[(P[f"meanG_ctrl_{nm}"] >= lo) & (P[f"meanG_ctrl_{nm}"] < hi)]
            dm = (q[f"meanG_{nm}"] - q[f"meanG_ctrl_{nm}"]).dropna()
            strat[nm][f"ctrl_meanG_[{lo},{min(hi, 1.0)})"] = {
                "n_chains": int(len(dm)),
                "median_signed_dmeanG": _f(dm.median()) if len(dm) else None,
                "median_mean_absdG": _f(q[f"mean_absdG_{nm}"].median())
                if len(dm)
                else None,
                "median_frac_class_changed": _f(q[f"frac_class_changed_{nm}"].median())
                if len(dm)
                else None,
                "frac_chains_dmeanG_lt_-0.05": _f((dm < -0.05).mean())
                if len(dm)
                else None,
            }
    return strat


def single_atom_swaps(comps: dict) -> dict:
    """The attribution summary: the per-atom single swaps (<m>_only_<A>), all chains."""
    attr = {}
    for m in METHODS:
        attr[m] = {}
        for a in RB_FIT:
            nm = f"{m}_only_{a}"
            if nm in comps:
                c = comps[nm]["all"]
                attr[m][a] = {
                    k: c[k]
                    for k in (
                        "n_chains",
                        "absdG_median",
                        "absdG_mean",
                        "absdG_q90",
                        "frac_class_changed_3class",
                        "chain_meanG_pearson",
                    )
                }
    return attr


def part_b(L: pd.DataFrame, results: dict) -> None:
    """B. G-score sensitivity: results["B_gscore_sensitivity"], chains.parquet and
    gscore_delta.png; stops on a stale scores.npz."""
    import pyarrow.parquet as pq

    if not cached(OUT / "scores.npz", score_key()):
        raise SystemExit(
            f"{OUT / 'scores.npz'} was not made from the current job files and scoring "
            "code: run the 'score' stage (or 'all')"
        )
    with np.load(OUT / "scores.npz") as zf:  # decompress every array once
        z = {k: zf[k] for k in zf.files}
    ids, lens, starts = z["ids"], z["lens"], z["starts"]
    names = list(z["names"])
    chains = json.loads((OUT / "job_chains.json").read_text())
    assert [c["id"] for c in chains] == list(ids)
    D = (
        pq.read_table(
            REL / "trizod_dataset.parquet",
            columns=[
                "id",
                "gscores",
                "mask",
                "split",
                "train_tier",
                "label_tier_source",
                "is_bound",
                "physical_state",
            ],
            filters=[("id", "in", list(ids))],
        )
        .to_pandas()
        .set_index("id")
        .loc[list(ids)]
    )
    tot = int(lens.sum())
    Grel = np.full(tot, np.nan)
    for j, cid in enumerate(ids):
        g = np.asarray(D.loc[cid, "gscores"], float)
        assert len(g) == lens[j]
        Grel[starts[j] : starts[j] + lens[j]] = g
    Lm = L[L.match_status == "matched"].set_index("trizod_id").loc[list(ids)]
    B = {
        "n_chains_scored": int(len(ids)),
        "score_problems": json.loads((OUT / "score_status.json").read_text()),
        "scenario_definitions": {
            "release_both": "deposited shifts, rereference_mode='both' (released pipeline)",
            "ctrl_tz": "deposited - TriZOD total_off_<A>_ppm, mode 'none' (control)",
            "<m>_hyb": "deposited - O; O_A = rBMRB <m> offset where fitted, else TriZOD total; mode 'none' (PRIMARY)",
            "<m>_pure": "deposited - O; O_A = rBMRB <m> offset where fitted, else 0; mode 'none'",
            "<m>_pot": "as <m>_pure, then TriZOD POTENCI/AIC residual stage (mode 'potenci-only')",
            "<m>_only_<A>": "TriZOD total offsets except atom A from rBMRB <m>; mode 'none'",
            "raw_none": "deposited, no re-referencing (mode 'none')",
            "tz_potonly": "deposited, mode 'potenci-only' (TriZOD without LACS)",
        },
    }
    allc = np.ones(len(ids), bool)
    B["validation_vs_released_gscores"] = validation_vs_released(z, Grel, starts, lens)
    # reference = released gscores where the chain reproduces, so the comparison is against
    # exactly what TriZOD ships; ctrl_tz is used as the like-for-like reference (same path)
    ref = z["G_ctrl_tz"]
    have = {nm: z[f"HAVE_{nm}"] for nm in names}
    comps = {}
    subsets = {
        "all": allc,
        "rbmrb_released_v2": Lm.in_lacs_v2.to_numpy(bool),
        "train": (D.split == "train").to_numpy(),
        "test_trizod": (D.split == "test_trizod").to_numpy(),
    }
    for nm in names:
        if nm == "ctrl_tz":
            continue
        comps[nm] = {}
        for sn, ss in subsets.items():
            sel = ss & have[nm] & have["ctrl_tz"]
            if sel.sum() == 0:
                continue
            if sn != "all" and not (
                nm.endswith(("_hyb", "_pot")) or nm in ("raw_none", "tz_potonly")
            ):
                continue
            comps[nm][sn] = cmp_g(ref, z[f"G_{nm}"], starts, lens, sel)
    B["vs_ctrl_tz"] = comps
    # same chains for the methods: lists with BOTH a LACS and a PANAV record
    both = have.get("lacs_hyb", np.zeros(len(ids), bool)) & have.get(
        "panav_hyb", np.zeros(len(ids), bool)
    )
    B["common_chains_lacs_and_panav"] = {
        nm: cmp_g(ref, z[f"G_{nm}"], starts, lens, both & have[nm])
        for nm in (
            "lacs_hyb",
            "panav_hyb",
            "lacs_pot",
            "panav_pot",
            "raw_none",
            "tz_potonly",
        )
        if nm in names
    }
    B["lacs_hyb_vs_panav_hyb"] = cmp_g(
        z["G_lacs_hyb"], z["G_panav_hyb"], starts, lens, both
    )
    B["potenci_residual_in_pot_scenarios"] = potenci_residuals(z, names, have, D)
    results["B_gscore_sensitivity"] = B
    P = chain_table(z, ref, have, names, chains, D)
    B["by_chain_disorder"] = by_chain_disorder(P)
    B["attribution_single_atom_swaps"] = single_atom_swaps(comps)
    # chains with the largest effect (lacs_hyb), with their offset differences
    top = P.sort_values("mean_absdG_lacs_hyb", ascending=False).head(15)
    B["top15_chains_lacs_hyb"] = json.loads(
        top[
            ["trizod_id", "key", "mean_absdG_lacs_hyb", "frac_class_changed_lacs_hyb"]
            + [f"d_lacs_{a}_ppm" for a in RB_FIT]
        ]
        .round(4)
        .to_json(orient="records")
    )
    # relation chain mean|dG| vs |d_N|
    from scipy import stats

    for m in METHODS:
        x = P[f"d_{m}_N_ppm"].abs()
        y = P[f"mean_absdG_{m}_hyb"]
        ok = x.notna() & y.notna()
        B[f"spearman_chain_mean_absdG_vs_abs_dN_{m}_hyb"] = _f(
            stats.spearmanr(x[ok], y[ok])[0]
        )
    plots(z, ref, starts, lens, have, P, results)


def plots(z, ref, starts, lens, have, P, results) -> None:
    """gscore_delta.png: dG per residue and chain mean G against TriZOD's offsets."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for nm, col in (
        ("lacs_hyb", "#0072B2"),
        ("panav_hyb", "#E69F00"),
        ("raw_none", "#999999"),
    ):
        g1 = z[f"G_{nm}"]
        m = np.isfinite(ref) & np.isfinite(g1)
        d = g1[m] - ref[m]
        axes[0].hist(
            d,
            bins=np.linspace(-0.3, 0.3, 121),
            histtype="step",
            color=col,
            label=nm,
            log=True,
        )
    axes[0].set_xlabel("G(scenario) - G(TriZOD offsets)")
    axes[0].set_ylabel("residues")
    axes[0].legend(fontsize=7)
    for ax, nm, col in (
        (axes[1], "lacs_hyb", "#0072B2"),
        (axes[2], "panav_hyb", "#E69F00"),
    ):
        x, y = P[f"meanG_ctrl_{nm}"], P[f"meanG_{nm}"]
        ax.scatter(x, y, s=3, alpha=0.4, color=col, rasterized=True)
        ax.plot([0, 1], [0, 1], color="k", lw=0.6)
        ax.set_xlabel("chain mean G, TriZOD offsets")
        ax.set_ylabel(f"chain mean G, {nm}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUT / "gscore_delta.png", dpi=150)
    plt.close(fig)


def residual_plot(R) -> None:
    """residual_hist.png: rBMRB - TriZOD corrected shifts on raw-identical pairs."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 6, figsize=(16, 3.2))
    for ax, atom in zip(axes, RES_ATOMS):
        w = 0.3 if atom in ("H", "HA") else 3.0
        s = R[(R.atom == atom) & R.raw_same]
        for m, col in (("lacs", "#0072B2"), ("panav", "#E69F00")):
            d = (s[f"rb_{m}"] - s.tz_val_corrected_ppm).dropna()
            if len(d):
                # deposited shifts are quantised (often 0.01 ppm): bin edges between grid points
                step = 0.01 if atom in ("H", "HA") else 0.05
                bins = np.arange(-w - step / 2, w + step, step)
                ax.hist(
                    d.clip(-w, w),
                    bins=bins,
                    histtype="step",
                    color=col,
                    label=m,
                    log=True,
                )
        ax.set_title(atom)
        ax.set_xlabel("rBMRB - TriZOD corrected (ppm)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "residual_hist.png", dpi=150)
    plt.close(fig)


def write_md(results: dict) -> None:
    """results.md: the main numbers of A and B."""
    A = results["A_corrected_shifts"]
    B = results["B_gscore_sensitivity"]
    lines = ["# TriZOD vs rBMRB: corrected shifts and G-score sensitivity", ""]
    lines.append(
        "Generated by `scripts/rbmrb/analyse_corrected.py`; every number is in `results.json`."
    )
    lines.append("")
    lines.append("## A. Corrected shifts, rBMRB - TriZOD (ppm), raw-identical pairs")
    lines.append("")
    lines.append("| method | atom | n | median | MAD | RMSD | within t1 | within t2 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in METHODS:
        for atom, e in A[m].items():
            s = e["raw_identical_pairs"]
            t1, t2 = THR.get(atom, THR_DEFAULT)
            lines.append(
                f"| {m} | {atom} | {s['n']} | {s['median']} | {s['mad']} | {s['rmsd']} | {s.get(f'frac_within_{t1}')} ({t1}) | {s.get(f'frac_within_{t2}')} ({t2}) |"
            )
    lines.append("")
    lines.append("## B. G-score change vs TriZOD's own offsets (ctrl_tz)")
    lines.append("")
    v = B["validation_vs_released_gscores"]
    lines.append(
        f"Validation: release_both max |G - released| = {v['release_both']['max_abs_diff_vs_released']}, ctrl_tz = {v['ctrl_tz']['max_abs_diff_vs_released']}."
    )
    lines.append("")
    lines.append(
        "| scenario | chains | residues | median abs dG | q90 | q99 | class changed | disordered flip | chain mean-G r |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for nm in (
        "lacs_hyb",
        "panav_hyb",
        "lacs_pure",
        "panav_pure",
        "lacs_pot",
        "panav_pot",
        "raw_none",
        "tz_potonly",
        "release_both",
    ):
        if nm in B["vs_ctrl_tz"]:
            c = B["vs_ctrl_tz"][nm]["all"]
            lines.append(
                f"| {nm} | {c['n_chains']} | {c['n_residues_both_scored']} | {c['absdG_median']} | {c['absdG_q90']} | {c['absdG_q99']} | {c['frac_class_changed_3class']} | {c['frac_disordered_flip_G0.35']} | {c.get('chain_meanG_pearson')} |"
            )
    lines.append("")
    c = B["lacs_hyb_vs_panav_hyb"]
    lines.append(
        f"rBMRB-internal: lacs_hyb vs panav_hyb on the {c['n_chains']} chains with both records: median |dG| {c['absdG_median']}, "
        f"q99 {c['absdG_q99']}, class changed {c['frac_class_changed_3class']}, disordered flip {c['frac_disordered_flip_G0.35']}, "
        f"chain mean-G r {c['chain_meanG_pearson']}."
    )
    lines.append("")
    lines.append(
        f"Validation detail: {v['release_both']['n_chains_with_res_diff_gt_1e-3']} chains / {v['release_both']['n_res_abs_diff_gt_1e-3']} residues "
        f"differ from the released gscores by > 1e-3 (release_both); {v['release_both']['frac_abs_diff_le_1e-4']} of residues within 1e-4."
    )
    lines.append("")
    lines.append(
        "By chain disorder (chain mean G with TriZOD offsets): median signed d(mean G), share of chains with d(mean G) < -0.05"
    )
    lines.append("")
    for nm, d in B["by_chain_disorder"].items():
        lines.append(
            f"- {nm}: "
            + "; ".join(
                f"{b} n={v['n_chains']} {v['median_signed_dmeanG']} / {v['frac_chains_dmeanG_lt_-0.05']}"
                for b, v in d.items()
            )
        )
    lines.append("")
    lines.append(
        "Single-atom swaps (all chains): median / mean |dG|, class-change fraction"
    )
    lines.append("")
    for m, d in B["attribution_single_atom_swaps"].items():
        for a, c in d.items():
            lines.append(
                f"- {m} {a}: {c['absdG_median']} / {c['absdG_mean']}, {c['frac_class_changed_3class']}"
            )
    lines.append("")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


def stage_analyse() -> None:
    """Parts A and B on the prepared and scored job: results.json, results.md, the
    plots and chains.parquet."""
    import pandas as pd

    L = pd.read_parquet(MATCH / "lists.parquet")
    results: dict = {
        "script": str(Path(__file__).resolve()),
        "inputs": {"match": str(MATCH), "release": str(REL)},
    }
    R = part_a(L, results)
    residual_plot(R)
    part_b(L, results)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    write_md(results)
    log(f"[analyse] wrote {OUT / 'results.json'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "prepare", "score", "analyse"],
    )
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()
    if a.stage == "prepare":
        stage_prepare()
    elif a.stage == "score":
        stage_score()
    elif a.stage == "analyse":
        stage_analyse()
    else:
        stage_prepare()
        if a.rescore or not cached(OUT / "scores.npz", score_key()):
            subprocess.run(
                ["uv", "run", "python", str(Path(__file__).resolve()), "score"],
                check=True,
                cwd=WT,
            )
        stage_analyse()
    return 0


if __name__ == "__main__":
    sys.exit(main())

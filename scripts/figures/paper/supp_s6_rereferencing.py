#!/usr/bin/env python3
"""Supplementary Fig. S6 -- re-referencing in depth.

a  Distribution of the per-chain LACS offsets and of the residual POTENCI/AIC offsets
   (``off_<A>_sigma`` x sigma(n), in ppm), per nucleus, over all released chains. CA and
   CB share one 13C LACS offset, so they form one panel. Zeros (no offset applied) are
   counted, not drawn. The residual offsets are those of the unfiltered run (the bundle's
   ``scores/unfiltered/scores.json``, :func:`with_unfiltered_offsets`): the Parquet row
   holds the record of the tier that selected the chain, and a tolerant record nulls an
   offset above 3 sigma, so the largest offsets would drop out. The LACS offsets are the
   Parquet's (never null, the same in every tier).
b  The LACS reimplementation against the LACS reports distributed by the BMRB
   (``data/external/bmrb_lacs/bmr<ID>_LACS.str``, parsed with
   ``scripts/compare_lacs_bmrb.py:parse_bmrb_lacs_file``), for entries with exactly one
   scored chain. The reports state the MATLAB sign convention (offset = value to ADD),
   so they are negated. The reports give no 15N or 1H(N) offset.
c  Offset recovery on deposited shifts: a seeded sample of released chains is rescored
   with the released scoring function ``trizod.scoring.get_offset_corrected_shifts``
   after a known offset delta has been added to every 13C backbone shift (C, CA, CB) or
   to every 15N shift of the chain's deposited backbone shifts (``trizod_shifts.parquet``,
   ``is_backbone``). The recovered offset is the change in the chain's total offset
   relative to delta = 0, in modes ``lacs``, ``potenci-only`` and ``both`` (released).
   This step runs in a subprocess that never imports pyarrow (it runs scoring code).

d  The re-referencing ablation: replicate agreement of the unfiltered labels per
   ``--rereference-mode`` (none, potenci-only, lacs, both = the release), on one fixed set of
   residue pairs of the same-condition replicate pairs of Fig. 4a
   (``scripts/validation/rereferencing_ablation.py``). Left, the pooled residue-level r of G
   with its 95 % sequence-bootstrap interval, for all pairs and for a partition of them by
   the release LACS offsets of the two chains (a 13C offset >= 1 ppm in either chain; a 15N
   offset >= 1 ppm only; neither; the split by nucleus was made after the pre-specified
   split "any atom type >= 1 ppm", which is the union of the first two); right, the paired
   difference of each mode against no re-referencing. Read from ``$TRIZOD_REREF_ABLATION`` (default
   ``<checkout>/data/<paper_config.RECORD_ABLATION>``: ``agreement_by_mode.csv``,
   ``paired_differences.csv``, ``results.json``); without that folder the figure keeps
   panels a-c only (141 mm high) and says so on stderr.

Agreement with PANAV, panel b until 11 Nov 2026, is Supplementary Fig. S18
(``fig2b_panav.py``); it is no longer drawn here.

Inputs (read-only): release Parquets, the bundle's unfiltered ``scores.json`` (panel a),
BMRB LACS reports, the ablation folder (panel d).

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/supp_s6_rereferencing.py \
        --out-dir <draft>/Figures/paper
Outputs: ``<out-dir>/S6.pdf`` and ``<out-dir>/suppfigs_c_data/S6*.csv`` (named by panel
letter); prints every plotted statistic. ``--recompute`` reruns the recovery experiment
(cached otherwise in ``<cache>/paper_figs/s6_recovery.json``, keyed by the release Parquets,
the scoring code, this code and the settings).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_config as pc
import style_paper as sp

from trizod.offsets import lacs_off_ppm_col, off_sigma_col

ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]
SIGMA = {  # trizod.constants.REFINED_WEIGHTS (ppm), copied to keep pyarrow-free imports
    "C": 0.1846,
    "CA": 0.1982,
    "CB": 0.1544,
    "HA": 0.02631,
    "H": 0.06708,
    "N": 0.4722,
    "HB": 0.02154,
}
# panel a: nucleus -> (Parquet atom, histogram half-width in ppm, label)
DIST = [
    ("CA", 4.0, "Cα/Cβ"),
    ("C", 4.0, "C′"),
    ("N", 6.0, "N"),
    ("H", 0.6, "HN"),
    ("HA", 0.6, "Hα"),
]
# panel b: report atom -> (window ppm, label); CA and CB carry one 13C offset in both
LACS_CMP = [("CA", 4.0, "Cα/Cβ"), ("C", 4.0, "C′"), ("HA", 0.8, "Hα")]
BMRB_LACS = sp.BMRB_LACS
# panel c
REC_SEED = 2026
REC_N_CHAINS = 150
REC_MIN_SCORED = 40
REC_DELTAS = [-4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
REC_MODES = ["lacs", "potenci-only", "both"]
REC_CACHE = sp.TMP / "paper_figs" / "s6_recovery.json"
# Method colours, shared with Supplementary Fig. S15: LACS sky blue, the POTENCI/AIC stage
# dark grey, both stages (the released mode) black. The entity colours (style_paper.ENTITY:
# blue test set, vermillion CheZOD117, green training, grey CheZOD1325) are not used here.
C_LACS = sp.CAT["lacs"]
C_POTENCI = sp.CAT["neutral"]
C_BOTH = sp.OKABE_ITO["black"]
MODE_STYLE = {
    "lacs": (C_LACS, "LACS only"),
    "potenci-only": (C_POTENCI, "POTENCI/AIC only"),
    "both": (C_BOTH, "Both (released)"),
}
# panel d: the re-referencing ablation (scripts/validation/rereferencing_ablation.py)
ABLATION_DIR = pc.env_path(
    "TRIZOD_REREF_ABLATION",
    pc.CHECKOUT / "data" / pc.RECORD_ABLATION,
)
ABL_SET = "same_condition"  # the same-condition replicate pairs of Fig. 4a
# all pairs, then a partition of them by the release LACS offsets of the two chains: a 13C
# offset >= 1 ppm in either chain; a 15N one only (with c13, the pre-specified large-offset
# pairs; no 1H LACS offset reaches 1 ppm); neither (the split by nucleus is post hoc)
ABL_GROUPS = ["all", "c13", "n_only", "rest"]
ABL_MODES = ["none", "potenci-only", "lacs", "both"]
# no re-referencing: open ink circle; the three corrections keep the colours of panel c
ABL_STYLE = {
    "none": (sp.INK, "white", "No re-referencing"),
    "potenci-only": (C_POTENCI, C_POTENCI, "POTENCI/AIC only"),
    "lacs": (C_LACS, C_LACS, "LACS only"),
    "both": (C_BOTH, C_BOTH, "Both (released)"),
}
ABL_CONTRASTS = ["potenci-only - none", "lacs - none", "both - none"]
FS_SMALL = sp.FS_SMALL
DATA_SUBDIR = "suppfigs_c_data"  # under --out-dir


# --------------------------------------------------------------------------------
# a: offset distributions
# --------------------------------------------------------------------------------
def with_unfiltered_offsets(df: pd.DataFrame, records: dict) -> pd.DataFrame:
    """``df`` with its ``off_<A>_sigma`` columns taken from ``records`` (``{ID: record}``
    of the unfiltered run, :func:`style_paper.load_tier_scores`). The Parquet nulls an
    offset that the row's tolerant record rejected (> 3 sigma); the unfiltered run, which
    rejects nothing, keeps it. A chain without an unfiltered record raises ``KeyError``."""
    missing = [i for i in df.id if i not in records]
    if missing:
        raise KeyError(f"no unfiltered record for {len(missing)} chains: {missing[:5]}")
    out = df.copy()
    for a in ATOMS:
        c = off_sigma_col(a)
        out[c] = [
            np.nan if records[i][c] is None else float(records[i][c]) for i in df.id
        ]
    return out


def unfiltered_records() -> dict:
    """``{ID: {off_<A>_sigma: value}}`` of the bundle's unfiltered ``scores.json``."""
    return sp.load_tier_scores("unfiltered", fields=[off_sigma_col(a) for a in ATOMS])


def offset_table(df: pd.DataFrame) -> pd.DataFrame:
    """Panel a statistics per nucleus of ``DIST`` and stage (LACS, residual POTENCI/AIC,
    in ppm): chains, chains with a non-zero offset, median and 90th percentile of the
    non-zero |offset|."""
    rows = []
    for a, _, _ in DIST:
        lacs = df[lacs_off_ppm_col(a)].astype(float).to_numpy()
        res = df[off_sigma_col(a)].astype(float).to_numpy() * SIGMA[a]
        for name, v in (("lacs", lacs), ("residual", res)):
            nz = v[np.isfinite(v) & (v != 0)]
            rows.append(
                {
                    "nucleus": a,
                    "stage": name,
                    "n_chains": len(v),
                    "n_nonzero": len(nz),
                    "median_abs_nonzero_ppm": float(np.median(np.abs(nz)))
                    if len(nz)
                    else np.nan,
                    "q90_abs_nonzero_ppm": float(np.quantile(np.abs(nz), 0.9))
                    if len(nz)
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------
# b: LACS reimplementation vs BMRB LACS reports
# --------------------------------------------------------------------------------
def bmrb_lacs_reports() -> pd.DataFrame:
    """One row per BMRB LACS report: ``entry_id`` and ``bmrb_<atom>`` offsets in the
    reports' (MATLAB) sign convention."""
    sys.path.insert(0, str(sp.REPO / "scripts"))
    from compare_lacs_bmrb import parse_bmrb_lacs_file

    rows = []
    for p in sorted(BMRB_LACS.glob("bmr*_LACS.str")):
        m = re.match(r"bmr(\d+)_LACS\.str", p.name)
        if not m:
            continue
        off = parse_bmrb_lacs_file(p.read_text())
        # per atom a dict with the offset (BMRB sign), the points and the line ends
        rows.append({"entry_id": m.group(1),
                     **{f"bmrb_{k}": v["offset"] if isinstance(v, dict) else v
                        for k, v in off.items()}})  # fmt: skip
    return pd.DataFrame(rows)


def lacs_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Panel b: TriZOD's LACS offsets against the negated BMRB reports, for entries with
    exactly one released chain. Returns the statistics per nucleus of ``LACS_CMP``, the
    merged entry rows and the report counts."""
    B = bmrb_lacs_reports()
    n_chains = df.entry_id.value_counts()
    one = df[df.entry_id.map(n_chains) == 1]
    M = one.merge(B, on="entry_id", how="inner")
    rows = []
    for a, L, _ in LACS_CMP:
        x = -pd.to_numeric(M[f"bmrb_{a}"], errors="coerce").to_numpy(float)
        y = sp.widen(M[lacs_off_ppm_col(a)].to_numpy())  # float32 as stored
        m = np.isfinite(x) & np.isfinite(y)
        d = sp.abs_diff(x[m], y[m])  # rounded: a difference of 0.10 ppm is within 0.1
        rows.append(
            {
                "nucleus": a,
                "n_entries": int(m.sum()),
                "pearson": float(np.corrcoef(x[m], y[m])[0, 1]),
                "median_abs_diff_ppm": float(np.median(d)),
                "share_within_0p1_ppm": float((d <= 0.1).mean()),
                "share_within_0p25_ppm": float((d <= 0.25).mean()),
                "n_outside_window": int(
                    ((np.abs(x[m]) > L) | (np.abs(y[m]) > L)).sum()
                ),
            }
        )
    info = {
        "n_reports": len(B),
        "n_single_chain_entries_with_report": len(M),
    }
    return pd.DataFrame(rows), M, info


# --------------------------------------------------------------------------------
# c: offset recovery (subprocess without pyarrow)
# --------------------------------------------------------------------------------
def recovery_sample() -> dict:
    """Seeded sample of chains with their deposited backbone shift rows."""
    import pyarrow.parquet as pq

    df = sp.load_main(
        ["id", "sequence", "n_scored", "temperature", "ph", "ionic_strength"]
    )
    pool = df[df.n_scored >= REC_MIN_SCORED].sort_values("id").reset_index(drop=True)
    rng = np.random.default_rng(REC_SEED)
    pick = pool.iloc[np.sort(rng.choice(len(pool), REC_N_CHAINS, replace=False))]
    ids = list(pick.id)
    sh = pq.read_table(
        sp.PQ_SHIFTS,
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
        filters=[("id", "in", ids), ("is_backbone", "==", True)],
    ).to_pandas()
    out = {}
    for r in pick.itertuples():
        s = sh[sh.id == r.id]
        rows = [
            [
                "1",
                "1",
                str(int(q.seq_id)),
                q.comp_id,
                q.atom_id,
                q.atom_type,
                float(q.val_ppm),
                None if pd.isna(q.val_err_ppm) else float(q.val_err_ppm),
                "." if pd.isna(q.ambiguity_code) else str(int(q.ambiguity_code)),
            ]
            for q in s.itertuples()
        ]
        out[r.id] = {
            "seq": r.sequence,
            "T": 298.0 if pd.isna(r.temperature) else float(r.temperature),
            "pH": 7.0 if pd.isna(r.ph) else float(r.ph),
            "ion": 0.1 if pd.isna(r.ionic_strength) else float(r.ionic_strength),
            "rows": rows,
        }
    return {"pool_size": len(pool), "chains": out}


_WORKER = r"""
import json, logging, sys, warnings
import numpy as np
logging.disable(logging.CRITICAL)
warnings.simplefilter("ignore")
from trizod.potenci import potenci
from trizod.scoring.scoring import get_offset_corrected_shifts
from trizod.constants import BACKBONE_ATOMS, REFINED_WEIGHTS

def total(ret):
    off, lacs = ret[4], ret[9]
    return {a: float(lacs.get(a, 0.0)) + float(off.get(a, 0.0)) * REFINED_WEIGHTS[a] for a in BACKBONE_ATOMS}

def perturb(rows, nuclei, d):
    out = []
    for r in rows:
        r = list(r)
        if r[4] in nuclei:
            r[6] = r[6] + d
        out.append(r)
    return out

job = json.load(open(sys.argv[1]))
res = []
for cid, c in job["chains"].items():
    try:
        pred = potenci.get_pred_shifts(c["seq"], c["T"], c["pH"], c["ion"], potenci.uses_ph_corr(c["pH"]))
    except Exception:
        continue
    for pert, nuclei in (("13C", ["C", "CA", "CB"]), ("15N", ["N"])):
        for mode in job["modes"]:
            base = None
            for d in job["deltas"]:
                ret = get_offset_corrected_shifts(c["seq"], perturb(c["rows"], nuclei, d), pred, rereference_mode=mode)
                if ret is None:
                    break
                t = total(ret)
                if d == 0.0:
                    base = t
                res.append({"id": cid, "perturbed": pert, "mode": mode, "delta": d, **{f"total_{a}": t[a] for a in ("C", "CA", "CB", "N")}})
json.dump(res, open(sys.argv[2], "w"))
"""


def run_recovery(recompute: bool) -> tuple[pd.DataFrame, dict]:
    """The offset-recovery experiment of panel c, cached in ``REC_CACHE`` and reused only
    for the same release Parquets, scoring code (``trizod.provenance.
    scoring_cache_version``), code of this experiment and settings
    (``paper_config.keyed_json``); ``recompute`` reruns it."""
    from trizod.provenance import scoring_cache_version

    inputs = {
        "release": pc.release_digest(sp.B),
        "scoring": scoring_cache_version(),
        "code": pc.code_digest(_WORKER, recovery_sample, _recovery),
        "settings": [REC_SEED, REC_N_CHAINS, REC_MIN_SCORED, REC_DELTAS, REC_MODES],
    }
    d = pc.keyed_json(REC_CACHE, inputs, _recovery, refresh=recompute)
    return pd.DataFrame(d["rows"]), d["info"]


def _recovery() -> dict:
    sample = recovery_sample()
    REC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    job = REC_CACHE.with_suffix(".job.json")
    out = REC_CACHE.with_suffix(".out.json")
    job.write_text(
        json.dumps(
            {"chains": sample["chains"], "deltas": REC_DELTAS, "modes": REC_MODES}
        )
    )
    code = REC_CACHE.with_suffix(".worker.py")
    code.write_text(_WORKER)
    # The scoring code runs in the project environment WITHOUT the pyarrow extra (pandas
    # would import pyarrow on its own wherever it is installed), in a fresh interpreter.
    subprocess.run(
        ["uv", "run", "python", str(code), str(job), str(out)], check=True, cwd=sp.REPO
    )
    rows = json.loads(out.read_text())
    info = {
        "seed": REC_SEED,
        "n_sampled": REC_N_CHAINS,
        "pool_size": sample["pool_size"],
        "min_scored": REC_MIN_SCORED,
        "deltas": REC_DELTAS,
    }
    for p in (job, out, code):
        p.unlink()
    return {"rows": rows, "info": info}


def recovery_summary(R: pd.DataFrame) -> pd.DataFrame:
    """Recovered offset = total(delta) - total(0) per chain, summarised per delta."""
    rows = []
    for (pert, mode), g in R.groupby(["perturbed", "mode"]):
        atoms = ["CA", "C"] if pert == "13C" else ["N"]
        base = g[g.delta == 0.0].set_index("id")
        for a in atoms:
            for d, gd in g.groupby("delta"):
                gd = gd.set_index("id")
                common = gd.index.intersection(base.index)
                rec = gd.loc[common, f"total_{a}"] - base.loc[common, f"total_{a}"]
                rows.append(
                    {
                        "perturbed": pert,
                        "nucleus": a,
                        "mode": mode,
                        "delta_ppm": d,
                        "n_chains": len(rec),
                        "median_recovered_ppm": float(np.median(rec)),
                        "q25": float(np.quantile(rec, 0.25)),
                        "q75": float(np.quantile(rec, 0.75)),
                        "share_within_0p1_ppm": float(
                            (np.abs(rec - d) <= 0.1 + 1e-9).mean()
                        ),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------
# d: re-referencing ablation (read from the ablation folder)
# --------------------------------------------------------------------------------
def load_ablation(folder: Path = ABLATION_DIR) -> dict | None:
    """Panel d inputs: the same-condition rows of ``agreement_by_mode.csv`` and
    ``paired_differences.csv`` (r only) and the run parameters, or None (with a note on
    stderr) when the folder lacks them."""
    files = [folder / f for f in ("agreement_by_mode.csv", "paired_differences.csv", "results.json")]  # fmt: skip
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        print(f"S6: no re-referencing ablation, panel d not drawn (missing {missing})", file=sys.stderr)  # fmt: skip
        return None
    A = pd.read_csv(files[0])
    Dd = pd.read_csv(files[1])
    res = json.loads(files[2].read_text())
    A = A[A.pair_set == ABL_SET].reset_index(drop=True)
    Dd = Dd[(Dd.pair_set == ABL_SET) & (Dd.metric == "r")].reset_index(drop=True)
    return {
        "agreement": A,
        "differences": Dd,
        "large_ppm": float(res["parameters"]["large_offset_ppm"]),
        "folder": pc.checkout_label(folder),
        "n_boot": int(res["parameters"]["n_boot"]),
        "input_sha256": res.get("input_sha256", {}),
    }


def ablation_table(abl: dict) -> pd.DataFrame:
    """Source data of panel d: r per mode and the paired differences against none."""
    A = abl["agreement"][["group", "mode", "n_pairs", "n_sequences", "n_residues", "r", "r_lo", "r_hi"]]  # fmt: skip
    D = abl["differences"][abl["differences"].contrast.isin(ABL_CONTRASTS)]
    D = D.rename(columns={"diff": "dr", "lo": "dr_lo", "hi": "dr_hi"})
    D = D.assign(mode=D.contrast.str.split(" - ").str[0])[["group", "mode", "dr", "dr_lo", "dr_hi"]]  # fmt: skip
    return A.merge(D, on=["group", "mode"], how="left")


# --------------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------------
# Placed at 1:1 (dataviz review 2026-12: at 189 mm it was placed at 86 %, so its 6 pt text
# printed at 5.2 pt); rows closed up so figure and caption fit one page.
FIG_W, FIG_H = sp.W_DOUBLE, 127.0
FIG_H_D = 161.0  # with panel d


def plot_ablation(fig, abl: dict, top: float) -> None:
    """Panel d: replicate r per re-referencing mode (left) and its paired difference to no
    re-referencing (right), same-condition pairs: all, 13C offset, 15N offset only, neither."""
    from matplotlib.lines import Line2D

    fh = fig.get_size_inches()[1] / sp.MM
    A, Dd, thr = abl["agreement"], abl["differences"], abl["large_ppm"]
    n = A.drop_duplicates("group").set_index("group")["n_pairs"]
    names = {
        "all": "All pairs",
        "c13": f"¹³C ≥ {thr:g} ppm",
        "n_only": f"N ≥ {thr:g} ppm",  # and no 13C offset >= thr (caption)
        "rest": f"Below {thr:g} ppm",
    }
    ticklabels = [f"{names[g]}\n{int(n[g]):,} pairs" for g in ABL_GROUPS]
    h = 21.5

    def mark(ax, x, y, lo, hi, mode):
        col, mfc, _ = ABL_STYLE[mode]
        ax.plot([x, x], [lo, hi], color=col, lw=0.8, solid_capstyle="butt", zorder=2)
        ax.plot(x, y, ls="", marker="o", ms=3.6, mfc=mfc, mec=col, mew=0.7, zorder=3)

    # left: r per mode (dot plot, y from 0.6 as in Fig. 4b: position, not length, encodes r)
    ax = sp.axes_mm(fig, 14.0, top, 64.0, h)
    off = np.linspace(-0.27, 0.27, len(ABL_MODES))
    for gi, g in enumerate(ABL_GROUPS):
        for mi, m in enumerate(ABL_MODES):
            r = A[(A.group == g) & (A["mode"] == m)].iloc[0]
            mark(ax, gi + off[mi], r.r, r.r_lo, r.r_hi, m)
    ax.set_xlim(-0.5, len(ABL_GROUPS) - 0.5)
    ax.set_xticks(range(len(ABL_GROUPS)))
    ax.set_xticklabels(ticklabels)
    ax.tick_params(axis="x", length=0)
    lo = min(0.6, np.floor(A.r_lo.min() * 10) / 10)
    ax.set_ylim(lo, 1.0)
    ax.set_yticks(np.round(np.arange(np.ceil(lo * 5) / 5, 1.0 + 1e-9, 0.2), 1))
    ax.set_ylabel("Replicate $\\mathit{r}$")

    # right: paired difference to no re-referencing
    ax2 = sp.axes_mm(fig, 94.0, top, 64.0, h)
    off2 = np.linspace(-0.2, 0.2, len(ABL_CONTRASTS))
    for gi, g in enumerate(ABL_GROUPS):
        for ci, c in enumerate(ABL_CONTRASTS):
            r = Dd[(Dd.group == g) & (Dd.contrast == c)].iloc[0]
            mark(ax2, gi + off2[ci], r["diff"], r.lo, r.hi, c.split(" - ")[0])
    ax2.axhline(0.0, color=sp.CAT["light"], lw=0.6, zorder=0)
    ax2.set_xlim(-0.5, len(ABL_GROUPS) - 0.5)
    ax2.set_xticks(range(len(ABL_GROUPS)))
    ax2.set_xticklabels(ticklabels)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Δ$\\mathit{r}$ against none")

    hd = [Line2D([], [], ls="", marker="o", ms=3.6, mfc=ABL_STYLE[m][1], mec=ABL_STYLE[m][0],
                 mew=0.7, label=ABL_STYLE[m][2]) for m in ABL_MODES]  # fmt: skip
    fig.legend(handles=hd, loc="upper left", ncol=4, handlelength=1.0, columnspacing=1.2,
               bbox_to_anchor=(14.0 / FIG_W, 1 - (top - 5.5) / fh), borderaxespad=0)  # fmt: skip
    sp.fig_label(fig, "d", 0.5, top - 7.0)


def _plot_offset_distributions(fig, df, T_off: pd.DataFrame, fh: float) -> None:
    """Panel a: LACS and residual offsets per nucleus (non-zero ones; counts keyed)."""
    from matplotlib.lines import Line2D

    c_lacs, c_res = C_LACS, C_POTENCI
    # five 24 mm panels across the 160 mm width
    w, gap, top, h = 24.0, 6.2, 11.0, 22.0
    for j, (a, L, lab) in enumerate(DIST):
        ax = sp.axes_mm(fig, 12.5 + j * (w + gap), top, w, h)
        bins = np.linspace(-L, L, 41)
        for stage, col in (("lacs", c_lacs), ("residual", c_res)):
            if stage == "lacs":
                v = df[lacs_off_ppm_col(a)].astype(float).to_numpy()
            else:
                v = df[off_sigma_col(a)].astype(float).to_numpy() * SIGMA[a]
            v = v[np.isfinite(v) & (v != 0)]
            ax.hist(np.clip(v, -L, L), bins=bins, histtype="step", color=col, lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(0.7, 2e4)
        ax.set_xlim(-L, L)
        ax.set_xticks({4.0: [-4, -2, 0, 2, 4], 6.0: [-5, 0, 5]}.get(L, [-0.5, 0, 0.5]))
        ax.set_xlabel("Offset (ppm)")
        if j == 0:
            ax.set_ylabel("Chains")
        else:
            ax.tick_params(axis="y", labelleft=False)
        r = T_off.set_index(["nucleus", "stage"])
        n_l = int(r.loc[(a, "lacs"), "n_nonzero"])
        n_r = int(r.loc[(a, "residual"), "n_nonzero"])
        ax.set_title(lab, fontsize=sp.FS_BODY, pad=2)
        # chains with a non-zero offset: a short line in the series colour keys each
        # count, the number itself stays in black ink
        for x0, n, col, ha in (
            (0.03, n_l, c_lacs, "left"),
            (0.97, n_r, c_res, "right"),
        ):
            xs = (x0, x0 + 0.07) if ha == "left" else (x0 - 0.07, x0)
            ax.plot(xs, (0.935, 0.935), color=col, lw=1.0, transform=ax.transAxes,
                    clip_on=False, solid_capstyle="butt")  # fmt: skip
            ax.text(x0 + (0.09 if ha == "left" else -0.09), 0.935, f"{n:,}",
                    transform=ax.transAxes, ha=ha, va="center", fontsize=FS_SMALL)  # fmt: skip
    fig.legend(
        handles=[
            Line2D([], [], color=c_lacs, lw=0.9, label="LACS offset"),
            Line2D([], [], color=c_res, lw=0.9, label="Residual POTENCI/AIC offset"),
        ],
        loc="upper left",
        bbox_to_anchor=(12.5 / FIG_W, 1 - 0.6 / fh),
        ncol=2,
        handlelength=1.6,
        columnspacing=1.2,
        borderaxespad=0,
    )
    sp.fig_label(fig, "a", 0.5, 1.0)


def _plot_lacs_vs_bmrb(fig, LC: pd.DataFrame, M_lacs: pd.DataFrame) -> None:
    """Panel b: TriZOD LACS against the negated BMRB reports (three 30 mm squares)."""
    L_info = LC.set_index("nucleus")
    top_b = 48.0
    for j, (a, L, labc) in enumerate(LACS_CMP):
        ax = sp.axes_mm(fig, 14.0 + j * 48.0, top_b, 30.0, 30.0)
        x = -pd.to_numeric(M_lacs[f"bmrb_{a}"], errors="coerce").to_numpy(float)
        y = sp.widen(M_lacs[lacs_off_ppm_col(a)].to_numpy())
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        out = (np.abs(x) > L) | (np.abs(y) > L)
        ax.plot([-L, L], [-L, L], color="0.6", lw=0.5, ls="--", zorder=0)
        ax.scatter(x[~out], y[~out], s=1.5, lw=0, color=C_LACS, alpha=0.5)
        if out.any():
            ax.scatter(np.clip(x[out], -L, L), np.clip(y[out], -L, L), s=4, marker="o",
                       facecolors="none", edgecolors=sp.CAT["neutral"], lw=0.5)  # fmt: skip
        ax.set_xlim(-L * 1.04, L * 1.04)
        ax.set_ylim(-L * 1.04, L * 1.04)
        ax.set_aspect("equal")
        t = 2 if L >= 2 else 0.4
        ax.set_xticks(np.round(np.arange(-L, L + 1e-9, t), 2))
        ax.set_yticks(np.round(np.arange(-L, L + 1e-9, t), 2))
        r = L_info.loc[a]
        ax.text(0.04, 0.97, labc, transform=ax.transAxes, ha="left", va="top",
                fontsize=sp.FS_BODY, fontweight="bold")  # fmt: skip
        # statistics in the empty lower-right triangle, off the diagonal cloud
        # (the median absolute difference is quoted in the caption, \medAbsDiffLacsBmrb*)
        stat = f"r = {r.pearson:.3f}\nn = {int(r.n_entries):,}"
        if out.any():
            stat += f"\n{int(out.sum())} outside"
        ax.text(0.97, 0.03, stat, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_SMALL, linespacing=1.15)  # fmt: skip
        ax.set_xlabel("BMRB report, negated (ppm)")
        if j == 0:
            ax.set_ylabel("TriZOD LACS offset (ppm)")
    sp.fig_label(fig, "b", 0.5, top_b - 7.0)


def _plot_recovery(fig, S_rec: pd.DataFrame, fh: float) -> None:
    """Panel c: offset recovery (three 32 mm panels, key on the right)."""
    from matplotlib.lines import Line2D

    # A 13C offset is added to C', Ca and Cb together and read on Ca and C'; a 15N
    # offset is added to N. The caption says so; the titles name the nucleus read.
    panels = [("13C", "CA", "Cα"), ("13C", "C", "C′"), ("15N", "N", "N")]
    nz = [d for d in REC_DELTAS if d != 0.0]
    top_c = 94.0
    for j, (pert, a, labd) in enumerate(panels):
        ax = sp.axes_mm(fig, 14.0 + j * 40.0, top_c, 32.0, 20.0)
        for mode in REC_MODES:
            col, _ = MODE_STYLE[mode]
            g = S_rec[
                (S_rec.perturbed == pert)
                & (S_rec.nucleus == a)
                & (S_rec["mode"] == mode)
            ]
            g = g[g.delta_ppm != 0.0].sort_values("delta_ppm")
            for side in (g[g.delta_ppm < 0], g[g.delta_ppm > 0]):
                ax.plot(side.delta_ppm, 100 * side.share_within_0p1_ppm, color=col, lw=0.9,
                        marker="o", ms=2.0, ls=(0, (3, 1.5)) if mode == "lacs" else "-")  # fmt: skip
        ax.set_xlim(min(nz) - 0.3, max(nz) + 0.3)
        ax.set_ylim(0, 100)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([0, 50, 100])
        ax.set_title(labd, fontsize=sp.FS_BODY, pad=2)
        ax.set_xlabel("Offset added (ppm)")
        if j == 0:
            ax.set_ylabel("Chains recovered (%)")
        else:
            ax.tick_params(axis="y", labelleft=False)
    hd = [Line2D([], [], color=MODE_STYLE[m][0], lw=0.9, marker="o", ms=2.0,
                 ls=(0, (3, 1.5)) if m == "lacs" else "-", label=MODE_STYLE[m][1])
          for m in REC_MODES]  # fmt: skip
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(130.0 / FIG_W, 1 - (top_c + 3.0) / fh),
               fontsize=sp.FS_TICK, handlelength=2.2, labelspacing=0.6, borderaxespad=0)  # fmt: skip
    sp.fig_label(fig, "c", 0.5, top_c - 7.0)


def plot(df, T_off, LC, M_lacs, S_rec, abl: dict | None = None) -> None:
    """Draw and save S6: panels a-c, and d when the ablation ``abl`` is given."""
    fh = FIG_H if abl is None else FIG_H_D
    fig = sp.figure(FIG_W, fh)
    _plot_offset_distributions(fig, df, T_off, fh)
    _plot_lacs_vs_bmrb(fig, LC, M_lacs)
    _plot_recovery(fig, S_rec, fh)
    if abl is not None:
        plot_ablation(fig, abl, top=130.0)
    sp.save(fig, "S6")


def main() -> None:
    """Compute and print S6's statistics, write its source data and draw it."""
    ap = sp.cli(__doc__)
    ap.add_argument(
        "--recompute", action="store_true", help="rerun the recovery experiment"
    )
    args = sp.parse_args(ap)
    DATA_DIR = sp.out_dir(DATA_SUBDIR)
    # italic r in the text face (panel d), as fig3a_reliability.main
    sp.plt.rcParams.update(
        {
            "mathtext.fontset": "custom",
            "mathtext.it": "Arial:italic",
            "mathtext.rm": "Arial",
        }
    )

    df = sp.load_main(
        ["id", "entry_id", "st_id"]
        + [lacs_off_ppm_col(a) for a in ATOMS]
        + [off_sigma_col(a) for a in ATOMS]
    )
    df["entry_id"] = df.entry_id.astype(str)
    # residual offsets of the unfiltered run: the Parquet nulls those a tolerant record
    # rejected at 3 sigma (panel a; lacs_comparison reads only the LACS columns)
    df = with_unfiltered_offsets(df, unfiltered_records())
    T_off = offset_table(df)
    print("a: offsets per nucleus (non-zero chains of", len(df), ")")
    print(T_off.round(3).to_string(index=False))

    LC, M_lacs, lc_info = lacs_comparison(df)
    print("b: LACS reimplementation vs BMRB reports", lc_info)
    print(LC.round(3).to_string(index=False))

    R, rec_info = run_recovery(args.recompute)
    S_rec = recovery_summary(R)
    print("c: offset recovery", rec_info, "chains scored:", R.id.nunique())
    print(S_rec.round(3).to_string(index=False))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    T_off.to_csv(DATA_DIR / "S6a_offsets.csv", index=False)
    LC.to_csv(DATA_DIR / "S6b_lacs_vs_bmrb.csv", index=False)
    cols = (
        ["entry_id", "id"]
        + [lacs_off_ppm_col(a) for a, _, _ in LACS_CMP]
        + [f"bmrb_{a}" for a, _, _ in LACS_CMP]
    )
    M_lacs[cols].to_csv(DATA_DIR / "S6b_lacs_vs_bmrb_entries.csv", index=False)
    S_rec.to_csv(DATA_DIR / "S6c_recovery.csv", index=False)
    R.to_csv(DATA_DIR / "S6c_recovery_chains.csv", index=False)
    # source data of the pre-11-Nov lettering (b = PANAV, c = BMRB LACS, d = recovery);
    # the PANAV statistics now belong to Supplementary Fig. S18 (fig2b_panav.py)
    for old in (
        "S6b_panav_stats.csv",
        "S6c_lacs_vs_bmrb.csv",
        "S6c_lacs_vs_bmrb_entries.csv",
        "S6d_recovery.csv",
        "S6d_recovery_chains.csv",
    ):
        (DATA_DIR / old).unlink(missing_ok=True)
    abl = load_ablation()
    info = {"lacs_cmp": lc_info, "recovery": rec_info}
    if abl is not None:
        T_abl = ablation_table(abl)
        print("d: re-referencing ablation,", abl["folder"])
        print(T_abl.round(4).to_string(index=False))
        T_abl.to_csv(DATA_DIR / "S6d_rereferencing_ablation.csv", index=False)
        info["ablation"] = {k: abl[k] for k in ("folder", "large_ppm", "n_boot", "input_sha256")}  # fmt: skip
    else:
        (DATA_DIR / "S6d_rereferencing_ablation.csv").unlink(missing_ok=True)
    (DATA_DIR / "S6_info.json").write_text(json.dumps(info, indent=1))
    plot(df, T_off, LC, M_lacs, S_rec, abl)
    print(f"wrote {sp.out_dir() / 'S6.pdf'}")


if __name__ == "__main__":
    main()

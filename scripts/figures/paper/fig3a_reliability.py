#!/usr/bin/env python3
"""Fig. 1c -- quality tiers trade size for agreement between replicates.

Fig. 1c (``fig1c_replicates.pdf``, :func:`draw_tiers`; Fig. 4b, ``fig4b.pdf``, until the
dataset-first layout of 8 Dec 2026; Fig. 4c until 24 Nov 2026, the right half of Fig. 3a
until 12 Nov 2026): one row per CUMULATIVE tier (a chain belongs to every tier at which it
is scored), from unfiltered (top) to strict, with the replicate pairs behind its r under its
name; x, the residue-level Pearson r of G between two non-bound chains of identical
sequence from different entries, pooled over residues, with its 95 % interval from 1,000
bootstrap resamples of sequences, the value written above each marker. Only non-bound
chains are used, every chain carries its own tier's labels (``scores/<tier>/scores.json``),
<= 20 seeded pairs per sequence and tier, and a pair needs >= 10 co-scored residues.
Definitions are in ``fig3_replicates.py``. Until 9 Dec 2026 (author review ME-97) the panel
was a plane of replicate pairs (log x) against r, one point per tier labelled with its name.
The chains per tier stay in the source data (``chains_in_tier``).

The leave-one-entry-out deviation (the left half of the old Fig. 3a) moves to Supplementary
Fig. 7a; the old two-measure dot plot is no longer drawn. The statistics the panel does not
draw (the deviation and its k strata, the share of chains deviating by > 0.1, the flip rate,
r re-weighted to the unfiltered G distribution, the training set sizes) are still written to
``fig3_data`` and ``fig3a_numbers.json``.
``supp_s7_replicates.py`` imports ``XLABEL_DEV`` and ``XLABEL_R`` from this module.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig3a_reliability.py \\
        --out-dir <draft>/Figures/paper
Outputs: <out-dir>/fig1c_replicates.pdf (``FIG1_W['c']`` x ``FIG1_ROW_H`` mm, placed at
1:1); <out-dir>/source_data/
fig4b.csv (named by the old figure number); <out-dir>/fig3_data/fig3a_*.csv and
fig3a_numbers.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_replicates as fr
import style_paper as sp

# --- shared labels and marker style ---------------------------------------------------
# One x label per measure, for Supplementary Fig. S7 (supp_s7_replicates imports them): the
# difference is taken from the consensus of a chain's replicates (XLABEL_DEV) or between
# the two chains of a pair (XLABEL_R); the caption says which.
XLABEL_DEV = "Difference from\nreplicates (|ΔG|)"
XLABEL_R = "Replicate\ncorrelation ($\\mathit{r}$)"
EDGE = "#262626"  # dark marker edge keeps the pale unfiltered tier visible
CI_COLOR = "#4D4D4D"


def n_reps() -> dict:
    """Training representatives per tier (the bundle's ``train_<tier>_best.fasta``)."""
    return {
        t: len(sp.read_fasta(sp.BUNDLE / "train" / t / f"train_{t}_best.fasta"))
        for t in sp.TIERS
    }


def compute():
    """``(D, L, S, P, R)``: the replicate data (:class:`fig3_replicates.Data`), the
    leave-one-entry-out table and its summary, the replicate pairs per tier and, per tier,
    their pooled r / MAE / flip with CIs plus ``r_gmatched`` and ``median_pair_absdg``."""
    D = fr.Data()
    L = fr.loo_table(D)
    S = fr.summarise_loo(L)
    P = fr.pair_table(D)
    ref = P[P.tier == "unfiltered"]
    R = []
    for t in sp.TIERS:
        sub = P[P.tier == t]
        b = fr.boot_pooled(sub)
        b["tier"] = t
        b["r_gmatched"] = fr.variance_matched_r(sub, ref)
        b["median_pair_absdg"] = float(sub["pair_mean_absdg"].median())
        R.append(b)
    R = pd.DataFrame(R)
    return D, L, S, P, R


# --- Fig. 1c: replicate agreement per tier -------------------------------------------
OUT_NAME, LETTER = "fig1c_replicates", "c"  # fig4b.pdf, letter b, until 8 Dec 2026
DATA_NAME = "fig4b"  # its source data, source_data/fig4b.csv (the old figure number)
# r starts at 0.6, not 0: a dot plot with intervals (position, not length, encodes r)
XLIM_R = (0.6, 1.0)
MS_C = 7.5  # marker size, pt (5.5 until 18 Nov 2026; figure review: larger markers)
CI_LW = 1.0


def tier_sizes(D) -> dict:
    """Chains scored at each cumulative tier (the bundle's per-tier scores.json)."""
    return {t: len(D.tier_ids[t]) for t in sp.TIERS}


TITLE_X = (
    3.4  # mm: the panel title, and the tier labels under it (sp.panel_title's default)
)


def draw_tiers(R: pd.DataFrame):
    """Fig. 1c since 9 Dec 2026 (author review ME-97: "are all the plots easy to understand?"):
    one row per tier, from the most permissive (top) to the strictest, each with its
    replicate pairs under its name; replicate r with its 95 % CI on a linear axis, the value
    written above each marker. It replaces the plane of replicate pairs (log x) against r
    (23 Nov to 9 Dec 2026), which read right to left; readers misread log axes (Menge et al.
    2018; Romano et al. 2020). Rows, not columns, so the tier names fit the narrow panel of
    Fig. 1's second row."""
    from matplotlib import ticker as mticker
    from matplotlib import transforms as mtransforms

    W, H = sp.FIG1_W["c"], sp.FIG1_ROW_H
    fig = sp.figure(W, H)
    left = 18.5  # the tier labels start under the title (TITLE_X), left-aligned
    ax = sp.axes_mm(
        fig, left, sp.FIG1_AX_TOP, W - left - 2.0, sp.FIG1_AX_BOTTOM - sp.FIG1_AX_TOP
    )
    R = R.set_index("tier").loc[sp.TIERS]
    ys = range(len(sp.TIERS))
    for y, t in zip(ys, sp.TIERS):
        r = R.loc[t]
        ax.plot([r.r_lo, r.r_hi], [y, y], color=CI_COLOR, lw=CI_LW, solid_capstyle="butt", zorder=2)  # fmt: skip
        ax.plot(r.r, y, ls="", marker=sp.TIER_MARKERS[t], ms=MS_C - 1.0, mfc=sp.TIER_COLORS[t],
                mec=EDGE, mew=0.6, zorder=3)  # fmt: skip
        sp.direct_label(
            ax, r.r, y, f"{r.r:.2f}", dx_mm=0.0, dy_mm=2.0, ha="center", va="bottom"
        )
    ax.set_ylim(len(sp.TIERS) - 0.45, -0.75)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    # tier labels left-aligned at the title's x (author review ME-115, 10 Dec 2026): as
    # right-aligned tick labels they left a gap under the title, which then did not read
    # as part of the panel
    lab = mtransforms.blended_transform_factory(fig.transFigure, ax.transData)
    for y, t in zip(ys, sp.TIERS):
        ax.text(TITLE_X / W, y, f"{t}\n{int(R.loc[t].n_pairs):,} pairs", transform=lab,
                ha="left", va="center", fontsize=sp.FS_BODY, linespacing=1.1)  # fmt: skip
    ax.set_xlim(*XLIM_R)
    ax.xaxis.set_major_locator(mticker.FixedLocator([0.6, 0.8, 1.0]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(mticker.FixedLocator([0.7, 0.9]))
    ax.set_xlabel("Agreement between\nreplicates, $\\mathit{r}$")
    sp.fig_label(fig, LETTER, 0.0, 0.0)
    sp.panel_title(fig, "Stricter tiers agree better", x_mm=TITLE_X)
    return fig


def _numbers(reps: dict, sizes: dict, D, S: pd.DataFrame, R: pd.DataFrame) -> dict:
    """``fig3a_numbers.json``: the definitions, the training and tier sizes, the
    leave-one-entry-out deviation (a1, also by k bin) and the replicate r (a2) per tier."""
    s_all = S[S.kbin == "all"].set_index("tier")
    Ri = R.set_index("tier")
    return {
        "definition": {
            "scope": "non-bound chains only; tier-specific labels from scores/<tier>/scores.json; cumulative tiers",
            "a1": "per chain: mean |G_tier - median(G_unfiltered of non-bound replicates from OTHER entries)| over residues "
            "with >= 2 replicate values; sequences with non-bound chains in >= 3 entries; >= 5 comparable residues; "
            "median over chains; 95 % CI from 1,000 sequence bootstraps (seed 0)",
            "a1_kbins": "chain median k over comparable residues (unfiltered k): <= 12, 13-17, 18-21",
            "a2": "pooled residue-level Pearson r of G between two non-bound chains with identical sequence from different "
            "entries, both scored at the tier (tier labels); <= 20 seeded pairs per sequence and tier; pairs need >= 10 "
            "co-scored residues; 95 % CI from 1,000 sequence bootstraps",
            "r_gmatched": "pooled r after re-weighting pairs so the residue pair-mean-G histogram (10 bins) matches the unfiltered tier",
            "figure": "panel a draws the 'all' rows of a1 (left) and r of a2 (right); the k strata, the >0.1 share, "
            "the flip rate, r_gmatched and training_reps are data only",
        },
        "training_reps": reps,
        "chains_in_tier": sizes,
        "tolerant_label_chains_differing_from_unfiltered": fr.label_differences(D)[
            "tolerant"
        ],
        "a1": {
            t: {
                "n_chains": int(s_all.loc[t, "n_chains"]),
                "n_sequences": int(s_all.loc[t, "n_sequences"]),
                "median_dev": round(s_all.loc[t, "median_dev"], 4),
                "median_dev_ci": [
                    round(s_all.loc[t, "median_dev_lo"], 4),
                    round(s_all.loc[t, "median_dev_hi"], 4),
                ],
                "pct_dev_gt_0.1": round(100 * s_all.loc[t, "share_dev_gt_0.1"], 1),
                "pct_flip": round(100 * s_all.loc[t, "flip"], 1),
            }
            for t in sp.TIERS
        },
        "a1_by_k": {
            kb: {
                t: {
                    "n_chains": int(r.n_chains),
                    "median_dev": round(r.median_dev, 4),
                    "median_dev_ci": [
                        round(r.median_dev_lo, 4),
                        round(r.median_dev_hi, 4),
                    ],
                }
                for t, r in S[S.kbin == kb].set_index("tier").iterrows()
            }
            for kb in fr.K_LABELS
        },
        "a1_relative_reduction_unfiltered_to_strict_pct": round(
            100
            * (
                1
                - s_all.loc["strict", "median_dev"]
                / s_all.loc["unfiltered", "median_dev"]
            ),
            0,
        ),
        "a2": {
            t: {
                "n_pairs": int(Ri.loc[t, "n_pairs"]),
                "n_sequences": int(Ri.loc[t, "n_sequences"]),
                "n_residues": int(Ri.loc[t, "n_residues"]),
                "r": round(Ri.loc[t, "r"], 3),
                "r_ci": [round(Ri.loc[t, "r_lo"], 3), round(Ri.loc[t, "r_hi"], 3)],
                "r_gmatched": round(Ri.loc[t, "r_gmatched"], 3),
                "mae": round(Ri.loc[t, "mae"], 3),
                "mae_ci": [
                    round(Ri.loc[t, "mae_lo"], 3),
                    round(Ri.loc[t, "mae_hi"], 3),
                ],
                "pct_flip": round(100 * Ri.loc[t, "flip"], 1),
                "median_pair_absdg": round(Ri.loc[t, "median_pair_absdg"], 4),
            }
            for t in sp.TIERS
        },
    }


def main(argv=None) -> None:
    sp.parse_args(sp.cli(__doc__), argv)
    reps = n_reps()
    D, L, S, P, R = compute()
    out = sp.out_dir("fig3_data")
    out.mkdir(parents=True, exist_ok=True)
    L.to_csv(out / "fig3a1_loo_chains.csv", index=False)
    S.to_csv(out / "fig3a1_loo_summary.csv", index=False)
    P.drop(columns=["hist"]).to_csv(out / "fig3a2_pairs.csv", index=False)
    R.to_csv(out / "fig3a2_r_summary.csv", index=False)
    sizes = tier_sizes(D)
    src = sp.out_dir("source_data")
    src.mkdir(parents=True, exist_ok=True)
    R.assign(chains_in_tier=R["tier"].map(sizes), sqrt_r=np.sqrt(R["r"]))[
        [
            "tier",
            "chains_in_tier",
            "n_pairs",
            "n_sequences",
            "r",
            "r_lo",
            "r_hi",
            "sqrt_r",
            "r_gmatched",
        ]
    ].to_csv(src / f"{DATA_NAME}.csv", index=False, float_format="%.4f")
    pdf = sp.save(draw_tiers(R.copy()), OUT_NAME)

    nums = _numbers(reps, sizes, D, S, R)
    (out / "fig3a_numbers.json").write_text(
        json.dumps(nums, indent=1, ensure_ascii=False)
    )
    print(json.dumps(nums, indent=1, ensure_ascii=False))
    print(f"wrote {pdf}", file=sys.stderr)


if __name__ == "__main__":
    main()

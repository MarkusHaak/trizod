#!/usr/bin/env python3
"""Fig. 4a and Supplementary Fig. 21 -- replicates differ more when conditions differ; what
strict filtering removes.

Fig. 4a (``fig4a_conditions.pdf``; ``fig4a.pdf``, the left half of Fig. 4's first row, until
the dataset-first layout of 8 Dec 2026, which gave it the whole row; the left half of Fig. 3b
until 12 Nov 2026): the median over replicate pairs of the per-pair mean |dG|. Replicate
pairs are two non-bound chains of identical sequence from different BMRB entries
(unfiltered labels, >= 10 co-scored residues, chains that deposit both pH and temperature;
``fig3_replicates.condition_pairs``), measured under the SAME conditions (|dpH| <= 0.2 and
|dT| <= 2 K) or under DIFFERENT conditions (|dpH| >= 1 or |dT| >= 10 K); pairs in between are
dropped, and each class is capped at 20 seeded pairs per sequence. Different-condition pairs
are re-weighted so that their mean |dk| profile (bins 0, 0.5, 1, 2, 4, 8, inf) matches the
same-condition pairs (shift-count matching). Three blocks are computed (``BLOCKS``): all
pairs and, split by study (review pass 12 Nov 2026, reports/story/review/science.md), pairs
whose two entries share a citation title or DOI ("one study") and pairs from different
studies (``fig3_replicates.study_condition_pairs`` / ``boot_study_conditions(matched="class")``,
the definition of the ``\\condRatioWithinStudy`` / ``\\condRatioAcrossStudy`` macros: each
class's different-condition pairs re-weighted to its own same-condition |dk| profile), and
the ratio of the same-condition medians across over within studies with the across-study
pairs re-weighted to the within-study |dk| profile (``\\studyRatioSameCond``, "k-matched").
95 % CIs from 1,000 sequence bootstraps; the matching weights are re-estimated inside every
replicate. The residue-level r of the two classes is computed by
``supp_s7_replicates.condition_r`` (``S7_condition_r.csv``), no longer drawn. The block
without pairs whose two chains differ in sample state (:func:`state_clean_pairs`, the
definition of the ``\\condRatioFigMatchedStateClean`` macros in ``make_numbers.py``) left the
figure on 19 Nov 2026 (author review); it is still computed and written to
``fig3b_numbers.json``.

10 Dec 2026 (results-story redesign, author decision): the left cell of Fig. 4's first row
(71 x 47 mm, beside Fig. 4b; 160 x 50 mm until then) under the statement title "Replicates
differ more when conditions differ". A grouped dot plot of two groups (``DRAWN_BLOCKS``):
all pairs and pairs from one study, each with the same-condition median (filled) and the
different-condition median (open) with their 95 % CIs, and the ratio of the two above
("×1.66"); a key right of the axes ("same pH and temperature", "different"). The
different-studies group, the k-matched bracket (×1.14), the pair counts under the points,
the joining lines and the grid left the drawing; every number stays in
``source_data/fig4a.csv`` (all three blocks), ``fig3b_numbers.json`` and the printout.

Supplementary Fig. 21 (``fig4d.pdf``; Fig. 4d from 12 to 18 Nov 2026, Supplementary Fig. 19
before): annotations of the replicate chains that only the unfiltered tier keeps. Chains of
the leave-one-entry-out analysis (``fig3_replicates.loo_table``) scored ONLY at the
unfiltered tier, split into chains that disagree with (deviate from) the consensus of their
replicates (deviation > 0.1; filled circles) and chains that agree (<= 0.1; open squares);
dots give the share of each group carrying a flag, bars 95 % sequence-bootstrap CIs; rows
from the most to the least enriched among deviating chains (ratio of the two shares,
:func:`flag_order`), with the ratio of the two shares right of each row; one-line row
labels, a one-line key, no panel letter. Flags: physical state denied at some tier by the
pipeline's own rule
(``trizod.bmrb.sample_state.denied_physical_states`` with the strict deny list and the
cosolvent corroboration rule); a perturbing cosolvent named in the entry
(``cosolvent_evidence``); |POTENCI offset| > 3 sigma for any backbone atom (the tolerant
``max-offset``); solid-state sample (``sample_state_evidence``); pH or temperature outside
the tolerant range (pH 2-12, 263-333 K). ``make_numbers.py`` imports :func:`flag_table` and
:func:`boot_shares` for the ``\\pctDeviantFig*`` / ``\\pctConsistentFig*`` macros.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig3b_conditions.py \\
        --out-dir <draft>/Figures/paper
Outputs: <out-dir>/fig4a_conditions.pdf (Fig. 4a, 71 x 47 mm) and fig4d.pdf (Supplementary
Fig. 21, 100 x 47 mm), placed at 1:1; <out-dir>/source_data/fig4a.csv (the three blocks of
``BLOCKS``, two of them drawn) and fig4d.csv (the plotted values); <out-dir>/fig3_data/
fig3b1_condition_pairs.csv, fig3b2_*.csv and fig3b_numbers.json (pair and chain tables).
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

from trizod.offsets import off_sigma_col

DEV_CUT = 0.1
# the tolerant tier's limits: condition ranges and the POTENCI max-offset (sigma)
TOL_PH = (2.0, 12.0)
TOL_T = (263.0, 333.0)
TOL_MAX_OFFSET_SIGMA = 3.0
# One name per annotation across the paper (figure review item 7; review_burkhard 2.10,
# 2.11): the words of Fig. 2b ("Non-native state", "Cosolvent", "Solid sample") and of the
# Fig. 4 legend ("residual offset", "out of range").
FLAGS = [
    ("state", "Non-native state"),
    ("cosolvent", "Cosolvent"),
    ("offset", "Residual offset > 3σ(n)"),
    ("solid", "Solid sample"),
    ("phT", "pH or temperature out of range"),
]
# Supplementary Fig. 21 row labels: the FLAGS names on one line (the figure is 100 mm wide
# since 23 Nov 2026, so the labels no longer wrap)
FLAG_LABELS = dict(FLAGS)
# the two chain groups: one entity (removed chains), two groups -> sp.CONTRAST
FLAG_STYLE = {
    "deviant": {**sp.CONTRAST["focus"], "ms": 4.0, "dy": -0.15},
    "consistent": {**sp.CONTRAST["control"], "ms": 3.6, "dy": 0.15},
}
# the key's words, one line (author review 13 Dec 2026); the 0.1 cut is in the caption
FLAG_WORDS = {
    "deviant": "disagree with their replicates",
    "consistent": "agree",
}
# mm; Supplementary Fig. 21 stands alone (78 x 60 mm until 23 Nov 2026, 100 x 52 mm with a
# two-line key until 13 Dec 2026)
W_FLAGS, H_FLAGS = 100.0, 47.0
FLAGS_AX = (40.0, 9.5, 48.0, 30.0)  # x0, y0, w, h (mm); the one-line key above
FLAGS_KEY_Y = 3.2  # mm below the top: the key
FLAGS_RATIO_DX = 3.0  # mm right of the axes: the ratio column
FLAGS_CI_LW = 0.7

# --- Fig. 4a ---------------------------------------------------------------------------
CI_COLOR = sp.INK_SOFT
GRID = "#E6E6E6"  # light grid along the compared axis (Supplementary Fig. 21)
MS = 5.0  # marker size, pt
# Fig. 4a: the dots are medians of per-pair |dG|
XLABEL_MEDIAN = "Median |ΔG| of replicate pairs"
# Fig. 4a groups, left to right: (key, group label under the axis, same style, different
# style). Since 23 Nov 2026 (author review: "convoluted to read") a grouped dot plot: in each
# group the same-condition median (filled, left) beside the different-condition median
# (open, right) and, above, how many times larger the open one is. The pair counts and the
# CIs of the ratios moved to the caption. The "without state differences" block left the
# figure on 19 Nov 2026; condition_rows() still computes it for fig3b_numbers.json, and its
# r is written to S7_condition_r.csv (supp_s7_replicates). All three blocks are still
# computed and written to source_data/fig4a.csv (the macros read them).
BLOCKS = [
    ("all", "All pairs", sp.COND["same"], sp.COND["different"]),
    ("within", "Pairs from\none study", sp.COND["same"], sp.COND["different"]),
    ("across", "Pairs from\ndifferent studies", sp.COND["same"], sp.COND["different"]),
]  # fmt: skip
# 10 Dec 2026 (results-story redesign, author decision): Fig. 4a draws two groups only, all
# pairs and pairs from one study. The different-studies group and the bracket of the
# same-condition medians across studies (x1.14, k-matched) left the drawing, and so did the
# pair counts under the points, the light line joining the two medians of a group and the
# grid; their numbers stay in source_data/fig4a.csv, fig3b_numbers.json and the printout.
DRAWN_BLOCKS = ("all", "within")
DODGE = 0.18  # same left (-), different right (+), in group units
# 10 Dec 2026: the left cell of Fig. 4's first row, A_W x fig4b_pair.PANEL_H (160 x 50 mm
# until then; 78 x 55 mm until 8 Dec 2026). Axes in mm from the top-left corner: x0, top,
# w, h; x0 is the plot left of Fig. 4c and the bottom that of Fig. 4b (fig4b_pair.PROF_LEFT,
# PROF_TOP + PROF_H). The key sits right of the axes, near the bottom (A_KEY_Y, data units).
A_NAME, A_LETTER = "fig4a_conditions", "a"  # fig4a.pdf until 8 Dec 2026
A_TITLE = "Replicates differ more when conditions differ"
A_W = 71.0  # mm (row 1: 71 + 89 mm of Fig. 4b = 160)
A_AX = (12.0, 5.5, 39.0, 33.0)
A_XLIM = (-0.6, 1.6)
# y range and ticks; the range reaches past the top tick for the row of ratios
A_YLIM, A_YT = (0.0, 0.11), [0.0, 0.05, 0.10]
A_RATIO_Y = 0.098  # baseline of the ratios above the groups (above every CI end)
A_KEY = ("same pH and\ntemperature", "different")
A_KEY_Y = (0.03, 0.012)  # data y of the two key markers
A_KEY_DX = 2.0  # mm from the axes' right edge to the key markers


def _strict_denied(physical_state: pd.Series, corroborated: np.ndarray):
    """Per chain: its physical state is one the strict tier denies (the pipeline's rule,
    ``trizod.bmrb.sample_state.denied_physical_states``; ``corroborated``: cosolvent
    evidence)."""
    from trizod.bmrb.sample_state import (
        PHYSICAL_STATE_STRICT_DENY,
        denied_physical_states,
    )

    return denied_physical_states(
        physical_state, PHYSICAL_STATE_STRICT_DENY, corroborated=corroborated
    )


def state_signature(D: fr.Data) -> pd.DataFrame:
    """Per non-bound chain (index ``id``): the four sample-state annotations that make two
    chains of a pair differ in state (as ``make_numbers.py``, section (3) of the revision
    numbers): a physical state the strict tier denies, cosolvent evidence, solid-state
    evidence and a membrane-mimetic sample (``style_paper.membrane_sample``)."""
    nb = D.nb.set_index("id")
    cor = nb["cosolvent_evidence"].fillna(False).astype(bool)
    return pd.DataFrame(
        {
            "state": np.asarray(_strict_denied(nb["physical_state"], cor.to_numpy()), bool),
            "cosolvent": cor.to_numpy(),
            "solid": (nb["sample_state_evidence"].astype(str) == "solid").to_numpy(),
            "membrane": sp.membrane_sample(nb).to_numpy(),
        },
        index=nb.index,
    )  # fmt: skip


def state_clean_pairs(D: fr.Data, C: pd.DataFrame) -> pd.DataFrame:
    """The condition pairs ``C`` whose two chains do not differ in sample state."""
    sig = state_signature(D)
    diff = (sig.loc[C.a].to_numpy() != sig.loc[C.b].to_numpy()).any(axis=1)
    return C[~diff].reset_index(drop=True)


def condition_rows(
    C: pd.DataFrame, clean: pd.DataFrame, S: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """The plotted rows of Fig. 4a (shift-count matched) and the four ratios with CIs.

    ``S``: :func:`fig3_replicates.study_condition_pairs` of ``C`` (the same pairs with their
    study relation); the study blocks use ``boot_study_conditions(matched="class")``, the
    definition of the ``\\condAbsDG{Same,Diff}{Within,Across}Study`` and
    ``\\condRatio{Within,Across}Study`` macros."""
    rows, ratios = [], {}
    for block, Cb in (("all", C), ("clean", clean)):
        b = fr.boot_conditions(Cb, matched=True)
        for cond in ("same", "different"):
            d = b[cond]
            rows.append({"block": block, "cond": cond, "n_pairs": d["n_pairs"],
                         "n_sequences": d["n_sequences"], "median_absdg": d["median_absdg"],
                         "lo": d["median_absdg_lo"], "hi": d["median_absdg_hi"],
                         "flip": d["flip"], "r": d["r"],
                         "matching": "different -> all same-condition pairs"})  # fmt: skip
        ratios[block] = b["ratio_median_absdg"]
    bs = fr.boot_study_conditions(S, matched="class")
    for study in ("within", "across"):
        for cond in ("same", "different"):
            d = bs["cells"][(cond, study)]
            m = ("unweighted (reference)" if cond == "same" else
                 f"different -> {study}-study same-condition pairs")  # fmt: skip
            rows.append({"block": study, "cond": cond, "n_pairs": d["n_pairs"],
                         "n_sequences": d["n_sequences"], "median_absdg": d["median_absdg"],
                         "lo": d["lo"], "hi": d["hi"], "flip": np.nan, "r": np.nan,
                         "matching": m})  # fmt: skip
        ratios[study] = bs["ratios"][f"cond_{study}"]
    # same conditions, different studies over one study (the \studyRatioSameCond macro)
    ratios["study_same"] = bs["ratios"]["study_same"]
    ratios["n_unclassified"] = bs["n_unclassified"]
    return pd.DataFrame(rows), ratios


def draw_conditions(R: pd.DataFrame, ratios: dict):
    """Fig. 4a: median per-pair |dG| at the same vs a different pH or temperature.

    A grouped dot plot (author review 23 Nov 2026: the three-column version with pair
    counts and a ratio column read as convoluted), two groups since 10 Dec 2026
    (``DRAWN_BLOCKS``): all pairs, and pairs from one study. y, the median |dG| of replicate
    pairs from 0; in each group the same-condition median (filled, left) and the
    different-condition median (open, right) with their 95 % CIs; above each group, how
    many times larger the open median is ("×1.66"). The CIs of these ratios and the pair
    counts are in the caption; a key right of the axes names the two points."""
    import fig4b_pair as fp  # the panel height Fig. 4a shares with Fig. 4b

    W_, H_ = A_W, fp.PANEL_H
    fig = sp.figure(W_, H_)
    ax = sp.axes_mm(fig, *A_AX)
    R = R.set_index(["block", "cond"])
    styles = {bk: (lab, st_same, st_diff) for bk, lab, st_same, st_diff in BLOCKS}
    for xb, bk in enumerate(DRAWN_BLOCKS):
        _, st_same, st_diff = styles[bk]
        for cond, st, dx in (("same", st_same, -DODGE), ("different", st_diff, DODGE)):
            d = R.loc[(bk, cond)]
            ax.plot([xb + dx] * 2, [d.lo, d.hi], color=CI_COLOR, lw=0.8,
                    solid_capstyle="butt", zorder=2)  # fmt: skip
            ax.plot(xb + dx, d.median_absdg, ms=MS, zorder=4, **sp.marker_kw(st, mew=0.9))  # fmt: skip
        # how many times larger the different-condition median is, over each group
        ax.text(xb, A_RATIO_Y, f"×{ratios[bk]['est']:.2f}", ha="center", va="bottom",
                fontsize=sp.FS_BODY)  # fmt: skip
    ax.set_xlim(*A_XLIM)
    ax.set_xticks(range(len(DRAWN_BLOCKS)))
    ax.set_xticklabels([styles[bk][0] for bk in DRAWN_BLOCKS], linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_ylim(*A_YLIM)
    ax.set_yticks(A_YT)
    ax.set_yticklabels(["0", *[f"{v:.2f}" for v in A_YT[1:]]])
    ax.spines["left"].set_bounds(A_YT[0], A_YT[-1])
    ax.set_ylabel(XLABEL_MEDIAN)
    # key right of the axes, near the bottom: one marker and its words per class
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory

    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for y, st, lab in zip(A_KEY_Y, (sp.COND["same"], sp.COND["different"]), A_KEY):
        off = ScaledTranslation(A_KEY_DX * sp.MM, 0, fig.dpi_scale_trans)
        ax.plot([1.0], [y], transform=tr + off, clip_on=False, ms=MS - 0.6,
                **sp.marker_kw(st, mew=0.9))  # fmt: skip
        off = ScaledTranslation((A_KEY_DX + 1.8) * sp.MM, 0, fig.dpi_scale_trans)
        ax.text(1.0, y, lab, transform=tr + off, ha="left", va="center",
                fontsize=sp.FS_BODY, linespacing=1.05, clip_on=False)  # fmt: skip
    sp.fig_label(fig, A_LETTER, 0.0, 0.0)
    sp.panel_title(fig, A_TITLE, 3.4, 0.0)
    return fig


# --- Supplementary Fig. 21 (fig4d.pdf) ---------------------------------------------------
def flag_table(D: fr.Data, L: pd.DataFrame) -> pd.DataFrame:
    """Flags for the chains scored only at the unfiltered tier (a1 table, unfiltered row)."""
    u = L[(L.tier == "unfiltered") & (L.strictest == "unfiltered")].copy()
    m = D.nb.set_index("id").loc[u["id"]]
    cor = m["cosolvent_evidence"].fillna(False).astype(bool).to_numpy()
    u["state"] = _strict_denied(m["physical_state"], cor)
    u["cosolvent"] = cor
    offs = np.abs(m[[off_sigma_col(a) for a in sp.BACKBONE_ATOMS]].to_numpy(float))
    u["offset"] = (np.nan_to_num(offs) > TOL_MAX_OFFSET_SIGMA).any(axis=1)
    u["solid"] = (m["sample_state_evidence"].astype(str) == "solid").to_numpy()
    ph, temp = m["ph"].to_numpy(float), m["temperature"].to_numpy(float)
    ph_ok = (ph >= TOL_PH[0]) & (ph <= TOL_PH[1])
    temp_ok = (temp >= TOL_T[0]) & (temp <= TOL_T[1])
    u["phT"] = ~(ph_ok & temp_ok)
    u["physical_state"] = m["physical_state"].to_numpy()
    u["deviant"] = u["dev"] > DEV_CUT
    return u.reset_index(drop=True)


def boot_shares(
    F: pd.DataFrame, n_boot: int = fr.N_BOOT, seed: int = fr.SEED
) -> pd.DataFrame:
    """Per group (deviant, consistent) and flag of :func:`flag_table` ``F``: the share of
    chains carrying the flag, with a 95 % CI from resampling sequences."""
    keys = [k for k, _ in FLAGS]
    uniq, members = fr.sequence_members(F["sequence"].to_numpy())
    X = F[keys].to_numpy(float)
    dv = F["deviant"].to_numpy()
    rng = np.random.default_rng(seed)
    bs = {True: [], False: []}
    for _ in range(n_boot):
        idx = np.concatenate(
            [members[i] for i in rng.integers(0, len(uniq), len(uniq))]
        )
        for g in (True, False):
            sel = idx[dv[idx] == g]
            bs[g].append(X[sel].mean(0) if sel.size else np.full(len(keys), np.nan))
    rows = []
    for g in (True, False):
        est = X[dv == g].mean(0)
        B = np.vstack(bs[g])
        for j, k in enumerate(keys):
            rows.append({
                "group": "deviant" if g else "consistent", "flag": k, "n_chains": int((dv == g).sum()),
                "n_flagged": int(X[dv == g, j].sum()), "share": float(est[j]),
                "lo": float(np.nanpercentile(B[:, j], 2.5)), "hi": float(np.nanpercentile(B[:, j], 97.5)),
            })  # fmt: skip
    return pd.DataFrame(rows)


def flag_ratios(B: pd.DataFrame) -> pd.Series:
    """Per flag: the share among chains that disagree over the share among chains that agree
    (NaN where no agreeing chain has the flag)."""
    s = B.pivot(index="flag", columns="group", values="share")
    return s["deviant"] / s["consistent"].where(s["consistent"] > 0)


def flag_order(B: pd.DataFrame) -> list[str]:
    """Flags from the most to the least enriched among deviating chains: by the ratio of
    the share among chains that deviate to the share among chains that agree."""
    ratio = flag_ratios(B)
    keys = [k for k, _ in FLAGS]
    return sorted(
        keys, key=lambda k: (-np.nan_to_num(ratio[k], nan=np.inf), keys.index(k))
    )


def draw_flags(B: pd.DataFrame):
    """Supplementary Fig. 21 (Fig. 4d until 18 Nov 2026; file ``fig4d.pdf``): annotations of
    the chains that only the unfiltered tier keeps, among those that disagree with their
    replicates and those that agree. One entity (chains the stricter tiers remove), two
    groups: ink, filled circles for the chains that disagree, open squares for those that
    agree (sp.CONTRAST), the disagreeing chains above in each row. Rows from the most to the
    least enriched among disagreeing chains (:func:`flag_order`), and the ratio of the two
    shares right of each row, so the order reads at a glance (author review 13 Dec 2026: the
    order had to be worked out from the dots). One-line row labels and a one-line key above
    the axes; no panel letter (the figure stands alone; author reviews 19 and 23 Nov 2026)."""
    fig = sp.figure(W_FLAGS, H_FLAGS)
    draw_flags_on(fig, B)
    return fig


def draw_flags_on(
    fig,
    B: pd.DataFrame,
    x_mm: float = 0.0,
    top_mm: float = 0.0,
    ax_w: float | None = None,
) -> None:
    """The chart of :func:`draw_flags` in the W_FLAGS x H_FLAGS region of ``fig`` (a figure
    of :func:`sp.figure`) whose top-left corner is ``x_mm`` right of the left edge and
    ``top_mm`` below the top; ``ax_w`` widens the axes (mm). Supplementary Fig. 7d since
    14 Dec 2026 (author review ME-85: S7 and S21 merged into one figure)."""
    from matplotlib.lines import Line2D

    W_, H_ = fig._size_mm
    x0, y0, w, h = FLAGS_AX
    w = w if ax_w is None else ax_w
    ax = sp.axes_mm(fig, x_mm + x0, top_mm + H_FLAGS - y0 - h, w, h)
    keys = flag_order(B)
    y = np.arange(len(keys))
    sub = {g: B[B.group == g].set_index("flag").loc[keys] for g in FLAG_STYLE}
    for g, st in FLAG_STYLE.items():
        for j, k in enumerate(keys):
            ax.plot([100 * sub[g].loc[k, "lo"], 100 * sub[g].loc[k, "hi"]], [y[j] + st["dy"]] * 2,
                    color=CI_COLOR, lw=FLAGS_CI_LW, solid_capstyle="butt", zorder=2)  # fmt: skip
        ax.plot(100 * sub[g].share, y + st["dy"], ms=st["ms"], zorder=3, **sp.marker_kw(st, mew=0.9))  # fmt: skip
    ax.set_yticks(y)
    ax.set_yticklabels([FLAG_LABELS[k] for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    x_hi = 10 * int(np.ceil(100 * B["hi"].max() / 10 + 1e-9))
    ax.set_xlim(0, x_hi)
    ax.set_xticks(range(0, x_hi + 1, 10))
    ax.set_xlabel("Chains with the property (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    # the ratio of the two shares right of each row, under a one-word header
    ratio = flag_ratios(B)
    for j, k in enumerate(keys):
        sp.direct_label(
            ax, x_hi, y[j], f"×{ratio[k]:.2g}", dx_mm=FLAGS_RATIO_DX, ha="left"
        )
    sp.direct_label(ax, x_hi, -0.5, "ratio", dx_mm=FLAGS_RATIO_DX, dy_mm=0.6, ha="left",
                    va="bottom", color=sp.INK_SOFT)  # fmt: skip
    # key above the axes on one line, aligned with the axes' left edge, in the order of the
    # two markers of a row (the disagreeing chains above); chain counts are in the caption
    y_key = 1 - (top_mm + FLAGS_KEY_Y) / H_
    kx = x_mm + x0 + 1.0
    for g, st in FLAG_STYLE.items():
        fig.add_artist(Line2D([kx / W_], [y_key], transform=fig.transFigure, ms=st["ms"],
                              **sp.marker_kw(st, mew=0.9)))  # fmt: skip
        t = fig.text((kx + 1.8) / W_, y_key, FLAG_WORDS[g], ha="left", va="center",
                     fontsize=sp.FS_BODY)  # fmt: skip
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        kx = bb.x1 / sp.MM + 4.0


def _numbers(
    R: pd.DataFrame,
    ratios: dict,
    n_unclassified: int,
    cond_raw: dict,
    cond_m: dict,
    F: pd.DataFrame,
    B: pd.DataFrame,
) -> dict:
    """``fig3b_numbers.json``: the definitions, the Fig. 4a rows and ratios, the
    condition comparison without and with shift-count matching (b1) and the flag shares
    of Supplementary Fig. 21 (b2) with its most deviating chains."""

    def rnd(d):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

    top = F.sort_values("dev", ascending=False).head(15)
    return {
        "definition": {
            "fig4a": "non-bound replicate pairs (identical sequence, different entries), unfiltered labels, >= 10 co-scored "
            "residues, both chains depositing pH and temperature; same: |dpH| <= 0.2 and |dT| <= 2 K; different: |dpH| >= 1 or "
            "|dT| >= 10 K; <= 20 seeded pairs per sequence and class; shift-count matching re-weights different-condition pairs "
            "to the same-condition mean-|dk| distribution; 'clean' drops pairs whose chains differ in sample state; 95 % CI "
            "from 1,000 sequence bootstraps",
            "fig4d": "leave-one-entry-out chains scored only at the unfiltered tier; deviant = deviation > 0.1; flags as in the "
            "script docstring; 95 % CI from 1,000 sequence bootstraps",
        },
        "fig4a_rows": R.round(4).to_dict("records"),
        "fig4a_study_unclassified_pairs": n_unclassified,
        "fig4a_ratios": {k: rnd(v) for k, v in ratios.items()},
        "b1_unmatched": {k: rnd(v) for k, v in cond_raw.items()},
        "b1_dk_matched": {k: rnd(v) for k, v in cond_m.items()},
        "b2": {
            g: {
                "n_chains": int(B[B.group == g].n_chains.iloc[0]),
                **{
                    r.flag: {
                        "pct": round(100 * r.share, 1),
                        "n": int(r.n_flagged),
                        "ci": [round(100 * r.lo, 1), round(100 * r.hi, 1)],
                    }
                    for r in B[B.group == g].itertuples()
                },
            }
            for g in ("deviant", "consistent")
        },
        "b2_any_of_state_cosolvent_offset_pct": {
            "deviant": round(
                100 * F[F.deviant][["state", "cosolvent", "offset"]].any(axis=1).mean(),
                1,
            ),
            "consistent": round(
                100
                * F[~F.deviant][["state", "cosolvent", "offset"]].any(axis=1).mean(),
                1,
            ),
        },
        "b2_top_deviants": top[
            [
                "id",
                "dev",
                "n_res",
                "physical_state",
                "state",
                "cosolvent",
                "offset",
                "solid",
            ]
        ]
        .round(3)
        .to_dict("records"),
    }


def main(argv=None) -> None:
    sp.parse_args(sp.cli(__doc__), argv)
    D = fr.Data()
    L = fr.loo_table(D)
    C = fr.condition_pairs(D)
    clean = state_clean_pairs(D, C)
    S = fr.study_condition_pairs(D, C)
    cond_raw = fr.boot_conditions(C, matched=False)
    cond_m = fr.boot_conditions(C, matched=True)
    R, ratios = condition_rows(C, clean, S)
    n_unclassified = ratios.pop("n_unclassified")
    F = flag_table(D, L)
    B = boot_shares(F)

    out = sp.out_dir("fig3_data")
    out.mkdir(parents=True, exist_ok=True)
    C.to_csv(out / "fig3b1_condition_pairs.csv", index=False)
    F.to_csv(out / "fig3b2_unfiltered_only_chains.csv", index=False)
    B.to_csv(out / "fig3b2_flag_shares.csv", index=False)
    src = sp.out_dir("source_data")
    src.mkdir(parents=True, exist_ok=True)
    # source data: the three blocks of BLOCKS, two drawn since 10 Dec 2026 (the "clean"
    # block stays in fig3b_numbers.json)
    R[R["block"].isin([bk for bk, *_ in BLOCKS])].assign(
        ratio_block=R["block"].map(lambda b: ratios[b]["est"]),
        ratio_block_lo=R["block"].map(lambda b: ratios[b]["lo"]),
        ratio_block_hi=R["block"].map(lambda b: ratios[b]["hi"]),
    ).to_csv(src / "fig4a.csv", index=False, float_format="%.4f")
    # rows in the drawn order (most enriched among deviating chains first)
    B.assign(_o=B["flag"].map({k: i for i, k in enumerate(flag_order(B))})).sort_values(
        ["_o", "group"], ascending=[True, False], kind="stable"
    ).drop(columns="_o").to_csv(src / "fig4d.csv", index=False, float_format="%.4f")
    pdf_a = sp.save(draw_conditions(R, ratios), A_NAME)
    pdf_d = sp.save(draw_flags(B), "fig4d")

    nums = _numbers(R, ratios, n_unclassified, cond_raw, cond_m, F, B)
    (out / "fig3b_numbers.json").write_text(
        json.dumps(nums, indent=1, ensure_ascii=False, default=str)
    )
    print(json.dumps({k: nums[k] for k in ("fig4a_rows", "fig4a_ratios", "b2")}, indent=1,
                     ensure_ascii=False, default=str))  # fmt: skip
    print(f"wrote {pdf_a}\nwrote {pdf_d}", file=sys.stderr)


if __name__ == "__main__":
    main()

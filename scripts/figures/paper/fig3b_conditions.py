#!/usr/bin/env python3
"""Fig. 4a and Supplementary Fig. 21 -- replicates differ more across pH and temperature; what
strict filtering removes.

Fig. 4a (``fig4a_conditions.pdf``; ``fig4a.pdf``, the left half of Fig. 4's first row, until
the dataset-first layout of 8 Dec 2026, which moved its neighbour to Fig. 1c and gives it
the whole row, ``A_LAYOUT``; the left half of Fig. 3b until 12 Nov 2026): the median over
replicate pairs of the per-pair mean |dG|, in three blocks. Replicate pairs are two non-bound
chains of identical sequence from different BMRB entries (unfiltered labels, >= 10
co-scored residues, chains that deposit both pH and temperature;
``fig3_replicates.condition_pairs``), measured under the SAME conditions (|dpH| <= 0.2 and
|dT| <= 2 K) or under DIFFERENT conditions (|dpH| >= 1 or |dT| >= 10 K); pairs in between are
dropped, and each class is capped at 20 seeded pairs per sequence. Different-condition pairs
are re-weighted so that their mean |dk| profile (bins 0, 0.5, 1, 2, 4, 8, inf) matches the
same-condition pairs (shift-count matching). A grouped dot plot since 23 Nov 2026 (author
review: the three-column version read as convoluted): y, the median |dG| from 0; three
groups, all pairs and, set apart by a light line, the same pairs split by study (review pass
12 Nov 2026, reports/story/review/science.md): pairs whose two entries share a citation
title or DOI ("one study") and pairs from different studies
(``fig3_replicates.study_condition_pairs`` / ``boot_study_conditions(matched="class")``, the
definition of the ``\\condRatioWithinStudy`` / ``\\condRatioAcrossStudy`` macros: each
class's different-condition pairs re-weighted to its own same-condition |dk| profile). In
each group the same-condition median (black, left; weight 1) and the different-condition
median (open, right), joined by a light line, and above them the ratio of the two
("×1.61"). A bracket joins the same-condition medians of the two study groups; its ratio
(``\\studyRatioSameCond``) re-weights the across-study pairs to the within-study |dk|
profile, so it is labelled "k-matched" and is not the ratio of the two dots. The pair counts
and the ratios' CIs left the artwork for the caption (still in ``source_data/fig4a.csv``).
95 % CIs from 1,000 sequence bootstraps; the matching weights are re-estimated inside every
replicate. The residue-level r of the two classes moves to
Supplementary Fig. 7. The block without pairs whose two chains differ in sample state
(:func:`state_clean_pairs`, the definition of the ``\\condRatioFigMatchedStateClean``
macros in ``make_numbers.py``) left the figure on 19 Nov 2026 (author review); it is still
computed and written to ``fig3b_numbers.json``.

Supplementary Fig. 21 (``fig4d.pdf``; Fig. 4d from 12 to 18 Nov 2026, Supplementary Fig. 19
before): annotations of the replicate chains that only the unfiltered tier keeps. Chains of
the leave-one-entry-out analysis (``fig3_replicates.loo_table``) scored ONLY at the
unfiltered tier, split into chains that disagree with (deviate from) the consensus of their
replicates (deviation > 0.1; filled circles) and chains that agree (<= 0.1; open squares);
dots give the share of each group carrying a flag, bars 95 % sequence-bootstrap CIs; rows
from the most to the least enriched among deviating chains (ratio of the two shares,
:func:`flag_order`); one-line row labels, a two-line key, no panel letter. Flags: physical state denied at some tier by the pipeline's own rule
(``trizod.bmrb.sample_state.denied_physical_states`` with the strict deny list and the
cosolvent corroboration rule); a perturbing cosolvent named in the entry
(``cosolvent_evidence``); |POTENCI offset| > 3 sigma for any backbone atom (the tolerant
``max-offset``); solid-state sample (``sample_state_evidence``); pH or temperature outside
the tolerant range (pH 2-12, 263-333 K). ``make_numbers.py`` imports :func:`flag_table` and
:func:`boot_shares` for the ``\\pctDeviantFig*`` / ``\\pctConsistentFig*`` macros.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig3b_conditions.py \\
        --out-dir <draft>/Figures/paper
Outputs: <out-dir>/fig4a_conditions.pdf (``A_LAYOUT``) and fig4d.pdf (Supplementary Fig. 21,
100 x 52 mm), placed at 1:1; <out-dir>/source_data/fig4a.csv and fig4d.csv (the plotted
values); <out-dir>/fig3_data/fig3b1_condition_pairs.csv, fig3b2_*.csv and fig3b_numbers.json
(pair and chain tables).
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
    "deviant": {**sp.CONTRAST["focus"], "ms": 4.0, "dy": -0.17},
    "consistent": {**sp.CONTRAST["control"], "ms": 3.6, "dy": 0.17},
}
FLAG_WORDS = {  # the key's words, with the threshold that defines the two groups
    "deviant": f"Disagree with their replicates (mean |ΔG| > {DEV_CUT:g})",
    "consistent": f"Agree with their replicates (mean |ΔG| ≤ {DEV_CUT:g})",
}
# mm; Supplementary Fig. 21 stands alone (78 x 60 mm until 23 Nov 2026)
W_FLAGS, H_FLAGS = 100.0, 52.0
FLAGS_AX = (38.0, 9.5, 58.0, 31.0)  # x0, y0, w, h (mm); the two-line key above

# --- Fig. 4a ---------------------------------------------------------------------------
W, H = sp.W_SINGLE, 55.0  # mm, Fig. 4a as a half-width cell (A_LAYOUTS["cell"])
CI_COLOR = sp.INK_SOFT
GRID = "#E6E6E6"  # light grid along the compared axis
MS = 5.0  # marker size, pt
AX_Y0 = 9.5  # bottom of the axes, mm: the x labels of the Fig. 4 panels sit on one line
# Fig. 4a: the dots are medians of per-pair |dG|
XLABEL_MEDIAN = "Median |ΔG| of replicate pairs"
# Fig. 4a groups, left to right: (key, group label under the axis, same style, different
# style). Since 23 Nov 2026 (author review: "convoluted to read") a grouped dot plot: in each
# group the same-condition median (black, left) beside the different-condition median (open,
# right), a light line joining them and, above, how many times larger the open one is. The
# pair counts and the CIs of the ratios moved to the caption. The "without state
# differences" block left the figure on 19 Nov 2026; condition_rows() still computes it for
# fig3b_numbers.json, and its r stays in Supplementary Fig. 7g (supp_s7_replicates).
BLOCKS = [
    ("all", "All pairs", sp.COND["same"], sp.COND["different"]),
    ("within", "Pairs from\none study", sp.COND["same"], sp.COND["different"]),
    ("across", "Pairs from\ndifferent studies", sp.COND["same"], sp.COND["different"]),
]  # fmt: skip
# x of each group; the wider gap after "all" sets the two study groups apart
BLOCK_X = {"all": 0.0, "within": 1.35, "across": 2.35}
DODGE = 0.17  # same left (-), different right (+), in group units
# Fig. 4a axes (mm): x0, y0, w, h; the two-line key sits above the axes, 2 mm clear
A_AX = (14.5, AX_Y0, 61.0, 36.5)
# y range and ticks; the range reaches past the top tick for the row of ratios, which sits
# above the top gridline (dataviz review 2026-12: "×1.84" sat on it)
A_YLIM, A_YT = (0.0, 0.112), [0.0, 0.02, 0.04, 0.06, 0.08, 0.1]
A_RATIO_DY = 0.9  # mm from the top gridline to the ratios' baseline
# baseline of the pair counts, below every CI (the lowest ends near 0.035)
A_N_Y = 0.004
# bracket joining the same-condition medians of the two study groups (their ratio below it);
# between the pair counts and the lowest CI end
A_BRACKET_Y, A_BRACKET_STUB = 0.026, 0.004
A_KEY = ("Same pH and temperature", "Different pH or temperature")
JOIN = "#9A9A9A"  # the light line from the same- to the different-condition median
# Fig. 4a outputs. Since 8 Dec 2026 the panel has Fig. 4's first row to itself ("wide": 160
# mm, the key right of the axes); "cell" is the 78 x 55 mm layout of before (the key above
# the axes). Per layout: figure size (mm), axes (x0, y0 from the bottom, w, h; mm) and the
# key's first marker (x, y from the top; mm). Alone in its row, the wide layout no longer
# needs the shared x-label line of AX_Y0.
A_NAME, A_LETTER = "fig4a_conditions", "a"  # fig4a.pdf until 8 Dec 2026
A_LAYOUT = "wide"
A_LAYOUTS = {
    "wide": {"size": (sp.W_DOUBLE, 50.0), "ax": (14.5, 7.0, 100.0, 39.0),
             "key": (14.5 + 100.0 + 6.0, 6.0)},
    "cell": {"size": (W, H), "ax": A_AX, "key": (6.0, 2.2)},
}  # fmt: skip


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


def draw_conditions(R: pd.DataFrame, ratios: dict, layout: str = A_LAYOUT):
    """Fig. 4a: median per-pair |dG| at the same vs a different pH or temperature.

    A grouped dot plot (author review 23 Nov 2026: the three-column version with pair
    counts and a ratio column read as convoluted). y, the median |dG| of replicate pairs
    from 0; one group per set of pairs (all pairs; then the same pairs split into pairs from
    one study and from different studies), in each the same-condition median (black, left)
    and the different-condition median (open, right) with their 95 % CIs, joined by a light
    line. Above each group, how many times larger the open median is ("×1.61"); the CIs of
    these ratios and the pair counts are in the caption. ``layout``: a key of
    ``A_LAYOUTS`` (size, axes and key position)."""
    from matplotlib.lines import Line2D

    L = A_LAYOUTS[layout]
    W, H = L["size"]
    fig = sp.figure(W, H)
    x0, y0, w, h = L["ax"]  # axes, mm
    ax = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    R = R.set_index(["block", "cond"])
    for bk, _, st_same, st_diff in BLOCKS:
        xb = BLOCK_X[bk]
        pts = {}
        for cond, st, dx in (("same", st_same, -DODGE), ("different", st_diff, DODGE)):
            d = R.loc[(bk, cond)]
            ax.plot([xb + dx] * 2, [d.lo, d.hi], color=CI_COLOR, lw=0.8,
                    solid_capstyle="butt", zorder=2)  # fmt: skip
            ax.plot(xb + dx, d.median_absdg, ms=MS, zorder=4, **sp.marker_kw(st, mew=0.9))  # fmt: skip
            # the number of pairs under each point, along the bottom of the axes (author
            # review 24 Nov 2026: n per group in the figure, not only in the caption)
            ax.text(xb + dx, A_N_Y, f"{int(d.n_pairs):,}", ha="center", va="bottom",
                    fontsize=sp.FS_SMALL, color=sp.INK_SOFT, zorder=4)  # fmt: skip
            pts[cond] = (xb + dx, d.median_absdg, d.hi)
        (xs, ys, _), (xd, yd, _) = pts["same"], pts["different"]
        ax.plot([xs, xd], [ys, yd], color=JOIN, lw=0.7, zorder=3)
        # how many times larger the different-condition median is: one row above the
        # top gridline, over each group
        sp.direct_label(ax, xb, A_YT[-1], f"×{ratios[bk]['est']:.2f}", dx_mm=0,
                        dy_mm=A_RATIO_DY, ha="center", va="bottom")  # fmt: skip
    # same conditions across studies (author review 24 Nov 2026): a bracket below the two
    # same-condition medians of the study groups, labelled with their ratio (about 1) with
    # the across-study pairs re-weighted to the within-study |dk| profile, so "k-matched"
    xa, xb_ = BLOCK_X["within"] - DODGE, BLOCK_X["across"] - DODGE
    yb, yt = A_BRACKET_Y, A_BRACKET_Y + A_BRACKET_STUB
    ax.plot([xa, xa, xb_, xb_], [yt, yb, yb, yt], color=sp.INK, lw=0.6, zorder=3,
            solid_joinstyle="miter")  # fmt: skip
    bracket_lab = f"×{ratios['study_same']['est']:.2f} ($\\mathit{{k}}$-matched)"
    sp.direct_label(ax, (xa + xb_) / 2, yb, bracket_lab, dx_mm=0, dy_mm=-0.8, ha="center",
                    va="top")  # fmt: skip
    ax.set_xlim(BLOCK_X["all"] - 0.5, BLOCK_X["across"] + 0.5)
    ax.set_xticks([BLOCK_X[bk] for bk, *_ in BLOCKS])
    ax.set_xticklabels([lab for _, lab, *_ in BLOCKS], linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_ylim(*A_YLIM)
    ax.set_yticks(A_YT)
    ax.set_yticklabels([f"{v:g}" for v in A_YT])
    ax.spines["left"].set_bounds(A_YT[0], A_YT[-1])
    ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel(XLABEL_MEDIAN)
    # light separator between all pairs and the two study groups
    xm = (BLOCK_X["all"] + BLOCK_X["within"]) / 2
    ax.axvline(xm, ymax=A_YT[-1] / A_YLIM[1], color=sp.CAT["light"], lw=0.5, zorder=1)
    # key (above the axes after the panel letter, or right of them): one line per class
    kx, ky = L["key"]
    for i, (st, lab) in enumerate(zip((sp.COND["same"], sp.COND["different"]), A_KEY)):
        y_key = 1 - (ky + 3.3 * i) / H
        fig.add_artist(Line2D([kx / W], [y_key], transform=fig.transFigure,
                              ms=MS - 0.6, **sp.marker_kw(st, mew=0.9)))  # fmt: skip
        fig.text((kx + 1.6) / W, y_key, lab, ha="left", va="center",
                 fontsize=sp.FS_BODY)  # fmt: skip
    sp.fig_label(fig, A_LETTER, 0.0, 0.0)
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


def flag_order(B: pd.DataFrame) -> list[str]:
    """Flags from the most to the least enriched among deviating chains: by the ratio of
    the share among chains that deviate to the share among chains that agree."""
    s = B.pivot(index="flag", columns="group", values="share")
    ratio = s["deviant"] / s["consistent"].where(s["consistent"] > 0)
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
    least enriched among disagreeing chains (:func:`flag_order`), so the top row carries the
    message. One-line row labels and a two-line key above the axes; no panel letter (the
    figure stands alone; author reviews 19 and 23 Nov 2026)."""
    from matplotlib.lines import Line2D

    W_, H_ = W_FLAGS, H_FLAGS
    fig = sp.figure(W_, H_)
    x0, y0, w, h = FLAGS_AX
    ax = fig.add_axes([x0 / W_, y0 / H_, w / W_, h / H_])
    keys = flag_order(B)
    y = np.arange(len(keys))
    for g, st in FLAG_STYLE.items():
        sub = B[B.group == g].set_index("flag").loc[keys]
        for j, k in enumerate(keys):
            ax.plot([100 * sub.loc[k, "lo"], 100 * sub.loc[k, "hi"]], [y[j] + st["dy"]] * 2,
                    color=CI_COLOR, lw=0.8, solid_capstyle="butt", zorder=2)  # fmt: skip
        ax.plot(100 * sub.share, y + st["dy"], ms=st["ms"], zorder=3, **sp.marker_kw(st, mew=0.9))  # fmt: skip
    ax.set_yticks(y)
    ax.set_yticklabels([FLAG_LABELS[k] for k in keys])
    ax.set_ylim(len(keys) - 0.45, -0.55)
    x_hi = 10 * int(np.ceil(100 * B["hi"].max() / 10 + 1e-9))
    ax.set_xlim(0, x_hi)
    ax.set_xticks(range(0, x_hi + 1, 10))
    ax.set_xlabel("Share of chains with the property (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    # key above the axes, aligned with the axes' left edge, one group per line, in the order
    # of the two dots of a row (the disagreeing chains above); chain counts are in the caption
    for i, (g, st) in enumerate(FLAG_STYLE.items()):
        y_key = 1 - (3.0 + 3.4 * i) / H_
        fig.add_artist(Line2D([(x0 + 1.0) / W_], [y_key], transform=fig.transFigure,
                              ms=st["ms"], **sp.marker_kw(st, mew=0.9)))  # fmt: skip
        fig.text((x0 + 2.8) / W_, y_key, FLAG_WORDS[g], ha="left", va="center",
                 fontsize=sp.FS_BODY)  # fmt: skip
    return fig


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
    # source data: the drawn blocks only (the "clean" block stays in fig3b_numbers.json)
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

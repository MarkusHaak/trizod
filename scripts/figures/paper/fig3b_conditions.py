#!/usr/bin/env python3
"""Fig. 4a and Supplementary Fig. 21 -- replicates differ more across pH and temperature; what
strict filtering removes.

Fig. 4a (``fig4a.pdf``; was the left half of Fig. 3b until 12 Nov 2026): the median over
replicate pairs of the per-pair mean |dG|, in three blocks. Replicate pairs are two non-bound
chains of identical sequence from different BMRB entries (unfiltered labels, >= 10
co-scored residues, chains that deposit both pH and temperature;
``fig3_replicates.condition_pairs``), measured under the SAME conditions (|dpH| <= 0.2 and
|dT| <= 2 K) or under DIFFERENT conditions (|dpH| >= 1 or |dT| >= 10 K); pairs in between are
dropped, and each class is capped at 20 seeded pairs per sequence. Different-condition pairs
are re-weighted so that their mean |dk| profile (bins 0, 0.5, 1, 2, 4, 8, inf) matches the
same-condition pairs (shift-count matching). Three blocks, one row each, the
same-condition median (black) above the different-condition median (green): all pairs and,
below a rule, the same pairs split by study (review pass 12 Nov 2026,
reports/story/review/science.md): pairs whose two entries share a citation title or DOI
("One study") and pairs from different studies
(``fig3_replicates.study_condition_pairs`` / ``boot_study_conditions(matched="class")``, the
definition of the ``\\condRatioWithinStudy`` / ``\\condRatioAcrossStudy`` macros: each
class's different-condition pairs re-weighted to its own same-condition |dk| profile, the
across-study same-condition pairs to the within-study ones). Under each row label, the pairs
behind its two medians ("808 vs 842 pairs": same vs different conditions); the ratio of the
two medians, different / same, of each block in a column of its own headed "Different /
same (95% CI)". 95 % CIs from 1,000 sequence bootstraps; the matching weights are
re-estimated inside every replicate. The residue-level r of the two classes moves to
Supplementary Fig. 7. The block without pairs whose two chains differ in sample state
(:func:`state_clean_pairs`, the definition of the ``\\condRatioFigMatchedStateClean``
macros in ``make_numbers.py``) left the figure on 19 Nov 2026 (author review); it is still
computed and written to ``fig3b_numbers.json``.

Supplementary Fig. 21 (``fig4d.pdf``; Fig. 4d from 12 to 18 Nov 2026, Supplementary Fig. 19
before): annotations of the replicate chains that only the unfiltered tier keeps. Chains of
the leave-one-entry-out analysis (``fig3_replicates.loo_table``) scored ONLY at the
unfiltered tier, split into chains that deviate from the consensus of their replicates
(deviation > 0.1; filled circles) and chains that agree (<= 0.1; open squares); dots give the
share of each group carrying a flag, bars 95 % sequence-bootstrap CIs; rows from the most to
the least enriched among deviating chains (ratio of the two shares, :func:`flag_order`); no
panel letter. Flags: physical state denied at some tier by the pipeline's own rule
(``trizod.bmrb.sample_state.denied_physical_states`` with the strict deny list and the
cosolvent corroboration rule); a perturbing cosolvent named in the entry
(``cosolvent_evidence``); |POTENCI offset| > 3 sigma for any backbone atom (the tolerant
``max-offset``); solid-state sample (``sample_state_evidence``); pH or temperature outside
the tolerant range (pH 2-12, 263-333 K). ``make_numbers.py`` imports :func:`flag_table` and
:func:`boot_shares` for the ``\\pctDeviantFig*`` / ``\\pctConsistentFig*`` macros.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig3b_conditions.py \\
        --out-dir <draft>/Figures/paper
Outputs: <out-dir>/fig4a.pdf (78 x 55 mm) and fig4d.pdf (Supplementary Fig. 21, 78 x 60 mm),
placed at 1:1; <out-dir>/source_data/fig4a.csv and fig4d.csv (the plotted values); <out-dir>/fig3_data/
fig3b1_condition_pairs.csv, fig3b2_*.csv and fig3b_numbers.json (pair and chain tables).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_replicates as fr  # noqa: E402
import style_paper as sp  # noqa: E402

from trizod.offsets import off_sigma_col  # noqa: E402

DEV_CUT = 0.1
TOL_PH = (2.0, 12.0)
TOL_T = (263.0, 333.0)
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
# Supplementary Fig. 21 row labels (two lines each, so the 78 mm figure keeps a wide plot)
FLAG_LABELS = {
    "state": "Non-native\nstate",
    "cosolvent": "Cosolvent",
    "offset": "Residual offset\n> 3σ(n)",
    "solid": "Solid\nsample",
    "phT": "pH or temperature\nout of range",
}
# the two chain groups: one entity (removed chains), two groups -> sp.CONTRAST
FLAG_STYLE = {
    "deviant": {**sp.CONTRAST["focus"], "ms": 4.0, "dy": -0.17},
    "consistent": {**sp.CONTRAST["control"], "ms": 3.6, "dy": 0.17},
}
FLAG_WORDS = {  # the legend's words (deviate, agree) with the threshold that defines them
    "deviant": f"Deviate from their replicates (mean |ΔG| > {DEV_CUT:g})",
    "consistent": f"Agree (≤ {DEV_CUT:g})",
}
H_FLAGS = 60.0  # mm; Supplementary Fig. 21 stands alone, so its two-line key gets room

# --- Fig. 4a ---------------------------------------------------------------------------
W, H = sp.W_SINGLE, 55.0  # mm, one cell of the 2 x 2 Fig. 4 grid
CI_COLOR = sp.INK_SOFT
GRID = "#E6E6E6"  # light grid along the compared axis
MS = 5.0  # marker size, pt
AX_Y0 = 9.5  # bottom of the axes, mm: the x labels of the Fig. 4 panels sit on one line
# Fig. 4a: the dots are medians of per-pair |dG|
XLABEL_MEDIAN = "Median |ΔG| of replicate pairs"
# Fig. 4a blocks, top to bottom: (key, row label, same-condition style, different style).
# One row per block: the same-condition median above, the different-condition median below.
# The "without state differences" block left the figure on 19 Nov 2026 (author review: the
# panel was still hard to read); condition_rows() still computes it for fig3b_numbers.json,
# and its r stays in Supplementary Fig. 7g (supp_s7_replicates.COND_BLOCKS).
BLOCKS = [
    ("all", "All pairs", sp.COND["same"], sp.COND["different"]),
    ("within", "One study", sp.COND["same"], sp.COND["different"]),
    ("across", "Different studies", sp.COND["same"], sp.COND["different"]),
]  # fmt: skip
# row of each block; the light rule sits between "all" and "within"
BLOCK_Y = {"all": 0.0, "within": 1.3, "across": 2.3}
DODGE = 0.2  # same above (-), different below (+), in row units
# Fig. 4a columns (mm): row labels | axes | ratio column. Axes x0, y0, w, h.
A_AX = (23.0, AX_Y0, 32.0, 37.0)
A_LABEL_GAP = 1.5  # right edge of the row labels, left of the axes
A_RATIO_GAP = 3.0  # left edge of the ratio column, right of the axes
A_RATIO_HEAD = "Different / same\n(95% CI)"  # header of the ratio column


def state_signature(D: fr.Data) -> pd.DataFrame:
    """Per non-bound chain (index ``id``): the four sample-state annotations that make two
    chains of a pair differ in state (as ``make_numbers.py``, section (3) of the revision
    numbers): a physical state the strict tier denies, cosolvent evidence, solid-state
    evidence and a membrane-mimetic sample (``style_paper.membrane_sample``)."""
    from trizod.bmrb.sample_state import (
        PHYSICAL_STATE_STRICT_DENY,
        denied_physical_states,
    )

    nb = D.nb.set_index("id")
    cor = nb["cosolvent_evidence"].fillna(False).astype(bool)
    return pd.DataFrame(
        {
            "state": np.asarray(denied_physical_states(nb["physical_state"], PHYSICAL_STATE_STRICT_DENY, corroborated=cor.to_numpy()), bool),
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
            m = ("unweighted (reference)" if (cond, study) == ("same", "within") else
                 "same -> within-study same-condition pairs" if cond == "same" else
                 f"different -> {study}-study same-condition pairs")  # fmt: skip
            rows.append({"block": study, "cond": cond, "n_pairs": d["n_pairs"],
                         "n_sequences": d["n_sequences"], "median_absdg": d["median_absdg"],
                         "lo": d["lo"], "hi": d["hi"], "flip": np.nan, "r": np.nan,
                         "matching": m})  # fmt: skip
        ratios[study] = bs["ratios"][f"cond_{study}"]
    ratios["n_unclassified"] = bs["n_unclassified"]
    return pd.DataFrame(rows), ratios


def draw_conditions(R: pd.DataFrame, ratios: dict):
    """Fig. 4a: median per-pair |dG|, same vs different conditions, three blocks, ratios.

    Three columns (figure reviews 18 and 19 Nov 2026: the panel read as convoluted). Left,
    the row label of each block (all pairs; below a light rule, one study and different
    studies) with its pair counts under it ("808 vs 842 pairs": same vs different
    conditions, the order of the key and of the two dots). Middle, one row per block: the
    same-condition median (black) above the different-condition median (green), each with
    its 95 % CI. Right, a column of its own under the header "Different / same (95% CI)":
    the ratio of the two medians per block, so the ratio is not read on the |dG| axis."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory, offset_copy

    fig = sp.figure(W, H)
    x0, y0, w, h = A_AX  # axes, mm
    ax = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    R = R.set_index(["block", "cond"])
    trb = blended_transform_factory(ax.transAxes, ax.transData)

    def at(dx_mm: float, dy_pt: float = 0.0):
        """Axes-x / data-y transform, shifted by ``dx_mm`` mm and ``dy_pt`` points."""
        return offset_copy(trb, fig=fig, x=dx_mm * sp.MM, y=dy_pt / 72, units="inches")

    for bk, lab, st_same, st_diff in BLOCKS:
        yb = BLOCK_Y[bk]
        for cond, st, dy in (("same", st_same, -DODGE), ("different", st_diff, DODGE)):
            d = R.loc[(bk, cond)]
            ax.plot([d.lo, d.hi], [yb + dy] * 2, color=CI_COLOR, lw=0.8,
                    solid_capstyle="butt", zorder=2)  # fmt: skip
            ax.plot(
                d.median_absdg, yb + dy, ms=MS, zorder=3, **sp.marker_kw(st, mew=0.9)
            )
        # row label, and under it the pairs behind the two medians (same vs different);
        # the two lines are centred on the row
        n_same, n_diff = (int(R.loc[(bk, c), "n_pairs"]) for c in ("same", "different"))
        t = ax.text(0, yb, lab, transform=at(-A_LABEL_GAP, 3.8), ha="right",
                    va="center", fontsize=sp.FS_BODY, linespacing=1.1)  # fmt: skip
        ax.annotate(f"{n_same:,} vs {n_diff:,} pairs", xy=(1, 0), xycoords=t,
                    xytext=(0, -0.6), textcoords="offset points", ha="right", va="top",
                    fontsize=sp.FS_BODY, color=sp.INK_SOFT)  # fmt: skip
        # ratio column: estimate (ink) over its 95 % CI (secondary ink)
        rr = ratios[bk]
        xr = (w + A_RATIO_GAP) / w  # axes fraction of the column's left edge
        ax.text(xr, yb, f"×{rr['est']:.2f}", transform=at(0, 1.2), ha="left",
                va="bottom", fontsize=sp.FS_BODY, clip_on=False)  # fmt: skip
        ax.text(xr, yb, f"({rr['lo']:.2f}–{rr['hi']:.2f})", transform=at(0, 0.2),
                ha="left", va="top", fontsize=sp.FS_BODY, color=sp.INK_SOFT,
                clip_on=False)  # fmt: skip
    ys = [BLOCK_Y[bk] for bk, *_ in BLOCKS]
    ax.set_ylim(max(ys) + 0.62, min(ys) - 0.62)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    # light rule between all pairs and the two study blocks, across all three columns
    y_rule = (BLOCK_Y["all"] + BLOCK_Y["within"]) / 2
    trf = blended_transform_factory(fig.transFigure, ax.transData)
    ax.plot([1.0 / W, (W - 1.0) / W], [y_rule, y_rule], transform=trf,
            color=sp.CAT["light"], lw=0.5, clip_on=False, zorder=1)  # fmt: skip
    ax.set_xlim(0, 0.1)
    ax.set_xticks([0, 0.03, 0.06, 0.09])
    ax.set_xticklabels(["0", "0.03", "0.06", "0.09"])
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(XLABEL_MEDIAN)
    # header of the ratio column, just above the first row's ratio
    ax.text((w + A_RATIO_GAP) / w, BLOCK_Y["all"] - 0.5, A_RATIO_HEAD, transform=trb,
            ha="left", va="bottom", fontsize=sp.FS_BODY, linespacing=1.1,
            clip_on=False)  # fmt: skip
    # key above the axes, after the panel letter: the two condition classes
    y_key = 1 - 2.2 / H
    xk = 5.0
    for st, lab in ((sp.COND["same"], "Same conditions"),
                    (sp.COND["different"], "Different pH or temperature")):  # fmt: skip
        fig.add_artist(Line2D([(xk + 1.0) / W], [y_key], transform=fig.transFigure,
                              ms=MS - 0.6, **sp.marker_kw(st, mew=0.9)))  # fmt: skip
        t = fig.text((xk + 2.6) / W, y_key, lab, ha="left", va="center",
                     fontsize=sp.FS_BODY)  # fmt: skip
        fig.canvas.draw()
        xk = t.get_window_extent().x1 / fig.dpi / sp.MM + 3.0
    sp.fig_label(fig, "a", 0.0, 0.0)
    return fig


# --- Fig. 4d ---------------------------------------------------------------------------
def flag_table(D: fr.Data, L: pd.DataFrame) -> pd.DataFrame:
    """Flags for the chains scored only at the unfiltered tier (a1 table, unfiltered row)."""
    from trizod.bmrb.sample_state import (
        PHYSICAL_STATE_STRICT_DENY,
        denied_physical_states,
    )

    u = L[(L.tier == "unfiltered") & (L.strictest == "unfiltered")].copy()
    m = D.nb.set_index("id").loc[u["id"]]
    cor = m["cosolvent_evidence"].fillna(False).astype(bool).to_numpy()
    u["state"] = denied_physical_states(
        m["physical_state"], PHYSICAL_STATE_STRICT_DENY, corroborated=cor
    )
    u["cosolvent"] = cor
    offs = np.abs(m[[off_sigma_col(a) for a in sp.BACKBONE_ATOMS]].to_numpy(float))
    u["offset"] = (np.nan_to_num(offs) > 3.0).any(axis=1)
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
    keys = [k for k, _ in FLAGS]
    uniq, inv = np.unique(F["sequence"].to_numpy(), return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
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
    deviating versus agreeing chains that only the unfiltered tier keeps. One entity (chains
    the stricter tiers remove), two groups: ink, filled circles for the chains that deviate
    from their replicates, open squares for those that agree (sp.CONTRAST). Rows from the
    most to the least enriched among deviating chains (:func:`flag_order`), so the top row
    carries the message; no panel letter (19 Nov 2026, author review)."""
    from matplotlib.lines import Line2D

    H_ = H_FLAGS
    fig = sp.figure(W, H_)
    x0, y0, w, h = 24.0, AX_Y0, 51.0, H_ - AX_Y0 - 10.0  # axes, mm; the key above
    ax = fig.add_axes([x0 / W, y0 / H_, w / W, h / H_])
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
    ax.set_xticks(range(0, x_hi + 1, 20))
    ax.set_xlabel("Chains with the property (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    # key above the axes, one group per line, in the order of the two dots of a row (the
    # deviating chains above); chain counts are in the caption
    for i, (g, st) in enumerate(FLAG_STYLE.items()):
        y_key = 1 - (2.6 + 3.4 * i) / H_
        fig.add_artist(Line2D([2.0 / W], [y_key], transform=fig.transFigure,
                              ms=st["ms"], **sp.marker_kw(st, mew=0.9)))  # fmt: skip
        fig.text(3.8 / W, y_key, FLAG_WORDS[g], ha="left", va="center",
                 fontsize=sp.FS_BODY)  # fmt: skip
    return fig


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
    pdf_a = sp.save(draw_conditions(R, ratios), "fig4a")
    pdf_d = sp.save(draw_flags(B), "fig4d")

    def rnd(d):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

    top = F.sort_values("dev", ascending=False).head(15)
    nums = {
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
                },  # fmt: skip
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
    (out / "fig3b_numbers.json").write_text(
        json.dumps(nums, indent=1, ensure_ascii=False, default=str)
    )
    print(json.dumps({k: nums[k] for k in ("fig4a_rows", "fig4a_ratios", "b2")}, indent=1,
                     ensure_ascii=False, default=str))  # fmt: skip
    print(f"wrote {pdf_a}\nwrote {pdf_d}", file=sys.stderr)


if __name__ == "__main__":
    main()

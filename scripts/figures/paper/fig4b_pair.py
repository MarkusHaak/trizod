#!/usr/bin/env python3
"""Fig. 4b -- one protein measured at two temperatures, chosen by rule; and the profile look
that Fig. 4b-d share.

Fig. 4b (``fig4b_pair.pdf``) since the dataset-first layout of 8 Dec 2026; Fig. 4c
(``fig4c.pdf``) until then. 10 Dec 2026 (results-story redesign, author decision): the
right cell of Fig. 4's first row (``W`` x ``PANEL_H`` = 89 x 47 mm; 160 x 55 mm until then),
the G-score profile only, under the statement title "Temperature: a designed protein switches
its fold". The k strips under the profile, the grey bands of the crossing residues and the
right-hand strip of all 30 one-factor pairs left the artwork (one sentence in the text, and
Supplementary Table 14 lists the pairs); every source-data file below is still written.

The example is the top-ranked pair of ``fig3_replicates.one_factor_pairs()`` (rule in that
function's docstring and in blueprint 6.5): two non-bound chains of one sequence from one
study, deposited in different BMRB entries, in the same physical state, without cosolvent,
membrane mimetic, solid sample or high pressure, with deposited pH, temperature and ionic
strength, that differ in exactly ONE factor (temperature: |dT| >= 10 K at |dpH| <= 0.2;
pH: |dpH| >= 1 at |dT| <= 2 K; ionic strength equal), with >= 50 co-scored residues. Pairs
rank by their longest run of residues that cross from confidently disordered in one chain
(G >= ``style_paper.G_CONF``) to not disordered in the other (G < ``style_paper.G_DIS``, the binary cut;
``fig3_replicates.CROSS_HI`` / ``CROSS_LO``, G > 0.65 vs G < 0.35 until 17 Nov 2026),
counting only residues with at least ``fig3_replicates.RANK_K_MIN`` shifts in both chains,
if the median shift counts k differ by at most ``fig3_replicates.RANK_DK_MAX``. Nothing is
picked by hand: the generator draws whatever pair ranks first, and fails loudly if none
ranks.

The panel: the unfiltered G-score profiles of the two chains (``scores/unfiltered/scores.json``,
``fig3_replicates.Data.G_unf``, the labels of the condition comparison in Fig. 4a), solid
for the lower and dashed for the higher value of the changed factor, light grey between the
two, named by a line-style key above the plot.

Shared profile look (:func:`profile_figure`, :func:`profile_panel`; also imported by
``fig4d_bound.py``, Fig. 4c, and ``fig4_membrane.py``, Fig. 4d): one panel height
(``PANEL_H``), one plot height (``PROF_H``) and margins, y from 0 to 1 with ticks 0 / 0.35 /
1, one dotted line at the binary cut ``style_paper.G_DIS`` (11 Dec 2026, author review ME-131
on page ad089afcb0: "only show the 0.35"; dotted cuts at ``G_ORD`` and ``G_DIS`` until then),
the words "ordered" and "disordered" outside the right edge, solid line for the first sample,
dashed for the second, grey between them, a two-item key above the plot.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig4b_pair.py \\
        --out-dir <draft>/Figures/paper
Outputs: ``<out-dir>/fig4b_pair.pdf`` (89 x 47 mm, the right cell of Fig. 4's first row,
placed at 1:1); ``<out-dir>/source_data/fig4c_profiles.csv`` (one row per residue: G, k and
the crossing flags), ``fig4c_pairs.csv`` (every qualifying pair; the Supplementary Table 14
data) and ``fig4c_numbers.json``, named by the old figure number; prints the plotted numbers.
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

OUT_NAME, LETTER = "fig4b_pair", "b"  # fig4c.pdf, letter c, until 8 Dec 2026
TITLE = "Temperature: a designed protein switches its fold"

# ---------------------------------------------------------------------------------------
# The profile look of Fig. 4b-d (10 Dec 2026, results-story redesign, author decision): one
# grammar for "one protein, two samples". Fig. 4 is a 2 x 2 grid of separate PDFs placed at
# 1:1 (sections/fig4.tex): row 1 a (71 mm) + b (89 mm), row 2 c + d (80 mm each), every
# panel PANEL_H tall. The margins are equal in b-d, so their plots share one height, the
# left edges of a and c line up, and so do the right edges of b and d.
# ---------------------------------------------------------------------------------------
PANEL_H = 47.0  # mm, every panel of Fig. 4 (two rows, 1.5 mm apart: about 96 mm)
W = 89.0  # mm, Fig. 4b (row 1: 71 mm of Fig. 4a + 89 = 160)
PROF_LEFT, PROF_RIGHT = 12.0, 14.0  # mm: y tick labels and "G-score"; the zone words
# mm: the plot's top below the panel top (title and key above it), and its height
PROF_TOP, PROF_H = 9.0, 29.5
KEY_Y = 5.9  # mm from the panel top: centre of the key row
KEY_LEN, KEY_GAP = 5.5, 1.2  # mm: a key's line sample, and the gap to its words
# mm from the first key item to the second (more if the first one's words are longer)
KEY_STEP = 17.0
ZONE_DX = 1.2  # mm from the plot's right edge to the zone words
LINE = {"a": {"ls": "-", "lw": 1.0}, "b": {"ls": (0, (2.6, 1.3)), "lw": 1.0}}
FILL = "#DADADA"  # the area between the two profiles (a highlight, not an entity)
G_YLIM = (0.0, 1.02)
G_TICKS = (0.0, sp.G_DIS, 1.0)  # 0 / 0.15 / 0.35 / 1 until 11 Dec 2026 (ME-131)


def profile_figure(width_mm: float, letter: str, title: str):
    """``(fig, ax)``: a Fig. 4 profile panel ``width_mm`` x ``PANEL_H`` with its letter and
    statement title, and the plot axes at the shared margins."""
    fig = sp.figure(width_mm, PANEL_H)
    ax = sp.axes_mm(fig, PROF_LEFT, PROF_TOP, width_mm - PROF_LEFT - PROF_RIGHT, PROF_H)
    sp.fig_label(fig, letter, 0.0, 0.0)
    sp.panel_title(fig, title, 3.4, 0.0)
    return fig, ax


def profile_panel(
    ax,
    x,
    g1,
    g2,
    labels: tuple[str, str],
    xlabel: str = "Residue",
    xlim: tuple[float, float] | None = None,
    xticks=None,
) -> None:
    """Draw the G-scores of one protein in two samples on ``ax`` (Fig. 4b-d): ``g1`` solid,
    ``g2`` dashed, over residues ``x``; light grey between them where both are scored; the
    one dotted line at the binary cut G_DIS; y ticks 0 / 0.35 / 1; "ordered" and "disordered"
    outside the right edge; ``labels`` (first, second sample) in a key above the plot. A
    curve breaks at unscored residues (NaN)."""
    x = np.asarray(x, float)
    g1, g2 = np.asarray(g1, float), np.asarray(g2, float)
    both = np.isfinite(g1) & np.isfinite(g2)
    ax.fill_between(x, g1, g2, where=both, color=FILL, lw=0, zorder=1)
    ax.axhline(sp.G_DIS, zorder=2, **sp.CUT_KW)
    ax.plot(x, g1, color=sp.INK, zorder=3, **LINE["a"])
    ax.plot(x, g2, color=sp.INK, zorder=3, **LINE["b"])
    ax.set_xlim(*(xlim or (np.nanmin(x) - 0.5, np.nanmax(x) + 0.5)))
    if xticks is not None:
        ax.set_xticks(list(xticks))
    ax.set_xlabel(xlabel)
    ax.set_ylim(*G_YLIM)
    ax.set_yticks(list(G_TICKS))
    ax.set_yticklabels(["0", f"{sp.G_DIS:.2f}", "1"])
    ax.spines["left"].set_bounds(0.0, 1.0)
    ax.set_ylabel("G-score")
    _zone_words(ax)
    _line_key(ax, labels)


def _zone_words(ax) -> None:
    """The zone words just outside the plot's right edge, in soft ink: "ordered" centred
    in G < G_DIS and "disordered" centred in G >= G_DIS, on either side of the one line (11 Dec
    2026, ME-131; "ordered" centred in G < G_ORD until then)."""
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory

    fig = ax.figure
    tr = blended_transform_factory(ax.transAxes, ax.transData) + ScaledTranslation(
        ZONE_DX * sp.MM, 0, fig.dpi_scale_trans
    )
    for y, word in ((sp.G_DIS / 2, "ordered"), ((sp.G_DIS + 1.0) / 2, "disordered")):
        ax.text(1.0, y, word, transform=tr, ha="left", va="center",
                fontsize=sp.FS_BODY, color=sp.INK_SOFT, clip_on=False)  # fmt: skip


def _line_key(ax, labels: tuple[str, str]) -> None:
    """The two-item key above the plot (``KEY_Y`` below the panel top), from the plot's
    left edge: a line sample in each sample's style and its words."""
    from matplotlib.lines import Line2D

    fig = ax.figure
    W_, H_ = fig._size_mm
    y = 1 - KEY_Y / H_
    x0 = ax.get_position().x0 * W_  # the plot's left edge, mm
    xk = x0
    for side, lab in zip(("a", "b"), labels):
        fig.add_artist(Line2D([xk / W_, (xk + KEY_LEN) / W_], [y, y], color=sp.INK,
                              transform=fig.transFigure, **LINE[side]))  # fmt: skip
        t = fig.text((xk + KEY_LEN + KEY_GAP) / W_, y, lab, ha="left", va="center",
                     fontsize=sp.FS_BODY)  # fmt: skip
        fig.canvas.draw()
        right = t.get_window_extent().x1 / fig.dpi / sp.MM  # right end of the words, mm
        xk = max(x0 + KEY_STEP, right + 3.5)


# ---------------------------------------------------------------------------------------
# Fig. 4b
# ---------------------------------------------------------------------------------------
def select(D: fr.Data | None = None):
    """``(D, P, top)``: the qualifying pairs and the ranked top pair (fails if none ranks)."""
    D = D or fr.Data()
    P = fr.one_factor_pairs(D)
    top = fr.top_one_factor_pair(P)
    if top is None:
        raise SystemExit(
            "fig4b: no one-factor pair ranks; draw the distribution instead"
        )
    return D, P, top


def profiles(D: fr.Data, top) -> pd.DataFrame:
    """One row per residue: G and k of both chains, crossing flags (1-based residue)."""
    ga, gb = D.G_unf[top.a], D.G_unf[top.b]
    ka, kb = D.K_unf[top.a], D.K_unf[top.b]
    # every crossing residue, sparse ones included (the ranking run is k-gated); source
    # data only since 10 Dec 2026 (the grey bands left the artwork)
    cross_a, cross_b = fr.crossing_masks(ga, gb)
    seq = top.sequence
    return pd.DataFrame(
        {
            "residue": np.arange(1, len(ga) + 1),
            "aa": list(seq),
            f"g_{top.a}": ga,
            f"g_{top.b}": gb,
            f"k_{top.a}": np.where(np.isfinite(ga), ka, np.nan),
            f"k_{top.b}": np.where(np.isfinite(gb), kb, np.nan),
            "crossing": cross_a | cross_b,
            "disordered_in": np.where(cross_a, top.a, np.where(cross_b, top.b, "")),
        }
    )


def _value(top, side: str) -> str:
    """The changed factor's value of chain ``side`` ('a' or 'b') as a label: '278 K'."""
    if top.factor == "temperature":
        return f"{top[f'temperature_{side}']:.0f} K"
    return f"pH {top[f'ph_{side}']:.1f}"


def draw(Pr: pd.DataFrame, top):
    """Fig. 4b: the G-score profiles of the ``top`` pair (``Pr``, from :func:`profiles`),
    solid for the lower and dashed for the higher value of the changed factor."""
    fig, ax = profile_figure(W, LETTER, TITLE)
    x = Pr["residue"].to_numpy()
    n = len(x)
    profile_panel(
        ax, x, Pr[f"g_{top.a}"], Pr[f"g_{top.b}"],
        labels=(_value(top, "a"), _value(top, "b")),
        xlim=(0.5, n + 0.5), xticks=[1, *range(20, n + 1, 20)],
    )  # fmt: skip
    return fig


def main(argv=None) -> None:
    """Draw the top-ranked pair, write its profiles, the pair table and the numbers."""
    sp.parse_args(sp.cli(__doc__), argv)
    D, P, top = select()
    Pr = profiles(D, top)
    out = sp.out_dir("source_data")
    out.mkdir(parents=True, exist_ok=True)
    Pr.to_csv(out / "fig4c_profiles.csv", index=False, float_format="%.4f")
    P.drop(columns=["sequence"]).to_csv(
        out / "fig4c_pairs.csv", index=False, float_format="%.4f"
    )
    pdf = sp.save(draw(Pr, top), OUT_NAME)
    nums = {
        "rule": "fig3_replicates.one_factor_pairs (blueprint 6.5); top = rank 1",
        "n_pairs": int(len(P)),
        "n_temperature": int((P.factor == "temperature").sum()),
        "n_ph": int((P.factor == "pH").sum()),
        "n_ranked": int(P["rankable"].sum()),
        "median_mean_absdg": round(float(P["mean_absdg"].median()), 4),
        "share_pairs_below_top": round(float((P["mean_absdg"] < top.mean_absdg).mean()), 3),
        "top": {
            "a": top.a, "b": top.b, "factor": top.factor,
            "values": [_value(top, "a"), _value(top, "b")],
            "ph": [top.ph_a, top.ph_b], "ionic_strength": [top.ionic_strength_a, top.ionic_strength_b],
            "n_coscored": int(top.n_coscored), "mean_absdg": round(float(top.mean_absdg), 4),
            "rest_median_absdg": round(float(top.rest_median_absdg), 4),
            "cross_run": [int(top.cross_start), int(top.cross_end)],
            "n_cross_residues": int(top.n_cross_residues),
            "crossing_residues": Pr.loc[Pr.crossing, "residue"].tolist(),
            "medk": [top.medk_a, top.medk_b], "citation_title": top.citation_title,
        },
    }  # fmt: skip
    (out / "fig4c_numbers.json").write_text(
        json.dumps(nums, indent=1, ensure_ascii=False)
    )
    print(json.dumps(nums, indent=1, ensure_ascii=False))
    print(f"wrote {pdf}", file=sys.stderr)


if __name__ == "__main__":
    main()

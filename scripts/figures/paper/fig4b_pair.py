#!/usr/bin/env python3
"""Fig. 4b -- one protein measured at two temperatures, chosen by rule, and its denominator.

Fig. 4b (``fig4b_pair.pdf``) since the dataset-first layout of 8 Dec 2026; Fig. 4c
(``fig4c.pdf``) until then. The size is unchanged (160 x 55 mm).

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

Left: the unfiltered G-score profiles of the two chains (``scores/unfiltered/scores.json``,
``fig3_replicates.Data.G_unf``, the labels of the condition comparison in Fig. 4a), solid
for the lower and dashed for the higher value of the changed factor, named by one line-style key above the panel (18 Nov 2026; until then the
values were written on the curves); every crossing residue is shaded, and a second key line
names the shade (23 Nov 2026, author review); below, the shift count
k of each chain per residue on the shared k scale, sp.K_CMAP (blank = residue not scored).
Right ("All n pairs"): the denominator -- one dot per qualifying pair (one sequence at two
conditions in one study), y the pair's mean |dG| (the measure of Fig. 4a), with the median
line and the drawn pair (filled, "pair at left") labelled, so the example is seen in its
distribution.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig4b_pair.py \\
        --out-dir <draft>/Figures/paper
Outputs: ``<out-dir>/fig4b_pair.pdf`` (160 x 55 mm, the full-width second row of Fig. 4,
placed at 1:1); ``<out-dir>/source_data/fig4c_profiles.csv`` (one row per residue),
``fig4c_pairs.csv`` (every qualifying pair; the Supplementary Table 14 data) and
``fig4c_numbers.json``, named by the old figure number; prints the plotted numbers.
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

# 24 Nov 2026 (author review): the panel moved from a 78 mm cell (Fig. 4b) to the full-width
# second row (Fig. 4c); the extra width goes to the profile, the right-hand parts keep their size.
OUT_NAME, LETTER = "fig4b_pair", "b"  # fig4c.pdf, letter c, until 8 Dec 2026
W, H = sp.W_DOUBLE, 55.0  # mm
WIDEN = W - sp.W_SINGLE  # width added to the profile over the old 78 mm cell
# profile + k strips (left), denominator strip (right); all in mm from the bottom-left.
# 18 Nov 2026 (figure review): the profile gave 4 mm of width to the labels left of the
# denominator strip ("pair at left", "median") and 2 mm of height to the line-style key
# above it, which replaced the labels written on the curves.
# 24 Nov 2026 (author review, second pass): the key is one row (line styles and the grey band
# side by side), and k is drawn as coloured bars whose height is k, as in Fig. 1b, so the
# separate colour bar is gone; the profile regains the 3.3 mm of the old second key line.
PROF = (9.7, 18.2, 41.3 + WIDEN, 31.3)  # x0, y0, w, h
K_H, K_GAP = 4.0, 0.8  # height of one k track, gap between tracks
K_TOP = PROF[1] - 1.4  # top of the upper k track
# the denominator strip; its top 1.5 mm below the profile's, so its title clears the key
DEN = (63.3 + WIDEN, 21.5, 6.5, PROF[1] + PROF[3] - 1.5 - 21.5)
KEY_Y = H - 2.2  # the one-row key above the profile, after the letter (as Fig. 4a)
KEY_LEN = 5.5  # length of a key's line sample, mm
BAND_W, BAND_H = 2.0, 2.6  # the grey-band key patch, mm (a residue band in miniature)
# crossing residues: ink at 9 % (a highlight, not an entity)
SHADE = (0.0, 0.0, 0.0, 0.09)
LINE = {"a": {"ls": "-", "lw": 1.0}, "b": {"ls": (0, (2.6, 1.3)), "lw": 1.0}}
JITTER_SEED = 0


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
    # every crossing residue is shaded, sparse ones included (the ranking run is k-gated)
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


def _ax(fig, x0, y0, w, h, **kw):
    """Axes at ``(x0, y0)`` mm from the bottom-left corner, ``w`` x ``h`` mm."""
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)


def _shade(ax, res):
    """One span per run of consecutive residues: per-residue spans leave hairline seams
    (thin vertical lines) between neighbours in browser renderings of the PDF."""
    rs = sorted({int(r) for r in res})
    runs = []
    for r in rs:
        if runs and r == runs[-1][1] + 1:
            runs[-1][1] = r
        else:
            runs.append([r, r])
    for a, b in runs:
        ax.axvspan(a - 0.5, b + 0.5, color=SHADE, lw=0, zorder=0)


def _band_words(top) -> str:
    """What a grey band marks, in the changed factor's words: 'G ≥ 0.70 at one temperature,
    < 0.35 at the other' (fr.CROSS_HI / fr.CROSS_LO)."""
    factor = "temperature" if top.factor == "temperature" else "pH"
    return (f"G ≥ {fr.CROSS_HI:.2f} at one {factor}, "
            f"< {fr.CROSS_LO:.2f} at the other")  # fmt: skip


def _line_key(fig, top) -> None:
    """The one-row key above the axes, after the panel letter (as the key of Fig. 4a): a
    line sample in each chain's style with the value of the changed factor ("278 K", solid;
    "303 K", dashed), then a grey patch in the shade of the bands and what they mark (author
    reviews 23 and 24 Nov 2026: the grey explained in the figure, all keys in one row)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    def _right(t) -> float:  # right end of a text, mm
        fig.canvas.draw()
        return t.get_window_extent().x1 / fig.dpi / sp.MM

    xk, y = 5.0, KEY_Y / H
    for side in ("a", "b"):
        fig.add_artist(Line2D([xk / W, (xk + KEY_LEN) / W], [y, y], color=sp.INK,
                              transform=fig.transFigure, **LINE[side]))  # fmt: skip
        t = fig.text((xk + KEY_LEN + 1.2) / W, y, _value(top, side), ha="left",
                     va="center", fontsize=sp.FS_BODY)  # fmt: skip
        xk = _right(t) + 3.5
    fig.add_artist(Rectangle((xk / W, (KEY_Y - BAND_H / 2) / H), BAND_W / W, BAND_H / H,
                             transform=fig.transFigure, facecolor=SHADE, lw=0))  # fmt: skip
    fig.text((xk + BAND_W + 1.2) / W, y, _band_words(top), ha="left", va="center",
             fontsize=sp.FS_BODY)  # fmt: skip


def draw(Pr: pd.DataFrame, P: pd.DataFrame, top):
    """Fig. 4b: the profiles of the ``top`` pair (``Pr``, from :func:`profiles`) with their
    k tracks, and the denominator strip of every qualifying pair ``P``."""
    fig = sp.figure(W, H)
    x = Pr["residue"].to_numpy()
    n = len(x)
    ga, gb = Pr[f"g_{top.a}"].to_numpy(), Pr[f"g_{top.b}"].to_numpy()
    cross = x[Pr["crossing"].to_numpy()]
    ax = _draw_profiles(fig, x, ga, gb, cross, n, top)
    _draw_k_tracks(fig, ax, Pr, x, n, top)
    _draw_denominator(fig, P, top)
    sp.fig_label(fig, LETTER, 0.0, 0.0)
    return fig


def _draw_profiles(fig, x, ga, gb, cross, n: int, top):
    """The G-score profiles of both chains over residues ``x`` (``n`` of them), the
    ``cross`` residues shaded, and the line key above; returns the profile axes."""
    ax = _ax(fig, *PROF)
    _shade(ax, cross)
    for yref in (fr.CROSS_LO, fr.CROSS_HI):
        ax.axhline(yref, zorder=1, **sp.CUT_KW)
    ax.plot(x, ga, color=sp.INK, zorder=3, **LINE["a"])
    ax.plot(x, gb, color=sp.INK, zorder=3, **LINE["b"])
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, fr.CROSS_LO, fr.CROSS_HI, 1.0])
    ax.set_yticklabels(["0", f"{fr.CROSS_LO:.2f}", f"{fr.CROSS_HI:.2f}", "1"])
    ax.set_ylabel("G-score")
    ax.tick_params(axis="x", labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    _line_key(fig, top)  # one key for both lines (figure review 18 Nov 2026)
    return ax


def _draw_k_tracks(fig, ax, Pr: pd.DataFrame, x, n: int, top) -> None:
    """One k track per chain below the profile axes ``ax``: bar height and colour are the
    shift count k (as Fig. 1b)."""
    for j, side in enumerate(("a", "b")):
        cid = top[side]
        y0 = K_TOP - (j + 1) * K_H - j * K_GAP
        axk = _ax(fig, PROF[0], y0, PROF[2], K_H, sharex=ax)
        k = Pr[f"k_{cid}"].to_numpy(float)
        ok = np.isfinite(k)
        axk.bar(x[ok], k[ok], width=0.8, color=[sp.k_color(v) for v in k[ok]], lw=0,
                zorder=2)  # fmt: skip
        axk.set_ylim(0, sp.K_RANGE[1])
        # the k scale on the right; the condition on the left, as a row label
        axk.yaxis.tick_right()
        axk.set_yticks([0, sp.K_RANGE[1]])
        # tick labels on the lower track only, so the two scales do not touch
        axk.tick_params(axis="y", length=1.5, pad=1.0, labelsize=sp.FS_SMALL,
                        labelright=j == 1)  # fmt: skip
        for name, s_ in axk.spines.items():
            s_.set_visible(name in ("right", "bottom"))
        axk.spines["bottom"].set_color(sp.CAT["light"])
        axk.text(-0.012, 0.5, _value(top, side), transform=axk.transAxes, ha="right",
                 va="center", fontsize=sp.FS_BODY)  # fmt: skip
        if j == 0:
            axk.tick_params(axis="x", labelbottom=False, length=0)
        else:
            axk.set_xlabel("Residue")
            ticks = [1, *range(20, n + 1, 20)]
            axk.set_xticks(ticks)
    # one title for both tracks, right of their k scale (where the colour bar was)
    fig.text(
        (PROF[0] + PROF[2] + 5.0) / W,
        (K_TOP - K_H - K_GAP / 2) / H,
        "Shift count $\\mathit{k}$",
        ha="left",
        va="center",
        fontsize=sp.FS_BODY,
    )


def _draw_denominator(fig, P: pd.DataFrame, top) -> None:
    """The denominator strip: every qualifying pair ``P``, the drawn pair ``top`` filled."""
    # One dot per replicate pair (one sequence at two conditions in one study); y, that
    # pair's |dG| (mean over its co-scored residues, the measure of Fig. 4a). Titled
    # "All n pairs"; the filled dot is named as the pair drawn at the left, the line as the
    # median (figure review 18 Nov 2026: the strip had to explain itself).
    axd = _ax(fig, *DEN)
    v = P["mean_absdg"].to_numpy(float)
    rng = np.random.default_rng(JITTER_SEED)
    jit = rng.uniform(-0.28, 0.28, len(v))
    is_top = ((P["a"] == top.a) & (P["b"] == top.b)).to_numpy()
    axd.plot(jit[~is_top], v[~is_top], ls="", marker="o", ms=2.6, mfc="white",
             mec=sp.INK, mew=0.6, zorder=3)  # fmt: skip
    axd.plot(jit[is_top], v[is_top], ls="", marker="o", ms=3.6, mfc=sp.INK, mec=sp.INK, zorder=4)  # fmt: skip
    med = float(np.median(v))
    axd.plot([-0.45, 0.45], [med, med], color=sp.INK, lw=1.0, zorder=2)
    # both labels start at one x left of the strip, so they read as one column
    sp.direct_label(axd, -0.6, med, "median", dx_mm=-0.8, ha="right")
    sp.direct_label(axd, -0.6, v[is_top][0], "pair at left", dx_mm=-0.8, ha="right")
    axd.set_xlim(-0.6, 0.6)
    ymax = 0.1 * np.ceil(v.max() / 0.1 + 1e-9)
    axd.set_ylim(0, ymax)
    # no tick label at the top, where the title sits
    yt = np.round(np.arange(0, ymax - 0.05, 0.1), 1)
    axd.set_yticks(yt)
    axd.set_yticklabels([f"{v:g}" for v in yt])
    axd.yaxis.tick_right()
    axd.yaxis.set_label_position("right")
    axd.spines["left"].set_visible(False)
    axd.spines["right"].set_visible(True)
    axd.spines["bottom"].set_visible(False)
    axd.set_xticks([])
    axd.set_ylabel("|ΔG| of each pair")  # the quantity of Fig. 4a, named the same way
    axd.set_title(f"All {len(v)} pairs", fontsize=sp.FS_BODY, pad=2.0)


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
    pdf = sp.save(draw(Pr, P, top), OUT_NAME)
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

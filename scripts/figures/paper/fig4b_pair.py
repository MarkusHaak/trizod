#!/usr/bin/env python3
"""Fig. 4c -- one protein measured at two temperatures, chosen by rule, and its denominator.

The example is the top-ranked pair of ``fig3_replicates.one_factor_pairs()`` (rule in that
function's docstring and in blueprint 6.5): two non-bound chains of one sequence from one
study, deposited in different BMRB entries, in the same physical state, without cosolvent,
membrane mimetic, solid sample or high pressure, with deposited pH, temperature and ionic
strength, that differ in exactly ONE factor (temperature: |dT| >= 10 K at |dpH| <= 0.2;
pH: |dpH| >= 1 at |dT| <= 2 K; ionic strength equal), with >= 50 co-scored residues. Pairs
rank by their longest run of residues that cross from confidently disordered in one chain
(G >= ``style_paper.G_CONF``) to not disordered in the other (G < ``style_paper.G_DIS``, the binary cut;
``fig3_replicates.CROSS_HI`` / ``CROSS_LO``, G > 0.65 vs G < 0.35 until 17 Nov 2026), if the
rest of the chain agrees (median |dG| < 0.06) and the median shift counts k differ by at
most 2. Nothing is picked by hand: the generator draws whatever pair ranks
first, and fails loudly if none ranks.

Left: the unfiltered G-score profiles of the two chains (Parquet labels, the labels of the
condition comparison in Fig. 4a), solid for the lower and dashed for the higher value of the
changed factor, named by one line-style key above the panel (18 Nov 2026; until then the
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
Outputs: ``<out-dir>/fig4c.pdf`` (160 x 55 mm, the full-width second row of Fig. 4, placed
at 1:1); ``<out-dir>/source_data/fig4c_profiles.csv`` (one row per residue) and
``fig4c_pairs.csv`` (every qualifying pair; the Supplementary Table 14 data); prints the
plotted numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_replicates as fr  # noqa: E402
import style_paper as sp  # noqa: E402

# italic symbols (G, k) in the text face, as in fig1a_ubiquitin.py
sp.plt.rcParams.update(
    {
        "mathtext.fontset": "custom",
        "mathtext.it": "Arial:italic",
        "mathtext.rm": "Arial",
    }
)

# 24 Nov 2026 (author review): the panel moved from a 78 mm cell (Fig. 4b) to the full-width
# second row (Fig. 4c); the extra width goes to the profile, the right-hand parts keep their size.
W, H = sp.W_DOUBLE, 55.0  # mm
WIDEN = W - sp.W_SINGLE  # width added to the profile over the old 78 mm cell
# profile + k strips (left), denominator strip (right); all in mm from the bottom-left.
# 18 Nov 2026 (figure review): the profile gave 4 mm of width to the labels left of the
# denominator strip ("pair at left", "median") and 2 mm of height to the line-style key
# above it, which replaced the labels written on the curves.
# 23 Nov 2026 (author review): a second key line names the grey band, so the profile is
# 3.3 mm lower than before.
PROF = (9.7, 16.0, 41.3 + WIDEN, 30.2)  # x0, y0, w, h
K_H, K_GAP = 2.4, 0.5  # height of one k strip, gap between strips
K_TOP = PROF[1] - 1.2  # top of the upper k strip
# the denominator strip; its top 1.5 mm below the profile's, so its title clears the key
DEN = (63.3 + WIDEN, 21.5, 6.5, PROF[1] + PROF[3] - 1.5 - 21.5)
CBAR = (59.5 + WIDEN, 10.2, 14.0, 1.6)  # k colour bar, level with the k strips
KEY_Y = H - 2.2  # line-style key above the profile, after the letter (as Fig. 4a)
KEY_DY = 3.3  # the grey-band key line sits this far below the line-style key, mm
KEY_LEN = 5.5  # length of a key's line sample, mm
BAND_W, BAND_H = 2.0, 2.6  # the grey-band key patch, mm (a residue band in miniature)
SHADE = (
    0.0,
    0.0,
    0.0,
    0.09,
)  # crossing residues: ink at 9 % (a highlight, not an entity)
REF = sp.CAT["light"]  # guides at G = CROSS_LO / CROSS_HI (G_DIS / G_CONF)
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
    with np.errstate(invalid="ignore"):
        cross_a = (ga >= fr.CROSS_HI) & (gb < fr.CROSS_LO)  # a disordered, b ordered
        cross_b = (gb >= fr.CROSS_HI) & (ga < fr.CROSS_LO)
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
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)


def _shade(ax, res, y0=None, y1=None):
    for r in res:
        ax.axvspan(r - 0.5, r + 0.5, color=SHADE, lw=0, zorder=0)


def _band_words(top) -> str:
    """What a grey band marks, in the changed factor's words: 'G ≥ 0.70 at one temperature,
    < 0.35 at the other' (fr.CROSS_HI / fr.CROSS_LO)."""
    factor = "temperature" if top.factor == "temperature" else "pH"
    return (f"G ≥ {fr.CROSS_HI:.2f} at one {factor}, "
            f"< {fr.CROSS_LO:.2f} at the other")  # fmt: skip


def _line_key(fig, top) -> None:
    """The key above the axes, after the panel letter (as the key of Fig. 4a). First line:
    a line sample in each chain's style and the value of the changed factor ("278 K", solid;
    "303 K", dashed). Second line (author review 23 Nov 2026): a grey patch in the shade of
    the bands and what they mark, so the grey is explained in the figure itself."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    xk, y = 5.0, KEY_Y / H
    for side in ("a", "b"):
        fig.add_artist(Line2D([xk / W, (xk + KEY_LEN) / W], [y, y], color=sp.INK,
                              transform=fig.transFigure, **LINE[side]))  # fmt: skip
        t = fig.text((xk + KEY_LEN + 1.2) / W, y, _value(top, side), ha="left",
                     va="center", fontsize=sp.FS_BODY)  # fmt: skip
        fig.canvas.draw()
        xk = t.get_window_extent().x1 / fig.dpi / sp.MM + 3.5
    # the grey band: a patch centred under the first line sample
    yb = KEY_Y - KEY_DY
    xb = 5.0 + KEY_LEN / 2 - BAND_W / 2
    fig.add_artist(Rectangle((xb / W, (yb - BAND_H / 2) / H), BAND_W / W, BAND_H / H,
                             transform=fig.transFigure, facecolor=SHADE, lw=0))  # fmt: skip
    fig.text((5.0 + KEY_LEN + 1.2) / W, yb / H, _band_words(top), ha="left", va="center",
             fontsize=sp.FS_BODY)  # fmt: skip


def draw(Pr: pd.DataFrame, P: pd.DataFrame, top):
    fig = sp.figure(W, H)
    x = Pr["residue"].to_numpy()
    n = len(x)
    ga, gb = Pr[f"g_{top.a}"].to_numpy(), Pr[f"g_{top.b}"].to_numpy()
    cross = x[Pr["crossing"].to_numpy()]

    # --- profiles -------------------------------------------------------------------
    ax = _ax(fig, *PROF)
    _shade(ax, cross)
    for yref in (fr.CROSS_LO, fr.CROSS_HI):
        ax.axhline(yref, color=REF, lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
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

    # --- k strips -------------------------------------------------------------------
    cmap = mpl.colormaps[sp.K_CMAP].copy()
    cmap.set_bad("white")
    norm = mpl.colors.Normalize(*sp.K_RANGE)
    for j, side in enumerate(("a", "b")):
        cid = top[side]
        y0 = K_TOP - (j + 1) * K_H - j * K_GAP
        axk = _ax(fig, PROF[0], y0, PROF[2], K_H, sharex=ax)
        k = Pr[f"k_{cid}"].to_numpy(float)[None, :]
        axk.imshow(np.ma.masked_invalid(k), cmap=cmap, norm=norm, aspect="auto",
                   extent=(0.5, n + 0.5, 0, 1), interpolation="nearest", zorder=1)  # fmt: skip
        axk.set_yticks([0.5])
        axk.set_yticklabels([_value(top, side)])
        axk.tick_params(axis="y", length=0)
        for s_ in axk.spines.values():
            s_.set_visible(False)
        if j == 0:
            axk.tick_params(axis="x", labelbottom=False, length=0)
        else:
            axk.set_xlabel("Residue")
            ticks = [1, *range(20, n + 1, 20)]
            axk.set_xticks(ticks)
    # k colour bar
    cax = _ax(fig, *CBAR)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=sp.K_CMAP), cax=cax,
                      orientation="horizontal", ticks=[1, 11, 21])  # fmt: skip
    cb.outline.set_visible(False)
    cax.tick_params(length=1.5, pad=1.0)
    cax.set_title("Shift count $\\mathit{k}$", fontsize=sp.FS_BODY, pad=2.0)

    # --- denominator: every qualifying pair ------------------------------------------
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

    sp.fig_label(fig, "c", 0.0, 0.0)
    return fig


def main(argv=None) -> None:
    sp.parse_args(sp.cli(__doc__), argv)
    D, P, top = select()
    Pr = profiles(D, top)
    out = sp.out_dir("source_data")
    out.mkdir(parents=True, exist_ok=True)
    Pr.to_csv(out / "fig4c_profiles.csv", index=False, float_format="%.4f")
    P.drop(columns=["sequence"]).to_csv(
        out / "fig4c_pairs.csv", index=False, float_format="%.4f"
    )
    pdf = sp.save(draw(Pr, P, top), "fig4c")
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

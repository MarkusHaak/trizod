"""Supplementary Fig. S20 and Fig. 3b -- three G-score cuts from one rule (ordered edge,
binary cut, disordered edge).

Every panel has G (or the cut-off t on G) on its x axis, scaled 0-1 alike, and the same
background: four zones bounded by the published cuts G_ORD / G_DIS / G_CONF of paper_config
(0.15 / 0.35 / 0.70 on 17 Nov 2026), shaded on one grey ramp, darker = more disordered:
ordered G < G_ORD (no shade), ambiguous, disordered G >= G_DIS (the binary call), confidently
disordered G >= G_CONF. A thin line marks each cut, and the x ticks sit at the cuts.

Panels
  a  Posterior P(disordered | G) at the reference-consensus prevalence pi, for each reference
     -- A, DisProt disorder against residues observed in X-ray structures; B, residues missing
     from every covering X-ray structure against observed ones; C, same-entry {1H}-15N hetNOE
     < 0.5 -- and for their consensus (band: 95 % interval). The y ticks are the rule's levels
     0.10 / 0.50 / 0.90; open circles, where the consensus crosses them (the estimated cuts).
  b  Bootstrap distribution of the three estimated cuts (share of replicates per 0.01 of G);
     above each, the estimate with its 95 % interval. Each interval holds the published cut.
  c  Agreement of the binary call G >= t between same-condition replicate entries (Cohen's
     kappa) over t: the calibration set (strict-tier unbound chains) and all unbound chains.
  d  G of the scored residues (density, log scale) of the calibration set and of all release
     chains; percentages, share of calibration-set residues per zone.
The key of a sits in its empty top-left corner on a white ground (23 Nov 2026, author review;
it was inside the disordered zone below the curves); zones and cut lines are lighter than
before, so the data carry the ink.
Curves: primary estimator (log LR interpolated between isotonic block midpoints). Bands and
intervals: 95 %, from 1,000 bootstrap resamples -- in a and b of sequence clusters, jointly
across references; in c of sequences (the replicate groups).

Fig. 3b (``fig3b_calibration.pdf``, :func:`draw_calibration`; since the dataset-first layout
of 8 Dec 2026): panel a alone, 52 x 52 mm, in the row of Fig. 3a (``fig2a_kpaired.py``, whose
height, axes top and height and x-title baseline it takes). To fit 52 mm it drops the zone
names and the in-axes key: the B letter sits inside the axes, a one-line key above the
axes names the consensus and the estimated cuts, and each estimated cut carries its 95 %
interval (the interval of panel b) as a horizontal bar. S20 itself is unchanged.

Panels dropped on 17 Nov 2026 (figure review): the likelihood-ratio panel -- at the stated
prevalence the posterior is a monotone transform of the LR (odds = pi / (1 - pi) * LR), so it
repeated panel a on another scale; its curves stay in the source data (S20a_*.csv).

Input: the output directory of scripts/validation/threshold_calibration/framework/compute.py
  $TRIZOD_THRESHOLD_FRAMEWORK_DIR  default the build of record's run (paper_config.framework_dir:
  data/interim/rebuild-2026-12-03b/calibration); a build selected by the TRIZOD_* variables
  must name its own run, or the script stops
The framework's paper values (results.json settings.paper_values) must equal the cuts of
paper_config (G_ORD, G_DIS, G_CONF); the script stops otherwise, so the figure never shows
other cuts than the text.

Run: uv run --extra figures --with pyarrow python scripts/figures/paper/supp_s20_threshold.py \
         --out-dir <draft>/Figures/paper
Outputs: <out-dir>/S20.pdf, fig3b_calibration.pdf and <out-dir>/suppfigs_d_data/S20*.csv.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_config as pc
import style_paper as sp
from fig2a_kpaired import (  # the row layout of Fig. 3a, beside Fig. 3b
    A_W,
    AX_H,
    AX_TOP,
    FIG_H,
    XLABEL_Y_MM,
)

W, H = sp.W_DOUBLE, 92.0  # mm
# References: one dark grey, told apart by line style and by the letter next to each curve.
# Since 2 Dec 2026 (dataviz review) no hue: blue is the TriZOD test set and bluish green the
# training set in every other figure. (letter: (line style, label))
REF_COLOR = sp.INK_SOFT
REF = {
    "A": ("-", "DisProt vs X-ray"),
    "B": ((0, (3.2, 1.6)), "missing in X-ray"),
    "C": ((0, (1.0, 1.1)), "hetNOE < 0.5"),
}
CONS = sp.INK
# 23 Nov 2026 (author review, "significantly improve"): lighter cut lines and zones, so the
# curves, bands and histograms carry the ink; the key of a moved to its empty top-left corner.
# Since 2 Dec 2026 the cut lines take the shared dotted style (sp.CUT_KW).
GRID = "#D0D0D0"  # hairline guides at the posterior levels
HIST = "#6B6B6B"  # bootstrap histograms
OTHER = "#8A8A8A"  # the comparison set of c and d (all unbound / all chains)
# Zones: one grey ramp, darker = more disordered (ordered = the white surface).
ZONES = (
    ("ordered", "#FFFFFF"),
    ("ambiguous", "#F5F5F5"),
    ("disordered", "#EBEBEB"),
    ("confidently\ndisordered", "#E0E0E0"),
)
LEVELS = ("0.10", "0.50", "0.90")
EDGE_KEYS = ("ordered_edge", "binary_cut", "disordered_edge")
# Fig. 3b: panel a alone, a 52-mm cell beside Fig. 3a (fig2a_kpaired.py), placed at 1:1
CAL_NAME, CAL_LETTER = "fig3b_calibration", "b"
CAL_W, CAL_H = A_W, FIG_H  # 52 x 52 mm
CAL_BOX = (12.0, AX_TOP, CAL_W - 12.0 - 2.0, AX_H)  # axes left, top, width, height (mm)
CAL_KEY_Y = 2.6  # mm from the top: the one-line key, beside the panel letter


def zone_edges(cuts) -> list:
    """The edges of the four zones on G: 0, the three cuts, 1."""
    return [0.0, *cuts, 1.0]


def shade(ax, cuts, line_top: float = 1.0) -> None:
    """The four zones as background bands and a thin line at each cut (up to
    ``line_top``, in axes fraction)."""
    e = zone_edges(cuts)
    for i, (_, col) in enumerate(ZONES):
        if col.upper() != "#FFFFFF":
            ax.axvspan(e[i], e[i + 1], color=col, lw=0, zorder=0)
    for v in cuts:
        ax.axvline(v, ymax=line_top, zorder=1, **sp.CUT_KW)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, *cuts, 1])
    ax.set_xticklabels(["0", *(f"{v:.2f}" for v in cuts), "1"])


def fmt2(v: float) -> str:
    """``v`` to two decimals."""
    return f"{v:.2f}"


def _panel_posterior(
    axa, fine: pd.DataFrame, cons: dict, pi: float, compact: bool = False
) -> None:
    """Panel a: posterior at the stated prevalence; the rule's levels are the y ticks.

    ``compact`` (Fig. 3b): no key in the axes (:func:`draw_calibration` draws one above),
    the B letter inside the axes, each estimated cut with its 95 % interval as a
    horizontal bar, and x tick labels (S20 shares its x axis with panel b)."""
    x = fine.G
    for lev in LEVELS:
        axa.axhline(float(lev), color=GRID, lw=0.5, zorder=1)
    for r, (ls, _) in REF.items():
        axa.plot(x, fine[f"post_{r}"], color=REF_COLOR, ls=ls, lw=0.9, zorder=3)
    axa.fill_between(
        x, fine.post_lo, fine.post_hi, color=CONS, alpha=0.12, lw=0, zorder=2
    )
    axa.plot(x, fine.post, color=CONS, lw=1.6, zorder=4)
    for lev in LEVELS:
        t = cons["cuts"][lev]["t"]
        if compact:  # the cut's 95 % interval (panel b of S20)
            lo, hi = cons["cuts"][lev]["CI"]
            axa.plot([lo, hi], [float(lev)] * 2, color=CONS, lw=0.9, zorder=5,
                     solid_capstyle="butt")  # fmt: skip
        axa.plot(t, float(lev), "o", ms=4.2, mfc="white", mec=CONS, mew=1.0, zorder=6)

    # letters on the curves where they part (B: its plateau; C: highest; A: lowest)
    def post_at(col: str, g: float) -> float:
        return float(np.interp(g, x, fine[col]))

    if compact:  # B under the end of its plateau, C above its own (clear of the cut)
        sp.direct_label(axa, 0.985, post_at("post_B", 0.985), "B", dx_mm=0,
                        dy_mm=-1.0, ha="right", va="top")  # fmt: skip
        sp.direct_label(axa, 0.385, post_at("post_C", 0.385), "C", dx_mm=0,
                        dy_mm=1.0, ha="left", va="bottom")  # fmt: skip
    else:
        sp.direct_label(axa, 1.0, post_at("post_B", 0.995), "B", dx_mm=0.8)
        sp.direct_label(
            axa, 0.43, post_at("post_C", 0.43), "C", dx_mm=-1.0, dy_mm=1.4, ha="right"
        )
    sp.direct_label(
        axa, 0.47, post_at("post_A", 0.47), "A", dx_mm=0.8, dy_mm=-1.6, va="top"
    )
    if compact:
        _posterior_axes(axa, pi)
        return
    # key in the empty top-left corner (no curve rises above P = 0.6 below G = 0.33), on a
    # white ground so the cut line at G_ORD does not run through its text
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    band = Patch(facecolor=CONS, alpha=0.12, lw=0)
    handles = [(band, Line2D([], [], color=CONS, lw=1.6))]
    labels = ["consensus of A–C"]
    for r, (ls, lab) in REF.items():
        handles.append(Line2D([], [], color=REF_COLOR, ls=ls, lw=0.9))
        labels.append(f"{r}\N{EN SPACE}{lab}")
    cut = Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=CONS, mew=1.0)
    handles.append(cut)
    labels.append("estimated cut")
    leg = axa.legend(
        handles,
        labels,
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        handlelength=1.3,
        handletextpad=0.45,
        labelspacing=0.3,
        borderaxespad=0.2,
        borderpad=0.3,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
    )
    leg.set_zorder(7)
    _posterior_axes(axa, pi)
    axa.tick_params(axis="x", labelbottom=False)


def _posterior_axes(axa, pi: float) -> None:
    """Panel a: the prevalence note and the y axis (the rule's levels as ticks)."""
    sp.direct_label(
        axa,
        0.985,
        0.03,
        f"prevalence $\\pi$ = {pi:.2f}",
        dx_mm=0,
        ha="right",
        va="bottom",
    )
    axa.set_ylim(0, 1)
    axa.set_yticks([0, 0.1, 0.5, 0.9, 1.0])
    axa.set_yticklabels(["0", "0.10", "0.50", "0.90", "1"])
    axa.set_ylabel("P(disordered | G)")


def draw_calibration(fine: pd.DataFrame, cons: dict, pi: float, cuts):
    """Fig. 3b: panel a alone (52 x 52 mm), in the row of Fig. 3a: the zones and cut
    lines, the posterior curves (:func:`_panel_posterior`, ``compact``), the x title on
    Fig. 3a's baseline and a one-line key above the axes."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    fig = sp.figure(CAL_W, CAL_H)
    left, top, w, h = CAL_BOX
    ax = sp.axes_mm(fig, left, top, w, h)
    shade(ax, cuts)
    _panel_posterior(ax, fine, cons, pi, compact=True)
    fig.text((left + w / 2) / CAL_W, XLABEL_Y_MM / CAL_H, "G-score", ha="center",
             va="bottom", fontsize=sp.FS_BODY)  # fmt: skip
    # key: the consensus (band and line) and an estimated cut with its interval
    y = 1 - CAL_KEY_Y / CAL_H
    x = 5.0  # mm, after the panel letter
    rnd = fig.canvas.get_renderer()
    for kind, label in (("cons", "consensus"), ("cut", "estimated cut")):
        if kind == "cons":
            fig.add_artist(Rectangle((x / CAL_W, y - 0.9 / CAL_H), 3.6 / CAL_W,
                                     1.8 / CAL_H, transform=fig.transFigure,
                                     facecolor=CONS, alpha=0.12, lw=0))  # fmt: skip
            fig.add_artist(Line2D([x / CAL_W, (x + 3.6) / CAL_W], [y, y], color=CONS,
                                  lw=1.6, transform=fig.transFigure))  # fmt: skip
        else:
            fig.add_artist(Line2D([x / CAL_W, (x + 3.6) / CAL_W], [y, y], color=CONS,
                                  lw=0.9, transform=fig.transFigure))  # fmt: skip
            fig.add_artist(Line2D([(x + 1.8) / CAL_W], [y], ls="", marker="o", ms=4.2,
                                  mfc="white", mec=CONS, mew=1.0,
                                  transform=fig.transFigure))  # fmt: skip
        t = fig.text((x + 4.6) / CAL_W, y, label, ha="left", va="center",
                     fontsize=sp.FS_BODY)  # fmt: skip
        fig.canvas.draw()
        x = t.get_window_extent(rnd).x1 / fig.dpi / sp.MM + 2.6
    sp.fig_label(fig, CAL_LETTER, 0.0, 0.0)
    return fig


def _panel_bootstrap(
    axb, boot: pd.DataFrame, est: str, cons: dict, B_YMAX: float, WHISK_Y: float
) -> None:
    """Panel b: bootstrap distribution of each estimated cut, with estimate and 95 %
    interval (at ``WHISK_Y`` % of replicates)."""
    bins = np.arange(0, 1.0001, 0.01)
    for lev, key in zip(LEVELS, EDGE_KEYS):
        v = boot[f"{key}_{est}"].dropna()
        h, _ = np.histogram(v, bins=bins)
        axb.stairs(100 * h / len(boot), bins, fill=True, color=HIST, lw=0, zorder=3)
        c = cons["cuts"][lev]
        lo, hi = c["CI"]
        axb.plot([lo, hi], [WHISK_Y, WHISK_Y], color=CONS, lw=0.9, zorder=5)
        axb.plot(c["t"], WHISK_Y, "o", ms=4.2, mfc="white", mec=CONS, mew=1.0, zorder=6)
        sp.direct_label(
            axb,
            c["t"],
            WHISK_Y,
            fmt2(c["t"]),
            dx_mm=0,
            dy_mm=1.3,
            va="bottom",
            ha="center",
        )
    axb.set_ylim(0, B_YMAX)
    axb.set_yticks([0, 10])
    axb.set_ylabel("Bootstrap\nresamples (%)")
    axb.set_xlabel("G-score")


def _panel_kappa(axc, kap: pd.DataFrame, R: dict, cuts) -> None:
    """Panel c: replicate agreement (kappa) of the binary call G >= t over t."""
    for setname, col, lw, alpha in (
        ("all_unbound_chains", OTHER, 0.9, 0.16),
        ("analysis_set", CONS, 1.3, 0.16),
    ):
        k = kap[kap.set == setname]
        axc.fill_between(k.t, k.lo, k.hi, color=col, alpha=alpha, lw=0, zorder=2)
        axc.plot(k.t, k.kappa, color=col, lw=lw, zorder=3)
    kb = R["replicates"]["analysis_set"]["paper_values"]["kappa_binary"][0]
    axc.plot(cuts[1], kb, "o", ms=3.6, color=CONS, mec="white", mew=0.6, zorder=6)
    sp.direct_label(
        axc,
        cuts[1],
        kb,
        f"$\\kappa$ = {kb:.2f}",
        dx_mm=0.9,
        dy_mm=1.2,
        ha="left",
        va="bottom",
    )
    # direct labels, clear of the cut lines: the calibration set above its band right of
    # the disordered edge, all unbound below its band
    k_cal = kap[kap.set == "analysis_set"]
    k_all = kap[kap.set == "all_unbound_chains"]
    right = (k_cal.t > cuts[2]) & (k_cal.t <= 0.985)
    sp.direct_label(
        axc,
        0.985,
        float(k_cal.hi[right].max()),
        "calibration\nset",
        dx_mm=0,
        dy_mm=0.5,
        ha="right",
        va="bottom",
        linespacing=1.0,
    )
    t_lo = 0.53
    sp.direct_label(
        axc,
        t_lo,
        float(np.interp(t_lo, k_all.t, k_all.lo)),
        "all unbound",
        dx_mm=0,
        dy_mm=-1.2,
        ha="center",
        va="top",
    )
    axc.set_ylim(0.4, 1.04)
    axc.set_yticks([0.4, 0.6, 0.8, 1.0])
    axc.set_ylabel("Replicate agreement ($\\kappa$)")
    axc.set_xlabel("Cut-off $t$ (disordered if $G \\geq t$)")


def _panel_g_distribution(axd, gh: pd.DataFrame, zs: pd.DataFrame, e: list) -> None:
    """Panel d: G distribution of the scored residues, share per zone."""
    width = 0.01
    for col_name, col, lw in (
        ("tier_unfiltered+", OTHER, 0.8),
        ("analysis_set", CONS, 1.0),
    ):
        dens = gh[col_name] / (gh[col_name].sum() * width)
        axd.step(
            np.r_[gh.G_lo, 1.0],
            np.r_[dens, dens.iloc[-1]],
            where="post",
            color=col,
            lw=lw,
            zorder=3,
        )
    z = zs[(zs.set == "analysis_set") & (zs.cuts_from == "paper_values")].iloc[0]
    shares = (
        z.ordered,
        1 - z.ordered - z.binary_disordered,
        z.binary_disordered - z.disordered,
        z.disordered,
    )
    for i, s in enumerate(shares):
        axd.text(
            (e[i] + e[i + 1]) / 2,
            0.04,
            f"{100 * s:.0f}%",
            transform=axd.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=sp.FS_BODY,
        )
    # direct labels: all chains above its high-G bump, the calibration set below its trough
    dens_all = gh["tier_unfiltered+"] / (gh["tier_unfiltered+"].sum() * width)
    dens_cal = gh["analysis_set"] / (gh["analysis_set"].sum() * width)
    sp.direct_label(
        axd,
        0.985,
        float(dens_all[gh.G_lo > 0.8].max()),
        "all chains",
        dx_mm=0,
        dy_mm=0.8,
        ha="right",
        va="bottom",
    )
    sp.direct_label(
        axd,
        0.525,
        float(dens_cal[(gh.G_lo > 0.35) & (gh.G_lo < 0.7)].min()),
        "calibration set",
        dx_mm=0,
        dy_mm=-0.8,
        ha="center",
        va="top",
    )
    axd.set_yscale("log")
    axd.set_ylim(0.005, 30)
    axd.set_ylabel("Residues (density)")
    axd.set_xlabel("G-score")


def main() -> None:
    """Read the framework run, check its cuts, draw S20 and copy its source data."""
    sp.parse_args(sp.cli(__doc__))
    FW = pc.framework_dir()  # the build's threshold framework run
    R = json.loads((FW / "results.json").read_text())
    fine = pd.read_csv(FW / "curves_fine.csv")
    boot = pd.read_csv(FW / "boot_thresholds.csv")
    gh = pd.read_csv(FW / "g_histogram.csv")
    kap = pd.read_csv(FW / "replicate_kappa_curve.csv")
    zs = pd.read_csv(FW / "zone_shares.csv")
    C = R["calibration"]
    est = C["primary_estimator"]
    cons = C["estimators"][est]["consensus"]
    pi = cons["pi"][0]
    paper = [float(x) for x in R["settings"]["paper_values"]]
    cuts = (pc.G_ORD, pc.G_DIS, pc.G_CONF)
    if not np.allclose(paper, cuts):
        raise SystemExit(
            f"framework paper values {paper} != paper_config cuts {list(cuts)}: rerun "
            f"framework/compute.py with the paper_config cuts ({FW})"
        )

    fig = sp.figure(W, H)
    # left column: a (posterior) over b (bootstrap strip), sharing the G axis;
    # right column: c (replicate kappa) over d (G distribution)
    LX, LW = 13.0, 82.0
    RX, RW = 112.0, 46.5
    TOP = 9.5
    axa = sp.axes_mm(fig, LX, TOP, LW, 50.0)
    axb = sp.axes_mm(fig, LX, TOP + 52.5, LW, 21.0)
    axc = sp.axes_mm(fig, RX, TOP, RW, 29.5)
    axd = sp.axes_mm(fig, RX, TOP + 44.0, RW, 29.5)
    # b: the cut lines stop at the interval row, so they meet the intervals but not
    # the estimate printed above each
    B_YMAX, WHISK_Y = 21.0, 15.5  # % of replicates
    for ax in (axa, axb, axc, axd):
        shade(ax, cuts, line_top=(WHISK_Y + 0.5) / B_YMAX if ax is axb else 1.0)

    # zone names above a (the shading is the same in every panel)
    e = zone_edges(cuts)
    for i, (name, _) in enumerate(ZONES):
        axa.text(
            (e[i] + e[i + 1]) / 2,
            1.015,
            name,
            transform=axa.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=sp.FS_BODY,
            linespacing=1.0,
            clip_on=False,
        )

    _panel_posterior(axa, fine, cons, pi)
    _panel_bootstrap(axb, boot, est, cons, B_YMAX, WHISK_Y)
    _panel_kappa(axc, kap, R, cuts)
    _panel_g_distribution(axd, gh, zs, e)

    sp.fig_label(fig, "a", 0.5, 1.0)
    sp.fig_label(fig, "b", 0.5, TOP + 52.5 - 1.0)
    sp.fig_label(fig, "c", RX - 13.0, 1.0)
    sp.fig_label(fig, "d", RX - 13.0, TOP + 44.0 - 3.0)

    out = sp.save(fig, "S20")
    out_cal = sp.save(draw_calibration(fine, cons, pi, cuts), CAL_NAME)
    data_dir = sp.out_dir("suppfigs_d_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    for src, name in (
        ("curves_fine.csv", "S20a_posterior_lr_curves.csv"),
        ("boot_thresholds.csv", "S20b_boot_thresholds.csv"),
        ("replicate_kappa_curve.csv", "S20c_replicate_kappa.csv"),
        ("g_histogram.csv", "S20d_g_histogram.csv"),
        ("zone_shares.csv", "S20d_zone_shares.csv"),
    ):
        shutil.copyfile(FW / src, data_dir / name)
    print(out)
    print(out_cal)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Supplementary figure (draft): TriZOD against rBMRB (Zhao et al. 2026).

Panels (160 mm text width, the style of scripts/figures/paper/, e.g. fig2b_panav.py):

a  TriZOD chains by their relation to rBMRB: on a released (v2) rBMRB list,
   on an rBMRB list that rBMRB's own PANAV/LACS step dropped, or outside rBMRB with the
   first rBMRB filter that excludes the chain (rBMRB filter order). Right-hand numbers:
   share of the group's scored residues with G >= 0.35.
b  15N LACS offset difference per released list, rBMRB - TriZOD (TriZOD sign), on lists
   where rBMRB's N offset is nonzero: as published (TriZOD's ordN.m table) and with
   TriZOD's LACS re-run on rBMRB's input with makeshift's Gly-anchored N table.
c  Per-residue |dG| when TriZOD's offsets are replaced by rBMRB's (complementary CDF):
   rBMRB LACS or PANAV offsets alone (hybrid), or followed by TriZOD's POTENCI residual
   stage; no re-referencing at all for scale. Every curve is drawn on the same chains:
   those with both an rBMRB LACS and an rBMRB PANAV record (n in the legend title).
d  LACS offset, rBMRB (makeshift 0.2.0) vs TriZOD (ord.m/ordN.m port), released lists
   matched to TriZOD, per nucleus. r inside the window (all lists in parentheses).
   Lists where either side fitted no offset are left out (rbmrb_common.tz_lacs_fitted).
e  Negated rBMRB PANAV (makeshift) correction vs TriZOD total offset (LACS + residual),
   all matched rBMRB PANAV lists, per nucleus (the comparison of Supplementary Fig. S18
   with makeshift's PANAV in place of panav.jar).

Inputs: $RBMRB_OUT/{coverage/chain_coverage.parquet,
lacs/pairs.parquet, panav/lists_panav.parquet, corrected/scores.npz} (paths and
release: rbmrb_common.py).
Run (code worktree root):
    uv run --extra figures --with pyarrow --with scipy python scripts/rbmrb/fig_rbmrb_comparison.py
Outputs: $RBMRB_OUT/fig_rbmrb_comparison.{pdf,png} and
fig_rbmrb_comparison_stats.json (every number drawn).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rbmrb_common import ALL_FILTERS, tz_lacs_fitted
from rbmrb_common import BASE as B

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures" / "paper"))
import style_paper as sp

NAME = "fig_rbmrb_comparison"
ATOMS = ["CA", "CB", "C", "N"]
LIMS = {"CA": 4.0, "CB": 4.0, "C": 4.0, "N": 6.0}
NUC = {"CA": "Cα", "CB": "Cβ", "C": "C′", "N": "N"}
INK, POINT = "#1A1A1A", "#4D4D4D"
# LACS in the paper's LACS sky blue (Supplementary Figs. 1, 4), PANAV in ink: blue and
# vermillion mean the TriZOD and CheZOD117 test sets everywhere else (dataviz review 2026-12)
C_LACS, C_PANAV, C_RAW = sp.CAT["lacs"], sp.INK, "0.55"

FIG_W, FIG_H = sp.W_DOUBLE, 128.0
TOP_Y, TOP_H = 6.0, 30.0
SC_LEFT, SC_SIZE, SC_GAP = 12.0, 27.0, 10.0
ROW_D, ROW_E = 51.0, 92.0
STATS: dict = {}


def _axes(fig, left, top, w, h):
    """An axes placed in mm from the figure's top left corner."""
    return fig.add_axes([left / FIG_W, 1 - (top + h) / FIG_H, w / FIG_W, h / FIG_H])


def pearson(x, y) -> float:
    """Pearson r over the finite pairs."""
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])


# ------------------------------------------------------------------------------ a
GROUPS = [
    ("On released rBMRB list", ["in_rbmrb_v2"]),
    (
        "On rBMRB list, dropped by\nits PANAV/LACS step",
        [
            "in_rbmrb_noref_lacs_dropped",
            "in_rbmrb_noref_panav_dropped",
            "in_rbmrb_noref_both_dropped",
        ],
    ),
    ("Released after rBMRB dump", ["after_dump"]),
    ("Second entity (bound)", ["multi_entity"]),
    ("Modified or non-standard\nresidue", ["modified_residue", "nonstd_sequence"]),
    (
        "pH or temperature outside\nor missing",
        ["ph_out", "ph_missing", "temp_out", "temp_missing"],
    ),
]
# every screening filter no group above names (rbmrb_common.ALL_FILTERS), so a new filter
# lands here; the check in panel_a then catches only a category that is no filter at all
GROUPS.append(
    (
        "Other filters",
        [f for f in ALL_FILTERS if all(f not in cats for _, cats in GROUPS)],
    )
)


def panel_a(fig):
    """TriZOD chains per coverage group (GROUPS) with each group's disordered share."""
    C = pd.read_parquet(B / "coverage/chain_coverage.parquet")
    assert sum(len(C[C.coverage.isin(g)]) for _, g in GROUPS) == len(C)
    ax = _axes(fig, 33.0, TOP_Y, 16.0, TOP_H)
    yy = np.arange(len(GROUPS))[::-1]
    out = []
    for yi, (lab, cats) in zip(yy, GROUPS):
        g = C[C.coverage.isin(cats)]
        n_sc = int(g.n_sc.sum())
        # a group without scored residues on this release has no fraction (no 0/0)
        n, dis = len(g), (g.n_dis.sum() / n_sc if n_sc else np.nan)
        out.append(
            {
                "group": lab.replace("\n", " "),
                "chains": int(n),
                "frac_dis": round(float(dis), 4) if n_sc else None,
            }
        )
        col = "0.30" if yi >= len(GROUPS) - 2 else "0.65"
        ax.barh(yi, n / 1000, height=0.66, color=col, lw=0)
        if n >= 3000:  # long bars: count inside, white on dark grey, ink on light grey
            ax.text(
                n / 1000 - 0.15,
                yi,
                f"{n:,}",
                va="center",
                ha="right",
                fontsize=sp.FS_SMALL,
                color="white" if col == "0.30" else INK,
            )
        else:
            ax.text(
                n / 1000 + 0.15,
                yi,
                f"{n:,}",
                va="center",
                ha="left",
                fontsize=sp.FS_SMALL,
            )
        if n_sc:
            ax.text(
                8.6,
                yi,
                f"{100 * dis:.0f}%",
                va="center",
                ha="right",
                fontsize=sp.FS_SMALL,
            )
    ax.set_yticks(
        yy, [lab for lab, _ in GROUPS], fontsize=sp.FS_SMALL, linespacing=0.95
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 8.6)
    ax.set_xticks([0, 3, 6])
    ax.set_ylim(-0.6, len(GROUPS) - 0.4)
    ax.set_xlabel("TriZOD chains (thousands)")
    ax.text(
        8.6,
        len(GROUPS) - 0.35,
        "G ≥ 0.35",
        ha="right",
        va="bottom",
        fontsize=sp.FS_SMALL,
    )
    STATS["a_groups"] = out
    STATS["a_total_chains"] = int(len(C))


# ------------------------------------------------------------------------------ b
def panel_b(fig):
    """Histogram of the N LACS offset difference rBMRB - TriZOD, as published and with
    the N table swapped."""
    P = pd.read_parquet(B / "lacs/pairs.parquet")
    v = P[(P.match_status == "matched") & P.in_lacs_v2 & P.rb_N.notna() & (P.rb_N != 0)]
    d1 = (v.rb_N - tz_lacs_fitted(v, "N")).dropna().to_numpy()
    d2 = (v.rb_N - v.tzr_msb_N).dropna().to_numpy()
    ax = _axes(fig, 66.0, TOP_Y, 36.0, TOP_H)
    bins = np.arange(-2.0, 1.21, 0.05)
    for d, col, lab in [(d1, INK, "TriZOD N table"), (d2, C_LACS, "rBMRB N table")]:
        ax.hist(
            np.clip(d, bins[0], bins[-1]),
            bins=bins,
            histtype="step",
            color=col,
            lw=0.8,
            label=f"{lab}, median {np.median(d):+.2f}".replace("-", "\u2212"),
        )
        ax.axvline(np.median(d), ymax=0.7, color=col, lw=0.5, ls=(0, (2, 1.5)))
    # zero line below the legend, as the median lines (it ran through the legend text)
    ax.axvline(0, ymax=0.7, color="0.8", lw=0.4, zorder=0)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
    ax.set_xticks([-2, -1, 0, 1])
    ax.set_xlabel("N offset, rBMRB − TriZOD (ppm)")
    ax.set_ylabel("Shift lists")
    ax.legend(
        loc="upper right",
        fontsize=sp.FS_SMALL,
        handlelength=1.0,
        borderaxespad=0.1,
        labelspacing=0.3,
        frameon=False,
    )
    STATS["b"] = {
        "n_lists": int(len(d1)),
        "median_published": round(float(np.median(d1)), 3),
        "n_lists_swap": int(len(d2)),
        "median_table_swapped": round(float(np.median(d2)), 3),
    }


# ------------------------------------------------------------------------------ c
SCEN = [
    ("lacs_hyb", C_LACS, "-", "LACS"),
    ("lacs_pot", C_LACS, (0, (2.5, 1.5)), "LACS + residual"),
    ("panav_hyb", C_PANAV, "-", "PANAV"),
    ("panav_pot", C_PANAV, (0, (2.5, 1.5)), "PANAV + residual"),
    ("raw_none", C_RAW, ":", "None"),
]


def panel_c(fig):
    """Complementary CDF of |dG| per scenario against ctrl_tz (TriZOD's offsets), on
    the chains that have every scenario."""
    with np.load(B / "corrected/scores.npz") as z:
        lens, starts = z["lens"], z["starts"]
        g0 = z["G_ctrl_tz"]
        ax = _axes(fig, 117.0, TOP_Y, 40.0, TOP_H)
        xs = np.logspace(-3, 0, 200)
        st = {}
        # like for like: every curve on the chains that have every scenario (both an rBMRB
        # LACS and an rBMRB PANAV record)
        have = z["HAVE_ctrl_tz"].copy()
        for s, *_ in SCEN:
            have &= z[f"HAVE_{s}"]
        sel = np.zeros(len(g0), bool)
        for h, a, n in zip(have, starts, lens):
            if h:
                sel[a : a + n] = True
        for s, col, ls, lab in SCEN:
            g1 = z[f"G_{s}"]
            m = sel & np.isfinite(g0) & np.isfinite(g1)
            d = np.abs(g1[m] - g0[m])
            sv = np.array([(d > x).mean() for x in xs])
            ax.plot(xs, 100 * sv, color=col, ls=ls, lw=0.9, label=lab)
            st[s] = {
                "n_chains": int(have.sum()),
                "n_res": int(m.sum()),
                "median_absdG": round(float(np.median(d)), 4),
                "frac_gt_0.1": round(float((d > 0.1).mean()), 4),
                "frac_cross_0.35": round(
                    float(((g0[m] >= 0.35) != (g1[m] >= 0.35)).mean()), 4
                ),
            }
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xlabel("|ΔG| against TriZOD's offsets")
        ax.set_ylabel("Residues above (%)")
        ax.legend(
            loc="upper right",
            title=f"rBMRB offsets ({int(have.sum()):,} chains)",
            title_fontsize=sp.FS_SMALL,
            fontsize=sp.FS_SMALL,
            handlelength=1.6,
            borderaxespad=0.1,
            labelspacing=0.25,
            frameon=False,
        )
        STATS["c"] = st
        STATS["c_common_chains"] = int(have.sum())


# ------------------------------------------------------------------------------ d, e
def scatter_row(fig, top, xs, ys, xlabel, ylabel, key):
    """One row of four per-nucleus scatter panels (``xs``, ``ys``: {atom: array}, ppm);
    points outside LIMS are drawn as open circles on the frame."""
    st = {}
    for j, a in enumerate(ATOMS):
        ax = _axes(fig, SC_LEFT + j * (SC_SIZE + SC_GAP), top, SC_SIZE, SC_SIZE)
        x, y = xs[a], ys[a]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        L = LIMS[a]
        out = (np.abs(x) > L) | (np.abs(y) > L)
        ax.axhline(0, color="0.88", lw=0.4, zorder=0)
        ax.axvline(0, color="0.88", lw=0.4, zorder=0)
        ax.plot([-L, L], [-L, L], color="0.6", lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.scatter(
            x[~out],
            y[~out],
            s=1.0,
            lw=0,
            color=POINT,
            alpha=0.3,
            zorder=2,
            rasterized=True,
        )
        ax.scatter(
            np.clip(x[out], -L, L),
            np.clip(y[out], -L, L),
            s=6,
            marker="o",
            facecolors="none",
            edgecolors=INK,
            lw=0.5,
            zorder=3,
            clip_on=False,
        )
        ax.set_xlim(-L * 1.05, L * 1.05)
        ax.set_ylim(-L * 1.05, L * 1.05)
        ax.set_aspect("equal")
        t = np.arange(-L, L + 0.1, 4 if L <= 4 else 6)
        lab = [f"{v:g}".replace("-", "\u2212") for v in t]  # a real minus sign
        ax.set_xticks(t, lab)
        ax.set_yticks(t, lab)
        ax.set_title(NUC[a], loc="left", fontsize=sp.FS_BODY, fontweight="bold", pad=2)
        rw, ra = pearson(x[~out], y[~out]), pearson(x, y)
        med = float(np.median(y - x))
        ax.text(
            0.04,
            0.96,
            f"r = {rw:.2f}\n({ra:.2f})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=sp.FS_TICK,
            linespacing=1.1,
        )
        ax.text(
            0.97,
            0.04,
            f"n = {len(x):,}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=sp.FS_SMALL,
            color="0.35",
        )
        if j == 0:
            ax.set_ylabel(ylabel)
        st[a] = {
            "n": int(len(x)),
            "n_outside": int(out.sum()),
            "r_window": round(rw, 4),
            "r_all": round(ra, 4),
            "median_y_minus_x": round(med, 4),
        }
    xc = (SC_LEFT + (4 * SC_SIZE + 3 * SC_GAP) / 2) / FIG_W
    fig.text(
        xc,
        1 - (top + SC_SIZE + 6.2) / FIG_H,
        xlabel,
        ha="center",
        va="bottom",
        fontsize=sp.FS_BODY,
    )
    STATS[key] = st


def panels_de(fig):
    """d: LACS offsets, rBMRB vs TriZOD; e: rBMRB PANAV vs TriZOD total offsets."""
    P = pd.read_parquet(B / "lacs/pairs.parquet")
    v = P[(P.match_status == "matched") & P.in_lacs_v2]
    scatter_row(
        fig,
        ROW_D,
        {a: v[f"rb_{a}"].to_numpy(float) for a in ATOMS},
        {a: tz_lacs_fitted(v, a).to_numpy(float) for a in ATOMS},
        "−rBMRB LACS correction (ppm)",
        "TriZOD LACS\noffset (ppm)",
        "d_lacs_v2_matched",
    )
    Q = pd.read_parquet(B / "panav/lists_panav.parquet")
    q = Q[Q.match_status == "matched"]
    scatter_row(
        fig,
        ROW_E,
        {a: -q[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float) for a in ATOMS},
        {a: q[f"tz_total_off_{a}_ppm"].to_numpy(float) for a in ATOMS},
        "−rBMRB PANAV correction (ppm)",
        "TriZOD total\noffset (ppm)",
        "e_panav_v1_matched",
    )


def main() -> None:
    fig = sp.figure(FIG_W, FIG_H)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panels_de(fig)
    for letter, x, y in [
        ("a", 0.0, 0.0),
        ("b", 55.0, 0.0),
        ("c", 104.5, 0.0),
        ("d", 0.0, ROW_D - 5.5),
        ("e", 0.0, ROW_E - 5.5),
    ]:
        sp.fig_label(fig, letter, x, y)
    n = sp.enforce_min_text(fig)
    if n:
        print(f"{n} text edit(s) to reach the {sp.FS_SMALL} pt floor", file=sys.stderr)
    meta = {"Creator": "scripts/rbmrb/fig_rbmrb_comparison.py", "CreationDate": None}
    fig.savefig(B / f"{NAME}.pdf", metadata=meta)
    fig.savefig(B / f"{NAME}.png", dpi=300)
    (B / f"{NAME}_stats.json").write_text(json.dumps(STATS, indent=1))
    print(json.dumps(STATS, indent=1))


if __name__ == "__main__":
    main()

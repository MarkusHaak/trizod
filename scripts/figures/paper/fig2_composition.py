#!/usr/bin/env python3
"""Figs. 1b, 2b, 2c and 2d -- conditions, shifts, sample properties, repeated measurements.

The four panels of the old Fig. 2 (until 8 Dec 2026 one 160 mm figure of 2 x 2 panels,
letters a-d). Each panel is written alone and placed at 1:1 (``PANELS``, keyed by the old
letter):

  old a  ->  Fig. 1b, ``fig1b_conditions.pdf``  (60 x 54 mm)
  old c  ->  Fig. 2b, ``fig2b_shifts.pdf``      (45 x 57 mm, beside Fig. 2a, fig1b_record.py)
  old b  ->  Fig. 2c, ``fig2c_properties.pdf``  (80 x 45 mm)
  old d  ->  Fig. 2d, ``fig2d_repeats.pdf``     (78 x 45 mm, beside Fig. 2c)

10 Dec 2026 (results-story redesign, author decision): Fig. 2 runs a record (Fig. 2a),
b shifts, c sample properties, d repeats, the order in which R1 cites them; every Fig. 2
panel has a statement title beside its letter (``style_paper.panel_title``); the widths
follow the approved mock (row 1: 112 + 45 mm, row 2: 80 + 78 mm; about 106 mm tall in
all). Fig. 2b was ``fig2d_shifts.pdf`` (78 x 52 mm) and Fig. 2d ``fig2b_repeats.pdf``
(52 x 73 mm) from 8 to 10 Dec 2026; the old 2 x 2 figure ``fig2_composition.pdf`` is no
longer written (no draft placed it, and its panels b-d are gone). Fig. 1b is unchanged.

Every count is a chain of the release (``trizod_dataset.parquet``, all 17,466 chains = the
unfiltered tier) unless a panel says otherwise; tier membership comes from the bundle's
per-tier ``scores.json`` (cumulative: unfiltered > tolerant > moderate > strict).

Panels (letters of the old figure)
  a  pH against temperature of every chain whose own condition list deposits both, as a
     grey hexagon density (log colour scale, chains per hexagon), with the condition
     windows of the tolerant, moderate and strict tiers (``filter_defaults``; the
     unfiltered tier has none) as nested outlines. Chains without a deposited pH or
     temperature hold a default in the release (pH 7.0, 298 K); the caption counts them.
  b  (Fig. 2c) Share of each tier's chains with each sample property, as a table: one row
     per property, one column per tier (a strip of the tier colour above each column),
     the share printed in every cell and shaded by it (grey, log scale). Since 13 Nov 2026
     (TS: which marker belongs to which annotation was hard to see in the dot plot).
     10 Dec 2026: rows in the order in which the zero cells form a staircase toward
     strict (``ANNOT_ROWS``; the script warns when the data break it), "Second molecule"
     renamed "Bound", the release's count column and the "No ionic strength" row dropped
     (a missing value, not a sample property; R1 gives its counts; still in the Source
     Data).
  c  (Fig. 2b) The released shifts (``trizod_shifts.parquet``) per atom type, as
     horizontal bars in millions: the seven atom types the G-score uses (``is_backbone``
     rows: H, Hα (HA, HA2, HA3), Hβ (HB, HB1-3), Cα, Cβ, C′, N; filled), in the row order
     of Fig. 2a, and all other atoms of each nucleus ("other H", "other C", "other N";
     open). The title gives the total from the data. Since 13 Nov 2026 (TS: the caption
     named seven types, the old bars showed three nuclei); 10 Dec 2026: no value labels,
     no isotope group labels, no key.
  d  (Fig. 2d) Repeated measurements: chains by the number of BMRB entries that measured
     their exact sequence (all chains, bound ones included; ``release_stats``), as plain
     bars in the bins of ``REPEAT_BINS`` (1, 2, 3-5, 6-10, 11 to the maximum), with one
     bracket over the bins of two or more entries and their chain count and share
     (``repeat_stats()['n_chains_multi_entry']``). 10 Dec 2026: replaces the log-log dots
     of sequences, the protein names and the counts written beside them.

"Deposited" follows the pipeline: the paper's one definition,
``paper_raw_scan.chain_deposited`` (the chain's own condition rows read with
``trizod.bmrb.bmrb.SampleConditions``, so a unit inside the value, '298K', a decimal comma,
'293,15', or a range, '298-303', counts as deposited, as in the release). ``s4.load`` sets
``<cond>_deposited`` with it, and :func:`deposited_flags` turns that into
``<cond>_imputed``: a chain counts as imputed exactly when the release holds a default. The
same definition feeds Supplementary Fig. S4, the condition comparison of Fig. 4a and the
``\\n*NotDeposited*`` macros.

Run:  uv run --extra figures --with pyarrow python scripts/figures/paper/fig2_composition.py \
          --out-dir <draft>/Figures/paper [--refresh]
Outputs: <out-dir>/fig1b_conditions.pdf, fig2b_shifts.pdf, fig2c_properties.pdf,
fig2d_repeats.pdf; <out-dir>/source_data/fig2{a,b,c,d}*.csv, which keep the names of the
old panel letters (fig2b_annotations.csv: Fig. 2c; fig2c_atom_types.csv, plotted, and
fig2c_shifts.csv, totals per nucleus: Fig. 2b; fig2d_repeats.csv, the histogram per number
of entries, and fig2d_top_sequences.csv: Fig. 2d), fig2_summary.json (with the chains per
bin of Fig. 2d, ``d_repeat_bins``).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import paper_raw_scan as rs  # noqa: E402
import release_stats as rst  # noqa: E402
import style_paper as sp  # noqa: E402
import supp_s4_conditions as s4  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

TIERS = sp.TIERS
DATA_SUBDIR = "source_data"  # under --out-dir
COND = ("ph", "temperature", "ionic_strength")

# panel a: axis ranges (cover every deposited value: pH 1.0-11.1, 252-373 K)
T_LIM = (248.0, 377.0)
PH_LIM = (0.3, 13.4)  # head-room above pH 12 for the window labels

# panel b rows (Fig. 2c): (key, label), in the order in which the zero cells form a
# staircase toward strict (10 Dec 2026, results-story redesign; by the release share until
# then); "Bound" was "Second molecule" until 10 Dec 2026, as the text calls it
ANNOT_ROWS = [
    ("is_bound", "Bound"),
    ("homo", "Homo-oligomer"),
    ("nonnative", "Non-native state"),
    ("cosolvent_evidence", "Cosolvent"),  # as Fig. 4d
    ("membrane", "Membrane mimetic"),
    ("solid", "Solid sample"),
]
# a missing value, not a sample property: in the Source Data, not in the panel since
# 10 Dec 2026 (R1 gives its counts)
MISSING_ROWS = [("no_ionic", "No ionic strength")]

# grey density in four steps of ~15 L* (10 Dec 2026, author review ME-108: the continuous
# log scale made 10 and 100 chains look alike); the lightest, #b5b5b5, is 2.05:1 on white,
# so a one-chain hexagon stays visible, and the darkest still shows the strict outline
DENSITY_STEPS = (1, 10, 100, 1000)  # lower bounds of the classes
DENSITY_COLORS = ("#B5B5B5", "#8C8C8C", "#686868", "#444444")
DENSITY_LABELS = ("1–9", "10–99", "100–999", "≥1,000")
DENSITY_CMAP = mcolors.ListedColormap(DENSITY_COLORS, name="density")
# tier windows of panel a: thin outlines (they hid the hexagons along their edges at 1.7 pt
# with a white halo), the strict window inset so it no longer covers moderate's left edge
# (both start at 273 K)
FRAME_LW = 0.8
FRAME_INSET = {"tolerant": 0.0, "moderate": 0.0, "strict": 0.55}  # mm
# panel a's default plot bottom (mm below the panel top), from the 2 x 2 figure of 52-mm
# rows (written until 10 Dec 2026)
AX_BOTTOM = 42.0
HALO = [pe.withStroke(linewidth=1.8, foreground="white")]
# panel a: the density's plot area (width, height in mm) and its left edge in the panel.
# Fig. 1b keeps the aspect (3:4), so the hexagon grid, and the chains per hexagon, are the
# same as in the 2 x 2 figure.
A_MAIN, A_LEFT = (44.0, 33.0), 10.0


@dataclass(frozen=True)
class Panel:
    """One panel written alone: file name, letter, size (width, height in mm) and the
    keyword arguments of its ``draw_*`` function (``layout``)."""

    name: str
    letter: str
    size: tuple[float, float]
    layout: dict = field(default_factory=dict)


# The dataset-first layout (8 Dec 2026): each old panel as its own PDF (``PANELS``, keyed by
# the old letter).
# Fig. 1b shares its row with Fig. 1c (fig3a_reliability.py, 78 x 55 mm, whose axes end
# 9.5 mm above the lower edge), so the density ends there too; it is 47 mm wide at A_MAIN's
# aspect.
F1B_H = sp.FIG1_ROW_H  # 55 mm until 9 Dec 2026 (Fig. 1 then had two panels per row)
# the density keeps A_MAIN's aspect, so the hexagons bin the chains as in the 2 x 2 figure
# 47 mm wide until 9 Dec 2026, 36 mm until 10 Dec 2026 (its colour bar then took 12 mm)
# now as tall as the plots of c and d, at A_MAIN's aspect
F1B_MAIN = (
    (sp.FIG1_AX_BOTTOM - sp.FIG1_AX_TOP) * A_MAIN[0] / A_MAIN[1],
    sp.FIG1_AX_BOTTOM - sp.FIG1_AX_TOP,
)
F1B_AX_BOTTOM = sp.FIG1_AX_BOTTOM  # mm from the top
# Fig. 2 (results-story redesign, 10 Dec 2026; widths from the approved mock): row 1 holds
# Fig. 2a (fig1b_record.py, 112 x 57 mm) and 2b, row 2 holds 2c (80 mm) and 2d (78 mm).
# Axes are (left, top, width, height) in mm from the panel's top-left corner.
F2_ROW1_H, F2_ROW2_H = 57.0, 45.0
# Fig. 2b: its x axis on the residue axis of Fig. 2a (fig1b_record.AXIS_BOTTOM, 50 mm)
F2B_W = 45.0
F2B_AX = (11.5, 7.5, F2B_W - 11.5 - 2.5, 50.0 - 7.5)
# Fig. 2b's title, filled with the total in millions
F2B_TITLE = "The release holds {:.1f} million shifts"
F2C_W = 80.0
# 11 Dec 2026 (author note ME-156: shorter, less descriptive); "Stricter tiers keep almost
# no solid, membrane or cosolvent samples" from 10 Dec 2026
F2C_TITLE = "Sample conditions by tier"
F2D_W = sp.W_SINGLE
F2D_AX = (14.0, 7.0, F2D_W - 14.0 - 2.0, 28.5)
F2D_XLABEL = "BMRB entries that measured the sequence"
F2D_TITLE = "A third of the chains share their sequence with another entry"
# Fig. 2d: the bins of BMRB entries per exact sequence, (first, last); None: the maximum
REPEAT_BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, None))
PANELS = {
    "a": Panel("fig1b_conditions", "b", (sp.FIG1_W["b"], F1B_H),
               {"main": F1B_MAIN, "ax_bottom": F1B_AX_BOTTOM,
                "title": "Tiers narrow the deposited conditions"}),
    "b": Panel("fig2c_properties", "c", (F2C_W, F2_ROW2_H), {"title": F2C_TITLE}),
    "c": Panel("fig2b_shifts", "b", (F2B_W, F2_ROW1_H), {"title": F2B_TITLE}),
    "d": Panel("fig2d_repeats", "d", (F2D_W, F2_ROW2_H), {"title": F2D_TITLE}),
}  # fmt: skip


# ----------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------
def deposited_flags(df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """Add ``<cond>_imputed`` (True: the release holds a default) for pH, temperature and
    ionic strength: the negation of the pipeline-read ``<cond>_deposited``
    (``paper_raw_scan.chain_deposited``, set by ``s4.load``; recomputed here when ``df``
    lacks it or ``refresh`` is set)."""
    df = df.copy()
    if refresh or not all(f"{c}_deposited" in df for c in COND):
        dep = rs.chain_deposited(df.entry_id, df.st_id, refresh=refresh)
        for c in COND:
            df[f"{c}_deposited"] = [d[c] for d in dep]
    for c in COND:
        df[f"{c}_imputed"] = ~df[f"{c}_deposited"].astype(bool)
    return df


def load_chains(refresh: bool = False) -> pd.DataFrame:
    """One row per chain: conditions, imputation flags, annotations, tier membership."""
    df, _ = s4.load()
    df = deposited_flags(df, refresh=refresh)
    # "non-native state" row: a deposited physical state that the strict tier excludes,
    # the pipeline's rule as in Supp. Fig. 6 (fig3b_conditions._strict_denied; ambiguous
    # states count only with cosolvent evidence)
    from trizod.bmrb.sample_state import (
        PHYSICAL_STATE_STRICT_DENY,
        denied_physical_states,
    )

    cor = df["cosolvent_evidence"].fillna(False).astype(bool).to_numpy()
    df["nonnative"] = np.asarray(
        denied_physical_states(
            df["physical_state"], PHYSICAL_STATE_STRICT_DENY, corroborated=cor
        ),
        bool,
    )
    df["no_ionic"] = df.ionic_strength_imputed
    return df


def annotation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Panel b: chains with each annotation per tier, and their share of the tier."""
    rows = []
    n_t = {t: int(df[f"in_{t}"].sum()) for t in TIERS}
    for key, label in ANNOT_ROWS + MISSING_ROWS:
        for t in TIERS:
            n = int((df[f"in_{t}"] & df[key]).sum())
            rows.append(
                {
                    "annotation": label,
                    "column": key,
                    "tier": t,
                    "chains": n,
                    "tier_chains": n_t[t],
                    "share_pct": 100 * n / n_t[t],
                }
            )
    return pd.DataFrame(rows)


def shift_table() -> pd.DataFrame:
    """Panel c: released shifts by nucleus and class (backbone / side chain)."""
    import pyarrow.parquet as pq

    sh = pq.read_table(sp.PQ_SHIFTS, columns=["atom_type", "is_backbone"]).to_pandas()
    ct = pd.crosstab(sh.atom_type.astype(str), sh.is_backbone)
    out = pd.DataFrame(
        {
            "nucleus": ["H", "C", "N"],
            "backbone": [int(ct.loc[n, True]) for n in ("H", "C", "N")],
            "side_chain": [int(ct.loc[n, False]) for n in ("H", "C", "N")],
        }
    )
    out["total"] = out.backbone + out.side_chain
    assert int(out.total.sum()) == len(sh), "nuclei other than H, C, N in the table"
    return out


# ----------------------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------------------
def draw_a(
    fig, box, df, summ, letter="a", main=A_MAIN, ax_bottom=AX_BOTTOM, title=None
):
    """pH x temperature density with tier windows; imputed values apart.

    ``main``: width and height of the density (mm); ``ax_bottom``: its bottom edge, mm
    below the panel's top. The hexagon grid follows the aspect of ``main``."""
    x0, y0, _w, _h = box  # mm, top-left origin of the panel

    main_w, main_h = main
    left, top = x0 + A_LEFT, y0 + ax_bottom - main_h
    ax = sp.axes_mm(fig, left, top, main_w, main_h)

    both = ~df.ph_imputed & ~df.temperature_imputed
    d = df[both]
    gx = 34  # hexagons across the temperature axis
    norm = mcolors.BoundaryNorm([*DENSITY_STEPS, 1e9], DENSITY_CMAP.N)
    hb = ax.hexbin(
        d.temperature,
        d.ph,
        gridsize=(gx, int(round(gx * main_h / main_w / np.sqrt(3)))),
        extent=(*T_LIM, *PH_LIM),
        mincnt=1,
        cmap=DENSITY_CMAP,
        norm=norm,
        linewidths=0.15,
        edgecolors="face",
        rasterized=True,
    )
    vmax = hb.get_array().max()
    summ["a_hexagon_max"] = int(vmax)
    ax.set_xlim(*T_LIM)
    ax.set_ylim(*PH_LIM)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("pH")
    ax.xaxis.set_major_locator(ticker.FixedLocator([250, 275, 300, 325, 350]))
    ax.yaxis.set_major_locator(ticker.FixedLocator([2, 4, 6, 8, 10, 12]))

    # tier windows, outermost first; labels above each window's top-left corner
    k_t = (T_LIM[1] - T_LIM[0]) / main_w  # K per mm
    k_p = (PH_LIM[1] - PH_LIM[0]) / main_h  # pH units per mm
    for t in ("tolerant", "moderate", "strict"):
        (plo, phi), (tlo, thi) = s4.RANGES["ph"][t], s4.RANGES["temperature"][t]
        dt, dp = FRAME_INSET[t] * k_t, FRAME_INSET[t] * k_p
        ax.add_patch(
            Rectangle(
                (tlo + dt, plo + dp),
                thi - tlo - 2 * dt,
                phi - plo - 2 * dp,
                fill=False,
                ec=sp.TIER_COLORS[t],
                lw=FRAME_LW,
                zorder=4,
            )
        )
        txt = ax.text(
            tlo + 1.0,
            phi + 0.08,
            t,
            ha="left",
            va="bottom",
            fontsize=sp.FS_BODY,
            color=sp.INK,
            zorder=5,
        )
        txt.set_path_effects(HALO)

    # chains without a deposited pH or temperature: counted in the caption since 10 Dec 2026
    # (author review ME-103: the note pushed the plot far below the title); the "none" row and
    # column (until 9 Dec 2026) drew them as a third encoding beside the density.
    only_ph = df[df.ph_imputed & ~df.temperature_imputed]
    only_t = df[~df.ph_imputed & df.temperature_imputed]
    n_both = int((df.ph_imputed & df.temperature_imputed).sum())
    n_ph, n_t = int(df.ph_imputed.sum()), int(df.temperature_imputed.sum())
    summ["a_imputed"] = {
        "ph_only": len(only_ph),
        "temperature_only": len(only_t),
        "both": n_both,
        "ph_any": n_ph,
        "temperature_any": n_t,
    }

    # the four steps as one key row above the plot (a colour bar until 10 Dec 2026)
    _density_key(fig, x0 + 3.4, top - 3.0)
    sp.fig_label(fig, letter, x0, y0)
    if title:
        sp.panel_title(fig, title, x0 + 3.4, y0)
    return ax


def _density_key(fig, x_mm: float, y_mm: float) -> None:
    """One key row for the density steps, starting at ``x_mm`` (its text centred on
    ``y_mm``, both from the figure's top-left corner): a title, then a square and the range
    of each step."""
    import matplotlib.patches as mpatches

    W_, H_ = fig.get_size_inches() / sp.MM
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()

    def put(x, text):
        t = fig.text(x / W_, 1 - y_mm / H_, text, ha="left", va="center",
                     fontsize=sp.FS_BODY, color=sp.INK)  # fmt: skip
        return t.get_window_extent(rnd).x1 / fig.dpi / sp.MM

    x = put(x_mm, "Chains") + 2.0
    side = 2.0  # mm, the square
    for col, lab in zip(DENSITY_COLORS, DENSITY_LABELS):
        fig.add_artist(mpatches.Rectangle((x / W_, 1 - (y_mm + side / 2) / H_), side / W_,
                                          side / H_, transform=fig.transFigure,
                                          facecolor=col, edgecolor="none"))  # fmt: skip
        x = put(x + side + 0.7, lab) + 2.0


def _panel_mm_axes(fig, box):
    """An invisible axes over the whole panel, in mm from its top-left corner."""
    x0, y0, W_, H_ = box
    ax = sp.axes_mm(fig, x0, y0, W_, H_)
    ax.set_xlim(0, W_)
    ax.set_ylim(H_, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    return ax


def share_text(v: float) -> str:
    """Cell text of panel b: the share in per cent, two significant digits at most."""
    if v == 0:
        return "0"
    if v < 0.1:
        return "<0.1"
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def share_color(v: float) -> str:
    """Cell fill of panel b: light to mid grey with the share (log, 0.1 to 50 %)."""
    if v == 0:
        return "white"
    t = (np.log10(max(v, 0.1)) + 1) / (np.log10(50.0) + 1)
    return mcolors.to_hex(sp.plt.get_cmap("Greys")(0.04 + 0.44 * min(t, 1.0)))


def draw_b(fig, box, tab, letter="b", title=None):
    """Fig. 2c: sample-property shares per tier as a table: one row per property
    (``ANNOT_ROWS``), one column per tier (a strip of the tier colour above each column),
    the share printed in every cell and shaded by it. Text sits on baselines, so the
    digits are centred in their cells (layout of the approved mock, 10 Dec 2026)."""
    x0, y0, _w, _h = box
    ax = _panel_mm_axes(fig, box)
    lab_x = 23.0  # right edge of the row labels
    c0, cw, cg = 24.0, 12.6, 0.5  # first cell, cell width, gap
    top, rh = 14.2, 4.4  # first row top, row height
    cx = [c0 + j * (cw + cg) + cw / 2 for j in range(len(TIERS))]
    # header: what the cells hold, then the tier names on a strip of their colour
    ax.text((cx[0] + cx[-1]) / 2, 7.0, "Share of the tier's chains (%)",
            ha="center", va="baseline", fontsize=sp.FS_BODY)  # fmt: skip
    for j, t in enumerate(TIERS):
        ax.text(cx[j], 10.9, t, ha="center", va="baseline", fontsize=sp.FS_BODY)
        ax.add_patch(Rectangle((cx[j] - cw / 2, 11.9), cw, 1.2, color=sp.TIER_COLORS[t],
                               lw=0))  # fmt: skip
    zeros = []
    for i, (key, label) in enumerate(ANNOT_ROWS):
        y = top + i * rh
        yb = y + rh / 2 + 0.85  # baseline that centres a 7-pt digit in the cell
        sub = tab[tab.column == key].set_index("tier")
        ax.text(lab_x, yb, label, ha="right", va="baseline", fontsize=sp.FS_BODY)
        for j, t in enumerate(TIERS):
            v = float(sub.loc[t, "share_pct"])
            ax.add_patch(Rectangle((cx[j] - cw / 2, y + 0.2), cw, rh - 0.4,
                                   facecolor=share_color(v), edgecolor="#D9D9D9",
                                   lw=0.4 if v == 0 else 0))  # fmt: skip
            ax.text(cx[j], yb, share_text(v), ha="center", va="baseline",
                    fontsize=sp.FS_BODY, color=sp.INK if v else sp.INK_SOFT)  # fmt: skip
        zeros.append(int((sub.loc[TIERS, "chains"] == 0).sum()))
    if zeros != sorted(zeros):  # the row order assumes a staircase of zero cells
        print(f"fig2c: the zero cells per row, {zeros}, no longer form a staircase; "
              "reorder ANNOT_ROWS", file=sys.stderr)  # fmt: skip
    sp.fig_label(fig, letter, x0, y0)
    if title:
        sp.panel_title(fig, title, x0 + 3.4, y0)
    return ax


# panel c (Fig. 2b): the seven scoring atom types (the shift table's is_backbone rows) and
# all other atoms, grouped by nucleus; (row label, atom IDs or None for "all other atoms")
ATOM_ROWS = {
    "H": [("H", ("H",)), ("Hα", ("HA", "HA2", "HA3")),
          ("Hβ", ("HB", "HB1", "HB2", "HB3")), ("other", None)],
    "C": [("Cα", ("CA",)), ("Cβ", ("CB",)), ("C′", ("C",)), ("other", None)],
    "N": [("N", ("N",)), ("other", None)],
}  # fmt: skip


def atom_type_table() -> pd.DataFrame:
    """Panel c: released shifts per scoring atom type, and all other atoms per nucleus."""
    import pyarrow.parquet as pq

    sh = pq.read_table(
        sp.PQ_SHIFTS, columns=["atom_id", "atom_type", "is_backbone"]
    ).to_pandas()
    bb = sh[sh.is_backbone.astype(bool)].atom_id.astype(str).value_counts()
    other = sh[~sh.is_backbone.astype(bool)].atom_type.astype(str).value_counts()
    rows = []
    for nuc, items in ATOM_ROWS.items():
        for label, atoms in items:
            if atoms is None:
                n, scoring = int(other.get(nuc, 0)), False
            else:
                n, scoring = int(sum(bb.get(a, 0) for a in atoms)), True
            rows.append({"nucleus": nuc, "row": label, "scoring_atom_type": scoring,
                         "atom_ids": "" if atoms is None else ";".join(atoms),
                         "shifts": n})  # fmt: skip
    out = pd.DataFrame(rows)
    assert int(out.shifts.sum()) == len(sh), "atom IDs outside the seven types"
    return out


def draw_c(fig, box, at, letter="c", title=None, ax_box=F2B_AX):
    """Fig. 2b: shifts per atom type as horizontal bars, in millions: the seven atom types
    the G-score uses filled, all other atoms of each nucleus open ("other H", ...), the
    nuclei apart; no value labels, no key. ``title`` is a format string filled with the
    total number of shifts in millions."""
    x0, y0, _w, _h = box
    left, top, w, h = ax_box
    ax = sp.axes_mm(fig, x0 + left, y0 + top, w, h)
    fill, bh, ggap = sp.INK_SOFT, 0.66, 0.6
    labels = [r if r != "other" else f"other {n}" for n, r in zip(at.nucleus, at.row)]
    ys, y, prev = [], 0.0, None
    for nuc in at.nucleus:
        if prev is not None and nuc != prev:
            y += ggap  # gap between the nuclei
        ys.append(y)
        y += 1.0
        prev = nuc
    v = at.shifts.to_numpy() / 1e6
    for yy, vv, scoring in zip(ys, v, at.scoring_atom_type):
        kw = ({"color": fill, "lw": 0} if scoring
              else {"facecolor": "white", "edgecolor": fill, "lw": 0.6})  # fmt: skip
        ax.barh(yy, vv, height=bh, **kw)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(ys[-1] + 0.6, ys[0] - 0.6)
    ax.set_xlim(0, v.max() * 1.04)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.set_xlabel("Shifts (millions)")
    sp.fig_label(fig, letter, x0, y0)
    if title:
        sp.panel_title(fig, title.format(at.shifts.sum() / 1e6), x0 + 3.4, y0)
    return ax


def repeat_bins(hist: pd.DataFrame) -> pd.DataFrame:
    """Fig. 2d: chains (and sequences) per bin of ``REPEAT_BINS`` from the histogram of
    ``release_stats.repeat_histogram``; the last bin ends at the maximum."""
    nmax = int(hist.n_entries.max())
    rows = []
    for lo, hi in REPEAT_BINS:
        hi = nmax if hi is None else hi
        sub = hist[hist.n_entries.between(lo, hi)]
        rows.append({"bin": str(lo) if lo == hi else f"{lo}–{hi}", "first": lo,
                     "last": hi, "n_sequences": int(sub.n_sequences.sum()),
                     "n_chains": int(sub.n_chains.sum())})  # fmt: skip
    out = pd.DataFrame(rows)
    assert int(out.n_chains.sum()) == int(hist.n_chains.sum()), "bins miss chains"
    return out


def draw_d(fig, box, rh: rst.RepeatHistogram, stats: dict, letter="d", title=None,
           ax_box=F2D_AX, xlabel=F2D_XLABEL):  # fmt: skip
    """Fig. 2d: chains by the number of BMRB entries that measured their exact sequence,
    as plain bars per bin (``repeat_bins``), with one bracket over the bins of two or more
    entries, labelled with their chain count and share of all chains."""
    x0, y0, _w, _h = box
    left, top, w, h = ax_box
    bins = repeat_bins(rh.hist)
    total, multi = stats["n_chains"], stats["n_chains_multi_entry"]
    assert int(bins.n_chains.sum()) == total, "the histogram misses chains"
    assert int(bins.n_chains.iloc[1:].sum()) == multi, "bins disagree with repeat_stats"
    if abs(multi / total - 1 / 3) > 0.05:  # the title says "a third"
        print(f"fig2d: {multi / total:.1%} of the chains repeat, not about a third; "
              "change the title", file=sys.stderr)  # fmt: skip
    ax = sp.axes_mm(fig, x0 + left, y0 + top, w, h)
    xs = np.arange(len(bins))
    vals = bins.n_chains.to_numpy()
    ax.bar(xs, vals, width=0.62, color=sp.INK_SOFT, lw=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(bins.bin)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(bins) - 0.4)
    ymax = vals.max() * 1.06
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(4000))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("Chains")
    ax.set_xlabel(xlabel)
    # one bracket over the repeated sequences, with the count and share that ARE the message
    yb = vals[1:].max() + 0.11 * ymax
    tick = 0.036 * ymax
    xa, xb = 0.75, len(bins) - 0.75
    ax.plot([xa, xa, xb, xb], [yb - tick, yb, yb, yb - tick], color=sp.INK_SOFT, lw=0.5)
    ax.text((xa + xb) / 2, yb + 0.028 * ymax, f"{multi:,} chains ({100 * multi / total:.0f}%)",
            ha="center", va="bottom", fontsize=sp.FS_BODY)  # fmt: skip
    sp.fig_label(fig, letter, x0, y0)
    if title:
        sp.panel_title(fig, title, x0 + 3.4, y0)
    return ax


# ----------------------------------------------------------------------------------
def _write_source_data(data_out: Path, df, tab, st, at, rh, summ: dict) -> None:
    """The Source Data of the four panels and ``fig2_summary.json`` in ``data_out``."""
    data_out.mkdir(parents=True, exist_ok=True)
    keep = ["id", "entry_id", "st_id", "ph", "ph_imputed", "temperature",
            "temperature_imputed", "ionic_strength", "ionic_strength_imputed"]  # fmt: skip
    df[keep + [f"in_{t}" for t in TIERS]].to_csv(data_out / "fig2a_conditions.csv",
                                                 index=False)  # fmt: skip
    tab.to_csv(data_out / "fig2b_annotations.csv", index=False)
    st.to_csv(data_out / "fig2c_shifts.csv", index=False)
    at.to_csv(data_out / "fig2c_atom_types.csv", index=False)
    rh.hist.to_csv(data_out / "fig2d_repeats.csv", index=False)
    rh.top.to_csv(data_out / "fig2d_top_sequences.csv", index=False)
    (data_out / "fig2_summary.json").write_text(json.dumps(summ, indent=1, default=int))


def draw_panels(df, tab, at, rh, stats) -> tuple[list[Path], dict]:
    """Each panel alone (``PANELS``), saved as ``<name>.pdf``; returns the paths and
    panel a's summary numbers (chains per hexagon, chains without deposited values)."""
    check: dict = {}  # panel a's summary numbers
    draw = {
        "a": lambda fig, box, kw: draw_a(fig, box, df, check, **kw),
        "b": lambda fig, box, kw: draw_b(fig, box, tab, **kw),
        "c": lambda fig, box, kw: draw_c(fig, box, at, **kw),
        "d": lambda fig, box, kw: draw_d(fig, box, rh, stats, **kw),
    }
    out = []
    for key, p in PANELS.items():
        fig = sp.figure(*p.size)
        draw[key](fig, (0.0, 0.0, *p.size), {"letter": p.letter, **p.layout})
        out.append(sp.save(fig, p.name))
    return out, check


def main():
    ap = sp.cli(__doc__)
    ap.add_argument(
        "--refresh", action="store_true", help="re-read the raw condition rows"
    )
    args = sp.parse_args(ap)
    data_out = sp.out_dir(DATA_SUBDIR)
    df = load_chains(refresh=args.refresh)
    summ: dict = {"chains": len(df)}
    for c in COND:
        summ[f"{c}_imputed"] = {
            t: int((df[f"in_{t}"] & df[f"{c}_imputed"]).sum()) for t in TIERS
        }
        summ[f"{c}_not_deposited_raw_scan"] = {
            t: int((df[f"in_{t}"] & ~df[f"{c}_deposited"]).sum()) for t in TIERS
        }
    tab = annotation_table(df)
    st = shift_table()
    at = atom_type_table()
    rh = rst.repeat_histogram()
    stats = rst.repeat_stats()
    summ["repeat_stats"] = stats
    summ["shifts"] = st.set_index("nucleus").to_dict(orient="index")

    # the 2 x 2 figure fig2_composition.pdf is no longer written (10 Dec 2026); panel a's
    # numbers come from Fig. 1b, which draws the same hexagon grid
    out, check = draw_panels(df, tab, at, rh, stats)
    for o in out:
        print("wrote", o)
    summ.update(check)
    summ["d_repeat_bins"] = {
        b.bin: b.n_chains for b in repeat_bins(rh.hist).itertuples()
    }
    summ["d_chains_multi_entry_pct"] = round(
        100 * stats["n_chains_multi_entry"] / stats["n_chains"], 1
    )

    _write_source_data(data_out, df, tab, st, at, rh, summ)
    print(json.dumps({k: v for k, v in summ.items() if k != "repeat_stats"}, indent=1,
                     default=int))  # fmt: skip
    return summ


if __name__ == "__main__":
    main()

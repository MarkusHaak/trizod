"""Graphical abstract of the TriZOD paper: one overview image of the pipeline and results.

The image tells the paper's story left to right (BMRB entries -> chains -> re-referenced
shifts -> four nested quality tiers -> training and test split -> release), then shows
one application, the per-residue disorder label (G-score), on real chains of the release.

Every count and value is read from the manuscript's number files
(``publication/manuscript/numbers/*.tex``, written by ``scripts/manuscript/make_numbers.py``)
and rounded as Fig. 1a rounds it, so the image follows the build of record. The G-score
profiles are read from the release Parquet; the protein is drawn from the PDB coordinates
of the NMR ensemble deposited with the same BMRB entry (fetched once from RCSB into
``--cache-dir``).

Run from the code checkout::

    uv run --extra figures --with pyarrow python \\
        scripts/figures/graphical_abstract/make_graphical_abstract.py \\
        --numbers <publication>/manuscript/numbers \\
        --release <data>/release/trizod-dataset-v0.4.3 \\
        --out-dir <dir>

It writes three versions, each as PDF, SVG and PNG, and reports any text that overlaps
other text or leaves its column:

- ``trizod_graphical_abstract_slide`` (16:9, 338.7 x 190.5 mm, a widescreen slide);
- ``trizod_graphical_abstract_183mm`` (the same image at Nature's double-column width);
- ``trizod_graphical_abstract_183mm_paper`` (without title, subtitle and footer).
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protein_render as pr

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.default": "regular",
        "hatch.linewidth": 0.6,
    }
)

# ----------------------------------------------------------------------------------
# colours: the paper's entity colours (scripts/figures/paper/style_paper.py)
# ----------------------------------------------------------------------------------
INK = "#000000"
INK_SOFT = "#4D4D4D"
CUT = "#767676"
LINE = "#6E757C"  # outlines of the drawn objects
PALE = "#C9CDD1"
BAND = "#F3F4F5"  # background of the pipeline strip
TIER_COLORS = {
    "unfiltered": "#D7A9CB",
    "tolerant": "#B86AA6",
    "moderate": "#86307A",
    "strict": "#3E0A45",
}
TRAIN = "#009E73"
TEST = "#0072B2"
CHEZOD117 = "#D55E00"
REMOVED = "#B3B3B3"
LACS = "#56B4E9"
# G-score classes on the structure and the scale: a diverging slate-to-gold scheme at the
# paper's cuts (ordered < 0.15, disordered >= 0.35, confidently disordered >= 0.70). The
# web app uses the same four classes in blue to red; blue and red are the test-set colours
# here, so the image turns them to slate and gold (checked with the dataviz validator:
# slate vs TriZOD397 blue dE 14.7, gold vs CheZOD117 vermillion dE 12.4 under deutan).
G_CLASS = [
    (0.15, "#2E4A62"),  # ordered
    (0.35, "#9DB3C6"),  # ambiguous: between the ordered cut and the binary cut
    (0.70, "#EFD27E"),  # disordered
    (np.inf, "#D9A400"),  # confidently disordered
]
G_UNSCORED = "#D9D9D9"

# design canvas: a 16:9 widescreen slide (13.333 x 7.5 in)
W, H = 338.67, 190.5
MM = 1 / 25.4
MIN_PT = 9.5  # smallest type on the slide: 5.1 pt at 183 mm (Nature: >= 5 pt)
# the paper variant: the image without title, subtitle and footer, cropped to x >= 5 mm,
# 6 mm <= y <= H - 28.5 mm of the slide and scaled to 183 mm wide
CROP = (5.0, 6.0, H - 28.5)

# the example chains (release IDs) and the PDB ensemble deposited with the first
EXAMPLE = {"chain": "19752_1_1_1", "pdb": "2MK5", "pdb_chain": "A", "bmrb": "19752"}
ASYN = {"free": "51152_1_1_1", "bicelles": "51148_1_1_1"}  # Fig. 4d


def g_color(g: float) -> str:
    if not np.isfinite(g):
        return G_UNSCORED
    for cut, c in G_CLASS:
        if g < cut:
            return c
    return G_CLASS[-1][1]


# ----------------------------------------------------------------------------------
# numbers: read from the manuscript's macro files, never typed here
# ----------------------------------------------------------------------------------
def read_numbers(folder: Path) -> dict[str, str]:
    """Macro name -> raw LaTeX value, from every ``*.tex`` file in ``folder``."""
    out: dict[str, str] = {}
    pat = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}\s*(%|$)")
    for f in sorted(Path(folder).glob("*.tex")):
        for line in f.read_text().splitlines():
            m = pat.match(line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    return out


class Numbers:
    def __init__(self, folder: Path):
        self.raw = read_numbers(folder)
        self.used: dict[str, str] = {}

    def text(self, name: str) -> str:
        v = self.raw[name]
        v = v.replace("{,}", ",").replace(r"\%", "%").replace(r"\textendash{}", "–")
        v = v.replace(r"\ensuremath{-}", "−")
        if "\\" in v:
            raise ValueError(f"macro {name} keeps LaTeX: {v!r}")
        self.used[name] = v
        return v

    def num(self, name: str) -> float:
        return float(self.text(name).replace(",", "").replace("%", ""))

    def k(self, name: str) -> str:
        """Rounded as Fig. 1a: 17,466 -> 17.5k; 12,176,302 -> 12.2M."""
        x = self.num(name)
        if x >= 1e6:
            return f"{x / 1e6:.1f}M"
        if x >= 1e3:
            return f"{x / 1e3:.1f}k"
        return f"{x:.0f}"


# ----------------------------------------------------------------------------------
# drawing helpers (design units: mm on the slide canvas; S scales type and lines)
# ----------------------------------------------------------------------------------
class Canvas:
    def __init__(self, scale: float):
        self.S = scale
        self.fig = plt.figure(figsize=(W * scale * MM, H * scale * MM))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.bounds: list[tuple] = []  # (text artist, x_left, x_right) column limits

    def pt(self, size: float) -> float:
        return size * self.S

    def text(
        self,
        x,
        y,
        s,
        size=11,
        color=INK,
        weight="normal",
        ha="left",
        va="baseline",
        col=None,
        **kw,
    ):
        if size < MIN_PT:
            raise ValueError(f"{s!r}: {size} pt is below the {MIN_PT}-pt floor")
        t = self.ax.text(
            x,
            y,
            s,
            fontsize=self.pt(size),
            color=color,
            fontweight=weight,
            ha=ha,
            va=va,
            **kw,
        )
        if col is not None:
            self.bounds.append((t, col[0], col[1]))
        return t

    def line(self, xs, ys, color=INK, lw=0.8, **kw):
        kw.setdefault("solid_capstyle", "round")
        return self.ax.plot(xs, ys, color=color, lw=self.pt(lw), **kw)

    def rect(self, x, y, w, h, fc, ec="none", lw=0.6, r=0.0, z=1, **kw):
        if r > 0:
            p = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=fc,
                ec=ec,
                lw=self.pt(lw),
                zorder=z,
                **kw,
            )
        else:
            p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=self.pt(lw), zorder=z, **kw)
        self.ax.add_patch(p)
        return p

    def arrow(self, x0, y0, x1, y1, color="#595959", lw=1.4, head=2.4, z=2):
        """Arrow from (x0, y0) to (x1, y1); ``head`` is the head length in mm."""
        a = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=1.0,head_width=0.6",
            mutation_scale=self.pt(head / 25.4 * 72),
            color=color,
            lw=self.pt(lw),
            zorder=z,
            shrinkA=0,
            shrinkB=0,
            joinstyle="miter",
            capstyle="butt",
        )
        self.ax.add_patch(a)
        return a

    def circle(self, x, y, r, fc, ec="none", lw=0.6, z=5):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=self.pt(lw), zorder=z))

    def triangle(self, x, y, r, fc, ec="none", lw=0.6, z=5):
        pts = [(x, y + r), (x - r * 0.87, y - r * 0.5), (x + r * 0.87, y - r * 0.5)]
        self.ax.add_patch(
            Polygon(pts, closed=True, fc=fc, ec=ec, lw=self.pt(lw), zorder=z)
        )

    def inset(self, x, y, w, h):
        return self.fig.add_axes([x / W, y / H, w / W, h / H])


def style_axes(c: Canvas, a, size=10.0):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_linewidth(c.pt(0.8))
        a.spines[s].set_color(INK)
    a.tick_params(
        labelsize=c.pt(size), width=c.pt(0.8), length=c.pt(3), pad=c.pt(2), colors=INK
    )
    a.patch.set_alpha(0)


def right_end(c: Canvas, t) -> float:
    """Right end of text ``t`` in design mm."""
    bb = t.get_window_extent(c.fig.canvas.get_renderer())
    return c.ax.transData.inverted().transform([[bb.x1, bb.y1]])[0][0]


def check_text(c: Canvas) -> list[str]:
    """Text that overlaps other text, or leaves the column it belongs to."""
    c.fig.canvas.draw()
    r = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    texts = [t for t in c.ax.texts if t.get_text().strip()]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(r)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        boxes.append((t.get_text(), x0, y0, x1, y1))
    issues = []
    for t, lo, hi in c.bounds:
        bb = t.get_window_extent(r)
        (x0, _), (x1, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if x0 < lo - 0.2 or x1 > hi + 0.2:
            issues.append(
                f"leaves its column ({x0:.1f}-{x1:.1f} vs {lo:.1f}-{hi:.1f} mm): {t.get_text()!r}"
            )
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if (
                a[1] < b[3] - 0.3
                and b[1] < a[3] - 0.3
                and a[2] < b[4] - 0.3
                and b[2] < a[4] - 0.3
            ):
                issues.append(f"overlap: {a[0]!r} / {b[0]!r}")
    for x0, y0, x1, y1 in [(b[1], b[2], b[3], b[4]) for b in boxes]:
        if x0 < 1 or x1 > W - 1 or y0 < 1 or y1 > H - 1:
            issues.append(f"near the edge: {x0:.1f},{y0:.1f}-{x1:.1f},{y1:.1f}")
    return issues


# ----------------------------------------------------------------------------------
# the illustrations of the six steps
# ----------------------------------------------------------------------------------
def _shade(f: float) -> tuple:
    s = 0.62 + 0.33 * np.sin(np.pi * (0.15 + 0.7 * f))
    return (s * 0.93, s * 0.95, s * 0.98)


def draw_magnet(c: Canvas, x, y, h):
    """An NMR spectrometer: the magnet on its legs, a sample tube going in at the top."""
    w = h * 0.50
    body_y = y + h * 0.12
    body_h = h * 0.56
    for dx in (0.18, 0.82):
        c.rect(x + w * dx - w * 0.04, y, w * 0.08, h * 0.13, fc="#8A9199", z=2)
    n = 24
    for i in range(n):
        c.rect(x + w * i / n, body_y, w / n + 0.05, body_h, fc=_shade(i / (n - 1)), z=3)
    c.rect(x, body_y, w, body_h, fc="none", ec=LINE, lw=0.8, z=4)
    c.rect(x, body_y + body_h * 0.62, w, body_h * 0.07, fc="#7C858E", z=4)
    nw = w * 0.34
    nx = x + (w - nw) / 2
    ny = body_y + body_h
    nh = h * 0.14
    for i in range(10):
        c.rect(nx + nw * i / 10, ny, nw / 10 + 0.05, nh, fc=_shade(i / 9), z=3)
    c.rect(nx, ny, nw, nh, fc="none", ec=LINE, lw=0.8, z=4)
    tw = w * 0.09
    tx = x + (w - tw) / 2
    ty = ny + nh * 0.45
    th = h * 0.22
    c.rect(tx, ty, tw, th, fc="white", ec="#5A6168", lw=0.6, z=5)
    c.rect(tx, ty, tw, th * 0.30, fc="#9DB3C6", ec="none", z=6)
    c.rect(tx - tw * 0.35, ty + th - th * 0.08, tw * 1.7, th * 0.10, fc="#5A6168", z=6)
    c.circle(
        x + w * 0.5, body_y + body_h * 0.33, w * 0.11, fc="#AEB5BC", ec=LINE, lw=0.5
    )
    return w


def draw_file(c: Canvas, x, y, w, h, z=10, lines=True):
    f = min(w, h) * 0.24
    pts = [(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)]
    c.ax.add_patch(
        Polygon(pts, closed=True, fc="white", ec=LINE, lw=c.pt(0.8), zorder=z)
    )
    fold = [(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)]
    c.ax.add_patch(
        Polygon(fold, closed=True, fc="#E3E5E8", ec=LINE, lw=c.pt(0.6), zorder=z + 0.1)
    )
    if lines:
        for k in range(5):
            yy = y + h * (0.74 - k * 0.14)
            ww = w * (0.50 if k == 0 else (0.70 - 0.10 * (k % 2)))
            c.line(
                [x + w * 0.15, x + w * 0.15 + ww],
                [yy, yy],
                color="#BFC4C9",
                lw=1.0,
                zorder=z + 0.2,
            )


def draw_chain_card(c: Canvas, x, y, w, h, seed, glyph_col):
    """A chain: a protein (squiggle), its shift list (bars) and its sample conditions."""
    c.rect(x, y, w, h, fc="white", ec="#9AA1A8", lw=0.7, r=1.0, z=10)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 80)
    px = x + 1.6 + t * w * 0.36
    py = (
        y
        + h * 0.66
        + np.sin(t * 10 + seed) * h * 0.13
        + np.sin(t * 23 + seed) * h * 0.04
    )
    c.line(px, py, color=glyph_col, lw=1.8, zorder=11)
    bx = x + w * 0.50
    bw = (w * 0.46) / 6
    for r in range(3):
        yy = y + h * (0.84 - r * 0.20)
        for k in range(6):
            if rng.random() < 0.85:
                c.rect(
                    bx + k * bw, yy - h * 0.065, bw * 0.78, h * 0.13, fc="#7C858E", z=11
                )
    c.text(
        x + 1.6,
        y + h * 0.13,
        "pH, temperature, ...",
        size=MIN_PT,
        color=INK_SOFT,
        zorder=11,
    )


def draw_spectrum_correction(c: Canvas, x, y, w, h):
    """Re-referencing: every shift of one atom type moves by the same offset."""
    peaks = np.array([0.24, 0.34, 0.39, 0.52, 0.61, 0.67, 0.79])
    hts = np.array([0.55, 0.85, 0.65, 0.95, 0.6, 0.8, 0.5])
    off = 0.13
    base_dep = y + h * 0.62
    base_cor = y + h * 0.04
    ph = h * 0.25  # peak height scale
    sx0, sw = x + 0.5, w - 1.0
    c.text(x, base_dep + ph + 2.4, "deposited", size=10, color=INK_SOFT)
    c.text(x, base_cor + ph + 1.4, "re-referenced", size=10, color=INK)
    for p, hh in zip(peaks, hts):
        xp = sx0 + (p + off) * sw
        c.line([xp, xp], [base_dep, base_dep + hh * ph], color="#9AA1A8", lw=1.6)
        xc = sx0 + p * sw
        c.line([xc, xc], [base_cor, base_cor + hh * ph], color=INK, lw=1.6)
    c.line([sx0, sx0 + sw], [base_dep, base_dep], color="#9AA1A8", lw=0.7)
    c.line([sx0, sx0 + sw], [base_cor, base_cor], color=INK, lw=0.7)
    # the shared offset: each deposited peak moves by the same amount
    for k in (3, 5, 6):
        xa, xb = sx0 + (peaks[k] + off) * sw, sx0 + peaks[k] * sw
        c.arrow(
            xa,
            base_dep - 1.0,
            xb,
            base_cor + hts[k] * ph + 1.0,
            color=LACS,
            lw=1.3,
            head=1.8,
            z=3,
        )
    c.text(
        sx0 + (peaks[3] + off / 2) * sw - 2.0,
        base_dep - 5.2,
        "offset",
        size=10,
        color="#1F6F9F",
        ha="right",
    )


def draw_tiers(c: Canvas, x, y, w, h, nums: Numbers):
    """The four tiers as in Fig. 1a: one bar per tier, its length proportional to the
    tier's chain count; the name on the left, the count on the right."""
    names = ["unfiltered", "tolerant", "moderate", "strict"]
    keys = ["nTierUnfiltered", "nTierTolerant", "nTierModerate", "nTierStrict"]
    n = [nums.num(k) for k in keys]
    name_w, count_w = 17.5, 9.5
    bar_x, bar_max = x + name_w, w - name_w - count_w
    pitch = h / 4
    for i, (name, key) in enumerate(zip(names, keys)):
        yc = y + h - pitch * (i + 0.5)
        c.text(x, yc, name, size=10, va="center_baseline", col=(x, bar_x))
        c.rect(bar_x, yc - 2.3, bar_max * n[i] / n[0], 4.6, fc=TIER_COLORS[name], z=10)
        c.text(
            x + w,
            yc,
            nums.k(key),
            size=10,
            weight="bold",
            ha="right",
            va="center_baseline",
        )


def draw_split(c: Canvas, x, y, w, h):
    """Training clusters with one representative each, removed similar chains, the two
    fixed test sets."""
    rng = np.random.default_rng(5)
    tw = w * 0.44
    # sequence clusters: a pale blob, grey members, one bluish-green representative
    blobs = [
        (0.22, 0.78, 0.17),
        (0.70, 0.82, 0.15),
        (0.40, 0.48, 0.19),
        (0.18, 0.22, 0.15),
        (0.75, 0.30, 0.16),
    ]
    top = y + 6.0
    hh = h - 7.0
    for bx, by, br in blobs:
        cx, cy = x + bx * tw, top + by * hh
        r = br * tw
        c.ax.add_patch(Circle((cx, cy), r, fc="#E6E8EA", ec="none", zorder=10))
        k = int(rng.integers(3, 6))
        ang = rng.uniform(0, 2 * np.pi, k)
        rad = rng.uniform(0.35, 0.7, k) * r
        for a_, r_ in zip(ang, rad):
            c.circle(
                cx + r_ * np.cos(a_), cy + r_ * np.sin(a_), 0.75, fc="#A9AFB5", z=11
            )
        c.circle(cx, cy, 1.3, fc=TRAIN, ec="white", lw=0.6, z=12)
    c.text(x + tw / 2, y + 1.0, "training", size=10, color=INK, ha="center")
    # removed: training chains similar to a test chain
    zx, zw = x + w * 0.475, 6.0
    c.rect(zx, top, zw, hh, fc="white", ec=REMOVED, lw=0.0, z=9, hatch="////")
    c.text(
        zx + zw / 2,
        top + hh / 2,
        "removed",
        size=10,
        color=INK_SOFT,
        ha="center",
        va="center",
        rotation=90,
        zorder=13,
        bbox={"fc": "white", "ec": "none", "pad": 0.6},
    )
    # test sets
    tx = x + w * 0.64
    for j in range(9):
        c.circle(
            tx + 1.6 + (j % 3) * 3.3,
            y + h - 1.6 - (j // 3) * 3.3,
            1.25,
            fc=TEST,
            ec="white",
            lw=0.6,
            z=12,
        )
    for j in range(6):
        c.triangle(
            tx + 1.6 + (j % 3) * 3.3,
            y + 14.2 - (j // 3) * 3.4,
            1.5,
            fc=CHEZOD117,
            ec="white",
            lw=0.6,
            z=12,
        )
    return tx


def draw_table(c: Canvas, x, y, w, h):
    """The release Parquet: one row per chain, its conditions and labels as columns."""
    cols = ["pH", "T", "tier", "split", "G"]
    nrow = 4
    rh = h / (nrow + 1)
    cw = w / len(cols)
    c.rect(x, y, w, h, fc="white", ec=LINE, lw=0.8, z=10)
    c.rect(x, y + h - rh, w, rh, fc="#E3E5E8", ec=LINE, lw=0.8, z=11)
    for j, name in enumerate(cols):
        c.text(
            x + cw * (j + 0.5),
            y + h - rh / 2,
            name,
            size=MIN_PT,
            ha="center",
            va="center_baseline",
            zorder=12,
        )
        if j:
            c.line([x + cw * j, x + cw * j], [y, y + h], color=PALE, lw=0.6, zorder=12)
    for r in range(1, nrow):
        c.line([x, x + w], [y + rh * r, y + rh * r], color="#E3E5E8", lw=0.6, zorder=12)
    tiers = ["strict", "moderate", "unfiltered", "tolerant"]
    splits = ["train", "test", "chezod", "train"]
    rng = np.random.default_rng(3)
    for r in range(nrow):
        yc = y + h - rh * (r + 1.5)
        for j in range(2):
            c.line(
                [x + cw * j + 1.2, x + cw * (j + 1) - 1.2],
                [yc, yc],
                color=PALE,
                lw=1.6,
                zorder=13,
            )
        c.rect(x + cw * 2.5 - 1.0, yc - 1.0, 2.0, 2.0, fc=TIER_COLORS[tiers[r]], z=13)
        if splits[r] == "chezod":
            c.triangle(x + cw * 3.5, yc - 0.1, 1.25, fc=CHEZOD117, z=13)
        else:
            c.circle(
                x + cw * 3.5, yc, 1.0, fc=TRAIN if splits[r] == "train" else TEST, z=13
            )
        gx = np.linspace(x + cw * 4 + 1.0, x + cw * 5 - 1.0, 10)
        gy = yc + (rng.random(10) - 0.5) * rh * 0.55
        c.line(gx, gy, color=INK, lw=0.6, zorder=13)


def draw_browser(c: Canvas, x, y, w, h):
    """The web app: a browser window."""
    c.rect(x, y, w, h, fc="white", ec=LINE, lw=0.8, r=1.0, z=10)
    c.rect(x + 0.3, y + h - 3.0, w - 0.6, 2.7, fc="#E3E5E8", ec="none", z=11)
    c.line([x, x + w], [y + h - 3.0, y + h - 3.0], color=LINE, lw=0.6, zorder=12)
    for k in range(3):
        c.circle(x + 1.8 + k * 1.8, y + h - 1.5, 0.55, fc="#B6BCC2", z=12)
    return (x + 1.2, y + 1.2, w - 2.4, h - 5.4)


# ----------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------
def load_chains(release: Path, ids: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(
        release / "trizod_dataset.parquet",
        columns=[
            "id",
            "sequence",
            "gscores",
            "ph",
            "temperature",
            "membrane_mimetic_sample",
        ],
        filters=[("id", "in", ids)],
    )
    return df.set_index("id")


def fetch_pdb(pdb: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{pdb}.pdb"
    if not f.exists():
        url = f"https://files.rcsb.org/download/{pdb}.pdb"
        with urllib.request.urlopen(url, timeout=60) as r:
            f.write_bytes(r.read())
    return f


def structure_mesh(
    pdb_file: Path, seq: str, g: np.ndarray, angles=(0, 0, 0), n_lines=8
):
    """Shaded cartoon of model 1 and, over the residues at or above the binary cut, the
    lines of ``n_lines`` further models, in Angstrom view coordinates."""
    ens = pr.read_pdb(pdb_file, EXAMPLE["pdb_chain"])
    if ens.seq != seq:
        raise SystemExit(
            f"{EXAMPLE['pdb']} chain sequence differs from {EXAMPLE['chain']}"
        )
    core = np.isfinite(g) & (g < 0.15)
    X = pr.superpose(ens, core)
    M, cen = pr.view_matrix(X[0, core, 1], angles)
    Xv = (X - cen) @ M
    cols = [g_color(v) for v in g]
    flex = np.isfinite(g) & (g >= 0.35)
    segs, lcols = pr.ensemble_lines(Xv[1 : 1 + n_lines], flex, cols)
    quads, qcols = pr.cartoon_mesh(Xv[0], ens.ss, cols)
    return {
        "quads": quads,
        "qcols": qcols,
        "segs": segs,
        "lcols": lcols,
        "n_models": len(ens.xyz),
        "n_lines": n_lines,
    }


def fit(points_list, box):
    """Scale and shift that fit all points (x, y) into box (x, y, w, h), centred."""
    allp = np.vstack([np.asarray(p).reshape(-1, 2) for p in points_list])
    lo, hi = allp.min(0), allp.max(0)
    x, y, w, h = box
    s = min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
    dx = x + (w - s * (hi[0] - lo[0])) / 2 - s * lo[0]
    dy = y + (h - s * (hi[1] - lo[1])) / 2 - s * lo[1]
    return s, np.array([dx, dy])


def draw_structure(c: Canvas, mesh, box, lw_lines=0.55, rasterized=True):
    s, d = fit(mesh["quads"] + [np.asarray(sg) for sg in mesh["segs"]], box)
    segs = [np.asarray(sg) * s + d for sg in mesh["segs"]]
    if segs:
        pr.draw_lines(
            c.ax, segs, mesh["lcols"], lw=c.pt(lw_lines), alpha=0.85, zorder=14
        )
    pr.draw_cartoon(
        c.ax,
        [q * s + d for q in mesh["quads"]],
        mesh["qcols"],
        zorder=15,
        rasterized=rasterized,
    )


def g_axes(c: Canvas, a, cuts, ticks, size=10.0):
    """G-score axes: dotted cuts at ``cuts`` (paper style), y ticks at ``ticks``."""
    for v in cuts:
        a.axhline(v, color=CUT, lw=c.pt(0.9), ls=(0, (1.2, 1.4)), zorder=1)
    a.set_ylim(0, 1)
    a.set_yticks(ticks)
    a.set_yticklabels(
        [("0" if t == 0 else "1" if t == 1 else f"{t:.2f}") for t in ticks]
    )
    style_axes(c, a, size)


# ----------------------------------------------------------------------------------
# the image
# ----------------------------------------------------------------------------------
def class_bar(c: Canvas, a, cuts, size=MIN_PT):
    """The four G classes as a vertical colour bar right of axes ``a``, labelled."""
    edges = [0.0, *cuts, 1.0]
    tr = a.get_yaxis_transform()
    for k, (_, col) in enumerate(G_CLASS):
        a.add_patch(
            Rectangle(
                (1.025, edges[k]),
                0.035,
                edges[k + 1] - edges[k],
                fc=col,
                ec="white",
                lw=c.pt(0.6),
                transform=tr,
                clip_on=False,
            )
        )
    names = {
        0: "ordered",
        1: "ambiguous",
        2: "disordered",
        3: "confidently\ndisordered",
    }
    for k, name in names.items():
        a.text(
            1.085,
            (edges[k] + edges[k + 1]) / 2,
            name,
            transform=tr,
            fontsize=c.pt(size),
            color=INK_SOFT,
            va="center",
            linespacing=1.0,
        )


def _frame(c: Canvas, nums: Numbers) -> None:
    """Title, subtitle and footer of the stand-alone image."""
    c.text(
        10,
        H - 15.0,
        "TriZOD: a machine learning dataset of protein NMR chemical shifts",
        size=24,
        weight="bold",
    )
    c.text(
        10,
        H - 23.0,
        "The BMRB's protein shift lists as chains with their sample conditions and state, "
        "graded by quality and split for training and testing",
        size=13.5,
        color=INK_SOFT,
    )
    c.text(
        10,
        4.0,
        f"Dataset: doi.org/{nums.text('conceptDOI')} (v{nums.text('releaseSemVer')} shown; CC BY 4.0)   ·   "
        "Web app: davidwagemann.github.io/trizoddb   ·   Code: github.com/MarkusHaak/trizod (MIT)",
        size=10,
        color=INK_SOFT,
    )


def build(
    scale: float, nums: Numbers, chains: pd.DataFrame, mesh, frame=True
) -> Canvas:
    """The image at ``scale`` x the slide size; ``frame=False`` leaves out the title,
    subtitle and footer (the paper's caption carries them)."""
    c = Canvas(scale)
    cuts = [nums.num("thrPaperOrd"), nums.num("thrPaperBin"), nums.num("thrPaperDis")]
    # headings: 15 design pt on the slide; in the paper variant 13 (7.2 pt at 183 mm)
    head = 15.0 if frame else 13.0

    # ---- title -------------------------------------------------------------------
    if frame:
        _frame(c, nums)

    # ---- pipeline strip ------------------------------------------------------------
    top, bot = H - 29.5, 81.5
    c.rect(6, bot, W - 12, top - bot, fc=BAND, r=3.0, z=0)
    widths = np.array([35.0, 49.0, 48.0, 46.0, 61.0, 49.67])
    gap = 6.0
    x0 = 10.0
    assert abs(x0 + widths.sum() + gap * 5 - (W - 10.0)) < 0.01, widths.sum()
    xs = x0 + np.concatenate([[0], np.cumsum(widths + gap)[:-1]])
    col = [(xx, xx + ww) for xx, ww in zip(xs, widths)]
    head_y = top - 8.5
    ill_top, ill_bot = head_y - 5.0, head_y - 42.5
    text_y = ill_bot - 6.0
    steps = ["Retrieve", "Parse", "Re-reference", "Grade", "Split", "Release"]
    for i, (xx, name) in enumerate(zip(xs, steps)):
        c.circle(xx + 3.0, head_y + 1.75, 3.0, fc="#3A3F44", z=5)
        c.text(
            xx + 3.0,
            head_y + 1.75,
            str(i + 1),
            size=11,
            color="white",
            weight="bold",
            ha="center",
            va="center_baseline",
            zorder=6,
        )
        c.text(xx + 7.6, head_y, name, size=head, weight="bold", col=col[i])
        if i < 5:
            ya = (ill_top + ill_bot) / 2 + 1.0
            c.arrow(
                xx + widths[i] + 0.8,
                ya,
                xx + widths[i] + gap - 0.6,
                ya,
                color="#6E757C",
                lw=1.8,
                head=2.6,
            )

    def lines(i, items):
        y = text_y
        for k, s in enumerate(items):
            if k == 0:
                c.text(xs[i], y, s, size=12.5, weight="bold", col=col[i])
                y -= 5.6
            else:
                c.text(xs[i], y, s, size=10.5, color=INK_SOFT, col=col[i])
                y -= 4.6

    # 1. retrieve
    mw = draw_magnet(c, xs[0] + 0.3, ill_bot + 2.0, 33.0)
    fx = xs[0] + mw + 2.6
    for k in range(3):
        draw_file(
            c,
            fx + k * 1.3,
            ill_bot + 6.0 + k * 1.3,
            12.5,
            17.0,
            z=10 + k,
            lines=(k == 2),
        )
    c.text(
        fx + 2.6 + 6.25,
        ill_bot + 6.0 + 2.6 + 6.0,
        "BMRB",
        size=10.5,
        weight="bold",
        ha="center",
        va="center_baseline",
        zorder=20,
        bbox={"fc": "white", "ec": "none", "pad": 0.8},
    )
    lines(
        0,
        [
            f"{nums.k('nBMRBDirs')} entries",
            "BMRB snapshot",
            nums.text("dateSnapshotShort"),
        ],
    )

    # 2. parse into chains
    draw_file(c, xs[1], ill_bot + 9.5, 11.5, 19.0)
    c.text(xs[1] + 5.75, ill_bot + 4.5, "entry", size=10, color=INK_SOFT, ha="center")
    cx = xs[1] + 16.5
    cwid, chei = widths[1] - 16.5, 14.0
    draw_chain_card(c, cx, ill_bot + 21.0, cwid, chei, 1, "#3A3F44")
    draw_chain_card(c, cx, ill_bot + 3.0, cwid, chei, 4, "#8A9199")
    for yy in (ill_bot + 28.0, ill_bot + 10.0):
        c.arrow(
            xs[1] + 12.3, ill_bot + 19.0, cx - 0.8, yy, color=LINE, lw=1.0, head=1.8
        )
    c.text(
        cx + cwid / 2, ill_bot + 36.5, "chains", size=10, color=INK_SOFT, ha="center"
    )
    lines(
        1,
        [
            f"{nums.k('nCandidateRecords')} candidate chains",
            "one per protein molecule",
            "and shift list",
        ],
    )

    # 3. re-reference
    draw_spectrum_correction(c, xs[2], ill_bot + 2.0, widths[2], 34.0)
    lines(
        2,
        [
            f"{nums.k('nShiftsReReferenced')} of {nums.k('nShifts')} shifts",
            "re-referenced: LACS, then a",
            "POTENCI-based correction;",
            "deposited values kept",
        ],
    )

    # 4. grade
    draw_tiers(c, xs[3], ill_bot + 7.0, widths[3], 29.0, nums)
    c.text(
        xs[3],
        ill_bot + 1.0,
        "each tier within the one before",
        size=MIN_PT,
        color=INK_SOFT,
        col=col[3],
    )
    lines(
        3,
        [
            "four quality tiers",
            "by conditions, sample state,",
            "completeness and the",
            "remaining offset",
        ],
    )

    # 5. split
    tx = draw_split(c, xs[4], ill_bot + 2.0, widths[4], 36.0)
    tcol = (tx, col[4][1])
    c.text(tx, ill_bot + 24.6, "TriZOD397", size=10, weight="bold", col=tcol)
    c.text(
        tx,
        ill_bot + 20.8,
        f"{nums.k('nTestTriZOD')} chains",
        size=MIN_PT,
        color=INK_SOFT,
        col=tcol,
    )
    c.text(tx, ill_bot + 7.6, "CheZOD117", size=10, weight="bold", col=tcol)
    c.text(
        tx,
        ill_bot + 3.8,
        f"{nums.k('nTestCheZOD')} chains",
        size=MIN_PT,
        color=INK_SOFT,
        col=tcol,
    )
    lines(
        4,
        [
            f"{nums.k('nRepsStrict')}–{nums.k('nRepsUnfiltered')} training chains",
            "one per sequence cluster;",
            "two test sets, the same in all tiers;",
            f"removed if ≥{nums.text('mmseqsLeakIdentity')} identical to a test",
            f"chain over ≥{nums.text('mmseqsLeakCoverage')} of either, ≥{nums.text('leakageMinBits')} bits",
        ],
    )

    # 6. release
    draw_table(c, xs[5], ill_bot + 19.0, widths[5], 18.0)
    bx, by, bw, bh = draw_browser(
        c, xs[5] + widths[5] * 0.30, ill_bot + 1.5, widths[5] * 0.70, 15.0
    )
    c.text(xs[5], ill_bot + 12.6, "Parquet", size=10, color=INK_SOFT)
    c.text(xs[5], ill_bot + 4.5, "web app", size=10, color=INK_SOFT)
    lines(
        5,
        [
            f"{nums.k('nChainsScored')} chains",
            f"{nums.k('nShifts')} shifts on Zenodo;",
            "conditions and state of",
            "each chain as columns",
        ],
    )
    s, d = fit(mesh["quads"], (bx + 0.5, by + 0.3, bw * 0.42, bh - 0.6))
    pr.draw_cartoon(c.ax, [q * s + d for q in mesh["quads"]], mesh["qcols"], zorder=15)
    ex_g = np.asarray(chains.loc[EXAMPLE["chain"]].gscores, float)
    gx = np.linspace(bx + bw * 0.50, bx + bw * 0.98, ex_g.size)
    c.line(gx, by + 0.6 + ex_g * (bh - 1.2), color=INK, lw=0.6, zorder=15)

    # ---- one application: per-residue disorder labels -------------------------------------
    ytitle = bot - 9.5
    band = c.text(
        10,
        ytitle,
        "One application: a disorder label for each residue",
        size=head,
        weight="bold",
    )
    c.text(
        right_end(c, band) + 6.0,
        ytitle,
        "G-score from the shifts: 0 ordered … 1 disordered",
        size=12,
        color=INK_SOFT,
    )
    t1, t2 = ytitle - 10.0, ytitle - 14.8  # vignette title and subtitle baselines

    # (a) one chain: structure + profile
    c.text(10, t1, "Labels on one chain", size=12, weight="bold")
    c.text(
        10,
        t2,
        f"phage lysin domain, BMRB {EXAMPLE['bmrb']}; PDB {EXAMPLE['pdb']} (tail: {1 + mesh['n_lines']} of {mesh['n_models']} models)",
        size=10,
        color=INK_SOFT,
    )
    draw_structure(c, mesh, (10, 11.0, 54.0, t2 - 5.0 - 11.0))
    pa = (79.0, 22.0, 50.0, t2 - 7.0 - 22.0)
    ax_p = c.inset(*pa)
    g_axes(c, ax_p, cuts, [0, *cuts, 1])
    xr = np.arange(1, ex_g.size + 1)
    ax_p.plot(xr, ex_g, color=INK, lw=c.pt(1.2), zorder=3)
    ax_p.set_xlim(0.5, ex_g.size + 0.5)
    ax_p.set_xticks([1, 50, 100])
    ax_p.set_xlabel("Residue", fontsize=c.pt(10), labelpad=c.pt(1))
    ax_p.set_ylabel("G-score", fontsize=c.pt(10), labelpad=c.pt(2))
    # the residues in their structure colours, between the plot and the tick labels
    for i, v in enumerate(ex_g):
        ax_p.add_patch(
            Rectangle(
                (i + 0.5, -0.115), 1.0, 0.065, fc=g_color(v), ec="none", clip_on=False
            )
        )
    ax_p.tick_params(axis="x", pad=c.pt(10))
    class_bar(c, ax_p, cuts)

    # (b) labels change with conditions: alpha-synuclein free and on bicelles (Fig. 4d)
    bx0 = 164.0
    c.text(bx0, t1, "Labels change with the sample", size=12, weight="bold")
    c.text(
        bx0,
        t2,
        f"α-synuclein, free and on bicelles (pH {nums.text('asynPairPH')}, "
        f"{nums.text('asynPairT')} K)",
        size=10,
        color=INK_SOFT,
    )
    ax_c = c.inset(bx0 + 9.0, 18.0, 52.0, t2 - 12.0 - 18.0)
    g_axes(c, ax_c, cuts, [0, *cuts, 1])
    gf = np.asarray(chains.loc[ASYN["free"]].gscores, float)
    gb = np.asarray(chains.loc[ASYN["bicelles"]].gscores, float)
    xr = np.arange(1, gf.size + 1)
    ax_c.fill_between(xr, gf, gb, color="#E0E0E0", lw=0, zorder=0)
    ax_c.plot(xr, gf, color=INK, lw=c.pt(1.2), label="free", zorder=3)
    ax_c.plot(
        xr,
        gb,
        color=INK,
        lw=c.pt(1.2),
        ls=(0, (3.0, 1.6)),
        label="on bicelles",
        zorder=3,
    )
    ax_c.set_xlim(0.5, gf.size + 0.5)
    ax_c.set_xticks([1, 50, 100, 140])
    ax_c.set_xlabel("Residue", fontsize=c.pt(10), labelpad=c.pt(1))
    ax_c.set_ylabel("G-score", fontsize=c.pt(10), labelpad=c.pt(2))
    class_bar(c, ax_c, cuts)
    ax_c.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        frameon=False,
        fontsize=c.pt(10),
        handlelength=2.4,
        borderaxespad=0.15,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    # (c) stricter tiers, more reproducible labels (Fig. 1c)
    cx0 = 256.0
    c.text(cx0, t1, "Stricter tiers, better agreement", size=12, weight="bold")
    c.text(cx0, t2, "between entries of the same sequence", size=10, color=INK_SOFT)
    ax_r = c.inset(cx0 + 10.0, 18.0, W - 10.0 - (cx0 + 10.0), t2 - 7.0 - 18.0)
    tiers = ["unfiltered", "tolerant", "moderate", "strict"]
    for i, t in enumerate(tiers):
        k = t.capitalize()
        r = nums.num(f"rRepFig{k}Short")
        lo, hi = nums.num(f"rRepFig{k}Lo"), nums.num(f"rRepFig{k}Hi")
        ax_r.plot(
            [i, i], [lo, hi], color=TIER_COLORS[t], lw=c.pt(1.6), solid_capstyle="butt"
        )
        ax_r.plot(
            [i],
            [r],
            marker="o",
            ms=c.pt(7.5),
            color=TIER_COLORS[t],
            mec="white",
            mew=c.pt(1.0),
            zorder=4,
        )
        ax_r.text(
            i + 0.17,
            r,
            nums.text(f"rRepFig{k}Short"),
            fontsize=c.pt(10),
            va="center",
            ha="left",
            color=INK,
        )
    ax_r.set_xlim(-0.5, 3.55)
    ax_r.set_ylim(0.6, 1.0)
    ax_r.set_yticks([0.6, 0.8, 1.0])
    ax_r.set_yticklabels(["0.6", "0.8", "1"])
    ax_r.set_xticks(range(4))
    ax_r.set_xticklabels(tiers, fontsize=c.pt(MIN_PT))
    ax_r.set_ylabel("Pearson r of G-scores", fontsize=c.pt(10), labelpad=c.pt(2))
    style_axes(c, ax_r)
    ax_r.tick_params(axis="x", labelsize=c.pt(MIN_PT))
    # the replicate pairs behind each r, under the tier names (Fig. 1c)
    xtr = ax_r.get_xaxis_transform()
    for i, t in enumerate(tiers):
        n_pairs = nums.text(f"nRepPairsFig{t.capitalize()}")
        ax_r.text(
            i,
            -0.17,
            f"{n_pairs} pairs" if t == "strict" else n_pairs,
            transform=xtr,
            fontsize=c.pt(MIN_PT),
            color=INK_SOFT,
            ha="center",
            va="top",
        )
    ax_r.text(
        3.5,
        0.615,
        "bars: 95% CI",
        fontsize=c.pt(MIN_PT),
        color=INK_SOFT,
        ha="right",
        va="bottom",
    )

    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--numbers", type=Path, required=True, help="manuscript numbers folder"
    )
    ap.add_argument(
        "--release", type=Path, required=True, help="release folder (Parquet)"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("tmp/graphical_abstract"))
    ap.add_argument(
        "--png-only", action="store_true", help="write the slide PNG only (drafts)"
    )
    args = ap.parse_args(argv)

    nums = Numbers(args.numbers)
    chains = load_chains(
        args.release, [EXAMPLE["chain"], ASYN["free"], ASYN["bicelles"]]
    )
    ex = chains.loc[EXAMPLE["chain"]]
    mesh = structure_mesh(
        fetch_pdb(EXAMPLE["pdb"], args.cache_dir),
        ex.sequence,
        np.asarray(ex.gscores, float),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # name, scale, with title and footer
    outputs = [("slide", 1.0, True)]
    if not args.png_only:
        outputs += [
            ("183mm", 183.0 / W, True),
            ("183mm_paper", 183.0 / (W - 2 * CROP[0]), False),
        ]
    for name, scale, frame in outputs:
        c = build(scale, nums, chains, mesh, frame=frame)
        for msg in check_text(c):
            print(f"[{name}] {msg}")
        stem = args.out_dir / f"trizod_graphical_abstract_{name}"
        # the paper variant is cropped to CROP; the others keep 16:9
        kw = {}
        if not frame:
            x0, y0, x1, y1 = (
                v * scale * MM for v in (CROP[0], CROP[1], W - CROP[0], CROP[2])
            )
            kw = {"bbox_inches": Bbox([[x0, y0], [x1, y1]])}
        c.fig.savefig(f"{stem}.png", dpi=300 if name == "slide" else 600, **kw)
        if not args.png_only:
            c.fig.savefig(f"{stem}.pdf", dpi=600, **kw)
            c.fig.savefig(f"{stem}.svg", dpi=600, **kw)
        plt.close(c.fig)
        print(f"wrote {stem}.*")
    print("numbers used:", ", ".join(f"{k}={v}" for k, v in sorted(nums.used.items())))


if __name__ == "__main__":
    main()

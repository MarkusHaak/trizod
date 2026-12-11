#!/usr/bin/env python3
"""Supplementary Fig. S26 -- the atoms of a residue and their names in the release.

11 Dec 2026, author note ME-139 on the open bars of Fig. 2b: "Should we have a simple atom
representation somewhere explaining this?"

Panels
  a  One residue between its neighbours, with every hydrogen drawn. The residue is a
     lysine: its side chain reaches the zeta position and holds all three nuclei. The
     seven atom types that the G-score uses (backbone N, H, Calpha, Halpha and C', side
     chain Cbeta and Hbeta) are filled, as the filled bars of Fig. 2b; the other
     side-chain atoms are open, as the open bars. The carbonyl O carries no shift in the
     release; the neighbouring residues are grey.
  b  The rows of Fig. 2b with the atom names of the release (column ``atom_id`` of
     ``trizod_shifts.parquet``) and their shift counts, and the letters that name the
     positions in those atom names.
  c  Glycine and proline, the two residues that lack some of the seven atom types:
     glycine has two Halpha (HA2, HA3) and no Cbeta or Hbeta; proline has no amide H,
     because its side chain closes a ring on the backbone N (Cdelta-N). Drawn as in a.

Run:  uv run --extra figures --with pyarrow python scripts/figures/paper/supp_s26_residue_atoms.py \
          --out-dir <draft>/Figures/paper
Outputs: <out-dir>/S26.pdf and <out-dir>/suppfigs_a_data/S26_atom_names.csv.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_paper as sp
from fig2_composition import ATOM_ROWS

DATA_SUBDIR = "suppfigs_a_data"
W, H_TOP, H_C = sp.W_DOUBLE, 84.0, 48.0
H = H_TOP + 4.0 + H_C
A_BOX = (0.0, 0.0, 90.0, H_TOP)  # panel boxes: left, top, width, height (mm)
B_BOX = (94.0, 0.0, W - 94.0, H_TOP)
C_BOX = (0.0, H_TOP + 4.0, W, H_C)
A_TITLE = "The atoms of one residue"
B_TITLE = "Atom names in the release"
C_TITLE = "Glycine and proline lack some of the seven atom types"

GREY = "#A6A6A6"  # the neighbouring residues
BAND = "#EFEFEF"  # the backbone and side-chain bands
CHIP_H, CHIP_PAD, CHIP_R = 3.7, 0.65, 0.9  # atom chip height, side padding, corner (mm)
CAP_HALF = 0.88  # half the cap height of 7-pt Arial (mm): centres a label on its atom

# panel a geometry (mm from the panel's top-left corner)
YU, YB, YD = 18.0, 27.0, 36.0  # rows: above the backbone, the backbone, below it
X0, BL = 8.0, 10.0  # first backbone atom, backbone bond length
BX = {k: X0 + i * BL for i, k in enumerate(("CA-", "C-", "N", "CA", "C", "N+", "CA+"))}
XS, DH = BX["CA"], 8.0  # the side chain's column, its hydrogens' offset


def _ys(k: int) -> float:
    """Height of side-chain position k (1 = beta ... 5 = zeta)."""
    return YB + 9.0 + (k - 1) * 8.5


# atom: (label, x, y, kind); kind g = an atom type the G-score uses, o = another atom with
# shifts, x = no shift in the release, n = a neighbouring residue
ATOMS = {
    "CA-": ("Cα", BX["CA-"], YB, "n"), "C-": ("C′", BX["C-"], YB, "n"),
    "O-": ("O", BX["C-"], YD, "n"),
    "N": ("N", BX["N"], YB, "g"), "H": ("H", BX["N"], YU, "g"),
    "CA": ("Cα", XS, YB, "g"), "HA": ("Hα", XS, YU, "g"),
    "C": ("C′", BX["C"], YB, "g"), "O": ("O", BX["C"], YU, "x"),
    "N+": ("N", BX["N+"], YB, "n"), "H+": ("H", BX["N+"], YD, "n"),
    "CA+": ("Cα", BX["CA+"], YB, "n"),
}  # fmt: skip
for _k, (_c, _g) in enumerate(zip("βγδεζ", "BGDEZ"), start=1):
    _kind = "g" if _k == 1 else "o"
    _el = "N" if _g == "Z" else "C"
    ATOMS[_el + _g] = (_el + _c, XS, _ys(_k), _kind)
    _hn = (1, 2) if _g == "Z" else (2, 3)
    ATOMS["H" + _g + str(_hn[0])] = (f"H{_c}{_hn[0]}", XS - DH, _ys(_k), _kind)
    ATOMS["H" + _g + str(_hn[1])] = (f"H{_c}{_hn[1]}", XS + DH, _ys(_k), _kind)
ATOMS["HZ3"] = ("Hζ3", XS, _ys(6) - 1.0, "o")

BONDS = [  # (atom, atom, order)
    ("CA-", "C-", 1), ("C-", "O-", 2), ("C-", "N", 1), ("N", "H", 1), ("N", "CA", 1),
    ("CA", "HA", 1), ("CA", "C", 1), ("C", "O", 2), ("C", "N+", 1), ("N+", "H+", 1),
    ("N+", "CA+", 1), ("CA", "CB", 1), ("CB", "HB2", 1), ("CB", "HB3", 1),
    ("CB", "CG", 1), ("CG", "HG2", 1), ("CG", "HG3", 1), ("CG", "CD", 1),
    ("CD", "HD2", 1), ("CD", "HD3", 1), ("CD", "CE", 1), ("CE", "HE2", 1),
    ("CE", "HE3", 1), ("CE", "NZ", 1), ("NZ", "HZ1", 1), ("NZ", "HZ2", 1),
    ("NZ", "HZ3", 1),
]  # fmt: skip

# the backbone and side-chain bands, (left, top, width, height)
BB_BAND = (1.0, YU - 3.6, A_BOX[2] - 2.0, YB - YU + 7.0)
SC_BAND = (XS - 15.5, BB_BAND[1] + BB_BAND[3] + 1.0, 31.0, 0.0)
SC_BAND = (*SC_BAND[:3], _ys(6) + 2.8 - SC_BAND[1])

# panel b columns (mm from the panel's left edge) and rows
B_TYPE, B_NAMES, B_COUNT = 4.6, 17.0, None  # B_COUNT: right edge, set from the box
B_ROW0, B_STEP, B_GAP = 15.0, 5.0, 2.2

# panel c geometry (mm from the panel's top-left corner): rows, first N of each residue
C_YU, C_YB = 13.0, 22.0
C_GLY_X, C_PRO_X = 12.0, 92.0
C_DH_RING, C_H_SPREAD = 7.5, 38.0  # ring hydrogens: bond length, half angle (degrees)


def glycine_atoms(x: float) -> dict:
    """Glycine drawn as in panel a: Halpha3 takes the place of Cbeta."""
    return {
        "N": ("N", x, C_YB, "g"), "H": ("H", x, C_YU, "g"),
        "CA": ("Cα", x + BL, C_YB, "g"), "HA2": ("Hα2", x + BL, C_YU, "g"),
        "HA3": ("Hα3", x + BL, C_YB + 9.0, "g"),
        "C": ("C′", x + 2 * BL, C_YB, "g"), "O": ("O", x + 2 * BL, C_YU, "x"),
    }  # fmt: skip


GLY_BONDS = [("N", "H", 1), ("N", "CA", 1), ("CA", "HA2", 1), ("CA", "HA3", 1),
             ("CA", "C", 1), ("C", "O", 2)]  # fmt: skip


def proline_atoms(x: float) -> dict:
    """Proline: the ring N-Calpha-Cbeta-Cgamma-Cdelta as a regular pentagon below the
    backbone, each ring hydrogen pair spread about the outward direction, bent 10 degrees
    towards straight down; no amide H."""
    ring = {"CB": (1.309, 0.951), "CG": (0.5, 1.539), "CD": (-0.309, 0.951)}
    cx, cy = 0.5, 0.688  # the pentagon's centre, in bond lengths from N
    atoms = {
        "N": ("N", x, C_YB, "g"),
        "CA": ("Cα", x + BL, C_YB, "g"), "HA": ("Hα", x + BL, C_YU, "g"),
        "C": ("C′", x + 2 * BL, C_YB, "g"), "O": ("O", x + 2 * BL, C_YU, "x"),
    }  # fmt: skip
    for key, greek in (("CB", "β"), ("CG", "γ"), ("CD", "δ")):
        kind = "g" if key == "CB" else "o"
        rx, ry = ring[key]
        ax_, ay_ = x + rx * BL, C_YB + ry * BL
        atoms[key] = ("C" + greek, ax_, ay_, kind)
        th = math.degrees(math.atan2(ry - cy, rx - cx))
        th += math.copysign(min(10.0, abs(90.0 - th)), 90.0 - th)
        for n, sign in ((2, -1), (3, 1)):
            a = math.radians(th + sign * C_H_SPREAD)
            atoms[f"H{key[1]}{n}"] = (f"H{greek}{n}", ax_ + C_DH_RING * math.cos(a),
                                      ay_ + C_DH_RING * math.sin(a), kind)  # fmt: skip
    return atoms


PRO_BONDS = [("N", "CA", 1), ("CA", "HA", 1), ("CA", "C", 1), ("C", "O", 2),
             ("CA", "CB", 1), ("CB", "CG", 1), ("CG", "CD", 1), ("CD", "N", 1),
             ("CB", "HB2", 1), ("CB", "HB3", 1), ("CG", "HG2", 1), ("CG", "HG3", 1),
             ("CD", "HD2", 1), ("CD", "HD3", 1)]  # fmt: skip


def name_table() -> pd.DataFrame:
    """The rows of Fig. 2b (``fig2_composition.ATOM_ROWS``) with every atom name of the
    release in each, most frequent first, and its shift count."""
    import pyarrow.parquet as pq

    sh = pq.read_table(
        sp.PQ_SHIFTS, columns=["atom_id", "atom_type", "is_backbone"]
    ).to_pandas()
    is_bb = sh.is_backbone.astype(bool)
    bb = sh[is_bb].atom_id.astype(str).value_counts()
    rows = []
    for nuc, items in ATOM_ROWS.items():
        for label, atoms in items:
            if atoms is None:
                sub = sh[~is_bb & (sh.atom_type.astype(str) == nuc)]
                names = sub.atom_id.astype(str).value_counts()
                rows.append({"nucleus": nuc, "row": f"other {nuc}",
                             "scoring_atom_type": False,
                             "atom_ids": ";".join(names.index),
                             "shifts": int(names.sum())})  # fmt: skip
            else:
                rows.append({"nucleus": nuc, "row": label, "scoring_atom_type": True,
                             "atom_ids": ";".join(atoms),
                             "shifts": int(sum(bb.get(a, 0) for a in atoms))})  # fmt: skip
    out = pd.DataFrame(rows)
    assert int(out.shifts.sum()) == len(sh), "atom IDs outside the Fig. 2b rows"
    return out


def _mm_axes(fig, box):
    """An invisible axes over a panel, in mm from its top-left corner (y down)."""
    x0, y0, w, h = box
    ax = sp.axes_mm(fig, x0, y0, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    return ax


def _text_width(ax, t) -> float:
    """Width of text artist ``t`` in the mm units of ``ax``."""
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    (xa, _), (xb, _) = ax.transData.inverted().transform([[bb.x0, 0], [bb.x1, 0]])
    return abs(xb - xa)


def _chip(ax, x, y, label, kind, bg="white") -> None:
    """An atom label centred on (x, y): filled chip (g), open chip (o), plain text on a
    patch of background colour that hides the bonds (x, n)."""
    tc = {"g": "white", "o": sp.INK, "x": sp.INK_SOFT, "n": GREY}[kind]
    t = ax.text(x, y + CAP_HALF, label, ha="center", va="baseline",
                fontsize=sp.FS_BODY, color=tc, zorder=4)  # fmt: skip
    w = max(_text_width(ax, t) + 2 * CHIP_PAD, CHIP_H)
    kw = {
        "g": {"facecolor": sp.INK_SOFT, "edgecolor": "none", "lw": 0},
        "o": {"facecolor": "white", "edgecolor": sp.INK_SOFT, "lw": 0.6},
        "x": {"facecolor": bg, "edgecolor": "none", "lw": 0},
        "n": {"facecolor": bg, "edgecolor": "none", "lw": 0},
    }[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - CHIP_H / 2), w, CHIP_H,
                                boxstyle=f"round,pad=0,rounding_size={CHIP_R}",
                                zorder=3, **kw))  # fmt: skip


def _in_band(x, y) -> bool:
    for left, top, w, h in (BB_BAND, SC_BAND):
        if left <= x <= left + w and top <= y <= top + h:
            return True
    return False


def _bracket(ax, x0, x1, y, label, color) -> None:
    """A residue bracket: a line with end ticks, the label centred above it."""
    ax.plot([x0, x0, x1, x1], [y + 1.4, y, y, y + 1.4], color=color, lw=0.6,
            solid_capstyle="butt")  # fmt: skip
    ax.text((x0 + x1) / 2, y - 1.0, label, ha="center", va="baseline",
            fontsize=sp.FS_BODY, color=sp.INK if color == sp.INK_SOFT else color)  # fmt: skip


def _draw_structure(ax, atoms, bonds, stubs, bg) -> None:
    """Bonds under the atom chips (a bond to a neighbouring residue grey), grey stubs to
    the next residue (atom key, x of the stub's end), then the chips; ``bg(x, y)`` is the
    background colour at an atom."""
    for a, b, order in bonds:
        (_, xa, ya, ka), (_, xb, yb, kb) = atoms[a], atoms[b]
        col = GREY if "n" in (ka, kb) else sp.INK_SOFT
        offs = (0.0,) if order == 1 else (-0.45, 0.45)
        horiz = abs(ya - yb) < abs(xa - xb)
        for o in offs:
            dx, dy = (0.0, o) if horiz else (o, 0.0)
            ax.plot([xa + dx, xb + dx], [ya + dy, yb + dy], color=col, lw=0.7, zorder=1,
                    solid_capstyle="butt")  # fmt: skip
    for key, end in stubs:
        _, x, y, _ = atoms[key]
        ax.plot([x, end], [y, y], color=GREY, lw=0.7, zorder=1)
    for label, x, y, kind in atoms.values():
        _chip(ax, x, y, label, kind, bg=bg(x, y))


def draw_a(fig, box, letter="a", title=A_TITLE):
    """The residue drawing (see the module docstring)."""
    ax = _mm_axes(fig, box)
    for left, top, w, h in (BB_BAND, SC_BAND):
        ax.add_patch(FancyBboxPatch((left, top), w, h,
                                    boxstyle="round,pad=0,rounding_size=1.5",
                                    facecolor=BAND, edgecolor="none", zorder=0))  # fmt: skip
    ax.text(BB_BAND[0] + BB_BAND[2] - 1.5, YU + CAP_HALF, "backbone", ha="right",
            va="baseline", fontsize=sp.FS_BODY, color=sp.INK_SOFT)  # fmt: skip
    ax.text(SC_BAND[0] + 1.6, SC_BAND[1] + SC_BAND[3] / 2, "side chain", ha="center",
            va="center", rotation=90, fontsize=sp.FS_BODY, color=sp.INK_SOFT)  # fmt: skip
    _draw_structure(ax, ATOMS, BONDS,
                    [("CA-", BB_BAND[0] + 0.8), ("CA+", BX["CA+"] + 5.5)],
                    lambda x, y: BAND if _in_band(x, y) else "white")  # fmt: skip
    # residue brackets
    mid_l, mid_r = (BX["C-"] + BX["N"]) / 2, (BX["C"] + BX["N+"]) / 2
    yb = BB_BAND[1] - 3.2
    _bracket(ax, BB_BAND[0] + 0.5, mid_l - 1.0, yb, "residue i−1", GREY)
    _bracket(ax, mid_l + 1.0, mid_r - 1.0, yb, "residue i (lysine)", sp.INK_SOFT)
    _bracket(ax, mid_r + 1.0, BX["CA+"] + 5.5, yb, "residue i+1", GREY)
    # key, right of the side chain
    kx, ky = SC_BAND[0] + SC_BAND[2] + 4.0, _ys(2) + 1.0
    key = [
        ("g", "atom types of the G-score", "(filled bars in Fig. 2b)"),
        ("o", "other atoms", "(open bars in Fig. 2b)"),
        ("x", "no shifts in the release", None),
    ]
    for i, (kind, l1, l2) in enumerate(key):
        y = ky + i * 9.0
        if kind == "x":
            ax.text(kx + 1.75, y + CAP_HALF, "O", ha="center", va="baseline",
                    fontsize=sp.FS_BODY, color=sp.INK_SOFT)  # fmt: skip
        else:
            kw = ({"facecolor": sp.INK_SOFT, "edgecolor": "none", "lw": 0} if kind == "g"
                  else {"facecolor": "white", "edgecolor": sp.INK_SOFT, "lw": 0.6})  # fmt: skip
            ax.add_patch(FancyBboxPatch((kx, y - 1.5), 3.5, 3.0,
                                        boxstyle=f"round,pad=0,rounding_size={CHIP_R}",
                                        **kw))  # fmt: skip
        ax.text(kx + 5.2, y + CAP_HALF, l1, ha="left", va="baseline",
                fontsize=sp.FS_BODY, color=sp.INK)  # fmt: skip
        if l2:
            ax.text(kx + 5.2, y + CAP_HALF + 3.6, l2, ha="left", va="baseline",
                    fontsize=sp.FS_BODY, color=sp.INK_SOFT)  # fmt: skip
    sp.fig_label(fig, letter, box[0], box[1])
    if title:
        sp.panel_title(fig, title, box[0] + 3.4, box[1])
    return ax


def _names_text(names: list[str], scoring: bool) -> str:
    if scoring or len(names) <= 4:
        return ", ".join(names)
    return f"{', '.join(names[:2])}, … ({len(names)} names)"


def draw_b(fig, box, tab: pd.DataFrame, letter="b", title=B_TITLE):
    """The atom-name table (see the module docstring)."""
    ax = _mm_axes(fig, box)
    w = box[2]
    xc = w - 0.5  # right edge of the counts
    hy = B_ROW0 - 6.0
    for x, s, ha in ((0.0, "Atom type", "left"), (B_NAMES, "Names (column atom_id)", "left"),
                     (xc, "Shifts", "right")):  # fmt: skip
        ax.text(x, hy, s, ha=ha, va="baseline", fontsize=sp.FS_BODY, color=sp.INK_SOFT)
    ax.plot([0, w], [hy + 1.6, hy + 1.6], color=sp.INK_SOFT, lw=0.5)
    y, prev = B_ROW0, None
    for r in tab.itertuples():
        if prev is not None and r.nucleus != prev:
            y += B_GAP
            ax.plot(
                [0, w], [y - B_STEP + 1.5, y - B_STEP + 1.5], color="#D9D9D9", lw=0.4
            )
        kw = ({"facecolor": sp.INK_SOFT, "edgecolor": "none", "lw": 0}
              if r.scoring_atom_type
              else {"facecolor": "white", "edgecolor": sp.INK_SOFT, "lw": 0.6})  # fmt: skip
        ax.add_patch(Rectangle((0.0, y - 2.2), 3.2, 2.6, **kw))
        ax.text(B_TYPE, y, r.row, ha="left", va="baseline", fontsize=sp.FS_BODY,
                color=sp.INK)  # fmt: skip
        ax.text(B_NAMES, y, _names_text(r.atom_ids.split(";"), r.scoring_atom_type),
                ha="left", va="baseline", fontsize=sp.FS_BODY, color=sp.INK)  # fmt: skip
        ax.text(xc, y, f"{r.shifts:,}", ha="right", va="baseline", fontsize=sp.FS_BODY,
                color=sp.INK)  # fmt: skip
        y += B_STEP
        prev = r.nucleus
    ax.plot([0, w], [y - B_STEP + 1.6, y - B_STEP + 1.6], color=sp.INK_SOFT, lw=0.5)
    ax.text(B_TYPE, y + 0.6, "all", ha="left", va="baseline", fontsize=sp.FS_BODY,
            color=sp.INK)  # fmt: skip
    ax.text(xc, y + 0.6, f"{int(tab.shifts.sum()):,}", ha="right", va="baseline",
            fontsize=sp.FS_BODY, color=sp.INK)  # fmt: skip
    ly = y + 8.0
    ax.text(0.0, ly, "The letter after the element names the position:", ha="left",
            va="baseline", fontsize=sp.FS_BODY, color=sp.INK_SOFT)  # fmt: skip
    pairs = list(zip("ABGDEZH", "αβγδεζη"))
    step = w / len(pairs)
    for i, (latin, greek) in enumerate(pairs):
        ax.text(i * step, ly + 4.2, f"{latin} = {greek}", ha="left", va="baseline",
                fontsize=sp.FS_BODY, color=sp.INK)  # fmt: skip
    sp.fig_label(fig, letter, box[0], box[1])
    if title:
        sp.panel_title(fig, title, box[0] + 3.4, box[1])
    return ax


def draw_c(fig, box, letter="c", title=C_TITLE):
    """Glycine and proline (see the module docstring), each with its notes at the right."""
    ax = _mm_axes(fig, box)
    white = lambda x, y: "white"  # noqa: E731
    parts = [
        (C_GLY_X, glycine_atoms(C_GLY_X), GLY_BONDS, "glycine",
         ["two Hα (HA2, HA3),", "no Cβ and no Hβ"]),
        (C_PRO_X, proline_atoms(C_PRO_X), PRO_BONDS, "proline",
         ["no amide H: the side", "chain closes a ring", "on the backbone N"]),
    ]  # fmt: skip
    for x, atoms, bonds, name, notes in parts:
        _draw_structure(
            ax, atoms, bonds, [("N", x - 5.5), ("C", x + 2 * BL + 5.5)], white
        )
        _bracket(ax, x - 3.0, x + 2 * BL + 3.0, C_YU - 5.5, name, sp.INK_SOFT)
        for i, line in enumerate(notes):
            ax.text(x + 2 * BL + 10.0, C_YB - 3.0 + i * 3.8 + CAP_HALF, line, ha="left",
                    va="baseline", fontsize=sp.FS_BODY, color=sp.INK)  # fmt: skip
    sp.fig_label(fig, letter, box[0], box[1])
    if title:
        sp.panel_title(fig, title, box[0] + 3.4, box[1])
    return ax


def main():
    """Count the atom names, draw S26 and write ``S26_atom_names.csv``."""
    sp.parse_args(sp.cli(__doc__))
    data_out = sp.out_dir(DATA_SUBDIR)
    tab = name_table()
    print(tab.drop(columns="atom_ids").to_string(index=False))
    fig = sp.figure(W, H)
    draw_a(fig, A_BOX)
    draw_b(fig, B_BOX, tab)
    draw_c(fig, C_BOX)
    print(f"wrote {sp.save(fig, 'S26')}")
    data_out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(data_out / "S26_atom_names.csv", index=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fig. 2a -- one chain record: shifts and G-score for each residue, a card for the chain.

Fig. 2a (``fig2a_record.pdf``, 112 x 57 mm) since the dataset-first layout of 8 Dec 2026;
until then Fig. 1b (``fig1b.pdf``).

10 Dec 2026 (results-story redesign, author decision): two tracks instead of four, and a
statement title beside the letter ("One chain: shifts and labels for each residue,
conditions for the chain"). The side-chain track (Fig. 2b counts those shifts), the shift
count k (it repeated the barcode), the crosses at the unscored end residues and the
two-table icon are gone; the barcode rows follow the order of Fig. 2b; the G-score track
has the paper's one G grammar; the card lists the chain's columns in blocks. The size
went from 105 x 73 mm to 112 x 57 mm.

One chain of the release, drawn the way a model sees it. Two tracks share one residue
axis:

1. **Shifts** -- which of the seven atom types the G-score uses (H, Hα, Hβ, Cα, Cβ, C′,
   N, the rows of Fig. 2b) carry a deposited shift at each residue (shift table,
   ``is_backbone`` rows; HA2/HA3 count as Hα and HB/HB1/HB2/HB3 as Hβ);
2. **G-score** -- the released label (chain table ``gscores``), with one dotted line at
   the binary cut ``style_paper.G_DIS`` and the words "ordered" and "disordered" inside
   the track, below and above it; residues the release does not score (``mask`` false,
   the two end residues of this chain) have no line.

A card beside the tracks lists the chain's columns from the chain table: ``id``, the
protein name, the first residues of the sequence and its length; a block "Conditions" (pH,
temperature, ionic strength, pressure); a block "State" (physical state, bound,
cosolvent, membrane mimetic: the classes named when ``style_paper.membrane_sample`` calls
the sample a membrane mimetic, else "none"); then tier and split.

**The example is chosen by a fixed rule** (story blueprint 6.1; :func:`select_example`),
never by hand:

* a strict-tier training representative (``split`` = train, ``train_tier`` = strict) of
  60-150 residues;
* at least 95 % of its residues scored (``mask``);
* 15-60 % of its scored residues with G >= G_DIS, and a run of at least 10 consecutive
  scored residues with G >= G_DIS (an unscored residue ends a run);
* physical state native, not bound (``is_bound`` false);
* among these, the most backbone shift types (``bbshift_types_post``), then the longest
  disordered run, then the smallest ``id``.

The strict tier accepts no imputed pH, temperature or ionic strength, so the card shows
deposited values only; the script checks this against the raw sample-condition lists
(``paper_raw_scan.chain_conditions``) when the raw-scan cache exists.

Inputs (read-only): the release Parquet (chain table) and the shift Parquet, filtered on
the chosen ``id``; the raw-scan cache of ``paper_raw_scan.py`` (optional check).

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig1b_record.py \
        --out-dir <draft>/Figures/paper
Outputs: ``<out-dir>/fig2a_record.pdf`` (vector, ``FIG_W`` x ``FIG_H`` = 112 x 57 mm,
placed at 1:1 in the first row of Fig. 2 beside ``fig2b_shifts.pdf`` (45 x 57 mm) from
``fig2_composition.py``); ``<out-dir>/source_data/fig1b.csv`` (one row per residue of the
chosen chain, with its ``id``; it keeps the side-chain shift count and k, no longer
drawn) and ``<out-dir>/source_data/fig1b_rule.csv`` (every chain that meets the rule,
ranked, the chosen one flagged). The source-data files keep the names of the old figure
number. The chosen ``id``, the number of qualifying chains and the card are printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_paper as sp

# ----------------------------------------------------------------------------------
# the selection rule (blueprint 6.1)
# ----------------------------------------------------------------------------------
RULE = {
    "tier": "strict",
    "len_min": 60,
    "len_max": 150,
    "min_scored_frac": 0.95,
    "dis_frac_min": 0.15,
    "dis_frac_max": 0.60,
    "min_run": 10,
    "physical_state": "native",
}
RULE_COLUMNS = [
    "id",
    "entity_name",
    "sequence",
    "length",
    "gscores",
    "mask",
    "split",
    "train_tier",
    "physical_state",
    "is_bound",
    "bbshift_types_post",
]

# backbone atom types of the scorer, in the order of the barcode (top to bottom): the rows
# of Fig. 2b, grouped by nucleus (10 Dec 2026; H, N, Cα, Cβ, C′, Hα, Hβ until then)
BB_ROWS = [
    ("H", ("H",)),
    ("Hα", ("HA", "HA2", "HA3")),
    ("Hβ", ("HB", "HB1", "HB2", "HB3")),
    ("Cα", ("CA",)),
    ("Cβ", ("CB",)),
    ("C′", ("C",)),
    ("N", ("N",)),
]

# Plain-language protein names for the card. The Parquet's entity_name is the depositor's
# label (e.g. "MenV_P_267_388"); a chain without an entry here shows its entity_name.
PLAIN_NAMES = {
    "27634_1_1_1": ("Menangle virus phosphoprotein,", "C-terminal region"),
}


def longest_run(g: np.ndarray, m: np.ndarray, cut: float = sp.G_DIS) -> tuple[int, int]:
    """Longest run of consecutive scored residues with G >= ``cut``: (length, 0-based start)."""
    best, best_start, cur, start = 0, -1, 0, 0
    for i, (gi, mi) in enumerate(zip(g, m)):
        if mi and np.isfinite(gi) and gi >= cut:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def select_example(df: pd.DataFrame | None = None) -> tuple[str, pd.DataFrame]:
    """Apply the Fig. 2a rule; return the chosen ``id`` and every qualifying chain, ranked.

    ``make_numbers.py`` can import this to quote the chosen chain and the number of
    qualifying chains (``len(table)``).
    """
    if df is None:
        df = sp.load_main(columns=RULE_COLUMNS)
    c = df[
        (df.split == "train")
        & (df.train_tier == RULE["tier"])
        & df.length.between(RULE["len_min"], RULE["len_max"])
        & (df.physical_state == RULE["physical_state"])
        & (~df.is_bound.astype(bool))
    ]
    rows = []
    for _, r in c.iterrows():
        if r["gscores"] is None or r["mask"] is None:
            continue
        g = sp.arr(r["gscores"])
        m = np.asarray(r["mask"], bool)
        n_scored = int(m.sum())
        if n_scored == 0:
            continue
        dis = float((g[m] >= sp.G_DIS).mean())
        run, start = longest_run(g, m)
        rows.append(
            {
                "id": r["id"],
                "entity_name": r["entity_name"],
                "length": int(r["length"]),
                "n_scored": n_scored,
                "scored_frac": n_scored / int(r["length"]),
                "disordered_frac": dis,
                "longest_disordered_run": run,
                "run_first_residue": start + 1,
                "bbshift_types_post": int(r["bbshift_types_post"]),
            }
        )
    t = pd.DataFrame(rows)
    t = t[
        (t.scored_frac >= RULE["min_scored_frac"])
        & t.disordered_frac.between(RULE["dis_frac_min"], RULE["dis_frac_max"])
        & (t.longest_disordered_run >= RULE["min_run"])
    ]
    t = t.sort_values(
        ["bbshift_types_post", "longest_disordered_run", "id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    if t.empty:
        raise SystemExit("no chain meets the Fig. 2a rule")
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    t["chosen"] = t["rank"] == 1
    return str(t.id.iloc[0]), t


# ----------------------------------------------------------------------------------
# the record of one chain
# ----------------------------------------------------------------------------------
def load_record(cid: str) -> tuple[pd.Series, pd.DataFrame]:
    """The chain-table row of ``cid`` and its per-residue table (the two tracks, plus the
    side-chain shift count and k of the Source Data)."""
    import pyarrow.parquet as pq

    row = pq.read_table(sp.PQ_MAIN, filters=[("id", "==", cid)]).to_pandas().iloc[0]
    sh = pq.read_table(
        sp.PQ_SHIFTS,
        columns=["id", "seq_id", "atom_id", "is_backbone"],
        filters=[("id", "==", cid)],
    ).to_pandas()
    L = int(row["length"])
    res = pd.DataFrame(
        {
            "id": cid,
            "residue": np.arange(1, L + 1),
            "aa": list(row["sequence"]),
        }
    )
    bb = sh[sh.is_backbone.astype(bool)]
    for _, atoms in BB_ROWS:
        have = set(bb.seq_id[bb.atom_id.isin(atoms)].astype(int))
        res[f"bb_{atoms[0]}"] = [int(i in have) for i in res.residue]
    sc = sh[~sh.is_backbone.astype(bool)].groupby("seq_id").size()
    res["n_sidechain_shifts"] = [int(sc.get(i, 0)) for i in res.residue]
    res["k"] = np.asarray(row["k"], int)
    res["gscore"] = sp.arr(row["gscores"])
    res["mask"] = np.asarray(row["mask"], bool)
    res.loc[~res["mask"], "gscore"] = np.nan  # the release scores only masked residues
    return row, res


def deposited_check(row: pd.Series) -> str:
    """Check that pH, temperature, ionic strength and pressure are in the raw condition list."""
    try:
        import paper_raw_scan as prs
    except ImportError:  # pragma: no cover
        return "raw-scan module not importable; check skipped"
    if not prs.cache_file("raw_scan").exists():
        return f"raw-scan cache {prs.cache_file('raw_scan')} missing; check skipped"
    raw = prs.scan_raw()
    c = prs.chain_conditions(raw, row["entry_id"], row["st_id"])
    if c is None:
        return "no raw condition list resolved for this chain"
    missing = [k for k in ("ph", "temp", "ionic", "pressure_raw") if c.get(k) is None]
    return (
        "all deposited"
        if not missing
        else f"NOT deposited (imputed or absent in the release): {missing}"
    ) + (
        f" (raw: pH {c.get('ph')}, T {c.get('temp')}, ionic {c.get('ionic')}, "
        f"pressure {c.get('pressure_raw')})"
    )


def card_rows(row: pd.Series) -> list[tuple]:
    """``(key, value, marker)`` rows of the card; ``None`` separates the groups
    (conditions, state, tier and split; their labels are ``CARD_BLOCKS``)."""

    def num(v, fmt):
        return "not deposited" if v is None or not np.isfinite(v) else fmt.format(v)

    mem = row["membrane_mimetic"]
    # the classes are named only when the sample counts as a membrane mimetic: from the
    # 2026-11-17 build on, membrane_mimetic also names a sub-CMC additive (style_paper)
    if not bool(sp.membrane_sample(row.to_frame().T).iloc[0]):
        mem = None
    state = row["physical_state"]
    return [
        ("pH", num(row["ph"], "{:.1f}"), None),
        ("Temperature", num(row["temperature"], "{:.0f} K"), None),
        ("Ionic strength", num(row["ionic_strength"], "{:.3f} M"), None),
        ("Pressure", num(row["pressure_bar"], "{:.1f} bar"), None),
        None,
        ("Physical state", state if isinstance(state, str) else "not stated", None),
        ("Bound", "yes" if bool(row["is_bound"]) else "no", None),
        ("Cosolvent", "yes" if bool(row["cosolvent_evidence"]) else "none", None),
        ("Membrane mimetic", mem if isinstance(mem, str) and mem else "none", None),
        None,
        ("Tier", str(row["train_tier"]), "tier"),
        ("Split", {"train": "training"}.get(row["split"], str(row["split"])), "split"),
    ]


# ----------------------------------------------------------------------------------
# plot
# ----------------------------------------------------------------------------------
# Fig. 2 layout (results-story redesign, 10 Dec 2026): this panel (112 x 57 mm) beside
# panel b (fig2b_shifts.pdf, 45 x 57 mm, fig2_composition.py), 3 mm apart, both placed at
# 1:1; widths from the approved mock (previews/after/fig2_mock.py). (105 x 73 mm beside
# fig2b_repeats.pdf from 8 Dec 2026; Fig. 1b, beside the scale panel fig1c.pdf, until then.)
OUT_NAME, LETTER = "fig2a_record", "a"  # fig1b.pdf, letter b, until 8 Dec 2026
DATA_NAME = "fig1b"  # its source data, source_data/fig1b.csv and fig1b_rule.csv
# 11 Dec 2026 (author note ME-155): "One chain: shifts and labels for each residue,
# conditions for the chain" until then
TITLE = "One example chain"
FIG_W, FIG_H = 112.0, 57.0
# 11 Dec 2026 (author notes ME-132 and ME-131 on page ad089afcb0): the tracks run to 3 mm
# before the card, the words "ordered" and "disordered" sit inside the G track, and the
# track draws only the binary cut G_DIS (posterior 0.5); Fig. 3b keeps all three cuts
X0, X1 = 7.5, 70.5  # track area, mm from the left edge
CARD_X0, CARD_X1 = 73.5, 112.0  # the card
ROW_PITCH = 2.8  # mm per atom-type row of the barcode
# tracks: (top, height) in mm from the top edge; each header's baseline sits 1.0 mm above
# its track
TRACKS = {
    "bb": (9.4, len(BB_ROWS) * ROW_PITCH),
    "g": (33.2, 16.8),
}
# the residue axis, 50.0 mm from the top; panel b (fig2b_shifts) puts its x axis on the
# same line
AXIS_BOTTOM = TRACKS["g"][0] + TRACKS["g"][1]
# 11 Dec 2026 (author note C22 on page ad089afcb0): the header names the atoms, the
# backbone plus Cβ and Hβ, instead of "atom types the G-score uses" (the caption says so)
HEADERS = {
    "bb": "Shifts (backbone atoms, Cβ and Hβ)",
    "g": "G-score (disorder label)",
}
CELL_ON = sp.INK_SOFT  # a deposited backbone shift
CELL_OFF = "#EFEFEF"  # the row background: no shift (a neutral, not an entity colour)
# white with a light outline (a neutral), as the boxes of Fig. 1a (fig1a_overview.tex)
CARD_FILL, CARD_LINE = "white", sp.CAT["light"]
CARD_TOP = 4.4  # mm from the top edge; the card's bottom follows its last line
PITCH = 3.0  # mm between card lines (7 pt text, 1.2 x leading)
CARD_BLOCKS = ("Conditions", "State", None)  # the labels of card_rows' groups
SEQ_SHOWN = 13  # residues of the sequence on the card


def _fx(x_mm: float) -> float:
    """Figure fraction of ``x_mm`` mm from the left edge."""
    return x_mm / FIG_W


def _fy(y_mm_from_top: float) -> float:
    """Figure fraction of ``y_mm_from_top`` mm below the top edge."""
    return 1 - y_mm_from_top / FIG_H


def _text(fig, x_mm, y_mm, s, color=sp.INK, **kw):
    """7 pt text with its baseline ``y_mm`` below the top edge."""
    kw.setdefault("fontsize", sp.FS_BODY)
    kw.setdefault("va", "baseline")
    return fig.text(_fx(x_mm), _fy(y_mm), s, color=color, **kw)


def _rule(fig, x0_mm: float, x1_mm: float, y_mm: float) -> None:
    """A light horizontal rule of the card from ``x0_mm`` to ``x1_mm``."""
    from matplotlib.lines import Line2D

    fig.add_artist(
        Line2D(
            [_fx(x0_mm), _fx(x1_mm)],
            [_fy(y_mm), _fy(y_mm)],
            transform=fig.transFigure,
            color=CARD_LINE,
            lw=0.5,
        )
    )


def _axes(fig, top_mm: float, h_mm: float):
    """Axes over the track area (``X0`` to ``X1``), ``h_mm`` high from ``top_mm``."""
    return fig.add_axes([_fx(X0), _fy(top_mm + h_mm), (X1 - X0) / FIG_W, h_mm / FIG_H])


def _residue_axis(ax, L: int, labels: bool) -> None:
    """The shared residue axis of a track (ticks and labels only on the last track)."""
    ax.set_xlim(0.5, L + 0.5)
    ax.set_xticks([t for t in (1, 20, 40, 60, 80, 100, 120, 140) if t <= L])
    if not labels:
        ax.tick_params(axis="x", length=0, labelbottom=False)


def draw_tracks(fig, res: pd.DataFrame) -> None:
    """The two residue tracks of the record (headers, then shifts and G-score)."""
    L = len(res)
    x = res.residue.to_numpy()
    for key, (top, _) in TRACKS.items():
        _text(fig, X0, top - 1.0, HEADERS[key])
    _backbone_track(fig, res, x, L)
    _g_track(fig, res, x, L)


def _backbone_track(fig, res: pd.DataFrame, x: np.ndarray, L: int) -> None:
    """Track 1, shifts: one row per atom type, a dark cell where a shift is deposited."""
    from matplotlib.patches import Rectangle

    top, h = TRACKS["bb"]
    ax = _axes(fig, top, h)
    n = len(BB_ROWS)
    ax.set_ylim(n - 0.5, -0.5)
    for j, (_, atoms) in enumerate(BB_ROWS):
        ax.add_patch(
            Rectangle((0.5, j - 0.36), L, 0.72, facecolor=CELL_OFF, lw=0, zorder=1)
        )
        for xi in x[res[f"bb_{atoms[0]}"].to_numpy() == 1]:
            ax.add_patch(
                Rectangle(
                    (xi - 0.42, j - 0.36), 0.84, 0.72, facecolor=CELL_ON, lw=0, zorder=2
                )
            )
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for lab, _ in BB_ROWS])
    ax.tick_params(axis="y", length=0, pad=1.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    _residue_axis(ax, L, labels=False)


def _g_track(fig, res: pd.DataFrame, x: np.ndarray, L: int) -> None:
    """Track 2, G-score: one dotted line at the binary cut G_DIS, y ticks 0 / G_DIS / 1,
    "disordered" inside the track just above the line and "ordered" just below it, both at
    the left. The line has a gap where
    the release scores no residue (the end residues of this chain; crosses below G = 0
    until 10 Dec 2026)."""
    top, h = TRACKS["g"]
    ax = _axes(fig, top, h)
    g = res.gscore.to_numpy()
    ax.axhline(sp.G_DIS, zorder=1, **sp.CUT_KW)
    ax.plot(x, g, color=sp.INK, lw=1.0, zorder=3, solid_joinstyle="round")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, sp.G_DIS, 1])
    ax.set_yticklabels(["0", f"{sp.G_DIS:g}", "1"])
    _residue_axis(ax, L, labels=True)
    ax.set_xlabel("Residue", labelpad=1.0)
    pad = 1.0 / 25.4 * 72  # 1 mm inside the frame, in points
    # both words at the left (11 Dec 2026, author note ME-154: "disordered" at the right read
    # as if the right part of the chain were disordered)
    for xa, y, word, ha, va, dy in (
        (0, sp.G_DIS, "disordered", "left", "bottom", pad),
        (0, sp.G_DIS, "ordered", "left", "top", -pad),
    ):
        ax.annotate(
            word,
            (xa, y),
            xycoords=("axes fraction", "data"),
            xytext=(-pad if ha == "right" else pad, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            color=sp.INK_SOFT,
        )


def draw_card(fig, row: pd.Series, top: float = CARD_TOP) -> float:
    """Key-value card (chain table) from ``top`` down; returns its bottom edge (mm).

    ``id``, the protein name, the start of the sequence and its length; then the groups
    of :func:`card_rows`, each after a rule that carries its label (``CARD_BLOCKS``)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Rectangle

    kx = CARD_X0 + 1.8  # keys (the name's first line ends 1.6 mm from the right edge)
    vx = CARD_X0 + 24.6  # values ("Membrane mimetic" is 21.3 mm at 7 pt)
    rx = CARD_X1 - 2.0  # right end of the rules
    cid = str(row["id"])
    # first line 1.5 mm below the card's top edge (cap height 1.7 mm at 7 pt)
    yy = top + 1.5 + 1.7
    _text(fig, kx, yy, "id", color=sp.INK_SOFT)
    _text(fig, kx + 3.6, yy, cid, fontweight="bold")
    for part in PLAIN_NAMES.get(cid, (str(row["entity_name"]),)):
        yy += PITCH
        _text(fig, kx, yy, part)
    yy += PITCH
    seq = str(row["sequence"])
    head = seq[:SEQ_SHOWN] + ("…" if len(seq) > SEQ_SHOWN else "")
    _text(fig, kx, yy, f"{head} ({len(seq)} aa)", color=sp.INK_SOFT)

    groups: list[list[tuple]] = [[]]
    for r in card_rows(row):
        if r is None:
            groups.append([])
        else:
            groups[-1].append(r)
    assert len(groups) == len(CARD_BLOCKS), "card_rows and CARD_BLOCKS disagree"
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    for label, rows in zip(CARD_BLOCKS, groups):
        if label:  # a rule that starts after the block's label, at its mid-height
            yy += PITCH + 0.5
            t = _text(fig, kx, yy, label)
            x_end = t.get_window_extent(rnd).x1 / fig.dpi / sp.MM
            _rule(fig, x_end + 1.0, rx, yy - 0.85)
        else:  # a plain rule
            yy += 1.4
            _rule(fig, kx, rx, yy)
            yy -= PITCH - 2.6  # the next baseline 2.6 mm below the rule
        for key, val, mark in rows:
            yy += PITCH
            _text(fig, kx, yy, key, color=sp.INK_SOFT)
            x = vx
            if mark == "tier":
                fig.add_artist(
                    Rectangle(
                        (_fx(x), _fy(yy)),
                        2.0 / FIG_W,
                        2.0 / FIG_H,
                        transform=fig.transFigure,
                        facecolor=sp.TIER_COLORS.get(val, sp.INK),
                        lw=0,
                    )
                )
                x += 2.8
            elif mark == "split":
                fig.add_artist(
                    Line2D(
                        [_fx(x + 1.0)],
                        [_fy(yy - 0.9)],
                        transform=fig.transFigure,
                        **sp.marker_kw("train", ms=4.0),
                    )
                )
                x += 2.8
            _text(fig, x, yy, val)
    bottom = yy + 0.5 + 1.4  # descender, then the padding of the top
    if bottom > FIG_H - 0.2:
        raise SystemExit(f"Fig. 2a card ends at {bottom:.1f} mm, below the panel")
    fig.add_artist(
        FancyBboxPatch(
            (_fx(CARD_X0 + 0.3), _fy(bottom)),
            (CARD_X1 - CARD_X0 - 0.6) / FIG_W,
            (bottom - top) / FIG_H,
            boxstyle="round,pad=0,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor=CARD_FILL,
            edgecolor=CARD_LINE,
            lw=0.4,
            zorder=0,
        )
    )
    return bottom


def plot(row: pd.Series, res: pd.DataFrame, out_name: str = OUT_NAME) -> None:
    """Fig. 2a: the tracks, the card, the letter and the title, saved as
    ``<out_name>.pdf``."""
    fig = sp.figure(FIG_W, FIG_H)
    draw_tracks(fig, res)
    draw_card(fig, row)
    sp.fig_label(fig, LETTER, 0.0, 0.0)
    sp.panel_title(fig, TITLE, 3.4, 0.0)
    sp.save(fig, out_name)


# ----------------------------------------------------------------------------------
def main() -> None:
    ap = sp.cli(__doc__)
    args = sp.parse_args(ap)

    cid, table = select_example()
    print(f"Fig. 2a rule: {len(table)} chains qualify; chosen {cid}")
    print(table.head(8).to_string(index=False))
    row, res = load_record(cid)
    print("deposited conditions:", deposited_check(row))
    for r in card_rows(row):
        if r is not None:
            print(f"  {r[0]:18s} {r[1]}")

    sd = args.out_dir / "source_data"
    sd.mkdir(parents=True, exist_ok=True)
    res.to_csv(sd / f"{DATA_NAME}.csv", index=False)
    table.to_csv(sd / f"{DATA_NAME}_rule.csv", index=False)
    plot(row, res, OUT_NAME)
    print(
        f"wrote {args.out_dir / (OUT_NAME + '.pdf')}, {sd / (DATA_NAME + '.csv')}, "
        f"{sd / (DATA_NAME + '_rule.csv')}"
    )


if __name__ == "__main__":
    main()

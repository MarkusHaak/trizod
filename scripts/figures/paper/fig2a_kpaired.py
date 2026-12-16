#!/usr/bin/env python3
"""Fig. 3a (Fig. 3b until 8 Dec 2026, Fig. 2b on 11 Nov, Fig. 2a before) -- same residue,
different shift count.

For every sequence carried by non-bound chains from at least two BMRB entries,
draw up to 30 chain pairs (seeded), drop same-entry pairs and identical-data
re-depositions (``fig3_replicates.redeposition_pairs``; dropped after the seeded draw, like
same-entry pairs, since 19 Nov 2026), and compare each
co-scored residue: dZ and dG are the higher-k chain minus the lower-k chain at
that residue, and dk = |k_a - k_b|. Residues are split by the replicate
consensus (median G over all chains with that sequence) at the paper's cuts: ordered
G < ``style_paper.G_ORD``, (confidently) disordered G >= ``style_paper.G_CONF``, the rest
intermediate and not drawn (ordered < 0.3 and disordered > 0.7 until 17 Nov 2026). The
dk = 0 bin is the built-in null.

This is a faithful port of the scratch analysis ``trust_first/kpaired.py``
(the source of the writing plan's preview numbers and of the ``\\kpair*``
macros in ``numbers.tex``, which ``scripts/manuscript/make_numbers.py``
recomputes with the same code): same pair sampling (``random.Random(0)`` over
``groupby('sequence')`` order), same bins; the consensus classes use the shared cuts.

The gap of each score is its median difference between ordered and confidently
disordered residues in the pairs: gap_Z = median Zmean (ordered) - median Zmean
(disordered) and gap_G = median Gmean (disordered) - median Gmean (ordered), where Zmean
and Gmean are the mean of the two chains' scores at the residue (:func:`gaps`; 10.17 and
0.786 on the build of record). The panel draws each score's dZ or dG as a percentage of its
own gap (:func:`pct_of_gap`), so Z and G share one y axis and an equal height is an equal
share of each label's range.

10 Dec 2026 (results-story redesign, author decision): one axes instead of two, ordered
residues only. Z as open squares and G as filled circles (``style_paper.CONTRAST``, both in
ink), medians with interquartile bars against the dk bins, each named by a direct label at
its line end, no key; a one-line statement title beside the letter. The disordered control
left the artwork; its numbers stay in the Source Data and in the printed output (the text
cites them through the ``\\kpairDGDisordered*`` macros, which ``make_numbers.py``
computes from :func:`residue_pairs`). The panel is 72 mm wide, beside the 86 mm Fig.
3b. Until then: two axes (Z left, G right) each scaled to the same share of its gap,
106 x 52 mm (story-blueprint redesign of 12 Nov 2026), with the open-square disordered
control beside the ordered residues.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig2a_kpaired.py \\
        --out-dir <draft>/Figures/paper
Outputs: <out-dir>/fig3a_kpaired.pdf (72 x 53 mm, placed at 1:1) and
<out-dir>/source_data/fig3b_kpaired.csv (named by the old figure number; per state and dk
bin the medians and quartiles of dZ and dG, the gaps, and the plotted percentages);
prints the plotted numbers. ``supp_s20_threshold.py`` (Fig. 3b) imports the row layout
(height, axes top and height, x-title baseline) from here, so the axes of the row align;
``fig2c_chezod.py`` imports the row layout of 8 Dec 2026 for ``fig3c_chezod.pdf``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_replicates as fr
import style_paper as sp

# make_numbers reads PARQUET, MAX_PAIRS_PER_SEQ, SEED and residue_pairs: keep the names
PARQUET = sp.PQ_MAIN

MAX_PAIRS_PER_SEQ = 30
SEED = 0
ORDERED_MAX = sp.G_ORD  # replicate-consensus G below this: ordered
DISORDERED_MIN = sp.G_CONF  # replicate-consensus G at or above this: disordered
BIN_EDGES = [-0.5, 0.5, 3, 6, 9, 21]
BIN_LABELS = ["0", "1–3", "4–6", "7–9", "≥10"]
# Fig. 3a (fig3b_kpaired.pdf until 8 Dec 2026, fig2b_kpaired.pdf on 11 Nov, fig2a.pdf before)
PDF_NAME, LETTER = "fig3a_kpaired", "a"
DATA_NAME = "fig3b_kpaired"  # source_data/fig3b_kpaired.csv (the old number)


def residue_pairs(parquet: Path) -> pd.DataFrame:
    """Return one row per co-scored residue of each sampled replicate pair (the release
    ``trizod_shifts.parquet`` next to ``parquet`` decides the re-depositions)."""
    import pyarrow.parquet as pq

    df = pq.read_table(
        parquet,
        columns=["id", "entry_id", "sequence", "gscores", "zscores", "k", "is_bound"],
    ).to_pandas()
    redep = fr.redeposition_pairs(df, Path(parquet).with_name("trizod_shifts.parquet"))
    pairs = fr.iter_kpairs(df[~df.is_bound], redep, MAX_PAIRS_PER_SEQ, SEED)
    out = []
    for G, Z, K, cons, a, b, ix, hi, lo in pairs:
        out.append(
            pd.DataFrame(
                {
                    "dk": np.abs(K[a, ix] - K[b, ix]),
                    "dZ": Z[hi[ix], ix] - Z[lo[ix], ix],
                    "dG": G[hi[ix], ix] - G[lo[ix], ix],
                    "Zmean": 0.5 * (Z[a, ix] + Z[b, ix]),
                    "Gmean": 0.5 * (G[a, ix] + G[b, ix]),
                    "cons": cons[ix],
                }
            )
        )
    R = pd.concat(out, ignore_index=True)
    R["dkbin"] = pd.cut(R.dk, BIN_EDGES, labels=BIN_LABELS)
    R["state"] = np.where(
        R.cons < ORDERED_MAX,
        "ordered",
        np.where(R.cons >= DISORDERED_MIN, "disordered", "intermediate"),
    )
    return R


def summarise(R: pd.DataFrame) -> pd.DataFrame:
    """Per consensus state (ordered, disordered) and dk bin of :func:`residue_pairs`
    ``R``: the residue pairs and the median, quartiles (and, for dG, the mean) of dZ and
    dG."""
    rows = []
    for state in ("ordered", "disordered"):
        s = R[R.state == state]
        for lab in BIN_LABELS:
            b = s[s.dkbin == lab]
            rows.append(
                {
                    "state": state,
                    "dk_bin": lab,
                    "n_pairs": len(b),
                    "dZ_median": b.dZ.median(),
                    "dZ_q1": b.dZ.quantile(0.25),
                    "dZ_q3": b.dZ.quantile(0.75),
                    "dG_median": b.dG.median(),
                    "dG_q1": b.dG.quantile(0.25),
                    "dG_q3": b.dG.quantile(0.75),
                    "dG_mean": b.dG.mean(),
                }
            )
    return pd.DataFrame(rows)


def gaps(R: pd.DataFrame) -> dict:
    """Each score's gap in the :func:`residue_pairs` ``R``: its median difference between
    ordered and (confidently) disordered residues, from the mean of the two chains' scores
    at each residue (Z falls and G rises with disorder, so both gaps are positive)."""
    o = R[R.state == "ordered"]
    d = R[R.state == "disordered"]
    return {
        "Z": float(o.Zmean.median() - d.Zmean.median()),
        "G": float(d.Gmean.median() - o.Gmean.median()),
    }


def pct_of_gap(S: pd.DataFrame, gap: dict) -> pd.DataFrame:
    """The :func:`summarise` table ``S`` with the plotted values: the median and quartiles
    of dZ and dG as a percentage of the score's own gap (:func:`gaps`), in the columns
    ``dZ_median_pct``, ``dZ_q1_pct``, ... ``dG_q3_pct``."""
    out = S.copy()
    for unit in ("Z", "G"):
        for stat in ("median", "q1", "q3"):
            out[f"d{unit}_{stat}_pct"] = 100 * S[f"d{unit}_{stat}"] / gap[unit]
    return out


# Fig. 3, first row (10 Dec 2026, results-story redesign): a (this file) and b
# (supp_s20_threshold.py, the calibration panel) side by side, each its own PDF placed at
# 1:1; with ROW_GAP between them they fill the 160 mm text width (W_DOUBLE). Both panels
# share the height, the axes top and height and the x-title baseline, so the axes of the
# row align; the space above the axes holds the statement titles and the zone names of b.
ROW_GAP = 2.0  # between a and b
FIG_W = 72.0  # Fig. 3a
B_FIG_W = sp.W_DOUBLE - FIG_W - ROW_GAP  # 86 mm, Fig. 3b
ROW_H = 53.0  # height of both panels
ROW_AX_TOP, ROW_AX_H = 11.5, 33.0  # axes top (from the top edge) and height
ROW_XLABEL_MM = 51.0  # baseline of the x titles, from the top edge
LEFT, RIGHT = 13.5, 12.0  # axes left edge; right margin for the direct labels
# The first row of 8 Dec 2026 (a 106 x 52 mm beside a 52 x 52 mm b). Not used here:
# fig2c_chezod.py still imports it for fig3c_chezod.pdf (the old Fig. 3c, written but not
# placed).
A_W, FIG_H = 52.0, 52.0  # the width of that row's 52 mm panel; the row height
AX_TOP, AX_H = 6.0, 36.5  # axes top and height
XLABEL_Y_MM = 1.4  # x-title bottom above the bottom edge
TITLE = r"Z-score grows with $\Delta k$ in ordered residues, G-score does not"
STYLES = {
    # ordered residues only, both scores in ink (style_paper.CONTRAST; grey is CheZOD1325):
    # G, the release's label, filled and on top; Z open squares
    "G": {**sp.CONTRAST["focus"], "dx": 0.09, "label": "G-score", "zorder": 3},
    "Z": {**sp.CONTRAST["control"], "dx": -0.09, "label": "Z-score", "zorder": 2},
}
Y_LIM = (-12.0, 72.0)  # % of the gap; widened by plot() if a quartile reaches beyond
Y_STEP = 20  # y ticks every 20 %
MS = 3.6  # marker size (pt)


def plot(S: pd.DataFrame, gap: dict, out_pdf: Path) -> None:
    """Fig. 3a from the :func:`summarise` table ``S``: for ordered residues, dZ and dG by
    dk bin as a percentage of each score's gap (``gap``, :func:`gaps`), on one axes."""
    fig = sp.figure(FIG_W, ROW_H)
    o = pct_of_gap(S, gap)
    o = o[o.state == "ordered"].set_index("dk_bin").loc[BIN_LABELS]
    x = np.arange(len(BIN_LABELS))
    w = FIG_W - LEFT - RIGHT
    ax = sp.axes_mm(fig, LEFT, ROW_AX_TOP, w, ROW_AX_H)
    ax.axhline(0, color=sp.CAT["light"], lw=0.5, zorder=0)
    for unit, st in STYLES.items():
        med, q1, q3 = (o[f"d{unit}_{s}_pct"] for s in ("median", "q1", "q3"))
        ax.errorbar(x + st["dx"], med, yerr=[med - q1, q3 - med], color=st["color"],
                    marker=st["marker"], mfc=st["mfc"], mec=st["color"], mew=0.8, ms=MS,
                    lw=1.0, elinewidth=0.7, capsize=1.4, capthick=0.7,
                    zorder=st["zorder"])  # fmt: skip
        # the score's name at its line end, no key
        sp.direct_label(ax, x[-1] + st["dx"], float(med.iloc[-1]), st["label"],
                        dx_mm=2.2, ha="left")  # fmt: skip
    q = o[[f"d{u}_{s}_pct" for u in STYLES for s in ("q1", "q3")]].to_numpy()
    lo, hi = min(Y_LIM[0], np.nanmin(q) - 3.0), max(Y_LIM[1], np.nanmax(q) + 3.0)
    ax.set_ylim(lo, hi)
    ticks = range(Y_STEP * int(np.ceil(lo / Y_STEP)), int(hi) + 1, Y_STEP)
    ax.set_yticks(ticks, [f"{t}".replace("-", "\u2212") for t in ticks])
    ax.set_xlim(-0.45, len(BIN_LABELS) - 0.55)
    ax.set_xticks(x, BIN_LABELS)
    ax.set_ylabel(
        "Score difference\n(% of ordered\u2013disordered gap)", linespacing=1.1
    )
    fig.text((LEFT + w / 2) / FIG_W, 1 - ROW_XLABEL_MM / ROW_H,
             r"Difference in shift count, $\Delta\mathit{k}$", ha="center",
             va="baseline", fontsize=sp.FS_BODY)  # fmt: skip
    sp.fig_label(fig, LETTER, 0.0, 0.0)
    sp.panel_title(fig, TITLE, 3.4, 0.0)
    sp.save(fig, out_pdf.stem)


def print_plotted(S: pd.DataFrame, gap: dict) -> None:
    """Print the plotted percentages (ordered residues) and, for the text, those of the
    disordered control that left the artwork."""
    P = pct_of_gap(S, gap)
    for state in ("ordered", "disordered"):
        print(f"{state} residues, % of each score's gap (median [IQR]):")
        s = P[P.state == state].set_index("dk_bin").loc[BIN_LABELS]
        for lab, r in s.iterrows():
            print(f"  dk {lab:>3}: Z {r.dZ_median_pct:5.1f} [{r.dZ_q1_pct:5.1f}, "
                  f"{r.dZ_q3_pct:5.1f}]   G {r.dG_median_pct:5.1f} [{r.dG_q1_pct:5.1f}, "
                  f"{r.dG_q3_pct:5.1f}]   n = {int(r.n_pairs):,}")  # fmt: skip


def main() -> None:
    ap = sp.cli(__doc__)
    ap.add_argument("--parquet", type=Path, default=PARQUET)
    ap.add_argument(
        "--replot",
        action="store_true",
        help="redraw from source_data/fig3b_kpaired.csv without recomputing the pairs",
    )
    args = sp.parse_args(ap)
    if args.replot:
        S = pd.read_csv(
            args.out_dir / "source_data" / f"{DATA_NAME}.csv", dtype={"dk_bin": str}
        )
        gap = {"Z": float(S.gap_Z.iloc[0]), "G": float(S.gap_G.iloc[0])}
        print_plotted(S, gap)
        plot(S, gap, args.out_dir / f"{PDF_NAME}.pdf")
        return

    R = residue_pairs(args.parquet)
    S = summarise(R)
    gap = gaps(R)
    o = R[R.state == "ordered"]
    d = R[R.state == "disordered"]
    # OLS slope of dZ / dG on dk over ordered residues with dk > 0 (context only)
    oo = o[o.dk > 0]
    slope_z = float(np.polyfit(oo.dk, oo.dZ, 1)[0])
    slope_g = float(np.polyfit(oo.dk, oo.dG, 1)[0])

    print(f"residue pairs: {len(R):,}")
    print(
        f"ordered: {len(o):,}  disordered: {len(d):,}  intermediate: {(R.state == 'intermediate').sum():,}"
    )
    print(f"gaps (ordered vs disordered medians): Z {gap['Z']:.2f}  G {gap['G']:.3f}")
    print(
        f"OLS slope (ordered, dk>0): dZ {slope_z:+.3f}/shift, dG {slope_g:+.4f}/shift"
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(S.round(3).to_string(index=False))
    print_plotted(S, gap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "source_data").mkdir(exist_ok=True)
    pct_of_gap(S.assign(gap_Z=gap["Z"], gap_G=gap["G"]), gap).to_csv(
        args.out_dir / "source_data" / f"{DATA_NAME}.csv", index=False
    )
    plot(S, gap, args.out_dir / f"{PDF_NAME}.pdf")
    print(f"wrote {args.out_dir / (PDF_NAME + '.pdf')}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Supplementary Fig. S27 (proposed ID) -- prothymosin alpha stays disordered on histone H1.

New on 14 Dec 2026 (author review ME-80: "can we show that as a supplementary figure?", on
the Results sentence that prothymosin alpha stays disordered when it binds histone H1). One
cell of Fig. 4c's size (``fig4d_bound.W`` x ``fig4b_pair.PANEL_H`` = 80 x 47 mm), in the
profile look of Fig. 4b-d (``fig4b_pair.profile_panel``): G of the free chain (solid) and
the bound chain (dashed) on UniProt numbers, light grey between them. Prothymosin alpha free
(BMRB 27215) and bound to histone H1 (27216), Borgia et al. 2018; UniProt P06454 1-111. The
chain lacks UniProt residue 40, so both curves break there.

A second panel, measles NTAIL on XD, was dropped at the author's request (14 Dec 2026): Fig.
4c already shows a protein that folds on binding (4E-BP1), and Supplementary Table 17 lists
NTAIL. ``PANELS`` still takes any case of ``fig4d_bound.CASES``; with more than one, the
cells sit side by side and carry panel letters.

The profile, span and drop are those of Fig. 4c and Supplementary Table 17
(``fig4d_bound.case_analysis``: the release Parquet's ``gscores``, the span matching UniProt
in both chains, tags excluded), so the caption quotes ``\\caseProTdG`` of
``numbers_bound.tex``.

Run (code worktree root; another build than the build of record: README.md, "Selecting the
build"):
    uv run --extra figures --with pyarrow python \
        scripts/figures/paper/supp_s27_bound_profiles.py --out-dir <draft>/Figures/paper
Outputs: S27.pdf (80 x 47 mm, placed at 1:1); source_data/S27_profiles.csv (one row per
UniProt residue of the span: G free and bound); prints the drop and the longest runs below
the binary threshold (:func:`ordered_run`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig4b_pair as fp
import fig4d_bound as fb
import style_paper as sp

OUT_NAME = "S27"
CELL_W = fb.W  # mm, one cell, as Fig. 4c
# (case key, letter, statement title, x ticks); a single panel has no letter
PANELS = (
    (
        "ProTa",
        "",
        "Prothymosin α stays disordered on histone H1",
        (1, 25, 50, 75, 100),
    ),
)


def case_profile(Pr: pd.DataFrame, key: str) -> pd.DataFrame:
    """G free and bound of case ``key`` (``Pr`` of ``fb.case_analysis``) on every UniProt
    number of its span; a residue missing from the chain is NaN, so the curves break."""
    c = next(c for c in fb.CASES if c.key == key)
    p = Pr[(Pr.case == key) & Pr.in_span].set_index("uniprot_pos")
    x = np.arange(c.span[0], c.span[1] + 1, dtype=float)
    out = p.reindex(x)[["aa", "G_free", "G_bound"]]
    out.index.name = "uniprot_pos"
    return out.reset_index().assign(case=key)


def ordered_run(p: pd.DataFrame, col: str) -> tuple[int, int] | None:
    """First and last UniProt number of the longest run of residues with G below the
    binary threshold ``sp.G_DIS`` in column ``col`` of :func:`case_profile` ``p``; an
    unscored residue ends a run."""
    best, start = None, None
    for x, g in zip(p.uniprot_pos, p[col]):
        if g < sp.G_DIS:  # False for an unscored residue (NaN)
            start = x if start is None else start
            if best is None or x - start > best[1] - best[0]:
                best = (int(start), int(x))
        else:
            start = None
    return best


def draw(profiles: dict):
    """S27: one cell per panel of ``PANELS``, from ``profiles`` (:func:`case_profile`)."""
    fig = sp.figure(CELL_W * len(PANELS), fp.PANEL_H)
    for n, (key, letter, title, ticks) in enumerate(PANELS):
        x0 = n * CELL_W
        ax = sp.axes_mm(fig, x0 + fp.PROF_LEFT, fp.PROF_TOP,
                        CELL_W - fp.PROF_LEFT - fp.PROF_RIGHT, fp.PROF_H)  # fmt: skip
        if letter:
            sp.fig_label(fig, letter, x0, 0.0)
        sp.panel_title(fig, title, x0 + (3.4 if letter else 0.0), 0.0)
        c = next(c for c in fb.CASES if c.key == key)
        p = profiles[key]
        fp.profile_panel(ax, p.uniprot_pos, p.G_free, p.G_bound,
                         labels=("free", f"bound to {c.partner}"),
                         xlabel="Residue (UniProt)",
                         xlim=(c.span[0] - 0.5, c.span[1] + 0.5), xticks=ticks)  # fmt: skip
    return fig


def main(argv=None) -> None:
    """Draw S27 from the case profiles of Fig. 4c and write its source data."""
    ap = sp.cli(__doc__)
    ap.add_argument("--refresh", action="store_true", help="recompute the caches")
    args = sp.parse_args(ap, argv)
    T, Pr = fb.case_analysis(args.refresh)
    profiles = {key: case_profile(Pr, key) for key, *_ in PANELS}
    src = sp.out_dir("source_data")
    src.mkdir(parents=True, exist_ok=True)
    pd.concat(profiles.values()).to_csv(
        src / "S27_profiles.csv", index=False, float_format="%.4f"
    )
    print(sp.save(draw(profiles), OUT_NAME))
    Ti = T.set_index("case")
    for key, *_ in PANELS:
        r = Ti.loc[key]
        p = profiles[key]
        print(key, f"dG {r.dG:.3f} ({r.dG_lo:.3f} to {r.dG_hi:.3f}), n {r.n_scored_both};",
              f"longest run below {sp.G_DIS}: free {ordered_run(p, 'G_free')},",
              f"bound {ordered_run(p, 'G_bound')}; unscored in either:",
              p.uniprot_pos[p.G_free.isna() | p.G_bound.isna()].astype(int).tolist())  # fmt: skip


if __name__ == "__main__":
    main()

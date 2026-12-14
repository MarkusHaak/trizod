#!/usr/bin/env python3
"""Write ``numbers_s23.tex``: the numbers of the membrane-mimetic rows of Supplementary
Fig. S23 (c, d), and how many sequences pass each pair rule in both rows (Supplementary
Note 8).

One ``\\newcommand`` per number, in the style of ``numbers_bound.tex``. The numbers come
from the figure's own analyses (``scripts/figures/paper/supp_s23_bound_trend.py``:
:func:`membrane_analysis` for the chains with against without a membrane mimetic,
:func:`analysis` for the bound pairs and the unbound replicates both rows share), so prose
and artwork quote one analysis. The other numbers of rows a, b are the ``*Trend*`` macros
of ``numbers_bound.tex`` (``bound_numbers.py``); its ``nBoundSeqs`` is the start of the
bound funnel.

Run (code checkout; another build than the build of record:
scripts/figures/paper/README.md, "Selecting the build"):
    uv run --extra figures --with pyarrow python \
        scripts/manuscript/s23_numbers.py --out-dir <draft>/numbers
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from texmacros import F, I, Macros

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / "scripts" / "figures" / "paper"
SRC = "src: supp_s23_bound_trend.membrane_analysis"
SRC_B = "src: supp_s23_bound_trend.analysis"


def paper(mod: str):
    """Import an analysis module of the figure generators (as bound_numbers.paper)."""
    if str(PAPER_DIR) not in sys.path:
        sys.path.insert(0, str(PAPER_DIR))
    return importlib.import_module(mod)


def P(x, nd: int = 0) -> str:
    """Percentage of a fraction ``x``, with the percent sign."""
    return F(100 * float(x), nd) + r"\%"


def build(Rm: dict, R: dict, clear: float) -> Macros:
    """Every macro of ``numbers_s23.tex``: ``Rm`` from ``membrane_analysis``, ``R`` (the
    bound pairs and the unbound replicates both rows share) from ``analysis``, ``clear`` the
    change of a
    sequence's mean that counts as clear (``supp_s23_bound_trend.CLEAR``). The replicates'
    own numbers are the ``*TrendRep*`` macros of ``numbers_bound.tex``."""
    M = Macros()
    fb = R["funnel"]
    for nm, key, lab in (
        ("Cand", "candidates", "a bound and an unbound chain from different entries"),
        ("Native", "partner_and_native", "such a pair (no re-deposition, >= 10 co-scored residues) whose bound chain has a non-trivial partner and whose two samples are native"),
        ("Cond", "conditions_matched", "such a pair that is also matched in deposited pH (|dpH| <= 0.5) and temperature (|dT| <= 5 K)"),
    ):  # fmt: skip
        pairs, seqs = fb[key]
        M.add(f"nTrend{nm}Seqs", I(seqs), f"sequences with {lab}; {pairs:,} pairs; the next step, nTrendSeqs (numbers_bound.tex) | {SRC_B}")  # fmt: skip
    m, fu, ch = Rm["mf"], Rm["funnel"], Rm["chains"]
    M.add("nMimeticChains", I(ch["membrane"]),
          f"chains whose sample is a membrane mimetic (membrane_mimetic_sample); {ch['membrane_unbound']:,} unbound, {ch['membrane_seqs']:,} sequences | {SRC}")  # fmt: skip
    M.add("nMimeticChainSeqs", I(fu["sequences"][1]), f"sequences of the nMimeticChains chains | {SRC}")  # fmt: skip
    for nm, key, lab in (
        ("Cand", "candidates", "an unbound chain with and one without a membrane mimetic, from different entries"),
        ("Native", "both_otherwise_native", "such a pair (no re-deposition, >= 10 co-scored residues) whose two samples are otherwise native (no non-native state, cosolvent, high pressure or solid sample)"),
        ("Cond", "conditions_matched", "such a pair that is also matched in deposited pH (|dpH| <= 0.5) and temperature (|dT| <= 5 K)"),
    ):  # fmt: skip
        pairs, seqs = fu[key]
        M.add(f"nMimetic{nm}Seqs", I(seqs), f"sequences with {lab}; {pairs} pairs | {SRC}")  # fmt: skip
    pairs, seqs = fu["min_matched_residues"]
    M.add("nMimeticSeqs", I(seqs),
          f"sequences of S23c,d: as nMimeticCondSeqs, sharing >= 10 residues at matched shift count (|dk| <= 2); {pairs} pairs | {SRC}")  # fmt: skip
    M.add("nMimeticPairs", I(m["n_pairs"]), f"pairs of the nMimeticSeqs sequences | {SRC}")  # fmt: skip
    M.add("nMimeticClusters", I(m["n_clu"]),
          f"MMseqs2 50% clusters of the nMimeticSeqs sequences (the bootstrap units) | {SRC}")  # fmt: skip
    v, lo, hi = m["est"]["mean"]
    lab = "without minus with the mimetic"
    M.add("dGMimetic", F(v, 3), f"mean Delta G per sequence, {lab} | {SRC}")
    M.add("dGMimeticLo", F(lo, 3), f"95% CI low (cluster bootstrap, 2,000, seed 20261130), {lab} | {SRC}")  # fmt: skip
    M.add("dGMimeticHi", F(hi, 3), f"95% CI high (cluster bootstrap), {lab} | {SRC}")  # fmt: skip
    M.add("dGMimeticMedian", F(m["median"], 3), f"median over sequences of the mean Delta G, {lab} | {SRC}")  # fmt: skip
    v, lo, hi = m["est"]["small"]
    M.add("pctMimeticSmall", P(v), f"residues whose G differs by less than 0.1 with and without the mimetic | {SRC}")  # fmt: skip
    M.add("pctMimeticSmallLo", F(100 * lo, 0), f"95% CI low (percent, cluster bootstrap) | {SRC}")  # fmt: skip
    M.add("pctMimeticSmallHi", F(100 * hi, 0), f"95% CI high (percent) | {SRC}")
    seq = m["seq"]
    drop = seq[seq["mean"] >= clear]
    M.add("nMimeticSeqDrop", I(Rm["n_more"]),
          f"of nMimeticSeqs, sequences whose mean Delta G ({lab}) is at least {clear:g} (S23d) | {SRC}")  # fmt: skip
    M.add("nMimeticCluDrop", I(drop.clu.nunique()), f"MMseqs2 50% clusters of the nMimeticSeqDrop sequences | {SRC}")  # fmt: skip
    M.add("nMimeticSeqRise", I(Rm["n_less"]),
          f"of nMimeticSeqs, sequences whose mean Delta G is at most -{clear:g} (S23d) | {SRC}")  # fmt: skip
    both = sorted(set(seq.index) & set(R["ff"]["seq"].index))
    M.add("nMimeticRepSeqs", I(len(both)),
          f"of nMimeticSeqs, sequences that also have unbound replicates of S23a ({', '.join(both)}) | {SRC}")  # fmt: skip
    return M


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="directory for numbers_s23.tex (<manuscript>/numbers)")  # fmt: skip
    ap.add_argument("--refresh", action="store_true", help="recompute the caches")
    args = ap.parse_args(argv)
    s23 = paper("supp_s23_bound_trend")
    fb = s23.fb
    sp = fb.sp
    # the build checks of bound_numbers.check_build: one build, the code's dataset version
    sp.pc.require_one_build(sp.B)
    ver = sp.release_version()
    sp.pc.require_current(sp.B, ver)
    if ver != sp.pc.current_version():
        raise SystemExit(
            f"the build's Parquet is dataset version {ver}, the code's release is "
            f"{sp.pc.current_version()}: the numbers would describe another release"
        )
    R = s23.analysis(args.refresh)
    Rm = s23.membrane_analysis(args.refresh)
    M = build(Rm, R, s23.CLEAR)
    header = (f"release {sp.PQ_DIR.name}/{sp.PQ_MAIN.name}; raw BMRB {fb.RAW_BMRB.name}; "
              f"{fb.mmseqs_label()}; supp_s23_bound_trend.analysis and membrane_analysis")  # fmt: skip
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "numbers_s23.tex"
    out.write_text(M.tex("s23_numbers.py", header))
    print(f"wrote {out} ({len(M.rows)} macros)")


if __name__ == "__main__":
    main()

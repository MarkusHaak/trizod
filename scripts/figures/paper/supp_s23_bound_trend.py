#!/usr/bin/env python3
"""Supplementary Fig. S23 -- binding shifts G towards order by any amount, not only by full
switches; a membrane mimetic changes G more often.

The pairs, controls and residues of Fig. 4c, right (``fig4d_bound.direction_pairs``: one
sequence, different entries, no re-deposition, both samples native, a non-trivial partner,
|dpH| <= 0.5 and |dT| <= 5 K; residues whose shift counts differ by at most two). Pairs keep at
least ten such residues. Delta G = G_free - G_bound per residue, so positive = more ordered
when bound. Every quantity is averaged over residues, then over the pairs of a sequence, then
over sequences; 95 % intervals resample MMseqs2 50 % clusters (2,000 times, seed 20261130).

a, share of residues by size and direction of the change; black ticks, unbound replicates (two unbound
   chains of one sequence, same rules): which chain stands for "free" is arbitrary, so both
   directions show the same value, the mean of the two. Right of a, the net change (more minus
   less) per size with its 95 % interval: bound pairs (filled) and unbound replicates (open; their
   orientation is arbitrary, so their net change shows what no binding gives).
b, mean Delta G per sequence, sorted.

c, d (14 Dec 2026, author review C44; :func:`membrane_analysis`), the same for a chain with
   against a chain without a membrane mimetic (``membrane_mimetic_sample``): two unbound
   chains of one sequence from different entries, by the rules of the bound pairs, the
   membrane term of the non-native rule left out (:func:`otherwise_nonnative`). Delta G =
   G_without - G_with, so positive = more ordered with the mimetic. The ticks and open dots
   are the unbound replicates of a. The shares of c need a wider scale than those of a.

Run (code worktree root; another build than the build of record: README.md, "Selecting the
build"):
    uv run --extra figures --with pyarrow python \
        scripts/figures/paper/supp_s23_bound_trend.py --out-dir <draft>/Figures/paper
Outputs: S23.pdf (160 x 116 mm; 160 x 58 mm, rows a-b only, until 14 Dec 2026);
fig4_data/S23_bins.csv, S23_sequences.csv (column ``pairs``: bf, ff, mf) and
S23_membrane_pairs.csv (the pairs of c, d). ``bound_numbers.py`` imports :func:`analysis`,
and ``scripts/manuscript/s23_numbers.py`` imports both analyses, so text and artwork quote
one analysis.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig4d_bound as fb
import style_paper as sp

EDGES = (0.1, 0.3, 0.5, 0.7, 1.0)  # |Delta G| bins; smaller changes are not drawn
LARGE = 0.5  # a large change (text)
CLEAR = 0.1  # a sequence whose mean moves clearly (panel b)
MIN_RES = 10
SEED, NBOOT = 20261130, 2000
BINS = list(pairwise(EDGES))
# physical states that name the membrane mimetic itself: not a perturbation of its chain
MIMETIC_STATES = frozenset({"slas micelle-bound"})
# replicate ticks in ink with a white edge, so they read on both greys (dataviz review
# 2026-12: they were bluish green, the training colour); "less" 2.2:1 on white (was 2.0:1)
MORE, LESS, REP = "#4D4D4D", "#ADADAD", sp.INK


def _rep_fx():
    """A white outline under the replicate ticks, so they read on both greys."""
    from matplotlib import patheffects as pe

    return [pe.withStroke(linewidth=2.6, foreground="white")]


def _boot_mean(v: np.ndarray, clu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """95 % interval of the column means of ``v`` (one row per sequence) over ``NBOOT``
    resamples of its clusters ``clu`` (seed ``SEED``): ``(lo, hi)`` per column."""
    rng = np.random.default_rng(SEED)
    _, inv = np.unique(clu, return_inverse=True)
    idx = [np.nonzero(inv == i)[0] for i in range(inv.max() + 1)]
    b = np.array([
        v[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])].mean(0)
        for _ in range(NBOOT)
    ])  # fmt: skip
    return np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)


def _residues(res: pd.DataFrame) -> pd.DataFrame:
    """The residues compared: shift counts k differ by at most two between the chains;
    ``d`` = G of the reference chain minus G of the other (positive = more ordered in the
    other chain: bound, or with a membrane mimetic)."""
    res = res[(res.ko - res.kr).abs() <= 2].copy()
    res["d"] = res.gr - res.go
    return res


def _kept(res: pd.DataFrame, pids) -> pd.DataFrame:
    """The residues ``res`` of the pairs ``pids`` that have at least ``MIN_RES`` of them."""
    q = res[res.pid.isin(pids)]
    n = q.groupby("pid").size()
    return q[q.pid.isin(n[n >= MIN_RES].index)]


def _shares(p: pd.DataFrame, res: pd.DataFrame) -> dict:
    """Shares of residues per size and direction of the change in G for the pairs ``p``
    (indexed by ``pid``, with ``sg`` and ``clu``) over the residues ``res``
    (:func:`_residues`) of the pairs with at least ``MIN_RES`` of them: averaged per pair,
    then per sequence, then over sequences, with cluster-bootstrap intervals (``est``:
    ``(mean, lo, hi)`` per quantity)."""
    q = _kept(res, p.index)
    cols = {"mean": q.d, "small": (q.d.abs() < EDGES[0]).astype(float),
            "large_more": (q.d >= LARGE).astype(float),
            "large_less": (q.d <= -LARGE).astype(float)}  # fmt: skip
    for k, (lo, hi) in enumerate(BINS):
        top = np.inf if k == len(BINS) - 1 else hi  # G <= 1: the last bin is closed
        cols[f"more{k}"] = ((q.d >= lo) & (q.d < top)).astype(float)
        cols[f"less{k}"] = ((q.d <= -lo) & (q.d > -top)).astype(float)
    t = pd.DataFrame(cols).groupby(q.pid).mean().join(p[["sg", "clu"]])
    s = t.groupby("sg").agg({**dict.fromkeys(cols, "mean"), "clu": "first"})
    for k in range(len(BINS)):
        s[f"diff{k}"] = s[f"more{k}"] - s[f"less{k}"]
    num = [c for c in s.columns if c != "clu"]
    lo, hi = _boot_mean(s[num].to_numpy(float), s.clu.to_numpy())
    return {"seq": s, "n_seq": len(s), "n_pairs": len(t), "n_clu": int(s.clu.nunique()),
            "median": float(s["mean"].median()),
            "est": {c: (float(s[c].mean()), float(a), float(b))
                    for c, a, b in zip(num, lo, hi)}}  # fmt: skip


def _clear(r: dict) -> tuple[int, int]:
    """Sequences of :func:`_shares` ``r`` whose mean drops / rises by at least ``CLEAR``."""
    m = r["seq"]["mean"]
    return int((m >= CLEAR).sum()), int((m <= -CLEAR).sum())


def _clusters(df: pd.DataFrame, sgs, tag: str, refresh: bool) -> dict:
    """MMseqs2 50 % clusters (``fb.cluster50``) of the sequence groups ``sgs``."""
    seqs = df.drop_duplicates("sequence_group")
    seqs = seqs[seqs.sequence_group.isin(set(sgs))]
    return fb.cluster50(dict(zip(seqs.sequence_group, seqs.sequence)), tag, refresh)


def _n(x: pd.DataFrame) -> tuple[int, int]:
    """``(rows, sequences)`` of a pair table (``sg``) or a chain table (``sequence_group``)."""
    return len(x), int((x.sg if "sg" in x else x.sequence_group).nunique())


def analysis(refresh: bool = False, df: pd.DataFrame | None = None) -> dict:
    """Shares of residues per size and direction of the change in G, per sequence and
    with cluster-bootstrap intervals, for bound pairs (``bf``) and unbound replicates
    (``ff``) of Fig. 4c; ``n_more`` / ``n_less`` count the bound sequences whose mean
    drops / rises by at least ``CLEAR``. ``funnel`` counts ``(pairs, sequences)`` of the
    bound pairs after each rule (``sequences``: bound chains and their sequences). ``df``:
    the chains of ``fb.pair_chains``, if already loaded (read only)."""
    df = fb.pair_chains(refresh) if df is None else df
    cand = fb.candidate_pairs(df)
    pr, res = fb.pair_residues(df, cand)  # as fb.direction_pairs
    pr["clu"] = pr.sg.map(_clusters(df, pr.sg, "direction", refresh))
    partner = (~pr.a_trivial.astype(bool)) & pr.a_partner_class.isin(fb.CLASSES_A)
    keep = pr[pr.both_native & pr.cond_ok & np.where(pr.kind == "bf", partner, True)]
    res = _residues(res)
    out = {"bins": BINS}
    for kind in ("bf", "ff"):
        out[kind] = _shares(keep[keep.kind == kind].set_index("pid"), res)
    out["n_more"], out["n_less"] = _clear(out["bf"])
    bf, kb = pr[pr.kind == "bf"], keep[keep.kind == "bf"]
    out["funnel"] = {
        "sequences": _n(df[df.is_bound == True]),  # noqa: E712
        "candidates": _n(cand[cand.kind == "bf"]),
        "no_redeposition_coscored": _n(bf),
        "partner_and_native": _n(bf[bf.both_native & partner[pr.kind == "bf"]]),
        "conditions_matched": _n(kb),
        "min_matched_residues": _n(bf[bf.pid.isin(set(_kept(res, kb.pid).pid))]),
    }
    return out


# ----------------------------------------------------------------------------------
# c, d: with against without a membrane mimetic
# ----------------------------------------------------------------------------------
def otherwise_nonnative(df: pd.DataFrame) -> pd.Series:
    """The non-native rule of Fig. 4c (``fb.pair_chains``) without its membrane term: a
    ``NONNATIVE`` state, cosolvent, pressure >= ``sp.HIGH_PRESSURE_BAR`` or a solid sample.
    A state that names the mimetic itself (``MIMETIC_STATES``) counts only in a chain
    without a membrane mimetic."""
    mm = sp.membrane_sample(df)
    st = df.physical_state
    state = st.isin(fb.NONNATIVE - MIMETIC_STATES) | (st.isin(MIMETIC_STATES) & ~mm)
    return state | fb.perturbed_sample(df)


def membrane_chains(
    refresh: bool = False, df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The chains of ``fb.pair_chains`` (a copy of ``df`` if given) with ``membrane``
    (``sp.membrane_sample``) and ``nonnative_other`` (:func:`otherwise_nonnative`)."""
    df = fb.pair_chains(refresh) if df is None else df.copy()
    df["membrane"] = sp.membrane_sample(df)
    df["nonnative_other"] = otherwise_nonnative(df)
    return df


def membrane_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Candidate pairs ``sg, a, b, kind`` (kind ``mf``) of :func:`membrane_chains`: two
    unbound chains of one sequence from different entries, ``a`` with and ``b`` without a
    membrane mimetic."""
    rows = []
    for sg, g in df[df.sequence_group_size > 1].groupby("sequence_group"):
        u = g[g.is_bound == False]  # noqa: E712
        for a in u[u.membrane].itertuples():
            for b in u[~u.membrane].itertuples():
                if a.entry_id != b.entry_id:
                    rows.append((sg, a.id, b.id, "mf"))
    return pd.DataFrame(rows, columns=["sg", "a", "b", "kind"])


def membrane_analysis(refresh: bool = False, df: pd.DataFrame | None = None) -> dict:
    """As :func:`analysis` for chains with (``a``) against chains without (``b``) a membrane
    mimetic (``mf``, :func:`membrane_candidates`), by the rules of the bound pairs:
    re-depositions and pairs under ``fb.MIN_COSCORED`` co-scored residues dropped, both
    chains otherwise native, pH and temperature deposited and matched (|dpH| <= 0.5,
    |dT| <= 5 K), shift counts matched, at least ``MIN_RES`` such residues. ``funnel``
    counts ``(pairs, sequences)`` after each rule (``sequences``: membrane-mimetic chains
    and their sequences); ``pairs`` lists the pairs kept. ``df`` as in :func:`analysis`."""
    df = membrane_chains(refresh, df)
    cand = membrane_candidates(df)
    pr, res = fb.pair_residues(df, cand, "nonnative_other")
    pr["clu"] = pr.sg.map(_clusters(df, pr.sg, "membrane", refresh))
    keep = pr[pr.both_native & pr.cond_ok]
    res = _residues(res)
    out = {"bins": BINS, "mf": _shares(keep.set_index("pid"), res)}
    kept = pr[pr.pid.isin(set(_kept(res, keep.pid).pid))]
    out["n_more"], out["n_less"] = _clear(out["mf"])

    out["funnel"] = {
        "sequences": _n(df[df.membrane]),
        "candidates": _n(cand),
        "no_redeposition_coscored": _n(pr),
        "both_otherwise_native": _n(pr[pr.both_native]),
        "conditions_matched": _n(keep),
        "min_matched_residues": _n(kept),
    }
    out["chains"] = {"membrane": int(df.membrane.sum()),
                     "membrane_unbound": int((df.membrane & (df.is_bound == False)).sum()),  # noqa: E712
                     "membrane_seqs": int(df[df.membrane].sequence_group.nunique())}  # fmt: skip
    out["pairs"] = kept
    return out


# ----------------------------------------------------------------------------------
# drawing
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Row:
    """One row of S23: the pairs (``kind`` of the analysis), its words and scales."""

    kind: str  # "bf" or "mf"
    letters: tuple[str, str]
    when: str  # "when bound": the key's words for the second chain of a pair
    label: str  # the pairs' direct label in the net-change panel
    drop: str  # y label of the per-sequence panel
    share_max: float  # x limit of the shares panel, % of residues
    share_ticks: tuple
    net_xlim: tuple[float, float]
    net_ticks: tuple
    key_steps: tuple[float, float]  # mm from one key item to the next


ROWS = {
    "bf": Row("bf", ("a", "b"), "when bound", "bound", "Mean drop in G on binding",
              7.4, (3, 6), (-2.2, 3.8), (-2, 0, 2), (41.0, 40.0)),
    "mf": Row("mf", ("c", "d"), "with the mimetic", "mimetic",
              "Mean drop in G with the mimetic", 36.0, (15, 30), (-9.0, 33.0),
              (0, 15, 30), (45.0, 44.0)),
}  # fmt: skip
ROW_H = 58.0  # mm, one row (the whole figure until 14 Dec 2026)


def _draw_key(fig, W: float, H: float, top: float, row: Row) -> None:
    """The key of one row, ``top`` mm below the figure's top edge."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    x, y = 8.0, (H - top - 2.2) / H
    rep = ("unbound replicates (a): change without binding" if row.kind == "bf"
           else "unbound replicates (c), as in a")  # fmt: skip
    for kind, col, lab, step in (
        ("box", MORE, f"more ordered {row.when}", row.key_steps[0]),
        ("box", LESS, f"less ordered {row.when}", row.key_steps[1]),
        ("line", REP, rep, 0),
    ):
        if kind == "box":
            fig.add_artist(Rectangle((x / W, y - 1.1 / H), 3.4 / W, 2.2 / H, facecolor=col,
                                     transform=fig.transFigure, lw=0))  # fmt: skip
        else:
            fig.add_artist(Line2D([(x + 1.7) / W] * 2, [y - 1.6 / H, y + 1.6 / H], color=col,
                                  lw=1.2, transform=fig.transFigure,
                                  path_effects=_rep_fx()))  # fmt: skip
        fig.text((x + 4.6) / W, y, lab, ha="left", va="center", fontsize=sp.FS_TICK)
        x += step


def _panel_shares(ax, E: dict, F: dict, row: Row) -> tuple:
    """Panel a (c): residues by size and direction of the change, the pairs ``E`` as bars
    and the unbound replicates ``F`` as ticks; returns the y limits."""
    pad = row.share_max / 37.0  # the gap from a bar's end to its label
    for k in range(len(BINS)):
        mid, hgt = k, 0.68
        rep = 100 * (F[f"more{k}"][0] + F[f"less{k}"][0]) / 2
        for sgn, side, col in ((1, "more", MORE), (-1, "less", LESS)):
            v, a, b = (100 * z for z in E[f"{side}{k}"])
            ax.barh(mid, sgn * v, height=hgt, color=col, lw=0, zorder=2)
            ax.plot([sgn * a, sgn * b], [mid, mid], color=sp.INK, lw=0.7, zorder=4)
            ax.plot([sgn * rep] * 2, [mid - hgt / 2, mid + hgt / 2], color=REP, lw=1.2, zorder=3,
                    path_effects=_rep_fx())  # fmt: skip
            ax.text(sgn * (max(b, rep) + pad), mid, f"{v:.1f}%", va="center",
                    ha="left" if sgn > 0 else "right", fontsize=sp.FS_TICK)  # fmt: skip
    ax.axvline(0, color=sp.INK, lw=0.6, zorder=5)
    ax.set_xlim(-row.share_max, row.share_max)
    ax.set_ylim(-0.55, len(BINS) - 0.45)
    ax.set_yticks(range(len(BINS)))
    ax.set_yticklabels(
        [f"{lo:g} to {hi:g}" for lo, hi in BINS[:-1]] + [f"{BINS[-1][0]:g} or more"]
    )
    ax.tick_params(axis="y", length=0)
    t = sorted({0, *row.share_ticks, *(-v for v in row.share_ticks)})
    ax.set_xticks(t)
    ax.set_xticklabels([f"{abs(v):g}" for v in t])
    ax.set_xlabel("Residues (%)")
    ax.set_ylabel("Size of the change in G")
    return ax.get_ylim()


def _panel_net_change(ax, E: dict, F: dict, row: Row, ylim: tuple) -> None:
    """Panel a (c), right: the net change (more minus less) per size with its interval."""
    top = len(BINS) - 1
    dx = (row.net_xlim[1] - row.net_xlim[0]) / 24.0  # the gap to a direct label
    for k in range(len(BINS)):
        for est, dy, mfc, lab in ((E, 0.14, sp.INK, row.label), (F, -0.14, "white", "replicates")):  # fmt: skip
            v, a, b = (100 * z for z in est[f"diff{k}"])
            ax.plot([a, b], [k + dy] * 2, color=sp.INK, lw=0.7, zorder=3)
            ax.plot(v, k + dy, ls="", marker="o", ms=3.2, mfc=mfc, mec=sp.INK, mew=0.7, zorder=4)  # fmt: skip
            if k == top:  # direct labels on the top row
                ax.text(b + dx, k + dy, lab, ha="left", va="center", fontsize=sp.FS_SMALL)  # fmt: skip
    ax.axvline(0, color=sp.INK, lw=0.6, zorder=2)
    ax.set_xlim(*row.net_xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(list(row.net_ticks))
    ax.set_title("Net change", fontsize=sp.FS_BODY, pad=2)
    ax.set_xlabel("Residues (%)")


def _panel_sequences(ax, r: dict, n_more: int, n_less: int, row: Row) -> None:
    """Panel b (d): mean change per sequence, sorted."""
    m = np.sort(r["seq"]["mean"].to_numpy())[::-1]
    n = len(m)
    many = n > 50  # the 406 bound sequences against the few of the other rows
    ax.bar(np.arange(1, n + 1), m, width=1.0 if many else 0.8, lw=0,
           color=np.where(m >= 0, MORE, LESS))  # fmt: skip
    ax.axhline(0, color=sp.INK, lw=0.6)
    for c in (CLEAR, -CLEAR):
        ax.axhline(c, zorder=0, **sp.CUT_KW)
    # many: words beside the bars; few: at the right edge
    drop = f"{n_more} sequences drop\nby at least {CLEAR:g}"
    rise = f"{n_less} rise by at least {CLEAR:g}"
    ax.text(40 if many else n + 0.4, 0.13 if many else 0.62, drop, va="bottom",
            ha="left" if many else "right", fontsize=sp.FS_TICK)  # fmt: skip
    ax.text(n - 22 if many else n + 0.4, -0.14 if many else -0.40, rise, va="top",
            ha="right", fontsize=sp.FS_TICK)  # fmt: skip
    ax.set_xlim(0, n + 1)
    ax.set_ylim(-0.55, 0.8)
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_yticklabels(["\N{MINUS SIGN}0.5", "0", "0.5"])
    ax.set_xticks([1, 100, 200, 300, 400] if many else [1, *range(5, n + 1, 5)])
    ax.set_xlabel(f"{n} sequences, sorted")
    ax.set_ylabel(row.drop)


def _draw_row(fig, W: float, H: float, top: float, r: dict, F: dict, counts, row: Row):
    """One row ``top`` mm below the figure's top edge: its key, the shares with the net
    change (``r`` against the replicates ``F``) and the sequences."""

    def ax_mm(x0, y0, w, h):  # y0 from the bottom of the row's 58 mm
        return fig.add_axes([x0 / W, (H - top - ROW_H + y0) / H, w / W, h / H])

    _draw_key(fig, W, H, top, row)
    # a: one row of equal height per size of change, larger changes higher up
    ylim = _panel_shares(ax_mm(21.0, 10.0, 52.0, 37.0), r["est"], F["est"], row)
    # a, right: the net change (more minus less) per size, the pairs against the unbound
    # replicates, with 95 % intervals (dataviz review 2026-12: the title's claim, more gain
    # than lose, rests on this net change, which was only in S23_bins.csv)
    _panel_net_change(ax_mm(79.0, 10.0, 24.0, 37.0), r["est"], F["est"], row, ylim)
    # b: mean change per sequence
    _panel_sequences(ax_mm(117.0, 10.0, 41.0, 37.0), r, *counts, row)
    sp.fig_label(fig, row.letters[0], 0.0, top + 6.0)
    sp.fig_label(fig, row.letters[1], 106.0, top + 6.0)


def draw(R: dict, Rm: dict | None = None):
    """S23 from :func:`analysis` (a, b) and, with ``Rm`` (:func:`membrane_analysis`), the
    membrane-mimetic row (c, d) below it, against the same unbound replicates."""
    W, H = sp.W_DOUBLE, ROW_H * (1 if Rm is None else 2)
    fig = sp.figure(W, H)
    _draw_row(fig, W, H, 0.0, R["bf"], R["ff"], (R["n_more"], R["n_less"]), ROWS["bf"])
    if Rm is not None:
        _draw_row(fig, W, H, ROW_H, Rm["mf"], R["ff"], (Rm["n_more"], Rm["n_less"]),
                  ROWS["mf"])  # fmt: skip
    return fig


def main(argv=None) -> None:
    """Run both analyses, write ``S23_bins.csv``, ``S23_sequences.csv`` and
    ``S23_membrane_pairs.csv``, and draw S23."""
    ap = sp.cli(__doc__)
    ap.add_argument("--refresh", action="store_true", help="recompute the caches")
    args = sp.parse_args(ap, argv)
    chains = fb.pair_chains(args.refresh)  # built once for both analyses
    R = analysis(args.refresh, chains)
    Rm = membrane_analysis(args.refresh, chains)
    runs = (("bf", R["bf"]), ("ff", R["ff"]), ("mf", Rm["mf"]))
    out = sp.out_dir("fig4_data")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, r in runs:
        for k, (lo, hi) in enumerate(BINS):
            for side in ("more", "less", "diff"):
                v, a, b = r["est"][f"{side}{k}"]
                rows.append({"pairs": kind, "dG_from": lo, "dG_to": hi, "direction": side,
                             "share": v, "ci_lo": a, "ci_hi": b, "n_seq": r["n_seq"]})  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "S23_bins.csv", index=False)
    pd.concat(r["seq"][["mean"]].assign(pairs=k) for k, r in runs).to_csv(
        out / "S23_sequences.csv"
    )
    Rm["pairs"][["sg", "clu", "a", "b", "a_entry_id", "b_entry_id", "a_ph", "b_ph",
                 "a_temperature", "b_temperature", "n_co"]].rename(
        columns={"a": "with_mimetic", "b": "without"}
    ).to_csv(out / "S23_membrane_pairs.csv", index=False)  # fmt: skip
    print(sp.save(draw(R, Rm), "S23"))
    for kind, r in runs:
        e = r["est"]
        print(kind, r["n_seq"], r["n_pairs"], r["n_clu"], "median", round(r["median"], 4),
              {c: tuple(round(z, 4) for z in e[c]) for c in e if c in ("mean", "small", "large_more", "large_less") or c.startswith("diff")})  # fmt: skip
    print("clear", R["n_more"], R["n_less"], "membrane", Rm["n_more"], Rm["n_less"])
    print("bound funnel", R["funnel"])
    print("membrane funnel", Rm["funnel"], Rm["chains"])


if __name__ == "__main__":
    main()

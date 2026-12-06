#!/usr/bin/env python3
"""Supplementary Fig. S23 -- binding shifts G towards order by any amount, not only by full switches.

The pairs, controls and residues of Fig. 4d, right (``fig4d_bound.direction_pairs``: one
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

Run (code worktree root; another build than the build of record: README.md, "Selecting the
build"):
    uv run --extra figures --with pyarrow python \
        scripts/figures/paper/supp_s23_bound_trend.py --out-dir <draft>/Figures/paper
Outputs: S23.pdf; fig4_data/S23_bins.csv, S23_sequences.csv. ``bound_numbers.py`` imports
:func:`analysis`, so text and artwork quote one analysis.
"""

from __future__ import annotations

import sys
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


def analysis(refresh: bool = False) -> dict:
    """Shares of residues per size and direction of the change in G, per sequence and
    with cluster-bootstrap intervals, for bound pairs (``bf``) and unbound replicates
    (``ff``) of Fig. 4d; ``n_more`` / ``n_less`` count the bound sequences whose mean
    drops / rises by at least ``CLEAR``."""
    pr, res = fb.direction_pairs(refresh)
    seqs = fb.load_chains(["sequence_group", "sequence"]).drop_duplicates(
        "sequence_group"
    )
    seqs = seqs[seqs.sequence_group.isin(set(pr.sg))]
    cl = fb.cluster50(
        dict(zip(seqs.sequence_group, seqs.sequence)), "direction", refresh
    )
    pr["clu"] = pr.sg.map(cl)
    partner = (~pr.a_trivial.astype(bool)) & pr.a_partner_class.isin(fb.CLASSES_A)
    keep = pr[
        pr.both_native & pr.cond_ok & np.where(pr.kind == "bf", partner, True)
    ].copy()
    res = res[(res.ko - res.kr).abs() <= 2].copy()
    res["d"] = res.gr - res.go
    bins = list(pairwise(EDGES))
    out = {"bins": bins}
    for kind in ("bf", "ff"):
        p = keep[keep.kind == kind].set_index("pid")
        q = res[res.pid.isin(p.index)]
        n = q.groupby("pid").size()
        q = q[q.pid.isin(n[n >= MIN_RES].index)]
        cols = {"mean": q.d, "small": (q.d.abs() < EDGES[0]).astype(float),
                "large_more": (q.d >= LARGE).astype(float),
                "large_less": (q.d <= -LARGE).astype(float)}  # fmt: skip
        for k, (lo, hi) in enumerate(bins):
            top = np.inf if k == len(bins) - 1 else hi  # G <= 1: the last bin is closed
            cols[f"more{k}"] = ((q.d >= lo) & (q.d < top)).astype(float)
            cols[f"less{k}"] = ((q.d <= -lo) & (q.d > -top)).astype(float)
        t = pd.DataFrame(cols).groupby(q.pid).mean().join(p[["sg", "clu"]])
        s = t.groupby("sg").agg({**dict.fromkeys(cols, "mean"), "clu": "first"})
        for k in range(len(bins)):
            s[f"diff{k}"] = s[f"more{k}"] - s[f"less{k}"]
        num = [c for c in s.columns if c != "clu"]
        lo, hi = _boot_mean(s[num].to_numpy(float), s.clu.to_numpy())
        out[kind] = {"seq": s, "n_seq": len(s), "n_pairs": len(t), "median": float(s["mean"].median()),
                     "est": {c: (float(s[c].mean()), float(a), float(b))
                             for c, a, b in zip(num, lo, hi)}}  # fmt: skip
    m = out["bf"]["seq"]["mean"]
    out["n_more"] = int((m >= CLEAR).sum())
    out["n_less"] = int((m <= -CLEAR).sum())
    return out


def _draw_key(fig, W: float, H: float) -> None:
    """One key for both panels, on top."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    x, y = 8.0, (H - 2.2) / H
    for kind, col, lab, step in (
        ("box", MORE, "more ordered when bound", 41.0),
        ("box", LESS, "less ordered when bound", 40.0),
        ("line", REP, "unbound replicates (a): change without binding", 0),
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


def _panel_shares(ax, R: dict) -> tuple:
    """Panel a: residues by size and direction of the change, bound pairs as bars and
    the unbound replicates as ticks; returns the y limits."""
    E, F = R["bf"]["est"], R["ff"]["est"]
    for k in range(len(R["bins"])):
        mid, hgt = k, 0.68
        rep = 100 * (F[f"more{k}"][0] + F[f"less{k}"][0]) / 2
        for sgn, side, col in ((1, "more", MORE), (-1, "less", LESS)):
            v, a, b = (100 * z for z in E[f"{side}{k}"])
            ax.barh(mid, sgn * v, height=hgt, color=col, lw=0, zorder=2)
            ax.plot([sgn * a, sgn * b], [mid, mid], color=sp.INK, lw=0.7, zorder=4)
            ax.plot([sgn * rep] * 2, [mid - hgt / 2, mid + hgt / 2], color=REP, lw=1.2, zorder=3,
                    path_effects=_rep_fx())  # fmt: skip
            ax.text(sgn * (max(b, rep) + 0.2), mid, f"{v:.1f}%", va="center",
                    ha="left" if sgn > 0 else "right", fontsize=sp.FS_TICK)  # fmt: skip
    ax.axvline(0, color=sp.INK, lw=0.6, zorder=5)
    ax.set_xlim(-7.4, 7.4)
    ax.set_ylim(-0.55, len(R["bins"]) - 0.45)
    ax.set_yticks(range(len(R["bins"])))
    ax.set_yticklabels(
        [f"{lo:g} to {hi:g}" for lo, hi in R["bins"][:-1]]
        + [f"{R['bins'][-1][0]:g} or more"]
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_xticklabels(["6", "3", "0", "3", "6"])
    ax.set_xlabel("Residues (%)")
    ax.set_ylabel("Size of the change in G")
    return ax.get_ylim()


def _panel_net_change(ax, R: dict, ylim: tuple) -> None:
    """Panel a, right: the net change (more minus less) per size with its interval."""
    top = len(R["bins"]) - 1
    for k in range(len(R["bins"])):
        for kind, dy, mfc, lab in (("bf", 0.14, sp.INK, "bound"), ("ff", -0.14, "white", "replicates")):  # fmt: skip
            v, a, b = (100 * z for z in R[kind]["est"][f"diff{k}"])
            ax.plot([a, b], [k + dy] * 2, color=sp.INK, lw=0.7, zorder=3)
            ax.plot(v, k + dy, ls="", marker="o", ms=3.2, mfc=mfc, mec=sp.INK, mew=0.7, zorder=4)  # fmt: skip
            if k == top:  # direct labels on the top row
                ax.text(b + 0.25, k + dy, lab, ha="left", va="center", fontsize=sp.FS_SMALL)  # fmt: skip
    ax.axvline(0, color=sp.INK, lw=0.6, zorder=2)
    ax.set_xlim(-2.2, 3.8)
    ax.set_ylim(*ylim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-2, 0, 2])
    ax.set_title("Net change", fontsize=sp.FS_BODY, pad=2)
    ax.set_xlabel("Residues (%)")


def _panel_sequences(ax, R: dict) -> None:
    """Panel b: mean change per bound sequence, sorted."""
    m = np.sort(R["bf"]["seq"]["mean"].to_numpy())[::-1]
    ax.bar(
        np.arange(1, len(m) + 1), m, width=1.0, lw=0, color=np.where(m >= 0, MORE, LESS)
    )
    ax.axhline(0, color=sp.INK, lw=0.6)
    for c in (CLEAR, -CLEAR):
        ax.axhline(c, zorder=0, **sp.CUT_KW)
    ax.text(40, 0.13, f"{R['n_more']} sequences drop\nby at least {CLEAR:g}", va="bottom", fontsize=sp.FS_TICK)  # fmt: skip
    ax.text(len(m) - 22, -0.14, f"{R['n_less']} rise by at least {CLEAR:g}", va="top", ha="right", fontsize=sp.FS_TICK)  # fmt: skip
    ax.set_xlim(0, len(m) + 1)
    ax.set_ylim(-0.55, 0.8)
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_yticklabels(["\N{MINUS SIGN}0.5", "0", "0.5"])
    ax.set_xticks([1, 100, 200, 300, 400])
    ax.set_xlabel(f"{len(m)} sequences, sorted")
    ax.set_ylabel("Mean drop in G on binding")


def draw(R: dict):
    """S23 from :func:`analysis`: the key, panel a with its net change and panel b."""
    W, H = sp.W_DOUBLE, 58.0
    fig = sp.figure(W, H)

    def ax_mm(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    _draw_key(fig, W, H)

    # a: one row of equal height per size of change, larger changes higher up
    ylim = _panel_shares(ax_mm(21.0, 10.0, 52.0, 37.0), R)
    # a, right: the net change (more minus less) per size, bound pairs against the unbound
    # replicates, with 95 % intervals (dataviz review 2026-12: the title's claim, more gain
    # than lose, rests on this net change, which was only in S23_bins.csv)
    _panel_net_change(ax_mm(79.0, 10.0, 24.0, 37.0), R, ylim)
    # b: mean change per sequence
    _panel_sequences(ax_mm(117.0, 10.0, 41.0, 37.0), R)
    sp.fig_label(fig, "a", 0.0, 6.0)
    sp.fig_label(fig, "b", 106.0, 6.0)
    return fig


def main(argv=None) -> None:
    """Run the analysis, write ``S23_bins.csv`` and ``S23_sequences.csv`` and draw S23."""
    ap = sp.cli(__doc__)
    ap.add_argument("--refresh", action="store_true", help="recompute the caches")
    args = sp.parse_args(ap, argv)
    R = analysis(args.refresh)
    out = sp.out_dir("fig4_data")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("bf", "ff"):
        for k, (lo, hi) in enumerate(R["bins"]):
            for side in ("more", "less", "diff"):
                v, a, b = R[kind]["est"][f"{side}{k}"]
                rows.append({"pairs": kind, "dG_from": lo, "dG_to": hi, "direction": side,
                             "share": v, "ci_lo": a, "ci_hi": b, "n_seq": R[kind]["n_seq"]})  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "S23_bins.csv", index=False)
    pd.concat(R[k]["seq"][["mean"]].assign(pairs=k) for k in ("bf", "ff")).to_csv(
        out / "S23_sequences.csv"
    )
    print(sp.save(draw(R), "S23"))
    for kind in ("bf", "ff"):
        e = R[kind]["est"]
        print(kind, R[kind]["n_seq"], R[kind]["n_pairs"], "median", round(R[kind]["median"], 4),
              {c: tuple(round(z, 4) for z in e[c]) for c in e if c in ("mean", "small", "large_more", "large_less") or c.startswith("diff")})  # fmt: skip
    print("clear", R["n_more"], R["n_less"])


if __name__ == "__main__":
    main()

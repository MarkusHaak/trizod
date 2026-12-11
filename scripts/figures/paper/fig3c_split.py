#!/usr/bin/env python3
"""Fig. 1d and Supplementary Fig. S25 -- the held-out sets against training: similarity
and disorder.

Since the dataset-first layout (8 Dec 2026) the similarity panel (a below) is Fig. 1d
(``fig1d_split.pdf``, letter d) and the disorder panel (b below) is Supplementary Fig. S25
(``S25.pdf``, a single panel without a letter); they were Fig. 5a and 5b
(``fig5a_split.pdf``, ``fig5b_disorder.pdf``) until then. (The file keeps its old name; it
made Fig. 3c and 3d of the 11 Nov draft.)

a. For each held-out chain (TriZOD test + CheZOD117), its nearest training
representative, i.e. its alignment with the highest bit score: identity against
alignment coverage. The search is the forward
half of the build's stage-2 leakage search (``trizod.dataset.mmseqs.leakage_search_options``:
training chains as query, the held-out chains as target database, ``--alignment-mode 3
--cov-mode 1 -c 0 -s 7.5 --comp-bias-corr 0 --mask 0 --prefilter-mode 2 -e 100 --alt-ali
10``), with ``--min-seq-id 0.2`` instead of the build's 0, so near misses below the
identity threshold are drawn too. Because the held-out chains are the target database,
every E-value is the one the build saw, whatever training set is searched. The query is
the unfiltered tier's representatives (``train/unfiltered/train_unfiltered_best.fasta``);
the representatives of every stricter tier are a subset of them, so the nearest
unfiltered representative is at least as close as the nearest of any tier.

Coverage is the build's (aligned span / chain length, gaps included). Under the
build's leakage rule (``MANIFEST.json`` ``leakage.rule``; "either" since the 2026-11
build) the x axis is the larger of the two coverages, i.e. the better-covered chain,
and the hatched region is the identity and coverage part of the rule: identity >= 30 %
over >= 80 % of the test OR the training chain. Under rule "test" the x axis is the
test-chain coverage. The rule removes a training chain only if the alignment also scores
>= 27 bits (``mmseqs.LEAKAGE_MIN_BITS``), the floor that keeps chance alignments of short
chains out; the label beside the region states the full rule. Each held-out chain is drawn
at its alignment with the highest bit score (ties: identity x coverage, then identity),
its nearest homologue in training (19 Nov 2026, author review). Until then an in-region
alignment was drawn whenever one existed; with ``-e 100`` that was a chance alignment to a
short training chain for 514 of 515 chains. Since 23 Nov 2026 (author review) only
alignments of >= 27 bits are drawn: a sub-floor alignment is no evidence of homology and
the rule leaves it in training, so open sub-floor markers inside the region only confused;
a marker in the region would now be a leak (none should exist for a build that passed its
gate). Two key lines above the axes: the sets ("Shown:", drawn and total chains per set)
and what is drawn (chains with a hit of >= 27 bits, and how many lie in the region).
Counts by tier and rule (every rule with the bit floor) are written to
``fig5ab_numbers.json``.

b. Share of chains by disorder class -- the share of a chain's scored residues that are
disordered at the binary cut (G >= G_DIS) is <= 10 %, 10-90 % or >= 90 % (the key gives the
classes; "mostly disordered" is avoided because the text uses it for > 50 %) --
for the TriZOD test set, CheZOD117 and the training representatives of every tier, each
with its own tier's labels (``scores/<tier>/scores.json``). The test sets use their
released Parquet labels: the unfiltered labels, except for the CheZOD117 chains whose
release label is the tolerant one (\nTolerantLabelDiffTestCheZOD); these are also the
labels Fig. 3c evaluates.

Encodings (``style_paper`` entities): TriZOD test = blue circles, CheZOD117 = vermillion
triangles (row markers in b too); training tiers
= the tier ramp and tier markers (b and c); the excluded region = removed (light grey
hatching, dashed bounds); the disorder classes are an ordinal grey ramp.

``MMSEQS_ARGS`` is the search of the earlier version of this panel (held-out chains as
query against each tier's representatives); the panel no longer uses it, but
``scripts/manuscript/make_numbers.py`` imports it for the ``\\nLeak*Common*`` and
near-redundant-representative macros, so it stays unchanged.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig3c_split.py \
        --out-dir <draft>/Figures/paper [--work-dir <scratch>/fig3]
Outputs: <out-dir>/fig1d_split.pdf and S25.pdf (each W_SINGLE x 58 mm, placed at 1:1;
Fig. 1d beside Fig. 1e, fig1c_scale.py); <out-dir>/fig5_data/fig5a_points.csv,
fig5b_disorder_classes.csv and fig5ab_numbers.json (named by the old figure numbers). The
mmseqs hits are cached in ``--work-dir``
(default ``fig3c_split`` in the cache directory), keyed by the inputs, the options and the
MMseqs2 version; MMseqs2 is ``paper_config.mmseqs_exe`` and must be the version the
bundle's ``MANIFEST.json`` records (the build's), or the script stops.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_paper as sp

from trizod.dataset import mmseqs as mm

# The earlier panel's search; kept verbatim for scripts/manuscript/make_numbers.py.
MMSEQS_ARGS = [
    "--min-seq-id", "0.2", "-c", "0", "-e", "1e-3",
    "--alignment-mode", "3", "-s", "7.5", "--comp-bias-corr", "0", "--mask", "0",
    "--max-seqs", "5000",
]  # fmt: skip
PANEL_MIN_SEQ_ID = 0.2  # the panel's only change to the stage-2 options
ID_MIN, COV_MIN = mm.LEAKAGE_MIN_SEQ_ID, mm.LEAKAGE_MIN_COV
BITS_MIN = mm.LEAKAGE_MIN_BITS  # the rule's bit-score floor (27)
TEST_FASTAS = {
    "test_trizod": sp.BUNDLE / "test" / "TriZOD_test_set.fasta",
    "test_chezod117": sp.BUNDLE / "test" / "CheZOD117_test_set.fasta",
}
# marker areas 30 % smaller than on 11 Nov (figure review item 11: about 250 points
# overplot at 30-45 % identity and 70-80 % coverage); drawn with alpha 0.8
SET_STYLE = {  # label, colour, marker, marker area (pt^2)
    "test_trizod": (sp.TRIZOD_TEST, sp.CAT["test"], "o", 6.3),
    "test_chezod117": ("CheZOD117", sp.CAT["chezod117"], "^", 7.7),
}
SCATTER_ALPHA = 0.8
# Fig. 1d since 10 Dec 2026: both test sets in one mark (colour, area in pt^2)
ONE_STYLE = ("#4D4D4D", 6.3)
# the excluded region is a removed item: light grey hatching (style_paper.ENTITY)
REGION_FILL = sp.patch_kw("removed")
REGION_LINE = "#7F7F7F"
REGION_TINT = "#EDEDED"  # Fig. 1d removed region, solid (hatched until 9 Dec 2026)
# ordered -> disordered; lightest 2.1:1 on white, white text on the middle one 5.0:1 (dataviz
# review 2026-12: #DADADA was 1.4:1 and white on #969696 3.0:1)
CLASS_COLORS = ["#B4B4B4", "#707070", "#333333"]
# share of a chain's scored residues with G >= G_DIS (the binary cut)
CLASS_LABELS = ["≤10%", "10–90%", "≥90%"]
DIS_KEY = f"pct_residues_G_ge_{sp.G_DIS:.2f}"  # key in fig5ab_numbers.json
# Extra counts for the numbers JSON; x = the coverage the rule tests. Every rule also needs
# >= BITS_MIN bits: the search reports alignments up to E = 100, so without the floor
# almost every chain meets every rule by a chance alignment to a short training chain.
RULES = {
    "either_30_80": lambda h: (h.ident >= ID_MIN) & (np.maximum(h.test_cov, h.train_cov) >= COV_MIN) & (h.bits >= BITS_MIN),
    "test_30_80": lambda h: (h.ident >= ID_MIN) & (h.test_cov >= COV_MIN) & (h.bits >= BITS_MIN),
    "both_30_80": lambda h: (h.ident >= ID_MIN) & (np.minimum(h.test_cov, h.train_cov) >= COV_MIN) & (h.bits >= BITS_MIN),
    "test_50_50": lambda h: (h.ident >= 0.50) & (h.test_cov >= 0.50) & (h.bits >= BITS_MIN),
    "test_90_50": lambda h: (h.ident >= 0.90) & (h.test_cov >= 0.50) & (h.bits >= BITS_MIN),
}  # fmt: skip


def leakage_rule() -> str:
    """The rule the build applied (release MANIFEST), else the pipeline default."""
    try:
        man = json.loads((sp.BUNDLE / "MANIFEST.json").read_text())
        return mm.check_rule(man["leakage"]["rule"])
    except (OSError, ValueError, KeyError, TypeError):
        return mm.DEFAULT_LEAKAGE_RULE


def panel_search_options() -> list[str]:
    """The build's stage-2 options with ``--min-seq-id`` lowered to show near misses."""
    opts = mm.leakage_search_options()
    opts[opts.index("--min-seq-id") + 1] = str(PANEL_MIN_SEQ_ID)
    return opts


def run_search(work: Path, refresh: bool) -> tuple[pd.DataFrame, str]:
    """Unfiltered representatives (query) vs all held-out chains (target), cached; with the
    MMseqs2 version of the search (part of the cache key)."""
    work.mkdir(parents=True, exist_ok=True)
    target = work / "test_all.fasta"
    with open(target, "w") as fh:
        for path in TEST_FASTAS.values():
            fh.writelines(f">{k}\n{s}\n" for k, s in sp.read_fasta(path).items())
    query = sp.BUNDLE / "train" / "unfiltered" / "train_unfiltered_best.fasta"
    opts = panel_search_options()
    exe, version = sp.pc.build_mmseqs(sp.B)  # stops unless it is the build's MMseqs2
    key = sp.pc.input_key({
        "query": sp.pc.file_sha256(query), "target": sp.pc.file_sha256(target),
        "options": opts, "mmseqs": version,
    })  # fmt: skip
    out = work / f"panel_hits_{key}.tsv"
    if refresh or not out.exists():
        tmp = work / "tmp_panel"
        cmd = ["easy-search", str(query), str(target), str(out), str(tmp),
               *opts, "--threads", "8", "-v", "1"]  # fmt: skip
        print("mmseqs " + " ".join(cmd), file=sys.stderr)
        sp.pc.run_mmseqs(cmd, work / "mmseqs.log", exe)
        shutil.rmtree(tmp, ignore_errors=True)
    H = pd.DataFrame([dataclasses.asdict(h) for h in mm.parse_leakage_hits(out)])
    H["ident"] = H["pident"] / 100.0
    return H, version


def analyse(hits: pd.DataFrame, set_of: dict, reps: dict, rep_tier: dict, rule: str):
    """``(h, P, counts)``: the hits of the held-out chains (``set_of``: chain -> set) with
    the tested coverage ``xcov`` (``rule``), ``in_region`` and ``leak``; ``P``, one row per
    held-out chain at its nearest training representative (highest bit score); and
    ``counts``, per tier, the chains of each set that meet each of ``RULES``."""
    h = hits[hits["test_id"].isin(set_of)].copy()
    h["set"] = h["test_id"].map(set_of)
    h["ttier"] = h["train_id"].map(rep_tier)
    h["trank"] = h["ttier"].map(sp.RANK)
    h["xcov"] = np.maximum(h.test_cov, h.train_cov) if rule == "either" else h.test_cov
    # in_region: identity and coverage only (the hatched area); leak: also >= BITS_MIN bits,
    # i.e. the build's full rule (trizod.dataset.mmseqs.is_leak, forward direction)
    h["in_region"] = (h.ident >= ID_MIN) & (h.xcov >= COV_MIN)
    h["leak"] = h.in_region & (h.bits >= BITS_MIN)
    h["score"] = h.ident * h.xcov

    rows = []
    for q, s in set_of.items():
        g = h[h["test_id"] == q]
        if g.empty:
            rows.append({"id": q, "set": s, "has_hit": False, "in_region": False,
                         "leak": False})  # fmt: skip
            continue
        # the nearest homologue: the highest bit score (ties: identity x coverage, then
        # identity, then the strictest tier, then the training ID, so mmseqs' hit order
        # does not decide); since 19 Nov 2026, before an in-region alignment was
        # preferred, which with E <= 100 was a chance alignment for 514 of 515
        best = g.sort_values(
            ["bits", "score", "ident", "trank", "train_id"],
            ascending=[False, False, False, False, True],
            kind="stable",
        ).iloc[0]
        rows.append({
            "id": q, "set": s, "has_hit": True, "target": best.train_id, "ident": best.ident,
            "xcov": best.xcov, "test_cov": best.test_cov, "train_cov": best.train_cov,
            "test_len": best.test_len, "train_len": best.train_len, "evalue": best.evalue,
            "ttier": best.ttier, "in_region": bool(best.in_region), "bits": best.bits,
            "leak": bool(best.leak),
        })  # fmt: skip
    P = pd.DataFrame(rows)

    counts = {}
    for t in sp.TIERS:  # cumulative: alignments to that tier's representatives
        own = h[h.train_id.isin(reps[t])]
        c = {}
        for s in TEST_FASTAS:
            ss = own[own.set == s]
            c[s] = {
                name: int(ss[rule_(ss)]["test_id"].nunique())
                for name, rule_ in RULES.items()
            }
            c[s]["any_hit"] = int(ss["test_id"].nunique())
        c["reps_in_region_any_test_chain"] = int(  # full rule: region and bit floor
            own[own.leak]["train_id"].nunique()
        )
        counts[t] = c
    return h, P, counts


def disorder_strip(test_ids: dict, reps: dict):
    """Rows of Supplementary Fig. S25: the test sets with their released labels (the Parquet's), the
    training representatives of each tier with that tier's labels (``scores.json``)."""
    df = sp.load_main(["id", "gscores"])
    g_rel = dict(zip(df["id"], df["gscores"]))
    tier_g = {t: sp.load_tier_scores(t, fields=("gscores",)) for t in sp.TIERS}

    def dis_frac(g) -> float:
        g = sp.arr(g)
        g = g[np.isfinite(g)]
        return np.nan if g.size == 0 else float((g >= sp.G_DIS).mean())

    def res_share(gs) -> float:
        a = np.concatenate([sp.arr(g) for g in gs])
        a = a[np.isfinite(a)]
        return float(100 * (a >= sp.G_DIS).mean())

    sets = [  # the order of the rows in Supplementary Fig. S25
        (sp.TRIZOD_TEST, [g_rel[i] for i in test_ids["test_trizod"]], sp.CAT["test"]),
        (
            "CheZOD117",
            [g_rel[i] for i in test_ids["test_chezod117"]],
            sp.CAT["chezod117"],
        ),
    ]
    for t in sp.TIERS:
        sets.append(
            (
                f"Training, {t}",
                [tier_g[t][i]["gscores"] for i in sorted(reps[t])],
                sp.CAT["train"],
            )
        )
    strip = []
    for name, gs, col in sets:
        fr = np.array([dis_frac(g) for g in gs])
        fr = fr[np.isfinite(fr)]
        sh = [
            (fr <= 0.10).mean(),
            ((fr > 0.10) & (fr < 0.90)).mean(),
            (fr >= 0.90).mean(),
        ]
        strip.append({
            "set": name, "n": int(fr.size), "shares": [float(x) for x in sh], "color": col,
            DIS_KEY: round(res_share(gs), 2),
            "chains_gt_50pct_disordered": int((fr > 0.5).sum()),
        })  # fmt: skip
    return strip


# Both panels are half-width cells (W_SINGLE) placed at 1:1 and share the axes' bottom and
# top. Since 8 Dec 2026 panel a is Fig. 1d, beside Fig. 1e (fig1c_scale.py, its x axis on
# the same line), and panel b is Supplementary Fig. S25, alone. (file name, letter or None)
OUT_A = ("fig1d_split", "d")  # fig5a_split.pdf, letter a, until 8 Dec 2026
OUT_B = ("S25", None)  # fig5b_disorder.pdf, letter b, until 8 Dec 2026
H_AB = 58.0  # mm, height of both
AX_Y0_AB, AX_H_AB = 9.5, 40.5  # bottom and height of both axes, mm
Y_LIM_A = (17.5, 102.0)  # identity (%): no marker on an axis
X_LIM_A = (-2.0, 102.0)  # coverage (%)
EDGE = "white"  # thin white edge separates overlapping markers
# Fig. 1d: identity (%) of the top of the rule label, below the 100 % row
RULE_Y_A = 91.0
MARK_X, LABEL_X = 1.8, 3.6  # S25 row labels: marker centre and text start, mm


def draw_a(P: pd.DataFrame, rule: str, letter: str | None = OUT_A[1]):
    """Fig. 1d: each held-out chain at its nearest training representative (highest bit
    score), and, in a column of its own, the number of held-out chains without a training hit
    of at least the bit floor.

    Since 9 Dec 2026 (author review ME-92, "can't we make a no hit section?", and ME-97) every
    held-out chain is drawn: those without a hit of >= the floor sit in the "no hit" column,
    one mark per chain (missing items drawn apart, as naniar does; Song & Szafir 2019); since
    11 Dec 2026 (ME-130) the column gives their count instead of the marks. Since
    10 Dec 2026 (author review ME-112, ME-113: simpler to parse) both test sets share one
    mark, so the panel needs no key (the message holds for every test chain), the column is
    labelled in words instead of by the bit floor, and the axis titles are short (the caption
    defines them). The excluded region is a solid tint (Nature: solid colours, not patterns),
    labelled inside, and the column has no frame (ME-116, ME-117).
    Only alignments at or above the bit floor are placed (23 Nov 2026): one in the region
    would be a leak. ``letter``: the panel letter (None: no letter)."""
    import matplotlib.patches as mpatches

    W, H = sp.FIG1_W["d"], sp.FIG1_ROW_H
    fig = sp.figure(W, H)
    left, col_w, gap = 10.0, 7.0, 2.5
    top, ax_h = sp.FIG1_AX_TOP, sp.FIG1_AX_BOTTOM - sp.FIG1_AX_TOP
    ax_w = W - left - gap - col_w - 1.0
    ax = sp.axes_mm(fig, left, top, ax_w, ax_h)
    hi = Y_LIM_A[1]
    x0, y0 = 100 * COV_MIN, 100 * ID_MIN
    ax.add_patch(mpatches.Rectangle((x0, y0), X_LIM_A[1] - x0, hi - y0,
                                    facecolor=REGION_TINT, edgecolor="none", zorder=0))  # fmt: skip
    ax.plot([x0, x0, X_LIM_A[1]], [hi, y0, y0], color=REGION_LINE, lw=0.6, zorder=1)
    # the label inside the region it names, along its height (author review ME-116, 10 Dec
    # 2026: beside the region it read as a label of the points)
    ax.text((x0 + X_LIM_A[1]) / 2, (y0 + hi) / 2, "excluded from training", rotation=90,
            ha="center", va="center", color=sp.INK, fontsize=sp.FS_BODY)  # fmt: skip
    shown = P.has_hit & (P.bits >= BITS_MIN)
    test = P.set.isin(list(SET_STYLE))
    pts = P[shown & test]
    ax.scatter(100 * pts.xcov, 100 * pts.ident, s=ONE_STYLE[1], marker="o",
               facecolor=ONE_STYLE[0], edgecolor=EDGE, linewidths=0.3, alpha=SCATTER_ALPHA,
               zorder=3)  # fmt: skip
    ax.set_xlim(*X_LIM_A)
    ax.set_ylim(*Y_LIM_A)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Sequence identity (%)")
    # the "no hit" column: since 11 Dec 2026 (author review ME-130 on page ad089afcb0: a
    # grid of one mark per chain read oddly) the count of held-out chains without a hit
    # >= the bit floor, in words, instead of one mark per chain
    col_top = 6.0  # mm below the scatter's top: room for the column's label
    cx = sp.axes_mm(fig, left + ax_w + gap, top + col_top, col_w, ax_h - col_top)
    n = int((test & ~shown).sum())
    cx.text(0.5, 0.97, f"{n:,}\nchains", transform=cx.transAxes, ha="center", va="top",
            fontsize=sp.FS_BODY, linespacing=1.1, color=sp.INK)  # fmt: skip
    cx.set_xticks([])
    cx.set_yticks([])
    # its label above the column: below it, it would run into the 100 % tick of the x axis
    cx.text(0.5, 1.03, "no hit in\ntraining", transform=cx.transAxes, ha="center",
            va="bottom", fontsize=sp.FS_BODY, linespacing=1.1)  # fmt: skip
    # no frame (author review ME-117, 10 Dec 2026): a framed column looked like a second
    # copy of the excluded region beside it; the gap, the grid of marks and the label set
    # the column apart from the identity axis
    for side in ("left", "top", "right", "bottom"):
        cx.spines[side].set_visible(False)
    if letter:
        sp.fig_label(fig, letter, 0.0, 0.0)
        # 10 Dec 2026 (results-story review, author decision 9a): the title says what was
        # done; "No test chain has a similar training chain" (9-10 Dec) read as no shared
        # sequence at all, while shorter shared segments remain (R4). Two lines: one would
        # need 80 mm.
        # 11 Dec 2026 (author note ME-153: shorten): one line; the caption names the criterion
        sp.panel_title(fig, "Similar training chains were removed")
    return fig


def draw_b(strip: list, letter: str | None = OUT_B[1]):
    """Supplementary Fig. S25: chains of each set by their share of disordered residues
    (``letter``: the panel letter, None for none)."""
    import matplotlib.patches as mpatches

    W, H = sp.W_SINGLE, H_AB
    fig = sp.figure(W, H)
    ys = [0.0, 1.0, 2.5, 3.5, 4.5, 5.5]
    ax_x0, ax_w = 29.0, 46.0
    ax = fig.add_axes([ax_x0 / W, AX_Y0_AB / H, ax_w / W, AX_H_AB / H])
    for y, s in zip(ys, strip):
        left = 0.0
        for c, (v, cc) in enumerate(zip(s["shares"], CLASS_COLORS)):
            ax.barh(y, v, left=left, color=cc, height=0.66, edgecolor="white", lw=0.5)
            if v >= 0.09:
                ax.text(left + v / 2, y, f"{100 * v:.0f}", ha="center", va="center",
                        fontsize=sp.FS_BODY, color="black" if c == 0 else "white")  # fmt: skip
            left += v
    ax.set_yticks(ys)
    ax.set_yticklabels([""] * len(ys))
    ax.set_ylim(ys[-1] + 0.55, -0.55)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Chains (%)")
    # row labels: set marker (test sets) or tier marker (training), then the name and n
    span = ys[-1] + 1.1

    def to_fig_y(y):
        return (AX_Y0_AB + AX_H_AB * (ys[-1] + 0.55 - y) / span) / H

    keys = ["test", "chezod117"]
    for k, (y, s) in enumerate(zip(ys, strip)):
        fy = to_fig_y(y)
        name = s["set"].replace("Training, ", "")
        fig.text(LABEL_X / W, fy, f"{name} ({s['n']:,})", ha="left", va="center",
                 fontsize=sp.FS_BODY)  # fmt: skip
        if k < 2:
            mk = sp.marker_kw(keys[k], ms=3.6)
        else:
            # tier rows: a square swatch in the tier colour, not the tier marker, so that in
            # Figs. 1d and S25 circles and triangles mean only the two test sets (review item 5)
            mk = {"ls": "", "marker": "s", "color": sp.TIER_COLORS[name],
                  "mfc": sp.TIER_COLORS[name], "mec": sp.TIER_COLORS[name], "ms": 3.4}  # fmt: skip
        fig.add_artist(Line2D([MARK_X / W], [fy], transform=fig.transFigure, **mk))
    # header above the four training rows
    fig.text(0.6 / W, to_fig_y((ys[1] + ys[2]) / 2 + 0.08), "Training tier", ha="left",
             va="center", fontsize=sp.FS_BODY)  # fmt: skip
    # class key above the axes, one row, preceded by its title
    y_key = (AX_Y0_AB + AX_H_AB + 2.6) / H
    # after the panel letter; without one, flush with the "Training tier" header
    t = fig.text((5.0 if letter else 0.6) / W, y_key, f"Residues with G ≥ {sp.G_DIS:.2f}:",
                 ha="left", va="center", fontsize=sp.FS_BODY)  # fmt: skip
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    xk = t.get_window_extent(rnd).x1 / fig.dpi / sp.MM + 2.0
    for c, lab in zip(CLASS_COLORS, CLASS_LABELS):
        fig.add_artist(mpatches.Rectangle((xk / W, y_key - 1.0 / H), 2.6 / W, 2.0 / H,
                                          transform=fig.transFigure, facecolor=c,
                                          edgecolor="none"))  # fmt: skip
        t = fig.text(
            (xk + 3.3) / W, y_key, lab, ha="left", va="center", fontsize=sp.FS_BODY
        )
        fig.canvas.draw()
        xk = t.get_window_extent(rnd).x1 / fig.dpi / sp.MM + 2.4
    if letter:
        sp.fig_label(fig, letter, 0.0, 0.0)
    return fig


def _plotted_points(P: pd.DataFrame) -> dict:
    """Per held-out set: the chains, those drawn in Fig. 1d, with and without a hit, in
    the hatched region (below and at or above the bit floor) and the drawn bits and
    identity."""
    return {
        s: {
            "n": int((P.set == s).sum()),
            "drawn": int(((P.set == s) & P.drawn).sum()),
            "has_hit": int(((P.set == s) & P.has_hit).sum()),
            "no_hit": int(((P.set == s) & ~P.has_hit).sum()),
            "in_region": int(((P.set == s) & P.in_region).sum()),
            "in_region_below_bit_floor": int(
                ((P.set == s) & P.in_region & (P.bits < BITS_MIN)).sum()
            ),
            "in_region_at_or_above_bit_floor": int(
                ((P.set == s) & P.in_region & (P.bits >= BITS_MIN)).sum()
            ),
            "in_region_drawn": int(((P.set == s) & P.in_region & P.drawn).sum()),
            "bits_drawn": {
                q: float(P[(P.set == s) & P.drawn].bits.agg(q))
                for q in ("min", "median", "max")
            },
            "max_identity_drawn": round(
                float(P[(P.set == s) & P.drawn].ident.max()), 3
            ),
        }
        for s in TEST_FASTAS
    }


def _numbers(
    rule: str,
    mm_version: str,
    counts: dict,
    plotted: dict,
    H: pd.DataFrame,
    P: pd.DataFrame,
    strip: list,
) -> dict:
    """``fig5ab_numbers.json``: the definitions, the counts by tier and rule, the drawn
    points, the alignments in the region and the disorder classes of Supplementary Fig.
    S25."""
    return {
        "definition": {
            "release": sp.RELEASE,
            "pipeline": sp.PIPELINE,
            "search": f"mmseqs easy-search train_unfiltered_best.fasta (query) vs TriZOD_test_set.fasta + "
            "CheZOD117_test_set.fasta (target) "
            f"{' '.join(panel_search_options())} (mmseqs {mm_version}); "
            "the build's stage-2 options with --min-seq-id lowered from 0.3",
            "disorder_cut": f"G >= {sp.G_DIS:.2f} (style_paper.G_DIS)",
            "leakage_rule": rule,
            "x": "max(test-chain, training-chain coverage)"
            if rule == "either"
            else "test-chain coverage",
            "region": f"identity >= {ID_MIN} and x >= {COV_MIN} (hatched); the build removes a training chain "
            f"only if the alignment also scores >= {BITS_MIN:g} bits",
            "plotted_alignment": "per held-out chain: its alignment with the highest bit score (ties: identity x x, "
            f"then identity), drawn when it scores >= {BITS_MIN:g} bits (column drawn of fig5a_points.csv)",
            "cumulative": "a chain counts at tier t if an alignment to a representative of tier t satisfies the rule; "
            "one search, E-values against the held-out target database as in the build; every rule, and "
            f"reps_in_region_any_test_chain, also requires >= {BITS_MIN:g} bits",
            "rules": {
                "either_30_80": ">= 30 % identity over >= 80 % of the test or the training chain",
                "test_30_80": ">= 30 % identity over >= 80 % of the test chain",
                "both_30_80": ">= 30 % identity over >= 80 % of both chains",
                "test_50_50": ">= 50 % identity over >= 50 % of the test chain",
                "test_90_50": ">= 90 % identity over >= 50 % of the test chain",
            },
        },
        "counts_by_tier": counts,
        "plotted_points": plotted,
        "alignments_in_region": {  # every reported alignment, not only the drawn ones
            "any": int(H.in_region.sum()),
            "chains": int(H[H.in_region].test_id.nunique()),
            f"at_or_above_{BITS_MIN:g}_bits": int(H.leak.sum()),
            "max_bits": float(H[H.in_region].bits.max()) if H.in_region.any() else None,
        },
        "median_identity_of_plotted_alignment": float(P[P.drawn].ident.median()),
        "b_disorder_class_pct": {
            s["set"]: {
                "n": s["n"],
                **dict(
                    zip(
                        ["<=10", "10-90", ">=90"],
                        [round(100 * v, 1) for v in s["shares"]],
                    )
                ),
                DIS_KEY: s[DIS_KEY],
                "chains_gt_50pct_disordered": s["chains_gt_50pct_disordered"],
            }
            for s in strip
        },
    }


def held_out(work_dir: Path = sp.TMP / "fig3c_split", refresh: bool = False):
    """``(test_ids, reps, rule, mm_version, H, P, counts)``: the held-out chains, the
    training representatives per tier, the leakage rule and the search behind Fig. 1d, with
    ``P["drawn"]`` (a chain's best alignment at or above the bit floor, what the scatter
    shows; the others are the count beside it). Also read by
    ``scripts/manuscript/make_numbers.py`` for that count (11 Dec 2026)."""
    test_ids = {s: list(sp.read_fasta(p)) for s, p in TEST_FASTAS.items()}
    set_of = {i: s for s, ids in test_ids.items() for i in ids}
    reps = {
        t: set(sp.read_fasta(sp.BUNDLE / "train" / t / f"train_{t}_best.fasta"))
        for t in sp.TIERS
    }
    for a, b in zip(sp.TIERS[1:], sp.TIERS[:-1]):
        assert reps[a] <= reps[b], "training representatives are expected to be nested"
    rep_tier = {}
    for t in sp.TIERS:  # strictest tier at which a chain is a representative
        for i in reps[t]:
            rep_tier[i] = t
    rule = leakage_rule()
    hits, mm_version = run_search(work_dir, refresh)
    H, P, counts = analyse(hits, set_of, reps, rep_tier, rule)
    P["drawn"] = P.has_hit & (P.bits >= BITS_MIN)
    return test_ids, reps, rule, mm_version, H, P, counts


def main(argv=None) -> None:
    ap = sp.cli(__doc__)
    ap.add_argument("--work-dir", type=Path, default=sp.TMP / "fig3c_split")
    ap.add_argument("--refresh", action="store_true", help="re-run the mmseqs search")
    args = sp.parse_args(ap, argv)

    test_ids, reps, rule, mm_version, H, P, counts = held_out(
        args.work_dir, args.refresh
    )
    n_in, n_leak = int(P.in_region.sum()), int(H.leak.sum())
    print(f"{n_in} held-out chains drawn in the hatched region; alignments there reaching "
          f"{BITS_MIN:g} bits (leaks): {n_leak}", file=sys.stderr)  # fmt: skip
    if n_leak:
        print(
            f"WARNING: {n_leak} alignments meet the full leakage rule", file=sys.stderr
        )
    strip = disorder_strip(test_ids, reps)

    pdf = sp.save(draw_a(P, rule), OUT_A[0])
    pdf_d = sp.save(draw_b(strip), OUT_B[0])

    # drawn (held_out) = what Fig. 1d shows: a chain's best alignment at or above the bit floor
    plotted = _plotted_points(P)
    out = _numbers(rule, mm_version, counts, plotted, H, P, strip)
    data_dir = sp.out_dir("fig5_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    P.to_csv(data_dir / "fig5a_points.csv", index=False)
    pd.DataFrame(
        [
            {
                "set": s["set"],
                "n": s["n"],
                **dict(zip(["le10", "10to90", "ge90"], s["shares"])),
                DIS_KEY: s[DIS_KEY],
            }
            for s in strip
        ]
    ).to_csv(data_dir / "fig5b_disorder_classes.csv", index=False)
    (data_dir / "fig5ab_numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"wrote {pdf} and {pdf_d}", file=sys.stderr)


if __name__ == "__main__":
    main()

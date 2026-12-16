#!/usr/bin/env python3
"""Fig. 1e -- scale: TriZOD against CheZOD1325 in chains, residues and sequence clusters.

Fig. 1e (``fig1e_scale.pdf``, 78 x 58 mm) since the dataset-first layout of 8 Dec 2026;
until then Fig. 1c (``fig1c.pdf``, 52 x 73 mm, beside the record of Fig. 1b).

The panel is a dumbbell plot on one log axis, one row per like-for-like count, with the
fold change written above each row (the axis is logarithmic, so equal folds span equal
distances). TriZOD is a black filled circle and CheZOD1325 a grey open circle (the entity
encodings of ``style_paper.ENTITY``), named by direct labels on the top row:

* **chains** -- scored chains in the release (one Parquet row each) against the
  1,325 CheZOD1325 proteins;
* **residues** -- residues with a released G-score (``mask`` true) against the
  residues with a published CheZOD1325 Z-score (value != 999);
* **sequence clusters** -- clusters at 50 % identity / 80 % coverage, computed for
  both sets with *identical* MMseqs2 flags: ``easy-cluster --min-seq-id 0.5 -c 0.8``
  plus the build's ``COMMON`` block (``trizod.dataset.mmseqs.COMMON``:
  ``--alignment-mode 3 --cov-mode 0 -s 7.5 --comp-bias-corr 0 --mask 0``),
  single-threaded so the counts are reproducible. The TriZOD point uses the
  like-for-like scope -- distinct non-bound sequences of at least 20 residues,
  because CheZOD1325 excluded complexes.

The analysis (``compute()``) also counts the clusters over all distinct scored
sequences and the CheZOD117 reference values; they stay in the printed check and are
no longer drawn (Fig. 1 was simplified on 11 Nov 2026), so the Source Data holds only
the six plotted values.

Inputs (read-only): the release Parquet (``sequence``, ``is_bound``, ``length``,
``mask``); ``data/external/chezod/protein_nmr_1325/allseqs1325.txt`` (sequences;
the sibling ``allseqs1325.fasta`` is malformed) and ``allscores1325newest.txt``
(published Z-scores, 999 = missing); ``data/external/chezod/seth_github/
CheZOD117_test_set_sequences.fasta``. Clustering results are cached in
``--work-dir`` (default ``fig1c_mmseqs`` in the cache directory), keyed by the input
sequences, the command and the MMseqs2 version (``paper_config.mmseqs_exe``; it must be the
version the bundle's MANIFEST records, else the script stops).

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig1c_scale.py \
        --out-dir <draft>/Figures/paper
Outputs: ``<out-dir>/fig1e_scale.pdf`` (vector, ``W_SINGLE`` = 78 mm wide and 58 mm high,
placed at 1:1 beside Fig. 1d, ``fig1d_split.pdf`` from
``fig3c_split.py``, with the x axes on one line) and ``<out-dir>/source_data/fig1c.csv``
(named by the old figure number); prints the plotted numbers and compares
them with the macros of the draft's ``numbers.tex`` (``--numbers``; by default the one
found above ``--out-dir``). A difference ends the run with an error, after the figure is
written.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_paper as sp

sys.path.insert(0, str(sp.REPO))
from trizod.dataset.mmseqs import COMMON

CZ1325_SEQS = sp.CHEZOD_1325 / "allseqs1325.txt"
CZ1325_SCORES = sp.CHEZOD_1325 / "allscores1325newest.txt"
CZ117_SEQS = sp.CHEZOD / "seth_github" / "CheZOD117_test_set_sequences.fasta"
MIN_LEN = 20  # like-for-like scope: chains of at least 20 aa (the build's assembly cut)
CLUSTER_ARGS = ["--min-seq-id", "0.5", "-c", "0.8", *COMMON, "--threads", "1"]

# the numbers.tex macros the text quotes for this panel (for the self-check only)
CHECK_MACROS = {
    "trizod_chains": "nChainsScored",
    "trizod_residues": "nResiduesScored",
    "trizod_seqs_like": "nSeqsTriZODNonBoundTwenty",
    "trizod_clusters_like": "nClustersTriZODNonBound",
    "trizod_clusters_all": "nClustersTriZODAll",
    "cz1325_chains": "nCheZODFullProteins",
    "cz1325_residues": "nCheZODFullResidues",
    "cz1325_clusters": "nClustersCheZODFull",
}


def find_numbers(out_dir: Path) -> Path | None:
    """``numbers.tex`` of the draft that holds ``out_dir`` (``Figures/`` or ``Figures/paper/``).

    A file at the draft's top level is a fresh one, not yet moved to ``numbers/``."""
    for draft in out_dir.resolve().parents[:2]:
        for path in (draft / "numbers.tex", draft / "numbers" / "numbers.tex"):
            if path.exists():
                return path
    return None


def read_macros(path: Path) -> dict:
    """Integer values of ``CHECK_MACROS`` in ``numbers.tex``."""
    txt = path.read_text()
    out = {}
    for key, name in CHECK_MACROS.items():
        m = re.search(r"\\newcommand\{\\" + name + r"\}\{([0-9{},]+)\}", txt)
        if m:
            out[key] = int(re.sub(r"[^0-9]", "", m.group(1)))
    return out


# ----------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------
def read_chezod1325() -> tuple[list[str], int]:
    """CheZOD1325 sequences (one per protein, duplicates kept) and scored residues."""
    seqs = []
    with open(CZ1325_SEQS) as fh:
        for line in fh:
            f = line.split()
            if len(f) >= 2:
                seqs.append(f[1])
    n_res = 0
    with open(CZ1325_SCORES) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("["):
                vals = [float(x) for x in line.strip("[]").split(",") if x.strip()]
                n_res += sum(1 for v in vals if v != 999)
    return seqs, n_res


def mmseqs_clusters(name: str, seqs: list[str], work: Path) -> dict:
    """Number of 50/80 clusters over ``seqs``, cached by the input, the command and the
    MMseqs2 version (``paper_config.mmseqs_exe``, which must be the build's)."""
    cmd_tail = list(CLUSTER_ARGS)
    exe, version = sp.pc.build_mmseqs(sp.B)
    key = sp.pc.input_key(
        {"seqs": "\n".join(seqs), "args": cmd_tail, "mmseqs": version}
    )
    cache = work / f"clusters_{name}_{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    wd = work / f"clu_{name}_{key}"
    wd.mkdir(parents=True, exist_ok=True)
    fa = wd / "in.fasta"
    with open(fa, "w") as fh:
        fh.writelines(f">s{i}\n{s}\n" for i, s in enumerate(seqs))
    sp.pc.run_mmseqs(
        ["easy-cluster", fa, wd / "res", wd / "tmp", *cmd_tail], wd / "mmseqs.log", exe
    )
    with open(wd / "res_cluster.tsv") as fh:
        reps = {ln.split("\t")[0] for ln in fh if ln.strip()}
    out = {
        "name": name,
        "n_seqs": len(seqs),
        "n_clusters": len(reps),
        "mmseqs": version,
        "cmd": "mmseqs easy-cluster " + " ".join(cmd_tail),
    }
    cache.write_text(json.dumps(out, indent=1))
    shutil.rmtree(wd / "tmp", ignore_errors=True)
    return out


def compute(work: Path) -> pd.DataFrame:
    """The panel's counts: one row per ``quantity`` (chains, residues, clusters) and
    ``set`` (TriZOD, CheZOD1325, CheZOD117 and, for clusters, TriZOD over all sequences),
    with its definition, the MMseqs2 command and version, and the ratio to CheZOD1325.
    ``attrs`` holds the numbers of clustered TriZOD sequences. ``work``: the MMseqs2 cache
    directory."""
    df = sp.load_main(columns=["id", "sequence", "is_bound", "length", "mask"])
    tz_chains = len(df)
    tz_res = int(sum(np.asarray(m, bool).sum() for m in df["mask"]))
    seqs_all = sorted(set(df.sequence))
    seqs_like = sorted(
        set(df.sequence[(~df.is_bound.astype(bool)) & (df.length >= MIN_LEN)])
    )
    cz, cz_res = read_chezod1325()
    cz117 = list(sp.read_fasta(CZ117_SEQS).values())

    c_like = mmseqs_clusters("trizod_nonbound20", seqs_like, work)
    c_all = mmseqs_clusters("trizod_all", seqs_all, work)
    c_cz = mmseqs_clusters("chezod1325", cz, work)
    c_117 = mmseqs_clusters("chezod117", cz117, work)

    rows = [
        ("chains", "TriZOD", tz_chains, "scored chains (Parquet rows)"),
        ("chains", "CheZOD1325", len(cz), "proteins (allseqs1325.txt)"),
        ("chains", "CheZOD117", len(cz117), "proteins (published sequences)"),
        ("residues", "TriZOD", tz_res, "residues with a released G-score (mask)"),
        (
            "residues",
            "CheZOD1325",
            cz_res,
            "residues with a published Z-score (!= 999)",
        ),
        (
            "residues",
            "CheZOD117",
            sum(map(len, cz117)),
            "residues of the published sequences",
        ),
        (
            "clusters",
            "TriZOD",
            c_like["n_clusters"],
            f"50/80 clusters of {c_like['n_seqs']} distinct non-bound sequences >= {MIN_LEN} aa",
        ),
        (
            "clusters",
            "TriZOD (all sequences)",
            c_all["n_clusters"],
            f"50/80 clusters of all {c_all['n_seqs']} distinct scored sequences",
        ),
        (
            "clusters",
            "CheZOD1325",
            c_cz["n_clusters"],
            f"50/80 clusters of {c_cz['n_seqs']} sequences",
        ),
        (
            "clusters",
            "CheZOD117",
            c_117["n_clusters"],
            f"50/80 clusters of {c_117['n_seqs']} sequences",
        ),
    ]
    out = pd.DataFrame(rows, columns=["quantity", "set", "value", "definition"])
    out["mmseqs_command"] = np.where(out.quantity == "clusters", c_like["cmd"], "")
    out["mmseqs_version"] = np.where(out.quantity == "clusters", c_like["mmseqs"], "")
    base = out[out.set == "CheZOD1325"].set_index("quantity").value
    out["ratio_to_chezod1325"] = [v / base[q] for q, v in zip(out.quantity, out.value)]
    out.attrs["n_seqs_like"] = c_like["n_seqs"]
    out.attrs["n_seqs_all"] = c_all["n_seqs"]
    return out


# ----------------------------------------------------------------------------------
# plot
# ----------------------------------------------------------------------------------
# Fig. 1 layout (dataset-first, 8 Dec 2026): this panel is a half-width cell beside Fig. 1d
# (fig3c_split.draw_a, W_SINGLE x 58 mm), both placed at 1:1. Until then it was 52 x 73 mm
# beside the 105-mm record of Fig. 1b (now Fig. 2a, fig1b_record.py).
OUT_NAME, LETTER = "fig1e_scale", "e"  # fig1c.pdf, letter c, until 8 Dec 2026
DATA_NAME = "fig1c"  # its source data, source_data/fig1c.csv (the old figure number)
FIG_W, FIG_H = sp.W_SINGLE, 58.0  # height as fig3c_split.H_AB
# axes box (left, top, width, height in mm): the bottom, 9.5 mm above the lower edge, is
# that of Fig. 1d (fig3c_split.AX_Y0_AB), so the two x axes sit on one line
AX_BOX = (14.0, 3.4, FIG_W - 14.0 - 3.0, FIG_H - 9.5 - 3.4)
XLIM = (7e2, 3e6)
ROWS = [  # (quantity, row label), top to bottom
    ("chains", "Chains"),
    ("residues", "Residues"),
    ("clusters", "Sequence\nclusters"),
]
LETTER_BASELINE = 2.5  # mm from the top
# one colour per entity (style_paper.ENTITY): TriZOD black filled, CheZOD1325 grey open
C_LINK = sp.CAT["light"]
MS = 5.0  # marker diameter (pt)


def plot(d: pd.DataFrame, out_name: str) -> None:
    """Fig. 1e: one dumbbell per row of ``ROWS`` from the :func:`compute` table ``d``."""
    from matplotlib import ticker as mticker

    fig = sp.figure(FIG_W, FIG_H)
    left, top, w, h = AX_BOX
    ax = sp.axes_mm(fig, left, top, w, h)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    n = len(ROWS)
    ax.set_ylim(n - 0.45, -0.7)  # top row first; room above for the fold labels
    v = d.set_index(["quantity", "set"]).value
    for i, (q, _) in enumerate(ROWS):
        tz, cz = v[(q, "TriZOD")], v[(q, "CheZOD1325")]
        ax.plot([cz, tz], [i, i], color=C_LINK, lw=1.4, solid_capstyle="butt", zorder=2)
        for x, key in ((cz, "chezod1325"), (tz, "release")):
            ax.plot(x, i, **sp.marker_kw(key, ms=MS, mew=1.0), zorder=3, clip_on=False)
        sp.direct_label(
            ax,
            np.sqrt(tz * cz),  # midpoint on the log axis
            i,
            f"{tz / cz:.1f}×",
            dx_mm=0,
            dy_mm=1.4,
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    # direct labels instead of a legend, on the "Residues" row: it has free space left of
    # the CheZOD1325 circle, and room under the TriZOD dot inside the axes (on the top
    # row the two labels crowded one dot and crossed the 10k grid line; review item 8)
    v1 = ROWS[1][0]
    knock = {"facecolor": "white", "edgecolor": "none", "pad": 0.4}  # gap in the grid
    sp.direct_label(ax, v[(v1, "CheZOD1325")], 1, "CheZOD1325", dx_mm=-1.6, ha="right",
                    bbox=knock, zorder=4)  # fmt: skip
    sp.direct_label(ax, v[(v1, "TriZOD")], 1, "TriZOD", dx_mm=1.2, dy_mm=-1.8, ha="right",
                    va="top", bbox=knock, zorder=4)  # fmt: skip
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _, lab in ROWS], linespacing=1.1)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_minor_locator(mticker.NullLocator())  # decades only: fewer marks
    ax.xaxis.grid(True, which="major", color="0.88", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Count (log scale)", labelpad=1.0)
    fig.text(
        0.0,
        1 - LETTER_BASELINE / FIG_H,
        LETTER,
        fontsize=sp.FS_PANEL,
        fontweight="bold",
        ha="left",
        va="baseline",
    )
    sp.save(fig, out_name)


# ----------------------------------------------------------------------------------
def _check(name, got, ref, tol=0):
    """Print whether ``got`` lies within ``tol`` of the numbers.tex value ``ref``."""
    if ref is None:
        print(f"  ---- {name}: data {got:,}  (no macro to compare)")
        return True
    ok = abs(got - ref) <= tol
    print(f"  {'OK  ' if ok else 'DIFF'} {name}: data {got:,}  numbers.tex {ref:,}")
    return ok


def main() -> None:
    ap = sp.cli(__doc__)
    ap.add_argument("--work-dir", type=Path, default=sp.TMP / "fig1c_mmseqs")
    ap.add_argument(
        "--numbers", type=Path, help="numbers.tex to check the counts against"
    )
    args = sp.parse_args(ap)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    d = compute(args.work_dir)
    print(d.drop(columns=["mmseqs_command", "mmseqs_version"]).to_string(index=False))
    print("cluster command:", d.mmseqs_command[d.quantity == "clusters"].iloc[0])
    v = d.set_index(["quantity", "set"]).value
    numbers = args.numbers or find_numbers(args.out_dir)
    ref = read_macros(numbers) if numbers else {}
    print(
        f"check against {numbers} (cluster counts may differ by a few between single- "
        "and multi-threaded MMseqs2 runs):"
        if numbers
        else "no numbers.tex: values printed without a check"
    )
    differ = []
    for label, got, key, tol in (
        ("TriZOD chains", v[("chains", "TriZOD")], "trizod_chains", 0),
        ("TriZOD scored residues", v[("residues", "TriZOD")], "trizod_residues", 0),
        (
            "TriZOD like-for-like sequences",
            d.attrs["n_seqs_like"],
            "trizod_seqs_like",
            0,
        ),
        (
            "TriZOD like-for-like clusters",
            v[("clusters", "TriZOD")],
            "trizod_clusters_like",
            10,
        ),
        (
            "TriZOD all-sequence clusters",
            v[("clusters", "TriZOD (all sequences)")],
            "trizod_clusters_all",
            10,
        ),
        ("CheZOD1325 proteins", v[("chains", "CheZOD1325")], "cz1325_chains", 0),
        (
            "CheZOD1325 scored residues",
            v[("residues", "CheZOD1325")],
            "cz1325_residues",
            0,
        ),
        ("CheZOD1325 clusters", v[("clusters", "CheZOD1325")], "cz1325_clusters", 10),
    ):
        if not _check(label, int(got), ref.get(key), tol):
            differ.append(label)
    for q in ("chains", "residues", "clusters"):
        print(f"  ratio {q}: {v[(q, 'TriZOD')] / v[(q, 'CheZOD1325')]:.2f}x")
    print(
        "  ratio clusters (all sequences): "
        f"{v[('clusters', 'TriZOD (all sequences)')] / v[('clusters', 'CheZOD1325')]:.2f}x"
    )

    (args.out_dir / "source_data").mkdir(parents=True, exist_ok=True)
    plotted = d[d.set.isin(["TriZOD", "CheZOD1325"])]
    plotted.to_csv(args.out_dir / "source_data" / f"{DATA_NAME}.csv", index=False)
    plot(d, OUT_NAME)
    print(f"wrote {args.out_dir / (OUT_NAME + '.pdf')}")
    if differ:
        raise SystemExit(f"differs from {numbers}: {', '.join(differ)}")


if __name__ == "__main__":
    main()

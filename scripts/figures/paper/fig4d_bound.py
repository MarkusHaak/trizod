#!/usr/bin/env python3
"""Fig. 4c -- labels of bound chains follow the bound state.

Fig. 4c (``fig4c_bound.pdf``) since the dataset-first layout of 8 Dec 2026; Fig. 4d
(``fig4d_bound.pdf``) until then. The size is unchanged (160 x 41 mm).

Left, per-residue G of one construct deposited free (solid) and bound (dashed), in UniProt
numbering, for two systems known to fold on binding and a fuzzy control (``Case.panel``;
RCAN1 and ACTR are computed for Supplementary Table 17 but not drawn: RCAN1 is perdeuterated,
and free and bound ACTR come from two studies). Grey, the area between the two profiles; its
signed mean is the Delta G printed above each profile:

* 4E-BP1 on eIF4E (BMRB 27003 / 26997), RCAN1 on calcineurin (27801 / 27997), ACTR on the
  CBP NCBD (15397 / 5228, two studies of one laboratory), measles NTAIL on XD (6566 / 6567)
  and prothymosin alpha on histone H1 (27215 / 27216, a fuzzy complex).
* Regions (not drawn since 2026-11-30; Supplementary Table 17 and ``in_region`` of
  fig4d_profiles.csv), the residues the cited study reports ordered in the complex (column
  paper_region of harden_C01/regions.csv, one rule for all cases): 4E-BP1 54-72 and 78-83
  (Peter et al. 2015, PDB 4UED), RCAN1 129-138, 142-145 and 154-159 (Li et al. 2020), the
  ACTR helices 1049-1060, 1069-1075 and 1078-1088 (PDB 1KBH) and NTAIL 487-502 (PDB 1T6O).
* Free and bound chains of each pair have the identical sequence (asserted); both are placed
  on UniProt by a gapped alignment (``Case.numbering``) and only the span that matches
  UniProt in both chains is drawn and compared (tags excluded). The drop in G (Delta G) is
  the mean of G_free - G_bound over residues of that span scored in both chains (the whole
  span, not only the reported regions); its 95 % CI comes from a
  circular moving-block bootstrap over those residues (blocks of 9, 10,000 replicates,
  seed 0). The same drop is also computed from the carbon shifts (CA, CB, C) present in both
  chains: the deposited shifts are re-scored with the TriZOD scoring code in a subprocess
  that never imports pyarrow (atom-matched, ``*_carbon`` columns).

Right, the direction of confident label switches (``direction_analysis``). Pairs join chains
of identical sequence from different entries; re-depositions (>= 90 % of >= 20 shared
backbone shifts within 0.005 ppm) and pairs with fewer than 10 co-scored residues are
dropped. Bound-unbound pairs need a non-trivial partner (BMRB entity records), both samples
native, pH and temperature deposited for both chains (``paper_raw_scan.chain_deposited``,
as in Fig. 4a: the release fills a missing value with a default) with |dpH| <= 0.5 and
|dT| <= 5 K; a residue counts when its shift count k differs by at most 2 between the
chains, and a pair without such a residue compares nothing and is dropped. A residue
switches when G >= 0.70 in one chain and G < 0.15 in the other. Each sequence counts once,
by the sign of its mean net switches over its pairs:
the bars count the sequences with a net switch by its direction from the free to the bound
chain; with no effect of binding the two directions would be equally frequent. Unbound replicate pairs oriented at random (one draw, seed
20261127) are even by construction, so they are computed (``null``, Supplementary Note 8) but
not drawn. The Wilson interval of the share and the cluster bootstrap (MMseqs2 50 % clusters,
4,000 replicates) are in ``fig4d_numbers.json``.

This ports the verified analyses of ``publication/notes/bound-unbound-research-2026-11-27/
inventory/work`` (harden_C01 + verify_C01_stats, harden_C06/03_fus.py + verify_C06_stats,
harden_C03 + verify_C03_rev/v3.py, archive_A/01-02 for the partner taxonomy, harden_C13 for
the partner classes). ``scripts/manuscript/bound_numbers.py`` imports the analysis functions,
so prose and artwork quote one analysis.

Inputs: the release Parquet pair, the raw BMRB snapshot of the build
(``TRIZOD_RAW_BMRB``, default ``<root>/data/raw/bmrb_entries_2026-11-11``) and MMseqs2
(``paper_config.mmseqs_exe``: ``TRIZOD_MMSEQS``, else ``tools/mmseqs-18-8cc5c``, else PATH;
it must be the build's version). Caches go to ``$TRIZOD_CACHE_DIR/bound_numbers`` (default
``tmp/bound_numbers``), keyed by their inputs; ``--refresh`` drops them.

Run (code worktree root; another build than the build of record: README.md, "Selecting the
build"):
    uv run --extra figures --with pyarrow python \
        scripts/figures/paper/fig4d_bound.py --out-dir <draft>/Figures/paper
Outputs: <out-dir>/fig4c_bound.pdf; <out-dir>/fig4_data/fig4d_*.csv and fig4d_numbers.json
(named by the old figure number). A PNG preview only with TRIZOD_FIG_PREVIEW_DIR.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_raw_scan as rs
import style_paper as sp

from trizod.io.fasta import write_fasta
from trizod.offsets import off_sigma_col

# ----------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------
# ordered below, binary cut, confidently disordered (paper_config, the one place)
G_ORD, G_BIN, G_CONF = sp.G_ORD, sp.G_DIS, sp.G_CONF
BLOCK, NBOOT, CASE_SEED = 9, 10_000, 0  # circular block bootstrap of the case drops
# FUS: the same bootstrap as the cases (was 5, 5,000 in verify_C06_stats/v2_fus.py)
FUS_BLOCK, FUS_NBOOT, FUS_SEED = BLOCK, NBOOT, CASE_SEED
DIR_SEED, DIR_NBOOT = 20261127, 4_000  # harden_C03
MIN_COSCORED = 10
REDEP_MIN_SHARED, REDEP_FRAC, REDEP_TOL = 20, 0.90, 0.005
CARBONS = ("CA", "CB", "C")
BACKBONE = ("C", "CA", "CB", "HA", "H", "N", "HB")  # trizod.constants.BACKBONE_ATOMS
ATOM1 = {"HA2": "HA", "HA3": "HA", "HB1": "HB", "HB2": "HB", "HB3": "HB"}

CACHE = sp.TMP / "bound_numbers"
_root_raw = sp.ROOT / "data" / "raw" / "bmrb_entries_2026-11-11"
RAW_BMRB = Path(
    os.environ.get("TRIZOD_RAW_BMRB")
    or (_root_raw if _root_raw.is_dir() else sp.RAW_BMRB)
)
MMSEQS = sp.pc.mmseqs_exe(sp.ROOT)

INK, INK_SOFT = sp.INK, sp.INK_SOFT
REGION = "#DADADA"  # the area between the free and the bound profile
# switch counts in ink (dataviz review 2026-12: #7F7F7F read as the CheZOD1325 grey);
# line style, not colour, tells free from bound
BAR = sp.INK
LINE = {"free": {"ls": "-", "lw": 0.9}, "bound": {"ls": (0, (2.6, 1.3)), "lw": 0.9}}
OUT_NAME, LETTER = "fig4c_bound", "c"  # fig4d_bound.pdf, letter d, until 8 Dec 2026
W, H = sp.W_DOUBLE, 41.0  # mm


@dataclass(frozen=True)
class Case:
    key: str  # short key
    macro: str  # macro stem (case<macro>dG)
    protein: str
    partner: str
    free: str
    bound: str
    uniprot: str
    # ((first chain index, offset), ...): UniProt number = i + offset + 1
    numbering: tuple
    span: tuple  # (first, last) UniProt numbers matching UniProt in both chains
    regions: tuple  # ((first, last), ...) UniProt numbers ordered in the complex
    region_src: str
    panel: bool  # drawn in Fig. 4c


# UniProt numbering: placement of the chain on the UniProt sequence by the local alignment
# (``trizod.align.local_align``), checked 2026-12-02 against data/external/uniprot/2026-12-02;
# RCAN1 against isoform P53805-2 of the harden_C01/cache FASTAs, as that file holds canonical
# sequences only (the other five equal it). ``span`` runs from the first to the last
# residue that matches UniProt in both chains, so expression tags (4E-BP1 41-42, RCAN1
# 125-127, NTAIL 475-476 and 506, ProTalpha GP) fall outside it and are neither drawn nor
# compared. ProTalpha lacks UniProt residue 40, hence two segments. Regions: the residues
# the cited structural study reports ordered in the complex (harden_C01/regions.csv column
# paper_region, one rule for all four cases).
CASES = (
    Case("4EBP1", "FourEBP", "4E-BP1", "eIF4E", "27003_1_1_1", "26997_1_1_1", "Q13541",
         ((0, 40),), (43, 87), ((54, 72), (78, 83)),
         "Peter et al. 2015 (PDB 4UED): canonical helix and non-canonical motif", True),
    Case("RCAN1", "RCAN", "RCAN1", "calcineurin", "27801_1_1_1", "27997_1_1_1",
         "P53805-2", ((0, 124),), (128, 164), ((129, 138), (142, 145), (154, 159)),
         "Li et al. 2020: a1 129-138, b1 142-145, b2 154-159", False),
    Case("ACTR", "ACTR", "ACTR", "CBP NCBD", "15397_1_1_1", "5228_1_1_1", "Q9Y6Q9",
         ((0, 1022),), (1023, 1093), ((1049, 1060), (1069, 1075), (1078, 1088)),
         "Demarest et al. 2002 (PDB 1KBH): helices, paper numbering + 5", False),
    Case("NTAIL", "NTAIL", "NTAIL", "XD", "6566_1_1_1", "6567_1_1_1", "P04851",
         ((0, 474),), (477, 505), ((487, 502),),
         "Kingston et al. 2004 (PDB 1T6O): helix", True),
    Case("ProTa", "ProT", "ProTα", "histone H1", "27215_1_1_1", "27216_1_1_1", "P06454",
         ((0, -2), (41, -1)), (1, 111), (),
         "fuzzy complex (Borgia et al. 2018), no ordered region", True),
    Case("XD", "XD", "measles XD", "NTAIL", "6568_1_1_1", "6569_1_1_1", "P03422",
         ((0, 456),), (457, 507), (), "folded partner (control)", False),
)  # fmt: skip


def uniprot_numbers(c: Case, L: int) -> np.ndarray:
    """UniProt number of each of the ``L`` chain residues; NaN outside ``c.span``."""
    i = np.arange(L)
    off = np.zeros(L, int)
    for start, o in c.numbering:
        off[i >= start] = o
    num = (i + off + 1).astype(float)
    num[(num < c.span[0]) | (num > c.span[1])] = np.nan
    return num


FUS = {"free": "27931_1_1_1", "zn": "27932_1_1_1", "uniprot": "P35637",
       "offset": 370, "n_mapped": 156, "znf": (422, 453)}  # fmt: skip


# ----------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------
def load_chains(columns) -> pd.DataFrame:
    """``columns`` of the release Parquet, with ``entry_id`` and ``entity_id`` as strings."""
    df = sp.load_main(list(columns))
    if "entry_id" in df:
        df["entry_id"] = df["entry_id"].astype(str)
    if "entity_id" in df:
        df["entity_id"] = df["entity_id"].astype(str)
    return df


def load_shifts(ids, columns=("id", "seq_id", "atom_id", "val_ppm")) -> pd.DataFrame:
    """Backbone shift rows of ``ids`` (file order). Duplicates of (id, seq_id, atom) are
    kept; :func:`shift_dict` and the callers that need unique rows drop them."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cols = list(dict.fromkeys([*columns, "is_backbone"]))
    t = pq.read_table(sp.PQ_SHIFTS, columns=cols, filters=[("is_backbone", "=", True)])
    t = t.filter(pc.is_in(t["id"], value_set=pa.array(sorted(set(ids)))))
    return t.to_pandas()


def shift_dict(sh: pd.DataFrame) -> dict:
    """``{chain id: Series of val_ppm indexed by (seq_id, atom_id)}``, first of duplicates."""
    sh = sh.drop_duplicates(["id", "seq_id", "atom_id"])
    return {
        k: g.set_index(["seq_id", "atom_id"])["val_ppm"] for k, g in sh.groupby("id")
    }


def is_redeposition(sa, sb) -> tuple[bool, int]:
    """>= 90 % of >= 20 shared backbone shifts within 0.005 ppm (the release's rule)."""
    if sa is None or sb is None:
        return False, 0
    j = sa.to_frame("a").join(sb.to_frame("b"), how="inner")
    if len(j) < REDEP_MIN_SHARED:
        return False, len(j)
    return bool((np.abs(j.a - j.b) <= REDEP_TOL).mean() >= REDEP_FRAC), len(j)


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval of the share ``k / n`` (95 % at the default ``z``); NaN for
    ``n == 0``."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def circ_block_ci(d, B=BLOCK, n=NBOOT, seed=CASE_SEED) -> tuple[float, float]:
    """Circular moving-block bootstrap CI of the mean (verify_C01_stats/verify.py)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    L = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(L / B))
    st = rng.integers(0, L, (n, nb))
    idx = ((st[:, :, None] + np.arange(B)) % L).reshape(n, -1)[:, :L]
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def circ_block_ci_loop(x, bl, n, rng) -> tuple[float, float]:
    """The same bootstrap drawn one replicate at a time (verify_C06_stats/v2_fus.py)."""
    x = np.asarray(x, float)
    L = len(x)
    xx = np.concatenate([x, x])
    nb = int(np.ceil(L / bl))
    reps = [
        np.concatenate([xx[s : s + bl] for s in rng.integers(0, L, nb)])[:L].mean()
        for _ in range(n)
    ]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(lo), float(hi)


def known_issues_path() -> Path:
    """``known_issues.tsv`` of the release whose Parquet is byte-identical to ``PQ_MAIN``."""
    if os.environ.get("TRIZOD_KNOWN_ISSUES"):
        return Path(os.environ["TRIZOD_KNOWN_ISSUES"])
    own = sp.PQ_MAIN.resolve()
    cand = [sp.PQ_DIR / "known_issues.tsv"] + sorted(
        (sp.DATA / "release").glob("trizod-dataset-v*/known_issues.tsv"), reverse=True
    )
    h0 = None
    for p in cand:
        pq_ = p.parent / "trizod_dataset.parquet"
        if not (p.exists() and pq_.exists()):
            continue
        if pq_.resolve() == own:
            return p
        if pq_.stat().st_size != own.stat().st_size:
            continue
        h0 = h0 or hashlib.sha256(own.read_bytes()).hexdigest()
        if hashlib.sha256(pq_.read_bytes()).hexdigest() == h0:
            return p
    raise FileNotFoundError(
        "no known_issues.tsv next to a Parquet identical to the release; "
        "set TRIZOD_KNOWN_ISSUES"
    )


def raw_entry_file(entry: str) -> Path | None:
    """The first ``.str`` file of ``entry`` in the raw snapshot, or None."""
    fs = sorted(glob.glob(str(RAW_BMRB / f"bmr{entry}" / "*.str")))
    return Path(fs[0]) if fs else None


def mmseqs_label() -> str:
    """MMseqs2 label without local paths (``paper_config.mmseqs_label``)."""
    return sp.pc.mmseqs_label(MMSEQS)


@functools.cache
def mmseqs_version() -> str:
    """``mmseqs version`` of :data:`MMSEQS`; stops unless it is the build's MMseqs2
    (``paper_config.build_mmseqs``). Checked once per run."""
    return sp.pc.build_mmseqs(sp.B, MMSEQS)[1]


def run_mmseqs(args: list, log: Path) -> None:
    """Run :data:`MMSEQS` (checked by :func:`mmseqs_version`) with ``args``; output to
    ``log``."""
    mmseqs_version()
    sp.pc.run_mmseqs(args, log, MMSEQS)


CLU50_OPTS = ["--min-seq-id", "0.5", "-c", "0.8", "--alignment-mode", "3", "--cov-mode", "0",
              "-s", "7.5", "--comp-bias-corr", "0", "--mask", "0", "--threads", "1"]  # fmt: skip


def cluster50(seqs: dict, tag: str, refresh: bool = False) -> dict:
    """MMseqs2 clusters at 50 % identity and 80 % coverage: ``{sequence_group: rep}``.

    The options of harden_C15/census_c15.py (threads 1). ``seqs`` maps id -> sequence. The
    cache is keyed by the sequences, the options and the MMseqs2 version."""
    fasta = "".join(f">{k}\n{v}\n" for k, v in sorted(seqs.items()))
    key = text_key(fasta, " ".join(CLU50_OPTS), mmseqs_version())
    d = CACHE / f"clu50_{tag}"
    tsv = d / "clu50_cluster.tsv"
    stale = (
        not (tsv.exists() and (d / "key").exists()) or (d / "key").read_text() != key
    )
    if refresh or stale:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        write_fasta(seqs, d / "all_seqs.fasta")
        run_mmseqs(
            ["easy-cluster", str(d / "all_seqs.fasta"), str(d / "clu50"), str(d / "tmp"),
             *CLU50_OPTS],
            d / "mmseqs.log",
        )  # fmt: skip
        shutil.rmtree(d / "tmp", ignore_errors=True)
        (d / "key").write_text(key)
    cl = pd.read_csv(tsv, sep="\t", header=None, names=["rep", "sg"])
    return dict(zip(cl.sg, cl.rep))


# ----------------------------------------------------------------------------------
# a: case pairs
# ----------------------------------------------------------------------------------
_WORKER = r"""
import json, logging, sys, warnings
import numpy as np
logging.disable(logging.CRITICAL)
warnings.simplefilter("ignore")
from trizod.potenci import potenci
from trizod.scoring import scoring
from trizod.constants import BACKBONE_ATOMS

job = json.load(open(sys.argv[1]))
out = {}
for key, c in job.items():
    rows = [tuple(r[:7]) + (np.nan if r[7] is None else r[7], r[8]) for r in c["rows"]]
    try:
        pred = potenci.get_pred_shifts(c["seq"], c["T"], c["pH"], c["ion"], potenci.uses_ph_corr(c["pH"]))
        ret = scoring.get_offset_corrected_shifts(c["seq"], rows, pred, rereference_mode="both")
        if ret is None:
            out[key] = None
            continue
        w, m = ret[1], ret[2].copy()
        for j, a in enumerate(BACKBONE_ATOMS):
            if a in c["reject"]:
                m[:, j] = False
        td, tdof = scoring.convert_to_triplet_data(w, m)
        g = scoring.compute_gscores(td, tdof, m)
        out[key] = [float(x) if np.isfinite(x) else None for x in g]
    except Exception as ex:  # no shifts left (e.g. no carbons)
        out[key] = None
json.dump(out, open(sys.argv[2], "w"))
"""


def code_key() -> str:
    """Hash of the scoring code a re-score runs: the worker text plus every source file of
    ``trizod.scoring``, ``trizod.potenci`` and ``trizod.constants`` (issue #20: a cache
    must change when the code that filled it changes)."""
    h = hashlib.sha256(_WORKER.encode())
    pkg = sp.REPO / "trizod"
    files = sorted(
        [*(pkg / "scoring").rglob("*.py"), *(pkg / "potenci").rglob("*.py"),
         pkg / "constants.py"]
    )  # fmt: skip
    for f in files:
        h.update(str(f.relative_to(pkg)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def text_key(*parts) -> str:
    """Short hash of ``parts`` (strings or bytes), for cache keys."""
    h = hashlib.sha256()
    for x in parts:
        h.update(x if isinstance(x, bytes) else str(x).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _rescore(jobs: dict, refresh: bool = False) -> dict:
    """Re-score chains with the TriZOD scoring code in a pyarrow-free subprocess (cached on
    the jobs and on :func:`code_key`)."""
    blob = json.dumps(jobs, sort_keys=True)
    key = text_key(blob, code_key())
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"rescore_{key}.json"
    if out.exists() and not refresh:
        return json.loads(out.read_text())
    job, code = CACHE / f"rescore_{key}.job.json", CACHE / "rescore_worker.py"
    job.write_text(blob)
    code.write_text(_WORKER)
    # project environment WITHOUT the pyarrow extra, fresh interpreter (style_paper rule)
    subprocess.run(
        ["uv", "run", "python", str(code), str(job), str(out)], check=True, cwd=sp.REPO
    )
    job.unlink()
    return json.loads(out.read_text())


def _job(r, sh: pd.DataFrame, keep: set | None) -> dict:
    """Scoring job of chain ``r``; with ``keep``, only rows (seq_id, atom1) in it survive
    at the positions of the sequence (verify_C01_stats/verify.py, class Keep)."""
    s = sh[sh.id == r.id]
    if keep is not None:
        n = len(r.sequence)
        s = s[
            [
                (int(q.seq_id), q.atom1) in keep or not 1 <= int(q.seq_id) <= n
                for q in s.itertuples()
            ]
        ]
    rows = [
        ["1", "1", int(q.seq_id), q.comp_id, q.atom_id, q.atom_type, float(q.val_ppm),
         None if pd.isna(q.val_err_ppm) else float(q.val_err_ppm),
         "." if pd.isna(q.ambiguity_code) else str(int(q.ambiguity_code))]
        for q in s.itertuples()
    ]  # fmt: skip
    reject = [a for a in BACKBONE if pd.isna(getattr(r, off_sigma_col(a)))]
    return {"seq": r.sequence, "T": float(sp.widen(r.temperature)), "pH": float(sp.widen(r.ph)),
            "ion": float(sp.widen(r.ionic_strength)), "rows": rows, "reject": reject}  # fmt: skip


def case_analysis(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(table, profiles)``: one row per case, one row per residue per case."""
    ids = [c.free for c in CASES] + [c.bound for c in CASES]
    cols = ["id", "entry_id", "sequence", "gscores", "k", "ph", "temperature",
            "ionic_strength", "citation_title", "is_bound", "split"] + [
        off_sigma_col(a) for a in BACKBONE]  # fmt: skip
    df = load_chains(cols)
    df = df[df.id.isin(ids)].set_index("id")
    sh = load_shifts(
        ids, ("id", "seq_id", "comp_id", "atom_id", "atom_type", "val_ppm",
              "val_err_ppm", "ambiguity_code"),
    )  # fmt: skip
    sh["atom1"] = sh.atom_id.map(lambda a: ATOM1.get(a, a))
    jobs = {}
    for c in CASES:
        f, b = df.loc[c.free], df.loc[c.bound]
        assert f.sequence == b.sequence, f"{c.key}: free and bound constructs differ"
        # one sequence, so residue i of the free chain is residue i of the bound one: the
        # carbon shifts deposited for both
        af, ab = ({*zip(sh[sh.id == x].seq_id.astype(int), sh[sh.id == x].atom1)}
                  for x in (c.free, c.bound))  # fmt: skip
        keep = {(p, a) for p, a in af & ab if a in CARBONS}
        fr, br = _row(f, c.free), _row(b, c.bound)
        jobs[f"{c.key}|carbon|free"] = _job(fr, sh, keep)
        jobs[f"{c.key}|carbon|bound"] = _job(br, sh, keep)
        jobs[f"{c.key}|all|free"] = _job(fr, sh, None)
        jobs[f"{c.key}|all|bound"] = _job(br, sh, None)
    res = _rescore(jobs, refresh)
    rows, prof = [], []
    for c in CASES:
        f, b = df.loc[c.free], df.loc[c.bound]
        gf, gb = sp.arr(f.gscores), sp.arr(b.gscores)
        L = len(gf)
        num = uniprot_numbers(c, L)
        span = np.isfinite(num)
        ok = np.isfinite(gf) & np.isfinite(gb) & span
        d = gf[ok] - gb[ok]
        lo, hi = circ_block_ci(d)
        gfc = sp.arr(res[f"{c.key}|carbon|free"] or [None] * L)
        gbc = sp.arr(res[f"{c.key}|carbon|bound"] or [None] * L)
        okc = np.isfinite(gfc) & np.isfinite(gbc) & span
        dc = gfc[okc] - gbc[okc]
        loc, hic = circ_block_ci(dc) if len(dc) > 3 else (np.nan, np.nan)
        repro = []
        for side, g in (("free", gf), ("bound", gb)):
            ga = sp.arr(res[f"{c.key}|all|{side}"] or [None] * L)
            m = np.isfinite(g) & np.isfinite(ga)
            repro.append(float(np.max(np.abs(g[m] - ga[m]))) if m.any() else np.nan)
        inreg = np.zeros(L, bool)
        for a, z in c.regions:
            inreg |= (num >= a) & (num <= z)
        same_study = (
            isinstance(f.citation_title, str) and f.citation_title == b.citation_title
        )
        rows.append({
            "case": c.key, "protein": c.protein, "partner": c.partner, "free": c.free,
            "bound": c.bound, "uniprot": c.uniprot, "span": f"{c.span[0]}-{c.span[1]}",
            "n_scored_both": int(ok.sum()),
            "n_scored_outside_span": int((np.isfinite(gf) & np.isfinite(gb) & ~span).sum()), "G_free": float(gf[ok].mean()),
            "G_bound": float(gb[ok].mean()), "dG": float(d.mean()), "dG_lo": lo, "dG_hi": hi,
            "n_carbon": int(okc.sum()), "dG_carbon": float(dc.mean()) if len(dc) else np.nan,
            "dG_carbon_lo": loc, "dG_carbon_hi": hic,
            "rescore_maxdiff_free": repro[0], "rescore_maxdiff_bound": repro[1],
            "same_study": bool(same_study), "dpH": float(sp.widen(b.ph) - sp.widen(f.ph)),
            "dT": float(sp.widen(b.temperature) - sp.widen(f.temperature)), "split": f"{f.split}/{b.split}",
            "region": ", ".join(f"{a}-{z}" for a, z in c.regions) or "-",
            "region_src": c.region_src, "panel": c.panel,
        })  # fmt: skip
        prof.append(pd.DataFrame({
            "case": c.key, "chain_pos": np.arange(L) + 1, "uniprot_pos": num,
            "in_span": span, "aa": list(f.sequence), "G_free": gf,
            "G_bound": gb, "G_free_carbon": gfc, "G_bound_carbon": gbc,
            "in_region": inreg,
        }))  # fmt: skip
    return pd.DataFrame(rows), pd.concat(prof, ignore_index=True)


def _row(s: pd.Series, cid: str):
    """Chain row ``s`` as an attribute record with its ``id`` (for :func:`_job`)."""
    from types import SimpleNamespace

    return SimpleNamespace(id=cid, **s.to_dict())


def fus_analysis() -> dict:
    """FUS(371-526) apo (27931) vs Zn2+ (27932): drop inside / outside the zinc finger."""
    df = load_chains(["id", "sequence", "gscores"])
    df = df[df.id.isin([FUS["free"], FUS["zn"]])].set_index("id")
    s = df.loc[FUS["free"], "sequence"]
    assert s == df.loc[FUS["zn"], "sequence"], "FUS constructs differ"
    num = np.full(len(s), -1)
    num[: FUS["n_mapped"]] = np.arange(FUS["n_mapped"]) + FUS["offset"] + 1
    gf, gb = (
        sp.arr(df.loc[FUS["free"], "gscores"]),
        sp.arr(df.loc[FUS["zn"], "gscores"]),
    )
    ok = np.isfinite(gf) & np.isfinite(gb)
    d = gf - gb
    z0, z1 = FUS["znf"]
    znf = (num >= z0) & (num <= z1)
    ins, out = ok & znf, ok & (num > 0) & ~znf
    lo_i, hi_i = circ_block_ci_loop(
        d[ins], FUS_BLOCK, FUS_NBOOT, np.random.default_rng(FUS_SEED)
    )
    lo_o, hi_o = circ_block_ci_loop(
        d[out], FUS_BLOCK, FUS_NBOOT, np.random.default_rng(FUS_SEED)
    )
    fd = ok & (gf >= G_BIN)
    return {
        "n_in": int(ins.sum()), "n_out": int(out.sum()),
        "dG_in": float(d[ins].mean()), "dG_in_lo": lo_i, "dG_in_hi": hi_i,
        "dG_out": float(d[out].mean()), "dG_out_lo": lo_o, "dG_out_hi": hi_o,
        "G_in_free": float(gf[ins].mean()), "G_in_zn": float(gb[ins].mean()),
        "flips_in": int((fd & ins & (gb < G_ORD)).sum()), "free_dis_in": int((fd & ins).sum()),
        "flips_out": int((fd & out & (gb < G_ORD)).sum()), "free_dis_out": int((fd & out).sum()),
        "reverse_flips": int((ok & (gb >= G_BIN) & (gf < G_ORD)).sum()),
    }  # fmt: skip


# ----------------------------------------------------------------------------------
# BMRB entity records and partner classes
# ----------------------------------------------------------------------------------
def entity_records(refresh: bool = False) -> tuple[Path, Path]:
    """Parse _Entity, _Entity_assembly and _Chem_comp formulas of every entry that is bound
    or has > 1 entity from the raw snapshot (harden_C13/01_entities.py; archive_A/01 adds
    ``in_assembly``). Returns the paths of ``entities.csv`` and ``assembly_rows.csv``."""
    import pynmrstar

    df = load_chains(["entry_id", "is_bound", "n_entities"])
    entries = sorted(
        set(df.loc[df.is_bound.astype(bool) | (df.n_entities > 1), "entry_id"]),
        key=int,
    )
    # keyed on the entry list and the raw snapshot (its path and the files' sizes/mtimes)
    stamp = []
    for e in entries:
        fn = RAW_BMRB / f"bmr{e}" / f"bmr{e}_3.str"
        st = fn.stat() if fn.exists() else None
        stamp.append(f"{e}:{st.st_size}:{int(st.st_mtime)}" if st else f"{e}:-")
    key = text_key(RAW_BMRB.resolve(), *stamp)
    d = CACHE / f"entities_{key}"
    ent_csv, asm_csv = d / "entities.csv", d / "assembly_rows.csv"
    if ent_csv.exists() and asm_csv.exists() and not refresh:
        return ent_csv, asm_csv

    def g(sf, tag):
        v = sf.get_tag(tag)
        return v[0] if v else None

    rows, asm = [], []
    for e in entries:
        fn = RAW_BMRB / f"bmr{e}" / f"bmr{e}_3.str"
        try:
            ent = pynmrstar.Entry.from_file(str(fn))
        except Exception as ex:  # an unreadable entry is recorded, not fatal
            rows.append({"entry_id": e, "err": str(ex)})
            continue
        members = set()
        for lp in ent.get_loops_by_category("_Entity_assembly"):
            for r in lp.get_tag(["Entity_ID"]):
                members.add(str(r[0]) if isinstance(r, list) else str(r))
        formulas = {
            str(g(sf, "ID")): g(sf, "Formula")
            for sf in ent.get_saveframes_by_category("chem_comp")
        }
        for sf in ent.get_saveframes_by_category("assembly"):
            for lp in sf.loops:
                if lp.category == "_Entity_assembly":
                    for r in lp.get_tag(["Entity_ID", "Entity_assembly_name"]):
                        asm.append({"entry_id": e, "assembly": str(g(sf, "ID")),
                                    "ent_id": str(r[0]), "asm_name": r[1]})  # fmt: skip
        for sf in ent.get_saveframes_by_category("entity"):
            comp = g(sf, "Nonpolymer_comp_ID")
            rows.append({
                "entry_id": e, "ent_id": str(g(sf, "ID")), "type": g(sf, "Type"),
                "polymer_type": g(sf, "Polymer_type"), "name": g(sf, "Name"),
                "seq": (g(sf, "Polymer_seq_one_letter_code") or "").replace("\n", "").replace(" ", ""),
                "comp": comp, "comp_label": g(sf, "Nonpolymer_comp_label"),
                "formula": formulas.get(str(comp)) if comp else None,
                "in_assembly": str(g(sf, "ID")) in members,
            })  # fmt: skip
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ent_csv, index=False)
    pd.DataFrame(asm).to_csv(asm_csv, index=False)
    return ent_csv, asm_csv


# archive_A/02_build_pairs.py: partner class of bound chains used by the direction test
TRIVIAL_COMP_A = {"HOH", "NH2", "ACE", "PO4", "PO3", "SO4", "CL", "DSS", "TSP", "NAG", "MAN",
                  "FUC", "BGC", "GAL", "A2G", "NDG", "BMA", "MYR", "PLM", "5FW"}  # fmt: skip
TRIVIAL_PEP_A = re.compile(r"tag|artifact|cloning|insulin", re.IGNORECASE)


def partner_taxonomy(df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """``id, partner_class, partners, trivial`` of every bound chain (archive_A taxonomy:
    a_protein, b_nucleic, c_metal, d_ligand, e_mixed, self_only, none_found)."""
    from trizod.dataset.composition import (
        METAL_COFACTOR_COMP_IDS,
        METAL_ENTITY_NAMES,
        METAL_ION,
        METAL_ION_COMP_IDS,
    )

    ent = pd.read_csv(
        entity_records(refresh)[0], dtype={"entry_id": str, "ent_id": str}
    )
    ent["type_l"] = ent["type"].fillna("").str.lower()

    def is_metal_ion(row, chain_metal_ids, has_cof):
        comp = (
            row.comp if isinstance(row.comp, str) and row.comp not in (".", "?") else ""
        )
        if comp and comp in METAL_ION_COMP_IDS:
            return True
        nm = (row.name if isinstance(row.name, str) else "").strip().lower()
        hit = METAL_ENTITY_NAMES.get(nm)
        if hit and hit[0] == METAL_ION:
            return True
        return bool(comp and comp in set(chain_metal_ids)
                    and comp not in METAL_COFACTOR_COMP_IDS and not has_cof)  # fmt: skip

    by_entry = dict(list(ent.groupby("entry_id")))
    tax = []
    for r in df[df.is_bound == True].itertuples():  # noqa: E712
        g = by_entry.get(r.entry_id)
        if g is None:
            tax.append({"id": r.id, "partner_class": "unparsed"})
            continue
        comps, partners = set(), []
        own = g[g.ent_id == r.entity_id]
        own_seq = (
            own.seq.iloc[0].upper()
            if len(own) and isinstance(own.seq.iloc[0], str)
            else r.sequence
        )
        for e in g.itertuples():
            if e.ent_id == r.entity_id or e.type_l == "water":
                continue
            pt = e.polymer_type if isinstance(e.polymer_type, str) else ""
            if e.type_l == "polymer":
                if "nucleotide" in pt:
                    comps.add("N")
                    partners.append(f"NUC:{e.name}")
                elif pt.startswith("polypeptide"):
                    s = e.seq.upper() if isinstance(e.seq, str) else ""
                    if s and (s == own_seq.upper() or s == r.sequence.upper()):
                        comps.add("Pself")
                        partners.append(f"PSELF:{e.name}")
                    else:
                        comps.add("P")
                        partners.append(f"PEP:{e.name}|len={len(s)}")
                else:
                    comps.add("O")
                    partners.append(f"OTHERPOLY({pt}):{e.name}")
            elif e.type_l == "non-polymer":
                mids = list(r.metal_comp_ids) if r.metal_comp_ids is not None else []
                if is_metal_ion(e, mids, bool(r.has_metal_cofactor)):
                    comps.add("M")
                    partners.append(f"ION:{e.comp}")
                else:
                    comps.add("L")
                    partners.append(f"LIG:{e.comp}:{e.name}")
            else:
                comps.add("L")
                partners.append(f"LIG?:{e.comp}:{e.name}")
        core = comps - {"Pself"}
        if not core:
            cls = "self_only" if "Pself" in comps else "none_found"
        else:
            cls = {frozenset("P"): "a_protein", frozenset("N"): "b_nucleic",
                   frozenset("M"): "c_metal", frozenset("L"): "d_ligand"}.get(
                frozenset(core), "e_mixed")  # fmt: skip
        tax.append({"id": r.id, "partner_class": cls, "partners": " ; ".join(partners)})
    tax = pd.DataFrame(tax)
    tax["trivial"] = tax.partners.map(_partner_trivial)
    return tax


def _partner_trivial(p) -> bool:
    """Only caps, buffers, glycans, self copies or short tags (harden_C03/01_build.py)."""
    if not isinstance(p, str):
        return True
    for x in p.split(" ; "):
        if x.startswith("LIG"):
            comp = x.split(":")[1]
            nm = ":".join(x.split(":")[2:]).lower()
            if comp in TRIVIAL_COMP_A or "fucose" in nm:
                continue
            return False
        if x.startswith("PEP"):
            if int(x.split("len=")[1]) <= 4 or TRIVIAL_PEP_A.search(x):
                continue
            return False
        if x.startswith("PSELF"):
            continue
        if x.startswith(("ION", "NUC", "OTHERPOLY")):
            return False
    return True


# harden_C13/02_classes.py: exclusive partner classes of the census
PEPTIDE_MAX = 30
TRIVIAL_C13 = {"ACE", "NH2", "NME", "HOH", "PO4", "PO3", "SO4", "CL", "ACT", "BME", "DTT", "MPO",
               "EDO", "GOL", "TRS", "MES", "OH", "NO3", "IMD", "NA", "K", "entity_NA", "PEG",
               "ETA", "2PO"}  # fmt: skip
TRIVIAL_NAMES_C13 = {"potassium ion", "sodium ion", "entity_na"}


def partner_classes(df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """Bound chains with ``comps``, ``primary`` and ``exclusive`` partner class
    (harden_C13: TriZOD's own metal classifier on the raw entity records)."""
    from types import SimpleNamespace

    from trizod.dataset.composition import (
        METAL_COFACTOR,
        METAL_ION,
        NUCLEIC_POLYMER_TYPES,
        classify_entity_metal,
    )

    # the assembly rows (entity_records()[1]) are not needed for the classes
    ent = pd.read_csv(entity_records(refresh)[0], dtype=str, keep_default_na=False)

    def clean(v):
        v = (v or "").strip()
        return "" if v.lower() in {"", ".", "-", "?"} else v

    def kind(e, own_seq):
        t, pt = clean(e.type).lower(), clean(e.polymer_type)
        if t == "water":
            return None
        if pt in NUCLEIC_POLYMER_TYPES:
            return "N"
        if t == "polymer":
            if pt.startswith("polypeptide"):
                s = clean(e.seq).upper()
                if s and s == own_seq:
                    return "Pself"
                return "Ppep" if 0 < len(s) < PEPTIDE_MAX else "P"
            return "L"
        comp = clean(e.comp) or clean(e.comp_label).lstrip("$").replace(
            "chem_comp_", ""
        )
        if t != "non-polymer" and not comp:
            return None
        ns = SimpleNamespace(nonpolymer_comp_id=clean(e.comp), nonpolymer_comp_label=clean(e.comp_label),
                name=clean(e["name"]))  # fmt: skip
        cc = {comp: SimpleNamespace(formula=clean(e.formula) or None)} if comp else {}
        k, _ = classify_entity_metal(ns, cc)
        if comp in TRIVIAL_C13 or clean(e["name"]).lower() in TRIVIAL_NAMES_C13:
            return "T"
        if k == METAL_ION:
            return "M"
        if k == METAL_COFACTOR:
            return "H"
        return "L"

    by_ent = dict(list(ent.groupby("entry_id")))
    rows = []
    b = df[df.is_bound == True]  # noqa: E712
    for r in b.itertuples():
        g = by_ent[r.entry_id]
        own = g[g.ent_id == r.entity_id]
        own_seq = clean(own.seq.iloc[0]).upper() if len(own) else r.sequence.upper()
        comps = set()
        for _, e in g.iterrows():
            if e.ent_id == r.entity_id:
                continue
            k = kind(e, own_seq)
            if k is not None:
                comps.add(k)
        rows.append({"id": r.id, "comps": "+".join(sorted(comps))})
    t = pd.DataFrame(rows)

    def has(x, c):
        return c in x.split("+")

    def primary(x):
        for c, lab in (("N", "nucleic"), ("P", "protein"), ("Ppep", "protein"),
                       ("H", "metal_cofactor"), ("L", "ligand"), ("M", "metal_ion"),
                       ("T", "trivial"), ("Pself", "self")):  # fmt: skip
            if has(x, c):
                return lab
        return "none"

    def exclusive(x):
        core = set(x.split("+")) - {"Pself", ""}
        if "Ppep" in core:
            core = (core - {"Ppep"}) | {"P"}
        if not core:
            return "self" if has(x, "Pself") else "none"
        if len(core) > 1:
            return "mixed"
        return {"N": "nucleic", "P": "protein", "M": "metal_ion", "H": "metal_cofactor",
                "L": "ligand", "T": "trivial"}[core.pop()]  # fmt: skip

    t["primary"] = t.comps.map(primary)
    t["exclusive"] = t.comps.map(exclusive)
    t["peptide_only"] = t.comps.map(lambda x: has(x, "Ppep") and not has(x, "P"))
    return t


# ----------------------------------------------------------------------------------
# b: direction of confident switches (harden_C03)
# ----------------------------------------------------------------------------------
NONNATIVE = {"denatured", "unfolded", "molten globule", "reduced", "fibril", "amyloid fibril",
             "fibrils", "fibrillar", "intermediate", "slas micelle-bound",
             "partially disordered"}  # fmt: skip
DEUT_RE = re.compile(
    r"(U-\s*\d*%?\s*2H|\b2H[, ]|U-2H|perdeuter|\bdeuterated|\[U-[^\]]*2H)",
    re.IGNORECASE,
)
CLASSES_A = ("a_protein", "b_nucleic", "c_metal", "d_ligand", "e_mixed")


def deuterated_entry(entry: str, cache: dict) -> bool | None:
    """Sample text names a 2H label (verify_C03_rev/v3.py); None when no raw file."""
    if entry in cache:
        return cache[entry]
    f = raw_entry_file(entry)
    v = None
    if f is not None:
        v = False
        with open(f, errors="ignore") as fh:
            for line in fh:
                if (
                    ("2H" in line or "euter" in line)
                    and "D2O" not in line
                    and DEUT_RE.search(line)
                ):
                    if "H2O" in line and "2H" not in line:
                        continue
                    v = True
                    break
    cache[entry] = v
    return v


def candidate_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Candidate pairs ``sg, a, b, kind`` of chains of one sequence from different entries.

    ``bf``: a = bound, b = unbound; ``ff``: two unbound chains. All bound-unbound candidates
    come first, then all unbound-unbound ones (harden_C03 order; the random orientation of
    the null is drawn over this order, so the order is part of the design)."""
    cbf, cff = [], []
    for sg, g in df[df.sequence_group_size > 1].groupby("sequence_group"):
        b, f = g[g.is_bound == True], g[g.is_bound == False]  # noqa: E712
        if not len(f):
            continue
        for bi in b.itertuples():
            for fi in f.itertuples():
                if bi.entry_id != fi.entry_id:
                    cbf.append((sg, bi.id, fi.id, "bf"))
        fl = list(f.itertuples())
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                if fl[i].entry_id != fl[j].entry_id:
                    cff.append((sg, fl[i].id, fl[j].id, "ff"))
    return pd.DataFrame(cbf + cff, columns=["sg", "a", "b", "kind"])


def orient(cand: pd.DataFrame, seed: int = DIR_SEED) -> pd.DataFrame:
    """Set ``ref`` / ``oth``: for ``bf`` pairs ref = the unbound chain, oth = the bound one;
    ``ff`` pairs are oriented at random (one draw per candidate, in candidate order)."""
    rng = np.random.default_rng(seed)
    cand["ff_flip"] = (cand.kind == "ff") & (rng.random(len(cand)) < 0.5)
    cand["ref"] = np.where(
        cand.kind == "bf", cand.b, np.where(cand.ff_flip, cand.b, cand.a)
    )
    cand["oth"] = np.where(
        cand.kind == "bf", cand.a, np.where(cand.ff_flip, cand.a, cand.b)
    )
    return cand


def direction_pairs(refresh: bool = False):
    """``(pairs, residues)`` of harden_C03/01_build.py (uncapped, re-depositions removed)."""
    cols = ["id", "entry_id", "st_id", "entity_id", "entity_name", "sequence", "gscores", "k", "mask",
            "ph", "temperature", "physical_state", "cosolvent_evidence",
            "membrane_mimetic_sample", "pressure_bar", "sample_state_evidence", "is_bound",
            "sequence_group", "sequence_group_size", "citation_doi", "cluster_repr",
            "metal_comp_ids", "has_metal_cofactor"]  # fmt: skip
    df = load_chains(cols)
    tax = partner_taxonomy(df, refresh)
    df = df.merge(tax[["id", "partner_class", "trivial"]], on="id", how="left")
    df.loc[df.is_bound == False, "partner_class"] = "free"  # noqa: E712
    df["trivial"] = df.trivial.fillna(False).astype(bool)
    df["nonnative"] = (df.physical_state.isin(NONNATIVE) | (df.cosolvent_evidence == True)  # noqa: E712
                       | (df.membrane_mimetic_sample == True) | (df.pressure_bar >= sp.HIGH_PRESSURE_BAR)  # noqa: E712
                       | (df.sample_state_evidence == "solid"))  # fmt: skip
    # pH and temperature deposited by the chain's own condition list (the release holds a
    # default otherwise): the paper's one definition, as for the pairs of Fig. 4a
    dep = rs.chain_deposited(df.entry_id, df.st_id)
    df["cond_deposited"] = [d["ph"] and d["temperature"] for d in dep]
    cand = candidate_pairs(df)
    sh = load_shifts(set(cand.a) | set(cand.b)).drop_duplicates(
        ["id", "seq_id", "atom_id"]
    )
    shd = shift_dict(sh)
    seqd = dict(zip(df.id, df.sequence))
    atoms = atom_presence(sh, seqd)
    cand["redep"] = [
        is_redeposition(shd.get(a), shd.get(b))[0] for a, b in zip(cand.a, cand.b)
    ]
    n_redep = cand.groupby("kind").redep.sum().to_dict()
    cand = cand[~cand.redep].copy()
    G = {i: sp.arr(v) for i, v in zip(df.id, df.gscores)}
    K = {i: sp.arr(v) for i, v in zip(df.id, df.k)}
    M = {i: np.asarray(v, bool) for i, v in zip(df.id, df["mask"])}
    cand["n_co"] = [int((M[a] & M[b]).sum()) for a, b in zip(cand.a, cand.b)]
    cand = cand[cand.n_co >= MIN_COSCORED].reset_index(drop=True)
    cand["pid"] = np.arange(len(cand))
    di = df.set_index("id")
    for s in "ab":
        for c in ["entry_id", "ph", "temperature", "nonnative", "partner_class", "trivial",
                  "citation_doi", "physical_state", "cond_deposited"]:  # fmt: skip
            cand[f"{s}_{c}"] = di.loc[cand[s], c].values
    # an imputed pH or temperature is treated like a missing one: never "matched"
    cand["cond_ok"] = (
        cand.a_cond_deposited.astype(bool)
        & cand.b_cond_deposited.astype(bool)
        & (sp.abs_diff(cand.a_ph, cand.b_ph) <= 0.5)
        & (sp.abs_diff(cand.a_temperature, cand.b_temperature) <= 5)
    )
    cand["both_native"] = ~(
        cand.a_nonnative.astype(bool) | cand.b_nonnative.astype(bool)
    )
    cand = orient(cand, DIR_SEED)
    rows = []
    for p in cand.itertuples():
        m = M[p.ref] & M[p.oth]
        idx = np.nonzero(m)[0]
        z = (np.zeros(len(m), bool), np.zeros(len(m), bool), np.zeros(len(m), int))
        car, cbr, nr = atoms.get(p.ref, z)
        cao, cbo, no = atoms.get(p.oth, z)
        rows.append(pd.DataFrame({
            "pid": p.pid, "pos": idx, "gr": G[p.ref][idx], "go": G[p.oth][idx],
            "kr": K[p.ref][idx], "ko": K[p.oth][idx],
            "cacb_both": car[idx] & cbr[idx] & cao[idx] & cbo[idx],
            "natom_r": nr[idx], "natom_o": no[idx],
        }))  # fmt: skip
    res = pd.concat(rows, ignore_index=True)
    cand.attrs["n_redep"] = {k: int(v) for k, v in n_redep.items()}
    return cand, res


def atom_presence(sh: pd.DataFrame, seqd: dict) -> dict:
    """``{chain id: (has CA, has CB, backbone shifts)}``, three arrays over the residues
    of the chain's sequence (``seqd``) from its unique backbone shift rows ``sh``; shifts
    outside the sequence are ignored."""
    atoms = {}
    for i, g in sh.groupby("id"):
        L = len(seqd[i])
        ca, cb, n = np.zeros(L, bool), np.zeros(L, bool), np.zeros(L, int)
        s = g.seq_id.values - 1
        v = (s >= 0) & (s < L)
        ca[s[v & (g.atom_id.values == "CA")]] = True
        cb[s[v & (g.atom_id.values == "CB")]] = True
        np.add.at(n, s[v], 1)
        atoms[i] = (ca, cb, n)
    return atoms


def _flips(r: pd.DataFrame, g_ord: float = G_ORD) -> pd.DataFrame:
    """Per pair (``pid``): residues switching forward (``f``: confidently disordered in the
    reference chain, below ``g_ord`` in the other) and in reverse (``r``)."""
    f = (r.gr >= G_CONF) & (r.go < g_ord)  # reference (free) disordered, other ordered
    b = (r.gr < g_ord) & (r.go >= G_CONF)
    t = pd.DataFrame({"pid": r.pid, "f": f, "r": b})
    return t.groupby("pid").sum()


def _seq_table(pr, res, pids, mask, g_ord: float = G_ORD) -> pd.DataFrame:
    """Per sequence: mean forward / reverse switches over its pairs (``F``, ``R``, ``net``).

    Only pairs with at least one comparable residue (``mask``, e.g. |dk| <= 2) count: a
    pair without one compares nothing, so it is not a pair without a switch, and a
    sequence without such a pair is not compared. ``s.attrs["n_pairs_compared"]`` counts
    the pairs that are."""
    r = res[mask & res.pid.isin(pids)]
    t = _flips(r, g_ord)  # one row per pair with a comparable residue
    t = t.join(pr.set_index("pid")[["sg", "clu"]])
    s = t.groupby("sg").agg(F=("f", "mean"), R=("r", "mean"), npair=("f", "size"),
                            clu=("clu", "first"))  # fmt: skip
    s["net"] = s.F - s.R
    s.attrs["n_pairs_compared"] = len(t)
    return s


def _switch_lengths(s: pd.DataFrame) -> dict:
    """Net switching residues per pair of the sequences whose bound chain is the ordered one."""
    f = s.net[s.net > 0]
    return {"fwd_le1": int((f <= 1).sum()), "fwd_median": float(f.median())}


def _summary(s: pd.DataFrame, seed: int = DIR_SEED) -> dict:
    """Direction counts of the sequence table ``s`` (:func:`_seq_table`): sequences and
    MMseqs2 50 % clusters by the sign of their net switches, binomial tests, the Wilson
    interval and the cluster bootstrap (``DIR_NBOOT`` draws, ``seed``) of the share."""
    from scipy.stats import binomtest

    nf, nr = int((s.net > 0).sum()), int((s.net < 0).sum())
    n_none = int(((s.F == 0) & (s.R == 0)).sum())
    c = s.groupby("clu").agg(F=("F", "sum"), R=("R", "sum"))
    c["net"] = c.F - c.R
    cf, cr = int((c.net > 0).sum()), int((c.net < 0).sum())
    rng = np.random.default_rng(seed)
    cid = s.clu.values
    uc = np.unique(cid)
    by = {u: np.nonzero(cid == u)[0] for u in uc}
    net = s.net.values
    bs = []
    for _ in range(DIR_NBOOT):
        pick = np.concatenate([by[u] for u in rng.choice(uc, len(uc))])
        a, b = (net[pick] > 0).sum(), (net[pick] < 0).sum()
        bs.append(a / max(a + b, 1))
    lo, hi = wilson(nf, nf + nr)
    return {
        "n_seq": len(s), "n_clu": len(c), "seq_fwd": nf, "seq_rev": nr,
        "seq_flip": nf + nr, "seq_tie": len(s) - nf - nr, "seq_none": n_none,
        "share": nf / max(nf + nr, 1), "share_wilson": [lo, hi],
        "share_boot_clusters": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "seq_p": binomtest(nf, nf + nr).pvalue if nf + nr else np.nan,
        "clu_fwd": cf, "clu_rev": cr, "clu_flip": cf + cr,
        "clu_p": binomtest(cf, cf + cr).pvalue if cf + cr else np.nan,
    }  # fmt: skip


def direction_analysis(refresh: bool = False) -> tuple[dict, pd.DataFrame]:
    """Primary bound-unbound direction counts, the replicate null and the subsets of
    harden_C03 / verify_C03_rev (no deuteration, nucleic-acid and metal partners)."""
    pr, res = direction_pairs(refresh)
    seqs = load_chains(["sequence_group", "sequence"]).drop_duplicates("sequence_group")
    seqs = seqs[seqs.sequence_group.isin(set(pr.sg))]
    cl = cluster50(dict(zip(seqs.sequence_group, seqs.sequence)), "direction", refresh)
    pr["clu"] = pr.sg.map(cl)
    pr["cls"] = np.where(pr.kind == "bf", pr.a_partner_class, "control")
    pr["nontriv"] = np.where(
        pr.kind == "bf",
        (~pr.a_trivial.astype(bool)) & pr.a_partner_class.isin(CLASSES_A),
        True,
    )
    res = res.copy()
    res["dk"] = (res.ko - res.kr).abs()
    dk2 = res.dk <= 2
    P = pr.set_index("pid")
    bf, ff = P[P.kind == "bf"], P[P.kind == "ff"]
    ctl_bf = bf[bf.nontriv & bf.both_native & bf.cond_ok].index
    ctl_ff = ff[ff.both_native & ff.cond_ok].index
    out = {"n_redep_removed": pr.attrs.get("n_redep", {}),
           "n_pairs_kept": pr.kind.value_counts().to_dict(),
           "n_cluster_seqs": len(cl)}  # fmt: skip
    seqtab = {}
    for lab, pids, kind in (("primary", ctl_bf, "bf"), ("null", ctl_ff, "ff")):
        s = _seq_table(pr, res, np.asarray(pids), dk2)
        out[lab] = {"n_pairs": len(pids), "n_pairs_compared": s.attrs["n_pairs_compared"],
                    **_summary(s)}  # fmt: skip
        seqtab[lab] = s.assign(kind=kind)
    out["primary"] |= _switch_lengths(seqtab["primary"])
    # the same with the binary cut (G < 0.35) as the lower cut of a switch
    s = _seq_table(pr, res, np.asarray(ctl_bf), dk2, G_BIN)
    out["primary_bin"] = {"n_pairs": len(ctl_bf), **_summary(s)}
    out["null"]["seeds_0_49"] = _null_seed_sensitivity(pr, res, P, dk2, ctl_ff)
    sub = bf.loc[ctl_bf]
    for lab, cls in (
        ("nucleic", "b_nucleic"),
        ("metal", "c_metal"),
        ("protein", "a_protein"),
    ):
        s = _seq_table(pr, res, np.asarray(sub[sub.cls == cls].index), dk2)
        out[lab] = {"n_pairs": int((sub.cls == cls).sum()), **_summary(s)}
    # no deuterated sample (verify_C03_rev/v3.py; raw-file text scan, None = no file)
    cache = {}
    da = [deuterated_entry(str(e), cache) for e in sub.a_entry_id]
    db = [deuterated_entry(str(e), cache) for e in sub.b_entry_id]
    nd = sub[[(x is False) and (y is False) for x, y in zip(da, db)]].index
    s = _seq_table(pr, res, np.asarray(nd), dk2)
    out["no_deut"] = {"n_pairs": len(nd), "n_bound_deut": int(sum(x is True for x in da)),
                      **_summary(s)}  # fmt: skip
    tab = pd.concat(seqtab.values()).reset_index()
    return out, tab


def _null_seed_sensitivity(
    pr: pd.DataFrame, res: pd.DataFrame, P: pd.DataFrame, dk2, ctl_ff
) -> dict:
    """Seed sensitivity of the null: the pairs ``ctl_ff`` re-oriented with seeds 0-49. A
    pair whose flip differs from the DIR_SEED draw swaps its forward and reverse switches.
    ``P`` is ``pr`` indexed by ``pid``; ``dk2`` masks the comparable residues of ``res``."""
    base = P.ff_flip.to_numpy()
    fl = _flips(res[dk2 & res.pid.isin(ctl_ff)])  # the compared pairs (_seq_table)
    shares, flips = [], []
    for sd in range(50):
        o = orient(pr[["kind", "a", "b"]].copy(), sd).ff_flip.to_numpy()
        sw = pd.Series(o != base, index=P.index).loc[fl.index].to_numpy()
        t = fl.copy()
        t["f"], t["r"] = np.where(sw, fl.r, fl.f), np.where(sw, fl.f, fl.r)
        t = t.join(pr.set_index("pid")[["sg"]])
        g = t.groupby("sg").agg(F=("f", "mean"), R=("r", "mean"))
        a, b = int((g.F > g.R).sum()), int((g.F < g.R).sum())
        shares.append(a / max(a + b, 1))
        flips.append(a + b)
    return {
        "median_share": float(np.median(shares)), "min_share": float(np.min(shares)),
        "max_share": float(np.max(shares)), "flip_range": [int(min(flips)), int(max(flips))],
        "fwd_range": [int(min(round(x * y) for x, y in zip(shares, flips))),
                      int(max(round(x * y) for x, y in zip(shares, flips)))],
    }  # fmt: skip


# ----------------------------------------------------------------------------------
# drawing
# ----------------------------------------------------------------------------------
LEFT = 11.0  # left edge of the profile row, mm
PW, COL_GAP = 32.0, 4.0  # width of one profile and the gap between two
AX_Y0, AX_H = 8.6, 21.0
DIR = (125.0, AX_Y0, 33.0, AX_H)  # direction axes, level with the profiles


def _ax(fig, x0, y0, w, h, **kw):
    """Axes at ``(x0, y0)`` mm from the bottom-left corner, ``w`` x ``h`` mm."""
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)


def _fmt(x: float, nd: int = 2) -> str:
    """``x`` to ``nd`` decimals with a typographic minus, never "-0.00"."""
    s = f"{x:.{nd}f}"
    if s.lstrip("-") == f"{0:.{nd}f}":
        s = s.lstrip("-")
    return s.replace("-", "\N{MINUS SIGN}")


def draw(T: pd.DataFrame, Pr: pd.DataFrame, direc: dict):
    """Fig. 4c: the drawn case profiles (``T`` and ``Pr`` of :func:`case_analysis`), their
    key, and the direction counts (``direc`` of :func:`direction_analysis`)."""
    fig = sp.figure(W, H)
    _draw_profiles(fig, T, Pr)
    _draw_key(fig)
    _draw_direction(fig, direc)
    sp.fig_label(fig, LETTER, 0.0, 0.0)
    return fig


def _draw_profiles(fig, T: pd.DataFrame, Pr: pd.DataFrame) -> None:
    """One axes per case with ``panel``: G of the free and the bound chain on UniProt
    numbers, the area between them grey, mean Delta G in the title."""
    from matplotlib.ticker import MaxNLocator

    Ti = T.set_index("case")
    for n, c in enumerate(c for c in CASES if c.panel):
        ax = _ax(fig, LEFT + n * (PW + COL_GAP), AX_Y0, PW, AX_H)
        p = Pr[(Pr.case == c.key) & Pr.in_span]
        x = p.uniprot_pos.to_numpy()
        # the area between the curves IS the quantity compared; its signed mean is Delta G
        ax.fill_between(x, p.G_bound, p.G_free, color=REGION, lw=0, zorder=1)
        ax.axhline(G_BIN, zorder=2, **sp.CUT_KW)
        ax.plot(x, p.G_free, color=INK, zorder=3, **LINE["free"])
        ax.plot(x, p.G_bound, color=INK, zorder=3, **LINE["bound"])
        ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, G_BIN, 1.0])
        ax.set_yticklabels(["0", f"{G_BIN:.2f}", "1"] if n == 0 else [])
        ax.xaxis.set_major_locator(
            MaxNLocator(4, integer=True, steps=[1, 2, 2.5, 5, 10])
        )
        if n == 0:
            ax.set_ylabel("G-score")
        if n == 1:
            ax.set_xlabel("UniProt residue number")
        ax.set_title(
            f"{c.protein} + {c.partner}\nmean ΔG {_fmt(Ti.loc[c.key].dG)}",
            fontsize=sp.FS_TICK,
            pad=2.0,
            linespacing=1.1,
        )


def _draw_key(fig) -> None:
    """The one-row key above the profiles, as in Fig. 4b (fig4b_pair.py)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    y, xk = (H - 1.6) / H, LEFT
    for kind, lab, w in (
        ("free", "free", 12.5),
        ("bound", "bound", 15.5),
        ("area", "difference ΔG (free − bound)".replace("−", "\N{MINUS SIGN}"), 0),
    ):
        if kind == "area":
            fig.add_artist(Rectangle((xk / W, y - 1.1 / H), 5.0 / W, 2.2 / H,
                                     transform=fig.transFigure, facecolor=REGION, lw=0))  # fmt: skip
        else:
            fig.add_artist(Line2D([xk / W, (xk + 5.0) / W], [y, y], color=INK,
                                  transform=fig.transFigure, **LINE[kind]))  # fmt: skip
        fig.text((xk + 6.0) / W, y, lab, ha="left", va="center", fontsize=sp.FS_TICK)
        xk += w


def _draw_direction(fig, direc: dict) -> None:
    """Direction summary: sequences whose labels switch from the free to the bound chain."""
    o = direc["primary"]
    axd = _ax(fig, *DIR)
    rows = (
        ("disordered \N{RIGHTWARDS ARROW} ordered", o["seq_fwd"]),
        ("ordered \N{RIGHTWARDS ARROW} disordered", o["seq_rev"]),
    )
    for i, (lab, v) in enumerate(rows):
        axd.barh(-i, v, height=0.36, color=BAR, lw=0, zorder=2)
        axd.text(1.0, -i + 0.23, lab, ha="left", va="bottom", fontsize=sp.FS_TICK)
        axd.text(v + 1.0, -i, f"{v}", ha="left", va="center", fontsize=sp.FS_TICK)
    axd.text(1.0, -1.72, f"no net switch: {o['seq_tie']}", ha="left", va="center",
             fontsize=sp.FS_TICK, color=INK_SOFT)  # fmt: skip
    axd.set_xlim(0, 58)
    axd.set_ylim(-2.0, 0.75)
    axd.set_xticks([0, 20, 40])
    axd.set_yticks([])
    axd.set_xlabel("Sequences")
    axd.set_title(f"Free to bound,\n{o['n_seq']} sequences", fontsize=sp.FS_TICK,
                  pad=2.0, linespacing=1.1)  # fmt: skip


def compute(refresh: bool = False) -> dict:
    """Everything Fig. 4c draws (``bound_numbers.py`` calls this too)."""
    T, Pr = case_analysis(refresh)
    direc, seqtab = direction_analysis(refresh)
    return {"cases": T, "profiles": Pr, "fus": fus_analysis(), "direction": direc,
            "direction_seqs": seqtab}  # fmt: skip


def main(argv=None) -> None:
    """Run the Fig. 4c analyses, write their tables and numbers and draw the panel."""
    ap = sp.cli(__doc__)
    ap.add_argument("--refresh", action="store_true", help="recompute the caches")
    args = sp.parse_args(ap, argv)
    R = compute(args.refresh)
    out = sp.out_dir("fig4_data")
    out.mkdir(parents=True, exist_ok=True)
    R["cases"].to_csv(out / "fig4d_cases.csv", index=False)
    R["profiles"].to_csv(out / "fig4d_profiles.csv", index=False)
    R["direction_seqs"].to_csv(out / "fig4d_direction_sequences.csv", index=False)
    info = {"release": sp.PQ_DIR.name, "raw_bmrb": RAW_BMRB.name, "mmseqs": mmseqs_label(),
            "cases": R["cases"].to_dict(orient="records"), "fus": R["fus"],
            "direction": R["direction"]}  # fmt: skip
    (out / "fig4d_numbers.json").write_text(json.dumps(info, indent=1, default=float))
    pdf = sp.save(draw(R["cases"], R["profiles"], R["direction"]), OUT_NAME)
    print(f"wrote {pdf} and {out}")


if __name__ == "__main__":
    main()

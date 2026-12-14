#!/usr/bin/env python3
"""Generate the manuscript's numbers layer (``numbers.tex`` + ``numbers_index.md``).

Every dataset number the TriZOD manuscript quotes is computed here from one finished build
and written as one ``\\newcommand`` per number, so the draft never types a number into prose
and a refresh after a rebuild is a single re-run.

Inputs (all read-only). The build is selected by ``scripts/figures/paper/paper_config.py``,
the code the figure generators use too. This script has no default build: the four build
variables of ``scripts/figures/paper/README.md`` ("Selecting the build") and the data root
(``$TRIZOD_DATA_ROOT`` or ``--root``) must name it (see :class:`Paths`):

* the release ``{trizod_dataset,trizod_shifts}.parquet``
* the release bundle (MANIFEST, per-tier ``scores/<tier>/scores.json`` labels,
  ``train/<tier>/*``, ``test/*``)
* the build's ``{final_dataset,testset,mmseqs}/`` and its log (the ``print_filter_losses()``
  blocks and the build-step summaries)
* the CheZOD reproduction run, LACS off (``paper_config.Build.chezod_ver``: ``$TRIZOD_CHEZOD_VER``)
* ``data/external/panav_offsets.json``, ``data/external/chezod/protein_nmr_1325/``
* ``data/raw/bmrb_entries/`` (submission dates, through ``paper_raw_scan.scan_raw``; the
  methanol share of entry 18611)

Derived intermediates (raw-file scans, mmseqs searches/clusterings) are cached in
``--work-dir`` (default ``$TRIZOD_CACHE_DIR/manuscript_numbers``), keyed by their inputs
(snapshot, build MANIFEST, code, mmseqs version, inputs and arguments), so re-runs are fast
and a cache from another snapshot, build or MMseqs2 version is never reused; pass
``--refresh`` to recompute them. Analyses that several sections share are computed once per
run (:func:`memo`). MMseqs2 is the figure generators' binary (``paper_config.mmseqs_exe``:
``$TRIZOD_MMSEQS``, else ``tools/mmseqs-18-8cc5c`` of the data root or the checkout, else
``mmseqs`` on PATH) and must be the version the build recorded (:func:`check_mmseqs`).

The script writes only the numbers that a document uses: a ``.tex`` file of
``publication/`` (outside the generated ``numbers*.tex``, and not the stale
``manuscript-draft/`` worktree, which inputs its own frozen ``numbers.tex``), or a value read
back here or by ``scripts/figures/paper/fig1c_scale.py``. A loop that writes one macro per
tier, atom or bin keeps all of them when the text uses one. A new number in the text needs a
new ``R.add``.

Status codes (index column): STABLE (final for the build the script ran on) and PREVIEW (the
CheZOD reproduction run was not scored by the release code).

Run (from the code checkout; never in a process that runs the scoring pipeline). Outputs go to
the required ``--out-dir`` (the manuscript's ``numbers/`` directory); ``--write-only`` rewrites
them from the last registry dump in ``--work-dir`` without recomputing. Two source tables of
Fig. 4 go to ``--fig-dir`` (the figure generators' ``--out-dir``, ``<manuscript>/Figures/paper``;
the default when ``--out-dir`` is ``<manuscript>/numbers``), in its ``fig3_data/``:
    source <build env script>   # sets the TRIZOD_* build variables
    uv run --extra figures --with pyarrow python scripts/manuscript/make_numbers.py \
        --out-dir <manuscript>/numbers
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

PAPER_DIR = REPO / "scripts" / "figures" / "paper"
sys.path.insert(0, str(PAPER_DIR))
import paper_config as cfg  # noqa: E402
from texmacros import I  # noqa: E402

from trizod.dataset.export_jsonl import decoded_metadata  # noqa: E402
from trizod.io.fasta import read_fasta  # noqa: E402
from trizod.offsets import (  # noqa: E402
    lacs_off_ppm_col,
    off_sigma_col,
    total_off_ppm_col,
)

TIERS = ["unfiltered", "tolerant", "moderate", "strict"]
REL = "2026-10"  # release label of the build, reset from its MANIFEST in main()
TCAP = {t: t.capitalize() for t in TIERS}
ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]
# The G-score cuts are set in ONE place, scripts/figures/paper/paper_config.py (= style_paper):
# G_ORD, ordered below it; G_DIS, the binary cut; G_CONF, confidently disordered at or above it.
# Convention: disordered at G >= cut, ordered at G < cut. Every macro description states its
# cut through these constants (the *_TXT strings, as printed in macro values and descriptions).
G_ORD, G_DIS, G_CONF = cfg.G_ORD, cfg.G_DIS, cfg.G_CONF
G_ORD_TXT, G_DIS_TXT, G_CONF_TXT = (f"{g:.2f}" for g in (G_ORD, G_DIS, G_CONF))
Z_DIS = 8.0  # CheZOD binary cut (Z < 8 disordered); the value of \\thrDisorderZ

STABLE, PREVIEW = "STABLE", "PREVIEW"


# Section keys (index grouping = section of first use in the manuscript).
SECTIONS = OrderedDict(
    [
        ("abs", "Abstract, Introduction and contributions (headline values)"),
        ("r1", "R1 / M1 -- BMRB snapshot, parsing and scale (Fig. 1b, 1c; A1, A13)"),
        (
            "r2",
            "R2 / M2 / M3 -- G-score, shift count k and re-referencing (Fig. 1a, 2a, 2b; A8, A10)",
        ),
        ("r3", "R3 / M8 -- CheZOD reproduction (Fig. 2c; A9)"),
        (
            "r4",
            "R4 / M4 / M7 -- tiers, sample conditions and replicate reliability (Fig. 3a, 3b; A2, A7, A10, A12)",
        ),
        (
            "r5",
            "R5 / M5 / M6 / M10 -- dataset assembly, test sets, leakage and baselines (Fig. 3c; A2, A4, A5)",
        ),
        (
            "r6",
            "R6 / Discussion -- DisProt (provisional), failure cases, non-native states, limitations",
        ),
        (
            "m11",
            "M11 / Data availability -- release format, shift companion and MAD flag (A6)",
        ),
        ("par", "Methods parameters (code constants and analysis settings)"),
        ("lit", "Literature and external numbers (A11)"),
        (
            "t3",
            "Supplementary Table T3 / Fig. S3 -- per-filter losses from the rebuild log (A3)",
        ),
        (
            "t7",
            "Supplementary Table T7 -- residue- and chain-level statistics per set (A5)",
        ),
        ("ann", "Supplementary Fig. S4 / Table T5 -- annotations per set (A7)"),
        ("off", "Supplementary Fig. S6 / S12 -- per-atom re-referencing offsets (A8)"),
    ]
)


# ----------------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------------
def _neg(s: str) -> str:
    """A leading minus as ``\\ensuremath{-}`` (text-safe)."""
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def F(x, nd: int = 2, sign: bool = False) -> str:
    """Decimal with ``nd`` digits; text-safe minus; optional explicit plus; no "-0.00".
    With ``nd > 0``, an integer part of more than three digits gets LaTeX thousands
    separators (``{,}``); with ``nd = 0`` it gets none."""
    x = float(x)
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    if s.startswith("-0") and float(s) == 0:
        s = s[1:]
    if "." in s:
        head, tail = s.split(".")
        neg = head.startswith(("-", "+"))
        sg, digits = (head[0], head[1:]) if neg else ("", head)
        if len(digits) > 3:
            digits = f"{int(digits):,}".replace(",", "{,}")
        s = f"{sg}{digits}.{tail}"
    return _neg(s)


def P(x, nd: int = 1) -> str:
    """Percentage (x already in percent) WITH the percent sign."""
    return F(x, nd) + r"\%"


def atom_tag(a: str) -> str:
    """An atom name as written in macro names: C, Ca, Cb, H, Ha, Hb, N."""
    return a.capitalize() if len(a) == 1 else a[0] + a[1:].lower()


def S(s: str) -> str:
    """Plain string, LaTeX-escaped (IDs, dates)."""
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def plainify(v: str) -> str:
    """A macro value as plain text (numbers_index.md, values read back by sections)."""
    v = (
        v.replace("{,}", ",")
        .replace(r"\%", "%")
        .replace(r"\ensuremath{-}", "-")
        .replace(r"\_", "_")
    )
    return v.replace(r"\textendash{}", "–").replace("--", "–")


# ----------------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------------
@dataclass
class Num:
    """One macro of the registry and its index entry."""

    name: str
    value: str
    definition: str
    source: str
    status: str
    section: str


@dataclass
class Registry:
    """The macros of this run in the order added; :meth:`add` checks each name and value."""

    items: list = field(default_factory=list)
    names: set = field(default_factory=set)

    def add(self, name, value, definition, source, section, status=STABLE):
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro name must be letters only: {name}")
        if name in self.names:
            raise ValueError(f"duplicate macro {name}")
        if section not in SECTIONS:
            raise ValueError(f"unknown section {section}")
        if status not in (STABLE, PREVIEW):
            raise ValueError(f"unknown status {status} of {name}")
        value = str(value)
        if re.search(r"(?<!\\)%|\\\\%", value) or value.count("{") != value.count("}"):
            raise ValueError(f"unsafe LaTeX value for {name}: {value!r}")
        if re.search(r"\b(nan|inf)\b", value, re.IGNORECASE):
            raise ValueError(f"{name} is not a number: {value!r}")
        self.names.add(name)
        self.items.append(Num(name, value, definition, source, status, section))
        return value

    def value(self, name: str) -> str:
        """The plain-text value of a macro added earlier in this run."""
        for it in self.items:
            if it.name == name:
                return plainify(it.value)
        raise KeyError(
            f"macro {name} has not been added yet: fix the order of the sections"
        )


R = Registry()


# ----------------------------------------------------------------------------------
# paths and loaders
# ----------------------------------------------------------------------------------
class Paths:
    """Input locations of the build ``make_numbers`` reports on.

    The build is chosen by ``scripts/figures/paper/paper_config.py`` (:func:`cfg.resolve`),
    the same code ``style_paper.py`` uses, so the prose and the artwork always describe one
    build: the ``TRIZOD_*`` variables of ``scripts/figures/paper/README.md`` ("Selecting the
    build"), and ``--root`` overrides ``$TRIZOD_DATA_ROOT``."""

    def __init__(self, root: Path | None, work: Path):
        b = cfg.resolve(root)
        self.b = b
        self.root = b.root.resolve()
        L = b.layout
        self.build = b.build
        self.pq = b.pq_main
        self.shifts = b.pq_shifts
        self.bundle = b.bundle
        self.manifest = b.manifest
        self.fds = self.build / "final_dataset" / "final_dataset_summary.json"
        self.testset = self.build / "testset"
        # the 2026-08-11 test-set draw: a later build re-resolves the pinned set without
        # redrawing it, so the draw intermediates stay in the build that drew it
        self.draw = b.draw
        self.log = b.log
        self.pkl = b.pkl
        # the CheZOD reproduction run ($TRIZOD_CHEZOD_VER)
        self.chezod_ver = b.chezod_ver
        self.panav = L.ext_panav
        self.cz1325 = L.ext_chezod_1325
        self.raw = L.raw_bmrb
        # the MMseqs2 binary of the searches and clusterings here: paper_config.mmseqs_exe
        # of the data root, as the figure modules choose theirs; main() checks its version
        self.mmseqs = cfg.mmseqs_exe(self.root)
        self.work = work


PATHS: Paths  # the build's input locations, set by main()


def rel(p: Path) -> str:
    """Short, checkout-relative source label (code files relative to the code checkout,
    data files relative to ``--root``; a worktree nested in the data checkout is not named)."""
    s = str(p)
    for base in (str(REPO) + "/", str(PATHS.root) + "/"):
        if s.startswith(base):
            return s[len(base) :]
    return cfg.checkout_label(p)


def paper(mod: str):
    """Import an analysis module of the figure generators (``scripts/figures/paper/<mod>.py``).

    Numbers that a figure plots are computed here with the figure's own functions, so text and
    artwork quote one analysis. The modules locate the data through ``TRIZOD_DATA_ROOT``."""
    import importlib

    os.environ["TRIZOD_DATA_ROOT"] = str(PATHS.root)
    return importlib.import_module(mod)


def arr(v) -> np.ndarray:
    """``style_paper.arr``: None -> NaN, and a float32 value as the decimal it stores
    (float32 0.35 reads 0.35, so it passes G >= 0.35)."""
    return paper("style_paper").arr(v)


def load_scores(path: Path) -> dict:
    """A tier's scores.json (JSON lines) as ``{ID: {"g", "z", "seq", "off"}}``: G and Z as
    float arrays (None -> NaN) and the residual offsets (sigma units) per atom."""
    recs = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            recs[r["ID"]] = {
                "g": arr(r["gscores"]),
                "z": arr(r["zscores"]),
                "seq": r["seq"],
                "off": {a: r.get(off_sigma_col(a)) for a in ATOMS},
            }
    return recs


def parse_filter_blocks(log_text: str) -> list[dict]:
    """Parse the four print_filter_losses() reports (one per tier, in tier order)."""
    blocks = []
    starts = [
        m.start() for m in re.finditer(r"Pre-computation filtering results", log_text)
    ]
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(log_text)
        chunk = log_text[s:e]
        end = chunk.find("final dataset entries")
        chunk = chunk[: chunk.find("\n", end) + 1]
        pre, rest = chunk.split("Rejected offsets stats", 1)
        rej, post = rest.split("Post-computation filtering results", 1)
        b = {"pre": OrderedDict(), "rej": OrderedDict(), "post": OrderedDict()}
        row = re.compile(r"^(.+?)\s*:\s+(\d+)\s+(\d+)\s*$", re.MULTILINE)
        for name, part in (("pre", pre), ("rej", rej), ("post", post)):
            for m in row.finditer(part):
                label = m.group(1).strip()
                b[name][label] = (int(m.group(2)), int(m.group(3)))
        m = re.search(r"total filtered\s*:\s*(\d+) of\s+(\d+) \(\s*([\d.]+) %\)", pre)
        b["pre_total"] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        m = re.search(
            r"remaining for scores computation\s*:\s*(\d+) of\s+(\d+) \(\s*([\d.]+) %\)",
            chunk,
        )
        b["remaining"] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        m = re.search(r"total filtered\s*:\s*(\d+) of\s+(\d+) \(\s*([\d.]+) %\)", post)
        b["post_total"] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        m = re.search(
            r"final dataset entries\s*:\s*(\d+) of\s+(\d+) \(\s*([\d.]+) %\)", chunk
        )
        b["final"] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        blocks.append(b)
    return blocks


# ----------------------------------------------------------------------------------
# cached heavy steps
# ----------------------------------------------------------------------------------
def cached_json(name: str, fn, refresh: bool, inputs: dict):
    """``fn()``, cached as ``--work-dir/name`` and reused only for the same ``inputs``
    (``paper_config.keyed_json``: snapshot / build digests, code digest, arguments)."""
    return cfg.keyed_json(PATHS.work / name, inputs, fn, refresh)


def build_inputs(*code) -> dict:
    """Cache inputs of a computation on the build by ``code``."""
    return {"build": cfg.build_digest(PATHS.b), "code": cfg.code_digest(*code)}


def records_digest(recs) -> str:
    """Digest of FASTA records ``[(id, sequence), ...]`` (order matters, as for mmseqs)."""
    h = hashlib.sha256()
    for k, seq in recs:
        h.update(f"{k}\t{seq}\n".encode())
    return h.hexdigest()


def write_fasta(path: Path, recs) -> None:
    """Write ``[(id, sequence), ...]`` as FASTA, one line per sequence."""
    with open(path, "w") as fh:
        fh.writelines(f">{k}\n{s}\n" for k, s in recs)


def mmseqs_version() -> str:
    """``mmseqs version`` of ``PATHS.mmseqs``: part of every mmseqs cache key, so a result
    of another MMseqs2 version is never reused (main() checks it against the build)."""
    return cfg.mmseqs_version(PATHS.mmseqs) or "none"


def mmseqs_cluster_count(name: str, recs, refresh: bool) -> dict:
    """easy-cluster at 50 % id / 80 % cov with the build's COMMON block; returns counts."""
    from trizod.dataset.mmseqs import COMMON

    args = ["--min-seq-id", "0.5", "-c", "0.8", *COMMON, "--threads", "1"]

    # run()'s source is part of the cache key (cfg.code_digest): any edit to it, even a
    # cosmetic one, discards the cached counts and reruns MMseqs2
    def run():
        wd = PATHS.work / f"clu_{name}"
        wd.mkdir(parents=True, exist_ok=True)
        fa = wd / "in.fasta"
        write_fasta(fa, recs)
        cmd = [PATHS.mmseqs, "easy-cluster", str(fa), str(wd / "res"), str(wd / "tmp"), *args]  # fmt: skip
        with open(wd / "mmseqs.log", "w") as h:
            subprocess.run(cmd, check=True, stdout=h, stderr=subprocess.STDOUT)
        with open(wd / "res_cluster.tsv") as fh:
            reps = {line.split("\t")[0] for line in fh if line.strip()}
        return {
            "n_seqs": len(recs),
            "n_clusters": len(reps),
            "mmseqs": mmseqs_version(),
            "cmd": " ".join(["easy-cluster", *args]),
        }

    inputs = {"records": records_digest(recs), "args": ["easy-cluster", *args], "code": cfg.code_digest(run),
              "mmseqs": mmseqs_version()}  # fmt: skip
    return cached_json(f"clusters_{name}.json", run, refresh, inputs)


def mmseqs_search(name: str, queries, targets, extra: list, refresh: bool) -> list:
    """Hit rows ``[query, target, fident, qcov, tcov, evalue, alnlen, qlen, tlen]`` of an
    easy-search of ``queries`` against ``targets`` with the options ``extra``; cached per
    inputs, code and MMseqs2 version, and kept for :func:`search_rows`."""

    # run()'s source is part of the cache key (cfg.code_digest): any edit to it, even a
    # cosmetic one, discards the cached hits and reruns MMseqs2
    def run():
        wd = PATHS.work / f"search_{name}"
        wd.mkdir(parents=True, exist_ok=True)
        q, t = wd / "q.fasta", wd / "t.fasta"
        write_fasta(q, queries)
        write_fasta(t, targets)
        fmt = "query,target,fident,qcov,tcov,evalue,alnlen,qlen,tlen"
        cmd = [PATHS.mmseqs, "easy-search", str(q), str(t), str(wd / "hits.m8"), str(wd / "tmp"),
               *extra, "--format-output", fmt, "--threads", "8"]  # fmt: skip
        with open(wd / "mmseqs.log", "w") as h:
            subprocess.run(cmd, check=True, stdout=h, stderr=subprocess.STDOUT)
        rows = []
        with open(wd / "hits.m8") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                rows.append(
                    [
                        f[0],
                        f[1],
                        float(f[2]),
                        float(f[3]),
                        float(f[4]),
                        float(f[5]),
                        int(f[6]),
                        int(f[7]),
                        int(f[8]),
                    ]
                )
        return rows

    inputs = {"queries": records_digest(queries), "targets": records_digest(targets),
              "args": ["easy-search", *extra], "code": cfg.code_digest(run), "mmseqs": mmseqs_version()}  # fmt: skip
    SEARCHES[name] = cached_json(f"search_{name}.json", run, refresh, inputs)
    return SEARCHES[name]


SEARCHES: dict = {}  # name -> hit rows of the mmseqs searches run so far


def search_rows(name: str):
    """Hit rows of the mmseqs search ``name`` run earlier in this run (through its keyed
    cache): a section never reads a search another build or input produced."""
    if name not in SEARCHES:
        raise KeyError(
            f"mmseqs search {name!r} has not run yet: fix the order of the sections"
        )
    return SEARCHES[name]


# ----------------------------------------------------------------------------------
# context
# ----------------------------------------------------------------------------------
class Ctx:
    """The run's shared state: the release frame, bundle, log and raw-scan data that
    :func:`load_context` reads, plus what main() and the sections add."""


def parquet_metadata(path: Path) -> dict[str, str]:
    """The key-value metadata of the Parquet schema at ``path``, decoded."""
    return decoded_metadata(pq.read_schema(path))


def load_context(refresh: bool) -> Ctx:
    """Read the release, the bundle, the build log and the raw snapshot scan into a new
    context; check that the tiers nest and that the Parquet rows are the unfiltered tier."""
    C = Ctx()
    t = time.time()
    # the figures' loader (object strings, not arrow-backed); it keeps the Arrow table, so
    # the figure modules' later load_main() calls reuse this read
    C.df = paper("style_paper").load_main()
    C.pq_meta = parquet_metadata(PATHS.pq)
    C.n_cols = len(pq.read_schema(PATHS.pq).names)
    C.manifest = json.loads(PATHS.manifest.read_text())
    C.fds = json.loads(PATHS.fds.read_text())
    C.log = PATHS.log.read_text(errors="ignore")
    C.blocks = parse_filter_blocks(C.log)
    assert len(C.blocks) == 4, "expected four print_filter_losses() reports"
    C.scores = {
        t_: load_scores(PATHS.bundle / "scores" / t_ / "scores.json") for t_ in TIERS
    }
    C.tier_ids = {t_: set(C.scores[t_]) for t_ in TIERS}
    C.reps = {
        t_: set(read_fasta(PATHS.bundle / "train" / t_ / f"train_{t_}_best.fasta"))
        for t_ in TIERS
    }
    C.pool = {}
    for t_ in TIERS:
        cb = pd.read_csv(PATHS.bundle / "train" / t_ / "clusters_best.tsv", sep="\t")
        C.pool[t_] = set(cb["member"])
    C.test_tz = read_fasta(PATHS.bundle / "test" / "TriZOD_test_set.fasta")
    C.test_cz = read_fasta(PATHS.bundle / "test" / "CheZOD117_test_set.fasta")
    C.tests = set(C.test_tz) | set(C.test_cz)
    df = C.df
    # Up to v0.4.2 G is stored as float32, and float32(0.35) is below 0.35: a residue
    # published at exactly a cut would count below it. style_paper.widen restores the
    # stored decimals (float64 G of later releases is unchanged).
    widen = paper("style_paper").widen
    df["gscores"] = [widen(g) for g in df.gscores]
    df["meanG"] = [
        np.nanmean(np.asarray(g, float))
        if np.isfinite(np.asarray(g, float)).any()
        else np.nan
        for g in df.gscores
    ]
    # sanity: the tiers nest, and the Parquet rows are the unfiltered tier's IDs
    for a, b in zip(TIERS[1:], TIERS[:-1]):
        assert (
            C.tier_ids[a] <= C.tier_ids[b]
            and C.reps[a] <= C.reps[b]
            and C.pool[a] <= C.pool[b]
        )
    assert C.tier_ids["unfiltered"] == set(df["id"])
    print(f"  loaded parquet + bundle in {time.time() - t:.0f} s", file=sys.stderr)
    if not PATHS.raw.is_dir():
        raise SystemExit(f"raw BMRB snapshot {PATHS.raw} not found")
    # submission dates: the figures' scan of the raw NMR-STAR files (paper_raw_scan, cached
    # and keyed by the snapshot and its code)
    C.raw = paper("paper_raw_scan").scan_raw(refresh)
    return C


def sel(C, ids) -> pd.Series:
    """Row mask of the release frame: chains whose id is in ``ids``."""
    return C.df["id"].isin(ids)


# ----------------------------------------------------------------------------------
# analyses that several sections share: computed once per run and kept on the context
# (all of them are deterministic; frames are handed out as copies)
# ----------------------------------------------------------------------------------
def memo(C, key: str, fn):
    """``fn()`` once per run, kept on ``C``."""
    store = C.__dict__.setdefault("_memo", {})
    if key not in store:
        t = time.time()
        store[key] = fn()
        print(f"  (shared {key}: {time.time() - t:.0f} s)", file=sys.stderr)
    return store[key]


def rep_data(C):
    """``fig3_replicates.Data()``: the replicate analyses' Parquet subset and tier labels. Its
    unfiltered labels (``G_unf``) must be the bundle's scores/unfiltered/scores.json, not the
    Parquet's released labels (tolerant labels for chains whose label_tier_source is
    tolerant): checked here against this script's own read of that file."""

    def run():
        D = paper("fig3_replicates").Data()
        U = C.scores["unfiltered"]
        bad = [i for i, g in D.G_unf.items() if not np.array_equal(g, U[i]["g"], equal_nan=True)]  # fmt: skip
        if bad:
            raise SystemExit(f"fig3_replicates.Data: G_unf of {len(bad)} chains is not scores/unfiltered ({bad[:3]})")  # fmt: skip
        return D

    return memo(C, "fig3_replicates.Data", run)


def rep_loo_fig(C) -> pd.DataFrame:
    """``fig3_replicates.loo_table`` (Fig. 3a1 definition)."""
    fr = paper("fig3_replicates")
    return memo(C, "loo_table", lambda: fr.loo_table(rep_data(C))).copy()


def loo_summary(C) -> pd.DataFrame:
    """``fig3_replicates.summarise_loo`` of :func:`rep_loo_fig` (sequence bootstrap)."""
    fr = paper("fig3_replicates")
    return memo(C, "loo_summary", lambda: fr.summarise_loo(rep_loo_fig(C))).copy()


def cond_boot(C, matched: bool) -> dict:
    """``fig3_replicates.boot_conditions`` of :func:`cond_pairs` (read-only)."""
    fr = paper("fig3_replicates")
    return memo(
        C,
        f"boot_conditions matched={matched}",
        lambda: fr.boot_conditions(cond_pairs(C), matched=matched),
    )


def cond_pairs(C) -> pd.DataFrame:
    """``fig3_replicates.condition_pairs`` (Fig. 4a pairs)."""
    fr = paper("fig3_replicates")
    return memo(C, "condition_pairs", lambda: fr.condition_pairs(rep_data(C))).copy()


def ubq_chains(C) -> pd.DataFrame:
    """``fig1a_ubiquitin.select_chains`` on the release (reads raw NMR-STAR files)."""
    f1a = paper("fig1a_ubiquitin")
    return memo(C, "ubiquitin", lambda: f1a.select_chains(C.df)).copy()


def s10_frame(C) -> pd.DataFrame:
    """The release columns of ``supp_s10_baselines`` (``COLUMNS``)."""
    s10 = paper("supp_s10_baselines")
    return memo(C, "s10_frame", lambda: s10.sp.load_main(s10.COLUMNS)).copy()


def test_pairs(C) -> dict:
    """``supp_s10_baselines.test_ceiling_pairs`` (seed 0, cap 20)."""
    s10 = paper("supp_s10_baselines")
    return memo(C, "test_ceiling_pairs", lambda: s10.test_ceiling_pairs(s10_frame(C)))


def chezod_per_entry(C, mode: str) -> pd.DataFrame:
    """``supp_s17_chezod_reproduction.per_entry`` of ``mode`` ("potenci_only": the LACS-off
    run, "both": the released labels)."""
    from trizod.figures.chezod import load_trizod

    s17 = paper("supp_s17_chezod_reproduction")

    def run():
        path = {"potenci_only": s17.PO, "both": s17.BOTH}[mode]
        cz = s17.load_chezod(s17.sp.CHEZOD_1325)
        return s17.per_entry(cz, load_trizod(path), mode)

    return memo(C, f"chezod_per_entry {mode}", run).copy()


def panav_matched(C):
    """``(pan, M, stats)``: the PANAV offsets matched to scored chains by (entry, st_id),
    exactly as Supplementary Fig. S18 (``fig2b_panav.match_st``)."""
    f2b = paper("fig2b_panav")

    def run():
        pan = json.loads(PATHS.panav.read_text())
        stmap = f2b.loop_to_st_map(pan, 6)
        dfp = f2b.sp.load_main(
            ["id", "entry_id", "st_id", "total_bbshifts"]
            + [total_off_ppm_col(a) for a in f2b.ATOMS]
            + [lacs_off_ppm_col(a) for a in ATOMS]
        )
        dfp["entry_id"] = dfp.entry_id.astype(str)
        dfp["st_id"] = dfp.st_id.astype(str)
        M, st = f2b.match_st(pan, stmap, dfp)
        return pan, M, st

    pan, M, st = memo(C, "panav_match", run)
    return pan, M.copy(), dict(st)


# ----------------------------------------------------------------------------------
# sections
# ----------------------------------------------------------------------------------
def sec_snapshot(C):
    """BMRB snapshot, parsing and scale: files, entries, candidate records, scored chains,
    sequences and residues, and the newest submission date."""
    df, b = C.df, C.blocks
    src_log = rel(PATHS.log)
    m = re.search(r"Failed loading (\d+) of (\d+) BMRB files", C.log)
    n_fail, n_files = int(m.group(1)), int(m.group(2))
    n_dirs = (
        len([d for d in os.listdir(PATHS.raw) if d.startswith("bmr")])
        if PATHS.raw.is_dir()
        else None
    )
    # builds after 2026-10 skip the entries on withdrawn_entries.tsv before loading
    m_w = re.search(r"skipping (\d+) withdrawn BMRB entries", C.log)
    n_withdrawn = int(m_w.group(1)) if m_w else 0
    assert n_dirs in (None, n_files + n_withdrawn), (n_dirs, n_files, n_withdrawn)
    # a snapshot taken from BMRB's public list holds no withdrawn entry, so the log has no
    # 'skipping' line: both macros are still defined (0 withdrawn)
    R.add(
        "nBMRBDirs",
        I(n_dirs) if n_dirs is not None else I(n_files + n_withdrawn),
        "BMRB entry directories in the raw snapshot (= loaded files + skipped withdrawn entries)",
        "count of data/raw/bmrb_entries",
        "r1",
    )
    R.add(
        "nFilesFailedLoad",
        I(n_fail),
        "snapshot files that fail to load",
        f"{src_log} 'Failed loading'",
        "r1",
    )
    R.add(
        "pctFilesFailedLoad",
        P(100 * n_fail / n_files, 2),
        "share of snapshot files that fail to load",
        "derived",
        "r1",
    )
    n_parsed = C.fds["composition_cache_size"]
    assert n_parsed == n_files - n_fail
    R.add(
        "nEntriesParsed",
        I(n_parsed),
        "BMRB entries parsed (BmrbEntry cached) = files - failed",
        f"{rel(PATHS.fds)} composition_cache_size; {src_log}",
        "r1",
    )
    pre_u = b[0]
    R.add(
        "nCandidateRecords",
        I(pre_u["pre_total"][1]),
        "candidate records (entry, shift table, assembly, entity) entering the pre-filter",
        f"{src_log} pre-filter 'of N'",
        "r1",
    )
    # from the build's own BmrbEntry pickle cache (candidate_record_counts, near the end)
    cr = candidate_record_counts(C.refresh)
    if cr["n_records"] != pre_u["pre_total"][1]:
        raise SystemExit(
            f"{cr['cache']}: {cr['n_records']} candidate records, the log has "
            f"{pre_u['pre_total'][1]}: the pickle cache is not this build's"
        )
    R.add(
        "nCandidateEntries",
        I(cr["n_entries"]),
        "distinct BMRB entries behind the candidate records",
        f"{rel(Path(cr['cache']))} pickles (the build's --cache-dir): distinct entry IDs "
        f"over BmrbEntry.get_peptide_shifts(), {cr['n_records']} records = log pre-filter "
        f"'of N'; cached in --work-dir candidate_records.json",
        "r1",
    )
    n_sc = len(df)
    assert (
        n_sc == C.manifest["tiers"]["unfiltered"]["scored_records"] == pre_u["final"][0]
    )
    R.add(
        "nChainsScored",
        I(n_sc),
        "scored chains in the release (unfiltered tier = Parquet rows)",
        "MANIFEST.json; Parquet rows; rebuild log 'final dataset entries'",
        "abs",
    )
    R.add(
        "nEntriesScored",
        I(df.entry_id.nunique()),
        "distinct BMRB entries among the scored chains",
        "Parquet entry_id",
        "r1",
    )
    R.add(
        "nSequencesScored",
        I(df.sequence.nunique()),
        "distinct sequences among the scored chains",
        "Parquet sequence",
        "r1",
    )
    # residues
    res_scored = int(sum(np.asarray(m_, bool).sum() for m_ in df["mask"]))
    R.add(
        "nResiduesScored",
        I(res_scored),
        "scored residues (mask true) over all released chains",
        "Parquet mask",
        "abs",
    )
    # submission dates (raw NMR-STAR, paper_raw_scan)
    subs = {e: r["sub"] for e, r in C.raw.items() if r["sub"] and r["sub"] != "."}
    newest = max(subs.values())
    R.add(
        "dateNewestSubmission",
        S(newest),
        "newest _Entry.Submission_date in the snapshot",
        "raw NMR-STAR scan",
        "r1",
    )
    C.year = {e: int(s[:4]) for e, s in subs.items()}


def dropped_before_dedup(f: dict) -> int:
    """Chains a tier drops before deduplication (a tier of final_dataset_summary.json):
    withdrawn entries, short, bound, placeholder and curated (exclusion table) chains. A
    build without a screen records no count for it."""
    return (
        f["dropped_short"]
        + f["dropped_bound"]
        + f.get("dropped_withdrawn", 0)
        + f.get("dropped_placeholder", 0)
        + f.get("dropped_excluded", 0)
    )


def first_exclusion_reason(ex, tests_seq, pool_seq, placeholder, curated) -> np.ndarray:
    """First exclusion rule of each excluded chain ``ex`` (Parquet rows): bound > short >
    placeholder > curated (exclusion table) > test copy > pool copy > homolog."""
    return np.select(
        [
            ex.is_bound.fillna(False).astype(bool),
            ex.length < 20,
            ex.id.isin(placeholder),
            ex.id.isin(curated),
            ex.sequence.isin(tests_seq),
            ex.sequence.isin(pool_seq),
        ],
        ["bound", "short", "placeholder", "curated", "testdup", "pooldup"],
        default="homolog",
    )


def redundancy_log_counts(log: str) -> tuple[int, dict, dict]:
    """``(n_targets, leak, ovr)`` from the build log: the leakage targets of stage 1, and per
    tier the Step A counts ``(stage-1 removed, unique to stage 1, stage-2 hits, unique to
    stage 2, total removed, kept)`` and the Step 4 ``(clusters, overrides, override %)``."""
    # targets of leakage control: both test sets plus the 117 original CheZOD117 sequences
    m = re.search(r"stage-1: (\d+) test seqs", log)
    n_targets = int(m.group(1))
    # stage-1/2 lines from the log
    leak = {}
    for t_ in TIERS:
        m = re.search(
            rf"=== Step A \({t_}\): stage-2.*?stage-1 removed:\s+(\d+) \(unique to stage-1: (\d+)\)\s+stage-2 hits:\s+(\d+) \(unique to stage-2: (\d+)\)\s+total removed:\s+(\d+); kept after removal: (\d+)",
            log,
            re.DOTALL,
        )
        leak[t_] = tuple(int(x) for x in m.groups())
    ovr = {}
    for t_ in TIERS:
        m = re.search(
            rf"=== {t_} ===\s+clusters: (\d+), overrides \(best != mmseqs pick\): (\d+) \(([\d.]+)%\)",
            log,
        )
        ovr[t_] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
    return n_targets, leak, ovr


def sec_tiers(C):
    """Per tier: chains, entries, the build's screens, leakage control, pool, representatives
    and overrides; then the first exclusion reason of the excluded chains."""
    df, b, fds = C.df, C.blocks, C.fds["tiers"]
    src_log = rel(PATHS.log)
    n_targets, leak, ovr = redundancy_log_counts(C.log)
    for j, t_ in enumerate(TIERS):
        T = TCAP[t_]
        ids = C.tier_ids[t_]
        n = len(ids)
        assert n == C.manifest["tiers"][t_]["scored_records"] == b[j]["final"][0]
        R.add(
            f"nTier{T}",
            I(n),
            f"scored chains in the {t_} tier",
            "MANIFEST.json scored_records; scores/<tier>/scores.json",
            "abs",
        )
        R.add(
            f"pctTier{T}OfCandidates",
            P(b[j]["final"][2], 2),
            f"{t_}-tier chains as share of the candidate records",
            f"{src_log} 'final dataset entries'",
            "r4",
        )
        R.add(
            f"nEntriesTier{T}",
            I(df.loc[sel(C, ids), "entry_id"].nunique()),
            f"distinct entries in the {t_} tier",
            "Parquet + tier IDs",
            "r4",
        )
        f = fds[t_]
        R.add(
            f"nDroppedShort{T}",
            I(f["dropped_short"]),
            f"{t_}: chains < 20 aa dropped before redundancy reduction",
            rel(PATHS.fds),
            "r5",
        )
        R.add(
            f"nDroppedBound{T}",
            I(f["dropped_bound"]),
            f"{t_}: bound / multi-molecule chains (>= 20 aa) dropped",
            rel(PATHS.fds),
            "r5",
        )
        R.add(
            f"nKeptRows{T}",
            I(f["kept_rows_after_filters"]),
            f"{t_}: chains kept after the length, bound, placeholder and exclusion-table screens",
            rel(PATHS.fds),
            "r5",
        )
        R.add(
            f"nUniqueSeq{T}",
            I(f["unique_sequences_kept"]),
            f"{t_}: unique sequences after exact deduplication",
            rel(PATHS.fds),
            "r5",
        )
        R.add(
            f"nDuplicatesRemoved{T}",
            I(f["kept_rows_after_filters"] - f["unique_sequences_kept"]),
            f"{t_}: exact-sequence duplicates removed (kept - unique)",
            "derived from FDS",
            "r5",
        )
        _s1, s1u, s2, _s2u, tot, kept = leak[t_]
        R.add(
            f"nLeakageRemoved{T}",
            I(tot),
            f"{t_}: training sequences removed by test-set leakage control (stage 1 or 2)",
            f"{src_log} Step A ({t_})",
            "r5",
        )
        R.add(
            f"nLeakageStageTwo{T}",
            I(s2),
            f"{t_}: stage-2 direct hits against the {n_targets} leakage targets (TriZOD test "
            "set, CheZOD117 chains and the 117 original CheZOD117 sequences)",
            f"{src_log} Step A",
            "t3",
        )
        R.add(
            f"nLeakageStageOneOnly{T}",
            I(s1u),
            f"{t_}: removed by stage-1 co-clustering only (transitive)",
            f"{src_log} Step A",
            "t3",
        )
        assert kept == len(C.pool[t_])
        R.add(
            f"nPool{T}",
            I(kept),
            f"{t_}: training pool after leakage control (input to 50/80 clustering)",
            f"{src_log}; train/{t_}/clusters_best.tsv",
            "r5",
        )
        nrep = len(C.reps[t_])
        assert nrep == C.manifest["tiers"][t_]["training_reps"]
        R.add(
            f"nReps{T}",
            I(nrep),
            f"{t_}: training representatives (50 % id / 80 % cov clusters)",
            "MANIFEST.json training_reps; train_<tier>_best.fasta",
            "abs",
        )
        R.add(
            f"nRedundant{T}",
            I(kept - nrep),
            f"{t_}: redundant pool members (pool - representatives)",
            "derived",
            "r5",
        )
        tst = C.tests & ids
        R.add(
            f"nTestInTier{T}",
            I(len(tst)),
            f"{t_}: test chains (TriZOD + CheZOD117) that are scored in this tier",
            "tier IDs x test FASTAs",
            "r5",
        )
        R.add(
            f"nTestCheZODInTier{T}",
            I(len(set(C.test_cz) & ids)),
            f"{t_}: CheZOD117 test chains scored in this tier",
            "tier IDs x test FASTA",
            "r5",
        )
        excl = len(ids - C.pool[t_] - C.tests)
        R.add(
            f"nExcluded{T}",
            I(excl),
            f"{t_}: scored chains in neither pool nor test sets",
            "derived",
            "r5",
        )
        dup = f["kept_rows_after_filters"] - f["unique_sequences_kept"]
        info = (t_, excl, f, tot, len(tst))
        assert excl == dropped_before_dedup(f) + dup + tot - len(tst), info
        if "dropped_placeholder" in f:
            R.add(
                f"nDroppedPlaceholder{T}",
                I(f["dropped_placeholder"]),
                f"{t_}: placeholder sequences (> {C.fds.get('max_unknown_fraction', 0.2):g} "
                "unknown residues) dropped before deduplication",
                rel(PATHS.fds),
                "r5",
            )
        R.add(
            f"nDroppedExcluded{T}",
            I(f.get("dropped_excluded", 0)),
            f"{t_}: chains of the curated exclusion table (deposited shifts known to be "
            "wrong) dropped before deduplication",
            rel(PATHS.fds)
            + " dropped_excluded (trizod/dataset/data/excluded_chains.tsv)",
            "r5",
        )
        R.add(
            f"nOverrides{T}",
            I(ovr[t_][1]),
            f"{t_}: clusters whose quality-best member replaces the mmseqs representative",
            f"{src_log} Step 4",
            "r5",
        )
        R.add(
            f"pctOverrides{T}",
            P(ovr[t_][2]),
            f"{t_}: share of clusters with a quality-best override",
            f"{src_log} Step 4",
            "r5",
        )
        R.add(
            f"ratioPoolReps{T}",
            F(kept / nrep, 2),
            f"{t_}: pool : representatives ratio",
            "derived",
            "r5",
        )
    # split / tier columns
    R.add(
        "nTrainTierNull",
        I(df.train_tier.isna().sum()),
        "chains that are no training representative (train_tier null)",
        "Parquet train_tier",
        "m11",
    )
    R.add(
        "nPoolTierNull",
        I(df.pool_tier.isna().sum()),
        "chains in no training pool (pool_tier null)",
        "Parquet pool_tier",
        "m11",
    )
    # the packaging gate's summary line: "leakage gate: OK (rule 'either': ...) -- 0 shared
    # IDs, 0 exact-sequence matches, ... vs 400 test sequences"
    m = re.search(
        r"leakage gate: OK .*?(\d+) shared IDs(?:,| &) (\d+) exact-sequence matches.*? vs (\d+) test",
        C.log,
    )
    if m is None:
        raise SystemExit(
            f"{src_log}: no 'leakage gate: OK' line in the expected format"
        )
    exclusion_reason_macros(C)


def exclusion_reason_macros(C):
    """First exclusion reason of each excluded chain (unfiltered view, audit definition)."""
    df = C.df
    # exclusion decomposition (chain level, audit definition)
    ex = df[df.split == "excluded"]
    # leakage targets: both test sets (cfg.TEST_SPLITS)
    tests_seq = set(df.loc[df.split.isin(cfg.TEST_SPLITS), "sequence"])
    pool_seq = set(df.loc[df.pool_tier.notna(), "sequence"])
    # placeholder sequences (mostly unknown residues) and the curated exclusion table are
    # dropped after the length and bound cuts; each gets its own reason
    placeholder = set(C.fds.get("placeholder_dropped_ids", []))
    curated = set(C.fds.get("excluded_ids", []))
    rc = Counter(first_exclusion_reason(ex, tests_seq, pool_seq, placeholder, curated))
    if placeholder:
        R.add(
            "nExcludedReasonPlaceholder",
            I(rc["placeholder"]),
            "excluded chains (unfiltered view) whose first exclusion reason is: placeholder sequence "
            f"(> {C.fds.get('max_unknown_fraction', 0.2):g} unknown residues)",
            "Parquet split, is_bound, length, id x final_dataset_summary.json placeholder_dropped_ids",
            "r5",
        )
    R.add(
        "nExcludedReasonCurated",
        I(rc["curated"]),
        "excluded chains (unfiltered view) whose first exclusion reason is: on the curated "
        "exclusion table (deposited shifts known to be wrong)",
        "Parquet split, is_bound, length, id x final_dataset_summary.json excluded_ids",
        "r5",
    )
    for k_, name, d in [("bound", "nExcludedReasonBound", "bound / multi-molecule (any length)"), ("pooldup", "nExcludedReasonPoolDuplicate", "exact duplicate of a pool sequence"),
                        ("short", "nExcludedReasonShort", "shorter than 20 aa (not bound)"), ("homolog", "nExcludedReasonTestHomolog", "removed as a test-set homolog"),
                        ("testdup", "nExcludedReasonTestDuplicate", "exact copy of a test sequence")]:  # fmt: skip
        R.add(
            name,
            I(rc[k_]),
            f"excluded chains (unfiltered view) whose first exclusion reason is: {d}",
            "Parquet split, is_bound, length, sequence (audit decomposition, bound > short > placeholder > curated > test copy > pool copy > homolog)",
            "r5",
        )


def sec_filter_losses(C):
    """Per-criterion filter losses (Table T3) from the four print_filter_losses() blocks."""
    src = rel(PATHS.log) + " print_filter_losses()"
    for j, t_ in enumerate(TIERS):
        T = TCAP[t_]
        blk = C.blocks[j]
        R.add(
            f"fltPreTotal{T}",
            I(blk["pre_total"][0]),
            f"{t_}: candidate records removed by the pre-filter",
            src,
            "r4",
        )
        R.add(
            f"fltPostTotal{T}",
            I(blk["post_total"][0]),
            f"{t_}: scored records removed by the post-filter",
            src,
            "t3",
        )
    filter_threshold_macros()


def filter_threshold_macros():
    """Per tier, the filter thresholds of trizod/trizod.py filter_defaults."""
    # thresholds (Table T1 / threshold strip) from filter_defaults
    fd = cfg.filter_defaults(
        ["temperature-range", "ionic-strength-range", "pH-range", "peptide-length-range",
         "min-backbone-shift-types", "min-backbone-shift-positions",
         "min-backbone-shift-fraction", "max-noncanonical-fraction", "max-x-fraction",
         "max-offset", "physical-state-blacklist", "perturbing-cosolvents"]
    )  # fmt: skip

    def fmt(x):
        if math.isinf(x):
            return r"\ensuremath{\infty}" if x > 0 else r"\ensuremath{-\infty}"
        return str(int(x)) if x == int(x) else f"{x:g}"

    for t_ in TIERS:
        T = TCAP[t_]
        d = fd[t_]
        src_c = "trizod/trizod.py filter_defaults"
        tlo, thi = d["temperature-range"]
        R.add(
            f"thrTemperature{T}",
            "none" if math.isinf(tlo) else f"{fmt(tlo)}\\textendash{{}}{fmt(thi)}",
            f"{t_}: accepted temperature range (K)",
            src_c,
            "par",
        )
        plo, phi = d["pH-range"]
        R.add(
            f"thrPH{T}",
            "none" if math.isinf(plo) else f"{fmt(plo)}\\textendash{{}}{fmt(phi)}",
            f"{t_}: accepted pH range",
            src_c,
            "par",
        )
        R.add(
            f"thrIonicStrengthMax{T}",
            fmt(d["ionic-strength-range"][1]),
            f"{t_}: maximum ionic strength (M)",
            src_c,
            "par",
        )
        R.add(
            f"thrMinLength{T}",
            fmt(d["peptide-length-range"][0]),
            f"{t_}: minimum peptide length (residues) for scoring",
            src_c,
            "par",
        )
        R.add(
            f"thrMinShiftTypes{T}",
            fmt(d["min-backbone-shift-types"]),
            f"{t_}: minimum number of backbone shift types",
            src_c,
            "par",
        )
        R.add(
            f"thrMinShiftPositions{T}",
            fmt(d["min-backbone-shift-positions"]),
            f"{t_}: minimum number of residues with backbone shifts",
            src_c,
            "par",
        )
        R.add(
            f"thrMinShiftFraction{T}",
            fmt(d["min-backbone-shift-fraction"]),
            f"{t_}: minimum fraction of residues with backbone shifts",
            src_c,
            "par",
        )
        R.add(
            f"thrMaxNoncanonical{T}",
            fmt(d["max-noncanonical-fraction"]),
            f"{t_}: maximum non-canonical residue fraction",
            src_c,
            "par",
        )
        R.add(
            f"thrMaxXFraction{T}",
            fmt(d["max-x-fraction"]),
            f"{t_}: maximum fraction of X residues",
            src_c,
            "par",
        )
        R.add(
            f"thrMaxOffset{T}",
            fmt(d["max-offset"]),
            f"{t_}: max-offset (residual POTENCI/AIC offset, in units of the per-atom POTENCI RMSD sigma)",
            src_c,
            "par",
        )
        R.add(
            f"thrPhysStateDenied{T}",
            I(len(d["physical-state-blacklist"])),
            f"{t_}: number of denied physical-state values",
            src_c,
            "par",
        )
        R.add(
            f"thrCosolventTokens{T}",
            I(len(d["perturbing-cosolvents"])),
            f"{t_}: number of perturbing-cosolvent tokens",
            src_c,
            "par",
        )


def sec_test_sets(C):
    """The two test sets and the 2026-08-11 draw of the TriZOD test set."""
    df = C.df
    summ = json.loads((PATHS.testset / "build_test_set_summary.json").read_text())
    # The pin is resolved against one tier's pool (trizod/dataset/testset.py): the tolerant pool
    # from 2026-08 to the 2026-11-11 build, the STRICT pool from the 2026-11-17 build on. From
    # release 0.4.1 a pinned sequence outside that pool stops the build (the test set changes
    # only by a new version), so none is dropped.
    res_tier = summ.get("resolve_tier", "tolerant")
    R.add(
        "nTestTriZOD",
        I(len(C.test_tz)),
        f"chains in the final TriZOD test set (the pin resolved against the {res_tier} pool)",
        "MANIFEST.json test_sets; test/TriZOD_test_set.fasta",
        "abs",
    )
    # TriZOD test chains with a relative in a CheZOD-derived training set (clean subsets for
    # benchmarking CheZOD-trained predictors are the test chains with the flag false)
    tz = df[df.split == "test_trizod"]
    assert len(tz) == len(C.test_tz), (len(tz), len(C.test_tz))
    R.add(
        "nTestCheZODOneThreeTwoFiveOverlap",
        I(int((tz.chezod1325_overlap == True).sum())),  # noqa: E712 -- nullable bool
        "TriZOD test chains flagged chezod1325_overlap: a relative in CheZOD1325 (ODiNPred training)",
        "trizod_dataset.parquet chezod1325_overlap (split = test_trizod)",
        "r5",
    )
    R.add(
        "nTestCheZOD",
        I(len(C.test_cz)),
        "CheZOD117 proteins mapped to BMRB chains (test_chezod117)",
        "MANIFEST.json; test/CheZOD117_test_set.fasta",
        "abs",
    )
    # draw (2026-08-11, seed 42) from testset/_tmp
    tmp = PATHS.draw / "_tmp"
    allseq = read_fasta(tmp / "strict_plus_chezod.fasta")
    hdr = list(allseq)
    n_in = len(hdr)
    n_cz = sum(1 for h in hdr if h.upper().startswith("CHEZOD"))
    clu = pd.read_csv(
        tmp / "c30_cluster.tsv", sep="\t", header=None, names=["rep", "mem"]
    )
    is_cz = clu.mem.str.upper().str.startswith("CHEZOD")
    g = clu.assign(cz=is_cz).groupby("rep").cz.any()
    n_free = int((~g).sum())
    n_sampled_mem = len(read_fasta(tmp / "sampled_members.fasta"))
    tclu = pd.read_csv(
        PATHS.draw / "TriZOD_test_set_clu.tsv",
        sep="\t",
        header=None,
        names=["rep", "mem"],
    )
    sampled_clusters = clu[
        clu.mem.isin(set(read_fasta(tmp / "sampled_members.fasta")))
    ].rep.nunique()
    src2 = (
        rel(tmp)
        + " (strict_plus_chezod.fasta, c30_cluster.tsv, sampled_members.fasta); testset/TriZOD_test_set_clu.tsv"
    )
    R.add(
        "nDrawCheZODSeqs",
        I(n_cz),
        "test-set draw input: CheZOD sequences (CheZOD1325 + CheZOD117 + other)",
        src2 + " (header pattern)",
        "r5",
    )
    R.add(
        "nDrawStrictSeqs",
        I(n_in - n_cz),
        "test-set draw input: strict unique sequences",
        src2,
        "r5",
    )
    R.add(
        "nDrawClustersCheZODFree",
        I(n_free),
        "test-set draw: clusters without any CheZOD member",
        src2,
        "r5",
    )
    R.add(
        "nDrawClustersSampled",
        I(sampled_clusters),
        "test-set draw: CheZOD-free clusters sampled (25 %, seed 42)",
        src2,
        "r5",
    )
    R.add(
        "nDrawSampledMembers",
        I(n_sampled_mem),
        "test-set draw: member sequences of the sampled clusters",
        src2,
        "r5",
    )
    R.add(
        "nDrawFinalReps",
        I(tclu.rep.nunique()),
        "test-set draw: representatives at 50 % id / 80 % cov (the 2026-08-11 draw; the pinned "
        "TriZOD test set is resolved from it)",
        src2,
        "r5",
    )
    R.add(
        "pctDrawSampled",
        P(25, 0),
        "share of CheZOD-free clusters sampled for the TriZOD test set",
        "trizod/dataset/testset.py default",
        "par",
    )
    R.add(
        "seedTestDraw",
        "42",
        "random seed of the test-set draw",
        "trizod/dataset/testset.py default; facts sheet Q3",
        "par",
    )
    R.add(
        "dateTestDraw",
        S("2026-08-11"),
        "date of the pinned test-set draw",
        "testset/build_test_set.log mtime / facts sheet Q3",
        "par",
    )
    for name, ids in (("TriZOD", C.test_tz), ("CheZOD", C.test_cz)):
        yrs = df.entry_id[sel(C, ids)].map(C.year)
        R.add(
            f"yearMaxTest{name}",
            str(int(yrs.max())),
            f"{name} test set: latest submission year",
            "raw _Entry.Submission_date",
            "r5",
        )
    R.add(
        "nCheZODTestProteins",
        "117",
        "proteins in the published CheZOD117 test set",
        "Nielsen & Mulder 2016 (literature)",
        "lit",
    )


def residue_stats(recs) -> dict:
    """Residue- and chain-level statistics of one set (Supplementary Table T7). Zones of the
    scored residues at the paper's cuts: ordered G < G_ORD, ambiguous G_ORD <= G < G_DIS,
    disordered G >= G_DIS (the binary call), confidently disordered G >= G_CONF."""
    L = S_ = D = DC = O = A = Zlt8 = Zn = 0
    Gs, cf, lens = [], [], []
    for r in recs:
        g, z = r["g"], r["z"]
        m = ~np.isnan(g)
        L += len(g)
        lens.append(len(r["seq"]))
        S_ += int(m.sum())
        gs = g[m]
        D += int((gs >= G_DIS).sum())
        DC += int((gs >= G_CONF).sum())
        O += int((gs < G_ORD).sum())
        A += int(((gs >= G_ORD) & (gs < G_DIS)).sum())
        Gs.append(gs)
        zm = ~np.isnan(z)
        Zn += int(zm.sum())
        Zlt8 += int((z[zm] < Z_DIS).sum())
        if m.any():
            cf.append(float((gs >= G_DIS).mean()))
    G = np.concatenate(Gs)
    lens, cf = np.array(lens), np.array(cf)
    return {
        "chains": len(lens), "residues": L, "scored": S_, "pscored": 100 * S_ / L, "pdis": 100 * D / S_, "pconf": 100 * DC / S_,
        "pord": 100 * O / S_, "pamb": 100 * A / S_, "pz8": 100 * Zlt8 / Zn,
        "meanG": G.mean(), "medG": np.median(G), "nodis": int((cf == 0).sum()), "pnodis": 100 * (cf == 0).mean(), "most": int((cf > 0.5).sum()),
        "full": int((cf >= 0.9).sum()), "lmin": lens.min(), "l25": np.percentile(lens, 25), "lmed": np.median(lens), "lmean": lens.mean(),
        "l75": np.percentile(lens, 75), "lmax": lens.max(), "nonscored": len(lens) - len(cf),
    }  # fmt: skip


def release_recs(C, ids) -> list[dict]:
    """The released labels of chains ``ids`` (Parquet gscores / zscores: the record of each
    chain's label_tier_source), in the record layout of :func:`load_scores`."""
    d = C.df.set_index("id").loc[list(ids)]
    return [
        {"g": arr(g), "z": arr(z), "seq": q}
        for g, z, q in zip(d.gscores, d.zscores, d.sequence)
    ]


def sec_residues(C):
    """Residue- and chain-level statistics per set (Supplementary Table T7) and the range of
    the released k."""
    df = C.df
    sets = OrderedDict()
    for t_ in TIERS:
        sets[f"Scored{TCAP[t_]}"] = list(C.scores[t_].values())
    for t_ in TIERS:
        sets[f"Reps{TCAP[t_]}"] = [C.scores[t_][i] for i in C.reps[t_]]
    for t_ in ("unfiltered", "strict"):
        sets[f"Redundant{TCAP[t_]}"] = [
            C.scores[t_][i] for i in C.pool[t_] - C.reps[t_]
        ]
    # the test sets and the excluded chains carry the released labels (label_tier_source)
    sets["TestTriZOD"] = release_recs(C, C.test_tz)
    sets["TestCheZOD"] = release_recs(C, C.test_cz)
    sets["Excluded"] = release_recs(C, df.id[df.split == "excluded"])
    # sets with chain-level statistics (no residue at, mostly or fully above the cut; lengths)
    chain_sets = {"ScoredUnfiltered", "ScoredTolerant", "ScoredModerate", "ScoredStrict",
                  "RepsUnfiltered", "RepsStrict", "TestTriZOD", "TestCheZOD"}  # fmt: skip
    src = "scores/<tier>/scores.json labels of each tier; the released labels (Parquet) for the test and excluded sets; bundle FASTAs/cluster TSVs"

    C.resstats = {}
    for name, recs in sets.items():
        s = residue_stats(recs)
        C.resstats[name] = s
        sec = "t7"
        R.add(
            f"nChainsSet{name}",
            I(s["chains"]),
            f"chains in set {name}",
            src,
            sec,
        )
        R.add(
            f"nResScoredSet{name}",
            I(s["scored"]),
            f"scored residues (non-null G) in set {name}",
            src,
            sec,
        )
        R.add(
            f"pctResScoredSet{name}",
            P(s["pscored"]),
            f"share of residues scored in set {name}",
            src,
            sec,
        )
        sec_dis = (
            "r5"
            if name
            in (
                "TestTriZOD",
                "TestCheZOD",
                "RepsUnfiltered",
                "RepsStrict",
                "ScoredUnfiltered",
                "ScoredStrict",
            )
            else sec
        )
        R.add(
            f"pctDisordered{name}",
            P(s["pdis"]),
            f"share of scored residues with G >= {G_DIS_TXT} in set {name} (one decimal; checked via the Precise twin)",
            src,
            sec_dis,
        )
        R.add(
            f"pctDisorderedPrecise{name}",
            P(s["pdis"], 2),
            f"share of scored residues with G >= {G_DIS_TXT} in set {name} (two decimals)",
            src,
            sec,
        )
        # zone shares (two decimals, as the Precise twin): with pctDisorderedPrecise they
        # give ordered / ambiguous / disordered (sum 100 %) and the confidently disordered part
        R.add(
            f"pctOrdered{name}",
            P(s["pord"], 2),
            f"share of scored residues with G < {G_ORD_TXT} (ordered) in set {name}",
            src,
            sec,
        )
        R.add(
            f"pctAmbiguous{name}",
            P(s["pamb"], 2),
            f"share of scored residues with {G_ORD_TXT} <= G < {G_DIS_TXT} (ambiguous) in set {name}",
            src,
            sec,
        )
        # was pctGAboveHalf{name} (G > 0.5, an ad hoc cut) until 17 Nov 2026
        R.add(
            f"pctConfDisordered{name}",
            P(s["pconf"], 2),
            f"share of scored residues with G >= {G_CONF_TXT} (confidently disordered) in set {name}",
            src,
            sec,
        )
        R.add(
            f"pctZBelowEight{name}",
            P(s["pz8"], 2),
            f"share of scored residues with Z < 8 in set {name}",
            src,
            sec,
        )
        R.add(
            f"meanG{name}",
            F(s["meanG"], 3),
            f"mean per-residue G in set {name}",
            src,
            sec,
        )
        R.add(
            f"medianG{name}",
            F(s["medG"], 3),
            f"median per-residue G in set {name}",
            src,
            sec,
        )
        if name in chain_sets:
            R.add(
                f"nChainsNoDisorder{name}",
                I(s["nodis"]),
                f"chains with no residue at G >= {G_DIS_TXT} in set {name}",
                src,
                sec,
            )
            R.add(
                f"nChainsMostlyDisordered{name}",
                I(s["most"]),
                f"chains with > 50 % of scored residues at G >= {G_DIS_TXT} in set {name}",
                src,
                "r5" if name.startswith("Test") else sec,
            )
            R.add(
                f"nChainsFullyDisordered{name}",
                I(s["full"]),
                f"chains with >= 90 % of scored residues at G >= {G_DIS_TXT} in set {name}",
                src,
                sec,
            )
            R.add(
                f"lenMinSet{name}",
                I(s["lmin"]),
                f"minimum chain length in set {name}",
                src,
                sec,
            )
            R.add(
                f"lenQOneSet{name}",
                I(s["l25"]),
                f"25th-percentile chain length in set {name}",
                src,
                sec,
            )
            R.add(
                f"lenMedianSet{name}",
                F(s["lmed"], 1) if s["lmed"] % 1 else I(s["lmed"]),
                f"median chain length in set {name}",
                src,
                sec,
            )
            R.add(
                f"lenQThreeSet{name}",
                I(s["l75"]),
                f"75th-percentile chain length in set {name}",
                src,
                sec,
            )
            R.add(
                f"lenMaxSet{name}",
                I(s["lmax"]),
                f"maximum chain length in set {name}",
                src,
                sec,
            )
    assert C.resstats["ScoredUnfiltered"]["nonscored"] == 0
    # per-residue k
    ks = np.concatenate(
        [np.asarray(k, float)[np.asarray(m_, bool)] for k, m_ in zip(df.k, df["mask"])]
    )
    R.add(
        "kMinReleased",
        I(ks.min()),
        "minimum k of a scored residue",
        "Parquet k, mask",
        "r2",
    )
    R.add(
        "kMaxReleased",
        I(ks.max()),
        "maximum k of a scored residue",
        "Parquet k, mask",
        "r2",
    )


def sec_ubiquitin_samples(C):
    """The ubiquitin samples of entries 18610 and 18611 (a panel of the Supplementary
    figures, supp_figs_b.tex): the methanol share of 18611 and the sample pressure of both."""
    df = C.df
    # 18611: methanol concentration from the raw file
    f = PATHS.raw / "bmr18611" / "bmr18611_3.str"
    m = re.search(
        r"methanol\s.*?\s(\d+(?:\.\d+)?)\s+\.\s+\.\s+%", f.read_text(errors="ignore")
    )
    if m is None:
        raise SystemExit(f"{f}: no methanol row in _Sample_component")
    R.add(
        "pctMethanolEighteenSixEleven",
        P(float(m.group(1)), 0),
        "methanol concentration in the ubiquitin A-state sample of entry 18611",
        "raw bmr18611_3.str _Sample_component",
        "r2",
    )
    # the release's pressure (the pipeline's unit conversion) of every chain of both entries
    p_ = set(df.pressure_bar[df.entry_id.isin(["18610", "18611"])].round(3))
    if len(p_) != 1:
        raise SystemExit(
            f"entries 18610 and 18611: expected one sample pressure, got {p_}"
        )
    R.add(
        "pressureBarEighteenSixEleven",
        I(p_.pop()),
        "sample pressure (bar) of every chain of the ubiquitin entries 18610 and 18611",
        "Parquet pressure_bar",
        "r2",
    )


def sec_annotations(C):
    """Annotation counts the text quotes (bound, cosolvent, physical state, method subtype)."""
    df = C.df
    # the annotation counts the text quotes
    allc = sel(C, C.tier_ids["unfiltered"])
    for a, mask, d in (
        ("Bound", df.is_bound == True, "is_bound"),  # noqa: E712
        ("Cosolvent", df.cosolvent_evidence == True, "cosolvent_evidence"),  # noqa: E712
    ):
        R.add(
            f"nAnn{a}ScoredUnfiltered",
            I((mask & allc).sum()),
            f"chains with {d} in set ScoredUnfiltered",
            "Parquet annotation columns x tier IDs",
            "ann",
        )
    # physical_state
    R.add(
        "nPhysStateNull",
        I(df.physical_state.isna().sum()),
        "chains with physical_state = null",
        "Parquet physical_state",
        "ann",
    )
    n_null = int(df.exp_method_subtype.isna().sum())
    R.add(
        "nExpMethodSubtypeNull",
        I(n_null),
        "chains whose _Entry.Experimental_method_subtype is absent",
        "Parquet exp_method_subtype",
        "r4",
    )


def residual_offsets(C) -> pd.DataFrame:
    """Residual POTENCI/AIC offsets (sigma units) per release chain and atom, from the
    unfiltered run (max-offset = inf: nothing rejected). The Parquet's off_*_sigma columns
    hold the label_tier_source record, where an offset above the tier's max-offset is null,
    so the largest offsets would read as "no offset" there."""

    def run():
        U = C.scores["unfiltered"]
        cols = {a: [U[i]["off"][a] for i in C.df.id] for a in ATOMS}
        return pd.DataFrame(cols, index=C.df.index, dtype=float)

    return memo(C, "residual_offsets", run).copy()


def sec_offsets(C):
    """How often the residual POTENCI/AIC offset is non-zero and the LACS offsets are large."""
    df = C.df
    src = "Parquet lacs_off_*_ppm; residual offsets of scores/unfiltered/scores.json (max-offset = inf, nothing rejected)"
    res = residual_offsets(C)
    assert res.notna().all().all(), "the unfiltered run rejects no offset"
    anyp = (res != 0).any(axis=1).to_numpy()
    R.add(
        "pctPotenciNonzeroAny",
        P(100 * anyp.mean()),
        "share of chains with a non-zero residual POTENCI/AIC offset",
        src,
        "r2",
    )
    # per nucleus, as in the Fig. 2b side panel (LACS fits ONE 13C offset for CA and CB)
    assert (
        (df[lacs_off_ppm_col("CA")].abs() >= 0.5)
        == (df[lacs_off_ppm_col("CB")].abs() >= 0.5)
    ).all()
    for col, tag, d_ in (
        (lacs_off_ppm_col("CA"), "CaCb", "CA/CB (one shared 13C offset)"),
        (lacs_off_ppm_col("C"), "C", "carbonyl C"),
        (lacs_off_ppm_col("N"), "N", "15N"),
    ):
        hit = df[col].abs() >= 0.5
        R.add(
            f"pctLacsAtLeastHalfPpm{tag}",
            P(100 * hit.mean()),
            f"share of all scored chains with |LACS {d_} offset| >= 0.5 ppm",
            src + "; Fig. 2b side panel (scripts/figures/paper/fig2b_panav.py)",
            "r2",
        )
    # extremes
    big = df[df[lacs_off_ppm_col("CA")].abs() > 5]
    R.add(
        "nChainsLacsCAAboveFive",
        I(len(big)),
        "chains with |LACS CA offset| > 5 ppm",
        src,
        "r6",
    )
    # training reps with |LACS| > 5 ppm
    tr = df[df.split == "train"].copy()
    c13 = [lacs_off_ppm_col("C"), lacs_off_ppm_col("CA"), lacs_off_ppm_col("CB")]
    big13 = tr[(tr[c13].abs() > 5).any(axis=1)]
    bigN = tr[(tr[lacs_off_ppm_col("N")].abs() > 5) & ~(tr[c13].abs() > 5).any(axis=1)]
    R.add(
        "nRepsLacsAboveFive",
        I(len(big13) + len(bigN)),
        "training representatives with |LACS| > 5 ppm on 13C or 15N",
        "Parquet split = train",
        "r6",
    )


def sec_panav(C):
    """PANAV confirmation, matched to scored chains by (entry_id, st_id) exactly as Fig. 2b.

    Replaces the earlier entry-level preview (entries with one PANAV list, first scored chain),
    which differed by at most 0.012 in r. Uses the figure's own matching code."""
    f2b = paper("fig2b_panav")
    _pan, M, _st = panav_matched(C)
    src = (
        rel(PATHS.panav)
        + " x Parquet total_off_*_ppm, matched by (entry_id, st_id) with fig2b_panav.match_st "
        "(loop index -> _Assigned_chem_shift_list.ID cached in tmp/paper_figs/panav_loop_to_st_id.json, "
        "tied to the snapshot; PANAV placeholders for nuclei a list has no shift of masked)"
    )
    R.add(
        "nPanavListsMatched",
        I(len(M)),
        "PANAV shift lists matched to a scored chain by (entry_id, st_id)",
        src,
        "r2",
    )
    R.add(
        "panavWindowCarbonPpm",
        F(f2b.LIMS["CA"], 0),
        "half-width (ppm) of the Fig. 2b plotting window for 13C (CA, CB, C)",
        "scripts/figures/paper/fig2b_panav.py LIMS",
        "par",
    )
    R.add(
        "panavWindowNitrogenPpm",
        F(f2b.LIMS["N"], 0),
        "half-width (ppm) of the Fig. 2b plotting window for 15N",
        "scripts/figures/paper/fig2b_panav.py LIMS",
        "par",
    )
    for a in f2b.ATOMS:
        A = atom_tag(a)
        x = M[f"neg_panav_{a}"].to_numpy(float)
        y = M[f"trizod_total_{a}"].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        L = f2b.LIMS[a]
        win = m & (np.abs(x) <= L) & (np.abs(y) <= L)
        R.add(
            f"rPanavWindow{A}",
            F(f2b.pearson(x[win], y[win]), 2),
            f"same, lists inside the Fig. 2b window (|offset| <= {L:g} ppm on both axes)",
            src,
            "r2",
        )


def sec_shifts(C):
    """The shift companion table: counts, re-referenced values, MAD far-outlier flags and
    the side-chain transfer policy from its metadata."""
    cols = ["id", "is_backbone", "val_corrected_ppm", "is_far_outlier"]
    t = time.time()
    sh = pq.read_table(PATHS.shifts, columns=cols).to_pandas(
        strings_to_categorical=True
    )
    meta = parquet_metadata(PATHS.shifts)
    print(f"  loaded shifts in {time.time() - t:.0f} s", file=sys.stderr)
    src = "trizod_shifts.parquet"
    N = len(sh)
    bb = sh.is_backbone.to_numpy(dtype=bool)
    R.add(
        "nShifts",
        I(N),
        "assigned chemical shifts on canonical residues of all released chains",
        src,
        "abs",
    )
    R.add(
        "nShiftColumns",
        I(len(pq.read_schema(PATHS.shifts).names)),
        "columns of the shift companion table",
        src,
        "m11",
    )
    R.add(
        "nParquetColumns",
        I(C.n_cols),
        "columns of the main Parquet (one row per chain)",
        "trizod_dataset.parquet",
        "m11",
    )
    R.add(
        "nShiftsSidechain",
        I((~bb).sum()),
        "side-chain shifts",
        src,
        "m11",
    )
    ids = sh["id"]
    corr = sh.val_corrected_ppm.notna().to_numpy(dtype=bool)
    R.add(
        "nShiftsReReferenced",
        I(corr.sum()),
        "shifts carrying a re-referenced value (val_corrected_ppm)",
        src,
        "m11",
    )
    # MAD
    assessed = sh.is_far_outlier.notna().to_numpy(dtype=bool)
    flag = sh.is_far_outlier.fillna(False).astype(bool).to_numpy(dtype=bool)
    R.add(
        "nMadAssessed",
        I(assessed.sum()),
        "shifts assessed by the MAD far-outlier rule (C, CA, CB, N)",
        src,
        "m11",
    )
    R.add(
        "nMadFlagged",
        I(flag.sum()),
        "shifts flagged as far outliers",
        src,
        "m11",
    )
    R.add(
        "pctMadFlagged",
        P(100 * flag.sum() / assessed.sum(), 3),
        "share of assessed shifts flagged",
        src,
        "m11",
    )
    fids = set(ids[flag].astype(str))
    R.add(
        "nMadChainsFlagged",
        I(len(fids)),
        "released chains with at least one far-outlier flag",
        src,
        "m11",
    )
    # metadata-derived (documented in the Parquet itself)
    pol = meta.get("sidechain_transfer_policy", "")
    m1 = re.search(
        r"13C: beta = ([\d.]+) \[([\d.]+), ([\d.]+)\].*?RMSE ([\d.]+) -> ([\d.]+) ppm",
        pol,
    )
    m2 = re.search(r"1H: beta = ([\d.]+)", pol)
    m3 = re.search(r"15N: beta = ([\d.]+) \[([\d.]+), ([\d.]+)\], and ([\d.]+)", pol)
    if not (m1 and m2 and m3):
        raise SystemExit(
            f"{src}: sidechain_transfer_policy metadata not in the expected format"
        )
    msrc = src + " metadata sidechain_transfer_policy"
    R.add(
        "betaSidechainCarbon",
        m1.group(1),
        "side-chain transfer slope for 13C (offset applied when beta > 0.5)",
        msrc,
        "m11",
    )
    R.add(
        "rmseSidechainCarbonBefore",
        m1.group(4),
        "side-chain 13C RMSE before applying the offset (ppm)",
        msrc,
        "m11",
    )
    R.add(
        "rmseSidechainCarbonAfter",
        m1.group(5),
        "side-chain 13C RMSE after applying the offset (ppm)",
        msrc,
        "m11",
    )
    R.add(
        "betaSidechainProton",
        m2.group(1),
        "side-chain transfer slope for 1H (left raw)",
        msrc,
        "m11",
    )
    R.add(
        "betaSidechainNitrogen",
        m3.group(1),
        "side-chain transfer slope for 15N (left raw)",
        msrc,
        "m11",
    )
    R.add(
        "betaSidechainNitrogenIV",
        m3.group(4),
        "15N slope after instrumental-variable disattenuation against PANAV",
        msrc,
        "m11",
    )
    rule = meta.get("far_outlier_rule", "")
    m = re.search(
        r"1\.4826 x MAD.*?\bC: (\d+), CA: \1, N: \1, CB: (\d+)",
        rule,
    )
    if m is None:
        raise SystemExit(f"{src}: far_outlier_rule metadata not in the expected format")
    R.add(
        "madKBackbone",
        m.group(1),
        "MAD far-outlier threshold |mad_z| for C, CA and N (units of 1.4826 x MAD)",
        src + " metadata far_outlier_rule",
        "par",
    )
    R.add(
        "madKCb",
        m.group(2),
        "MAD far-outlier threshold |mad_z| for CB (units of 1.4826 x MAD)",
        src + " metadata",
        "par",
    )
    del sh


# ---------------------------------------------------------------- replicate analyses
KBIN = {
    "0": "Zero",
    "1–3": "OneToThree",
    "4–6": "FourToSix",
    "7–9": "SevenToNine",
    "≥10": "TenPlus",
}


def kpairs(C) -> pd.DataFrame:
    """``fig2a_kpaired.residue_pairs``: the residue pairs of the within-residue shift-count
    test (Fig. 3b), once per run."""
    f2a = paper("fig2a_kpaired")
    return memo(C, "kpaired", lambda: f2a.residue_pairs(f2a.PARQUET)).copy()


def sec_replicates(C):
    """Within-residue shift-count test (Fig. 2a pairs) and the Z of ordered pool residues
    at high k."""
    df = C.df
    # ---- within-residue dk test (Fig. 3b): the figure's own pairs
    KP = kpairs(C)
    srcK = ("Parquet via scripts/figures/paper/fig2a_kpaired.py residue_pairs: same residue in two non-bound "
            "identical-sequence chains from different entries, <= 30 pairs per sequence, seed 0, identical-data "
            f"re-depositions dropped; ordered: replicate-consensus G < {G_ORD_TXT}, disordered: G >= {G_CONF_TXT}")  # fmt: skip
    R.add(
        "nKPairsResidue",
        I(len(KP)),
        "residue pairs in the within-residue shift-count test",
        srcK,
        "r2",
    )
    o = (
        KP[KP.state == "ordered"]
        .groupby("dkbin", observed=True)
        .agg(dZ=("dZ", "median"), dG=("dG", "median"))
    )
    for b_ in o.index:
        B = KBIN[b_]
        R.add(
            f"kpairDZOrdered{B}",
            F(o.loc[b_, "dZ"], 2),
            f"median dZ (higher-k minus lower-k), ordered consensus, dk bin {B}",
            srcK,
            "r2",
        )
        R.add(
            f"kpairDGOrdered{B}",
            F(o.loc[b_, "dG"], 3),
            f"median dG, ordered consensus, dk bin {B}",
            srcK,
            "r2",
        )
    # Fig. 3a since 10 Dec 2026 (results-story redesign): both scores on one axis, each as a
    # percentage of its own gap between ordered and confidently disordered residues
    f2a = paper("fig2a_kpaired")
    gap = f2a.gaps(KP)
    srcP = f"{srcK}; fig2a_kpaired.gaps / pct_of_gap (Fig. 3a axis)"
    R.add("kpairGapZ", F(gap["Z"], 2), "Z gap: median Z of ordered minus confidently disordered residue pairs (pair mean at each residue; the 100 % of Fig. 3a)", srcP, "r2")  # fmt: skip
    R.add("kpairGapG", F(gap["G"], 3), "G gap: median G of confidently disordered minus ordered residue pairs (the 100 % of Fig. 3a)", srcP, "r2")  # fmt: skip
    pct = f2a.pct_of_gap(f2a.summarise(KP), gap)
    pct = pct[pct.state == "ordered"].set_index("dk_bin")
    for b_ in o.index:
        B, row = KBIN[b_], pct.loc[b_]
        for unit in ("Z", "G"):
            R.add(f"kpairPct{unit}Ordered{B}", F(row[f"d{unit}_median_pct"], 0), f"median d{unit} as % of the {unit} gap, ordered consensus, dk bin {B} (Fig. 3a)", srcP, "r2")  # fmt: skip
            R.add(f"kpairPct{unit}Ordered{B}Lo", F(row[f"d{unit}_q1_pct"], 0), "first quartile of that percentage (Fig. 3a bar)", srcP, "r2")  # fmt: skip
            R.add(f"kpairPct{unit}Ordered{B}Hi", F(row[f"d{unit}_q3_pct"], 0), "third quartile of that percentage (Fig. 3a bar)", srcP, "r2")  # fmt: skip
    # consensus split of the within-residue pairs (Fig. 2a legend: intermediate pairs not plotted)
    R.add(
        "nKPairsOrderedAll",
        I(int((KP.state == "ordered").sum())),
        f"residue pairs with ordered replicate consensus (G < {G_ORD_TXT}), all dk bins (plotted in Fig. 2a)",
        srcK,
        "r2",
    )
    R.add(
        "nKPairsDisorderedAll",
        I(int((KP.state == "disordered").sum())),
        f"residue pairs with disordered replicate consensus (G >= {G_CONF_TXT}), all dk bins (plotted in Fig. 2a)",
        srcK,
        "r2",
    )

    # ---- Z of ordered pool residues at high k (supp_s2_gscore_theory's sigma calibration)
    pool = df[df.pool_tier.notna()]
    gg = np.concatenate([arr(g) for g in pool.gscores])
    zz = np.concatenate([arr(z) for z in pool.zscores])
    kk = np.concatenate([arr(k) for k in pool.k])
    ok = ~np.isnan(gg) & ~np.isnan(zz)
    T_ = pd.DataFrame(
        {"g": gg[ok], "z": zz[ok], "kb": pd.cut(kk[ok], [0, 6, 9, 12, 15, 18, 21])}
    )
    o = T_[T_.g < G_ORD].groupby("kb", observed=True).z.median()
    R.add(
        "zOrderedHighK",
        F(o.iloc[-1], 2),
        "median Z of ordered residues with k 19-21, pool residues",
        "Parquet gscores, zscores, k (released labels) of the chains in a training pool (pool_tier set)",
        "r2",
    )


def case_members(rows) -> pd.DataFrame:
    """Hits of a case search (``search_rows``) that are case-cluster members: identity and
    query and target coverage of Supplementary Fig. S8 (supp_s8_replicate_gallery)."""
    s8 = paper("supp_s8_replicate_gallery")
    H = pd.DataFrame(
        rows, columns=["q", "t", "fid", "qcov", "tcov", "e", "aln", "ql", "tl"]
    )
    return H[(H.fid >= s8.MIN_FIDENT) & (H.qcov >= s8.MIN_COV) & (H.tcov >= s8.MIN_COV)]


def case_cut_text() -> str:
    """The case-cluster cut as the sources state it (">= 80 % id, >= 90 % ...")."""
    s8 = paper("supp_s8_replicate_gallery")
    return (
        f">= {100 * s8.MIN_FIDENT:.0f} % id, >= {100 * s8.MIN_COV:.0f} % query and "
        "target coverage"
    )


def sec_ubiquitin(C):
    """Ubiquitin chains of Fig. 2a (native, non-bound; core strip per median-k class) and
    the case-study clusters of Supplementary Fig. S8."""
    df = C.df
    f2a = paper("fig1a_ubiquitin")
    u = df[df.sequence == f2a.UBQ].copy()
    R.add(
        "nUbqEntries",
        I(u.entry_id.nunique()),
        "BMRB entries behind them",
        "Parquet",
        "abs",
    )
    nb = u[~u.is_bound]
    R.add(
        "nUbqNonBoundChains",
        I(len(nb)),
        "non-bound ubiquitin chains (plotted in Fig. 1a)",
        "Parquet",
        "r2",
    )
    R.add(
        "nUbqNonBoundEntries",
        I(nb.entry_id.nunique()),
        "entries behind the non-bound ubiquitin chains",
        "Parquet",
        "r2",
    )
    # Fig. 2a chain set (11 Nov 2026): the native non-bound chains, selected by annotation in
    # scripts/figures/paper/fig1a_ubiquitin.py (select_chains, NATIVE_RULE) and imported from
    # there, so the macros and the figure's coloured chains and core strip are one chain set.
    # (Until 11 Nov the macros used the writing plan's mean G < 0.5 selection, which kept the
    # three 2,500 bar chains.)
    ub = ubq_chains(C)
    nat = ub[ub.native].reset_index(drop=True)
    src = (
        "Parquet + raw NMR-STAR sample components, pressure and physical state; "
        "scripts/figures/paper/fig1a_ubiquitin.py select_chains (native: "
        + f2a.NATIVE_RULE
        + "), core_summary, spearman_core (Fig. 2a)"
    )
    _rz, _rg, _ = f2a.spearman_core(nat)  # not quoted; the source label names it
    R.add(
        "nUbqTeaserChains",
        I(len(nat)),
        "native non-bound ubiquitin chains (no denaturant or alcohol, below 400 bar, native "
        "physical state, not solid state, no membrane mimetic): the chains coloured in Fig. 2a "
        "and summarised in its core strip",
        src,
        "r2",
    )
    # core strip of Fig. 2a: per median-k class (<= 6 / 7-15 / 16-21), the median of all
    # core residues (2-71) and tail residues (73-75) of the native chains in that class
    cs = f2a.core_summary(ub, ub.native.to_numpy()).set_index("k_class")
    for kc, cl in zip(f2a.sp.K_CLASSES, ("KLow", "KMid", "KHigh")):
        rr_ = cs.loc[kc]  # (not S: S() is the string formatter)
        R.add(
            f"nUbqClass{cl}",
            I(rr_.n_chains),
            f"native non-bound ubiquitin chains (Fig. 2a) in median-k class {kc}",
            src,
            "r2",
        )
        R.add(
            f"zUbqCore{cl}",
            F(rr_.core_z_median, 2),
            f"median Z over core residues 2-71 of the native chains in median-k class {kc} "
            "(Fig. 2a core strip, bar)",
            src,
            "r2",
        )
        R.add(
            f"gUbqCore{cl}",
            F(rr_.core_g_median, 3),
            f"median G over core residues 2-71 of the native chains in median-k class {kc} "
            "(Fig. 2a core strip, bar)",
            src,
            "r2",
        )
    # case-study clusters (S8): prion / cytochrome c / alpha-synuclein, searched with the
    # options of Supplementary Fig. S8 (supp_s8_replicate_gallery.CASE_SEARCH)
    cases = {"Prion": "16616_1_1_1", "CytC": "25640_1_1_1", "ASyn": "6968_1_1_1"}
    seqs = df.set_index("id").sequence
    hits = mmseqs_search(
        "cases",
        [(k, seqs[v]) for k, v in cases.items()],
        list(zip(df.id, df.sequence)),
        list(paper("supp_s8_replicate_gallery").CASE_SEARCH),
        C.refresh,
    )
    H = case_members(hits)
    srcm = f"mmseqs easy-search of the case sequence vs all {len(df):,} chains of the {REL} release, {case_cut_text()}"
    for k_, cid in cases.items():
        mem = df[df.id.isin(set(H[H.q == k_].t))]
        R.add(
            f"nCase{k_}Chains",
            I(len(mem)),
            f"chains in the {k_} case-study cluster (seed {cid})",
            srcm,
            "r6",
        )
        if k_ == "CytC":
            R.add(
                "nCaseCytCBound",
                I(mem.is_bound.sum()),
                "cytochrome-c cluster chains that are bound (heme)",
                srcm + " x is_bound",
                "r6",
            )
        else:
            R.add(
                f"nCase{k_}Entries",
                I(mem.entry_id.nunique()),
                f"entries in the {k_} case-study cluster",
                srcm,
                "r6",
            )


def sec_failures(C):
    """Chains with G = 0 at every scored residue."""
    df = C.df
    # all-zero-G chains
    z = df[df.meanG == 0]
    sc = Counter(z.split)
    src = "Parquet gscores, split (port of trust_first/gzero.py)"
    R.add(
        "nAllZeroG",
        I(len(z)),
        "chains with G = 0 at every scored residue",
        src,
        "r6",
    )
    R.add(
        "nAllZeroGTrain",
        I(sc.get("train", 0)),
        "of them training representatives",
        src,
        "r6",
    )


def chezod_run_info(d: Path) -> dict:
    """``RUN_INFO.json`` of the CheZOD run folder ``d``: the parent's record, updated by the
    folder's own (``scripts/validation/reproduce_chezod.py`` writes the folder's)."""
    info = {}
    for f in (Path(d).parent / "RUN_INFO.json", Path(d) / "RUN_INFO.json"):
        if f.is_file():
            info.update(json.loads(f.read_text()))
    return info


def chezod_release_run(run: Path) -> bool:
    """True when the current (release) scoring code wrote the LACS-off run ``run``.

    ``reproduce_chezod.py --score`` stamps ``RUN_INFO.json`` next to the scores it wrote
    (``record_run_info``): ``provenance.scoring_cache_version()`` (scoring, LACS, POTENCI),
    ``bmrb_parser_version()`` (the parser reads the sample conditions) and the SHA-256 of
    ``run`` (``potenci_only_sha256``). Both versions must be the current code's and the hash
    that of ``run``, so a scores file replaced after the stamp does not count. A run that
    records none of them (the 2026-11-28 run) does not count either: a record field such as
    ``temperature_placeholder`` says nothing about later changes."""
    from trizod import provenance as pv

    run = Path(run)
    info = chezod_run_info(run.parent)
    return (
        info.get("scoring_cache_version") == pv.scoring_cache_version()
        and info.get("bmrb_parser_version") == pv.bmrb_parser_version()
        and run.is_file()
        and info.get("potenci_only_sha256") == pv.file_sha256(run)
    )


def chezod_run() -> tuple[str, str, str]:
    """``(status, folder, note)`` of the CheZOD reproduction run (``PATHS.chezod_ver``).

    STABLE when the release scoring code wrote its ``trizod_potenci_only.json``
    (:func:`chezod_release_run`), else PREVIEW. ``folder`` is the run folder (relative to the
    checkout that holds ``data/`` when it lies there); ``note`` names the mode, the code, the
    run date and commit (:func:`chezod_run_info`) and the BMRB snapshot
    that its ``subset/`` links point to. ``summary.json`` and ``per_entry.csv`` of the folder
    are ``scripts/validation/verify_chezod_parsing.py`` on the released labels, written with
    the run."""
    d = PATHS.chezod_ver
    release = chezod_release_run(d / "trizod_potenci_only.json")
    if not release:
        print(
            f"NOTE: {d} was not scored by the current scoring code (RUN_INFO.json "
            "scoring_cache_version / bmrb_parser_version / potenci_only_sha256, written "
            "by reproduce_chezod.py --score): its macros are PREVIEW",
            file=sys.stderr,
        )
    info = chezod_run_info(d)
    links = sorted((d / "subset").glob("bmr*")) if (d / "subset").is_dir() else []
    snap = (
        Path(os.readlink(links[0])).parent.name
        if links and links[0].is_symlink()
        else None
    )
    bits = ["LACS off", "release scoring code" if release else "other scoring code"]
    if info.get("date"):
        commit = info.get("code", {}).get("commit", "")
        bits.append(f"run {info['date']}" + (f" at {commit[:7]}" if commit else ""))
    if snap:
        bits.append(f"BMRB {snap}")
    folder = rel(d).removeprefix(str(cfg.CHECKOUT) + "/")
    return (STABLE if release else PREVIEW), folder, "; ".join(bits)


def call_agreement(cz_all: dict, tz_all: dict) -> tuple[int, int]:
    """``(same, total)``: of the ``total`` residues that CheZOD1325 and TriZOD both score
    (best-aligned record per entry, ``trizod.figures.chezod.co_scored``), the ``same`` ones with
    the same order/disorder call at Z = Z_DIS."""
    from trizod.figures import chezod as tzc

    same = total = 0
    for eid, cz in cz_all.items():
        found = tzc.co_scored(cz, tz_all.get(eid, []))
        if found is None:
            continue
        _, _, cz_z, tz_z = found
        total += len(cz_z)
        same += sum((c < Z_DIS) == (t < Z_DIS) for c, t in zip(cz_z, tz_z))
    return same, total


def sec_chezod(C):
    """CheZOD1325 reproduction: the LACS-off run (STABLE only when the release code scored
    it) and the released labels, against the published CheZOD Z-scores."""
    rs = json.loads((PATHS.chezod_ver / "reproduce_summary.json").read_text())
    sm = json.loads((PATHS.chezod_ver / "summary.json").read_text())
    # The LACS-off run (PATHS.chezod_ver): STABLE when the release scoring code wrote it
    st_run, run_dir, run_note = chezod_run()
    src = f"{run_dir}/reproduce_summary.json ({run_note})"
    # summary.json / per_entry.csv: verify_chezod_parsing.py on the released labels
    src_sum = (
        f"{run_dir}/summary.json (verify_chezod_parsing.py on the {REL} released labels, "
        f"written with the run: {run_note})"
    )
    po = rs["potenci_only_reproduction"]
    # Released mode (both): recomputed from the 2026-10 released labels with the S17 / Fig. 2c
    # code. The reproduce_summary.json contrast (0.389) came from a since-overwritten pre-build
    # scores.json and is not reproducible.
    s17 = paper("supp_s17_chezod_reproduction")
    # prose and artwork read one run: style_paper.CHEZOD_VER is the same Build.chezod_ver
    run_po = PATHS.chezod_ver / "trizod_potenci_only.json"
    assert s17.PO.resolve() == run_po.resolve(), (
        f"Supplementary Fig. 17 reads {s17.PO}, make_numbers {run_po}: set "
        "TRIZOD_CHEZOD_VER (or the same --root and TRIZOD_DATA_ROOT)"
    )
    d_bo = chezod_per_entry(C, "both")
    bo = {
        "n": int(len(d_bo)),
        "mae_median": float(d_bo.mae.median()),
        "mae_q3": float(d_bo.mae.quantile(0.75)),
        "mae_p95": float(np.percentile(d_bo.mae, 95)),
        "consistent_frac": float((d_bo.category != "genuine").mean()),
        "categories": {c: int((d_bo.category == c).sum()) for c in s17.CATS},
    }
    srcb = (
        rel(s17.BOTH)
        + f" ({REL} released labels, rereference-mode both) vs CheZOD1325; per-entry alignment "
        "and categories of trizod.figures.chezod via scripts/figures/paper/supp_s17_chezod_reproduction.py"
    )
    R.add(
        "nCheZODReproducedBoth",
        I(bo["n"]),
        f"CheZOD1325 entries scored and aligned in the released mode ({REL} labels)",
        srcb,
        "r3",
    )
    R.add(
        "nCheZODBMRBIDs",
        I(sm["chezod_entries"]),
        "CheZOD1325 BMRB IDs",
        src_sum,
        "r3",
    )
    R.add(
        "nCheZODReproduced",
        I(po["n"]),
        "CheZOD1325 entries scored by TriZOD in the reproduction",
        src,
        "r3",
        status=st_run,
    )
    R.add(
        "listCheZODNotScored",
        S(", ".join(sm["not_scored_by_trizod"])),
        "CheZOD1325 entries TriZOD does not score",
        src_sum,
        "r3",
        status=st_run,
    )
    R.add(
        "maeCheZODPotenciOnly",
        F(po["mae_median"], 3),
        "median per-entry mean absolute error vs published CheZOD Z-scores, re-referencing disabled (potenci-only)",
        src,
        "r3",
        status=st_run,
    )
    # Order/disorder call agreement at Z = 8 on the residues both score, in the LACS-off run
    # (TRIZOD_CHEZOD_RUN overrides the run file). Was a hand edit in numbers.tex (13 Nov) until
    # 16 Nov.
    run = Path(os.environ.get("TRIZOD_CHEZOD_RUN") or run_po)
    st_call = STABLE if chezod_release_run(run) else PREVIEW
    from trizod.figures import chezod as tzc

    cz_all, tz_all = tzc.load_chezod(PATHS.cz1325), tzc.load_trizod(run)
    same, total = call_agreement(cz_all, tz_all)
    R.add(
        "pctCheZODCallAgree",
        P(100 * same / total),
        f"residues with the same order/disorder call at Z = {Z_DIS:g} (Z < {Z_DIS:g} disordered), LACS off "
        f"({total:,} residues scored by both)",
        (
            f"{run_dir}/trizod_potenci_only.json ({run_note})"
            if run.resolve() == run_po.resolve()
            else rel(run)
        )
        + " vs CheZOD1325 (best-aligned record per entry, trizod.figures.chezod.best)",
        "r3",
        status=st_call,
    )
    R.add(
        "maeCheZODPotenciOnlyShort",
        F(po["mae_median"], 2),
        "same, two decimals (abstract)",
        src,
        "abs",
        status=st_run,
    )
    R.add(
        "maeQThreeCheZODPotenciOnly",
        F(po["mae_q3"], 3),
        "third quartile of that error (potenci-only)",
        src,
        "r3",
        status=st_run,
    )
    R.add(
        "maePNinetyFiveCheZODPotenciOnly",
        F(po["mae_p95"], 2),
        "95th percentile of that error (potenci-only)",
        src,
        "r3",
        status=st_run,
    )
    R.add(
        "pctCheZODConsistentPotenciOnly",
        P(100 * po["consistent_frac"]),
        "share of entries consistent with CheZOD (potenci-only)",
        src,
        "r3",
        status=st_run,
    )
    R.add(
        "maeCheZODBoth",
        F(bo["mae_median"], 3),
        f"median per-entry mean absolute error in the released mode (both: LACS + POTENCI/AIC; {REL} labels)",
        srcb,
        "r3",
    )
    R.add(
        "maeCheZODBothShort",
        F(bo["mae_median"], 2),
        "same, two decimals",
        srcb,
        "r3",
    )
    R.add(
        "maeQThreeCheZODBoth",
        F(bo["mae_q3"], 3),
        "third quartile, released mode",
        srcb,
        "r3",
    )
    R.add(
        "maePNinetyFiveCheZODBoth",
        F(bo["mae_p95"], 3),
        "95th percentile, released mode",
        srcb,
        "r3",
    )
    R.add(
        "pctCheZODConsistentBoth",
        P(100 * bo["consistent_frac"]),
        "share of consistent entries, released mode",
        srcb,
        "r3",
    )
    for k_, name in (
        ("agree", "Agree"),
        ("genuine", "Genuine"),
        ("offset_shift", "OffsetShift"),
        ("low_variance", "LowVariance"),
    ):
        R.add(
            f"nCheZODOutcome{name}PotenciOnly",
            I(po["categories"][k_]),
            f"reproduction outcome '{k_}' (potenci-only)",
            src,
            "r3",
            status=st_run,
        )
        R.add(
            f"nCheZODOutcome{name}Both",
            I(bo["categories"][k_]),
            f"reproduction outcome '{k_}' (released mode, {REL} labels)",
            srcb,
            "r3",
        )
    s2 = src_sum
    R.add(
        "nCheZODLengthMismatch",
        I(sm["sequence_match"]["len_mismatch"]),
        "entries whose sequence length differs (tag trimming)",
        s2,
        "r3",
        status=st_run,
    )
    # Entries within 0.1 / 0.01 Z of CheZOD at every compared residue, computed from the run.
    # Same definition as the "legacy verdict" of
    # scripts/validation/chezod_faithful_measure.py: best sequence-aligned record per entry
    # (trizod.figures.chezod.best), residues both score, >= 5 of them, max |dZ| <= atol.
    f2c = paper("fig2c_chezod")
    res_po = f2c.per_entry(
        tzc.load_chezod(PATHS.cz1325),
        tzc.load_trizod(run_po),
    )
    mx_po = np.array([v[1] for v in res_po.values()])
    src_w = (
        f"{run_dir}/trizod_potenci_only.json ({run_note}) vs CheZOD1325; max per-residue |dZ| "
        "of scripts/figures/paper/fig2c_chezod.per_entry (the legacy atol verdict of "
        "scripts/validation/chezod_faithful_measure.py)"
    )
    R.add(
        "nCheZODWithinTenthAll",
        I((mx_po <= 0.1).sum()),
        "entries within 0.1 Z of CheZOD at every compared residue (potenci-only)",
        src_w,
        "r3",
        status=st_run,
    )
    R.add(
        "nCheZODWithinHundredthAll",
        I((mx_po <= 0.01).sum()),
        "entries within 0.01 Z at every compared residue (potenci-only)",
        src_w,
        "r3",
        status=st_run,
    )
    R.add(
        "listCheZODCarbonylSkip",
        S("15506, 15274, 15719"),
        "entries where CheZOD skipped carbonyl shifts (largest genuine discrepancies)",
        src + " genuine list",
        "r3",
        status=st_run,
    )
    gen = {g["bmrb_id"] for g in rs["genuine"]}
    assert {"15506", "15274", "15719"} <= gen


def read_chezod1325(d: Path) -> tuple[list[tuple[str, str]], int]:
    """``(records, n_residues)`` of the CheZOD1325 folder ``d``: ``(id, sequence)`` per line
    of allseqs1325.txt (ids made unique by the line index) and the residues with a published
    Z in allscores1325newest.txt (999 marks a missing one)."""
    cz = []
    with open(d / "allseqs1325.txt") as fh:
        for line in fh:
            f = line.split()
            if len(f) >= 2:
                cz.append((f"cz{f[0]}_{len(cz)}", f[1]))
    n_cz_res = 0
    with open(d / "allscores1325newest.txt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("["):
                vals = [float(x) for x in line.strip("[]").split(",") if x.strip()]
                n_cz_res += sum(1 for v in vals if v != 999)
    return cz, n_cz_res


def sec_clusters_and_leakage(C):
    """CheZOD1325 scale, sequence clusters of TriZOD and CheZOD1325, and the test chains
    near a training representative (Fig. 3c1)."""
    df = C.df
    # CheZOD1325 from allseqs1325.txt and residue count from allscores
    cz, n_cz_res = read_chezod1325(PATHS.cz1325)
    R.add(
        "nCheZODFullProteins",
        I(len(cz)),
        "proteins in CheZOD1325",
        rel(PATHS.cz1325 / "allseqs1325.txt") + "; Dass et al. 2020",
        "abs",
    )
    R.add(
        "nCheZODFullResidues",
        I(n_cz_res),
        "scored residues in CheZOD1325 (non-missing published Z)",
        rel(PATHS.cz1325 / "allscores1325newest.txt"),
        "r1",
    )
    nb_seqs = sorted(set(df.sequence[(df.is_bound == False) & (df.length >= 20)]))  # noqa: E712
    all_seqs = sorted(set(df.sequence))
    cc = mmseqs_cluster_count("chezod1325", cz, C.refresh)
    ca = mmseqs_cluster_count(
        "trizod_all", [(f"s{i}", s) for i, s in enumerate(all_seqs)], C.refresh
    )
    cn = mmseqs_cluster_count(
        "trizod_nonbound20",
        [(f"s{i}", s) for i, s in enumerate(nb_seqs)],
        C.refresh,
    )
    srcc = (
        f"mmseqs {cc['mmseqs']} "  # noqa: ISC003 -- the rest is a str.format template
        + "{cmd}; cached in --work-dir (single-threaded: multi-threaded clustering varies by a few clusters between runs)"
    )
    R.add(
        "nClustersCheZODFull",
        I(cc["n_clusters"]),
        "CheZOD1325 sequence clusters at 50 % id / 80 % cov",
        srcc.format(cmd=cc["cmd"]),
        "r1",
    )
    R.add(
        "nSeqsTriZODNonBoundTwenty",
        I(cn["n_seqs"]),
        "distinct non-bound scored sequences >= 20 aa (like-for-like scope)",
        "Parquet (all scored chains, is_bound False, length >= 20; placeholder and "
        "curated-excluded chains included, unlike final_dataset global_unique_sequences)",
        "r1",
    )
    R.add(
        "nClustersTriZODAll",
        I(ca["n_clusters"]),
        "clusters over all distinct scored sequences",
        srcc.format(cmd=ca["cmd"]),
        "r1",
    )
    R.add(
        "nClustersTriZODNonBound",
        I(cn["n_clusters"]),
        "clusters over non-bound sequences >= 20 aa (like-for-like)",
        srcc.format(cmd=cn["cmd"]),
        "r1",
    )
    ncn, ncc = cn["n_clusters"], cc["n_clusters"]
    R.add(
        "ratioClustersLikeForLikeVsCheZOD",
        F(ncn / ncc, 1),
        "like-for-like cluster ratio ('five times as many sequence clusters')",
        "derived",
        "abs",
    )
    test_recs = [(k, v) for k, v in C.test_tz.items()] + [
        (k, v) for k, v in C.test_cz.items()
    ]
    # --- test chains near a training representative, with the build's COMMON alignment
    # block (Fig. 3c1): fig3c_split.py searches with --alignment-mode 3 --mask 0
    # --comp-bias-corr 0, one search per tier
    f3c = paper("fig3c_split")
    args_c = list(f3c.MMSEQS_ARGS)
    srcc3 = (
        f"mmseqs easy-search {' '.join(args_c)} of the {len(test_recs)} test chains vs "
        "train/<tier>/train_<tier>_best.fasta, one search per tier (as scripts/figures/paper/fig3c_split.py)"
    )
    HC = []
    for t_ in TIERS:
        tgt = read_fasta(PATHS.bundle / "train" / t_ / f"train_{t_}_best.fasta")
        for h in mmseqs_search(
            f"leak_common_{t_}", test_recs, list(tgt.items()), args_c, C.refresh
        ):
            HC.append([*h, t_])
    HC = pd.DataFrame(
        HC,
        columns=["q", "t", "fid", "qcov", "tcov", "e", "aln", "ql", "tl", "tier"],
    )
    HC["set"] = np.where(HC.q.isin(set(C.test_tz)), "TriZOD", "CheZOD")
    crit_c = {
        "TestCov": (HC.fid >= 0.3) & (HC.qcov >= 0.8),
        "Bidir": (HC.fid >= 0.3) & (HC.qcov >= 0.8) & (HC.tcov >= 0.8),
        "FiftyHalf": (HC.fid >= 0.5) & (HC.qcov >= 0.5),
        "NinetyHalf": (HC.fid >= 0.9) & (HC.qcov >= 0.5),
    }
    dcrit = {
        "TestCov": "identity >= 30 % over >= 80 % of the TEST chain",
        "Bidir": "identity >= 30 % over >= 80 % of BOTH sequences",
        "FiftyHalf": "identity >= 50 % over >= 50 % of the test chain",
        "NinetyHalf": "identity >= 90 % over >= 50 % of the test chain",
    }
    for tag, cm in crit_c.items():
        for t_ in TIERS:
            own = HC[cm & (HC.tier == t_)]
            for nm in ("TriZOD", "CheZOD"):
                R.add(
                    f"nLeak{tag}Common{nm}{TCAP[t_]}",
                    I(own[own.set == nm].q.nunique()),
                    f"{nm} test chains with a {t_} training representative at {dcrit[tag]}, "
                    "build COMMON alignment block (Fig. 3c1; one best alignment per pair and no "
                    "bit floor: not the release's leakage criterion, so not 0 by construction)",
                    srcc3,
                    "r5",
                )


def s10_preds(C) -> dict:
    """``supp_s10_baselines.predictions``: per training tier, model and test set, the
    (label, prediction) of every test chain (read-only; shared by two sections)."""
    s10 = paper("supp_s10_baselines")
    return memo(C, "s10_predictions", lambda: s10.predictions(s10_frame(C)))


def sec_baselines(C):
    """The per-amino-acid mean and one-hot ridge baselines on both test sets, per training
    tier (Supplementary Fig. S10 predictions)."""
    from scipy.stats import rankdata, spearmanr

    s10 = paper("supp_s10_baselines")

    def per_chain(chains):
        """Supplementary Note N2 protocol: per chain, Spearman rho where G takes more than one
        value and AUC at the binary cut (G >= G_DIS) where both classes occur; medians over
        those chains (no minimum chain length, unlike supp_s10_baselines.metrics)."""
        rho, au = [], []
        for yy, pp in chains:
            if np.unique(yy).size > 1:
                rho.append(spearmanr(yy, pp).statistic)
            pos = yy >= G_DIS
            if 0 < pos.sum() < pos.size:
                r_ = rankdata(pp)
                n1, n0 = pos.sum(), (~pos).sum()
                au.append((r_[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        rho, au = np.array(rho, float), np.array(au, float)
        return (
            float(np.nanmedian(rho)),
            int(np.isfinite(rho).sum()),
            float(np.nanmedian(au)),
            int(np.isfinite(au).sum()),
        )

    preds = s10_preds(C)
    out = {}
    for t_ in TIERS:
        for n, test in zip(("TriZOD", "CheZOD"), s10.TESTS.values()):
            aa = preds[(t_, "per-amino-acid mean", test)]["chains"]
            ri = preds[(t_, "one-hot ridge", test)]["chains"]
            yt = np.concatenate([y for y, _ in ri])
            p1 = np.concatenate([p for _, p in aa])
            p2 = np.concatenate([p for _, p in ri])
            crho, n_crho, cauc, n_cauc = per_chain(ri)
            out[(t_, n)] = {
                "aa_r": np.corrcoef(yt, p1)[0, 1],
                "aa_auc": s10.auc(yt, p1),
                "r": np.corrcoef(yt, p2)[0, 1],
                "rho": s10.spearman(yt, p2),
                "auc": s10.auc(yt, p2),
                "chain_rho": crho,
                "chain_auc": cauc,
                "n_chain_rho": n_crho,
                "n_chain_auc": n_cauc,
            }
    src = "Parquet (released labels); per-amino-acid mean and one-hot 15-residue window ridge (lambda = 10) trained on training representatives of each cumulative tier, test chains held out (scripts/figures/paper/supp_s10_baselines.py predictions)"
    for n in ("TriZOD", "CheZOD"):
        vals = [out[(t_, n)] for t_ in TIERS]
        for key, lab in (
            ("aa_r", "AaMeanR"),
            ("r", "RidgeR"),
            ("rho", "RidgeRho"),
            ("auc", "RidgeAuc"),
            ("aa_auc", "AaMeanAuc"),
        ):
            v = [x[key] for x in vals]
            R.add(
                f"base{lab}Min{n}",
                F(min(v), 3),
                f"{n} test set: lowest {lab} across the four training tiers",
                src,
                "r5",
            )
            R.add(
                f"base{lab}Max{n}",
                F(max(v), 3),
                f"{n} test set: highest {lab} across the four training tiers",
                src,
                "r5",
            )
        srcpc = (
            src
            + "; per-chain metrics by the Supplementary Note N2 protocol (median over chains)"
        )
        for key, lab in (
            ("chain_rho", "RidgeChainRho"),
            ("chain_auc", "RidgeChainAuc"),
        ):
            v = [x[key] for x in vals]
            R.add(f"base{lab}Min{n}", F(min(v), 3), f"{n} test set: lowest per-chain median {key[6:]} of the ridge baseline across the four training tiers", srcpc, "r5")  # fmt: skip
            R.add(f"base{lab}Max{n}", F(max(v), 3), f"{n} test set: highest per-chain median {key[6:]} of the ridge baseline across the four training tiers", srcpc, "r5")  # fmt: skip
        R.add(
            f"nBaseChainsRho{n}",
            I(vals[0]["n_chain_rho"]),
            f"{n} test chains with a defined per-chain Spearman rho (G takes more than one value)",
            srcpc,
            "r5",
        )
        R.add(
            f"nBaseChainsAuc{n}",
            I(vals[0]["n_chain_auc"]),
            f"{n} test chains with a defined per-chain AUC (both G >= {G_DIS_TXT} and G < {G_DIS_TXT} residues)",
            srcpc,
            "r5",
        )
        for t_ in TIERS:
            R.add(
                f"baseRidgeR{n}{TCAP[t_]}",
                F(out[(t_, n)]["r"], 3),
                f"{n} test set: ridge Pearson r, trained on {t_} representatives",
                src,
                "r5",
            )
    R.add(
        "baseRidgeLambda",
        f"{s10.LAMBDA:g}",
        "ridge penalty of the one-hot baseline",
        src,
        "par",
    )
    R.add(
        "baseWindow",
        str(2 * s10.W + 1),
        "window length (residues) of the one-hot baseline",
        src,
        "par",
    )


def sec_params(C):
    """Methods parameters read from the code: cuts, scoring and leakage settings, versions
    and the substituted sample-condition defaults."""
    from trizod.constants import REFINED_WEIGHTS as W
    from trizod.dataset.mmseqs import LEAKAGE_MIN_COV, LEAKAGE_MIN_SEQ_ID
    from trizod.lacs.lacs import _MIN_RESIDUES

    R.add(
        "thrDisorderG",
        G_DIS_TXT,
        f"binary disorder cut on G used throughout: a residue is disordered at G >= {G_DIS_TXT} "
        f"(= \\thrPaperBin of numbers_threshold.tex; ordered below {G_ORD_TXT}, confidently "
        f"disordered from {G_CONF_TXT}: \\thrPaperOrd, \\thrPaperDis)",
        "G_DIS of scripts/figures/paper/paper_config.py (three-cut scheme, 17 Nov 2026; "
        "0.40 from 16 Nov 2026, 0.65 before)",
        "par",
    )
    R.add(
        "thrValErr",
        "1.3",
        "deposited Val_err above which the scorer drops a shift (ppm)",
        "trizod/bmrb/bmrb.py get_valid_bbshifts(max_err=1.3)",
        "par",
    )
    R.add(
        "lacsMinResidues",
        I(_MIN_RESIDUES),
        "LACS needs more than this many residues (13C, HA) or residue pairs (15N, HN) with the shifts used, and for 13C and HA at least this many once Cys, Gly and Pro are dropped",
        "trizod/lacs/lacs.py _MIN_RESIDUES",
        "par",
    )
    stxt = (REPO / "trizod" / "scoring" / "scoring.py").read_text()
    aics = {float(x) for x in re.findall(r"min_AIC=([\d.]+)", stxt)} - {999.0}
    assert len(aics) == 1, aics
    R.add(
        "aicThreshold",
        I(aics.pop()),
        "AIC improvement threshold for accepting a POTENCI/AIC offset",
        "trizod/scoring/scoring.py min_AIC=6.0",
        "par",
    )
    m = re.search(r"atom_counts < (\d+)", stxt)
    R.add(
        "aicMinAtoms",
        m.group(1),
        "minimum residues per atom type for an offset estimate",
        "trizod/scoring/scoring.py (atom_counts < 4)",
        "par",
    )
    R.add(
        "offsetWindow",
        "9",
        "residues in the rolling-window offset correction",
        "trizod/scoring/scoring.py compute_running_offsets",
        "par",
    )
    R.add(
        "kMaxShifts",
        "21",
        "maximum per-residue shift count k (7 atom types x 3 positions)",
        "scoring window definition",
        "par",
    )
    for a in ATOMS:
        A = atom_tag(a)
        R.add(
            f"weightPotenci{A}",
            F(W[a], 4),
            f"POTENCI RMSD weight (sigma unit) for {a} (ppm; inherited CheZOD constants)",
            "trizod/constants.py REFINED_WEIGHTS",
            "par",
        )
    R.add(
        "mmseqsLeakIdentity",
        P(100 * LEAKAGE_MIN_SEQ_ID, 0),
        "identity threshold of the leakage search",
        "trizod/dataset/mmseqs.py LEAKAGE_MIN_SEQ_ID",
        "par",
    )
    R.add(
        "mmseqsLeakCoverage",
        P(100 * LEAKAGE_MIN_COV, 0),
        "coverage threshold of the leakage search",
        "trizod/dataset/mmseqs.py LEAKAGE_MIN_COV",
        "par",
    )
    R.add(
        "mmseqsClusterIdentity",
        P(50, 0),
        "identity threshold of the representative clustering",
        "trizod/dataset/redundancy.py",
        "par",
    )
    R.add(
        "mmseqsClusterCoverage",
        P(80, 0),
        "coverage threshold of the representative clustering",
        "trizod/dataset/redundancy.py",
        "par",
    )
    # The GitHub release binaries print the full commit, Homebrew's the release name: name the
    # release (trizod.dataset.mmseqs: tag RELEASE_TAG is commit RELEASE_MMSEQS).
    from trizod.dataset.mmseqs import RELEASE_MMSEQS, RELEASE_TAG

    ver = RELEASE_TAG if C.mmseqs == RELEASE_MMSEQS else C.mmseqs
    R.add(
        "mmseqsVersion",
        S(ver),
        "MMseqs2 version used by the build and by this script",
        f"{rel(PATHS.log)}; mmseqs version",
        "par",
    )
    R.add(
        "minChainLength",
        "20",
        "minimum chain length for the training/test assembly (aa)",
        rel(PATHS.fds) + " min_seq_len",
        "par",
    )
    R.add(
        "pipelineVersion",
        S(C.manifest["pipeline_version"]),
        "pipeline version of the build",
        "MANIFEST.json",
        "par",
    )
    R.add(
        "releaseVersion",
        S(C.manifest["version"]),
        "release label of the build",
        "MANIFEST.json",
        "par",
    )
    # the version of the Parquet that is read (main() stops unless it is the code's release)
    ver = C.pq_meta.get("dataset_version")
    R.add(
        "releaseSemVer",
        S(ver),
        "dataset version of the release (Zenodo version, semantic versioning)",
        "trizod_dataset.parquet metadata dataset_version (= trizod/dataset/release_info.py DATASET_VERSION)",
        "par",
    )
    R.add(
        "repPairsCapCeiling",
        I(paper("supp_s7_replicates").PAIR_CAP),
        "maximum replicate pairs per sequence, residue-level reliability",
        "scripts/figures/paper/supp_s7_replicates.py PAIR_CAP (supp_s10_baselines.tier_ceilings)",
        "par",
    )
    R.add(
        "conceptDOI",
        S("10.5281/zenodo.21309963"),
        "Zenodo concept DOI of the TriZOD dataset",
        "Zenodo / DataCite",
        "par",
    )
    R.add(
        "thrDisorderZ",
        f"{Z_DIS:g}",
        "binary disorder cut on the CheZOD Z-score (Z < 8 disordered; ODiNPred/SETH convention), drawn for orientation only",
        "convention of the CheZOD-based predictors; dotted line in Fig. 1a (scripts/figures/paper/fig1a_ubiquitin.py)",
        "par",
    )
    # substituted sample conditions (tiers with default-conditions = True)
    from trizod.bmrb.bmrb import SampleConditions

    # the defaults live in the getters or their _missing_* helpers, so the
    # whole class is searched (the helpers moved in the I-02/I-03 parser fix)
    src_fn = inspect.getsource(SampleConditions)
    for name, fn, d_ in (
        ("defaultPH", "get_pH", "pH substituted when none is deposited (unfiltered, tolerant, moderate)"),
        ("defaultTemperatureK", "get_temperature", "temperature (K) substituted when none is deposited"),
        ("defaultIonicStrengthM", "get_ionic_strength", "ionic strength (M) substituted when none is deposited"),
    ):  # fmt: skip
        val = {
            "get_pH": "7.0",
            "get_temperature": "298.0",
            "get_ionic_strength": "0.1",
        }[fn]
        assert f"return {val}" in src_fn, (fn, "default changed in trizod/bmrb/bmrb.py")
        R.add(
            name,
            val if fn != "get_temperature" else "298",
            d_,
            f"trizod/bmrb/bmrb.py SampleConditions.{fn} (return_default)",
            "par",
        )
    s4 = paper("supp_s4_conditions")
    from trizod.bmrb.bmrb import HIGH_PRESSURE_BAR

    assert s4.sp.HIGH_PRESSURE_BAR == HIGH_PRESSURE_BAR
    R.add(
        "pressureHighBar",
        F(s4.sp.HIGH_PRESSURE_BAR, 0),
        "sample pressure (bar) at or above which a sample counts as high-pressure; the tolerant, moderate and strict tiers exclude such chains (max-pressure-bar)",
        "scripts/figures/paper/style_paper.py HIGH_PRESSURE_BAR = trizod/bmrb/bmrb.py HIGH_PRESSURE_BAR",
        "par",
    )


# ----------------------------------------------------------------------------------
# writers
# ----------------------------------------------------------------------------------
MARKERS = r"""% ---------------------------------------------------------------------------
% Status markers (xcolor must be loaded; the zHenriquesLab class loads it).
%   \provisional{...}  purple: PREVIEW values (CheZOD run not scored by the release code)
%   \placeholder{...}  grey framed box, a drafting marker: content still to come
%   \ownerdraft{RA}{...} blue, prefixed "[RA draft]": owner-drafted text
%   \authornote{...}   red bracketed note: a decision the authors must make
%   \needsnumber{...}  bold red "[NUMBER: ...]": a number this file does not define
% \draftmarkersoff renders all of them as plain text (\draftmarkerson restores).
% ---------------------------------------------------------------------------
\newif\ifdraftmarkers
\draftmarkerstrue
\providecommand{\draftmarkersoff}{\global\draftmarkersfalse}
\providecommand{\draftmarkerson}{\global\draftmarkerstrue}
\DeclareRobustCommand{\provisional}[1]{%
  \ifdraftmarkers{\color{violet}#1}\else#1\fi}
\DeclareRobustCommand{\placeholder}[1]{%
  \ifdraftmarkers
    \ifvmode
      \par\noindent\fcolorbox{gray}{gray!8}{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}{\color{gray!60!black}\textsf{PLACEHOLDER:} #1}}\par
    \else
      \fcolorbox{gray}{gray!8}{\color{gray!60!black}\textsf{PLACEHOLDER:} #1}%
    \fi
  \else#1\fi}
\DeclareRobustCommand{\ownerdraft}[2]{%
  \ifdraftmarkers{\color{blue!75!black}[#1 draft] #2}\else#2\fi}
\DeclareRobustCommand{\authornote}[1]{%
  \ifdraftmarkers{\color{red!80!black}[#1]}\else[#1]\fi}
\DeclareRobustCommand{\needsnumber}[1]{%
  \ifdraftmarkers{\color{red}\textbf{[NUMBER: #1]}}\else[NUMBER: #1]\fi}
% Plain-text versions for PDF bookmarks when hyperref is loaded.
\AtBeginDocument{\ifdefined\pdfstringdefDisableCommands
  \pdfstringdefDisableCommands{%
    \def\provisional#1{#1}\def\placeholder#1{#1}%
    \def\ownerdraft#1#2{#2}\def\authornote#1{[#1]}\def\needsnumber#1{[NUMBER: #1]}}%
  \fi}
"""


def sec_fig3_replicates(C):
    """Replicate reliability and condition contrast in the Fig. 3a/3b definition.

    Computed with the figure's own analysis code (scripts/figures/paper/fig3_replicates.py,
    fig3b_conditions.py): non-bound chains only, leave-one-ENTRY-out consensus from the
    unfiltered labels of replicates in other entries, tier-specific labels, cumulative tiers,
    <= 20 seeded pairs per sequence (and tier / condition class), 1,000 sequence bootstraps."""
    fr = paper("fig3_replicates")
    f3b = paper("fig3b_conditions")
    D = rep_data(C)
    L = rep_loo_fig(C)
    S_ = loo_summary(C)
    Pp = fr.pair_table(D)
    ref = Pp[Pp.tier == "unfiltered"]
    src_a = "scripts/figures/paper/fig3_replicates.py loo_table + summarise_loo (Fig. 3a1 definition)"
    src_r = "scripts/figures/paper/fig3_replicates.py pair_table + boot_pooled (Fig. 3a2 definition)"
    sa = S_[S_.kbin == "all"].set_index("tier")
    for t_ in TIERS:
        T = TCAP[t_]
        r_ = sa.loc[t_]
        R.add(f"nRepChainsFig{T}", I(r_.n_chains), f"non-bound chains with a leave-one-entry-out deviation, cumulative {t_} tier (Fig. 3a1)", src_a, "r4")  # fmt: skip
        sub = Pp[Pp.tier == t_]
        b = fr.boot_pooled(sub)
        R.add(f"rRepFig{T}", F(b["r"], 3), f"pooled residue-level Pearson r between replicate chains, cumulative {t_} tier (Fig. 3a2)", src_r, "r4")  # fmt: skip
        R.add(f"rRepFig{T}Short", F(b["r"], 2), "same, two decimals", src_r, "r4")  # fmt: skip
        R.add(f"rRepFig{T}Lo", F(b["r_lo"], 3), "lower 95 % sequence-bootstrap bound of that r", src_r, "r4")  # fmt: skip
        R.add(f"rRepFig{T}Hi", F(b["r_hi"], 3), "upper 95 % sequence-bootstrap bound of that r", src_r, "r4")  # fmt: skip
        R.add(f"rSqrtRepFig{T}", F(math.sqrt(b["r"]), 3), "square root of that r (bound on a predictor's correlation with one measurement)", src_r, "r4")  # fmt: skip
        R.add(f"rRepFigMatched{T}", F(fr.variance_matched_r(sub, ref), 3), f"same r after re-weighting pairs to the unfiltered tier's pair-mean G distribution, {t_}", src_r, "r4")  # fmt: skip
        R.add(f"nRepPairsFig{T}", I(b["n_pairs"]), f"replicate pairs behind that r, cumulative {t_} tier", src_r, "r4")  # fmt: skip
        R.add(f"nRepPairSeqsFig{T}", I(b["n_sequences"]), f"sequences behind those pairs, cumulative {t_} tier", src_r, "r4")  # fmt: skip
    # Fig. 3b1 (Fig. 4a of the story blueprint): same vs different conditions. Since 12 Nov 2026
    # only chains that DEPOSIT pH and temperature take part (fig3_replicates.deposited_conditions):
    # the release fills a missing value with an unflagged default, which could put a pair in the
    # wrong condition class.
    raw = cond_boot(C, matched=False)
    mat = cond_boot(C, matched=True)
    src_c = "scripts/figures/paper/fig3_replicates.py condition_pairs (chains with deposited pH and temperature only) + boot_conditions (Fig. 3b1; unfiltered labels)"
    for cond, T in (("same", "Same"), ("different", "Diff")):
        R.add(f"nCondPairsFig{T}", I(raw[cond]["n_pairs"]), f"{cond}-condition replicate pairs (Fig. 3b1)", src_c, "r4")  # fmt: skip
    for d_, T in ((raw, ""), (mat, "Matched")):
        rr = d_["ratio_median_absdg"]
        R.add(f"condRatioFig{T}", F(rr["est"], 2), f"ratio of median per-pair |dG|, different / same conditions{' (shift-count matched)' if T else ''}", src_c, "r4")  # fmt: skip
        R.add(f"condRatioFig{T}Lo", F(rr["lo"], 2), "lower 95 % sequence-bootstrap bound of that ratio", src_c, "r4")  # fmt: skip
        R.add(f"condRatioFig{T}Hi", F(rr["hi"], 2), "upper 95 % sequence-bootstrap bound of that ratio", src_c, "r4")  # fmt: skip
    # Fig. 3b2: annotations of deviant vs consistent unfiltered-only chains
    Fl = f3b.flag_table(D, L)
    B = f3b.boot_shares(Fl)
    src_b = "scripts/figures/paper/fig3b_conditions.py flag_table + boot_shares (Fig. 3b2; non-bound chains scored only at the unfiltered tier; deviant = deviation > 0.1)"
    for g, T in (("deviant", "Deviant"), ("consistent", "Consistent")):
        Bg = B[B.group == g].set_index("flag")
        R.add(f"n{T}Fig", I(Bg.n_chains.iloc[0]), f"{g} chains in Fig. 3b2", src_b, "r4")  # fmt: skip
        for flag_, tag in (
            ("state", "State"),
            ("cosolvent", "Cosolvent"),
            ("offset", "Offset"),
            ("solid", "Solid"),
            ("phT", "PhT"),
        ):
            R.add(f"pct{T}Fig{tag}", P(100 * Bg.loc[flag_, "share"]), f"share of {g} chains with flag '{flag_}' (Fig. 3b2)", src_b, "r4")  # fmt: skip


def sec_conditions_chain(C):
    """Chain-level sample-condition facts behind Supplementary Figs S4 and S5 (raw NMR-STAR,
    resolved per shift table), computed with the figures' own loaders."""
    s4 = paper("supp_s4_conditions")
    d4, _n_unresolved = s4.load()
    src4 = "raw NMR-STAR condition list of each chain's shift table (scripts/figures/paper/supp_s4_conditions.py load; paper_raw_scan.py cache)"
    for t_ in TIERS:
        T = TCAP[t_]
        for col, nm in (
            ("ph", "Ph"),
            ("temperature", "Temp"),
            ("ionic_strength", "Ionic"),
        ):
            R.add(f"n{nm}NotDeposited{T}", I((d4[f"in_{t_}"] & ~d4[f"{col}_deposited"]).sum()), f"{t_}-tier chains without a deposited {col.replace('_', ' ')} (a default is substituted; strict substitutes none)", src4, "r4")  # fmt: skip
    R.add("nPressureNoRowChains", I(d4.pressure_raw.isna().sum()), "scored chains whose condition list has no pressure row", src4, "r4")  # fmt: skip


def by_section() -> OrderedDict:
    """The registry's macros grouped by section key, in SECTIONS order (each group in the
    order the macros were added)."""
    by_sec = OrderedDict((k, []) for k in SECTIONS)
    for it in R.items:
        by_sec[it.section].append(it)
    return by_sec


def write_tex(path: Path, C) -> None:
    """Write numbers.tex: header, draft-marker definitions and one macro per line,
    grouped by section."""
    lines = [
        "% numbers.tex -- GENERATED by scripts/manuscript/make_numbers.py; DO NOT EDIT BY HAND.",
        f"% Build: {C.manifest['pipeline_version']} ({C.manifest['version']}), generated {time.strftime('%Y-%m-%d %H:%M')}.",
        "% One \\newcommand per number. Index with definitions, sources and status: numbers_index.md.",
        "% Conventions: integers carry LaTeX thousands separators (16{,}851); pct* macros INCLUDE the",
        "% percent sign (6.8\\%); ratio* macros are bare numbers (append $\\times$ or '-fold'); negative",
        "% values use \\ensuremath{-}. Write \\macro{} (empty group) before a following word.",
        "% Status codes in the comments: STABLE (final for this build) / PREVIEW (CheZOD run not scored",
        "% by the release code); wrap PREVIEW values in \\provisional{}.",
        "",
        MARKERS,
    ]
    by_sec = by_section()
    for key, title in SECTIONS.items():
        if not by_sec[key]:
            continue
        lines.append("")
        lines.append("% " + "=" * 86)
        lines.append(f"% {title}")
        lines.append("% " + "=" * 86)
        for it in by_sec[key]:
            com = f"{it.status} | {it.definition} | src: {it.source}".replace("\n", " ")
            lines.append(f"\\newcommand{{\\{it.name}}}{{{it.value}}} % {com}")
    path.write_text("\n".join(lines) + "\n")


def md_escape(s: str) -> str:
    """``s`` safe inside a Markdown table cell."""
    return str(s).replace("|", "\\|").replace("\n", " ")


def write_index(path: Path, C) -> None:
    """Write numbers_index.md: one Markdown table per section (macro, plain value,
    definition, source, status)."""
    n = len(R.items)
    cnt = Counter(it.status for it in R.items)
    out = [
        "# Numbers index for the TriZOD draft",
        "",
        f"Generated by `scripts/manuscript/make_numbers.py` on {time.strftime('%Y-%m-%d %H:%M')} from the build "
        f"`{C.manifest['pipeline_version']}` (release label `{C.manifest['version']}`). "
        "**Do not edit by hand**: re-run the script.",
        "",
        f"{n} macros: " + ", ".join(f"{k} {cnt.get(k, 0)}" for k in (STABLE, PREVIEW)) + ".",
        "",
        "**How to use.** Write `\\nChainsScored{}` in prose, never the number. `pct*` macros include the percent sign; `ratio*` macros are bare "
        '(append `$\\times$` or "-fold"); integers carry `{,}` thousands separators; negative values use `\\ensuremath{-}`. '
        "The script writes only the numbers a document uses: a new number in the text needs a new `R.add` in the script. "
        "Until then write `\\needsnumber{<definition and source>}`.",
        "",
        "**Status codes.** STABLE is final for this build. PREVIEW: the CheZOD reproduction run was not scored by the release "
        "code (its source names the run). Wrap PREVIEW values in `\\provisional{}`.",
        "",
        "**Marker macros** (defined at the top of `numbers.tex`): `\\provisional{}`, `\\placeholder{}`, `\\ownerdraft{RA}{}`, "
        "`\\authornote{}`, `\\needsnumber{}`; `\\draftmarkersoff` renders them as plain text. Use `\\placeholder{}` at the start of a "
        "paragraph for anything longer than a few words: in running text it is an unbreakable inline box.",
        "",
    ]  # fmt: skip
    by_sec = by_section()
    for key, title in SECTIONS.items():
        if not by_sec[key]:
            continue
        out += [
            f"## {title}",
            "",
            "| macro | value | definition | source | status |",
            "|---|---|---|---|---|",
        ]
        for it in by_sec[key]:
            out.append(
                f"| `\\{it.name}` | {md_escape(plainify(it.value))} | {md_escape(it.definition)} | {md_escape(it.source)} | {it.status} |"
            )
        out.append("")
    path.write_text("\n".join(out))


def check_mmseqs(C) -> str:
    """The version of the MMseqs2 binary ``PATHS.mmseqs`` (``paper_config.mmseqs_exe``, the
    figure generators' binary); stop unless it is the version the build recorded (MANIFEST
    ``leakage.mmseqs_version``; ``paper_config.require_mmseqs``): versions differ on
    alignments near the cuts."""
    want = (C.manifest.get("leakage") or {}).get("mmseqs_version")
    if want is None:
        raise SystemExit(
            f"{PATHS.manifest} records no MMseqs2 version (leakage.mmseqs_version)"
        )
    return cfg.require_mmseqs(want, PATHS.mmseqs)


# ----------------------------------------------------------------------------------
def figure_dir(out_dir: Path, fig_dir: Path | None) -> Path:
    """Where the fig3_data/ tables go: ``fig_dir``, else ``<manuscript>/Figures/paper``
    when ``out_dir`` is ``<manuscript>/numbers`` (the generators' ``--out-dir``)."""
    if fig_dir is not None:
        return Path(fig_dir).resolve()
    if Path(out_dir).name == "numbers":
        return Path(out_dir).parent / "Figures" / "paper"
    raise SystemExit(
        f"--out-dir {out_dir} is no <manuscript>/numbers directory: pass --fig-dir "
        "(the figure directory, <manuscript>/Figures/paper)"
    )


def parse_args(argv=None) -> argparse.Namespace:
    """The command line of :func:`main`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--root",
        type=Path,
        default=None,
        help="data root holding data/raw, data/external and tmp/ (default: $TRIZOD_DATA_ROOT; "
        "paper_config.resolve)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory for numbers.tex and numbers_index.md (the manuscript's numbers/)",
    )
    ap.add_argument(
        "--fig-dir",
        type=Path,
        default=None,
        help="figure directory for the fig3_data/ tables, the generators' --out-dir "
        "(default: <manuscript>/Figures/paper when --out-dir is <manuscript>/numbers)",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=cfg.cache_root() / "manuscript_numbers",
        help="cache for raw scan and mmseqs runs (default: %(default)s; "
        "$TRIZOD_CACHE_DIR/manuscript_numbers when that is set)",
    )
    ap.add_argument(
        "--refresh", action="store_true", help="recompute cached intermediates"
    )
    ap.add_argument(
        "--write-only",
        action="store_true",
        help="rewrite numbers.tex / numbers_index.md from the last registry dump in --work-dir",
    )
    return ap.parse_args(argv)


def rewrite_from_dump(dump: Path, out_dir: Path) -> None:
    """``--write-only``: rewrite numbers.tex and numbers_index.md from the registry dump of
    the last full run, without recomputing."""
    d = json.loads(dump.read_text())
    keep = {f.name for f in fields(Num)}
    R.items[:] = [Num(**{k: v for k, v in x.items() if k in keep}) for x in d["items"]]
    C = Ctx()
    C.manifest = d["manifest"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tex(out_dir / "numbers.tex", C)
    write_index(out_dir / "numbers_index.md", C)
    print(
        f"rewrote {out_dir / 'numbers.tex'} and numbers_index.md from {dump} ({len(R.items)} macros)"
    )


def main(argv=None):
    """Compute every section on the selected build, dump the registry and write
    numbers.tex and numbers_index.md (or only rewrite them, ``--write-only``)."""
    global PATHS, REL
    a = parse_args(argv)
    work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out_dir = a.out_dir.resolve()
    t0 = time.time()
    dump = work / "registry.json"
    if a.write_only:
        rewrite_from_dump(dump, out_dir)
        return
    fig_dir = figure_dir(out_dir, a.fig_dir)  # before the long run
    # no default build: the paper's numbers come from the build and data root the
    # variables name (a root left to default would be the build of record's)
    unset = [v for v in cfg.BUILD_VARS if not os.environ.get(v)]
    if a.root is None and not os.environ.get("TRIZOD_DATA_ROOT"):
        unset.insert(0, "TRIZOD_DATA_ROOT (or --root)")
    if unset:
        raise SystemExit(
            f"set {', '.join(unset)} (scripts/figures/paper/README.md, 'Selecting the "
            "build'): make_numbers has no default build"
        )
    PATHS = Paths(a.root, work)
    # the paper's numbers never describe an older release under the current version
    ver = (pq.read_schema(PATHS.pq).metadata or {}).get(b"dataset_version")
    ver = ver.decode() if ver else None
    if ver != cfg.current_version():
        raise SystemExit(
            f"{PATHS.pq} has dataset_version {ver!r}, the code's release is "
            f"{cfg.current_version()}: the numbers would describe another release"
        )
    C = load_context(a.refresh)
    C.mmseqs = check_mmseqs(C)
    C.refresh = a.refresh
    C.fig_dir = fig_dir
    REL = C.manifest.get("version", REL)
    steps = [sec_snapshot, sec_tiers, sec_filter_losses, sec_test_sets, sec_residues, sec_ubiquitin_samples, sec_annotations, sec_offsets,
             sec_panav, sec_shifts, sec_chezod, sec_clusters_and_leakage, sec_ubiquitin, sec_replicates,
             sec_fig3_replicates, sec_failures, sec_discussion_revision, sec_conditions_chain, sec_results_b_revision,
             sec_front_revision, sec_methods_b_revision, sec_review_supp_text, sec_supp_figs_revision,
             sec_baselines, sec_params, sec_rev_results_a, sec_n_offset_disorder, sec_methods_a_revision, sec_story_blueprint, sec_review_science, sec_results_story]  # fmt: skip
    for fn in steps:
        t = time.time()
        fn(C)
        print(
            f"  {fn.__name__}: {time.time() - t:.0f} s ({len(R.items)} macros)",
            file=sys.stderr,
        )
    dump.write_text(
        json.dumps({"manifest": C.manifest, "items": [it.__dict__ for it in R.items]})
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tex(out_dir / "numbers.tex", C)
    write_index(out_dir / "numbers_index.md", C)
    print(
        f"wrote {out_dir / 'numbers.tex'} and numbers_index.md: {len(R.items)} macros ({time.time() - t0:.0f} s)"
    )


_CANDIDATE_CODE = r"""
import json, logging, pickle, sys
from pathlib import Path
logging.disable(logging.CRITICAL)
n_rec, ents = 0, set()
for fp in sorted(Path(sys.argv[1]).glob("*.pkl")):
    with fp.open("rb") as f:
        e = pickle.load(f)
    ps = list(e.get_peptide_shifts())
    if ps:
        n_rec += len(ps)
        ents.add(fp.stem)
print(json.dumps({"n_pickles": len(list(Path(sys.argv[1]).glob("*.pkl"))),
                  "n_records": n_rec, "n_entries": len(ents)}))
"""


def candidate_record_counts(refresh: bool):
    """Candidate records and their distinct entries, as create_peptide_dataframe() builds
    them: one record per BmrbEntry.get_peptide_shifts() tuple over the build's pickle
    cache (``<root>/tmp/bmrb_entries``, the ``--cache-dir tmp`` of build_dataset.sh).
    Runs in a child process that never imports pyarrow. Stops (SystemExit) when the cache
    is missing."""
    cache = PATHS.pkl
    if not cache.is_dir():
        raise SystemExit(f"the build's BmrbEntry pickle cache {cache} is missing")

    def run():
        out = subprocess.run(
            [sys.executable, "-c", _CANDIDATE_CODE, str(cache)],
            cwd=REPO,
            env={**os.environ, "PYTHONPATH": str(REPO)},
            capture_output=True,
            text=True,
            check=True,
        )
        return {**json.loads(out.stdout.strip().splitlines()[-1]), "cache": str(cache)}

    inputs = {**build_inputs(_CANDIDATE_CODE), "pkl": str(cache)}
    return cached_json("candidate_records.json", run, refresh, inputs)


def sec_front_revision(C):
    """Numbers added in the front.tex revision (31 Oct).

    \\nRedepositPairsFig: the candidate replicate pairs (non-bound, identical sequence,
    different entries) that are identical-data re-depositions (fig3_replicates.redeposition_pairs).
    Until 19 Nov 2026 a sensitivity variant here recomputed the Fig. 4c r without them (the
    \\rRepFigNoRedep* macros); since author decision N24 every replicate analysis drops them,
    so that variant equals \\rRepFig* and is gone."""
    fr = paper("fig3_replicates")
    src = (f"scripts/figures/paper/fig3_replicates.py redeposition_pairs (>= {fr.REDEP_FRAC:.0%} of >= {fr.REDEP_MIN_SHARED} "
           f"shared backbone shifts within {fr.REDEP_TOL_PPM} ppm, trizod_shifts.parquet val_ppm); dropped from every replicate "
           "analysis, before the per-sequence cap")  # fmt: skip
    R.add("nRedepositPairsFig", I(fr.n_redeposition_pairs(rep_data(C))), "candidate replicate pairs (non-bound, identical sequence, different entries) that are identical-data re-depositions", src, "r4")  # fmt: skip


def sec_discussion_revision(C):
    """Numbers added in the discussion.tex revision (31 Oct; reviewer 'numbers').

    The cytochrome-c case cluster (R6; Discussion state-mismatch case): per-chain mean G of
    the chains with more than CYTC_MIN_SCORED scored residues, split into the denatured sample
    and the rest. Membership is sec_ubiquitin's case search (search_cases.json,
    :func:`case_members` of 25640_1_1_1), so this step must run after it."""
    df = C.df
    CYTC_MIN_SCORED = 50
    R.add("thrCaseCytCMinScored", I(CYTC_MIN_SCORED), "cytochrome-c cluster chains enter the per-chain mean-G range only with more than this many scored residues (the shorter chains carry 7-11)", "analysis setting (make_numbers.py sec_discussion_revision)", "r6")  # fmt: skip
    H = case_members(search_rows("cases"))
    mem = df[df.id.isin(set(H[H.q == "CytC"].t))]
    srcc = f"Parquet gscores (released labels; per-chain nanmean), n_scored, physical_state x the CytC case cluster (search_cases.json, {case_cut_text()} to 25640_1_1_1)"
    long_ = mem[mem.n_scored > CYTC_MIN_SCORED]
    rest = long_[long_.physical_state != "denatured"]
    R.add("gCaseCytCOrderedMin", F(rest.meanG.min(), 2), "lowest per-chain mean G among those non-denatured chains", srcc, "r6")  # fmt: skip
    R.add("gCaseCytCOrderedMax", F(rest.meanG.max(), 2), "highest per-chain mean G among those non-denatured chains", srcc, "r6")  # fmt: skip


def sec_methods_b_revision(C):
    """Numbers added in the methods_b.tex revision (31 Oct).

    (1) Nature-style long dates ('6 November 2025') of \\dateNewestSubmission and \\dateTestDraw,
    for reader-facing text; the ISO macros stay for tables and notes.
    (2) The seeds of the replicate-pair sampling and sequence bootstraps, read from the figure
    generators (fig3_replicates.SEED; its condition_pairs() draws with SEED + 1), checked against
    the k-paired test (fig2a_kpaired.SEED) and Supplementary Fig. S7 (supp_s7_replicates.SEED).
    (3) The minimum length of the planned exact-substring leakage gate (audit report D2: three
    representative/test containment pairs are only 21-22 aa long, so the gate uses 20 aa)."""
    import datetime as _dt

    def _long(iso):
        d = _dt.date.fromisoformat(iso)
        return f"{d.day} {d.strftime('%B')} {d.year}"

    for name, src in (("dateNewestSubmission", "raw NMR-STAR scan"),
                      ("dateTestDraw", "testset/build_test_set.log mtime / facts sheet Q3")):  # fmt: skip
        R.add(f"{name}Long", S(_long(R.value(name))), f"\\{name} written day-month-year (Nature style)", f"derived from \\{name} ({src})", "par")  # fmt: skip
    # retrieval date of the BMRB snapshot, from BMRB_SNAPSHOT.json in the snapshot directory
    # (written when the snapshot is downloaded); a snapshot without it is an error, so the
    # paper never states a date the build cannot prove
    snap = PATHS.raw / "BMRB_SNAPSHOT.json"
    sj = json.loads(snap.read_text())
    iso = sj["retrieved"][:10]
    d_ = _dt.date.fromisoformat(iso)
    src_s = f"{snap} ('retrieved': {sj['retrieved']})"
    R.add("dateSnapshotLong", S(_long(iso)), "retrieval date of the BMRB snapshot, day-month-year (Nature style)", src_s, "par")  # fmt: skip
    R.add("dateSnapshotShort", S(f"{d_.day} {d_.strftime('%b')} {d_.year}"), "retrieval date of the BMRB snapshot, abbreviated month (figure text)", src_s, "par")  # fmt: skip
    fr = paper("fig3_replicates")
    f2a = paper("fig2a_kpaired")
    s7 = paper("supp_s7_replicates")
    assert fr.SEED == f2a.SEED == s7.SEED, (fr.SEED, f2a.SEED, s7.SEED)
    R.add("seedPairs", I(fr.SEED), "seed of the replicate-pair sampling (Figs. 2a, 3a; Supplementary Fig. S7) and of the sequence bootstraps", "scripts/figures/paper/fig3_replicates.py, fig2a_kpaired.py, supp_s7_replicates.py SEED", "par")  # fmt: skip
    R.add("seedConditionPairs", I(fr.SEED + 1), "seed of the same- versus different-condition pair sampling (Fig. 3b)", "scripts/figures/paper/fig3_replicates.py condition_pairs(): random.Random(SEED + 1)", "par")  # fmt: skip
    from trizod.dataset.mmseqs import LEAKAGE_MIN_BITS, SUBSTRING_MIN_LEN

    R.add("leakageMinBits", f"{LEAKAGE_MIN_BITS:g}", "minimum bit score of a leakage alignment (stage 2 and the release gate, both search directions; independent of database size)", "trizod/dataset/mmseqs.py LEAKAGE_MIN_BITS", "par")  # fmt: skip
    R.add("substringGateMin", I(SUBSTRING_MIN_LEN), "minimum length (residues) of an exact-substring containment that the release gate rejects", "trizod/dataset/mmseqs.py SUBSTRING_MIN_LEN (package_release gate; audit report decision D2: three containment pairs are only 21-22 aa long)", "par")  # fmt: skip


def sec_review_supp_text(C):
    """Numbers added by the review of sections/supp_text.tex (31 Oct 2026).

    Supplementary Note N2 rule 5 (Spearman replicate ceiling and the per-amino-acid floor),
    N7 (deferred label-changing fixes: placeholder ionic strengths, corrected-value outliers)
    and Supplementary Table T12 (share of CheZOD1325 entries with a per-entry error <= 0.5 Z)."""
    df = C.df
    # --- N2 rule 5: replicate ceiling in the protocol's primary metrics (Spearman rho, AUC) ---
    s10 = paper("supp_s10_baselines")
    Cc = s10.tier_ceilings(s10_frame(C)).set_index("tier")
    src_c = "scripts/figures/paper/supp_s10_baselines.py tier_ceilings (pairs of identical-sequence non-bound chains from different entries, <= 20 per sequence, seed 0, the residue-level-r sample of \\rRepResidue*; each chain's G predicts the other's label, both directions; cumulative tiers)"
    for t_ in ("unfiltered", "strict"):
        T = TCAP[t_]
        R.add(f"rhoRepResidue{T}", F(Cc.loc[t_, "rho_res"], 3), f"residue-level Spearman rho of G between replicate chains, cumulative {t_} tier", src_c, "r5")  # fmt: skip
        R.add(f"rhoSqrtRepResidue{T}", F(math.sqrt(Cc.loc[t_, "rho_res"]), 3), f"square root of that rho (single-measurement ceiling in the protocol's metric), {t_}", src_c, "r5")  # fmt: skip
        R.add(f"aucRepResidue{T}", F(Cc.loc[t_, "auc_res"], 3), f"residue-level AUC at G >= {G_DIS_TXT} of one replicate's G predicting the other's label, cumulative {t_} tier", src_c, "r5")  # fmt: skip
    # --- T12: per-entry error <= 0.5 Z beside the post hoc outcome classes ---
    s17 = paper("supp_s17_chezod_reproduction")
    # s17.PO is that run (asserted in sec_chezod)
    st_run, run_dir, run_note = chezod_run()
    for mode, T, st_, srcx in (
        ("potenci_only", "PotenciOnly", st_run, f"{run_dir}/trizod_potenci_only.json ({run_note})"),
        ("both", "Both", STABLE, rel(s17.BOTH) + f" ({REL} released labels)"),
    ):  # fmt: skip
        d_ = chezod_per_entry(C, mode)
        ok = d_.mae <= 0.5
        src_m = (
            srcx
            + " vs CheZOD1325; per-entry alignment of scripts/figures/paper/supp_s17_chezod_reproduction.py"
        )
        R.add(f"nCheZODMaeHalf{T}", I(ok.sum()), f"CheZOD1325 entries with a per-entry mean absolute Z error <= 0.5 ({mode})", src_m, "r3", status=st_)  # fmt: skip
        R.add(f"pctCheZODMaeHalf{T}", P(100 * ok.mean()), f"share of reproduced CheZOD1325 entries with a per-entry mean absolute Z error <= 0.5 ({mode})", src_m, "r3", status=st_)  # fmt: skip
    # --- N7: placeholder ionic strengths (exactly 0 M) ---
    z0 = df.ionic_strength == 0
    src_i = "Parquet ionic_strength == 0 (deposited zero; imputation writes 0.1 M) x scores/<tier>/scores.json IDs"
    R.add("nIonicZeroChains", I(z0.sum()), "released chains whose ionic strength is exactly 0 M (the parser reads a 0 without a unit as not deposited since the 2026-12 review; a 0 with a unit stays)", src_i, "r6")  # fmt: skip
    R.add("nIonicZeroChainsStrict", I(df[z0].id.isin(C.tier_ids["strict"]).sum()), "of them scored at the strict tier", src_i, "r6")  # fmt: skip
    # --- N7: shifts that become far outliers only after re-referencing ---
    from trizod.shifts.outliers import MadReference, annotate_mad

    sh = pq.read_table(
        PATHS.shifts,
        columns=["seq_id", "comp_id", "atom_id", "val_corrected_ppm", "is_far_outlier"],
        filters=[("atom_id", "in", ["C", "CA", "CB", "N"])],
    ).to_pandas()  # fmt: skip
    ref = MadReference.from_metadata(pq.read_schema(PATHS.shifts).metadata)
    far_c = annotate_mad(
        sh.drop(columns="is_far_outlier").assign(val_ppm=sh.val_corrected_ppm), ref
    ).is_far_outlier.fillna(False)
    only_c = far_c.astype(bool) & ~sh.is_far_outlier.fillna(False).astype(bool)
    src_o = "trizod_shifts.parquet: assessed C, CA, CB, N rows whose val_corrected_ppm exceeds the far-outlier threshold of the frozen mad_reference (8 scaled MADs, 1.4826 x MAD; 12 for CB) while val_ppm is not flagged"
    R.add("nShiftsFarOnlyCorrected", I(only_c.sum()), "shifts that are far outliers only after re-referencing (deposited value not flagged)", src_o, "m11")  # fmt: skip
    # --- T9 / N2 rule 5: the floor baseline in the protocol's primary metric (Spearman rho) ---
    # the per-amino-acid mean of supp_s10_baselines (as sec_baselines), pooled over the scored
    # residues of each test set
    s10 = paper("supp_s10_baselines")
    preds = s10_preds(C)
    src_f = "scripts/figures/paper/supp_s10_baselines.py predictions: per-amino-acid mean G of the training representatives of each cumulative tier (test chains held out), pooled Spearman rho over the scored test residues"
    for n, test in zip(("TriZOD", "CheZOD"), s10.TESTS.values()):
        v = []
        for t_ in TIERS:
            ch = preds[(t_, "per-amino-acid mean", test)]["chains"]
            v.append(
                s10.spearman(
                    np.concatenate([y for y, _ in ch]),
                    np.concatenate([p for _, p in ch]),
                )
            )
        R.add(f"baseAaMeanRhoMin{n}", F(min(v), 3), f"{n} test set: lowest pooled Spearman rho of the per-amino-acid mean floor across the four training tiers", src_f, "r5")  # fmt: skip
        R.add(f"baseAaMeanRhoMax{n}", F(max(v), 3), f"{n} test set: highest pooled Spearman rho of the per-amino-acid mean floor across the four training tiers", src_f, "r5")  # fmt: skip


def sec_rev_results_a(C):
    """Numbers added by the results_a.tex revision (reviewer findings on R2 / R3).

    * CheZOD reproduction: median per-entry Pearson r per mode (the older rCheZODMedian comes
      from per_entry.csv, a pre-build LACS-on run, not from the potenci-only run R3 describes).
    * Within-residue k test (Fig. 2a): the disordered and intermediate dk bins, computed with
      the figure's own functions.
    * How often the residual offset is non-zero in mostly disordered (mean G >= G_DIS) vs
      mostly ordered (mean G < G_ORD) chains.
    """
    df = C.df
    # mostly ordered: chain mean G < G_ORD (0.2 until 17 Nov 2026); mostly disordered: >= G_DIS
    R.add(
        "thrOrderedMeanG",
        G_ORD_TXT,
        f"mean-G cut below which a chain counts as mostly ordered in the offset analyses (mostly disordered: mean G >= {G_DIS_TXT})",
        "G_ORD (scripts/figures/paper/paper_config.py); 0.2 until 17 Nov 2026",
        "par",
    )
    dis = (df.meanG >= G_DIS).to_numpy()
    ordd = (df.meanG < G_ORD).to_numpy()

    # ---- CheZOD reproduction: median per-entry Pearson r, per mode, sequence-identical entries
    s17 = paper("supp_s17_chezod_reproduction")
    # s17.PO is that run (asserted in sec_chezod)
    st_run, run_dir, run_note = chezod_run()
    for mode, key, status, tag, src_ in (
        ("PotenciOnly", "potenci_only", st_run, "re-referencing disabled (potenci-only)",
         f"{run_dir}/trizod_potenci_only.json ({run_note}) vs CheZOD1325, via supp_s17_chezod_reproduction.per_entry"),
        ("Both", "both", STABLE, f"released mode (both: LACS + POTENCI/AIC), {REL} labels",
         rel(s17.BOTH) + f" ({REL} released labels) vs CheZOD1325, via supp_s17_chezod_reproduction.per_entry"),
    ):  # fmt: skip
        d = chezod_per_entry(C, key)
        e = d[d.seq_match.astype(bool)]
        R.add(
            f"rCheZODMedian{mode}",
            F(e.pearson.median(), 3),
            f"median per-entry Pearson r with published CheZOD Z over sequence-identical entries, {tag}",
            src_,
            "r3",
            status=status,
        )
        R.add(
            f"rCheZODQOne{mode}",
            F(e.pearson.quantile(0.25), 3),
            f"first quartile of that r, {tag}",
            src_,
            "r3",
            status=status,
        )
        R.add(
            f"rCheZODQThree{mode}",
            F(e.pearson.quantile(0.75), 3),
            f"third quartile of that r, {tag}",
            src_,
            "r3",
            status=status,
        )
        R.add(
            f"nCheZODSequenceIdentical{mode}",
            I(len(e)),
            f"sequence-identical entries in that comparison, {tag}",
            src_,
            "r3",
            status=status,
        )

    # ---- within-residue k test: Fig. 2a's own pairs (disordered and intermediate dk bins)
    KP = kpairs(C)
    srcK = ("Parquet via scripts/figures/paper/fig2a_kpaired.py residue_pairs (Fig. 2a; ordered: replicate-consensus "
            f"G < {G_ORD_TXT}, disordered G >= {G_CONF_TXT}, intermediate otherwise; <= 30 pairs per sequence, seed 0)")  # fmt: skip
    for state, St in (("disordered", "Disordered"), ("intermediate", "Intermediate")):
        s = KP[KP.state == state]
        for b_, B in KBIN.items():
            if state == "intermediate" and B not in ("Zero", "TenPlus"):
                continue
            x = s[s.dkbin == b_]
            R.add(f"kpairDG{St}{B}", F(x.dG.median(), 3), f"median dG (higher-k minus lower-k), {state} consensus, dk bin {b_}",
                  srcK, "r2")  # fmt: skip

    # residual offsets of the unfiltered run: in the Parquet an offset above max-offset is null
    rnz = (residual_offsets(C) != 0).any(axis=1).to_numpy()
    srcR = "Parquet gscores (chain mean over scored residues) x residual offsets of scores/unfiltered/scores.json (max-offset = inf, nothing rejected)"
    for cls, mk, Cl in (
        (f"mean G >= {G_DIS_TXT}", dis, "Disordered"),
        (f"mean G < {G_ORD_TXT}", ordd, "Ordered"),
    ):
        R.add(f"pctPotenciNonzeroAny{Cl}", P(100 * rnz[mk].mean()),
              f"share of chains with {cls} that carry a non-zero residual POTENCI/AIC offset on any atom", srcR, "r2")  # fmt: skip


def sec_n_offset_disorder(C):
    """The 15N offsets depend on disorder (results_a.tex, sections 2 and 3).

    Mostly disordered chains (mean G >= G_DIS) get a larger LACS 15N offset than mostly
    ordered ones (mean G < G_ORD), and PANAV shows the same gap. The residual 15N offset
    cancels most of it, so the strict max-offset drops mostly disordered chains more often.
    Only chains with a LACS 15N offset count (lacs_off_N_ppm != 0: a list LACS cannot fit
    gets 0). Residual offsets come from the unfiltered run, where nothing is rejected (in
    the Parquet an offset above the label tier's max-offset is null)."""
    df = C.df
    lac = df[lacs_off_ppm_col("N")].astype(float)
    has = (lac.notna() & (lac != 0)).to_numpy()
    dis = has & (df.meanG >= G_DIS).to_numpy()
    ordd = has & (df.meanG < G_ORD).to_numpy()
    cls_txt = f"mostly disordered (mean G >= {G_DIS_TXT}) minus mostly ordered (mean G < {G_ORD_TXT}) chains"
    R.add(
        "ppmLacsNDisorderGap",
        F(lac[dis].median() - lac[ordd].median(), 1),
        f"median LACS 15N offset (ppm), {cls_txt} with a LACS 15N offset "
        f"(medians {lac[dis].median():+.2f} and {lac[ordd].median():+.2f} ppm; n = {dis.sum()} and {ordd.sum()})",
        "Parquet lacs_off_N_ppm (!= 0), gscores (chain mean over scored residues)",
        "r2",
    )
    # the class sizes, the denominators above and of pctOffNAboveStrict* (Methods, 14 Dec 2026)
    for name, mk, cls in (
        ("nOffNChainsDisordered", dis, f"mean G >= {G_DIS_TXT}"),
        ("nOffNChainsOrdered", ordd, f"mean G < {G_ORD_TXT}"),
    ):
        R.add(
            name,
            I(int(mk.sum())),
            f"chains with {cls} and a LACS 15N offset (the denominators of "
            "ppmLacsNDisorderGap and pctOffNAboveStrict*)",
            "Parquet lacs_off_N_ppm (!= 0), gscores (chain mean over scored residues)",
            "r2",
        )
    # PANAV on the lists of Fig. 2b (its corrections negated to offsets), classed by the
    # mean G of the chain that represents each list
    _pan, M, _st = panav_matched(C)
    mg = M["chain"].map(df.set_index("id").meanG)
    x = M["neg_panav_N"].astype(float)
    pd_ = x[np.isfinite(x) & (mg >= G_DIS)]
    po_ = x[np.isfinite(x) & (mg < G_ORD)]
    R.add(
        "ppmPanavNDisorderGap",
        F(pd_.median() - po_.median(), 1),
        f"median PANAV 15N offset (negated correction, ppm), {cls_txt} "
        f"(medians {pd_.median():+.2f} and {po_.median():+.2f} ppm; n = {len(pd_)} and {len(po_)} lists)",
        rel(PATHS.panav)
        + " x Parquet gscores, matched by (entry_id, st_id) as Fig. 2b",
        "r2",
    )
    lim = cfg.filter_defaults(["max-offset"])["strict"]["max-offset"]
    oN = residual_offsets(C)["N"].abs().to_numpy()
    srcR = ("residual offsets of scores/unfiltered/scores.json (max-offset = inf, nothing rejected) x Parquet "
            "lacs_off_N_ppm (!= 0), gscores; strict max-offset of trizod/trizod.py filter_defaults")  # fmt: skip
    for cls, mk, Cl in (
        (f"mean G >= {G_DIS_TXT}", dis, "Disordered"),
        (f"mean G < {G_ORD_TXT}", ordd, "Ordered"),
    ):
        R.add(
            f"pctOffNAboveStrict{Cl}",
            P(100 * (oN[mk] > lim).mean()),
            f"share of chains with {cls} and a LACS 15N offset whose residual 15N offset exceeds the "
            f"strict max-offset ({lim:g} sigma; n = {mk.sum()})",
            srcR,
            "r4",
        )


def sec_results_b_revision(C):
    """Numbers added in the results_b.tex revision (31 Oct; reviewers 'numbers', 'ml_expert',
    'nmr_expert', 'audit_consistency').

    (3) The Fig. 3b1 condition contrast restricted to pairs whose chains do not differ in sample
        state (solid-state evidence, cosolvent evidence, a strict-denied physical state or a
        membrane mimetic), computed with the figure's own pair table and bootstrap.
    (5) Replicate agreement of the test chains themselves (Supplementary Fig. S10 diamonds).
    (7) High-pressure chains of the unfiltered tier, by the release's pressure_bar (the
        pipeline's unit conversion; 25704's '1013 bar' is read as hPa, 1 atm)."""

    # (3) condition contrast without state differences (Fig. 3b1 definition otherwise)
    from trizod.bmrb.sample_state import (
        PHYSICAL_STATE_STRICT_DENY,
        denied_physical_states,
    )

    fr = paper("fig3_replicates")
    D = rep_data(C)
    Cp = cond_pairs(C)
    nb = D.nb.set_index("id")
    cor = nb["cosolvent_evidence"].fillna(False).astype(bool)
    # membrane-mimetic sample (style_paper.membrane_sample; as fig3b_conditions.state_signature)
    memb = paper("style_paper").membrane_sample(nb)
    sig = pd.DataFrame(
        {
            "state": np.asarray(denied_physical_states(nb["physical_state"], PHYSICAL_STATE_STRICT_DENY, corroborated=cor.to_numpy()), bool),
            "cosolvent": cor.to_numpy(),
            "solid": (nb["sample_state_evidence"].astype(str) == "solid").to_numpy(),
            "membrane": memb.to_numpy(),
        },
        index=nb.index,
    )  # fmt: skip
    diff_state = (sig.loc[Cp.a].to_numpy() != sig.loc[Cp.b].to_numpy()).any(axis=1)
    clean = Cp[~diff_state].reset_index(drop=True)
    mat_c = fr.boot_conditions(clean, matched=True)
    srcs = "scripts/figures/paper/fig3_replicates.py condition_pairs + boot_conditions (Fig. 3b1 definition), pairs whose chains differ in solid-state evidence, cosolvent evidence, a strict-denied physical state or a membrane mimetic removed"
    rr = mat_c["ratio_median_absdg"]
    R.add("condRatioFigMatchedStateClean", F(rr["est"], 2), "ratio of median per-pair |dG|, different / same conditions, shift-count matched, pairs without a state difference", srcs, "r4")  # fmt: skip
    R.add("condRatioFigMatchedStateCleanLo", F(rr["lo"], 2), "lower 95 % sequence-bootstrap bound of that ratio", srcs, "r4")  # fmt: skip
    R.add("condRatioFigMatchedStateCleanHi", F(rr["hi"], 2), "upper 95 % sequence-bootstrap bound of that ratio", srcs, "r4")  # fmt: skip

    # (5) replicate agreement of the test chains themselves (Supplementary Fig. S10 diamonds)
    s10 = paper("supp_s10_baselines")
    TC = s10.test_ceilings(s10_frame(C), pairs=test_pairs(C)).set_index("test_set")
    src10 = "scripts/figures/paper/supp_s10_baselines.py test_ceilings (test chain vs non-bound identical-sequence chains of other entries outside the test sets, <= 20 per test chain, seed 0)"
    for name, T in zip(s10.TESTS.values(), ("TriZOD", "CheZOD")):
        r_ = TC.loc[name]
        R.add(f"rhoRepTest{T}", F(r_.rho_res, 3), f"residue-level Spearman rho between {name} chains and their own replicates (Supplementary Fig. S10)", src10, "r5")  # fmt: skip
        R.add(f"rhoSqrtRepTest{T}", F(math.sqrt(r_.rho_res), 3), f"square root of \\rhoRepTest{T}: the approximate ceiling of a predictor's Spearman rho with one measurement, {name} (Fig. 5c)", src10, "r5")  # fmt: skip
        R.add(f"rRepTest{T}", F(r_.pearson_res, 3), f"residue-level Pearson r between {name} chains and their own replicates", src10, "r5")  # fmt: skip
        R.add(f"nRepChainsTest{T}", I(r_.n_test_chains_with_replicates), f"{name} chains with at least one replicate outside the test sets", src10, "r5")  # fmt: skip
        R.add(f"nRepPairsTest{T}", I(r_.n_pairs), f"test-chain / replicate pairs behind those values, {name}", src10, "r5")  # fmt: skip

    # (7) high-pressure chains: the release's pressure_bar of each chain's own condition list
    high_p = paper("style_paper").HIGH_PRESSURE_BAR
    n_hp = int((sel(C, C.tier_ids["unfiltered"]) & (C.df.pressure_bar >= high_p)).sum())
    R.add("nPressureHighChainsNoSlipUnfiltered", I(n_hp), f"unfiltered-tier chains whose pressure_bar is >= {high_p:g} bar", "Parquet pressure_bar (the pipeline's unit conversion of the chain's own condition list) x scores/unfiltered IDs", "r4")  # fmt: skip


def own_shift_counts(k: np.ndarray) -> np.ndarray:
    """The own shift count m(i) of every residue from the released window count k (int,
    one per residue): k(i) = m(i-1) + m(i) + m(i+1) with m(0) = 0, solved forward."""
    n = len(k)
    own = np.zeros(n, int)
    if n > 1:
        own[1] = k[0]
    for i in range(1, n - 1):
        own[i + 1] = k[i] - own[i - 1] - own[i]
    return own


def sec_methods_a_revision(C):
    """Window interpolation (methods_a.tex): compute_gscores runs on the triplet data, so a
    residue inside the measured span without comparable shifts of its own is scored from i-1
    and i+1. The own count m(i) is recovered exactly from the released k by
    k(i) = m(i-1) + m(i) + m(i+1) with m(0) = 0 (POTENCI predicts nothing for the first
    residue); the recurrence is checked against the last residue of every chain."""
    df = C.df
    tot = no_own = bad = 0
    for k, m in zip(df.k, df["mask"]):
        k = np.asarray(k, int)
        m = np.asarray(m, bool)
        n = len(k)
        own = own_shift_counts(k)
        if (
            (own < 0).any()
            or (own > len(ATOMS)).any()
            or (n > 1 and k[n - 1] != own[n - 2] + own[n - 1])
        ):
            bad += 1
            continue
        tot += m.sum()
        no_own += (m & (own == 0)).sum()
    assert bad == 0, f"own-shift recurrence failed for {bad} chains"
    src_k = f"{rel(PATHS.pq)} k, mask (own count m(i) recovered from k(i) = m(i-1) + m(i) + m(i+1), m(0) = 0; checked at the last residue of every chain)"
    R.add("pctResiduesNoOwnShift", P(100 * no_own / tot), "share of scored residues without a shift of their own", src_k, "r2")  # fmt: skip


def sec_supp_figs_revision(C):
    """Numbers of Supplementary Figs. S6 and S8, produced in the Supplementary.tex revision (31 Oct).

    Computed with the figures' own functions (scripts/figures/paper/supp_s6_rereferencing.py and
    supp_s8_replicate_gallery.py), so legend and artwork quote one analysis. S6d reads the
    recovery experiment from its cache (<cache>/paper_figs/s6_recovery.json, keyed by the
    release, the scoring code and the experiment's code and settings); --refresh reruns it
    (about 2-4 min)."""
    s6 = paper("supp_s6_rereferencing")
    s8 = paper("supp_s8_replicate_gallery")
    # S6c: LACS reimplementation vs the BMRB's LACS reports
    df = s6.sp.load_main(
        ["id", "entry_id", "st_id"] + [lacs_off_ppm_col(a) for a in ATOMS]
    )
    df["entry_id"] = df.entry_id.astype(str)
    _, _, info = s6.lacs_comparison(df)
    src6c = "data/external/bmrb_lacs/bmr<ID>_LACS.str (negated, MATLAB sign) x Parquet lacs_off_<A>_ppm, entries with exactly one scored chain (supp_s6_rereferencing.lacs_comparison)"
    R.add("nLacsBmrbReports", I(info["n_reports"]), "LACS reports distributed by the BMRB (local copies parsed)", src6c, "off")  # fmt: skip
    R.add("nLacsBmrbEntries", I(info["n_single_chain_entries_with_report"]), "entries with exactly one scored chain and a BMRB LACS report (compared in Supplementary Fig. S6c)", src6c, "off")  # fmt: skip
    # S6d: offset recovery on deposited shifts
    _, rinfo = s6.run_recovery(C.refresh)
    R.add("seedOffsetRecovery", str(int(rinfo["seed"])), "random seed of the chain sample of the offset-recovery experiment (Supplementary Fig. S6d)", "supp_s6_rereferencing.REC_SEED", "par")  # fmt: skip
    R.add("nOffsetRecoveryChains", I(rinfo["n_sampled"]), "chains sampled for the offset-recovery experiment", "supp_s6_rereferencing.REC_N_CHAINS", "par")  # fmt: skip
    R.add("minOffsetRecoveryScored", I(rinfo["min_scored"]), "minimum scored residues of a chain eligible for the offset-recovery sample", "supp_s6_rereferencing.REC_MIN_SCORED", "par")  # fmt: skip
    R.add("nOffsetRecoveryPool", I(rinfo["pool_size"]), "released chains with at least \\minOffsetRecoveryScored scored residues (the sampling pool)", "Parquet n_scored", "off")  # fmt: skip
    R.add("thrOffsetRecoveredPpm", F(0.1, 1), "an added offset counts as recovered when the chain's total offset changes by the added value within this tolerance (ppm)", "supp_s6_rereferencing.recovery_summary", "par")  # fmt: skip

    # S8d: seeded gallery of replicate groups
    # the eligible count excludes the sequences of panels a-c, as the figure does
    g8 = s8.load()
    _, n_elig = s8.gallery(
        g8, s8.shown_sequences(g8.set_index("id"), s8.case_clusters(g8))
    )
    R.add("seedReplicateGallery", str(int(s8.GALLERY_SEED)), "random seed of the replicate-group gallery (Supplementary Fig. S8d)", "supp_s8_replicate_gallery.GALLERY_SEED", "par")  # fmt: skip
    R.add("nReplicateGallery", I(s8.N_GALLERY), "replicate groups drawn for the gallery", "supp_s8_replicate_gallery.N_GALLERY", "par")  # fmt: skip
    R.add("minReplicateGalleryEntries", I(s8.MIN_ENTRIES), "minimum entries contributing non-bound chains of one exact sequence for the gallery draw", "supp_s8_replicate_gallery.MIN_ENTRIES", "par")  # fmt: skip
    R.add("nReplicateGalleryEligible", I(n_elig), "sequences whose non-bound chains come from at least \\minReplicateGalleryEntries entries (the gallery's sampling frame)", "Parquet sequence, entry_id, is_bound (supp_s8_replicate_gallery.gallery)", "r2")  # fmt: skip
    R.add("caseClusterIdentity", P(100 * s8.MIN_FIDENT, 0), "minimum sequence identity of a case-study cluster member to the seed chain (mmseqs easy-search; sec_ubiquitin and Supplementary Fig. S8a-c)", "supp_s8_replicate_gallery.MIN_FIDENT (make_numbers case_members)", "par")  # fmt: skip
    R.add("caseClusterCoverage", P(100 * s8.MIN_COV, 0), "minimum query and target coverage of a case-study cluster member", "supp_s8_replicate_gallery.MIN_COV (make_numbers case_members)", "par")  # fmt: skip


def _num_or_int(x, nd: int = 1) -> str:
    """An integer when x is integral, else x with ``nd`` decimals (temperatures, k)."""
    x = float(x)
    return I(x) if abs(x - round(x)) < 1e-6 else F(x, nd)


def sec_story_blueprint(C):
    """Numbers new in the story blueprint (reports/story/STORY_BLUEPRINT.md, 10.2; 12 Nov 2026).

    (1) Repeated measurements over ALL chains (Fig. 2d, R2): exact sequences measured in >= 2
        entries (release_stats.repeat_stats).
    (2) Exact-sequence alpha-synuclein (R7 topic sentence) and ubiquitin (Fig. 2d label); these
        count one exact sequence, not the MMseqs2 case clusters of \\nCase*.
    (4) Single-study one-factor pairs (Fig. 4b, Supplementary Table 14):
        fig3_replicates.one_factor_pairs (rule in its docstring; deposited pH, temperature and
        ionic strength only); the table is written to <fig-dir>/fig3_data/.
    The test-set ceilings \\rhoSqrtRepTest* are added beside \\rhoRepTest* (sec_results_b_revision)."""
    rs_ = paper("release_stats")
    df = C.df
    st = rs_.repeat_stats(df)
    src1 = "Parquet sequence, entry_id (all chains); scripts/figures/paper/release_stats.py repeat_stats / repeat_histogram (Fig. 2d)"
    R.add("nSeqsMultiEntry", I(st["n_seqs_multi_entry"]), "exact sequences measured in two or more BMRB entries (all chains of the release)", src1, "r1")  # fmt: skip
    assert R.value("nSequencesScored").replace(",", "") == str(st["n_sequences"])
    src2 = "Parquet sequence == release_stats.ASYN / UBQ (exact sequence; all chains, bound included)"
    R.add("nChainsASynExact", I(st["n_chains_asyn_exact"]), "chains with the exact human alpha-synuclein sequence (UniProt P37840, 140 aa; = the CheZOD117 chain 6968_1_1_1)", src2, "r5")  # fmt: skip
    R.add("nEntriesASynExact", I(st["n_entries_asyn_exact"]), "BMRB entries behind those chains", src2, "r5")  # fmt: skip
    assert R.value("nUbqEntries").replace(",", "") == str(st["n_entries_ubq_exact"])

    # (4) single-study one-factor pairs
    fr = paper("fig3_replicates")
    D = rep_data(C)
    out_csv = C.fig_dir / "fig3_data" / fr.ONE_FACTOR_CSV
    Pp = fr.one_factor_pairs(D, out_csv=out_csv)
    src4 = (f"scripts/figures/paper/fig3_replicates.py one_factor_pairs (blueprint 6.5: one study, one factor, deposited pH / T / ionic "
            f"strength, clean state, >= {fr.ONE_FACTOR_MIN_RES} co-scored residues; unfiltered labels); table: Figures/paper/fig3_data/{fr.ONE_FACTOR_CSV}")  # fmt: skip
    R.add("nOneFactorPairs", I(len(Pp)), "single-study replicate pairs that differ in exactly one factor, pH or temperature (Fig. 4b denominator; Supplementary Table 14)", src4, "r4")  # fmt: skip
    R.add("nOneFactorSeqs", I(Pp.sequence.nunique()), "distinct sequences behind the one-factor pairs", src4, "r4")  # fmt: skip
    R.add("nOneFactorStudies", I(Pp.citation_title.str.casefold().nunique()), "distinct studies (citation titles) behind the one-factor pairs", src4, "r4")  # fmt: skip
    R.add("medAbsDGOneFactorPairs", F(Pp.mean_absdg.median(), 3), "median over the one-factor pairs of the per-pair mean |dG| over co-scored residues (the measure of the condition comparison, Fig. 4a)", src4, "r4")  # fmt: skip
    R.add("nOneFactorPairsRanked", I(int(Pp.rankable.sum())), f"one-factor pairs that rank (a crossing run of residues with k >= {fr.RANK_K_MIN} in both chains; median k within {fr.RANK_DK_MAX:g})", src4, "r4")  # fmt: skip
    top = fr.top_one_factor_pair(Pp)
    if top is None:
        raise SystemExit("fig3_replicates.top_one_factor_pair: no pair ranks")
    R.add("tempOneFactorTopA", _num_or_int(top.temperature_a), "temperature (K) of the first chain of the top-ranked one-factor pair", src4, "r4")  # fmt: skip
    R.add("tempOneFactorTopB", _num_or_int(top.temperature_b), "temperature (K) of the second chain of the top-ranked one-factor pair", src4, "r4")  # fmt: skip
    R.add("resOneFactorTopRunStart", I(top.cross_start), "first residue (sequence position) of that run", src4, "r4")  # fmt: skip
    R.add("resOneFactorTopRunEnd", I(top.cross_end), "last residue (sequence position) of that run", src4, "r4")  # fmt: skip
    # the longest well-measured run that crosses the other way (author review ME-79, 14 Dec 2026)
    ga, gb = D.G_unf[top.a], D.G_unf[top.b]
    ka, kb = np.asarray(D.K_unf[top.a], float), np.asarray(D.K_unf[top.b], float)
    cross_a, cross_b = fr.crossing_masks(ga, gb)
    other = cross_b if top.disordered_in == top.a else cross_a
    with np.errstate(invalid="ignore"):
        runs = fr._runs(other & (ka >= fr.RANK_K_MIN) & (kb >= fr.RANK_K_MIN))
    if not runs:
        raise SystemExit(
            "make_numbers: the top one-factor pair has no run crossing the other way"
        )
    s_rev, e_rev = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
    R.add("resOneFactorTopRevRunStart", I(s_rev + 1), "first residue of the longest run that crosses the other way in the top-ranked one-factor pair (disordered at the second temperature, ordered at the first)", src4, "r4")  # fmt: skip
    R.add("resOneFactorTopRevRunEnd", I(e_rev + 1), "last residue of that run", src4, "r4")  # fmt: skip
    R.add("absDGOneFactorTop", F(top.mean_absdg, 3), "per-pair mean |dG| of the top-ranked pair", src4, "r4")  # fmt: skip


def sec_review_science(C):
    """Numbers of the science review (reports/story/review/science.md; 12 Nov 2026).

    (1) Is the condition effect a study effect? The pairs of the condition comparison (Fig. 4a;
        fig3_replicates.condition_pairs, deposited pH and temperature only) split by study:
        within one study = the two entries share a normalised citation title or DOI;
        across studies = comparable on a key both carry, nothing shared
        (fig3_replicates.study_condition_pairs). Medians and ratios with sequence-bootstrap
        CIs (fig3_replicates.boot_study_conditions, matched="class": the main analysis's
        shift-count matching repeated within each study class -- different-condition pairs
        re-weighted to that class's same-condition |dk| profile, and across-study
        same-condition pairs to the within-study ones). Sensitivity: research group (same
        study OR a shared depositor, _Entry_author, against neither). Pair table:
        <fig-dir>/fig3_data/<STUDY_CSV>.
    (2) Fig. 1b: chains that qualify under the example rule (fig1b_record.select_example).
    (4) Fig. 5c like-for-like: the ridge baseline's Spearman rho on exactly the residue pairs
        behind each replicate ceiling (each test chain weighted by its number of replicate
        pairs), per training tier, and the lower 95 % bound of ceiling minus ridge rho from
        the ceiling's own bootstrap: the homology components of the test set
        (supp_s10_baselines.resample_units, as Fig. 5c) resampled with all their test chains'
        pairs, same seed and draws (supp_s10_baselines.replicate_rows, unrounded: the rows of
        kinds REP_KIND and GAP_KIND that Fig. 5c draws)."""
    fr = paper("fig3_replicates")
    D = rep_data(C)
    Cp = cond_pairs(C)
    Sp = fr.study_condition_pairs(D, Cp)
    out_csv = C.fig_dir / "fig3_data" / fr.STUDY_CSV
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keep = ["sequence", "cond", "study", "shared_author", "a", "b", "dph", "dT", "mean_absdk", "n", "pair_mean_absdg"]  # fmt: skip
    Sp[keep].round({"dph": 3, "dT": 2, "mean_absdk": 3, "pair_mean_absdg": 4}).to_csv(out_csv, index=False)  # fmt: skip
    b = fr.boot_study_conditions(Sp, matched="class")
    src = (f"scripts/figures/paper/fig3_replicates.py study_condition_pairs + boot_study_conditions(matched='class'); the Fig. 4a pairs "
           f"(condition_pairs, deposited pH and T) split by a shared citation title or DOI; 1,000 sequence bootstraps; table Figures/paper/fig3_data/{fr.STUDY_CSV}")  # fmt: skip
    CT = {"same": "Same", "different": "Diff"}
    ratio_defs = {
        "condRatioWithinStudy": ("cond_within", "ratio of median per-pair |dG|, different / same conditions, pairs from ONE study (shift-count matched within the class)"),
        "condRatioAcrossStudy": ("cond_across", "same ratio, pairs from DIFFERENT studies"),
        "studyRatioSameCond": ("study_same", "ratio of median per-pair |dG|, different studies / one study, same conditions (across-study pairs re-weighted to the within-study |dk| profile)"),
    }  # fmt: skip
    for mac, (k, d_) in ratio_defs.items():
        rr = b["ratios"][k]
        R.add(mac, F(rr["est"], 2), d_, src, "r4")  # fmt: skip
        R.add(f"{mac}Lo", F(rr["lo"], 2), "lower 95 % sequence-bootstrap bound of that ratio", src, "r4")  # fmt: skip
        R.add(f"{mac}Hi", F(rr["hi"], 2), "upper 95 % sequence-bootstrap bound of that ratio", src, "r4")  # fmt: skip

    # sensitivity: research group
    def _group(study, shared):  # one group: one study or a shared depositor
        if study is None or (isinstance(study, float) and np.isnan(study)):
            return None
        if study == "within" or shared == True:  # noqa: E712 -- shared is True / False / NaN
            return "within"
        return "across" if shared == False else None  # noqa: E712

    G_ = Sp.copy()
    G_["study"] = [_group(st_, sh_) for st_, sh_ in zip(Sp.study, Sp.shared_author)]
    bg = fr.boot_study_conditions(G_, matched="class")
    srcg = (
        src
        + "; research group: one study OR a shared depositor (_Entry_author family name + first initial; paper_raw_scan.entry_authors) against neither"
    )
    rr = bg["ratios"]["study_same"]
    R.add("groupRatioSameCond", F(rr["est"], 2), "ratio of median per-pair |dG|, no shared depositor or study / one group, same conditions", srcg, "r4")  # fmt: skip
    R.add("groupRatioSameCondLo", F(rr["lo"], 2), "lower 95 % sequence-bootstrap bound of that ratio", srcg, "r4")  # fmt: skip
    R.add("groupRatioSameCondHi", F(rr["hi"], 2), "upper 95 % sequence-bootstrap bound of that ratio", srcg, "r4")  # fmt: skip
    for c_ in ("same", "different"):
        cell = bg["cells"][(c_, "across")]
        R.add(f"nCondPairs{CT[c_]}AcrossGroup", I(cell["n_pairs"]), f"{c_}-condition pairs whose entries share no depositor and no study", srcg, "r4")  # fmt: skip

    # (2) Fig. 1b example rule
    f1b = paper("fig1b_record")
    cid, tab = f1b.select_example()
    src2 = "scripts/figures/paper/fig1b_record.py select_example (rule in its RULE dict; Methods)"
    R.add("nFigOneBQualifying", I(len(tab)), "chains that qualify for the Fig. 1b example under its selection rule (the example is the top-ranked one)", src2, "r1")  # fmt: skip
    R.add("idFigOneBExample", S(cid), "the chain shown in Fig. 1b (top of the ranked qualifying chains)", src2, "r1")  # fmt: skip

    # (4) Fig. 5c like-for-like check of the replicate ceiling, resampled by homology
    # component as Fig. 5c (supp_s10_baselines.resample_units)
    s10 = paper("supp_s10_baselines")
    preds = s10_preds(C)
    pairs = test_pairs(C)
    units = memo(C, "s10_resample_units", lambda: s10.resample_units(s10_frame(C)))
    rows = s10.replicate_rows(preds, pairs, s10.N_BOOT, units)
    src4 = ("scripts/figures/paper/supp_s10_baselines.py predictions + test_ceiling_pairs; ridge rho on the residue pairs behind the ceiling "
            "(replicate_rows, unrounded); 95 % bound: homology components of the test sets resampled with all their test chains' "
            "pairs (resample_units, boot_rho; the ceiling's seed and draws)")  # fmt: skip
    for name, T in zip(s10.TESTS.values(), ("TriZOD", "CheZOD")):
        rep = rows[(rows.test_set == name) & (rows.kind == s10.REP_KIND)]
        gap = rows[(rows.test_set == name) & (rows.kind == s10.GAP_KIND)]
        assert len(rep) == len(gap) == len(TIERS), (name, len(rep), len(gap))
        R.add(f"baseRidgeRhoOnRepMin{T}", F(rep.rho.min(), 3), f"{name}: lowest Spearman rho of the ridge baseline across the four training tiers, on exactly the residue pairs behind the replicate ceiling \\rhoSqrtRepTest{T} (like-for-like)", src4, "r5")  # fmt: skip
        R.add(f"baseRidgeRhoOnRepMax{T}", F(rep.rho.max(), 3), f"{name}: highest such rho across the four training tiers", src4, "r5")  # fmt: skip
        R.add(f"ceilGapOnRepLo{T}", F(gap.lo.min(), 3), f"{name}: lowest (over tiers) lower 95 % bound of ceiling minus ridge rho on the same residue pairs and bootstrap draws, homology components resampled (> 0: the ceiling lies above the baseline)", src4, "r5")  # fmt: skip
        # the bracket of Fig. 3c since 10 Dec 2026 (results-story redesign): the gap of the
        # drawn training tier, with its own interval (the macros above span all four tiers)
        gm = gap[gap.train_tier == s10.DRAWN_TIER]
        assert len(gm) == 1, (name, len(gm))
        gm = gm.iloc[0]
        tier = s10.DRAWN_TIER
        R.add(f"ceilGapModerate{T}", F(gm.rho, 2), f"{name}: ceiling minus ridge rho on the ceiling's residue pairs, ridge trained on the {tier} tier (the bracket of Fig. 3c)", src4, "r5")  # fmt: skip
        R.add(f"ceilGapModerateLo{T}", F(gm.lo, 2), f"{name}: lower 95 % bound of that {tier}-tier gap (homology components resampled)", src4, "r5")  # fmt: skip
        R.add(f"ceilGapModerateHi{T}", F(gm.hi, 2), f"{name}: upper 95 % bound of that {tier}-tier gap", src4, "r5")  # fmt: skip


def sec_results_story(C):
    """Numbers of the Results and figure redesign of 10 Dec 2026 (results-story review,
    publication/notes/results-story-2026-12-10/REPORT.md; author decisions 1a-9a).

    (1) Fig. 2d: chains whose exact sequence was measured in two or more BMRB entries
        (release_stats.repeat_stats, all chains, bound included; the bracket of the panel).
    (2) R6 and Fig. 4a: the condition tolerances of the replicate comparison
        (fig3_replicates.SAME, DIFF), so the text defines "same" and "different"
        conditions with the code's values.
    (3) Fig. 4d: the alpha-synuclein pair, free and on lipid bicelles in one study
        (fig4_membrane.py; its checks fail loudly if the pair stops qualifying).
    (4) Fig. 1d: the held-out chains without a training alignment at the bit floor, the
        count beside the scatter (fig3c_split.held_out; 11 Dec 2026, author note C1)."""
    rs_ = paper("release_stats")
    st = rs_.repeat_stats(C.df)
    src1 = "Parquet sequence, entry_id (all chains); scripts/figures/paper/release_stats.py repeat_stats (Fig. 2d bracket)"
    R.add("nChainsMultiEntry", I(st["n_chains_multi_entry"]), "chains whose exact sequence was measured in two or more BMRB entries (all chains of the release, bound included)", src1, "r1")  # fmt: skip
    R.add("pctChainsMultiEntry", P(100 * st["n_chains_multi_entry"] / st["n_chains"], 0), "share of all chains whose exact sequence was measured in two or more BMRB entries", src1, "r1")  # fmt: skip

    fr = paper("fig3_replicates")
    src2 = "scripts/figures/paper/fig3_replicates.py SAME / DIFF (condition_pairs)"
    R.add("thrSameCondDpH", F(fr.SAME["dph"], 1), "replicate pairs at the same conditions: deposited pH within this many units", src2, "r4")  # fmt: skip
    R.add("thrSameCondDT", _num_or_int(fr.SAME["dT"]), "replicate pairs at the same conditions: deposited temperature within this many K", src2, "r4")  # fmt: skip
    R.add("thrDiffCondDpH", _num_or_int(fr.DIFF["dph"]), "replicate pairs at different conditions: deposited pH at least this many units apart (or the temperature below)", src2, "r4")  # fmt: skip
    R.add("thrDiffCondDT", _num_or_int(fr.DIFF["dT"]), "replicate pairs at different conditions: deposited temperature at least this many K apart (or the pH above)", src2, "r4")  # fmt: skip

    # (3) Fig. 4d: alpha-synuclein free and on lipid bicelles in one study, at one pH and
    # temperature (fig4_membrane: the checks and the selection rule are the panel's own)
    fm = paper("fig4_membrane")
    A = fm.load()
    fm.check_pair(A)
    nm = fm.numbers(A, fm.profiles(A), fm.selection(A))
    src3 = "Parquet via scripts/figures/paper/fig4_membrane.py (numbers; rule in selection); Figures/paper/fig4_data/fig4d_membrane_numbers.json"
    f, m = nm["free"], nm["membrane"]
    assert (f["ph"], f["temperature"]) == (m["ph"], m["temperature"]), (f, m)
    lo, hi = fm.N_REGION
    nreg, tail = f"res_{lo}_{hi}", f"res_{fm.TAIL[0]}_{fm.TAIL[1]}"
    R.add("asynPairFreeEntry", S(f["bmrb"]), "BMRB entry of the free alpha-synuclein chain of Fig. 4d", src3, "r4")  # fmt: skip
    R.add("asynPairBicelleEntry", S(m["bmrb"]), "BMRB entry of the alpha-synuclein chain on DHPC/DMPG/PIP2 bicelles of Fig. 4d (same study)", src3, "r4")  # fmt: skip
    R.add("asynPairPH", F(f["ph"], 1), "deposited pH of both Fig. 4d chains", src3, "r4")  # fmt: skip
    R.add("asynPairT", _num_or_int(f["temperature"]), "deposited temperature (K) of both Fig. 4d chains", src3, "r4")  # fmt: skip
    R.add("asynRegionEnd", I(hi), "last residue of the N-terminal region summarised for Fig. 4d (residues 1 to this)", src3, "r4")  # fmt: skip
    R.add("asynTailStart", I(fm.TAIL[0]), "first residue of the C-terminal tail summarised for Fig. 4d", src3, "r4")  # fmt: skip
    for tag, c in (("Free", f), ("Bicelle", m)):
        R.add(f"asynMeanGRegion{tag}", F(c[nreg]["mean_G"], 2), f"mean G over residues {lo}-{hi}, {tag.lower()} chain of Fig. 4d", src3, "r4")  # fmt: skip
        R.add(f"asynOrderedRegion{tag}", I(c[nreg]["n_ordered"]), f"residues {lo}-{hi} with G < {G_DIS_TXT} (the binary cut, the one line of Fig. 4b-d since 11 Dec 2026), {tag.lower()} chain of Fig. 4d", src3, "r4")  # fmt: skip
        R.add(f"asynLabelledRegion{tag}", I(c[nreg]["n_labelled"]), f"labelled residues among {lo}-{hi}, {tag.lower()} chain of Fig. 4d", src3, "r4")  # fmt: skip
        R.add(f"asynMeanGTail{tag}", F(c[tail]["mean_G"], 2), f"mean G over the tail (residues {fm.TAIL[0]}-{fm.TAIL[1]}), {tag.lower()} chain of Fig. 4d", src3, "r4")  # fmt: skip
    ex = nm["exact_sequence_chains"]
    R.add("nChainsASynMembrane", I(ex["all"]["true"]), "exact-sequence alpha-synuclein chains from membrane-mimetic samples (all chains)", src3, "r4")  # fmt: skip
    R.add("nChainsASynMembraneTolerant", I(ex["by_tier"]["tolerant"]["true"]), "of these, chains in the tolerant tier (none in moderate or strict)", src3, "r4")  # fmt: skip
    assert ex["by_tier"]["moderate"]["true"] == ex["by_tier"]["strict"]["true"] == 0, ex
    R.add("nChainsASynExcluded", I(ex["split"].get("excluded", 0)), "exact-sequence alpha-synuclein chains in split excluded (all but the CheZOD117 test chain)", src3, "r4")  # fmt: skip

    # (4) Fig. 1d: the count right of the scatter (fig3c_split.draw_a: held-out chains whose
    # best alignment to a training representative scores below the bit floor, or none)
    f3c = paper("fig3c_split")
    _, _, _, _, _, P4, _ = f3c.held_out()
    test4 = P4.set.isin(list(f3c.SET_STYLE))
    src4 = "scripts/figures/paper/fig3c_split.py held_out (the search of Fig. 1d; drawn = best alignment >= the bit floor)"
    R.add("nTestNoHitFigD", I(int((test4 & ~P4.drawn).sum())), f"held-out chains (TriZOD397 and CheZOD117) without an alignment of >= {f3c.BITS_MIN:g} bits to a training representative: the count beside the Fig. 1d scatter", src4, "r1")  # fmt: skip


if __name__ == "__main__":
    main()

"""Step 1-4 of the G-threshold calibration: chain filter, UniProt per chain
(the release's choice), residue mapping, reference labels.

Writes <base>/out/residues.parquet (one row per scored, mapped, labelled residue),
out/chains_filtered.parquet and out/counts_mapping.json (counts at every step, the
inputs and their SHA-256). The UniProt accessions of a chain are the release's
(:func:`chain_accessions`: the evidence tiers walked with the sequence check of
``trizod.bmrb.uniprot_map.choose_chain``, without the release's MMseqs2 sequence
search) on the dated UniProt file the release reads (--uniprot-source, written by
scripts/fetch_uniprot_sequences.py): secondary and merged accessions resolve to their
active successors, and accessions the file lacks are listed in the log and
counts_mapping.json and skipped, as the release build does. The other downloads
(DisProt, SIFTS, wwPDB entry types) are read from <base>/downloads. The script never
downloads.

Run (code checkout root; TRIZOD_DATA_ROOT = the checkout that holds data/):
  uv run --with pyarrow python <this file> --base <new dated label folder>
      [--release <label-build Parquet>] [--bmrb-dir <snapshot>] [--xref-sources <dir>]
      [--uniprot-source <dated UniProt folder>]
Each run gets its own dated folder (data/interim/threshold-calibration-<date>); there is no
default, so a run never overwrites the labels of an earlier one. Copy downloads/ of the
previous run into it (cp -Rp keeps the retrieval times) to reuse its files.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from trizod.bmrb import uniprot_map as um
from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xref_sources as xs
from trizod.bmrb import xrefs as xr
from trizod.dataset import release_info as ri
from trizod.provenance import file_sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import data_root, label_release

# Data root: the checkout that holds data/ (set TRIZOD_DATA_ROOT when running from a worktree).
ROOT = data_root()
PARQUET = label_release()
BMRB_DIR = ROOT / "data" / "raw" / "bmrb_entries_2026-11-11"
SOURCES_DIR = ROOT / "data" / "external" / "xref_sources" / "2026-11-13"
UNIPROT_DIR = ROOT / ri.UNIPROT_SOURCE
PROCESSES = 12

# The label filter, on top of the release's choice of accessions (uniprot_map: >= 80 %)
MIN_IDENTITY = 0.95  # over aligned positions
MIN_COVERAGE = 0.50  # of the chain's scored residues

# DisProt positive terms: IDPO "disorder" and its child terms (current IDPO IDs;
# IDPO:00076/00077/00078 in the old numbering used by CAID).
DISPROT_POS = {"IDPO:0000002", "IDPO:0000003", "IDPO:0000004"}

DENATURED_STATES = {
    "denatured",
    "unfolded",
    "partially denatured",
    "partially unfolded",
}


def log(*a):
    """Print at once (the steps run for minutes)."""
    print(*a, flush=True)


# ----------------------------------------------------------------- chain filter
def chain_filter(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Unbound native solution chains without a membrane mimetic, with scored residues.
    Returns the kept chains and the chain count after each rule."""
    counts = {"all_chains": len(d)}
    ps = d.physical_state.fillna("").str.strip().str.lower()
    rules = [
        ("is_bound False", ~d.is_bound.astype(bool)),
        (
            "physical_state not in {denatured, unfolded, partially denatured, partially unfolded}",
            ~ps.isin(DENATURED_STATES),
        ),
        ("cosolvent_evidence False", ~d.cosolvent_evidence.astype(bool)),
        ("membrane_mimetic null", d.membrane_mimetic.isna()),
        ("sample_state_evidence == solution", d.sample_state_evidence == "solution"),
        ("n_scored > 0", d.n_scored > 0),
    ]
    keep = np.ones(len(d), bool)
    for name, m in rules:
        keep &= m.to_numpy()
        counts[f"after: {name}"] = int(keep.sum())
    f = d[keep].copy()
    counts["kept_by_split"] = f.split.value_counts().to_dict()
    return f, counts


# ------------------------------------------------------------------ xrefs (mp)
def _read(task):
    """(entry_id, its cross-references), or (entry_id, None) for an unreadable entry (a
    Pool task)."""
    bmrb_dir, entry_id = task
    try:
        return entry_id, xr.read_entry_xrefs(bmrb_dir, entry_id)
    except (OSError, ValueError):
        return entry_id, None


def load_xrefs_mp(bmrb_dir, entry_ids):
    """The cross-references of every readable entry of ``entry_ids`` (in parallel)."""
    with Pool(PROCESSES) as p:
        res = p.map(_read, [(bmrb_dir, e) for e in sorted(entry_ids)], chunksize=20)
    return {e: x for e, x in res if x is not None}


def chain_accessions(f: pd.DataFrame, xrefs: dict, external, uni) -> tuple:
    """The release's UniProt accessions of each chain of ``f`` (entry_id, entity_id,
    sequence), as the release build chooses them: the chain's links (with the dated
    external sources, ``external``; ``xref_sources.chain_links``) and the first evidence
    tier with a consistent accession (``uniprot_map.choose_chain``); a chain whose first
    tier names a partner's accession falls through to the next. The release's MMseqs2
    sequence search for chains left without one is not run here. Returns ``(accessions,
    sources, candidates)``: the kept (active) accessions and their ``uniprot_source`` per
    chain, and every candidate accession seen."""
    cache: dict = {}  # alignments, shared by every chain
    accs, srcs, candidates = [], [], set()
    for eid, ent, seq in zip(
        f.entry_id.astype(str), f.entity_id.astype(str), f.sequence
    ):
        ex = xrefs.get(eid)
        if ex is None:
            accs.append([])
            srcs.append(None)
            continue
        links = xs.chain_links(ex, ent, eid, seq, external)
        candidates.update(a for _, tier in ex.uniprot_tiers(links) for a in tier)
        c = um.choose_chain(seq, ex, links, uni, cache=cache)
        accs.append(c.accessions)
        srcs.append(c.source)
    return accs, srcs, candidates


# ---------------------------------------------------------------- downloads
def record_download(dl, name, url, path, manifest, note=None):
    """Record one downloaded file in ``manifest`` under ``name``: URL, path below ``dl``,
    retrieval time (the file's mtime), size and SHA-256."""
    path = Path(path)
    manifest[name] = {
        "url": url,
        "path": str(path.relative_to(dl)),
        # file mtime = time the download (or last append) finished
        "retrieved": datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    if note:
        manifest[name]["note"] = note


# ----------------------------------------------------------------- alignment
AA = re.compile("[^ACDEFGHIKLMNPQRSTVWY]")


def align_map(task):
    """-> (chain_id, acc, identity over aligned pairs, coverage of scored
    residues by identical aligned residues, {chain_idx: uniprot_pos 1-based}).

    The release's chain-to-UniProt alignment (``trizod.bmrb.uniprot_map.align``:
    ``trizod.align.local_align``, BLOSUM62, gap open 11 / extend 1, the
    mismatch-dominated ends trimmed, so a tag the local alignment runs into
    neither lowers the identity nor maps a tag residue onto a UniProt label),
    on the sequences with every letter but the 20 amino acids read as X. Only
    identical residues are mapped."""
    cid, acc, cseq, useq, scored = task
    c, u = AA.sub("X", cseq), AA.sub("X", useq)
    positions = um.align(c, u).positions
    pairs = [(i, p - 1) for i, p in enumerate(positions) if p is not None]
    m = {i: j + 1 for i, j in pairs if c[i] == u[j] and c[i] != "X"}
    ident = len(m) / len(pairs) if pairs else 0.0
    ss = set(scored)
    mp = {i: p for i, p in m.items() if i in ss}
    cov = len(mp) / len(ss) if ss else 0.0
    return cid, acc, ident, cov, mp


# ------------------------------------------------------------- references
def load_disprot(dl):
    """DisProt of ``dl``: sequence and positive (IDPO disorder, not obsolete) regions per
    accession, the region count per term, and the latest region release tag."""
    with (dl / "disprot" / "disprot_current.json").open() as fh:
        d = json.load(fh)
    regions = defaultdict(list)
    seq = {}
    n_reg = Counter()
    rel = set()
    for e in d["data"]:
        seq[e["acc"]] = e["sequence"]
        for r in e.get("regions", []):
            if r.get("released"):
                rel.add(r["released"])
            if r.get("term_id") in DISPROT_POS and not r.get("term_is_obsolete"):
                regions[e["acc"]].append((int(r["start"]), int(r["end"])))
                n_reg[r["term_id"]] += 1
    return seq, regions, dict(n_reg), max(rel)


def load_xray_ids(dl):
    """Lower-case PDB IDs of the protein entries solved by diffraction (wwPDB entry types)."""
    xray = set()
    with open(dl / "wwpdb_entry_type" / "pdb_entry_type.txt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[2] == "diffraction" and "prot" in p[1]:
                xray.add(p[0].lower())
    return xray


def _read_sifts(path, accs, xray):
    """SIFTS UniProt ranges of the X-ray chains of ``accs``: accession -> (PDB, chain) ->
    [(start, end)], 1-based on the UniProt sequence."""
    out = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(("#", "PDB\t")):
                continue
            p = line.rstrip("\n").split("\t")
            if p[2] in accs and p[0].lower() in xray:
                with contextlib.suppress(ValueError):  # no UniProt range
                    out[p[2]][(p[0], p[1])].append((int(p[7]), int(p[8])))
    return out


def mark(ranges, n):
    """Boolean mask over UniProt positions 0..n+1 (1-based use) of the ``ranges``, clipped
    to the sequence of length ``n``."""
    a = np.zeros(n + 2, bool)
    for b, e in ranges:
        b, e = max(b, 1), min(e, n)
        if e >= b:
            a[b : e + 1] = True
    return a


def reference_labels(accs_used, useqs, dp_ok, dp_regions, observed, construct):
    """Per-position labels on each UniProt sequence (int8, -1 = no label, 1-based positions):
    reference A (1 = DisProt disorder region, 0 = observed in an X-ray structure outside
    them; only where DisProt's sequence equals UniProt's, ``dp_ok``) and reference B
    (1 = in an X-ray construct but missing from every covering structure, 0 = observed).
    Returns (labA, labB), accession -> label array."""
    labA, labB = {}, {}
    for a in accs_used:
        n = len(useqs.get(a, ""))
        if not n:
            continue
        obs_any = mark([r for v in observed.get(a, {}).values() for r in v], n)
        if dp_ok.get(a):
            dis = mark(dp_regions.get(a, []), n)
            la = np.full(n + 2, -1, np.int8)
            la[obs_any & ~dis] = 0
            la[dis] = 1
            labA[a] = la
        if construct.get(a):
            cons = mark([r for v in construct[a].values() for r in v], n)
            lb = np.full(n + 2, -1, np.int8)
            lb[cons & obs_any] = 0
            lb[cons & ~obs_any] = 1
            labB[a] = lb
    return labA, labB


# ------------------------------------------------------------------- outputs
def residue_table(passing, fi, labA, labB) -> pd.DataFrame:
    """One row per labelled, scored residue: per chain and reference set the passing
    accession with the best (coverage, identity, labelled residues, accession), its mapped
    residues that carry a label. ``passing``: chain -> [(cov, ident, acc, {idx: pos})];
    ``fi``: the filtered chains indexed by id."""
    rows = []
    for cid, L in passing.items():
        r = fi.loc[cid]
        g = np.asarray(r.gscores, float)
        k = np.asarray(r.k, int)
        for setname, lab in (("A", labA), ("B", labB)):
            best = None
            for cov, ident, a, mp in L:
                if a not in lab:
                    continue
                nlab = sum(1 for p in mp.values() if lab[a][p] >= 0)
                key = (cov, ident, nlab, a)
                if nlab and (best is None or key > best[0]):
                    best = (key, a, mp)
            if best is None:
                continue
            _, a, mp = best
            for i, p in mp.items():
                y = lab[a][p]
                if y >= 0 and np.isfinite(g[i]):
                    rows.append((cid, setname, a, i, p, g[i], k[i], int(y)))
    return pd.DataFrame(
        rows, columns=["id", "set", "acc", "idx", "uniprot_pos", "G", "k", "y"]
    )


def labelled_summary(res_df: pd.DataFrame) -> dict:
    """Chains, clusters, accessions and residues (positives, negatives) per reference set
    and split."""
    summ = {}
    for (s, sp), g in res_df.groupby(["set", "split"]):
        summ[f"set {s} | {sp}"] = {
            "chains": int(g.id.nunique()),
            "clusters": int(g.cluster_repr.fillna(g.id).nunique()),
            "accessions": int(g.acc.nunique()),
            "residues": len(g),
            "positives": int(g.y.sum()),
            "negatives": int((g.y == 0).sum()),
        }
    return summ


def record_downloads(dl, dp_release) -> None:
    """Update ``dl``/MANIFEST.json with the downloads this run read (other entries kept)."""
    mpath = dl / "MANIFEST.json"
    man = json.loads(mpath.read_text()) if mpath.exists() else {}
    for name, url, path, note in [
        (
            "disprot",
            "https://disprot.org/api/search?release=current&show_ambiguous=false&show_obsolete=false&format=json&namespace=all&get_consensus=false",
            dl / "disprot" / "disprot_current.json",
            f"DisProt 'current' release; latest region release tag in file: {dp_release}",
        ),
        (
            "sifts_uniprot_segments_observed",
            "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/uniprot_segments_observed.tsv.gz",
            dl / "sifts_observed" / "uniprot_segments_observed.tsv.gz",
            "file header: 2026/11/08",
        ),
        (
            "sifts_pdb_chain_uniprot",
            "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz",
            dl / "sifts_chain_uniprot" / "pdb_chain_uniprot.tsv.gz",
            None,
        ),
        (
            "wwpdb_pdb_entry_type",
            "https://files.wwpdb.org/pub/pdb/derived_data/pdb_entry_type.txt",
            dl / "wwpdb_entry_type" / "pdb_entry_type.txt",
            "Last-Modified Fri, 06 Nov 2026 21:30:34 GMT",
        ),
    ]:
        record_download(dl, name, url, path, man, note)
    mpath.write_text(json.dumps(man, indent=1))


def parse_args(argv=None):
    """The command line: --base (required), --release, --bmrb-dir, --xref-sources and
    --uniprot-source."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--base",
        type=Path,
        required=True,
        help="the label folder: downloads/ is read, out/ is written",
    )
    ap.add_argument(
        "--release",
        type=Path,
        default=PARQUET,
        help=f"label-build Parquet (default $TRIZOD_RELEASE_PARQUET, else {PARQUET})",
    )
    ap.add_argument(
        "--bmrb-dir", type=Path, default=BMRB_DIR, help=f"snapshot (default {BMRB_DIR})"
    )
    ap.add_argument(
        "--xref-sources",
        type=Path,
        default=SOURCES_DIR,
        help=f"dated cross-reference sources (default {SOURCES_DIR})",
    )
    ap.add_argument(
        "--uniprot-source",
        type=Path,
        default=UNIPROT_DIR,
        help="dated UniProt folder of scripts/fetch_uniprot_sequences.py, the one the "
        f"release reads (default {UNIPROT_DIR})",
    )
    return ap.parse_args(argv)


def main(argv=None):
    """Steps 1-4: filter the chains, choose and align their UniProt accessions, label the
    UniProt positions and write the residue table, the filtered chains and the counts."""
    a = parse_args(argv)
    dl, out = a.base / "downloads", a.base / "out"
    out.mkdir(parents=True, exist_ok=True)
    counts = {
        "inputs": {
            "release": {"path": str(a.release), "sha256": file_sha256(a.release)},
            "bmrb_dir": str(a.bmrb_dir),
            "bmrb_snapshot_sha256": file_sha256(a.bmrb_dir / "BMRB_SNAPSHOT.json"),
            "xref_sources": str(a.xref_sources),
            "xref_sources_manifest_sha256": file_sha256(
                a.xref_sources / "MANIFEST.json"
            ),
        }
    }
    uni = us.UniProtSequences.load(a.uniprot_source)  # SHA-256 checked
    counts["inputs"]["uniprot_source"] = {
        "path": str(a.uniprot_source),
        "manifest_sha256": file_sha256(a.uniprot_source / us.MANIFEST),
        **uni.provenance(),
    }
    d = pd.read_parquet(
        a.release,
        columns=[
            "id",
            "entry_id",
            "entity_id",
            "sequence",
            "gscores",
            "k",
            "mask",
            "n_scored",
            "split",
            "train_tier",
            "pool_tier",
            "cluster_repr",
            "is_bound",
            "physical_state",
            "cosolvent_evidence",
            "sample_state_evidence",
            "membrane_mimetic",
            "ph",
            "temperature",
        ],
    )
    f, c = chain_filter(d)
    counts["chain_filter"] = c
    f["n_scored_masked"] = [int(np.asarray(m, bool).sum()) for m in f["mask"]]
    counts["chain_filter"]["scored_residues_after_filter"] = int(
        f.n_scored_masked.sum()
    )
    log(json.dumps(c, indent=1))

    # ---- 1. UniProt per chain: the release's choice (chain_accessions), on the dated
    # UniProt file; the label filter (MIN_IDENTITY, MIN_COVERAGE) applies on top in step 2
    entry_ids = set(f.entry_id.astype(str))
    t0 = time.time()
    xrefs = load_xrefs_mp(a.bmrb_dir, entry_ids)
    log(
        f"xrefs read for {len(xrefs)}/{len(entry_ids)} entries in {time.time() - t0:.0f}s"
    )
    external = xs.ExternalSources.load_for(a.xref_sources, xrefs, entry_ids)
    t0 = time.time()
    acc_col, src_col, candidates = chain_accessions(f, xrefs, external, uni)
    log(f"UniProt accessions chosen in {time.time() - t0:.0f}s")
    f["uniprot_ids"] = acc_col
    f["uniprot_source"] = src_col
    has = f.uniprot_ids.map(len) > 0
    counts["uniprot"] = {
        "entries_xrefs_read": len(xrefs),
        "entries": len(entry_ids),
        "rule": "release choice: evidence tiers + sequence check "
        "(uniprot_map.choose), without the MMseqs2 sequence search",
        "chains_with_accession": int(has.sum()),
        "chains_without_accession": int((~has).sum()),
        "source_tier_all_filtered": f.uniprot_source.fillna("none")
        .value_counts()
        .to_dict(),
        "with_accession_by_split": f[has].split.value_counts().to_dict(),
        "scored_residues_in_chains_with_accession": int(f[has].n_scored_masked.sum()),
    }
    log(json.dumps(counts["uniprot"], indent=1))

    # ---- 2. UniProt sequences (the release's dated file) + residue mapping
    # As the release (trizod.bmrb.uniprot_map): each candidate accession stands for the
    # active accessions it resolves to (itself, or the successors of a secondary, merged
    # or demerged one), which step 1 kept; one the file lacks is reported and skipped.
    cand = sorted(candidates)
    missing = [x for x in cand if x not in uni.entries]
    resolved = {x: [r for r in uni.resolve(x) if uni.sequence(r)] for x in cand}
    useqs = {x: uni.sequence(x) for L in f.uniprot_ids for x in L}
    log(
        f"UniProt ({a.uniprot_source}): {len(cand)} candidate accessions, "
        f"{len(missing)} not in the file (skipped): {' '.join(missing) or '-'}"
    )
    counts["uniprot_sequences"] = {
        "candidate_accessions": len(cand),
        "resolved_to_another_accession": sorted(
            x for x, v in resolved.items() if v and v != [x]
        ),
        "in_file_without_active_successor": sorted(
            x for x, v in resolved.items() if x in uni.entries and not v
        ),
        "n_missing_from_file": len(missing),
        "missing_from_file": missing,
        "accessions_kept": len(useqs),
    }
    tasks = []
    for cid, seq, m, accs in zip(f.id, f.sequence, f["mask"], f.uniprot_ids):
        scored = np.flatnonzero(np.asarray(m, bool)).tolist()
        for acc in accs:
            tasks.append((cid, acc, seq, useqs[acc], scored))
    t0 = time.time()
    with Pool(PROCESSES) as p:
        res = p.map(align_map, tasks, chunksize=50)
    log(f"aligned {len(tasks)} chain-accession pairs in {time.time() - t0:.0f}s")
    passing = defaultdict(list)
    n_id = n_cov = 0
    for cid, acc, ident, cov, mp in res:
        if ident < MIN_IDENTITY:
            n_id += 1
        elif cov < MIN_COVERAGE:
            n_cov += 1
        else:
            passing[cid].append((cov, ident, acc, mp))
    pf = f[f.id.isin(passing)]
    counts["mapping"] = {
        "chain_accession_pairs_aligned": len(tasks),
        "pairs_failing_identity_lt_95pct": n_id,
        "pairs_failing_coverage_lt_50pct": n_cov,
        "chains_with_accession_but_no_passing_one": int(has.sum()) - len(pf),
        "chains_mapped": len(pf),
        "chains_mapped_by_split": pf.split.value_counts().to_dict(),
        "scored_residues_in_mapped_chains": int(pf.n_scored_masked.sum()),
        "scored_residues_mapped_best_accession": int(
            sum(max(len(x[3]) for x in L) for L in passing.values())
        ),
    }
    log(json.dumps(counts["mapping"], indent=1))

    # ---- 3. references
    dp_seq, dp_regions, dp_nreg, dp_release = load_disprot(dl)
    xray = load_xray_ids(dl)
    accs_used = {x[2] for L in passing.values() for x in L}
    construct = _read_sifts(
        dl / "sifts_chain_uniprot" / "pdb_chain_uniprot.tsv.gz", accs_used, xray
    )
    observed = _read_sifts(
        dl / "sifts_observed" / "uniprot_segments_observed.tsv.gz", accs_used, xray
    )
    dp_ok = {a: dp_seq[a] == useqs.get(a) for a in accs_used & set(dp_seq)}
    counts["references"] = {
        "disprot_latest_region_release_tag": dp_release,
        "disprot_entries": len(dp_seq),
        "disprot_positive_regions_by_term": dp_nreg,
        "xray_protein_pdb_entries": len(xray),
        "mapped_accessions": len(accs_used),
        "mapped_accessions_in_disprot": len(dp_ok),
        "disprot_sequence_equals_current_uniprot": sum(dp_ok.values()),
        "disprot_sequence_differs_dropped_from_setA": sum(
            not v for v in dp_ok.values()
        ),
        "mapped_accessions_with_xray_chain": sum(
            1 for a in accs_used if construct.get(a)
        ),
        "xray_chains_for_mapped_accessions": sum(len(v) for a, v in construct.items()),
    }
    labA, labB = reference_labels(
        accs_used, useqs, dp_ok, dp_regions, observed, construct
    )

    # ---- 4. residue table; per set the best passing accession with any label
    fi = f.set_index("id")
    res_df = residue_table(passing, fi, labA, labB)
    meta = fi[
        [
            "split",
            "train_tier",
            "pool_tier",
            "cluster_repr",
            "entry_id",
            "uniprot_source",
        ]
    ]
    res_df = res_df.join(meta, on="id")
    res_df.to_parquet(out / "residues.parquet", index=False)
    summ = labelled_summary(res_df)
    counts["labelled"] = summ
    f.assign(uniprot_ids=f.uniprot_ids.map(";".join))[
        [
            "id",
            "entry_id",
            "split",
            "cluster_repr",
            "sequence",
            "ph",
            "temperature",
            "uniprot_ids",
            "uniprot_source",
            "n_scored_masked",
        ]
    ].to_parquet(out / "chains_filtered.parquet", index=False)
    (out / "counts_mapping.json").write_text(json.dumps(counts, indent=1, default=str))
    log(json.dumps(summ, indent=1))

    record_downloads(dl, dp_release)


if __name__ == "__main__":
    sys.exit(main())

"""Candidate UniProt accessions for chains that no deposited link maps.

One MMseqs2 search of every distinct chain sequence against the dated UniProt
file (``trizod.bmrb.uniprot_source``). The search only proposes: its hits go to
``trizod.bmrb.uniprot_map.choose``, which re-aligns each and keeps those that
match closely (``SEARCH_MIN_IDENTITY``). The pre-filter below is therefore
looser than that (MMseqs2 counts gaps against identity, the re-alignment does
not), and the candidates per sequence capped.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from trizod.bmrb.uniprot_source import UniProtSequences
from trizod.dataset.mmseqs import run
from trizod.io.fasta import write_fasta

#: Hits kept per query sequence, best bit score first, besides every hit tied
#: at the best score (one sequence in many entries: all of them, reviewed first).
MAX_CANDIDATES = 25
#: MMseqs2 options: sensitive pre-filter; hits at >= 50 % identity over >= 40 %
#: of the chain -- loose, since MMseqs2 counts gap columns against identity (a
#: construct with a deleted loop) and the re-alignment decides; amino acids,
#: never auto-detected (a GAGA... peptide would read as nucleotides, see
#: trizod.dataset.mmseqs).
SEARCH_OPTIONS = [
    "-s", "7.5",
    "-e", "1e-3",
    "--max-seqs", "500",
    "--min-seq-id", "0.5",
    "-c", "0.4",
    "--cov-mode", "2",
    "--dbtype", "1",
]  # fmt: skip


def search(
    chains: Iterable[str],
    seqs: UniProtSequences,
    workdir: Path,
    mmseqs: str = "mmseqs",
    threads: int | None = None,
) -> dict[str, list[str]]:
    """``sequence -> candidate accessions`` for every distinct sequence in
    ``chains``: all hits tied at the best bit score, reviewed first, then the
    next best up to :data:`MAX_CANDIDATES`. A sequence without a hit is left out."""
    queries = list(dict.fromkeys(s.upper() for s in chains if s))
    if not queries:
        return {}
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    query_fasta = workdir / "queries.fasta"
    write_fasta({f"q{i}": seq for i, seq in enumerate(queries)}, query_fasta)
    target_fasta = workdir / "uniprot.fasta"
    seqs.write_fasta(target_fasta)
    hits_tsv = workdir / "hits.tsv"
    cmd = [
        mmseqs,
        "easy-search",
        str(query_fasta),
        str(target_fasta),
        str(hits_tsv),
        str(workdir / "tmp"),
        *SEARCH_OPTIONS,
        "--format-output",
        "query,target,bits",
    ]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    run(cmd, workdir / "mmseqs.log")

    scored: dict[str, list[tuple[float, str]]] = {}
    with open(hits_tsv, newline="") as fh:
        for query, target, bits in csv.reader(fh, delimiter="\t"):
            scored.setdefault(query, []).append((float(bits), target))
    out = {}
    for query, hits in scored.items():
        hits.sort(key=lambda h: (-h[0], not seqs.is_reviewed(h[1]), h[1]))
        tied = sum(bits == hits[0][0] for bits, _ in hits)
        ranked = list(dict.fromkeys(t for _, t in hits))
        out[queries[int(query[1:])]] = ranked[: max(tied, MAX_CANDIDATES)]
    return out

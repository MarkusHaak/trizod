"""Candidate UniProt accessions for chains that no deposited link maps, and the
chain-to-UniProt mapping of one release build (:class:`UniProtMapping`).

One MMseqs2 search of every distinct chain sequence against the dated UniProt
file (``trizod.bmrb.uniprot_source``). The search only proposes: its hits go to
``trizod.bmrb.uniprot_map.choose``, which re-aligns each and keeps those that
match closely (``SEARCH_MIN_IDENTITY``). The pre-filter below is therefore
looser than that (MMseqs2 counts gaps against identity, the re-alignment does
not), and the candidates per sequence capped.
"""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from trizod import align as al
from trizod.bmrb import uniprot_map as um
from trizod.bmrb.uniprot_source import UniProtSequences
from trizod.bmrb.xrefs import EntryXrefs, Xref
from trizod.dataset.mmseqs import mmseqs_version, run, warn_mmseqs_version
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
        "mmseqs",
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


#: One chain to map: ``(sequence, its entry's links, its links)``
#: (``trizod.bmrb.xref_sources.chain_links``).
Chain = tuple[str, EntryXrefs, Sequence[Xref]]


@dataclass(frozen=True)
class MappingReport:
    """What one :meth:`UniProtMapping.choose_all` read and searched."""

    #: the UniProt file's provenance (``UniProtSequences.provenance``)
    provenance: dict
    #: accessions in the file
    accessions: int
    #: candidate accessions the file lacks, sorted
    missing: tuple[str, ...]
    #: distinct sequences searched ...
    searched: int
    #: ... and given a candidate by the search
    with_hits: int
    #: the MMseqs2 that searched (None when nothing was searched)
    mmseqs_version: str | None

    def sequences_record(self) -> dict:
        """The ``uniprot_sequences`` metadata: the file's provenance."""
        return {
            **self.provenance,
            "accessions": self.accessions,
            "missing_accessions": len(self.missing),
        }

    def search_record(self) -> dict:
        """The ``uniprot_search`` metadata: the search and the acceptance rule."""
        return {
            "tool": "mmseqs easy-search (trizod.dataset.uniprot_search)",
            "mmseqs_version": self.mmseqs_version,
            "options": list(SEARCH_OPTIONS),
            "max_candidates": MAX_CANDIDATES,
            "sequences_searched": self.searched,
            "sequences_with_candidates": self.with_hits,
            "accept": {
                "aligner": "local Smith-Waterman, BLOSUM62, gap open "
                f"{-al.GAP_OPEN:g} / extend {-al.GAP_EXTEND:g}, ends trimmed",
                "linked_min_identity": um.MIN_IDENTITY,
                "min_coverage": um.MIN_COVERAGE,
                "linked_min_aligned": um.MIN_ALIGNED,
                "search_min_identity": um.SEARCH_MIN_IDENTITY,
                "max_search_ids": um.MAX_SEARCH_IDS,
            },
        }

    def write_missing(self, path: Path) -> None:
        """One missing accession per line (the ``--accessions`` format of
        ``scripts/fetch_uniprot_sequences.py``)."""
        path.write_text("".join(f"{acc}\n" for acc in self.missing))
        print(
            f"  {len(self.missing)} candidate accessions not in the UniProt file: {path}"
        )


class UniProtMapping:
    """The chain-to-UniProt mapping of one build (``--uniprot-source``).

    :meth:`choose_all` keeps each chain's accessions from the first evidence
    tier with one that matches (``uniprot_map.choose_chain``); then searches
    the chains left without one against the same UniProt file, ONCE for the
    whole build (:func:`search`, the ``mmseqs`` on PATH; the release pins
    MMseqs2 18-8cc5c), and aligns their hits. ``search`` stands in for that
    search (tests).
    """

    def __init__(self, seqs: UniProtSequences, search: Callable | None = None):
        self.seqs = seqs
        self._search = search

    @classmethod
    def load(cls, directory: Path) -> UniProtMapping:
        """The mapping against the dated folder ``directory`` (SHA-256 checked)."""
        return cls(UniProtSequences.load(directory))

    def choose_all(
        self, chains: dict[str, Chain]
    ) -> tuple[dict[str, um.Choice], MappingReport]:
        """``id -> Choice`` for ``chains`` (``id -> (sequence, entry links,
        links)``), and the report of the run. The report's ``missing`` lists
        the candidate accessions the file lacks: add them with
        ``scripts/fetch_uniprot_sequences.py --accessions`` to a new fetch."""
        missing = sorted(
            {
                acc
                for _, entry_xrefs, links in chains.values()
                for _, accessions in entry_xrefs.uniprot_tiers(links)
                for acc in accessions
                if acc not in self.seqs.entries
            }
        )
        cache: dict = {}  # alignments, shared by every chain and both passes
        choices = {
            rid: um.choose_chain(seq, entry_xrefs, links, self.seqs, cache=cache)
            for rid, (seq, entry_xrefs, links) in chains.items()
        }
        linked = sum(bool(c.accessions) for c in choices.values())
        print(
            f"UniProt mapping: {linked}/{len(chains)} chains keep a linked "
            f"accession; {len(missing)} candidate accessions are not in the "
            "UniProt file"
        )
        unmapped = sorted(
            {
                seq.upper()
                for rid, (seq, *_) in chains.items()
                if not choices[rid].accessions
            }
        )
        hits, with_hits, version = self._run_search(unmapped)
        for rid, (seq, entry_xrefs, links) in chains.items():
            if not choices[rid].accessions:
                choices[rid] = um.choose_chain(
                    seq,
                    entry_xrefs,
                    links,
                    self.seqs,
                    hits.get(seq.upper(), ()),
                    cache=cache,
                )
        found = sum(c.source == um.SEARCH_SOURCE for c in choices.values())
        print(
            f"  searched {len(unmapped)} sequences ({with_hits} with a "
            f"candidate): {found} more chains keep a search hit"
        )
        report = MappingReport(
            provenance=self.seqs.provenance(),
            accessions=len(self.seqs.entries),
            missing=tuple(missing),
            searched=len(unmapped),
            with_hits=with_hits,
            mmseqs_version=version,
        )
        return choices, report

    def _run_search(
        self, queries: list[str]
    ) -> tuple[dict[str, list[str]], int, str | None]:
        """The search's hits, the queries with a hit, and the MMseqs2 version
        (None when there is nothing to search)."""
        if not queries:
            return {}, 0, None
        version = mmseqs_version()
        warn_mmseqs_version(found=version)
        with tempfile.TemporaryDirectory(prefix="trizod_uniprot_") as td:
            hits = (self._search or search)(queries, self.seqs, Path(td))
        return hits, sum(bool(hits.get(q)) for q in queries), version

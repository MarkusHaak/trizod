"""Which UniProt accessions a chain keeps, and the UniProt position of each residue.

A deposited or SIFTS link names a UniProt entry; it does not show that the
chain's own sequence is that protein. BMRB files can attach a binding partner's
accession to the wrong entity (BMRB 6023: calmodulin carries calcineurin's),
and an author may link the wild type of a redesigned protein. So every
candidate accession is aligned to the chain (``trizod.align``: local
Smith-Waterman with affine gaps, BLOSUM62, gap open 11 / extend 1, of equal
alignments the one Biopython's ``PairwiseAligner`` lists first; on the
canonical sequence of the dated UniProt file, ``trizod.bmrb.uniprot_source``)
and kept only if the two match (:func:`consistent`).

:func:`choose` walks the candidate tiers in their order of evidence and keeps
the first tier with a consistent accession; a chain with none may get one from
a sequence search (:data:`SEARCH_SOURCE`, ``trizod.dataset.uniprot_search``),
under a stricter identity. The kept accession's alignment gives each residue
its 1-based position in the UniProt sequence: null for a tag, a linker or an
insertion; a substituted residue keeps its position. :func:`choose_chain` is
that choice on a chain's cross-references (``trizod.bmrb.xrefs``), as the
release build and the X-ray calibration labels make it.

The alignment's ends are trimmed (``trizod.align.trim_ends``: identical pair
+1, different -3, from each end up to the lowest running score reached before
the run first has more than ``TRIM_ANCHOR`` net identical pairs). A tag the
local alignment ran into with a few chance matches stays unmapped; a
substituted cluster inside (a grafted loop) never cuts off a flank. Identity is
identical residues over the kept pairs, coverage the share of the chain's
residues paired with a UniProt residue, both in percent like the ``xrefs``
fields. Gaps cost no identity: a deleted loop (Bcl-xL delta-loop) leaves every
residue mapped, an insertion lowers coverage.
An unknown residue (``X``, e.g. a deposited modified residue) scores zero
against anything and counts neither as identical nor as different.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from trizod import align as al
from trizod.bmrb import xrefs as xr
from trizod.bmrb.uniprot_source import UniProtSequences

#: A linked accession is kept at this identity (%) ... On the v0.4.2 chains no
#: deposited or SIFTS link fell between 50 and 80 %: the wrong-protein links
#: (a binding partner's accession) align far lower, while 80-90 % are
#: engineered variants (substituted peptides, insulin analogues).
MIN_IDENTITY = 80.0
#: ... over at least this share of the chain (%) ...
MIN_COVERAGE = 50.0
#: ... or over at least this many residues (the linked part of a fusion).
MIN_ALIGNED = 30
#: A search hit, with no deposited evidence behind it, needs this identity and
#: MIN_COVERAGE (no fusion exception: a fusion partner's hit is no link).
SEARCH_MIN_IDENTITY = 95.0
#: ``uniprot_source`` of an accession found by the sequence search.
SEARCH_SOURCE = "sequence"
#: Search hits tied at the best match (one sequence in several species) kept.
MAX_SEARCH_IDS = 10


@dataclass(frozen=True)
class Mapping:
    """The chain aligned to one accession's canonical sequence."""

    accession: str
    identity: float
    identical: int
    positions: tuple[int | None, ...]

    @property
    def aligned(self) -> int:
        """Chain residues paired with a UniProt residue."""
        return sum(p is not None for p in self.positions)

    @property
    def coverage(self) -> float:
        """Share of the chain's residues paired with a UniProt residue (%)."""
        return 100.0 * self.aligned / len(self.positions) if self.positions else 0.0


@dataclass
class Choice:
    """The accessions a chain keeps (best match first), their tier, and the
    alignment of the first one (which ``positions`` refer to)."""

    accessions: list[str]
    source: str | None
    mapping: Mapping | None


def align(chain: str, target: str, accession: str = "") -> Mapping:
    """Align ``chain`` to the UniProt sequence ``target`` (:func:`trizod.align.
    local_align`), its mismatch-dominated ends trimmed."""
    chain, target = chain.upper(), target.upper()
    pairs = al.local_align(chain, target).pairs
    pairs = al.trim_ends(pairs, [_same(chain[c], target[t]) for c, t in pairs])
    if not pairs:
        return Mapping(accession, 0.0, 0, (None,) * len(chain))
    positions: list[int | None] = [None] * len(chain)
    identical = known = 0
    for c, t in pairs:
        positions[c] = t + 1
        if "X" not in (chain[c], target[t]):
            known += 1
            identical += chain[c] == target[t]
    identity = 100.0 * identical / known if known else 0.0
    return Mapping(accession, identity, identical, tuple(positions))


def _same(a: str, b: str) -> bool | None:
    """Identical, different, or not known (an X): the end trimming's verdict."""
    return None if "X" in (a, b) else a == b


def consistent(m: Mapping, search: bool = False) -> bool:
    """Does the chain match the accession well enough to keep it? A search hit
    needs the stricter identity and gets no fusion exception."""
    if m.identity < (SEARCH_MIN_IDENTITY if search else MIN_IDENTITY):
        return False
    return m.coverage >= MIN_COVERAGE or (not search and m.aligned >= MIN_ALIGNED)


def _mappings(
    chain: str,
    accessions: Iterable[str],
    seqs: UniProtSequences,
    cache: dict | None,
) -> list[Mapping]:
    """One alignment per active accession the candidates resolve to. The
    cache is keyed by the two sequences: accessions sharing a sequence (one
    protein in several species) are aligned once."""
    cache = {} if cache is None else cache
    resolved = dict.fromkeys(r for a in accessions for r in seqs.resolve(a))
    out = []
    for acc in resolved:
        target = seqs.sequence(acc)
        if not target:
            continue
        if (chain, target) not in cache:
            cache[chain, target] = align(chain, target)
        out.append(replace(cache[chain, target], accession=acc))
    return out


def choose(
    chain: str,
    tiers: Sequence[tuple[str, Iterable[str]]],
    seqs: UniProtSequences,
    search_hits: Iterable[str] = (),
    cache: dict | None = None,
) -> Choice:
    """The chain's accessions from the first tier with a consistent one, else
    from ``search_hits`` (the search's candidates, best first).

    ``tiers`` is ``[(source, accessions), ...]`` in order of evidence. Every
    consistent accession of the chosen tier is kept, ordered by identical
    residues (deposited order breaks ties). Of the search hits, those tied at
    the most identical residues are kept, reviewed first, at most
    :data:`MAX_SEARCH_IDS`. ``cache`` (a dict) reuses alignments across calls.
    """
    for source, accessions in tiers:
        kept = [m for m in _mappings(chain, accessions, seqs, cache) if consistent(m)]
        if kept:
            kept.sort(key=lambda m: -m.identical)
            return Choice([m.accession for m in kept], source, kept[0])
    hits = [
        m
        for m in _mappings(chain, search_hits, seqs, cache)
        if consistent(m, search=True)
    ]
    if hits:
        best = max(m.identical for m in hits)
        tied = [m for m in hits if m.identical == best]
        tied.sort(key=lambda m: not seqs.is_reviewed(m.accession))
        tied = tied[:MAX_SEARCH_IDS]
        return Choice([m.accession for m in tied], SEARCH_SOURCE, tied[0])
    return Choice([], None, None)


def choose_chain(
    chain: str,
    entry_xrefs: xr.EntryXrefs,
    links: Sequence[xr.Xref],
    seqs: UniProtSequences,
    search_hits: Iterable[str] = (),
    cache: dict | None = None,
) -> Choice:
    """:func:`choose` on the evidence tiers of the chain's ``links``
    (``EntryXrefs.uniprot_tiers``), its source naming where the kept
    accessions come from (``xrefs.kept_source``: tier 1 can list the best
    SIFTS accession beside the author's)."""
    c = choose(chain, entry_xrefs.uniprot_tiers(links), seqs, search_hits, cache)
    return replace(
        c, source=xr.kept_source(c.source, c.accessions, links, seqs.resolve)
    )

"""Dated external sources that complete the per-chain cross-references.

The NMR-STAR snapshot (``trizod.bmrb.xrefs``) misses two things BMRB and the
PDB know: part of the BMRB<->PDB same-deposition links (BMRB keeps them in an
internal tracker), and the UniProt accession of the PDB chain itself. Three
public flat files fill both:

``adit_nmr_matched_pdb_bmrb_entry_ids.csv`` (BMRB)
    BMRB entry -> PDB entry. Per BMRB's README, for BMRB IDs above 15000 both
    depositions came from one ADIT-NMR session (``exact``); for older entries
    the match was supplied by the author or a BMRB annotator (``unspecified``).
    The snapshot's BMRB Entry Tracking System rows follow the same rule
    (``trizod.bmrb.xrefs``).
``pdb_seqres.txt.gz`` (wwPDB)
    The SEQRES sequence of every PDB chain.
``pdb_chain_uniprot.tsv.gz`` (SIFTS, EBI)
    PDB chain -> UniProt accession(s).

A chain's UniProt accession is taken from SIFTS only for a chain of a
high-confidence structure -- the entry's own (``exact`` or BMRB-matched) or one
the depositor names (``author``), never a BLAST PDB hit -- whose sequence
matches the TriZOD chain (``MIN_COVERAGE`` / ``MIN_IDENTITY``). That is what
makes the link per chain: in a complex, each partner gets its own accession.
The match is read off the local alignment of the two sequences
(``trizod.align.local_align``); a modified residue, X in the TriZOD chain and
its parent letter in SEQRES, matches that letter (``sequence_match``).
Within a matched PDB chain only the accessions whose SIFTS residue range holds
the aligned residues count (``segment_accessions``), so one half of a fusion
does not get the other half's accession.

The files are downloaded once by ``scripts/fetch_xref_sources.py`` into a dated
directory with a ``MANIFEST.json`` (URL, retrieval time, Last-Modified, size,
SHA-256); ``ExternalSources.load`` refuses files that do not match it, and the
release Parquet records the manifest in its metadata.
"""

from __future__ import annotations

import csv
import gzip
import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from trizod import align as al
from trizod.bmrb import xrefs as xr
from trizod.io.atomic import atomic_write
from trizod.provenance import file_sha256

BMRB_PDB_MATCH = "adit_nmr_matched_pdb_bmrb_entry_ids.csv"
SEQRES = "pdb_seqres.txt.gz"
SIFTS = "pdb_chain_uniprot.tsv.gz"
MANIFEST = "MANIFEST.json"

#: Where each file is published.
URLS = {
    BMRB_PDB_MATCH: (
        "https://bmrb.io/ftp/pub/bmrb/nmr_pdb_integrated_data/" + BMRB_PDB_MATCH
    ),
    SEQRES: "https://files.wwpdb.org/pub/pdb/derived_data/" + SEQRES,
    SIFTS: "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/" + SIFTS,
}

#: ``origin`` values of the links this module adds.
ORIGIN_MATCH = "bmrb_pdb_match"
ORIGIN_SIFTS = "sifts"

#: BMRB IDs above this were deposited in one ADIT-NMR session with their PDB
#: entry (BMRB README for ``adit_nmr_matched_pdb_bmrb_entry_ids.csv``).
ADIT_SESSION_MIN_ID = xr.ADIT_SESSION_MIN_ID

#: A PDB chain lends its SIFTS accession only if it covers this share of the
#: TriZOD chain (%) at this identity (%). Same-deposition structures normally
#: match exactly; the margin absorbs tags and single mutations.
MIN_COVERAGE = 90.0
MIN_IDENTITY = 95.0
#: Within a matched PDB chain, an accession counts only if its SIFTS segment(s)
#: hold this share (%) of the aligned residues, or this share of the segment is
#: aligned (``segment_accessions``).
MIN_SEGMENT_OVERLAP = 50.0


class SiftsSegment(NamedTuple):
    """One row of the SIFTS table: ``accession`` on the SEQRES residues
    ``res_beg``-``res_end`` (1-based, inclusive) of a PDB chain."""

    accession: str
    res_beg: int | None
    res_end: int | None


def _alignment(query: str, subject: str) -> list[tuple[int, int]]:
    """``(query, subject)`` index pairs (0-based) of the matched residues.

    The pairs of the local alignment (``trizod.align.local_align``) that hold
    the same letter, X on X included. A modified residue is X in the TriZOD
    chain and its parent letter in the wwPDB SEQRES (1H9O chain B: X for
    phosphotyrosine, SEQRES "YVPML"): X scores zero, so the alignment pairs
    an X inside it with the residue across, and an X at either end, which adds
    nothing to the score, is placed on the next SEQRES residue along the
    alignment's diagonal. An X on a residue counts as matched, but only while
    such X are no more than the identical residues, so a chain of mostly X
    cannot match on its X. The ends are not trimmed: residues outside the
    matched ones cost nothing (``sequence_match``), and an identical residue
    beyond a substitution near an end is a match.
    """
    query, subject = query.upper(), subject.upper()
    pairs = list(al.local_align(query, subject).pairs)
    if not pairs:
        return []
    q, s = pairs[0]
    head = []
    while q > 0 and s > 0 and query[q - 1] == "X":
        q, s = q - 1, s - 1
        head.append((q, s))
    q, s = pairs[-1]
    while q + 1 < len(query) and s + 1 < len(subject) and query[q + 1] == "X":
        q, s = q + 1, s + 1
        pairs.append((q, s))
    pairs = head[::-1] + pairs
    identical = sum(query[q] == subject[s] for q, s in pairs)
    # X matched on a residue, not on an X of the subject
    n_x = sum(query[q] == "X" and subject[s] != "X" for q, s in pairs)
    with_x = n_x <= identical
    return [
        (q, s)
        for q, s in pairs
        if query[q] == subject[s] or (with_x and query[q] == "X")
    ]


def _match_scores(query: str, pairs: list) -> tuple[float, float]:
    """``(coverage, identity)`` in %, rounded to 2 decimals, of the matched
    ``pairs`` of ``query`` (see :func:`sequence_match`)."""
    if not pairs:
        return 0.0, 0.0
    (q_first, s_first), (q_last, s_last) = pairs[0], pairs[-1]
    span = max(q_last - q_first, s_last - s_first) + 1
    m = len(pairs)
    return round(100 * m / len(query), 2), round(100 * m / span, 2)


def sequence_match(query: str, subject: str) -> tuple[float, float]:
    """``(coverage, identity)`` of ``query`` (the TriZOD chain) on ``subject``.

    Matched residues M from ``_alignment``: identical residues, and an X of
    the query on the parent letter of its modified residue. Coverage = M / len
    (query); identity = M / the longer of the two spans from the first to the
    last matched residue, so a tag outside the matched region costs nothing
    and a substitution or indel inside it does.
    """
    return _match_scores(query, _alignment(query, subject))


def segment_accessions(segments: Iterable[SiftsSegment], aligned: set[int]) -> list:
    """The accessions of a PDB chain's SIFTS ``segments`` that the ``aligned``
    SEQRES residues (1-based) belong to, in first-seen order.

    An accession counts when its segments hold at least ``MIN_SEGMENT_OVERLAP``
    % of the aligned residues, or at least that share of its segments is
    aligned: a chain matched inside a fusion gets its own half's accession
    only, a chimera chain matched over its whole length gets both. A segment
    without a residue range cannot be checked and counts.
    """
    spans: dict[str, set[int]] = {}
    unchecked = set()
    for seg in segments:
        span = spans.setdefault(seg.accession, set())
        if seg.res_beg is None or seg.res_end is None:
            unchecked.add(seg.accession)
        else:
            span.update(range(seg.res_beg, seg.res_end + 1))
    share = MIN_SEGMENT_OVERLAP / 100
    out = []
    for acc, span in spans.items():
        overlap = len(span & aligned)
        if acc in unchecked or (
            overlap > 0 and overlap >= share * min(len(span), len(aligned))
        ):
            out.append(acc)
    return out


def read_bmrb_pdb_match(path: Path) -> dict[str, set[str]]:
    """``BMRB ID -> PDB IDs`` of the BMRB-PDB match list; rows without a
    BMRB ID or a readable PDB ID are skipped."""
    out: dict[str, set[str]] = {}
    with Path(path).open(newline="") as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            pdb_id = xr.normalize_pdb(row[1])
            if row[0].strip() and pdb_id:
                out.setdefault(row[0].strip(), set()).add(pdb_id)
    return out


def read_seqres(path: Path, pdb_ids: Iterable[str]) -> dict[str, dict[str, str]]:
    """Protein chains of the wanted structures: ``PDB ID -> chain -> sequence``."""
    wanted = {p.lower() for p in pdb_ids}
    out: dict[str, dict[str, str]] = {}
    key = None
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                fields = line[1:].split()
                pdb_id, _, chain = fields[0].partition("_")
                protein = len(fields) > 1 and fields[1] == "mol:protein"
                key = (pdb_id, chain) if pdb_id in wanted and protein else None
            elif key is not None:
                out.setdefault(key[0].upper(), {})[key[1]] = line.strip()
                key = None
    return out


def _int(text: str) -> int | None:
    """An integer field of the SIFTS table; None when empty or no integer."""
    try:
        return int(text)
    except ValueError:
        return None


def read_sifts(
    path: Path, pdb_ids: Iterable[str]
) -> dict[str, dict[str, list[SiftsSegment]]]:
    """``PDB ID -> chain -> SIFTS segments``: each UniProt accession with the
    SEQRES residue range it maps (``RES_BEG``-``RES_END``); several for a
    chimera, and one accession may map several ranges."""
    wanted = {p.lower() for p in pdb_ids}
    out: dict[str, dict[str, list[SiftsSegment]]] = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3 or fields[0] not in wanted:
                continue
            res = [_int(f) for f in (fields[3:5] + ["", ""])[:2]]
            segment = SiftsSegment(fields[2], *res)
            segs = out.setdefault(fields[0].upper(), {}).setdefault(fields[1], [])
            if segment not in segs:
                segs.append(segment)
    return out


def verify_manifest(directory: Path, names: Iterable[str]) -> dict:
    """The ``MANIFEST.json`` of a dated source directory, after checking each
    file of ``names`` against the SHA-256 it records."""
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST).read_text())
    for name in names:
        expected = manifest.get("files", {}).get(name, {}).get("sha256")
        got = file_sha256(directory / name)
        if got != expected:
            raise ValueError(
                f"{directory / name}: sha256 {got} does not match "
                f"{MANIFEST} ({expected})"
            )
    return manifest


@dataclass
class ExternalSources:
    """The three dated files, read for the entries of one build: the
    BMRB-PDB matches (``BMRB ID -> PDB IDs``), the SEQRES sequences
    (``PDB ID -> chain -> sequence``) and the SIFTS segments (``PDB ID ->
    chain -> segments``) of the structures needed, and the manifest."""

    bmrb_pdb: dict[str, set[str]] = field(default_factory=dict)
    seqres: dict[str, dict[str, str]] = field(default_factory=dict)
    sifts: dict[str, dict[str, list[SiftsSegment]]] = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    #: ``_alignment`` per (chain, SEQRES) sequence pair: chains of one sequence
    #: meet the same PDB chains
    _alignments: dict = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def load(
        cls,
        directory: Path,
        entry_ids: Iterable[str],
        extra_pdb_ids: Iterable[str] = (),
    ) -> ExternalSources:
        """Read the three files for ``entry_ids``, after checking each against
        ``MANIFEST.json``. ``extra_pdb_ids`` are further structures whose chains
        are needed (the snapshot's own ``exact`` and ``author`` PDB entries)."""
        directory = Path(directory)
        manifest = verify_manifest(directory, (BMRB_PDB_MATCH, SEQRES, SIFTS))
        entries = {str(e) for e in entry_ids}
        match = read_bmrb_pdb_match(directory / BMRB_PDB_MATCH)
        bmrb_pdb = {e: p for e, p in match.items() if e in entries}
        pdb_ids = set(extra_pdb_ids).union(*bmrb_pdb.values())
        return cls(
            bmrb_pdb=bmrb_pdb,
            seqres=read_seqres(directory / SEQRES, pdb_ids),
            sifts=read_sifts(directory / SIFTS, pdb_ids),
            manifest=manifest,
        )

    @classmethod
    def load_for(
        cls,
        directory: Path,
        xrefs: dict[str, xr.EntryXrefs],
        entry_ids: Iterable[str],
    ) -> ExternalSources:
        """:meth:`load` for ``entry_ids``, with every structure the snapshot
        links of ``xrefs`` name with confidence (``xrefs.confident_pdb_ids``)."""
        confident = {
            p
            for e in xrefs.values()
            for links in [e.entry, *e.entity.values()]
            for p in xr.confident_pdb_ids(links)
        }
        return cls.load(directory, entry_ids, extra_pdb_ids=confident)

    def provenance(self) -> dict:
        """What the release metadata records about these sources."""
        return {
            "files": self.manifest.get("files", {}),
            "adit_session_min_id": ADIT_SESSION_MIN_ID,
            "min_coverage": MIN_COVERAGE,
            "min_identity": MIN_IDENTITY,
            "min_segment_overlap": MIN_SEGMENT_OVERLAP,
        }

    def links(
        self, entry_id: str, sequence: str, snapshot_links: Iterable[xr.Xref]
    ) -> list[xr.Xref]:
        """The links these sources add to one chain, given its snapshot links."""
        snapshot_links = list(snapshot_links)
        # the snapshot's own tracking rows, which the match file repeats
        tracked = {
            x.accession
            for x in snapshot_links
            if xr.is_tracking_link(x) and x.accession
        }
        confident = set(xr.confident_pdb_ids(snapshot_links))
        matched = self.bmrb_pdb.get(str(entry_id), set())
        source = "exact" if xr.is_after_adit_cutoff(entry_id) else "unspecified"
        out = [
            xr.Xref(xr.PDB, p, source, None, None, ORIGIN_MATCH, "PDB", p)
            for p in sorted(matched - tracked)
        ]
        hits = []
        for pdb_id in sorted(matched | confident):
            for chain, subject in self.seqres.get(pdb_id, {}).items():
                pairs = self._alignments.get((sequence, subject))
                if pairs is None:
                    pairs = _alignment(sequence, subject)
                    self._alignments[sequence, subject] = pairs
                coverage, identity = _match_scores(sequence, pairs)
                if coverage < MIN_COVERAGE or identity < MIN_IDENTITY:
                    continue
                # SEQRES residues (1-based) the chain aligns to
                aligned = {s + 1 for _, s in pairs}
                segments = self.sifts.get(pdb_id, {}).get(chain, [])
                for acc in segment_accessions(segments, aligned):
                    hits.append((coverage, identity, pdb_id, chain, acc))
        # best coverage, then identity first; ties in PDB ID, chain, accession order
        hits.sort(key=lambda h: (-h[0], -h[1], h[2], h[3], h[4]))
        for coverage, identity, pdb_id, chain, acc in hits:
            out.append(
                xr.Xref(
                    xr.UNIPROT,
                    xr.normalize_uniprot(acc),
                    "sifts",
                    identity,
                    coverage,
                    ORIGIN_SIFTS,
                    "SIFTS",
                    acc,
                    f"{pdb_id} chain {chain}",
                )
            )
        return xr.rank_links(out)


def chain_links(
    entry_xrefs: xr.EntryXrefs,
    entity_id: str,
    entry_id: str,
    sequence: str,
    external: ExternalSources | None = None,
) -> list[xr.Xref]:
    """A chain's links: its entity's and its entry's (``EntryXrefs.
    for_entity``), with those ``external`` adds (:meth:`ExternalSources.links`)."""
    links = entry_xrefs.for_entity(entity_id)
    if external is None:
        return links
    return xr.rank_links(links + external.links(entry_id, sequence, links))


def fetch(directory: Path, retrieved: str) -> dict:
    """Download the three files into ``directory`` and write ``MANIFEST.json``.

    ``retrieved`` is the UTC timestamp to record. Used by
    ``scripts/fetch_xref_sources.py``; never called during a build.
    """
    import urllib.request

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, url in URLS.items():
        request = urllib.request.Request(url, headers={"User-Agent": "trizod"})
        with urllib.request.urlopen(request, timeout=600) as resp:
            last_modified = resp.headers.get("Last-Modified")
            announced = resp.headers.get("Content-Length")
            with atomic_write(directory / name, "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
                # urllib returns a short body without error when the server
                # closes early: never hash and record a truncated file
                if announced is not None and fh.tell() != int(announced):
                    raise OSError(
                        f"{url}: truncated download, {fh.tell()} of {announced} bytes"
                    )
        files[name] = {
            "url": url,
            "retrieved": retrieved,
            "last_modified": last_modified,
            "bytes": (directory / name).stat().st_size,
            "sha256": file_sha256(directory / name),
        }
    manifest = {"retrieved": retrieved, "files": files}
    with atomic_write(directory / MANIFEST, "w") as fh:
        fh.write(json.dumps(manifest, indent=1) + "\n")
    return manifest

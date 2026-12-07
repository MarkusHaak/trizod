"""A dated copy of the UniProt sequences the chain-to-UniProt mapping needs.

``trizod.bmrb.uniprot_map`` aligns every TriZOD chain to the canonical sequence
of its candidate UniProt accessions, and searches the chains without one. Both
read one file per UniProt release, fetched once by
``scripts/fetch_uniprot_sequences.py`` and pinned by a ``MANIFEST.json``
(release, query, retrieval time, size, SHA-256), so a build names exactly what
it aligned against and never downloads.

The file holds every entry matching :data:`QUERY` -- all of Swiss-Prot, plus
every UniProtKB entry that UniProt links to a PDB or a BMRB entry -- and the
accessions the snapshot itself names (``extra_accessions``). An inactive
accession stays in the file with what replaced it: ``merged`` / ``demerged``
(UniProt's inactive reasons) and ``secondary`` (now a secondary accession of an
active entry) resolve to their active successors; ``deleted`` and ``unknown``
resolve to nothing.
"""

from __future__ import annotations

import csv
import gzip
import http.client
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from trizod.bmrb.xref_sources import MANIFEST, verify_manifest
from trizod.io.atomic import atomic_write
from trizod.io.fasta import write_fasta
from trizod.provenance import file_sha256

TABLE = "uniprot_sequences.tsv.gz"

REST = "https://rest.uniprot.org/uniprotkb"
#: The entries every release file holds, besides the snapshot's own accessions.
QUERY = "(reviewed:true) OR (database:pdb) OR (database:bmrb)"
FIELDS = "accession,reviewed,organism_id,sequence_version,sequence"
#: Accessions per request to UniProt's ``/accessions`` endpoint (its limit: 1000).
BATCH = 500

#: Statuses of an entry that is in UniProtKB now.
ACTIVE = ("reviewed", "unreviewed")
COLUMNS = (
    "accession",
    "status",
    "replaced_by",
    "taxon_id",
    "sequence_version",
    "sequence",
)


@dataclass(frozen=True, slots=True)
class Entry:
    """One accession: its status, its successors if inactive, and its sequence."""

    accession: str
    status: str
    replaced_by: tuple[str, ...]
    taxon_id: int | None
    sequence_version: int | None
    sequence: str

    @property
    def active(self) -> bool:
        """Is the accession in UniProtKB now (``ACTIVE``)?"""
        return self.status in ACTIVE


def status_counts(entries: Iterable[Entry]) -> dict[str, int]:
    """How many accessions have each status, by status name."""
    return dict(sorted(Counter(e.status for e in entries).items()))


def _int(value: str) -> int | None:
    """An integer field; None when it is empty."""
    return int(value) if value.strip() else None


def write_table(path: Path, entries: Iterable[Entry]) -> None:
    """Gzipped TSV, sorted by accession, byte-identical for the same entries."""
    with (
        atomic_write(path, "wb") as fh,
        gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as text,
    ):
        out = csv.writer(text, delimiter="\t", lineterminator="\n")
        out.writerow(COLUMNS)
        for e in sorted(entries, key=lambda e: e.accession):
            out.writerow(
                [
                    e.accession,
                    e.status,
                    ";".join(e.replaced_by),
                    "" if e.taxon_id is None else e.taxon_id,
                    "" if e.sequence_version is None else e.sequence_version,
                    e.sequence,
                ]
            )


def read_table(path: Path) -> dict[str, Entry]:
    """``{accession: Entry}`` from a table :func:`write_table` wrote;
    ValueError on another header."""
    out: dict[str, Entry] = {}
    with gzip.open(path, "rt", newline="") as fh:
        rows = csv.reader(fh, delimiter="\t")
        if tuple(next(rows)) != COLUMNS:
            raise ValueError(f"{path}: unexpected header")
        for acc, status, replaced, taxon, version, seq in rows:
            out[acc] = Entry(
                acc,
                status,
                tuple(r for r in replaced.split(";") if r),
                _int(taxon),
                _int(version),
                seq,
            )
    return out


def write_source(directory: Path, entries: Iterable[Entry], info: dict) -> dict:
    """Write the table and its manifest (``info`` plus the file record)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_table(directory / TABLE, entries)
    path = directory / TABLE
    manifest = {
        **info,
        "files": {
            TABLE: {
                "retrieved": info.get("retrieved"),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        },
    }
    with atomic_write(directory / MANIFEST, "w") as fh:
        fh.write(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


class UniProtSequences:
    """The loaded file: sequences by accession, and how inactive ones resolve."""

    def __init__(self, entries: dict[str, Entry], manifest: dict):
        self.entries = entries
        self.manifest = manifest

    @classmethod
    def load(cls, directory: Path) -> UniProtSequences:
        """The table of a dated source directory, after checking it against
        its ``MANIFEST.json`` (``xref_sources.verify_manifest``)."""
        directory = Path(directory)
        manifest = verify_manifest(directory, [TABLE])
        return cls(read_table(directory / TABLE), manifest)

    def resolve(self, accession: str) -> list[str]:
        """The active accessions ``accession`` stands for now: itself, its
        successors (merged, demerged, secondary) that the file holds, or none."""
        entry = self.entries.get(accession)
        if entry is None:
            return []
        if entry.active:
            return [accession]
        return [
            r for r in entry.replaced_by if r in self.entries and self.entries[r].active
        ]

    def sequence(self, accession: str) -> str | None:
        """The canonical sequence of an active accession, else None."""
        entry = self.entries.get(accession)
        return entry.sequence if entry is not None and entry.active else None

    def is_reviewed(self, accession: str) -> bool:
        """Is the accession a Swiss-Prot (reviewed) entry?"""
        entry = self.entries.get(accession)
        return entry is not None and entry.status == "reviewed"

    def write_fasta(self, path: Path) -> int:
        """Every active entry once, as the target database of the search."""
        recs = {
            acc: e.sequence
            for acc, e in sorted(self.entries.items())
            if e.active and e.sequence
        }
        write_fasta(recs, Path(path))
        return len(recs)

    def provenance(self) -> dict:
        """What the release metadata records about this file; the statuses are
        counted from the table (an earlier fetch did not record them)."""
        out = {k: self.manifest.get(k) for k in ("release", "retrieved", "query")}
        out["statuses"] = status_counts(self.entries.values())
        out["files"] = self.manifest.get("files")
        return out


# --------------------------------------------------------------------------- #
# fetching
# --------------------------------------------------------------------------- #

Get = Callable[[str], tuple[dict, bytes]]


def _http_get(url: str, tries: int = 4) -> tuple[dict, bytes]:
    """GET with retries on network and server errors (also while reading the
    body: a timeout, a reset or a truncated response); header names lower-case."""
    request = urllib.request.Request(url, headers={"User-Agent": "trizod"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=900) as resp:
                return {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except (OSError, http.client.HTTPException) as exc:  # URLError is an OSError
            if getattr(exc, "code", 500) < 500 or attempt == tries - 1:
                raise
        time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def _tsv_entries(text: str) -> list[Entry]:
    """The entries of a UniProt REST TSV response with the columns
    :data:`FIELDS`; ``reviewed`` is the status."""
    rows = csv.reader(io.StringIO(text), delimiter="\t")
    next(rows, None)  # header
    return [
        Entry(acc, reviewed, (), _int(taxon), _int(version), seq)
        for acc, reviewed, taxon, version, seq in rows
    ]


def _lookup(acc: str, get: Get) -> Entry:
    """One accession no batch returned: inactive, secondary, or (should the
    batch have missed it) active."""
    try:
        _, body = get(f"{REST}/{acc}.json")
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            return Entry(acc, "unknown", (), None, None, "")
        raise
    record = json.loads(body)
    if record.get("entryType") == "Inactive":
        reason = record.get("inactiveReason") or {}
        status = str(reason.get("inactiveReasonType") or "unknown").lower()
        return Entry(
            acc, status, tuple(reason.get("mergeDemergeTo") or ()), None, None, ""
        )
    primary = record.get("primaryAccession")
    if primary == acc:  # active after all
        return Entry(
            acc,
            "reviewed" if "unreviewed" not in record["entryType"] else "unreviewed",
            (),
            (record.get("organism") or {}).get("taxonId"),
            (record.get("entryAudit") or {}).get("sequenceVersion"),
            (record.get("sequence") or {}).get("value", ""),
        )
    return Entry(acc, "secondary", (primary,) if primary else (), None, None, "")


def _add_batches(accessions: list[str], entries: dict[str, Entry], get: Get) -> None:
    """Fetch ``accessions`` :data:`BATCH` at a time and add the entries the
    service returns to ``entries``, keeping any already there."""
    for i in range(0, len(accessions), BATCH):
        batch = ",".join(accessions[i : i + BATCH])
        _, body = get(
            f"{REST}/accessions?accessions={batch}&format=tsv&fields={FIELDS}"
        )
        for e in _tsv_entries(body.decode()):
            entries.setdefault(e.accession, e)


def fetch(
    directory: Path,
    retrieved: str,
    extra_accessions: Iterable[str] = (),
    get: Get = _http_get,
) -> dict:
    """Download the :data:`QUERY` entries plus ``extra_accessions`` into
    ``directory`` and write the manifest. Used by
    ``scripts/fetch_uniprot_sequences.py``; never called during a build."""
    directory = Path(directory)
    if (directory / MANIFEST).exists() or (directory / TABLE).exists():
        raise FileExistsError(f"{directory}: a UniProt source is never overwritten")
    url = (
        f"{REST}/stream?query={urllib.parse.quote(QUERY)}&format=tsv"
        f"&fields={FIELDS}&compressed=true"
    )
    headers, body = get(url)
    release = {k.lower(): v for k, v in headers.items()}.get("x-uniprot-release")
    entries = {e.accession: e for e in _tsv_entries(gzip.decompress(body).decode())}

    extra = sorted({a.strip() for a in extra_accessions if a and a.strip()})
    _add_batches([a for a in extra if a not in entries], entries, get)
    for acc in extra:
        if acc not in entries:
            entries[acc] = _lookup(acc, get)
    # successors of inactive accessions, so they resolve
    successors = sorted(
        {r for e in entries.values() if not e.active for r in e.replaced_by}
        - set(entries)
    )
    _add_batches(successors, entries, get)

    info = {
        "release": release,
        "retrieved": retrieved,
        "query": QUERY,
        "url": url,
        "extra_accessions": len(extra),
        "statuses": status_counts(entries.values()),
    }
    return write_source(directory, entries.values(), info)

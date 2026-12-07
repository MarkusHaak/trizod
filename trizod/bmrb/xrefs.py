"""UniProt and PDB cross-references per chain, read from BMRB NMR-STAR files.

An NMR-STAR v3 entry links out to other databases in three loops, and the three
differ sharply in how much a link can be trusted. This module reads all three,
keeps only the UniProt and PDB links, and labels each with its provenance
(``source``) so a consumer can choose its own trade-off:

``exact``
    ``_Related_entries`` row whose relationship is the *BMRB Entry Tracking
    System*: the PDB entry deposited together with this BMRB entry (one
    ADIT-NMR deposition). Entry-level. Only for BMRB IDs above 15000
    (``ADIT_SESSION_MIN_ID``): per BMRB's README, older matches were supplied
    by the author or an annotator, so their tracking rows are ``unspecified``.
``author``
    Supplied by the depositor: ``_Entity_db_link`` / ``_Assembly_db_link`` with
    ``Author_supplied = yes``, and every other ``_Related_entries`` row
    (free-text relationships such as "Crystal structure"; ``details`` keeps the
    text, because a related structure may be another construct, a complex or
    a homolog: "Crystal structure of the human homolog").
``blast``
    ``_Entity_db_link`` with ``Author_supplied = no``: BMRB annotators' BLAST
    hits. These include homologs -- BMRB 1000 (insulin) maps to five insulin
    accessions -- so each carries ``identity`` (``Seq_identity``, %) and
    ``coverage`` (``Seq_query_to_submitted_percent``, the share of the BMRB
    chain covered by the alignment, %).
``sifts``
    Not read here: UniProt accession of the sequence-matched chain of the
    entry's own PDB structure, from SIFTS (``trizod.bmrb.xref_sources``).
``unspecified``
    A db-link row whose ``Author_supplied`` tag is empty (legacy entries). Not
    guessed either way; many of them carry BLAST-style identity values. Also
    the tracking row of a BMRB ID up to 15000. A tracking row of any age is
    still the entry's own structure (``is_tracking_link``).

Entity-level links (``_Entity_db_link``) belong to one chain; entry-level ones
(``_Related_entries``, ``_Assembly_db_link``) are shared by every chain of the
entry, so a PDB structure of a complex is linked from each partner, and an
entry-level UniProt accession may name a partner. ``uniprot_ids`` therefore
ranks an entry-level accession below the chain's own and SIFTS ones, and uses
it only for an entry with one polypeptide entity
(``EntryXrefs.uniprot_ids``).

Read from the snapshot's own files rather than the BMRB API, so the links are
reproducible from the same snapshot that produced the labels. This module is
deliberately separate from ``trizod/bmrb/bmrb.py``: that file's hash keys the
entry-pickle and wSCS caches (``provenance.bmrb_parser_version``), and links
that no score depends on should not invalidate them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import astuple, dataclass, field
from pathlib import Path

import pynmrstar

log = logging.getLogger("trizod.bmrb.xrefs")

UNIPROT = "UniProt"
PDB = "PDB"
#: Databases a link is kept for, in output order.
DATABASES = (UNIPROT, PDB)
#: Provenance values, most to least trustworthy; also the per-chain sort order.
SOURCES = ("exact", "author", "sifts", "unspecified", "blast")
#: ``origin`` of the links that belong to one entity (one chain); the other
#: NMR-STAR origins are entry-level.
ENTITY_ORIGIN = "Entity_db_link"

#: ``Database_code`` spellings, upper-cased with spaces, ``-`` and ``_``
#: removed. Built from every code in the 2026-11-11 snapshot (18,058 entries).
#: ``PDB_DEV`` (integrative structures) is deliberately not the PDB.
_UNIPROT_CODES = frozenset(
    {
        "UNP",
        "UNIPROT",
        "UNIPROTKB",
        "UNIPROTDB",
        "SP",
        "SWS",
        "SWP",
        "SWISSPROT",
        "TR",
        "TREMBL",
        "SPTR",
        "UNIPROTKB/SWISSPROT",
        "UNIPROTKB/TREMBL",
        "UNIPROT/SWISSPROT",
        "UNIPROT/TREMBL",
    }
)
_PDB_CODES = frozenset({"PDB", "RCSB", "RCSBPDB", "PDBE", "PDBJ", "WWPDB"})

#: UniProt's published accession pattern, optionally followed by an isoform
#: (``-2``) or a sequence version (``.2``), both of which are dropped.
_UNIPROT_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})"
    r"(?:-\d+)?(?:\.\d+)?$"
)
#: A UniProt accession in a deposited value: a word of letters and digits
#: (``P12345-2``, ``Q9U556_BOMMO``, ``P9WKD3[43 - 307]``, ``DDX4_HUMAN (Q9NQ10)``).
_WORD_RE = re.compile(r"[A-Z0-9]+")
#: Four-character PDB ID, optionally with a chain suffix (``2FIF_E``), or the
#: extended ``pdb_0000xxxx`` form.
_PDB_RE = re.compile(r"^(?:PDB_0000)?([0-9][A-Z0-9]{3})(?:[_:.\-][A-Z0-9]+)?$")
#: ``_Related_entries.Relationship`` of the PDB entry from the same deposition.
_TRACKING_RE = re.compile(r"entry[\s_-]*tracking", re.IGNORECASE)
#: BMRB IDs above this were deposited in one ADIT-NMR session with their PDB
#: entry (BMRB README of ``adit_nmr_matched_pdb_bmrb_entry_ids.csv``).
ADIT_SESSION_MIN_ID = 15000

#: Field order of one exported link, with an Arrow type token (the release
#: Parquet builds its struct type from this, so it stays pyarrow-free here).
XREF_FIELDS = [
    ("db", "string"),
    ("accession", "string"),
    ("source", "string"),
    ("identity", "float32"),
    ("coverage", "float32"),
    ("origin", "string"),
    ("raw_db", "string"),
    ("raw_accession", "string"),
    ("details", "string"),
]


@dataclass(frozen=True)
class Xref:
    """One UniProt or PDB link.

    ``accession`` is the normalised accession (UniProt base accession without
    isoform/version; upper-case four-character PDB ID), or None when the
    deposited value holds none -- e.g. a UniProt entry *name* such as
    ``B2MG_HUMAN``. ``raw_db`` / ``raw_accession`` are verbatim. ``origin`` is
    where the link was read: the NMR-STAR loop (``Entity_db_link``, ...) or
    the external file (``trizod.bmrb.xref_sources``).
    """

    db: str
    accession: str | None
    source: str
    identity: float | None
    coverage: float | None
    origin: str
    raw_db: str
    raw_accession: str
    details: str | None = None

    def as_record(self) -> dict:
        """The link as a ``{field: value}`` dict, in ``XREF_FIELDS`` order."""
        return dict(zip([name for name, _ in XREF_FIELDS], astuple(self)))


assert [f for f, _ in XREF_FIELDS] == list(Xref.__dataclass_fields__)


def _clean(value) -> str | None:
    """A deposited value, stripped; None for a null (``""``, ``.``, ``?``)."""
    if value is None:
        return None
    s = str(value).strip()
    return None if s in ("", ".", "?") else s


def _float(value) -> float | None:
    """A deposited number; None for a null or a value that is no number."""
    s = _clean(value)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def normalize_db(code) -> str | None:
    """Map a deposited database code to ``UNIPROT``, ``PDB`` or None."""
    s = _clean(code)
    if s is None:
        return None
    key = re.sub(r"[\s_\-]", "", s.upper())
    if key in _UNIPROT_CODES:
        return UNIPROT
    if key in _PDB_CODES:
        return PDB
    return None


def _normalize(regex: re.Pattern, raw) -> str | None:
    s = _clean(raw)
    m = regex.match(s.upper()) if s is not None else None
    return m.group(1) if m else None


def normalize_uniprot(raw) -> str | None:
    """The UniProt accession of a deposited value. A value that is no bare
    accession gives the one accession-shaped word inside it (a TrEMBL entry
    name ``Q9U556_BOMMO``, ``P9WKD3[43 - 307]``); None when it holds none or
    several different ones."""
    s = _clean(raw)
    if s is None:
        return None
    found = {
        m.group(1)
        for word in _WORD_RE.findall(s.upper())
        if (m := _UNIPROT_RE.match(word))
    }
    return found.pop() if len(found) == 1 else None


def normalize_pdb(raw) -> str | None:
    """The upper-case four-character PDB ID of a deposited value (``2fif``,
    ``2FIF_E``, ``pdb_00002fif``); None when it holds none."""
    return _normalize(_PDB_RE, raw)


def _make(
    db, raw_db, raw_acc, source, origin, identity=None, coverage=None, details=None
):
    norm = normalize_uniprot if db == UNIPROT else normalize_pdb
    return Xref(
        db=db,
        accession=norm(raw_acc),
        source=source,
        identity=identity,
        coverage=coverage,
        origin=origin,
        raw_db=raw_db,
        raw_accession=raw_acc,
        details=details,
    )


def _author_source(flag) -> str:
    """The ``source`` of a db-link row by its ``Author_supplied`` tag."""
    s = (_clean(flag) or "").lower()
    if s == "yes":
        return "author"
    if s == "no":
        return "blast"
    return "unspecified"


def _rows(loop: pynmrstar.Loop) -> Iterable[dict]:
    """Each row of ``loop`` as ``{tag name, lower case: value}``."""
    tags = [t.lower() for t in loop.tags]
    for row in loop.data:
        yield dict(zip(tags, row))


def _db_link(row: dict, loop_name: str, details_tag: str | None) -> Xref | None:
    """The link of an ``_Entity_db_link`` or ``_Assembly_db_link`` row; None
    when it is no UniProt or PDB link or names no accession."""
    raw_db = _clean(row.get("database_code"))
    db = normalize_db(raw_db)
    raw_acc = _clean(row.get("accession_code"))
    if db is None or raw_acc is None:
        return None
    return _make(
        db,
        raw_db,
        raw_acc,
        _author_source(row.get("author_supplied")),
        loop_name,
        identity=_float(row.get("seq_identity")),
        coverage=_float(row.get("seq_query_to_submitted_percent")),
        details=_clean(row.get(details_tag)) if details_tag else None,
    )


def is_after_adit_cutoff(entry_id) -> bool:
    """Was this BMRB entry deposited in one ADIT-NMR session with its PDB
    entry? True for BMRB IDs above ``ADIT_SESSION_MIN_ID``."""
    entry_id = str(entry_id or "")
    return entry_id.isdigit() and int(entry_id) > ADIT_SESSION_MIN_ID


def _related_entry(row: dict, entry_id) -> Xref | None:
    """The link of a ``_Related_entries`` row: ``exact`` or ``unspecified``
    for the tracking row of the entry's own PDB entry (by the entry's age),
    ``author`` for any other; None when it is no UniProt or PDB link."""
    raw_db = _clean(row.get("database_name"))
    db = normalize_db(raw_db)
    raw_acc = _clean(row.get("database_accession_code"))
    if db is None or raw_acc is None:
        return None
    relationship = _clean(row.get("relationship"))
    tracking = (
        db == PDB and relationship is not None and _TRACKING_RE.search(relationship)
    )
    if not tracking:
        source = "author"
    elif is_after_adit_cutoff(entry_id):
        source = "exact"
    else:
        source = "unspecified"  # supplied by the author or an annotator
    return _make(db, raw_db, raw_acc, source, "Related_entries", details=relationship)


def is_tracking_link(x: Xref) -> bool:
    """A BMRB Entry Tracking System row (``_Related_entries``): the entry's
    own structure, ``exact`` or ``unspecified`` by the entry's age."""
    return (
        x.db == PDB
        and x.origin == "Related_entries"
        and x.details is not None
        and _TRACKING_RE.search(x.details) is not None
    )


def _sort_key(x: Xref) -> tuple[int, int]:
    """UniProt before PDB, then by ``SOURCES``."""
    return DATABASES.index(x.db), SOURCES.index(x.source)


def _dedup(links: Iterable[Xref]) -> list[Xref]:
    """The first of the links that share database, accession (the raw one
    when none was read), source and origin."""
    seen = set()
    out = []
    for x in links:
        key = (x.db, x.accession or x.raw_accession, x.source, x.origin)
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


@dataclass
class EntryXrefs:
    """The links of one entry: per entity ID, and entry-level; and the IDs of
    its polypeptide entities."""

    entity: dict[str, list[Xref]] = field(default_factory=dict)
    entry: list[Xref] = field(default_factory=list)
    polypeptide_entities: set[str] = field(default_factory=set)

    def for_entity(self, entity_id) -> list[Xref]:
        """The chain's links: its entity's own plus the entry-level ones,
        de-duplicated, ordered UniProt before PDB, then by ``SOURCES``, then in
        deposited order (for BLAST hits, the BMRB's ``Ordinal``)."""
        return rank_links(self.entity.get(str(entity_id), []) + self.entry)

    def uniprot_ids(self, links: Iterable[Xref]) -> tuple[list[str], str | None]:
        """:func:`uniprot_ids` of a chain of this entry: an entry-level author
        accession counts only when the entry has at most one polypeptide
        entity; in a complex it may name the partner (bmr6874: CBP and SRC-1
        share O00150 and P45481)."""
        return uniprot_ids(links, entry_level_author=self._entry_level_author)

    def uniprot_tiers(self, links: Iterable[Xref]) -> list[tuple[str, list[str]]]:
        """:func:`uniprot_tiers` of a chain of this entry, under the rule of
        :meth:`uniprot_ids`."""
        return uniprot_tiers(links, entry_level_author=self._entry_level_author)

    @property
    def _entry_level_author(self) -> bool:
        return len(self.polypeptide_entities) <= 1


def rank_links(links: Iterable[Xref]) -> list[Xref]:
    """De-duplicate and order links: UniProt before PDB, then by ``SOURCES``,
    then in the order given (stable)."""
    return sorted(_dedup(links), key=_sort_key)


def parse_xrefs(entry: pynmrstar.Entry, entry_id=None) -> EntryXrefs:
    """The links of one entry. ``entry_id`` (default: the entry's own ID)
    decides whether a tracking row is ``exact`` (``is_after_adit_cutoff``)."""
    entry_id = entry_id or entry.entry_id
    out = EntryXrefs()
    for sf in entry.frame_list:
        category = sf.category
        if category == "entity":
            ids = sf.get_tag("_Entity.ID")
            entity_id = str(ids[0]) if ids else None
            if entity_id is None:
                log.warning("xrefs: entity saveframe %s has no _Entity.ID", sf.name)
            links = out.entity.setdefault(entity_id, [])
            polymer_type = sf.get_tag("_Entity.Polymer_type")
            if polymer_type and str(polymer_type[0]).lower().startswith("polypeptide"):
                out.polypeptide_entities.add(entity_id)
        for loop in sf.loops:
            if loop.category == "_Entity_db_link" and category == "entity":
                links.extend(
                    x for r in _rows(loop) if (x := _db_link(r, "Entity_db_link", None))
                )
            elif loop.category == "_Assembly_db_link":
                out.entry.extend(
                    x
                    for r in _rows(loop)
                    if (x := _db_link(r, "Assembly_db_link", "entry_details"))
                )
            elif loop.category == "_Related_entries":
                out.entry.extend(
                    x for r in _rows(loop) if (x := _related_entry(r, entry_id))
                )
    return out


def entry_file(bmrb_dir: Path, entry_id: str) -> Path:
    """``bmr<ID>/bmr<ID>_3.str`` under ``bmrb_dir``, or flat, like ``BmrbEntry``."""
    nested = Path(bmrb_dir) / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    return nested if nested.exists() else Path(bmrb_dir) / f"bmr{entry_id}_3.str"


def read_entry_xrefs(bmrb_dir: Path, entry_id: str) -> EntryXrefs:
    """:func:`parse_xrefs` of the entry file under ``bmrb_dir``."""
    entry = pynmrstar.Entry.from_file(str(entry_file(bmrb_dir, entry_id)))
    return parse_xrefs(entry, entry_id)


def load_xrefs(bmrb_dir: Path, entry_ids: Iterable[str]) -> dict[str, EntryXrefs]:
    """Parse every distinct entry once. An entry whose file is missing or does
    not parse is left out (its chains then get null link columns), with a
    warning -- never an empty, "no links" result."""
    out: dict[str, EntryXrefs] = {}
    failed = []
    for entry_id in sorted({str(e) for e in entry_ids}):
        try:
            out[entry_id] = read_entry_xrefs(bmrb_dir, entry_id)
        except (OSError, ValueError) as exc:
            failed.append(entry_id)
            log.debug("xrefs: cannot read BMRB %s: %s", entry_id, exc)
    if failed:
        log.warning(
            "xrefs: %d entries unreadable under %s (e.g. %s)",
            len(failed),
            bmrb_dir,
            ", ".join(failed[:5]),
        )
    return out


def _is_full_match(x: Xref) -> bool:
    """A link 100 % identical over 100 % of the chain."""
    return (x.identity or 0) >= 100 and (x.coverage or 0) >= 100


def _best_matches(links: list[Xref]) -> list[Xref]:
    """The links with the best (coverage, identity), in the order given."""
    if not links:
        return []
    best = max((x.coverage or 0, x.identity or 0) for x in links)
    return [x for x in links if (x.coverage or 0, x.identity or 0) == best]


def kept_source(
    source: str | None,
    kept: Iterable[str],
    links: Iterable[Xref],
    resolve: Callable[[str], Iterable[str]] | None = None,
) -> str | None:
    """``uniprot_source`` of the accessions a chain keeps from its tier
    ``source``. Tier 1 is labelled ``author`` also when it lists the best SIFTS
    accession beside the author's (:func:`uniprot_tiers`); when the sequence
    check keeps only SIFTS accessions there, the source is ``sifts``.
    ``resolve`` maps an accession to the active ones it stands for (a merged
    author accession is kept as its successor, still author evidence)."""
    if source != "author":
        return source
    links = list(links)

    def accessions(kind: str) -> set[str]:
        out = set()
        for x in links:
            if x.db == UNIPROT and x.source == kind and x.accession:
                out.add(x.accession)
                out.update(resolve(x.accession) if resolve else ())
        return out

    kept = set(kept)
    if kept & accessions("author"):
        return "author"
    return "sifts" if kept and kept <= accessions("sifts") else source


def uniprot_tiers(
    links: Iterable[Xref], entry_level_author: bool = True
) -> list[tuple[str, list[str]]]:
    """The chain's candidate UniProt accessions, one ``(source, accessions)``
    per evidence tier that is not empty, best evidence first -- the order of
    :func:`uniprot_ids`, which takes the first. The release build aligns each
    tier's accessions to the chain and keeps the first tier with one that
    matches (``trizod.bmrb.uniprot_map.choose``). ``source`` is the tier's
    (``author`` for tier 1, also when it holds SIFTS accessions)."""
    ranked = sorted(
        (x for x in links if x.db == UNIPROT and x.accession is not None),
        key=_sort_key,
    )
    author = [x for x in ranked if x.source == "author"]  # UniProt is never "exact"
    sifts = [x for x in ranked if x.source == "sifts"]
    best_sifts = _best_matches(sifts)
    own = [x for x in author if x.origin == ENTITY_ORIGIN]
    if own and sifts:
        named = {x.accession for x in sifts}
        supported = [x for x in own if x.accession in named]
        own = supported or own + best_sifts
    tiers = (
        own,
        best_sifts,
        [x for x in author if x.origin != ENTITY_ORIGIN] if entry_level_author else [],
        [
            x
            for x in ranked
            if x.source not in ("author", "sifts") and _is_full_match(x)
        ],
    )
    return [
        (tier[0].source, list(dict.fromkeys(x.accession for x in tier)))
        for tier in tiers
        if tier
    ]


def uniprot_ids(
    links: Iterable[Xref], entry_level_author: bool = True
) -> tuple[list[str], str | None]:
    """The chain's own UniProt accessions at the best evidence level it has
    (the first of :func:`uniprot_tiers`).

    In order, the first tier that is not empty:

    1. the author-supplied accessions of the chain's own entity
       (``_Entity_db_link``). When the chain has ``sifts`` links and SIFTS
       names some of them, only those; when SIFTS names none of them, they
       are listed together with the best ``sifts`` accessions (tier 2). No
       list of live UniProt accessions is local, so a retired or secondary
       author accession cannot be told from a live one of another strain
       that SIFTS does not name (SIFTS lists one accession per PDB chain:
       25856_1_1_1, P65118 of S. aureus Mu50 beside SIFTS's Q2FW28);
    2. the ``sifts`` accessions of the sequence-matched chains of the entry's
       structures, the best (coverage, identity) only: an ortholog at 96 %
       beside the 100 %/100 % accession is no accession of this chain;
    3. the author-supplied entry-level accessions (``_Assembly_db_link``,
       ``_Related_entries``), unless ``entry_level_author`` is False (an entry
       with several polypeptide entities, see ``EntryXrefs.uniprot_ids``);
    4. every remaining accession (``unspecified`` or ``blast``) that is 100 %
       identical over 100 % of the chain.

    Several accessions of one tier are usually one sequence in several species
    or strains: all are listed, unranked, so a join on any of them hits. A hit
    below that bar is a homolog or a fragment match and is never listed
    (``xrefs`` keeps it). Returns ``(accessions, source)`` with the tier's
    source (``author`` for tier 1, also when it holds SIFTS accessions), or
    ``([], None)``.
    """
    tiers = uniprot_tiers(links, entry_level_author)
    if not tiers:
        return [], None
    source, accessions = tiers[0]
    return accessions, source


#: The sources whose PDB links go into ``pdb_ids`` and may lend a SIFTS
#: accession (after a sequence match, ``xref_sources``): ``exact`` is the
#: entry's own structure; ``author`` a structure the depositor names, which may
#: be another construct, a complex or a homolog ("Crystal structure of the
#: human homolog"), so ``pdb_ids`` is not "this chain's structures" only. A
#: tracking row of a BMRB ID up to 15000 (``unspecified``) counts too
#: (``is_confident_pdb``): it is still the entry's own structure.
CONFIDENT_PDB_SOURCES = ("exact", "author")


def is_confident_pdb(x: Xref) -> bool:
    """A PDB link whose ID goes into ``pdb_ids``: an ``exact`` or ``author``
    one, or a tracking row of any age (``CONFIDENT_PDB_SOURCES``)."""
    return (
        x.db == PDB
        and bool(x.accession)
        and (x.source in CONFIDENT_PDB_SOURCES or is_tracking_link(x))
    )


def confident_pdb_ids(links: Iterable[Xref]) -> list[str]:
    """Distinct PDB IDs from ``exact``, ``author`` and tracking links, in rank
    order."""
    return list(
        dict.fromkeys(
            x.accession
            for x in sorted(links, key=_confident_sort_key)
            if is_confident_pdb(x)
        )
    )


def _confident_sort_key(x: Xref) -> tuple[int, int]:
    """``_sort_key``, with a tracking row of any age ranked as ``exact``: the
    entry's own structure comes first."""
    db, source = _sort_key(x)
    return db, SOURCES.index("exact") if is_tracking_link(x) else source


def xref_records(links: Iterable[Xref]) -> list[dict]:
    """:meth:`Xref.as_record` of every link."""
    return [x.as_record() for x in links]

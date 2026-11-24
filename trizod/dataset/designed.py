#!/usr/bin/env python3
"""Hand-curated list of designed protein chains in the TriZOD release.

Neither BMRB nor TriZOD records whether a deposited protein was designed, so
the list is curated by hand. Every chain of the release was screened on four
signals and each flagged chain was then read and classified by hand:

* BMRB ``_Entity_natural_src`` organism "synthetic construct" (NCBI taxid 32630)
* the linked PDB entry's source organism is "synthetic construct" (RCSB)
* the linked PDB entry is classed or keyworded "DE NOVO PROTEIN" (RCSB)
* design wording in the BMRB entry title, keywords, entity name or citation
  title, or the PDB keywords (de novo, designed, redesign, Rosetta, consensus ...)

Only chains judged designed are listed, one row per BMRB entity (an entry can
hold a designed chain next to a natural one). The classes are

* ``de_novo``    sequence designed from scratch, not derived from a natural
                 protein (de novo folds, mini-binders, helical bundles, coiled
                 coils, designed hairpins and model peptides)
* ``redesigned`` a natural protein whose sequence was substantially re-engineered
                 by design (computational redesign, core repacking, consensus
                 design, Trp-cage-type miniproteins from a natural fragment)

Point mutants, tagged or fused constructs, synthetic peptides of natural
sequence, library-selected peptides and CS-Rosetta structure calculations are
NOT designed. A chain absent from the list was screened and not flagged, or
flagged and judged not designed; its recall is bounded by the four signals.

``scripts/build_parquet_dataset.py`` joins this list on ``(entry_id,
entity_id)`` into the ``design_class`` / ``is_designed`` columns. The build reads
only the committed file and never calls the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DESIGNED_TSV = Path(__file__).parent / "data" / "designed_entities.tsv"
COLUMNS = ("entry_id", "entity_id", "design_class", "signals", "note")
DESIGN_CLASSES = ("de_novo", "redesigned")

#: Published as the ``design_semantics`` key of the Parquet metadata.
DESIGN_SEMANTICS = (
    "design_class is 'de_novo' (sequence designed from scratch) or 'redesigned' "
    "(natural protein substantially re-engineered by design), from the "
    "hand-curated list trizod/dataset/data/designed_entities.tsv joined on "
    "(entry_id, entity_id); null for every other chain. is_designed is "
    "design_class IS NOT NULL. Every released chain was screened (BMRB/PDB "
    "'synthetic construct' source, PDB 'DE NOVO PROTEIN' class, design wording "
    "in titles and keywords) and each flagged chain classified by hand, so "
    "is_designed = false means not identified as designed by that screen; point "
    "mutants, fusions, synthetic peptides of natural sequence and "
    "library-selected peptides count as not designed"
)


@dataclass(frozen=True)
class DesignedEntity:
    entry_id: str
    entity_id: str
    design_class: str
    signals: str
    note: str


def load_designed(path: Path | None = None) -> dict[tuple[str, str], DesignedEntity]:
    """Read the list (default: the committed one) as
    ``{(entry_id, entity_id): DesignedEntity}``.

    Raises ``ValueError`` on a malformed header, an unknown class or a
    duplicated entity, rather than silently flagging the wrong chains.
    """
    path = DESIGNED_TSV if path is None else Path(path)
    out: dict[tuple[str, str], DesignedEntity] = {}
    header = None
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw.strip() or raw.startswith("#"):
            continue
        fields = raw.split("\t")
        if header is None:
            header = tuple(fields)
            if header != COLUMNS:
                raise ValueError(f"{path}:{lineno}: header {header} != {COLUMNS}")
            continue
        if len(fields) != len(COLUMNS):
            raise ValueError(
                f"{path}:{lineno}: expected {len(COLUMNS)} tab-separated "
                f"fields, got {len(fields)}"
            )
        row = DesignedEntity(*(f.strip() for f in fields))
        if row.design_class not in DESIGN_CLASSES:
            raise ValueError(
                f"{path}:{lineno}: design_class {row.design_class!r} "
                f"not in {DESIGN_CLASSES}"
            )
        key = (row.entry_id, row.entity_id)
        if key in out:
            raise ValueError(f"{path}:{lineno}: duplicate entity {key}")
        out[key] = row
    if header is None:
        raise ValueError(f"{path}: no header row")
    return out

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
entity_id)`` into the ``design_class`` column. The build reads
only the committed file and never calls the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from trizod.dataset.curated import load_curated

DESIGNED_TSV = Path(__file__).parent / "data" / "designed_entities.tsv"
COLUMNS = ("entry_id", "entity_id", "design_class", "signals", "note")
DESIGN_CLASSES = ("de_novo", "redesigned")

#: Published as the ``design_semantics`` key of the Parquet metadata.
DESIGN_SEMANTICS = (
    "design_class is 'de_novo' (sequence designed from scratch) or 'redesigned' "
    "(natural protein substantially re-engineered by design), from the "
    "hand-curated list trizod/dataset/data/designed_entities.tsv joined on "
    "(entry_id, entity_id); null for every other chain. Every released chain "
    "was screened (BMRB/PDB "
    "'synthetic construct' source, PDB 'DE NOVO PROTEIN' class, design wording "
    "in titles and keywords) and each flagged chain classified by hand, so a "
    "null design_class means not identified as designed by that screen; point "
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
    return load_curated(
        DESIGNED_TSV if path is None else Path(path),
        DesignedEntity,
        COLUMNS,
        key=lambda e: (e.entry_id, e.entity_id),
        noun="entity",
        field="design_class",
        allowed=DESIGN_CLASSES,
    )


#: Chains left without a class although another chain of their sequence has
#: one, on purpose (reviewed 2026-12-02); any other sequence whose chains carry
#: different classes is an error (:func:`inconsistent_sequences`).
DESIGN_CLASS_EXCEPTIONS = {
    "16877_1_2_2": "cyclic peptide mimic of HIV-1 Tat with the sequence of 7367 "
    "(redesigned, on a designed template); its class is not yet decided",
    "18506_1_1_1": "deposited as Toxoplasma MIC5 but holds the kalata B1 graft "
    "sequence of 18536 (redesigned); its class is not yet decided",
}


def inconsistent_sequences(
    rows, exceptions=DESIGN_CLASS_EXCEPTIONS
) -> dict[str, dict[str | None, list[str]]]:
    """``{sequence: {design_class: chain IDs}}`` of every sequence whose chains
    (``rows`` with ``id``, ``sequence`` and ``design_class``) carry more than
    one class, null included; chains in ``exceptions`` are not counted. The
    list is curated per entity, so the same designed peptide deposited again
    can be missed; this finds it."""
    by_seq: dict[str, dict[str | None, list[str]]] = {}
    for r in rows:
        if r["id"] in exceptions:
            continue
        by_seq.setdefault(r["sequence"], {}).setdefault(
            r.get("design_class"), []
        ).append(r["id"])
    return {seq: classes for seq, classes in by_seq.items() if len(classes) > 1}


def design_class_problem(rows) -> str | None:
    """What to fix when :func:`inconsistent_sequences` finds any in ``rows``,
    else None (refused by the Parquet build and by finalize)."""
    split = inconsistent_sequences(rows)
    if not split:
        return None
    return (
        f"{len(split)} sequences carry different design_class values, e.g. "
        f"{next(iter(split.values()))}: add the entities to "
        "trizod/dataset/data/designed_entities.tsv or the chains to "
        "designed.DESIGN_CLASS_EXCEPTIONS"
    )

"""The reviewed ``is_bound`` overrides (``data/bound_overrides.tsv``).

``is_bound`` is built from an entry's entity records
(:func:`trizod.dataset.composition.detect_bound`). An entry that names its
binding partner only elsewhere -- as a sample component, in the assembly's
ligand count or a row without an entity, in the entry title -- reads as
unbound. The table sets ``is_bound`` of such entries after review of the raw
NMR-STAR file. ``trizod dataset build`` applies it to the composition table
before anything reads it, so the chains of a listed entry enter no training
pool and the Parquet's ``is_bound`` says so; ``trizod dataset finalize`` lists
each released chain of a listed entry in ``known_issues.tsv``. Scoring never
reads the table, so this module is outside the scoring stamp
(:mod:`trizod.dataset.scored`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from trizod.dataset.curated import load_curated
from trizod.dataset.ids import natural_key

BOUND_OVERRIDES_TSV = Path(__file__).parent / "data" / "bound_overrides.tsv"
BOUND_OVERRIDE_COLUMNS = ("entry_id", "is_bound", "reason")
#: Values of the ``is_bound`` column.
BOUND_VALUES = ("true", "false")
_ENTRY_ID = re.compile(r"^\d+$")


@dataclass(frozen=True)
class BoundOverride:
    """One row of the table (``BOUND_OVERRIDE_COLUMNS``): every chain of BMRB
    entry ``entry_id`` is bound (``is_bound`` "true") or not ("false"), for
    ``reason``."""

    entry_id: str
    is_bound: str
    reason: str

    @property
    def bound(self) -> bool:
        return self.is_bound == "true"


def load_bound_overrides(path: Path | None = None) -> dict[str, BoundOverride]:
    """``{entry ID: BoundOverride}`` from the committed table (or ``path``).
    Raises ``ValueError`` on a malformed header, a value that is no BMRB entry
    ID, an ``is_bound`` other than true/false, a missing reason or a duplicated
    entry."""
    path = BOUND_OVERRIDES_TSV if path is None else Path(path)
    table = load_curated(
        path,
        BoundOverride,
        BOUND_OVERRIDE_COLUMNS,
        key=lambda o: o.entry_id,
        noun="entry",
        field="is_bound",
        allowed=BOUND_VALUES,
    )
    for entry_id, override in table.items():
        if not _ENTRY_ID.match(entry_id):
            raise ValueError(f"{path}: {entry_id!r} is no BMRB entry ID")
        if not override.reason:
            raise ValueError(f"{path}: {entry_id} has no reason")
    return table


def apply_bound_overrides(comp: dict, table: dict[str, BoundOverride]) -> dict:
    """Set ``is_bound`` of every entry of ``comp`` (entry ID -> the fields of
    :func:`~trizod.dataset.composition.detect_bound`) that ``table`` lists, in
    place. Returns the entry IDs, sorted, whose flag it ``changed``, those it
    left ``unchanged`` (the entity records already agree) and those
    ``not_parsed`` (no entry of ``comp``)."""
    report = {"changed": [], "unchanged": [], "not_parsed": []}
    for entry_id, override in table.items():
        fields = comp.get(entry_id)
        if fields is None:
            report["not_parsed"].append(entry_id)
        elif bool(fields.get("is_bound")) == override.bound:
            report["unchanged"].append(entry_id)
        else:
            fields["is_bound"] = override.bound
            report["changed"].append(entry_id)
    return {key: sorted(ids, key=natural_key) for key, ids in report.items()}

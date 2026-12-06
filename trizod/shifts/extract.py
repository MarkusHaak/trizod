"""Walk BMRB entries and yield every deposited shift, per chain.

:func:`trizod.bmrb.bmrb.get_deposited_shifts` reads one chain; the helpers here
apply it across a set of chain IDs (the ``id`` column of the released dataset
Parquet, ``entryID_stID_entity_assemID_entityID``) and stream the result in
``id`` order so the released table can be written without holding ~12 M rows in
memory.
"""

from __future__ import annotations

import logging
from collections.abc import Container, Iterable, Iterator
from itertools import groupby
from pathlib import Path

from trizod.bmrb.bmrb import BmrbEntry, get_deposited_shifts
from trizod.bmrb.xrefs import entry_file
from trizod.pipeline import load_cached_entry

SHIFTS_PARQUET_NAME = "trizod_shifts.parquet"

log = logging.getLogger("trizod.shifts")


def chain_id(entry_id: str, stID: str, entity_assemID: str, entityID: str) -> str:
    """The dataset's chain key, identical to ``output_dataset()``'s ``ID``."""
    return f"{entry_id}_{stID}_{entity_assemID}_{entityID}"


def entry_chains(
    entry: BmrbEntry, keep_ids: Container[str] | None = None
) -> Iterator[tuple[str, str, list]]:
    """Yield ``(chain_id, seq, shifts)`` per polypeptide chain of ``entry``.

    ``shifts`` is the chain's ``ShiftTable.shifts`` tuples. Only the chains in
    ``keep_ids`` are yielded when it is given; a chain whose entity has no
    sequence never is.
    """
    for (stID, ea_id, e_id), (shifts, _, _, _) in entry.get_peptide_shifts().items():
        cid = chain_id(entry.id, stID, ea_id, e_id)
        if keep_ids is not None and cid not in keep_ids:
            continue
        seq = entry.entities[e_id].seq
        if not seq:
            continue
        yield cid, seq, shifts


def load_entry(
    entry_id: str,
    pkl_dir: Path,
    bmrb_dir: Path | None = None,
    source_sha256: str | None = None,
):
    """Load one ``BmrbEntry`` from the pickle cache, parsing ``bmrb_dir`` when
    the pickle is absent, was written by other parsing code or, given
    ``bmrb_dir``, was parsed from other contents of the entry's file (whose
    SHA-256 ``source_sha256`` is, when the caller has it)."""
    pkl = Path(pkl_dir) / f"{entry_id}.pkl"
    source = None if bmrb_dir is None else entry_file(bmrb_dir, entry_id)
    entry = load_cached_entry(pkl, source, source_sha256)
    if entry is not None:
        return entry
    if bmrb_dir is None:
        raise FileNotFoundError(
            f"cached entry {pkl} is absent or written by other parsing code, "
            "and there is no bmrb_dir to parse from"
        )
    return BmrbEntry(entry_id, Path(bmrb_dir) / f"bmr{entry_id}")


def iter_chains(
    ids: Iterable[str],
    pkl_dir: Path,
    bmrb_dir: Path | None = None,
    progress_every: int = 2000,
) -> Iterator[tuple[str, str, list]]:
    """Yield ``(chain_id, seq, shifts)`` for ``ids``, in sorted ``id`` order.

    Every chain of an entry is contiguous under a lexicographic sort of the IDs
    (they share the ``<entry>_`` prefix), so each pickle is loaded exactly once.
    An entry that cannot be read, or that lacks a requested chain, is an error.
    """
    ids = sorted(ids)
    id_set = set(ids)
    by_entry = groupby(ids, key=lambda i: i.split("_", 1)[0])
    for n_entries, (entry_id, group) in enumerate(by_entry, start=1):
        group = list(group)
        if progress_every and n_entries % progress_every == 0:
            log.info("  %d entries processed", n_entries)
        entry = load_entry(entry_id, pkl_dir, bmrb_dir)
        chains = {
            cid: (seq, shifts) for cid, seq, shifts in entry_chains(entry, id_set)
        }
        missing = [cid for cid in group if cid not in chains]
        if missing:
            raise ValueError(f"entry {entry_id} has no chain {', '.join(missing)}")
        for cid in group:
            yield (cid, *chains[cid])


def iter_shift_frames(ids, pkl_dir, bmrb_dir=None, progress_every=2000, stats=None):
    """Yield ``(chain_id, DataFrame)`` for ``ids``, in sorted ``id`` order: the
    chain's deposited shifts.

    Chains whose table fails a sequence-consistency guard are skipped, so the
    released table has no empty groups; a release build checks that none of
    its chains is. ``stats`` (a :class:`trizod.shifts.parquet.ShiftTableStats`)
    counts the raw values of every yielded chain, among them those on
    non-canonical residues that the extraction excludes.
    """
    for cid, seq, shifts in iter_chains(ids, pkl_dir, bmrb_dir, progress_every):
        df = get_deposited_shifts(shifts, seq)
        if df is None or df.empty:
            continue
        if stats is not None:
            stats.add_raw(cid, shifts)
        yield cid, df

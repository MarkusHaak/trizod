"""A build's parsed BMRB entries, for the figures that recount its filters.

A build pickles every ``BmrbEntry`` it parses (``<cache-dir>/bmrb_entries``,
:func:`trizod.pipeline.load_bmrb_entries`), each stamped with the version of
the parser that wrote it. After a parser change those pickles are stale, but
the entries are still the build's: the raw snapshot the build read has not
changed. :func:`load_build_entries` re-parses such entries from the snapshot,
in memory, so Supp. Fig. S3 can recount the build's filters on any later code.
Each re-parsed file must be the one the build read (the SHA-256 its pickle
recorded), and S3 checks its recount against the build log.
"""

import pickle
from pathlib import Path

from trizod.pipeline import find_bmrb_files, load_bmrb_entries
from trizod.provenance import bmrb_parser_version, file_sha256


def load_build_entries(pkl_dir, raw_dir, skip=()):
    """The parsed entries of the build whose pickle cache is ``pkl_dir``.

    Returns ``({entry ID: BmrbEntry}, [IDs re-parsed])``, both in the order of
    the sorted pickle names. ``skip``: IDs to leave out (the withdrawn entries).

    A pickle of this parser is used as it is. Any other pickle (written by
    other parsing code, from before the stamp, or unreadable) is re-parsed from
    ``raw_dir/bmr<ID>/bmr<ID>_3.str`` with ``pandarallel``, which must be
    initialized. ``pkl_dir`` is never written. Stops with ``SystemExit`` if such
    an entry has no file in ``raw_dir``, if its file is not the one the build
    parsed, or if it no longer parses.
    """
    entries, stale = {}, {}
    for fp in sorted(Path(pkl_dir).glob("*.pkl")):
        entry_id = fp.stem
        if entry_id in skip:
            continue
        entry = _unpickle(fp)
        if getattr(entry, "parser_version", None) == bmrb_parser_version():
            entries[entry_id] = entry
        else:
            entries[entry_id] = None  # a place in the order, filled below
            stale[entry_id] = getattr(entry, "source_sha256", None)
    if stale:
        entries.update(_reparse(raw_dir, stale))
    return entries, list(stale)


def _unpickle(fp):
    """The pickled object, or None if it cannot be read back."""
    try:
        with fp.open("rb") as f:
            return pickle.load(f)
    # unpickling raises whatever the pickled classes raise once they have
    # changed; any such pickle is re-parsed, like one of other parsing code
    except Exception:
        return None


def _reparse(raw_dir, stale):
    """``{ID: BmrbEntry}`` parsed from ``raw_dir`` for the IDs of ``stale``,
    ``{ID: SHA-256 of the file the build parsed, None if not recorded}``."""
    files = find_bmrb_files(raw_dir, exclude_withdrawn=False)
    missing = sorted(set(stale) - set(files))
    if missing:
        raise SystemExit(
            f"{len(missing)} pickles of other parsing code have no file in "
            f"{raw_dir}: {missing[:5]}"
        )
    changed = [
        entry_id
        for entry_id, sha in stale.items()
        if sha is not None and file_sha256(files[entry_id]) != sha
    ]
    if changed:
        raise SystemExit(
            f"{len(changed)} files in {raw_dir} differ from those the build "
            f"parsed (is it the build's snapshot?): {changed[:5]}"
        )
    parsed, failed = load_bmrb_entries({i: files[i] for i in stale})
    if failed:
        raise SystemExit(
            f"{len(failed)} entries of the build no longer parse: "
            f"{dict(list(failed.items())[:3])}"
        )
    return parsed["entry"].to_dict()

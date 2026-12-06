"""Shared settings and helpers of the TriZOD vs rBMRB comparison (scripts/rbmrb/).

Every script takes its inputs and output folder from here, so moving the comparison
to another release is a matter of environment variables, not edits:

  RBMRB_RELEASE    release folder (trizod_dataset.parquet, trizod_shifts.parquet);
                   default the build of record's (paper_config.RECORD_RELEASE under data/)
  RBMRB_SNAPSHOT   BMRB snapshot the release was built from;
                   default data/raw/bmrb_entries_2026-11-11
  RBMRB_PANAV_JAR  panav.jar offsets of that snapshot (scripts/fetch_panav_bmrb.py);
                   default data/interim/rebuild-2026-11-24/root/data/external/panav_offsets.json
  RBMRB_OUT        output folder; default the build of record's run, the one behind the
                   manuscript's numbers_rbmrb.tex (paper_config.RECORD_RBMRB under data/)

Relative values resolve against the data root (``$TRIZOD_DATA_ROOT``, else the
checkout). A re-run on another release needs its own RBMRB_OUT. The release's
``lacs_off_<A>_ppm`` are the fitted LACS offsets, N and HN included (every fit is applied);
the release must be built by this checkout's LACS code from RBMRB_SNAPSHOT (analyse_lacs.py
checks it).

Run order: build_match.py; then analyse_coverage.py, analyse_deposited.py,
analyse_panav.py, analyse_lacs.py and analyse_corrected.py (any order); then
fig_rbmrb_comparison.py (Supplementary Fig. 22) and synth_numbers.py (synth/numbers.json,
the source of the manuscript's numbers_rbmrb.tex).

One input is placed by hand, not downloaded: analyse_deposited.py reads makeshift's
``bmrb_stats.csv`` (makeshift/data/bmrb_stats.csv of makeshift 0.2.0,
github.com/WaymentSteeleLab/makeshift @1bee3eb; rBMRB's 5-SD mask) from
``$RBMRB_OUT/makeshift_src/bmrb_stats.csv``, or from the copy an earlier run left in
``$RBMRB_OUT/deposited/``.

The cache helpers (:func:`cached`, :func:`stamp`) keep a key next to each expensive
intermediate: the digests of its inputs and of the code that made it. A cache whose
key differs is recomputed, never reused.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from trizod import paths

sys.path.insert(0, str(paths.ROOT / "scripts" / "figures" / "paper"))
from paper_config import (
    RECORD_RBMRB,
    RECORD_RELEASE,
    code_digest,
    read_keyed,
    snapshot_digest,
    write_keyed,
)

ROOT = paths.data_root()


def _path(env: str, default: str) -> Path:
    """``$env`` (else ``default``) as a path; a relative one resolves against ROOT."""
    p = Path(os.environ.get(env) or default).expanduser()
    return p if p.is_absolute() else ROOT / p


RB_DIR = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = _path("RBMRB_RELEASE", str(Path("data") / RECORD_RELEASE))
SNAP = _path("RBMRB_SNAPSHOT", "data/raw/bmrb_entries_2026-11-11")
JAR = _path(
    "RBMRB_PANAV_JAR",
    "data/interim/rebuild-2026-11-24/root/data/external/panav_offsets.json",
)
BASE = _path("RBMRB_OUT", str(Path("data") / RECORD_RBMRB))
MATCH = BASE / "match"

# rBMRB's screening filters (Screening_5_noref), entry level then list level, in the order
# analyse_coverage.py applies them: a chain's coverage category is the first that drops it.
# fig_rbmrb_comparison.py groups them (Supplementary Fig. 22a).
ENTRY_FILTERS = [
    "multi_entity",
    "no_polypeptide",
    "cs_read_fail",
    "modified_residue",
    "nonstd_sequence",
    "no_backbone",
    "solid_state",
    "denatured",
    "too_long",
]
LIST_FILTERS = [
    "ph_missing",
    "ph_out",
    "temp_missing",
    "temp_out",
    "noref_empty",
    "noref_mismatch",
]
ALL_FILTERS = ENTRY_FILTERS + LIST_FILTERS


def log(msg: str) -> None:
    """Print ``msg`` at once (the scripts' progress log goes to stdout)."""
    print(msg, flush=True)


# ---------------------------------------------------------------------------- caches
def cache_key(**parts) -> dict:
    """A cache key: named digests or settings (JSON values)."""
    return json.loads(json.dumps(parts, sort_keys=True, default=str))


def _key_path(path: Path) -> Path:
    """The key file stored next to the cache ``path``: ``<name>.key.json``."""
    return Path(path).with_name(Path(path).name + ".key.json")


def cached(path: Path, key: dict) -> bool:
    """True when ``path`` exists and was written for exactly ``key``."""
    kp = _key_path(path)
    if not (Path(path).exists() and kp.exists()):
        return False
    try:
        return json.loads(kp.read_text()) == key
    except ValueError:
        return False


def stamp(path: Path, key: dict) -> None:
    """Record ``key`` as the inputs of ``path`` (call after writing ``path``)."""
    _key_path(path).write_text(json.dumps(key, indent=1, sort_keys=True))


# ---------------------------------------------------------------------------- offsets
def tz_lacs_fitted(df, atom: str):
    """TriZOD's fitted LACS offset of ``atom`` per list, NaN where TriZOD's LACS was not
    fitted.

    The release stores ``lacs_off_<A>_ppm = 0.0`` both for an offset fitted (or applied)
    as zero and for no fit at all; the re-run of TriZOD's LACS on the chain as the scorer
    read it (``tzs_<A>``, analyse_lacs.run_scorer_reruns, which reproduces every released
    offset) is NaN only in the second case. rBMRB's unfitted offsets are NaN too, so both
    sides drop unfitted lists alike. Every fitted offset is applied, N and HN included, so
    a released value is the fit."""
    tz = df[f"tz_{atom}"].astype(float)
    tzs = df[f"tzs_{atom}"].astype(float)
    return tz.where(~((tz == 0) & tzs.isna()), np.nan)


# ---------------------------------------------------------------------------- panav.jar
def loop_st_ids(entry_id: str, snap: Path = SNAP) -> list[str | None] | None:
    """st_id of each ``_Atom_chem_shift`` loop of one entry, in pynmrstar order (the loop
    index of panav.jar's output, as fig2b_panav._loop_st_ids); None if the entry is not in
    the snapshot or cannot be parsed. A loop whose list IDs disagree is ``MISMATCH:...``."""
    import pynmrstar

    f = Path(snap) / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    if not f.exists():
        return None
    try:
        ent = pynmrstar.Entry.from_file(str(f))
    except Exception:  # any parse failure: the entry has no loop map, as a missing one
        return None
    out = []
    for sf in ent.frame_list:
        for lp in sf.loops:
            if lp.category.lower() != "_atom_chem_shift":
                continue
            sid = sf.get_tag("ID")
            col = sorted(set(lp.get_tag("Assigned_chem_shift_list_ID")) - {".", "?"})
            st = sid[0] if sid else (col[0] if col else None)
            if sid and col and col != [sid[0]]:
                st = f"MISMATCH:{sid[0]}|{','.join(col)}"
            out.append(st)
    return out


def panav_loop_map(entries: Iterable, refresh: bool = False) -> dict:
    """``{entry_id: [st_id per loop] | None}`` on SNAP, the snapshot panav.jar ran on
    (JAR). Cached in BASE/panav_loop_map.json (``paper_config.read_keyed``), keyed by the
    snapshot and this code; entries not yet in a valid cache are scanned and added."""
    path = BASE / "panav_loop_map.json"
    key = cache_key(
        snapshot=str(SNAP), digest=snapshot_digest(SNAP), code=code_digest(loop_st_ids)
    )
    data = {} if refresh else (read_keyed(path, key) or {})
    todo = sorted(set(map(str, entries)) - set(data))
    for i, e in enumerate(todo, 1):
        data[e] = loop_st_ids(e)
        if i % 2000 == 0:
            log(f"  loop scan {i:,}/{len(todo):,}")
    if todo:
        write_keyed(path, key, dict(sorted(data.items())))
    return data


def parse_args(doc: str | None, refresh: str | None = None) -> argparse.Namespace:
    """The command line of a comparison script: ``--help`` (the first line of the
    module docstring ``doc``) and, given its help text ``refresh``, ``--refresh``.
    Anything else stops the script before its analysis starts."""
    ap = argparse.ArgumentParser(description=(doc or "").split("\n")[0])
    if refresh:
        ap.add_argument("--refresh", action="store_true", help=refresh)
    return ap.parse_args()

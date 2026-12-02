"""Shared settings and helpers of the TriZOD vs rBMRB comparison (scripts/rbmrb/).

Every script takes its inputs and output folder from here, so moving the comparison
to another release is a matter of environment variables, not edits:

  RBMRB_RELEASE    release folder (trizod_dataset.parquet, trizod_shifts.parquet);
                   default data/release/trizod-dataset-v0.4.1
  RBMRB_SNAPSHOT   BMRB snapshot the release was built from;
                   default data/raw/bmrb_entries_2026-11-11
  RBMRB_PANAV_JAR  panav.jar offsets of that snapshot (scripts/fetch_panav_bmrb.py);
                   default data/interim/rebuild-2026-11-24/root/data/external/panav_offsets.json
  RBMRB_OUT        output folder; default data/interim/rbmrb-compare-2026-11-27

Relative values resolve against the data root (``$TRIZOD_DATA_ROOT``, else the
checkout). A re-run on another release needs its own RBMRB_OUT. The release's
``lacs_off_<A>_ppm`` are the fitted LACS offsets, N and HN included (every fit is applied).

Run order: build_match.py; then analyse_coverage.py, analyse_deposited.py,
analyse_panav.py, analyse_lacs.py and analyse_corrected.py (any order); then
fig_rbmrb_comparison.py (Supplementary Fig. 22) and synth_numbers.py (synth/numbers.json,
the source of the manuscript's numbers_rbmrb.tex).

The cache helpers (:func:`cached`, :func:`stamp`) keep a key next to each expensive
intermediate: the digests of its inputs and of the code that made it. A cache whose
key differs is recomputed, never reused.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np

from trizod import paths
from trizod.provenance import file_sha256

ROOT = paths.data_root()


def _path(env: str, default: str) -> Path:
    p = Path(os.environ.get(env) or default).expanduser()
    return p if p.is_absolute() else ROOT / p


RB_DIR = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
REL = _path("RBMRB_RELEASE", "data/release/trizod-dataset-v0.4.1")
SNAP = _path("RBMRB_SNAPSHOT", "data/raw/bmrb_entries_2026-11-11")
JAR = _path(
    "RBMRB_PANAV_JAR",
    "data/interim/rebuild-2026-11-24/root/data/external/panav_offsets.json",
)
BASE = _path("RBMRB_OUT", "data/interim/rbmrb-compare-2026-11-27")
MATCH = BASE / "match"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------- caches
_DIGESTS: dict = {}


def file_digest(path: Path) -> str:
    """SHA-256 of a file (once per run)."""
    path = Path(path)
    if path not in _DIGESTS:
        _DIGESTS[path] = file_sha256(path)
    return _DIGESTS[path]


def snapshot_digest(snap: Path = SNAP) -> str:
    """Digest of a BMRB snapshot: its BMRB_SNAPSHOT.json, else the sorted listing of
    its entry folders with the size and time of each entry's NMR-STAR file."""
    snap = Path(snap)
    rec = snap / "BMRB_SNAPSHOT.json"
    if rec.is_file():
        return file_digest(rec)
    h = hashlib.sha256()
    for d in sorted(p for p in snap.iterdir() if p.name.startswith("bmr")):
        f = d / f"{d.name}_3.str"
        st = f.stat() if f.exists() else None
        h.update(
            f"{d.name}:{st.st_size if st else -1}:{st.st_mtime_ns if st else -1}\n".encode()
        )
    return h.hexdigest()


def code_digest(*objs) -> str:
    """Digest of the source of functions, classes or modules."""
    h = hashlib.sha256()
    for o in objs:
        try:
            h.update(inspect.getsource(o).encode())
        except (TypeError, OSError):
            h.update(repr(o).encode())
        h.update(b"\0")
    return h.hexdigest()


def cache_key(**parts) -> dict:
    """A cache key: named digests or settings (JSON values)."""
    return json.loads(json.dumps(parts, sort_keys=True, default=str))


def _key_path(path: Path) -> Path:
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
    as zero and for no fit at all; the re-run of TriZOD's LACS on its own values
    (``tzt_<A>``, analyse_lacs.py) is NaN only in the second case. rBMRB's unfitted
    offsets are NaN too, so both sides drop unfitted lists alike. Every fitted offset is
    applied, N and HN included, so a released value is the fit."""
    tz = df[f"tz_{atom}"].astype(float)
    tzt = df[f"tzt_{atom}"].astype(float)
    return tz.where(~((tz == 0) & tzt.isna()), np.nan)


# ---------------------------------------------------------------------------- panav.jar
def loop_st_ids(entry_id: str, snap: Path = SNAP) -> list | None:
    """st_id of each ``_Atom_chem_shift`` loop of one entry, in pynmrstar order (the loop
    index of panav.jar's output, as fig2b_panav._loop_st_ids); None if the entry is not in
    the snapshot or cannot be parsed. A loop whose list IDs disagree is ``MISMATCH:...``."""
    import pynmrstar

    f = Path(snap) / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    if not f.exists():
        return None
    try:
        ent = pynmrstar.Entry.from_file(str(f))
    except Exception:  # noqa: BLE001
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


def panav_loop_map(entries, refresh: bool = False) -> dict:
    """``{entry_id: [st_id per loop] | None}`` on SNAP, the snapshot panav.jar ran on
    (JAR). Cached in BASE/panav_loop_map.json, keyed by the snapshot and this code;
    entries not yet in a valid cache are scanned and added."""
    path = BASE / "panav_loop_map.json"
    key = cache_key(
        snapshot=str(SNAP), digest=snapshot_digest(SNAP), code=code_digest(loop_st_ids)
    )
    data = {}
    if not refresh and path.exists():
        d = json.loads(path.read_text())
        if d.get("key") == key:
            data = d["data"]
    todo = sorted(set(map(str, entries)) - set(data))
    for i, e in enumerate(todo, 1):
        data[e] = loop_st_ids(e)
        if i % 2000 == 0:
            log(f"  loop scan {i:,}/{len(todo):,}")
    if todo:
        BASE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "data": data}, sort_keys=True))
    return data

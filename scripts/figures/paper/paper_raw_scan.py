"""Light-weight scan of the raw BMRB NMR-STAR files for the paper's figures and numbers.

The release Parquet does not carry three per-entry facts that the Supplementary figures and
``scripts/manuscript/make_numbers.py`` need, so one scan reads them straight from
``data/raw/bmrb_entries/bmr*/bmr*_3.str``:

* ``_Entry.Submission_date`` -- the deposition date (Supplementary Fig. S5; make_numbers'
  newest submission date and the test sets' latest submission years);
* the sample-condition lists, resolved per shift table the way pH and temperature are:
  ``_Assigned_chem_shift_list.Sample_condition_list_ID`` points at a
  ``_Sample_condition_list`` whose ``_Sample_condition_variable`` loop holds the
  pressure / pH / temperature / ionic-strength rows (Supplementary Fig. S4). The pressure
  row is kept as deposited (``pressure_raw``); the value in bar is the release's
  ``pressure_bar``, converted by the pipeline;
* ``_Entity_natural_src.Organism_name_scientific`` per entity (Supplementary Fig. S5).

The scan splits each file into saveframes with a regular expression and parses the few
loops it needs with pynmrstar (``Loop.from_string``), so NMR-STAR quoting holds: a quote
closes a value only before white space ('baker's yeast' is one value, O'Donoghue one
name). A loop that pynmrstar cannot parse is recorded in the entry's ``errors`` and
counted on stderr, never read as empty. The scan runs in parallel over ~3 GB and is cached
as JSON in ``<cache>/paper_figures/raw_scan_<snapshot>.json`` (:func:`cache_file`, one file
per snapshot), keyed by the snapshot's ``BMRB_SNAPSHOT.json`` and the parsing code
(``paper_config.keyed_json``), so a parser change rescans. The snapshot is
``style_paper.RAW_BMRB`` unless ``raw_dir`` names another. Pass ``refresh=True`` to force a
rescan. It never imports pyarrow.

"Deposited" -- the paper's ONE definition (12 Nov 2026). :func:`chain_deposited` says
whether a chain's own condition list deposits pH, temperature and ionic strength, read
with the PIPELINE's parser: the condition rows go through
``trizod.bmrb.bmrb.SampleConditions`` and its getters with ``return_default=False``, so a
value counts as deposited exactly when the release holds the deposited value and not a
default (pH 7.0, 298 K, 0.1 M). The scan's own numbers (``cond[...]["ph"/"temp"/"ionic"]``)
read a value only when ``float()`` accepts it and miss values such as '298K', '293,15' or
'298-303' (11 temperatures and one ionic strength of the 2026-11 release); they stay for
pressure, but every "deposited" count of the paper (Fig. 2a/b, Supplementary Fig. S4, the
condition comparison of Fig. 4a and the ``\\n*NotDeposited*`` macros) uses
:func:`chain_deposited`.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_config as pc  # noqa: E402
import style_paper as sp  # noqa: E402

# Functions and patterns whose source keys a cache (pc.code_digest: scan_file,
# _rows_or_error, _loop_rows, _num, the regular expressions, _deposited_lists, _Saveframe,
# _entry_author_rows): any edit to them, a comment included, discards that cache and
# rescans the snapshot.


def _max_workers(workers: int | None) -> int:
    """Worker processes of a scan: ``workers``, else the CPU count, at most 8 (2 when
    the count is unknown)."""
    return workers or min(8, os.cpu_count() or 2)


def cache_file(name: str, raw_dir: Path | None = None) -> Path:
    """``<cache>/paper_figures/<name>_<snapshot digest>.json``: the cache of ``name`` for
    the raw snapshot ``raw_dir`` (default ``style_paper.RAW_BMRB``), one file per
    snapshot."""
    digest = pc.snapshot_digest(sp.RAW_BMRB if raw_dir is None else raw_dir)
    return sp.TMP / "paper_figures" / f"{name}_{digest[:16]}.json"


_FRAME_SPLIT = re.compile(r"(?m)^[ \t]*save_\S*[ \t]*$")
_SUB = re.compile(r"_Entry\.Submission_date\s+(\S+)")
_COND_ID = re.compile(r"_Sample_condition_list\.ID\s+(\S+)")
_ST_ID = re.compile(r"_Assigned_chem_shift_list\.ID\s+(\S+)")
_ST_COND = re.compile(r"_Assigned_chem_shift_list\.Sample_condition_list_ID\s+(\S+)")


def _loop_rows(chunk: str, category: str) -> list[dict]:
    """Rows of the first ``loop_`` of ``category`` in ``chunk``, as dicts (tag -> value).

    The loop is parsed with pynmrstar, so a quote closes a value only before white space
    (NMR-STAR). ``[]`` when ``chunk`` has no loop of ``category``; ``ValueError`` when it
    has one that cannot be parsed (never an empty list in its place)."""
    import pynmrstar

    i = chunk.find(f"_{category}.")
    if i < 0:
        return []
    lp = chunk.rfind("loop_", 0, i)
    if lp < 0 or not re.fullmatch(r"\s*", chunk[lp + 5 : i]):
        return []  # free tags of the category, not a loop
    end = chunk.find("stop_", i)
    if end < 0:
        raise ValueError(f"_{category} loop without stop_")
    try:
        loop = pynmrstar.Loop.from_string(chunk[lp : end + 5])
    except Exception as e:  # pynmrstar.exceptions.ParsingError and friends
        raise ValueError(f"cannot parse the _{category} loop: {e}") from e
    return [dict(zip(loop.tags, row)) for row in loop.data]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _rows_or_error(chunk: str, category: str, errors: list) -> list[dict]:
    """:func:`_loop_rows`, with a parse failure appended to ``errors`` (no rows)."""
    try:
        return _loop_rows(chunk, category)
    except ValueError as e:
        errors.append(str(e))
        return []


def scan_file(path: str) -> tuple[str, dict]:
    txt = Path(path).read_text(errors="ignore")
    eid = Path(path).parent.name.replace("bmr", "")
    rec: dict = {"sub": None, "cond": {}, "st": {}, "org": {}, "errors": []}
    m = _SUB.search(txt)
    rec["sub"] = m.group(1) if m else None
    for chunk in _FRAME_SPLIT.split(txt):
        if "_Sample_condition_list.ID" in chunk:
            m = _COND_ID.search(chunk)
            if not m:
                continue
            c = {"pressure_raw": None, "ph": None, "temp": None, "ionic": None}
            for row in _rows_or_error(
                chunk, "Sample_condition_variable", rec["errors"]
            ):
                t = row.get("Type", "").lower()
                val, unit = row.get("Val"), row.get("Val_units", "")
                if t == "pressure":
                    c["pressure_raw"] = [val, unit]
                elif t in ("ph", "ph*", "pd", "pd*"):
                    # pH* (meter reading in D2O) and pD count as a deposited pH, as in
                    # the parser; a plain pH row wins when an entry has both
                    if t == "ph" or c["ph"] is None:
                        c["ph"] = _num(val)
                elif "ionic strength" in t:
                    c["ionic"] = _num(val)
                elif "temp" in t:
                    c["temp"] = _num(val)
            rec["cond"][m.group(1)] = c
        if "_Assigned_chem_shift_list.ID" in chunk:
            m, mc = _ST_ID.search(chunk), _ST_COND.search(chunk)
            if m:
                rec["st"][m.group(1)] = mc.group(1) if mc else None
        if "_Entity_natural_src.Organism_name_scientific" in chunk:
            for row in _rows_or_error(chunk, "Entity_natural_src", rec["errors"]):
                rec["org"][row.get("Entity_ID", "1")] = row.get(
                    "Organism_name_scientific"
                )
    return eid, rec


def scan_raw(
    refresh: bool = False, workers: int | None = None, raw_dir: Path | None = None
) -> dict:
    """``{entry_id: {sub, cond: {list_id: {...}}, st: {st_id: list_id}, org: {entity: name}}}``
    of the snapshot ``raw_dir`` (default ``style_paper.RAW_BMRB``)."""
    raw_dir = Path(sp.RAW_BMRB if raw_dir is None else raw_dir)

    def run():
        files = []
        for d in sorted(os.listdir(raw_dir)):
            fs = sorted((raw_dir / d).glob("*.str"))
            if fs:
                files.append(str(fs[0]))
        with ProcessPoolExecutor(max_workers=_max_workers(workers)) as ex:
            return dict(ex.map(scan_file, files, chunksize=64))

    raw = pc.keyed_json(
        cache_file("raw_scan", raw_dir), _scan_inputs(raw_dir), run, refresh
    )
    bad = {e: r["errors"] for e, r in raw.items() if r.get("errors")}
    if bad:
        print(
            f"paper_raw_scan: {len(bad)} entries with a loop pynmrstar cannot parse "
            f"(read as no rows): {dict(list(bad.items())[:3])}",
            file=sys.stderr,
        )
    return raw


def _scan_inputs(raw_dir: Path) -> dict:
    """Cache key of the scan: the raw snapshot and the parsing code (no hand-bumped version)."""
    return {
        "snapshot": pc.snapshot_digest(raw_dir),
        "code": pc.code_digest(scan_file, _rows_or_error, _loop_rows, _num, _FRAME_SPLIT, _SUB, _COND_ID, _ST_ID, _ST_COND),
        "pynmrstar": _pynmrstar_version(),
    }  # fmt: skip


def _pynmrstar_version() -> str:
    """The installed pynmrstar version (part of every scan's cache key)."""
    import pynmrstar

    return pynmrstar.__version__


def chain_conditions(raw: dict, entry_id: str, st_id: str) -> dict | None:
    """The sample-condition record behind one chain's shift table (None if unresolved)."""
    rec = raw.get(str(entry_id))
    if rec is None:
        return None
    lid = rec["st"].get(str(st_id))
    if lid is None:
        return None
    return rec["cond"].get(lid)


# ---------------------------------------------------------------- deposited (pipeline)
DEPOSITED = ("ph", "temperature", "ionic_strength")


class _Saveframe:
    """The one method of a pynmrstar saveframe that ``bmrb.get_tag_vals`` calls."""

    def __init__(self, tags: dict):
        self._tags = tags

    def get_tag(self, tag):
        return self._tags[tag]


def _deposited_lists(task) -> tuple[str, dict]:
    """``(entry id, {condition list id: {condition: deposited}})`` for one raw file, read
    with the pipeline's ``SampleConditions`` (its row choice, unit handling and ranges)."""
    import logging

    import numpy as np

    from trizod.bmrb import bmrb as bm

    logging.getLogger("trizod.bmrb").setLevel(logging.CRITICAL)
    eid, path = task
    out = {}
    for chunk in _FRAME_SPLIT.split(Path(path).read_text(errors="ignore")):
        if "_Sample_condition_list.ID" not in chunk:
            continue
        m = _COND_ID.search(chunk)
        if not m:
            continue
        # a loop pynmrstar cannot parse deposits nothing (scan_raw reports it)
        rows = _rows_or_error(chunk, "Sample_condition_variable", [])
        sc = bm.SampleConditions(
            _Saveframe(
                {
                    "_Sample_condition_list.ID": [m.group(1)],
                    **{
                        f"_Sample_condition_variable.{k}": [r.get(k, ".") for r in rows]
                        for k in ("Type", "Val", "Val_units")
                    },
                }
            )
        )
        if sc.is_temperature_placeholder():
            # A raw 273 K is a placeholder unless the entry's own text states 0 C, which
            # the pipeline decides entry-wide (BmrbEntry): ask it, for these few entries.
            try:
                entry = bm.BmrbEntry(eid, str(Path(path).parent.parent))
                sc.zero_celsius_stated = bool(entry.zero_celsius_stated)
            except (
                Exception
            ):  # an entry the pipeline cannot parse keeps the placeholder
                pass
        vals = (
            sc.get_pH(return_default=False),
            sc.get_temperature(return_default=False),
            sc.get_ionic_strength(return_default=False),
        )
        out[m.group(1)] = {
            c: v is not None and bool(np.isfinite(v)) for c, v in zip(DEPOSITED, vals)
        }
    return eid, out


def _parser_version() -> str:
    """The pipeline's ``bmrb_parser_version()`` ("unknown" if it cannot be read)."""
    try:
        from trizod.provenance import bmrb_parser_version

        return bmrb_parser_version()
    except Exception:  # pragma: no cover - provenance is part of the package
        return "unknown"


def deposited_lists(
    raw: dict | None = None,
    refresh: bool = False,
    workers: int | None = None,
    raw_dir: Path | None = None,
) -> dict:
    """``{entry id: {condition list id: {"ph", "temperature", "ionic_strength": bool}}}``
    for every condition list that a shift table of the raw files (``raw_dir``, default
    ``style_paper.RAW_BMRB``; ``raw`` its :func:`scan_raw`) points at, read with the
    pipeline's parser (module docstring). Cached as JSON, keyed by the snapshot, the parser
    version and this code."""
    raw_dir = Path(sp.RAW_BMRB if raw_dir is None else raw_dir)
    raw = scan_raw(raw_dir=raw_dir) if raw is None else raw
    inputs = {
        "snapshot": pc.snapshot_digest(raw_dir),
        "parser": _parser_version(),
        "code": pc.code_digest(
            _deposited_lists, _Saveframe, _rows_or_error, _loop_rows
        ),
        "pynmrstar": _pynmrstar_version(),
    }

    def run():
        tasks = []
        for eid, rec in raw.items():
            fs = sorted((raw_dir / f"bmr{eid}").glob("*.str"))
            if fs and any(v is not None for v in rec["st"].values()):
                tasks.append((eid, str(fs[0])))
        with ProcessPoolExecutor(max_workers=_max_workers(workers)) as ex:
            return dict(ex.map(_deposited_lists, tasks, chunksize=64))

    return pc.keyed_json(
        cache_file("deposited_pipeline", raw_dir), inputs, run, refresh
    )


def chain_deposited(
    entry_ids, st_ids, refresh: bool = False, raw_dir: Path | None = None
) -> list[dict]:
    """Per chain (``entry_ids[i]``, ``st_ids[i]``): ``{"ph", "temperature",
    "ionic_strength": bool}``, True when the chain's own condition list deposits a value the
    pipeline reads (the release then holds it, not a default). A chain whose condition list
    cannot be resolved counts as depositing nothing (none in the 2026-11 release).
    ``raw_dir``: the raw snapshot (default ``style_paper.RAW_BMRB``)."""
    raw = scan_raw(raw_dir=raw_dir)
    dep = deposited_lists(raw, refresh=refresh, raw_dir=raw_dir)
    none = dict.fromkeys(DEPOSITED, False)
    out = []
    for e, s in zip(entry_ids, st_ids):
        lid = raw.get(str(e), {}).get("st", {}).get(str(s))
        out.append(dep.get(str(e), {}).get(lid, none) if lid is not None else none)
    return out


# ---------------------------------------------------------------- entry authors
AUTHORS_CACHE = sp.TMP / "paper_figures" / "entry_authors.json"


def _entry_author_rows(task) -> tuple[str, list]:
    """``(entry id, ["family|initial", ...])`` from the ``_Entry_author`` loop of one file:
    family name case-folded, plus the first letter of the given name (so that two
    depositors who only share a common family name are not one person). A loop that cannot
    be parsed raises: an empty list would read as "no author", and the pair as
    unclassified."""
    eid, path = task
    txt = Path(path).read_text(errors="ignore")
    out = []
    for row in _loop_rows(txt, "Entry_author"):
        fam = " ".join(str(row.get("Family_name", "")).split()).casefold()
        given = str(row.get("Given_name", "")).strip(". ")
        if fam and fam not in (".", "?"):
            out.append(f"{fam}|{given[:1].casefold() if given else ''}")
    return eid, sorted(set(out))


def entry_authors(entry_ids, workers: int | None = None) -> dict:
    """``{entry id: frozenset of "family|initial"}`` of the entries' depositors
    (``_Entry_author``), read from the raw files on demand and cached as JSON (entries are
    added to the cache; a deposited author list does not change within a snapshot)."""
    want = {str(e) for e in entry_ids}
    # per-entry cache, valid for one raw snapshot and this parsing code
    inputs = {"snapshot": pc.snapshot_digest(sp.RAW_BMRB), "code": pc.code_digest(_entry_author_rows, _loop_rows),
              "pynmrstar": _pynmrstar_version()}  # fmt: skip
    cache = pc.read_keyed(AUTHORS_CACHE, inputs) or {}
    todo = []
    for e in sorted(want - set(cache)):
        fs = sorted((sp.RAW_BMRB / f"bmr{e}").glob("*.str"))
        if fs:
            todo.append((e, str(fs[0])))
        else:
            cache[e] = []
    if todo:
        with ProcessPoolExecutor(max_workers=_max_workers(workers)) as ex:
            cache.update(dict(ex.map(_entry_author_rows, todo, chunksize=32)))
        pc.write_keyed(AUTHORS_CACHE, inputs, cache)
    return {e: frozenset(cache.get(e, [])) for e in want}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--refresh", action="store_true", help="rescan the snapshot, ignoring the cache"
    )
    r = scan_raw(refresh=ap.parse_args().refresh)
    print(len(r), "entries scanned")

"""Step 1: extract {1H}-15N heteronuclear NOE data from the local BMRB NMR-STAR v3
snapshot (no downloads).

Writes <base>/out/hetnoe_raw.parquet, out/lists_meta.parquet, out/counts_extract.json.

Run (TRIZOD_DATA_ROOT = the checkout that holds data/):
  uv run --with pyarrow python <this file> --base <new dated label folder> [--bmrb-dir <snapshot>]
then 02_join.py and 03_select.py with the same --base. Each run gets its own dated folder
(data/interim/threshold-calibration-hetnoe-<date>); there is no default, so a run never
overwrites the labels of an earlier one.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pynmrstar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import data_root, optional_sha256

# Data root: the checkout that holds data/ (_common.data_root).
ROOT = data_root()
BMRB_DIR = ROOT / "data" / "raw" / "bmrb_entries_2026-11-11"
PROCESSES = 12
# a temperature value below this is read as deg C, whatever its stated unit
KELVIN_MIN = 150
# the _Heteronucl_NOE loop tags read (those an entry lacks are skipped)
NOE_TAGS = [
    "Entity_assembly_ID_1",
    "Entity_ID_1",
    "Comp_index_ID_1",
    "Seq_ID_1",
    "Comp_ID_1",
    "Atom_ID_1",
    "Atom_ID_2",
    "Val",
    "Val_err",
]


def fnum(x):
    """``x`` as a float, NaN when it is no number (None, '.', text)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def cond_map(entry):
    """sample_conditions list ID -> {pH, T (K)}: the first pH and temperature of each list
    (NaN when not deposited), a temperature in deg C converted to K."""
    out = {}
    for sf in entry.get_saveframes_by_category("sample_conditions"):
        sid = sf.get_tag("ID")[0] if sf.get_tag("ID") else None
        d = {"pH": float("nan"), "T": float("nan")}
        for lp in sf.loops:
            if lp.category != "_Sample_condition_variable":
                continue
            for row in lp.get_tag(["Type", "Val", "Val_units"]):
                t, v, u = (str(row[0]).lower(), row[1], str(row[2]).lower())
                # the first value wins (d[...] != d[...]: still NaN)
                if t == "ph" and d["pH"] != d["pH"]:
                    d["pH"] = fnum(v)
                elif t == "temperature" and d["T"] != d["T"]:
                    val = fnum(v)
                    if u in ("c", "°c", "degc", "celsius") or (
                        val == val and val < KELVIN_MIN
                    ):
                        val = val + 273.15
                    d["T"] = val
        out[sid] = d
    return out


def first(sf, tag):
    """The first value of a saveframe tag, None when the tag is absent."""
    v = sf.get_tag(tag)
    return v[0] if v else None


def parse(entry_dir):
    """The hetNOE lists of one ``bmr<ID>`` folder: ``{"entry_id", "lists", "noe"}`` (list
    metadata and value rows), ``{"entry_id", "error"}`` when the file does not parse, None
    when it is unreadable or its text never mentions heteronucl_NOEs."""
    eid = entry_dir.name[3:]
    f = entry_dir / f"bmr{eid}_3.str"
    try:
        txt = f.read_text(errors="replace")
    except OSError:
        return None
    if "heteronucl_NOEs" not in txt:
        return None
    try:
        entry = pynmrstar.Entry.from_string(txt)
    except Exception as exc:  # pynmrstar raises many types: recorded, not fatal
        return {"entry_id": eid, "error": str(exc)[:200]}
    conds = cond_map(entry)
    lists, noe = [], []
    for sf in entry.get_saveframes_by_category("heteronucl_NOEs"):
        lid = first(sf, "ID")
        scid = first(sf, "Sample_condition_list_ID")
        c = conds.get(scid, {"pH": float("nan"), "T": float("nan")})
        meta = {
            "entry_id": eid,
            "list_id": lid,
            "sf": sf.name,
            "cond_id": scid,
            "pH": c["pH"],
            "T": c["T"],
            "field_1H_MHz": fnum(first(sf, "Spectrometer_frequency_1H")),
            "val_type": first(sf, "Heteronuclear_NOE_val_type"),
            "ref_val": first(sf, "NOE_ref_val"),
            "ref_desc": first(sf, "NOE_ref_description"),
            "details": first(sf, "Details"),
        }
        n = 0
        for lp in sf.loops:
            if lp.category != "_Heteronucl_NOE":
                continue
            have = [t for t in NOE_TAGS if t in lp.tags]
            for row in lp.get_tag(have):
                r = dict(zip(have, row))
                noe.append(
                    {
                        "entry_id": eid,
                        "list_id": lid,
                        "ea": r.get("Entity_assembly_ID_1"),
                        "ent": r.get("Entity_ID_1"),
                        "comp_index": r.get("Comp_index_ID_1"),
                        "seq_id": r.get("Seq_ID_1"),
                        "comp": r.get("Comp_ID_1"),
                        "atom1": r.get("Atom_ID_1"),
                        "atom2": r.get("Atom_ID_2"),
                        "val": fnum(r.get("Val")),
                        "err": fnum(r.get("Val_err")),
                    }
                )
                n += 1
        meta["n_rows"] = n
        lists.append(meta)
    return {"entry_id": eid, "lists": lists, "noe": noe}


def parse_args(argv=None):
    """The command line: --base (required) and --bmrb-dir."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--bmrb-dir", type=Path, default=BMRB_DIR, help=f"snapshot (default {BMRB_DIR})"
    )
    ap.add_argument(
        "--base", type=Path, required=True, help="the label folder (out/ is written)"
    )
    return ap.parse_args(argv)


def main(argv=None):
    """Scan every entry of the snapshot and write the hetNOE rows, list metadata and counts."""
    a = parse_args(argv)
    out = a.base / "out"
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(
        p for p in a.bmrb_dir.iterdir() if p.is_dir() and p.name.startswith("bmr")
    )
    with Pool(PROCESSES) as p:
        res = [r for r in p.imap_unordered(parse, dirs, chunksize=50) if r]
    errs = [r for r in res if "error" in r]
    lists = pd.DataFrame([m for r in res if "lists" in r for m in r["lists"]])
    noe = pd.DataFrame([x for r in res if "noe" in r for x in r["noe"]])
    for d in (lists, noe):
        for c in d.columns:
            if d[c].dtype == object:
                d[c] = d[c].astype(str)
    lists.to_parquet(out / "lists_meta.parquet")
    noe.to_parquet(out / "hetnoe_raw.parquet")
    counts = {
        "bmrb_dir": str(a.bmrb_dir),
        "bmrb_snapshot_sha256": optional_sha256(a.bmrb_dir / "BMRB_SNAPSHOT.json"),
        "entries_scanned": len(dirs),
        "parse_errors": len(errs),
        "error_entries": [e["entry_id"] for e in errs],
        "hetnoe_entries": int(lists.entry_id.nunique()),
        "hetnoe_lists": len(lists),
        "hetnoe_rows": len(noe),
    }
    (out / "counts_extract.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()

"""Follow-up to verify_coverage_2.py: for the matched keys whose rBMRB noref values disagree with
TriZOD val_ppm, compare rBMRB values with every assigned list of the snapshot entry (raw, averaged
per (Seq_ID, Atom_ID) as Screening_5 does) to tell a k->list mapping error from other causes.
"""

import os
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pynmrstar

ROOT = Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[2])
RB = ROOT / "data/external/rbmrb-zenodo-24023681/processed/data/rBMRB"
SNAP = ROOT / "data/raw/bmrb_entries_2026-11-11"
OUT = ROOT / "data/interim/rbmrb-compare-2026-11-27/verify_coverage_2"
BB5 = ["H", "N", "CA", "CB", "C"]
R = json.load(open(OUT / "results.json"))
bad = [b[0] for b in R["value_check"]["bad_examples"]]
d = json.load(open(RB / "bmrb_cs_data_withoffset_noref_v1.json"))
ri = {v: k for k, v in d["entry_ID"].items()}
T = pq.read_table(
    ROOT / "data/release/trizod-dataset-v0.4.1/trizod_dataset.parquet",
    columns=["id", "entry_id", "st_id", "entity_assem_id", "n_scored"],
).to_pandas()
sh = pq.read_table(
    ROOT / "data/release/trizod-dataset-v0.4.1/trizod_shifts.parquet",
    columns=["id", "seq_id", "atom_id", "val_ppm", "val_corrected_ppm"],
    filters=[
        (
            "id",
            "in",
            [i for i in T.id if i.split("_")[0] in {b.split("_")[0][3:] for b in bad}],
        )
    ],
).to_pandas()
out = {}
for key in bad:
    eid = key.split("_")[0][3:]
    k = int(key.split("_")[1])
    rbv = {
        (i + 1, a): v for a in BB5 for i, v in enumerate(d[a][ri[key]]) if v is not None
    }
    e = pynmrstar.Entry.from_file(str(SNAP / f"bmr{eid}/bmr{eid}_3.str"))
    res = {}
    for j, sf in enumerate(
        e.get_saveframes_by_category("assigned_chemical_shifts"), start=1
    ):
        lp = sf.get_loop("_Atom_chem_shift")
        tags = lp.tags
        g = defaultdict(list)
        asm = set()
        for r in lp.data:
            rr = dict(zip(tags, r))
            if rr["Atom_ID"] in BB5:
                g[(int(rr["Seq_ID"]), rr["Atom_ID"])].append(float(rr["Val"]))
                asm.add(rr.get("Entity_assembly_ID"))
        m = {kk: np.mean(v) for kk, v in g.items()}
        dup = sum(1 for v in g.values() if len(v) > 1)
        common = [kk for kk in rbv if kk in m]
        eq = sum(abs(m[kk] - rbv[kk]) < 1e-3 for kk in common)
        res[f"list{j}_ID{sf.get_tag('ID')[0]}"] = {
            "common": len(common),
            "equal": int(eq),
            "dup_keys": dup,
            "assemblies": sorted(map(str, asm)),
        }
    tz = {}
    for cid in T.id[T.entry_id == eid]:
        s = sh[sh.id == cid]
        m = {
            (int(a), b): v
            for a, b, v in zip(s.seq_id, s.atom_id, s.val_ppm)
            if b in BB5
        }
        common = [kk for kk in rbv if kk in m]
        tz[cid] = {
            "common": len(common),
            "equal": int(sum(abs(m[kk] - rbv[kk]) < 1e-3 for kk in common)),
        }
    out[key] = {"k": k, "n_rb": len(rbv), "snapshot_lists": res, "trizod_chains": tz}
json.dump(out, open(OUT / "valuecheck_bad_keys.json", "w"), indent=1, default=int)
for k_, v in out.items():
    print(k_, v["n_rb"], v["snapshot_lists"], v["trizod_chains"])

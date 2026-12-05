"""Step 3: pick one hetNOE list per chain and write reference C of the threshold framework.

Reads ``noe_residues_all.parquet`` of 02_join.py and writes ``noe_residues_primary.parquet``
(read by framework/compute.py and disprot_tiers.py, which re-join it to the build they
calibrate on) and ``counts_select.json``.

Kept: same-entry lists that joined with status "ok", residues scored in the label build.
One list per chain: the most residues, then the field closest to 600 MHz.

The former 03_analysis.py (MCC thresholds at 0.40 / 0.65, sensitivity sets, the figure) was
superseded by framework/compute.py and removed in Dec 2026; it is in git history.

Run: uv run --with pyarrow python <this file> --base <label folder of 01 and 02>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PREFERRED_FIELD_MHZ = 600  # among lists of equal size, the field closest to this wins
NO_FIELD = 1e9  # distance of a list without a field: it sorts last


def pick_one_list(r: pd.DataFrame) -> pd.DataFrame:
    """One hetNOE list per chain: most residues, then the field closest to 600 MHz."""
    s = (
        r.groupby(["chain", "entry_id", "list_id"])
        .agg(n=("val", "size"), field=("field", "first"))
        .reset_index()
    )
    s["df"] = (s.field - PREFERRED_FIELD_MHZ).abs().fillna(NO_FIELD)
    s = s.sort_values(
        ["chain", "n", "df"], ascending=[True, False, True]
    ).drop_duplicates("chain")
    return r.merge(
        s[["chain", "entry_id", "list_id"]], on=["chain", "entry_id", "list_id"]
    )


def prep(path: Path) -> pd.DataFrame:
    """Residues of 02_join.py, scored in the label build, field in MHz."""
    r = pd.read_parquet(path)
    r["field"] = np.where(r.field > 1e5, r.field / 1e6, r.field)
    r["G"] = r.G.astype(float)
    return r[r["mask"] & np.isfinite(r.G) & np.isfinite(r.val)].copy()


def main(argv=None) -> None:
    """Write noe_residues_primary.parquet and counts_select.json in <base>/out."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--base", type=Path, required=True, help="the label folder of 01 and 02"
    )
    out = ap.parse_args(argv).base / "out"
    noe = prep(out / "noe_residues_all.parquet")
    prim = pick_one_list(noe[noe.status == "ok"])
    prim.to_parquet(out / "noe_residues_primary.parquet")
    counts = {
        "chains": int(prim.chain.nunique()),
        "lists": int(prim.groupby(["entry_id", "list_id"]).ngroups),
        "residues": len(prim),
        "clusters": int(prim.cluster.nunique()),
        "duplicate_residue_rows": int(prim.duplicated(["chain", "idx0"]).sum()),
    }
    (out / "counts_select.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()

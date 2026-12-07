"""Supplementary Data 1: the TriZOD test set as a table, one row per test chain.

Joins the release's test rows (``split == "test_trizod"``) with the pin record
of the package bundle (``test/TriZOD_test_set_labels.tsv``: which pinned chain
each test chain resolves, and whether it was substituted) and writes

  Supplementary_Data_1.tsv   test_id, pinned_id, substituted, length,
                             test_component, chezod1325_homologue,
                             chezod1174_homologue, uniprot_ids, sequence

``chezod1325_homologue`` / ``chezod1174_homologue`` copy the release's
``chezod1325_overlap`` / ``chezod1174_overlap``: the chain meets the leakage
criterion against a sequence of that CheZOD set (ODiNPred's and SETH's training
data), so a predictor trained there should be benchmarked on the chains where it
is false.

Run:
  uv run --with pyarrow --with pandas python scripts/manuscript/supp_data1.py \\
      --release <release dir> --bundle <package bundle> \\
      --out publication/supplementary/Supplementary_Data_1.tsv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

COLUMNS = (
    "test_id", "pinned_id", "substituted", "length", "test_component",
    "chezod1325_homologue", "chezod1174_homologue", "uniprot_ids", "sequence",
)  # fmt: skip


def table(release: Path, bundle: Path) -> pd.DataFrame:
    """The test chains of ``release`` joined with their pin record of ``bundle``, in the
    order of ``COLUMNS`` and sorted by chain ID (numeric parts numerically). Stops when the
    two disagree on the test chains."""
    rows = pq.read_table(
        release / "trizod_dataset.parquet",
        columns=["id", "split", "sequence", "length", "test_component",
                 "chezod1325_overlap", "chezod1174_overlap", "uniprot_ids"],
    ).to_pandas()  # fmt: skip
    test = rows[rows.split == "test_trizod"].rename(
        columns={
            "id": "test_id",
            "chezod1325_overlap": "chezod1325_homologue",
            "chezod1174_overlap": "chezod1174_homologue",
        }
    )
    pin = pd.read_csv(bundle / "test" / "TriZOD_test_set_labels.tsv", sep="\t")
    out = test.merge(
        pin[["test_id", "pinned_id", "substituted"]], on="test_id", how="left"
    )
    if out.pinned_id.isna().any() or len(out) != len(pin):
        raise SystemExit("the release's test rows and the bundle's pin record disagree")
    out["uniprot_ids"] = out.uniprot_ids.map(
        lambda ids: ";".join(ids) if ids is not None else ""
    )
    return out.loc[:, list(COLUMNS)].sort_values("test_id", key=lambda s: s.map(_key))


def _key(chain_id: str) -> tuple:
    """Sort key of a chain ID such as ``6968_1_1_1``: its ``_`` parts, digits as integers."""
    return tuple(int(p) if p.isdigit() else p for p in str(chain_id).split("_"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--release", type=Path, default=os.environ.get("TRIZOD_RELEASE_DIR")
    )
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.release is None:
        ap.error("--release or TRIZOD_RELEASE_DIR is required")
    out = table(Path(a.release), a.bundle)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, sep="\t", index=False)
    n_h = int(out.chezod1325_homologue.fillna(False).astype(bool).sum())
    print(
        f"wrote {len(out)} test chains to {a.out} ({n_h} with a CheZOD1325 homologue)"
    )


if __name__ == "__main__":
    main()

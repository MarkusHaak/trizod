"""The hetNOE label join of the threshold calibration
(``scripts/validation/threshold_calibration/hetnoe/02_join.py``).

* An NOE enhancement list (I/I0 - 1) deposited without a value type is
  dropped; an all-negative ratio list whose value type is stated is kept
  (bug122).
* A residue listed twice in one list is dropped, both rows (bug129).
"""

import importlib.util
import os

import pandas as pd

from trizod import paths

SCRIPT = paths.ROOT / "scripts" / "validation" / "threshold_calibration" / "hetnoe"


def _load_join():
    """Import ``02_join.py``. Its data root is only a path at import time; the
    code checkout stands in for it, so no local data is needed."""
    spec = importlib.util.spec_from_file_location("hetnoe_join", SCRIPT / "02_join.py")
    module = importlib.util.module_from_spec(spec)
    had_root = "TRIZOD_ROOT" in os.environ
    os.environ.setdefault("TRIZOD_ROOT", str(paths.ROOT))
    try:
        spec.loader.exec_module(module)
    finally:
        if not had_root:
            del os.environ["TRIZOD_ROOT"]
    return module


J = _load_join()


def _raw(entry, lid, vals, seq_ids=None):
    n = len(vals)
    return pd.DataFrame(
        {
            "entry_id": entry,
            "list_id": lid,
            "ea": "1",
            "ent": "1",
            "comp_index": [str(i + 1) for i in range(n)],
            "seq_id": seq_ids or [str(i + 1) for i in range(n)],
            "comp": "ALA",
            "atom1": "N",
            "atom2": "H",
            "val": vals,
            "err": 0.01,
        }
    )


def test_enhancement_list_without_value_type_is_dropped():
    raw = pd.concat(
        [
            _raw("5131", "1", [-0.24, -0.28, -0.21, -0.15, -0.30]),  # type '.'
            _raw("51334", "1", [-0.4, -0.3, 0.0, -0.9, -0.5]),  # IDP, type stated
            _raw("100", "1", [0.8, 0.75, 0.82, 0.3, 0.79]),  # ordinary ratios
        ]
    )
    lists = pd.DataFrame(
        {
            "entry_id": ["5131", "51334", "100"],
            "kind": "noe",
            "list_id": "1",
            "pH": 7.0,
            "T": 298.0,
            "field_1H_MHz": 600.0,
            "val_type": [".", "peak height", "relative intensities"],
        }
    )
    counts = {"noe": {}}
    out = J.qc(raw, lists, "noe", counts)
    assert set(out.entry_id) == {"51334", "100"}
    qc = counts["noe"]["qc"]
    assert qc["lists_dropped_as_enhancement_ids"] == ["5131:1"]
    assert qc["all_negative_lists_kept_ids"] == ["51334:1"]


def test_repeated_residue_in_one_list_is_dropped():
    qcd = _raw("1", "1", [0.8, 0.7, -1.18, 0.33], seq_ids=["1", "2", "3", "3"])
    qcd = qcd.assign(pH=7.0, T=298.0, field_1H_MHz=600.0)
    rel = pd.DataFrame(
        {
            "id": ["1_1_1_1"],
            "entry_id": ["1"],
            "entity_assem_id": ["1"],
            "entity_id": ["1"],
            "st_id": ["1"],
            "sequence": ["AAAA"],
            "ph": [7.0],
            "temperature": [298.0],
        }
    )
    _, res, counts = J.join(qcd, rel, {"1_1_1_1"}, "noe", {})
    assert sorted(res.idx0) == [0, 1]
    assert counts["duplicate_residue_rows_dropped"] == 2

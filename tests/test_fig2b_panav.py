"""PANAV matching of the paper's Fig. S18 / ``\\nPanav*`` macros (scripts/figures/paper/fig2b_panav.py).

Guards the two failure modes found on 2026-11-28: a PANAV file from another BMRB snapshot
(silently different list counts) and panav.jar's placeholder for a nucleus a list has no shift of
(0.80 ppm for CB) entering the correlations as if it were a measurement.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pd = pytest.importorskip("pandas")
PAPER = Path(__file__).resolve().parents[1] / "scripts" / "figures" / "paper"
sys.path.insert(0, str(PAPER))
f2b = pytest.importorskip("fig2b_panav")


def _snapshot(tmp_path, ids):
    raw = tmp_path / "bmrb_entries"
    for e in ids:
        (raw / f"bmr{e}").mkdir(parents=True)
    return raw


def test_check_snapshot_accepts_matching_entry_set(tmp_path):
    raw = _snapshot(tmp_path, ["1", "2", "3"])
    f2b.check_snapshot({"1": {}, "2": None, "3": {"shift_lists": {}}}, raw)


def test_check_snapshot_rejects_panav_file_from_other_snapshot(tmp_path):
    raw = _snapshot(tmp_path, ["1", "2", "3", "4"])
    with pytest.raises(SystemExit, match="disagree"):
        f2b.check_snapshot({"1": {}, "2": {}, "3": {}}, raw)


def _df():
    return pd.DataFrame(
        {
            "id": ["1_1_1", "2_1_1"],
            "entry_id": ["1", "2"],
            "st_id": ["1", "1"],
            "total_bbshifts": [100, 80],
        }
        | {f"total_off_{a}_ppm": [0.5, 0.1] for a in f2b.ATOMS}
        | {f"lacs_off_{a}_ppm": [0.5, 0.1] for a in f2b.ATOMS}
    )


PAN = {
    "1": {
        "shift_lists": {"0": {"offsets": {"CA": -0.4, "CB": -0.6, "CO": 0.0, "N": 0.2}}}
    },
    "2": {
        "shift_lists": {"0": {"offsets": {"CA": 0.0, "CB": 0.8, "CO": 0.0, "N": 0.0}}}
    },
}
STMAP = {"1": ["1"], "2": ["1"]}


def test_match_st_masks_placeholder_for_missing_nucleus():
    # entry 2 has CA and N shifts only: PANAV's CB 0.80 and C 0.0 are placeholders
    present = {("1", "1"): {"CA", "CB", "C", "N"}, ("2", "1"): {"CA", "N"}}
    M, st = f2b.match_st(PAN, STMAP, _df(), present)
    assert len(M) == 2 and st["lists"] == 2
    r2 = M.set_index("entry_id").loc["2"]
    assert np.isnan(r2.neg_panav_CB) and np.isnan(r2.neg_panav_C)
    assert r2.neg_panav_CA == 0.0 and r2.neg_panav_N == 0.0
    r1 = M.set_index("entry_id").loc["1"]
    assert r1.neg_panav_CB == pytest.approx(0.6)
    assert st["placeholder_CB"] == 1 and st["placeholder_C"] == 1
    assert st["placeholder_CA"] == 0 and st["placeholder_N"] == 0


def test_lacs_share_counts_chains_at_or_above_half_a_ppm():
    """Panel b: the share of chains with |LACS offset| >= 0.5 ppm per atom, and with any;
    a missing offset counts as no offset."""
    df = pd.DataFrame(
        {f"lacs_off_{a}_ppm": [0.0, 0.0, 0.0, 0.0] for a in f2b.LACS_ATOMS}
        | {"lacs_off_CA_ppm": [0.5, -0.6, 0.49, np.nan], "lacs_off_N_ppm": [0.0, 0.7, 0.0, 0.0]}
    )  # fmt: skip
    share = f2b.lacs_share(df)
    assert list(share) == [*f2b.LACS_ATOMS, "any"]
    assert share["CA"] == 0.5 and share["N"] == 0.25 and share["C"] == 0.0
    assert share["any"] == 0.5  # chains 0 and 1


def test_atoms_present_reads_shifts_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    shifts = pd.DataFrame(
        {
            "id": ["1_1_1", "1_1_1", "2_1_1", "9_1_1"],
            "atom_id": ["CA", "CB", "N", "CB"],
        }
    )
    p = tmp_path / "shifts.parquet"
    shifts.to_parquet(p)
    got = f2b.atoms_present(_df(), p)
    assert got == {("1", "1"): {"CA", "CB"}, ("2", "1"): {"N"}}

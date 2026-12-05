"""The LACS comparison of TriZOD and rBMRB (``scripts/rbmrb/analyse_lacs.py`` and
``synth_numbers.py``).

* A list where TriZOD's LACS was not fitted is NaN in pairs.parquet; the numbers
  count it once and leave it out of every median and share (bug, review 2026-12).
* The comparison stops when the release and the re-run of this checkout's LACS on
  the release's own values disagree on a fitted list: a released 0.0 then cannot be
  read as "not fitted".
"""

import sys

import numpy as np
import pandas as pd
import pytest

from trizod import paths

pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

sys.path.insert(0, str(paths.ROOT / "scripts" / "rbmrb"))
import analyse_lacs as al
import synth_numbers as sn

nan = float("nan")


@pytest.mark.parametrize("written", [True, False], ids=["nan_written", "zero_written"])
def test_unfitted_lists_are_counted_once(written):
    # a: not fitted (released 0.0, no re-run fit); b: fitted as 0.0; d: not released.
    # pairs.parquet holds NaN for a as analyse_lacs writes it now, 0.0 in older files.
    P = pd.DataFrame({"key": ["a", "b", "c", "d"]})
    L = pd.DataFrame({"key": ["a", "b", "c", "d"]})
    for a in sn.ATOMS:
        P[f"tz_{a}"] = [nan if written else 0.0, 0.0, 0.4, nan]
        P[f"tzs_{a}"] = [nan, 0.0, 0.4, nan]
        L[f"tz_lacs_off_{a}_ppm"] = [0.0, 0.0, 0.4, nan]
    assert sn.leave_out_unfitted(P, L) == dict.fromkeys(sn.ATOMS, 1)
    for a in sn.ATOMS:
        np.testing.assert_array_equal(P[f"tz_{a}"], [nan, 0.0, 0.4, nan])


def test_tz_medians_leave_unfitted_lists_out():
    v2 = pd.DataFrame(
        {
            "rb_N": [-0.8, -0.9, -1.0, 0.5],
            "jar_N": [-0.4, -0.5, -0.6, nan],
            "tz_N": [-0.3, nan, -0.5, 0.2],
        }
    )
    out = sn.n_correction(v2)
    assert out["raised_with_jar_n"] == 3
    assert out["median_tz_raised_with_jar"] == -0.4
    assert out["median_tz_lacs_off_N_raised"] == -0.4


def test_nonzero_leaves_unfitted_lists_out():
    s = pd.Series([0.0, nan, 0.2, -1.0, nan])
    assert al.nonzero(s).tolist() == [False, False, True, True, False]


def test_shares_leave_unfitted_lists_out():
    s = pd.Series([0.0, nan, 0.2, -1.0, nan])
    assert al.frac_abs_le(s, 0.25) == pytest.approx(2 / 3)


def _pairs(rel, tzs, read=None):
    """Released offsets and the re-run of TriZOD's LACS on the scorer's own input
    (``tzs_<A>``; ``scorer_input_read`` False where the chain could not be read)."""
    X = pd.DataFrame({"key": [f"k{i}" for i in range(len(rel))]})
    X["scorer_input_read"] = [True] * len(rel) if read is None else read
    for a in al.ATOMS:
        X[f"tz_lacs_off_{a}_ppm"] = np.float32(rel) if a == "N" else 0.0
        X[f"tzs_{a}"] = tzs if a == "N" else nan
    return X


def test_release_and_rerun_agreeing_on_every_fit_pass():
    X = _pairs([0.0, 0.0, 1.234, nan], [nan, 0.003, 1.234, 0.5])
    assert al.fit_disagreements(X) == {}


def test_a_fit_the_release_lacks_or_reports_differently_stops_the_comparison():
    X = _pairs([0.0, 0.8, 0.8, 0.8], [0.4, nan, 0.9, 0.802])
    assert al.fit_disagreements(X) == {"N": ["k0", "k1", "k2"]}


def test_a_chain_the_rerun_could_not_read_stops_the_comparison():
    X = _pairs([0.0, 1.234], [nan, 1.234], read=[True, False])
    assert al.fit_disagreements(X) == {"unread": ["k1"]}


def test_a_failing_rerun_leaves_the_lacs_n_table_as_it_was(monkeypatch):
    """run_reruns swaps trizod.lacs.lacs._NCORR for makeshift's N baseline; an error
    in the loop must not leave the swapped table for the rest of the process."""
    import trizod.lacs.lacs as tl

    orig = tl._NCORR
    monkeypatch.setattr(tl, "_NCORR", orig)  # restored after the test, whatever happens
    monkeypatch.setattr(
        al, "ms_lacs", lambda seq, vals, split=None: dict.fromkeys(al.ATOMS, (nan, nan))
    )
    tables = []

    def fail_on_the_swapped_table(seq, nums, obs):
        tables.append(tl._NCORR)
        if tl._NCORR is not orig:
            raise RuntimeError("fit failed")
        return {}

    monkeypatch.setattr(tl, "compute_lacs_offsets", fail_on_the_swapped_table)
    vals = {a: np.full(6, nan) for a in al.ATOMS}
    with pytest.raises(RuntimeError, match="fit failed"):
        al.run_reruns({"k": ("ACDEFG", vals, vals)})
    assert tables[-1] is not orig  # the swap happened
    assert tl._NCORR is orig

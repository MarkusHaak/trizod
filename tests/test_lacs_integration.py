"""Tests for LACS pre-correction integrated into scoring pipeline."""

import numpy as np
import pytest

from trizod.constants import AA1TO3, BACKBONE_ATOMS, REFINED_WEIGHTS
from trizod.lacs.lacs import _RC_CA, _RC_CB, _RC_SHIFTS
from trizod.scoring.scoring import apply_lacs_correction, get_offset_corrected_shifts

SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
CA, CB = BACKBONE_ATOMS.index("CA"), BACKBONE_ATOMS.index("CB")
RC_CA = np.array([_RC_SHIFTS[aa][_RC_CA] for aa in SEQ])
RC_CB = np.array([_RC_SHIFTS[aa][_RC_CB] for aa in SEQ])  # 0.0 for Gly: no CB


def _misreferenced(error):
    """``(shifts, mask)`` of CA and CB, both ``error`` ppm too high.

    LACS needs secondary-shift variance on the (CA-CB) X-axis to fit its slope,
    so the Wishart random-coil values carry 1 ppm of Gaussian noise.
    """
    rng = np.random.default_rng(42)
    shifts = np.zeros((len(SEQ), len(BACKBONE_ATOMS)))
    mask = np.zeros(shifts.shape, dtype=bool)
    shifts[:, CA] = RC_CA + rng.normal(0, 1.0, len(SEQ)) + error
    shifts[:, CB] = RC_CB + rng.normal(0, 1.0, len(SEQ)) + error
    mask[:, CA] = True
    mask[:, CB] = RC_CB != 0.0
    return shifts, mask


@pytest.mark.parametrize("error", [2.0, -2.0])
def test_apply_lacs_correction_subtracts_the_offset(error):
    """Shifts ``error`` ppm too high give an offset of ``+error``, and the
    corrected shifts are the input minus it: the sign is part of the contract."""
    shifts, mask = _misreferenced(error)
    raw = shifts.copy()

    corrected, offsets, fitted = apply_lacs_correction(shifts, mask, SEQ)

    assert {"CA", "CB"} <= set(fitted)

    assert set(offsets) == set(BACKBONE_ATOMS)
    assert offsets["CA"] == pytest.approx(error, abs=0.7)
    assert offsets["CB"] == pytest.approx(error, abs=0.7)
    for j, atom in enumerate(BACKBONE_ATOMS):
        on = mask[:, j]
        np.testing.assert_allclose(corrected[on, j], raw[on, j] - offsets[atom])
        np.testing.assert_array_equal(corrected[~on, j], raw[~on, j])
    np.testing.assert_array_equal(shifts, raw)  # a copy is corrected


def test_lacs_correction_reaches_the_scored_differences():
    """Against a random-coil prediction, the differences the scorer forms are
    centred without the +2 ppm error in "lacs" mode and off by it in "none"."""
    shifts, mask = _misreferenced(2.0)
    table = [
        ("1", "1", str(i + 1), AA1TO3[SEQ[i]], BACKBONE_ATOMS[j], "C")
        + (repr(float(shifts[i, j])), "0.0", "1")
        for i, j in zip(*np.where(mask))
    ]
    predicted = {
        (i + 1, aa): {"CA": RC_CA[i], "CB": RC_CB[i]} for i, aa in enumerate(SEQ)
    }

    def mean_difference_ppm(mode):
        diffs = get_offset_corrected_shifts(SEQ, table, predicted, mode)[0]
        return diffs[mask[:, CA], CA].mean() * REFINED_WEIGHTS["CA"]

    assert mean_difference_ppm("none") == pytest.approx(2.0, abs=0.5)
    assert mean_difference_ppm("lacs") == pytest.approx(0.0, abs=0.5)


def test_apply_lacs_correction_passthrough_when_no_data():
    """Empty mask yields zero offsets and the input array unchanged."""
    seq = "A" * 10
    bbshifts_arr = np.arange(70.0).reshape(10, 7)
    bbshifts_mask = np.zeros((10, 7), dtype=bool)

    corrected_arr, offsets, fitted = apply_lacs_correction(
        bbshifts_arr, bbshifts_mask, seq
    )

    np.testing.assert_array_equal(corrected_arr, np.arange(70.0).reshape(10, 7))
    assert all(v == 0.0 for v in offsets.values())
    assert fitted == ()


# --------------------------------------------------------------------------- #
# Every fitted offset is applied as fitted, N and HN included; HB never
# --------------------------------------------------------------------------- #


def _apply_fitted(monkeypatch, fitted):
    """``apply_lacs_correction`` when LACS fits ``fitted`` (ppm per atom) on a
    chain with every atom type observed at every residue."""
    monkeypatch.setattr(
        "trizod.scoring.scoring.compute_lacs_offsets",
        lambda *args, **kwargs: dict(fitted),
    )
    shifts = np.arange(70.0).reshape(10, 7)
    mask = np.ones(shifts.shape, dtype=bool)
    corrected, applied, _ = apply_lacs_correction(shifts, mask, "A" * 10)
    return shifts, corrected, applied


@pytest.mark.parametrize(
    ("fitted_n", "fitted_h"),
    [(0.05, 0.01), (0.5, 0.1), (0.7, -0.12), (0.71, -0.13), (-2.0, 0.3)],
)
def test_every_fitted_offset_is_applied(monkeypatch, fitted_n, fitted_h):
    """No size limit for any atom: a small N or HN offset is applied and
    reported as fitted, as are the 13C and HA ones."""
    fitted = {"C": 0.05, "CA": -0.04, "CB": 0.03, "HA": 0.01, "H": fitted_h}
    fitted |= {"N": fitted_n, "HB": 0.01}
    shifts, corrected, applied = _apply_fitted(monkeypatch, fitted)

    assert applied["N"] == fitted_n
    assert applied["H"] == fitted_h
    assert [applied[a] for a in ("C", "CA", "CB", "HA")] == [0.05, -0.04, 0.03, 0.01]
    assert applied["HB"] == 0.0
    for j, atom in enumerate(BACKBONE_ATOMS):
        np.testing.assert_allclose(corrected[:, j], shifts[:, j] - applied[atom])


def test_an_offset_lacs_did_not_fit_is_not_applied(monkeypatch):
    """``None`` (too few points) is reported and applied as 0, and not named
    as fitted."""
    fitted = dict.fromkeys(("C", "CA", "CB", "HA"), None) | {"H": None, "N": 0.3}
    shifts, corrected, applied = _apply_fitted(monkeypatch, fitted)

    assert applied == dict.fromkeys(BACKBONE_ATOMS, 0.0) | {"N": 0.3}
    mask = np.ones(shifts.shape, dtype=bool)
    assert apply_lacs_correction(shifts, mask, "A" * 10)[2] == ("N",)
    np.testing.assert_allclose(corrected, shifts - [applied[a] for a in BACKBONE_ATOMS])

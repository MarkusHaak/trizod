"""Tests for ``output_dataset()``: shift emission (``--include-shifts``) and the JSON."""

import numpy as np
import pandas as pd
import pytest

from trizod.constants import BACKBONE_ATOMS
from trizod.trizod import output_dataset

SIDECHAIN_SPLIT_ATOMS = ["HA2", "HA3", "HB1", "HB2", "HB3"]


def _make_df(n_cols):
    """Minimal one-row scored DataFrame with an (N, n_cols) bbshifts array."""
    seq = "AGAGA"
    bbshifts = np.arange(len(seq) * n_cols, dtype=float).reshape(len(seq), n_cols)
    return pd.DataFrame(
        {
            "entryID": ["12345"],
            "stID": ["1"],
            "entity_assemID": ["1"],
            "entityID": ["1"],
            "entity_name": ["test peptide"],
            "seq": [seq],
            "k": [[3] * len(seq)],
            "zscores": [[0.5] * len(seq)],
            "pass_post": [True],
            "bbshifts": [bbshifts],
        }
    )


def _csv_output(df, tmp_path, include_shifts, no_shift_averaging):
    """The CSV ``output_dataset`` writes for ``df`` (Z-scores, 4 decimals)."""
    output_dataset(
        df,
        tmp_path / "scores",
        "csv",
        ["zscores"],
        4,
        include_shifts=include_shifts,
        no_shift_averaging=no_shift_averaging,
    )
    return pd.read_csv(tmp_path / "scores.csv")


@pytest.mark.parametrize(
    ("no_shift_averaging", "atoms"),
    [
        pytest.param(False, list(BACKBONE_ATOMS), id="averaged"),
        pytest.param(
            True, list(BACKBONE_ATOMS) + SIDECHAIN_SPLIT_ATOMS, id="split-protons"
        ),
    ],
)
def test_include_shifts_emits_the_bbshifts_columns_in_order(
    tmp_path, no_shift_averaging, atoms
):
    """--include-shifts writes column i of ``bbshifts`` as atom i: the averaged
    backbone atoms, or with --no-shift-averaging the 12-column layout."""
    df = _make_df(len(atoms))
    bbshifts = df.at[0, "bbshifts"]
    dout = _csv_output(
        df, tmp_path, include_shifts=True, no_shift_averaging=no_shift_averaging
    )
    for i, atom_type in enumerate(atoms):
        assert atom_type in dout.columns, f"missing shift column {atom_type}"
        assert dout[atom_type].to_numpy() == pytest.approx(bbshifts[:, i])


def test_no_include_shifts_emits_no_shift_columns(tmp_path):
    """Without --include-shifts no shift column is written."""
    df = _make_df(len(BACKBONE_ATOMS))
    dout = _csv_output(df, tmp_path, include_shifts=False, no_shift_averaging=False)
    for atom_type in list(BACKBONE_ATOMS) + SIDECHAIN_SPLIT_ATOMS:
        assert atom_type not in dout.columns


def test_include_shifts_does_not_mutate_backbone_atoms(tmp_path):
    """The shift-name list must be a copy: BACKBONE_ATOMS is module-global."""
    before = list(BACKBONE_ATOMS)
    df = _make_df(len(BACKBONE_ATOMS) + len(SIDECHAIN_SPLIT_ATOMS))
    _csv_output(df, tmp_path, include_shifts=True, no_shift_averaging=True)
    assert list(BACKBONE_ATOMS) == before


def test_json_without_a_scored_row(tmp_path):
    """A run where no chain is scored (none passes the pre-filter, or every
    one fails scoring) writes an empty JSON: every column the JSON holds is a
    placeholder of fill_row_data, not only created by scoring."""
    from tests._stubs import Entry, Sample, emit_scores_json, fill

    row = fill(Entry({"1": Sample()}))
    frame = pd.DataFrame([row]).assign(
        pass_post=False, zscores=None, bbshifts=None, gscores=None
    )
    assert emit_scores_json(frame, tmp_path) == []

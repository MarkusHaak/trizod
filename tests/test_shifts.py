"""The complete deposited shift table, and the re-referencing attached to it.

``trizod_shifts.parquet`` ships every assigned chemical shift of every released
chain — backbone *and* side chain — as deposited, plus a second, explicitly
labelled column holding the re-referenced value where a trustworthy offset
exists.

Two things are load-bearing here and are pinned by these tests:

1. **Scoring is untouched.** ``get_valid_bbshifts()`` still returns exactly what
   it returned before, so z/g/k and both offset dicts are bit-identical.
2. **Units.** The two offsets TriZOD carries are in *different units* —
   ``lacs_off_<atom>_ppm`` in ppm, ``off_<atom>_sigma`` in multiples of the
   per-atom POTENCI RMSD — and adding them together is a unit error of tens of
   ppm. ``val_corrected_ppm`` must reproduce the shift the scorer actually
   used, which is the only end-to-end check that catches the mistake.
"""

import copy

import numpy as np
import pytest

from tests.conftest import BMRB_DIR, requires_bmrb_data
from trizod.bmrb.bmrb import (
    BB_ATOM_IDS,
    get_deposited_shifts,
    get_sidechain_shifts,
    get_valid_bbshifts,
)
from trizod.constants import AA3TO1, BACKBONE_ATOMS, REFINED_WEIGHTS
from trizod.offsets import total_offset_ppm
from trizod.shifts import (
    OFFSET_SOURCES,
    SIDECHAIN_MAX_ABS_LACS_PPM,
    ScorerInput,
    annotate_mad,
    annotate_offsets,
    backbone_slot,
    chain_offsets,
    load_mad_reference,
    scorer_input,
)

# 4-residue toy chain (ALA-LEU-PHE-GLY). Tuple layout mirrors ShiftTable.shifts:
# (entity_assembly_ID, entity_ID, Seq_ID, Comp_ID, Atom_ID, Atom_type, Val,
#  Val_err, Ambiguity_code), all strings as parsed from NMR-STAR.
TOY_SEQ = "ALFG"
TOY_SHIFTS = [
    # --- backbone ---------------------------------------------------------
    ("1", "1", "1", "ALA", "CA", "C", "52.30", "0.10", "1"),
    ("1", "1", "1", "ALA", "CB", "C", "19.10", "0.10", "1"),
    ("1", "1", "1", "ALA", "HB1", "H", "1.35", "0.02", "1"),
    ("1", "1", "1", "ALA", "N", "N", "125.10", "0.20", "1"),
    ("1", "1", "2", "LEU", "CA", "C", "55.10", "0.10", "1"),
    ("1", "1", "2", "LEU", "H", "H", "8.21", "0.02", "1"),
    ("1", "1", "2", "LEU", "HB2", "H", "1.60", "0.02", "2"),
    ("1", "1", "2", "LEU", "HB3", "H", "1.70", "0.02", "2"),
    ("1", "1", "2", "LEU", "C", "C", "176.20", "0.10", "1"),
    ("1", "1", "3", "PHE", "N", "N", "120.40", "0.20", "1"),
    ("1", "1", "4", "GLY", "HA2", "H", "3.95", "0.02", "2"),
    ("1", "1", "4", "GLY", "HA3", "H", "4.05", "0.02", "2"),
    # --- side chain -------------------------------------------------------
    ("1", "1", "2", "LEU", "CD1", "C", "24.50", "0.20", "2"),
    ("1", "1", "2", "LEU", "CD2", "C", "23.10", "0.20", "2"),
    ("1", "1", "2", "LEU", "HD11", "H", "0.85", "5.00", "2"),
    ("1", "1", "3", "PHE", "CD1", "C", "131.50", "0.30", "3"),
    ("1", "1", "3", "PHE", "HD1", "H", "7.15", "", "3"),
    ("1", "1", "2", "LEU", "ND2", "N", "112.30", "0.30", "1"),
]

#: A scores.json record's offset block, in the post-rename spelling.
TOY_RECORD = {
    "lacs_off_C_ppm": 0.0,
    "lacs_off_CA_ppm": 0.16,
    "lacs_off_CB_ppm": 0.16,
    "lacs_off_H_ppm": -0.05,
    "lacs_off_HA_ppm": -0.06,
    "lacs_off_HB_ppm": 0.0,
    "lacs_off_N_ppm": 0.87,
    "off_C_sigma": 1.3404011677,
    "off_CA_sigma": 0.0,
    "off_CB_sigma": -1.7826683938,
    "off_H_sigma": 0.0,
    "off_HA_sigma": 0.0,
    "off_HB_sigma": -1.4204271123,
    "off_N_sigma": -0.6955098727,
}


#: The frozen far-outlier reference, loaded once.
MAD_REFERENCE = load_mad_reference()


def _read(record, slots=BACKBONE_ATOMS):
    """What the scorer read of a chain whose every slot has a value and on which
    LACS fitted the record's carbon offset (the toy chain is too short for
    LACS: the tests state what a real chain would give)."""
    return ScorerInput(frozenset(slots), record["lacs_off_CA_ppm"])


def _toy_table(record=TOY_RECORD, read=None):
    df = get_deposited_shifts(TOY_SHIFTS, TOY_SEQ)
    offsets = chain_offsets(record, _read(record) if read is None else read)
    return annotate_mad(annotate_offsets(df, offsets), MAD_REFERENCE)


def _row(df, seq_id, atom_id):
    sel = df[(df["seq_id"] == seq_id) & (df["atom_id"] == atom_id)]
    assert len(sel) == 1, f"expected exactly one row for {seq_id}/{atom_id}"
    return sel.iloc[0]


# --------------------------------------------------------------------------- #
# extraction: the table is complete, and it is raw
# --------------------------------------------------------------------------- #


def test_deposited_shifts_cover_backbone_and_side_chain():
    """Every deposited value of a canonical residue appears exactly once, with
    ``is_backbone`` partitioning them on the scoring path's own whitelist."""
    df = get_deposited_shifts(TOY_SHIFTS, TOY_SEQ)

    assert set(zip(df["seq_id"], df["atom_id"])) == {
        (int(t[2]), t[4]) for t in TOY_SHIFTS
    }
    assert set(df.loc[df["is_backbone"], "atom_id"]) <= BB_ATOM_IDS
    assert not set(df.loc[~df["is_backbone"], "atom_id"]) & BB_ATOM_IDS
    # the partition is the whitelist, nothing else
    assert list(df["is_backbone"]) == [a in BB_ATOM_IDS for a in df["atom_id"]]
    for seq_id, comp_id in zip(df["seq_id"], df["comp_id"]):
        assert TOY_SEQ[seq_id - 1] == AA3TO1[comp_id]


def test_backbone_values_are_the_raw_deposited_ones():
    """``val_ppm`` on a backbone row is what ``get_valid_bbshifts`` reads before
    any correction — never a corrected or averaged value."""
    df = get_deposited_shifts(TOY_SHIFTS, TOY_SEQ)
    bbshifts_arr, bbshifts_mask = get_valid_bbshifts(TOY_SHIFTS, TOY_SEQ)

    for pos, atom in zip(*np.where(bbshifts_mask)):
        slot = BACKBONE_ATOMS[atom]
        in_slot = np.array(
            [backbone_slot(c, a) == slot for c, a in zip(df["comp_id"], df["atom_id"])]
        )
        rows = df[(df["seq_id"] == pos + 1).to_numpy() & in_slot]
        assert len(rows) >= 1
        # get_valid_bbshifts averages degenerate partners (HB2/HB3, GLY HA2/HA3)
        assert rows["val_ppm"].mean() == pytest.approx(bbshifts_arr[pos, atom])
    # ... and the deposited partners are kept apart, not pre-averaged
    hb = df[(df["seq_id"] == 2) & df["atom_id"].isin(["HB2", "HB3"])]
    assert sorted(hb["val_ppm"]) == [1.60, 1.70]


def test_backbone_rows_keep_the_values_the_scorer_filters_out():
    """The scoring path drops values with ``Val_err > 1.3`` or an ambiguity code
    outside {1,2}; the published table keeps them, with the code as data. The
    backbone ambiguity whitelist alone would discard 85,831 aromatic
    ring-degenerate values corpus-wide."""
    shifts = [
        ("1", "1", "1", "LEU", "CA", "C", "55.10", "9.90", "1"),  # err > 1.3
        ("1", "1", "1", "LEU", "CB", "C", "42.10", "0.10", "3"),  # code 3
    ]
    df = get_deposited_shifts(shifts, "L")

    assert set(df["atom_id"]) == {"CA", "CB"}
    assert bool(df["is_backbone"].all())
    assert _row(df, 1, "CB")["ambiguity_code"] == 3
    assert _row(df, 1, "CA")["val_err_ppm"] == 9.90
    # the scoring path sees neither
    arr, mask = get_valid_bbshifts(shifts, "L")
    assert not mask.any()


def test_malformed_metadata_survives_extraction():
    """A junk ``Val_err`` or ``Ambiguity_code`` is carried metadata, not a guard.
    Codes that are not a single digit become null (0 is kept: no dictionary
    code, but deposited data, which the scorer does not read)."""
    shifts = [
        ("1", "1", "1", "LEU", "CD1", "C", "24.50", "n/a", "?"),
        ("1", "1", "1", "LEU", "CA", "C", "55.10", ".", "42"),
        ("1", "1", "1", "LEU", "HD11", "H", "0.85", "0.01", "2"),
        ("1", "1", "1", "LEU", "HB2", "H", "1.60", "0.01", "0"),
    ]
    df = get_deposited_shifts(shifts, "L")

    assert df is not None and len(df) == 4
    assert sorted(df["val_ppm"]) == [0.85, 1.60, 24.50, 55.10]
    assert int(df["val_err_ppm"].isna().sum()) == 2
    assert int(df["ambiguity_code"].isna().sum()) == 2
    assert _row(df, 1, "HB2")["ambiguity_code"] == 0
    assert "HB" not in scorer_input(shifts, "L").slots


def test_sequence_mismatch_rejects_the_table():
    """Same sequence-consistency guard as the backbone read, so
    ``sequence[seq_id - 1]`` is a safe join key downstream."""
    assert get_deposited_shifts(TOY_SHIFTS, "AAFG") is None
    assert get_valid_bbshifts(TOY_SHIFTS, "AAFG") is None


def test_get_sidechain_shifts_is_the_complement():
    """The side-chain-only view (used by scripts/sidechain_coverage.py) is
    exactly the ``~is_backbone`` slice of the full table."""
    full = get_deposited_shifts(TOY_SHIFTS, TOY_SEQ)
    sc = get_sidechain_shifts(TOY_SHIFTS, TOY_SEQ)

    assert "is_backbone" not in sc.columns
    assert list(sc["atom_id"]) == list(full.loc[~full["is_backbone"], "atom_id"])
    assert not set(sc["atom_id"]) & BB_ATOM_IDS


# --------------------------------------------------------------------------- #
# the offset policy
# --------------------------------------------------------------------------- #


def test_backbone_slot_mirrors_get_valid_bbshifts():
    """Degenerate partners map onto the slot the scoring path averages them into
    — and only for the residues where it does so."""
    assert [backbone_slot("LEU", a) for a in BACKBONE_ATOMS] == BACKBONE_ATOMS
    assert backbone_slot("LEU", "HB2") == "HB"
    assert backbone_slot("LEU", "HB3") == "HB"
    assert backbone_slot("ALA", "HB1") == "HB"
    assert backbone_slot("GLY", "HA2") == "HA"
    assert backbone_slot("GLY", "HA3") == "HA"
    # get_valid_bbshifts rejects the whole chain for these, so there is no slot
    assert backbone_slot("LEU", "HB1") is None
    assert backbone_slot("LEU", "HA2") is None
    assert backbone_slot("LEU", "CD1") is None


def test_backbone_correction_is_lacs_ppm_plus_potenci_sigma_times_weight():
    """The unit trap, pinned. ``off_<atom>_sigma`` is a multiple of the POTENCI
    RMSD and must be scaled by REFINED_WEIGHTS before it can be subtracted from
    a ppm shift; ``lacs_off_<atom>_ppm`` must not be."""
    df = _toy_table()

    cb = _row(df, 1, "CB")
    expected = total_offset_ppm("CB", 0.16, -1.7826683938)
    assert cb["offset_applied_ppm"] == pytest.approx(expected)
    assert cb["val_corrected_ppm"] == pytest.approx(19.10 - expected)
    # the naive sigma+ppm sum is a different number: that is the whole point
    naive = 0.16 + -1.7826683938
    assert abs(expected - naive) > 1.0
    assert cb["offset_applied_ppm"] != pytest.approx(naive)


def test_backbone_uses_its_own_per_atom_offset():
    """N is corrected by the N offset, CA by the CA offset — never by a shared
    one."""
    df = _toy_table()

    assert _row(df, 3, "N")["offset_applied_ppm"] == pytest.approx(
        total_offset_ppm("N", 0.87, -0.6955098727)
    )
    assert _row(df, 2, "CA")["offset_applied_ppm"] == pytest.approx(
        total_offset_ppm("CA", 0.16, 0.0)
    )
    # degenerate partners inherit the slot's offset, not their own atom_id's
    for atom in ("HB2", "HB3"):
        assert _row(df, 2, atom)["offset_applied_ppm"] == pytest.approx(
            total_offset_ppm("HB", 0.0, -1.4204271123)
        )
    for atom in ("HA2", "HA3"):
        assert _row(df, 4, atom)["offset_applied_ppm"] == pytest.approx(
            total_offset_ppm("HA", -0.06, 0.0)
        )


def test_offset_source_names_the_estimators_that_contributed():
    df = _toy_table()

    assert set(df["offset_source"]) <= set(OFFSET_SOURCES)
    # CB: LACS 0.16 and POTENCI -1.78 sigma both non-zero
    assert _row(df, 1, "CB")["offset_source"] == "lacs+potenci"
    # CA: LACS 0.16, POTENCI rejected (0.0)
    assert _row(df, 2, "CA")["offset_source"] == "lacs_only"
    # HB: LACS does not cover HB (always 0.0), POTENCI -1.42 sigma
    assert _row(df, 2, "HB2")["offset_source"] == "potenci_only"
    # C: the scorer read C and both estimators gave zero -> nothing was
    # subtracted, and the row says so with 0.0, not a null. This is the 0.0
    # case _OFFSET_SOURCE_VALUES documents, and it is the one backbone branch
    # of _backbone_offset that nothing else exercises.
    record = dict(TOY_RECORD, off_C_sigma=0.0)
    zero = _toy_table(record)
    c = _row(zero, 2, "C")
    assert c["offset_source"] == "none"
    assert c["offset_applied_ppm"] == pytest.approx(0.0)
    assert c["val_corrected_ppm"] == pytest.approx(c["val_ppm"])
    assert set(zero.loc[zero["offset_source"] == "none", "offset_applied_ppm"]) <= {0.0}


def test_side_chain_protons_and_nitrogens_are_never_corrected():
    """Measured transfer slopes are 0.079 (1H) and 0.366 (15N), both below the
    0.5 break-even: applying the backbone offset inflates the error (MSE x1.131
    and x1.075). The corrected column is NULL, never a copy of the raw value."""
    df = _toy_table()
    sc = df[~df["is_backbone"]]

    for _, row in sc[sc["atom_type"].isin(["H", "N"])].iterrows():
        assert row["offset_source"] == "not_transferable"
        assert np.isnan(row["val_corrected_ppm"])
        assert np.isnan(row["offset_applied_ppm"])
    assert len(sc[sc["atom_type"].isin(["H", "N"])]) >= 3


def test_side_chain_carbons_use_the_chain_lacs_ca_offset():
    """Transfer slope 0.785 (side-chain MSE x0.79). Single atom, CA: the
    count-weighted and POTENCI-propagated variants all measure worse."""
    df = _toy_table()
    sc = df[~df["is_backbone"] & (df["atom_type"] == "C")]

    assert len(sc) == 3
    for _, row in sc.iterrows():
        assert row["offset_source"] == "lacs_only"
        assert row["offset_applied_ppm"] == pytest.approx(0.16)
        assert row["val_corrected_ppm"] == pytest.approx(row["val_ppm"] - 0.16)


def test_side_chain_carbons_do_not_take_the_potenci_term():
    """The POTENCI residual of CA transfers at only 0.093: side-chain carbons
    get the LACS part of the offset the CA row carries, and only that."""
    df = _toy_table(dict(TOY_RECORD, off_CA_sigma=2.0))
    sc = df[~df["is_backbone"] & (df["atom_type"] == "C")]

    assert len(sc) == 3
    assert list(sc["offset_applied_ppm"]) == pytest.approx([0.16] * 3)
    assert set(sc["offset_source"]) == {"lacs_only"}
    assert _row(df, 2, "CA")["offset_applied_ppm"] == pytest.approx(
        0.16 + 2.0 * REFINED_WEIGHTS["CA"]
    )


def test_side_chain_carbon_offset_is_withheld_above_the_gate():
    """13 of 16,851 chains carry |lacs_off_CA| > 5 ppm — real gross deposition
    errors, but only 5 of the 9 with side-chain data transfer. Ungated the MSE
    ratio blows up to 7.42, so those rows ship raw with an explicit NULL."""
    record = dict(TOY_RECORD, lacs_off_CA_ppm=SIDECHAIN_MAX_ABS_LACS_PPM + 0.01)
    df = _toy_table(record)
    sc = df[~df["is_backbone"] & (df["atom_type"] == "C")]

    assert len(sc) == 3
    assert set(sc["offset_source"]) == {"not_transferable"}
    assert sc["val_corrected_ppm"].isna().all()
    assert sc["offset_applied_ppm"].isna().all()
    # the backbone rows of the same chain still carry it: the scorer applied it
    assert _row(df, 2, "CA")["offset_applied_ppm"] == pytest.approx(
        total_offset_ppm("CA", SIDECHAIN_MAX_ABS_LACS_PPM + 0.01, 0.0)
    )


def test_a_zero_lacs_offset_is_a_no_op_not_a_null():
    """LACS fitted 0.0: a measured no-op, so the side-chain carbons ship
    corrected == raw with ``offset_source='none'``."""
    df = _toy_table(dict(TOY_RECORD, lacs_off_CA_ppm=0.0))
    sc = df[~df["is_backbone"] & (df["atom_type"] == "C")]

    assert set(sc["offset_source"]) == {"none"}
    assert (sc["offset_applied_ppm"] == 0.0).all()
    assert (sc["val_corrected_ppm"] == sc["val_ppm"]).all()


def test_side_chain_carbons_are_null_where_lacs_fitted_nothing():
    """The record holds 0.0 both when LACS fitted zero and when it could not fit
    at all (too few residues with CA and CB). Only the first is a measured
    no-op; without a fit no carbon offset is known, so nothing is published."""
    record = dict(TOY_RECORD, lacs_off_CA_ppm=0.0, lacs_off_CB_ppm=0.0)
    df = _toy_table(record, ScorerInput(frozenset(BACKBONE_ATOMS), None))
    sc = df[~df["is_backbone"] & (df["atom_type"] == "C")]

    assert len(sc) == 3
    assert set(sc["offset_source"]) == {"none"}
    assert sc["val_corrected_ppm"].isna().all()
    assert sc["offset_applied_ppm"].isna().all()
    # the backbone rows are what the scorer read: CA with its POTENCI term only
    ca = _row(df, 2, "CA")
    assert ca["offset_applied_ppm"] == pytest.approx(0.0)
    assert ca["val_corrected_ppm"] == pytest.approx(ca["val_ppm"])


def test_a_slot_the_scorer_read_no_value_of_is_null():
    """A backbone atom type of which the scorer kept no value (all dropped by
    Val_err > 1.3 ppm or the ambiguity code) has no offset: its 0.0 in the
    record is a default, not an estimate, so its rows are NULL."""
    slots = set(BACKBONE_ATOMS) - {"CB"}
    df = _toy_table(TOY_RECORD, _read(TOY_RECORD, slots))

    cb = _row(df, 1, "CB")
    assert cb["offset_source"] == "none"
    assert np.isnan(cb["offset_applied_ppm"]) and np.isnan(cb["val_corrected_ppm"])
    assert _row(df, 1, "CA")["offset_applied_ppm"] == pytest.approx(
        total_offset_ppm("CA", 0.16, 0.0)
    )


def test_scorer_input_is_what_get_valid_bbshifts_keeps():
    """The slots come from the scorer's own read, filters included; LACS needs
    far more than four residues, so it fits nothing on the toy chain."""
    read = scorer_input(TOY_SHIFTS, TOY_SEQ)
    assert read == ScorerInput(frozenset(BACKBONE_ATOMS), None)

    no_cb = [t[:7] + ("9.90",) + t[8:] if t[4] == "CB" else t for t in TOY_SHIFTS]
    assert scorer_input(no_cb, TOY_SEQ).slots == frozenset(BACKBONE_ATOMS) - {"CB"}
    assert scorer_input(TOY_SHIFTS, "AAFG") == ScorerInput(frozenset(), None)


def test_a_record_the_deposited_shifts_cannot_give_is_an_error():
    """The record's LACS carbon offset must be what LACS fits from the chain's
    shifts; otherwise the bundle was scored from other shifts or other code."""
    with pytest.raises(ValueError, match="lacs_off_CA_ppm"):
        chain_offsets(TOY_RECORD, ScorerInput(frozenset(BACKBONE_ATOMS), None))
    with pytest.raises(ValueError, match="lacs_off_CA_ppm"):
        chain_offsets(TOY_RECORD, ScorerInput(frozenset(BACKBONE_ATOMS), 0.5))
    zero = dict(TOY_RECORD, lacs_off_CA_ppm=0.0)
    assert chain_offsets(zero, ScorerInput(frozenset(), None)).read.lacs_ca_ppm is None


def test_offsets_without_the_scorer_input_are_refused():
    """Without it a 0.0 cannot be told from a default: annotate_offsets needs it."""
    df = get_deposited_shifts(TOY_SHIFTS, TOY_SEQ)
    with pytest.raises(ValueError, match="scorer"):
        annotate_offsets(df, chain_offsets(TOY_RECORD))


def test_corrected_column_is_never_a_silent_copy():
    """Either ``val_corrected_ppm == val_ppm - offset_applied_ppm`` with the
    offset stated, or both are NULL. There is no third case where a raw value
    is passed off as corrected."""
    zero = dict(TOY_RECORD, lacs_off_CA_ppm=0.0)
    for record, read in (
        (TOY_RECORD, None),
        (dict(TOY_RECORD, lacs_off_CA_ppm=9.9), None),
        (zero, None),
        (zero, ScorerInput(frozenset(BACKBONE_ATOMS) - {"N"}, None)),
    ):
        df = _toy_table(record, read)
        withheld = df["val_corrected_ppm"].isna()
        assert (df.loc[withheld, "offset_applied_ppm"].isna()).all()
        assert (
            df.loc[withheld, "offset_source"].isin(["not_transferable", "none"])
        ).all()
        stated = df.loc[~withheld]
        np.testing.assert_allclose(
            stated["val_corrected_ppm"],
            stated["val_ppm"] - stated["offset_applied_ppm"],
            rtol=0,
            atol=1e-12,
        )


# --------------------------------------------------------------------------- #
# the Parquet contract
# --------------------------------------------------------------------------- #


def test_shift_parquet_schema_documents_every_unit(tmp_path):
    """A user reading the schema cannot get the units wrong: every numeric field
    carries its unit, and the table states the correction formula."""
    pq = pytest.importorskip("pyarrow.parquet")

    from trizod.shifts import SHIFTS_PARQUET_NAME, write_shift_parquet

    frames = [("1_1_1_1", _toy_table())]
    path, n_rows = write_shift_parquet(
        frames, tmp_path / SHIFTS_PARQUET_NAME, mad_reference=MAD_REFERENCE
    )
    assert n_rows == len(TOY_SHIFTS)

    schema = pq.read_schema(path)
    assert schema.names == [
        "id",
        "seq_id",
        "comp_id",
        "atom_id",
        "atom_type",
        "val_ppm",
        "val_err_ppm",
        "ambiguity_code",
        "val_corrected_ppm",
        "offset_applied_ppm",
        "offset_source",
        "is_backbone",
        "mad_z",
        "is_far_outlier",
    ]
    for name in ("val_ppm", "val_err_ppm", "val_corrected_ppm", "offset_applied_ppm"):
        meta = schema.field(name).metadata or {}
        assert meta.get(b"unit") == b"ppm", f"{name} does not declare its unit"
    assert (schema.field("seq_id").metadata or {}).get(b"unit") == b"residue index"
    table_meta = schema.metadata or {}
    formula = table_meta.get(b"correction_formula", b"").decode()
    assert "val_corrected_ppm" in formula and "offset_applied_ppm" in formula
    assert b"offset_source_values" in table_meta
    assert (schema.field("mad_z").metadata or {}).get(b"unit") == b"scaled MAD"
    assert str(schema.field("mad_z").type) == "float"  # float32, rounded to 0.01


def test_shift_parquet_documents_the_far_outlier_rule_and_its_reference(tmp_path):
    """The flag is only reproducible if the file says how it was computed AND
    carries the medians/MADs it was computed against."""
    pq = pytest.importorskip("pyarrow.parquet")
    import json

    from trizod.shifts import write_shift_parquet

    path, _ = write_shift_parquet(
        [("1_1_1_1", _toy_table())], tmp_path / "s.parquet", mad_reference=MAD_REFERENCE
    )
    meta = pq.read_schema(path).metadata
    rule = meta[b"far_outlier_rule"].decode()
    for stated in ("C: 8", "CA: 8", "N: 8", "CB: 12", "1.4826 x MAD"):
        assert stated in rule
    assert "N-terminal" in rule and "0.01" in rule
    assert "NOT scaled" not in rule and "sigma)" not in rule

    embedded = json.loads(meta[b"mad_reference"])
    ref = MAD_REFERENCE.table
    assert len(embedded) == len(ref)
    assert meta[b"mad_reference_source"].decode() == MAD_REFERENCE.source
    ala_ca = ref.set_index(["comp_id", "atom_id"]).loc[("ALA", "CA")]
    assert embedded["ALA CA"] == {
        "n": int(ala_ca.n),
        "median_ppm": ala_ca.median_ppm,
        "mad_ppm": ala_ca.mad_ppm,
    }


def test_a_frame_without_the_outlier_columns_is_refused(tmp_path):
    """build_shifts must annotate every frame; forgetting to is a crash, not a
    silently all-null pair of columns in the deposit."""
    pytest.importorskip("pyarrow.parquet")

    from trizod.shifts import write_shift_parquet

    bare = annotate_offsets(
        get_deposited_shifts(TOY_SHIFTS, TOY_SEQ),
        chain_offsets(TOY_RECORD, _read(TOY_RECORD)),
    )
    with pytest.raises(ValueError, match="is_far_outlier.*mad_z"):
        write_shift_parquet(
            [("1_1_1_1", bare)], tmp_path / "s.parquet", mad_reference=MAD_REFERENCE
        )


def test_shift_parquet_round_trip_and_join(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")

    from trizod.shifts import write_shift_parquet

    main = {"17665_1_1_1": TOY_SEQ, "17665_2_1_1": TOY_SEQ}
    frames = [(cid, _toy_table()) for cid in main]
    path, n_rows = write_shift_parquet(
        frames, tmp_path / "trizod_shifts.parquet", mad_reference=MAD_REFERENCE
    )

    got = pq.read_table(path).to_pydict()
    assert set(got["id"]) == set(main)
    keys = list(zip(got["id"], got["seq_id"], got["atom_id"]))
    assert keys == sorted(keys)
    for cid, seq_id, comp_id in zip(got["id"], got["seq_id"], got["comp_id"]):
        assert main[cid][seq_id - 1] == AA3TO1[comp_id]
    assert 3 in got["ambiguity_code"]
    assert True in got["is_backbone"] and False in got["is_backbone"]
    assert None in got["val_corrected_ppm"], "withheld corrections must be NULL"
    flags = {
        (sid, atom): flag
        for sid, atom, flag in zip(got["seq_id"], got["atom_id"], got["is_far_outlier"])
    }
    assert flags[(2, "CA")] is False, "an assessed, ordinary CA is False"
    assert flags[(2, "H")] is None, "protons are not assessed: NULL, not False"
    assert flags[(1, "N")] is None, "the N-terminal amine is not assessed"


# --------------------------------------------------------------------------- #
# real data: the corrected column reproduces the shift the scorer used
# --------------------------------------------------------------------------- #


@requires_bmrb_data
@pytest.mark.parametrize(
    ("entry_id", "two_offsets"), [("17665", True), ("16663", False), ("25501", True)]
)
def test_corrected_column_reproduces_the_scored_shift(entry_id, two_offsets):
    """THE load-bearing test. For every backbone slot the scorer compared with
    POTENCI, ``val_corrected_ppm`` minus the prediction, in units of the POTENCI
    RMSD, must be the weighted difference the scorer formed -- which is only
    true if the sigma offset was scaled and the ppm offset was not.

    ``two_offsets``: the entry has an atom with a LACS and a POTENCI offset."""
    import trizod.bmrb.bmrb as bmrb
    import trizod.potenci.potenci as potenci
    from trizod.scoring.scoring import get_offset_corrected_shifts

    entry_dir = BMRB_DIR / f"bmr{entry_id}"
    if not entry_dir.exists():
        pytest.skip(f"BMRB {entry_id} not in BMRB_DIR")
    entry = bmrb.BmrbEntry(entry_id, entry_dir)

    n_checked, both = 0, set()
    for (_, _, e_id), (shifts, cond_id, _, _) in entry.get_peptide_shifts().items():
        seq = entry.entities[e_id].seq
        if not seq or get_valid_bbshifts(shifts, seq) is None:
            continue
        cond = entry.conditions[cond_id]
        predshiftdct = potenci.get_pred_shifts(
            seq,
            cond.get_temperature(return_default=True),
            cond.get_pH(return_default=True),
            cond.get_ionic_strength(return_default=True),
            cond.get_pH(return_default=True) != 7.0,
        )
        ret = get_offset_corrected_shifts(seq, shifts, predshiftdct)
        if ret is None:
            continue
        weighted, abs_corrected, cmp_mask = ret[:3]
        offsets, lacs = ret[4], ret[9]

        record = {}
        for atom in BACKBONE_ATOMS:
            record[f"lacs_off_{atom}_ppm"] = lacs[atom]
            record[f"off_{atom}_sigma"] = offsets[atom]
            if lacs[atom] and offsets[atom]:
                both.add(atom)
        read = scorer_input(shifts, seq)
        df = annotate_offsets(
            get_deposited_shifts(shifts, seq), chain_offsets(record, read)
        )
        # the values the scorer reads: backbone, error <= 1.3 ppm, unambiguous
        read = df[
            df["is_backbone"]
            & ~(df["val_err_ppm"] > 1.3)
            & (df["ambiguity_code"].isna() | df["ambiguity_code"].isin([1, 2]))
        ].drop_duplicates(["seq_id", "atom_id", "val_ppm", "val_err_ppm"])
        slots = [backbone_slot(c, a) for c, a in zip(read["comp_id"], read["atom_id"])]
        # degenerate partners (HB2/HB3, Gly HA2/HA3) are scored as their mean
        corrected = read.groupby([read["seq_id"], slots])["val_corrected_ppm"].mean()

        for pos, j in zip(*np.where(cmp_mask)):
            atom = BACKBONE_ATOMS[j]
            diff = (
                corrected[pos + 1, atom] - predshiftdct[pos + 1, seq[pos]][atom]
            ) / REFINED_WEIGHTS[atom]
            where = f"{entry_id} {pos + 1}/{atom}"
            # the scorer keeps the signed difference before the sigma offset ...
            assert diff == pytest.approx(weighted[pos, j] - offsets[atom], abs=1e-9), (
                where
            )
            # ... and its size after it, which is what gets scored
            assert abs(diff) == pytest.approx(abs_corrected[pos, j], abs=1e-9), where
            n_checked += 1
    assert n_checked > 100, f"only {n_checked} backbone slots checked for {entry_id}"
    assert bool(both) == two_offsets, both


@requires_bmrb_data
@pytest.mark.parametrize("entry_id", ["17665", "16663", "25501"])
def test_scorer_input_matches_the_scoring_path(entry_id):
    """``scorer_input`` re-reads what the scorer read: the slots it kept a value
    of, and the carbon offset LACS fitted -- None where LACS could not fit,
    where the scorer records 0.0 (16663: two chains of 21 and 30 residues)."""
    import trizod.bmrb.bmrb as bmrb
    import trizod.potenci.potenci as potenci
    from trizod.scoring.scoring import get_offset_corrected_shifts

    entry_dir = BMRB_DIR / f"bmr{entry_id}"
    if not entry_dir.exists():
        pytest.skip(f"BMRB {entry_id} not in BMRB_DIR")
    entry = bmrb.BmrbEntry(entry_id, entry_dir)
    fitted = []
    for (_, _, e_id), (shifts, cond_id, _, _) in entry.get_peptide_shifts().items():
        seq = entry.entities[e_id].seq
        valid = get_valid_bbshifts(shifts, seq) if seq else None
        if valid is None:
            continue
        cond = entry.conditions[cond_id]
        predshiftdct = potenci.get_pred_shifts(
            seq,
            cond.get_temperature(return_default=True),
            cond.get_pH(return_default=True),
            cond.get_ionic_strength(return_default=True),
            cond.get_pH(return_default=True) != 7.0,
        )
        ret = get_offset_corrected_shifts(seq, shifts, predshiftdct)
        if ret is None:
            continue
        read = scorer_input(shifts, seq)
        mask = valid[1]
        assert read.slots == {
            a for j, a in enumerate(BACKBONE_ATOMS) if mask[:, j].any()
        }
        if read.lacs_ca_ppm is None:
            assert ret[9]["CA"] == 0.0
        else:
            assert read.lacs_ca_ppm == pytest.approx(ret[9]["CA"], abs=1e-9)
        fitted.append(read.lacs_ca_ppm is not None)
    assert fitted and all(fitted) == (entry_id != "16663"), fitted


@requires_bmrb_data
def test_scoring_is_bit_identical_with_and_without_the_shift_table():
    """Building the published table must not perturb the scoring path."""
    import trizod.bmrb.bmrb as bmrb
    import trizod.potenci.potenci as potenci
    from trizod.scoring.scoring import (
        compute_gscores,
        compute_zscores,
        convert_to_triplet_data,
        get_offset_corrected_shifts,
    )

    entry_dir = BMRB_DIR / "bmr17665"
    if not entry_dir.exists():
        pytest.skip("BMRB 17665 not in BMRB_DIR")
    entry = bmrb.BmrbEntry("17665", entry_dir)
    (_, _, e_id), (shifts, cond_id, _, _) = next(
        iter(entry.get_peptide_shifts().items())
    )
    seq = entry.entities[e_id].seq
    cond = entry.conditions[cond_id]
    predshiftdct = potenci.get_pred_shifts(
        seq,
        cond.get_temperature(return_default=True),
        cond.get_pH(return_default=True),
        cond.get_ionic_strength(return_default=True),
        cond.get_pH(return_default=True) != 7.0,
    )

    def score():
        ret = get_offset_corrected_shifts(seq, shifts, predshiftdct)
        ashwi, cmp_mask, offsets, lacs = ret[1], ret[2], ret[4], ret[9]
        diffs, dof = convert_to_triplet_data(ashwi, cmp_mask)
        return (
            compute_zscores(diffs, dof, cmp_mask),
            compute_gscores(diffs, dof, cmp_mask),
            dof,
            offsets,
            lacs,
        )

    shifts_before = copy.deepcopy(shifts)
    arr0, mask0 = get_valid_bbshifts(shifts, seq)
    z0, g0, k0, off0, lacs0 = score()

    df = get_deposited_shifts(shifts, seq)
    assert df is not None and df["is_backbone"].any() and (~df["is_backbone"]).any()

    arr1, mask1 = get_valid_bbshifts(shifts, seq)
    z1, g1, k1, off1, lacs1 = score()

    np.testing.assert_array_equal(arr0, arr1)
    np.testing.assert_array_equal(mask0, mask1)
    np.testing.assert_array_equal(z0, z1)
    np.testing.assert_array_equal(g0, g1)
    np.testing.assert_array_equal(k0, k1)
    assert off0 == off1
    assert lacs0 == lacs1
    assert shifts == shifts_before, "get_deposited_shifts mutated the shift tuples"


def test_a_crashing_frame_generator_leaves_no_truncated_parquet(tmp_path):
    """Closing a ParquetWriter mid-stream still writes a valid footer, so an
    in-place write would leave a structurally perfect, silently SHORT table --
    which package_release stages automatically and whose n_records it reads back
    out of the file itself. Nothing may survive at the destination."""
    pytest.importorskip("pyarrow.parquet")

    from trizod.shifts import write_shift_parquet

    def frames():
        yield "17665_1_1_1", _toy_table()
        raise RuntimeError("entry 99999 blew up mid-corpus")

    out = tmp_path / "trizod_shifts.parquet"
    with pytest.raises(RuntimeError, match="blew up"):
        write_shift_parquet(frames(), out, mad_reference=MAD_REFERENCE)
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# counts computed from the data, and the release restamp (audit 2026-11-17b)
# --------------------------------------------------------------------------- #

#: TOY_SHIFTS plus a phosphoserine (excluded) and a partial-occupancy pair
#: (two values for LEU 2 CD1) and a same-value repeat under another code.
TOY_SHIFTS_EXTRA = [
    *TOY_SHIFTS,
    ("1", "1", "3", "SEP", "CA", "C", "56.00", "0.10", "1"),
    ("1", "1", "2", "LEU", "CD1", "C", "24.90", "0.20", "1"),
    ("1", "1", "3", "PHE", "N", "N", "120.40", "0.20", "2"),
]


def test_shift_stats_count_exclusions_and_repeated_keys():
    from trizod.shifts import ShiftTableStats

    stats = ShiftTableStats()
    stats.add_raw("1_1_1_1", TOY_SHIFTS_EXTRA)
    df = annotate_mad(
        annotate_offsets(
            get_deposited_shifts(TOY_SHIFTS_EXTRA, TOY_SEQ),
            chain_offsets(TOY_RECORD, _read(TOY_RECORD)),
        ),
        MAD_REFERENCE,
    )
    stats.add_frame("1_1_1_1", df)
    c = stats.counts()
    assert c["rows"] == len(df) == len(TOY_SHIFTS_EXTRA) - 1  # SEP excluded
    assert c["chains"] == 1
    assert c["backbone_rows"] + c["sidechain_rows"] == c["rows"]
    assert c["not_covered"]["values"] == 1
    assert c["not_covered"]["deposited_values"] == len(TOY_SHIFTS_EXTRA)
    assert c["not_covered"]["most_frequent"] == {"SEP": 1}
    dup = c["duplicate_keys"]
    assert dup["same_value"] == 1 and dup["different_value"] == 1
    assert dup["different_value_by_chain"] == {"1_1_1_1": 1}
    meta = stats.metadata()
    assert f"1 of the {len(TOY_SHIFTS_EXTRA)} deposited values" in meta["not_covered"]
    assert "most often SEP" in meta["not_covered"]
    ku = meta["key_uniqueness"]
    assert "1 keys repeat the same value" in ku and "1 keys carry two" in ku
    assert "partial-occupancy" in ku and "1_1_1_1" in ku


def test_shift_stats_count_the_side_chain_carbons_by_rule():
    """How many chains the 5 ppm gate withholds, and on how many LACS fitted
    no carbon offset, are counted, not typed into the text."""
    from trizod.shifts import ShiftTableStats

    stats = ShiftTableStats()
    zero = dict(TOY_RECORD, lacs_off_CA_ppm=0.0)
    gated = dict(TOY_RECORD, lacs_off_CA_ppm=9.9)
    stats.add_frame("1_1_1_1", _toy_table())
    stats.add_frame("2_1_1_1", _toy_table(gated))
    stats.add_frame("3_1_1_1", _toy_table(zero, ScorerInput(frozenset(), None)))
    assert stats.counts()["sidechain_carbon"] == {
        "rows": 9,
        "corrected": 3,
        "chains": 3,
        "gate_chains": 1,
        "no_lacs_chains": 1,
    }


def test_static_metadata_admits_both_kinds_of_repeated_keys():
    from trizod.shifts import PARQUET_METADATA

    ku = PARQUET_METADATA[b"key_uniqueness"].decode()
    assert "partial-occupancy" in ku and "different Ambiguity_codes" in ku
    nc = PARQUET_METADATA[b"not_covered"].decode()
    assert not any(ch.isdigit() for ch in nc), "no typed count in not_covered"
    # no typed chain count and no typed unit-error bound either
    sources = PARQUET_METADATA[b"offset_source_values"].decode()
    assert "13 chains" not in sources and "counts.sidechain_carbon" in sources
    # every fitted LACS offset is applied, N and HN included: no size limit
    assert "too small" not in sources
    assert "21.2" not in PARQUET_METADATA[b"correction_formula"].decode()


def test_restamp_adds_release_keys_and_counts_and_keeps_the_data(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import json

    from trizod.shifts import (
        ShiftTableStats,
        iter_file_frames,
        restamp_shift_parquet,
        write_shift_parquet,
    )
    from trizod.shifts.parquet import data_fingerprint_streamed

    frames = [(f"{i}_1_1_1", _toy_table()) for i in range(1000, 1007)]
    stats = ShiftTableStats()
    path, n_rows = write_shift_parquet(
        frames,
        tmp_path / "s.parquet",
        batch_rows=40,  # several row groups, chains spanning two of them
        compression_level=1,
        mad_reference=MAD_REFERENCE,
        stats=stats,
    )
    assert pq.ParquetFile(path).num_row_groups > 1
    before = data_fingerprint_streamed(path)
    # the counts read back from the file equal those accumulated while writing
    again = ShiftTableStats()
    seen = []
    for cid, df in iter_file_frames(path):
        again.add_frame(cid, df)
        seen.append(cid)
    assert seen == [cid for cid, _ in frames]
    assert again.counts()["rows"] == stats.counts()["rows"] == n_rows
    assert again.counts()["offset_source"] == stats.counts()["offset_source"]

    release = {
        "dataset_version": "0.4.0",
        "license": "CC BY 4.0",
        "code_commit": json.dumps({"commit": "c" * 40}),
        "scoring_commit": json.dumps({"pipeline_version": "trizod-cccccc"}),
        "dataset_chain_commit": json.dumps({"pipeline_version": "trizod-cccccc"}),
        "bmrb_snapshot": json.dumps({"name": "snap"}),
    }
    restamp_shift_parquet(path, {**release, **stats.metadata()})
    meta = pq.read_schema(path).metadata
    for key, value in release.items():
        assert meta[key.encode()] == value.encode(), key
    assert json.loads(meta[b"counts"])["rows"] == n_rows
    assert b"correction_formula" in meta and b"mad_reference" in meta
    assert (pq.read_schema(path).field("val_ppm").metadata or {})[b"unit"] == b"ppm"
    assert data_fingerprint_streamed(path) == before


def test_load_entry_reparses_a_pickle_of_another_file(tmp_path, monkeypatch):
    import hashlib
    import pickle
    from types import SimpleNamespace

    from trizod.provenance import bmrb_parser_version, file_sha256
    from trizod.shifts import extract

    entry_dir = tmp_path / "bmrb" / "bmr1"
    entry_dir.mkdir(parents=True)
    source = entry_dir / "bmr1_3.str"
    source.write_text("as revised")
    pkl_dir = tmp_path / "pkl"
    pkl_dir.mkdir()
    monkeypatch.setattr(extract, "BmrbEntry", lambda id_, d: ("parsed", id_, d))

    def cached(sha):
        entry = SimpleNamespace(parser_version=bmrb_parser_version(), source_sha256=sha)
        with (pkl_dir / "1.pkl").open("wb") as fh:
            pickle.dump(entry, fh)
        return entry

    # a pickle of the file as it is now is reused
    cached(file_sha256(source))
    assert extract.load_entry("1", pkl_dir, tmp_path / "bmrb").source_sha256
    # one parsed from the file as first deposited is not
    cached(hashlib.sha256(b"as first deposited").hexdigest())
    assert extract.load_entry("1", pkl_dir, tmp_path / "bmrb") == (
        "parsed",
        "1",
        tmp_path / "bmrb" / "bmr1",
    )
    # without a snapshot to check against, the pickle is all there is
    assert extract.load_entry("1", pkl_dir).source_sha256

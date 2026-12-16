"""Which sample conditions are defaults rather than deposited values?

Where an entry gives no pH, temperature or ionic strength, the tiers with
``default-conditions`` (all but strict) fill in pH 7.0, 298 K and 0.1 M; the
273 K temperature placeholder and an ionic strength of 0 without a unit are
read as not deposited and get the default too. ``pH_imputed``,
``temperature_imputed`` and ``ionic_strength_imputed`` mark those values, so a
deposited pH 7.0 is told apart from a filled-in one. Strict fills in nothing:
its flags are false, and a chain missing a condition fails its missing-value
gate.
"""

import math

import pandas as pd
import pytest

from tests._stubs import (
    Entry,
    Sample,
    emit_scores_json,
    fill,
    sample_conditions,
    scored_frame,
)

FLAGS = ("pH_imputed", "temperature_imputed", "ionic_strength_imputed")


def _row(*conditions, return_default=True):
    entry = Entry({"1": Sample()}, conditions={"1": sample_conditions(*conditions)})
    return fill(entry, return_default=return_default)


def _flags(row):
    return {flag: row[flag] for flag in FLAGS}


def test_nothing_deposited_marks_every_default():
    row = _row()
    assert (row["pH"], row["temperature"], row["ionic_strength"]) == (7.0, 298.0, 0.1)
    assert _flags(row) == dict.fromkeys(FLAGS, True)


def test_deposited_values_equal_to_the_defaults_are_not_imputed():
    row = _row(
        ("pH", "7.0", "pH"),
        ("temperature", "298", "K"),
        ("ionic strength", "0.1", "M"),
    )
    assert (row["pH"], row["temperature"], row["ionic_strength"]) == (7.0, 298.0, 0.1)
    assert _flags(row) == dict.fromkeys(FLAGS, False)


def test_each_condition_is_flagged_on_its_own():
    row = _row(("pH", "6.5", "pH"), ("ionic strength", "0.15", "M"))
    assert _flags(row) == {
        "pH_imputed": False,
        "temperature_imputed": True,
        "ionic_strength_imputed": False,
    }


def test_the_273_k_placeholder_is_an_imputed_temperature():
    row = _row(("temperature", "273", "K"))
    assert row["temperature_placeholder"] is True
    assert row["temperature"] == 298.0
    assert row["temperature_imputed"] is True


def test_a_unitless_zero_ionic_strength_is_an_imputed_ionic_strength():
    row = _row(("ionic strength", "0", ""))
    assert row["ionic_strength"] == 0.1
    assert row["ionic_strength_imputed"] is True


@pytest.mark.parametrize(
    ("condition", "column", "flag"),
    [
        pytest.param(("pH", "15", "pH"), "pH", "pH_imputed", id="pH-out-of-range"),
        pytest.param(
            ("ionic strength", "-0.1", "M"),
            "ionic_strength",
            "ionic_strength_imputed",
            id="negative-ionic-strength",
        ),
        pytest.param(
            ("temperature", "500", "K"),
            "temperature",
            "temperature_imputed",
            id="temperature-out-of-range",
        ),
    ],
)
def test_an_invalid_deposited_value_is_missing_not_imputed(condition, column, flag):
    row = _row(condition)
    assert math.isnan(row[column])
    assert row[flag] is False


def test_strict_imputes_nothing():
    row = _row(return_default=False)
    assert all(pd.isna(row[c]) for c in ("pH", "temperature", "ionic_strength"))
    assert _flags(row) == dict.fromkeys(FLAGS, False)


def test_the_flags_are_plain_bools():
    row = _row(("pH", "6.5", "pH"))
    assert all(type(v) is bool for v in _flags(row).values())


def test_scores_json_carries_the_flags(tmp_path):
    frame = scored_frame(
        pH_imputed=[True, False],
        temperature_imputed=[False, True],
        ionic_strength_imputed=[True, True],
    )
    records = emit_scores_json(frame, tmp_path)
    assert [r["pH_imputed"] for r in records] == [True, False]
    assert [r["temperature_imputed"] for r in records] == [False, True]
    assert [r["ionic_strength_imputed"] for r in records] == [True, True]

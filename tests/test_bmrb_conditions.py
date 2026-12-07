"""Unit conversions of the sample temperature (``SampleConditions``)."""

import pytest

from tests._stubs import sample_conditions


@pytest.mark.parametrize(
    ("fahrenheit", "expected_kelvin"),
    [
        (32.0, 273.15),  # freezing point
        (77.0, 298.15),  # 25 C, common NMR temperature
        (98.6, 310.15),  # body temperature, 37 C
        (68.0, 293.15),  # 20 C
    ],
)
def test_fahrenheit_to_kelvin(fahrenheit, expected_kelvin):
    """K = (F - 32) * 5/9 + 273.15 (not * 1.8)."""
    cond = sample_conditions(("temperature", str(fahrenheit), "F"))
    assert cond.get_temperature() == pytest.approx(expected_kelvin, abs=1e-6)


@pytest.mark.parametrize(
    ("value", "unit"),
    [
        pytest.param("25", "C", id="celsius"),
        pytest.param("298.15", "K", id="kelvin-passthrough"),
        # a unit-less value in [1, 50) is assumed to be Celsius
        pytest.param("25", "", id="celsius-outlier-heuristic"),
        # a unit-less value in [50, 100] is assumed to be Fahrenheit and must
        # use the same (F - 32) * 5/9 + 273.15 conversion
        pytest.param("77", "", id="fahrenheit-outlier-heuristic"),
    ],
)
def test_temperature_reads_as_298_15_kelvin(value, unit):
    cond = sample_conditions(("temperature", value, unit))
    assert cond.get_temperature() == pytest.approx(298.15, abs=1e-6)

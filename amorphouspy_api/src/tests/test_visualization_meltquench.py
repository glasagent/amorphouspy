"""Tests for amorphouspy_api.visualization.meltquench."""

from __future__ import annotations

import json

import pytest
from amorphouspy_api.visualization.meltquench import build_temperature_time_plot
from amorphouspy_api.visualization.units import format_celsius


def test_build_temperature_time_plot_excludes_structural_sampling_stage() -> None:
    """The melt-quench plot reconstructs only melt-quench protocol stages."""
    plot_json = build_temperature_time_plot(
        {
            "timestep": 1.0,
            "cooling_rate": 1e12,
            "temperature_high": 3000.0,
            "temperature_low": 300.0,
            # Structural-analysis sampling is now a separate step and should
            # not extend the melt-quench profile even if present in payloads.
            "n_averaging_frames": 500,
        }
    )

    assert plot_json is not None
    fig = json.loads(plot_json)

    x = fig["data"][0]["x"]
    y = fig["data"][0]["y"]

    # Four protocol stages -> eight endpoints in the polyline.
    assert len(x) == 8
    assert len(y) == 8
    # No heating ramp: the profile starts at the melt temperature, shown in degrees Celsius.
    assert y[0] == pytest.approx(3000.0 - 273.15)
    assert y[-1] == pytest.approx(300.0 - 273.15)
    assert fig["layout"]["yaxis"]["title"]["text"] == "Temperature (\u00b0C)"


def test_format_celsius_passes_non_numbers_through() -> None:
    """The Jinja ``celsius`` filter converts kelvin and leaves placeholders such as "N/A" alone."""
    assert format_celsius(300.0) == "27 \u00b0C"
    assert format_celsius(294.55, 1) == "21.4 \u00b0C"
    assert format_celsius("N/A") == "N/A"
    assert format_celsius(None) == "None"

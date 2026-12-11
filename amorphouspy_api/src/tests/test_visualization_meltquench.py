"""Tests for amorphouspy_api.visualization.meltquench."""

from __future__ import annotations

import json

import pytest
from amorphouspy_api.visualization.meltquench import build_fictive_temperature_plot, build_temperature_time_plot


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
    # No heating ramp: the profile starts at the melt temperature.
    assert y[0] == 3000.0
    assert y[-1] == 300.0


def test_build_fictive_temperature_plot_draws_fit_and_asymptotes() -> None:
    """The plot is in degC and the glass and liquid asymptotes meet at T_f."""
    t_f, b, b_liq, w = 2000.0, 1.0, 3.0, 100.0
    temps = [300.0 + 25.0 * i for i in range(130)]
    values = [
        -100.0 + b * (t - t_f) + (b_liq - b) * ((t - t_f) / 2 + ((t - t_f) ** 2 / 4 + w**2) ** 0.5) for t in temps
    ]
    fit = {
        "fictive_temperature": t_f,
        "fictive_temperature_std": 12.0,
        "value_at_fictive_temperature": -100.0,
        "slope_glass": b,
        "slope_liquid": b_liq,
        "transition_width": w,
        "quantity": "energy_pot",
        "binned_temperature": temps,
        "binned_value": values,
    }
    fig = json.loads(build_fictive_temperature_plot({"fictive_temperature": fit}))
    traces = {trace["name"]: trace for trace in fig["data"]}

    glass, liquid = traces["Glass line"], traces["Liquid line"]
    assert glass["x"][-1] == liquid["x"][0] == pytest.approx(t_f - 273.15)
    assert glass["y"][-1] == liquid["y"][0] == -100.0
    assert traces["Cooling curve (binned)"]["x"][0] == pytest.approx(300.0 - 273.15)

    assert "1727 \u00b1 12 \u00b0C" in fig["layout"]["annotations"][0]["text"]
    assert fig["layout"]["xaxis"]["title"]["text"] == "Temperature (\u00b0C)"
    assert fig["layout"]["yaxis"]["title"]["text"] == "Potential energy (eV)"


def test_build_fictive_temperature_plot_without_fit() -> None:
    """No plot when the melt-quench result carries no (successful) fit."""
    assert build_fictive_temperature_plot({}) is None
    assert build_fictive_temperature_plot({"fictive_temperature": None}) is None


def test_build_fictive_temperature_plot_labels_inherent_structures() -> None:
    """Fits on QSQ inherent structures are labelled as minimised energies."""
    fit = {
        "fictive_temperature": 2000.0,
        "value_at_fictive_temperature": 0.0,
        "slope_glass": 0.0,
        "slope_liquid": 1.0,
        "quantity": "inherent_energy_pot",
        "binned_temperature": [1000.0, 3000.0],
        "binned_value": [0.0, 1000.0],
    }
    fig = json.loads(build_fictive_temperature_plot({"fictive_temperature": fit}))
    assert fig["layout"]["yaxis"]["title"]["text"] == "Minimised potential energy (eV)"

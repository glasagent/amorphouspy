"""Tests for amorphouspy_api.visualization.meltquench."""

from __future__ import annotations

import json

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
    """The cooling curve is shown with the fit, both asymptotes meeting at T_f, and a T_f label."""
    fit = {
        "fictive_temperature": 2000.0,
        "fictive_temperature_std": 12.0,
        "value_at_fictive_temperature": -100.0,
        "slope_glass": 1.0,
        "slope_liquid": 3.0,
        "transition_width": 100.0,
        "quantity": "energy_pot",
        "binned_temperature": [500.0, 1500.0, 2500.0, 3500.0],
        "binned_value": [-1600.0, -600.0, 1400.0, 4400.0],
    }
    fig = json.loads(build_fictive_temperature_plot({"fictive_temperature": fit}))

    names = [trace["name"] for trace in fig["data"]]
    assert names == ["Cooling curve (binned)", "Fit", "Glass line", "Liquid line"]
    glass, liquid = fig["data"][2], fig["data"][3]
    assert glass["x"][-1] == liquid["x"][0] == 2000.0
    assert glass["y"][-1] == liquid["y"][0] == -100.0
    assert glass["y"][0] == -100.0 + 1.0 * (500.0 - 2000.0)
    assert "2000 \u00b1 12 K" in fig["layout"]["annotations"][0]["text"]
    assert fig["layout"]["yaxis"]["title"]["text"] == "Potential energy (eV)"


def test_build_fictive_temperature_plot_without_fit() -> None:
    """No plot when the melt-quench result carries no (successful) fit."""
    assert build_fictive_temperature_plot({}) is None
    assert build_fictive_temperature_plot({"fictive_temperature": None}) is None

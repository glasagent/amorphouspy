"""Tests for amorphouspy_api.visualization.meltquench."""

from __future__ import annotations

import json

import pytest
from amorphouspy_api.routers.jobs_helpers import build_visualization_context
from amorphouspy_api.visualization.meltquench import build_fictive_temperature_plot, build_temperature_time_plot
from amorphouspy_api.visualization.units import format_celsius


def test_build_temperature_time_plot_excludes_structural_sampling_stage() -> None:
    """The melt-quench plot reconstructs only melt-quench protocol stages."""
    plot_json = build_temperature_time_plot(
        {
            "timestep": 1.0,
            "cooling_rate": 1e12,
            "temperature_high": 5000.0,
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

    # PMMCS has pre-equilibration, 1 ns melt equilibration, cooling and
    # 1 ns pressure release: four stages and eight endpoints.
    assert len(x) == 8
    assert len(y) == 8
    # No heating ramp: the profile starts at the default PMMCS melt temperature.
    assert x[-1] == pytest.approx(6.71)
    assert y[0] == pytest.approx(5000.0 - 273.15)
    assert y[-1] == pytest.approx(300.0 - 273.15)
    assert fig["layout"]["yaxis"]["title"]["text"] == "Temperature (\u00b0C)"


def test_build_temperature_time_plot_uses_non_default_settings() -> None:
    """The graph respects explicit timestep, cooling rate and hold-step overrides."""
    plot_json = build_temperature_time_plot(
        {
            "timestep": 0.5,
            "cooling_rate": 5e12,
            "temperature_high": 4500.0,
            "temperature_low": 300.0,
        },
        potential="pmmcs",
        equilibration_steps=20_000,
    )

    assert plot_json is not None
    fig = json.loads(plot_json)
    x = fig["data"][0]["x"]
    y = fig["data"][0]["y"]

    # 5 ps pre-equilibration + 10 ps on each side of the 0.84 ns cooling ramp.
    assert x[-1] == pytest.approx(0.865)
    assert x[2] == pytest.approx(0.005)
    assert x[4] == pytest.approx(0.015)
    assert y[2] == pytest.approx(4500.0 - 273.15)
    assert y[-1] == pytest.approx(300.0 - 273.15)


def test_build_temperature_time_plot_uses_protocol_specific_profile() -> None:
    """Yang2026's low-temperature initial holds and melt holds appear in order."""
    plot_json = build_temperature_time_plot(
        {
            "timestep": 0.5,
            "cooling_rate": 1e12,
            "temperature_high": 4000.0,
            "temperature_low": 300.0,
        },
        potential="yang2026",
    )

    assert plot_json is not None
    fig = json.loads(plot_json)
    x = fig["data"][0]["x"]
    y = fig["data"][0]["y"]

    assert len(x) == 14
    assert y[0] == pytest.approx(4000.0 - 273.15)
    assert y[2] == pytest.approx(300.0 - 273.15)
    assert y[6] == pytest.approx(4000.0 - 273.15)
    assert y[-1] == pytest.approx(300.0 - 273.15)
    assert x[-1] == pytest.approx(4.045)


def test_build_temperature_time_plot_uses_default_grace_schedule() -> None:
    """GRACE uses the 3500 K, 10 K/ps defaults and its protocol hold durations."""
    plot_json = build_temperature_time_plot(
        {
            "timestep": 1.0,
            "cooling_rate": 1e13,
            "temperature_high": 3500.0,
            "temperature_low": 300.0,
        },
        potential="grace",
    )

    assert plot_json is not None
    fig = json.loads(plot_json)
    x = fig["data"][0]["x"]
    y = fig["data"][0]["y"]

    assert len(x) == 12
    assert x[-1] == pytest.approx(0.5)
    assert y[0] == pytest.approx(3500.0 - 273.15)
    assert y[-1] == pytest.approx(300.0 - 273.15)


@pytest.mark.parametrize(
    ("potential", "temperature_high", "cooling_rate", "duration_ns"),
    [
        ("bmp-harmonic", 4000.0, 1e12, 5.71),
        ("bmp-screened-harmonic", 4000.0, 1e12, 5.71),
        ("bjp", 5000.0, 1e12, 4.91),
        ("shik", 4000.0, 1e12, 4.61),
        ("du/teter", 5000.0, 1e12, 6.71),
        ("du_teter", 5000.0, 1e12, 6.71),
        ("du_teter_dbx_generalized", 5000.0, 1e12, 6.71),
        ("mace", 3500.0, 1e13, 0.5),
    ],
)
def test_build_temperature_time_plot_default_duration_by_protocol(
    potential: str, temperature_high: float, cooling_rate: float, duration_ns: float
) -> None:
    """Default profile durations follow each protocol's actual stage lengths."""
    plot_json = build_temperature_time_plot(
        {
            "timestep": 1.0,
            "cooling_rate": cooling_rate,
            "temperature_high": temperature_high,
            "temperature_low": 300.0,
        },
        potential=potential,
    )

    assert plot_json is not None
    fig = json.loads(plot_json)
    assert fig["data"][0]["x"][-1] == pytest.approx(duration_ns)


def test_shik_default_hold_durations_with_half_femtosecond_timestep() -> None:
    """SHIK's fixed physical hold times must not shrink with a shorter timestep."""
    plot_json = build_temperature_time_plot(
        {"timestep": 0.5, "cooling_rate": 1e12, "temperature_high": 4000.0, "temperature_low": 300.0},
        potential="shik",
    )
    assert plot_json is not None
    fig = json.loads(plot_json)
    assert fig["data"][0]["x"][-1] == pytest.approx(4.605)


def test_visualization_context_passes_submitted_protocol_and_equilibration_override() -> None:
    """The visualize endpoint builds the plot from the job's submitted settings."""
    context = build_visualization_context(
        "job-1",
        {
            "melt_quench": {
                "timestep": 0.5,
                "cooling_rate": 5e12,
                "temperature_high": 4500.0,
                "temperature_low": 300.0,
            }
        },
        request_data={
            "potential": "grace",
            "simulation": {"equilibration_steps": 20_000},
        },
    )

    plot = json.loads(context["temperature_time_plot"])
    assert plot["data"][0]["x"][-1] == pytest.approx(0.885)


def test_format_celsius_passes_non_numbers_through() -> None:
    """The Jinja ``celsius`` filter converts kelvin and leaves placeholders such as "N/A" alone."""
    assert format_celsius(300.0) == "27 \u00b0C"
    assert format_celsius(294.55, 1) == "21.4 \u00b0C"
    assert format_celsius("N/A") == "N/A"
    assert format_celsius(None) == "None"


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

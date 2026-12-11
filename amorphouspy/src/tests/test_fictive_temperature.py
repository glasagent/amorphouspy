"""Tests for the fictive-temperature fit of melt-quench cooling curves."""

import numpy as np
import pytest
from amorphouspy.properties.fictive_temperature import (
    fictive_temperature_from_cooling,
    fictive_temperature_from_melt_quench,
)


def _cooling_curve(t_f=2500.0, slope_glass=1.0, slope_liquid=3.0, width=150.0, noise=5.0, seed=1):
    """Noisy hyperbolic cooling curve with glass/liquid asymptotes intersecting at t_f."""
    rng = np.random.default_rng(seed)
    temperature = np.linspace(4000.0, 300.0, 20_000) + rng.normal(0, 30.0, 20_000)
    dt = temperature - t_f
    value = 1000.0 + slope_glass * dt + (slope_liquid - slope_glass) * (dt / 2 + np.sqrt(dt**2 / 4 + width**2))
    return temperature, value + rng.normal(0, noise, temperature.size)


@pytest.mark.parametrize("method", ["hyperbola", "two_line"])
def test_recovers_fictive_temperature_and_slopes(method):
    """Both models recover T_f and the asymptote slopes of a noisy cooling curve."""
    temperature, value = _cooling_curve()
    fit = fictive_temperature_from_cooling(temperature, value, method=method, n_bootstrap=20)
    assert fit["method"] == method
    assert fit["fictive_temperature"] == pytest.approx(2500.0, abs=30.0)
    assert 0.0 < fit["fictive_temperature_std"] < 50.0
    # the sharp two-line model is biased by the rounded transition
    rel = 0.02 if method == "hyperbola" else 0.1
    assert fit["slope_glass"] == pytest.approx(1.0, rel=rel)
    assert fit["slope_liquid"] == pytest.approx(3.0, rel=rel)


def test_hyperbola_recovers_transition_width():
    """The hyperbola recovers the broadening and the asymptote intersection."""
    temperature, value = _cooling_curve()
    fit = fictive_temperature_from_cooling(temperature, value, n_bootstrap=0)
    assert fit["transition_width"] == pytest.approx(150.0, rel=0.1)
    assert fit["value_at_fictive_temperature"] == pytest.approx(1000.0, abs=5.0)


def test_window_excludes_data():
    """Data outside [t_min, t_max] is ignored; no bootstrap gives NaN uncertainty."""
    temperature, value = _cooling_curve()
    fit = fictive_temperature_from_cooling(temperature, value, t_min=1000.0, t_max=3500.0, n_bootstrap=0)
    assert fit["temperature_range"][0] >= 1000.0
    assert fit["temperature_range"][1] <= 3500.0
    assert np.isnan(fit["fictive_temperature_std"])


def test_transition_outside_window_raises():
    """A window that does not contain the transition is rejected."""
    temperature, value = _cooling_curve()
    with pytest.raises(ValueError, match="No glass transition"):
        fictive_temperature_from_cooling(temperature, value, t_min=2900.0, n_bootstrap=0)


def test_too_few_bins_raises():
    """Too narrow a temperature range for a two-branch fit raises."""
    with pytest.raises(ValueError, match="temperature bins"):
        fictive_temperature_from_cooling(np.linspace(300, 400, 100), np.ones(100), bin_width=25.0)


def test_melt_quench_uses_cooling_stage():
    """The quench stage is picked from the history and its top is trimmed."""
    temperature, value = _cooling_curve()
    history = [
        None,
        {"temperature": np.full(100, 4000.0), "energy_pot": np.zeros(100)},
        {"temperature": temperature, "energy_pot": value, "volume": np.full_like(value, 5.0)},
        {"temperature": np.full(100, 300.0), "energy_pot": np.zeros(100)},
    ]
    fit = fictive_temperature_from_melt_quench(history, n_bootstrap=0)
    assert fit["quantity"] == "energy_pot"
    assert fit["fictive_temperature"] == pytest.approx(2500.0, abs=30.0)
    # the top 5 % of the ramp are trimmed by default
    assert fit["temperature_range"][1] < 4000.0 - 0.04 * 3700.0


def test_melt_quench_without_cooling_stage_returns_none():
    """Histories without a temperature drop give no fit."""
    assert fictive_temperature_from_melt_quench([None, {"temperature": np.full(10, 300.0)}]) is None


def test_melt_quench_prefers_inherent_structures():
    """QSQ stages are fitted on their minimised energies at the exact cycle temperatures, trimming the first 10 %."""
    cycle_t = np.arange(4000.0, 299.0, -1.0)
    e_is = 1000.0 + 2.0 * np.maximum(cycle_t - 2500.0, 0.0)  # frozen below T_f = 2500 K
    stage = {
        "temperature": np.linspace(4000.0, 300.0, 50),
        "energy_pot": np.zeros(50),  # interleaved MD/minimiser rows: not used
        "inherent_temperature": cycle_t,
        "inherent_energy_pot": e_is,
    }
    fit = fictive_temperature_from_melt_quench([None, stage], n_bootstrap=0)
    assert fit["quantity"] == "inherent_energy_pot"
    assert fit["fictive_temperature"] == pytest.approx(2500.0, abs=15.0)
    assert fit["slope_glass"] == pytest.approx(0.0, abs=0.05)
    assert fit["temperature_range"][1] == pytest.approx(4000.0 - 0.1 * 3700.0, abs=1.0)

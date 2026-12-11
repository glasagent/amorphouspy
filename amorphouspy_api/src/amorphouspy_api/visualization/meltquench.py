"""Melt-quench visualization helpers (temperature-time diagram, fictive-temperature fit)."""

from __future__ import annotations

import json
import math
from typing import Any


def build_temperature_time_plot(mq_data: dict[str, Any]) -> str | None:
    """Build a Plotly temperature-vs-time JSON dict from melt-quench data.

    Uses the melt-quench protocol parameters to reconstruct the melt-quench
    temperature profile only. Post-quench structural-analysis sampling is a
    separate workflow step and is intentionally not shown here.
    """
    timestep_fs = mq_data.get("timestep", 1.0)
    cooling_rate = mq_data.get("cooling_rate")
    t_high = mq_data.get("temperature_high")
    t_low = mq_data.get("temperature_low", 300.0)

    if not all([cooling_rate, t_high]):
        return None

    assert cooling_rate is not None
    assert t_high is not None

    fs_to_ps = 1e-3
    seconds_to_fs = 1e15
    dt_ps = timestep_fs * fs_to_ps

    # Reconstruct protocol stages (no heating ramp -- the melt starts at T_high):
    # Stage 0: Langevin + nve/limit pre-equilibration at T_high (10k steps)
    pre_equilibration_steps = 10_000
    # Stage 1: Equilibration at T_high (10k steps)
    equil_high_steps = 10_000
    # Stage 2: Cool T_high -> T_low
    delta_t = t_high - t_low
    cooling_steps = int((delta_t / (timestep_fs * cooling_rate)) * seconds_to_fs)
    # Stage 3: Pressure release at T_low (10k steps)
    pressure_release_steps = 10_000

    # Build time and temperature arrays
    ps_to_ns = 1e-3
    times_ns: list[float] = []
    temps: list[float] = []
    t_offset = 0.0

    def _add_segment(n_steps: int, t_start: float, t_end: float) -> float:
        """Add a linear segment, return end time."""
        nonlocal t_offset
        t0 = t_offset
        t1 = t_offset + n_steps * dt_ps
        times_ns.append(t0 * ps_to_ns)
        temps.append(t_start)
        times_ns.append(t1 * ps_to_ns)
        temps.append(t_end)
        t_offset = t1
        return t1

    # Stage 0: Pre-equilibration at T_high
    _add_segment(pre_equilibration_steps, t_high, t_high)
    # Stage 1: Equil at T_high
    _add_segment(equil_high_steps, t_high, t_high)
    # Stage 2: Cooling
    _add_segment(cooling_steps, t_high, t_low)
    # Stage 3: Pressure release
    _add_segment(pressure_release_steps, t_low, t_low)

    # Cooling rate annotation
    cooling_mid_time = (times_ns[4] + times_ns[5]) / 2  # midpoint of cooling stage
    cooling_mid_temp = (t_high + t_low) / 2

    # Format cooling rate
    if cooling_rate >= 1e12:
        rate_str = f"{cooling_rate / 1e12:.0f} \u00d7 10\u00b9\u00b2 K/s"
    else:
        rate_str = f"{cooling_rate:.1e} K/s"

    fig = {
        "data": [
            {
                "x": times_ns,
                "y": temps,
                "mode": "lines",
                "line": {"width": 2.5, "color": "#667eea"},
                "name": "Temperature",
                "hovertemplate": "Time: %{x:.3f} ns<br>Temp: %{y:.0f} K<extra></extra>",
            }
        ],
        "layout": {
            "xaxis": {"title": {"text": "Time (ns)", "standoff": 10}},
            "yaxis": {"title": {"text": "Temperature (K)", "standoff": 10}},
            "hovermode": "closest",
            "height": 400,
            "margin": {"l": 80, "r": 20, "t": 20, "b": 60},
            "annotations": [
                {
                    "x": cooling_mid_time,
                    "y": cooling_mid_temp,
                    "text": f"Cooling: {rate_str}",
                    "showarrow": True,
                    "arrowhead": 2,
                    "ax": 60,
                    "ay": -40,
                    "font": {"size": 12, "color": "#d62728"},
                }
            ],
            "shapes": [
                {
                    "type": "line",
                    "x0": times_ns[4],
                    "y0": t_high,
                    "x1": times_ns[5],
                    "y1": t_low,
                    "line": {"color": "#d62728", "width": 3},
                    "layer": "above",
                }
            ],
        },
    }
    return json.dumps(fig)


_QUANTITY_LABELS = {
    "energy_pot": "Potential energy (eV)",
    "volume": "Volume (\u00c5\u00b3)",
    "inherent_energy_pot": "Minimised potential energy (eV)",
    "inherent_volume": "Minimised volume (\u00c5\u00b3)",
}
_K_TO_C = 273.15


def build_fictive_temperature_plot(mq_data: dict[str, Any]) -> str | None:
    """Build a Plotly JSON of the cooling curve with its fictive-temperature fit.

    Shows the binned cooling curve, the fitted hyperbola, the glass and liquid
    asymptotes and their intersection at the fictive temperature, with
    temperatures in \u00b0C. Returns ``None`` when the melt-quench result has no
    (successful) fit.
    """
    fit = mq_data.get("fictive_temperature")
    if not fit or not fit.get("binned_temperature"):
        return None

    temps = [float(t) for t in fit["binned_temperature"]]
    values = [float(v) for v in fit["binned_value"]]
    t_f = float(fit["fictive_temperature"])
    y_f = float(fit["value_at_fictive_temperature"])
    b, b_liq = float(fit["slope_glass"]), float(fit["slope_liquid"])
    c, w = b_liq - b, float(fit.get("transition_width", 0.0))
    t_lo, t_hi = min(temps), max(temps)

    n = 200
    grid = [t_lo + (t_hi - t_lo) * i / (n - 1) for i in range(n)]
    model = [y_f + b * (t - t_f) + c * ((t - t_f) / 2 + ((t - t_f) ** 2 / 4 + w**2) ** 0.5) for t in grid]

    def to_c(ts: list[float]) -> list[float]:
        return [t - _K_TO_C for t in ts]

    t_f_c = t_f - _K_TO_C
    std = fit.get("fictive_temperature_std")
    tf_label = f"T<sub>f</sub> = {t_f_c:.0f} \u00b0C"
    if std is not None and math.isfinite(std):
        tf_label = f"T<sub>f</sub> = {t_f_c:.0f} \u00b1 {std:.0f} \u00b0C"
    y_label = _QUANTITY_LABELS.get(fit.get("quantity", ""), fit.get("quantity", ""))

    fig = {
        "data": [
            {
                "x": to_c(temps),
                "y": values,
                "mode": "markers",
                "marker": {"size": 4, "color": "#667eea"},
                "name": "Cooling curve (binned)",
                "hovertemplate": "T: %{x:.0f} \u00b0C<br>%{y:.4g}<extra></extra>",
            },
            {
                "x": to_c(grid),
                "y": model,
                "mode": "lines",
                "line": {"width": 2, "color": "#333"},
                "name": "Fit (hyperbola)",
                "hoverinfo": "skip",
            },
            {
                "x": to_c([t_lo, t_f]),
                "y": [y_f + b * (t_lo - t_f), y_f],
                "mode": "lines",
                "line": {"width": 2, "dash": "dash", "color": "#2ca02c"},
                "name": "Glass line",
                "hoverinfo": "skip",
            },
            {
                "x": to_c([t_f, t_hi]),
                "y": [y_f, y_f + b_liq * (t_hi - t_f)],
                "mode": "lines",
                "line": {"width": 2, "dash": "dash", "color": "#d62728"},
                "name": "Liquid line",
                "hoverinfo": "skip",
            },
        ],
        "layout": {
            "xaxis": {"title": {"text": "Temperature (\u00b0C)", "standoff": 10}},
            "yaxis": {"title": {"text": y_label, "standoff": 10}},
            "hovermode": "closest",
            "height": 400,
            "margin": {"l": 80, "r": 20, "t": 20, "b": 60},
            "legend": {"x": 0.02, "y": 0.98},
            "shapes": [
                {
                    "type": "line",
                    "x0": t_f_c,
                    "x1": t_f_c,
                    "yref": "paper",
                    "y0": 0,
                    "y1": 1,
                    "line": {"color": "#888", "width": 1, "dash": "dot"},
                }
            ],
            "annotations": [
                {
                    "x": t_f_c,
                    "y": y_f,
                    "text": tf_label,
                    "showarrow": True,
                    "arrowhead": 2,
                    "ax": 60,
                    "ay": 40,
                    "font": {"size": 12, "color": "#333"},
                }
            ],
        },
    }
    return json.dumps(fig)

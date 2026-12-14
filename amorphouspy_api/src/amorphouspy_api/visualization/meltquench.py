"""Melt-quench visualization helpers (temperature-time diagram)."""

from __future__ import annotations

import json
from typing import Any

from amorphouspy.fabrication.meltquench_protocols import protocol_name

from amorphouspy_api.visualization.units import to_celsius


def _protocol_segments(
    potential: str,
    timestep_fs: float,
    temperature_high: float,
    temperature_low: float,
    cooling_steps: int,
    equilibration_steps: int | None,
) -> list[tuple[int, float, float]]:
    """Return each protocol stage as (step count, start temperature, end temperature)."""
    protocol = protocol_name(potential)

    segments: list[tuple[int, float, float]] = [(10_000, temperature_high, temperature_high)]

    if protocol in {"pmmcs", "bmp", "du_teter"}:
        hold_steps = equilibration_steps if equilibration_steps is not None else 1_000_000
        segments.extend(
            [
                (hold_steps, temperature_high, temperature_high),
                (cooling_steps, temperature_high, temperature_low),
                (hold_steps, temperature_low, temperature_low),
            ]
        )
    elif protocol == "bjp":
        hold_steps = equilibration_steps if equilibration_steps is not None else 100_000
        segments.extend(
            [
                (hold_steps, temperature_high, temperature_high),
                (cooling_steps, temperature_high, temperature_low),
                (hold_steps, temperature_low, temperature_low),
            ]
        )
    elif protocol == "shik":
        first_hold = equilibration_steps if equilibration_steps is not None else int(100_000 / timestep_fs)
        melt_hold = equilibration_steps if equilibration_steps is not None else int(700_000 / timestep_fs)
        final_hold = equilibration_steps if equilibration_steps is not None else int(100_000 / timestep_fs)
        segments.extend(
            [
                (first_hold, temperature_high, temperature_high),
                (melt_hold, temperature_high, temperature_high),
                (cooling_steps, temperature_high, temperature_low),
                (final_hold, temperature_low, temperature_low),
            ]
        )
    elif protocol in {"grace", "mace"}:
        steps_10ps = int(10_000 / timestep_fs)
        hold_steps = equilibration_steps if equilibration_steps is not None else int(50_000 / timestep_fs)
        anneal_steps = equilibration_steps if equilibration_steps is not None else int(100_000 / timestep_fs)
        segments.extend(
            [
                (steps_10ps, temperature_high, temperature_high),
                (hold_steps, temperature_high, temperature_high),
                (cooling_steps, temperature_high, temperature_low),
                (anneal_steps, temperature_low, temperature_low),
                (steps_10ps, temperature_low, temperature_low),
            ]
        )
    elif protocol == "yang2026":
        steps_20ps = equilibration_steps if equilibration_steps is not None else int(20_000 / timestep_fs)
        steps_100ps = equilibration_steps if equilibration_steps is not None else int(100_000 / timestep_fs)
        segments.extend(
            [
                (steps_20ps, temperature_low, temperature_low),
                (steps_20ps, temperature_low, temperature_low),
                (steps_100ps, temperature_high, temperature_high),
                (steps_100ps, temperature_high, temperature_high),
                (cooling_steps, temperature_high, temperature_low),
                (steps_100ps, temperature_low, temperature_low),
            ]
        )
    else:
        msg = f"Unsupported melt-quench potential for visualization: {potential!r}"
        raise ValueError(msg)

    return segments


def build_temperature_time_plot(
    mq_data: dict[str, Any],
    *,
    potential: str = "pmmcs",
    equilibration_steps: int | None = None,
) -> str | None:
    """Build a Plotly temperature-vs-time JSON dict from melt-quench data.

    Uses the melt-quench parameters and selected protocol to reconstruct the
    temperature setpoint profile. ``equilibration_steps`` is the optional job
    override for protocol hold durations. Post-quench structural-analysis
    sampling is a separate workflow step and is intentionally not shown here.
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

    # Match the configured protocol stage lengths (including the initial
    # pre-equilibration stage) rather than assuming a single generic schedule.
    delta_t = t_high - t_low
    cooling_steps = int((delta_t / (timestep_fs * cooling_rate)) * seconds_to_fs)
    segments = _protocol_segments(
        potential,
        timestep_fs,
        t_high,
        t_low,
        cooling_steps,
        equilibration_steps,
    )

    # Build time and temperature arrays
    ps_to_ns = 1e-3
    times_ns: list[float] = []
    temps: list[float] = []
    t_offset = 0.0

    cooling_start_ns = 0.0
    cooling_end_ns = 0.0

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

    for n_steps, t_start, t_end in segments:
        start_ns = t_offset * ps_to_ns
        _add_segment(n_steps, t_start, t_end)
        if t_start != t_end:
            cooling_start_ns = start_ns
            cooling_end_ns = t_offset * ps_to_ns

    # Cooling rate annotation
    cooling_mid_time = (cooling_start_ns + cooling_end_ns) / 2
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
                "y": [to_celsius(t) for t in temps],
                "mode": "lines",
                "line": {"width": 2.5, "color": "#667eea"},
                "name": "Temperature",
                "hovertemplate": "Time: %{x:.3f} ns<br>Temp: %{y:.0f} \u00b0C<extra></extra>",
            }
        ],
        "layout": {
            "xaxis": {"title": {"text": "Time (ns)", "standoff": 10}},
            "yaxis": {"title": {"text": "Temperature (\u00b0C)", "standoff": 10}},
            "hovermode": "closest",
            "height": 400,
            "margin": {"l": 80, "r": 20, "t": 20, "b": 60},
            "annotations": [
                {
                    "x": cooling_mid_time,
                    "y": to_celsius(cooling_mid_temp),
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
                    "x0": cooling_start_ns,
                    "y0": to_celsius(t_high),
                    "x1": cooling_end_ns,
                    "y1": to_celsius(t_low),
                    "line": {"color": "#d62728", "width": 3},
                    "layer": "above",
                }
            ],
        },
    }
    return json.dumps(fig)

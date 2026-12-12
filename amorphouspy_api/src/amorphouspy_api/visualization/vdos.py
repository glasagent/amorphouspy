"""Vibrational density of states visualization helpers (VDOS, reduced VDOS, thermodynamics, infrared)."""

from __future__ import annotations

import json
from typing import Any

from amorphouspy_api.visualization.units import to_celsius

THZ_TO_CM1 = 33.35641
_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]
_GROUPINGS = [("element", "Element"), ("oxygen", "Oxygen species"), ("qn", "Qⁿ species")]


def _band(x: list[float], y: list[float | None], sem: list[float | None] | None, color: str, name: str) -> list[dict]:
    """Return a ±1 SEM filled band around *y*, or nothing without a usable SEM."""
    if not sem or all(s is None for s in sem):
        return []
    upper = [None if v is None or s is None else v + s for v, s in zip(y, sem, strict=True)]
    lower = [None if v is None or s is None else max(v - s, 0.0) for v, s in zip(y, sem, strict=True)]
    common = {
        "x": x,
        "type": "scatter",
        "mode": "lines",
        "line": {"width": 0},
        "hoverinfo": "skip",
        "legendgroup": name,
        "showlegend": False,
    }
    return [
        {**common, "y": upper},
        {**common, "y": lower, "fill": "tonexty", "fillcolor": color, "opacity": 0.2},
    ]


def _spectrum_end(x: list[float], y: list[float | None], rel: float = 1e-3) -> float:
    """Return an x-axis limit 10 % beyond the last frequency where *y* exceeds ``rel`` times its maximum."""
    values = [v or 0.0 for v in y]
    peak = max(values, default=0.0)
    if not x or peak <= 0:
        return x[-1] if x else 1.0
    last = max(i for i, v in enumerate(values) if v > rel * peak)
    return min(1.1 * x[last], x[-1])


def _build_vdos_plot(vdos_data: dict[str, Any]) -> dict:
    """VDOS total plus partials, with buttons to switch between element, oxygen and Qⁿ groupings."""
    x = vdos_data["frequencies_thz"]
    vdos = vdos_data["vdos"]
    sem = vdos_data.get("vdos_sem") or {}
    traces: list[dict] = [
        *_band(x, vdos["total"], sem.get("total"), "rgba(0,0,0,0.25)", "Total"),
        {
            "x": x,
            "y": vdos["total"],
            "type": "scatter",
            "mode": "lines",
            "name": "Total",
            "line": {"color": "black", "width": 2},
            # The page draws its own tooltip (shares sorted by size) from the hover events.
            "hoverinfo": "none",
        },
    ]
    groups = ["total"] * len(traces)

    for grouping, _ in _GROUPINGS:
        for i, (label, curve) in enumerate(sorted((vdos.get(grouping) or {}).items())):
            color = _COLORS[i % len(_COLORS)]
            band = _band(x, curve, (sem.get(grouping) or {}).get(label), color, label)
            traces += band
            traces.append(
                {
                    "x": x,
                    "y": curve,
                    "type": "scatter",
                    "mode": "lines",
                    "name": label,
                    "line": {"color": color, "width": 1.5},
                    "hoverinfo": "none",
                    "legendgroup": label,
                    "visible": grouping == "element",
                }
            )
            groups += [grouping] * (len(band) + 1)
    for trace, group in zip(traces, groups, strict=True):
        trace.setdefault("visible", group in ("total", "element"))

    buttons = [
        {"label": title, "method": "restyle", "args": [{"visible": [g in ("total", grouping) for g in groups]}]}
        for grouping, title in _GROUPINGS
        if vdos.get(grouping)
    ]
    layout: dict[str, Any] = {
        "title": "Vibrational Density of States",
        "xaxis": {
            "title": "Frequency (THz)",
            "range": [0, _spectrum_end(x, vdos["total"])],
            "showspikes": True,
            "spikemode": "across",
            "spikesnap": "data",
            "spikedash": "dot",
            "spikethickness": 1,
            "spikecolor": "#888",
        },
        "yaxis": {"title": "g(&#957;) (THz⁻¹)", "rangemode": "tozero"},
        "template": "plotly_white",
        "hovermode": "x",
        "legend": {"x": 1.02, "y": 1},
    }
    if len(buttons) > 1:
        layout["updatemenus"] = [
            {
                "type": "buttons",
                "direction": "right",
                "x": 0,
                "xanchor": "left",
                "y": 1.12,
                "yanchor": "bottom",
                "buttons": buttons,
                "showactive": True,
            }
        ]
    return {"data": traces, "layout": layout}


def _build_reduced_vdos_plot(vdos_data: dict[str, Any], debye: dict[str, float] | None) -> dict | None:
    """Reduced VDOS g(nu)/nu^2 at low frequency with the boson peak and, if available, the Debye level."""
    reduced = vdos_data.get("reduced")
    if not reduced:
        return None
    x = vdos_data["frequencies_thz"]
    y = reduced["reduced_vdos"]
    x_max = max(2.0 * reduced["peak_range_thz"][1], 10.0)
    keep = [i for i, f in enumerate(x) if 0 < f <= x_max]
    xs, ys = [x[i] for i in keep], [y[i] for i in keep]

    traces: list[dict] = [
        {
            "x": xs,
            "y": ys,
            "type": "scatter",
            "mode": "lines",
            "name": "g(&#957;)/&#957;²",
            "line": {"color": "#1f77b4"},
        },
        {
            "x": [reduced["boson_peak_thz"]],
            "y": [reduced["boson_peak_height"]],
            "type": "scatter",
            "mode": "markers",
            "name": f"Boson peak ({reduced['boson_peak_thz']:.2f} THz)",
            "marker": {"color": "#d62728", "size": 10, "symbol": "diamond"},
        },
    ]
    shapes: list[dict] = []
    if debye:
        level = debye["debye_level_thz-3"]
        traces.append(
            {
                "x": [xs[0], xs[-1]] if xs else [0, x_max],
                "y": [level, level],
                "type": "scatter",
                "mode": "lines",
                "name": f"Debye level (θ<sub>D</sub> = {debye['debye_temperature_k']:.0f} K)",
                "line": {"color": "#2ca02c", "dash": "dash"},
            }
        )
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": 0,
                "x1": debye["lowest_box_frequency_thz"],
                "y0": 0,
                "y1": 1,
                "fillcolor": "rgba(128,128,128,0.15)",
                "line": {"width": 0},
                "layer": "below",
            }
        )
    return {
        "data": traces,
        "layout": {
            "title": "Reduced VDOS (Boson Peak)",
            "xaxis": {"title": "Frequency (THz)", "range": [0, x_max]},
            "yaxis": {"title": "g(&#957;)/&#957;² (THz⁻³)", "rangemode": "tozero"},
            "template": "plotly_white",
            "shapes": shapes,
            "legend": {"x": 0.98, "xanchor": "right", "y": 0.98},
        },
    }


def _build_thermodynamics_plot(thermo: dict[str, Any] | None) -> dict | None:
    """Harmonic heat capacity and entropy per atom vs temperature, with the Dulong-Petit limit."""
    if not thermo or len(thermo.get("temperatures_k") or []) < 2:
        return None
    t = [to_celsius(v) for v in thermo["temperatures_k"]]
    traces = [
        {
            "x": t,
            "y": thermo["heat_capacity_kb_per_atom"],
            "type": "scatter",
            "mode": "lines+markers",
            "name": "C<sub>V</sub>",
            "line": {"color": "#1f77b4"},
            "marker": {"size": 4},
        },
        {
            "x": t,
            "y": thermo["entropy_kb_per_atom"],
            "type": "scatter",
            "mode": "lines+markers",
            "name": "S",
            "line": {"color": "#ff7f0e"},
            "marker": {"size": 4},
            "yaxis": "y2",
        },
        {
            "x": [t[0], t[-1]],
            "y": [3.0, 3.0],
            "type": "scatter",
            "mode": "lines",
            "name": "Dulong-Petit (3 k<sub>B</sub>)",
            "line": {"color": "#1f77b4", "dash": "dot", "width": 1},
        },
    ]
    shapes = []
    bound = thermo.get("temperature_bound_k")
    if bound and to_celsius(bound) > t[0]:
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": t[0],
                "x1": to_celsius(bound),
                "y0": 0,
                "y1": 1,
                "fillcolor": "rgba(128,128,128,0.15)",
                "line": {"width": 0},
                "layer": "below",
            }
        )
    return {
        "data": traces,
        "layout": {
            "title": "Harmonic Vibrational Thermodynamics",
            "xaxis": {"title": "Temperature (\u00b0C)"},
            "yaxis": {"title": "C<sub>V</sub> (k<sub>B</sub>/atom)", "rangemode": "tozero"},
            "yaxis2": {"title": "S (k<sub>B</sub>/atom)", "overlaying": "y", "side": "right", "rangemode": "tozero"},
            "template": "plotly_white",
            "shapes": shapes,
            "legend": {"x": 0.02, "y": 0.98},
        },
    }


def _build_infrared_plot(infrared: dict[str, Any] | None) -> dict | None:
    """Dielectric function epsilon(nu) and absorption coefficient from the charge current."""
    if not infrared:
        return None
    x = infrared["frequencies_thz"]
    traces = [
        {
            "x": x,
            "y": infrared["epsilon_imag"],
            "type": "scatter",
            "mode": "lines",
            "name": "ε&#8243; (Im)",
            "line": {"color": "#d62728"},
        },
        {
            "x": x,
            "y": infrared["epsilon_real"],
            "type": "scatter",
            "mode": "lines",
            "name": "ε&#8242; (Re)",
            "line": {"color": "#1f77b4"},
        },
        {
            "x": x,
            "y": infrared["absorption_cm"],
            "type": "scatter",
            "mode": "lines",
            "name": "&#945; (cm⁻¹)",
            "line": {"color": "#7f7f7f", "dash": "dot"},
            "yaxis": "y2",
            "visible": "legendonly",
        },
    ]
    return {
        "data": traces,
        "layout": {
            "title": "Infrared Dielectric Response",
            "xaxis": {
                "title": "Frequency (THz)",
                "range": [0, _spectrum_end(x, [abs(v) if v is not None else None for v in infrared["epsilon_imag"]])],
            },
            "yaxis": {"title": "ε(&#957;)"},
            "yaxis2": {"title": "Absorption &#945; (cm⁻¹)", "overlaying": "y", "side": "right", "type": "log"},
            "template": "plotly_white",
            "legend": {"x": 0.98, "xanchor": "right", "y": 0.98},
        },
    }


def _value_at(xs: list[float], ys: list[float | None], x0: float) -> float | None:
    """Return the value of *ys* at the grid point closest to *x0*."""
    if not xs:
        return None
    i = min(range(len(xs)), key=lambda k: abs(xs[k] - x0))
    return ys[i]


def _build_summary(vdos_data: dict[str, Any], debye: dict[str, float] | None) -> dict[str, Any]:
    """Key scalars for the summary card."""
    meta = vdos_data.get("metadata") or {}
    summary: dict[str, Any] = {
        "temperature": meta.get("temperature"),
        "production_ps": meta.get("production_ps"),
        "block_ps": meta.get("block_ps"),
        "n_blocks": vdos_data.get("n_blocks"),
        "resolution_thz": vdos_data.get("resolution_thz"),
        "nyquist_thz": vdos_data.get("nyquist_thz"),
    }
    reduced = vdos_data.get("reduced")
    if reduced:
        summary["boson_peak_thz"] = reduced["boson_peak_thz"]
        summary["boson_peak_at_edge"] = reduced["peak_at_range_edge"]
        if debye:
            summary["boson_peak_over_debye"] = reduced["boson_peak_height"] / debye["debye_level_thz-3"]
    if debye:
        summary["debye_temperature_k"] = debye["debye_temperature_k"]
        summary["lowest_box_frequency_thz"] = debye["lowest_box_frequency_thz"]
    thermo = vdos_data.get("thermodynamics")
    if thermo and thermo.get("temperatures_k"):
        t_ref = meta.get("temperature") or 300.0
        summary["thermo_temperature"] = _value_at(thermo["temperatures_k"], thermo["temperatures_k"], t_ref)
        summary["cv_kb"] = _value_at(thermo["temperatures_k"], thermo["heat_capacity_kb_per_atom"], t_ref)
        summary["s_kb"] = _value_at(thermo["temperatures_k"], thermo["entropy_kb_per_atom"], t_ref)
        summary["zpe_mev"] = thermo.get("zero_point_energy_mev_per_atom")
    drift = vdos_data.get("nve_drift") or {}
    summary["nve_temperature_k"] = drift.get("temperature_mean_k")
    summary["energy_drift"] = drift.get("energy_drift_mev_per_atom_ps")
    return summary


def compute_debye(final_structure: Any, moduli: dict[str, float] | None) -> dict[str, float] | None:  # noqa: ANN401
    """Return the Debye level of the quenched glass from elastic moduli, or None if unavailable."""
    if not final_structure or not moduli or not moduli.get("B") or not moduli.get("G"):
        return None
    from amorphouspy.properties.vibrational import compute_debye_level

    from amorphouspy_api.models import validate_atoms

    try:
        atoms = validate_atoms(final_structure)
        if atoms is None:
            return None
        return compute_debye_level(atoms, float(moduli["B"]), float(moduli["G"]))
    except (ValueError, TypeError, KeyError):
        return None


def prepare_vdos_plots(vdos_data: dict[str, Any], debye: dict[str, float] | None = None) -> dict[str, Any]:
    """Build JSON-encoded Plotly plots and a summary from VDOS result data.

    Args:
        vdos_data: ``result_data["vdos"]`` as stored by the pipeline.
        debye: Optional output of ``compute_debye_level`` (from the elastic moduli), adding the Debye level and the
            lowest box frequency to the reduced-VDOS plot.

    Returns:
        Dict with ``vdos`` and optionally ``reduced``, ``thermodynamics`` and ``infrared`` (JSON strings), plus
        ``summary`` (a dict of scalars).
    """
    plots: dict[str, Any] = {"vdos": json.dumps(_build_vdos_plot(vdos_data))}
    for key, fig in (
        ("reduced", _build_reduced_vdos_plot(vdos_data, debye)),
        ("thermodynamics", _build_thermodynamics_plot(vdos_data.get("thermodynamics"))),
        ("infrared", _build_infrared_plot(vdos_data.get("infrared"))),
    ):
        if fig is not None:
            plots[key] = json.dumps(fig)
    plots["summary"] = _build_summary(vdos_data, debye)
    return plots


def atom_band_view(atom_vdos: dict[str, Any], frequency_thz: float, *, top: int = 10) -> dict[str, Any]:
    """Return which atoms vibrate in the band of ``frequency_thz``, from the stored per-atom band weights.

    Args:
        atom_vdos: ``result_data["vdos"]["atom_vdos"]`` as stored by the pipeline.
        frequency_thz: A frequency in THz inside the stored bands.
        top: Number of most strongly vibrating atoms to list.

    Returns:
        A dict with the band (``band_thz``, ``band_cm1``, ``band_weight``: its share of the VDOS), ``relative_weight``
        (one value per atom in structure order, 1 = the average atom of the band), ``group_shares`` (each group's
        share of the band) and ``group_means`` (each group's mean relative weight) per grouping, and ``top_atoms``.

    Raises:
        ValueError: If ``frequency_thz`` lies outside the stored bands.
    """
    import base64

    import numpy as np

    edges = atom_vdos["bin_edges_thz"]
    n_bands, n_atoms = len(edges) - 1, int(atom_vdos["n_atoms"])
    if not edges[0] <= frequency_thz <= edges[-1]:
        msg = f"frequency_thz must lie between {edges[0]:g} and {edges[-1]:g} THz, got {frequency_thz:g}"
        raise ValueError(msg)
    width = edges[1] - edges[0]
    band = min(int(frequency_thz / width), n_bands - 1)
    raw = base64.b64decode(atom_vdos["relative_weights"])
    relative = np.frombuffer(raw, dtype=np.float16).reshape(n_bands, n_atoms)[band].astype(float)

    groups = atom_vdos.get("groups") or {}
    labels_of: list[list[str]] = [[] for _ in range(n_atoms)]
    element_of = [""] * n_atoms
    group_shares: dict[str, dict[str, float]] = {}
    group_means: dict[str, dict[str, float]] = {}
    for grouping, labels in groups.items():
        group_shares[grouping], group_means[grouping] = {}, {}
        for label, indices in labels.items():
            if not indices:
                continue
            values = relative[indices]
            group_shares[grouping][label] = float(values.sum() / n_atoms)
            group_means[grouping][label] = float(values.mean())
            for i in indices:
                if grouping == "element":
                    element_of[i] = label
                else:
                    labels_of[i].append(label)

    order = np.argsort(relative)[::-1][:top]
    return {
        "frequency_thz": frequency_thz,
        "band_thz": [edges[band], edges[band + 1]],
        "band_cm1": [edges[band] * THZ_TO_CM1, edges[band + 1] * THZ_TO_CM1],
        "band_weight": atom_vdos["band_weight"][band],
        "relative_weight": [round(float(v), 3) for v in relative],
        "group_shares": group_shares,
        "group_means": group_means,
        "top_atoms": [
            {
                "index": int(i),
                "element": element_of[i],
                "labels": labels_of[i],
                "relative_weight": round(float(relative[i]), 3),
            }
            for i in order
        ],
    }

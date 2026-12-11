"""Fictive temperature from the cooling curve of a melt-quench simulation.

A property ``y(T)`` recorded during a linear quench (potential energy or, for
NPT cooling, volume) follows the liquid line at high and the glass line at low
temperature. The intersection of both lines is Tool's fictive temperature of
the quenched glass (Vollmayr, Kob & Binder, Phys. Rev. B 54, 15808 (1996)).
Because the transition is broad at MD cooling rates, the curve is fitted with
a hyperbola whose asymptotes are the glass and liquid lines (Patrone et al.,
Polymer 87, 246 (2016)), which is much less sensitive to the fitting window
than a sharp two-segment fit.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

MIN_BINS_PER_BRANCH = 3
MIN_BINS = 2 * MIN_BINS_PER_BRANCH + 1
# The fitted T_f must lie at least this fraction of the window away from its edges.
EDGE_FRACTION = 0.1


def _bin_cooling_curve(temperature: np.ndarray, value: np.ndarray, bin_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Average *value* and *temperature* in temperature bins of width *bin_width*."""
    edges = np.arange(temperature.min(), temperature.max() + bin_width, bin_width)
    idx = np.clip(np.digitize(temperature, edges) - 1, 0, len(edges) - 2)
    counts = np.bincount(idx, minlength=len(edges) - 1)
    keep = counts > 0
    t_bin = np.bincount(idx, weights=temperature, minlength=len(edges) - 1)[keep] / counts[keep]
    y_bin = np.bincount(idx, weights=value, minlength=len(edges) - 1)[keep] / counts[keep]
    return t_bin, y_bin


def _two_line(t: np.ndarray, a: float, b: float, c: float, t_f: float) -> np.ndarray:
    """Continuous two-segment line: glass slope ``b`` below, liquid slope ``b + c`` above ``t_f``."""
    dt = t - t_f
    return a + b * dt + c * np.maximum(dt, 0.0)


def _hyperbola(t: np.ndarray, a: float, b: float, c: float, t_f: float, log_w2: float) -> np.ndarray:
    """Hyperbola with the asymptotes of :func:`_two_line`, rounded over a width ``w = exp(log_w2 / 2)``."""
    dt = t - t_f
    return a + b * dt + c * (dt / 2.0 + np.sqrt(dt * dt / 4.0 + np.exp(log_w2)))


def _fit_two_line(t: np.ndarray, y: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid-scan the breakpoint of :func:`_two_line` for every column of *y* (bootstrap samples).

    Returns:
        Parameters ``(a, b, c, t_f)`` per column and the minimal sum of squared residuals.
    """
    y2d = y.reshape(len(t), -1)
    best_sse = np.full(y2d.shape[1], np.inf)
    best = np.zeros((4, y2d.shape[1]))
    for tb in candidates:
        dt = t - tb
        design = np.column_stack([np.ones_like(t), dt, np.maximum(dt, 0.0)])
        coef = np.linalg.lstsq(design, y2d, rcond=None)[0]
        sse = np.sum((design @ coef - y2d) ** 2, axis=0)
        better = sse < best_sse
        best_sse[better] = sse[better]
        best[:3, better] = coef[:, better]
        best[3, better] = tb
    return best, best_sse


def _fit_hyperbola(t: np.ndarray, y: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Least-squares fit of :func:`_hyperbola` starting from the two-line parameters *p0*."""
    span = t.max() - t.min()
    start = [*p0, np.log((0.05 * span) ** 2)]
    lower = [-np.inf, -np.inf, -np.inf, t.min(), np.log(1e-2)]
    upper = [np.inf, np.inf, np.inf, t.max(), np.log(span**2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        params, _ = curve_fit(_hyperbola, t, y, p0=start, bounds=(lower, upper), maxfev=20_000)
    return params


def _select_window(
    temperature: np.ndarray | list[float], value: np.ndarray | list[float], t_min: float | None, t_max: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the finite data points inside ``[t_min, t_max]``."""
    temp = np.asarray(temperature, dtype=float).ravel()
    val = np.asarray(value, dtype=float).ravel()
    if temp.shape != val.shape:
        msg = f"temperature and value must have the same length ({temp.size} != {val.size})."
        raise ValueError(msg)
    mask = np.isfinite(temp) & np.isfinite(val)
    if t_min is not None:
        mask &= temp >= t_min
    if t_max is not None:
        mask &= temp <= t_max
    if mask.sum() < MIN_BINS:
        msg = f"At least {MIN_BINS} data points inside the fitting window are required, got {mask.sum()}."
        raise ValueError(msg)
    return temp[mask], val[mask]


def _bootstrap_fictive_temperatures(
    t: np.ndarray, samples: np.ndarray, candidates: np.ndarray, method: str, p0: np.ndarray
) -> list[float]:
    """Refit every bootstrap sample (column of *samples*) and return the fitted ``T_f`` values."""
    if method == "two_line":
        return _fit_two_line(t, samples, candidates)[0][3].tolist()
    boot = []
    for k in range(samples.shape[1]):
        try:
            boot.append(float(_fit_hyperbola(t, samples[:, k], p0)[3]))
        except RuntimeError:
            continue
    return boot


def fictive_temperature_from_cooling(
    temperature: np.ndarray | list[float],
    value: np.ndarray | list[float],
    *,
    method: Literal["hyperbola", "two_line"] = "hyperbola",
    t_min: float | None = None,
    t_max: float | None = None,
    bin_width: float = 25.0,
    n_bootstrap: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit the fictive temperature from a cooling curve ``value(temperature)``.

    The instantaneous MD data is first averaged in temperature bins (using the
    measured temperature, which lags behind the thermostat target at MD cooling
    rates). A continuous two-segment line is fitted by scanning its breakpoint
    on a grid of spacing ``bin_width / 5``; with ``method="hyperbola"`` (default)
    this serves as the starting point of a hyperbola fit whose asymptotes are
    the glass and liquid lines. In both cases the fictive temperature ``T_f`` is
    the intersection of the glass and liquid lines.

    The uncertainty of ``T_f`` is estimated by a residual bootstrap on the
    binned curve. It reflects the statistical noise only, not the systematic
    choice of the fitting window or model.

    Args:
        temperature: Instantaneous temperatures in K recorded during cooling.
        value: Property recorded at the same steps, e.g. potential energy or volume.
        method: ``"hyperbola"`` (default) or ``"two_line"`` (sharp kink).
        t_min: Lower bound of the fitting window in K. ``None`` uses all data.
        t_max: Upper bound of the fitting window in K. ``None`` uses all data.
        bin_width: Width of the temperature bins in K.
        n_bootstrap: Number of bootstrap resamples for the uncertainty; 0 disables it.
        seed: Random seed for the bootstrap.

    Returns:
        Dict with ``fictive_temperature`` and ``fictive_temperature_std`` (K),
        ``value_at_fictive_temperature`` (intersection of the asymptotes), the
        slopes ``slope_glass`` and ``slope_liquid`` (value per K),
        ``transition_width`` (K; hyperbola rounding ``w``: at ``T_f`` the curve
        lies ``(slope_liquid - slope_glass) * w`` above the intersection; 0 for
        ``"two_line"``), the ``rmse`` of the fit, the ``method``, the used
        ``temperature_range`` and the binned curve ``binned_temperature``/``binned_value``.

    Raises:
        ValueError: If the inputs differ in length, the window holds too few
            temperature bins, or no transition is found inside the window
            (``T_f`` within 10% of the window edges).
    """
    if method not in {"hyperbola", "two_line"}:
        msg = f"Unknown method {method!r}; use 'hyperbola' or 'two_line'."
        raise ValueError(msg)
    temp, val = _select_window(temperature, value, t_min, t_max)

    t_bin, y_bin = _bin_cooling_curve(temp, val, bin_width)
    if t_bin.size < MIN_BINS:
        msg = f"At least {MIN_BINS} temperature bins are required, got {t_bin.size}; reduce bin_width."
        raise ValueError(msg)

    candidates = np.arange(t_bin[MIN_BINS_PER_BRANCH - 1], t_bin[-MIN_BINS_PER_BRANCH] + 1e-9, bin_width / 5.0)
    params = _fit_two_line(t_bin, y_bin, candidates)[0][:, 0]
    if method == "two_line":
        fitted = _two_line(t_bin, *params)
        params = np.append(params, -np.inf)
    else:
        params = _fit_hyperbola(t_bin, y_bin, params)
        fitted = _hyperbola(t_bin, *params)
    a, b, c, t_f, log_w2 = params

    span = t_bin[-1] - t_bin[0]
    if not t_bin[0] + EDGE_FRACTION * span < t_f < t_bin[-1] - EDGE_FRACTION * span:
        msg = (
            f"No glass transition found inside the fitting window [{t_bin[0]:.0f}, {t_bin[-1]:.0f}] K "
            f"(fitted T_f = {t_f:.0f} K lies at its edge)."
        )
        raise ValueError(msg)

    t_f_std = float("nan")
    if n_bootstrap > 1:
        rng = np.random.default_rng(seed)
        samples = fitted[:, None] + rng.choice(y_bin - fitted, size=(t_bin.size, n_bootstrap), replace=True)
        boot = _bootstrap_fictive_temperatures(t_bin, samples, candidates, method, params[:4])
        t_f_std = float(np.std(boot, ddof=1)) if len(boot) > 1 else float("nan")

    return {
        "fictive_temperature": float(t_f),
        "fictive_temperature_std": t_f_std,
        "value_at_fictive_temperature": float(a),
        "slope_glass": float(b),
        "slope_liquid": float(b + c),
        "transition_width": float(np.exp(log_w2 / 2.0)),
        "rmse": float(np.sqrt(np.mean((y_bin - fitted) ** 2))),
        "method": method,
        "temperature_range": [float(temp.min()), float(temp.max())],
        "binned_temperature": t_bin.tolist(),
        "binned_value": y_bin.tolist(),
    }


def _find_cooling_stage(history: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Return the stage of *history* with the largest temperature drop (the quench)."""
    best, best_drop = None, 0.0
    for stage in history:
        if not stage or "temperature" not in stage:
            continue
        temp = np.asarray(stage["temperature"], dtype=float)
        if temp.size < 2:  # noqa: PLR2004
            continue
        k = max(1, temp.size // 20)
        drop = float(np.mean(temp[:k]) - np.mean(temp[-k:]))
        if drop > best_drop:
            best, best_drop = stage, drop
    return best


def fictive_temperature_from_melt_quench(
    simulation_history: list[dict[str, Any] | None],
    *,
    quantity: Literal["energy_pot", "volume"] = "energy_pot",
    trim_top: float | None = None,
    **fit_kwargs: Any,  # noqa: ANN401
) -> dict[str, Any] | None:
    """Fit the fictive temperature from the cooling stage of a melt-quench history.

    The cooling stage is the stage with the largest temperature drop. The
    potential energy is fitted by default as it is recorded for every protocol
    and its liquid branch is close to linear. The volume is only meaningful for
    protocols that cool in NPT and its liquid branch can be strongly curved.

    If the cooling stage carries inherent-structure data (``inherent_temperature``
    and ``inherent_<quantity>``, the minimised states of quasi-slow quenching),
    these are fitted instead of the raw thermo output, which interleaves MD and
    minimiser rows. Their temperatures are the exact cycle temperatures; the
    first cycles are trimmed nonetheless, because the first minimisations shrink
    the box from the melt volume, which gives a transient drop. Below the
    fictive temperature QSQ keeps lowering the inherent-structure energy, but
    much more slowly than above it.

    Args:
        simulation_history: Per-stage thermo dicts as returned by
            :func:`~amorphouspy.fabrication.meltquench.melt_quench_simulation`
            (``result``) with at least ``temperature`` and *quantity*.
        quantity: Thermo key to fit, ``"energy_pot"`` (default) or ``"volume"``.
        trim_top: Fraction of the temperature drop excluded at the start of the
            ramp, where the system still lags behind the thermostat (linear
            quench) or the box relaxes from the melt volume (QSQ). ``None`` uses
            0.05 for a linear quench and 0.1 for inherent structures. Ignored if
            ``t_max`` is given.
        **fit_kwargs: Forwarded to :func:`fictive_temperature_from_cooling`.

    Returns:
        The fit result of :func:`fictive_temperature_from_cooling` extended by
        ``quantity`` (``"inherent_<quantity>"`` for inherent-structure data), or
        ``None`` if no cooling stage was found.
    """
    stage = _find_cooling_stage(simulation_history)
    if stage is None:
        return None

    inherent_key = f"inherent_{quantity}"
    if inherent_key in stage and "inherent_temperature" in stage:
        temp = np.asarray(stage["inherent_temperature"], dtype=float)
        values, label, default_trim = stage[inherent_key], inherent_key, 0.1
        t_start, t_end = float(temp[0]), float(temp[-1])
    else:
        temp = np.asarray(stage["temperature"], dtype=float)
        values, label, default_trim = stage[quantity], quantity, 0.05
        k = max(1, temp.size // 20)
        t_start, t_end = float(np.mean(temp[:k])), float(np.mean(temp[-k:]))

    trim = default_trim if trim_top is None else trim_top
    if fit_kwargs.get("t_max") is None and trim > 0:
        fit_kwargs["t_max"] = t_start - trim * (t_start - t_end)

    fit = fictive_temperature_from_cooling(temp, values, **fit_kwargs)
    fit["quantity"] = label
    return fit

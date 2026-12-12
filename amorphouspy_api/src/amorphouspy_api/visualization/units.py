"""Display units of the results page: temperatures are shown in degrees Celsius, computed in kelvin."""

from __future__ import annotations

ZERO_CELSIUS_K = 273.15


def to_celsius(temperature_k: float) -> float:
    """Return a temperature in kelvin as degrees Celsius."""
    return temperature_k - ZERO_CELSIUS_K


def format_celsius(temperature_k: object, digits: int = 0) -> str:
    """Format a temperature in kelvin as e.g. ``"27 °C"``; anything that is not a number is returned as text.

    Registered as the Jinja filter ``celsius`` of the results page.
    """
    if isinstance(temperature_k, bool) or not isinstance(temperature_k, int | float):
        return str(temperature_k)
    return f"{to_celsius(temperature_k):.{digits}f} \u00b0C"

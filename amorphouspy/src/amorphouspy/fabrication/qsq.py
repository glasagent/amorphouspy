"""Quasi-slow quenching (QSQ) for melt-quench protocols.

Implements the QSQ(V-MD) method of Urata, J. Chem. Phys. 151, 224502 (2019): the
melt is cooled in steps of ``temperature_step`` (1 K in the paper). Every step
runs NVT-MD at constant temperature, followed by a conjugate-gradient energy
minimisation with isotropic ``fix box/relax`` at 0.1 MPa. Because the
minimisation relaxes the box against the virial pressure only, the following
NVT-MD runs under a compressive, temperature-dependent stress that biases the
system towards deeper minima of the energy landscape. At the same MD cooling
rate this yields lower-energy, denser glasses with a lower fictive temperature.

The whole cycle loop runs inside a single LAMMPS call (``variable loop`` +
``jump SELF``), injected through the runner's input-control mechanism.
Velocities are kept through the minimisations; their centre-of-mass part is
removed after each one, as the thermostat otherwise drives the system into
centre-of-mass drift ("flying ice cube").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from ase.atoms import Atoms

# Nose-Hoover damping time (ps) used for the in-loop NVT fixes; matches lammpsparser's default of 100 fs.
_THERMOSTAT_DAMPING_PS = 0.1
_GPA_TO_BAR = 10_000.0
# Thermo keys of the parsed ``generic`` output that are concatenated when merging two runs.
_STEP_KEY = "steps"
# Keys of the per-cycle inherent-structure data added to the parsed ``generic`` output of a QSQ stage.
INHERENT_TEMPERATURE_KEY = "inherent_temperature"
INHERENT_ENERGY_KEY = "inherent_energy_pot"
INHERENT_VOLUME_KEY = "inherent_volume"


@dataclass
class QSQSettings:
    """Settings of the quasi-slow-quenching (QSQ) cooling stage.

    Attributes:
        temperature_start: Temperature (K) at which QSQ starts. Above it the
            protocol's own linear cooling is used. ``None`` (default) applies QSQ
            over the whole range from the melt temperature; QSQ is only
            effective around and below the fictive temperature, so starting
            moderately above it saves the minimisations at high temperature.
        temperature_step: Temperature decrement per QSQ cycle in K (1 K in the paper).
        pressure: Target pressure of the ``box/relax`` minimisation in GPa (default 0.1 MPa).
        force_tolerance: LAMMPS ``ftol`` of each minimisation (eV/Å, 2-norm of the force vector).
        energy_tolerance: LAMMPS ``etol`` of each minimisation (relative energy change).
        max_iterations: Maximum CG iterations per minimisation; bounds the cost of each cycle.

    """

    temperature_start: float | None = None
    temperature_step: float = 1.0
    pressure: float = 1e-4
    force_tolerance: float = 1e-4
    energy_tolerance: float = 1e-8
    max_iterations: int = 1000

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.temperature_step <= 0:
            msg = f"temperature_step must be positive, got {self.temperature_step}."
            raise ValueError(msg)
        if self.max_iterations < 1:
            msg = f"max_iterations must be at least 1, got {self.max_iterations}."
            raise ValueError(msg)
        if self.force_tolerance < 0 or self.energy_tolerance < 0 or self.force_tolerance == self.energy_tolerance == 0:
            msg = "force_tolerance and energy_tolerance must be non-negative and not both zero."
            raise ValueError(msg)


def qsq_cycle_temperatures(temperature_start: float, temperature_end: float, temperature_step: float) -> np.ndarray:
    """Return the temperatures of all QSQ cycles, from ``temperature_start`` down to ``temperature_end``."""
    n_cycles = int(np.floor((temperature_start - temperature_end) / temperature_step + 1e-9)) + 1
    temperatures = temperature_start - temperature_step * np.arange(n_cycles)
    if temperatures[-1] > temperature_end:
        temperatures = np.append(temperatures, temperature_end)
    return temperatures


def qsq_input_block(
    temperature_start: float,
    temperature_end: float,
    md_steps_per_cycle: int,
    settings: QSQSettings,
) -> str:
    """Build the LAMMPS command block running all QSQ cycles.

    The block is injected through the runner's ``input_control_file`` under the
    key ``"label"`` (not used by the generated input), so its first line is the
    argument of that ``label`` command. It is placed before the runner's final
    ``run``. Each cycle redefines the ``ensemble`` fix as NVT at the cycle
    temperature, runs ``md_steps_per_cycle`` steps and minimises with
    ``fix box/relax iso``. The temperature of cycle ``i`` is
    ``temperature_start - (i - 1) * temperature_step``, clamped to ``temperature_end``.
    After each minimisation the centre-of-mass momentum is removed.

    Returns:
        Value for the ``"label"`` key of ``input_control_file``.
    """
    n_cycles = len(qsq_cycle_temperatures(temperature_start, temperature_end, settings.temperature_step))
    max_evaluations = 10 * settings.max_iterations
    pressure_bar = settings.pressure * _GPA_TO_BAR
    # LAMMPS equal-style variables have no max(); ternary() clamps the last cycle to temperature_end.
    stepped = f"({temperature_start}-({settings.temperature_step})*(v_qsq_i-1))"
    return "\n".join(
        [
            "qsq_setup",
            f"variable qsq_i loop {n_cycles}",
            "label qsq_cycle",
            f"variable qsq_T equal ternary({stepped}>{temperature_end},{stepped},{temperature_end})",
            f"fix ensemble all nvt temp ${{qsq_T}} ${{qsq_T}} {_THERMOSTAT_DAMPING_PS}",
            f"run {md_steps_per_cycle}",
            f"fix qsq_relax all box/relax iso {pressure_bar} vmax 0.001",
            f"minimize {settings.energy_tolerance} {settings.force_tolerance} "
            f"{settings.max_iterations} {max_evaluations}",
            "unfix qsq_relax",
            # Without this the thermostat pumps kinetic energy into centre-of-mass drift ("flying ice cube"):
            # after a few dozen cycles the atoms barely vibrate while the reported temperature stays high.
            "velocity all zero linear",
            "next qsq_i",
            "jump SELF qsq_cycle",
        ]
    )


def extract_inherent_structures(
    generic: dict[str, Any], cycle_temperatures: np.ndarray
) -> dict[str, np.ndarray] | None:
    """Return the minimised (inherent-structure) energy and volume of every QSQ cycle.

    lammpsparser numbers the thermo blocks of one LAMMPS call in ``LogStep``. A QSQ
    call alternates NVT-MD (even blocks) and minimisation (odd blocks), followed by
    the runner's final MD run; the last row of minimisation block ``2 i + 1`` is the
    inherent structure of cycle ``i``.

    Args:
        generic: Parsed ``generic`` output of the QSQ LAMMPS call.
        cycle_temperatures: Temperatures of the cycles, see :func:`qsq_cycle_temperatures`.

    Returns:
        Dict with the cycle temperatures, energies and volumes under
        :data:`INHERENT_TEMPERATURE_KEY`, :data:`INHERENT_ENERGY_KEY` and
        :data:`INHERENT_VOLUME_KEY`, or ``None`` if the blocks do not match the cycles.
    """
    if "LogStep" not in generic or "energy_pot" not in generic or "volume" not in generic:
        return None
    blocks = np.asarray(generic["LogStep"])
    n_cycles = len(cycle_temperatures)
    rows = []
    for i in range(n_cycles):
        idx = np.flatnonzero(blocks == 2 * i + 1)
        if idx.size == 0:
            return None
        rows.append(idx[-1])
    return {
        INHERENT_TEMPERATURE_KEY: np.asarray(cycle_temperatures, dtype=float),
        INHERENT_ENERGY_KEY: np.asarray(generic["energy_pot"], dtype=float)[rows],
        INHERENT_VOLUME_KEY: np.asarray(generic["volume"], dtype=float)[rows],
    }


def merge_generic_outputs(first: dict[str, Any] | None, second: dict[str, Any] | None) -> dict[str, Any] | None:
    """Concatenate the parsed ``generic`` outputs of two consecutive runs into one stage.

    Keys present in both outputs are concatenated along the first axis; the
    steps of the second run are shifted to continue after the first. Keys
    missing in either output are dropped.
    """
    if first is None or second is None:
        return second if first is None else first
    merged: dict[str, Any] = {}
    for key in first.keys() & second.keys():
        a, b = np.asarray(first[key]), np.asarray(second[key])
        if a.ndim == 0 or b.ndim == 0 or a.shape[1:] != b.shape[1:]:
            continue
        if key == _STEP_KEY and a.size:
            b = b + a[-1]
        merged[key] = np.concatenate([a, b])
    return merged


def qsq_cooling_stage(
    run: Callable[..., tuple[Atoms, dict[str, Any]]],
    structure: Atoms,
    *,
    temperature_high: float,
    temperature_low: float,
    cooling_steps: int,
    settings: QSQSettings,
    linear_kwargs: dict[str, Any],
) -> tuple[Atoms, dict[str, Any]]:
    """Cool from ``temperature_high`` to ``temperature_low`` with QSQ.

    The parsed output additionally carries the inherent-structure energy and
    volume of every cycle (see :func:`extract_inherent_structures`), the natural
    basis for a fictive-temperature fit of a QSQ glass.

    The MD steps per cycle are chosen such that the MD-only cooling rate equals
    the one of the linear ramp (``cooling_steps`` for the full range); the
    minimisations come on top. If ``settings.temperature_start`` lies below
    ``temperature_high``, the range above it is cooled linearly first with the
    protocol's own cooling arguments (*linear_kwargs*) and both outputs are
    merged into one stage.

    Args:
        run: Protocol runner partial (potential, timestep, output settings bound).
        structure: Equilibrated melt at ``temperature_high``.
        temperature_high: Melt temperature in K.
        temperature_low: Final temperature in K.
        cooling_steps: MD steps of a linear ramp over the full range.
        settings: QSQ settings.
        linear_kwargs: Arguments of the protocol's linear cooling call (ensemble, pressure),
            used for the optional linear part above ``settings.temperature_start``.

    Returns:
        The quenched structure and the parsed output of the stage.
    """
    span = temperature_high - temperature_low
    t_start = temperature_high if settings.temperature_start is None else settings.temperature_start
    if not temperature_low < t_start <= temperature_high:
        msg = (
            f"QSQ temperature_start ({t_start} K) must lie in ({temperature_low}, {temperature_high}] K, "
            "i.e. between the final and the melt temperature."
        )
        raise ValueError(msg)

    linear_output = None
    if t_start < temperature_high:
        n_linear = max(1, round(cooling_steps * (temperature_high - t_start) / span))
        structure, linear_output = run(
            **{
                **linear_kwargs,
                "structure": structure,
                "temperature": temperature_high,
                "temperature_end": t_start,
                "n_ionic_steps": n_linear,
                "initial_temperature": 0,
            }
        )

    steps_per_cycle = max(1, round(cooling_steps * settings.temperature_step / span))
    structure, parsed = run(
        structure=structure,
        temperature=temperature_low,
        n_ionic_steps=steps_per_cycle,
        initial_temperature=0,
        ensemble="nvt",
        input_control_file={"label": qsq_input_block(t_start, temperature_low, steps_per_cycle, settings)},
    )
    generic = parsed.get("generic")
    inherent = None
    if generic is not None:
        temperatures = qsq_cycle_temperatures(t_start, temperature_low, settings.temperature_step)
        inherent = extract_inherent_structures(generic, temperatures)
    if linear_output is not None:
        generic = merge_generic_outputs(linear_output.get("generic"), generic)
    if generic is not None and inherent is not None:
        generic = {**generic, **inherent}
    return structure, {**parsed, "generic": generic}

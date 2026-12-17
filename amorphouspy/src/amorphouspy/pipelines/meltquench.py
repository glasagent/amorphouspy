"""Melt-quench pipeline: structure generation and glass quenching.

Combines structure generation (composition → random atoms → potential)
with the LAMMPS melt-quench simulation into a two-step pipeline.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from amorphouspy.fabrication.geometry import get_ase_structure, get_structure_dict

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from ase import Atoms

    from amorphouspy.fabrication.qsq import QSQSettings
    from amorphouspy.lammps.potentials._config import InteractionConfig
from amorphouspy.fabrication.meltquench import melt_quench_simulation
from amorphouspy.fabrication.meltquench_protocols import DEFAULT_COOLING_RATES, DEFAULT_MELT_TEMPERATURES, protocol_name
from amorphouspy.lammps.potentials.potential import generate_potential
from amorphouspy.properties.fictive_temperature import fictive_temperature_from_melt_quench

logger = logging.getLogger(__name__)


def generate_structure(
    composition: dict[str, float],
    n_atoms: int = 6000,
    potential_type: str = "pmmcs",
    density: float | None = None,
    structure_seed: int = 42,
    *,
    electrostatics_config: InteractionConfig | None = None,
    use_three_body: bool = False,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate an initial random structure and matching LAMMPS potential.

    Args:
        composition: Oxide composition as ``{oxide: mol%}``.
        n_atoms: Target number of atoms.
        potential_type: Name of the interatomic potential to generate.
        density: Target density in g/cm³; ``None`` uses the Fluegel model.
        structure_seed: Random seed for atom placement.
        electrostatics_config: Electrostatics configuration (e.g. ``DsfConfig``).
        use_three_body: For du_teter potential, include Stillinger-Weber three-body
            terms for O-P-O / P-O-P interactions (requires P in composition).
        model_path: For the grace potential, an explicit path to an already-exported
            native GRACE-FS YAML file; for the mace potential, a MACE model or extracted
            symmetrix ``.json``. Only valid for ``potential_type`` grace or mace.

    Returns:
        Dict with ``atoms_dict``, ``structure`` (ASE Atoms), and ``potential``.
    """
    atoms_dict = get_structure_dict(
        composition=composition,
        target_atoms=n_atoms,
        density=density,
        random_seed=structure_seed,
    )
    structure = get_ase_structure(atoms_dict=atoms_dict)
    potential = generate_potential(
        atoms_dict=atoms_dict,
        potential_type=potential_type,
        electrostatics=electrostatics_config,
        use_three_body=use_three_body,
        model_path=model_path,
    )

    return {
        "atoms_dict": atoms_dict,
        "structure": structure,
        "potential": potential,
    }


def run_melt_quench(
    structure: Atoms,
    potential: pd.DataFrame,
    *,
    potential_type: str = "pmmcs",
    cooling_rate: float | None = None,
    timestep: float = 1.0,
    temperature_high: float | None = None,
    temperature_low: float = 300.0,
    equilibration_steps: int | None = None,
    n_dump: int | None = 100_000,
    n_print_thermo: int | None = None,
    server_kwargs: dict[str, Any] | None = None,
    pre_equilibrate: bool = True,
    qsq: QSQSettings | None = None,
) -> dict[str, Any]:
    """Run a LAMMPS melt-quench simulation.

    Args:
        structure: Initial ASE Atoms object.
        potential: LAMMPS potential object from ``generate_potential``.
        potential_type: Potential name, used for default ``temperature_high`` and ``cooling_rate`` lookup.
        cooling_rate: Cooling rate in K/s; ``None`` uses the protocol default.
        timestep: MD timestep in fs.
        temperature_high: Melt temperature in K; ``None`` uses the protocol default.
        temperature_low: Final quench temperature in K.
        equilibration_steps: Override for equilibration step count; ``None`` = protocol default.
        n_dump: Trajectory dump frequency (steps). ``None`` uses the final step only.
        n_print_thermo: Thermodynamic output frequency (steps). ``None`` uses ``n_dump``.

        server_kwargs: LAMMPS server/resource configuration.
        pre_equilibrate: Run a Langevin + nve/limit pre-equilibration block at
            ``temperature_high`` before the first stage. Needed for randomly placed
            structures; set to ``False`` when the starting structure is already equilibrated.
        qsq: Quasi-slow-quenching settings for the cooling stage; ``None`` cools linearly.

    Returns:
        Dict with ``final_structure``, ``mean_temperature``, ``simulation_steps``,
        ``composition``, trajectory data, simulation parameters, and
        ``fictive_temperature`` (fit of the cooling curve, see
        :func:`~amorphouspy.properties.fictive_temperature.fictive_temperature_from_melt_quench`;
        ``None`` if the fit failed).
    """
    if server_kwargs is None:
        server_kwargs = {}

    resolved_protocol = protocol_name(potential_type)

    if temperature_high is None:
        temperature_high = DEFAULT_MELT_TEMPERATURES.get(resolved_protocol, 5000.0)
    if cooling_rate is None:
        cooling_rate = DEFAULT_COOLING_RATES.get(resolved_protocol, 1e12)

    mq = melt_quench_simulation(
        structure=structure,
        potential=potential,
        n_dump=n_dump,
        n_print_thermo=n_print_thermo,
        cooling_rate=int(cooling_rate),
        timestep=timestep,
        temperature_high=temperature_high,
        temperature_low=temperature_low,
        equilibration_steps=equilibration_steps,
        thermostat="nose_hoover",
        server_kwargs=server_kwargs,
        pre_equilibrate=pre_equilibrate,
        qsq=qsq,
    )

    # Extract only the data of the last stage of the melt-quench simulation to
    # compute selected summaries for the final output. "simulation_history" will
    # still contain the full trajectory of all stages at this point.
    last_stage = next((s for s in reversed(mq["result"]) if s is not None), {})

    try:
        fictive_temperature = fictive_temperature_from_melt_quench(mq["result"])
    except (ValueError, RuntimeError, KeyError) as exc:
        logger.warning("Fictive temperature fit failed: %s", exc)
        fictive_temperature = None

    return {
        "final_structure": mq["structure"],
        "mean_temperature": float(np.mean(last_stage["temperature"])),
        "simulation_steps": len(last_stage["steps"]),
        "temperature_trajectory": [float(t) for t in last_stage["temperature"]],
        "steps_trajectory": [int(s) for s in last_stage["steps"]],
        "simulation_history": mq["result"],
        "fictive_temperature": fictive_temperature,
        "timestep": timestep,
        "cooling_rate": int(cooling_rate),
        "temperature_high": temperature_high,
        "temperature_low": temperature_low,
        "n_dump": n_dump,
        "n_print_thermo": (n_dump if n_print_thermo is None else n_print_thermo),
    }

"""LAMMPS potential generation for oxide glass simulations.

Author: Achraf Atila (achraf.atila@bam.de)
"""

import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from amorphouspy.lammps.potentials._config import DsfConfig, EwaldConfig, InteractionConfig, PppmConfig, WolfConfig

from . import bjp_potential as bjp
from . import bmp_potential as bmp
from . import du_teter_potential as du_teter
from . import grace_potential as grace
from . import mace_potential as mace
from . import pmmcs_potential as pmmcs
from . import shik_potential as shik
from . import yang_potential as yang2026

if TYPE_CHECKING:
    from ase import Atoms

__all__ = ["DsfConfig", "EwaldConfig", "InteractionConfig", "PppmConfig", "WolfConfig"]

# A charge assignment of a potential: "set type 2 charge -1.2".
_SET_CHARGE = re.compile(r"^\s*set\s+type\s+(\d+)\s+charge\s+(\S+)")

# Preference order: pmmcs covers the most elements, shik adds B, bjp is most limited.
_CLASSICAL_PREFERENCE = (
    "pmmcs",
    "bmp-harmonic",
    "bmp-screened-harmonic",
    "shik",
    "bjp",
    "du_teter",
    "du_teter_dbx_generalized",
    "yang2026",
)
# The machine-learned potentials are never auto-selected (see select_potential); they are only used when chosen
# explicitly.
POTENTIAL_PREFERENCE = (*_CLASSICAL_PREFERENCE, "grace", "mace")

_POTENTIAL_MODULES = {
    "pmmcs": pmmcs,
    "bjp": bjp,
    "shik": shik,
    "du_teter": du_teter,
    "du_teter_dbx_generalized": du_teter,
    "bmp-harmonic": bmp,
    "bmp-screened-harmonic": bmp,
    "yang2026": yang2026,
    "grace": grace,
    "mace": mace,
}

# Machine-learned potentials: the only ones that take a model_path.
_ML_GENERATORS = {
    "grace": grace.generate_grace_potential,
    "mace": mace.generate_mace_potential,
}


def get_supported_elements(potential_type: str) -> set[str]:
    """Return the set of non-oxygen elements supported by *potential_type*.

    Args:
        potential_type: One of ``"pmmcs"``, ``"bjp"``, ``"shik"``, ``"du_teter"``, ``"bmp"``, or ``"yang2026"``.

    Returns:
        Set of element symbols.

    Raises:
        ValueError: If *potential_type* is not recognised.

    """
    mod = _POTENTIAL_MODULES.get(potential_type.lower())
    if mod is None:
        msg = f"Unsupported potential type: {potential_type}"
        raise ValueError(msg)
    return mod.supported_elements()


# Fallback minimum atoms-per-core used for potentials that do not declare their
# own ``MIN_ATOMS_PER_CORE`` (and for unknown potential names).
DEFAULT_MIN_ATOMS_PER_CORE = 500


def get_min_atoms_per_core(potential_type: str) -> int:
    """Return the minimum atoms-per-core for *potential_type*.

    Each potential module may declare a ``MIN_ATOMS_PER_CORE`` constant
    expressing the smallest number of atoms per MPI core that still keeps it at
    good (~80-90%) scaling efficiency. Potentials without one (and unrecognised
    names) emit a warning and fall back to :data:`DEFAULT_MIN_ATOMS_PER_CORE`.

    Args:
        potential_type: Potential identifier (e.g. ``"pmmcs"``, ``"shik"``).

    Returns:
        The minimum number of atoms per core.

    """
    mod = _POTENTIAL_MODULES.get(potential_type.lower())
    if mod is None:
        warnings.warn(
            f"Unknown potential {potential_type!r}; using default minimum atoms-per-core "
            f"of {DEFAULT_MIN_ATOMS_PER_CORE} for core selection.",
            stacklevel=2,
        )
        return DEFAULT_MIN_ATOMS_PER_CORE
    min_atoms_per_core = getattr(mod, "MIN_ATOMS_PER_CORE", None)
    if min_atoms_per_core is None:
        warnings.warn(
            f"Potential {potential_type!r} does not define MIN_ATOMS_PER_CORE; "
            f"using default of {DEFAULT_MIN_ATOMS_PER_CORE} for core selection.",
            stacklevel=2,
        )
        return DEFAULT_MIN_ATOMS_PER_CORE
    return min_atoms_per_core


def get_gpus_per_core(potential_type: str) -> int:
    """Return the GPUs per MPI rank *potential_type* runs with (0 for CPU potentials).

    Same meaning as ``gpus_per_core`` in executorlib resource dicts; GPU potential modules declare
    ``GPUS_PER_CORE``.
    """
    mod = _POTENTIAL_MODULES.get(potential_type.lower())
    return getattr(mod, "GPUS_PER_CORE", 0) if mod is not None else 0


def _is_compatible(name: str, elements: set[str]) -> bool:
    """Check whether *elements* are jointly supported by potential *name*.

    If the module exposes an ``is_compatible`` function it is used (this
    allows modules like BMP to enforce multi-element constraints such as
    the boron restriction).  Otherwise falls back to a simple subset
    check against ``supported_elements()``.
    """
    mod = _POTENTIAL_MODULES[name]
    checker = getattr(mod, "is_compatible", None)
    if checker is not None:
        return checker(elements)
    return elements <= mod.supported_elements()


def select_potential(elements: set[str]) -> str | None:
    """Choose the best potential that supports all *elements*.

    Potentials are tried in preference order: pmmcs → bmp → shik → bjp → du_teter → yang2026.
    When boron (B) is present, ``bmp-screened-harmonic`` is preferred over ``bmp-harmonic``
    because its three-body term explicitly covers B-O-B and B-O-Si interactions.
    ``grace`` and ``mace`` are never auto-selected: they need a model (and, for mace, a GPU build of
    LAMMPS) and are far more expensive, so they are only used when chosen explicitly.

    Args:
        elements: Element symbols required by the composition.

    Returns:
        The name of the best compatible classical potential, or ``None`` if none can
        handle the full element set.

    """
    preference = (
        ("pmmcs", "bmp-screened-harmonic", "bmp-harmonic", "shik", "bjp") if "B" in elements else _CLASSICAL_PREFERENCE
    )
    for name in preference:
        if _is_compatible(name, elements):
            return name
    return None


def compatible_potentials(elements: set[str]) -> list[str]:
    """Return all potentials that support *elements*, in preference order.

    Args:
        elements: Element symbols required by the composition.

    Returns:
        List of potential names (may be empty).

    """
    return [name for name in POTENTIAL_PREFERENCE if _is_compatible(name, elements)]


def generate_potential(  # noqa: PLR0911
    atoms_dict: dict,
    potential_type: str = "pmmcs",
    *,
    electrostatics: InteractionConfig | None = None,
    use_three_body: bool = False,
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate LAMMPS potential configuration for glass simulations.

    Args:
        atoms_dict: Structure dict from ``get_structure_dict()``.
        potential_type: One of ``"pmmcs"``, ``"bjp"``, ``"shik"``, ``"du_teter"``,
            ``"bmp-harmonic"``, ``"bmp-screened-harmonic"``, ``"yang2026"``, ``"grace"``, or ``"mace"``.
        electrostatics: Coulomb solver settings. Defaults to DSF with each
            potential's built-in cutoffs and damping parameter.
        use_three_body: For du_teter potential, include Stillinger-Weber three-body
            terms for O-P-O / P-O-P interactions (requires P in composition).
            No effect for other potentials.
        model_path: For the grace potential, an explicit path to an already-exported
            native GRACE-FS YAML file; None uses the default cache location. For the mace
            potential, a MACE model (``.model``) or an extracted symmetrix ``.json`` where LAMMPS
            runs; None uses ``$AMORPHOUSPY_MACE_MODEL`` there. Only valid for grace and mace.

    Returns:
        DataFrame with columns Name, Filename, Model, Species, Config.

    Raises:
        ValueError: If use_three_body is True for a non-du_teter potential, or if
            model_path is given for a potential other than grace or mace.

    Example:
        >>> potential = generate_potential(struct_dict, potential_type="shik")
        >>> potential = generate_potential(struct_dict, potential_type="bmp-harmonic")
        >>> potential = generate_potential(struct_dict, potential_type="bmp-screened-harmonic")
        >>> potential = generate_potential(struct_dict, potential_type="du_teter", use_three_body=True)
        >>> potential = generate_potential(struct_dict, potential_type="yang2026")
        >>> potential = generate_potential(struct_dict, potential_type="grace")
        >>> potential = generate_potential(struct_dict, potential_type="grace", model_path="/data/models/FS_model.yaml")
        >>> potential = generate_potential(struct_dict, potential_type="mace")

    """
    # Validate that use_three_body is only set for du_teter potentials
    if use_three_body and potential_type.lower() not in ("du_teter", "du_teter_dbx_generalized"):
        msg = f"use_three_body is only supported for du_teter potential, got '{potential_type}'"
        raise ValueError(msg)

    if model_path is not None and potential_type.lower() not in _ML_GENERATORS:
        msg = f"model_path is only supported for the grace and mace potentials, got '{potential_type}'"
        raise ValueError(msg)

    if potential_type.lower() == "pmmcs":
        return pmmcs.generate_pmmcs_potential(atoms_dict, electrostatics=electrostatics)
    if potential_type.lower() == "bjp":
        return bjp.generate_bjp_potential(atoms_dict, electrostatics=electrostatics)
    if potential_type.lower() == "shik":
        return shik.generate_shik_potential(atoms_dict, electrostatics=electrostatics)
    if potential_type.lower() in ("du_teter", "du_teter_dbx_generalized"):
        n4_model = "dbx_generalized" if potential_type.lower() == "du_teter_dbx_generalized" else "dbx"
        return du_teter.generate_du_teter_potential(atoms_dict, n4_model=n4_model, use_three_body=use_three_body)
    if potential_type.lower() in ("bmp-harmonic", "bmp-screened-harmonic"):
        variant = "harmonic" if potential_type.lower() == "bmp-harmonic" else "screened-harmonic"
        return bmp.generate_bmp_potential(atoms_dict, variant=variant, electrostatics=electrostatics)
    if potential_type.lower() == "yang2026":
        return yang2026.generate_yang2026_potential(atoms_dict, electrostatics=electrostatics)
    if potential_type.lower() in _ML_GENERATORS:
        return _ML_GENERATORS[potential_type.lower()](atoms_dict, model_path=model_path)
    msg = f"Unsupported potential type: {potential_type}"
    raise ValueError(msg)


def charges_from_potential(potential: pd.DataFrame, structure: "Atoms") -> np.ndarray:
    """Return the charge that a potential assigns to every atom of a structure.

    The potentials of :func:`generate_potential` set one fixed charge per atom type with lines
    ``set type N charge q`` in their ``Config``, and LAMMPS numbers the types in the order of ``Species``. This
    reads those lines back, so the charges are the ones the simulation uses, including a charge that depends on
    the composition such as the oxygen charge of SHIK.

    Args:
        potential: The potential DataFrame with the columns ``Species`` and ``Config``, e.g. from
            :func:`generate_potential`.
        structure: The structure whose atoms are to be charged.

    Returns:
        The charges in units of the elementary charge, shape ``(len(structure),)``, in the order of the atoms.

    Raises:
        ValueError: If the potential is empty, has no ``set type N charge q`` line, or does not define a charge
            for an element of the structure.

    Example:
        >>> potential = generate_potential(struct_dict, potential_type="pmmcs")
        >>> charges = charges_from_potential(potential, structure)

    """
    if potential.empty:
        msg = "No matching potential found for the given configuration."
        raise ValueError(msg)
    species = list(potential["Species"].iloc[0])
    by_type = {}
    for line in potential["Config"].iloc[0]:
        match = _SET_CHARGE.match(line)
        if match:
            by_type[int(match.group(1))] = float(match.group(2))
    if not by_type:
        msg = "The potential sets no charges (no 'set type N charge q' line in its Config); pass charges explicitly."
        raise ValueError(msg)
    by_element = {element: by_type[number] for number, element in enumerate(species, start=1) if number in by_type}
    symbols = structure.get_chemical_symbols()
    missing = sorted(set(symbols) - set(by_element))
    if missing:
        msg = f"The potential defines no charge for {', '.join(missing)}; its species are {species}."
        raise ValueError(msg)
    return np.array([by_element[symbol] for symbol in symbols], dtype=np.float64)

"""LAMMPS potential generation for MACE machine-learned potentials via symmetrix.

Runs MACE models (default: the MIT-licensed foundation model MACE-MP-0b3 medium) with the
``symmetrix/mace/foundation`` pair style of `symmetrix <https://github.com/wcwitt/symmetrix>`_,
a LAMMPS plugin with Kokkos (GPU) support. Like GRACE-FS it is opt-in: ``select_potential()``
never auto-selects it.

symmetrix runs models extracted to ``.json`` per set of elements (``symmetrix_extract_mace``).
The extraction runs where LAMMPS runs, not where the potential is generated: the ``Config``
references the model as ``<model>-<elements>.json`` relative to the run directory, and
:func:`prepare_run_directory` (called by the LAMMPS runner right before LAMMPS starts) extracts
it once per model and element set into a cache and links it into the run directory. The
potential is therefore portable between the machine that builds the workflow and the (GPU)
machine that runs it.

Environment variables (read at run time):

- ``AMORPHOUSPY_MACE_MODEL``: MACE model (``.model`` file) used when no ``model_path`` is given.
- ``AMORPHOUSPY_MACE_CACHE``: directory for extracted models (default ``<tmp>/amorphouspy-mace``,
  ``<tmp>`` = ``$TMPDIR`` or ``/tmp``). Extracted models are large (MACE-MP-0b3 medium: ~140 MB per
  element pair, 1.4 GB for four elements; extraction takes ~40 s on 32 cores), so keep the cache on
  fast local disk rather than a network home.
- ``AMORPHOUSPY_MACE_LAMMPS_COMMAND``: LAMMPS command; ``{cores}`` is replaced by the number
  of MPI ranks and ``{gpus}`` by the number of GPUs. Default: :data:`DEFAULT_LAMMPS_COMMAND`.

Like executorlib's resource dicts, ``server_kwargs`` count MPI ranks in ``cores`` and GPUs per rank in
``gpus_per_core`` (default :data:`GPUS_PER_CORE` for MACE).

Requires a LAMMPS build with symmetrix and Kokkos, and the ``symmetrix`` Python package (for
``symmetrix_extract_mace``). The conda-forge LAMMPS of the pixi environment has neither.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from ase.data import chemical_symbols

from amorphouspy.atoms.shared import get_element_types_dict

if TYPE_CHECKING:
    from collections.abc import Sequence

NAME = "MACE"
DEFAULT_MODEL_NAME = "mace-mp-0b3-medium"
MODEL_ENV = "AMORPHOUSPY_MACE_MODEL"
CACHE_ENV = "AMORPHOUSPY_MACE_CACHE"
COMMAND_ENV = "AMORPHOUSPY_MACE_LAMMPS_COMMAND"

DEFAULT_LAMMPS_COMMAND = "mpiexec -n {cores} lmp -k on g {gpus} -sf kk -pk kokkos newton on neigh half -in lmp.in"

# GPUs per MPI rank (executorlib's gpus_per_core): symmetrix runs one rank per GPU.
GPUS_PER_CORE = 1

_FP64_STYLE = "symmetrix/mace/foundation"
PAIR_STYLES = {
    "float64": _FP64_STYLE,
    "float32": f"{_FP64_STYLE}/float32",
    # fp16 tensor-core GEMMs with one scale per GEMM over the whole system (GPU only)
    "float32-mixed": f"{_FP64_STYLE}/float32-mixed",
}
# Precision of MD runs with precision="auto"
AUTO_MD_PRECISION = "float32"
_AUTO_MARKER = f"# precision auto: {AUTO_MD_PRECISION} for MD, float64 for minimization and static runs\n"

# One MPI rank per GPU. A single GPU is saturated from ~2000 atoms on (A100/H100, flat throughput
# per atom up to 10k atoms), so automatic core selection keeps MACE on one GPU; request more
# explicitly for very large systems.
MIN_ATOMS_PER_CORE = 1_000_000


def supported_elements() -> set[str]:
    """Return the elements covered by MPtrj, the training set of MACE-MP-0.

    MPtrj covers Z=1-83 (H-Bi) plus Z=89-94 (Ac-Pu), 89 elements. Models other than MACE-MP-0
    may cover fewer; extraction then fails for the missing elements.
    """
    return set(chemical_symbols[1:84]) | set(chemical_symbols[89:95])


def model_file_name(model_path: str | Path | None, species: Sequence[str]) -> str:
    """Return the name of the extracted model file for *model_path* and *species*.

    Args:
        model_path: MACE model the file is extracted from (None: the default model).
        species: Elements in LAMMPS type order.

    Returns:
        File name ``<model>-<elements>.json`` (elements sorted, as extracted).

    """
    stem = Path(model_path).stem if model_path is not None else DEFAULT_MODEL_NAME
    return f"{stem}-{'-'.join(sorted(species))}.json"


def generate_mace_potential(
    atoms_dict: dict,
    *,
    model_path: str | Path | None = None,
    precision: str = "auto",
) -> pd.DataFrame:
    """Generate a LAMMPS ``pair_style symmetrix/mace/foundation`` configuration.

    Args:
        atoms_dict: Structure dict from ``get_structure_dict()``.
        model_path: MACE model (``.model``) to extract at run time, or an already extracted
            symmetrix ``.json`` covering all elements. Must exist where LAMMPS runs. None uses
            ``$AMORPHOUSPY_MACE_MODEL`` at run time.
        precision: ``"auto"`` (float32 for MD, float64 for minimization and static runs, as
            recommended for MACE), ``"float64"``, ``"float32"`` (about 2x faster on GPUs), or
            ``"float32-mixed"`` (GPU only, about 1.3x faster than float32: fp16 tensor-core GEMMs
            scaled over the whole system, so one extremely close contact degrades all forces).

    Returns:
        Single-row DataFrame with LAMMPS config lines in the ``Config`` column.

    Raises:
        ValueError: If *precision* is not ``"auto"``, ``"float64"``, ``"float32"`` or ``"float32-mixed"``.

    Example:
        >>> mace_pot = generate_mace_potential(struct_dict)
        >>> mace_pot = generate_mace_potential(struct_dict, model_path="/models/mace-mp-0b3-medium.model")

    """
    if precision != "auto" and precision not in PAIR_STYLES:
        msg = f"precision must be 'auto' or one of {', '.join(map(repr, PAIR_STYLES))}, got '{precision}'"
        raise ValueError(msg)

    types = get_element_types_dict(atoms_dict["atoms"])
    species = list(types.keys())

    if model_path is not None and Path(model_path).suffix == ".json":
        model_file = str(Path(model_path).expanduser().resolve())
        source = model_file
    else:
        model_file = model_file_name(model_path, species)
        source = str(Path(model_path).expanduser().resolve()) if model_path is not None else ""

    # "auto" is written as the MD style; for_calc_mode() switches other runs to float64.
    pair_style = PAIR_STYLES[AUTO_MD_PRECISION if precision == "auto" else precision]
    lines = [
        "# MACE machine-learned potential via symmetrix\n",
        "# https://github.com/wcwitt/symmetrix\n",
        "\n",
        # symmetrix needs an atom map, which LAMMPS only accepts before read_data. lammpsparser
        # writes the potential's units line in place of its own, i.e. before read_data.
        "units metal\natom_modify map yes\n",
        "dimension 3\n",
        "atom_style atomic\n\n",
    ]

    lines.append("### Group Definitions ###\n")
    lines.extend(f"group {elem} type {types[elem]}\n" for elem in species)

    lines.append("\n### MACE Potential ###\n")
    if precision == "auto":
        lines.append(_AUTO_MARKER)
    lines.append(f"pair_style {pair_style}\n")
    lines.append(f'pair_coeff * * "{model_file}" {" ".join(species)}\n')

    lines.append("\nthermo_style custom step temp pe etotal pxx pxy pxz pyy pyz pzz vol\n")
    lines.append("thermo_modify flush no\n")
    lines.append("thermo 100\n")

    return pd.DataFrame(
        {
            "Name": [NAME],
            "Filename": [[model_file]],
            "Model": [source],
            "Species": [species],
            "Config": [lines],
        }
    )


def is_mace(potential: object) -> bool:
    """Return True if *potential* is a DataFrame from :func:`generate_mace_potential`."""
    return isinstance(potential, pd.DataFrame) and not potential.empty and potential["Name"].iloc[0] == NAME


def for_calc_mode(potential: pd.DataFrame, calc_mode: str) -> pd.DataFrame:
    """Return *potential* with the precision for *calc_mode* (``"md"``, ``"minimize"``, ``"static"``).

    Only potentials generated with ``precision="auto"`` change: minimization and static runs get
    the float64 pair style, MD keeps the ``AUTO_MD_PRECISION`` style.
    """
    config = potential["Config"].iloc[0]
    if calc_mode == "md" or _AUTO_MARKER not in config:
        return potential
    md_line = f"pair_style {PAIR_STYLES[AUTO_MD_PRECISION]}\n"
    fp64 = [f"pair_style {_FP64_STYLE}\n" if line == md_line else line for line in config]
    return potential.iloc[:1].assign(Config=[fp64])


def lammps_command(cores: int = 1, gpus_per_core: int = GPUS_PER_CORE) -> str:
    """Return the LAMMPS command for a MACE run on *cores* MPI ranks with *gpus_per_core* GPUs each."""
    return os.environ.get(COMMAND_ENV, DEFAULT_LAMMPS_COMMAND).format(cores=cores, gpus=cores * gpus_per_core)


def _cache_directory() -> Path:
    if os.environ.get(CACHE_ENV):
        return Path(os.environ[CACHE_ENV])
    return Path(tempfile.gettempdir()) / "amorphouspy-mace"


def _resolve_source(source: str) -> Path:
    if not source:
        if not os.environ.get(MODEL_ENV):
            msg = (
                f"No MACE model given: pass model_path= to generate_potential() or set ${MODEL_ENV} "
                "to a MACE model (.model) where LAMMPS runs."
            )
            raise FileNotFoundError(msg)
        source = os.environ[MODEL_ENV]
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        msg = f"MACE model not found: {path}"
        raise FileNotFoundError(msg)
    return path


def extract_model(source: str | Path, species: Sequence[str]) -> Path:
    """Extract *species* from the MACE model *source* with ``symmetrix_extract_mace`` (cached).

    The cache key includes the model's path, size and modification time. Concurrent runs may
    extract the same model; the file is replaced atomically.

    Args:
        source: MACE model file (``.model``).
        species: Elements to extract.

    Returns:
        Path of the extracted ``.json`` in the cache directory.

    Raises:
        RuntimeError: If the extraction fails.

    """
    source = Path(source)
    stat = source.stat()
    key = hashlib.sha256(f"{source}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    target = _cache_directory() / key / model_file_name(source, species)
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".json.tmp")
    os.close(fd)
    command = ["symmetrix_extract_mace", "-m", str(source), "-s", *sorted(species), "-o", tmp]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
        Path(tmp).replace(target)
    except (OSError, subprocess.CalledProcessError) as exc:
        Path(tmp).unlink(missing_ok=True)
        output = getattr(exc, "stderr", "") or ""
        msg = f"MACE model extraction failed: {' '.join(command)}\n{output[-2000:]}"
        raise RuntimeError(msg) from exc
    return target


def prepare_run_directory(potential: pd.DataFrame, working_directory: str | Path) -> None:
    """Provide the extracted model of a MACE *potential* in *working_directory*.

    Called by the LAMMPS runner before LAMMPS starts. Does nothing if the potential references
    an already extracted ``.json`` by absolute path.

    Args:
        potential: DataFrame from :func:`generate_mace_potential`.
        working_directory: Directory LAMMPS runs in.

    """
    model_file = potential["Filename"].iloc[0][0]
    if Path(model_file).is_absolute():
        return
    extracted = extract_model(_resolve_source(potential["Model"].iloc[0]), potential["Species"].iloc[0])
    link = Path(working_directory) / model_file
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(extracted)

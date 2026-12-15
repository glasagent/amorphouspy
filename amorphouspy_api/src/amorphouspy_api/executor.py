"""Job submission utilities for amorphouspy API.

This module provides utilities for selecting and configuring executorlib executors
(TestClusterExecutor for local or SlurmClusterExecutor for SLURM).

Both executors use wait=False to allow non-blocking exit from the context manager,
enabling the API to check job status without blocking.

Configure via environment variables:
    EXECUTOR_TYPE: "test" (default), "slurm", "flux", or "single"
    LAMMPS_MAX_CORES: Maximum number of MPI cores available for a single LAMMPS
        simulation (e.g. the cores on a node or the per-job limit in the SLURM
        queue). The actual core count is scaled down from this maximum when the
        workload is too small to use it efficiently (see ``compute_lammps_cores``).
        Defaults to 4.
    SLURM_PARTITION: SLURM partition name (optional, slurm only)
    SLURM_LAMMPS_PARTITIONS: JSON object mapping potentials to the partition of their LAMMPS
        steps, overriding SLURM_PARTITION, e.g. ``{"mace": "azure:gpu-a100"}`` (optional, slurm
        only). The submission template sees it as ``partition`` and can route these steps elsewhere,
        e.g. to GPU nodes or a cloud. ``"*"`` sets a default for all potentials.
    SLURM_RUN_TIME_MAX: Max run time per job in seconds (optional, slurm only)
    SLURM_MEMORY_MAX: Max memory per job in GB (optional, slurm only)

For advanced SLURM customization, place a Jinja2 submission template at
``<AMORPHOUSPY_PROJECTS>/submission_template.sh``. If present, it is
automatically used for all SLURM job submissions.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import executorlib
from executorlib import get_future_from_cache  # noqa: F401 — re-exported
from executorlib.api import TestClusterExecutor

from amorphouspy_api.config import PROJECTS_FOLDER

logger = logging.getLogger(__name__)


def get_max_cores() -> int:
    """Return the system-wide maximum number of cores for a LAMMPS simulation.

    Read from ``LAMMPS_MAX_CORES``, defaulting to 4. Always at least 1.
    """
    return max(1, int(os.environ.get("LAMMPS_MAX_CORES", "4")))


def compute_lammps_cores(potential: str, n_atoms: int, cores: int | None = None) -> int:
    """Pick the number of MPI cores for a LAMMPS run.

    When *cores* is given it is honoured directly (clamped to at least 1); a
    warning is logged if it exceeds the system maximum. Otherwise the system
    maximum (:func:`get_max_cores`) is used unless that would push the workload
    below the potential's minimum atoms-per-core, in which case the core count
    is scaled down to preserve scaling efficiency. The result is always at
    least 1.

    Args:
        potential: Potential identifier (e.g. ``"pmmcs"``, ``"shik"``).
        n_atoms: Number of atoms in the simulation cell.
        cores: Explicit job-level core count override. ``None`` means
            auto-select.

    Returns:
        The chosen core count.
    """
    if cores is not None:
        chosen = max(1, cores)
        max_cores = get_max_cores()
        if chosen > max_cores:
            logger.warning(
                "Requested cores=%d exceeds LAMMPS_MAX_CORES=%d; using %d anyway.",
                chosen,
                max_cores,
                chosen,
            )
        return chosen

    from amorphouspy.lammps.potentials.potential import get_min_atoms_per_core

    max_cores = get_max_cores()
    min_atoms_per_core = get_min_atoms_per_core(potential)
    # floor keeps the realised atoms/core at or above the minimum.
    efficient_cores = max(1, n_atoms // min_atoms_per_core)
    return min(max_cores, efficient_cores)


def get_executor_class() -> type:
    """Get the appropriate executor class based on environment.

    Note: the executor classes behave differently with respect to cache and `wait`ing:
    - Only the SlurmClusterExecutor and the FluxClusterExecutor support cache and `wait`ing as expected
    - SingleNodeExecutor: uses socket-based communication, so cache is created only once results are computed
      and calling `get_future_from_cache` earlier results in `FileNotFoundError`.
      Executor will wait for futures to be done when exiting the executor context.
    - TestClusterExecutor: uses Python's `subprocess` module which does not provide task dependency management.
      When chaining futures, the next future is thus submitted only once the previous one is completed

    Returns:
        BaseExecutor subclass based on environment.
    """
    executor_type = os.environ.get("EXECUTOR_TYPE", "test").lower()

    executor_classes = {
        "slurm": executorlib.SlurmClusterExecutor,
        "flux": executorlib.FluxClusterExecutor,
        "single": executorlib.SingleNodeExecutor,
        "test": TestClusterExecutor,
    }

    if executor_type not in executor_classes:
        msg = f"Unknown EXECUTOR_TYPE '{executor_type}'. Valid options are: {list(executor_classes.keys())}"
        raise ValueError(msg)

    return executor_classes[executor_type]


def _is_slurm() -> bool:
    """Return True when the executor is configured for SLURM."""
    return os.environ.get("EXECUTOR_TYPE", "test").lower() == "slurm"


NEVER_SATISFIED = "DependencyNeverSatisfied"


def queued_jobs() -> dict[int, str] | None:
    """Return the Slurm jobs that are still queued, mapped to their pending reason.

    Without ``kill_invalid_depend``, Slurm keeps a job whose dependency failed
    pending forever with reason ``DependencyNeverSatisfied``; pysqa reports it as
    "pending", so executorlib waits for it instead of resubmitting.

    Returns:
        ``{job_id: reason}``, or ``None`` when ``squeue`` is unavailable or fails,
        so callers can skip any clean-up rather than mistake every job for ended.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["squeue", "--noheader", "--format=%A %r"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        logger.warning("squeue failed; not checking for ended queue jobs", exc_info=True)
        return None
    jobs: dict[int, str] = {}
    for line in out.splitlines():
        job_id, _, reason = line.strip().partition(" ")
        if job_id.isdigit():
            jobs[int(job_id)] = reason.strip()
    return jobs


def active_queue_ids(jobs: dict[int, str]) -> set[int]:
    """Ids of the queued jobs from :func:`queued_jobs` that can still run."""
    return {job_id for job_id, reason in jobs.items() if reason != NEVER_SATISFIED}


def pending_queue_id(input_file: Path) -> int | None:
    """Return the queue id recorded in an executorlib ``_i.h5`` of a step that has no output yet."""
    from executorlib.standalone.hdf import get_queue_id

    if input_file.with_name(input_file.name.removesuffix("_i.h5") + "_o.h5").exists():
        return None
    try:
        queue_id = get_queue_id(file_name=str(input_file))
    except Exception:
        logger.debug("Could not read queue id from %s", input_file.name)
        return None
    return None if queue_id is None else int(queue_id)


def ended_queue_id(input_file: Path, active: set[int]) -> int | None:
    """Return the queue id of an executorlib ``_i.h5`` whose job ended without output.

    Nothing polls a step after the API's executor has shut down, so a step whose
    job was cancelled, timed out or crashed before writing output would stay
    "running" forever.

    Args:
        input_file: The step's ``<key>_i.h5``.
        active: Ids from :func:`active_queue_ids`.

    Returns:
        The ended job's id, or ``None`` if the step has output, has no recorded
        job, or its job can still run.
    """
    queue_id = pending_queue_id(input_file)
    if queue_id is None or queue_id in active:
        return None
    return queue_id


def fail_step(input_file: Path, queue_id: int) -> str:
    """Cancel a dead step's queue job and store the failure as the step's output.

    The error is written to ``<key>_o.h5`` the way executorlib stores a failed
    submission, so the step is reported failed and only ``rerun=failed`` (which
    removes failed outputs) resubmits it; executorlib would otherwise resubmit it
    on any later submission of the same job.

    Returns:
        The error message.
    """
    import subprocess

    from executorlib.standalone.hdf import dump

    message = (
        f"Queue job {queue_id} ended without producing output (cancelled, timed out or crashed); "
        "resubmit with rerun=failed."
    )
    # A no-op for ended jobs; removes jobs pending forever on a failed dependency.
    subprocess.run(["scancel", str(queue_id)], capture_output=True, check=False)  # noqa: S603, S607
    dump(file_name=str(input_file), data_dict={"error": RuntimeError(message)})
    input_file.rename(input_file.with_name(input_file.name.removesuffix("_i.h5") + "_o.h5"))
    return message


def get_base_resource_dict() -> dict[str, Any]:
    """Get base resource dictionary shared by all steps.

    SLURM-specific keys (partition, time limits, submission template) are
    only included when ``EXECUTOR_TYPE=slurm``.
    """
    resource_dict: dict[str, Any] = {}
    if not _is_slurm():
        return resource_dict
    if os.environ.get("SLURM_PARTITION"):
        resource_dict["partition"] = os.environ["SLURM_PARTITION"]
    if os.environ.get("SLURM_RUN_TIME_MAX"):
        resource_dict["run_time_limit"] = int(os.environ["SLURM_RUN_TIME_MAX"])
    if os.environ.get("SLURM_MEMORY_MAX"):
        resource_dict["memory_max"] = int(os.environ["SLURM_MEMORY_MAX"])
    template_path = PROJECTS_FOLDER / "submission_template.sh"
    if template_path.is_file():
        resource_dict["submission_template"] = template_path.read_text()
    return resource_dict


def get_lammps_resource_dict(potential: str, n_atoms: int, cores: int | None = None) -> dict[str, Any]:
    """Get resource dictionary for LAMMPS simulations.

    On SLURM, uses ``threads_per_core`` so that executorlib runs a **single**
    Python process while SBATCH still allocates enough CPUs for LAMMPS's
    internal ``mpiexec -n <cores>``.  On other executors the dict is empty
    (LAMMPS core count is handled via ``get_lammps_server_kwargs`` instead).

    GPU potentials also get ``gpus_per_core``.  Here it has executorlib's meaning:
    GPUs per Python worker (``cores``, which is 1), so it holds the step's **total**
    GPU count, i.e. LAMMPS ranks x GPUs per rank.  (In ``server_kwargs`` the same key
    means GPUs per MPI rank, see :func:`get_lammps_server_kwargs`.)  executorlib's
    pysqa spawner drops this key before rendering the submission template, so it does
    not change the Slurm request; it is kept in the cached task so GPU
    hours can be reported.

    Args:
        potential: Potential identifier used to pick the minimum atoms-per-core.
        n_atoms: Number of atoms in the simulation cell.
        cores: Explicit job-level core count override (``None`` = auto-select).

    Returns:
        Dictionary with LAMMPS-specific resource settings.
    """
    from amorphouspy.lammps.potentials.potential import get_gpus_per_core

    base = get_base_resource_dict()
    if _is_slurm():
        ranks = compute_lammps_cores(potential, n_atoms, cores)
        base["threads_per_core"] = ranks
        gpus_per_rank = get_gpus_per_core(potential)
        if gpus_per_rank:
            base["gpus_per_core"] = ranks * gpus_per_rank
        partitions = json.loads(os.environ.get("SLURM_LAMMPS_PARTITIONS", "{}"))
        partition = partitions.get(potential, partitions.get("*"))
        if partition:
            base["partition"] = partition
    return base


def get_lammps_server_kwargs(potential: str, n_atoms: int, cores: int | None = None) -> dict[str, int]:
    """Get the ``server_kwargs`` for amorphouspy LAMMPS functions.

    Returns ``{"cores": N}`` as expected by
    :func:`amorphouspy.lammps.runner.get_lammps_command`, where ``N`` (MPI ranks) is
    chosen by :func:`compute_lammps_cores` from the explicit *cores* override
    or, when ``None``, the system maximum and the potential's minimum
    atoms-per-core. GPU potentials also get ``gpus_per_core``, meaning GPUs **per MPI
    rank** (total GPUs = ``cores`` x ``gpus_per_core``), see
    :func:`amorphouspy.lammps.runner.get_lammps_command`.  Note that in
    :func:`get_lammps_resource_dict` the same key holds the step's total GPU count.
    """
    from amorphouspy.lammps.potentials.potential import get_gpus_per_core

    server_kwargs = {"cores": compute_lammps_cores(potential, n_atoms, cores)}
    gpus_per_core = get_gpus_per_core(potential)
    if gpus_per_core:
        server_kwargs["gpus_per_core"] = gpus_per_core
    return server_kwargs


def get_executor(cache_directory: Path) -> executorlib.BaseExecutor:
    """Create a fresh executor instance.

    Args:
        cache_directory: Directory for executor disk cache.

    Returns:
        The executor instance.
    """
    # Create new executor each time to properly detect cached results
    executor_class = get_executor_class()

    logger.info(
        "Creating executor: %s with cache_directory=%s",
        executor_class.__name__,
        cache_directory,
    )

    return executor_class(cache_directory=cache_directory)

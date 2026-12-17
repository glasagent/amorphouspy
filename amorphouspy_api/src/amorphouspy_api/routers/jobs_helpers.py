"""Helpers for the jobs router — hashing, progress tracking, executor interaction."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from amorphouspy.fabrication import element_counts_from_formula_units, normalize
from ase.data import chemical_symbols

from amorphouspy_api.config import MELTQUENCH_PROJECT_DIR
from amorphouspy_api.database import get_job_store
from amorphouspy_api.executor import ended_queue_id, fail_step, get_executor, get_future_from_cache
from amorphouspy_api.models import (
    JobProgress,
    JobSubmission,
    MeltQuenchTrajectoryStorageMode,
    StepStatus,
)
from amorphouspy_api.pipeline import ANALYSIS_NAMES, BASE_STEPS, REGISTRY, submit_pipeline

if TYPE_CHECKING:
    from amorphouspy_api.database import Job

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _job_hash(submission: JobSubmission, normalized_comp: str) -> str:
    """Deterministic hash from (normalised composition + potential + sim params + analyses)."""
    analyses_dump = [a.model_dump() for a in submission.analyses]
    electrostatics_dump = submission.electrostatics.model_dump() if submission.electrostatics else None
    potential_config_dump = submission.potential_config.model_dump()
    # ``cores`` is a performance setting that does not affect the physical
    # result, so it is excluded to keep the cache key stable across core counts.
    simulation_dump = submission.simulation.model_dump()
    simulation_dump.pop("cores", None)
    # Quench settings added later are only part of the key when they differ from
    # the defaults, so requests from before they existed keep their cache key.
    if simulation_dump.get("quench_mode") == "linear":
        simulation_dump.pop("quench_mode")
        simulation_dump.pop("qsq_temperature_start", None)
    payload = json.dumps(
        {
            "composition": normalized_comp,
            "potential": submission.potential,
            "potential_config": potential_config_dump,
            "simulation": simulation_dump,
            "analyses": analyses_dump,
            "electrostatics": electrostatics_dump,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def composition_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """Euclidean distance between two compositions in elemental atom-fraction space.

    Each dict maps element symbols to atom fractions (values summing to 1).
    Missing elements are treated as 0.
    """
    all_elements = set(a) | set(b)
    return sum((a.get(el, 0.0) - b.get(el, 0.0)) ** 2 for el in all_elements) ** 0.5


# Number of elements in the periodic table (index 0 unused, 1..118 = H..Og).
N_ELEMENTS = len(chemical_symbols)  # 119 (index 0 is dummy '')


def _elem_dict_to_vector(d: dict[str, float]) -> list[float]:
    """Convert a sparse {symbol: fraction} dict to a fixed-length list[float]."""
    vec = [0.0] * N_ELEMENTS
    for el, val in d.items():
        vec[chemical_symbols.index(el)] = val
    return vec


def _vector_to_elem_dict(vec: list[float]) -> dict[str, float]:
    """Convert a fixed-length vector back to a sparse dict (non-zero entries only)."""
    return {chemical_symbols[i]: v for i, v in enumerate(vec) if v != 0.0}


def oxide_to_elemental_vector(oxide_comp: dict[str, float]) -> np.ndarray:
    """Convert oxide mol-% composition to a fixed-length numpy vector."""
    fracs = oxide_to_elemental_fractions(oxide_comp)
    vec = np.zeros(N_ELEMENTS)
    for el, val in fracs.items():
        vec[chemical_symbols.index(el)] = val
    return vec


def _filter_candidates(
    rows: list,
    exclude_ids: set[str],
) -> list[tuple[str, list, str, str, dict | None, datetime | None]]:
    """Filter rows from list_completed_vectors, dropping excluded/empty entries."""
    return [
        (job_id, evec, comp, potential, req_data, completed_at)
        for job_id, evec, comp, potential, req_data, completed_at in rows
        if job_id not in exclude_ids and evec is not None
    ]


def find_close_matches(
    query_vec: np.ndarray,
    rows: list,
    *,
    exclude_ids: set[str],
    threshold: float,
    max_results: int,
) -> list[tuple[float, str, str, str, dict | None, datetime | None]]:
    """Vectorised close-match search using numpy.

    Args:
        query_vec: Fixed-length (N_ELEMENTS,) numpy array for the query composition.
        rows: Output of ``store.list_completed_vectors()``.
        exclude_ids: Job IDs to skip (already matched exactly).
        threshold: Maximum Euclidean distance to include.
        max_results: Cap on returned matches.

    Returns:
        List of ``(distance, job_id, composition, potential, request_data, completed_at)``
        sorted by ascending distance.
    """
    candidates = _filter_candidates(rows, exclude_ids)
    if not candidates:
        return []

    # Stack pre-aligned vectors directly — no element-index building needed
    mat = np.array([evec for _, evec, *_ in candidates])
    distances = np.linalg.norm(mat - query_vec, axis=1)

    # Filter by threshold and pick top-k
    idxs = np.where(distances <= threshold)[0]
    if len(idxs) == 0:
        return []
    if len(idxs) > max_results:
        top_k = np.argpartition(distances[idxs], max_results)[:max_results]
        idxs = idxs[top_k]
    idxs = idxs[np.argsort(distances[idxs])]

    return [
        (
            float(distances[idx]),
            candidates[idx][0],  # job_id
            candidates[idx][2],  # composition
            candidates[idx][3],  # potential
            candidates[idx][4],  # request_data
            candidates[idx][5],  # completed_at
        )
        for idx in idxs
    ]


def oxide_to_elemental_fractions(oxide_comp: dict[str, float]) -> dict[str, float]:
    """Convert an oxide mol-% composition to normalised elemental atom fractions.

    Reuses :func:`~amorphouspy.structure.element_counts_from_formula_units`
    (which accepts float "formula units" at runtime) and
    :func:`~amorphouspy.structure.normalize`.

    Example:
    -------
    >>> oxide_to_elemental_fractions({"SiO2": 100})
    {'Si': 0.333..., 'O': 0.666...}
    """
    mol_frac = normalize(oxide_comp)
    raw_counts = element_counts_from_formula_units(mol_frac)
    return normalize(raw_counts)


def elemental_fractions_from_job(job: Job) -> dict[str, float] | None:
    """Extract normalised elemental atom fractions from a completed job.

    Prefers the actual structure (atomic numbers) stored in
    ``result_data["melt_quench"]["final_structure"]``; falls back to the
    requested oxide composition.
    """
    result = job.result_data or {}
    mq = result.get("melt_quench", {})
    struct = mq.get("final_structure")

    atomic_numbers = _extract_atomic_numbers(struct)
    if atomic_numbers is not None:
        counts = Counter(chemical_symbols[z] for z in atomic_numbers)
        return normalize(dict(counts))

    # Fallback: derive from the stored oxide composition
    stored_comp = mq.get("composition")
    if stored_comp and isinstance(stored_comp, dict):
        return oxide_to_elemental_fractions(stored_comp)

    # Last resort: derive from the canonical composition on the job record
    from amorphouspy_api.models import Composition

    return oxide_to_elemental_fractions(Composition.from_canonical(job.composition).root)


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _progress_from_dict(d: dict | None) -> JobProgress:
    """Convert a flat progress dict (from DB) into a JobProgress model."""
    if d is None:
        return JobProgress()
    base: dict[str, StepStatus] = {}
    analyses: dict[str, StepStatus] = {}
    for k, v in d.items():
        sv = StepStatus(v) if v is not None else StepStatus.PENDING
        if k in BASE_STEPS:
            base[k] = sv
        else:
            analyses[k] = sv
    return JobProgress(**base, analyses=analyses)


def _analyses_list(job: Job) -> list[str]:
    """Extract the list of requested analysis type names from a stored job.

    Derived from the lightweight ``progress`` column (whose keys are the
    pipeline steps) rather than the heavy ``request_data`` JSON blob, so
    search queries can avoid reading large overflow pages per row.
    """
    progress = job.progress or {}
    return [k for k in progress if k not in BASE_STEPS]


def _initial_progress(submission: JobSubmission) -> dict[str, str]:
    """Build the initial progress dict based on requested analyses."""
    progress: dict[str, str] = {
        "structure_generation": "pending",
        "melt_quench": "pending",
    }
    for a in submission.analyses:
        progress[a.type] = "pending"
    return progress


# ---------------------------------------------------------------------------
# Executor interaction
# ---------------------------------------------------------------------------


def _resolve_future(future, job_id: str) -> dict:
    """Extract state from an executorlib future."""
    if not future.done():
        return {"status": "running"}
    exc = future.exception()
    if exc is not None:
        logger.error("Job %s failed: %s", job_id, exc)
        return {"status": "failed", "error": str(exc)}
    return {"status": "completed", "result": future.result()}


def _submit_to_executor(
    submission: JobSubmission,
    job_id: str,
    request_hash: str,
) -> dict:
    """Submit the full pipeline to executorlib and return resolved status dict."""
    exe = get_executor(cache_directory=MELTQUENCH_PROJECT_DIR)
    future = submit_pipeline(exe, submission, cache_key=request_hash)
    resolved = _resolve_future(future, job_id)
    exe.shutdown(wait=False, cancel_futures=False)
    return resolved


def _update_from_resolved(
    job_id: str,
    resolved: dict,
    submission: JobSubmission | None = None,
    request_hash: str | None = None,
    *,
    expected_status: str | None = None,
) -> None:
    """Persist pipeline outcome into the job store.

    *expected_status* is forwarded to :meth:`JobStore.update_job` to make the
    write a compare-and-swap on the job status.
    """
    store = get_job_store()
    status = resolved["status"]

    # Build the expected step list
    all_steps = list(BASE_STEPS)
    if submission:
        all_steps.extend(a.type for a in submission.analyses if a.type in ANALYSIS_NAMES)

    if status == "completed":
        result = resolved["result"]
        progress = dict.fromkeys(all_steps, "completed")
        trajectory_storage_mode = _resolve_melt_quench_trajectory_storage_mode(submission)

        # Compute elemental atom-fraction vector from the result
        from amorphouspy_api.database import Job as _Job

        _tmp = _Job(result_data=result, composition=submission.composition.canonical if submission else "")
        evec_dict = elemental_fractions_from_job(_tmp)
        evec = _elem_dict_to_vector(evec_dict) if evec_dict else None

        store.update_job(
            job_id,
            trajectory_storage_mode=trajectory_storage_mode,
            status="completed",
            progress=progress,
            result_data=result,
            elemental_vector=evec,
            completed_at=datetime.now(UTC),
            expected_status=expected_status,
        )
    elif status == "failed":
        progress, errors = _attribute_failure(job_id, request_hash, all_steps, resolved.get("error", "unknown error"))
        store.update_job(
            job_id,
            status="failed",
            progress=progress,
            errors=errors,
            expected_status=expected_status,
        )
    else:
        progress = dict.fromkeys(all_steps, "pending")
        progress["structure_generation"] = "running"
        store.update_job(job_id, status="running", progress=progress, expected_status=expected_status)


def _probe_single_step(
    cache_dir: str, cache_key: str, step_name: str, job_id: str
) -> tuple[str, dict | None, str | None]:
    """Probe a single step's cache and return (status, result_or_None, error_or_None)."""
    step_key = f"{cache_key}_{step_name}"
    try:
        step_future = get_future_from_cache(cache_directory=cache_dir, cache_key=step_key)
        resolved = _resolve_future(step_future, job_id)
        status = resolved["status"]
        result = resolved.get("result") if status == "completed" else None
        error = resolved.get("error") if status == "failed" else None
        return status, result, error
    except FileNotFoundError:
        return "pending", None, None
    except Exception as exc:
        logger.exception("Job %s step %s failed (cached error)", job_id, step_name)
        return "failed", None, str(exc)


def _probe_step_caches(
    job_id: str,
    request_hash: str,
    all_steps: list[str],
    existing_results: dict[str, object] | None = None,
    active_queue_ids: set[int] | None = None,
) -> tuple[dict[str, str], dict[str, object], bool, dict[str, str]]:
    """Probe per-step caches and return (progress, partial_results, has_failure, errors).

    With *active_queue_ids* (the Slurm jobs that can still run), a step that looks
    running but whose queue job has ended without output is failed in the cache
    (see :func:`~amorphouspy_api.executor.fail_step`) instead of running forever.
    """
    cache_dir = str(MELTQUENCH_PROJECT_DIR)
    progress: dict[str, str] = {}
    partial_results: dict[str, object] = dict(existing_results or {})
    has_failure = False
    errors: dict[str, str] = {}
    # executorlib creates every future up front, so a step can report "running"
    # before its dependency has finished. Mask that as "pending": a step is only
    # really running once the step it depends on (``StepSpec.depends_on``) has
    # completed. ``all_steps`` is in execution order, so each dependency has
    # already been probed by the time we reach the step that needs it.
    for step_name in all_steps:
        status, result, error = _probe_single_step(cache_dir, request_hash, step_name, job_id)
        if status == "running" and active_queue_ids is not None:
            input_file = MELTQUENCH_PROJECT_DIR / f"{request_hash}_{step_name}_i.h5"
            queue_id = ended_queue_id(input_file, active_queue_ids)
            if queue_id is not None:
                status, error = "failed", fail_step(input_file, queue_id)
        spec = REGISTRY.get(step_name)
        dependency = spec.depends_on if spec else None
        predecessor_done = dependency is None or progress.get(dependency) == "completed"
        if status == "running" and not predecessor_done:
            status = "pending"
        progress[step_name] = status
        if result is not None:
            partial_results.update(result)
        if status == "failed":
            has_failure = True
            if error:
                errors[step_name] = error
    return progress, partial_results, has_failure, errors


def _attribute_failure(
    job_id: str,
    request_hash: str | None,
    all_steps: list[str],
    fallback_error: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Determine per-step progress and errors for a failed pipeline.

    Probes each step's individual cache so the failure is attributed to the step
    that actually raised, instead of blanket-marking every step ``failed`` under a
    generic ``"pipeline"`` key. Falls back to that generic behaviour when the
    failing step cannot be localised (e.g. caches cleared or a merge-level error).
    """
    if request_hash:
        progress, _partial, has_failure, errors = _probe_step_caches(job_id, request_hash, all_steps)
        if has_failure:
            return progress, errors
    return dict.fromkeys(all_steps, "failed"), {"pipeline": fallback_error}


def _parse_submission(job: Job) -> JobSubmission | None:
    """Try to reconstruct a JobSubmission from stored request_data."""
    if not job.request_data:
        return None
    try:
        return JobSubmission(**job.request_data)
    except Exception:
        logger.exception("Could not parse request_data for job %s", job.job_id)
        return None


def refresh_job_from_cache(job: Job, active_queue_ids: set[int] | None = None) -> None:
    """Re-check executor cache for a running job and update DB if resolved.

    Called by the background reconciler only (see
    :mod:`amorphouspy_api.reconciler`); API read endpoints never write.
    Checks the merged result first (fast path). If that is not ready yet,
    probes each step's individual cache key for granular progress and only
    writes when the progress changed. All writes are a compare-and-swap on
    ``status == "running"``, so a job cancelled in the meantime is untouched.

    *active_queue_ids* (Slurm jobs that can still run, from
    :func:`~amorphouspy_api.executor.active_queue_ids`) lets steps whose queue
    job ended without output be marked failed; ``None`` skips that check.
    """
    cache_dir = str(MELTQUENCH_PROJECT_DIR)
    cache_key = job.request_hash

    # Fast path — final merged result available?
    try:
        future = get_future_from_cache(
            cache_directory=cache_dir,
            cache_key=cache_key,
        )
        resolved = _resolve_future(future, job.job_id)
        if resolved["status"] in ("completed", "failed"):
            submission = _parse_submission(job)
            _update_from_resolved(job.job_id, resolved, submission, job.request_hash, expected_status="running")
            return
    except FileNotFoundError:
        pass
    except Exception as exc:
        # get_future_from_cache raises stored errors directly; treat as failed.
        logger.exception("Job %s failed (cached error)", job.job_id)
        submission = _parse_submission(job)
        resolved = {"status": "failed", "error": str(exc)}
        _update_from_resolved(job.job_id, resolved, submission, job.request_hash, expected_status="running")
        return

    # Slow path — probe per-step cache keys
    submission = _parse_submission(job)
    all_steps = list(BASE_STEPS)
    if submission:
        all_steps.extend(a.type for a in submission.analyses if a.type in ANALYSIS_NAMES)

    progress, partial_results, has_failure, errors = _probe_step_caches(
        job.job_id, job.request_hash, all_steps, job.result_data, active_queue_ids
    )
    # Nothing new: skip rewriting the (potentially very large) result_data.
    if not has_failure and progress == (job.progress or {}):
        return

    store = get_job_store()
    trajectory_storage_mode = _resolve_melt_quench_trajectory_storage_mode(submission)
    updates: dict[str, object] = {"progress": progress}
    if partial_results:
        updates["result_data"] = partial_results
    if has_failure:
        updates["status"] = "failed"
        if errors:
            updates["errors"] = errors
    else:
        updates["status"] = "running"
    store.update_job(job.job_id, trajectory_storage_mode=trajectory_storage_mode, expected_status="running", **updates)


def _resolve_melt_quench_trajectory_storage_mode(
    submission: JobSubmission | None,
) -> MeltQuenchTrajectoryStorageMode:
    """Resolve trajectory storage mode from submission with a safe default."""
    if submission is None:
        return MeltQuenchTrajectoryStorageMode.LAST_FRAME_ALL_DATA
    return submission.simulation.melt_quench_trajectory_storage_mode


def _find_analysis_params(request_data: dict | None, analysis_type: str) -> dict:
    """Return the parameter dict for *analysis_type* from request_data, or empty dict."""
    if not request_data:
        return {}
    for analysis in request_data.get("analyses", []):
        if analysis.get("type") == analysis_type:
            return analysis
    return {}


def _add_optional_analyses(context: dict, result_data: dict, request_data: dict | None = None) -> None:
    """Populate context with viscosity / CTE / elastic / VDOS plots if available."""
    import json

    from amorphouspy_api.visualization.cte import prepare_cte_plots
    from amorphouspy_api.visualization.elastic import prepare_elastic_plots
    from amorphouspy_api.visualization.viscosity import prepare_viscosity_plots

    visc_data = result_data.get("viscosity")
    if visc_data:
        visc_plots = prepare_viscosity_plots(visc_data)
        # VFT coefficients are a dict, not JSON — extract before passing to context
        vft_data = visc_plots.pop("vft", None)
        context["viscosity_plots"] = visc_plots
        vp = _find_analysis_params(request_data, "viscosity")
        v_timestep = vp.get("timestep", 1.0)
        v_n_timesteps = vp.get("n_timesteps", 10_000_000)
        v_max_lag = vp.get("max_lag", 1_000_000)
        context["viscosity_params"] = {
            "temperatures": sorted(vp.get("temperatures", [1500, 2000, 2500]), reverse=True),
            "production_ns": v_n_timesteps * v_timestep / 1e6,
            "max_lag_ns": (v_max_lag or v_n_timesteps) * v_timestep / 1e6,
        }
        if vft_data:
            context["vft"] = vft_data

    cte_data = result_data.get("cte")
    if cte_data:
        # Backfill metadata from request_data for jobs computed before metadata was stored
        if "metadata" not in cte_data and request_data:
            for analysis in request_data.get("analyses", []):
                if analysis.get("type") == "cte":
                    cte_data["metadata"] = {
                        "temperature": analysis.get("temperature", 300.0),
                        "production_steps": analysis.get("production_steps", 200_000),
                        "timestep": analysis.get("timestep", 1.0),
                    }
                    break
        context["cte_plots"] = prepare_cte_plots(cte_data)
        summary = cte_data.get("summary")
        if summary:
            context["cte_summary"] = json.dumps(summary)
        cp = _find_analysis_params(request_data, "cte")
        c_timestep = cp.get("timestep", 1.0)
        c_prod_steps = cp.get("production_steps", 200_000)
        context["cte_params"] = {
            "method": cp.get("method", "fluctuations"),
            "temperature": cp.get("temperature"),
            "temperatures": cp.get("temperatures"),
            "production_ns": c_prod_steps * c_timestep / 1e6,
            "max_production_runs": cp.get("max_production_runs", 25),
        }

    elastic_data = result_data.get("elastic")
    if elastic_data:
        context["elastic_plots"] = prepare_elastic_plots(elastic_data)
        moduli = elastic_data.get("moduli")
        if moduli:
            context["elastic_moduli"] = moduli
        ep = _find_analysis_params(request_data, "elastic")
        strain = ep.get("strain", 1e-3)
        e_timestep = ep.get("timestep", 1.0)
        e_prod_steps = ep.get("production_steps", 10_000)
        context["elastic_params"] = {
            "strain_pct": strain * 100,
            "temperature": ep.get("temperature", 300.0),
            "production_ns": e_prod_steps * e_timestep / 1e6,
        }

    _add_vdos_context(context, result_data)


def _add_vdos_context(context: dict, result_data: dict) -> None:
    """Populate context with VDOS plots, adding the Debye level when elastic moduli are available."""
    from amorphouspy_api.visualization.vdos import compute_debye, prepare_vdos_plots

    vdos_data = result_data.get("vdos")
    if not vdos_data:
        return
    moduli = (result_data.get("elastic") or {}).get("moduli")
    mq = result_data.get("melt_quench") or {}
    debye = compute_debye(mq.get("final_structure"), moduli)
    vdos_plots = prepare_vdos_plots(vdos_data, debye)
    context["vdos_summary"] = vdos_plots.pop("summary")
    context["vdos_plots"] = vdos_plots
    if vdos_data.get("atom_vdos"):
        context["vdos_atoms"] = True
        if not context.get("structure_xyz"):
            from amorphouspy_api.visualization.structure import _atoms_to_xyz_string

            context["vdos_structure_xyz"] = _atoms_to_xyz_string(mq.get("final_structure"))


def _extract_atomic_numbers(final_structure: dict[str, Any] | str | None) -> list[int] | None:
    """Extract atomic numbers list from a final_structure value.

    Handles both dict (with ``numbers`` key) and JSON-string
    (ASE db format with ``__ndarray__`` encoding).
    """
    if final_structure is None:
        return None

    # Already a dict with a plain list of numbers
    if isinstance(final_structure, dict) and "numbers" in final_structure:
        nums = final_structure["numbers"]
        return [int(n) for n in nums]

    # ASE JSON serialisation: string containing {"1": {"numbers": {"__ndarray__": ...}}}
    if isinstance(final_structure, str):
        try:
            data = json.loads(final_structure)
        except (json.JSONDecodeError, TypeError):
            return None
        # ASE stores atoms keyed by row id (usually "1")
        for atoms_dict in data.values():
            if not isinstance(atoms_dict, dict):
                continue
            nums = atoms_dict.get("numbers")
            if nums is None:
                continue
            if isinstance(nums, dict) and "__ndarray__" in nums:
                return list(nums["__ndarray__"][2])
            if isinstance(nums, list):
                return nums
    return None


def _compute_total_md_steps(mq: dict) -> str:
    """Estimate the total MD integration steps from melt-quench parameters."""
    timestep_fs = mq.get("timestep", 1.0)
    cooling_rate = mq.get("cooling_rate")
    t_high = mq.get("temperature_high")
    t_low = mq.get("temperature_low", 300.0)

    if not all([cooling_rate, t_high]):
        return "N/A"

    seconds_to_fs = 1e15
    delta_t = t_high - t_low
    cooling_steps = int((delta_t / (timestep_fs * cooling_rate)) * seconds_to_fs)
    # Fixed protocol stages: pre_equilibration(10k) + equil_high(10k) + pressure_release(10k) + long_equil(100k)
    total = 10_000 + 10_000 + cooling_steps + 10_000 + 100_000
    return f"{total:,}"


def _format_actual_composition(mq: dict, result_data: dict) -> tuple[str, str]:
    """Return (n_atoms, actual_composition) from the final structure."""
    atoms_dict = result_data.get("structure_generation", {}).get("atoms_dict", {})
    formula_units = atoms_dict.get("formula_units", {})

    atomic_numbers = _extract_atomic_numbers(mq.get("final_structure"))
    if atomic_numbers is not None:
        n_atoms = f"{len(atomic_numbers):,}"
    elif atoms_dict.get("total_atoms"):
        n_atoms = f"{atoms_dict['total_atoms']:,}"
    else:
        return "N/A", ""

    # Prefer oxide representation from formula units
    if formula_units:
        total_fu = sum(formula_units.values())
        if total_fu > 0:
            sorted_fu = sorted(formula_units.items(), key=lambda x: x[1], reverse=True)
            return n_atoms, " - ".join(f"{oxide} {fu / total_fu * 100:.1f}" for oxide, fu in sorted_fu)
    if atomic_numbers is not None:
        counts = Counter(chemical_symbols[z] for z in atomic_numbers)
        return n_atoms, " ".join(f"{elem}{count}" for elem, count in sorted(counts.items()))
    # Fall back to element counts from the generated structure
    element_counts = atoms_dict.get("element_counts", {})
    if element_counts:
        return n_atoms, " ".join(f"{elem}{count}" for elem, count in sorted(element_counts.items()))
    return n_atoms, ""


def _format_actual_composition_items(
    mq: dict, result_data: dict, oxide_order: list[str] | None = None
) -> list[dict[str, str]]:
    """Return list of {oxide, mol} dicts for template table rendering.

    If *oxide_order* is given, results are returned in that order.
    """
    atoms_dict = result_data.get("structure_generation", {}).get("atoms_dict", {})
    formula_units = atoms_dict.get("formula_units", {})

    if formula_units:
        total_fu = sum(formula_units.values())
        if total_fu > 0:
            mol_map = {oxide: fu / total_fu * 100 for oxide, fu in formula_units.items()}
            if oxide_order:
                return [{"oxide": ox, "mol": f"{mol_map.get(ox, 0.0):.1f}"} for ox in oxide_order]
            return [
                {"oxide": oxide, "mol": f"{mol:.1f}"}
                for oxide, mol in sorted(mol_map.items(), key=lambda x: x[1], reverse=True)
            ]
    return []


def build_visualization_context(
    job_id: str, result_data: dict, *, request_hash: str = "", request_data: dict | None = None
) -> dict:
    """Build the Jinja2 template context from job result data.

    Handles partial results gracefully — sections whose data is not yet
    available are simply omitted from the context so the template can
    conditionally skip them.
    """
    from amorphouspy_api.visualization.meltquench import (
        build_fictive_temperature_plot,
        build_temperature_time_plot,
    )
    from amorphouspy_api.visualization.structure import prepare_structure_context
    from amorphouspy_api.visualization.timing import prepare_timing_context

    mq = result_data.get("melt_quench", {})

    context: dict[str, object] = {"job_id": job_id}

    _STRUCTURE_DEFAULTS: dict[str, object] = {
        "plotly_json": None,
        "structure_xyz": "",
        "density": "N/A",
        "network_connectivity": "N/A",
        "network_formers": [],
        "modifiers": [],
    }

    # --- Structure analysis (only when available) ---
    if result_data.get("structure_characterization"):
        try:
            context.update(prepare_structure_context(result_data))
        except Exception:
            logger.warning("Could not render structure analysis for job %s", job_id)
            context.update(_STRUCTURE_DEFAULTS)
    else:
        context.update(_STRUCTURE_DEFAULTS)

    # Format composition as "SiO2 67 - Na2O 18 - CaO 15"
    raw_comp = mq.get("composition")
    if raw_comp is None and request_data:
        raw_comp = request_data.get("composition")
    if isinstance(raw_comp, dict):
        comp_floats: dict[str, float] = {str(k): float(v) for k, v in raw_comp.items()}  # type: ignore[arg-type]
        sorted_comp = sorted(comp_floats.items(), key=lambda x: x[1], reverse=True)
        composition_str = " - ".join(f"{oxide} {mol:.1f}" for oxide, mol in sorted_comp)
        composition_items: list[dict[str, str]] = [{"oxide": oxide, "mol": f"{mol:.1f}"} for oxide, mol in sorted_comp]
    else:
        composition_str = str(raw_comp) if raw_comp is not None else "N/A"
        composition_items = []

    # Atom count and actual composition from the final structure
    n_atoms, actual_composition = _format_actual_composition(mq, result_data)
    oxide_order: list[str] | None = [item["oxide"] for item in composition_items] if composition_items else None
    actual_composition_items = _format_actual_composition_items(mq, result_data, oxide_order)

    # Total MD steps from the T-t profile parameters
    total_md_steps = _compute_total_md_steps(mq)

    # Potential type
    potential_type = None
    if request_data:
        potential_type = request_data.get("potential")
    potential_label = potential_type.upper() if potential_type else "N/A"

    # Protocol description based on potential
    _protocol_descriptions: dict[str, str] = {
        "pmmcs": (
            "PMMCS (Pedone-Menziani-Morse-Coulomb-Short) protocol: "
            "Langevin + nve/limit pre-equilibration at the melt temperature, "
            "NVT melt equilibration (1\u2009ns), NVT cooling ramp, "
            "and NPT pressure release at P\u2009=\u20090 (1\u2009ns)."
        ),
        "bjp": (
            "BJP (Born-Mayer-Huggins) protocol: "
            "Langevin + nve/limit pre-equilibration at the melt temperature, "
            "NPT melt equilibration at P\u2009=\u20090 (0.1\u2009ns), "
            "NPT cooling ramp, and NPT pressure release (0.1\u2009ns)."
        ),
        "shik": (
            "SHIK (Buckingham + r\u207b\u00b2\u2074 repulsion) protocol: "
            "Langevin + nve/limit pre-equilibration at the melt temperature, "
            "NVT equilibration (~0.1\u2009ns), "
            "NPT equilibration at 0.1\u2009GPa (~0.7\u2009ns), "
            "NPT cooling with pressure ramp 0.1\u2009\u2192\u20090\u2009GPa, "
            "and NPT anneal at 0\u2009GPa (~0.1\u2009ns)."
        ),
    }
    protocol_description = _protocol_descriptions.get(potential_type, "") if potential_type else ""

    context.update(
        {
            "composition": composition_str,
            "composition_items": composition_items,
            "actual_composition": actual_composition,
            "actual_composition_items": actual_composition_items,
            "n_atoms": n_atoms,
            "total_md_steps": total_md_steps,
            "potential": potential_label,
            "protocol_description": protocol_description,
        }
    )

    # --- Step timings from executorlib cache ---
    if request_hash:
        timing_ctx = prepare_timing_context(request_hash)
        context.update(timing_ctx)

    # --- Temperature-time diagram and fictive-temperature fit ---
    if mq:
        simulation_settings = (request_data or {}).get("simulation", {})
        tt_plot = build_temperature_time_plot(
            mq,
            potential=str(potential_type or "pmmcs"),
            equilibration_steps=simulation_settings.get("equilibration_steps"),
        )
        if tt_plot:
            context["temperature_time_plot"] = tt_plot
        tf_plot = build_fictive_temperature_plot(mq)
        if tf_plot:
            context["fictive_temperature_plot"] = tf_plot
            context["fictive_temperature"] = mq["fictive_temperature"]

    # --- Optional analyses ---
    _add_optional_analyses(context, result_data, request_data=request_data)

    return context

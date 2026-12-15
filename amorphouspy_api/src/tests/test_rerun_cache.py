"""Tests for selective executor-cache cleanup on ``rerun=failed``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from amorphouspy_api.routers.jobs import _clear_executor_cache
from executorlib.standalone.hdf import dump, get_queue_id

if TYPE_CHECKING:
    from pathlib import Path

HASH = "deadbeefcafef00d"


def _write_step(cache_dir: Path, step: str, *, success: bool, queue_id: int) -> Path:
    """Create an executorlib ``_o.h5`` (and matching ``_i.h5``) for a step."""
    out = cache_dir / f"{HASH}_{step}_o.h5"
    inp = cache_dir / f"{HASH}_{step}_i.h5"
    payload = {"output": {"value": 1}} if success else {"error": RuntimeError("boom")}
    dump(file_name=str(out), data_dict={**payload, "queue_id": queue_id})
    dump(file_name=str(inp), data_dict={"queue_id": queue_id})
    return out


def test_failed_only_strips_queue_id_from_kept_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Successful steps are kept but lose their stale ``queue_id``."""
    from amorphouspy_api import config

    monkeypatch.setattr(config, "MELTQUENCH_PROJECT_DIR", tmp_path)

    good = _write_step(tmp_path, "melt_quench", success=True, queue_id=96213)
    bad = _write_step(tmp_path, "elastic", success=False, queue_id=96214)

    assert get_queue_id(file_name=str(good)) == 96213

    _clear_executor_cache(HASH, failed_only=True)

    # Successful step kept, but its stale queue_id is gone so it no longer
    # injects a dead ``afterok`` dependency on resubmission.
    assert good.exists()
    assert get_queue_id(file_name=str(good)) is None

    # Failed step (and its input) removed so executorlib re-submits it.
    assert not bad.exists()
    assert not (tmp_path / f"{HASH}_elastic_i.h5").exists()


def test_failed_only_keeps_successful_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cached result payload of a kept step is preserved."""
    import h5py

    from amorphouspy_api import config

    monkeypatch.setattr(config, "MELTQUENCH_PROJECT_DIR", tmp_path)

    good = _write_step(tmp_path, "structure_generation", success=True, queue_id=96212)

    _clear_executor_cache(HASH, failed_only=True)

    assert good.exists()
    with h5py.File(good, "r") as hdf:
        assert "output" in hdf
        assert "queue_id" not in hdf


def test_rerun_all_removes_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``failed_only=False`` deletes every cache file for the hash."""
    from amorphouspy_api import config

    monkeypatch.setattr(config, "MELTQUENCH_PROJECT_DIR", tmp_path)

    _write_step(tmp_path, "melt_quench", success=True, queue_id=96213)
    _write_step(tmp_path, "elastic", success=False, queue_id=96214)

    _clear_executor_cache(HASH, failed_only=False)

    assert list(tmp_path.glob(f"{HASH}*.h5")) == []


def _write_input(cache_dir: Path, step: str, queue_id: int) -> Path:
    """Create an executorlib ``_i.h5`` of a submitted step that has no output yet."""
    inp = cache_dir / f"{HASH}_{step}_i.h5"
    dump(file_name=str(inp), data_dict={"queue_id": queue_id})
    return inp


def test_queued_jobs_parses_squeue_and_marks_stuck_jobs_inactive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Jobs pending on a failed dependency are queued but cannot run, so they do not count as active."""
    import subprocess

    from amorphouspy_api.executor import active_queue_ids, queued_jobs

    out = "101 None\n102 Dependency\n103 DependencyNeverSatisfied\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **_k: subprocess.CompletedProcess(a, 0, stdout=out))
    jobs = queued_jobs()
    assert jobs == {101: "None", 102: "Dependency", 103: "DependencyNeverSatisfied"}
    assert active_queue_ids(jobs) == {101, 102}

    def fail(*_a: object, **_k: object) -> None:
        raise subprocess.CalledProcessError(1, "squeue")

    monkeypatch.setattr(subprocess, "run", fail)
    assert queued_jobs() is None


def test_resubmission_removes_inputs_stuck_on_failed_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inputs of jobs pending forever on a failed dependency are cancelled and removed; others are kept."""
    import subprocess

    from amorphouspy_api.routers.jobs import _remove_stuck_inputs

    from amorphouspy_api import config, executor

    monkeypatch.setattr(config, "MELTQUENCH_PROJECT_DIR", tmp_path)
    monkeypatch.setattr(executor, "_is_slurm", lambda: True)
    monkeypatch.setattr(executor, "queued_jobs", lambda: {300: "DependencyNeverSatisfied", 200: "Dependency"})
    cancelled: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_k: cancelled.append(cmd))

    stuck = _write_input(tmp_path, "viscosity", queue_id=300)
    waiting = _write_input(tmp_path, "viscosity_2000K", queue_id=200)
    ended = _write_input(tmp_path, "viscosity_1500K", queue_id=100)  # executorlib resubmits ended jobs itself
    finished = _write_step(tmp_path, "melt_quench", success=True, queue_id=300)

    _remove_stuck_inputs(HASH)

    assert not stuck.exists()
    assert cancelled == [["scancel", "300"]]
    assert waiting.exists()
    assert ended.exists()
    assert finished.exists()
    assert (tmp_path / f"{HASH}_melt_quench_i.h5").exists()


def test_reconciler_fails_step_whose_queue_job_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A step whose queue job ended without output is failed in the cache, so only rerun=failed retries it."""
    import subprocess

    from amorphouspy_api.routers import jobs_helpers
    from executorlib import get_future_from_cache

    from amorphouspy_api import config

    monkeypatch.setattr(jobs_helpers, "MELTQUENCH_PROJECT_DIR", tmp_path)
    monkeypatch.setattr(config, "MELTQUENCH_PROJECT_DIR", tmp_path)
    cancelled: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_k: cancelled.append(cmd))
    inp = _write_input(tmp_path, "structure_generation", queue_id=136234)
    out = tmp_path / f"{HASH}_structure_generation_o.h5"

    progress, _, has_failure, _ = jobs_helpers._probe_step_caches(
        "job", HASH, ["structure_generation"], active_queue_ids={136234}
    )
    assert progress == {"structure_generation": "running"}
    assert not has_failure
    assert inp.exists()

    progress, _, has_failure, errors = jobs_helpers._probe_step_caches(
        "job", HASH, ["structure_generation"], active_queue_ids=set()
    )
    assert progress == {"structure_generation": "failed"}
    assert has_failure
    assert "136234" in errors["structure_generation"]
    assert cancelled == [["scancel", "136234"]]
    assert out.exists()
    assert not inp.exists()
    with pytest.raises(RuntimeError, match="136234"):
        get_future_from_cache(cache_directory=str(tmp_path), cache_key=f"{HASH}_structure_generation")

    _clear_executor_cache(HASH, failed_only=True)
    assert not out.exists()

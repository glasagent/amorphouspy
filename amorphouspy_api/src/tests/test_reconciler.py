"""Tests for the background job reconciler and read-only status endpoints."""

from __future__ import annotations

from unittest.mock import patch

from amorphouspy_api.app import app
from amorphouspy_api.database import JobStore, get_job_store
from amorphouspy_api.reconciler import Reconciler, reconcile_once
from amorphouspy_api.routers.jobs_helpers import _update_from_resolved, refresh_job_from_cache
from fastapi.testclient import TestClient

from .test_jobs import _insert_running_job

client = TestClient(app)


def test_status_and_visualize_do_not_refresh() -> None:
    """GET endpoints are pure reads; refreshing is left to the reconciler."""
    _insert_running_job("j-rec-read")
    with patch("amorphouspy_api.routers.jobs_helpers.refresh_job_from_cache") as refresh:
        assert client.get("/jobs/j-rec-read").json()["status"] == "running"
        client.get("/jobs/j-rec-read/visualize")
    refresh.assert_not_called()


def test_reconcile_once_refreshes_running_jobs() -> None:
    """A reconciliation pass refreshes running jobs only."""
    _insert_running_job("j-rec-pass")
    with patch("amorphouspy_api.routers.jobs_helpers.refresh_job_from_cache") as refresh:
        reconcile_once()
    refreshed = {call.args[0].job_id for call in refresh.call_args_list}
    assert "j-rec-pass" in refreshed
    assert all(call.args[0].status == "running" for call in refresh.call_args_list)


def test_completion_does_not_overwrite_cancelled_job() -> None:
    """Ingesting a finished result is a compare-and-swap on status 'running'."""
    _insert_running_job("j-rec-cas")
    store = get_job_store()
    store.update_job("j-rec-cas", status="cancelled")

    _update_from_resolved("j-rec-cas", {"status": "failed", "error": "boom"}, expected_status="running")

    assert store.get_job("j-rec-cas").status == "cancelled"


def test_refresh_skips_write_when_progress_unchanged() -> None:
    """Polling a running job without new progress does not rewrite the row."""
    _insert_running_job("j-rec-nochange")
    job = get_job_store().get_job("j-rec-nochange")
    with (
        patch("amorphouspy_api.routers.jobs_helpers.get_future_from_cache", side_effect=FileNotFoundError),
        patch(
            "amorphouspy_api.routers.jobs_helpers._probe_step_caches",
            return_value=(dict(job.progress), {}, False, {}),
        ),
        patch.object(JobStore, "update_job") as update,
    ):
        refresh_job_from_cache(job)
    update.assert_not_called()


def test_only_one_reconciler_per_database(tmp_path) -> None:
    """The second reconciler on the same lock file does not start."""
    lock = tmp_path / "tasks.db.reconciler.lock"
    first, second = Reconciler(lock, interval=3600), Reconciler(lock, interval=3600)
    with patch("amorphouspy_api.reconciler.reconcile_once"):
        try:
            assert first.start()
            assert not second.start()
        finally:
            first.stop()
        assert second.start()
        second.stop()

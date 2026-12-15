"""Background reconciliation of running jobs with the executorlib cache.

API read endpoints are pure reads. This module is the only place that
ingests executor results into the job store: a single background thread
periodically refreshes every ``running`` job from the executorlib cache
directory (see :func:`~amorphouspy_api.routers.jobs_helpers.refresh_job_from_cache`).

Only one reconciler runs per database, even with several uvicorn workers: the
thread is started only by the process that obtains a non-blocking exclusive
``fcntl`` lock on ``<db>.reconciler.lock``. The lock is released by the OS when
that process exits, so another worker can take over after a restart.

Statuses are therefore stale by at most one ``RECONCILE_INTERVAL``.
"""

from __future__ import annotations

import fcntl
import logging
import os
import threading
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL = 30.0


def reconcile_once() -> int:
    """Refresh every running job from the executor cache.

    Errors of individual jobs are logged and do not stop the pass.

    Returns:
        Number of running jobs that were checked.
    """
    from amorphouspy_api.database import get_job_store
    from amorphouspy_api.executor import _is_slurm, active_queue_ids, queued_jobs
    from amorphouspy_api.routers.jobs_helpers import refresh_job_from_cache

    store = get_job_store()
    job_ids = store.running_job_ids()
    # Queried before the cache is read, so a job that finishes in between already has its output on disk.
    jobs = queued_jobs() if job_ids and _is_slurm() else None
    active = None if jobs is None else active_queue_ids(jobs)
    for job_id in job_ids:
        job = store.get_job(job_id)
        if job is None or job.status != "running":
            continue
        try:
            refresh_job_from_cache(job, active)
        except Exception:
            logger.exception("Reconciling job %s failed", job_id)
    return len(job_ids)


class Reconciler:
    """Periodically run :func:`reconcile_once` in a daemon thread, once per database."""

    def __init__(self, lock_path: Path, interval: float | None = None) -> None:
        """Configure the reconciler; ``interval`` defaults to ``$RECONCILE_INTERVAL`` or 30 s."""
        self.lock_path = lock_path
        self.interval = interval if interval is not None else float(os.getenv("RECONCILE_INTERVAL", DEFAULT_INTERVAL))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock_file: IO[str] | None = None

    def _acquire_lock(self) -> bool:
        """Take the exclusive per-database lock without blocking."""
        lock_file = self.lock_path.open("a")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            return False
        self._lock_file = lock_file
        return True

    def start(self) -> bool:
        """Start the background thread if this process wins the lock.

        Returns:
            True if the reconciler runs in this process.
        """
        if self.interval <= 0:
            logger.info("Job reconciler disabled (RECONCILE_INTERVAL <= 0)")
            return False
        if not self._acquire_lock():
            logger.info("Job reconciler already running in another process (%s)", self.lock_path)
            return False
        self._thread = threading.Thread(target=self._run, name="job-reconciler", daemon=True)
        self._thread.start()
        logger.info("Job reconciler started (interval %.0f s)", self.interval)
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                reconcile_once()
            except Exception:
                logger.exception("Job reconciliation pass failed")
            self._stop.wait(self.interval)

    def stop(self) -> None:
        """Stop the thread (after its current pass) and release the lock."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        if self._lock_file is not None:
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None

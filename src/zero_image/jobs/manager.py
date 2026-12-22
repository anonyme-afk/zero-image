"""Background job manager: queue, progress, cancellation, concurrency limit."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from zero_image.engine.errors import JobCancelledError, JobNotFoundError


@dataclass
class Job:
    id: str
    kind: str
    params: dict[str, Any]
    status: str = "queued"  # queued | running | succeeded | failed | cancelled
    progress: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self, include_messages: bool = False) -> dict[str, Any]:
        d = {
            "job_id": self.id, "kind": self.kind, "status": self.status, "params": self.params,
            "progress": self.progress, "result": self.result, "error": self.error,
            "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
        }
        if include_messages:
            d["messages"] = self.messages[-40:]
        return d


class JobManager:
    def __init__(self, max_workers: int = 1):
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="zero-image-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}

    def submit(self, kind: str, params: dict[str, Any],
               task: Callable[[Job, Callable[[dict[str, Any]], None], threading.Event], dict[str, Any] | None]) -> Job:
        job = Job(id="job_" + uuid.uuid4().hex[:12], kind=kind, params=params)
        with self._lock:
            self._jobs[job.id] = job
        self._executor.submit(self._run, job, task)
        return job

    def _run(self, job: Job, task) -> None:
        if job.cancel_event.is_set():
            job.status = "cancelled"
            job.finished_at = time.time()
            return
        job.status = "running"
        job.started_at = time.time()

        def progress(payload: dict[str, Any]) -> None:
            job.progress = payload
            job.messages.append({"t": round(time.time() - (job.started_at or time.time()), 2), **payload})
            if len(job.messages) > 200:
                del job.messages[:50]

        try:
            result = task(job, progress, job.cancel_event)
            if job.cancel_event.is_set():
                job.status = "cancelled"
            else:
                job.status = "succeeded"
                job.result = result
        except JobCancelledError:
            job.status = "cancelled"
        except Exception as exc:  # noqa: BLE001
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            job.finished_at = time.time()

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(f"unknown job id {job_id!r}")
        return job

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job.status in ("succeeded", "failed", "cancelled"):
            return job.to_dict()
        job.cancel_event.set()
        if job.status == "queued":
            job.status = "cancelled"
            job.finished_at = time.time()
        return job.to_dict()

    def wait(self, job_id: str, timeout: float | None = None, poll: float = 0.1) -> Job:
        t0 = time.time()
        while True:
            job = self.get(job_id)
            if job.status in ("succeeded", "failed", "cancelled"):
                return job
            if timeout is not None and time.time() - t0 > timeout:
                return job
            time.sleep(poll)

    def active(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values() if j.status in ("queued", "running")]

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: -j.created_at)[:limit]
        return [j.to_dict() for j in jobs]

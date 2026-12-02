"""Bounded generation queue for the single-instance demo backend.

The deployment is one uvicorn process on one laptop (see docs/api.md and
docs/demo-evaluation.md). Every HTTP connection reaches that process, so an
in-process queue is shared by all clients. It is deliberately **not**
distributed: ``--workers 2+`` or a multi-instance host would give each process
its own active count, queue and dedupe map, which would silently exceed the
free provider quota. Keep the deployment at one worker.

What this module guarantees:

* at most ``max_active`` external generations run at once;
* at most ``max_queue`` requests wait behind them;
* the 16th concurrent unique request (with the demo defaults) is rejected with
  :class:`QueueFull` instead of joining an unbounded queue;
* a request that cannot start within ``max_wait_s`` is cancelled and raises
  :class:`QueueTimeout`; a queued job is never silently dropped;
* identical questions (same cache key) share one generation — single-flight;
* a repeated client ``X-Request-ID`` attaches to the existing job instead of
  starting another, and a different question under the same id is rejected;
* every request has a structured state (``queued``, ``processing``,
  ``completed``, ``failed``, ``timed_out``) that the status endpoint can read
  without exposing the question or answer text.

The worker runs the caller's function inside a copy of the submitting thread's
context, so the request id set by the HTTP layer is visible to provider logs.
"""

from __future__ import annotations

import contextvars
import copy
import queue as _queue
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable


class QueueFull(RuntimeError):
    """The bounded queue has no room; the caller must retry later."""


class QueueTimeout(RuntimeError):
    """A request waited too long for a worker or for its result."""

    def __init__(self, message: str, *, phase: str = "queued"):
        super().__init__(message)
        self.phase = phase


class RequestConflict(RuntimeError):
    """The same request id was reused for a different question/context."""


_STOP = object()


@dataclass
class GenerationJob:
    key: tuple
    request_id: str
    fn: Callable[[], dict]
    context: contextvars.Context
    enqueued_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    queue_wait_ms: float | None = None
    processing_ms: float | None = None
    queue_position: int = 0
    state: str = "queued"
    result: dict | None = None
    error: BaseException | None = None
    cancelled: bool = False
    started: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)

    def public_status(self, request_id: str | None = None) -> dict:
        """Safe status for ``GET /api/v1/requests/{id}``.

        Deliberately excludes the question, the answer, citations and
        provenance: only lifecycle information leaves the process.
        """
        return {
            "request_id": request_id or self.request_id,
            "state": self.state,
            "queue_position": self.queue_position if self.state == "queued" else 0,
            "queue_wait_ms": self.queue_wait_ms,
            "processing_ms": self.processing_ms,
            "result_status": (self.result or {}).get("status"),
            "retryable": self.state in ("timed_out",),
        }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    pos = (len(ordered) - 1) * q / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 1)


class GenerationQueue:
    """Bounded FIFO queue with ``max_active`` worker threads."""

    def __init__(self, *, max_active: int = 1, max_queue: int = 14,
                 max_wait_s: float = 30.0, registry_size: int = 200,
                 hard_timeout_s: float = 120.0, wait_window: int = 200):
        self.max_active = max(1, int(max_active))
        self.max_queue = max(0, int(max_queue))
        self.max_wait_s = max(0.1, float(max_wait_s))
        self.hard_timeout_s = max(self.max_wait_s, float(hard_timeout_s))
        self.registry_size = max(16, int(registry_size))

        self._queue: _queue.Queue = _queue.Queue()
        self._lock = threading.RLock()
        self._by_key: dict[tuple, GenerationJob] = {}
        self._by_id: OrderedDict[str, GenerationJob] = OrderedDict()
        self._active = 0
        self._closed = False
        self._wait_samples: deque[float] = deque(maxlen=max(1, int(wait_window)))
        self._stats = {
            "accepted": 0,
            "started": 0,
            "completed": 0,
            "failed": 0,
            "timed_out": 0,
            "rejected": 0,
            "deduplicated": 0,
        }
        self._workers = [
            threading.Thread(target=self._worker,
                             name=f"mospi-generation-{i}", daemon=True)
            for i in range(self.max_active)
        ]
        for worker in self._workers:
            worker.start()

    # -- admission --------------------------------------------------------
    def submit(self, key: tuple, request_id: str,
               fn: Callable[[], dict]) -> tuple[GenerationJob, bool]:
        """Admit a job, attach to an identical one, or raise.

        Returns ``(job, deduplicated)``. ``deduplicated`` is true when this
        call attached to an existing queued/processing job instead of
        creating one. The caller must still call :meth:`wait`.
        """
        context = contextvars.copy_context()
        with self._lock:
            if self._closed:
                self._stats["rejected"] += 1
                raise QueueFull("the generation queue is shutting down")

            existing = self._by_id.get(request_id)
            if existing is not None:
                if existing.key != key:
                    raise RequestConflict(
                        "this request id was already used for a different question")
                if existing.state in ("queued", "processing"):
                    self._stats["deduplicated"] += 1
                    self._by_id.move_to_end(request_id)
                    return existing, True
                # Terminal job: a retry with the same id gets a fresh attempt.

            same = self._by_key.get(key)
            if same is not None:
                self._stats["deduplicated"] += 1
                self._remember_id(request_id, same)
                return same, True

            if len(self._by_key) >= self.max_active + self.max_queue:
                self._stats["rejected"] += 1
                raise QueueFull(
                    f"the assistant is handling {len(self._by_key)} requests; "
                    "retry shortly")

            job = GenerationJob(
                key=key, request_id=request_id, fn=fn, context=context,
                queue_position=max(0, self._queue.qsize()))
            self._by_key[key] = job
            self._remember_id(request_id, job)
            self._queue.put(job)
            self._stats["accepted"] += 1
            return job, False

    def _remember_id(self, request_id: str, job: GenerationJob) -> None:
        self._by_id[request_id] = job
        self._by_id.move_to_end(request_id)
        while len(self._by_id) > self.registry_size:
            self._by_id.popitem(last=False)

    # -- waiting ----------------------------------------------------------
    def wait(self, job: GenerationJob, max_wait_s: float | None = None) -> dict:
        """Wait for the job and return a private copy of its result."""
        wait_s = self.max_wait_s if max_wait_s is None else float(max_wait_s)
        if not job.started.wait(timeout=wait_s):
            with self._lock:
                if not job.started.is_set() and job.state == "queued":
                    job.cancelled = True
                    job.state = "timed_out"
                    job.finished_at = time.time()
                    self._by_key.pop(job.key, None)
                    self._stats["timed_out"] += 1
            raise QueueTimeout(
                f"no generation slot became free within {wait_s:.0f} s; "
                "retry shortly", phase="queued")

        if not job.done.wait(timeout=self.hard_timeout_s):
            timed_out = False
            with self._lock:
                if not job.done.is_set() and job.state == "processing":
                    job.cancelled = True
                    job.state = "timed_out"
                    self._stats["timed_out"] += 1
                    timed_out = True
            if timed_out:
                raise QueueTimeout(
                    "the answer did not complete within the server deadline",
                    phase="processing")

        if job.error is not None:
            raise job.error
        if job.result is None:
            raise QueueTimeout(
                "the queued request was cancelled before it ran",
                phase="queued")
        return copy.deepcopy(job.result)

    # -- worker -----------------------------------------------------------
    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                return
            job: GenerationJob = item
            with self._lock:
                if job.cancelled:
                    job.state = "timed_out"
                    job.finished_at = time.time()
                    job.started.set()
                    job.done.set()
                    self._queue.task_done()
                    continue
                job.started_at = time.time()
                job.state = "processing"
                job.queue_wait_ms = round(
                    (job.started_at - job.enqueued_at) * 1000, 1)
                self._wait_samples.append(job.queue_wait_ms)
                self._active += 1
                self._stats["started"] += 1
            job.started.set()
            try:
                result = job.context.run(job.fn)
            except BaseException as exc:  # propagate to the waiting request
                with self._lock:
                    if job.cancelled:
                        job.state = "timed_out"
                    else:
                        job.error = exc
                        job.state = "failed"
                        self._stats["failed"] += 1
            else:
                with self._lock:
                    if job.cancelled:
                        # The caller already received 504; do not publish the
                        # late result as if it had been delivered.
                        job.state = "timed_out"
                    else:
                        job.result = result
                        job.state = "completed"
                        self._stats["completed"] += 1
            finally:
                with self._lock:
                    job.finished_at = time.time()
                    if job.started_at is not None:
                        job.processing_ms = round(
                            (job.finished_at - job.started_at) * 1000, 1)
                    self._active -= 1
                    self._by_key.pop(job.key, None)
                job.done.set()
                self._queue.task_done()

    # -- introspection ----------------------------------------------------
    def status(self, request_id: str) -> dict | None:
        with self._lock:
            job = self._by_id.get(request_id)
            if job is None:
                return None
            return job.public_status(request_id)

    def record_result(self, request_id: str, key: tuple,
                      result_status: str | None, *, state: str = "completed",
                      queue_wait_ms: float = 0.0,
                      processing_ms: float = 0.0) -> None:
        """Register a request that completed without entering the queue.

        A cache hit returns immediately, but a client that already started
        polling ``GET /api/v1/requests/{id}`` must still see a terminal state
        instead of ``404``. The entry carries no question or answer text.
        """
        job = GenerationJob(key=key, request_id=request_id,
                            fn=lambda: None,
                            context=contextvars.copy_context())
        job.state = state
        job.result = {"status": result_status}
        job.queue_wait_ms = round(queue_wait_ms, 1)
        job.processing_ms = round(processing_ms, 1)
        job.started.set()
        job.done.set()
        with self._lock:
            self._remember_id(request_id, job)

    def stats(self) -> dict:
        with self._lock:
            waits = list(self._wait_samples)
            return {
                "enabled": True,
                "instance": "in-process (single uvicorn worker)",
                "active": self._active,
                "queued": self._queue.qsize(),
                "capacity": self.max_active + self.max_queue,
                "max_active": self.max_active,
                "max_queue": self.max_queue,
                "max_wait_s": self.max_wait_s,
                "hard_timeout_s": self.hard_timeout_s,
                **self._stats,
                "queue_wait_ms": {
                    "p50": _percentile(waits, 50),
                    "p95": _percentile(waits, 95),
                    "max": round(max(waits), 1) if waits else None,
                },
            }

    def shutdown(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for _ in self._workers:
            self._queue.put(_STOP)
        for worker in self._workers:
            worker.join(timeout=timeout_s)

"""Thread-safe training state machine.

Concurrency model
-----------------
Training a step is split in two phases so that a freeze/unfreeze request never
has to wait for NumPy to finish crunching:

1. **start** (short, under the state lock): the current weights version is
   captured as the job's *base version*, together with the frozen flag and the
   current *freeze generation* (a counter that ticks on every unfrozen ->
   frozen transition).  The heavy compute then runs on a single worker thread
   **without** holding the lock, so freeze/unfreeze requests are served
   immediately.
2. **commit** (short, under the state lock again): the job is rejected with a
   conflict if the weights moved on while it was computing.  Otherwise the
   feature layer is updated only when it was trainable at start *and* no freeze
   happened between start and commit.  The new state is checkpointed.

Because freeze generation only increases on an actual unfrozen -> frozen
transition, "frozen at start" or "a freeze occurred before commit" both leave
the feature layer -- weights *and* momentum buffers -- untouched.  Once
unfrozen again, the next step keeps using whatever velocity had accumulated
earlier.
"""

from __future__ import annotations

import enum
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import Settings
from .model import TwoLayerClassifier
from .storage import CheckpointStore


class ConflictError(Exception):
    """Raised when a training step was based on stale weights."""


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMMITTED = "committed"
    CONFLICT = "conflict"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    base_version: int
    frozen_at_start: bool
    freeze_generation_at_start: int
    x: np.ndarray
    y: np.ndarray
    delay_seconds: float = 0.0
    status: JobStatus = JobStatus.PENDING
    feature_updated: Optional[bool] = None
    loss: Optional[float] = None
    committed_version: Optional[int] = None
    conflict_with_version: Optional[int] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    def snapshot(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "base_version": self.base_version,
            "committed_version": self.committed_version,
            "frozen_at_start": self.frozen_at_start,
            "freeze_generation_at_start": self.freeze_generation_at_start,
            "feature_updated": self.feature_updated,
            "loss": self.loss,
            "conflict_with_version": self.conflict_with_version,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


@dataclass
class _QueuedJob:
    job: Job
    event: threading.Event


class TrainingManager:
    def __init__(self, settings: Settings, store: CheckpointStore) -> None:
        self._settings = settings
        self._store = store
        self.model = TwoLayerClassifier(
            input_dim=settings.input_dim,
            hidden_dim=settings.hidden_dim,
            num_classes=settings.num_classes,
            learning_rate=settings.learning_rate,
            momentum=settings.momentum,
            seed=settings.seed,
        )
        self._lock = threading.RLock()
        self._wakeup = threading.Condition(self._lock)
        self._queue: List[_QueuedJob] = []
        self._jobs: Dict[str, Job] = {}
        self._in_flight: Optional[Job] = None

        # Mutable, persisted state ------------------------------------------------
        self._frozen = False
        # Ticks every time the model transitions unfrozen -> frozen.
        self._freeze_generation = 0
        # Number of successfully committed training steps since initialisation.
        self._weights_version = 0
        self._last_step: Optional[Dict[str, Any]] = None

        metadata = store.load(self.model)
        if metadata is not None:
            self._frozen = bool(metadata["frozen"])
            self._freeze_generation = int(metadata["freeze_generation"])
            self._weights_version = int(metadata["weights_version"])
            self._last_step = metadata.get("last_step")

        self._stopping = False
        self._worker = threading.Thread(
            name="training-worker", target=self._worker_loop, daemon=True
        )
        self._worker.start()

    # ------------------------------------------------------------------ #
    # Freeze / unfreeze -- always immediate, never blocked by compute
    # ------------------------------------------------------------------ #
    def set_frozen(self, frozen: bool) -> Dict[str, Any]:
        with self._lock:
            transitioned = False
            next_frozen = self._frozen
            next_generation = self._freeze_generation
            if frozen and not self._frozen:
                next_frozen = True
                next_generation = self._freeze_generation + 1
                transitioned = True
            elif not frozen and self._frozen:
                next_frozen = False
                transitioned = True
            if transitioned:
                # Persist FIRST.  The in-memory flag/generation only change
                # after the checkpoint is durably written: if the data
                # directory is unwritable this raises and the service keeps
                # serving the last successfully persisted frozen state --
                # including for in-flight steps, whose update decision reads
                # these values at commit time.
                metadata = {
                    "weights_version": self._weights_version,
                    "frozen": next_frozen,
                    "freeze_generation": next_generation,
                    "last_step": self._last_step,
                }
                self._store.save(self.model, metadata)
                self._frozen = next_frozen
                self._freeze_generation = next_generation
            return {
                "frozen": self._frozen,
                "freeze_generation": self._freeze_generation,
                "transitioned": transitioned,
                "in_flight_job_id": self._in_flight.job_id if self._in_flight else None,
            }

    def get_frozen(self) -> bool:
        with self._lock:
            return self._frozen

    # ------------------------------------------------------------------ #
    # State inspection
    # ------------------------------------------------------------------ #
    def state_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "weights_version": self._weights_version,
                "frozen": self._frozen,
                "freeze_generation": self._freeze_generation,
                "in_flight": self._in_flight.snapshot() if self._in_flight else None,
                "queued_jobs": len(self._queue),
                "last_step": self._last_step,
                "config": {
                    "input_dim": self._settings.input_dim,
                    "hidden_dim": self._settings.hidden_dim,
                    "num_classes": self._settings.num_classes,
                    "learning_rate": self._settings.learning_rate,
                    "momentum": self._settings.momentum,
                },
            }

    def get_weights(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "weights_version": self._weights_version,
                "frozen": self._frozen,
                "params": {name: self.model.params[name].tolist() for name in self.model.params},
            }

    def get_momentum(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "weights_version": self._weights_version,
                "frozen": self._frozen,
                "velocities": {
                    name: self.model.velocities[name].tolist() for name in self.model.velocities
                },
            }

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> Optional[Job]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._wakeup:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.status not in (JobStatus.PENDING, JobStatus.RUNNING):
                    return job
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                self._wakeup.wait(timeout=remaining)
                if remaining is not None and remaining <= 0.0:
                    return self._jobs.get(job_id)

    # ------------------------------------------------------------------ #
    # Training step lifecycle
    # ------------------------------------------------------------------ #
    def submit_training(self, x: np.ndarray, y: np.ndarray, delay_seconds: float) -> Job:
        with self._wakeup:
            job = Job(
                job_id=uuid.uuid4().hex,
                base_version=self._weights_version,
                frozen_at_start=self._frozen,
                freeze_generation_at_start=self._freeze_generation,
                x=x,
                y=y,
                delay_seconds=delay_seconds,
            )
            queued = _QueuedJob(job=job, event=threading.Event())
            self._jobs[job.job_id] = job
            self._queue.append(queued)
            self._evict_old_jobs()
            self._wakeup.notify_all()
            return job

    def _evict_old_jobs(self) -> None:
        """Bound in-memory job history (called under the lock).

        Insertion order equals submission order, so the oldest entries are the
        first ones allowed to disappear.  Pending/running jobs are never
        evicted.
        """
        excess = len(self._jobs) - self._settings.max_job_history
        if excess <= 0:
            return
        for job_id in list(self._jobs.keys()):
            if excess <= 0:
                break
            if self._jobs[job_id].status in (JobStatus.PENDING, JobStatus.RUNNING):
                continue
            del self._jobs[job_id]
            excess -= 1

    def _worker_loop(self) -> None:
        while True:
            with self._wakeup:
                while not self._queue and not self._stopping:
                    self._wakeup.wait()
                if self._stopping:
                    return
                queued = self._queue.pop(0)
                job = queued.job
                job.status = JobStatus.RUNNING
                self._in_flight = job
                self._wakeup.notify_all()

            # Heavy compute happens outside the lock: freeze/unfreeze stay
            # responsive while this runs.
            try:
                if job.delay_seconds > 0:
                    time.sleep(job.delay_seconds)
                step = self.model.compute_step(job.x, job.y)
            except Exception as exc:  # pragma: no cover - defensive
                self._fail_job(job, f"compute failed: {exc}")
                queued.event.set()
                continue

            try:
                result = self._commit(job, step.gradients, step.loss)
            except ConflictError as exc:
                with self._wakeup:
                    job.status = JobStatus.CONFLICT
                    job.conflict_with_version = self._weights_version
                    job.error = str(exc)
                    job.finished_at = time.time()
                    self._in_flight = None
                    self._wakeup.notify_all()
            except OSError as exc:
                # Checkpoint write failed.  _commit mutates nothing on this
                # path, so weights, velocities, version and last_step still
                # describe the last successful save -- in queries and after a
                # restart alike -- and the job's base version stays usable.
                self._fail_job(job, f"检查点写入失败，本次训练未生效，仍保留上一次成功保存的状态: {exc}")
            except Exception as exc:  # pragma: no cover - defensive
                self._fail_job(job, f"commit failed: {exc}")
            else:
                with self._wakeup:
                    job.status = JobStatus.COMMITTED
                    job.loss = result["loss"]
                    job.feature_updated = result["feature_updated"]
                    job.committed_version = result["weights_version"]
                    job.finished_at = time.time()
                    self._in_flight = None
                    self._wakeup.notify_all()
            finally:
                queued.event.set()

    def _commit(self, job: Job, gradients: Dict[str, np.ndarray], loss: float) -> Dict[str, Any]:
        with self._wakeup:
            if self._weights_version != job.base_version:
                raise ConflictError(
                    f"weights version {self._weights_version} is newer than the job's base "
                    f"version {job.base_version}; the submitted checkpoint is preserved"
                )

            # Freeze happened either before the step started or at any moment
            # between start and this commit -> head-only update.
            update_feature = (
                not job.frozen_at_start
                and self._freeze_generation == job.freeze_generation_at_start
            )

            # Build the *candidate* next state on an isolated clone first.
            # Nothing observable changes until the checkpoint has been
            # durably written: if saving raises (e.g. the data directory is
            # temporarily read-only), the live model, the weights version and
            # last_step all stay exactly as of the last successful save, and
            # other jobs queued on the same base version are not forced into a
            # conflict against a version that never existed.
            candidate = self.model.clone()
            candidate.apply_gradients(gradients, update_feature=update_feature)
            next_version = self._weights_version + 1
            step_info = {
                "job_id": job.job_id,
                "loss": loss,
                "feature_updated": update_feature,
                "frozen_at_start": job.frozen_at_start,
                "freeze_observed_during_step": (
                    self._freeze_generation != job.freeze_generation_at_start
                ),
                "weights_version": next_version,
            }
            metadata = {
                "weights_version": next_version,
                "frozen": self._frozen,
                "freeze_generation": self._freeze_generation,
                "last_step": step_info,
            }
            self._store.save_arrays(candidate.export_arrays(), metadata)

            # Checkpoint durable -- now the in-memory state may catch up.
            self.model = candidate
            self._weights_version = next_version
            self._last_step = step_info
            return step_info

    def _fail_job(self, job: Job, message: str) -> None:
        with self._wakeup:
            job.status = JobStatus.FAILED
            job.error = message
            job.finished_at = time.time()
            self._in_flight = None
            self._wakeup.notify_all()

    # ------------------------------------------------------------------ #
    # Lifecycle helpers (tests and graceful shutdown)
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        with self._wakeup:
            if self._in_flight is not None or self._queue:
                raise RuntimeError("cannot reset while training jobs are pending or running")
            fresh = TwoLayerClassifier(
                input_dim=self._settings.input_dim,
                hidden_dim=self._settings.hidden_dim,
                num_classes=self._settings.num_classes,
                learning_rate=self._settings.learning_rate,
                momentum=self._settings.momentum,
                seed=self._settings.seed,
            )
            # Persist the initial state before swapping it in: a write failure
            # leaves the running model and the existing checkpoint untouched.
            metadata = {
                "weights_version": 0,
                "frozen": False,
                "freeze_generation": 0,
                "last_step": None,
            }
            self._store.save_arrays(fresh.export_arrays(), metadata)
            self.model = fresh
            self._frozen = False
            self._freeze_generation = 0
            self._weights_version = 0
            self._last_step = None
            self._wakeup.notify_all()

    def shutdown(self) -> None:
        with self._wakeup:
            self._stopping = True
            self._wakeup.notify_all()
        self._worker.join(timeout=5.0)

    @property
    def lock(self) -> threading.RLock:
        """Exposed so tests can snapshot arrays atomically."""
        return self._lock

    def snapshot_arrays(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        with self._lock:
            params = {k: v.copy() for k, v in self.model.params.items()}
            velocities = {k: v.copy() for k, v in self.model.velocities.items()}
            return params, velocities

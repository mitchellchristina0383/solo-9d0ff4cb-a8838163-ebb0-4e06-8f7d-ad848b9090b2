"""In-process unit tests for model math and the training state machine."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from app.config import Settings
from app.model import TwoLayerClassifier
from app.state import JobStatus, TrainingManager
from app.storage import CheckpointStore


class FlakyStore(CheckpointStore):
    """Checkpoint store whose Nth save attempts fail with OSError.

    Models a checkpoint directory that becomes temporarily unwritable and
    recovers later, without touching real file permissions.
    """

    def __init__(self, settings: Settings, fail_attempts=()):
        super().__init__(settings)
        self.fail_attempts = set(fail_attempts)
        self.attempts = 0

    def save_arrays(self, arrays, metadata):
        self.attempts += 1
        if self.attempts in self.fail_attempts:
            raise OSError("simulated unwritable checkpoint directory")
        return super().save_arrays(arrays, metadata)


def _settings(tmp_path: str, **overrides) -> Settings:
    base = dict(
        input_dim=6,
        hidden_dim=4,
        num_classes=3,
        learning_rate=0.1,
        momentum=0.9,
        seed=7,
        data_dir=tmp_path,
        checkpoint_name="checkpoint.npz",
        max_job_history=1000,
    )
    base.update(overrides)
    return Settings(**base)


def _batch(rng: np.random.Generator, n: int = 12, d: int = 6, k: int = 3):
    return rng.normal(size=(n, d)), rng.integers(0, k, size=n)


def test_gradient_step_decreases_loss_on_repeated_batch():
    model = TwoLayerClassifier(6, 4, 3, learning_rate=0.1, momentum=0.9, seed=1)
    rng = np.random.default_rng(0)
    x, y = _batch(rng)
    first = model.compute_step(x, y).loss
    for _ in range(30):
        step = model.compute_step(x, y)
        model.apply_gradients(step.gradients, update_feature=True)
    last = model.compute_step(x, y).loss
    assert last < first


def test_frozen_step_leaves_feature_params_and_velocities_identical():
    model = TwoLayerClassifier(6, 4, 3, learning_rate=0.1, momentum=0.9, seed=2)
    rng = np.random.default_rng(3)
    x, y = _batch(rng)
    # Accumulate some velocity first.
    step = model.compute_step(x, y)
    model.apply_gradients(step.gradients, update_feature=True)
    w1_before = model.params["W1"].copy()
    b1_before = model.params["b1"].copy()
    v1_before = model.velocities["W1"].copy()
    vb1_before = model.velocities["b1"].copy()

    step = model.compute_step(x, y)
    model.apply_gradients(step.gradients, update_feature=False)
    np.testing.assert_array_equal(model.params["W1"], w1_before)
    np.testing.assert_array_equal(model.params["b1"], b1_before)
    np.testing.assert_array_equal(model.velocities["W1"], v1_before)
    np.testing.assert_array_equal(model.velocities["b1"], vb1_before)
    # Head still moves.
    assert not np.allclose(model.velocities["W2"], np.zeros_like(model.velocities["W2"]))


def test_freeze_during_compute_means_head_only_commit():
    with tempfile.TemporaryDirectory() as tmp:
        manager = TrainingManager(_settings(tmp), CheckpointStore(_settings(tmp)))
        rng = np.random.default_rng(4)
        x, y = _batch(rng, d=6, k=3)
        params_before, vel_before = manager.snapshot_arrays()

        job = manager.submit_training(x, y, delay_seconds=0.3)
        # Freeze after the step started but before it commits.
        manager.set_frozen(True)
        manager.set_frozen(False)
        finished = manager.wait_for_job(job.job_id, timeout=5)

        assert finished.status == JobStatus.COMMITTED
        assert finished.feature_updated is False
        params_after, vel_after = manager.snapshot_arrays()
        np.testing.assert_array_equal(params_after["W1"], params_before["W1"])
        np.testing.assert_array_equal(params_after["b1"], params_before["b1"])
        np.testing.assert_array_equal(vel_after["W1"], vel_before["W1"])
        np.testing.assert_array_equal(vel_after["b1"], vel_before["b1"])
        assert not np.allclose(params_after["W2"], params_before["W2"])
        manager.shutdown()


def test_conflict_keeps_first_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        manager = TrainingManager(settings, CheckpointStore(settings))
        rng = np.random.default_rng(5)
        x1, y1 = _batch(rng, d=6, k=3)
        x2, y2 = _batch(rng, d=6, k=3)

        job_a = manager.submit_training(x1, y1, delay_seconds=0.3)
        job_b = manager.submit_training(x2, y2, delay_seconds=0.0)
        done_a = manager.wait_for_job(job_a.job_id, timeout=5)
        done_b = manager.wait_for_job(job_b.job_id, timeout=5)

        assert done_a.status == JobStatus.COMMITTED
        assert done_b.status == JobStatus.CONFLICT
        assert done_b.conflict_with_version == 1
        state = manager.state_snapshot()
        assert state["weights_version"] == 1
        # The checkpoint on disk must be version 1 as well.
        reloaded = TrainingManager(settings, CheckpointStore(settings))
        assert reloaded.state_snapshot()["weights_version"] == 1
        manager.shutdown()


def test_freeze_call_is_not_blocked_by_running_compute():
    with tempfile.TemporaryDirectory() as tmp:
        manager = TrainingManager(_settings(tmp), CheckpointStore(_settings(tmp)))
        rng = np.random.default_rng(6)
        x, y = _batch(rng, d=6, k=3)
        manager.submit_training(x, y, delay_seconds=0.5)
        import time
        time.sleep(0.15)
        start = time.monotonic()
        result = manager.set_frozen(True)
        elapsed = time.monotonic() - start
        assert elapsed < 0.1
        assert result["frozen"] is True
        assert result["in_flight_job_id"] is not None
        manager.shutdown()


def test_restart_resumes_last_committed_state_including_frozen_flag():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        manager = TrainingManager(settings, CheckpointStore(settings))
        rng = np.random.default_rng(8)
        x, y = _batch(rng, d=6, k=3)
        job = manager.submit_training(x, y, delay_seconds=0.0)
        manager.wait_for_job(job.job_id, timeout=5)
        manager.set_frozen(True)
        params, vels = manager.snapshot_arrays()
        manager.shutdown()

        restored = TrainingManager(settings, CheckpointStore(settings))
        p2, v2 = restored.snapshot_arrays()
        for name in params:
            np.testing.assert_array_equal(p2[name], params[name])
            np.testing.assert_array_equal(v2[name], vels[name])
        snap = restored.state_snapshot()
        assert snap["weights_version"] == 1
        assert snap["frozen"] is True
        assert snap["freeze_generation"] == 1
        restored.shutdown()


def test_unfrozen_step_after_freeze_reuses_preserved_momentum():
    with tempfile.TemporaryDirectory() as tmp:
        manager = TrainingManager(_settings(tmp), CheckpointStore(_settings(tmp)))
        rng = np.random.default_rng(9)
        x, y = _batch(rng, d=6, k=3)
        j1 = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(j1.job_id)
        _, v_before = manager.snapshot_arrays()
        assert np.abs(v_before["W1"]).sum() > 0

        manager.set_frozen(True)
        jf = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(jf.job_id)
        _, v_frozen = manager.snapshot_arrays()
        np.testing.assert_array_equal(v_frozen["W1"], v_before["W1"])

        manager.set_frozen(False)
        ju = manager.submit_training(x, y, 0.0)
        done = manager.wait_for_job(ju.job_id)
        assert done.feature_updated is True
        _, v_after = manager.snapshot_arrays()
        # Velocity continues from the preserved value instead of restarting at zero.
        assert np.abs(v_after["W1"]).sum() > np.abs(v_before["W1"]).sum()
        manager.shutdown()


def test_job_history_is_bounded():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp, max_job_history=3)
        manager = TrainingManager(settings, CheckpointStore(settings))
        rng = np.random.default_rng(10)
        x, y = _batch(rng, d=6, k=3)
        ids = []
        for _ in range(6):
            job = manager.submit_training(x, y, 0.0)
            ids.append(job.job_id)
            manager.wait_for_job(job.job_id)
        assert len(manager._jobs) == 3
        # Newest three survive, oldest three were evicted.
        assert all(job_id not in manager._jobs for job_id in ids[:3])
        assert all(job_id in manager._jobs for job_id in ids[3:])
        manager.shutdown()


# --------------------------------------------------------------------------- #
# Checkpoint write-failure semantics (unwritable data directory)
# --------------------------------------------------------------------------- #
def test_failed_training_write_keeps_last_successful_state():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        store = FlakyStore(settings, fail_attempts={2})
        manager = TrainingManager(settings, store)
        rng = np.random.default_rng(11)
        x, y = _batch(rng, d=6, k=3)

        good = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(good.job_id)
        assert good.status == JobStatus.COMMITTED
        params_good, vel_good = manager.snapshot_arrays()
        version_good = manager.state_snapshot()["weights_version"]
        last_good = manager.state_snapshot()["last_step"]

        bad = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(bad.job_id)
        assert bad.status == JobStatus.FAILED
        assert "检查点写入失败" in (bad.error or "")

        snap = manager.state_snapshot()
        params_now, vel_now = manager.snapshot_arrays()
        # Nothing observable moved: version, weights, momentum, last step.
        assert snap["weights_version"] == version_good
        assert snap["last_step"] == last_good
        for name in params_good:
            np.testing.assert_array_equal(params_now[name], params_good[name])
            np.testing.assert_array_equal(vel_now[name], vel_good[name])

        # Restart reads exactly the last successful checkpoint.
        manager.shutdown()
        restored = TrainingManager(settings, CheckpointStore(settings))
        p2, v2 = restored.snapshot_arrays()
        for name in params_good:
            np.testing.assert_array_equal(p2[name], params_good[name])
            np.testing.assert_array_equal(v2[name], vel_good[name])
        assert restored.state_snapshot()["weights_version"] == version_good
        assert restored.state_snapshot()["last_step"] == last_good
        # The half-written attempt left no temporary file behind.
        assert not [f for f in os.listdir(tmp) if f.startswith(".checkpoint-")]
        restored.shutdown()


def test_queued_step_on_same_version_still_commits_after_write_failure():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        store = FlakyStore(settings, fail_attempts={2, 3})
        manager = TrainingManager(settings, store)
        rng = np.random.default_rng(12)
        x, y = _batch(rng, d=6, k=3)

        good = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(good.job_id)
        version_good = manager.state_snapshot()["weights_version"]

        # Two steps queued while writes keep failing: both must fail, neither
        # may be misreported as a conflict and the version must never jump.
        jobs = [manager.submit_training(x, y, 0.0) for _ in range(2)]
        for job in jobs:
            done = manager.wait_for_job(job.job_id)
            assert done.status == JobStatus.FAILED
            assert done.base_version == version_good
        assert manager.state_snapshot()["weights_version"] == version_good

        # Writes recover (no more failing attempts): a step based on the still
        # current version commits cleanly instead of hitting a 409.
        again = manager.submit_training(x, y, 0.0)
        done = manager.wait_for_job(again.job_id)
        assert done.status == JobStatus.COMMITTED
        assert done.base_version == version_good
        assert done.committed_version == version_good + 1
        manager.shutdown()


def test_failed_freeze_write_keeps_last_successful_freeze_state():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        # Attempt 1: successful training step.  Attempt 2: failed freeze.
        # Attempt 3: a later successful freeze after recovery.
        store = FlakyStore(settings, fail_attempts={2})
        manager = TrainingManager(settings, store)
        rng = np.random.default_rng(13)
        x, y = _batch(rng, d=6, k=3)
        job = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(job.job_id)

        with pytest.raises(OSError):
            manager.set_frozen(True)
        snap = manager.state_snapshot()
        assert snap["frozen"] is False
        assert snap["freeze_generation"] == 0

        # Restart must also see the pre-failure freeze state.
        manager.shutdown()
        restored = TrainingManager(settings, CheckpointStore(settings))
        assert restored.get_frozen() is False
        assert restored.state_snapshot()["freeze_generation"] == 0

        # Once writes recover, the freeze persists and survives another restart.
        result = restored.set_frozen(True)
        assert result["transitioned"] is True
        assert result["freeze_generation"] == 1
        restored.shutdown()
        again = TrainingManager(settings, CheckpointStore(settings))
        assert again.get_frozen() is True
        assert again.state_snapshot()["freeze_generation"] == 1
        again.shutdown()


def test_failed_unfreeze_write_keeps_frozen_state_and_generation():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        # 1 train, 2 freeze (both succeed); 3 unfreeze fails.
        store = FlakyStore(settings, fail_attempts={3})
        manager = TrainingManager(settings, store)
        rng = np.random.default_rng(14)
        x, y = _batch(rng, d=6, k=3)
        job = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(job.job_id)
        manager.set_frozen(True)
        assert manager.get_frozen() is True
        with pytest.raises(OSError):
            manager.set_frozen(False)
        snap = manager.state_snapshot()
        assert snap["frozen"] is True
        assert snap["freeze_generation"] == 1

        # A step started before the failed unfreeze still commits head-only,
        # because the in-flight decision follows the last *successful* switch.
        manager.shutdown()
        restored = TrainingManager(settings, CheckpointStore(settings))
        assert restored.get_frozen() is True
        head_job = restored.submit_training(x, y, 0.0)
        done = restored.wait_for_job(head_job.job_id)
        assert done.status == JobStatus.COMMITTED
        assert done.feature_updated is False
        restored.shutdown()


def test_freeze_switch_during_compute_follows_last_successful_switch():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        # 1 train, 2 freeze succeed; 3 unfreeze FAILS while a step computes;
        # the step must still be head-only.
        store = FlakyStore(settings, fail_attempts={3})
        manager = TrainingManager(settings, store)
        rng = np.random.default_rng(15)
        x, y = _batch(rng, d=6, k=3)
        first = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(first.job_id)
        manager.set_frozen(True)
        params_before, vel_before = manager.snapshot_arrays()

        job = manager.submit_training(x, y, delay_seconds=0.3)
        # An unfreeze request arrives during compute but cannot be persisted.
        with pytest.raises(OSError):
            manager.set_frozen(False)
        done = manager.wait_for_job(job.job_id)
        assert done.status == JobStatus.COMMITTED
        assert done.feature_updated is False
        params_after, vel_after = manager.snapshot_arrays()
        np.testing.assert_array_equal(params_after["W1"], params_before["W1"])
        np.testing.assert_array_equal(params_after["b1"], params_before["b1"])
        np.testing.assert_array_equal(vel_after["W1"], vel_before["W1"])
        np.testing.assert_array_equal(vel_after["b1"], vel_before["b1"])
        assert manager.get_frozen() is True
        manager.shutdown()


def test_failed_reset_write_preserves_running_state_and_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        # 1 train succeeds; 2 reset fails.
        store = FlakyStore(settings, fail_attempts={2})
        manager = TrainingManager(settings, store)
        rng = np.random.default_rng(16)
        x, y = _batch(rng, d=6, k=3)
        job = manager.submit_training(x, y, 0.0)
        manager.wait_for_job(job.job_id)
        version_good = manager.state_snapshot()["weights_version"]
        params_good, _ = manager.snapshot_arrays()

        with pytest.raises(OSError):
            manager.reset()
        snap = manager.state_snapshot()
        assert snap["weights_version"] == version_good
        params_now, _ = manager.snapshot_arrays()
        for name in params_good:
            np.testing.assert_array_equal(params_now[name], params_good[name])

        manager.shutdown()
        restored = TrainingManager(settings, CheckpointStore(settings))
        assert restored.state_snapshot()["weights_version"] == version_good
        restored.shutdown()


def test_without_checkpoint_initial_state_is_served_and_persisted_on_first_save():
    with tempfile.TemporaryDirectory() as tmp:
        settings = _settings(tmp)
        assert not CheckpointStore(settings).exists()
        manager = TrainingManager(settings, CheckpointStore(settings))
        snap = manager.state_snapshot()
        assert snap["weights_version"] == 0
        assert snap["frozen"] is False
        assert snap["freeze_generation"] == 0
        assert snap["last_step"] is None
        rng = np.random.default_rng(17)
        x, y = _batch(rng, d=6, k=3)
        job = manager.submit_training(x, y, 0.0)
        done = manager.wait_for_job(job.job_id)
        assert done.status == JobStatus.COMMITTED
        assert done.committed_version == 1
        manager.shutdown()
        restored = TrainingManager(settings, CheckpointStore(settings))
        assert restored.state_snapshot()["weights_version"] == 1
        restored.shutdown()

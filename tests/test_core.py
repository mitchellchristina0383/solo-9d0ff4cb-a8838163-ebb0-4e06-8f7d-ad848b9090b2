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

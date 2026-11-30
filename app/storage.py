"""Atomic checkpoint persistence for the fine-tuning service.

A checkpoint is a single ``.npz`` file containing every model array plus a
small metadata block (weights version, frozen flag, freeze generation, ...).
Writes go to a temporary file in the same directory and are atomically renamed,
so a crash can never leave a half-written checkpoint behind.  On restart the
last successfully committed state is loaded again.

Failure semantics
-----------------
``save*`` is all-or-nothing: when the checkpoint directory is temporarily
unwritable (or any other ``OSError`` happens) the exception propagates *before*
the caller swaps any in-memory state, so a failed write can never make a query
or a restart observe state that was never durably saved.  The
``FT_FAIL_NEXT_SAVES`` environment knob makes the next N saves raise
synthetically -- it exists solely so the HTTP black-box tests can exercise the
unwritable-directory path without touching container permissions.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Optional

import numpy as np

from .config import Settings
from .model import ALL_PARAMS, TwoLayerClassifier

META_KEY = "meta_json"


class CheckpointStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.path = settings.checkpoint_path
        # Test/demo only: number of upcoming save() calls that must fail.
        # Decremented under the GIL; the state lock also serialises saves.
        self._remaining_failed_saves = max(0, settings.fail_next_saves)

    @property
    def remaining_failed_saves(self) -> int:
        return self._remaining_failed_saves

    def arm_failed_saves(self, count: int = 1) -> None:
        """Make the next ``count`` checkpoint writes raise ``OSError`` (test knob)."""
        self._remaining_failed_saves = max(0, int(count))

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def save(self, model: TwoLayerClassifier, metadata: Dict[str, Any]) -> None:
        self.save_arrays(model.export_arrays(), metadata)

    def save_arrays(self, arrays: Dict[str, np.ndarray], metadata: Dict[str, Any]) -> None:
        """Atomically persist an explicit array/metadata snapshot.

        Either the whole snapshot becomes the checkpoint or the on-disk file is
        left byte-for-byte untouched.  Any failure raises before ``os.replace``.
        """
        if self._remaining_failed_saves > 0:
            self._remaining_failed_saves -= 1
            raise OSError(
                "simulated checkpoint write failure "
                f"(FT_FAIL_NEXT_SAVES, {self._remaining_failed_saves} left)"
            )

        os.makedirs(self._settings.data_dir, exist_ok=True)
        payload = {**arrays, META_KEY: np.asarray(json.dumps(metadata, sort_keys=True))}
        # NamedTemporaryFile in the same directory keeps rename() atomic.
        fd, tmp_path = tempfile.mkstemp(
            prefix=".checkpoint-", suffix=".tmp", dir=self._settings.data_dir
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez(handle, **payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
            # Best-effort directory fsync so the rename is durable too.
            try:
                dir_fd = os.open(self._settings.data_dir, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:  # pragma: no cover - some filesystems disallow fsync
                pass
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def load(self, model: TwoLayerClassifier) -> Optional[Dict[str, Any]]:
        if not self.exists():
            return None
        with np.load(self.path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in ALL_PARAMS}
            arrays.update({f"v_{name}": data[f"v_{name}"] for name in ALL_PARAMS})
            model.load_arrays(arrays)
            metadata = json.loads(str(data[META_KEY]))
        return metadata

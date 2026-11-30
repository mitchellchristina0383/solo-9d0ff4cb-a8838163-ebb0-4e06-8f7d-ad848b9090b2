"""Atomic checkpoint persistence for the fine-tuning service.

A checkpoint is a single ``.npz`` file containing every model array plus a
small metadata block (weights version, frozen flag, freeze generation, ...).
Writes go to a temporary file in the same directory and are atomically renamed,
so a crash can never leave a half-written checkpoint behind.  On restart the
last successfully committed state is loaded again.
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

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def save(self, model: TwoLayerClassifier, metadata: Dict[str, Any]) -> None:
        os.makedirs(self._settings.data_dir, exist_ok=True)
        arrays = model.export_arrays()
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

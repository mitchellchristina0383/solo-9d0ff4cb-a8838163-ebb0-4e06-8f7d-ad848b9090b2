"""A two-layer classifier implemented with NumPy only.

Layer layout
------------
* ``layer1`` (the *feature layer*): ``W1``/``b1``, a fully connected layer with
  ReLU activation. It is the layer that can be frozen while only the classifier
  head is tuned.
* ``layer2`` (the *classification layer* / head): ``W2``/``b2`` producing class
  logits, trained with softmax cross-entropy.

The optimizer is mini-batch SGD with Polyak-style momentum.  Every trainable
parameter keeps its own velocity buffer.  When the feature layer is frozen for
a step, neither its weights nor its velocities are touched, so the velocity
that was accumulated before freezing is still there when it is unfrozen again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

FEATURE_PARAMS: Tuple[str, ...] = ("W1", "b1")
HEAD_PARAMS: Tuple[str, ...] = ("W2", "b2")
ALL_PARAMS: Tuple[str, ...] = FEATURE_PARAMS + HEAD_PARAMS


@dataclass
class StepResult:
    """Everything produced by one forward/backward pass before it is committed."""

    loss: float
    gradients: Dict[str, np.ndarray]
    num_samples: int
    num_classes: int


class TwoLayerClassifier:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        learning_rate: float,
        momentum: float,
        seed: int,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.momentum = momentum

        rng = np.random.default_rng(seed)
        # He initialisation for the ReLU layer; small Gaussian head.
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "W2": rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, num_classes)),
            "b2": np.zeros(num_classes),
        }
        # Momentum velocities, all starting at zero.
        self.velocities: Dict[str, np.ndarray] = {
            name: np.zeros_like(value) for name, value in self.params.items()
        }

    # ------------------------------------------------------------------ #
    # Forward / backward
    # ------------------------------------------------------------------ #
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        z1 = x @ self.params["W1"] + self.params["b1"]
        h = np.maximum(0.0, z1)
        logits = h @ self.params["W2"] + self.params["b2"]
        probs = _softmax(logits)
        cache = {"x": x, "z1": z1, "h": h, "probs": probs}
        return probs, cache

    def backward(self, cache: Dict[str, np.ndarray], y: np.ndarray) -> Dict[str, np.ndarray]:
        x, z1, h, probs = cache["x"], cache["z1"], cache["h"], cache["probs"]
        n = x.shape[0]

        one_hot = np.zeros((n, self.num_classes), dtype=np.float64)
        one_hot[np.arange(n), y] = 1.0
        dlogits = (probs - one_hot) / n

        grads: Dict[str, np.ndarray] = {
            "W2": h.T @ dlogits,
            "b2": dlogits.sum(axis=0),
        }
        dh = dlogits @ self.params["W2"].T
        dz1 = dh * (z1 > 0)
        grads["W1"] = x.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads

    def compute_step(self, x: np.ndarray, y: np.ndarray) -> StepResult:
        probs, cache = self.forward(x)
        n = x.shape[0]
        # Mean softmax cross-entropy, computed in a numerically stable way.
        loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
        grads = self.backward(cache, y)
        return StepResult(loss=loss, gradients=grads, num_samples=n, num_classes=self.num_classes)

    # ------------------------------------------------------------------ #
    # Optimizer
    # ------------------------------------------------------------------ #
    def _apply_one(self, name: str, grad: np.ndarray) -> None:
        velocity = self.velocities[name]
        # v := momentum * v + grad ;  theta := theta - lr * v
        velocity *= self.momentum
        velocity += grad
        self.params[name] -= self.learning_rate * velocity

    def apply_gradients(self, gradients: Dict[str, np.ndarray], update_feature: bool) -> None:
        """Commit one step.

        ``update_feature=False`` mirrors a frozen feature layer: only ``W2``/
        ``b2`` (and their velocities) change.  ``W1``/``b1`` and their
        velocities are deliberately left byte-for-byte untouched.
        """
        for name in HEAD_PARAMS:
            self._apply_one(name, gradients[name])
        if update_feature:
            for name in FEATURE_PARAMS:
                self._apply_one(name, gradients[name])

    def clone(self) -> "TwoLayerClassifier":
        """Return a deep, independent copy with identical params and velocities."""
        twin = TwoLayerClassifier(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            learning_rate=self.learning_rate,
            momentum=self.momentum,
            seed=0,
        )
        twin.params = {name: value.copy() for name, value in self.params.items()}
        twin.velocities = {name: value.copy() for name, value in self.velocities.items()}
        return twin

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(x)
        return probs.argmax(axis=1)

    # ------------------------------------------------------------------ #
    # (De)serialisation helpers used by the checkpoint store
    # ------------------------------------------------------------------ #
    def export_arrays(self) -> Dict[str, np.ndarray]:
        arrays: Dict[str, np.ndarray] = {}
        for name in ALL_PARAMS:
            arrays[name] = self.params[name].copy()
            arrays[f"v_{name}"] = self.velocities[name].copy()
        return arrays

    def load_arrays(self, arrays: Dict[str, np.ndarray]) -> None:
        for name in ALL_PARAMS:
            self.params[name] = np.array(arrays[name], dtype=np.float64)
            self.velocities[name] = np.array(arrays[f"v_{name}"], dtype=np.float64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)

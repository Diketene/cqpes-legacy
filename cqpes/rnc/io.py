"""Weight bridges for the RNC-LM engine (M0).

Two directions, both around the ``ParamSpec`` -> ``params`` dict:

* **Keras** -- for checkpoints and for the export path the repo already
  consumes (``ckpt/model_epoch_*_val_mse_*.weights.h5``).  Existing workspaces
  store their variables under a ``model/`` group because the trainer wrapped
  the network in ``ModelWrapper`` (``self.model = net``); a checkpoint can only
  be loaded with the same nesting, so :func:`checkpoint_shell` reproduces it.
* **equinox / jaxpip** -- the deployment path.  ``jaxpip``'s
  ``PolynomialNeuralNetwork`` uses ``eqx.nn.Linear``, whose weight is the
  *transpose* of Keras' kernel; :func:`to_equinox_weights` does that
  explicitly so the transpose exists in exactly one place.

TensorFlow and equinox are imported lazily: ``cqpes.rnc.io`` (and therefore the
whole engine) must stay importable in a pure-JAX environment.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .spec import ParamSpec, Params

__all__ = [
    "to_keras_weights",
    "from_keras_weights",
    "to_flat_weights",
    "from_flat_weights",
    "to_equinox_weights",
    "checkpoint_shell",
    "save_keras_checkpoint",
    "load_keras_checkpoint",
]


# --------------------------------------------------------------------------- #
# plain arrays (framework free)
# --------------------------------------------------------------------------- #
def to_keras_weights(params: Params, spec: ParamSpec) -> List[np.ndarray]:
    """Parameters in ``model.get_weights()`` order (W0, b0, W1, b1, ...)."""
    return [np.asarray(params[name]) for name in spec.flat_names()]


def from_keras_weights(weights: Sequence[Any], spec: ParamSpec) -> Params:
    """Inverse of :func:`to_keras_weights` (accepts TF tensors or arrays)."""
    names = spec.flat_names()
    shapes = spec.shapes()

    if len(weights) != len(names):
        raise ValueError(
            f"expected {len(names)} weight arrays for {spec}, got {len(weights)}"
        )

    params: Params = {}
    for name, array in zip(names, weights):
        array = np.asarray(array)

        if tuple(array.shape) != shapes[name]:
            raise ValueError(
                f"{name}: expected shape {shapes[name]}, got {array.shape}"
            )

        params[name] = array

    return params


def to_flat_weights(params: Params, spec: ParamSpec) -> np.ndarray:
    """1-D concatenation in :meth:`ParamSpec.flat_names` order (numpy)."""
    return np.concatenate([np.ravel(np.asarray(params[n])) for n in spec.flat_names()])


def from_flat_weights(flat: np.ndarray, spec: ParamSpec) -> Params:
    """Inverse of :func:`to_flat_weights`."""
    flat = np.asarray(flat).reshape(-1)
    slices = spec.flat_slices()
    shapes = spec.shapes()

    return {n: flat[slices[n]].reshape(shapes[n]) for n in spec.flat_names()}


def to_equinox_weights(
    params: Params,
    spec: ParamSpec,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Per-layer ``(kernel.T, bias)`` -- ``eqx.nn.Linear``'s layout.

    This is the *only* place the transpose happens; ``jaxpip``'s export code
    does the same thing inline (``W_jax = W_keras.T``).
    """
    return [
        (np.asarray(params[f"W{i}"]).T, np.asarray(params[f"b{i}"]))
        for i in range(spec.n_layers)
    ]


# --------------------------------------------------------------------------- #
# Keras checkpoint I/O (lazy TF)
# --------------------------------------------------------------------------- #
def _build_keras_model(spec: ParamSpec) -> Any:
    import tensorflow as tf

    model = tf.keras.Sequential()
    model.add(tf.keras.Input(shape=(spec.input_dim,)))

    for i in range(spec.n_layers):
        model.add(
            tf.keras.layers.Dense(
                units=spec.widths[i + 1],
                activation=spec.activation if i < spec.n_layers - 1 else "linear",
            )
        )

    return model


def checkpoint_shell(spec: ParamSpec, model: Optional[Any] = None) -> Any:
    """A ``keras.Model`` that reproduces the legacy ``ModelWrapper`` nesting.

    Checkpoints written by ``cqpes train`` (v2.4 and earlier) keep their
    variables under ``model/...`` because the trainer wrapped the network as
    ``ModelWrapper(model)``.  ``load_weights`` is name-based, so a bare
    ``Sequential`` cannot read them; this shell adds exactly that one level.
    """
    import tensorflow as tf

    inner = _build_keras_model(spec) if model is None else model

    class _Shell(tf.keras.Model):
        def __init__(self, wrapped):
            super().__init__()
            self.model = wrapped

        def call(self, inputs, training=None, mask=None):
            return self.model(inputs, training=training)

    shell = _Shell(inner)
    shell.build((None, spec.input_dim))

    return shell


def save_keras_checkpoint(
    params: Params,
    spec: ParamSpec,
    path: str,
) -> str:
    """Write ``params`` as a legacy-compatible ``*.weights.h5``."""
    shell = checkpoint_shell(spec)
    shell.model.set_weights(to_keras_weights(params, spec))

    directory = os.path.dirname(os.path.abspath(path))

    if directory:
        os.makedirs(directory, exist_ok=True)

    shell.save_weights(path)

    return path


def load_keras_checkpoint(path: str, spec: ParamSpec) -> Params:
    """Read a legacy ``*.weights.h5`` (with the ``model/`` nesting) into params."""
    shell = checkpoint_shell(spec)
    shell.load_weights(path)

    return from_keras_weights(shell.model.get_weights(), spec)

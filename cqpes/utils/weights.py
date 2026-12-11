"""Checkpoint/weight bridge: the legacy ``model/`` nesting (and the Keras-2 trap).

Every checkpoint written by ``cqpes train`` -- v2.4/v2.5 with the TF engine and
v3 with the JAX engine -- keeps its variables under a ``model/`` group, because
the training wrapper always held the network as ``wrapper.model``.  Loading is
by name, so a bare ``Sequential`` cannot read those files: it needs the same one
level of nesting.  This module is that shell, plus the two helpers the
pipelines use.

It also owns :func:`keras2`, the *only* place that decides which Keras API to
speak.  Importing ``cqpes.rnc.io`` (the JAX path) must not depend on
``cqpes._env._setup_tensorflow`` having swapped ``sys.modules["keras"]``: a bare
``import keras`` is Keras 3, whose ``save_weights`` writes
``layers/<model>/vars`` instead of ``model/layers/<layer>/vars`` and silently
breaks every ``cqpes test``/``export``/``transfer`` load.

TensorFlow is imported lazily: nothing here is needed by the JAX training loop.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence

__all__ = ["keras2", "wrap_model", "save_weights", "load_weights_into"]


def keras2() -> Any:
    """The Keras 2 API module (``tf_keras`` when available)."""
    try:
        import tf_keras as keras
    except ImportError:  # pragma: no cover - plain TF installs
        from tensorflow import keras

    return keras


def wrap_model(model: Any) -> Any:
    """Wrap ``model`` one level deep so its variables live under ``model/``.

    The returned object is a ``keras.Model`` whose only sublayer is
    ``wrapper.model``; this reproduces the naming of the original
    ``cqpes.lm.model.ModelWrapper`` without importing the retired engine.
    """
    keras = keras2()

    class _LegacyCheckpointShell(keras.Model):
        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self.model = wrapped

        def call(self, inputs, training=None, mask=None):
            return self.model(inputs, training=training)

    shell = _LegacyCheckpointShell(model)

    input_shape = getattr(model, "input_shape", None)

    if input_shape is not None and None not in tuple(input_shape):
        shell.build((None, *tuple(input_shape)[1:]))

    return shell


def save_weights(
    model: Any,
    path: str,
    weights: Optional[Sequence[Any]] = None,
) -> str:
    """Write ``model``'s weights under the legacy nesting.

    Args:
        model: the (bare) network.
        path: destination ``*.weights.h5``.
        weights: optional explicit weight list (``get_weights()`` order); when
            omitted the model's current weights are used.
    """
    shell = wrap_model(model)

    if weights is not None:
        shell.model.set_weights(weights)

    directory = os.path.dirname(os.path.abspath(path))

    if directory:
        os.makedirs(directory, exist_ok=True)

    shell.save_weights(path)

    return path


def load_weights_into(
    model: Any,
    path: str,
    input_shape: Optional[tuple] = None,
) -> Any:
    """Load a legacy checkpoint into ``model``; returns the wrapper that holds it.

    The wrapper is returned (not just the model) so callers can keep using
    ``wrapper(...)`` for a forward pass, exactly like the old ``ModelWrapper``.
    """
    shell = wrap_model(model)

    if input_shape is not None:
        shell.build(input_shape)

    shell.load_weights(path)

    return shell

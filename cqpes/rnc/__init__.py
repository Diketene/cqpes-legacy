"""RNC-LM v3 engine -- M0 (spec + functional + io).

This package is the JAX replacement for the TensorFlow training path.  Nothing
here trains anything yet (M0 is the base layer); it provides:

* :mod:`cqpes.rnc.spec` -- a pure-data network description,
* :mod:`cqpes.rnc.functional` -- forward / (weighted) residual / Taylor
  coefficients along an RNC curve,
* :mod:`cqpes.rnc.io` -- Keras checkpoint and equinox/``jaxpip`` weight bridges.

Why JAX: ``jax.experimental.jet`` gives exact high-order derivatives along the
curve, which TF cannot do (nested ``ForwardAccumulator`` returns first order
only).  See ``~/notes/rnc-lm/plan.typ`` for the full rationale.

Importing this package initialises JAX for float64 before any array is created
(``jax_enable_x64`` must be set early); this mirrors ``cqpes._env._setup_jax``.
"""

from cqpes._env import _setup_jax

_setup_jax()

from . import functional, io, spec  # noqa: E402

__all__ = ["functional", "io", "spec"]
__version__ = "3.0.0-m0"

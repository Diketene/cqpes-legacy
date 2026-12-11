"""Configuration schema of the RNC-LM engine (M3, "fields first").

The engine keeps the *config key* ``"rnc-lm"`` but the field set is rebuilt
around what the JAX engine actually needs.  Three rules:

* **keep** a field name when its meaning has not changed
  (``rnc_order``, ``eta_acc``, ``max_t_retries``, ``adaptive_scaling``,
  ``fletcher``);
* **rename** when the meaning survived but the name was tied to the old
  implementation (``jacobian_max_num_rows`` -> ``gn_chunk``,
  ``lambda_min`` -> ``lambda_floor``; the old names are accepted as aliases
  with a ``DeprecationWarning``);
* **hard-error** when the old field cannot mean anything any more
  (``fd_h_rel`` -- the engine has exact Taylor coefficients, not finite
  differences).

Two parsing modes exist because ``TrainConfig.from_json`` serves two very
different inputs:

* ``strict=True`` -- a hand-written ``train.json``: unknown or removed fields
  are errors (a silently dropped ``rnc_order`` would make the user believe they
  are running a 4th-order curve);
* ``strict=False`` -- a *workspace snapshot* written by ``asdict(TrainConfig)``
  in an older version: removed fields are dropped with a warning.  Hard errors
  here would make every pre-3.0 workspace unreadable by ``export``/``test``/
  ``transfer``.

This module is framework free (no jax, no TF): it produces
:class:`cqpes.rnc.driver.MinimizeConfig` / :class:`cqpes.rnc.controller.ControllerConfig`
and nothing else.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .controller import ControllerConfig
    from .driver import MinimizeConfig

__all__ = ["RNCConfig", "ALIASES", "REMOVED", "UNSUPPORTED"]

#: legacy name -> canonical name (accepted with a DeprecationWarning)
ALIASES: Dict[str, str] = {
    "jacobian_max_num_rows": "gn_chunk",
    "lambda_min": "lambda_floor",
}

#: fields that no longer have a meaning (strict: error, lenient: dropped)
REMOVED: Dict[str, str] = {
    "fd_h_rel": (
        "the engine uses exact Taylor-mode coefficients (jax.experimental.jet), "
        "so there is no finite-difference step to tune"
    ),
}

#: field -> {legacy value: reason} (accepted only with the listed values)
UNSUPPORTED: Dict[str, Dict[str, str]] = {
    "step_control": {
        "classic": (
            "the RNC engine only implements the trust-ratio step control; for "
            "classic LM keep the 'lm' key (upstream tf_levenberg_marquardt)"
        )
    },
    "solve_method": {
        "solve": "the engine always factors G with Cholesky (factorization reuse)",
        "lstsq": "the engine always factors G with Cholesky (factorization reuse)",
    },
}

ORDERS = range(1, 7)


@dataclass(frozen=True)
class RNCConfig:
    """Canonical ``"rnc-lm"`` schema.

    Attributes:
        rnc_order: truncation order ``K`` of the RNC curve (1..6).  ``1`` is the
            plain LM step realized with the trust-ratio step control.
        accept: ``"strict"`` (paper: ``rho > eta_acc``) or ``"any_decrease"``
            (any real loss decrease; what the TF engine did for ``K = 1``).
        eta_acc: acceptance threshold for the trust ratio.
        beta_min, beta_max: curve-length contraction bounds (Eq. 38).
        max_t_retries: curve-length trials per direction before damping grows.
        inc_factor, dec_factor: damping factors (paper Eq. 40 uses 2 and 3).
        t_guess: ``"one"`` follows the paper (each new curve is first tried at
            t = 1); ``"quadratic"`` predicts the curve length from the
            objective's Taylor coefficients before the first trial (what the
            v2.4 engine did: fewer wasted curve evaluations, slightly different
            step).
        t_guess_floor: lower bound of that prediction.
        lambda_floor: floor of the ``lambda / dec_factor`` branch.
        lambda_hard_min: hard lower bound of ``lambda``.
        lambda_max: upper bound; reaching it stops the fit.
        lam0: initial damping factor.
        adaptive_scaling: measure ``lambda`` in units of ``max(diag(J^T J))``.
        fletcher: use ``D = diag(J^T J)`` instead of ``D = I``.
        gn_scale: multiplier of ``J^T J`` and the right-hand side; ``None``
            means ``1/M`` (objective ``1/2 mean(r^2)``), ``1.0`` means the
            paper's ``C = 1/2 ||r||^2``.
        gn_chunk: batch size used when accumulating ``J^T J`` (``None``: one
            pass, which keeps the whole Jacobian in memory).
        jit: compile the heavy part of an epoch (assembly + coefficient
            recursion + trial loss).  Numerically identical (pinned by a test),
            but several times faster; it requires ``alpha_gn=None`` and
            ``fletcher=False``.
        alpha_gn: optional per-order norm cap of ``||c_n|| / n!`` relative to
            ``||c_1||``; a scalar applies to every order ``n >= 2``, a sequence
            is indexed by ``n`` (0 or ``None`` disables).  Off by default: an
            ill-conditioned ``G`` can amplify ``b_n`` along near-null
            directions, but the cap also limits the benefit of high orders.
    """

    rnc_order: int = 2
    accept: str = "strict"
    eta_acc: float = 0.1
    beta_min: float = 0.3
    beta_max: float = 0.5
    max_t_retries: int = 3
    inc_factor: float = 2.0
    dec_factor: float = 3.0
    t_guess: str = "one"
    t_guess_floor: float = 0.05
    lambda_floor: float = 1e-8
    lambda_hard_min: float = 1e-10
    lambda_max: float = 1e10
    lam0: float = 1e-3
    adaptive_scaling: bool = True
    fletcher: bool = False
    gn_scale: Optional[float] = None
    gn_chunk: Optional[int] = None
    jit: bool = True
    alpha_gn: Optional[Tuple[float, ...]] = None

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        if not isinstance(self.rnc_order, int) or self.rnc_order not in ORDERS:
            raise ValueError(
                f"rnc_order must be an integer in {list(ORDERS)}, got {self.rnc_order!r}"
            )

        if self.accept not in ("strict", "any_decrease"):
            raise ValueError(
                f"accept must be 'strict' or 'any_decrease', got {self.accept!r}"
            )

        if self.eta_acc < 0.0:
            raise ValueError(f"eta_acc must be >= 0, got {self.eta_acc}")

        if not 0.0 < self.beta_min < self.beta_max < 1.0:
            raise ValueError(
                "beta bounds must satisfy 0 < beta_min < beta_max < 1, got "
                f"{self.beta_min} / {self.beta_max}"
            )

        if self.max_t_retries < 0:
            raise ValueError("max_t_retries must be >= 0")

        if self.t_guess not in ("one", "quadratic"):
            raise ValueError(
                f"t_guess must be 'one' or 'quadratic', got {self.t_guess!r}"
            )

        if not 0.0 < self.t_guess_floor < 1.0:
            raise ValueError("t_guess_floor must be in (0, 1)")

        if self.inc_factor <= 1.0 or self.dec_factor <= 1.0:
            raise ValueError(
                "inc_factor and dec_factor must be > 1 (they are multipliers / "
                f"divisors of lambda), got {self.inc_factor} / {self.dec_factor}"
            )

        if self.lam0 < 0.0:
            raise ValueError("lam0 must be non-negative")

        if not 0.0 <= self.lambda_hard_min <= self.lambda_floor <= self.lambda_max:
            raise ValueError(
                "lambda bounds must satisfy 0 <= lambda_hard_min <= lambda_floor "
                f"<= lambda_max, got {self.lambda_hard_min} / {self.lambda_floor} "
                f"/ {self.lambda_max}"
            )

        if self.gn_scale is not None and self.gn_scale <= 0.0:
            raise ValueError("gn_scale must be positive or None")

        if self.gn_chunk is not None and int(self.gn_chunk) < 1:
            raise ValueError("gn_chunk must be a positive integer or None")

        if self.alpha_gn is not None:
            caps = self.alpha_gn

            if any(float(c) < 0.0 for c in caps):
                raise ValueError("alpha_gn entries must be non-negative")

    # ------------------------------------------------------------------ #
    # conversions
    # ------------------------------------------------------------------ #
    def to_controller(self) -> "ControllerConfig":
        # imported here so that `cqpes.types.train` can parse a config without
        # pulling jax in (this module stays framework free)
        from .controller import ControllerConfig

        return ControllerConfig(
            accept=self.accept,  # type: ignore[arg-type]
            eta_acc=self.eta_acc,
            beta_min=self.beta_min,
            beta_max=self.beta_max,
            max_t_retries=self.max_t_retries,
            inc_factor=self.inc_factor,
            dec_factor=self.dec_factor,
            t_guess=self.t_guess,
            t_guess_floor=self.t_guess_floor,
            lam_floor=self.lambda_floor,
            lam_min=self.lambda_hard_min,
            lam_max=self.lambda_max,
        )

    def to_minimize(self) -> "MinimizeConfig":
        from .driver import MinimizeConfig

        return MinimizeConfig(
            order=self.rnc_order,
            lam0=self.lam0,
            controller=self.to_controller(),
            fletcher=self.fletcher,
            adaptive_scaling=self.adaptive_scaling,
            scale=self.gn_scale,
            alpha_n=self.alpha_gn,
            gn_chunk=self.gn_chunk,
            jit=self.jit,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Canonical names only (aliases never leak into a new snapshot)."""
        out = asdict(self)

        if out["alpha_gn"] is not None:
            out["alpha_gn"] = list(out["alpha_gn"])

        return out

    # ------------------------------------------------------------------ #
    # parsing
    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(
        cls,
        raw: Optional[Mapping[str, Any]],
        strict: bool = True,
    ) -> "RNCConfig":
        """Parse a ``"rnc-lm"`` block.

        Args:
            raw: the JSON/dict block (``None`` or ``{}`` -> defaults).
            strict: hand-written config (errors on unknown/removed fields) vs
                workspace snapshot (drops them with a warning).

        Raises:
            ValueError: unknown field in strict mode, a removed field in strict
                mode, or a legacy value with no equivalent in the new engine.
        """
        raw = dict(raw or {})
        kwargs: Dict[str, Any] = {}

        # legacy names first, so a canonical name always wins
        for legacy, canonical in ALIASES.items():
            if legacy in raw:
                value = raw.pop(legacy)

                if canonical in raw:
                    warnings.warn(
                        f"rnc-lm: both '{legacy}' (legacy) and '{canonical}' "
                        f"given; '{canonical}' wins",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                    continue

                warnings.warn(
                    f"rnc-lm: '{legacy}' is deprecated, use '{canonical}'",
                    DeprecationWarning,
                    stacklevel=2,
                )
                raw[canonical] = value

        # legacy K=2-only gate -> per-order caps
        if "alpha_ga" in raw:
            alpha_ga = float(raw.pop("alpha_ga"))
            warnings.warn(
                "rnc-lm: 'alpha_ga' is deprecated, use 'alpha_gn' (scalar or "
                "per-order list); the legacy value is applied to order 2 only",
                DeprecationWarning,
                stacklevel=2,
            )

            if "alpha_gn" not in raw:
                order = int(raw.get("rnc_order", cls.rnc_order))
                caps = [0.0] * max(order - 1, 1)
                caps[1] = alpha_ga  # index 1 -> c_2
                raw["alpha_gn"] = caps

        # fields that cannot mean anything any more
        for name, reason in REMOVED.items():
            if name not in raw:
                continue

            if strict:
                raise ValueError(
                    f"rnc-lm: field '{name}' was removed ({reason}). "
                    "Delete it from the config."
                )

            warnings.warn(
                f"rnc-lm: ignoring removed field '{name}' ({reason})",
                DeprecationWarning,
                stacklevel=2,
            )
            raw.pop(name)

        # legacy *values* without an equivalent: an error when training (the
        # caller asked for something this engine cannot do), a warning when
        # reading a snapshot (the value is irrelevant for export/test)
        for name, mapping in UNSUPPORTED.items():
            if name not in raw:
                continue

            value = raw.pop(name)

            if str(value) not in mapping:
                continue

            reason = mapping[str(value)]

            if strict:
                raise ValueError(
                    f"rnc-lm: {name}={value!r} is not supported -- {reason}"
                )

            warnings.warn(
                f"rnc-lm: ignoring {name}={value!r} ({reason})",
                DeprecationWarning,
                stacklevel=2,
            )

        valid = {f.name for f in fields(cls)}

        for key, value in raw.items():
            if key not in valid:
                if strict:
                    raise ValueError(
                        f"rnc-lm: unknown field '{key}'. Valid fields: "
                        f"{sorted(valid)}"
                    )

                warnings.warn(
                    f"rnc-lm: ignoring unknown field '{key}'",
                    DeprecationWarning,
                    stacklevel=2,
                )
                continue

            kwargs[key] = value

        if "alpha_gn" in kwargs and kwargs["alpha_gn"] is not None:
            cap = kwargs["alpha_gn"]

            if isinstance(cap, (int, float)):
                order = int(kwargs.get("rnc_order", cls.rnc_order))
                kwargs["alpha_gn"] = tuple(float(cap) for _ in range(max(order - 1, 1)))
            else:
                kwargs["alpha_gn"] = tuple(float(c) for c in cap)

        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str, strict: bool = True) -> "RNCConfig":
        """Read a whole ``train.json`` and pick its ``"rnc-lm"`` block."""
        import json
        import os

        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            payload = json.load(f)

        block = payload.get("rnc-lm", payload.get("rnc_lm"))

        return cls.from_dict(block, strict=strict)

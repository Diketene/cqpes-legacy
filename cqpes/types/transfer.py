"""Configuration types for direct transfer learning (TL) of a CQPES PES.

The TL stage starts from a trained (parent) PIP-NN and refines it against a
small high-level data set while keeping the global representation learned by
the parent model.  In the default configuration only the final linear layer
is unfrozen, i.e. the high-level correction must be expressible (to a good
approximation) as an affine map of the frozen penultimate features.

Typical usage::

    {
        "parent": "runs/F1_20261202_001621",
        "data":   "runs/high_level/data",
        "workdir": "runs/F1_TL",
        "transfer": {
            "unfreeze_last": 1
        },
        "fit": {"lr": 0.5, "epoch": 1000, "batch_size": -1},
        "rnc-lm": {
            "adaptive_scaling": false,
            "fletcher": false,
            "solve_method": "solve",
            "jacobian_max_num_rows": 500,
            "step_control": "trust_ratio",
            "rnc_order": 2,
            "eta_acc": 0.1,
            "max_t_retries": 3,
            "fd_h_rel": 1e-05,
            "alpha_ga": 0.75,
            "lambda_min": 0.01
        },
        "split": [0.9, 0.05, 0.05]
    }

Optional energy weighting is provided by a pluggable ``weighting.py`` file
(same file format and same semantics as ``cqpes train -w``), not by fields in
this config.  The weights enter the residual (``r = sqrt(w) * (y - pred)``), so
the fit is a weighted least squares -- identical to ``cqpes train``::

    cqpes transfer transfer.json -w weighting.py

The LM engine must be specified here as either ``rnc-lm`` or ``lm``: the
parent ``train.json`` settings are **not** inherited.  A configuration tuned
for the full network (thousands of parameters, dense and well-conditioned
Jacobian) is not a valid optimizer for a 33-65 parameter linear head on
frozen, strongly collinear features.  In particular the parent's
``lambda_min`` is typically small enough to be a no-op (the engine's internal
``min_value = 1e-10`` overrides it), which silently removes the only variance
control the transfer fit has.  See ``_warn_inert_lambda_min`` in
``cqpes/pipeline/transfer.py``.
"""

import json
import os
import warnings
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Literal, Optional

from .train import (
    FitConfig,
    LMConfig,
    NetworkConfig,
    RNCLMConfig,
    _filter_kwargs,
)


@dataclass
class TransferOptions:
    """Options controlling which part of the parent network is refined."""

    # number of trailing Dense layers to unfreeze:
    #   1 -> only the output Dense(hidden -> 1)  (paper default)
    #   2 -> the last hidden Dense + the output Dense
    unfreeze_last: int = 1

    # Optional per-sample weighting is not configured here: pass a
    # ``weighting.py`` file with ``cqpes transfer ... -w weighting.py``
    # (same mechanism as ``cqpes train -w``).  Without it, uniform weighting
    # is used.

    # where to take the parent weights from:
    #   "auto"      -> ckpt/*.h5, then cpp_header/*.inc, then export/model.h5,
    #                  then export/*.eqx
    #   "ckpt" | "cpp_header" | "h5" | "jaxpip"
    init_from: Literal["auto", "ckpt", "cpp_header", "h5", "jaxpip"] = "auto"

    # Optional JaxPIP basis (.json.gz) used only when the parent weights are
    # loaded from an exported .eqx file.  Normally auto-detected next to the
    # parent workspace.
    basis: Optional[str] = None

    # Re-use the parent p_min/p_max/V_min/V_max scaling.  This must stay True
    # for transfer learning: the frozen trunk was fitted in that scaled space.
    use_parent_scaling: bool = True

    # Optional relative weight of a force block (only used when the
    # high-level data contains forces).
    force_weight: float = 1.0


@dataclass
class TransferConfig:
    parent: str = field(metadata={"must_exist": True})
    data: str = field(metadata={"must_exist": True})
    workdir: str = field(metadata={"must_not_exist": False})

    transfer: TransferOptions = field(default_factory=TransferOptions)

    # optimizer settings for the TL refit; exactly one of lm / rnc_lm is
    # required (the parent's engine configuration is never inherited).
    fit: FitConfig = field(
        default_factory=lambda: FitConfig(lr=0.5, epoch=1000, batch_size=-1)
    )
    lm: Optional[LMConfig] = None
    rnc_lm: Optional[RNCLMConfig] = None

    split: List[float] = field(default_factory=lambda: [0.9, 0.05, 0.05])

    # optional parent network override (otherwise read from parent train.json
    # or export/model_info.json)
    network: Optional[NetworkConfig] = None

    def __post_init__(self) -> None:
        for f in fields(self):
            val = getattr(self, f.name)

            if not isinstance(val, str):
                continue

            if ("must_exist" in f.metadata) or ("must_not_exist" in f.metadata):
                abs_val = os.path.abspath(val)
                setattr(self, f.name, abs_val)

                if f.metadata.get("must_exist") and not os.path.exists(abs_val):
                    raise FileNotFoundError(
                        f"[{f.name}] Path '{abs_val}' not found."
                    )

        if len(self.split) != 3:
            raise ValueError(
                f"split must contain exactly 3 elements "
                f"(Train, Valid, Test), got {len(self.split)}"
            )

        if abs(sum(self.split) - 1.0) > 1.0e-8:
            raise ValueError(
                f"split fractions must sum to 1.0, got {sum(self.split)}"
            )

        if self.transfer.unfreeze_last <= 0:
            raise ValueError("transfer.unfreeze_last must be a positive integer.")

        if self.lm is not None and self.rnc_lm is not None:
            raise ValueError(
                'Config cannot specify both "lm" and "rnc-lm": '
                "the two LM engines are mutually exclusive. Pick one."
            )

        if self.lm is None and self.rnc_lm is None:
            raise ValueError(
                'transfer.json must contain an "rnc-lm" or an "lm" block.  '
                "The parent train.json optimizer settings are not inherited: "
                "a full-network configuration does not regularize a small "
                "linear head on frozen (collinear) features.  Use "
                'lambda_min ~ 1e-2 for the default 33-65 parameter head.'
            )

    @classmethod
    def from_json(
        cls,
        config_json: str,
    ) -> "TransferConfig":
        if not os.path.exists(config_json):
            raise FileNotFoundError(f"Config file not found: {config_json}")

        with open(config_json, "r") as f:
            d: Dict[str, Any] = json.load(f)

        lm_raw = d.get("lm")
        # Accept both the documented "rnc-lm" spelling and the dataclass
        # field name "rnc_lm" written by ExperimentWorkspace.backup_artifacts.
        rnc_raw = d.get("rnc-lm", d.get("rnc_lm"))

        if isinstance(lm_raw, dict) and not lm_raw:
            lm_raw = None

        if isinstance(rnc_raw, dict) and not rnc_raw:
            rnc_raw = None

        if lm_raw is not None and rnc_raw is not None:
            raise ValueError(
                'Config cannot specify both "lm" and "rnc-lm": '
                "the two LM engines are mutually exclusive. Pick one."
            )

        lm = LMConfig(**_filter_kwargs(LMConfig, lm_raw)) if lm_raw else None
        rnc_lm = (
            RNCLMConfig(**_filter_kwargs(RNCLMConfig, rnc_raw))
            if rnc_raw
            else None
        )

        network_raw = d.get("network")
        network = (
            NetworkConfig(**_filter_kwargs(NetworkConfig, network_raw))
            if network_raw
            else None
        )

        transfer_raw = d.get("transfer", {})
        unknown = sorted(
            set(transfer_raw) - {f.name for f in fields(TransferOptions)}
        )
        if unknown:
            warnings.warn(
                "Unknown key(s) in 'transfer' ignored: "
                + ", ".join(unknown)
                + ".  Sample weighting is now supplied via "
                "'cqpes transfer ... -w weighting.py'."
            )

        return cls(
            parent=d["parent"],
            data=d["data"],
            workdir=d["workdir"],
            transfer=TransferOptions(
                **_filter_kwargs(TransferOptions, transfer_raw)
            ),
            fit=FitConfig(**_filter_kwargs(FitConfig, d.get("fit", {}))),
            lm=lm,
            rnc_lm=rnc_lm,
            split=d.get("split", [0.9, 0.05, 0.05]),
            network=network,
        )

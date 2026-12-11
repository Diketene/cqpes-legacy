"""M3 (third slice): the ``"rnc-lm"`` config schema.

Two parsing modes, because ``TrainConfig.from_json`` serves hand-written configs
and workspace snapshots alike:

* ``strict=True``  -- training: unknown / removed / unsupported fields are errors;
* ``strict=False`` -- ``export``/``test``/``transfer`` reading an old snapshot:
  everything unusable is dropped with a ``DeprecationWarning``.

The field rules are: keep unchanged names, rename the ones whose meaning survived
(``jacobian_max_num_rows`` -> ``gn_chunk``, ``lambda_min`` -> ``lambda_floor``),
hard-error on the ones that lost their meaning (``fd_h_rel``).

Run::

    python -m unittest discover -s tests -v
"""

import json
import os
import tempfile
import unittest
import warnings

from cqpes.rnc.config import RNCConfig
from cqpes.rnc.controller import ControllerConfig
from cqpes.rnc.driver import MinimizeConfig

#: the block documented for v2.4 (README "rnc-lm" example + transfer example)
LEGACY_BLOCK = {
    "adaptive_scaling": True,
    "fletcher": False,
    "solve_method": "solve",
    "jacobian_max_num_rows": 500,
    "step_control": "trust_ratio",
    "rnc_order": 4,
    "eta_acc": 0.1,
    "max_t_retries": 3,
    "fd_h_rel": 1e-05,
    "alpha_ga": 0.75,
    "lambda_min": 1e-08,
}


def _parse(raw, strict):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = RNCConfig.from_dict(raw, strict=strict)

    return cfg, [str(w.message) for w in caught]


class DefaultsTest(unittest.TestCase):
    def test_matches_engine_defaults(self):
        cfg = RNCConfig()
        mini = cfg.to_minimize()
        default = MinimizeConfig()

        self.assertEqual(mini.order, default.order)
        self.assertEqual(mini.lam0, default.lam0)
        self.assertEqual(mini.fletcher, default.fletcher)
        self.assertEqual(mini.adaptive_scaling, default.adaptive_scaling)
        self.assertEqual(mini.scale, default.scale)
        self.assertEqual(mini.alpha_n, default.alpha_n)
        self.assertEqual(mini.controller, default.controller)

        # `jit` is a Trainer feature (the generic driver cannot trace its
        # Python control flow), so the engine defaults to compiling while the
        # bare `MinimizeConfig` does not.
        self.assertTrue(mini.jit)
        self.assertFalse(default.jit)

    def test_roundtrip_is_canonical(self):
        cfg = RNCConfig(rnc_order=3, accept="any_decrease", gn_chunk=64)
        dumped = cfg.to_dict()

        for legacy in ("jacobian_max_num_rows", "lambda_min", "alpha_ga", "fd_h_rel"):
            self.assertNotIn(legacy, dumped)

        self.assertEqual(RNCConfig.from_dict(dumped), cfg)

    def test_to_minimize_wires_everything(self):
        cfg = RNCConfig(
            rnc_order=4,
            accept="any_decrease",
            eta_acc=0.2,
            beta_min=0.2,
            beta_max=0.4,
            max_t_retries=2,
            inc_factor=4.0,
            dec_factor=5.0,
            lambda_floor=1e-6,
            lambda_hard_min=1e-12,
            lambda_max=1e8,
            lam0=1e-2,
            adaptive_scaling=False,
            fletcher=True,
            gn_scale=1.0,
            alpha_gn=(0.0, 0.5, 0.5),
        )
        mini = cfg.to_minimize()

        self.assertEqual(mini.order, 4)
        self.assertEqual(mini.lam0, 1e-2)
        self.assertFalse(mini.adaptive_scaling)
        self.assertTrue(mini.fletcher)
        self.assertEqual(mini.scale, 1.0)
        self.assertEqual(tuple(mini.alpha_n), (0.0, 0.5, 0.5))
        self.assertEqual(
            mini.controller,
            ControllerConfig(
                accept="any_decrease",
                eta_acc=0.2,
                beta_min=0.2,
                beta_max=0.4,
                max_t_retries=2,
                inc_factor=4.0,
                dec_factor=5.0,
                lam_floor=1e-6,
                lam_min=1e-12,
                lam_max=1e8,
            ),
        )


class ParsingTest(unittest.TestCase):
    def test_legacy_block_in_lenient_mode(self):
        cfg, messages = _parse(LEGACY_BLOCK, strict=False)

        self.assertEqual(cfg.rnc_order, 4)
        self.assertEqual(cfg.gn_chunk, 500)
        self.assertEqual(cfg.lambda_floor, 1e-08)
        # alpha_ga applied to order 2 only: index 1 of a length-(K-1) list
        self.assertEqual(cfg.alpha_gn, (0.0, 0.75, 0.0))
        # fd_h_rel dropped, solve_method ignored
        self.assertEqual(len(messages), 5)
        self.assertTrue(any("fd_h_rel" in m for m in messages))
        self.assertTrue(any("solve_method" in m for m in messages))

    def test_legacy_block_in_strict_mode_names_the_offending_field(self):
        with self.assertRaises(ValueError) as ctx:
            _parse(LEGACY_BLOCK, strict=True)

        self.assertIn("fd_h_rel", str(ctx.exception))

    def test_removed_field_only_fails_in_strict_mode(self):
        cfg, messages = _parse({"fd_h_rel": 1e-3, "rnc_order": 2}, strict=False)

        self.assertEqual(cfg.rnc_order, 2)
        self.assertTrue(any("fd_h_rel" in m for m in messages))

    def test_unknown_field(self):
        with self.assertRaises(ValueError):
            _parse({"rnc_order": 2, "mystery": 1}, strict=True)

        cfg, messages = _parse({"rnc_order": 2, "mystery": 1}, strict=False)

        self.assertEqual(cfg.rnc_order, 2)
        self.assertTrue(any("mystery" in m for m in messages))

    def test_canonical_name_wins_over_alias(self):
        cfg, messages = _parse(
            {"lambda_min": 1e-2, "lambda_floor": 1e-4}, strict=True
        )

        self.assertEqual(cfg.lambda_floor, 1e-4)
        self.assertTrue(any("wins" in m for m in messages))

    def test_step_control_trust_ratio_is_silent(self):
        cfg, messages = _parse({"step_control": "trust_ratio"}, strict=True)

        self.assertEqual(messages, [])

    def test_classic_step_control_is_rejected_when_training(self):
        with self.assertRaises(ValueError) as ctx:
            _parse({"step_control": "classic"}, strict=True)

        self.assertIn("lm", str(ctx.exception))

        cfg, messages = _parse({"step_control": "classic"}, strict=False)

        self.assertEqual(cfg.rnc_order, 2)
        self.assertTrue(any("classic" in m for m in messages))

    def test_scalar_alpha_gn_broadcasts(self):
        cfg, _ = _parse({"rnc_order": 4, "alpha_gn": 1.5}, strict=True)

        self.assertEqual(cfg.alpha_gn, (1.5, 1.5, 1.5))

    def test_empty_and_missing_blocks(self):
        for raw in (None, {}):
            self.assertEqual(RNCConfig.from_dict(raw), RNCConfig())

    def test_from_json_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train.json")

            with open(path, "w") as f:
                json.dump({"rnc-lm": {"rnc_order": 3, "gn_chunk": 128}}, f)

            cfg = RNCConfig.from_json_file(path)

            self.assertEqual(cfg.rnc_order, 3)
            self.assertEqual(cfg.gn_chunk, 128)

            # the dataclass-field spelling is accepted too (asdict snapshots)
            with open(path, "w") as f:
                json.dump({"rnc_lm": {"rnc_order": 5}}, f)

            self.assertEqual(RNCConfig.from_json_file(path).rnc_order, 5)


class ValidationTest(unittest.TestCase):
    def test_order_bounds(self):
        for order in (0, 7, -1, 2.5, "2"):
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    RNCConfig(rnc_order=order)  # type: ignore[arg-type]

        for order in (1, 2, 3, 4, 5, 6):
            self.assertEqual(RNCConfig(rnc_order=order).rnc_order, order)

    def test_beta_bounds(self):
        with self.assertRaises(ValueError):
            RNCConfig(beta_min=0.6, beta_max=0.5)

        with self.assertRaises(ValueError):
            RNCConfig(beta_min=0.0, beta_max=0.5)

        with self.assertRaises(ValueError):
            RNCConfig(beta_min=0.3, beta_max=1.0)

    def test_lambda_bound_ordering(self):
        with self.assertRaises(ValueError):
            RNCConfig(lambda_hard_min=1e-2, lambda_floor=1e-8)

        with self.assertRaises(ValueError):
            RNCConfig(lambda_floor=1e12, lambda_max=1e10)

    def test_misc(self):
        with self.assertRaises(ValueError):
            RNCConfig(accept="always")

        with self.assertRaises(ValueError):
            RNCConfig(eta_acc=-1.0)

        with self.assertRaises(ValueError):
            RNCConfig(inc_factor=1.0)

        with self.assertRaises(ValueError):
            RNCConfig(gn_chunk=0)

        with self.assertRaises(ValueError):
            RNCConfig(gn_scale=0.0)

        with self.assertRaises(ValueError):
            RNCConfig(alpha_gn=(0.0, -1.0))

        with self.assertRaises(ValueError):
            RNCConfig(lam0=-1e-3)


class TrainConfigWiringTest(unittest.TestCase):
    """`TrainConfig.from_json` parses "rnc-lm" into the *new* schema."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, block, name="train.json"):
        path = os.path.join(self.tmp, name)

        with open(path, "w") as f:
            json.dump({"data": self.tmp, "workdir": self.tmp, **block}, f)

        return path

    def test_rnc_block_becomes_rnc_config(self):
        from cqpes.rnc.config import RNCConfig
        from cqpes.types.train import TrainConfig

        path = self._write({"rnc-lm": {"rnc_order": 4, "gn_chunk": 128}})
        cfg = TrainConfig.from_json(path)

        self.assertIsInstance(cfg.rnc_lm, RNCConfig)
        self.assertEqual(cfg.rnc_lm.rnc_order, 4)
        self.assertEqual(cfg.rnc_lm.gn_chunk, 128)
        self.assertIsNone(cfg.lm)  # the legacy engine is not in play

    def test_strict_flag_is_threaded_through(self):
        from cqpes.types.train import TrainConfig

        path = self._write({"rnc-lm": {"fd_h_rel": 1e-5, "rnc_order": 2}})

        with self.assertRaises(ValueError) as ctx:
            TrainConfig.from_json(path, strict_rnc=True)

        self.assertIn("fd_h_rel", str(ctx.exception))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg = TrainConfig.from_json(path, strict_rnc=False)

        self.assertEqual(cfg.rnc_lm.rnc_order, 2)
        self.assertTrue(any("fd_h_rel" in str(w.message) for w in caught))

    def test_mutual_exclusion_and_empty_blocks(self):
        from cqpes.types.train import TrainConfig

        path = self._write({"lm": {"solve_method": "solve"}, "rnc-lm": {"rnc_order": 2}})

        with self.assertRaises(ValueError):
            TrainConfig.from_json(path)

        # empty dicts are treated as absent (v2.4 behaviour kept)
        path = self._write({"lm": {}, "rnc-lm": {}, "workdir": self.tmp})

        cfg = TrainConfig.from_json(path)

        self.assertIsNone(cfg.rnc_lm)
        self.assertIsNotNone(cfg.lm)

    def test_snapshot_roundtrip_uses_canonical_names(self):
        from dataclasses import asdict

        from cqpes.rnc.config import RNCConfig
        from cqpes.types.train import TrainConfig

        cfg = TrainConfig(
            data=self.tmp, workdir=self.tmp, lm=None, rnc_lm=RNCConfig(rnc_order=3)
        )
        snapshot = os.path.join(self.tmp, "snapshot.json")

        with open(snapshot, "w") as f:
            json.dump(asdict(cfg), f)

        with open(snapshot) as f:
            dumped = json.load(f)

        self.assertIn("rnc_lm", dumped)  # asdict uses the dataclass field name
        self.assertNotIn("fd_h_rel", dumped["rnc_lm"])

        back = TrainConfig.from_json(snapshot, strict_rnc=False)

        self.assertEqual(back.rnc_lm.rnc_order, 3)

    def test_transfer_accepts_rnc_lm_with_the_new_schema(self):
        from cqpes.rnc.config import RNCConfig
        from cqpes.types.transfer import TransferConfig

        path = os.path.join(self.tmp, "transfer.json")

        with open(path, "w") as f:
            json.dump(
                {
                    "parent": self.tmp,
                    "data": self.tmp,
                    "workdir": self.tmp,
                    "rnc-lm": {"rnc_order": 3, "lam0": 1e-2},
                },
                f,
            )

        cfg = TransferConfig.from_json(path)

        self.assertIsInstance(cfg.rnc_lm, RNCConfig)
        self.assertEqual(cfg.rnc_lm.rnc_order, 3)
        self.assertIsNone(cfg.lm)

        # ... and the legacy schema is not smuggled in through it
        with open(path, "w") as f:
            json.dump(
                {
                    "parent": self.tmp,
                    "data": self.tmp,
                    "workdir": self.tmp,
                    "rnc-lm": {"rnc_order": 2, "fd_h_rel": 1e-5},
                },
                f,
            )

        with self.assertRaises(ValueError):
            TransferConfig.from_json(path)

    def test_transfer_still_accepts_lm(self):
        from cqpes.types.transfer import TransferConfig

        path = os.path.join(self.tmp, "transfer.json")

        with open(path, "w") as f:
            json.dump(
                {
                    "parent": self.tmp,
                    "data": self.tmp,
                    "workdir": self.tmp,
                    "lm": {"solve_method": "solve"},
                },
                f,
            )

        cfg = TransferConfig.from_json(path)

        self.assertIsNotNone(cfg.lm)
        self.assertIsNone(cfg.rnc_lm)

    def test_transfer_needs_exactly_one_engine(self):
        from cqpes.types.transfer import TransferConfig

        path = os.path.join(self.tmp, "transfer.json")

        for block in ({}, {"lm": {"solve_method": "solve"}, "rnc-lm": {"rnc_order": 2}}):
            with open(path, "w") as f:
                json.dump(
                    {"parent": self.tmp, "data": self.tmp, "workdir": self.tmp, **block},
                    f,
                )

            with self.subTest(block=block):
                with self.assertRaises(ValueError):
                    TransferConfig.from_json(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)

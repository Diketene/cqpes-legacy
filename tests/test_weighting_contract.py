"""Executable record of the sample-weighting contract.

The semantics are decidable, so they live here instead of in a comment.

Contract (v2.5): ``-w`` defines a **weighted least-squares** problem.  The
weight enters the residual and nowhere else::

    r = sqrt(w) * (y - pred)        # cqpes/lm/training.py::Trainer._residuals

so ``J^T W J``, ``J^T W r``, the RNC coefficients and the scalar loss all
follow from it.  Weights are normalised to mean 1 at the entry point
(``_evaluate_weights``), which makes ``loss == wmse`` and ``w = 2`` equal to
``w = 1``.

History: until v2.4 the weights only reached Keras' metric stream
(``weighted_metrics`` / ``val_wmse``); ``ModelWrapper.train_step`` forwarded
``(x, y)`` only, so the fit was bit-identical with and without ``-w``.  The
tests below pin the *current* behaviour; ``test_matches_weighted_least_squares``
is the acceptance criterion for the weighted least-squares semantics.

Run with::

    python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from cqpes.pipeline.train import (
    _evaluate_weights,
    _normalise_weights_per_split,
    _split_dataset,
)
from cqpes.pipeline.transfer import _ecef_metrics

WEIGHTING_TEST_SEED = 7


class WeightValidationTest(unittest.TestCase):
    """`_evaluate_weights` is the single validation point for both pipelines."""

    def test_rejects_negative_nan_inf(self):
        V = np.zeros(4)

        for bad in (lambda v: -1.0, lambda v: np.nan, lambda v: np.inf):
            with self.assertRaises(ValueError):
                _evaluate_weights(bad, V)

    def test_rejects_all_zero(self):
        with self.assertRaises(ValueError):
            _evaluate_weights(lambda v: 0.0, np.zeros(4))

    def test_is_scale_invariant(self):
        V = np.linspace(-1.0, 1.0, 5)

        base = _evaluate_weights(lambda v: 1.0 / (1.0 + max(v, 0.0)), V)
        scaled = _evaluate_weights(lambda v: 3.0 / (1.0 + max(v, 0.0)), V)

        np.testing.assert_allclose(base, scaled, rtol=0.0, atol=1e-15)
        self.assertAlmostEqual(float(base.mean()), 1.0, places=14)

    def test_uniform_is_ones(self):
        np.testing.assert_array_equal(_evaluate_weights(lambda v: 1.0, np.zeros(3)), np.ones(3))


class PerSplitNormalisationTest(unittest.TestCase):
    """Reported and fitted numbers must share one normalisation."""

    def test_each_split_has_mean_one(self):
        rng = np.random.default_rng(0)
        w = rng.uniform(0.01, 1.0, size=300)
        idx = _split_dataset(np.arange(300), [0.8, 0.1, 0.1])

        out = _normalise_weights_per_split(w, idx)

        for name, rows in idx.items():
            self.assertAlmostEqual(float(out[rows].mean()), 1.0, places=13, msg=name)
            # ratios inside a split are preserved
            np.testing.assert_allclose(
                out[rows] / out[rows][0], w[rows] / w[rows][0], rtol=1e-13
            )

    def test_uniform_weights_are_untouched(self):
        idx = _split_dataset(np.arange(50), [0.6, 0.2, 0.2])
        np.testing.assert_allclose(
            _normalise_weights_per_split(np.ones(50), idx), np.ones(50), rtol=0, atol=0
        )


class WeightedReportTest(unittest.TestCase):
    """The weight must enter the reported wRMSE *linearly* (not squared)."""

    def test_wrmse_is_linear_in_weight(self):
        V_true = np.array([0.0, 0.0])
        V_pred = np.array([1.0, 2.0])
        w = np.array([1.0, 0.0])

        out = _ecef_metrics(V_true, V_pred, w)

        # sqrt((1*1 + 0*4) / 1) = 1.0 ; the old (w*d)**2 formula gave 0.7071
        self.assertAlmostEqual(out["wrmse_eV"], 1.0, places=12)
        self.assertAlmostEqual(out["rmse_eV"], np.sqrt(2.5), places=12)

    def test_uniform_weight_matches_rmse(self):
        V_true = np.array([0.0, 0.0])
        V_pred = np.array([1.0, 2.0])

        out = _ecef_metrics(V_true, V_pred, np.ones(2))

        self.assertAlmostEqual(out["wrmse_eV"], out["rmse_eV"], places=14)


class LMWeightingTest(unittest.TestCase):
    """`-w` must define a weighted least-squares problem."""

    @classmethod
    def setUpClass(cls):
        try:
            from cqpes._env import _setup_tensorflow

            _setup_tensorflow(use_gpu=False)

            import tensorflow as tf  # noqa: F401
            from cqpes import lm  # noqa: F401
        except Exception as exc:  # pragma: no cover - env dependent
            raise unittest.SkipTest(f"tensorflow/cqpes.lm unavailable: {exc}")

        cls.tf = tf
        cls.lm = lm

        rng = np.random.default_rng(0)
        x = rng.normal(size=(240, 5))
        y = np.tanh(x[:, :1]).reshape(-1, 1)
        w = np.ones((240, 1))
        w[:120] = 0.05

        cls.x = tf.constant(x)
        cls.y = tf.constant(y)
        cls.w = tf.constant(w)

    def _build(self, width=(8, 8), seed=WEIGHTING_TEST_SEED, lam=0.0):
        from cqpes.types.train import NetworkConfig, TrainConfig
        from cqpes.utils.model import build_network

        self.tf.keras.utils.set_random_seed(seed)

        cfg = TrainConfig.__new__(TrainConfig)
        cfg.network = NetworkConfig(layers=list(width), activation="tanh")

        net = build_network(cfg, input_dim=5)
        wrapper = self.lm.model.ModelWrapper(net)
        wrapper.compile(
            optimizer=self.tf.keras.optimizers.SGD(learning_rate=1.0),
            loss=self.lm.loss.MeanSquaredError(),
            damping_algorithm=self.lm.damping.DampingAlgorithm(
                starting_value=lam, min_value=lam
            ),
            solve_method="solve",
            jacobian_max_num_rows=100,
            step_control="trust_ratio",
            rnc_order=2,
            metrics=[self.tf.keras.metrics.MeanSquaredError(name="mse")],
            weighted_metrics=[self.tf.keras.metrics.MeanSquaredError(name="wmse")],
        )
        return wrapper

    @staticmethod
    def _flat(wrapper):
        return np.concatenate(
            [np.ravel(v.numpy()) for v in wrapper.model.trainable_variables]
        )

    def test_weight_scale_does_not_change_the_step(self):
        """`w` and `5w` are the same problem (weights are defined up to scale)."""
        a, b = self._build(), self._build()
        log_a = a.train_step((self.x, self.y, self.w))
        log_b = b.train_step((self.x, self.y, 5.0 * self.w))

        # Not bit-identical: (5w)/mean(5w) and w/mean(w) differ in the last
        # bits.  The semantics, not the rounding, is what we pin here.
        self.assertTrue(
            np.allclose(self._flat(a), self._flat(b), rtol=0.0, atol=1e-12),
            "scaling all weights by a constant must not change the LM step",
        )
        self.assertAlmostEqual(log_a["loss"], log_b["loss"], places=14)

    def test_uniform_weight_equals_no_weight(self):
        """`w == 1` reproduces the unweighted LM step bit for bit."""
        a, b = self._build(), self._build()
        a.train_step((self.x, self.y, None))
        b.train_step((self.x, self.y, self.tf.ones_like(self.w)))

        self.assertTrue(
            np.allclose(self._flat(a), self._flat(b), rtol=0.0, atol=0.0)
        )

    def test_weights_reach_the_metric_stream(self):
        """`wmse` is weighted and `mse` stays the unweighted reference."""
        a, b = self._build(), self._build()
        log_a = a.train_step((self.x, self.y, self.w))
        log_b = b.train_step((self.x, self.y, self.tf.ones_like(self.w)))

        self.assertNotAlmostEqual(float(log_a["wmse"]), float(log_b["wmse"]), places=6)
        self.assertIn("mse", log_a)

    def test_weights_change_the_lm_objective(self):
        """`-w` must change the fit itself."""
        a, b = self._build(), self._build()
        a.train_step((self.x, self.y, self.w))
        b.train_step((self.x, self.y, self.tf.ones_like(self.w)))

        self.assertFalse(
            np.allclose(self._flat(a), self._flat(b), rtol=0.0, atol=0.0),
            "weights do not enter the LM objective: identical step with and "
            "without sample_weight",
        )

    def test_matches_weighted_least_squares(self):
        """Acceptance: for a linear model the LM step *is* the WLS solution.

        Residual r = y - X w is affine, so with zero damping one LM step from
        theta = 0 lands on (X^T W X)^-1 X^T W y exactly (to solver precision).
        """
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 3))
        beta = np.array([[1.0], [-2.0], [0.5]])
        y = X @ beta + 0.1 * rng.normal(size=(200, 1))
        w = np.ones((200, 1))
        w[:150] = 0.02

        def one_step(sw):
            self.tf.keras.utils.set_random_seed(3)
            net = self.tf.keras.Sequential(
                [
                    self.tf.keras.Input((3,)),
                    self.tf.keras.layers.Dense(
                        1, use_bias=False, kernel_initializer="zeros"
                    ),
                ]
            )
            wrapper = self.lm.model.ModelWrapper(net)
            wrapper.compile(
                optimizer=self.tf.keras.optimizers.SGD(learning_rate=1.0),
                loss=self.lm.loss.MeanSquaredError(),
                damping_algorithm=self.lm.damping.DampingAlgorithm(
                    starting_value=0.0, min_value=0.0
                ),
                solve_method="solve",
                jacobian_max_num_rows=100,
                step_control="trust_ratio",
                rnc_order=2,
            )
            wrapper.train_step(
                (
                    self.tf.constant(X),
                    self.tf.constant(y),
                    None if sw is None else self.tf.constant(sw),
                )
            )
            return net.layers[0].kernel.numpy().reshape(-1)

        wls = np.linalg.solve(X.T @ (w * X), X.T @ (w * y)).reshape(-1)
        ols = np.linalg.solve(X.T @ X, X.T @ y).reshape(-1)

        np.testing.assert_allclose(one_step(None), ols, rtol=0, atol=1e-9)
        np.testing.assert_allclose(one_step(w), wls, rtol=0, atol=1e-9)

    def test_loss_is_the_weighted_objective(self):
        """With mean(w) = 1, `loss` (trainer) equals `wmse` (Keras metric)."""
        w_norm = _evaluate_weights(lambda v: float(v), np.array([0.2, 1.0, 3.0]))
        w_t = self.tf.constant(np.tile(w_norm.reshape(-1, 1), (80, 1)))

        wrapper = self._build()
        logs = wrapper.train_step((self.x, self.y, w_t))

        self.assertAlmostEqual(float(logs["loss"]), float(logs["wmse"]), places=12)
        self.assertNotAlmostEqual(float(logs["loss"]), float(logs["mse"]), places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

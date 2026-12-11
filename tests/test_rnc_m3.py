"""M3 (first slice): the trainer's single-epoch API.

One epoch = one RNC-LM iteration, exactly as in the v2.4/v2.5 TensorFlow engine
(where ``fit.epoch`` counts outer LM iterations because the batch is the whole
data set).  The checks here are about *wiring*, not about convergence:

* the epoch reproduces ``driver.step`` bit for bit (same closures, same result);
* ``fit(epochs=n)`` == ``n`` calls of ``epoch`` (state carries damping);
* log fields keep the v2.4/v2.5 names and the v2.5 identity ``loss = 0.5*wmse``;
* weights reach the fit (uniform == unweighted; weighted == closed-form WLS for
  a linear model with zero damping);
* physical-unit logs are plain scalings of the scaled residuals.

Run::

    python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

import jax
import jax.numpy as jnp

# importing the package initialises ``jax_enable_x64`` before any array exists
from cqpes.rnc import driver as D
from cqpes.rnc import functional as F
from cqpes.rnc.controller import ControllerConfig
from cqpes.rnc.spec import ParamSpec
from cqpes.rnc.trainer import Trainer
from cqpes.types.train import NetworkConfig


def _spec(activation="tanh", width=(8, 8), input_dim=5):
    return ParamSpec.from_network_config(
        NetworkConfig(layers=list(width), activation=activation), input_dim=input_dim
    )


def _data(spec, n=160, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, spec.input_dim))
    y = 0.5 * np.tanh(x[:, :1])

    return x, y


class EpochTest(unittest.TestCase):
    def test_single_epoch_reduces_loss_and_logs(self):
        spec = _spec()
        x, y = _data(spec)
        trainer = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=2, lam0=1e-3))

        state = trainer.initial_state()
        loss0 = state.loss

        state, logs = trainer.epoch(state)

        self.assertLess(logs.loss, loss0)
        self.assertEqual(logs.epoch, 1)
        self.assertTrue(logs.accepted)
        self.assertAlmostEqual(logs.loss, 0.5 * logs.wmse, places=15)
        self.assertEqual(len(logs.c_norm), 2)  # c_1, c_2

        fields = logs.as_dict()
        for key in (
            "loss",
            "mse",
            "wmse",
            "damping_factor",
            "t_acc",
            "c1_norm",
            "c2_norm",
            "n_gated",
        ):
            self.assertIn(key, fields)

    def test_epoch_equals_driver_step(self):
        spec = _spec()
        x, y = _data(spec)
        cfg = D.MinimizeConfig(order=3, lam0=1e-2)
        trainer = Trainer(spec, x, y, cfg=cfg)
        state = trainer.initial_state()

        state_after, logs = trainer.epoch(state)

        hist = D.minimize(
            trainer.residual_fn,
            trainer.taylor_fn,
            state.flat,
            D.MinimizeConfig(order=3, lam0=1e-2, max_iter=1),
        )

        np.testing.assert_array_equal(
            np.asarray(state_after.flat), np.asarray(hist.flat)
        )
        self.assertAlmostEqual(state_after.lam, hist.lam_end, places=15)

        # `History.loss` records the loss at the *start* of each iteration, so
        # compare the epoch's post-step loss with the residual the driver kept.
        self.assertEqual(len(hist.loss), 1)
        self.assertAlmostEqual(hist.loss[0], state.loss, places=15)
        loss_from_r = 0.5 * trainer.scale * float(jnp.sum(hist.r**2))
        self.assertAlmostEqual(logs.loss, loss_from_r, places=15)

    def test_fit_equals_repeated_epochs(self):
        spec = _spec()
        x, y = _data(spec)
        cfg = D.MinimizeConfig(order=3, lam0=1e-3)

        a = Trainer(spec, x, y, cfg=cfg)
        b = Trainer(spec, x, y, cfg=cfg)
        init = a.initial_state()

        seq_state, seq_logs = b.fit(b.initial_state(), epochs=3)

        state = a.initial_state()
        manual = []

        for _ in range(3):
            state, logs = a.epoch(state)
            manual.append(logs.loss)

        np.testing.assert_array_equal(np.asarray(state.flat), np.asarray(seq_state.flat))
        np.testing.assert_allclose(
            np.asarray(manual), np.asarray([lg.loss for lg in seq_logs]), rtol=0, atol=0
        )
        self.assertLess(np.asarray(seq_logs[-1].loss), np.asarray(init.loss))

    def test_rejected_direction_raises_damping(self):
        spec = _spec()
        x, y = _data(spec)
        # every trial rejected: strict gate with an unreachable threshold and
        # no curve-length retries -> the curve is exhausted immediately
        cfg = D.MinimizeConfig(
            order=2,
            lam0=1e-3,
            controller=ControllerConfig(accept="strict", eta_acc=0.999, max_t_retries=0),
        )
        trainer = Trainer(spec, x, y, cfg=cfg)
        state = trainer.initial_state()

        state, logs = trainer.epoch(state)

        self.assertFalse(logs.accepted)
        self.assertTrue(logs.exhausted)
        self.assertGreater(state.lam, 1e-3)
        self.assertAlmostEqual(state.loss, logged_loss(trainer, state), places=12)


def logged_loss(trainer, state):
    return trainer._metrics(state.flat)["loss"]


class WeightingTest(unittest.TestCase):
    def test_uniform_weight_equals_no_weight(self):
        spec = _spec()
        x, y = _data(spec)

        a = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=2))
        b = Trainer(
            spec, x, y, sample_weight=np.ones((x.shape[0], 1)), cfg=D.MinimizeConfig(order=2)
        )

        sa, _ = a.fit(epochs=2)
        sb, _ = b.fit(epochs=2)

        np.testing.assert_array_equal(np.asarray(sa.flat), np.asarray(sb.flat))

    def test_weights_change_the_step(self):
        spec = _spec()
        x, y = _data(spec)
        rng = np.random.default_rng(3)
        w = rng.uniform(0.05, 2.0, size=(y.shape[0], 1))

        a = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=2))
        b = Trainer(spec, x, y, sample_weight=w, cfg=D.MinimizeConfig(order=2))

        sa, _ = a.fit(epochs=1)
        sb, _ = b.fit(epochs=1)

        self.assertFalse(np.allclose(np.asarray(sa.flat), np.asarray(sb.flat)))

    def test_linear_model_first_epoch_is_the_wls_step(self):
        spec = ParamSpec(widths=(3, 1), activation="linear")
        rng = np.random.default_rng(1)
        X = rng.normal(size=(80, 3))
        y = (X @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=80)).reshape(-1, 1)
        w = rng.uniform(0.05, 2.0, size=(80, 1))

        trainer = Trainer(
            spec, X, y, sample_weight=w, cfg=D.MinimizeConfig(order=1, lam0=0.0)
        )
        state = trainer.initial_state()
        after, _ = trainer.epoch(state)

        sw = np.asarray(F.normalise_sample_weight(jnp.asarray(w), spec.dtype)).reshape(-1)
        design = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
        theta = np.concatenate([np.asarray(after.flat)])
        target = np.linalg.solve(
            design.T @ (sw[:, None] * design), design.T @ (sw * y.reshape(-1))
        )

        np.testing.assert_allclose(theta, target, rtol=1e-9, atol=1e-11)


class UnderdeterminedPathTest(unittest.TestCase):
    """`N > M` must switch to the minimum-norm branch, not to Tikhonov."""

    def test_uses_augmented_branch(self):
        spec = _spec(width=(8, 8))  # 129 parameters
        x, y = _data(spec, n=40)  # 40 residuals

        trainer = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=1, lam0=1e-3))

        self.assertEqual(trainer.solve_kind, "augmented")

        state, logs = trainer.fit(epochs=1)

        self.assertTrue(np.isfinite(state.loss))
        self.assertTrue(logs[0].accepted)

    def test_overdetermined_uses_normal_branch(self):
        spec = _spec(width=(8, 8))
        x, y = _data(spec, n=200)

        trainer = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=1))

        self.assertEqual(trainer.solve_kind, "normal")

    def test_min_norm_step_matches_closed_form(self):
        """``G^-1 b = 1/lam (b - J^T (lam/scale + J J^T)^-1 J b)``."""
        spec = _spec(width=(6, 6))
        x, y = _data(spec, n=30)
        cfg = D.MinimizeConfig(order=1, lam0=1e-2)
        trainer = Trainer(spec, x, y, cfg=cfg)

        state = trainer.initial_state()
        JJ, rhs, r, J = trainer.assemble(state.flat)

        from cqpes.rnc.geometry import factor_damped, solve_damped

        # adaptive scaling: lam_eff = lam * max(diag JJ); reproduce it here
        lam_eff = cfg.lam0 * float(jnp.max(jnp.diag(JJ)))
        factor = factor_damped(JJ, lam_eff, J=J, scale=trainer.scale)

        self.assertEqual(factor.kind, "augmented")

        b = np.asarray(J).T @ np.asarray(r) * trainer.scale
        got = np.asarray(solve_damped(factor, jnp.asarray(b)))

        # closed form of the minimum-norm LM step, written in the same terms
        Jn, sc = np.asarray(J), trainer.scale
        # P = J J^T + (lam/scale) I   (the M x M matrix the engine factors)
        P = Jn @ Jn.T + (lam_eff / sc) * np.eye(Jn.shape[0])
        want = (b - Jn.T @ np.linalg.solve(P, Jn @ b)) / lam_eff

        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)

    def test_fletcher_is_rejected_when_underdetermined(self):
        spec = _spec(width=(8, 8))
        x, y = _data(spec, n=30)

        with self.assertRaises(ValueError):
            Trainer(spec, x, y, cfg=D.MinimizeConfig(fletcher=True))

    def test_zero_damping_is_rejected_when_underdetermined(self):
        spec = _spec(width=(8, 8))
        x, y = _data(spec, n=30)

        with self.assertRaises(ValueError):
            Trainer(spec, x, y, cfg=D.MinimizeConfig(lam0=0.0))


class JitPathTest(unittest.TestCase):
    """`cfg.jit=True` must be a pure speed toggle (same trajectory)."""

    def _pair(self, order=3):
        spec = _spec()
        x, y = _data(spec)
        init = spec.init(jax.random.PRNGKey(11))

        eager = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=order, lam0=1e-3))
        jitted = Trainer(
            spec, x, y, cfg=D.MinimizeConfig(order=order, lam0=1e-3, jit=True)
        )

        return (
            eager, jitted, init,
            eager.fit(eager.initial_state(init), epochs=3),
            jitted.fit(jitted.initial_state(init), epochs=3),
        )

    def test_same_trajectory(self):
        for order in (1, 3):
            with self.subTest(order=order):
                eager, _jitted, _init, (sa, la), (sb, lb) = self._pair(order)

                np.testing.assert_allclose(
                    np.asarray(sa.flat), np.asarray(sb.flat), rtol=0, atol=1e-10
                )
                np.testing.assert_allclose(
                    np.asarray([lg.loss for lg in la]),
                    np.asarray([lg.loss for lg in lb]),
                    rtol=1e-12,
                    atol=1e-15,
                )
                np.testing.assert_allclose(
                    np.asarray([lg.t_acc for lg in la]),
                    np.asarray([lg.t_acc for lg in lb]),
                    rtol=0,
                    atol=1e-15,
                )
                for a, b in zip(la[-1].c_norm, lb[-1].c_norm):
                    self.assertAlmostEqual(a, b, places=10)

    def test_a_priori_guess_matches_between_paths(self):
        """The guess is wired into both paths and gives the same first step."""

        spec = _spec(width=(1, 16), input_dim=1)
        x = np.linspace(-1.0, 1.0, 120).reshape(-1, 1)
        y = np.sin(3.0 * x)
        init = spec.init(jax.random.PRNGKey(1))

        results = {}

        for label, jit in (("eager", False), ("jit", True)):
            cfg = D.MinimizeConfig(
                order=3,
                lam0=1e-4,
                jit=jit,
                controller=ControllerConfig(t_guess="quadratic"),
            )
            trainer = Trainer(spec, x, y, cfg=cfg)
            state, logs = trainer.fit(trainer.initial_state(init), epochs=2)
            results[label] = (logs, np.asarray(state.flat))

        (le, fe), (lj, fj) = results["eager"], results["jit"]

        np.testing.assert_allclose(fe, fj, rtol=0, atol=1e-10)
        for a, b in zip(le, lj):
            self.assertAlmostEqual(a.loss, b.loss, places=12)
            self.assertAlmostEqual(a.t_acc, b.t_acc, places=12)
            self.assertEqual(a.trials, b.trials)

    def test_guess_reduces_curve_evaluations(self):
        """On an overshooting step the warm start saves curve evaluations."""
        spec = _spec(width=(1, 16), input_dim=1)
        x = np.linspace(-1.0, 1.0, 200).reshape(-1, 1)
        y = np.sin(3.0 * x)
        init = spec.init(jax.random.PRNGKey(1))

        totals = {}

        for guess in ("one", "quadratic"):
            cfg = D.MinimizeConfig(
                order=1,
                lam0=1e-6,
                jit=False,
                controller=ControllerConfig(t_guess=guess),
            )
            trainer = Trainer(spec, x, y, cfg=cfg)
            _state, logs = trainer.fit(trainer.initial_state(init), epochs=4)
            totals[guess] = sum(lg.trials for lg in logs)

        self.assertLess(totals["quadratic"], totals["one"])

    def test_unsupported_options_are_rejected(self):
        spec = _spec()
        x, y = _data(spec, n=300)  # overdetermined: the rejection is the jit one

        bad = [
            D.MinimizeConfig(jit=True, alpha_n=(0.0, 1.0)),
            D.MinimizeConfig(jit=True, fletcher=True),
        ]

        for cfg in bad:
            with self.subTest(cfg=cfg):
                trainer = Trainer(spec, x, y, cfg=cfg)

                with self.assertRaises(ValueError):
                    trainer.epoch(trainer.initial_state())


class FreezeMaskTest(unittest.TestCase):
    """`freeze=` restricts the solve to a subset (transfer-learning trunk)."""

    def test_frozen_parameters_do_not_move(self):
        spec = ParamSpec(widths=(3, 4, 1), activation="linear")
        params = spec.init(jax.random.PRNGKey(0))
        rng = np.random.default_rng(0)
        x = jnp.asarray(rng.normal(size=(40, 3)))
        y = jnp.asarray(rng.normal(size=(40, 1)))

        freeze = np.zeros(spec.n_params, dtype=bool)
        slices = spec.flat_slices()
        freeze[slices["W0"]] = True
        freeze[slices["b0"]] = True

        trainer = Trainer(
            spec,
            x,
            y,
            # the reduced Jacobian can be rank-deficient (linear hidden layer),
            # so a small positive damping is required -- same as classic LM
            cfg=D.MinimizeConfig(order=1, lam0=1e-6),
            freeze=freeze,
        )
        state = trainer.initial_state(params)
        after, _logs = trainer.epoch(state)

        before = spec.from_flat(state.flat)
        now = spec.from_flat(after.flat)

        np.testing.assert_array_equal(
            np.asarray(now["W0"]), np.asarray(before["W0"])
        )
        np.testing.assert_array_equal(
            np.asarray(now["b0"]), np.asarray(before["b0"])
        )
        self.assertFalse(
            np.allclose(np.asarray(now["W1"]), np.asarray(before["W1"]))
        )

    def test_free_step_matches_reduced_least_squares(self):
        spec = ParamSpec(widths=(3, 1), activation="linear")
        params = spec.init(jax.random.PRNGKey(2))
        rng = np.random.default_rng(1)
        x = jnp.asarray(rng.normal(size=(60, 3)))
        y = jnp.asarray(rng.normal(size=(60, 1)))

        freeze = np.zeros(spec.n_params, dtype=bool)
        freeze[spec.flat_slices()["W0"]] = True  # only the bias is free

        cfg = D.MinimizeConfig(order=1, lam0=1e-6, adaptive_scaling=False)
        trainer = Trainer(spec, x, y, cfg=cfg, freeze=freeze)
        state = trainer.initial_state(params)
        after, _logs = trainer.epoch(state)

        free = np.flatnonzero(~freeze)
        self.assertEqual(free.size, 1)

        J = np.asarray(jax.jacrev(trainer.residual_fn)(state.flat))
        r = np.asarray(trainer.residual_fn(state.flat))
        # engine solve: (scale * Jf^T Jf + lam * I) c = -scale * Jf^T r,
        # i.e. (Jf^T Jf + (lam / scale) I) c = -Jf^T r
        A = J[:, free].T @ J[:, free] + (cfg.lam0 / trainer.scale) * np.eye(free.size)
        step = -np.linalg.solve(A, J[:, free].T @ r)

        delta = np.asarray(after.flat) - np.asarray(state.flat)
        np.testing.assert_allclose(delta[free], step, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.delete(delta, free), 0.0, atol=0)

    def test_bad_masks_are_rejected(self):
        spec = _spec()
        x, y = _data(spec, n=200)

        with self.assertRaises(ValueError):
            Trainer(spec, x, y, freeze=np.zeros(spec.n_params - 1, dtype=bool))

        with self.assertRaises(ValueError):
            Trainer(spec, x, y, freeze=np.ones(spec.n_params, dtype=bool))


class ChunkedAssemblyTest(unittest.TestCase):
    """`gn_chunk` must change only the memory profile, not the trajectory."""

    def test_chunked_equals_unchunked(self):
        spec = _spec()
        x, y = _data(spec)
        rng = np.random.default_rng(5)
        w = rng.uniform(0.1, 2.0, size=(y.shape[0], 1))

        full = Trainer(
            spec, x, y, sample_weight=w, cfg=D.MinimizeConfig(order=2, lam0=1e-3)
        )
        chunked = Trainer(
            spec,
            x,
            y,
            sample_weight=w,
            cfg=D.MinimizeConfig(order=2, lam0=1e-3, gn_chunk=32),
        )

        state_a, logs_a = full.fit(epochs=3)
        state_b, logs_b = chunked.fit(epochs=3)

        np.testing.assert_allclose(
            np.asarray(state_a.flat), np.asarray(state_b.flat), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray([lg.loss for lg in logs_a]),
            np.asarray([lg.loss for lg in logs_b]),
            rtol=0,
            atol=1e-15,
        )

    def test_driver_refuses_gn_chunk_without_assembler(self):
        spec = _spec()
        x, y = _data(spec, n=40)
        trainer = Trainer(
            spec, x, y, cfg=D.MinimizeConfig(order=1, gn_chunk=16)
        )
        state = trainer.initial_state()

        with self.assertRaises(ValueError) as ctx:
            D.minimize(
                trainer.residual_fn,
                trainer.taylor_fn,
                state.flat,
                D.MinimizeConfig(order=1, gn_chunk=16, max_iter=1),
            )

        self.assertIn("assemble", str(ctx.exception))

    def test_config_threads_gn_chunk(self):
        from cqpes.rnc.config import RNCConfig

        cfg = RNCConfig(rnc_order=2, gn_chunk=128)

        self.assertEqual(cfg.to_minimize().gn_chunk, 128)
        self.assertIsNone(RNCConfig().to_minimize().gn_chunk)


class LoggingTest(unittest.TestCase):
    def test_physical_units_are_scalings(self):
        spec = _spec()
        x, y = _data(spec)
        unit = 2.5e3  # meV per scaled unit

        trainer = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=2), e_unit=unit)
        state = trainer.initial_state()
        _, logs = trainer.epoch(state)

        self.assertAlmostEqual(logs.physical["E_RMSE"], np.sqrt(logs.mse) * unit, places=10)
        self.assertIn("E_RMSE", logs.as_dict())

    def test_params_layout_roundtrip(self):
        spec = _spec()
        x, y = _data(spec)
        trainer = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=2))
        state, _ = trainer.fit(epochs=1)

        params = trainer.params(state)

        self.assertEqual(set(params), set(spec.names()))
        for name, value in params.items():
            self.assertEqual(tuple(np.shape(value)), spec.shapes()[name])

        flat = spec.to_flat({k: jnp.asarray(v) for k, v in params.items()})
        np.testing.assert_allclose(np.asarray(flat), np.asarray(state.flat), rtol=0, atol=0)

    def test_tail_norm_ratio(self):
        spec = _spec()
        x, y = _data(spec)
        trainer = Trainer(spec, x, y, cfg=D.MinimizeConfig(order=3))
        _, logs = trainer.fit(epochs=1)

        ratio = trainer.tail_norm_ratio(logs[0])

        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(
            ratio, logs[0].c_norm[-1] / 6.0 / logs[0].c_norm[0], places=15
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Regression and physical controls for independent validation and CPU diagnostics."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from nbody import _jit, accelerations, run, scenarios
from nbody.adaptive import run_adaptive
from nbody.physics import potential_energy
from nbody.validation import (
    Limits,
    Trajectory,
    convergence_orders,
    dop853,
    export_results,
    ias15,
    reference_acceleration,
    reversibility_error,
    state_difference,
    validate_fixed,
)


class ForceTests(unittest.TestCase):
    def test_unequal_mass_softened_pair_and_zero_force(self):
        dr = np.array([1.0, -2.0, 3.0])
        m = np.array([2.0, 7.0])
        position = np.stack((np.zeros(3), dr))
        force = reference_acceleration(position, m, 2.0, 0.7)
        factor = 2.0 / (dr @ dr + 0.7**2) ** 1.5
        np.testing.assert_allclose(force, factor * np.array([7 * dr, -2 * dr]))
        np.testing.assert_allclose(m @ force, 0.0, atol=1e-15)
        np.testing.assert_allclose(force, accelerations(position, m, 2.0, 0.7))

    def test_tiled_energy_counts_cross_tile_pairs_once(self):
        rng = np.random.default_rng(42)
        p, m = rng.normal(size=(519, 3)), rng.random(519)
        i, j = np.triu_indices(len(m), k=1)
        r = np.sqrt(np.sum((p[i] - p[j]) ** 2, axis=1) + 0.09)
        expected = -2.0 * np.sum(m[i] * m[j] / r)
        np.testing.assert_allclose(potential_energy(p, m, 2.0, 0.3), expected, rtol=1e-14)
        self.assertEqual(potential_energy(p[:1], m[:1]), 0.0)

    def test_numpy_blocked_force_casts_integer_positions(self):
        with patch.object(_jit, "active", return_value=False):
            p = np.array([[0, 0, 0], [2, 0, 0], [1, 1, 0]])
            m = np.array([2, 3, 1])
            np.testing.assert_allclose(accelerations(p, m, block=1), accelerations(p, m, block=8))

    def test_wh_rejects_softening(self):
        system = scenarios.kepler()
        system.softening = 0.1
        with self.assertRaisesRegex(ValueError, "unsoftened"):
            run(system, "wh", 0.1, 1.0)

    def test_adaptive_termination_and_final_record(self):
        system = scenarios.kepler()
        result = run_adaptive(system, max_steps=1, record_every=10)
        self.assertEqual(result.extra["status"], "max_steps")
        np.testing.assert_array_equal(result.trajectory[-1], result.final_pos)
        self.assertGreater(result.times[-1], 0.0)
        self.assertEqual(run_adaptive(system, t_end=0).extra["status"], "completed")
        self.assertGreater(run_adaptive(system, max_iter=1).extra["unconverged_steps"], 0)
        system.pos[1] = system.pos[0]
        system.softening = 0.1
        result = run_adaptive(system)
        self.assertEqual(result.extra["status"], "step_stalled")
        self.assertEqual(result.extra["n_steps"], 0)

    def test_adaptive_single_body_moves_inertially(self):
        pos, vel = np.array([[1.0, 2.0, 3.0]]), np.array([[3.0, 2.0, 1.0]])
        result = run_adaptive(scenarios.System("one_body", pos, vel, np.ones(1)), t_end=0.5)
        self.assertEqual(result.extra["status"], "completed")
        np.testing.assert_allclose(result.final_pos, pos + 0.5 * vel)

    def test_adaptive_rejects_relativity_and_nonfinite_eta(self):
        system = scenarios.kepler()
        with self.assertRaisesRegex(ValueError, "invalid adaptive"):
            run_adaptive(system, eta=float("nan"))
        system.c_light = 100
        with self.assertRaisesRegex(ValueError, "Newtonian"):
            run_adaptive(system)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy validation extra unavailable")
class ReferenceTests(unittest.TestCase):
    def test_dop853_matches_analytic_circular_orbit_in_moving_frame(self):
        system = scenarios.kepler(e=0)
        boost = np.array([0.3, -0.7, 0.2])
        system.vel += boost
        t = np.linspace(0, 8, 101)
        phase = np.sqrt(1.1) * t
        f = np.array([-0.1, 1.0])[None, :, None] / 1.1
        series = np.array([np.cos(phase), np.sin(phase), np.zeros_like(phase)]).T
        velocity = np.sqrt(1.1) * np.array([-series[:, 1], series[:, 0], series[:, 2]]).T
        analytic = Trajectory(
            t, series[:, None] * f + t[:, None, None] * boost, velocity[:, None] * f + boost
        )
        xerr, verr = state_difference(analytic, dop853(system, t, 1e-12, 1e-14))
        self.assertLess(max(xerr, verr), 1e-10)

    def test_pass_failure_inconclusive_and_export(self):
        system = scenarios.kepler(e=0)
        limits = Limits(1e-5, 1e-5, 1e-5, 1e-12, 1e-12)
        good = validate_fixed(system, "yoshida4", 4, 200, limits)
        bad = validate_fixed(system, "euler", 4, 20, limits, disruption_radius=1.05)
        undecided = validate_fixed(system, "yoshida4", 4, 200, Limits(*(1e-16,) * 5))
        self.assertEqual(good.status, "passed")
        self.assertEqual(bad.status, "failed")
        self.assertEqual(bad.disruption, "false_sampled_crossing")
        self.assertEqual(undecided.status, "inconclusive")
        with TemporaryDirectory(dir=".") as tmp:
            result = Path(tmp) / "nested" / "validation"
            export_results(result, {"steps": 200}, {"analytic": good, "negative_control": bad})
            self.assertIn('"reference_rtol"', result.with_suffix(".json").read_text())
            self.assertIn("negative_control,failed", result.with_suffix(".csv").read_text())

    def test_reference_singularity_is_inconclusive(self):
        system = scenarios.kepler()
        system.pos[1] = system.pos[0]
        t = np.linspace(0, 1, 3)
        with self.assertRaisesRegex(FloatingPointError, "coincident"):
            dop853(system, t, 1e-9, 1e-11)

    @unittest.skipUnless(importlib.util.find_spec("rebound"), "REBOUND IAS15 extra unavailable")
    def test_ias15_matches_dop853_and_rejects_softened_model(self):
        system = scenarios.kepler()
        times = np.linspace(0, 2, 100)
        other = ias15(system, times)
        self.assertLess(max(state_difference(dop853(system, times, 1e-12, 1e-14), other)), 1e-9)
        system.softening = 0.01
        with self.assertRaisesRegex(ValueError, "unsoftened"):
            ias15(system, times)


class IntegrationChecks(unittest.TestCase):
    def test_convergence_and_round_trip_for_symmetric_map(self):
        self.assertEqual(
            convergence_orders([0.5, 0.25, 0.125], [0.25, 0.0625, 0.015625]), [2.0, 2.0]
        )
        error = reversibility_error(scenarios.kepler(), "yoshida4", 3.2, 100)
        self.assertLess(max(error), 1e-11)
        with self.assertRaisesRegex(ValueError, "time-symmetric"):
            reversibility_error(scenarios.kepler(), "rk4", 3.2, 100)

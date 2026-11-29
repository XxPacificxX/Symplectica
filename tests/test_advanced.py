"""Tests for the advanced modules. Run with:  python -m unittest -v"""

import unittest

import numpy as np

from nbody import accelerations, run
from nbody import scenarios as sc
from nbody.adaptive import run_adaptive
from nbody.chaos import accelerations_batched, ftle, ftle_adaptive
from nbody.kepler import kepler_drift, stumpff
from nbody.physics import total_energy
from nbody.tree import accelerations_bh


class KeplerTests(unittest.TestCase):
    def test_matches_analytic_ellipse(self):
        for e in (0.0, 0.3, 0.6, 0.95):
            s = sc.kepler(e)
            r0 = (s.pos[1] - s.pos[0])[None]
            v0 = (s.vel[1] - s.vel[0])[None]
            for frac in (0.1, 0.37, 0.5, 0.99):
                t = frac * sc.kepler_period()
                r, _ = kepler_drift(r0, v0, 1.1, t)
                np.testing.assert_allclose(r[0], sc.kepler_exact_separation(t, e),
                                           atol=1e-10, err_msg=f"e={e} t={frac}T")

    def test_hyperbolic_conserves_energy_and_momentum(self):
        r0, v0, mu = np.array([[1.0, 0, 0]]), np.array([[0.0, 2.0, 0.3]]), 1.0
        r, v = kepler_drift(r0, v0, mu, 3.7)
        E = lambda r, v: 0.5 * np.sum(v ** 2) - mu / np.linalg.norm(r)
        self.assertAlmostEqual(E(r, v), E(r0, v0), places=12)
        np.testing.assert_allclose(np.cross(r, v), np.cross(r0, v0), atol=1e-12)

    def test_stumpff_series_matches_closed_form(self):
        # series branch (|z| < 1e-2) vs. closed form evaluated at the same z
        for z in (0.0099, -0.0099, 1e-5):
            C, S = stumpff(np.array([z]))
            if z > 0:
                s = np.sqrt(z)
                Cx, Sx = (1 - np.cos(s)) / z, (s - np.sin(s)) / s ** 3
            else:
                s = np.sqrt(-z)
                Cx, Sx = (np.cosh(s) - 1) / -z, (np.sinh(s) - s) / s ** 3
            tol = 1e-12 if abs(z) > 1e-3 else 1e-6  # closed form loses digits near 0
            self.assertAlmostEqual(C[0], Cx, delta=tol)
            self.assertAlmostEqual(S[0], Sx, delta=tol)


class WisdomHolmanTests(unittest.TestCase):
    def test_agrees_with_high_accuracy_reference(self):
        ss = sc.solar_system()
        ref = run(ss, "yoshida6", 1e-4, 1.0, n_records=2)
        wh = run(ss, "wh", 1e-3, 1.0, n_records=2)
        self.assertLess(np.abs(wh.final_pos - ref.final_pos).max(), 1e-6)

    def test_energy_far_better_than_leapfrog(self):
        ss = sc.solar_system()
        wh = run(ss, "wh", 0.01, 10, n_records=100)
        lf = run(ss, "leapfrog", 0.01, 10, n_records=100)
        self.assertLess(wh.rel_energy_error.max() * 100, lf.rel_energy_error.max())


class TreeTests(unittest.TestCase):
    def test_theta_zero_is_exact(self):
        s = sc.plummer(300, seed=4, softening=0.01)
        np.testing.assert_allclose(accelerations_bh(s.pos, s.masses, 1, 0.01, theta=0.0),
                                   accelerations(s.pos, s.masses, 1, 0.01), atol=1e-12)

    def test_theta_half_is_accurate(self):
        s = sc.plummer(1000, seed=5, softening=0.01)
        a = accelerations_bh(s.pos, s.masses, 1, 0.01, theta=0.5)
        b = accelerations(s.pos, s.masses, 1, 0.01)
        err = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
        self.assertLess(np.median(err), 5e-3)

    def test_blocked_direct_matches_unblocked(self):
        s = sc.plummer(700, seed=6, softening=0.02)
        np.testing.assert_allclose(accelerations(s.pos, s.masses, 1, 0.02, block=100),
                                   accelerations(s.pos, s.masses, 1, 0.02, block=10_000),
                                   atol=1e-13)


class AdaptiveTests(unittest.TestCase):
    def test_symmetric_beats_naive_on_drift(self):
        T = sc.kepler_period()
        res = {}
        for sym in (False, True):
            r = run_adaptive(sc.kepler(0.9), "leapfrog", 0.1, 20 * T, symmetric=sym)
            e = r.rel_energy_error
            k = len(e) // 5
            res[sym] = e[-k:].max() / e[:k].max()  # growth factor over the run
        self.assertLess(res[True], 1.5)
        self.assertGreater(res[False], 2.0)


class ChaosTests(unittest.TestCase):
    def test_batched_matches_single(self):
        s = sc.plummer(5, seed=1)
        batch = np.stack([s.pos, s.pos * 1.1])
        a = accelerations_batched(batch, s.masses)
        np.testing.assert_allclose(a[0], accelerations(s.pos, s.masses), atol=1e-13)
        np.testing.assert_allclose(a[1], accelerations(s.pos * 1.1, s.masses), atol=1e-13)

    def test_regular_vs_disrupted(self):
        T = sc.FIGURE_EIGHT_PERIOD
        pos, vel, m = sc.figure_eight_perturbed(np.array([0.0, 0.2]), np.array([0.0, 0.2]))
        t = 30 * T
        r = ftle(pos, vel, m, T / 300, t)
        # exact figure-eight: stays bound, lambda decays like log(t)/t
        self.assertTrue(np.isinf(r.t_disrupt[0]))
        self.assertLess(r.lam[0], 2 * np.log(t) / t)
        self.assertLess(r.rel_energy_error[0], 1e-8)
        # strongly perturbed: disrupts, and was chaotic before disrupting
        self.assertTrue(np.isfinite(r.t_disrupt[1]))
        self.assertGreater(r.lam_bound[1], 3 * r.lam[0])


class AdaptiveChaosTests(unittest.TestCase):
    def test_no_spurious_escape(self):
        # dv=(0.027, 0.017): fixed step T/300 reports an escape at ~6 T,
        # an accurate adaptive integration keeps the triple bound.
        T = sc.FIGURE_EIGHT_PERIOD
        pos, vel, m = sc.figure_eight_perturbed(np.array([0.027, 0.0]), np.array([0.017, 0.0]))
        r = ftle_adaptive(pos, vel, m, 10 * T, eta=0.02)
        self.assertTrue(np.all(np.isinf(r.t_disrupt)))
        self.assertTrue(np.all(r.rel_energy_error < 1e-4))
        self.assertGreater(r.lam_bound[0], 2 * r.lam_bound[1])  # chaotic vs. exact orbit


class Yoshida6Tests(unittest.TestCase):
    def test_sixth_order(self):
        T, e = 0.37 * sc.kepler_period(), 0.3
        exact = sc.kepler_exact_separation(T, e)
        errs = []
        for n in (10, 20):
            r = run(sc.kepler(e), "yoshida6", T / n, T, n_records=2)
            errs.append(np.linalg.norm(r.final_pos[1] - r.final_pos[0] - exact))
        self.assertAlmostEqual(np.log2(errs[0] / errs[1]), 6, delta=0.7)


if __name__ == "__main__":
    unittest.main()

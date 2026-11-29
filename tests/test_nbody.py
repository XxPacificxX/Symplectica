"""Unit tests. Run from the project root with:  python -m unittest -v"""

import unittest

import numpy as np

from nbody import INTEGRATORS, accelerations, linear_momentum, run
from nbody import scenarios as sc


class PhysicsTests(unittest.TestCase):
    def test_newtons_third_law(self):
        s = sc.plummer(20, seed=1)
        a = accelerations(s.pos, s.masses, s.G, s.softening)
        np.testing.assert_allclose((s.masses[:, None] * a).sum(0), 0, atol=1e-12)

    def test_two_body_acceleration(self):
        pos = np.array([[0.0, 0, 0], [2.0, 0, 0]])
        a = accelerations(pos, np.array([3.0, 1.0]))
        np.testing.assert_allclose(a[0], [0.25, 0, 0])   # G m2 / r^2
        np.testing.assert_allclose(a[1], [-0.75, 0, 0])  # G m1 / r^2

    def test_kepler_exact_starts_at_periapsis(self):
        np.testing.assert_allclose(sc.kepler_exact_separation(0.0, e=0.6), [0.4, 0, 0])

    def test_plummer_virial_energy(self):
        from nbody.physics import total_energy
        s = sc.plummer(2000, seed=2, softening=0.0)
        self.assertAlmostEqual(total_energy(s.pos, s.vel, s.masses), -0.25, delta=0.03)


class IntegratorTests(unittest.TestCase):
    def test_momentum_conserved(self):
        s = sc.figure_eight()
        for name in INTEGRATORS:
            r = run(s, name, 0.01, 1.0, n_records=2)
            np.testing.assert_allclose(linear_momentum(r.final_vel, s.masses), 0,
                                       atol=1e-12, err_msg=name)

    def test_convergence_orders(self):
        # Measure at a non-periodic time: after a whole period, symplectic
        # Euler's O(dt) conjugacy offset cancels and it looks 2nd order.
        T, e = 0.37 * sc.kepler_period(), 0.3
        exact = sc.kepler_exact_separation(T, e)
        expected = {"leapfrog": 2, "rk4": 4, "yoshida4": 4, "symplectic_euler": 1}
        for name, p in expected.items():
            errs = []
            for n in (200, 400):
                r = run(sc.kepler(e), name, T / n, T, n_records=2)
                errs.append(np.linalg.norm(r.final_pos[1] - r.final_pos[0] - exact))
            order = np.log2(errs[0] / errs[1])
            self.assertAlmostEqual(order, p, delta=0.35, msg=name)

    def test_symplectic_energy_bounded(self):
        T = sc.kepler_period()
        r = run(sc.kepler(0.6), "leapfrog", T / 200, 50 * T, n_records=500)
        err = r.rel_energy_error
        # no secular drift: late-time max error is not much bigger than early
        self.assertLess(err[-100:].max(), 1.5 * err[:100].max())


if __name__ == "__main__":
    unittest.main()

"""Compiled (Numba) kernels must reproduce the NumPy reference implementation.

Skipped automatically when Numba is not installed or NBODY_DISABLE_JIT=1.
"""

import contextlib
import unittest

import numpy as np

from nbody import _jit, accelerations, run
from nbody import scenarios as sc
from nbody.adaptive import run_adaptive
from nbody.chaos import ftle, ftle_adaptive
from nbody.kepler import kepler_drift
from nbody.tree import accelerations_bh


@contextlib.contextmanager
def jit(flag):
    prev = _jit.active()
    _jit.set_enabled(flag)
    try:
        yield
    finally:
        _jit.set_enabled(prev)


def both(fn):
    with jit(False):
        ref = fn()
    with jit(True):
        out = fn()
    return ref, out


@unittest.skipUnless(_jit.HAVE_NUMBA, "Numba not available")
class JitMatchesNumpy(unittest.TestCase):
    def test_direct_gravity_small_and_large(self):
        for n in (10, 600):  # serial and multithreaded kernels
            s = sc.plummer(n, seed=n, softening=0.01)
            ref, out = both(lambda s=s: accelerations(s.pos, s.masses, 1.0, 0.01))
            np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-12)

    def test_fixed_step_integrators(self):
        s = sc.figure_eight()
        for name in ("euler", "symplectic_euler", "leapfrog", "rk4", "yoshida4", "yoshida6"):
            ref, out = both(lambda name=name: run(s, name, 0.01, sc.FIGURE_EIGHT_PERIOD,
                                                  n_records=50))
            np.testing.assert_allclose(out.final_pos, ref.final_pos, atol=1e-10, err_msg=name)
            np.testing.assert_allclose(out.energies, ref.energies, rtol=1e-10, err_msg=name)
            np.testing.assert_allclose(out.times, ref.times, err_msg=name)
            self.assertEqual(out.force_evals, ref.force_evals, msg=name)

    def test_adaptive(self):
        T = sc.kepler_period()
        for sym in (False, True):
            ref, out = both(lambda sym=sym: run_adaptive(sc.kepler(0.9), "yoshida4", 0.05,
                                                         3 * T, symmetric=sym))
            self.assertEqual(out.extra["n_steps"], ref.extra["n_steps"])
            self.assertEqual(out.force_evals, ref.force_evals)
            np.testing.assert_allclose(out.extra["dts"], ref.extra["dts"], rtol=1e-8)
            np.testing.assert_allclose(out.final_pos, ref.final_pos, atol=1e-8)

    def test_kepler_and_wisdom_holman(self):
        rng = np.random.default_rng(3)
        r0 = rng.normal(size=(20, 3))
        v0 = 0.5 * rng.normal(size=(20, 3))  # mix of elliptic and hyperbolic
        ref, out = both(lambda: kepler_drift(r0, v0, 1.0, 0.37))
        np.testing.assert_allclose(out[0], ref[0], atol=1e-11)
        np.testing.assert_allclose(out[1], ref[1], atol=1e-11)
        ss = sc.solar_system()
        ref, out = both(lambda: run(ss, "wh", 0.01, 5.0, n_records=10))
        np.testing.assert_allclose(out.final_pos, ref.final_pos, atol=1e-10)
        np.testing.assert_allclose(out.final_vel, ref.final_vel, atol=1e-9)
        np.testing.assert_allclose(out.energies, ref.energies, rtol=1e-11)
        self.assertEqual(out.force_evals, ref.force_evals)

    def test_barnes_hut(self):
        s = sc.plummer(800, seed=9, softening=0.01)
        ref, out = both(lambda: accelerations_bh(s.pos, s.masses, 1, 0.01, theta=0.6,
                                                 return_stats=True))
        np.testing.assert_allclose(out[0], ref[0], rtol=1e-11, atol=1e-12)
        self.assertEqual(out[1], ref[1])  # identical interaction counts

    def test_tree_build(self):
        from nbody.tree import build_octree
        s = sc.plummer(3000, seed=11)
        ref, out = both(lambda: build_octree(s.pos, s.masses, 8))
        self.assertEqual(out.n_nodes, ref.n_nodes)
        self.assertAlmostEqual(out.mass[0], ref.mass[0], places=12)
        np.testing.assert_allclose(out.com[0], ref.com[0], atol=1e-13)
        # same multiset of leaves (node numbering differs: BFS vs DFS)
        key = lambda t: sorted(tuple(sorted(t.order[a:a + c]))  # noqa: E731
                               for a, c in zip(t.leaf_start, t.leaf_count, strict=False) if c)
        self.assertEqual(key(out), key(ref))
        self.assertEqual(sorted(out.order.tolist()), list(range(3000)))

    def test_chaos_maps(self):
        # Short runs on near-regular orbits, where round-off cannot grow chaotically.
        # Lyapunov exponents are intrinsically ill-conditioned: the shadow separation
        # d0 = 1e-8 is the difference of O(1) numbers, so each renormalisation carries
        # ~1e-8 relative round-off and lambda agrees only to ~1e-5 between any two
        # correct implementations with different summation order.
        T = sc.FIGURE_EIGHT_PERIOD
        pos, vel, m = sc.figure_eight_perturbed(np.array([0.0, 0.002, -0.003]),
                                                np.array([0.0, 0.001, 0.002]))
        ref, out = both(lambda: ftle_adaptive(pos, vel, m, 2 * T, eta=0.02))
        np.testing.assert_allclose(out.lam_bound, ref.lam_bound, rtol=1e-4)
        np.testing.assert_allclose(out.rel_energy_error, ref.rel_energy_error, rtol=1e-3,
                                   atol=1e-14)
        ref, out = both(lambda: ftle(pos, vel, m, T / 300, 2 * T))
        np.testing.assert_allclose(out.lam, ref.lam, rtol=1e-4)
        np.testing.assert_allclose(out.r_max, ref.r_max, rtol=1e-10)

    def test_disruption_detected_identically(self):
        # strongly perturbed figure-eight disrupts in both implementations
        T = sc.FIGURE_EIGHT_PERIOD
        pos, vel, m = sc.figure_eight_perturbed(np.array([0.3]), np.array([-0.3]))
        ref, out = both(lambda: ftle_adaptive(pos, vel, m, 30 * T, eta=0.02))
        self.assertEqual(np.isfinite(out.t_disrupt[0]), np.isfinite(ref.t_disrupt[0]))


if __name__ == "__main__":
    unittest.main()

"""General relativity term and orbital-element tools. Run with:  python -m unittest -v"""

import contextlib
import unittest

import numpy as np

from nbody import _jit, run
from nbody import scenarios as sc
from nbody.orbits import (
    ARCSEC_PER_RAD,
    gr_precession_per_orbit,
    heliocentric,
    orbital_elements,
    precession_rate,
)

G = sc.G_AU_YR_MSUN


def mercury_rate(planets, gr, years=40.0, dt=0.002):
    s = sc.solar_system(planets, gr=gr)
    mu = G * (s.masses[0] + s.masses[1])
    r = run(s, "wh", dt, years, n_records=4000)
    a, e, varpi = orbital_elements(*heliocentric(r, 1), mu)
    return precession_rate(r.times, varpi)[0] * ARCSEC_PER_RAD * 100, a[0], e[0], mu


class OrbitTests(unittest.TestCase):
    def test_elements_of_known_ellipse(self):
        s = sc.kepler(0.6)  # starts at periapsis on the +x axis relative to body 0
        a, e, varpi = orbital_elements(s.pos[1] - s.pos[0], s.vel[1] - s.vel[0], 1.1)
        self.assertAlmostEqual(float(a), 1.0, places=12)
        self.assertAlmostEqual(float(e), 0.6, places=12)
        self.assertAlmostEqual(float(varpi), 0.0, places=12)

    def test_precession_rate_of_linear_signal(self):
        t = np.linspace(0, 10, 500)
        w = np.angle(np.exp(1j * (0.37 * t + 0.1)))  # wrapped into (-pi, pi]
        rate, se = precession_rate(t, w)
        self.assertAlmostEqual(rate, 0.37, places=10)


class RelativityTests(unittest.TestCase):
    def test_newtonian_two_body_does_not_precess(self):
        rate, *_ = mercury_rate(["Mercury"], gr=False)
        self.assertLess(abs(rate), 1e-4)

    def test_mercury_gr_advance_matches_einstein(self):
        rate, a, e, mu = mercury_rate(["Mercury"], gr=True)
        period = 2 * np.pi * np.sqrt(a ** 3 / mu)
        theory = gr_precession_per_orbit(a, e, mu, sc.C_LIGHT_AU_YR) / period
        theory *= ARCSEC_PER_RAD * 100
        self.assertAlmostEqual(theory, 43.0, delta=0.1)
        self.assertAlmostEqual(rate, theory, delta=0.01)

    def test_gr_requires_wisdom_holman(self):
        with self.assertRaises(ValueError):
            run(sc.solar_system(["Mercury"], gr=True), "leapfrog", 0.01, 0.1)

    def test_unknown_planet_rejected(self):
        with self.assertRaises(ValueError):
            sc.solar_system(["Pluto"])

    @unittest.skipUnless(_jit.HAVE_NUMBA, "Numba not available")
    def test_compiled_gr_matches_numpy(self):
        s = sc.solar_system(["Mercury", "Venus"], gr=True)
        out = {}
        for flag in (False, True):
            prev = _jit.active()
            _jit.set_enabled(flag)
            try:
                out[flag] = run(s, "wh", 0.002, 2.0, n_records=20)
            finally:
                _jit.set_enabled(prev)
        np.testing.assert_allclose(out[True].final_pos, out[False].final_pos, atol=1e-11)
        np.testing.assert_allclose(out[True].vel_trajectory, out[False].vel_trajectory,
                                   atol=1e-10)


with contextlib.suppress(Exception):
    _jit.warmup()

if __name__ == "__main__":
    unittest.main()

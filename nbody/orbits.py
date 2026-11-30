"""Osculating orbital elements and apsidal precession.

The perihelion direction is read from the Laplace-Runge-Lenz (eccentricity)
vector, which is fixed for a pure Kepler orbit and rotates only under
perturbations; its slow rotation is the apsidal precession.
"""

from __future__ import annotations

import numpy as np

ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0


def orbital_elements(r: np.ndarray, v: np.ndarray, mu: float):
    """Semi-major axis, eccentricity and longitude of pericentre.

    ``r`` and ``v`` are relative position and velocity, shape (..., 3);
    ``mu`` = G (m_central + m_orbiting). The longitude is measured in the
    x-y plane (for coplanar systems it is the longitude of perihelion).
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rn = np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)
    evec = np.cross(v, h) / mu - r / rn
    e = np.linalg.norm(evec, axis=-1)
    v2 = np.sum(v * v, axis=-1)
    a = 1.0 / (2.0 / rn[..., 0] - v2 / mu)
    varpi = np.arctan2(evec[..., 1], evec[..., 0])
    return a, e, varpi


def precession_rate(times: np.ndarray, varpi: np.ndarray) -> tuple[float, float]:
    """Least-squares rate of the unwrapped angle ``varpi`` (rad) versus time.

    Returns (rate, standard error) in the units rad / [time]. Short-period
    oscillations from perturbers average out over a long baseline.
    """
    w = np.unwrap(varpi)
    A = np.vstack([times, np.ones_like(times)]).T
    coef, res, *_ = np.linalg.lstsq(A, w, rcond=None)
    n = len(times)
    resid = w - A @ coef
    s2 = resid @ resid / max(1, n - 2)
    se = np.sqrt(s2 / np.sum((times - times.mean()) ** 2))
    return float(coef[0]), float(se)


def gr_precession_per_orbit(a: float, e: float, mu: float, c: float) -> float:
    """Schwarzschild perihelion advance per orbit (rad): 6 pi mu / (c^2 a (1 - e^2))."""
    return 6.0 * np.pi * mu / (c * c * a * (1.0 - e * e))


def heliocentric(result, body: int, central: int = 0):
    """Relative position and velocity series of ``body`` about ``central``."""
    if result.vel_trajectory is None:
        raise ValueError("this result has no velocity trajectory (use a fixed-step run)")
    r = result.trajectory[:, body] - result.trajectory[:, central]
    v = result.vel_trajectory[:, body] - result.vel_trajectory[:, central]
    return r, v

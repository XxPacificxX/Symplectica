"""Exact two-body propagation with universal variables (Stumpff functions).

``kepler_drift`` advances many independent Keplerian orbits (shared mu) by a
time step ``dt`` using Lagrange's f and g functions. It works for elliptic,
parabolic and hyperbolic orbits. Algorithm: H. Curtis, *Orbital Mechanics for
Engineering Students*, ch. 3 (universal anomaly formulation); see also
Danby, *Fundamentals of Celestial Mechanics*.
"""

from __future__ import annotations

import numpy as np

from . import _jit


def stumpff(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stumpff functions C(z), S(z), using a series near z = 0 for stability."""
    z = np.asarray(z, dtype=float)
    if np.all(z > 1e-2):  # fast path: every orbit elliptic, away from z = 0
        s = np.sqrt(z)
        return (1 - np.cos(s)) / z, (s - np.sin(s)) / (s * z)
    C = np.empty_like(z)
    S = np.empty_like(z)
    small = np.abs(z) < 1e-2
    zs = z[small]
    C[small] = 1 / 2 - zs / 24 + zs ** 2 / 720 - zs ** 3 / 40320 + zs ** 4 / 3628800
    S[small] = 1 / 6 - zs / 120 + zs ** 2 / 5040 - zs ** 3 / 362880 + zs ** 4 / 39916800
    pos = (z > 0) & ~small
    s = np.sqrt(z[pos])
    C[pos] = (1 - np.cos(s)) / z[pos]
    S[pos] = (s - np.sin(s)) / s ** 3
    neg = (z < 0) & ~small
    s = np.sqrt(-z[neg])
    C[neg] = (np.cosh(s) - 1) / (-z[neg])
    S[neg] = (np.sinh(s) - s) / s ** 3
    return C, S


def kepler_drift(r0: np.ndarray, v0: np.ndarray, mu: float, dt: float,
                 tol: float = 1e-15, max_iter: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Propagate K Kepler orbits (arrays of shape (K, 3)) by ``dt``."""
    if _jit.active():
        return _jit.kepler_drift(np.ascontiguousarray(r0, dtype=float),
                                 np.ascontiguousarray(v0, dtype=float),
                                 float(mu), float(dt), float(tol), int(max_iter))
    r0n = np.linalg.norm(r0, axis=1)
    v2 = np.einsum("ij,ij->i", v0, v0)
    rdotv = np.einsum("ij,ij->i", r0, v0)
    sqmu = np.sqrt(mu)
    alpha = 2.0 / r0n - v2 / mu  # 1/a (negative for hyperbolic)

    # Laguerre-Conway iteration (Conway 1986, Celest. Mech. 39, 199): converges
    # from almost any start, unlike plain Newton, which can diverge on highly
    # eccentric orbits started near periapsis.
    chi = sqmu * dt / r0n
    if np.any(alpha > 0):  # for ellipses, cap the guess at one orbit's worth of chi
        chi = np.where(alpha > 0, np.minimum(chi, sqmu * np.abs(alpha) * dt + 2 * np.pi
                                             / np.sqrt(np.abs(alpha))), chi)
    a1, b1 = rdotv / sqmu, 1 - alpha * r0n
    nL = 5.0
    for _ in range(max_iter):
        z = alpha * chi ** 2
        C, S = stumpff(z)
        F = a1 * chi ** 2 * C + b1 * chi ** 3 * S + r0n * chi - sqmu * dt
        dF = a1 * chi * (1 - z * S) + b1 * chi ** 2 * C + r0n
        d2F = a1 * (1 - z * C) + b1 * chi * (1 - z * S)
        disc = np.sqrt(np.abs((nL - 1) ** 2 * dF ** 2 - nL * (nL - 1) * F * d2F))
        dchi = nL * F / (dF + np.sign(dF) * disc)
        chi = chi - dchi
        if np.all(np.abs(dchi) <= tol * np.maximum(1.0, np.abs(chi))):
            break

    z = alpha * chi ** 2
    C, S = stumpff(z)
    f = 1 - chi ** 2 / r0n * C
    g = dt - chi ** 3 / sqmu * S
    r = f[:, None] * r0 + g[:, None] * v0
    rn = np.linalg.norm(r, axis=1)
    fdot = sqmu / (rn * r0n) * (alpha * chi ** 3 * S - chi)
    gdot = 1 - chi ** 2 / rn * C
    v = fdot[:, None] * r0 + gdot[:, None] * v0
    return r, v

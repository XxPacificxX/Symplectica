"""Wisdom-Holman mixed-variable symplectic integrator.

The Hamiltonian of a planetary system (body 0 = dominant central mass) is
split in democratic-heliocentric (DH) coordinates (Duncan, Levison & Lee 1998,
AJ 116, 2067) as

    H = H_kep + H_int + H_sun
    H_kep = sum_i  |P_i|^2 / (2 m_i) - G m_0 m_i / |Q_i|     (solved exactly)
    H_int = -sum_{i<j} G m_i m_j / |Q_i - Q_j|                 (kick)
    H_sun = |sum_i P_i|^2 / (2 m_0)                            (linear drift)

where Q_i are heliocentric positions and P_i = m_i V_i barycentric momenta.
Because H_kep dominates and is integrated exactly, the energy error scales as
eps * dt^2 with eps ~ m_planet / m_star, instead of dt^2 for a plain leapfrog.
(Wisdom & Holman 1991, AJ 102, 1528.)

The step is the symmetric composition
    sun(dt/2) int(dt/2) kep(dt) int(dt/2) sun(dt/2)
and is second order, symplectic and time-reversible.

General relativity (optional, ``System.c_light > 0``): the dominant first
post-Newtonian effect of the central mass on each planet is added to the
interaction kick as the central acceleration

    a_GR = -3 G m_0 h^2 / (c^2 |Q|^5) Q,     h = |Q x V|

This is the extra term 3 G m_0 u^2 / c^2 of the Schwarzschild orbit equation
d^2u/dphi^2 + u = G m_0 / h^2 + 3 G m_0 u^2 / c^2 (u = 1/r), written as a
force. Because it is central, the kick leaves h unchanged, and it reproduces
the Schwarzschild perihelion advance of 6 pi G m_0 / (c^2 a (1 - e^2)) per orbit.
"""

from __future__ import annotations

import numpy as np

from .kepler import kepler_drift
from .physics import accelerations


def gr_acceleration(Q: np.ndarray, V: np.ndarray, mu: float, c: float) -> np.ndarray:
    """1PN central-mass correction for heliocentric positions Q (K, 3)."""
    h = np.cross(Q, V)
    h2 = np.einsum("ij,ij->i", h, h)
    r2 = np.einsum("ij,ij->i", Q, Q)
    return (-3.0 * mu * h2 / (c * c * r2 * r2 * np.sqrt(r2)))[:, None] * Q


class WisdomHolmanStepper:
    name = "wh"

    def init(self, system):
        m = system.masses
        self.m, self.G = m, system.G
        self.c_light = float(getattr(system, "c_light", 0.0))
        self.force_evals = 0
        M = m.sum()
        self.x_cm = (m[:, None] * system.pos).sum(0) / M
        self.v_cm = (m[:, None] * system.vel).sum(0) / M
        Q = system.pos[1:] - system.pos[0]
        V = system.vel[1:] - self.v_cm
        self._cache = (None, None)
        return (Q, V, 0.0)

    def _acc(self, Q):
        if self._cache[0] is Q:
            return self._cache[1]
        self.force_evals += 1  # planet-planet interactions only
        a = accelerations(Q, self.m[1:], self.G)
        self._cache = (Q, a)
        return a

    def _kick(self, Q, V):
        a = self._acc(Q)
        if self.c_light > 0:
            a = a + gr_acceleration(Q, V, self.G * self.m[0], self.c_light)
        return a

    def step(self, state, dt):
        Q, V, t = state
        m0, mp = self.m[0], self.m[1:]
        V = V + 0.5 * dt * self._kick(Q, V)
        Q = Q + 0.5 * dt * (mp[:, None] * V).sum(0) / m0
        Q, V = kepler_drift(Q, V, self.G * m0, dt)
        Q = Q + 0.5 * dt * (mp[:, None] * V).sum(0) / m0
        V = V + 0.5 * dt * self._kick(Q, V)
        return (Q, V, t + dt)

    def cartesian(self, state):
        Q, V, t = state
        m = self.m
        x_cm = self.x_cm + self.v_cm * t
        x0 = x_cm - (m[1:, None] * Q).sum(0) / m.sum()
        v0 = self.v_cm - (m[1:, None] * V).sum(0) / m[0]
        pos = np.vstack([x0, Q + x0])
        vel = np.vstack([v0, V + self.v_cm])
        return pos, vel

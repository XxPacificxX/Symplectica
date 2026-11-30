"""Adaptive time-stepping, naive vs. time-symmetric.

A fixed step wastes work far from close encounters and is too coarse during
them. Choosing dt from the current state (``naive``) fixes that, but it
breaks the time-reversibility of leapfrog and brings back secular energy drift.

The *time-symmetric* scheme (Hut, Makino & McMillan 1995, ApJ 443, L93)
chooses the step implicitly from both ends:

    dt_n = eta * ( tau(x_n) + tau(x_{n+1}) ) / 2

solved by fixed-point iteration. The map stays time-reversible, and for
periodic orbits the energy error stays bounded, as for a symplectic method.
"""

from __future__ import annotations

import time

import numpy as np

from . import _jit
from .integrators import INTEGRATORS
from .physics import accelerations, angular_momentum, total_energy
from .scenarios import System
from .simulate import Result


def timescale(pos, vel, masses, G=1.0):
    """min over pairs of free-fall time sqrt(r^3 / G M) and crossing time r / v."""
    i, j = np.triu_indices(len(masses), k=1)
    dr = pos[i] - pos[j]
    dv = vel[i] - vel[j]
    r = np.sqrt(np.einsum("ij,ij->i", dr, dr))
    v = np.sqrt(np.einsum("ij,ij->i", dv, dv)) + 1e-300
    t_ff = np.sqrt(r ** 3 / (G * (masses[i] + masses[j])))
    return float(min(t_ff.min(), (r / v).min()))


def run_adaptive(system: System, base: str = "leapfrog", eta: float = 0.02,
                 t_end: float = 1.0, symmetric: bool = True, record_every: int = 10,
                 max_iter: int = 8, rtol: float = 1e-10, max_steps: int = 5_000_000) -> Result:
    m, G, eps = system.masses, system.G, system.softening
    label = f"{'sym' if symmetric else 'naive'}-adaptive-{base}"

    if _jit.active() and base in _jit.KIND:
        w0 = time.perf_counter()
        times, energies, ang, traj, pos, vel, dts, evals = _jit.run_adaptive(
            _jit.KIND[base], np.ascontiguousarray(system.pos, dtype=float),
            np.ascontiguousarray(system.vel, dtype=float), np.asarray(m, dtype=float),
            float(G), float(eps) ** 2, float(eta), float(t_end), bool(symmetric),
            int(max_iter), float(rtol), int(record_every), int(max_steps))
        wall = time.perf_counter() - w0
        return Result(label, float(np.mean(dts)), times, energies, ang, traj, pos, vel,
                      int(evals), wall,
                      extra={"dts": dts, "n_steps": len(dts), "eta": eta, "jit": True})

    step = INTEGRATORS[base]
    evals = 0

    def acc(x):
        nonlocal evals
        evals += 1
        return accelerations(x, m, G, eps)

    def tau(p, v):
        return timescale(p, v, m, G)

    pos, vel = system.pos.copy(), system.vel.copy()
    t, n = 0.0, 0
    times, energies, ang, traj, dts = [], [], [], [], []

    def record():
        times.append(t)
        energies.append(total_energy(pos, vel, m, G, eps))
        ang.append(angular_momentum(pos, vel, m))
        traj.append(pos.copy())

    record()
    w0 = time.perf_counter()
    while t < t_end and n < max_steps:
        tau0 = tau(pos, vel)
        dt = eta * tau0
        if symmetric:
            for _ in range(max_iter):
                p1, v1 = step(pos, vel, acc, dt)
                dt_new = 0.5 * eta * (tau0 + tau(p1, v1))
                converged = abs(dt_new - dt) <= rtol * dt
                dt = dt_new
                if converged:
                    break
        if t + dt > t_end:
            dt = t_end - t
        pos, vel = step(pos, vel, acc, dt)
        t += dt
        n += 1
        dts.append(dt)
        if n % record_every == 0 or t >= t_end:
            record()
            if not np.all(np.isfinite(pos)):
                break
    wall = time.perf_counter() - w0

    return Result(label, float(np.mean(dts)), np.array(times), np.array(energies), np.array(ang),
                  np.array(traj), pos, vel, evals, wall,
                  extra={"dts": np.array(dts), "n_steps": n, "eta": eta})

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
    if len(masses) < 2:
        return np.inf
    i, j = np.triu_indices(len(masses), k=1)
    dr = pos[i] - pos[j]
    dv = vel[i] - vel[j]
    r = np.sqrt(np.einsum("ij,ij->i", dr, dr))
    v = np.sqrt(np.einsum("ij,ij->i", dv, dv)) + 1e-300
    pair_mass = G * (masses[i] + masses[j])
    t_ff = np.sqrt(np.divide(r ** 3, pair_mass, out=np.full_like(r, np.inf), where=pair_mass > 0))
    return float(min(t_ff.min(), (r / v).min()))


def _termination(t, t_end, pos, vel, stalled):
    if not (np.isfinite(pos).all() and np.isfinite(vel).all()):
        return "nonfinite_state"
    if stalled:
        return "step_stalled"
    return "completed" if t >= t_end else "max_steps"


def run_adaptive(system: System, base: str = "leapfrog", eta: float = 0.02,
                 t_end: float = 1.0, symmetric: bool = True, record_every: int = 10,
                 max_iter: int = 8, rtol: float = 1e-10, max_steps: int = 5_000_000) -> Result:
    """Run adaptive Newtonian integration and report termination in result.extra."""
    if system.c_light != 0:
        raise ValueError("adaptive Cartesian integration requires Newtonian gravity")
    if (
        not np.isfinite(eta) or eta <= 0 or not np.isfinite(t_end) or t_end < 0
        or not np.isfinite(rtol) or rtol <= 0 or min(record_every, max_iter, max_steps) < 1
    ):
        raise ValueError("invalid adaptive time-stepping parameters")
    m, G, eps = system.masses, system.G, system.softening
    label = f"{'sym' if symmetric else 'naive'}-adaptive-{base}"

    if _jit.active() and base in _jit.KIND:
        w0 = time.perf_counter()
        times, energies, ang, traj, pos, vel, dts, evals, stalled, unconverged = _jit.run_adaptive(
            _jit.KIND[base], np.ascontiguousarray(system.pos, dtype=float),
            np.ascontiguousarray(system.vel, dtype=float), np.asarray(m, dtype=float),
            float(G), float(eps) ** 2, float(eta), float(t_end), bool(symmetric),
            int(max_iter), float(rtol), int(record_every), int(max_steps))
        wall = time.perf_counter() - w0
        status = _termination(times[-1], t_end, pos, vel, stalled)
        return Result(label, float(np.mean(dts)) if len(dts) else 0.0,
                      times, energies, ang, traj, pos, vel, int(evals), wall,
                      extra={"dts": dts, "n_steps": len(dts), "eta": eta, "jit": True,
                             "status": status, "unconverged_steps": unconverged})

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
    stalled = False
    unconverged = 0
    while t < t_end and n < max_steps:
        tau0 = tau(pos, vel)
        dt = min(eta * tau0, t_end - t)
        if not np.isfinite(dt) or dt <= 0 or t + dt == t:
            stalled = True
            break
        if symmetric and np.isfinite(tau0):
            converged = False
            for _ in range(max_iter):
                p1, v1 = step(pos, vel, acc, dt)
                dt_new = min(0.5 * eta * (tau0 + tau(p1, v1)), t_end - t)
                converged = abs(dt_new - dt) <= rtol * dt
                dt = dt_new
                if converged:
                    break
            if not converged:
                unconverged += 1
        if not np.isfinite(dt) or dt <= 0 or t + dt == t:
            stalled = True
            break
        pos, vel = step(pos, vel, acc, dt)
        t = t_end if dt == t_end - t else t + dt
        n += 1
        dts.append(dt)
        finite = np.isfinite(pos).all() and np.isfinite(vel).all()
        if n % record_every == 0 or t >= t_end or not finite:
            record()
        if not finite:
            break
    if t != times[-1]:
        record()
    wall = time.perf_counter() - w0

    return Result(label, float(np.mean(dts)) if dts else 0.0, np.array(times),
                  np.array(energies), np.array(ang), np.array(traj), pos, vel, evals, wall,
                  extra={"dts": np.array(dts), "n_steps": n, "eta": eta,
                         "status": _termination(t, t_end, pos, vel, stalled),
                         "unconverged_steps": unconverged})

"""Simulation driver: runs an integrator and records diagnostics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .integrators import INTEGRATORS
from .physics import accelerations, angular_momentum, total_energy
from .scenarios import System


@dataclass
class Result:
    integrator: str
    dt: float
    times: np.ndarray
    energies: np.ndarray
    ang_mom: np.ndarray
    trajectory: np.ndarray  # (n_records, N, 3)
    final_pos: np.ndarray
    final_vel: np.ndarray
    force_evals: int
    wall_time: float
    extra: dict = field(default_factory=dict)

    @property
    def rel_energy_error(self) -> np.ndarray:
        e0 = self.energies[0]
        return np.abs((self.energies - e0) / e0)


class CartesianStepper:
    """Adapts a plain ``step(pos, vel, acc, dt)`` integrator to the driver."""

    def __init__(self, name: str):
        self.name = name
        self.fn = INTEGRATORS[name]

    def init(self, system: System):
        self.force_evals = 0
        m, G, eps = system.masses, system.G, system.softening

        def acc(x):
            self.force_evals += 1
            return accelerations(x, m, G, eps)

        self.acc = acc
        return (system.pos.copy(), system.vel.copy())

    def step(self, state, dt):
        return self.fn(state[0], state[1], self.acc, dt)

    def cartesian(self, state):
        return state[0], state[1]


def make_stepper(name: str):
    if name == "wh":
        from .wisdom_holman import WisdomHolmanStepper
        return WisdomHolmanStepper()
    return CartesianStepper(name)


def run(system: System, integrator: str, dt: float, t_end: float,
        n_records: int = 500) -> Result:
    """Integrate ``system`` from t=0 to ``t_end`` with a fixed step.

    ``integrator`` is any key of ``INTEGRATORS`` or ``"wh"`` (Wisdom-Holman).
    The step count is rounded so the run ends exactly at ``t_end``.
    """
    stepper = make_stepper(integrator)
    n_steps = max(1, int(round(t_end / dt)))
    dt = t_end / n_steps
    record_every = max(1, n_steps // n_records)
    m, G, eps = system.masses, system.G, system.softening

    state = stepper.init(system)
    times, energies, ang, traj = [], [], [], []

    def record(t):
        pos, vel = stepper.cartesian(state)
        times.append(t)
        energies.append(total_energy(pos, vel, m, G, eps))
        ang.append(angular_momentum(pos, vel, m))
        traj.append(pos.copy())

    record(0.0)
    t0 = time.perf_counter()
    for n in range(1, n_steps + 1):
        state = stepper.step(state, dt)
        if n % record_every == 0 or n == n_steps:
            record(n * dt)
            if not np.all(np.isfinite(traj[-1])):
                break
    wall = time.perf_counter() - t0

    pos, vel = stepper.cartesian(state)
    return Result(integrator, dt, np.array(times), np.array(energies), np.array(ang),
                  np.array(traj), pos, vel, stepper.force_evals, wall)

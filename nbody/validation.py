"""Independent small-N Newtonian trajectory and conservation checks."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from .scenarios import System
from .simulate import run

Array = NDArray[np.float64]
Status = Literal["passed", "failed", "inconclusive"]
REVERSIBLE = frozenset({"leapfrog", "yoshida4", "yoshida6", "wh"})


@dataclass(frozen=True)
class Trajectory:
    """Cartesian states at explicit sample times in the input system's units."""

    times: Array
    positions: Array
    velocities: Array


@dataclass(frozen=True)
class Limits:
    """Maximum errors in system units, except the dimensionless energy error."""

    position: float
    velocity: float
    relative_energy: float
    angular_momentum: float
    center_of_mass: float

    def __post_init__(self) -> None:
        if any(not np.isfinite(value) or value <= 0 for value in asdict(self).values()):
            raise ValueError("all acceptance limits must be finite and positive")


@dataclass(frozen=True)
class Metrics:
    """Maximum errors over samples; energy uses a cancellation-resistant scale."""

    position: float
    velocity: float
    relative_energy: float
    angular_momentum: float
    center_of_mass: float


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of one fixed-step comparison and its numerical reference."""

    status: Status
    reason: str
    metrics: Metrics | None = None
    reference_rtol: float | None = None
    reference_position_change: float | None = None
    reference_velocity_change: float | None = None
    disruption: str | None = None
    ias15_position_difference: float | None = None
    ias15_velocity_difference: float | None = None


class _ReferenceEvidence(TypedDict):
    reference_rtol: float
    reference_position_change: float | None
    reference_velocity_change: float | None


def _check_system(system: System) -> None:
    n = len(system.masses)
    if (
        n == 0
        or system.masses.shape != (n,)
        or system.pos.shape != (n, 3)
        or system.vel.shape != (n, 3)
        or not np.isfinite(system.G)
        or system.G <= 0
        or not np.isfinite(system.softening)
        or system.softening < 0
        or system.c_light != 0
        or not all(np.isfinite(a).all() for a in (system.pos, system.vel, system.masses))
        or np.any(system.masses < 0)
        or not np.isfinite(system.masses.sum())
        or system.masses.sum() <= 0
    ):
        raise ValueError("expected a finite Newtonian system with positive total mass")


def _check_times(times: Array) -> Array:
    times = np.asarray(times, dtype=np.float64)
    if (
        times.ndim != 1
        or times.size < 2
        or times[0] != 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("sample times must increase strictly from zero")
    return times


def reference_acceleration(pos: Array, masses: Array, G: float, softening: float) -> Array:
    """Accumulate each unordered Newtonian pair once, independently of production kernels."""
    acc = np.zeros_like(pos, dtype=np.float64)
    for i in range(len(masses) - 1):
        dr = pos[i + 1 :] - pos[i]
        r2 = np.sum(dr * dr, axis=1) + softening**2
        if np.any(r2 == 0):
            raise FloatingPointError("coincident particles in unsoftened reference")
        pair = G * dr / (r2 * np.sqrt(r2))[:, None]
        acc[i] += np.sum(masses[i + 1 :, None] * pair, axis=0)
        acc[i + 1 :] -= masses[i] * pair
    return acc


def dop853(system: System, times: Array, rtol: float, atol: float) -> Trajectory:
    """Solve the independent Newtonian equations with SciPy DOP853 on the supplied grid."""
    from scipy.integrate import solve_ivp  # type: ignore[import-untyped]

    _check_system(system)
    times = _check_times(times)
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol <= 0 or atol <= 0:
        raise ValueError("reference tolerances must be finite and positive")
    split = system.pos.size

    def rhs(_t: float, state: Array) -> Array:
        pos = state[:split].reshape(-1, 3)
        acc = reference_acceleration(pos, system.masses, system.G, system.softening)
        return np.concatenate((state[split:], acc.ravel()))

    initial = np.concatenate((system.pos.ravel(), system.vel.ravel()))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        solution = solve_ivp(
            rhs, (0.0, times[-1]), initial, t_eval=times, method="DOP853", rtol=rtol, atol=atol
        )
    if not solution.success or solution.t.size != times.size or not np.isfinite(solution.y).all():
        raise FloatingPointError(
            f"DOP853 did not produce a finite complete trajectory: {solution.message}"
        )
    shape = (times.size, len(system.masses), 3)
    positions = np.asarray(solution.y[:split].T.reshape(shape), dtype=np.float64)
    velocities = np.asarray(solution.y[split:].T.reshape(shape), dtype=np.float64)
    return Trajectory(times, positions, velocities)


def ias15(system: System, times: Array) -> Trajectory:
    """Sample REBOUND IAS15 with its default controller for unsoftened Newtonian gravity."""
    import rebound  # type: ignore[import-untyped]

    _check_system(system)
    if system.softening != 0:
        raise ValueError("IAS15 comparison requires unsoftened Newtonian gravity")
    times = _check_times(times)
    sim = rebound.Simulation()
    sim.G = system.G
    sim.integrator = "ias15"
    for mass, (x, y, z), (vx, vy, vz) in zip(system.masses, system.pos, system.vel, strict=True):
        sim.add(m=mass, x=x, y=y, z=z, vx=vx, vy=vy, vz=vz)
    positions = np.empty((times.size, len(system.masses), 3))
    velocities = np.empty_like(positions)
    positions[0], velocities[0] = system.pos, system.vel
    try:
        for index, t in enumerate(times[1:], 1):
            sim.integrate(float(t), exact_finish_time=1)
            for body, particle in enumerate(sim.particles):
                positions[index, body] = particle.xyz
                velocities[index, body] = particle.vxyz
    except rebound.SimulationError as error:
        raise FloatingPointError(f"IAS15 integration failed: {error}") from error
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        raise FloatingPointError("IAS15 produced a nonfinite trajectory")
    return Trajectory(times, positions, velocities)


def _max_norm(vectors: Array) -> float:
    norms = np.hypot.reduce(vectors, axis=-1)
    maximum = float(np.max(norms))
    if not np.isfinite(maximum):
        raise FloatingPointError("nonfinite vector norm")
    return maximum


def state_difference(first: Trajectory, second: Trajectory) -> tuple[float, float]:
    """Return the largest position and velocity differences over matching samples and bodies."""
    if not np.array_equal(first.times, second.times) or (
        first.positions.shape != second.positions.shape
        or first.velocities.shape != second.velocities.shape
    ):
        raise ValueError("trajectories must have matching times and state shapes")
    return (
        _max_norm(first.positions - second.positions),
        _max_norm(first.velocities - second.velocities),
    )


def _com(positions: Array, masses: Array) -> Array:
    return np.asarray(np.einsum("tij,i->tj", positions, masses / masses.sum()))


def _measure(system: System, data: Trajectory, reference: Trajectory) -> Metrics:
    m = system.masses
    pos, vel = data.positions, data.velocities
    kinetic = 0.5 * np.sum(m[None, :] * np.sum(vel**2, axis=2), axis=1)
    potential = np.zeros(len(data.times))
    for i in range(len(m) - 1):
        dr = pos[:, i + 1 :] - pos[:, i, None]
        r = np.sqrt(np.sum(dr**2, axis=2) + system.softening**2)
        potential -= system.G * m[i] * np.sum(m[None, i + 1 :] / r, axis=1)
    energy = kinetic + potential
    scale = max(float(kinetic[0] - potential[0]), np.finfo(float).tiny)
    angular = np.einsum("tij,i->tj", np.cross(pos, vel), m)
    expected_com = _com(system.pos[None], m) + data.times[:, None] * _com(system.vel[None], m)
    xerr, verr = state_difference(data, reference)
    return Metrics(
        xerr,
        verr,
        float(np.max(np.abs(energy - energy[0])) / scale),
        _max_norm(angular - angular[0]),
        _max_norm(_com(pos, m) - expected_com),
    )


def _max_radius(data: Trajectory, masses: Array) -> float:
    return _max_norm(data.positions - _com(data.positions, masses)[:, None])


def _disruption(
    candidate: Trajectory,
    coarse: Trajectory,
    fine: Trajectory,
    masses: Array,
    radius: float,
    margin: float,
) -> str:
    maxima = [_max_radius(data, masses) for data in (candidate, coarse, fine)]
    detected, left, right = [r > radius for r in maxima]
    if left != right or any(abs(r - radius) <= margin for r in maxima):
        return "inconclusive"
    if detected and not right:
        return "false_sampled_crossing"
    if right and not detected:
        return "missed_sampled_crossing"
    return "sampled_crossing_agrees" if right else "no_sampled_crossing"


def validate_fixed(
    system: System,
    integrator: str,
    t_end: float,
    steps: int,
    limits: Limits,
    *,
    max_refinements: int = 4,
    disruption_radius: float | None = None,
    compare_ias15: bool = False,
) -> ValidationResult:
    """Compare a complete fixed-step run against two agreeing DOP853 refinements.

    Acceptance uses caller-supplied limits. Reference changes must be under
    one tenth of both trajectory limits. Optional IAS15 agreement uses the
    same budget. A disruption radius tests sampled barycentric distance only.
    """
    _check_system(system)
    if steps < 1 or max_refinements < 1 or not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("a positive horizon, step count and refinement count are required")
    if disruption_radius is not None and (
        not np.isfinite(disruption_radius) or disruption_radius <= 0
    ):
        raise ValueError("disruption radius must be finite and positive")
    if system.softening and (integrator == "wh" or compare_ias15):
        raise ValueError("Wisdom–Holman and the IAS15 comparison require unsoftened gravity")
    # Use the same multiplication as the driver, including its floating-point endpoint.
    dt = t_end / steps
    times = np.arange(steps + 1, dtype=np.float64) * dt
    times = _check_times(times)
    try:
        result = run(system, integrator, dt, t_end, n_records=steps)
    except (ArithmeticError, RuntimeError) as error:
        return ValidationResult("failed", f"candidate integration failed: {error}")
    if (
        result.vel_trajectory is None
        or not np.array_equal(result.times, times)
        or not np.isfinite(result.trajectory).all()
        or not np.isfinite(result.vel_trajectory).all()
    ):
        return ValidationResult("failed", "candidate stopped early or returned a nonfinite state")
    candidate = Trajectory(times, result.trajectory, result.vel_trajectory)

    rtol = 1e-9
    position_budget, velocity_budget = 0.1 * limits.position, 0.1 * limits.velocity
    xchange = vchange = None
    try:
        fine = dop853(system, times, rtol, rtol * 0.01)
        coarse = fine
        for _ in range(max_refinements):
            new_rtol = max(rtol / 10, float(100 * np.finfo(float).eps))
            if new_rtol == rtol:
                break
            coarse, rtol = fine, new_rtol
            fine = dop853(system, times, rtol, rtol * 0.01)
            with np.errstate(over="raise", invalid="raise"):
                xchange, vchange = state_difference(coarse, fine)
            if xchange <= position_budget and vchange <= velocity_budget:
                break
    except FloatingPointError as error:
        return ValidationResult("inconclusive", str(error), reference_rtol=rtol)
    evidence: _ReferenceEvidence = {
        "reference_rtol": float(rtol),
        "reference_position_change": xchange,
        "reference_velocity_change": vchange,
    }
    if xchange is None or vchange is None or xchange > position_budget or vchange > velocity_budget:
        return ValidationResult(
            "inconclusive", "DOP853 tolerance refinement did not agree", **evidence
        )

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            metrics = _measure(system, candidate, fine)
    except FloatingPointError as error:
        return ValidationResult("failed", f"candidate diagnostics failed: {error}", **evidence)
    ix = iv = None
    if compare_ias15:
        try:
            ix, iv = state_difference(ias15(system, times), fine)
        except FloatingPointError as error:
            return ValidationResult("inconclusive", str(error), metrics, **evidence)
        if ix > position_budget or iv > velocity_budget:
            return ValidationResult(
                "inconclusive",
                "IAS15 and DOP853 exceed the reference error budget",
                metrics,
                **evidence,
                ias15_position_difference=ix,
                ias15_velocity_difference=iv,
            )

    disruption = None
    if disruption_radius is not None:
        # Barycentric radius can shift by twice a per-body position change.
        try:
            disruption = _disruption(
                candidate, coarse, fine, system.masses, disruption_radius, 2 * xchange
            )
        except FloatingPointError:
            disruption = "inconclusive"
    measured = asdict(metrics)
    if not all(np.isfinite(value) for value in measured.values()):
        return ValidationResult("failed", "candidate diagnostics are nonfinite", **evidence)
    exceeded = [key for key, value in measured.items() if value > getattr(limits, key)]
    status: Status = "passed"
    reason = "all acceptance limits met"
    if exceeded:
        status, reason = "failed", "exceeded limits: " + ", ".join(exceeded)
    elif disruption in {"false_sampled_crossing", "missed_sampled_crossing"}:
        status, reason = "failed", disruption
    elif disruption == "inconclusive":
        status = "inconclusive"
        reason = "sampled radius crossing is sensitive to reference uncertainty"
    return ValidationResult(
        status,
        reason,
        metrics,
        **evidence,
        disruption=disruption,
        ias15_position_difference=ix,
        ias15_velocity_difference=iv,
    )


def convergence_orders(stepsizes: Sequence[float], errors: Sequence[float]) -> list[float]:
    """Compute successive log slopes for strictly decreasing steps and positive errors."""
    h, error = np.asarray(stepsizes, dtype=float), np.asarray(errors, dtype=float)
    if (
        h.ndim != 1
        or h.size < 2
        or h.shape != error.shape
        or np.any(h <= 0)
        or np.any(error <= 0)
        or not np.isfinite(h).all()
        or not np.isfinite(error).all()
        or np.any(np.diff(h) >= 0)
    ):
        raise ValueError("provide decreasing positive steps and matching finite positive errors")
    return [float(order) for order in np.diff(np.log(error)) / np.diff(np.log(h))]


def reversibility_error(
    system: System, integrator: str, t_end: float, steps: int
) -> tuple[float, float]:
    """Run forward, flip all velocities, then run forward again and compare the initial state."""
    _check_system(system)
    if integrator not in REVERSIBLE or (integrator == "wh" and system.softening):
        raise ValueError("expected a time-symmetric fixed-step map for the specified force model")
    if steps < 1 or not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("a positive horizon and step count are required")
    dt = t_end / steps
    forward = run(system, integrator, dt, t_end, n_records=1)
    reverse_initial = System(
        system.name,
        forward.final_pos,
        -forward.final_vel,
        system.masses,
        system.G,
        system.softening,
    )
    back = run(reverse_initial, integrator, dt, t_end, n_records=1)
    for result in (forward, back):
        if not np.isclose(result.times[-1], t_end, rtol=1e-14, atol=0) or not (
            np.isfinite(result.final_pos).all() and np.isfinite(result.final_vel).all()
        ):
            raise FloatingPointError("round trip did not complete with a finite state")
    return _max_norm(back.final_pos - system.pos), _max_norm(-back.final_vel - system.vel)


def export_results(path: Path, metadata: dict[str, Any], rows: dict[str, ValidationResult]) -> None:
    """Write a versioned JSON record and a CSV table of case results with matching names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = [
        {"case": name, **asdict(result)} for name, result in rows.items()
    ]
    payload = {"schema_version": 1, "metadata": metadata, "results": records}
    path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    flat_rows = []
    for record in records:
        metrics = record.pop("metrics") or {}
        flat_rows.append(
            {**record, **{key: metrics.get(key) for key in Metrics.__dataclass_fields__}}
        )
    if flat_rows:
        with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(flat_rows[0]))
            writer.writeheader()
            writer.writerows(flat_rows)

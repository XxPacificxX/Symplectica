"""Reproduce the independent reference, close-encounter and false-crossing tests."""

from __future__ import annotations

import argparse
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nbody import __version__, _jit, run, scenarios
from nbody.validation import (
    Limits,
    Trajectory,
    convergence_orders,
    dop853,
    export_results,
    reversibility_error,
    state_difference,
    validate_fixed,
)


def exact_periapsis_ellipse(times: np.ndarray, eccentricity: float) -> Trajectory:
    """Barycentric unit-semi-major-axis ellipse for G=1 and masses 1 and 0.1."""
    mean_motion = np.sqrt(1.1)
    mean_anomaly = np.remainder(mean_motion * times, 2 * np.pi)
    lo = np.zeros_like(times)
    hi = np.full_like(times, 2 * np.pi)
    for _ in range(55):
        anomaly = (lo + hi) / 2
        left = anomaly - eccentricity * np.sin(anomaly) < mean_anomaly
        lo = np.where(left, anomaly, lo)
        hi = np.where(left, hi, anomaly)
    anomaly = (lo + hi) / 2
    c, s = np.cos(anomaly), np.sin(anomaly)
    beta = np.sqrt(1 - eccentricity**2)
    zeros = np.zeros_like(times)
    separation = np.stack((c - eccentricity, beta * s, zeros), axis=1)
    relative_velocity = (
        np.stack((-s, beta * c, zeros), axis=1) * (mean_motion / (1 - eccentricity * c))[:, None]
    )
    mass_fraction = np.array([-0.1, 1.0])[None, :, None] / 1.1
    return Trajectory(
        times, separation[:, None] * mass_fraction, relative_velocity[:, None] * mass_fraction
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/validation_orbits"))
    parser.add_argument("--ias15", action="store_true", help="also compare against REBOUND IAS15")
    args = parser.parse_args()

    eccentricity = 0.4
    binary = scenarios.kepler(e=eccentricity)
    period = 2 * np.pi / np.sqrt(1.1)
    binary_end = 0.37 * period
    close = scenarios.pythagorean()
    circular = scenarios.kepler(e=0)
    cases = {
        "eccentric_binary": (
            binary,
            "yoshida4",
            binary_end,
            320,
            Limits(1e-6, 1e-6, 1e-6, 1e-10, 1e-10),
            None,
        ),
        "pythagorean_coarse": (
            close,
            "yoshida6",
            2.0,
            8000,
            Limits(1e-3, 2e-2, 1e-3, 1e-9, 1e-9),
            None,
        ),
        "pythagorean_refined": (
            close,
            "yoshida6",
            2.0,
            64000,
            Limits(1e-3, 2e-2, 1e-3, 1e-9, 1e-9),
            None,
        ),
        "euler_false_crossing": (
            circular,
            "euler",
            0.7 * period,
            20,
            Limits(0.1, 0.1, 0.1, 0.1, 1e-10),
            1.05,
        ),
    }
    rows = {}
    settings = {}
    for name, (system, method, horizon, count, limits, radius) in cases.items():
        rows[name] = validate_fixed(
            system,
            method,
            horizon,
            count,
            limits,
            disruption_radius=radius,
            compare_ias15=args.ias15,
        )
        settings[name] = {
            "method": method,
            "t_end": horizon,
            "steps": count,
            "limits": asdict(limits),
            "radius": radius,
            "G": system.G,
            "softening": system.softening,
            "masses": system.masses.tolist(),
            "position": system.pos.tolist(),
            "velocity": system.vel.tolist(),
        }

    times = np.linspace(0, binary_end, 401)
    analytical = exact_periapsis_ellipse(times, eccentricity)
    reference = dop853(binary, times, 1e-12, 1e-14)
    analytic_difference = state_difference(analytical, reference)

    counts = [40, 80, 160, 320]
    orders = {}
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    for method in ("leapfrog", "rk4", "yoshida4"):
        step_sizes, errors = [], []
        for count in counts:
            result = run(binary, method, binary_end / count, binary_end, n_records=count)
            assert result.vel_trajectory is not None
            trajectory = Trajectory(result.times, result.trajectory, result.vel_trajectory)
            errors.append(
                state_difference(trajectory, exact_periapsis_ellipse(result.times, eccentricity))[0]
            )
            step_sizes.append(result.dt)
        orders[method] = {
            "dt": step_sizes,
            "position_error": errors,
            "local_orders": convergence_orders(step_sizes, errors),
        }
        ax.loglog(step_sizes, errors, "o-", label=method)
    ax.set(
        xlabel="Step size (simulation time units)",
        ylabel="Maximum absolute position error",
        title="Eccentric binary at 0.37 periods",
    )
    ax.legend()
    ax.grid(alpha=0.25, which="both")

    integrator_roundtrips = {
        method: reversibility_error(binary, method, binary_end, 320)
        for method in ("leapfrog", "yoshida4", "yoshida6", "wh")
    }
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "symplectica": __version__,
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "rebound": version("rebound") if args.ias15 else None,
        "numba_active": _jit.active(),
        "cases": settings,
        "analytical_reference_max_difference": analytic_difference,
        "analytical_reference_rtol": 1e-12,
        "analytical_reference_atol": 1e-14,
        "analytical_reference_samples": len(times),
        "convergence": orders,
        "roundtrip_position_velocity_error": integrator_roundtrips,
    }
    export_results(args.output, metadata, rows)
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    plt.close(fig)
    for name, result in rows.items():
        print(f"{name}: {result.status} ({result.reason})")
    expected = ("passed", "failed", "passed", "failed")
    if (
        tuple(result.status for result in rows.values()) != expected
        or rows["euler_false_crossing"].disruption != "false_sampled_crossing"
        or max(analytic_difference) > 1e-10
        or max(max(pair) for pair in integrator_roundtrips.values()) > 1e-9
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

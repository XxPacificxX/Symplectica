"""Reproduce every experiment and figure in the README.

Usage (from the project root):
    python experiments/run_experiments.py           # full run (a few minutes)
    python experiments/run_experiments.py --quick   # shorter runs for a smoke test

Outputs go to results/: PNG figures and summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nbody import ORDER, run  # noqa: E402
from nbody import scenarios as sc  # noqa: E402

OUT = ROOT / "results"
ALL = ["euler", "symplectic_euler", "leapfrog", "rk4", "yoshida4", "yoshida6"]
COLORS = {"euler": "#9e9e9e", "symplectic_euler": "#8d6e63", "leapfrog": "#1e88e5",
          "rk4": "#e53935", "yoshida4": "#43a047", "yoshida6": "#8e24aa"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=140)
    plt.close(fig)
    print(f"  wrote results/{name}")


# ---------------------------------------------------------------- E1
def exp_energy_drift(quick):
    """Long-term energy error on an eccentric Kepler orbit."""
    print("E1: energy drift, Kepler e=0.6")
    T = sc.kepler_period()
    orbits = 20 if quick else 200
    dt = T / 200
    fig, ax = plt.subplots(figsize=(7, 4.2))
    summary = {}
    for name in ALL:
        r = run(sc.kepler(0.6), name, dt, orbits * T, n_records=2000)
        err = np.maximum(r.rel_energy_error, 1e-17)
        ax.semilogy(r.times / T, err, color=COLORS[name], label=name, lw=1)
        summary[name] = {"final_rel_energy_error": float(err[-1]),
                         "max_rel_energy_error": float(err.max())}
    ax.set(xlabel="orbits", ylabel="|ΔE / E₀|", ylim=(1e-16, 10),
           title=f"Energy error, Kepler e=0.6, dt = T/200, {orbits} orbits")
    ax.legend(fontsize=8, ncol=2)
    save(fig, "e1_energy_drift.png")
    return {"orbits": orbits, "dt_over_T": 1 / 200, "integrators": summary}


# ---------------------------------------------------------------- E2
def exp_convergence(quick):
    """Global position error after one orbit vs. step size (analytic reference)."""
    print("E2: convergence order vs. analytic Kepler solution")
    e = 0.6
    T = sc.kepler_period()
    steps = [50, 100, 200, 400, 800] if quick else [50, 100, 200, 400, 800, 1600, 3200]
    exact = sc.kepler_exact_separation(T, e)
    data = {}
    for name in ALL:
        errs, evals = [], []
        for n in steps:
            r = run(sc.kepler(e), name, T / n, T, n_records=2)
            sep = r.final_pos[1] - r.final_pos[0]
            errs.append(float(np.linalg.norm(sep - exact)))
            evals.append(r.force_evals)
        dts = T / np.array(steps)
        err = np.array(errs)
        ok = (err > 1e-11) & (err < 1e-1)  # asymptotic regime, above round-off
        slope = float(np.polyfit(np.log(dts[ok]), np.log(err[ok]), 1)[0]) if ok.sum() >= 2 else None
        data[name] = {"steps_per_orbit": steps, "errors": errs, "force_evals": evals,
                      "measured_order": slope, "theoretical_order": ORDER[name]}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, d in data.items():
        dts = T / np.array(d["steps_per_orbit"])
        lab = f"{name} (p≈{d['measured_order']:.2f})" if d["measured_order"] else name
        a1.loglog(dts, d["errors"], "o-", color=COLORS[name], label=lab, ms=4)
        a2.loglog(d["force_evals"], d["errors"], "o-", color=COLORS[name], label=name, ms=4)
    a1.set(xlabel="time step dt", ylabel="position error after 1 orbit",
           title="Convergence (slope = order)")
    a2.set(xlabel="force evaluations (cost)", ylabel="position error after 1 orbit",
           title="Accuracy per unit cost")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    save(fig, "e2_convergence.png")
    return data


# ---------------------------------------------------------------- E3
def exp_figure_eight(quick):
    """Periodic-orbit return error for the figure-eight choreography."""
    print("E3: figure-eight three-body orbit")
    T = sc.FIGURE_EIGHT_PERIOD
    periods = 10 if quick else 50
    sys0 = sc.figure_eight()
    out = {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ["leapfrog", "rk4", "yoshida4"]:
        r = run(sys0, name, T / 1000, periods * T, n_records=periods * 50)
        dev = np.linalg.norm(r.trajectory - sys0.pos[None], axis=(1, 2))
        idx = np.round(np.arange(1, periods + 1) * T / (r.times[1] - r.times[0])).astype(int)
        idx = idx[idx < len(dev)]
        ret = dev[idx]
        a1.semilogy(np.arange(1, len(ret) + 1), ret, "o-", ms=3, color=COLORS[name], label=name)
        out[name] = {"return_error_first": float(ret[0]), "return_error_last": float(ret[-1]),
                     "final_rel_energy_error": float(r.rel_energy_error[-1])}
        if name == "yoshida4":
            for b, c in zip(range(3), ["#1e88e5", "#e53935", "#43a047"], strict=False):
                a2.plot(r.trajectory[:, b, 0], r.trajectory[:, b, 1], color=c, lw=0.6)
    a1.set(xlabel="period number", ylabel="‖x(kT) − x(0)‖",
           title=f"Return error, dt = T/1000, {periods} periods")
    a1.legend(fontsize=8)
    a2.set(aspect="equal", title="Figure-eight orbit (yoshida4)", xlabel="x", ylabel="y")
    save(fig, "e3_figure_eight.png")
    out["periods"] = periods
    return out


# ---------------------------------------------------------------- E4
def exp_solar_system(quick):
    """Sun + 6 planets: secular energy behaviour at equal cost."""
    print("E4: solar system (Sun + Mercury..Saturn)")
    years = 20 if quick else 200
    base = 0.004  # years; ~60 steps per Mercury orbit for leapfrog
    sys0 = sc.solar_system()
    # Equalise cost: leapfrog 2, yoshida4 3, rk4 4 force evals per step.
    cfg = {"leapfrog": base, "yoshida4": base * 1.5, "rk4": base * 2}
    out = {"years": years}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, dt in cfg.items():
        r = run(sys0, name, dt, years, n_records=1500)
        a1.semilogy(r.times, np.maximum(r.rel_energy_error, 1e-17), color=COLORS[name],
                    lw=1, label=f"{name} (dt={dt:g} yr)")
        L = r.ang_mom[:, 2]
        out[name] = {"dt_years": dt, "force_evals": r.force_evals, "wall_time_s": r.wall_time,
                     "final_rel_energy_error": float(r.rel_energy_error[-1]),
                     "max_rel_energy_error": float(r.rel_energy_error.max()),
                     "rel_angmom_error": float(abs((L[-1] - L[0]) / L[0]))}
        if name == "yoshida4":
            for b, (pname, *_) in enumerate(sc.PLANETS, start=1):
                a2.plot(r.trajectory[:, b, 0], r.trajectory[:, b, 1], lw=0.5, label=pname)
            a2.plot(0, 0, "o", color="#fbc02d", ms=6)
    a1.set(xlabel="years", ylabel="|ΔE / E₀|", title=f"Energy error at equal cost, {years} yr")
    a1.legend(fontsize=8)
    a2.set(aspect="equal", title="Orbits (yoshida4)", xlabel="x [AU]", ylabel="y [AU]")
    a2.legend(fontsize=7, loc="upper right")
    save(fig, "e4_solar_system.png")
    return out


# ---------------------------------------------------------------- E5
def exp_cluster(quick):
    """Softened Plummer cluster: energy error vs. step size for leapfrog."""
    print("E5: Plummer star cluster")
    n = 32 if quick else 64
    t_end = 2.0 if quick else 10.0
    sys0 = sc.plummer(n)
    out = {"n_bodies": n, "t_end": t_end, "softening": sys0.softening, "runs": {}}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for dt in [0.04, 0.02, 0.01, 0.005]:
        r = run(sys0, "leapfrog", dt, t_end, n_records=400)
        ax.semilogy(r.times, np.maximum(r.rel_energy_error, 1e-17), lw=1, label=f"dt={dt}")
        out["runs"][str(dt)] = {"max_rel_energy_error": float(r.rel_energy_error.max())}
    ax.set(xlabel="time (N-body units)", ylabel="|ΔE / E₀|",
           title=f"Plummer cluster N={n}, leapfrog, ε={sys0.softening}")
    ax.legend(fontsize=8)
    save(fig, "e5_cluster.png")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="short runs for a smoke test")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    from nbody import _jit
    _jit.warmup()  # keep JIT compilation out of the timings
    summary = {
        "mode": "quick" if args.quick else "full",
        "E1_energy_drift": exp_energy_drift(args.quick),
        "E2_convergence": exp_convergence(args.quick),
        "E3_figure_eight": exp_figure_eight(args.quick),
        "E4_solar_system": exp_solar_system(args.quick),
        "E5_cluster": exp_cluster(args.quick),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("  wrote results/summary.json")


if __name__ == "__main__":
    main()

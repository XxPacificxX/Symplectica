"""Benchmark: pure NumPy vs. Numba-compiled kernels on the project's real workloads.

Usage (from the project root):
    python experiments/benchmark_jit.py          # full (a few minutes, mostly the NumPy side)
    python experiments/benchmark_jit.py --quick

Outputs: results/benchmark_jit.png and results/benchmark_jit.json
Both paths compute the same thing (see tests/test_jit.py); compile time is
excluded by calling ``_jit.warmup()`` first.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nbody import _jit, accelerations, run  # noqa: E402
from nbody import scenarios as sc  # noqa: E402
from nbody.adaptive import run_adaptive  # noqa: E402
from nbody.chaos import ftle, ftle_adaptive  # noqa: E402
from nbody.tree import accelerations_bh  # noqa: E402

OUT = ROOT / "results"


def timed(fn, repeat=1):
    best = np.inf
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def workloads(quick):
    T8 = sc.FIGURE_EIGHT_PERIOD
    ss = sc.solar_system()
    p4k = sc.plummer(2048 if quick else 4096, seed=1, softening=0.01)
    p16k = sc.plummer(4096 if quick else 16384, seed=2, softening=0.01)
    g = np.linspace(-0.3, 0.3, 9 if quick else 15)
    DX, DY = np.meshgrid(g, g)
    cpos, cvel, cm = sc.figure_eight_perturbed(DX, DY)
    periods = 10 if quick else 30
    pyth_t = 30.0 if quick else 100.0
    return [
        (f"direct gravity, N={len(p4k.pos)}",
         lambda: accelerations(p4k.pos, p4k.masses, 1, 0.01), 3),
        (f"Barnes-Hut θ=0.5, N={len(p16k.pos)}",
         lambda: accelerations_bh(p16k.pos, p16k.masses, 1, 0.01, theta=0.5), 1),
        ("solar system, Yoshida-4, 20 yr (10k steps)",
         lambda: run(ss, "yoshida4", 0.002, 20, n_records=200), 1),
        ("solar system, Wisdom-Holman, 20 yr",
         lambda: run(ss, "wh", 0.002, 20, n_records=200), 1),
        (f"Pythagorean, adaptive Yoshida-6, t={pyth_t:g}",
         lambda: run_adaptive(sc.pythagorean(), "yoshida6", 0.03, pyth_t, record_every=5), 1),
        (f"chaos map fixed-step, {len(g)}² orbits",
         lambda: ftle(cpos, cvel, cm, T8 / 300, periods * T8), 1),
        (f"chaos map adaptive, {len(g)}² orbits",
         lambda: ftle_adaptive(cpos, cvel, cm, periods * T8, eta=0.02), 1),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if not _jit.HAVE_NUMBA:
        sys.exit("Numba is not installed: python -m pip install numba")
    OUT.mkdir(exist_ok=True)
    _jit.warmup()
    rows = []
    for name, fn, rep in workloads(args.quick):
        _jit.set_enabled(False)
        t_np = timed(fn, rep)
        _jit.set_enabled(True)
        t_jit = timed(fn, rep)
        rows.append({"workload": name, "numpy_s": t_np, "numba_s": t_jit, "speedup": t_np / t_jit})
        print(f"  {name:48s} numpy {t_np:8.3f}s  numba {t_jit:8.3f}s  ×{t_np / t_jit:7.1f}")

    import numba
    meta = {"mode": "quick" if args.quick else "full", "python": platform.python_version(),
            "numpy": np.__version__, "numba": numba.__version__,
            "threads": numba.config.NUMBA_NUM_THREADS, "cpu_count": os.cpu_count(),
            "machine": platform.machine(), "rows": rows}
    (OUT / "benchmark_jit.json").write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    sp = [r["speedup"] for r in rows]
    ax.barh(y, sp, color="#1e88e5")
    for yi, r in zip(y, rows, strict=False):
        ax.text(r["speedup"] * 1.05, yi,
                f"×{r['speedup']:.0f}   ({r['numpy_s']:.2g}s → {r['numba_s']:.2g}s)",
                va="center", fontsize=8)
    ax.set_yticks(y, [r["workload"] for r in rows], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1, max(sp) * 30)
    ax.set_xlabel("speed-up of Numba over NumPy (log scale)")
    ax.set_title(f"Numba {numba.__version__}, {numba.config.NUMBA_NUM_THREADS} threads")
    fig.tight_layout()
    fig.savefig(OUT / "benchmark_jit.png", dpi=140)
    print("  wrote results/benchmark_jit.png, results/benchmark_jit.json")


if __name__ == "__main__":
    main()

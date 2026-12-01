"""Compare tiled potential energy against the original all-pairs NumPy diagnostic."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from nbody import __version__
from nbody.physics import potential_energy


def original(pos: np.ndarray, masses: np.ndarray, G: float, softening: float) -> float:
    """Original v0.4.1 potential energy formula from nbody/physics.py."""
    i, j = np.triu_indices(len(masses), k=1)
    d = pos[i] - pos[j]
    r = np.sqrt(np.einsum("ij,ij->i", d, d) + softening**2)
    return float(-G * np.sum(masses[i] * masses[j] / r))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_energy.json"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) < 2:
        parser.error("repeats must be positive and sizes must be at least 2")

    rows = []
    methods = {"original": original, "tiled": potential_energy}
    for size in args.sizes:
        rng = np.random.default_rng(42)
        inputs = (rng.normal(size=(size, 3)), np.full(size, 1 / size), 1.0, 0.01)
        energies = {name: fn(*inputs) for name, fn in methods.items()}
        relative_error = abs((energies["tiled"] - energies["original"]) / energies["original"])
        timings: dict[str, list[float]] = {name: [] for name in methods}
        for repeat in range(args.repeats):
            # Alternate ordering to reduce systematic warm-cache bias.
            order = list(methods)[:: 1 if repeat % 2 == 0 else -1]
            for name in order:
                start = time.perf_counter()
                methods[name](*inputs)
                timings[name].append(time.perf_counter() - start)
        row = {"particles": size, "relative_energy_difference": relative_error, "methods": {}}
        for name, fn in methods.items():
            tracemalloc.start()
            fn(*inputs)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            row["methods"][name] = {
                "seconds": timings[name],
                "median_seconds": statistics.median(timings[name]),
                "peak_traced_bytes": peak,
                "energy": energies[name],
            }
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "symplectica": __version__,
        "seed": 42,
        "G": 1,
        "softening": 0.01,
        "results": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if any(row["relative_energy_difference"] > 1e-13 for row in rows):
        raise SystemExit("tiled and original energies disagree beyond the expected roundoff")


if __name__ == "__main__":
    main()

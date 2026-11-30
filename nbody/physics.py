"""Newtonian gravity: accelerations and conserved quantities.

All functions are vectorised with NumPy and work for any number of bodies N
in 3 dimensions. Arrays use shape (N, 3) for positions/velocities and (N,)
for masses.
"""

from __future__ import annotations

import numpy as np

from . import _jit


def accelerations(pos: np.ndarray, masses: np.ndarray, G: float = 1.0,
                  softening: float = 0.0, block: int = 512) -> np.ndarray:
    """Gravitational acceleration on every body (direct O(N^2) summation).

    a_i = G * sum_{j != i} m_j (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)

    Large N is processed in row blocks to bound memory at O(block * N).
    Uses the compiled kernel from ``_jit`` when Numba is available.
    """
    n = len(pos)
    if _jit.active():
        pos = np.ascontiguousarray(pos, dtype=float)
        m = np.ascontiguousarray(masses, dtype=float)
        if n >= 256:
            return _jit.acc_parallel(pos, m, float(G), float(softening) ** 2)
        return _jit.acc_serial(pos, m, float(G), float(softening) ** 2)
    if n <= block:
        return _acc_rows(pos, pos, masses, G, softening, 0)
    out = np.empty_like(pos)
    for s in range(0, n, block):
        out[s:s + block] = _acc_rows(pos[s:s + block], pos, masses, G, softening, s)
    return out


def _acc_rows(targets, pos, masses, G, softening, offset):
    diff = pos[np.newaxis, :, :] - targets[:, np.newaxis, :]  # r_j - r_i
    dist2 = np.einsum("ijk,ijk->ij", diff, diff) + softening ** 2
    rows = np.arange(len(targets))
    dist2[rows, rows + offset] = 1.0  # self term; zeroed below
    inv3 = dist2 ** -1.5
    inv3[rows, rows + offset] = 0.0
    return G * np.einsum("ij,ijk->ik", inv3 * masses[np.newaxis, :], diff)


def kinetic_energy(vel: np.ndarray, masses: np.ndarray) -> float:
    return float(0.5 * np.sum(masses * np.einsum("ij,ij->i", vel, vel)))


def potential_energy(pos: np.ndarray, masses: np.ndarray, G: float = 1.0,
                     softening: float = 0.0) -> float:
    i, j = np.triu_indices(len(masses), k=1)
    d = pos[i] - pos[j]
    r = np.sqrt(np.einsum("ij,ij->i", d, d) + softening ** 2)
    return float(-G * np.sum(masses[i] * masses[j] / r))


def total_energy(pos, vel, masses, G=1.0, softening=0.0) -> float:
    return kinetic_energy(vel, masses) + potential_energy(pos, masses, G, softening)


def linear_momentum(vel: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return np.sum(masses[:, np.newaxis] * vel, axis=0)


def angular_momentum(pos: np.ndarray, vel: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return np.sum(masses[:, np.newaxis] * np.cross(pos, vel), axis=0)

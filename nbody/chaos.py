"""Chaos diagnostics for ensembles: Lyapunov exponents and disruption times.

Thousands of small systems are integrated *at once* by giving every array a
leading batch axis (B, N, 3). The integrators in ``integrators.py`` only use
elementwise arithmetic, so they work unchanged on batched arrays.

Maximal Lyapunov exponent: two-particle (shadow trajectory) method of
Benettin et al. (1980, Meccanica 15, 9). A copy of each system is offset by
d0 in phase space; every ``renorm_every`` steps we accumulate log(d / d0) and
rescale the separation back to d0.

Caveat that matters for three-body systems: once a body escapes, the
remaining binary + escaper diverge only *linearly*, so the plain finite-time
exponent decays like 1/t and hides the chaos that caused the escape. We
therefore also record the disruption time (first time any body leaves radius
``r_disrupt``) and the exponent measured *up to* disruption.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _jit
from .integrators import INTEGRATORS


def accelerations_batched(pos: np.ndarray, masses: np.ndarray, G: float = 1.0,
                          softening: float = 0.0) -> np.ndarray:
    """Direct-sum gravity for a batch of systems, pos shape (B, N, 3)."""
    diff = pos[:, np.newaxis, :, :] - pos[:, :, np.newaxis, :]  # r_j - r_i
    d2 = np.einsum("bijk,bijk->bij", diff, diff) + softening ** 2
    n = pos.shape[1]
    d2[:, np.arange(n), np.arange(n)] = np.inf  # self term -> 0
    inv3 = d2 ** -1.5
    return G * np.einsum("bij,bijk->bik", inv3 * masses[np.newaxis, np.newaxis, :], diff)


def energy_batched(pos, vel, masses, G=1.0):
    ke = 0.5 * np.einsum("j,bjk,bjk->b", masses, vel, vel)
    i, j = np.triu_indices(len(masses), k=1)
    r = np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
    return ke - G * np.sum(masses[i] * masses[j] / r, axis=1)


@dataclass
class ChaosResult:
    lam: np.ndarray            # (B,) finite-time Lyapunov exponent over the whole run
    lam_bound: np.ndarray      # (B,) exponent measured up to disruption (or run end)
    t_disrupt: np.ndarray      # (B,) disruption time; inf if the system stayed bound
    r_max: np.ndarray          # (B,) largest body distance from the origin
    rel_energy_error: np.ndarray  # (B,) |dE/E| at disruption (or run end if bound)
    times: np.ndarray          # history sample times (if history=True)
    history: np.ndarray        # (n_samples, B) running lambda(t)


def _run_jit(pos0, vel0, masses, G, delta, d0, integrator, adaptive, eta, dt, n_steps, t_end,
             renorm_every, r_disrupt, stop_on_disrupt, max_iters) -> ChaosResult:
    f = lambda a: np.ascontiguousarray(a, dtype=float)  # noqa: E731
    lam, lam_b, t_dis, r_max, dE = _jit.ftle_batch(
        f(pos0), f(vel0), f(pos0 + d0 * delta[..., 0]), f(vel0 + d0 * delta[..., 1]),
        f(masses), float(G), _jit.KIND[integrator], bool(adaptive), float(eta), float(dt),
        int(n_steps), float(t_end), int(renorm_every), float(d0), float(r_disrupt),
        bool(stop_on_disrupt), int(max_iters))
    return ChaosResult(lam, lam_b, t_dis, r_max, dE, np.array([]), np.array([]))


def timescale_batched(pos, vel, masses, G=1.0):
    """Per-system min over pairs of free-fall time and crossing time, shape (B,)."""
    i, j = np.triu_indices(len(masses), k=1)
    dr = pos[:, i] - pos[:, j]
    dv = vel[:, i] - vel[:, j]
    r = np.sqrt(np.einsum("bpk,bpk->bp", dr, dr))
    v = np.sqrt(np.einsum("bpk,bpk->bp", dv, dv)) + 1e-300
    t_ff = np.sqrt(r ** 3 / (G * (masses[i] + masses[j])))
    return np.minimum(t_ff, r / v).min(1)


def ftle_adaptive(pos0: np.ndarray, vel0: np.ndarray, masses: np.ndarray, t_end: float,
                  eta: float = 0.02, integrator: str = "yoshida4", renorm_every: int = 10,
                  d0: float = 1e-8, r_disrupt: float = 3.0, G: float = 1.0, seed: int = 0,
                  max_iters: int = 5_000_000) -> ChaosResult:
    """Like ``ftle`` but every system takes its own adaptive step dt_b = eta * tau_b.

    Base and shadow copies of a system always share the same dt, so they stay
    synchronised in time. Systems leave the batch as soon as they disrupt or
    reach ``t_end``, so the batch shrinks and the cost is set by the systems
    that actually need small steps. Needed because fixed steps produce
    spurious escapes at close encounters (see README, E10).
    """
    step = INTEGRATORS[integrator]
    rng = np.random.default_rng(seed)
    B = pos0.shape[0]

    def acc(x):
        return accelerations_batched(x, masses, G)

    delta = rng.normal(size=(B,) + pos0.shape[1:] + (2,))
    delta /= np.sqrt((delta ** 2).reshape(B, -1).sum(1))[:, None, None, None]

    if _jit.active() and integrator in _jit.KIND:
        return _run_jit(pos0, vel0, masses, G, delta, d0, integrator, True, eta, 0.0, 0,
                        t_end, renorm_every, r_disrupt, True, max_iters)

    E0 = energy_batched(pos0, vel0, masses, G)
    lam = np.full(B, np.nan)
    lam_bound = np.full(B, np.nan)
    t_disrupt = np.full(B, np.inf)
    r_max_out = np.zeros(B)
    dE_out = np.full(B, np.nan)

    ids = np.arange(B)
    xb, vb = pos0.copy(), vel0.copy()
    xs, vs = pos0 + d0 * delta[..., 0], vel0 + d0 * delta[..., 1]
    t = np.zeros(B)
    log_sum = np.zeros(B)
    r_max = np.zeros(B)
    it = 0
    while ids.size and it < max_iters:
        it += 1
        dt = np.minimum(eta * timescale_batched(xb, vb, masses, G), t_end - t)
        D = np.concatenate([dt, dt])[:, None, None]
        X, V = step(np.concatenate([xb, xs]), np.concatenate([vb, vs]), acc, D)
        n = len(ids)
        xb, xs, vb, vs = X[:n], X[n:], V[:n], V[n:]
        t = t + dt
        if it % renorm_every:
            continue
        dx, dv = xs - xb, vs - vb
        d = np.sqrt(np.einsum("bij,bij->b", dx, dx) + np.einsum("bij,bij->b", dv, dv))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_sum += np.log(d / d0)
            scale = (d0 / d)[:, None, None]
        xs, vs = xb + dx * scale, vb + dv * scale
        r_now = np.sqrt(np.einsum("bij,bij->bi", xb, xb)).max(1)
        r_max = np.fmax(r_max, r_now)
        disrupted = r_now > r_disrupt
        finished = t >= t_end * (1 - 1e-12)
        done = disrupted | finished
        if done.any():
            g = ids[done]
            with np.errstate(invalid="ignore", divide="ignore"):
                dE_out[g] = np.abs(energy_batched(xb[done], vb[done], masses, G) / E0[g] - 1)
                lam_bound[g] = log_sum[done] / t[done]
            lam[g] = np.where(disrupted[done], np.nan, lam_bound[g])
            t_disrupt[g] = np.where(disrupted[done], t[done], np.inf)
            r_max_out[g] = r_max[done]
            keep = ~done
            ids, xb, vb, xs, vs = ids[keep], xb[keep], vb[keep], xs[keep], vs[keep]
            t, log_sum, r_max = t[keep], log_sum[keep], r_max[keep]
    return ChaosResult(lam, lam_bound, t_disrupt, r_max_out, dE_out, np.array([]), np.array([]))


def ftle(pos0: np.ndarray, vel0: np.ndarray, masses: np.ndarray, dt: float, t_end: float,
         integrator: str = "yoshida4", renorm_every: int = 10, d0: float = 1e-8,
         r_disrupt: float = 3.0, G: float = 1.0, seed: int = 0,
         history: bool = False) -> ChaosResult:
    """Lyapunov exponents and disruption times for a batch of systems."""
    step = INTEGRATORS[integrator]
    rng = np.random.default_rng(seed)
    B = pos0.shape[0]

    def acc(x):
        return accelerations_batched(x, masses, G)

    delta = rng.normal(size=(B,) + pos0.shape[1:] + (2,))
    delta /= np.sqrt((delta ** 2).reshape(B, -1).sum(1))[:, None, None, None]

    if _jit.active() and integrator in _jit.KIND and not history:
        n_steps = int(round(t_end / dt))
        return _run_jit(pos0, vel0, masses, G, delta, d0, integrator, False, 0.0, dt, n_steps,
                        n_steps * dt, renorm_every, r_disrupt, False, 0)

    xs, vs = pos0 + d0 * delta[..., 0], vel0 + d0 * delta[..., 1]

    # integrate base and shadow together as one batch of 2B systems
    X, V = np.concatenate([pos0, xs]), np.concatenate([vel0, vs])
    E0 = energy_batched(pos0, vel0, masses, G)
    n_steps = int(round(t_end / dt))
    log_sum = np.zeros(B)
    log_at_disrupt = np.full(B, np.nan)
    dE_at_disrupt = np.full(B, np.nan)
    t_disrupt = np.full(B, np.inf)
    r_max = np.zeros(B)
    hist_t, hist = [], []
    for n in range(1, n_steps + 1):
        X, V = step(X, V, acc, dt)
        if n % renorm_every == 0 or n == n_steps:
            t = n * dt
            r_now = np.sqrt(np.einsum("bij,bij->bi", X[:B], X[:B])).max(1)
            r_max = np.fmax(r_max, r_now)
            dx, dv = X[B:] - X[:B], V[B:] - V[:B]
            d = np.sqrt(np.einsum("bij,bij->b", dx, dx) + np.einsum("bij,bij->b", dv, dv))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_sum += np.log(d / d0)
                scale = (d0 / d)[:, None, None]
            X[B:] = X[:B] + dx * scale
            V[B:] = V[:B] + dv * scale
            newly = (r_now > r_disrupt) & ~np.isfinite(t_disrupt)
            if newly.any():
                t_disrupt[newly] = t
                log_at_disrupt[newly] = log_sum[newly]
                with np.errstate(invalid="ignore"):
                    dE_at_disrupt[newly] = np.abs(
                        energy_batched(X[:B][newly], V[:B][newly], masses, G) / E0[newly] - 1)
            if history:
                hist_t.append(t)
                hist.append(log_sum / t)

    T = n_steps * dt
    lam = log_sum / T
    stayed = ~np.isfinite(t_disrupt)
    lam_bound = np.where(stayed, lam, log_at_disrupt / np.where(stayed, 1.0, t_disrupt))
    with np.errstate(invalid="ignore"):
        dE_end = np.abs((energy_batched(X[:B], V[:B], masses, G) - E0) / E0)
    # error while the system was still a bound triple: at disruption, or at the end
    dE = np.where(stayed, dE_end, dE_at_disrupt)
    for arr in (lam, lam_bound):
        arr[~np.isfinite(arr)] = np.nan
    return ChaosResult(lam, lam_bound, t_disrupt, r_max, dE, np.array(hist_t), np.array(hist))

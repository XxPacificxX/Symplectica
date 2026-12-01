"""Optional Numba-compiled kernels.

Every public routine in the package has a pure-NumPy implementation. When
Numba is installed, the hot paths switch to the compiled kernels below:

* direct-sum gravity (serial pairwise loop for small N, multithreaded for large N)
* whole fixed-step and adaptive integration loops (removes per-step Python overhead)
* the universal-variable Kepler solver used by Wisdom-Holman
* the Barnes-Hut tree walk (one thread per particle, explicit stack)
* batched Lyapunov / disruption-time integration (one thread per system)

The compiled code follows the NumPy code operation for operation; only the
floating-point summation order differs, so results agree to round-off (see
tests/test_jit.py). Disable with the environment variable NBODY_DISABLE_JIT=1
or at runtime with ``set_enabled(False)``.
"""

from __future__ import annotations

import os

import numpy as np

try:
    if os.environ.get("NBODY_DISABLE_JIT", "") not in ("", "0"):
        raise ImportError("disabled by NBODY_DISABLE_JIT")
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised in the no-numba CI job
    HAVE_NUMBA = False

_ENABLED = HAVE_NUMBA


def active() -> bool:
    """True when compiled kernels are available and enabled."""
    return _ENABLED


def set_enabled(flag: bool) -> None:
    """Turn the compiled kernels on or off at runtime (no-op without Numba)."""
    global _ENABLED
    _ENABLED = bool(flag) and HAVE_NUMBA


KIND = {"euler": 0, "symplectic_euler": 1, "leapfrog": 2, "rk4": 3, "yoshida4": 4, "yoshida6": 5}
EVALS_PER_STEP = {0: 1, 1: 1, 2: 2, 3: 4, 4: 3, 5: 9}
EVALS_PER_STEP_ARR = np.array([1, 1, 2, 4, 3, 9], dtype=np.int64)

_CBRT2 = 2.0 ** (1.0 / 3.0)
_W1 = 1.0 / (2.0 - _CBRT2)
_W0 = -_CBRT2 / (2.0 - _CBRT2)
Y4C = (_W1 / 2, (_W0 + _W1) / 2, (_W0 + _W1) / 2, _W1 / 2)
Y4D = (_W1, _W0, _W1)
_CBRT5 = 2.0 ** (1.0 / 5.0)
Y6W1 = 1.0 / (2.0 - _CBRT5)
Y6W0 = -_CBRT5 / (2.0 - _CBRT5)


if HAVE_NUMBA:

    # ------------------------------------------------------------ gravity
    @njit(cache=True)
    def acc_serial(pos, m, G, eps2):
        n = pos.shape[0]
        out = np.zeros((n, 3))
        for i in range(n):
            xi, yi, zi = pos[i, 0], pos[i, 1], pos[i, 2]
            for j in range(i + 1, n):
                dx = pos[j, 0] - xi
                dy = pos[j, 1] - yi
                dz = pos[j, 2] - zi
                r2 = dx * dx + dy * dy + dz * dz + eps2
                inv3 = 1.0 / (r2 * np.sqrt(r2))
                fi = G * m[j] * inv3
                fj = G * m[i] * inv3
                out[i, 0] += fi * dx
                out[i, 1] += fi * dy
                out[i, 2] += fi * dz
                out[j, 0] -= fj * dx
                out[j, 1] -= fj * dy
                out[j, 2] -= fj * dz
        return out

    @njit(parallel=True, cache=True)
    def acc_parallel(pos, m, G, eps2):
        n = pos.shape[0]
        out = np.empty((n, 3))
        for i in prange(n):
            ax = 0.0
            ay = 0.0
            az = 0.0
            xi, yi, zi = pos[i, 0], pos[i, 1], pos[i, 2]
            for j in range(n):
                if j == i:
                    continue
                dx = pos[j, 0] - xi
                dy = pos[j, 1] - yi
                dz = pos[j, 2] - zi
                r2 = dx * dx + dy * dy + dz * dz + eps2
                f = G * m[j] / (r2 * np.sqrt(r2))
                ax += f * dx
                ay += f * dy
                az += f * dz
            out[i, 0] = ax
            out[i, 1] = ay
            out[i, 2] = az
        return out

    @njit(cache=True)
    def energy(x, v, m, G, eps2):
        n = x.shape[0]
        ke = 0.0
        for i in range(n):
            ke += 0.5 * m[i] * (v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
        pe = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                r2 = ((x[i, 0] - x[j, 0]) ** 2 + (x[i, 1] - x[j, 1]) ** 2
                      + (x[i, 2] - x[j, 2]) ** 2 + eps2)
                pe -= G * m[i] * m[j] / np.sqrt(r2)
        return ke + pe

    @njit(cache=True)
    def angmom(x, v, m):
        L = np.zeros(3)
        for i in range(x.shape[0]):
            L[0] += m[i] * (x[i, 1] * v[i, 2] - x[i, 2] * v[i, 1])
            L[1] += m[i] * (x[i, 2] * v[i, 0] - x[i, 0] * v[i, 2])
            L[2] += m[i] * (x[i, 0] * v[i, 1] - x[i, 1] * v[i, 0])
        return L

    # --------------------------------------------------------- integrators
    @njit(cache=True)
    def _yoshida4(x, v, m, G, eps2, dt):
        x = x.copy()
        v = v.copy()
        for i in range(4):
            x += Y4C[i] * v * dt
            if i < 3:
                v += Y4D[i] * acc_serial(x, m, G, eps2) * dt
        return x, v

    @njit(cache=True)
    def step(kind, x, v, m, G, eps2, dt):
        if kind == 0:  # euler
            a = acc_serial(x, m, G, eps2)
            return x + v * dt, v + a * dt
        if kind == 1:  # symplectic euler
            v2 = v + acc_serial(x, m, G, eps2) * dt
            return x + v2 * dt, v2
        if kind == 2:  # leapfrog KDK
            vh = v + 0.5 * dt * acc_serial(x, m, G, eps2)
            x2 = x + dt * vh
            return x2, vh + 0.5 * dt * acc_serial(x2, m, G, eps2)
        if kind == 3:  # rk4
            k1x = v
            k1v = acc_serial(x, m, G, eps2)
            k2x = v + 0.5 * dt * k1v
            k2v = acc_serial(x + 0.5 * dt * k1x, m, G, eps2)
            k3x = v + 0.5 * dt * k2v
            k3v = acc_serial(x + 0.5 * dt * k2x, m, G, eps2)
            k4x = v + dt * k3v
            k4v = acc_serial(x + dt * k3x, m, G, eps2)
            return (x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x),
                    v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v))
        if kind == 4:
            return _yoshida4(x, v, m, G, eps2, dt)
        # kind == 5: yoshida6 triple jump
        x, v = _yoshida4(x, v, m, G, eps2, Y6W1 * dt)
        x, v = _yoshida4(x, v, m, G, eps2, Y6W0 * dt)
        return _yoshida4(x, v, m, G, eps2, Y6W1 * dt)

    @njit(cache=True)
    def _all_finite(x):
        for val in x.ravel():
            if not np.isfinite(val):
                return False
        return True

    @njit(cache=True)
    def run_fixed(kind, x, v, m, G, eps2, dt, n_steps, record_every):
        n = x.shape[0]
        cap = n_steps // record_every + 2
        times = np.empty(cap)
        energies = np.empty(cap)
        ang = np.empty((cap, 3))
        traj = np.empty((cap, n, 3))
        vtraj = np.empty((cap, n, 3))
        times[0] = 0.0
        energies[0] = energy(x, v, m, G, eps2)
        ang[0] = angmom(x, v, m)
        traj[0] = x
        vtraj[0] = v
        k = 1
        for s in range(1, n_steps + 1):
            x, v = step(kind, x, v, m, G, eps2, dt)
            if s % record_every == 0 or s == n_steps:
                times[k] = s * dt
                energies[k] = energy(x, v, m, G, eps2)
                ang[k] = angmom(x, v, m)
                traj[k] = x
                vtraj[k] = v
                k += 1
                if not (_all_finite(x) and _all_finite(v)):
                    break
        return times[:k], energies[:k], ang[:k], traj[:k], vtraj[:k], x, v

    # --------------------------------------------------- adaptive stepping
    @njit(cache=True)
    def timescale(x, v, m, G):
        n = x.shape[0]
        best = np.inf
        for i in range(n):
            for j in range(i + 1, n):
                dx = x[i, 0] - x[j, 0]
                dy = x[i, 1] - x[j, 1]
                dz = x[i, 2] - x[j, 2]
                ux = v[i, 0] - v[j, 0]
                uy = v[i, 1] - v[j, 1]
                uz = v[i, 2] - v[j, 2]
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                u = np.sqrt(ux * ux + uy * uy + uz * uz) + 1e-300
                pair_mass = G * (m[i] + m[j])
                tff = np.sqrt(r ** 3 / pair_mass) if pair_mass > 0 else np.inf
                best = min(best, tff, r / u)
        return best

    @njit(cache=True)
    def _grow1(a, cap):
        b = np.empty(cap)
        b[:a.shape[0]] = a
        return b

    @njit(cache=True)
    def _grow2(a, cap):
        b = np.empty((cap, a.shape[1]))
        b[:a.shape[0]] = a
        return b

    @njit(cache=True)
    def _grow3(a, cap):
        b = np.empty((cap, a.shape[1], a.shape[2]))
        b[:a.shape[0]] = a
        return b

    @njit(cache=True)
    def run_adaptive(kind, x, v, m, G, eps2, eta, t_end, symmetric, max_iter, rtol,
                     record_every, max_steps):
        n = x.shape[0]
        ev = EVALS_PER_STEP_ARR[kind]
        cap = 1024
        times = np.empty(cap)
        energies = np.empty(cap)
        ang = np.empty((cap, 3))
        traj = np.empty((cap, n, 3))
        dcap = 4096
        dts = np.empty(dcap)
        times[0] = 0.0
        energies[0] = energy(x, v, m, G, eps2)
        ang[0] = angmom(x, v, m)
        traj[0] = x
        k = 1
        t = 0.0
        s = 0
        evals = 0
        stalled = False
        unconverged = 0
        while t < t_end and s < max_steps:
            tau0 = timescale(x, v, m, G)
            dt = min(eta * tau0, t_end - t)
            if not np.isfinite(dt) or dt <= 0 or t + dt == t:
                stalled = True
                break
            if symmetric and np.isfinite(tau0):
                converged = False
                for _ in range(max_iter):
                    p1, v1 = step(kind, x, v, m, G, eps2, dt)
                    evals += ev
                    dt_new = min(0.5 * eta * (tau0 + timescale(p1, v1, m, G)), t_end - t)
                    converged = abs(dt_new - dt) <= rtol * dt
                    dt = dt_new
                    if converged:
                        break
                if not converged:
                    unconverged += 1
            if not np.isfinite(dt) or dt <= 0 or t + dt == t:
                stalled = True
                break
            x, v = step(kind, x, v, m, G, eps2, dt)
            evals += ev
            t = t_end if dt == t_end - t else t + dt
            if s >= dcap:
                dcap *= 2
                dts = _grow1(dts, dcap)
            dts[s] = dt
            s += 1
            finite = _all_finite(x) and _all_finite(v)
            if s % record_every == 0 or t >= t_end or s == max_steps or not finite:
                if k >= cap:
                    cap *= 2
                    times = _grow1(times, cap)
                    energies = _grow1(energies, cap)
                    ang = _grow2(ang, cap)
                    traj = _grow3(traj, cap)
                times[k] = t
                energies[k] = energy(x, v, m, G, eps2)
                ang[k] = angmom(x, v, m)
                traj[k] = x
                k += 1
            if not finite:
                break
        if t != times[k - 1]:
            if k >= cap:
                times = _grow1(times, 2 * cap)
                energies = _grow1(energies, 2 * cap)
                ang = _grow2(ang, 2 * cap)
                traj = _grow3(traj, 2 * cap)
            times[k] = t
            energies[k] = energy(x, v, m, G, eps2)
            ang[k] = angmom(x, v, m)
            traj[k] = x
            k += 1
        return (
            times[:k], energies[:k], ang[:k], traj[:k], x, v, dts[:s], evals, stalled, unconverged
        )

    # ------------------------------------------------------------- Kepler
    @njit(cache=True)
    def _stumpff(z):
        if z > 1e-2:
            s = np.sqrt(z)
            return (1 - np.cos(s)) / z, (s - np.sin(s)) / (s * z)
        if z < -1e-2:
            s = np.sqrt(-z)
            return (np.cosh(s) - 1) / (-z), (np.sinh(s) - s) / (s * s * s)
        return (1 / 2 - z / 24 + z ** 2 / 720 - z ** 3 / 40320 + z ** 4 / 3628800,
                1 / 6 - z / 120 + z ** 2 / 5040 - z ** 3 / 362880 + z ** 4 / 39916800)

    @njit(cache=True)
    def kepler_drift(r0, v0, mu, dt, tol, max_iter):
        K = r0.shape[0]
        r = np.empty_like(r0)
        v = np.empty_like(v0)
        sqmu = np.sqrt(mu)
        for k in range(K):
            r0n = np.sqrt(r0[k, 0] ** 2 + r0[k, 1] ** 2 + r0[k, 2] ** 2)
            v2 = v0[k, 0] ** 2 + v0[k, 1] ** 2 + v0[k, 2] ** 2
            rdotv = r0[k, 0] * v0[k, 0] + r0[k, 1] * v0[k, 1] + r0[k, 2] * v0[k, 2]
            alpha = 2.0 / r0n - v2 / mu
            chi = sqmu * dt / r0n
            if alpha > 0:
                chi = min(chi, sqmu * abs(alpha) * dt + 2 * np.pi / np.sqrt(abs(alpha)))
            a1 = rdotv / sqmu
            b1 = 1 - alpha * r0n
            for _ in range(max_iter):
                z = alpha * chi * chi
                C, S = _stumpff(z)
                F = a1 * chi * chi * C + b1 * chi ** 3 * S + r0n * chi - sqmu * dt
                dF = a1 * chi * (1 - z * S) + b1 * chi * chi * C + r0n
                d2F = a1 * (1 - z * C) + b1 * chi * (1 - z * S)
                disc = np.sqrt(abs(16.0 * dF * dF - 20.0 * F * d2F))
                sgn = 1.0 if dF >= 0 else -1.0
                dchi = 5.0 * F / (dF + sgn * disc)
                chi -= dchi
                if abs(dchi) <= tol * max(1.0, abs(chi)):
                    break
            z = alpha * chi * chi
            C, S = _stumpff(z)
            f = 1 - chi * chi / r0n * C
            g = dt - chi ** 3 / sqmu * S
            for c in range(3):
                r[k, c] = f * r0[k, c] + g * v0[k, c]
            rn = np.sqrt(r[k, 0] ** 2 + r[k, 1] ** 2 + r[k, 2] ** 2)
            fdot = sqmu / (rn * r0n) * (alpha * chi ** 3 * S - chi)
            gdot = 1 - chi * chi / rn * C
            for c in range(3):
                v[k, c] = fdot * r0[k, c] + gdot * v0[k, c]
        return r, v

    # ------------------------------------------------------ Wisdom-Holman
    @njit(cache=True)
    def _wh_cartesian(Q, V, m, x_cm0, v_cm, t):
        K = Q.shape[0]
        M = m.sum()
        x0 = x_cm0 + v_cm * t
        v0 = v_cm.copy()
        for k in range(K):
            x0 -= m[k + 1] * Q[k] / M
            v0 -= m[k + 1] * V[k] / m[0]
        pos = np.empty((K + 1, 3))
        vel = np.empty((K + 1, 3))
        pos[0] = x0
        vel[0] = v0
        for k in range(K):
            pos[k + 1] = Q[k] + x0
            vel[k + 1] = V[k] + v_cm
        return pos, vel

    @njit(cache=True)
    def _gr_acc(Q, V, mu, c):
        """1PN central-mass term, see wisdom_holman.gr_acceleration."""
        out = np.empty_like(Q)
        for k in range(Q.shape[0]):
            hx = Q[k, 1] * V[k, 2] - Q[k, 2] * V[k, 1]
            hy = Q[k, 2] * V[k, 0] - Q[k, 0] * V[k, 2]
            hz = Q[k, 0] * V[k, 1] - Q[k, 1] * V[k, 0]
            r2 = Q[k, 0] ** 2 + Q[k, 1] ** 2 + Q[k, 2] ** 2
            f = -3.0 * mu * (hx * hx + hy * hy + hz * hz) / (c * c * r2 * r2 * np.sqrt(r2))
            for d in range(3):
                out[k, d] = f * Q[k, d]
        return out

    @njit(cache=True)
    def run_wh(Q, V, m, G, dt, n_steps, record_every, x_cm0, v_cm, c_light):
        """Whole Wisdom-Holman integration (democratic heliocentric), see wisdom_holman.py.
        ``c_light`` > 0 adds the 1PN general-relativity kick."""
        K = Q.shape[0]
        m0 = m[0]
        mp = m[1:].copy()
        gr = c_light > 0
        cap = n_steps // record_every + 2
        times = np.empty(cap)
        energies = np.empty(cap)
        ang = np.empty((cap, 3))
        traj = np.empty((cap, K + 1, 3))
        vtraj = np.empty((cap, K + 1, 3))
        pos, vel = _wh_cartesian(Q, V, m, x_cm0, v_cm, 0.0)
        times[0] = 0.0
        energies[0] = energy(pos, vel, m, G, 0.0)
        ang[0] = angmom(pos, vel, m)
        traj[0] = pos
        vtraj[0] = vel
        k = 1
        a = acc_serial(Q, mp, G, 0.0)
        evals = 1
        for s in range(1, n_steps + 1):
            if gr:
                V = V + 0.5 * dt * (a + _gr_acc(Q, V, G * m0, c_light))
            else:
                V = V + 0.5 * dt * a
            P = np.zeros(3)
            for j in range(K):
                P += mp[j] * V[j]
            Q = Q + 0.5 * dt * P / m0
            Q, V = kepler_drift(Q, V, G * m0, dt, 1e-15, 60)
            P = np.zeros(3)
            for j in range(K):
                P += mp[j] * V[j]
            Q = Q + 0.5 * dt * P / m0
            a = acc_serial(Q, mp, G, 0.0)
            evals += 1
            if gr:
                V = V + 0.5 * dt * (a + _gr_acc(Q, V, G * m0, c_light))
            else:
                V = V + 0.5 * dt * a
            if s % record_every == 0 or s == n_steps:
                pos, vel = _wh_cartesian(Q, V, m, x_cm0, v_cm, s * dt)
                times[k] = s * dt
                energies[k] = energy(pos, vel, m, G, 0.0)
                ang[k] = angmom(pos, vel, m)
                traj[k] = pos
                vtraj[k] = vel
                k += 1
                if not (_all_finite(pos) and _all_finite(vel)):
                    break
        pos, vel = _wh_cartesian(Q, V, m, x_cm0, v_cm, times[k - 1])
        return times[:k], energies[:k], ang[:k], traj[:k], vtraj[:k], pos, vel, evals

    # --------------------------------------------------------- Barnes-Hut
    @njit(cache=True)
    def build_tree(pos, masses, center0, half0, leaf_size, max_depth):
        """Octree build, breadth-first. Leaves own contiguous ranges of ``order``,
        so the particle order array is simply the final permutation."""
        n = pos.shape[0]
        order = np.arange(n)
        buf = np.empty(n, dtype=np.int64)
        cap = 2 * n + 64
        com = np.empty((cap, 3))
        mass = np.empty(cap)
        center = np.empty((cap, 3))
        half = np.empty(cap)
        start = np.empty(cap, dtype=np.int64)
        count = np.empty(cap, dtype=np.int64)
        depth = np.empty(cap, dtype=np.int64)
        child_start = np.zeros(cap, dtype=np.int64)
        child_count = np.zeros(cap, dtype=np.int64)
        leaf_start = np.zeros(cap, dtype=np.int64)
        leaf_count = np.zeros(cap, dtype=np.int64)
        children = np.empty(cap, dtype=np.int64)
        n_children = 0
        center[0] = center0
        half[0] = half0
        start[0] = 0
        count[0] = n
        depth[0] = 0
        nn = 1
        head = 0
        while head < nn:
            nd = head
            head += 1
            s0 = start[nd]
            c0 = count[nd]
            M = 0.0
            cx = 0.0
            cy = 0.0
            cz = 0.0
            for q in range(s0, s0 + c0):
                j = order[q]
                M += masses[j]
                cx += masses[j] * pos[j, 0]
                cy += masses[j] * pos[j, 1]
                cz += masses[j] * pos[j, 2]
            mass[nd] = M
            com[nd, 0] = cx / M
            com[nd, 1] = cy / M
            com[nd, 2] = cz / M
            if c0 <= leaf_size or depth[nd] >= max_depth:
                leaf_start[nd] = s0
                leaf_count[nd] = c0
                continue
            # counting sort of this node's particles into the 8 octants
            counts = np.zeros(8, dtype=np.int64)
            codes = np.empty(c0, dtype=np.int64)
            for q in range(c0):
                j = order[s0 + q]
                o = ((1 if pos[j, 0] > center[nd, 0] else 0)
                     + (2 if pos[j, 1] > center[nd, 1] else 0)
                     + (4 if pos[j, 2] > center[nd, 2] else 0))
                codes[q] = o
                counts[o] += 1
            offs = np.zeros(8, dtype=np.int64)
            for o in range(1, 8):
                offs[o] = offs[o - 1] + counts[o - 1]
            fill = offs.copy()
            for q in range(c0):
                buf[s0 + fill[codes[q]]] = order[s0 + q]
                fill[codes[q]] += 1
            order[s0:s0 + c0] = buf[s0:s0 + c0]
            # grow node storage if needed (at most 8 new nodes)
            if nn + 8 > cap or n_children + 8 > children.shape[0]:
                newcap = 2 * cap
                com = _grow2(com, newcap)
                center = _grow2(center, newcap)
                mass = _grow1(mass, newcap)
                half = _grow1(half, newcap)
                start = _growi(start, newcap)
                count = _growi(count, newcap)
                depth = _growi(depth, newcap)
                child_start = _growi(child_start, newcap)
                child_count = _growi(child_count, newcap)
                leaf_start = _growi(leaf_start, newcap)
                leaf_count = _growi(leaf_count, newcap)
                children = _growi(children, newcap)
                cap = newcap
            child_start[nd] = n_children
            h = half[nd] / 2
            for o in range(8):
                if counts[o] == 0:
                    continue
                center[nn, 0] = center[nd, 0] + ((o & 1) * 2 - 1) * h
                center[nn, 1] = center[nd, 1] + (((o >> 1) & 1) * 2 - 1) * h
                center[nn, 2] = center[nd, 2] + (((o >> 2) & 1) * 2 - 1) * h
                half[nn] = h
                start[nn] = s0 + offs[o]
                count[nn] = counts[o]
                depth[nn] = depth[nd] + 1
                child_start[nn] = 0
                child_count[nn] = 0
                leaf_start[nn] = 0
                leaf_count[nn] = 0
                children[n_children] = nn
                n_children += 1
                child_count[nd] += 1
                nn += 1
        return (com[:nn].copy(), mass[:nn].copy(), center[:nn].copy(), half[:nn].copy(),
                child_start[:nn].copy(), child_count[:nn].copy(), children[:n_children].copy(),
                leaf_start[:nn].copy(), leaf_count[:nn].copy(), order)

    @njit(cache=True)
    def _growi(a, cap):
        b = np.zeros(cap, dtype=np.int64)
        b[:a.shape[0]] = a
        return b

    @njit(parallel=True, cache=True)
    def bh_walk(pos, masses, G, eps2, theta, com, mass, center, half, child_start,
                child_count, children, leaf_start, leaf_count, order):
        n = pos.shape[0]
        acc = np.zeros((n, 3))
        ncell = np.zeros(n, dtype=np.int64)
        ndir = np.zeros(n, dtype=np.int64)
        th2 = theta * theta
        for i in prange(n):
            stack = np.empty(1024, dtype=np.int64)
            stack[0] = 0
            sp = 1
            px, py, pz = pos[i, 0], pos[i, 1], pos[i, 2]
            ax = 0.0
            ay = 0.0
            az = 0.0
            while sp > 0:
                sp -= 1
                nd = stack[sp]
                dx = com[nd, 0] - px
                dy = com[nd, 1] - py
                dz = com[nd, 2] - pz
                r2 = dx * dx + dy * dy + dz * dz
                h = half[nd]
                inside = (abs(px - center[nd, 0]) <= h and abs(py - center[nd, 1]) <= h
                          and abs(pz - center[nd, 2]) <= h)
                size = 2.0 * h
                if (not inside) and size * size < th2 * r2:
                    re = r2 + eps2
                    w = G * mass[nd] / (re * np.sqrt(re))
                    ax += w * dx
                    ay += w * dy
                    az += w * dz
                    ncell[i] += 1
                elif child_count[nd] == 0:
                    for q in range(leaf_start[nd], leaf_start[nd] + leaf_count[nd]):
                        j = order[q]
                        if j == i:
                            continue
                        ex = pos[j, 0] - px
                        ey = pos[j, 1] - py
                        ez = pos[j, 2] - pz
                        re = ex * ex + ey * ey + ez * ez + eps2
                        w = G * masses[j] / (re * np.sqrt(re))
                        ax += w * ex
                        ay += w * ey
                        az += w * ez
                        ndir[i] += 1
                else:
                    for c in range(child_start[nd], child_start[nd] + child_count[nd]):
                        stack[sp] = children[c]
                        sp += 1
            acc[i, 0] = ax
            acc[i, 1] = ay
            acc[i, 2] = az
        return acc, ncell.sum(), ndir.sum()

    # ------------------------------------------------ batched Lyapunov maps
    @njit(cache=True)
    def _ftle_one(x, v, xs, vs, m, G, kind, adaptive, eta, dt_fixed, n_steps, t_end,
                  renorm_every, d0, r_disrupt, stop_on_disrupt, max_iters):
        E0 = energy(x, v, m, G, 0.0)
        t = 0.0
        s = 0
        log_sum = 0.0
        r_max = 0.0
        t_dis = np.inf
        log_dis = np.nan
        dE_dis = np.nan
        ok = True
        while True:
            if adaptive:
                if t >= t_end * (1 - 1e-12) or s >= max_iters:
                    break
                dt = min(eta * timescale(x, v, m, G), t_end - t)
            else:
                if s >= n_steps:
                    break
                dt = dt_fixed
            x, v = step(kind, x, v, m, G, 0.0, dt)
            xs, vs = step(kind, xs, vs, m, G, 0.0, dt)
            s += 1
            t = t + dt if adaptive else s * dt_fixed
            last = (t >= t_end * (1 - 1e-12)) if adaptive else (s == n_steps)
            if s % renorm_every == 0 or last:
                d2 = 0.0
                for i in range(x.shape[0]):
                    for c in range(3):
                        d2 += (xs[i, c] - x[i, c]) ** 2 + (vs[i, c] - v[i, c]) ** 2
                d = np.sqrt(d2)
                if not (np.isfinite(d) and d > 0):
                    ok = False
                    break
                log_sum += np.log(d / d0)
                sc = d0 / d
                xs = x + (xs - x) * sc
                vs = v + (vs - v) * sc
                r_now = 0.0
                for i in range(x.shape[0]):
                    r_now = max(r_now, np.sqrt(x[i, 0] ** 2 + x[i, 1] ** 2 + x[i, 2] ** 2))
                r_max = max(r_max, r_now)
                if r_now > r_disrupt and not np.isfinite(t_dis):
                    t_dis = t
                    log_dis = log_sum
                    dE_dis = abs(energy(x, v, m, G, 0.0) / E0 - 1)
                    if stop_on_disrupt:
                        break
        disrupted = np.isfinite(t_dis)
        if not ok:
            return np.nan, np.nan, t_dis, r_max, np.nan
        dE = dE_dis if disrupted else abs(energy(x, v, m, G, 0.0) / E0 - 1)
        if adaptive:
            lam_b = log_dis / t_dis if disrupted else log_sum / t
            lam = np.nan if disrupted else lam_b
        else:
            lam = log_sum / (n_steps * dt_fixed)
            lam_b = log_dis / t_dis if disrupted else lam
        return lam, lam_b, t_dis, r_max, dE

    @njit(parallel=True, cache=True)
    def ftle_batch(X, V, XS, VS, m, G, kind, adaptive, eta, dt_fixed, n_steps, t_end,
                   renorm_every, d0, r_disrupt, stop_on_disrupt, max_iters):
        B = X.shape[0]
        lam = np.empty(B)
        lam_b = np.empty(B)
        t_dis = np.empty(B)
        r_max = np.empty(B)
        dE = np.empty(B)
        for b in prange(B):
            res = _ftle_one(X[b].copy(), V[b].copy(), XS[b].copy(), VS[b].copy(), m, G,
                            kind, adaptive, eta, dt_fixed, n_steps, t_end, renorm_every,
                            d0, r_disrupt, stop_on_disrupt, max_iters)
            lam[b], lam_b[b], t_dis[b], r_max[b], dE[b] = res
        return lam, lam_b, t_dis, r_max, dE


def warmup() -> None:
    """Compile (or load from cache) every kernel on tiny inputs, so that
    timing measurements do not include JIT compilation."""
    if not active():
        return
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    v = np.array([[0.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0]])
    m = np.ones(3)
    acc_serial(x, m, 1.0, 0.0)
    acc_parallel(x, m, 1.0, 0.0)
    for kind in range(6):
        run_fixed(kind, x, v, m, 1.0, 0.0, 1e-3, 2, 1)
    run_adaptive(4, x, v, m, 1.0, 0.0, 0.01, 1e-3, True, 8, 1e-10, 1, 10)
    kepler_drift(x[1:], v[1:], 1.0, 1e-3, 1e-15, 60)
    for c_light in (0.0, 1e4):
        run_wh(x[1:].copy(), v[1:].copy(), m, 1.0, 1e-3, 2, 1, np.zeros(3), np.zeros(3), c_light)
    from .tree import accelerations_bh
    accelerations_bh(np.random.default_rng(0).normal(size=(40, 3)), np.ones(40), theta=0.5)
    X = x[None].copy()
    V = v[None].copy()
    ftle_batch(X, V, X + 1e-8, V, m, 1.0, 4, True, 0.02, 1e-3, 2, 1e-3, 1, 1e-8, 3.0, True, 10)
    ftle_batch(X, V, X + 1e-8, V, m, 1.0, 4, False, 0.02, 1e-3, 2, 2e-3, 1, 1e-8, 3.0, False, 10)

"""Time integrators for second-order ODEs  x'' = a(x).

Every integrator has the signature

    step(pos, vel, acc, dt) -> (new_pos, new_vel)

where ``acc(pos)`` returns accelerations. Integrators never mutate inputs.

| name             | order | symplectic | force evals / step |
|------------------|-------|------------|--------------------|
| euler            | 1     | no         | 1                  |
| symplectic_euler | 1     | yes        | 1                  |
| leapfrog         | 2     | yes        | 2 (1 if cached)    |
| rk4              | 4     | no         | 4                  |
| yoshida4         | 4     | yes        | 3                  |
| yoshida6         | 6     | yes        | 9                  |

The Wisdom-Holman map lives in ``wisdom_holman.py`` because it needs the
mass hierarchy, not just a generic acceleration function.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Acc = Callable[[np.ndarray], np.ndarray]


def euler(pos, vel, acc: Acc, dt):
    """Explicit (forward) Euler. Included as the baseline that fails."""
    a = acc(pos)
    return pos + vel * dt, vel + a * dt


def symplectic_euler(pos, vel, acc: Acc, dt):
    """Semi-implicit Euler: kick with a(x_n), then drift with the new velocity."""
    v = vel + acc(pos) * dt
    return pos + v * dt, v


def leapfrog(pos, vel, acc: Acc, dt):
    """Kick-drift-kick leapfrog (velocity Verlet)."""
    v_half = vel + 0.5 * dt * acc(pos)
    x = pos + dt * v_half
    v = v_half + 0.5 * dt * acc(x)
    return x, v


def rk4(pos, vel, acc: Acc, dt):
    """Classical 4th-order Runge-Kutta on the first-order system (x, v)."""
    k1x, k1v = vel, acc(pos)
    k2x, k2v = vel + 0.5 * dt * k1v, acc(pos + 0.5 * dt * k1x)
    k3x, k3v = vel + 0.5 * dt * k2v, acc(pos + 0.5 * dt * k2x)
    k4x, k4v = vel + dt * k3v, acc(pos + dt * k3x)
    x = pos + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
    v = vel + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return x, v


# Yoshida (1990) 4th-order symplectic composition of leapfrog.
_CBRT2 = 2.0 ** (1.0 / 3.0)
_W1 = 1.0 / (2.0 - _CBRT2)
_W0 = -_CBRT2 / (2.0 - _CBRT2)
_YOSHIDA_C = (_W1 / 2, (_W0 + _W1) / 2, (_W0 + _W1) / 2, _W1 / 2)
_YOSHIDA_D = (_W1, _W0, _W1)


def yoshida4(pos, vel, acc: Acc, dt):
    """Yoshida 4th-order symplectic integrator (drift-kick sequence)."""
    x, v = pos, vel
    for i in range(4):
        x = x + _YOSHIDA_C[i] * v * dt
        if i < 3:
            v = v + _YOSHIDA_D[i] * acc(x) * dt
    return x, v


# Triple-jump composition of yoshida4 -> 6th order (Yoshida 1990; Suzuki 1990).
_CBRT5 = 2.0 ** (1.0 / 5.0)
_W1_6 = 1.0 / (2.0 - _CBRT5)
_W0_6 = -_CBRT5 / (2.0 - _CBRT5)


def yoshida6(pos, vel, acc: Acc, dt):
    """6th-order symplectic integrator: yoshida4 steps of w1*dt, w0*dt, w1*dt."""
    x, v = yoshida4(pos, vel, acc, _W1_6 * dt)
    x, v = yoshida4(x, v, acc, _W0_6 * dt)
    return yoshida4(x, v, acc, _W1_6 * dt)


INTEGRATORS = {
    "euler": euler,
    "symplectic_euler": symplectic_euler,
    "leapfrog": leapfrog,
    "rk4": rk4,
    "yoshida4": yoshida4,
    "yoshida6": yoshida6,
}

ORDER = {"euler": 1, "symplectic_euler": 1, "leapfrog": 2, "rk4": 4, "yoshida4": 4,
         "yoshida6": 6, "wh": 2}
SYMPLECTIC = {"euler": False, "symplectic_euler": True, "leapfrog": True,
              "rk4": False, "yoshida4": True, "yoshida6": True, "wh": True}

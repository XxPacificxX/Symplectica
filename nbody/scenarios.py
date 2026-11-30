"""Initial conditions for test problems.

Sources (numbers only; all physical constants are published scientific facts):
- Figure-eight three-body orbit: A. Chenciner & R. Montgomery, "A remarkable
  periodic solution of the three-body problem in the case of equal masses",
  Annals of Mathematics 152 (2000) 881-901. Initial conditions to 8 digits as
  commonly quoted from C. Simo's numerical computation.
- Planetary semi-major axes, eccentricities and mass ratios: rounded values
  from the NASA Planetary Fact Sheet (public US-government data).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class System:
    name: str
    pos: np.ndarray
    vel: np.ndarray
    masses: np.ndarray
    G: float = 1.0
    softening: float = 0.0
    c_light: float = 0.0  # > 0 adds the 1PN general-relativity term (Wisdom-Holman only)

    def to_com_frame(self) -> System:
        """Shift to centre-of-mass position and velocity = 0."""
        M = self.masses.sum()
        r_cm = (self.masses[:, None] * self.pos).sum(0) / M
        v_cm = (self.masses[:, None] * self.vel).sum(0) / M
        return System(self.name, self.pos - r_cm, self.vel - v_cm,
                      self.masses.copy(), self.G, self.softening, self.c_light)


# ---------------------------------------------------------------- two-body
def kepler(e: float = 0.6, a: float = 1.0, m1: float = 1.0, m2: float = 0.1) -> System:
    """Two bodies on a bound Kepler ellipse, starting at periapsis (G = 1)."""
    mu = m1 + m2
    r_p = a * (1 - e)
    v_p = np.sqrt(mu * (1 + e) / r_p)
    pos = np.array([[0.0, 0, 0], [r_p, 0, 0]])
    vel = np.array([[0.0, 0, 0], [0, v_p, 0]])
    return System(f"kepler_e{e}", pos, vel, np.array([m1, m2])).to_com_frame()


def kepler_period(a: float = 1.0, m1: float = 1.0, m2: float = 0.1) -> float:
    return 2 * np.pi * np.sqrt(a ** 3 / (m1 + m2))


def kepler_exact_separation(t: float, e: float = 0.6, a: float = 1.0,
                            m1: float = 1.0, m2: float = 0.1) -> np.ndarray:
    """Analytic r2 - r1 at time t (Kepler's equation solved by Newton)."""
    mu = m1 + m2
    M = np.sqrt(mu / a ** 3) * t
    E = M if e < 0.8 else np.pi
    for _ in range(50):
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= dE
        if abs(dE) < 1e-15:
            break
    return np.array([a * (np.cos(E) - e), a * np.sqrt(1 - e ** 2) * np.sin(E), 0.0])


# ------------------------------------------------------------ three-body
FIGURE_EIGHT_PERIOD = 6.32591398


def figure_eight() -> System:
    """Equal-mass choreography of Chenciner & Montgomery (G = m = 1)."""
    x1 = np.array([0.97000436, -0.24308753, 0.0])
    v3 = np.array([-0.93240737, -0.86473146, 0.0])
    pos = np.array([x1, -x1, np.zeros(3)])
    vel = np.array([-v3 / 2, -v3 / 2, v3])
    return System("figure_eight", pos, vel, np.ones(3))


def figure_eight_perturbed(dvx: np.ndarray,
                           dvy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch of figure-eight ICs with body 3's velocity shifted by (dvx, dvy).

    Bodies 1 and 2 absorb -dv/2 each so total momentum stays zero.
    Returns pos (B, 3, 3), vel (B, 3, 3), masses (3,).
    """
    base = figure_eight()
    dvx, dvy = np.ravel(dvx), np.ravel(dvy)
    B = len(dvx)
    dv = np.zeros((B, 3))
    dv[:, 0], dv[:, 1] = dvx, dvy
    pos = np.repeat(base.pos[None], B, axis=0)
    vel = np.repeat(base.vel[None], B, axis=0)
    vel[:, 2] += dv
    vel[:, 0] -= dv / 2
    vel[:, 1] -= dv / 2
    return pos, vel, base.masses


def pythagorean() -> System:
    """Burrau's problem: masses 3, 4, 5 at rest on a 3-4-5 right triangle (G = 1).

    A standard test of close-encounter handling (Szebehely & Peters 1967, AJ 72, 876).
    """
    pos = np.array([[1.0, 3.0, 0.0], [-2.0, -1.0, 0.0], [1.0, -1.0, 0.0]])
    return System("pythagorean", pos, np.zeros((3, 3)), np.array([3.0, 4.0, 5.0]))


# ------------------------------------------------------------ solar system
# (name, semi-major axis [AU], eccentricity, mass [solar masses])
PLANETS = [
    ("Mercury", 0.387, 0.2056, 1.660e-7),
    ("Venus",   0.723, 0.0068, 2.448e-6),
    ("Earth",   1.000, 0.0167, 3.003e-6),
    ("Mars",    1.524, 0.0934, 3.227e-7),
    ("Jupiter", 5.203, 0.0484, 9.546e-4),
    ("Saturn",  9.537, 0.0542, 2.858e-4),
]
G_AU_YR_MSUN = 4 * np.pi ** 2  # G in AU^3 / (M_sun yr^2)
C_LIGHT_AU_YR = 63241.07708  # speed of light in AU per Julian year (IAU 2012 au)


def solar_system(planets: list[str] | None = None, gr: bool = False) -> System:
    """Sun plus planets, each placed at perihelion in the ecliptic plane.

    ``planets`` selects a subset by name (default: all six). Each planet keeps
    its perihelion direction from the full system regardless of the subset.
    ``gr=True`` enables the first post-Newtonian correction from the Sun.
    Perihelion longitudes are spread out deterministically; this is a
    physically realistic test configuration, not an ephemeris.
    """
    G = G_AU_YR_MSUN
    names = [p[0] for p in PLANETS] if planets is None else planets
    unknown = set(names) - {p[0] for p in PLANETS}
    if unknown:
        raise ValueError(f"unknown planets: {sorted(unknown)}")
    pos, vel, masses = [[0.0, 0, 0]], [[0.0, 0, 0]], [1.0]
    for k, (name, a, e, m) in enumerate(PLANETS):
        if name not in names:
            continue
        r_p = a * (1 - e)
        v_p = np.sqrt(G * (1 + m) * (1 + e) / r_p)
        phi = 2.399963 * k  # golden-angle spacing
        c, s = np.cos(phi), np.sin(phi)
        pos.append([r_p * c, r_p * s, 0.0])
        vel.append([-v_p * s, v_p * c, 0.0])
        masses.append(m)
    label = "solar_system" if planets is None else "sun+" + "+".join(names)
    return System(label, np.array(pos), np.array(vel), np.array(masses), G=G,
                  c_light=C_LIGHT_AU_YR if gr else 0.0).to_com_frame()


# ------------------------------------------------------------ star cluster
def plummer(n: int = 64, seed: int = 0, softening: float = 0.05) -> System:
    """Plummer-sphere star cluster in N-body units (G = M = 1, E = -1/4).

    Sampling follows Aarseth, Henon & Wielen (1974).
    """
    rng = np.random.default_rng(seed)
    m = np.full(n, 1.0 / n)
    r = 1.0 / np.sqrt(rng.uniform(0, 1, n) ** (-2 / 3) - 1)
    pos = r[:, None] * _random_unit_vectors(rng, n)

    q = np.empty(n)
    for i in range(n):  # rejection sampling of q = v / v_esc
        while True:
            x, y = rng.uniform(0, 1), rng.uniform(0, 0.1)
            if y < x * x * (1 - x * x) ** 3.5:
                q[i] = x
                break
    v_esc = np.sqrt(2.0) * (1 + r * r) ** -0.25
    vel = (q * v_esc)[:, None] * _random_unit_vectors(rng, n)

    scale = 3 * np.pi / 16  # convert Plummer scale length to N-body units
    pos *= scale
    vel /= np.sqrt(scale)
    return System(f"plummer_{n}", pos, vel, m, softening=softening).to_com_frame()


def _random_unit_vectors(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)

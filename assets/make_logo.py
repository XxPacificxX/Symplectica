"""Generate the Symplectica logo from the project's own physics.

The curve is the Chenciner-Montgomery figure-eight orbit integrated with
Symplectica's Yoshida-6 integrator; the three dots are the bodies at t = 0.

Usage (from the project root):  python assets/make_logo.py
Outputs: assets/logo-{light,dark}.{svg,png} (banner) and assets/icon.{svg,png}
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from nbody import run  # noqa: E402
from nbody import scenarios as sc  # noqa: E402

plt.rcParams["svg.fonttype"] = "path"  # text as outlines: renders identically everywhere
OUT = ROOT / "assets"

ORBIT = LinearSegmentedColormap.from_list(
    "symplectica", ["#5b3cc4", "#2f80ed", "#18c3c8", "#5b3cc4"])
BODY = ["#ff7a59", "#ffc145", "#18c3c8"]

THEMES = {
    "light": {"text": "#16213e", "sub": "#5a6478", "ring": "#ffffff"},
    "dark": {"text": "#f2f5fa", "sub": "#9aa6bd", "ring": "#0d1117"},
}


def orbit():
    s = sc.figure_eight()
    r = run(s, "yoshida6", sc.FIGURE_EIGHT_PERIOD / 2000, sc.FIGURE_EIGHT_PERIOD,
            n_records=2000)
    return r.trajectory[:, 0, :2], s.pos[:, :2]


def draw_mark(ax, path, bodies, ring, scale=1.0):
    pts = path.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    phase = np.linspace(0, 1, len(segs))
    for lw, alpha in ((14 * scale, 0.10), (8 * scale, 0.18)):  # soft glow
        ax.add_collection(LineCollection(segs, colors=ORBIT(phase), linewidths=lw,
                                         alpha=alpha, capstyle="round"))
    ax.add_collection(LineCollection(segs, colors=ORBIT(phase), linewidths=3.2 * scale,
                                     capstyle="round"))
    for (x, y), c, size in zip(bodies, BODY, (260, 260, 330), strict=False):
        ax.scatter([x], [y], s=size * scale ** 2, color=c, edgecolors=ring,
                   linewidths=2.5 * scale, zorder=5)


def banner(path, bodies, theme):
    t = THEMES[theme]
    fig = plt.figure(figsize=(8, 2.2))
    ax = fig.add_axes((0.02, 0.06, 0.30, 0.88))
    draw_mark(ax, path, bodies, t["ring"])
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.6, 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.35, 0.56, "Symplectica", fontsize=40, fontweight="bold", color=t["text"],
             va="center")
    fig.text(0.355, 0.24, "structure-preserving N-body dynamics", fontsize=14.5,
             color=t["sub"], va="center")
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"logo-{theme}.{ext}", dpi=200, transparent=True,
                    bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def icon(path, bodies):
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.add_patch(plt.Circle((0, 0), 1.38, color="#0f1630"))
    draw_mark(ax, path * 1.0, bodies, "#0f1630", scale=1.25)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"icon.{ext}", dpi=128, transparent=True)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    path, bodies = orbit()
    for theme in THEMES:
        banner(path, bodies, theme)
    icon(path, bodies)
    print("wrote assets/logo-light.*, assets/logo-dark.*, assets/icon.*")


if __name__ == "__main__":
    main()

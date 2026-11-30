"""Render the README animation: order (figure-eight) next to chaos (Pythagorean).

Both panels are real Symplectica integrations: Yoshida-6 for the figure-eight
choreography and time-symmetric adaptive Yoshida-6 for Burrau's problem.

Usage (from the project root):  python assets/make_animation.py
Output: assets/demo.gif
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from nbody import run
from nbody import scenarios as sc
from nbody.adaptive import run_adaptive

OUT = ROOT / "assets" / "demo.gif"
BG = "#0d1117"
TEXT = "#c9d1d9"
COLORS = ["#ff7a59", "#ffc145", "#18c3c8"]
FRAMES = 240
TRAIL = 60
PYTH_T = 58.0  # ends as the lightest body is ejected and the binary recoils


def resample(times, traj, frame_times):
    """Linear interpolation of an (n, N, 3) trajectory onto uniform frame times."""
    out = np.empty((len(frame_times), traj.shape[1], 2))
    for b in range(traj.shape[1]):
        for d in range(2):
            out[:, b, d] = np.interp(frame_times, times, traj[:, b, d])
    return out


def main():
    T8 = sc.FIGURE_EIGHT_PERIOD
    f8 = run(sc.figure_eight(), "yoshida6", T8 / 400, 3 * T8, n_records=3 * 400)
    py = run_adaptive(sc.pythagorean(), "yoshida6", 0.03, PYTH_T, record_every=1)
    f8_xy = resample(f8.times, f8.trajectory, np.linspace(0, 3 * T8, FRAMES))
    py_xy = resample(py.times, py.trajectory, np.linspace(0, PYTH_T, FRAMES))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), facecolor=BG)
    panels = []
    for ax, xy, title, x_text, lim in [
            (axes[0], f8_xy, "Order: figure-eight choreography", 0.25,
             (-1.3, 1.3, -1.3, 1.3)),
            (axes[1], py_xy, "Chaos: Pythagorean three-body problem", 0.75,
             (-4.5, 4.5, -4.5, 4.5))]:
        ax.set_facecolor(BG)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.text(x_text, 0.92, title, ha="center", color=TEXT, fontsize=9.5)
        trails = [ax.plot([], [], color=c, lw=1.4, alpha=0.75)[0] for c in COLORS]
        dots = [ax.plot([], [], "o", color=c, ms=7, mec=BG, mew=1.2)[0] for c in COLORS]
        panels.append((xy, trails, dots))
    fig.text(0.5, 0.04, "Symplectica · structure-preserving N-body dynamics",
             ha="center", color="#6e7681", fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.09, wspace=0.05)

    def update(i):
        artists = []
        for xy, trails, dots in panels:
            lo = max(0, i - TRAIL)
            for b in range(3):
                trails[b].set_data(xy[lo:i + 1, b, 0], xy[lo:i + 1, b, 1])
                dots[b].set_data([xy[i, b, 0]], [xy[i, b, 1]])
                artists += [trails[b], dots[b]]
        return artists

    anim = FuncAnimation(fig, update, frames=FRAMES, blit=True)
    anim.save(OUT, writer=PillowWriter(fps=24), dpi=90, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

# Changelog

All notable changes to Symplectica. Versions follow [semantic versioning](https://semver.org).

## [1.0.0] - 2026-12-16

- Paper rewritten in LaTeX (`paper/latex/main.tex`) for arXiv and journal submission. It now
  leads with the fixed-step stability-map result, adds a related-work section (Brutus
  reliability studies, REBOUND, hybrid integrators, MEGNO), merges the independent
  validation into Results, and corrects the experiment and test counts.
- E10 description corrected: the adaptive map re-integrates the whole grid with adaptive
  Yoshida-4 (eta = 0.02), not sampled orbits.
- Added `tools/make_arxiv_bundle.py`, which builds a self-contained arXiv tarball.
- The ReportLab script is kept as the legacy first-draft build.

## [0.5.0]

- Added independent DOP853 validation with analytical and optional IAS15 comparisons,
  convergence and reversibility checks, and JSON/CSV exports.
- Added reproducible close-encounter and false-radius-crossing controls.
- Bounded NumPy potential-energy scratch memory using pairs of 256-body tiles.
- Improved adaptive termination reporting and rejected unsupported force-model combinations.
- Added cross-platform CI jobs, an advisory audit, and contributor and security guidance.

## [0.4.1] - 2026-11-30

### Fixed
- `pip install` failed in CI from 0.3.0 onward. The `[project.optional-dependencies]` header
  had been placed above `keywords` and `classifiers`, so TOML assigned those to that table
  and pip rejected `"celestial mechanics"` as a requirement. They are back under `[project]`.

### Added
- `tests/test_packaging.py`: checks the `pyproject.toml` layout and that the package version
  matches.

### Changed
- CI uses `actions/checkout@v5` and `actions/setup-python@v6` (Node 24).

## [0.4.0] - 2026-11-30

### Added
- **General relativity:** optional first post-Newtonian term from the central mass in the
  Wisdom–Holman integrator (`solar_system(gr=True)`), in NumPy and Numba.
- **E11, Mercury's perihelion advance:** the Einstein term is measured at 43.0098″/century
  against 43.0098″ from theory. Per-planet Newtonian contributions are compared with
  Laplace–Lagrange secular theory and Clemence (1947).
- `nbody/orbits.py`: osculating elements via the Laplace–Runge–Lenz vector, and a
  precession-rate fit.
- `Result.vel_trajectory`: velocity snapshots from fixed-step runs.
- `solar_system(planets=[...])`: build any subset of the planets.
- README animation (`assets/demo.gif`, made by `assets/make_animation.py`).
- `CITATION.cff`, this changelog, README badges, Ruff lint configuration and a CI lint step.

### Changed
- The paper gains a general-relativity section (now 11 pages).
- Tests: 28 → 35. Loop-variable capture in test lambdas is fixed (flagged by Ruff B023).

## [0.3.0] - 2026-11-29

### Added
- Optional Numba kernels (`nbody/_jit.py`) that run the same algorithms 5–142× faster,
  verified against NumPy by `tests/test_jit.py`.
- Compiled Barnes–Hut tree build and walk. E9 now scales to N = 131,072.
- `experiments/benchmark_jit.py`, the logo and the research paper.

## [0.2.0] - 2026-11-27

### Added
- Wisdom–Holman integrator, time-symmetric adaptive stepping, Barnes–Hut tree,
  batched Lyapunov and disruption maps, Yoshida-6. Experiments E6–E10.

## [0.1.0] - 2026-11-26

### Added
- Euler, symplectic Euler, leapfrog, RK4 and Yoshida-4 integrators. Experiments E1–E5.

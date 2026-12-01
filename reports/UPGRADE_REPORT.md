# Symplectica 0.5.0 upgrade report

## Executive summary

Symplectica gained a small-system Newtonian validation framework, explicit
adaptive termination reporting, and a bounded-memory NumPy potential-energy
diagnostic. The validation suite reproduced an analytic eccentric Kepler
ellipse, measured expected integration orders, and identified two deliberate
failure controls. The original simulation methods, published experiment data,
and MIT license were preserved. The implementation prioritizes numerical
correctness and reproducibility.

## Original repository assessment

The clean public baseline was
[`f1fe1c7`](https://github.com/XxPacificxX/Symplectica/commit/f1fe1c7da5e1d2dd5d9e6f6ab32379796c125817)
on `main`. The inventory covered `nbody`, the 38 original tests, experiment
drivers and tracked results, packaging, the README, and the paper and its
ReportLab build source. No prior Symplectica validation upgrade was available
among the supplied materials or Git branches.

- Cartesian fixed steps use a registry of step functions. Wisdom–Holman uses
  democratic-heliocentric state and a separate Kepler solver. Numba duplicates
  the main stepping and force kernels, making cross-backend regression tests
  important. The adaptive and batched chaos paths maintain separate loops.
- The fixed driver accepted softening for Wisdom–Holman even though that
  Hamiltonian split ignores it. The Newtonian adaptive driver accepted a
  relativistic system and ignored the flag. It could also exhaust
  the step limit without recording its last state or flagging the exit.
- The NumPy potential-energy diagnostic allocated arrays for every unordered
  pair. Profiling at 2,048 particles isolated `potential_energy` as the primary
  cost for that diagnostic. The NumPy force already used row blocks, but its
  blocked output inherited the input position dtype, truncating integer cases.
- The legacy E10 stability map uses a radius threshold and a conservation
  flag. On the wide grid, 48% of fixed-step crossings had adaptive reruns that
  passed the energy filter and stayed inside the threshold. That is measured
  agreement between legacy classifiers under their stated settings. The
  independent false-crossing experiment uses a separate analytic control.
- The pre-existing first post-Newtonian approximation concerns central-mass
  perihelion advance. The main driver reports Newtonian energy. The research
  manuscript retains that model's existing precession study.
- The baseline workflow ran lint and Linux tests. It had no independent
  reference job or automated advisory check. Package versions, workflow
  permissions, and the delivered diff were inspected. The advisory audit
  below covers known package vulnerabilities in the recorded resolution.

The implementation order was independent reference and physical controls,
integration safeguards, measured memory optimization, and reproducible
packaging and evidence.

## Mathematical and architectural changes

`nbody.validation` uses an unordered-pair acceleration independent of the
production force kernels. Each pair contributes
`a_i = G m_j (x_j - x_i) / (|x_j - x_i|² + ε²)^(3/2)` and the corresponding
opposite-direction contribution to the other body. SciPy DOP853 integrates the
resulting first-order system on the candidate's output grid. Starting at
`rtol=1e-9` and `atol=0.01*rtol`, tolerance decreases by factors of ten until
successive maximum position and velocity differences meet a budget of 10% of
their respective case limits. Failure to establish agreement yields
`inconclusive`. The IAS15 option applies the same cross-solver error budget on
the unsoftened model. These differences estimate agreement, with no rigorous
global or statistical confidence bound.

The validator measures maximum Euclidean errors across bodies and sample
times. Energy drift is `max |E(t)-E(0)|/(T(0)+|V(0)|)`, with a smallest-normal
denominator for zero scale. The angular-momentum drift is an absolute vector
difference in system units. The center-of-mass residual uses
`R(0) + t P(0)/M` so a bulk velocity does not register as drift. A
nonfinite or incomplete candidate fails. Optional radius classification
uses maximum sampled barycentric radius, and reports threshold-sensitive
cases as inconclusive. Pass/fail is tied to explicit caller tolerances.

`run_adaptive` checks inputs, finite states, and time advancement, handles
force-free single-body motion, and returns `status` and
`unconverged_steps` in the existing result metadata. A clipped final step
and iteration-limit steps can affect symmetry. Iteration-limit steps are
counted and retained to preserve prior behavior. Wisdom–Holman now rejects
softened systems and the adaptive Cartesian driver rejects relativity.
The blocked force uses the kernel output dtype. Potential energy evaluates
unordered pairs in 256-body tiles, with O(N²) arithmetic and fixed-size
scratch arrays. Numba's compiled energy summation is separate.

## Scientific validation and experiments

The included experiment stores all initial positions, velocities, masses,
units through the adopted (G=1) normalization, tolerances, and integration
settings in [JSON](../results/validation_orbits.json) and
[CSV](../results/validation_orbits.csv). The
[convergence plot](../results/validation_orbits.png) compares candidate
positions with the barycentric Kepler solution at every output. The
analytical reference solves (E-e\sin E = nt) by bisection, then evaluates
the ellipse and its analytic time derivative. It is independent of the
production universal-variable propagator.

| Executed case | Integrator and steps | Max position error | Max velocity error | Outcome |
| --- | --- | ---: | ---: | --- |
| Eccentric binary, 0.37 periods | Yoshida-4, 320 | 4.46e-8 | 3.12e-8 | Passed |
| Pythagorean encounter through time 2 | Yoshida-6, 8,000 | 9.50e-3 | 3.90e-1 | Failed as expected |
| Same encounter and limits | Yoshida-6, 64,000 | 3.12e-7 | 1.21e-5 | Passed |
| Circular binary radius control | Euler, 20 | 2.29 | 1.44 | Failed with a false sampled crossing |

DOP853 and the eccentric Kepler solution differed by at most 9.33e-12 in
position and 2.19e-11 in velocity at 401 times. Finest-pair position orders
were 2.000 for leapfrog, 4.037 for RK4, and 3.998 for Yoshida-4. The maximum
component of the reported position/velocity norm pair over four symmetric
round trips was 3.59e-15. IAS15 differences and DOP853 tolerance changes are
recorded separately in the exports. The coarse and fine encounter
calculations used the same limits. The illustrative false crossing uses
radius 1.05 for a circular binary whose exact maximum barycentric radius
is 1/1.1. Results describe these configurations and horizons. Sampled
thresholds can miss transient crossings, and escape requires extra orbital
evidence.

## Performance

The [benchmark data](../results/benchmark_energy.json) contain all seven
warm timed samples per size, machine and dependency metadata, and the traced
allocation peak. The original v0.4.1 formula and the new implementation
used the same seeded float64 positions, uniform masses, and Plummer
softening 0.01. Timings alternate method order. Allocation tracing ran
separately and measures traced allocations during the call, excluding the
input buffers and total process RSS.

| Particles | Original median | Tiled median | Original peak | Tiled peak |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.349 ms | 0.373 ms | 0.72 MB | 0.72 MB |
| 512 | 10.1 ms | 5.63 ms | 11.5 MB | 4.97 MB |
| 2,048 | 287 ms | 55.4 ms | 184 MB | 4.97 MB |

The float64 energy differences were zero for these three inputs. The larger
case used roughly 37 times less traced memory. The timing is a measurement of
one diagnostic on the recorded host and does not estimate end-to-end speedup.

## Software verification

| Original and updated suites | v0.4.1 | v0.5.0 |
| --- | --- | --- |
| Numba available | 38 passed | 51 passed |
| NumPy-only path | 29 passed, 9 skipped | 42 passed, 9 skipped |

The skips are intentional compiled-kernel checks. The updated standard-library
unittest run also passed all 51 tests. Property tests verified translation and
permutation invariance and zero weighted total acceleration for randomized
systems. The NumPy run measured 58.1% statement coverage across all of
`nbody` and 84.6% for the new validator. Compiled kernel bodies are excluded
from execution in that particular coverage run. Reaching 90% needs additional
error-path and compiled-kernel coverage.

Ruff lint, changed-file formatting checks, and strict mypy for the validation
module passed. Built a source distribution and wheel, then installed a wheel
with the validation extra in a clean virtual environment and ran validation
from outside the checkout. All 11 original experiments were run in quick
mode, with their outputs kept separate from the historical full-study data.
The updated paper was rebuilt from the original study and the new
experiment results. Windows was exercised locally. The workflow defines
additional Linux and macOS jobs.

## Dependency and license review

Pip-audit found zero known vulnerabilities in the 17 resolved runtime
dependencies for base, fast, validation, IAS15, and paper extras on
December 1, 2026. See [the advisory results](dependency_audit.json) and
[pinned runtime](runtime-constraints.txt). The advisory result is specific to
that resolution and date. The audit job also covers the installed
environment and repeats weekly.

The project's existing MIT license is retained and packaged as SPDX MIT.
SciPy's BSD-3-Clause license applies to SciPy. REBOUND is GPL-3.0-or-later
and remains an independently installed optional dependency. Symplectica
does not vendor it or ship it inside the wheel. Review the GPL obligations
for distribution of a combined binary, container, or appliance with REBOUND.
No new astronomical data or external services are needed.
[SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) ·
[REBOUND license](https://rebound.hanno-rein.de/#license)

## Reproduction

The published run used Windows x64, Python 3.12.14, NumPy 2.5.5, SciPy
1.18.1, Numba 0.68.1, and REBOUND 5.2.3. The runtime pins reproduce the
recorded host resolution. Scope the dependency file to a matching platform.

```console
python -m pip install -c reports/runtime-constraints.txt -e ".[dev,fast,validation,ias15,paper]"
python -m pytest -q
python experiments/validate_orbits.py --ias15 --output results/validation_orbits
python experiments/benchmark_energy.py
python paper/build_paper.py
```

Set `NBODY_DISABLE_JIT=1` before launch for a NumPy-only comparison. A new
timing run will naturally vary with system load. Prior experiments can be
smoke-tested with `python experiments/run_experiments.py --quick` and
`python experiments/advanced_experiments.py --quick`. Run smoke tests in a
separate checkout to avoid replacing historical result files.

## Remaining work

- Extend independent validation to full-duration planetary, resonant,
  Kozai–Lidov, circumbinary, cluster, merger, and relativistic cases. The new
  Pythagorean run is a close-encounter control through time 2.
- Implement and verify hybrid close-encounter integration, regularization,
  collision event handling, symplectic correctors, quadrupole trees, MEGNO,
  and a general, gauge-specified first post-Newtonian model.
- Add dedicated CPU/GPU scaling, precision experiments, CUDA and JAX
  backends, differentiable inverse modeling, and the visualization dashboard.
  GPU hardware tests were outside the exercised configuration.
- Expand static types, publish comparable CPU performance studies, raise
  flexible-platform coverage, and validate optional container packaging.
  No PyPI release was part of this verification.

## Modified and added files

- Release and workflow: `.gitattributes`, `.github/workflows/tests.yml`,
  `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`, `README.md`,
  `SECURITY.md`, `pyproject.toml`.
- Package: `nbody/__init__.py`, `nbody/_jit.py`, `nbody/adaptive.py`,
  `nbody/physics.py`, `nbody/simulate.py`, `nbody/validation.py`.
- Tests: `tests/test_force_properties.py`, `tests/test_packaging.py`,
  `tests/test_validation.py`.
- Experiments: `experiments/benchmark_energy.py`, `experiments/validate_orbits.py`.
- Paper: `paper/build_paper.py`, `paper/symplectica.pdf`.
- Results: `results/benchmark_energy.json`, `results/validation_orbits.csv`,
  `results/validation_orbits.json`, `results/validation_orbits.png`.
- Report data: `reports/UPGRADE_REPORT.md`, `reports/dependency_audit.json`,
  `reports/runtime-constraints.txt`, `reports/test_results.json`.

## References

- SciPy developers. [DOP853 solver documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html).
- Rein, H. and Spiegel, D. S. (2015). [IAS15](https://doi.org/10.1093/mnras/stu2164).
- Szebehely, V. and Peters, C. F. (1967).
  [Complete Solution of a General Problem of Three Bodies](https://ui.adsabs.harvard.edu/abs/1967AJ.....72..876S/abstract).

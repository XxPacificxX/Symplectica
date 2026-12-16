<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Symplectica" src="assets/logo-light.svg" width="560">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/XxPacificxX/Symplectica/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/XxPacificxX/Symplectica/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Numba optional" src="https://img.shields.io/badge/numba-optional-00a3e0">
  <img alt="Lint: ruff" src="https://img.shields.io/badge/lint-ruff-d7ff64">
  <a href="paper/symplectica.pdf"><img alt="Paper (PDF)" src="https://img.shields.io/badge/paper-PDF-b31b1b"></a>
  <a href="CITATION.cff"><img alt="Cite this repository" src="https://img.shields.io/badge/cite-CITATION.cff-blue"></a>
</p>

<p align="center"><b>Structure-preserving vs. classical integrators for gravitational N-body
simulation: an empirical study.</b></p>

<p align="center">
  <img alt="Figure-eight choreography next to the chaotic Pythagorean three-body problem"
       src="assets/demo.gif" width="648">
</p>

Symplectica is a readable, fully reproducible testbed for gravitational N-body simulation.
It implements the main tools of the field from scratch in NumPy, with optional
**Numba-compiled kernels** that run the same algorithms 5–142× faster:

- **Integrators:** Euler, symplectic Euler, leapfrog, RK4, Yoshida-4 and Yoshida-6, plus the
  **Wisdom–Holman** mixed-variable symplectic map with an exact universal-variable Kepler solver.
- **General relativity:** an optional first post-Newtonian correction that reproduces
  Mercury's 43″/century perihelion advance.
- **Time-step control:** fixed steps, naive adaptive steps, and **time-symmetric** adaptive steps.
- **Gravity solvers:** direct O(N²) summation and a vectorised **Barnes–Hut octree**
  (O(N log N)).
- **Chaos diagnostics:** Lyapunov exponents and disruption times for thousands of three-body
  systems integrated in a single batch, each with its own adaptive time step.

📄 **Paper:** [Structure, Order, and Close Encounters: A Reproducible Study of N-Body
Integrators and a Hidden Failure of Fixed-Step Stability Maps](paper/symplectica.pdf)
(LaTeX source in `paper/latex/`; build with `cd paper/latex && pdflatex main.tex && pdflatex main.tex`)

The central question:

> *For long-term orbital simulation, what matters more: an integrator's order, its geometric
> structure (symplecticity, time symmetry), or how it handles close encounters?*

## Independent Newtonian validation

Install the optional validation extra and run the independent DOP853 comparison.
Install the IAS15 extra to include REBOUND in the same run.

```console
python -m pip install -e ".[validation,ias15,fast]"
python experiments/validate_orbits.py --ias15 --output validation/orbits
python experiments/benchmark_energy.py --output validation/benchmark_energy.json
```

Omit `--ias15` for a SciPy-only reference. Use `nbody.validation.validate_fixed`
with per-case acceptance limits to compare a fixed-step candidate on a shared
grid. The validator checks phase-space errors, Newtonian energy and angular
momentum drift, and center-of-mass motion against the expected inertial path. It
tightens DOP853 tolerances and reports an inconclusive result if successive
reference trajectories fail to agree within the error budget.

The included eccentric binary uses an analytical Kepler ellipse as a separate
physical check. In the Pythagorean close encounter through time 2, 8,000
Yoshida-6 steps exceeded the fixed limits and 64,000 steps passed them.
The Euler negative control gave a sampled barycentric radius crossing absent
from the reference. A sampled crossing is a finite-window diagnostic of the
chosen threshold. It can miss crossings between samples, and a physical
escape claim requires additional orbital evidence. The reference comparison
covers small Newtonian systems. The IAS15 adapter requires zero softening.

`run_adaptive` records its termination in `Result.extra["status"]` and the
number of accepted iteration-limit steps in `Result.extra["unconverged_steps"]`.
Wisdom–Holman requires zero softening. Its optional precession term is a
central-mass approximation, and the driver reports Newtonian energy.

The tiled NumPy potential-energy diagnostic used 4.97 MB of peak traced
allocations at 2,048 bodies versus 184 MB with the original array construction.
See the [reproduction notes](reports/UPGRADE_REPORT.md) and the
[validation](results/validation_orbits.json) and
[benchmark](results/benchmark_energy.json) data for methods, environment,
limitations, and measured timings.

## Results at a glance

| # | Problem | Main finding |
|---|---|---|
| E1 | Eccentric Kepler orbit, 200 orbits | Symplectic methods keep energy error **bounded**. RK4's error **grows steadily**. |
| E2 | Same orbit vs. the analytic solution | Measured orders match theory: 2.00 / 4.26 / 3.98 / 5.80 for leapfrog / RK4 / Yoshida-4 / Yoshida-6 |
| E3 | Figure-eight three-body orbit, 50 periods | Yoshida-4 conserves energy to 6×10⁻¹⁴, 200,000× better than RK4 |
| E4 | Sun + 6 planets, 200 yr, equal cost | Yoshida-4: 5×10⁻⁷. RK4: 1×10⁻³, still growing. |
| E5 | 64-star Plummer cluster | Leapfrog energy error shrinks as dt² |
| **E6** | Solar system, **Wisdom–Holman** | At large steps (dt = 0.05 yr), 400× more accurate than Yoshida-4 and Yoshida-6. Over 2000 yr, energy error stays at 3×10⁻⁸. |
| **E7** | Kepler e = 0.9, adaptive steps | Naive adaptive: energy error grows 8.6×. **Time-symmetric**: flat (0.00493 → 0.00493). |
| **E8** | **Pythagorean three-body problem** | Fixed step fails at t ≈ 2 (2200% energy error). Adaptive Yoshida-6 reaches 6×10⁻⁷ and reproduces the known outcome. |
| **E9** | **Barnes–Hut** tree, N up to 131,072 | Cost ∝ N^1.30 vs N^1.91 for direct summation. At N = 131,072: 63× fewer interactions, 10× faster. |
| **E10** | **Stability map** around the figure-eight | The adaptive rerun stayed below the radius threshold in 48% of fixed-step crossings, excluding unreliable adaptive cases from the numerator. |
| **E11** | **Mercury + general relativity** | Einstein term measured at **43.0098″/century** vs 43.0098″ from theory. Planetary terms agree with secular theory for the same model. |
| **Perf** | NumPy vs. Numba kernels | Same results to round-off, **5–142× faster**. The full study runs in about 6 minutes. |

All numbers come from `results/summary.json`, `results/summary_advanced.json` and
`results/benchmark_jit.json`.

# Part I: Integrator fundamentals (E1–E5)

### E1: Energy drift
![E1](results/e1_energy_drift.png)

At the same step size (dt = T/200):

| Integrator | Final \|ΔE/E₀\| after 200 orbits | Behaviour |
|---|---|---|
| Euler | 1.09 | orbit unbinds and the simulation fails |
| Symplectic Euler | 1.0×10⁻¹ | bounded oscillation |
| Leapfrog | 7.3×10⁻³ | bounded oscillation |
| RK4 | 1.3×10⁻³ | **secular (monotonic) drift** |
| Yoshida-4 | 5.3×10⁻⁶ | bounded oscillation |
| Yoshida-6 | 8.2×10⁻¹⁰ | bounded oscillation |

RK4 starts out more accurate than leapfrog per step, but its error keeps accumulating.
Leapfrog's error does not grow over time, so leapfrog wins on long enough runs. *Backward
error analysis* explains near-conservation of a modified Hamiltonian
under step-size and regularity assumptions. This accounts for bounded energy
oscillations observed in these runs.

### E2: Convergence and cost
![E2](results/e2_convergence.png)

**Finding: symplectic Euler appears 2nd-order when measured over whole periods.**
After exactly one orbit, symplectic Euler's error converges at order 2.00, not its nominal 1.
The reason is that symplectic Euler is *conjugate* to leapfrog: Φ_SE = χ⁻¹ ∘ Φ_LF ∘ χ,
where χ is an O(dt) half-kick. On a periodic orbit the χ offsets at the start and end cancel.
Measured at a non-periodic time (0.37 T, see `tests/test_nbody.py`), the order goes back to 1.
This matters in practice: if you validate an integrator only against periodic test problems,
you can overestimate its accuracy.

### E3: Figure-eight three-body orbit
![E3](results/e3_figure_eight.png)

The return error ‖x(kT) − x(0)‖ grows for every method, because the orbit is only linearly
stable and the initial conditions have 8 digits. Energy behaves very differently: after 50
periods it is 1.5×10⁻¹⁰ for leapfrog, 1.3×10⁻⁸ for RK4 and **6.5×10⁻¹⁴ for Yoshida-4**.

### E4: Solar system at equal computational cost
![E4](results/e4_solar_system.png)

Each integrator gets the same number of force evaluations: leapfrog dt = 0.004 yr,
Yoshida-4 dt = 0.006 yr, RK4 dt = 0.008 yr. After 200 years, Yoshida-4's energy error is
about 2000× smaller than RK4's. Its angular-momentum error stays at the 10⁻¹⁴ round-off
level, while RK4's is 5.6×10⁻⁶.

### E5: Softened star cluster
![E5](results/e5_cluster.png)

For a 64-body Plummer sphere with softening ε = 0.05, the leapfrog energy error falls from
1.4×10⁻² (dt = 0.04) to 9×10⁻⁵ (dt = 0.005), roughly quadratically. Close encounters set the
error floor, which motivates adaptive time-stepping (Part II).

# Part II: Advanced methods (E6–E10)

### E6: Wisdom–Holman mixed-variable symplectic integration
![E6](results/e6_wisdom_holman.png)

A planetary system is nearly a set of independent Kepler orbits around the star. Wisdom–Holman
splits the Hamiltonian (in democratic-heliocentric coordinates) into the Kepler part, which is
solved **exactly** with a universal-variable f/g solver, and the small planet–planet
interaction, which is applied as kicks. The energy error then scales as ε·dt², where
ε ~ m_planet / m_star ≈ 10⁻³, instead of dt².

| dt [yr] | leapfrog | Yoshida-4 | Yoshida-6 | **Wisdom–Holman** |
|---|---|---|---|---|
| 0.002 | 1.6×10⁻⁶ | 6.6×10⁻⁹ | 1.1×10⁻¹⁰ | 1.4×10⁻⁹ |
| 0.01 | 4.2×10⁻⁵ | 3.4×10⁻⁶ | 1.1×10⁻⁶ | **3.5×10⁻⁸** |
| 0.05 | 3.5×10⁻³ | 3.0×10⁻⁴ | 3.3×10⁻⁴ | **8.3×10⁻⁷** |

*(maximum |ΔE/E₀| over 20 years)*

- **Fitted slopes:** Wisdom–Holman shows exactly 2.0, with a prefactor about 1000× smaller
  than leapfrog's, as theory predicts.
- **Long-term behaviour:** over **2000 years** at dt = 0.01 yr (about 24 steps per Mercury
  orbit), the energy error stays bounded at 3×10⁻⁸ and angular momentum is conserved to
  3×10⁻¹⁴. This takes 0.6 s with the compiled kernels.
- **Cost:** with compiled kernels, a Wisdom–Holman step costs about 1.6× a Yoshida-4 step
  (0.006 s vs 0.003 s for 2000 steps). At moderate accuracy (|ΔE/E| ≈ 10⁻⁶) it is therefore
  2–3× cheaper than Yoshida-4. At very tight tolerances (≤ 10⁻⁹), Yoshida-6's higher order wins.
  In the pure-NumPy version, the Python overhead of the iterative Kepler solve hid this
  advantage: a Wisdom–Holman step there cost 7× a leapfrog step.

### E7: Time-symmetric adaptive stepping
![E7](results/e7_adaptive_kepler.png)

On an e = 0.9 orbit (pericentre 19× closer than apocentre), all runs use leapfrog with step
dt = η·τ, where τ is the local free-fall or crossing time and η = 0.05. Results over 200 orbits:

| Scheme | steps | |ΔE/E| first 10% → last 10% |
|---|---|---|
| fixed step (same number of steps) | 35,479 | **4.98**: orbit destroyed at pericentre |
| naive adaptive, dt from current state | 35,479 | 0.022 → **0.190** (secular drift) |
| time-symmetric adaptive | 40,428 | 0.00493 → **0.00493** (no drift) |

Choosing dt from the current state breaks time-reversibility, so drift returns. Making dt
depend symmetrically on both ends of the step (Hut, Makino & McMillan 1995) restores it. The
price is the fixed-point iteration: 8.5× more force evaluations in this implementation.

### E8: Burrau's Pythagorean three-body problem
![E8](results/e8_pythagorean.png)

Masses 3, 4 and 5 start at rest on a 3-4-5 triangle. It is a classic stress test because of
its extremely close encounters: the adaptive step varies from 0.05 down to **6×10⁻⁸**.

- **Fixed step:** fixed-step Yoshida-4 (dt = 10⁻³) fails at the first close encounter
  (t ≈ 2). The energy error jumps to 2200% and all three bodies fly apart, which is
  physically wrong.
- **Adaptive:** time-symmetric Yoshida-6 (η = 0.03, 34,668 steps) keeps |ΔE/E| ≤ 6×10⁻⁷ up to
  t = 100. This takes 0.8 s compiled, vs 74 s in pure NumPy.
- **Outcome:** the run reproduces the known result (Szebehely & Peters 1967). Bodies 4 and 5
  form a **bound binary** (pair energy −18.7), and the lightest body (m = 3) is **ejected**,
  ending 75 units from the centre of mass by t = 100. A convergence study confirmed this
  outcome at η = 0.015, with energy error 9×10⁻⁹.

### E9: Barnes–Hut tree code
![E9](results/e9_barnes_hut.png)

There are two implementations of the same algorithm:
- **NumPy:** the walk processes every (particle, node) pair of a tree level at once, so the
  Python loop runs about depth ≈ 15 times instead of N times.
- **Numba:** both the tree build (breadth-first, counting sort into octants) and the walk (one
  thread per particle, explicit stack) are compiled. Interaction counts are identical.

Results on a softened Plummer sphere:

| θ | median force error | 99th pct | interactions / particle |
|---|---|---|---|
| 0.2 | 1.6×10⁻⁴ | 4.0×10⁻⁴ | 2527 |
| 0.5 | 2.0×10⁻³ | 8.9×10⁻³ | 804 |
| 1.0 | 1.4×10⁻² | 9.7×10⁻² | 247 |

With compiled kernels on 8 threads:
- **Scaling (θ = 0.5):** time ∝ N^1.30 for Barnes–Hut vs N^1.91 for direct summation, fitted
  over N = 1,024–131,072.
- **N = 131,072:** 271 M interactions vs 17.2 billion (63× fewer), and **2.0 s vs 20.6 s**.
- **Crossover:** Barnes–Hut overtakes direct summation at about N ≈ 2,000.
- **Compared with pure NumPy:** the NumPy version crossed over only at N ≈ 6,000, with a 1.9×
  speed-up at N = 16,384, because gather/scatter overhead hid most of the 13× interaction
  saving. Compiling the code lets the algorithmic advantage show.

### E10: Stability map, and why fixed steps lie
![E10](results/e10_chaos_map.png)

The experiment perturbs body 3's velocity in the figure-eight orbit by (δvₓ, δv_y), keeping
total momentum zero. It then integrates a 61×61 grid of systems (3,721 orbits, each with a
shadow copy) for 30 periods and classifies each one:

- **regular:** stays bound, and λ decays like log t / t
- **chaotic:** stays bound, with λ above that floor
- **disrupted:** a body leaves radius 3
- **unreliable:** energy error above 10⁻³; flagged rather than trusted

The first version of this map used a fixed
step (T/300), as many quick studies do. It reported that 89% of the wide grid disrupts, and the
result was stable when the step was halved (99.3% agreement). But the median energy error at
the moment of "disruption" was about 30, i.e. 3000%. Re-integrating sample points with adaptive
Yoshida-6 stayed within the sampled threshold on those points in the ±0.03 region,
with |ΔE/E| < 10⁻⁵.

The production map therefore uses a **batched per-system adaptive integrator**. Every system
has its own dt, the base and shadow copies share it, and finished or escaped systems drop out
of the batch.

| ±0.3 grid (3,721 systems) | fixed step | adaptive |
|---|---|---|
| disrupted | 89% | **41%** |
| chaotic, bound | n/a (λ meaningless) | 43% |
| regular, bound | 11% | 10% |
| unreliable (flagged) | not detected | 6% |

- **Classifier disagreement:** 48% of fixed-step crossings had a reliable adaptive rerun
  that stayed inside the radius through the sampled horizon.
- **Close in:** in the ±0.03 neighbourhood, only 1 of 3,721 orbits disrupts within 30
  periods. 31% are regular, forming a band through the exact figure-eight, and 67% are chaotic
  but bound.
- **Run time:** the whole map (3,721 + 3,721 adaptive orbits, plus the fixed-step comparison)
  takes about 170 s compiled. The earlier 41×41 NumPy version needed about 18 minutes.
- **What fixed steps got right:** they did recover the *regular* island, because regular orbits
  avoid close encounters. They misclassify exactly the chaotic orbits that pass through near
  collisions.

**Methodological takeaway:** a stability map computed with fixed steps can look converged
under step halving while being dominated by integration failure. Check energy at the event
itself, not just at the end of the run.

### E11: Mercury's perihelion and general relativity
![E11](results/e11_mercury_gr.png)

Mercury's orbit rotates slowly. Newtonian pulls from the other planets explain most of this
rotation; the remaining ~43″ per century was the first confirmed prediction of general
relativity (Einstein, 1915). Symplectica adds the leading relativistic correction from the Sun
as an extra kick in the Wisdom–Holman map:

a<sub>GR</sub> = −3 G M h² / (c² r⁵) **r**,  h = |**r** × **v**|

This is central, so it leaves angular momentum unchanged. The precession is measured from the
rotation of the Laplace–Runge–Lenz vector over 1000 years (dt = 0.001 yr). Results:

| Run | Measured [″/century] | Reference |
|---|---|---|
| Sun + Mercury, Newton | −1×10⁻⁸ | 0 (Kepler orbits don't precess) |
| Sun + Mercury, **with GR** | **43.00983** | **43.00983** (Einstein: 6πGM / c²a(1−e²) per orbit) |
| All six planets, Newton | 565.2 | 552.4 (Laplace–Lagrange, same model); 531.3 (Clemence 1947, real system) |
| All six planets, with GR | 608.2 | GR adds 43.009, same as for Mercury alone |

| Perturber | N-body | Laplace–Lagrange, this model | Clemence 1947 |
|---|---|---|---|
| Venus | 299.2 | 286.7 | 277.9 |
| Earth | 94.4 | 95.4 | 90.0 |
| Mars | 2.18 | 2.42 | 2.54 |
| Jupiter | 161.2 | 160.3 | 153.6 |
| Saturn | 7.51 | 7.73 | 7.30 |

**What this shows:**
- **GR term:** reproduces Einstein's formula to 7 significant figures. It is converged in step
  size: halving dt twice changes the rate by less than 0.01″/century.
- **Planetary terms:** agree with first-order secular theory for the *same* model to within a
  few percent. Jupiter agrees to 0.6%. The largest gap is Venus at 4%; Venus is the closest
  perturber, where corrections of higher order in Mercury's eccentricity (e = 0.21) matter most.
- **Real solar system:** the model's totals sit 3–8% above Clemence's values. That is expected:
  the model uses coplanar orbits, rounded elements, arbitrary perihelion directions and no
  Moon. It is a physics test configuration, not an ephemeris.

# Part III: Performance

![Benchmark](results/benchmark_jit.png)

`nbody/_jit.py` contains Numba-compiled versions of every hot path. Each follows the NumPy code
operation for operation, and **`tests/test_jit.py` runs every kernel both ways** and checks
they agree. Positions match to 10⁻¹⁰, interaction counts and step counts match exactly, and
Lyapunov exponents match to 10⁻⁴: they are inherently ill-conditioned, since they measure a
10⁻⁸ separation as a difference of O(1) numbers.

| Workload | NumPy | Numba | Speed-up |
|---|---|---|---|
| Wisdom–Holman, solar system, 20 yr | 6.0 s | 0.042 s | **142×** |
| Pythagorean problem, adaptive Yoshida-6, t = 100 | 74 s | 0.92 s | **80×** |
| Barnes–Hut θ = 0.5, N = 16,384 | 7.8 s | 0.12 s | **65×** |
| Yoshida-4, solar system, 10k steps | 1.5 s | 0.026 s | **58×** |
| Direct gravity, N = 4,096 | 0.90 s | 0.032 s | **28×** |
| Chaos map, adaptive, 15² orbits | 23 s | 3.5 s | 6.7× |
| Chaos map, fixed step, 15² orbits | 5.0 s | 0.98 s | 5.1× |

*Python 3.14, NumPy 2.4, Numba 0.68, 8 threads, compile time excluded.*

**Why the speed-ups differ:** the gain is largest where the NumPy code paid Python overhead on
every step of a small system (Wisdom–Holman, adaptive stepping), and smallest for the chaos
maps, whose NumPy version was already vectorised across thousands of systems. Numba is
**optional**. Without it, or with `NBODY_DISABLE_JIT=1`, everything runs on the NumPy path, and
CI tests both.

## Integrators

| Name | Order | Symplectic | Force evals/step | Reference |
|---|---|---|---|---|
| `euler` | 1 | no | 1 | classical |
| `symplectic_euler` | 1 | yes | 1 | classical |
| `leapfrog` (KDK / velocity Verlet) | 2 | yes | 2* | Verlet 1967 |
| `rk4` | 4 | no | 4 | Runge–Kutta |
| `yoshida4` | 4 | yes | 3 | Yoshida 1990 |
| `yoshida6` (triple jump of yoshida4) | 6 | yes | 9 | Yoshida 1990; Suzuki 1990 |
| `wh` Wisdom–Holman (DH coordinates) | 2 (error ∝ ε dt²) | yes | 2 planet–planet + Kepler solve | Wisdom & Holman 1991; Duncan, Levison & Lee 1998 |

\*Leapfrog can reuse the last force evaluation and run at 1 eval/step. This code recomputes it
for simplicity, so the leapfrog cost figures here are conservative.

## Running it

Requires Python ≥ 3.10, NumPy and Matplotlib. Numba is optional but recommended.

```powershell
python -m pip install -e ".[fast]"                 # with Numba; use -e . for NumPy only
python -m unittest -v                              # 35 tests, about 3 s
python -m ruff check .                             # lint (pip install -e ".[dev]")
python experiments/run_experiments.py              # Part I, about 10 s
python experiments/advanced_experiments.py         # Part II, about 4 min compiled
python experiments/advanced_experiments.py --quick # Part II smoke test
python experiments/advanced_experiments.py --only e9
python experiments/benchmark_jit.py                # Part III, NumPy vs Numba
```

The first run compiles the kernels (about 1 minute). They are cached afterwards.

Use in your own code:

```python
from nbody import run, scenarios
r = run(scenarios.figure_eight(), "yoshida4", dt=0.005, t_end=60)
print(r.rel_energy_error.max())

# Mercury's relativistic perihelion advance, in arcsec per century
from nbody.orbits import ARCSEC_PER_RAD, heliocentric, orbital_elements, precession_rate
s = scenarios.solar_system(["Mercury"], gr=True)
r = run(s, "wh", dt=0.001, t_end=100, n_records=5000)
_, _, varpi = orbital_elements(*heliocentric(r, 1), mu=s.G * s.masses[:2].sum())
print(precession_rate(r.times, varpi)[0] * ARCSEC_PER_RAD * 100)   # ≈ 43.01
```

## Architecture

```mermaid
flowchart LR
  S["scenarios.py<br/>System"] --> D
  subgraph D["Drivers"]
    direction TB
    F["simulate.run<br/>fixed step"]
    A["adaptive.run_adaptive<br/>naive or time-symmetric"]
    C["chaos.ftle<br/>batched ensembles"]
  end
  subgraph St["Stepping"]
    direction TB
    I["integrators.py<br/>Euler ... Yoshida-6"]
    W["wisdom_holman.py + kepler.py<br/>optional 1PN term"]
  end
  subgraph Fo["Forces"]
    direction TB
    P["physics.py<br/>direct sum"]
    T["tree.py<br/>Barnes-Hut"]
  end
  D --> St --> Fo
  Fo -. "if Numba is installed" .-> J["_jit.py<br/>compiled kernels"]
  D --> R["Result<br/>trajectory, energy,<br/>angular momentum"]
  R --> V["validation.py<br/>orbits.py"]
  R --> E["experiments/<br/>results/, paper/"]
```

A run starts from a `System` in [scenarios.py](nbody/scenarios.py): masses, positions, velocities,
the gravitational constant, softening and an optional speed of light for the first
post-Newtonian term. One of three drivers advances it:

| Driver | Module | Use |
| --- | --- | --- |
| Fixed step | [`simulate.run`](nbody/simulate.py) | Any integrator in `INTEGRATORS`, or `"wh"` for Wisdom–Holman. Relativistic systems require `"wh"`. |
| Adaptive step | [`adaptive.run_adaptive`](nbody/adaptive.py) | Step = η × the shortest pairwise free-fall or crossing time (η = 0.02 by default), naive or time-symmetric. |
| Batched ensembles | [`chaos.ftle`, `chaos.ftle_adaptive`](nbody/chaos.py) | Lyapunov exponents and disruption times for many three-body systems at once, each with its own step. |

Integrators in [integrators.py](nbody/integrators.py) share one signature,
`step(pos, vel, acc, dt)`, so they are interchangeable in every driver. Wisdom–Holman splits the
Hamiltonian in democratic-heliocentric coordinates and advances each Kepler orbit exactly with
[kepler.py](nbody/kepler.py). Gravity is either a direct O(N²) sum ([physics.py](nbody/physics.py))
or a Barnes–Hut octree ([tree.py](nbody/tree.py)).

Every routine has a pure-NumPy implementation. When Numba is installed, [_jit.py](nbody/_jit.py)
swaps in compiled kernels that follow the NumPy code operation for operation, and
`tests/test_jit.py` checks that they agree to round-off. Set `NBODY_DISABLE_JIT=1` to force the
NumPy path.

Each driver returns a `Result` with the sampled trajectory, energy and angular momentum, the
number of force evaluations and the wall time. [validation.py](nbody/validation.py) runs
independent small-N trajectory and conservation checks on those results. The scripts in `experiments/` write every
figure and JSON summary to `results/`, and the paper is built from those files.

## Project layout

```
nbody/physics.py         direct-sum gravity (memory-blocked), energy, momenta
nbody/integrators.py     Euler ... Yoshida-6
nbody/kepler.py          universal-variable Kepler solver (Stumpff functions, Laguerre-Conway)
nbody/wisdom_holman.py   Wisdom-Holman map in democratic-heliocentric coordinates (+ optional GR)
nbody/orbits.py          orbital elements (Laplace-Runge-Lenz vector), precession-rate fit
nbody/adaptive.py        naive and time-symmetric adaptive stepping
nbody/tree.py            Barnes-Hut octree with a vectorised walk
nbody/chaos.py           batched Lyapunov exponents, disruption times, batched adaptive stepping
nbody/scenarios.py       Kepler, figure-eight, Pythagorean, solar system, Plummer
nbody/simulate.py        fixed-step driver
nbody/validation.py      independent small-N trajectory and conservation checks
nbody/_jit.py            optional Numba kernels for all of the above
experiments/             scripts that regenerate every figure and number (incl. benchmark)
tests/                   51 unit tests, including checks of the compiled kernels against NumPy
results/                 figures + JSON summaries
assets/                  logo and README animation (make_logo.py, make_animation.py)
paper/                   research paper (PDF), LaTeX source in paper/latex/
CHANGELOG.md             release notes; CITATION.cff for citing the software
```

## Limitations and future work

- **Regularisation:** close encounters are handled by tiny time steps, not regularisation.
  Kustaanheimo–Stiefel or algorithmic regularisation would remove the 10⁻⁸ steps seen in E8.
- **Tree code:** Barnes–Hut uses monopoles only. Quadrupole moments would allow larger θ at
  the same accuracy.
- **Wisdom–Holman:** a symplectic corrector (Wisdom et al. 1996) would raise the effective
  order.
- **Stability map:** 6% of the wide grid is still flagged unreliable. Regularisation would
  remove these cases.
- **Relativity:** only the dominant 1PN term from the central mass is included (no planet–planet
  relativistic terms, no Lense–Thirring or solar oblateness), and only in the Wisdom–Holman
  integrator.
- **Speed:** the compiled kernels run multithreaded on the CPU. A GPU kernel (e.g. CUDA via
  Numba) would be the next step for N ≳ 10⁶.
- The solar-system setup uses coplanar orbits at perihelion. It is a realistic test
  configuration, **not** an ephemeris, and should not be used for real astronomical prediction.

## Data sources and credits

- Figure-eight initial conditions: A. Chenciner & R. Montgomery, *Annals of Mathematics* 152
  (2000) 881–901. The numerical values are the widely published ones from C. Simó.
- Planetary orbital elements and masses: rounded values from the NASA Planetary Fact Sheet
  (public US-government data).
- Plummer sampling: S. Aarseth, M. Hénon & R. Wielen, *A&A* 37 (1974) 183.
- Yoshida integrator: H. Yoshida, *Phys. Lett. A* 150 (1990) 262.
- Wisdom–Holman map: J. Wisdom & M. Holman, *AJ* 102 (1991) 1528. Democratic-heliocentric
  splitting: M. Duncan, H. Levison & M. H. Lee, *AJ* 116 (1998) 2067.
- Kepler solver: universal-variable formulation as in H. Curtis, *Orbital Mechanics for
  Engineering Students*, ch. 3. Laguerre–Conway iteration: B. Conway, *Celest. Mech.* 39
  (1986) 199.
- Time-symmetric stepping: P. Hut, J. Makino & S. McMillan, *ApJ* 443 (1995) L93.
- Pythagorean problem: C. Burrau (1913). Outcome: V. Szebehely & C. F. Peters, *AJ* 72
  (1967) 876.
- Barnes–Hut: J. Barnes & P. Hut, *Nature* 324 (1986) 446.
- Lyapunov method: G. Benettin et al., *Meccanica* 15 (1980) 9.
- Planetary contributions to Mercury's perihelion advance: G. M. Clemence, *Rev. Mod. Phys.*
  19 (1947) 361. The GR force is the extra 3GMu²/c² term of the Schwarzschild orbit equation
  d²u/dφ² + u = GM/h² + 3GMu²/c² (u = 1/r), found in standard GR textbooks
  (e.g. S. Weinberg, *Gravitation and Cosmology*, 1972).
- Speed of light in AU per year from the IAU 2012 definition of the astronomical unit.

These are scientific facts and published algorithms. No code, text or figures were copied
from those works.

## Citing

If you use Symplectica or its results, please cite the paper. GitHub's **Cite this
repository** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX entries.

```bibtex
@misc{koppelmann2026symplectica,
  author       = {Koppelmann, Michael},
  title        = {Structure, Order, and Close Encounters: A Reproducible Study of
                  N-Body Integrators and a Hidden Failure of Fixed-Step Stability Maps},
  year         = {2026},
  howpublished = {\url{https://github.com/XxPacificxX/Symplectica}},
  note         = {Version 1.0.0}
}
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and tests, and [SECURITY.md](SECURITY.md)
to report a vulnerability. Everyone taking part agrees to the
[code of conduct](CODE_OF_CONDUCT.md). Questions about the method or results are welcome as
issues using the *Research question* form.

## License

MIT. See [LICENSE](LICENSE). Dependencies: NumPy (BSD-3-Clause), Matplotlib
(Matplotlib/PSF-style license). Both are permissive and compatible with MIT.

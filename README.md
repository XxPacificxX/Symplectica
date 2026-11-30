# Symplectica

**Structure-preserving vs. classical integrators for gravitational N-body simulation: an empirical study.**

Symplectica is a readable, fully reproducible testbed for gravitational N-body simulation.
It implements the main tools of the field from scratch in NumPy:

- **Integrators:** Euler, symplectic Euler, leapfrog, RK4, Yoshida-4 and Yoshida-6, plus the
  **Wisdom–Holman** mixed-variable symplectic map with an exact universal-variable Kepler solver.
- **Time-step control:** fixed steps, naive adaptive steps, and **time-symmetric** adaptive steps.
- **Gravity solvers:** direct O(N²) summation and a vectorised **Barnes–Hut octree**
  (O(N log N)).
- **Chaos diagnostics:** Lyapunov exponents and disruption times for thousands of three-body
  systems integrated in a single batch, each with its own adaptive time step.

The central question:

> *For long-term orbital simulation, what matters more: an integrator's order, its geometric
> structure (symplecticity, time symmetry), or how it handles close encounters?*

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
| **E9** | **Barnes–Hut** tree, N up to 16,384 | Cost ∝ N^1.46 vs N^1.95 for direct summation. At N = 16,384: 12.7× fewer interactions, 1.9× faster. |
| **E10** | **Stability map** around the figure-eight | **Fixed steps fake escapes.** 47% of the "disruptions" a fixed step reports are numerical artefacts. |

All numbers come from `results/summary.json` and `results/summary_advanced.json`.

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
Leapfrog's error does not grow over time, so leapfrog wins on long enough runs. This is the
practical consequence of *backward error analysis*: a symplectic method exactly conserves a
nearby "shadow" Hamiltonian, so the true energy can only oscillate around its initial value.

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
  6×10⁻¹⁴.
- **Honest caveat on cost:** in this pure-Python implementation, each Wisdom–Holman step costs
  about 7× a leapfrog step because of the iterative Kepler solve. Per second of wall time it
  therefore wins only at large time steps. At tight tolerances, Yoshida-4 and Yoshida-6 are
  competitive here. Compiled codes (e.g. WHFast) remove most of this overhead.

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
- **Adaptive:** time-symmetric Yoshida-6 (η = 0.03, 34,707 steps) keeps |ΔE/E| ≤ 6×10⁻⁷ up to
  t = 100.
- **Outcome:** the run reproduces the known result (Szebehely & Peters 1967). Bodies 4 and 5
  form a **bound binary** (pair energy −18.7), and the lightest body (m = 3) is **ejected**,
  ending 75 units from the centre of mass by t = 100. A convergence study confirmed this
  outcome at η = 0.015, with energy error 9×10⁻⁹.

### E9: Barnes–Hut tree code
![E9](results/e9_barnes_hut.png)

The vectorised Barnes–Hut walk processes every (particle, node) pair of a tree level at once,
so the Python loop runs about depth ≈ 15 times instead of N times. Results on a softened
Plummer sphere:

| θ | median force error | 99th pct | interactions / particle |
|---|---|---|---|
| 0.2 | 1.6×10⁻⁴ | 4.0×10⁻⁴ | 2527 |
| 0.5 | 2.0×10⁻³ | 8.9×10⁻³ | 804 |
| 1.0 | 1.4×10⁻² | 9.7×10⁻² | 247 |

- **Scaling (θ = 0.5):** time ∝ N^1.46 for Barnes–Hut vs N^1.95 for direct summation. Below
  N ≈ 15,000 the measured exponent is still above the asymptotic N log N.
- **N = 16,384:** 21 M interactions vs 268 M (12.7× fewer), and 5.9 s vs 11.2 s.
- **Crossover:** Barnes–Hut overtakes direct summation at about N ≈ 6,000. The large
  interaction saving shrinks to a 1.9× speed-up because NumPy gather/scatter is slower per
  interaction than the dense direct kernel. That cost is specific to the implementation, not
  the algorithm.

### E10: Stability map, and why fixed steps lie
![E10](results/e10_chaos_map.png)

The experiment perturbs body 3's velocity in the figure-eight orbit by (δvₓ, δv_y), keeping
total momentum zero. It then integrates a 41×41 grid of systems for 30 periods and classifies
each one:

- **regular:** stays bound, and λ decays like log t / t
- **chaotic:** stays bound, with λ above that floor
- **disrupted:** a body leaves radius 3
- **unreliable:** energy error above 10⁻³; flagged rather than trusted

**The main finding is negative, and it matters.** The first version of this map used a fixed
step (T/300), as many quick studies do. It reported that 89% of the wide grid disrupts, and the
result was stable when the step was halved (99.3% agreement). But the median energy error at
the moment of "disruption" was 29, i.e. 2900%. Re-integrating sample points with adaptive
Yoshida-6 showed that **every** sampled disruption in the ±0.03 region was fake: the triple
stays bound with |ΔE/E| < 10⁻⁵.

The production map therefore uses a **batched per-system adaptive integrator**. Every system
has its own dt, the base and shadow copies share it, and finished or escaped systems drop out
of the batch.

| ±0.3 grid (1681 systems) | fixed step | adaptive |
|---|---|---|
| disrupted | 89% | **42%** |
| chaotic, bound | n/a (λ meaningless) | 42% |
| regular, bound | 11% | 10% |
| unreliable (flagged) | not detected | 5% |

- **Spurious escapes:** 47% of fixed-step disruptions are numerical artefacts.
- **Close in:** in the ±0.03 neighbourhood, nothing disrupts within 30 periods. 31% of orbits
  are regular, forming a band through the exact figure-eight, and 68% are chaotic but bound.
- **What fixed steps got right:** they did recover the *regular* island, because regular orbits
  avoid close encounters. They misclassify exactly the chaotic orbits that pass through near
  collisions.

**Methodological takeaway:** a stability map computed with fixed steps can look converged
under step halving while being dominated by integration failure. Check energy at the event
itself, not just at the end of the run.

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

Requires Python ≥ 3.10, NumPy and Matplotlib.

```powershell
python -m pip install -e .                         # or: python -m pip install -r requirements.txt
python -m unittest -v                              # 20 tests, about 8 s
python experiments/run_experiments.py              # Part I, about 30 s
python experiments/advanced_experiments.py         # Part II, about 25 min of CPU
python experiments/advanced_experiments.py --quick # Part II smoke test, about 2 min
python experiments/advanced_experiments.py --only e9
```

Note: `summary_advanced.json` records wall times. The E8 value in the committed file (about
123,000 s) is meaningless because the machine was asleep during that run. Measured on an idle
machine, E8 takes about 65 s.

Use in your own code:

```python
from nbody import run, scenarios
r = run(scenarios.figure_eight(), "yoshida4", dt=0.005, t_end=60)
print(r.rel_energy_error.max())
```

## Project layout

```
nbody/physics.py         direct-sum gravity (memory-blocked), energy, momenta
nbody/integrators.py     Euler ... Yoshida-6
nbody/kepler.py          universal-variable Kepler solver (Stumpff functions, Laguerre-Conway)
nbody/wisdom_holman.py   Wisdom-Holman map in democratic-heliocentric coordinates
nbody/adaptive.py        naive and time-symmetric adaptive stepping
nbody/tree.py            Barnes-Hut octree with a vectorised walk
nbody/chaos.py           batched Lyapunov exponents, disruption times, batched adaptive stepping
nbody/scenarios.py       Kepler, figure-eight, Pythagorean, solar system, Plummer
nbody/simulate.py        fixed-step driver
experiments/             scripts that regenerate every figure and number
tests/                   20 unit tests
results/                 figures + JSON summaries
```

## Limitations and future work

- **Regularisation:** close encounters are handled by tiny time steps, not regularisation.
  Kustaanheimo–Stiefel or algorithmic regularisation would remove the 10⁻⁸ steps seen in E8.
- **Tree code:** Barnes–Hut uses monopoles only. Quadrupole moments would allow larger θ at
  the same accuracy.
- **Wisdom–Holman:** the Kepler solver is pure Python. A symplectic corrector (Wisdom et al.
  1996) would raise the effective order.
- **Stability map:** 5% of the wide grid is still flagged unreliable. Regularisation would
  remove these cases.
- **Speed:** a compiled kernel (Numba, C) would make the speed comparisons in E6 and E9 reflect
  the algorithms rather than Python overhead.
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

These are scientific facts and published algorithms. No code, text or figures were copied
from those works.

## License

MIT. See [LICENSE](LICENSE). Dependencies: NumPy (BSD-3-Clause), Matplotlib
(Matplotlib/PSF-style license). Both are permissive and compatible with MIT.

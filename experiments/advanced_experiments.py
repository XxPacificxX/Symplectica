"""Advanced experiments E6-E10 (see README, part II).

Usage (from the project root):
    python experiments/advanced_experiments.py            # full (~6-8 minutes)
    python experiments/advanced_experiments.py --quick    # smoke test (~1 minute)
    python experiments/advanced_experiments.py --only e9  # run one experiment

Outputs: results/e6_*.png ... results/e10_*.png and results/summary_advanced.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nbody import _jit, accelerations, run  # noqa: E402
from nbody import scenarios as sc  # noqa: E402
from nbody.adaptive import run_adaptive  # noqa: E402
from nbody.chaos import ftle  # noqa: E402
from nbody.tree import accelerations_bh  # noqa: E402

OUT = ROOT / "results"
COLORS = {"leapfrog": "#1e88e5", "rk4": "#e53935", "yoshida4": "#43a047",
          "yoshida6": "#8e24aa", "wh": "#fb8c00"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=140)
    plt.close(fig)
    print(f"  wrote results/{name}")


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(x, y, 1)[0])


# ======================================================================= E6
def e6_wisdom_holman(quick):
    """Mixed-variable symplectic (Wisdom-Holman) vs. generic integrators."""
    print("E6: Wisdom-Holman on the solar system")
    ss = sc.solar_system()
    years = 5 if quick else 20
    dts = [0.002, 0.005, 0.01, 0.02, 0.05]
    names = ["leapfrog", "yoshida4", "yoshida6", "wh"]
    scan = {n: {"dt": [], "max_rel_energy_error": [], "wall_time_s": []} for n in names}
    for n in names:
        for dt in dts:
            r = run(ss, n, dt, years, n_records=200)
            scan[n]["dt"].append(dt)
            scan[n]["max_rel_energy_error"].append(float(r.rel_energy_error.max()))
            scan[n]["wall_time_s"].append(r.wall_time)
    for n in names:
        e = np.array(scan[n]["max_rel_energy_error"])
        ok = e > 1e-13
        scan[n]["fitted_order"] = slope(np.array(dts)[ok], e[ok]) if ok.sum() >= 2 else None

    long_years = 100 if quick else 2000
    long = {}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.3))
    for n in names:
        a1.loglog(scan[n]["dt"], scan[n]["max_rel_energy_error"], "o-", color=COLORS[n],
                  label=f"{n} (slope {scan[n]['fitted_order']:.1f})")
        a2.loglog(scan[n]["wall_time_s"], scan[n]["max_rel_energy_error"], "o-",
                  color=COLORS[n], label=n)
    for n, dt in [("wh", 0.01), ("leapfrog", 0.004)]:
        r = run(ss, n, dt, long_years, n_records=2000)
        a3.semilogy(r.times, np.maximum(r.rel_energy_error, 1e-17), color=COLORS[n], lw=0.8,
                    label=f"{n} dt={dt} ({r.wall_time:.0f}s)")
        L = r.ang_mom[:, 2]
        long[n] = {"dt": dt, "wall_time_s": r.wall_time,
                   "max_rel_energy_error": float(r.rel_energy_error.max()),
                   "final_rel_energy_error": float(r.rel_energy_error[-1]),
                   "rel_angmom_error": float(abs((L[-1] - L[0]) / L[0]))}
    a1.set(xlabel="dt [yr]", ylabel="max |ΔE/E₀|", title=f"Energy error vs. step ({years} yr)")
    a2.set(xlabel="wall time [s]", ylabel="max |ΔE/E₀|", title="Energy error vs. cost")
    a3.set(xlabel="years", ylabel="|ΔE/E₀|", title=f"Long-term, {long_years} yr")
    for a in (a1, a2, a3):
        a.legend(fontsize=8)
    save(fig, "e6_wisdom_holman.png")
    return {"scan_years": years, "scan": scan, "long_years": long_years, "long": long}


# ======================================================================= E7
def e7_adaptive_kepler(quick):
    """Naive vs. time-symmetric adaptive stepping on a very eccentric orbit."""
    print("E7: adaptive time-stepping, Kepler e = 0.9")
    T = sc.kepler_period()
    orbits = 30 if quick else 200
    eta = 0.05
    s = sc.kepler(0.9)
    out = {"orbits": orbits, "eta": eta}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    n_ref = None
    for sym in (False, True):
        r = run_adaptive(s, "leapfrog", eta, orbits * T, symmetric=sym, record_every=20)
        lab = "time-symmetric" if sym else "naive"
        a1.semilogy(r.times / T, np.maximum(r.rel_energy_error, 1e-17), lw=0.7,
                    color="#43a047" if sym else "#e53935", label=f"{lab} adaptive")
        e = r.rel_energy_error
        k = max(1, len(e) // 10)
        out[lab] = {"steps": r.extra["n_steps"], "force_evals": r.force_evals,
                    "first_10pct_max_err": float(e[:k].max()),
                    "last_10pct_max_err": float(e[-k:].max())}
        if not sym:
            n_ref = r.extra["n_steps"]
            dts = r.extra["dts"]
            tt = np.cumsum(dts)
            sel = tt < 3 * T
            a2.semilogy(tt[sel] / T, dts[sel], color="#1e88e5")
    r = run(s, "leapfrog", orbits * T / n_ref, orbits * T, n_records=3000)
    a1.semilogy(r.times / T, np.maximum(r.rel_energy_error, 1e-17), lw=0.7, color="#9e9e9e",
                label="fixed step (same #steps)")
    out["fixed_same_steps"] = {"steps": n_ref, "max_err": float(r.rel_energy_error.max())}
    a1.set(xlabel="orbits", ylabel="|ΔE/E₀|", title=f"Leapfrog, e=0.9, η={eta}")
    a1.legend(fontsize=8)
    a2.set(xlabel="orbits", ylabel="dt", title="Adaptive step size (first 3 orbits)")
    save(fig, "e7_adaptive_kepler.png")
    return out


# ======================================================================= E8
def e8_pythagorean(quick):
    """Burrau's Pythagorean three-body problem: close encounters and escape."""
    print("E8: Pythagorean three-body problem")
    s = sc.pythagorean()
    t_end = 70.0 if quick else 100.0
    eta = 0.06 if quick else 0.03
    ad = run_adaptive(s, "yoshida6", eta, t_end, symmetric=True, record_every=5)
    fx = run(s, "yoshida4", 1e-3, t_end, n_records=4000)

    def pair_energies(x, v, m):
        res = {}
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            mu = m[i] * m[j] / (m[i] + m[j])
            res[f"m{m[i]:g}-m{m[j]:g}"] = float(0.5 * mu * np.sum((v[i] - v[j]) ** 2)
                                                - m[i] * m[j] / np.linalg.norm(x[i] - x[j]))
        return res

    pe = pair_energies(ad.final_pos, ad.final_vel, s.masses)
    bound = [k for k, v in pe.items() if v < 0]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
    cols = ["#e53935", "#1e88e5", "#43a047"]
    for ax, r, title in [(axs[0, 0], ad, f"adaptive yoshida6 (η={eta})"),
                         (axs[0, 1], fx, "fixed yoshida4, dt=10⁻³")]:
        for b in range(3):
            ax.plot(r.trajectory[:, b, 0], r.trajectory[:, b, 1], color=cols[b], lw=0.5,
                    label=f"m={s.masses[b]:g}")
        ax.set(aspect="equal", xlim=(-6, 6), ylim=(-8, 8), title=title)
        ax.legend(fontsize=8)
    axs[1, 0].semilogy(ad.times, np.maximum(ad.rel_energy_error, 1e-17), color="#43a047",
                       label="adaptive")
    axs[1, 0].semilogy(fx.times, np.maximum(fx.rel_energy_error, 1e-17), color="#9e9e9e",
                       label="fixed")
    axs[1, 0].set(xlabel="t", ylabel="|ΔE/E₀|", title="Energy error")
    axs[1, 0].legend(fontsize=8)
    tt = np.cumsum(ad.extra["dts"])
    axs[1, 1].semilogy(tt, ad.extra["dts"], color="#8e24aa", lw=0.6)
    axs[1, 1].set(xlabel="t", ylabel="dt", title="Adaptive step size (close encounters = dips)")
    save(fig, "e8_pythagorean.png")
    return {"t_end": t_end, "eta": eta, "adaptive_steps": ad.extra["n_steps"],
            "adaptive_min_dt": float(ad.extra["dts"].min()),
            "adaptive_max_rel_energy_error": float(ad.rel_energy_error.max()),
            "adaptive_wall_time_s": ad.wall_time,
            "fixed_max_rel_energy_error": float(fx.rel_energy_error.max()),
            "final_pair_energies": pe, "bound_pairs": bound,
            "final_distances_from_com": np.linalg.norm(ad.final_pos, axis=1).tolist()}


# ======================================================================= E9
def e9_barnes_hut(quick):
    """Barnes-Hut accuracy vs. opening angle, and scaling with N."""
    print("E9: Barnes-Hut tree code")
    eps = 0.01
    s = sc.plummer(2048 if quick else 4096, seed=7, softening=eps)
    a_dir = accelerations(s.pos, s.masses, 1.0, eps)
    thetas = [0.2, 0.3, 0.5, 0.7, 1.0]
    acc_res = {"theta": thetas, "median": [], "p99": [], "interactions_per_particle": []}
    for th in thetas:
        a, st = accelerations_bh(s.pos, s.masses, 1.0, eps, theta=th, return_stats=True)
        e = np.linalg.norm(a - a_dir, axis=1) / np.linalg.norm(a_dir, axis=1)
        acc_res["median"].append(float(np.median(e)))
        acc_res["p99"].append(float(np.percentile(e, 99)))
        acc_res["interactions_per_particle"].append(
            (st["cell_interactions"] + st["direct_interactions"]) / len(s.pos))

    Ns = ([256, 512, 1024, 2048, 4096] if quick else
          [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072])
    scal = {"N": Ns, "direct_s": [], "bh_s": [], "bh_interactions": []}
    for N in Ns:
        p = sc.plummer(N, seed=1, softening=eps)
        t = time.perf_counter()
        accelerations(p.pos, p.masses, 1.0, eps)
        scal["direct_s"].append(time.perf_counter() - t)
        t = time.perf_counter()
        _, st = accelerations_bh(p.pos, p.masses, 1.0, eps, theta=0.5, return_stats=True)
        scal["bh_s"].append(time.perf_counter() - t)
        scal["bh_interactions"].append(st["cell_interactions"] + st["direct_interactions"])
    big = slice(2, None)
    scal["direct_time_exponent"] = slope(Ns[big], scal["direct_s"][big])
    scal["bh_time_exponent"] = slope(Ns[big], scal["bh_s"][big])
    scal["bh_interaction_exponent"] = slope(Ns[big], scal["bh_interactions"][big])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.loglog(thetas, acc_res["median"], "o-", label="median")
    a1.loglog(thetas, acc_res["p99"], "s--", label="99th percentile")
    a1.set(xlabel="opening angle θ", ylabel="relative force error",
           title=f"Force accuracy (Plummer N={len(s.pos)})")
    a1.legend(fontsize=8)
    Na = np.array(Ns, float)
    a2.loglog(Ns, scal["direct_s"], "o-", color="#e53935",
              label=f"direct (∝N^{scal['direct_time_exponent']:.2f})")
    a2.loglog(Ns, scal["bh_s"], "o-", color="#1e88e5",
              label=f"Barnes-Hut θ=0.5 (∝N^{scal['bh_time_exponent']:.2f})")
    a2.loglog(Na, scal["direct_s"][-1] * (Na / Na[-1]) ** 2, ":", color="#e53935", lw=0.8)
    a2.set(xlabel="N", ylabel="time per force evaluation [s]", title="Scaling")
    a2.legend(fontsize=8)
    save(fig, "e9_barnes_hut.png")
    return {"accuracy": acc_res, "scaling": scal}


# ====================================================================== E10
REGULAR, CHAOTIC, DISRUPTED, UNRELIABLE = 0, 1, 2, 3
CAT_COLORS = ["#1e88e5", "#fb8c00", "#424242", "#e0e0e0"]
CAT_NAMES = ["regular (bound)", "chaotic (bound)", "disrupted", "unreliable |ΔE/E|>1e-3"]


def classify(res, t_end):
    thr = 2.0 * np.log(t_end) / t_end  # regular orbits: lambda(t) ~ log(t)/t
    cat = np.where(np.isfinite(res.t_disrupt), DISRUPTED,
                   np.where(res.lam_bound < thr, REGULAR, CHAOTIC))
    cat = np.where((res.rel_energy_error > 1e-3) | ~np.isfinite(res.rel_energy_error),
                   UNRELIABLE, cat)
    return cat, thr


def e10_chaos_map(quick):
    """Stability of the figure-eight neighbourhood: fixed vs. adaptive steps."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from nbody.chaos import ftle_adaptive

    print("E10: stability map of the figure-eight neighbourhood")
    T = sc.FIGURE_EIGHT_PERIOD
    n = 15 if quick else 61
    periods = 10 if quick else 30
    t_end = periods * T
    out = {"grid": n, "periods": periods}
    maps = {}
    for label, span in [("wide", 0.3), ("zoom", 0.03)]:
        g = np.linspace(-span, span, n)
        DX, DY = np.meshgrid(g, g)
        pos, vel, m = sc.figure_eight_perturbed(DX, DY)
        t0 = time.perf_counter()
        ad = ftle_adaptive(pos, vel, m, t_end, eta=0.02)
        t_ad = time.perf_counter() - t0
        cat_ad, thr = classify(ad, t_end)
        fractions = {CAT_NAMES[k]: float(np.mean(cat_ad == k)) for k in range(4)}
        entry = {"span": span, "adaptive_wall_s": t_ad, "adaptive_fractions": fractions}
        maps[label] = {"span": span, "cat_ad": cat_ad.reshape(n, n),
                       "lam": ad.lam_bound.reshape(n, n)}
        if label == "wide":
            t0 = time.perf_counter()
            fx = ftle(pos, vel, m, T / 300, t_end)
            entry["fixed_wall_s"] = time.perf_counter() - t0
            fixed_disrupt = np.isfinite(fx.t_disrupt)
            ad_ok = cat_ad != UNRELIABLE
            entry["fixed_disrupted_fraction"] = float(fixed_disrupt.mean())
            entry["adaptive_disrupted_fraction"] = float(np.mean(cat_ad == DISRUPTED))
            spurious = fixed_disrupt & ad_ok & (cat_ad != DISRUPTED)
            entry["spurious_escapes_fraction_of_fixed_disruptions"] = float(
                spurious.sum() / max(1, fixed_disrupt.sum()))
            entry["fixed_median_energy_error_at_disruption"] = float(
                np.nanmedian(fx.rel_energy_error[fixed_disrupt]))
            maps["fixed"] = {"span": span, "cat": np.where(fixed_disrupt, DISRUPTED,
                                                           REGULAR).reshape(n, n)}
        out[label] = entry
    out["regular_threshold"] = thr

    cmap = ListedColormap(CAT_COLORS)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10.5))
    sw = maps["wide"]["span"]
    ext_w = (-sw, sw, -sw, sw)
    wide = out["wide"]
    cat_kw = {"origin": "lower", "extent": ext_w, "cmap": cmap, "vmin": 0, "vmax": 3}
    axs[0, 0].imshow(maps["fixed"]["cat"], **cat_kw)
    axs[0, 0].set_title(f"FIXED step T/300: {wide['fixed_disrupted_fraction']:.0%} 'disrupt'\n"
                        f"(blue = survived; "
                        f"{wide['spurious_escapes_fraction_of_fixed_disruptions']:.0%}"
                        " of these escapes are numerical artefacts)")
    axs[0, 1].imshow(maps["wide"]["cat_ad"], **cat_kw)
    axs[0, 1].set_title(f"ADAPTIVE steps: {wide['adaptive_disrupted_fraction']:.0%} disrupt")
    for ax, key in [(axs[1, 0], "wide"), (axs[1, 1], "zoom")]:
        s = maps[key]["span"]
        lam = np.where(maps[key]["cat_ad"] <= CHAOTIC, maps[key]["lam"], np.nan)
        im = ax.imshow(np.log10(lam), origin="lower", extent=(-s, s, -s, s), cmap="magma",
                       vmin=-1.8, vmax=-0.3)
        ax.set_facecolor("#9e9e9e")
        ax.set_title(f"log₁₀ λ of bound orbits, ±{s} (grey = disrupted/unreliable)")
        fig.colorbar(im, ax=ax, shrink=0.8)
    for ax in axs.flat:
        ax.plot(0, 0, "c+", ms=10, mew=2)
        ax.set(xlabel="δvₓ of body 3", ylabel="δv_y of body 3")
    fig.legend(handles=[Patch(color=col, label=name)
                        for col, name in zip(CAT_COLORS, CAT_NAMES, strict=True)],
               loc="upper center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "e10_chaos_map.png", dpi=140)
    plt.close(fig)
    print("  wrote results/e10_chaos_map.png")
    return out


# ====================================================================== E11
# Clemence (1947), Rev. Mod. Phys. 19, 361: planetary contributions to the
# advance of Mercury's perihelion, arcsec per century.
CLEMENCE_1947 = {"Venus": 277.856, "Earth": 90.038, "Mars": 2.536, "Jupiter": 153.584,
                 "Saturn": 7.302}


def laplace_lagrange_rate(planet: str) -> float:
    """First-order secular (Laplace-Lagrange) advance of Mercury's perihelion due to
    ``planet`` for this model's elements and masses, arcsec per century."""
    from nbody.orbits import ARCSEC_PER_RAD
    P = {p[0]: p for p in sc.PLANETS}
    a1, m1 = P["Mercury"][1], P["Mercury"][3]
    a2, m2 = P[planet][1], P[planet][3]
    alpha = min(a1, a2) / max(a1, a2)
    psi = np.linspace(0, 2 * np.pi, 200_001)[:-1]
    b = 2 * np.mean(np.cos(psi) / (1 - 2 * alpha * np.cos(psi) + alpha ** 2) ** 1.5)
    n1 = np.sqrt(sc.G_AU_YR_MSUN * (1 + m1) / a1 ** 3)
    alpha_bar = alpha if a2 > a1 else 1.0
    return float(n1 / 4 * m2 / (1 + m1) * alpha * alpha_bar * b * ARCSEC_PER_RAD * 100)


def e11_mercury_gr(quick):
    """Mercury's perihelion advance: planetary perturbations plus general relativity."""
    from nbody.orbits import (
        ARCSEC_PER_RAD,
        gr_precession_per_orbit,
        heliocentric,
        orbital_elements,
        precession_rate,
    )
    print("E11: Mercury's perihelion advance (Newton + general relativity)")
    years = 200 if quick else 1000
    dt = 0.001
    G = sc.G_AU_YR_MSUN
    to_cy = ARCSEC_PER_RAD * 100  # rad/yr -> arcsec/century

    def measure(planets, gr):
        s = sc.solar_system(planets, gr=gr)
        mu = G * (s.masses[0] + s.masses[1])
        r = run(s, "wh", dt, years, n_records=20_000)
        a, e, varpi = orbital_elements(*heliocentric(r, 1), mu)
        rate, se = precession_rate(r.times, varpi)
        return {"rate": rate * to_cy, "stderr": se * to_cy, "a0": float(a[0]),
                "e0": float(e[0]), "mu": mu, "wall_s": r.wall_time,
                "drift_arcsec": (np.unwrap(varpi) - varpi[0]) * ARCSEC_PER_RAD,
                "t": r.times}

    newton2 = measure(["Mercury"], False)
    gr2 = measure(["Mercury"], True)
    period = 2 * np.pi * np.sqrt(gr2["a0"] ** 3 / gr2["mu"])
    gr_theory = gr_precession_per_orbit(gr2["a0"], gr2["e0"], gr2["mu"],
                                        sc.C_LIGHT_AU_YR) / period * to_cy
    per_planet = {}
    for p in CLEMENCE_1947:
        m = measure(["Mercury", p], False)
        per_planet[p] = {"nbody": m["rate"], "laplace_lagrange": laplace_lagrange_rate(p),
                         "clemence_1947": CLEMENCE_1947[p]}
    full_newton = measure(None, False)
    full_gr = measure(None, True)

    out = {"years": years, "dt": dt,
           "two_body_newton": newton2["rate"], "two_body_gr": gr2["rate"],
           "two_body_gr_stderr": gr2["stderr"], "gr_theory": float(gr_theory),
           "per_planet": per_planet,
           "all_planets_newton": full_newton["rate"],
           "all_planets_gr": full_gr["rate"],
           "gr_increment_in_full_system": full_gr["rate"] - full_newton["rate"],
           "clemence_total": sum(CLEMENCE_1947.values()),
           "laplace_lagrange_total": sum(v["laplace_lagrange"] for v in per_planet.values())}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    for m, lab, col in [(newton2, "Sun + Mercury, Newton", "#9e9e9e"),
                        (gr2, "Sun + Mercury, Newton + GR", "#e53935"),
                        (full_newton, "all planets, Newton", "#1e88e5"),
                        (full_gr, "all planets, Newton + GR", "#43a047")]:
        a1.plot(m["t"], m["drift_arcsec"], color=col, lw=1, label=f"{lab}: {m['rate']:.1f}″/cy")
    a1.set(xlabel="years", ylabel="perihelion advance [arcsec]",
           title="Rotation of Mercury's perihelion")
    a1.legend(fontsize=8)
    names = list(CLEMENCE_1947) + ["GR"]
    x = np.arange(len(names))
    w = 0.27
    a2.bar(x - w, [per_planet[p]["nbody"] for p in CLEMENCE_1947] + [gr2["rate"]], w,
           color="#1e88e5", label="this N-body model")
    a2.bar(x, [per_planet[p]["laplace_lagrange"] for p in CLEMENCE_1947] + [gr_theory], w,
           color="#90caf9", label="theory, same model (Laplace–Lagrange / Einstein)")
    a2.bar(x + w, [CLEMENCE_1947[p] for p in CLEMENCE_1947] + [43.0], w, color="#fb8c00",
           label="Clemence 1947 (real solar system)")
    a2.set_xticks(x, names)
    a2.set_yscale("log")
    a2.set_ylim(1, 5000)  # headroom for the legend
    a2.set(ylabel="arcsec per century", title="Contributions to Mercury's perihelion advance")
    a2.legend(fontsize=8)
    save(fig, "e11_mercury_gr.png")
    return out


EXPERIMENTS = {"e6": e6_wisdom_holman, "e7": e7_adaptive_kepler, "e8": e8_pythagorean,
               "e9": e9_barnes_hut, "e10": e10_chaos_map, "e11": e11_mercury_gr}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", choices=list(EXPERIMENTS))
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    _jit.warmup()  # keep JIT compilation out of the timings
    print(f"  compiled kernels: {'on' if _jit.active() else 'off (pure NumPy)'}")
    path = OUT / "summary_advanced.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    for key, fn in EXPERIMENTS.items():
        if args.only and key != args.only:
            continue
        t = time.perf_counter()
        summary[key] = fn(args.quick)
        summary[key]["mode"] = "quick" if args.quick else "full"
        summary[key]["jit"] = _jit.active()
        print(f"  ({time.perf_counter() - t:.0f}s)")
    path.write_text(json.dumps(summary, indent=2))
    print("  wrote results/summary_advanced.json")


if __name__ == "__main__":
    main()

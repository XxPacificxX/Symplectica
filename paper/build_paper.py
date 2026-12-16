"""Legacy ReportLab build of the first draft of the Symplectica paper.

The canonical manuscript is now paper/latex/main.tex (build with
`cd paper/latex && pdflatex main.tex && pdflatex main.tex`). This script is kept
so the first draft can still be regenerated; it writes paper/symplectica-draft1.pdf.

Usage (from the project root):  python paper/build_paper.py
Requires reportlab. Equations are rendered with Matplotlib mathtext; figures
are the PNGs in results/ produced by the experiment scripts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab import rl_config
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BUILD = ROOT / "paper" / "build"
OUT = ROOT / "paper" / "symplectica-draft1.pdf"

AUTHOR = "Michael Koppelmann"
DATE = "December 2026"
REPO = "github.com/XxPacificxX/Symplectica"

# ------------------------------------------------------------------ fonts
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("Serif", "DejaVuSerif.ttf"), ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
                   ("Serif-Italic", "DejaVuSerif-Italic.ttf"),
                   ("Serif-BoldItalic", "DejaVuSerif-BoldItalic.ttf"),
                   ("Sans", "DejaVuSans.ttf"), ("Sans-Bold", "DejaVuSans-Bold.ttf"),
                   ("Mono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-BoldItalic")

INK = colors.HexColor("#16213e")
ACCENT = colors.HexColor("#2f80ed")
MUTED = colors.HexColor("#5a6478")

S = {
    "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=19, leading=24,
                            alignment=TA_CENTER, textColor=INK, spaceAfter=8),
    "author": ParagraphStyle("author", fontName="Serif", fontSize=11, leading=14,
                             alignment=TA_CENTER, textColor=INK),
    "meta": ParagraphStyle("meta", fontName="Serif-Italic", fontSize=9, leading=12,
                           alignment=TA_CENTER, textColor=MUTED, spaceAfter=14),
    "abs": ParagraphStyle("abs", fontName="Serif", fontSize=9.4, leading=13,
                          alignment=TA_JUSTIFY, textColor=INK),
    "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=12.5, leading=16, textColor=INK,
                         spaceBefore=12, spaceAfter=5),
    "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=10.5, leading=14, textColor=INK,
                         spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="Serif", fontSize=10, leading=14.2,
                           alignment=TA_JUSTIFY, textColor=INK, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="Serif", fontSize=10, leading=14.2,
                             alignment=TA_JUSTIFY, textColor=INK, leftIndent=14,
                             bulletIndent=4, spaceAfter=3),
    "cap": ParagraphStyle("cap", fontName="Serif", fontSize=8.6, leading=11.5,
                          alignment=TA_JUSTIFY, textColor=MUTED, spaceAfter=10),
    "ref": ParagraphStyle("ref", fontName="Serif", fontSize=8.8, leading=12, textColor=INK,
                          leftIndent=18, firstLineIndent=-18, spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Serif", fontSize=8.8, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Sans-Bold", fontSize=8.6, leading=11,
                            textColor=INK),
}

_eq_n = [0]
_fig_n = [0]


def P(text, style="body"):
    return Paragraph(text, S[style])


def B(text):
    return Paragraph(text, S["bullet"], bulletText="•")


_eq_file = [0]


def EQ(tex, number=True):
    """Display equation rendered by Matplotlib mathtext, numbered on the right.
    ``number=False`` renders a continuation line that shares the next number."""
    _eq_file[0] += 1
    if number:
        _eq_n[0] += 1
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / f"eq{_eq_file[0]}.png"
    tex = tex.replace(r"\frac", r"\dfrac")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=13, color="#16213e",
             math_fontfamily="dejavuserif")
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    scale = 0.82
    img = Image(str(path), width=w / 400 * inch * scale, height=h / 400 * inch * scale)
    label = P(f"({_eq_n[0]})", "body") if number else ""
    t = Table([["", img, label]], colWidths=[0.4 * inch, 5.6 * inch, 0.5 * inch])
    t.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1),
                                                                   "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def FIG(file, caption, width=6.4):
    _fig_n[0] += 1
    from PIL import Image as PILImage
    w, h = PILImage.open(RES / file).size
    img = Image(str(RES / file), width=width * inch, height=width * inch * h / w)
    return KeepTogether([Spacer(1, 4), img,
                         P(f"<b>Figure {_fig_n[0]}.</b> {caption}", "cap")])


def TABLE(rows, widths, caption=None):
    data = [[Paragraph(c, S["cellb" if i == 0 else "cell"]) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    items = [t]
    if caption:
        items.insert(0, P(caption, "cap"))
    return KeepTogether(items + [Spacer(1, 6)])


def sci(m, e):
    return f"{m}×10<super>{e}</super>"


# ---------------------------------------------------------------- content
def story():
    s = []
    logo = ROOT / "assets" / "icon.png"
    s.append(Image(str(logo), width=0.75 * inch, height=0.75 * inch))
    s.append(Spacer(1, 6))
    s.append(P("Structure, Order, and Close Encounters: An Empirical Study of Integrators "
               "for Gravitational N-Body Simulation", "title"))
    s.append(P(AUTHOR, "author"))
    s.append(P(f"{DATE} · Code and data: {REPO}", "meta"))

    abstract = (
        "<b>Abstract.</b> We present Symplectica, an open, fully reproducible Python testbed "
        "for gravitational N-body integration, and use it to ask which property of a time "
        "integrator matters most over long simulations: its order of accuracy, its geometric "
        "structure (symplecticity and time-reversibility), or its treatment of close "
        "encounters. Across eleven experiments we find: (i) symplectic methods keep energy errors "
        "bounded where the fourth-order Runge–Kutta method drifts secularly; (ii) a "
        "Wisdom–Holman mixed-variable map integrates a six-planet solar system for 2000 years "
        f"with energy error below {sci(3, '−8')}, and is 400 times more accurate than "
        "fourth- and sixth-order composition methods at large steps; (iii) time-symmetric "
        "adaptive stepping removes the secular drift that naive adaptive stepping introduces; "
        "(iv) the Pythagorean three-body problem is solved to a relative energy error of "
        f"{sci(6, '−7')}, reproducing the classic 1967 outcome, while a fixed step fails "
        "at the first close encounter; (v) with a first post-Newtonian term, the Wisdom–Holman "
        "map reproduces Einstein's advance of Mercury's perihelion, 43.0098 arcseconds per "
        "century, to seven significant figures, while the planetary contributions agree with "
        "secular perturbation theory for the same model. Our main methodological result "
        "concerns stability maps: "
        "a fixed-step map of the figure-eight neighbourhood appears converged under step "
        "halving, yet reliable adaptive reruns stayed inside the radius threshold for 48% "
        "of the reported crossings. Finally, Numba-compiled kernels that are "
        "verified against the NumPy reference make the same computations 5–142 times faster, "
        "and a compiled Barnes–Hut tree reaches 131,072 bodies with a measured cost scaling "
        "of N<super>1.30</super>.")
    box = Table([[P(abstract, "abs")]], colWidths=[6.3 * inch])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f5fa")),
                             ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#c9d3e6")),
                             ("LEFTPADDING", (0, 0), (-1, -1), 10),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                             ("TOPPADDING", (0, 0), (-1, -1), 8),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    s += [box, Spacer(1, 6)]

    # 1 -----------------------------------------------------------------
    s.append(P("1. Introduction", "h1"))
    s.append(P(
        "Gravitational N-body simulation underlies celestial mechanics, planetary dynamics and "
        "stellar-system studies. Its equations are simple, but long integrations are "
        "unforgiving: small per-step errors accumulate over millions of steps, and the "
        "dynamics of three or more bodies is generically chaotic. A large literature on "
        "<i>geometric numerical integration</i> [8] argues that preserving the structure of "
        "Hamiltonian flow matters more than formal order over long times. Production codes "
        "accordingly rely on symplectic maps [12, 16], time-symmetric adaptivity [9] and tree "
        "approximations of the force [1]."))
    s.append(P(
        "This paper revisits those ideas empirically, with a single small, readable code base "
        "in which every method is implemented from scratch and every number can be regenerated "
        "by one command. Our contributions are: (1) a controlled comparison of seven "
        "integrators on problems of increasing difficulty; (2) a demonstration that a "
        "commonly used shortcut, fixed-step stability maps, can produce convincing but largely "
        "spurious results; and (3) a verified compiled implementation that shows how Python "
        "overhead had masked the real cost advantages of several algorithms."))

    # 2 -----------------------------------------------------------------
    s.append(P("2. Methods", "h1"))
    s.append(P("2.1 Equations of motion", "h2"))
    s.append(P("For N point masses with optional Plummer softening ε, the acceleration of "
               "body i is"))
    s.append(EQ(r"\mathbf{a}_i = G\sum_{j\neq i} m_j\,\frac{\mathbf{r}_j-\mathbf{r}_i}"
                r"{\left(|\mathbf{r}_j-\mathbf{r}_i|^2+\varepsilon^2\right)^{3/2}}"))
    s.append(P("which derives from the Hamiltonian"))
    s.append(EQ(r"H=\sum_i \frac{|\mathbf{p}_i|^2}{2m_i}-\sum_{i<j}"
                r"\frac{G\,m_i m_j}{|\mathbf{r}_i-\mathbf{r}_j|}"))
    s.append(P("Total energy, linear momentum and angular momentum are conserved by the exact "
               "flow and serve as our primary accuracy diagnostics."))

    s.append(P("2.2 Integrators", "h2"))
    s.append(P(
        "We implement explicit Euler, symplectic Euler, the kick–drift–kick leapfrog "
        "(velocity Verlet), classical RK4, and Yoshida's fourth- and sixth-order symplectic "
        "compositions [13, 15]. The leapfrog step with step size h is"))
    s.append(EQ(r"\mathbf{v}_{n+\frac{1}{2}}=\mathbf{v}_n+\frac{h}{2}\mathbf{a}(\mathbf{x}_n),"
                r"\quad \mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{v}_{n+\frac{1}{2}},"
                r"\quad \mathbf{v}_{n+1}=\mathbf{v}_{n+\frac{1}{2}}"
                r"+\frac{h}{2}\mathbf{a}(\mathbf{x}_{n+1})"))
    s.append(P("Higher orders follow from the triple-jump composition of a symmetric method "
               "Φ of order p,"))
    s.append(EQ(r"\Phi^{[p+2]}_h=\Phi^{[p]}_{w_1h}\circ\Phi^{[p]}_{w_0h}\circ\Phi^{[p]}_{w_1h},"
                r"\qquad w_1=\frac{1}{2-2^{1/(p+1)}},\quad w_0=1-2w_1"))
    s.append(P("so Yoshida-4 uses three force evaluations per step and Yoshida-6 uses nine."))

    s.append(P("2.3 Wisdom–Holman map", "h2"))
    s.append(P(
        "For a planetary system dominated by a central mass m<sub>0</sub>, we split the "
        "Hamiltonian in democratic-heliocentric coordinates [7] (heliocentric positions "
        "Q<sub>i</sub>, barycentric momenta P<sub>i</sub>):"))
    s.append(EQ(r"H=H_{\rm kep}+H_{\rm int}+H_{\rm sun},\qquad H_{\rm kep}=\sum_i\left("
                r"\frac{|\mathbf{P}_i|^2}{2m_i}-\frac{G m_0 m_i}{|\mathbf{Q}_i|}\right)",
                number=False))
    s.append(EQ(r"H_{\rm int}=-\sum_{i<j}\frac{G m_i m_j}{|\mathbf{Q}_i-\mathbf{Q}_j|},"
                r"\qquad H_{\rm sun}=\frac{1}{2m_0}\left|\sum_i\mathbf{P}_i\right|^2"))
    s.append(P(
        "H<sub>kep</sub> is integrated exactly with a universal-variable solver using Stumpff "
        "functions [6]. We found that plain Newton iteration diverges for highly eccentric "
        "orbits started near pericentre, and use the Laguerre–Conway iteration [5] instead. "
        "The step is the symmetric composition sun(h/2) int(h/2) kep(h) int(h/2) sun(h/2), "
        "which is second order with an error prefactor proportional to the planet-to-star "
        "mass ratio [12]."))
    s.append(P(
        "Optionally, the leading general-relativistic effect of the central mass is added to "
        "the interaction kick as the central acceleration"))
    s.append(EQ(r"\mathbf{a}_{\rm GR}=-\frac{3\,G m_0\,h^2}{c^2\,|\mathbf{Q}|^5}\,\mathbf{Q},"
                r"\qquad h=|\mathbf{Q}\times\mathbf{V}|"))
    s.append(P(
        "which is the extra term 3Gm<sub>0</sub>u<super>2</super>/c<super>2</super> of the "
        "Schwarzschild orbit equation d<super>2</super>u/dφ<super>2</super> + u = "
        "Gm<sub>0</sub>/h<super>2</super> + 3Gm<sub>0</sub>u<super>2</super>/c<super>2</super> "
        "(u = 1/r) written as a force [20]. Being central, it leaves h unchanged during the "
        "kick, and it produces the perihelion advance 6πGm<sub>0</sub>/(c<super>2</super>a(1 − "
        "e<super>2</super>)) per orbit [19]. Apsidal precession is measured from the "
        "rotation of the Laplace–Runge–Lenz vector."))

    s.append(P("2.4 Adaptive time steps", "h2"))
    s.append(P("The step size is set from the shortest pairwise time scale"))
    s.append(EQ(r"\tau=\min_{i<j}\,\min\!\left(\sqrt{\frac{r_{ij}^3}{G(m_i+m_j)}},\;"
                r"\frac{r_{ij}}{|\mathbf{v}_{ij}|}\right),\qquad h_n=\frac{\eta}{2}"
                r"\left[\tau(\mathbf{x}_n)+\tau(\mathbf{x}_{n+1})\right]"))
    s.append(P(
        "The naive scheme uses h<sub>n</sub> = η τ(x<sub>n</sub>). The time-symmetric scheme "
        "[9] solves the implicit equation above by fixed-point iteration, which makes the map "
        "time-reversible."))

    s.append(P("2.5 Barnes–Hut tree", "h2"))
    s.append(P(
        "The tree code [1] groups bodies in an octree and replaces a node of side s at "
        "distance d by its centre of mass when s/d &lt; θ, and when the target body is not "
        "inside the node. Leaves hold up to eight bodies. We implement the walk twice: "
        "vectorised over all (particle, node) pairs of a tree level in NumPy, and with one "
        "thread per particle and an explicit stack in Numba. Both give identical interaction "
        "counts."))

    s.append(P("2.6 Chaos diagnostics", "h2"))
    s.append(P("We estimate the maximal Lyapunov exponent with the shadow-trajectory method [2]:"))
    s.append(EQ(r"\lambda(t)=\frac{1}{t}\sum_k \ln\frac{d_k}{d_0},\qquad d_0=10^{-8}"))
    s.append(P(
        "where d<sub>k</sub> is the phase-space separation before the k-th renormalisation. For "
        "a regular orbit, λ(t) decays like ln t / t. After a body escapes, the remaining "
        "binary and the escaper separate only linearly, so the plain λ(t) also decays and "
        "hides earlier chaos. We therefore record the disruption time (any body beyond radius "
        "3) and the exponent accumulated up to it, and flag every run whose relative energy "
        "error at disruption (or at the end) exceeds 10<super>−3</super> as unreliable. "
        "Ensembles are integrated as one batch in which every system has its own adaptive "
        "step."))

    s.append(P("2.7 Implementation and verification", "h2"))
    s.append(P(
        "All methods are written in NumPy [17]. Optional Numba [10] kernels mirror the NumPy "
        "code operation by operation, covering direct gravity, complete fixed-step and "
        "adaptive integration loops, the Wisdom–Holman loop, tree build and walk, and batched "
        "ensembles. A suite of 35 unit tests checks physics (Newton's third law, conservation, "
        "the analytic Kepler solution, measured convergence orders, the relativistic perihelion "
        "advance) and runs every compiled "
        "kernel against its NumPy reference. Positions agree to 10<super>−10</super>, step and "
        "interaction counts agree exactly, and Lyapunov exponents agree to 10<super>−4</super>, "
        "the limit set by their conditioning."))

    # 3 -----------------------------------------------------------------
    s.append(P("3. Results", "h1"))
    s.append(P("3.1 Long-term energy behaviour and convergence", "h2"))
    s.append(P(
        f"On a Kepler orbit with eccentricity 0.6 and h = T/200 (Figure 1), every symplectic "
        f"method keeps a bounded, oscillating energy error over 200 orbits. RK4's error grows "
        f"monotonically to {sci('1.3', '−3')}, larger than leapfrog's early-time error "
        f"although RK4 is formally two orders higher. Yoshida-6 stays at {sci('8', '−10')}. "
        "Measured convergence orders against the analytic solution are 2.00, 4.26, 3.98 and "
        "5.80 for leapfrog, RK4, Yoshida-4 and Yoshida-6. One subtlety: symplectic Euler "
        "<i>appears</i> second order when the error is measured after exactly one period. It "
        "is conjugate to leapfrog by an O(h) map whose effect cancels on periodic orbits. "
        "Measured at a non-periodic time, it is first order, as expected."))
    s.append(FIG("e1_energy_drift.png", "Relative energy error on an eccentric (e = 0.6) "
                 "Kepler orbit over 200 orbits at h = T/200. Symplectic integrators oscillate "
                 "within a bound; RK4 drifts secularly; explicit Euler unbinds the orbit."))

    s.append(P("3.2 Planetary systems: Wisdom–Holman", "h2"))
    s.append(P(
        "For the Sun and six planets (Mercury to Saturn), Wisdom–Holman shows the expected "
        "second-order slope (fitted 1.99) with a prefactor about 1000 times smaller than "
        f"leapfrog's (Figure 2). At h = 0.05 yr its energy error is {sci('8.3', '−7')}, "
        f"against {sci('3.0', '−4')} for Yoshida-4 and {sci('3.3', '−4')} for Yoshida-6. "
        f"Over 2000 years at h = 0.01 yr the error stays bounded at {sci('3.1', '−8')}, and "
        f"angular momentum is conserved to {sci(3, '−14')}. With compiled kernels, a "
        "Wisdom–Holman step costs about 1.6 Yoshida-4 steps, which makes it two to three times "
        "cheaper at moderate accuracy. In pure NumPy the iterative Kepler solve made each "
        "step seven times as costly as a leapfrog step and hid this advantage."))
    s.append(FIG("e6_wisdom_holman.png", "Solar system (Sun + 6 planets). Left: maximum energy "
                 "error over 20 years versus step size. Centre: error versus wall time. "
                 "Right: 2000-year runs; both symplectic methods remain bounded."))

    s.append(P("3.3 Adaptive stepping and close encounters", "h2"))
    s.append(P(
        "On an e = 0.9 orbit with η = 0.05 (Figure 3), a fixed step with the same number of "
        "steps destroys the orbit at pericentre (energy error 4.98). Naive adaptive stepping "
        "grows its error from 0.022 to 0.190 over 200 orbits. The time-symmetric scheme stays "
        "flat at 0.00493, at the cost of 8.5 times more force evaluations for the fixed-point "
        "iteration."))
    s.append(FIG("e7_adaptive_kepler.png", "Kepler orbit with e = 0.9. Left: energy error for "
                 "fixed, naive adaptive and time-symmetric adaptive leapfrog. Right: adaptive "
                 "step size over the first three orbits.", width=6.0))
    s.append(P(
        "Burrau's Pythagorean problem [3] (masses 3, 4 and 5 at rest on a 3-4-5 triangle) "
        "contains extremely close approaches. Our adaptive step ranges from 0.05 down to "
        f"{sci(6, '−8')} (Figure 4). Time-symmetric adaptive Yoshida-6 with η = 0.03 holds the "
        f"energy error to {sci(6, '−7')} until t = 100, in 34,668 steps and 0.9 s of "
        "compiled run time. The outcome matches Szebehely and Peters [11]: bodies 4 and 5 form "
        "a bound binary and the lightest body escapes. The same outcome is obtained at "
        f"η = 0.015 (energy error {sci(9, '−9')}). A fixed step of 10<super>−3</super> fails "
        "at the first close encounter near t = 2, with an energy error of 2200%."))
    s.append(FIG("e8_pythagorean.png", "Pythagorean three-body problem. Top: trajectories with "
                 "adaptive Yoshida-6 (left) and fixed-step Yoshida-4 (right). Bottom: energy "
                 "error and adaptive step size; each dip marks a close encounter.", width=5.6))

    s.append(P("3.4 Stability map of the figure-eight neighbourhood", "h2"))
    s.append(P(
        "We perturb the velocity of one body in the figure-eight choreography [4] by "
        "(δv<sub>x</sub>, δv<sub>y</sub>) while keeping total momentum zero. We then "
        "integrate a 61 × 61 grid over ±0.3 and a second grid over ±0.03, each for 30 periods "
        "(Figure 5)."))
    s.append(P(
        "<b>Fixed-step radius crossings.</b> A fixed-step map (h = T/300) reports that 89% of the "
        "wide grid disrupts, and its classification agrees to 99.3% when h is halved, so by "
        "the usual convergence check it looks trustworthy. However, the median relative energy "
        "error at the moment of the reported escapes is about 30. Re-integrating sampled "
        "orbits in the ±0.03 region adaptively kept them within the radius threshold. "
        "The adaptive disruption fraction was 41%. Reliable adaptive reruns stayed inside "
        "the radius for 48% of all fixed-step crossings. The fixed-step map recovered the "
        "regular island. Close encounters contributed to classification disagreement."))
    s.append(TABLE([["Classification (±0.3, 3,721 orbits)", "Fixed step T/300", "Adaptive"],
                    ["disrupted within 30 periods", "89%", "41%"],
                    ["chaotic, bound", "not resolved", "43%"],
                    ["regular, bound", "11%", "10%"],
                    ["unreliable (|ΔE/E| &gt; 10<super>−3</super>)", "not detected", "6%"]],
                   [2.6, 1.6, 1.4],
                   "<b>Table 1.</b> Outcome classification of the wide stability map."))
    s.append(P(
        "In the ±0.03 neighbourhood, only 1 of 3,721 orbits disrupts within 30 periods. 31% "
        "are regular, forming a narrow band through the exact choreography, and 67% are "
        "chaotic but remain bound."))
    s.append(FIG("e10_chaos_map.png", "Stability of the figure-eight neighbourhood. Top left: "
                 "fixed-step classification. Top right: adaptive classification of the same "
                 "grid. Bottom: Lyapunov exponent of bound orbits on the wide (±0.3) and zoomed "
                 "(±0.03) grids; grey cells are disrupted or unreliable.", width=6.0))

    s.append(P("3.5 Mercury's perihelion and general relativity", "h2"))
    s.append(P(
        "We integrate Mercury with the Wisdom–Holman map for 1000 years at h = 0.001 yr and fit "
        "the rotation rate of its Laplace–Runge–Lenz vector (Figure 6). For the Sun and "
        "Mercury alone, the Newtonian run does not precess (rate below 10<super>−7</super> "
        "arcseconds per century). With the relativistic term, the measured advance is "
        "43.00983 arcseconds per century, against 43.00983 from Einstein's formula for the "
        "model's orbital elements. Halving the step twice changes the rate by less than 0.01 "
        "arcseconds per century."))
    s.append(P(
        "Adding the planets one at a time gives the Newtonian contributions in Table 2. They "
        "agree with first-order Laplace–Lagrange secular theory [21] evaluated for the same "
        "masses and semi-major axes to between 0.6% (Jupiter) and 4% (Venus), with Mars at "
        "10% of a 2.4-arcsecond effect. The largest residual, for Venus, the nearest "
        "perturber, is consistent with terms of higher order in Mercury's eccentricity "
        "(e = 0.21), which first-order theory omits. All six planets together give 565.2 "
        "arcseconds per century, and the relativistic term adds 43.009 in the full system, "
        "as it does for Mercury alone. Our planetary totals lie 3–8% above Clemence's values "
        "for the real solar system [18], as expected for a coplanar test model with rounded "
        "elements, arbitrary perihelion directions and no Moon."))
    s.append(TABLE([["Perturber", "N-body (this model)", "Laplace–Lagrange (this model)",
                     "Clemence 1947"],
                    ["Venus", "299.2", "286.7", "277.9"],
                    ["Earth", "94.4", "95.4", "90.0"],
                    ["Mars", "2.18", "2.42", "2.54"],
                    ["Jupiter", "161.2", "160.3", "153.6"],
                    ["Saturn", "7.51", "7.73", "7.30"],
                    ["General relativity", "43.0098", "43.0098 (Einstein)", "43.03"]],
                   [1.5, 1.5, 2.1, 1.3],
                   "<b>Table 2.</b> Contributions to the advance of Mercury's perihelion, in "
                   "arcseconds per century."))
    s.append(FIG("e11_mercury_gr.png", "Mercury's perihelion. Left: rotation of the "
                 "perihelion over 1000 years for Newtonian and relativistic two-body and "
                 "full-system runs. Right: contribution of each perturber in this model, in "
                 "secular theory for the same model, and in Clemence's analysis of the real "
                 "solar system (log scale).", width=6.2))

    s.append(P("3.6 Tree code and performance", "h2"))
    s.append(P(
        "On a softened Plummer sphere [14], the Barnes–Hut median relative force error is "
        f"{sci('1.6', '−4')}, {sci('2.0', '−3')} and {sci('1.4', '−2')} for θ = 0.2, 0.5 and "
        "1.0. With compiled kernels on eight threads, cost scales as N<super>1.30</super> "
        "against N<super>1.91</super> for direct summation, fitted over N = 1,024 to 131,072. "
        "At N = 131,072 the tree performs 63 times fewer interactions and runs ten times "
        "faster (2.0 s against 20.6 s). The crossover lies near N ≈ 2,000. In NumPy it lay "
        "near 6,000 with only a 1.9-fold gain at N = 16,384, because gather and scatter "
        "overhead hid most of the algorithmic saving."))
    s.append(FIG("e9_barnes_hut.png", "Barnes–Hut tree. Left: force error versus opening "
                 "angle. Right: time per force evaluation versus N (compiled kernels).",
                 width=6.0))
    s.append(TABLE([["Workload", "NumPy", "Numba", "Speed-up"],
                    ["Wisdom–Holman, solar system, 20 yr", "6.0 s", "0.042 s", "142×"],
                    ["Pythagorean, adaptive Yoshida-6, t = 100", "74 s", "0.92 s", "80×"],
                    ["Barnes–Hut, θ = 0.5, N = 16,384", "7.8 s", "0.12 s", "65×"],
                    ["Yoshida-4, solar system, 10<super>4</super> steps", "1.5 s", "0.026 s",
                     "58×"],
                    ["Direct gravity, N = 4,096", "0.90 s", "0.032 s", "28×"],
                    ["Chaos map, adaptive, 15<super>2</super> orbits", "23 s", "3.5 s", "6.7×"],
                    ["Chaos map, fixed step, 15<super>2</super> orbits", "5.0 s", "0.98 s",
                     "5.1×"]],
                   [3.1, 0.9, 0.9, 0.9],
                   "<b>Table 3.</b> NumPy reference against verified Numba kernels (Python 3.14, "
                   "NumPy 2.4, Numba 0.68, 8 threads, compile time excluded)."))
    s.append(P(
        "Speed-ups are largest where the NumPy code paid interpreter overhead on every step of "
        "a small system, and smallest for the ensembles, whose NumPy version was already "
        "vectorised across thousands of systems."))

    # 4 -----------------------------------------------------------------
    s.append(P("4. Discussion", "h1"))
    s.append(P(
        "The answer to our opening question depends on the regime. For smooth, long-lived "
        "orbits, <b>structure beats order</b>: a second-order symplectic method outlasts RK4, "
        "and a method built around the problem's own structure (Wisdom–Holman) beats generic "
        "high-order compositions by orders of magnitude at practical step sizes. For strongly "
        "interacting systems, <b>close-encounter handling dominates</b>: no fixed step, of any "
        "order, survives the Pythagorean problem, and adaptivity must itself be time-symmetric "
        "to avoid reintroducing drift. Structure also pays off for small physical effects: "
        "because the Wisdom–Holman map integrates the Kepler motion exactly, a perturbation "
        "about seven orders of magnitude weaker than solar gravity, the relativistic term, is "
        "recovered to seven significant figures with about 240 steps per orbit."))
    s.append(P(
        "The stability-map result generalises beyond this problem. Step-halving agreement is "
        "a necessary but not sufficient test of convergence: two runs can agree because both "
        "fail at the same encounter. Measuring a conserved quantity at the time of the event "
        "being classified, rather than only at the end of the run, exposed the failure "
        "immediately. We recommend this check for any ensemble study that classifies outcomes "
        "such as escape, collision or instability."))
    s.append(P(
        "Finally, implementation overhead can invert algorithmic conclusions. Before "
        "compilation, Wisdom–Holman looked expensive and Barnes–Hut only marginally useful; "
        "after verified compilation, both show their expected advantages. Benchmarks of "
        "algorithms in interpreted languages should be read with that caveat in mind."))

    s.append(P("5. Limitations", "h1"))
    for t in [
        "Close encounters are resolved by small steps rather than regularisation "
        "(e.g. Kustaanheimo–Stiefel); about 6% of the wide stability map remains unreliable.",
        "The tree code uses monopole moments only; quadrupole terms would permit larger θ.",
        "No symplectic corrector is applied to the Wisdom–Holman map.",
        "Only the dominant post-Newtonian term of the central mass is included; planet–planet "
        "relativistic terms, frame dragging and solar oblateness are neglected.",
        "The solar-system model is a coplanar test configuration with planets started at "
        "perihelion, not an ephemeris, and is not suitable for astronomical prediction.",
        "Timings are from one 8-thread desktop CPU and will differ on other hardware."]:
        s.append(B(t))

    s.append(P("6. Conclusion", "h1"))
    s.append(P(
        "Symplectica provides a compact, tested and reproducible reference for the core "
        "techniques of gravitational N-body integration. Its experiments confirm the classical "
        "case for geometric integration, quantify the payoff of the Wisdom–Holman splitting "
        "and of time-symmetric adaptivity, reproduce the relativistic advance of Mercury's "
        "perihelion, and identify a concrete failure mode of fixed-step stability maps, "
        "together with a simple diagnostic that catches it."))

    validation_log = RES / "validation_orbits.json"
    if validation_log.exists():
        data = json.loads(validation_log.read_text(encoding="utf-8"))
        results = {row["case"]: row for row in data["results"]}
        coarse = results["pythagorean_coarse"]["metrics"]
        refined = results["pythagorean_refined"]["metrics"]
        dx, dv = data["metadata"]["analytical_reference_max_difference"]
        ias15_note = (
            "REBOUND IAS15 provided a second numerical comparison. "
            if data["metadata"]["rebound"] else ""
        )
        s.append(P("7. Independent Newtonian validation", "h1"))
        s.append(P(
            "A standalone pair force was integrated by SciPy DOP853, with tighter "
            "tolerances until changes in positions and velocities fell below one "
            "tenth of the declared limits. "
            f"{ias15_note}A barycentric eccentric Kepler solution computed from the "
            f"eccentric anomaly differed from DOP853 by at most {dx:.2g} in position "
            f"and {dv:.2g} in velocity over 0.37 periods, in the stated simulation units. "
            "Each method's observed order in Figure 8 uses the analytic solution."))
        s.append(P(
            "In the Pythagorean problem through t = 2, the maximum Yoshida-6 velocity "
            f"error decreased from {coarse['velocity']:.2g} with 8,000 steps to "
            f"{refined['velocity']:.2g} with 64,000 steps. Only the refined run met "
            "the preset position, velocity and conservation limits. A coarse Euler "
            "integration of a circular binary crossed a barycentric radius of 1.05 "
            "at the recorded samples, while the references stayed inside. This "
            "controlled example quantifies a spurious crossing. The original E10 "
            "fractions compare classifiers and remain specific to that experiment. "
            "Finite-window radius crossings can miss between-sample events and "
            "require additional orbital evidence to establish escape."))
        s.append(FIG(
            "validation_orbits.png",
            "Maximum barycentric position errors at all sampled times.",
            width=4.8,
        ))
    s.append(P("Code and data availability", "h1"))
    s.append(P(
        f"All code, experiment scripts, figures and raw result summaries are in the repository "
        f"{REPO} under the MIT license. Running <font face='Mono'>python "
        "experiments/run_experiments.py</font>, <font face='Mono'>advanced_experiments.py</font> "
        "and <font face='Mono'>benchmark_jit.py</font> regenerates every number and figure in "
        "the original study. Run <font face='Mono'>python experiments/validate_orbits.py "
        "--ias15</font> to regenerate the independent validation section. "
        "See reports/UPGRADE_REPORT.md for dependency versions and run details."))
    s.append(P("Acknowledgements", "h1"))
    s.append(P(
        "The software and this manuscript were developed with the assistance of Claude "
        "(Anthropic), an AI model, used for code generation, testing and drafting. All results "
        "were produced by the code in the repository and checked against analytic solutions, "
        "conservation laws and published results."))

    s.append(P("References", "h1"))
    refs = [
        "Barnes, J., &amp; Hut, P. (1986). A hierarchical O(N log N) force-calculation "
        "algorithm. <i>Nature</i>, 324, 446–449.",
        "Benettin, G., Galgani, L., Giorgilli, A., &amp; Strelcyn, J.-M. (1980). Lyapunov "
        "characteristic exponents for smooth dynamical systems and for Hamiltonian systems. "
        "<i>Meccanica</i>, 15, 9–20.",
        "Burrau, C. (1913). Numerische Berechnung eines Spezialfalles des Dreikörperproblems. "
        "<i>Astronomische Nachrichten</i>, 195, 113.",
        "Chenciner, A., &amp; Montgomery, R. (2000). A remarkable periodic solution of the "
        "three-body problem in the case of equal masses. <i>Annals of Mathematics</i>, 152, "
        "881–901.",
        "Conway, B. A. (1986). An improved algorithm due to Laguerre for the solution of "
        "Kepler's equation. <i>Celestial Mechanics</i>, 39, 199–211.",
        "Curtis, H. D. <i>Orbital Mechanics for Engineering Students</i>. Elsevier.",
        "Duncan, M. J., Levison, H. F., &amp; Lee, M. H. (1998). A multiple time step "
        "symplectic algorithm for integrating close encounters. <i>The Astronomical "
        "Journal</i>, 116, 2067.",
        "Hairer, E., Lubich, C., &amp; Wanner, G. (2006). <i>Geometric Numerical "
        "Integration</i> (2nd ed.). Springer.",
        "Hut, P., Makino, J., &amp; McMillan, S. (1995). Building a better leapfrog. "
        "<i>The Astrophysical Journal</i>, 443, L93.",
        "Lam, S. K., Pitrou, A., &amp; Seibert, S. (2015). Numba: a LLVM-based Python JIT "
        "compiler. <i>Proc. LLVM Compiler Infrastructure in HPC</i>, 1–6.",
        "Szebehely, V., &amp; Peters, C. F. (1967). Complete solution of a general problem of "
        "three bodies. <i>The Astronomical Journal</i>, 72, 876.",
        "Wisdom, J., &amp; Holman, M. (1991). Symplectic maps for the N-body problem. "
        "<i>The Astronomical Journal</i>, 102, 1528.",
        "Yoshida, H. (1990). Construction of higher order symplectic integrators. "
        "<i>Physics Letters A</i>, 150, 262–268.",
        "Aarseth, S. J., Hénon, M., &amp; Wielen, R. (1974). A comparison of numerical methods "
        "for the study of star cluster dynamics. <i>Astronomy &amp; Astrophysics</i>, 37, 183.",
        "Suzuki, M. (1990). Fractal decomposition of exponential operators with applications "
        "to many-body theories and Monte Carlo simulations. <i>Physics Letters A</i>, 146, 319.",
        "Rein, H., &amp; Tamayo, D. (2015). WHFast: a fast and unbiased implementation of a "
        "symplectic Wisdom–Holman integrator. <i>MNRAS</i>, 452, 376.",
        "Harris, C. R., et al. (2020). Array programming with NumPy. <i>Nature</i>, 585, "
        "357–362.",
        "Clemence, G. M. (1947). The relativity effect in planetary motions. <i>Reviews of "
        "Modern Physics</i>, 19, 361–364.",
        "Einstein, A. (1915). Erklärung der Perihelbewegung des Merkur aus der allgemeinen "
        "Relativitätstheorie. <i>Sitzungsberichte der Preussischen Akademie der "
        "Wissenschaften</i>, 831–839.",
        "Weinberg, S. (1972). <i>Gravitation and Cosmology</i>. Wiley.",
        "Murray, C. D., &amp; Dermott, S. F. (1999). <i>Solar System Dynamics</i>. Cambridge "
        "University Press.",
    ]
    refs.extend([
        "SciPy developers. DOP853 solver documentation. "
        "docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html.",
        "Rein, H., &amp; Spiegel, D. S. (2015). IAS15: a fast, adaptive, high-order "
        "integrator for gravitational dynamics, accurate to machine precision over "
        "a billion orbits. <i>MNRAS</i>, 446, 1424–1437.",
    ])
    for i, r in enumerate(refs, 1):
        s.append(P(f"[{i}] {r}", "ref"))
    return s


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(0.9 * inch, 10.55 * inch, "Symplectica — integrators for N-body "
                          "simulation")
    canvas.drawRightString(7.6 * inch, 0.55 * inch, str(doc.page))
    canvas.restoreState()


def main():
    os.chdir(ROOT)
    rl_config.useA85 = 0
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.95 * inch,
                            rightMargin=0.95 * inch, topMargin=0.85 * inch,
                            bottomMargin=0.85 * inch, title="Structure, Order, and Close "
                            "Encounters: An Empirical Study of Integrators for Gravitational "
                            "N-Body Simulation", author=AUTHOR, subject="N-body integration",
                            creator="Symplectica paper/build_paper.py")
    doc.build(story(), onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

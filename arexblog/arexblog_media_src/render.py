"""AREX summary video, in the visual style of the FreeFM / ReCouple blog summary videos.
Usage: python render.py [--preview t1,t2,...] [--out file.mp4]
Needs the companion notebook run (/home/claude/fig2/run: net.pt, fig2_artifacts.pkl) and the gallery tiles."""
import argparse, hashlib, math, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
from matplotlib.font_manager import FontProperties
from matplotlib.collections import LineCollection
from PIL import Image
import torch, pickle

W, H, FPS = 1280, 720, 30
BG, AX = "#1b1d20", "#1b1d20"
TEXT, HEAD, MUTED, FAINT = "#d0d4d8", "#eef0f2", "#9ba2a8", "#6f767d"
CYAN, ORANGE, NOISE = "#6ec6e2", "#f4a261", "#8a929a"
BLOCK_COLORS = ["#6ec6e2", "#f4a261", "#9ad18b", "#c9a0dc", "#e9d27a", "#e88b8b"]

FD = "/home/claude/media/fonts/"
F_SERIF = lambda w=600: FontProperties(fname=FD + f"source-serif-4-latin-{w}-normal.ttf")
F_SANS = lambda w=400: FontProperties(fname=FD + f"inter-latin-{w}-normal.ttf")

# ---------------------------------------------------------------- LaTeX equations as RGBA images
TEXDIR = "/home/claude/video/tex/cache"
os.makedirs(TEXDIR, exist_ok=True)
_EQ = {}


def eq(latex, dpi=200, color=TEXT):
    key = (latex, dpi, color)
    if key in _EQ:
        return _EQ[key]
    h = hashlib.md5(f"{latex}|{dpi}".encode()).hexdigest()[:12]
    png = f"{TEXDIR}/{h}-1.png"
    if not os.path.exists(png):
        tex = (r"\documentclass[border=1pt]{standalone}\usepackage{amsmath,amssymb,xcolor}"
               r"\pagecolor{black}\color{white}\begin{document}$\displaystyle " + latex + r"$\end{document}")
        open(f"{TEXDIR}/{h}.tex", "w").write(tex)
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{h}.tex"], cwd=TEXDIR, capture_output=True)
        if r.returncode:
            raise RuntimeError(f"LaTeX failed for {latex}\n" + r.stdout.decode()[-800:])
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), f"{h}.pdf", h], cwd=TEXDIR, check=True)
    g = np.asarray(Image.open(png).convert("L"), dtype=np.float32) / 255.0
    g = g.copy(); g[:3, :] = 0; g[-3:, :] = 0; g[:, :3] = 0; g[:, -3:] = 0      # drop the page-edge line
    rgb = np.array(matplotlib.colors.to_rgb(color), dtype=np.float32)
    img = np.empty(g.shape + (4,), np.float32)
    img[..., :3] = rgb
    img[..., 3] = g
    _EQ[key] = img
    return img


# ---------------------------------------------------------------- helpers
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def window(t, a, b, fade=0.4):
    """1 inside [a, b], fading in/out over `fade` seconds."""
    return min(ramp(t, a, a + fade), 1.0 - ramp(t, b - fade, b))


def text(fig, x, y, s, size, fp, color=TEXT, alpha=1.0, ha="left", va="top"):
    if alpha <= 0.005:
        return
    fig.text(x / W, 1 - y / H, s, fontproperties=fp, fontsize=size * 72 / 100, color=color, alpha=alpha, ha=ha, va=va)


def put_eq(fig, img, x, y, alpha=1.0, ha="left"):
    """Place an equation image with its top-left (or top-centre) at pixel (x, y) from the top."""
    if alpha <= 0.005:
        return
    im = img.copy()
    im[..., 3] *= alpha
    h, w = im.shape[:2]
    x0 = x - (w / 2 if ha == "center" else 0)
    fig.figimage(im, xo=int(x0), yo=int(H - y - h), origin="upper", zorder=5)


def caption(fig, t, items):
    for (a, b, s) in items:
        al = window(t, a, b, 0.35)
        text(fig, W / 2, 668, s, 25, F_SANS(400), TEXT, al, ha="center", va="center")


def chip(fig, x, y, w, h, alpha):
    if alpha <= 0.005:
        return
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(matplotlib.patches.FancyBboxPatch((0.003, 0.02), 0.994, 0.96, boxstyle="round,pad=0,rounding_size=0.08",
                 transform=ax.transAxes, facecolor="#202327", edgecolor="#353a40", lw=1, alpha=alpha))


def panel(fig, x, y, w, h, lim):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_facecolor(AX)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    return ax



# ---------------------------------------------------------------- data and models
sys.path.insert(0, "/home/claude/video")
import moons_model as MM
A = pickle.load(open("/home/claude/fig2/run/fig2_artifacts.pkl", "rb"))
m1 = torch.tensor(A["m1"]); Sig1 = torch.tensor(A["Sig1"])
X0E = torch.tensor(A["X0_EVAL"]); REF = A["ref_eval"]; S4 = A["S4"]
v_u = MM.field(None)
# AREX machinery of the notebook (class Affine, weight, ...), executed from its own cell
import json as _json
_nb = _json.load(open("/home/claude/arexblog/AREX_Figure2_minimal.ipynb"))
_ns = {"torch": torch, "math": math, "np": np, "DEV": "cpu", "grid": MM.grid, "m1": m1, "Sig1": Sig1}
_cell = next("".join(c["source"]) for c in _nb["cells"] if c["cell_type"] == "code" and "class Affine" in "".join(c["source"]))
exec(_cell.split("# closed-form weights")[0], _ns)
Affine, weight = _ns["Affine"], _ns["weight"]


@torch.no_grad()
def euler_states(x0, N):
    ts = MM.grid(N); x = x0.clone(); out = [x.numpy().copy()]
    for i in range(N):
        x = x + (ts[i + 1] - ts[i]) * v_u(ts[i], x); out.append(x.numpy().copy())
    return np.stack(out)


@torch.no_grad()
def arex_states(x0, N, rho):
    """AREX-AB2, flat kernel: the notebook's arex(), recording the state after every step."""
    aff = Affine(m1, Sig1); ts = MM.grid(N); us = [ts[i] + rho * (ts[i + 1] - ts[i]) for i in range(N)]
    W0 = [weight(aff, ts[i], ts[i + 1], None, None, us[i]) for i in range(N)]
    W1 = [weight(aff, ts[i], ts[i + 1], lambda u, c=us[i]: u - c, None, us[i]) for i in range(N)]
    ze = aff.to_basis(x0, ts[0]); hist = []; out = [x0.numpy().copy()]
    for i in range(N):
        s, t, u = ts[i], ts[i + 1], us[i]
        zu = aff.F(u, s) * ze; xu = aff.from_basis(zu, u)
        ru = (v_u(u, xu) - aff.vG(u, xu)) @ aff.Q
        step = aff.F(t, s) * ze + W0[i] * ru
        if hist:
            u1, r1 = hist[-1]; step = step + W1[i] * (ru - r1) / (u - u1)
        ze = step; hist = [(u, ru)]
        out.append(aff.from_basis(ze, t).numpy().copy())
    return np.stack(out)


RHO4 = S4["AREX"][1]["rho"]
EU4 = euler_states(X0E, 4)
AR4 = arex_states(X0E, 4, RHO4)
assert np.abs(AR4[-1] - S4["AREX"][0]).max() < 1e-4, "stepwise AREX differs from the notebook's"
EU100 = euler_states(X0E, 100)
rng = np.random.default_rng(5)
TRAIL = rng.choice(len(X0E), 40, replace=False)
LIMM = ((-7.6, 7.6), (-4.3, 4.3))

# affine flow of the moment-matched Gaussian
lamv, Qv = np.linalg.eigh(A["Sig1"].astype(np.float64)); m1n = A["m1"].astype(np.float64)
def aff_exact(x0, t):
    z = x0 @ Qv
    return t * m1n + (z * np.sqrt((1 - t) ** 2 + t * t * lamv)[None]) @ Qv.T
AFF_X0 = rng.standard_normal((2200, 2))
cen = np.where(np.linalg.norm(AFF_X0, axis=1) < 1.8)[0]; AFF_TR = rng.choice(cen, 30, replace=False)
AFF_TS = np.linspace(0, 1, 121)
AFF_PATH = np.stack([aff_exact(AFF_X0, t) for t in AFF_TS])          # (121, n, 2)

# SANA tiles from the paper's figures
GAL = "/home/claude/arexblog/gallery/"
def tile(path, size=158):
    im = Image.open(GAL + path).convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], -1)
TILE_ROWS = [("guilin", "“The landscape of Guilin in China …”"),
             ("steampunk", "“Steampunk aesthetic, computer that uses a steam engine …”"),
             ("aurora", "“comic-style nature scene overlooking a lake …”")]
TILE_COLS = [("DPM-Solver++", "dpm-solverpp"), ("DPM-Solver-v3", "dpm-solver-v3"), ("AREX-C", "arex-c")]
TILES = {(r, c): tile(f"{r}/{slug}_nfe4.jpg") for r, _ in TILE_ROWS for c, slug in TILE_COLS}

# ---------------------------------------------------------------- scenes
SCENES = []


def scene(a, b):
    def deco(f):
        SCENES.append((a, b, f)); return f
    return deco


@scene(0.0, 5.0)
def s_title(fig, t):
    al = window(t, 0.0, 5.0, 0.7)
    text(fig, 90, 245, "AREX", 76, F_SERIF(700), HEAD, al)
    text(fig, 92, 345, "Affine–residual exponential integrator", 23, F_SANS(400), TEXT, al)
    text(fig, 92, 378, "for few-step flow matching", 23, F_SANS(400), TEXT, al)
    text(fig, 92, 440, "arXiv:2610.03483", 15, F_SANS(400), MUTED, al)
    ax = panel(fig, 600, 120, 640, 460, LIMM)
    k = int(len(REF) * ramp(t, 0.3, 3.0))
    ax.scatter(REF[:k, 0], REF[:k, 1], s=3.0, c=CYAN, alpha=0.7 * al, linewidths=0)


@scene(5.0, 14.0)
def s_problem(fig, t):
    al = window(t, 5.0, 14.0, 0.5)
    ax = panel(fig, 150, 40, 980, 580, LIMM)
    ax.scatter(REF[:, 0], REF[:, 1], s=1.6, c=CYAN, alpha=0.10 * al, linewidths=0)
    if t < 9.4:                                     # the model's flow, 100 Euler steps
        u = ramp(t, 5.6, 9.0) * 100
        i0 = int(np.floor(u)); fr = u - i0; i1 = min(i0 + 1, 100)
        P = (1 - fr) * EU100[i0] + fr * EU100[i1]
        a2 = al * (1 - ramp(t, 9.05, 9.4))
        segs = [np.vstack([EU100[: i0 + 1, j], P[j][None]]) for j in TRAIL]
        ax.add_collection(LineCollection(segs, colors=CYAN, linewidths=0.9, alpha=0.55 * a2))
        ax.scatter(P[:, 0], P[:, 1], s=3.0, c=CYAN, alpha=0.75 * a2, linewidths=0)
        chip(fig, 70, 34, 290, 40, a2); text(fig, 86, 54, "Trained model · 100 Euler steps", 16, F_SANS(500), TEXT, a2, va="center")
    else:                                           # 4 Euler steps
        a2 = al * ramp(t, 9.4, 9.8)
        u = ramp(t, 9.8, 12.2) * 4
        i0 = min(int(np.floor(u)), 3); fr = u - i0
        P = (1 - ease(fr)) * EU4[i0] + ease(fr) * EU4[i0 + 1] if u < 4 else EU4[4]
        segs = [np.vstack([EU4[: i0 + 1, j], P[j][None]]) for j in TRAIL]
        ax.add_collection(LineCollection(segs, colors=ORANGE, linewidths=1.0, alpha=0.7 * a2))
        ax.scatter(P[:, 0], P[:, 1], s=3.0, c=CYAN, alpha=0.75 * a2, linewidths=0)
        chip(fig, 70, 34, 240, 40, a2); text(fig, 86, 54, "Same model · 4 Euler steps", 16, F_SANS(500), TEXT, a2, va="center")
    caption(fig, t, [(5.3, 9.3, "A flow matching model turns noise into data along curved paths."),
                     (9.6, 13.8, "With four Euler steps, the two moons smear into each other.")])


@scene(14.0, 23.0)
def s_affine(fig, t):
    al = window(t, 14.0, 23.0, 0.5)
    ax = panel(fig, 60, 60, 760, 560, ((-8.2, 8.2), (-6.0, 6.0)))
    u = ramp(t, 15.4, 19.6)
    k = int(round(u * (len(AFF_TS) - 1)))
    P = AFF_PATH[k]
    ax.add_collection(LineCollection(np.transpose(AFF_PATH[: k + 1, AFF_TR], (1, 0, 2)) if k > 0 else [],
                                     colors=CYAN, linewidths=1.0, alpha=0.6 * al))
    ax.scatter(P[:, 0], P[:, 1], s=2.4, c=CYAN if u > 0.5 else NOISE, alpha=0.6 * al, linewidths=0)
    a_ax = al * ramp(t, 19.8, 20.3)
    for j in range(2):
        d = Qv[:, j] * 1.9 * np.sqrt(lamv[j])
        if a_ax > 0.005:
            ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.0, alpha=a_ax, mutation_scale=15))
            ax.text(*(d * 1.16), rf"$\lambda = {lamv[j]:.1f}$", color=ORANGE, alpha=a_ax, fontsize=17, ha="center", va="center")
    text(fig, 860, 90, "MOMENT-MATCHED AFFINE FLOW", 17, F_SANS(600), ORANGE, al)
    a1 = al * ramp(t, 14.4, 14.9)
    text(fig, 860, 130, "Keep only the mean and covariance", 19, F_SANS(400), MUTED, a1)
    put_eq(fig, eq(r"m_1,\qquad \Sigma_1=Q\Lambda Q^\top", 200), 860, 165, a1)
    a2 = al * ramp(t, 16.0, 16.5)
    text(fig, 860, 245, "The flow is affine,", 19, F_SANS(400), MUTED, a2)
    put_eq(fig, eq(r"v_G(t,x)=m_1+K_t\,(x-tm_1)", 200), 860, 280, a2)
    a3 = al * ramp(t, 18.0, 18.5)
    text(fig, 860, 360, "and solved exactly:", 19, F_SANS(400), MUTED, a3)
    put_eq(fig, eq(r"F(t,s)=Q\,\mathrm{diag}\!\Big(\frac{\sigma_j(t)}{\sigma_j(s)}\Big)Q^\top", 200), 860, 395, a3)
    put_eq(fig, eq(r"\sigma_j(t)^2=(1-t)^2+t^2\lambda_j", 200), 860, 490, a3)
    caption(fig, t, [(14.3, 18.0, "Keep only the data's mean and covariance: the flow becomes affine."),
                     (18.0, 22.7, "Each principal direction stretches by its own factor, in closed form.")])


@scene(23.0, 32.0)
def s_theorem(fig, t):
    al = window(t, 23.0, 32.0, 0.5)
    text(fig, 90, 54, "THEOREM", 17, F_SANS(600), ORANGE, al)
    text(fig, 1190, 54, "arXiv:2610.03483, Propositions 1 and 2", 15, F_SANS(400), MUTED, al, ha="right")
    text(fig, 90, 84, "The best affine part, and what it leaves out", 36, F_SERIF(600), HEAD, al)
    a1 = al * ramp(t, 23.5, 24.1)
    text(fig, 90, 160, "For every t < 1, the Gaussian field is the L² projection of the true field onto affine fields:", 19, F_SANS(400), MUTED, a1)
    put_eq(fig, eq(r"\|v^\star-\tilde v\|^2_{L^2(p_t)}=\|v^\star-v_G\|^2_{L^2(p_t)}+\|v_G-\tilde v\|^2_{L^2(p_t)}"
                   r"\qquad\text{for every affine }\tilde v", 215), 90, 192, a1)
    a2 = al * ramp(t, 26.6, 27.2)
    text(fig, 90, 278, "The residual is a scaled non-Gaussian score correction,", 19, F_SANS(400), MUTED, a2)
    put_eq(fig, eq(r"v^\star-v_G=\frac{1-t}{t}\Big(\nabla\log p_t-\nabla\log g_t\Big),\qquad"
                   r"\|v^\star-v_G\|^2_{L^2(p_t)}=\Big(\frac{1-t}{t}\Big)^2 I(p_t\,|\,g_t)", 215), 90, 310, a2)
    a3 = al * ramp(t, 28.6, 29.2)
    text(fig, 90, 420, "and it vanishes if and only if the data are Gaussian.", 19, F_SANS(400), MUTED, a3)
    caption(fig, t, [(23.5, 27.0, "Among all affine fields, the moment-matched one is closest to the true flow,"),
                     (27.0, 31.7, "so what is left over is exactly the non-Gaussian part of the data.")])


STEPS = ["Move to the node with the exact affine flow",
         "One network evaluation: the residual $r=v_\\theta-v_G$",
         "Adams–Bashforth on the residual, precomputed weights",
         "Exact transport + residual correction"]


@scene(32.0, 42.0)
def s_step(fig, t):
    al = window(t, 32.0, 42.0, 0.5)
    text(fig, 90, 54, "AREX", 17, F_SANS(600), ORANGE, al)
    text(fig, 1190, 54, "arXiv:2610.03483, Algorithm 1", 15, F_SANS(400), MUTED, al, ha="right")
    text(fig, 90, 84, "Solve what can be solved; integrate the rest", 36, F_SERIF(600), HEAD, al)
    a1 = al * ramp(t, 32.4, 32.9)
    put_eq(fig, eq(r"x(t)=\underbrace{tm_1+F(t,s)\big(x(s)-sm_1\big)}_{\text{exact, no network call}}"
                   r"\;+\;\underbrace{\int_s^tF(t,\tau)\,r\big(\tau,x(\tau)\big)\,d\tau}_{\text{the only quadrature}}", 230), W / 2, 160, a1, ha="center")
    cur = 0 if t < 35.0 else 1 if t < 36.8 else 2 if t < 38.6 else 3
    for i, s in enumerate(STEPS):
        a = al * ramp(t, 34.0 + 0.15 * i, 34.4 + 0.15 * i)
        text(fig, 260, 330 + 50 * i, f"{i + 1}", 21, F_SANS(600), ORANGE if i == cur else FAINT, a)
        text(fig, 295, 330 + 50 * i, s, 21, F_SANS(500 if i == cur else 400), HEAD if i == cur else FAINT, a)
    a5 = al * ramp(t, 39.4, 39.9)
    text(fig, W / 2, 560, "one network evaluation per step  ·  0.3–1.5% overhead per step", 18, F_SANS(400), MUTED, a5, ha="center")
    caption(fig, t, [(32.4, 35.0, "Variation of constants separates the exact affine transport from the residual."),
                     (35.0, 38.6, "Each step: move to the node exactly, evaluate the network once, form the residual,"),
                     (38.6, 41.7, "and integrate only the residual, with weights computed once per grid.")])


@scene(42.0, 50.0)
def s_errors(fig, t):
    al = window(t, 42.0, 50.0, 0.5)
    text(fig, 90, 54, "WHAT THE SPLIT BUYS", 17, F_SANS(600), ORANGE, al)
    text(fig, 1190, 54, "arXiv:2610.03483, Section 3.2 and Proposition 7", 15, F_SANS(400), MUTED, al, ha="right")
    text(fig, 90, 84, "Leading local errors over one step of size h", 36, F_SERIF(600), HEAD, al)
    rows = [(42.5, "Euler", r"\tfrac{h^2}{2}\big[(K_t'+K_t^2)\,y+K_tR_\theta+D_fR_\theta\big]"),
            (43.8, "frozen exp. Euler", r"\tfrac{h^2}{2}\big[K_t'\,y+D_fR_\theta\big]"),
            (45.1, "AREX", r"\tfrac{h^2}{2}\,D_fR_\theta")]
    for i, (ta, name, latex) in enumerate(rows):
        a = al * ramp(t, ta, ta + 0.5)
        y0 = 170 + 82 * i
        text(fig, 90, y0 + 14, name, 24, F_SERIF(600), ORANGE if name == "AREX" else CYAN, a)
        put_eq(fig, eq(latex, 230), 400, y0, a)
    a4 = al * ramp(t, 46.6, 47.1)
    text(fig, 90, 440, "On the affine part alone, Euler's growth factor along direction j is off by", 19, F_SANS(400), MUTED, a4)
    put_eq(fig, eq(r"\log\frac{A_{E,j}}{\sqrt{\lambda_j}}=-\frac h2\Big[1+\frac{\pi}{4}\,\frac{1+\lambda_j}{\sqrt{\lambda_j}}\Big]+O(h^2),"
                   r"\qquad\text{AREX: exact}", 215), 90, 472, a4)
    caption(fig, t, [(42.4, 46.5, "Euler pays for the affine backbone; AREX removes every pure-backbone term."),
                     (46.5, 49.7, "What is left is how fast the residual changes along the path.")])


def step_pos(S, t, t0, t1):
    """Positions of a 4-step sampler at time t, animating the steps between t0 and t1."""
    u = ramp(t, t0, t1) * 4
    if u >= 4:
        return S[4], 4
    i0 = int(np.floor(u)); fr = ease(u - i0)
    return (1 - fr) * S[i0] + fr * S[i0 + 1], i0 + (1 if fr > 0.5 else 0)


W2_ROWS = ["Euler", "SharpEuler", "DPM-Solver++", "UniPC", "CAB", "DPM-Solver-v3", "AREX"]


@scene(50.0, 59.0)
def s_moons(fig, t):
    al = window(t, 50.0, 59.0, 0.5)
    nstep = 0
    for i, (name, S, col) in enumerate([("Euler", EU4, CYAN), ("AREX", AR4, ORANGE)]):
        x0 = 40 + i * 470
        text(fig, x0 + 220, 112, f"{name} · 4 steps", 20, F_SANS(600), col if name == "AREX" else TEXT, al, ha="center")
        ax = panel(fig, x0, 130, 440, 300, LIMM)
        ax.scatter(REF[:, 0], REF[:, 1], s=1.2, c=MUTED, alpha=0.10 * al, linewidths=0)
        P, nstep = step_pos(S, t, 50.6, 54.2)
        ax.scatter(P[:, 0], P[:, 1], s=2.4, c=col, alpha=0.8 * al, linewidths=0)
    chip(fig, W / 2 - 205, 34, 150, 44, al)
    text(fig, W / 2 - 130, 56, f"step {nstep} / 4", 19, F_SANS(600), HEAD, al, ha="center", va="center")
    a2 = al * ramp(t, 54.6, 55.1)
    text(fig, 990, 120, "$W_2$ to the model, NFE 4", 17, F_SANS(600), ORANGE, a2)
    for j, name in enumerate(W2_ROWS):
        a = al * ramp(t, 54.8 + 0.12 * j, 55.2 + 0.12 * j); w = S4[name][2]
        arex = name == "AREX"
        text(fig, 990, 160 + 38 * j, name, 18, F_SANS(600 if arex else 400), ORANGE if arex else TEXT, a)
        text(fig, 1215, 160 + 38 * j, f"{w:.3f}", 18, F_SANS(600 if arex else 400), ORANGE if arex else TEXT, a, ha="right")
    text(fig, 500, 455, "same trained network and noise · faint: the model's own 1000-step solution", 15, F_SANS(400), FAINT, al, ha="center")
    caption(fig, t, [(50.4, 54.5, "Same network, same noise, four evaluations each."),
                     (54.5, 58.7, "AREX keeps the moons apart; its error is the lowest of the seven samplers.")])


@scene(59.0, 66.0)
def s_sana(fig, t):
    al = window(t, 59.0, 66.0, 0.5)
    text(fig, 90, 54, "TEXT-TO-IMAGE, 4 STEPS", 17, F_SANS(600), ORANGE, al)
    text(fig, 1190, 54, "SANA-0.6B, MJHQ-30K prompts, w = 4.5 · samples from the paper", 15, F_SANS(400), MUTED, al, ha="right")
    x0s = [410, 584, 758]
    for c, (name, _) in enumerate(TILE_COLS):
        arex = name == "AREX-C"
        text(fig, x0s[c] + 79, 82, name, 18, F_SANS(600 if arex else 500), ORANGE if arex else TEXT, al, ha="center")
    for r, (pid, label) in enumerate(TILE_ROWS):
        y0 = 112 + 172 * r
        a_r = al * ramp(t, 59.4 + 0.45 * r, 59.9 + 0.45 * r)
        words = label.split(" "); half = (len(words) + 1) // 2
        text(fig, 388, y0 + 64, " ".join(words[:half]), 15, F_SANS(400), MUTED, a_r, ha="right", va="center")
        text(fig, 388, y0 + 88, " ".join(words[half:]), 15, F_SANS(400), MUTED, a_r, ha="right", va="center")
        for c, (name, _) in enumerate(TILE_COLS):
            put_eq(fig, TILES[(pid, name)], x0s[c], y0, a_r)
    a3 = al * ramp(t, 61.2, 61.7)
    text(fig, 1000, 250, "FID, MJHQ-30K, 4 steps", 17, F_SANS(600), ORANGE, a3)
    for j, (name, fid) in enumerate([("DPM-Solver++", "23.77"), ("DPM-Solver-v3", "10.82"), ("AREX-C", "8.29")]):
        arex = name == "AREX-C"
        text(fig, 1000, 290 + 36 * j, name, 18, F_SANS(600 if arex else 400), ORANGE if arex else TEXT, a3)
        text(fig, 1215, 290 + 36 * j, fid, 18, F_SANS(600 if arex else 400), ORANGE if arex else TEXT, a3, ha="right")
    caption(fig, t, [(59.3, 62.6, "AREX-C carries this to guided, conditional models."),
                     (62.6, 65.7, "Lowest FID of the training-free samplers compared, from 4 to 10 steps.")])


@scene(66.0, 72.0)
def s_end(fig, t):
    al = window(t, 66.0, 72.0, 0.8)
    text(fig, W / 2, 238, "AREX", 64, F_SERIF(700), HEAD, al, ha="center")
    text(fig, W / 2, 330, "Training-free   ·   One network evaluation per step   ·   Exact affine transport", 21,
         F_SANS(400), TEXT, al * ramp(t, 66.6, 67.2), ha="center")
    text(fig, W / 2, 378, "Lowest FID among the training-free samplers compared at 2–8 steps on CIFAR-10 and ImageNet-256, and 4–10 on MJHQ-30K",
         16, F_SANS(400), MUTED, al * ramp(t, 67.4, 68.0), ha="center")
    text(fig, W / 2, 470, "Paper: arXiv:2610.03483        Code: github.com/glasgow233/AREX", 16, F_SANS(400), MUTED,
         al * ramp(t, 68.2, 68.8), ha="center")


DURATION = 72.0


def render_frame(fig, t):
    fig.clf()
    fig.patch.set_facecolor(BG)
    for a, b, f in SCENES:
        if a <= t < b:
            f(fig, t)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", default="")
    ap.add_argument("--out", default="/home/claude/video/arex_summary.mp4")
    args = ap.parse_args()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    if args.preview:
        os.makedirs("/home/claude/video/preview", exist_ok=True)
        for s in args.preview.split(","):
            t = float(s)
            Image.fromarray(render_frame(fig, t)).save(f"/home/claude/video/preview/p_{t:05.1f}.png")
        return
    n = int(DURATION * FPS)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    for i in range(n):
        ff.stdin.write(render_frame(fig, i / FPS).tobytes())
        if i % 150 == 0:
            print(f"frame {i}/{n}", flush=True)
    ff.stdin.close(); ff.wait()
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Static figures for the AREX blog post, in the dark style of the FreeFM / ReCouple figures.
Needs fig2_artifacts.pkl from the companion notebook run (AREX_Figure2_minimal.ipynb + the save cell)."""
import pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection

FD = "/home/claude/media/fonts/"
for f in ["inter-latin-400-normal", "inter-latin-500-normal", "inter-latin-600-normal", "source-serif-4-latin-600-normal"]:
    fm.fontManager.addfont(FD + f + ".ttf")
plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "cm", "font.size": 12})
BG, FG, MUTED, FAINT = "#1b1d20", "#d0d4d8", "#9ba2a8", "#6f767d"
CYAN, ORANGE, NOISE = "#6ec6e2", "#f4a261", "#8a929a"
ART = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/fig2/run/fig2_artifacts.pkl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/claude/arexblog/figures/"
A = pickle.load(open(ART, "rb"))
Xd, REF, S4 = A["Xd"], A["ref_eval"], A["S4"]
m1, Sig1 = A["m1"].astype(np.float64), A["Sig1"].astype(np.float64)
LIM = ((Xd[:, 0].min() - 0.8, Xd[:, 0].max() + 0.8), (Xd[:, 1].min() - 0.8, Xd[:, 1].max() + 0.8))


def axclean(ax, lim=LIM):
    ax.set_facecolor(BG); ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")


# ---------------------------------------------------------------- Figure 2
ORDER = ["Euler", "SharpEuler", "DPM-Solver++", "UniPC", "CAB", "DPM-Solver-v3", "AREX"]
fig, axs = plt.subplots(2, 4, figsize=(14, 6.33), facecolor=BG, dpi=120)
panels = [("Reference (Euler-1000)", REF, None)] + [(k, S4[k][0], S4[k][2]) for k in ORDER]
for ax, (name, P, w) in zip(axs.flat, panels):
    col = MUTED if w is None else (ORANGE if name == "AREX" else CYAN)
    axclean(ax); ax.scatter(P[:, 0], P[:, 1], s=2.2, c=col, alpha=0.85, linewidths=0)
    arex = name == "AREX"
    ax.set_title(name, color=ORANGE if arex else FG, fontsize=13, fontweight=600 if arex else 500, pad=14)
    if w is not None:
        ax.text(0.5, 1.0, rf"$W_2$ = {w:.3f}", transform=ax.transAxes, ha="center", va="bottom",
                color=ORANGE if arex else MUTED, fontsize=11)
plt.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.04, hspace=0.32)
fig.savefig(OUT + "figure2.png", facecolor=BG); plt.close(fig)

# ---------------------------------------------------------------- affine flow figure
lam, Q = np.linalg.eigh(Sig1)


def sig(t, l):
    return np.sqrt((1 - t) ** 2 + t * t * l)


def exact(x0, t):                      # x(t) = t m1 + F(t,0) x0
    z = x0 @ Q
    return t * m1 + (z * sig(t, lam)[None]) @ Q.T


def vG(t, x):
    z = (x - t * m1) @ Q
    k = (t * lam - (1 - t)) / sig(t, lam) ** 2
    return m1 + (z * k[None]) @ Q.T


rng = np.random.default_rng(3)
X0 = rng.standard_normal((2500, 2)); cen = np.where(np.linalg.norm(X0, axis=1) < 1.7)[0]; tr_idx = rng.choice(cen, 30, replace=False)
ts = np.linspace(0, 1, 101)
paths = np.stack([exact(X0[tr_idx], t) for t in ts], 1)          # (34, 101, 2)
eu_idx = tr_idx[:8]; xe = X0[eu_idx].copy(); E = [xe.copy()]
for n in range(4):
    xe = xe + 0.25 * vG(n * 0.25, xe); E.append(xe.copy())
E = np.stack(E, 1)
X1 = exact(X0, 1.0)

fig = plt.figure(figsize=(14, 5.33), facecolor=BG, dpi=120)
ax = fig.add_axes([0.0, 0.03, 0.56, 0.86])
lim2 = ((-8.6, 8.6), (-5.0, 5.0)); axclean(ax, lim2)
ax.scatter(X0[:, 0], X0[:, 1], s=2.0, c=NOISE, alpha=0.45, linewidths=0)
ax.scatter(X1[:, 0], X1[:, 1], s=2.0, c=CYAN, alpha=0.30, linewidths=0)
ax.add_collection(LineCollection(paths, colors=FG, linewidths=0.8, alpha=0.45))
ax.add_collection(LineCollection(paths[:8], colors=CYAN, linewidths=1.6, alpha=0.95))
for e in E:
    ax.plot(e[:, 0], e[:, 1], color=ORANGE, lw=1.4, alpha=0.95)
    ax.scatter(e[1:, 0], e[1:, 1], s=14, c=ORANGE, linewidths=0, zorder=4)
for j, c in zip(range(2), [MUTED, MUTED]):
    d = Q[:, j] * 2.0 * np.sqrt(lam[j])
    ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=FAINT, lw=1.2, mutation_scale=12))
    ax.text(*(d * 1.13), rf"$\lambda={lam[j]:.1f}$", color=MUTED, fontsize=11, ha="center", va="center")
ax.set_title("Exact affine flow (cyan) and four Euler steps on it (orange)", color=FG, fontsize=13, pad=6)

ax2 = fig.add_axes([0.62, 0.13, 0.29, 0.72]); ax2.set_facecolor(BG)
tt = np.linspace(0, 1, 200)
cols = ["#6f767d", "#9ba2a8", "#d0d4d8", CYAN, ORANGE]
for l, c in zip([0.05, 0.3, 1.0, 3.0, 13.0], cols):
    ax2.plot(tt, sig(tt, l), color=c, lw=2)
    ax2.text(1.025, np.sqrt(l), rf"$\lambda_j={l:g}$", color=c, fontsize=11, va="center", clip_on=False)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax2.spines[s].set_color(FAINT)
ax2.tick_params(colors=MUTED, labelsize=10)
ax2.set_xlabel("$t$", color=MUTED, fontsize=13); ax2.set_xlim(0, 1.0); ax2.set_ylim(0, 3.8)
ax2.set_title(r"$\sigma_j(t)=\sqrt{(1-t)^2+t^2\lambda_j}$", color=FG, fontsize=14, pad=10)
fig.savefig(OUT + "affine_flow.png", facecolor=BG); plt.close(fig)

# ---------------------------------------------------------------- social preview (1200 x 630)
fig = plt.figure(figsize=(10, 5.25), facecolor=BG, dpi=120)
fig.text(0.05, 0.86, "AREX", color="#eef0f2", fontsize=34, fontfamily="Source Serif 4", fontweight=600, va="top")
fig.text(0.05, 0.71, "Affine–residual exponential integrator\nfor few-step flow matching", color=FG, fontsize=14, va="top", linespacing=1.4)
for i, (name, col) in enumerate([("Euler", CYAN), ("AREX", ORANGE)]):
    a = fig.add_axes([0.05 + 0.47 * i, 0.03, 0.43, 0.5]); axclean(a)
    P = S4[name][0]; a.scatter(P[:, 0], P[:, 1], s=2.4, c=col, alpha=0.85, linewidths=0)
    a.text(0.5, 1.02, f"{name}, 4 steps", transform=a.transAxes, ha="center", va="bottom", color=col, fontsize=13)
fig.savefig(OUT + "arex_overview.png", facecolor=BG); plt.close(fig)
print("figures written to", OUT)

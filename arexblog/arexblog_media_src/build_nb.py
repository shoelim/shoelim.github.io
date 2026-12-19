"""Build AREX_Figure2_minimal.ipynb from the uploaded arex2d_colab notebook:
unconditional two-moons target, all Fig. 2 samplers (incl. SharpEuler), Fig. 2 grid in the blog's dark style."""
import json, copy, nbformat
SRC = '/mnt/user-data/uploads/33683f16-arex2d_colab__2_.ipynb'
orig = json.load(open(SRC))
cell = lambda i: ''.join(orig['cells'][i]['source'])
md = nbformat.v4.new_markdown_cell; code = nbformat.v4.new_code_cell
C = []

C.append(md(r"""# AREX: reproducing Figure 2 (two moons, NFE 4)

A minimal, self-contained reproduction of Figure 2 of *AREX: Affine–Residual Exponential Integrator for Few-Step
Sampling in Flow Matching* (Lin, Lim, Erichson; [arXiv:2610.03483](https://arxiv.org/abs/2610.03483)).
A small velocity network is trained on the two-moons target with the linear interpolant and the independent coupling
(I-CFM). Every sampler then integrates **the same network from the same noise with four network evaluations**:

| sampler | what it is here |
|---|---|
| Euler | the reference first-order step on a uniform grid |
| SharpEuler | Euler on a fixed non-uniform grid placed where the learned velocity changes fastest ([arXiv:2605.11547](https://arxiv.org/abs/2605.11547)), official implementation |
| DPM-Solver++ (2M) | data-prediction multistep in log-SNR, `lower_order_final` as in `diffusers` |
| UniPC | order-2 predictor + free corrector, `bh2`, data prediction, as in `diffusers` |
| CAB | Adams–Bashforth (order 2 or 3) on the rectified variable $y=x/\alpha_t$ against $\lambda=\sigma_t/\alpha_t$ |
| DPM-Solver-v3 | its structure transposed to the flow ODE, with empirical model statistics |
| **AREX** | exact transport of the moment-matched affine part $+$ Adams–Bashforth on the residual |

The sampler implementations are those of the authors' 2-D benchmark, unchanged; SharpEuler and the two-moons target are the only additions.
Everything runs on a CPU in a few minutes. Options of each sampler (AREX's node $\rho$, CAB's order, SharpEuler's
exponent $\gamma$) are selected on a separate noise seed, as in the paper."""))

C.append(code(cell(1).replace('seed_all(0); print(DEV, torch.__version__)',
                              'seed_all(0); print(DEV, torch.__version__)\nQUICK = False   # True: a faster smoke run of every cell, with a shorter training')))

C.append(md(r"""## 1. Target: two moons
The standard two-moons set, centred and scaled by 4, with Gaussian jitter. Its covariance is anisotropic (eigenvalues
about 13 and 3), and the noise is $\mathcal N(0,I)$, so the affine part of the flow stretches the two directions by
different amounts: $\sigma_j(t)^2=(1-t)^2+t^2\lambda_j$."""))
C.append(code(r'''SCALE, JITTER = 4.0, 0.05
def sample_data(n, gen=None):
    u = torch.rand(n, generator=gen) * math.pi
    c = torch.randint(0, 2, (n,), generator=gen)
    x = torch.where(c == 0, torch.cos(u), 1 - torch.cos(u))
    y = torch.where(c == 0, torch.sin(u), 0.5 - torch.sin(u))
    X = torch.stack([x - 0.5, y - 0.25], 1) + JITTER * torch.randn(n, 2, generator=gen)
    return SCALE * X

Xd = sample_data(50000, gen=torch.Generator().manual_seed(1))
m1 = Xd.mean(0); Sig1 = torch.cov(Xd.T)
print("m1 =", m1.numpy().round(3), "  Sigma_1 eigenvalues", torch.linalg.eigvalsh(Sig1).numpy().round(2))
plt.figure(figsize=(5, 3)); plt.scatter(Xd[:4000, 0], Xd[:4000, 1], s=1); plt.axis("equal"); plt.title("target"); show("data")'''))

C.append(md(r"""## 2. An unconditional flow matching network (I-CFM)
$v_\theta(t,x)$ trained on $\|v_\theta(t,X_t)-(X_1-X_0)\|^2$ (15,000 steps, EMA of the weights) with $X_t=(1-t)X_0+tX_1$, $X_0\perp X_1$. The network class
is that of the companion notebook; only its null token is used."""))
C.append(code(cell(5).split('net = VNet()')[0] + r'''net = VNet().to(DEV); ema = VNet().to(DEV); ema.load_state_dict(net.state_dict())
STEPS, BS = (1500 if QUICK else 15000), 2048
opt = torch.optim.Adam(net.parameters(), 2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
t0 = time.time()
for it in range(STEPS):
    x1 = sample_data(BS).to(DEV); c = torch.full((BS,), NULL, device=DEV, dtype=torch.long)
    x0 = torch.randn_like(x1); t = torch.rand(BS, device=DEV)
    xt = (1 - t)[:, None] * x0 + t[:, None] * x1
    loss = ((net(t, xt, c) - (x1 - x0)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        for pe, pn in zip(ema.parameters(), net.parameters()): pe.lerp_(pn, 1e-3)    # EMA, decay 0.999
    if it % 2500 == 0 or it == STEPS - 1: print(f"step {it:5d}  loss {loss.item():8.3f}  [{time.time()-t0:.0f}s]")
net = ema.eval()                                   # sample with the EMA weights'''))
C.append(md(cell(6)))
C.append(code(cell(7)))
C.append(md(cell(8)))
C.append(code(cell(9)))
C.append(md(cell(10)))
C.append(code(cell(11)))

C.append(md(open('/home/claude/fig2/sharp_cell.md').read().strip()))
C.append(code(open('/home/claude/fig2/sharp_cell.py').read().strip()))

C.append(md(cell(12)))
C.append(code(cell(13)))
C.append(md(r"""## 4. Metric and protocol
$W_2$ (exact optimal assignment) between a sampler's $n=1000$ outputs and the model's own Euler-1000 solution from the
same noise, i.e. the integration error alone. All samplers share the network and the noise. Options are selected on
a separate seed: AREX's node $\rho$, CAB's order, SharpEuler's exponent $\gamma\in\{0.5,1,1.5\}$."""))
C.append(code(cell(15).replace('NFES, NEVAL, NSEL = [2, 4, 8, 16, 32], 1000, 500', 'NFES, NEVAL, NSEL = [2, 4, 8, 16], 1000, 500')))

C.append(md(r"""## 5. The benchmark
AREX runs with the flat kernel here, without the residual profile $\phi$: the profile is designed for high-dimensional
models, where it helps most at low NFE, and in two dimensions it is neutral to harmful."""))
C.append(code(r'''v_u = field(None)
ref_eval, ref_sel = euler(v_u, X0_EVAL, 1000), euler(v_u, X0_SEL, 1000)
data_eval = sample_data(NEVAL, gen=torch.Generator().manual_seed(99)).to(DEV)
st_u = ems(v_u)                                   # DPM-Solver-v3 statistics
prof_u = sharp_profile(v_u)                       # SharpEuler profile
aff = Affine(m1, Sig1)
RHOS = [{"rho": r} for r in (0.05, 0.1, 0.2, 0.35, 0.5)]
SAMPLERS = {
    "Euler":         (euler, [{}]),
    "SharpEuler":    (lambda v, x, N, **o: sharp_euler(v, x, N, prof_u, **o), [{"gamma": g} for g in (0.5, 1.0, 1.5)]),
    "DPM-Solver++":  (dpmpp2m, [{}]),
    "UniPC":         (unipc, [{}]),
    "CAB":           (cab, [{"order": 2}, {"order": 3}]),
    "DPM-Solver-v3": (lambda v, x, N, **o: dpmv3(v, x, N, st_u), [{}]),
    "AREX":          (lambda v, x, N, **o: arex(v, x, N, aff, "ab2", **o), RHOS),
}
t0 = time.time(); rows = run_benchmark(v_u, SAMPLERS, ref_eval, ref_sel, data_eval, "moons"); print(f"[{time.time()-t0:.0f}s]")'''))

C.append(md(r"""## 6. Figure 2
Every panel shows the 1000 evaluation samples at NFE 4, with the option selected on the selection seed; the number is the
$W_2$ distance to the Euler-1000 reference from the same noise."""))
C.append(code(r'''BG, FG, CYAN, ORANGE, MUTED = "#1b1d20", "#d0d4d8", "#6ec6e2", "#f4a261", "#9ba2a8"
NFE_FIG = 4; k = NFES.index(NFE_FIG)
panels = [("Reference (Euler-1000)", ref_eval, None)]
for name, (fn, options) in SAMPLERS.items():
    w2_, _, o, _ = rows[name][k]
    panels.append((name, fn(v_u, X0_EVAL, NFE_FIG, **o), w2_))
fig, axs = plt.subplots(2, 4, figsize=(14, 6.6), facecolor=BG)
lim = (Xd[:, 0].min().item() - 0.8, Xd[:, 0].max().item() + 0.8), (Xd[:, 1].min().item() - 0.8, Xd[:, 1].max().item() + 0.8)
for ax, (name, P, w) in zip(axs.flat, panels):
    P = P.cpu().numpy(); col = MUTED if w is None else (ORANGE if name == "AREX" else CYAN)
    ax.set_facecolor(BG); ax.scatter(P[:, 0], P[:, 1], s=2.0, c=col, alpha=0.8, linewidths=0)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")
    ttl = name if w is None else f"{name}\n$W_2$ = {w:.3f}"
    ax.set_title(ttl, color=ORANGE if name == "AREX" else FG, fontsize=12, fontweight="bold" if name == "AREX" else "normal")
fig.suptitle(f"Two moons, NFE {NFE_FIG}: the same network and noise for every sampler", color=FG, fontsize=13)
plt.tight_layout(); show("figure2")'''))

C.append(md(r"""## 7. The whole sweep
$W_2$ to the model's own Euler-1000 solution, at NFE 2, 4, 8 and 16."""))
C.append(code(r'''print(f"{'sampler':16s}" + "".join(f"{'NFE '+str(N):>10s}" for N in NFES))
for name, res in rows.items():
    print(f"{name:16s}" + "".join(f"{r[0]:10.3f}" for r in res) + "   options: " + ", ".join(str(r[2]) for r in res))
plot_rows(rows, "two moons, W2 to the model", 0)'''))

C.append(md(r"""### What to look at
* With four evaluations, Euler, DPM-Solver++ and CAB pull the two moons into each other, and SharpEuler, which only
  moves the grid, spreads samples across both. UniPC and DPM-Solver-v3 recover the shape with visible scatter.
* AREX transports that anisotropic stretch exactly and spends its four evaluations only on the residual, so its moons are
  thin and separated.
* Numbers vary a little between runs and devices, since the network is retrained each time; the pattern does not."""))

nb = nbformat.v4.new_notebook(); nb.cells = C; nb.metadata = orig['metadata']
nbformat.write(nb, '/home/claude/fig2/AREX_Figure2_minimal.ipynb'); print("cells:", len(C))

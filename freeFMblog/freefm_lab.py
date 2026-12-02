"""FreeFM lab: training-free forecasting with a look inside the mechanism.

NumPy + Matplotlib only. Companion to the blog post https://shoelim.github.io/freeFMblog/
and the paper "Is Flow Matching Just Trajectory Replay for Sequential Data?" (arXiv:2602.08318).

Quick start
-----------
    res = forecast_from_files("train.txt", "test.txt", dims=[0, 2])   # rows = time stamps, columns = dimensions
    show_forecast(res, dims=[1])                # re-plot other columns without recomputing
    animate_forecast(res, dims=[0, 2])          # the forecast unfolding step by step against test.txt
    res = freefm_forecast(train, test)          # or pass arrays: train (T,) or (T, d); test: the values that follow
    explain_step(res["model"])                  # which stored transitions drove the next step, and how
    sweep_bandwidths(train)                     # memorization <-> generalization across (sigma_min, sigma)
    compare_neural_fm(res["model"], test)       # train a small neural FM on the same objective and compare

Notation (as in the post)
-------------------------
memory bank  (x0_j, x1_j), j = 1..M, with Delta_j = x1_j - x0_j
bridge       m_t^j = (1-t) x0_j + t x1_j,   c_t^2 = sigma_min^2 + sigma^2 t(1-t),   G_t = sigma^2 (1-2t) / (2 c_t^2)
velocity     v(t,z) = sum_j alpha_j(t,z) u_j(t,z),   u_j = Delta_j + G_t (z - m_t^j),   alpha = softmax(-|z - m_t|^2 / 2c_t^2)
             = sum_j alpha_j Delta_j  (replay)  +  G_t (z - sum_j alpha_j m_t^j)  (score correction)
Because v is an alpha-weighted sum over transitions, the displacement of one Euler-integrated forecast step splits
exactly into one contribution per stored transition: Z_1 - Z_0 = sum_j sum_i h alpha_j(t_i, z_i) u_j(t_i, z_i).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# colours used by the plots; change them to match your notebook theme
COLORS = dict(train="0.55", truth="k", mean="tab:blue", band="tab:blue", replay="tab:blue",
              correction="tab:orange", bank="0.8", neural="tab:green", accent="tab:red")


# ----------------------------------------------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------------------------------------------
class FreeFM:
    """Closed-form empirical flow matching forecaster over a memory bank of observed transitions.

    series    : one array (T,) / (T, d), or a list of such arrays (many trajectories of the same system).
    lags, lag_step : delay embedding. The state at time k is (y[k-(lags-1)*lag_step], ..., y[k]). Use lags > 1
                for univariate or partially observed series; lag_step sets the spacing between delays.
    sigma_min, sigma : bridge widths at the ends and in the middle of the path (in standardized units).
    topk      : aggregate only over the k nearest bridges (None = exact dense field). "auto" = dense up to 2000
                transitions. This truncates the sum; distances to every bridge are still computed.
    ode_steps : Euler steps per forecast step. The field is stiff near t = 0 and 1 when sigma >> sigma_min
                (|G_t| reaches sigma^2 / (2 sigma_min^2)), so use enough steps; 100 by default.
    """

    def __init__(self, series, lags=1, lag_step=1, sigma_min=0.05, sigma=0.05, topk="auto", ode_steps=100,
                 scale=None):
        if not sigma_min > 0 or not sigma >= 0:
            raise ValueError(f"need sigma_min > 0 and sigma >= 0 (got sigma_min={sigma_min}, sigma={sigma})")
        for name, v in (("lags", lags), ("lag_step", lag_step), ("ode_steps", ode_steps)):
            if int(v) != v or v < 1:
                raise ValueError(f"{name} must be a positive integer (got {v})")
        if not (topk is None or topk == "auto" or (int(topk) == topk and topk >= 1)):
            raise ValueError(f'topk must be None, "auto" or a positive integer (got {topk})')
        seqs = [np.asarray(s, float) for s in (series if isinstance(series, (list, tuple)) else [series])]
        self.univariate = seqs[0].ndim == 1
        seqs = [s[:, None] if s.ndim == 1 else s for s in seqs]
        self.d, self.lags, self.lag_step = seqs[0].shape[1], int(lags), int(lag_step)
        if scale is None:                                       # standardize with the bank's own statistics
            cat = np.concatenate(seqs)
            scale = (cat.mean(0), cat.std(0) + 1e-12)
        self.mu, self.sd = scale
        X0, X1, src = [], [], []
        for n, s in enumerate(seqs):
            E = self.embed(s)
            if len(E) < 2:
                raise ValueError("series too short for this delay embedding")
            X0.append(E[:-1]); X1.append(E[1:])
            first = (self.lags - 1) * self.lag_step              # time index of the newest value of the first state
            src.append(np.stack([np.full(len(E) - 1, n), np.arange(first, first + len(E) - 1)], 1))
        self.X0, self.X1, self.src = np.concatenate(X0), np.concatenate(X1), np.concatenate(src)
        self.M, self.D = self.X0.shape
        self.sigma_min, self.sigma, self.ode_steps = float(sigma_min), float(sigma), int(ode_steps)
        self.topk = (None if self.M <= 2000 else 256) if topk == "auto" else topk
        self.last_state = self.embed(seqs[-1])[-1]              # forecasts start here by default

    # -- data handling ------------------------------------------------------------------------------------------
    def embed(self, y):
        """Standardize and delay-embed a raw series of shape (T, d). Returns (T - span, lags * d)."""
        y = (np.asarray(y, float).reshape(len(y), -1) - self.mu) / self.sd
        span = (self.lags - 1) * self.lag_step
        return np.concatenate([y[i * self.lag_step: len(y) - span + i * self.lag_step] for i in range(self.lags)], 1)

    def to_raw(self, Z):
        """Newest block of embedded states, back in original units."""
        return Z[..., -self.d:] * self.sd + self.mu

    # -- the closed-form field ----------------------------------------------------------------------------------
    def bridge(self, t):
        c2 = self.sigma_min ** 2 + self.sigma ** 2 * t * (1 - t)
        return c2, self.sigma ** 2 * (1 - 2 * t) / (2 * c2), (1 - t) * self.X0 + t * self.X1

    def attention(self, z, t, c2=None, m=None):
        """Attention weights over the bank. Returns (idx, w): idx (B, K) transition indices, w (B, K) weights.
        c2 and m (from bridge(t)) can be passed in to avoid recomputing them."""
        if c2 is None or m is None:
            c2, _, m = self.bridge(t)
        d2 = (z ** 2).sum(1)[:, None] - 2 * z @ m.T + (m ** 2).sum(1)[None]
        if self.topk is not None and self.topk < self.M:
            idx = np.argpartition(d2, self.topk, axis=1)[:, :self.topk]
            d2 = np.take_along_axis(d2, idx, 1)
        else:
            idx = np.broadcast_to(np.arange(self.M), d2.shape)
        logits = -d2 / (2 * c2)
        w = np.exp(logits - logits.max(1, keepdims=True))
        return idx, w / w.sum(1, keepdims=True)

    def velocity(self, z, t, parts=False):
        """v(t, z) for particles z (B, D). With parts=True also return the replay / correction split and attention."""
        c2, G, m = self.bridge(t)
        idx, w = self.attention(z, t, c2, m)
        if w.shape[1] == self.M:                                # dense: weights over the whole bank, in order
            replay, mbar = w @ (self.X1 - self.X0), w @ m
        else:                                                   # top-k: gather the selected transitions
            replay = np.einsum("bk,bkd->bd", w, (self.X1 - self.X0)[idx])
            mbar = np.einsum("bk,bkd->bd", w, m[idx])
        correction = G * (z - mbar)
        v = replay + correction
        if not parts:
            return v
        return dict(v=v, replay=replay, correction=correction, idx=idx, w=w, G=G, c2=c2,
                    n_eff=1.0 / (w ** 2).sum(1))               # effective number of transitions in play

    def flow(self, z, trace=False, diag=None):
        """One forecast step: Euler from t=0 to t=1. With trace=True, also return the exact per-transition split.
        diag (a dict) collects, at each Euler step along the particles' actual paths, the mean effective number of
        transitions and the mean share |correction| / (|replay| + |correction|)."""
        h = 1.0 / self.ode_steps
        if not trace:
            for i in range(self.ode_steps):
                if diag is None:
                    z = z + h * self.velocity(z, i * h)
                    continue
                P = self.velocity(z, i * h, parts=True)
                r, c = np.linalg.norm(P["replay"], axis=1), np.linalg.norm(P["correction"], axis=1)
                diag.setdefault("n_eff", []).append(P["n_eff"].mean())
                diag.setdefault("corr_share", []).append(np.mean(c / (r + c + 1e-12)))
                z = z + h * P["v"]
            return z
        B = len(z)
        contrib_rep = np.zeros((B, self.M, self.D))             # sum_i h alpha_ij Delta_j
        contrib_cor = np.zeros((B, self.M, self.D))             # sum_i h alpha_ij G_i (z_i - m_ij)
        T = dict(t=[], n_eff=[], replay=[], correction=[], alpha=np.zeros((self.ode_steps, self.M)))
        rows = np.arange(B)[:, None]
        for i in range(self.ode_steps):
            t = i * h
            P = self.velocity(z, t, parts=True)
            G, m = P["G"], (1 - t) * self.X0 + t * self.X1
            Delta = (self.X1 - self.X0)[P["idx"]]
            np.add.at(contrib_rep, (rows, P["idx"]), h * P["w"][..., None] * Delta)
            np.add.at(contrib_cor, (rows, P["idx"]), h * P["w"][..., None] * G * (z[:, None] - m[P["idx"]]))
            np.add.at(T["alpha"][i], P["idx"].ravel(), P["w"].ravel() / B)
            T["t"].append(t); T["n_eff"].append(P["n_eff"].mean())
            T["replay"].append(np.linalg.norm(P["replay"], axis=1).mean())
            T["correction"].append(np.linalg.norm(P["correction"], axis=1).mean())
            z = z + h * P["v"]
        T.update({k: np.array(T[k]) for k in ("t", "n_eff", "replay", "correction")})
        T["contrib_replay"], T["contrib_correction"] = contrib_rep.mean(0), contrib_cor.mean(0)
        return z, T

    # -- forecasting --------------------------------------------------------------------------------------------
    def forecast(self, horizon, n_samples=50, start=None, seed=0, return_states=False):
        """Autoregressive probabilistic forecast. Returns samples (horizon, n_samples, d) in original units.
        start: embedded, standardized state to forecast from, e.g. model.embed(history)[-1] for a raw history
        array; default: the end of the series the model was built from."""
        rng = np.random.default_rng(seed)
        x = self.last_state if start is None else start
        z = x + self.sigma_min * rng.standard_normal((n_samples, self.D))
        out = []
        for _ in range(horizon):
            z = self.flow(z)
            out.append(z.copy())
        Z = np.stack(out)
        return (self.to_raw(Z), Z) if return_states else self.to_raw(Z)

    def one_step_crps(self, val_series, n_samples=8, max_pairs=100, seed=0, diag=None):
        """Mean one-step CRPS (newest block, standardized units) on transitions of held-out series.
        diag: optional dict for flow diagnostics along these particles (see flow)."""
        rng = np.random.default_rng(seed)
        seqs = val_series if isinstance(val_series, (list, tuple)) else [val_series]
        E = [self.embed(s) for s in seqs]
        V0 = np.concatenate([e[:-1] for e in E]); V1 = np.concatenate([e[1:] for e in E])
        if len(V0) > max_pairs:
            keep = rng.choice(len(V0), max_pairs, replace=False); V0, V1 = V0[keep], V1[keep]
        z = np.repeat(V0, n_samples, 0) + self.sigma_min * rng.standard_normal((len(V0) * n_samples, self.D))
        Z = self.flow(z, diag=diag).reshape(len(V0), n_samples, self.D)[..., -self.d:]
        return float(np.mean([_crps(Z[j], V1[j, -self.d:]) for j in range(len(V0))])), Z, V0, V1


def _plain_log(ax):
    """Log y-axis with plain tick labels (0.02, 0.1, 30) instead of powers of ten."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _crps(samples, y):
    """Sample CRPS averaged over coordinates. samples (S, d), y (d,)."""
    return float((np.abs(samples - y).mean(0) - 0.5 * np.abs(samples[:, None] - samples[None]).mean((0, 1))).mean())


def _split(train, val_frac, span):
    """Single series: fit on the first part, validate on the rest (with enough overlap for the embedding)."""
    n_fit = int(len(train) * (1 - val_frac))
    if n_fit - span - 1 < 0 or n_fit - span < 3 or len(train) - n_fit < 2:
        raise ValueError(f"series of {len(train)} steps is too short for val_frac={val_frac} with a delay window "
                         f"of {span} steps; use more data or smaller lags / lag_step")
    return train[:n_fit], train[n_fit - span - 1:]


# ----------------------------------------------------------------------------------------------------------------
# 1. Plug-and-play forecast
# ----------------------------------------------------------------------------------------------------------------
def _pick_stable(scores, fit, train, base, lags, lag_step, topk, ode_steps, horizon, seed):
    """Best one-step setting whose short multi-step rollout stays bounded. A small sigma_min with a large sigma can
    score well on one step and still blow up when steps compound, so each candidate (best score first) forecasts up
    to 50 steps from the end of the fitting part; it must stay within twice the most extreme standardized value of
    the fitting part (and at least 8 standard deviations)."""
    y = np.asarray(train, float).reshape(len(train), -1)
    lim = max(8.0, 2 * np.abs((y - base.mu) / base.sd).max())
    for s_min, s in sorted(scores, key=scores.get):
        if not np.isfinite(scores[(s_min, s)]):
            continue
        m = FreeFM(fit, lags, lag_step, s_min, s, topk, ode_steps, scale=(base.mu, base.sd))
        with np.errstate(all="ignore"):
            Z = m.forecast(min(horizon, 50), 8, seed=seed + 500, return_states=True)[1]
        if np.all(np.isfinite(Z)) and np.abs(Z).max() <= lim:
            return s_min, s
    raise ValueError("every bandwidth setting made the forecast blow up on the end of train; "
                     "try fewer lags or check the data for outliers")


def freefm_forecast(train, test=None, horizon=None, lags=1, lag_step=1, val_frac=0.2,
                    sigma_min_grid=(0.01, 0.03, 0.1), sigma_grid=(0.01, 0.03, 0.1), n_samples=50,
                    ode_steps=100, topk="auto", context=None, plot=True, seed=0, save=None, dims=None):
    """Pick (sigma_min, sigma) by one-step validation CRPS on the end of train (among settings whose short
    multi-step rollout stays bounded, see _pick_stable), rebuild the bank from all of
    train, forecast len(test) (or horizon) steps and plot against test. Returns a dict with the model."""
    train = np.asarray(train, float)
    if test is not None:
        test = np.asarray(test, float).reshape(len(test), -1)
        horizon = len(test)
    if horizon is None:
        raise ValueError("give test data or a horizon")
    span = (lags - 1) * lag_step
    fit, val = _split(train, val_frac, span)
    base = FreeFM(fit, lags, lag_step, topk=topk, ode_steps=ode_steps)   # tuning scales with the fitting part only
    scores = {}
    for s_min in sigma_min_grid:
        for s in sigma_grid:
            m = FreeFM(fit, lags, lag_step, s_min, s, topk, ode_steps, scale=(base.mu, base.sd))
            scores[(s_min, s)] = m.one_step_crps(val, seed=seed)[0]
    s_min, s = _pick_stable(scores, fit, fit, base, lags, lag_step, topk, ode_steps, horizon, seed)
    model = FreeFM(train, lags, lag_step, s_min, s, topk, ode_steps)
    samples = model.forecast(horizon, n_samples, seed=seed)
    res = dict(model=model, mean=samples.mean(1), samples=samples, sigma_min=s_min, sigma=s, val_scores=scores,
               train=train, test=test, context=context)
    if test is not None:
        res["mse"] = float(np.mean((res["mean"] - test) ** 2))
        res["crps"] = float(np.mean([_crps(samples[k], test[k]) for k in range(horizon)]))
    if plot:
        plot_forecast(train, res, test, context, save=save, dims=dims)
    return res


def animate_forecast(res, dims=None, save=None, seconds=6.0, max_frames=100, show=True):
    """Animate a finished forecast: the mean and its 10–90% band unfold step by step against the ground truth.

    In a notebook (Colab, Jupyter) the animation is shown inline with play controls. save="forecast.gif" also
    writes a GIF (or .mp4 if ffmpeg is installed). Returns the matplotlib FuncAnimation."""
    from matplotlib.animation import FuncAnimation
    y = np.asarray(res["train"], float).reshape(len(res["train"]), -1)
    test, H = res["test"], len(res["mean"])
    dims = _pick_dims(y.shape[1], dims)
    ctx = min(len(y), res.get("context") or 2 * H)
    t_tr, t_fc = np.arange(len(y) - ctx, len(y)), np.arange(len(y), len(y) + H)
    lo, hi = np.quantile(res["samples"], [0.1, 0.9], axis=1)
    fig, axes = plt.subplots(len(dims), 1, figsize=(10, 2.5 * len(dims) + 0.4), sharex=True, squeeze=False, dpi=80)
    axes = axes[:, 0]
    arts = []
    for a, k in zip(axes, dims):
        a.plot(t_tr, y[-ctx:, k], color=COLORS["train"], lw=1.2, label="train")
        a.axvline(len(y) - 0.5, color=COLORS["train"], ls=":", lw=1)
        vals = [y[-ctx:, k], lo[:, k], hi[:, k]] + ([test[:, k]] if test is not None else [])
        vmin, vmax = min(v.min() for v in vals), max(v.max() for v in vals)
        pad = 0.08 * (vmax - vmin + 1e-12)
        a.set_xlim(t_tr[0], t_fc[-1]); a.set_ylim(vmin - pad, vmax + pad)
        a.set_ylabel("y" if y.shape[1] == 1 else f"column {k}")
        truth = a.plot([], [], color=COLORS["truth"], lw=1.4, label="test (ground truth)")[0] if test is not None else None
        mean = a.plot([], [], "--", color=COLORS["mean"], lw=1.6, label="FreeFM mean")[0]
        dot = a.plot([], [], "o", color=COLORS["mean"], ms=4)[0]
        arts.append(dict(ax=a, k=k, truth=truth, mean=mean, dot=dot, band=None))
    title = f"FreeFM forecast (σ_min={res['sigma_min']}, σ={res['sigma']}"
    if "mse" in res:
        title += f"; MSE={res['mse']:.3g}, CRPS={res['crps']:.3g}" + (" over all columns" if len(dims) < y.shape[1] else "")
    axes[0].set_title(title + ")")
    from matplotlib.patches import Patch
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles + [Patch(color=COLORS["band"], alpha=0.25)], labels + ["10–90% band"], loc="upper left",
                   fontsize=8, ncol=4)
    axes[-1].set_xlabel("time step")
    plt.tight_layout()
    frames = np.unique(np.linspace(1, H, min(H, max_frames)).round().astype(int))
    x0, ylast = len(y) - 1, y[-1]

    def update(f):
        xs = np.concatenate([[x0], t_fc[:f]])
        out = []
        for A in arts:
            k = A["k"]
            if A["band"] is not None:
                A["band"].remove()
            A["band"] = A["ax"].fill_between(xs, np.concatenate([[ylast[k]], lo[:f, k]]),
                                             np.concatenate([[ylast[k]], hi[:f, k]]), color=COLORS["band"], alpha=0.25, lw=0)
            if A["truth"] is not None:
                A["truth"].set_data(xs, np.concatenate([[ylast[k]], test[:f, k]]))
            A["mean"].set_data(xs, np.concatenate([[ylast[k]], res["mean"][:f, k]]))
            A["dot"].set_data([t_fc[f - 1]], [res["mean"][f - 1, k]])
            out += [A["band"], A["mean"], A["dot"]] + ([A["truth"]] if A["truth"] is not None else [])
        return out

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 * seconds / len(frames), blit=False, repeat=False)
    if save:
        if save.endswith(".gif"):
            from matplotlib.animation import PillowWriter
            anim.save(save, writer=PillowWriter(fps=max(1, int(round(len(frames) / seconds)))), dpi=80)
        else:
            anim.save(save, fps=max(1, int(round(len(frames) / seconds))), dpi=80)
    if show:
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
            if get_ipython() is not None:
                plt.rcParams["animation.embed_limit"] = max(plt.rcParams["animation.embed_limit"], 60)
                display(HTML(anim.to_jshtml(default_mode="once")))
                plt.close(fig)
                return anim
        except ImportError:
            pass
        plt.show()
    return anim


def show_forecast(res, dims=None, save=None):
    """Re-plot a finished forecast for other columns without recomputing, e.g. show_forecast(res, dims=[1, 2])."""
    plot_forecast(res["train"], res, res["test"], res["context"], save=save, dims=dims)


# ----------------------------------------------------------------------------------------------------------------
# 1b. Forecast straight from train.txt / test.txt
# ----------------------------------------------------------------------------------------------------------------
def load_series(path):
    """Read a plain-text series: one row per time stamp (oldest first), one column per dimension, separated by
    spaces, tabs or commas. Lines starting with # are ignored. Returns an array of shape (T, d)."""
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path} is empty")
    rows = []
    for k, ln in enumerate(lines):
        parts = [p for p in ln.replace(",", " ").replace(";", " ").split() if p]
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            raise ValueError(f"{path}, line {k + 1}: '{ln[:60]}' is not all numbers. Remove any header row "
                             "or start it with #.") from None
        if len(rows[-1]) != len(rows[0]):
            raise ValueError(f"{path}, line {k + 1}: {len(rows[-1])} columns, but the first row has {len(rows[0])}. "
                             "Every row needs one value per dimension.")
    y = np.array(rows, float)
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{path} contains NaN or inf values; fill or drop them first")
    return y


def forecast_from_files(train_path="train.txt", test_path="test.txt", horizon=None, out_prefix="forecast",
                        dims=None, animate=False, **kwargs):
    """Load train.txt (and test.txt if it exists), forecast, plot, and save the results.

    test.txt must continue right after the last row of train.txt, with the same columns. Without a test file,
    pass horizon=<number of steps>. dims picks the columns to plot (0 = first column; default: all, up to 4);
    every column is forecast and saved either way. animate=True shows the forecast unfolding step by step and
    saves <out_prefix>.gif instead of the still image. Extra keyword arguments go to freefm_forecast (e.g. lags=3, lag_step=5).
    Writes <out_prefix>.png, <out_prefix>_mean.txt, <out_prefix>_q10.txt and <out_prefix>_q90.txt."""
    import os
    if not os.path.exists(train_path):
        raise ValueError(f"{train_path} not found. Upload your training data and name it {train_path}.")
    train = load_series(train_path)
    test = load_series(test_path) if test_path and os.path.exists(test_path) else None
    if test is None and horizon is None:
        raise ValueError(f"{test_path} not found: upload it, or pass horizon=<steps> to forecast without ground truth")
    if test is not None and test.shape[1] != train.shape[1]:
        raise ValueError(f"train has {train.shape[1]} columns but test has {test.shape[1]}; they must match")
    d = train.shape[1]
    if len(train) < 30:
        raise ValueError(f"train has only {len(train)} rows; FreeFM needs more history (at least a few dozen rows)")
    if d == 1:                                          # a single column: treat as a univariate series
        train = train[:, 0]
        test = None if test is None else test[:, 0]
        if kwargs.get("lags", 1) == 1:
            print("Note: one column found. If the forecast is poor, try a delay embedding, e.g. lags=3, lag_step=5.")
    H = len(test) if test is not None else horizon
    print(f"train: {len(train)} time steps x {d} dimension(s);  forecasting {H} steps"
          + ("  (compared with test.txt)" if test is not None else ""))
    if dims is not None:
        _pick_dims(d, dims)                             # check the choice before the (slower) forecast
    if animate:
        kwargs["plot"] = False
    res = freefm_forecast(train, test, horizon=None if test is not None else horizon, save=out_prefix + ".png",
                          dims=dims, **kwargs)
    lo, hi = np.quantile(res["samples"], [0.1, 0.9], axis=1)
    for name, arr in (("mean", res["mean"]), ("q10", lo), ("q90", hi)):
        np.savetxt(f"{out_prefix}_{name}.txt", arr.reshape(len(arr), -1), fmt="%.6g", delimiter="\t")
    msg = f"chosen sigma_min={res['sigma_min']}, sigma={res['sigma']}"
    if "mse" in res:
        msg += f";  test MSE={res['mse']:.4g}, CRPS={res['crps']:.4g}"
    print(msg)
    picture = out_prefix + (".gif" if animate else ".png")
    if animate:
        animate_forecast(res, dims=dims, save=picture)
    print(f"saved {picture}, {out_prefix}_mean.txt, {out_prefix}_q10.txt, {out_prefix}_q90.txt")
    return res


def _pick_dims(d, dims):
    """Columns to plot: dims (0 = first column), or all of them when there are at most 4."""
    if dims is None:
        if d > 4:
            print(f"Plotting columns 0, 1, 2 of {d}. Choose others with dims=[...] (0 = first column).")
            return [0, 1, 2]
        return list(range(d))
    dims = [int(k) for k in np.atleast_1d(dims)]
    bad = [k for k in dims if not 0 <= k < d]
    if bad:
        raise ValueError(f"dims {bad} out of range: the data has {d} column(s), numbered 0 to {d - 1}")
    return dims


def plot_forecast(train, res, test=None, context=None, ax=None, save=None, dims=None):
    """Plot the forecast against the ground truth for the chosen columns (dims, 0 = first column)."""
    y = np.asarray(train, float).reshape(len(train), -1)
    H = len(res["mean"])
    dims = _pick_dims(y.shape[1], dims)
    d = len(dims)
    ctx = min(len(y), context or 2 * H)
    t_tr, t_fc = np.arange(len(y) - ctx, len(y)), np.arange(len(y), len(y) + H)
    lo, hi = np.quantile(res["samples"], [0.1, 0.9], axis=1)
    if ax is None:
        fig, ax = plt.subplots(d, 1, figsize=(10, 2.5 * d + 0.4), sharex=True, squeeze=False)
        ax = ax[:, 0]
    for a, k in zip(ax, dims):
        a.plot(t_tr, y[-ctx:, k], color=COLORS["train"], lw=1.2, label="train")
        if test is not None:
            a.plot(t_fc, test[:, k], color=COLORS["truth"], lw=1.4, label="test (ground truth)")
        a.fill_between(t_fc, lo[:, k], hi[:, k], color=COLORS["band"], alpha=0.25, lw=0, label="10–90% band")
        a.plot(t_fc, res["mean"][:, k], "--", color=COLORS["mean"], lw=1.6, label="FreeFM mean")
        a.axvline(len(y) - 0.5, color=COLORS["train"], ls=":", lw=1)
        a.set_ylabel("y" if y.shape[1] == 1 else f"column {k}")
    title = f"FreeFM forecast (σ_min={res['sigma_min']}, σ={res['sigma']}"
    if "mse" in res:
        title += f"; MSE={res['mse']:.3g}, CRPS={res['crps']:.3g}"
        if d < y.shape[1]:
            title += " over all columns"
    ax[0].set_title(title + ")")
    ax[0].legend(loc="upper left", fontsize=8, ncol=4)
    ax[-1].set_xlabel("time step")
    plt.tight_layout()
    if save:
        ax[0].figure.savefig(save, dpi=130)
    plt.show()


# ----------------------------------------------------------------------------------------------------------------
# 2. Inside one forecast step: attention, replay vs correction, and per-transition contributions
# ----------------------------------------------------------------------------------------------------------------
def explain_step(model, x=None, n_particles=32, top=8, seed=0, plot=True, ncols=4):
    """Trace one forecast step from x, an embedded, standardized state such as model.embed(history)[-1]
    (default: the end of the training series).

    Returns a dict with the flow-time traces and a table of the stored transitions that moved the particles most,
    each with its provenance (series index, time index), its replay / correction parts and its relative size
    |C_j| / sum_k |C_k| (contributions can point in different directions and cancel, so this is a relative
    magnitude, not the fraction of the net move due to j). The contributions add up exactly to the mean displacement
    Z_1 - Z_0 along this realized trajectory; removing a transition from the bank would also change the attention,
    so they do not say what would happen without it.
    """
    rng = np.random.default_rng(seed)
    x = model.last_state if x is None else x
    z0 = x + model.sigma_min * rng.standard_normal((n_particles, model.D))
    z1, T = model.flow(z0, trace=True)
    C = T["contrib_replay"] + T["contrib_correction"]                     # (M, D)
    disp = (z1 - z0).mean(0)
    T["check"] = float(np.abs(C.sum(0) - disp).max())                     # exactness of the split (~1e-12)
    # rank transitions by the size of their (newest-block) contribution, in original units
    size = np.linalg.norm(C[:, -model.d:] * model.sd, axis=1)
    order = np.argsort(size)[::-1][:top]
    T["table"] = [dict(rank=r + 1, transition=int(j), series=int(model.src[j, 0]), time=int(model.src[j, 1]),
                       share=float(size[j] / size.sum()),
                       replay=float(np.linalg.norm(T["contrib_replay"][j, -model.d:] * model.sd)),
                       correction=float(np.linalg.norm(T["contrib_correction"][j, -model.d:] * model.sd)))
                  for r, j in enumerate(order) if size[j] > 1e-3 * size.max()]
    T["n_contributing"] = int((size > 1e-3 * size.max()).sum())
    T["z0"], T["z1"], T["order"], T["size"] = z0, z1, order, size
    if plot:
        _plot_explain(model, T, top, ncols)
    return T


def _plot_explain(model, T, top, ncols=4):
    if ncols == 4:
        fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1.1]))
    else:
        fig, ax = plt.subplots(2, 2, figsize=(11, 8)); ax = ax.ravel()
    order = T["order"]
    top = len(order)                                     # the bank may hold fewer than `top` transitions
    # (a) attention on the top transitions across flow time
    im = ax[0].imshow(T["alpha"][:, order].T, aspect="auto", cmap="magma", origin="upper",
                      extent=[0, 1, top + 0.5, 0.5], vmin=0)
    ax[0].set_yticks(range(1, top + 1))
    ax[0].set_yticklabels([f"s{model.src[j, 0]} · k={model.src[j, 1]}" for j in order], fontsize=8)
    ax[0].set_xlabel("flow time t"); ax[0].set_title("attention α_j(t) on the top transitions")
    ax[0].grid(False); plt.colorbar(im, ax=ax[0], fraction=0.05, pad=0.02)
    # (b) how many transitions are in play
    ax[1].plot(T["t"], T["n_eff"], color=COLORS["mean"], lw=2)
    if T["n_eff"].max() > 10 * T["n_eff"].min():
        _plain_log(ax[1])
    else:
        ax[1].set_ylim(0, max(2.0, 1.15 * T["n_eff"].max()))
    ax[1].set_xlabel("flow time t")
    ax[1].set_title(f"effective transitions 1/Σα²  (bank M={model.M})")
    # (c) replay vs score correction along the flow
    ax[2].plot(T["t"], T["replay"], color=COLORS["replay"], lw=2, label="replay  |Σ α Δ|")
    ax[2].plot(T["t"], T["correction"], color=COLORS["correction"], lw=2, label="correction  |G (z − Σ α m)|")
    ax[2].set_xlabel("flow time t"); ax[2].set_title("the two terms of the velocity"); ax[2].legend(fontsize=8)
    # (d) the bank in state space, coloured by contribution to this step
    if model.d > 1:                                      # first two coordinates of the current state
        k0, k1, lab = model.D - model.d, model.D - model.d + 1, ["y[0]", "y[1]"]
    elif model.D > 1:                                    # univariate: delayed value vs current value
        k0, k1, lab = model.D - 2, model.D - 1, ["y(k − τ)", "y(k)"]
    else:
        k0, k1, lab = 0, 0, ["y(k)", "y(k)"]
    X = model.X0
    ax[3].scatter(X[:, k0], X[:, k1], s=3, color=COLORS["bank"], lw=0, label="memory bank")
    sz = T["size"] / T["size"].max()
    hot = np.argsort(sz)[-200:]
    hot = hot[sz[hot] > 1e-3]                            # only transitions that actually contributed
    ax[3].scatter(X[hot, k0], X[hot, k1], s=6 + 60 * sz[hot], c=sz[hot], cmap="magma", lw=0, vmin=0, vmax=1)
    ax[3].scatter(*T["z0"][:, [k0, k1]].T, s=6, color=COLORS["mean"], label="Z₀")
    ax[3].scatter(*T["z1"][:, [k0, k1]].T, s=6, color=COLORS["accent"], label="Z₁")
    ax[3].set_title("which transitions moved the particles"); ax[3].legend(fontsize=8, markerscale=2)
    ax[3].set_xlabel(lab[0] + " (standardized)"); ax[3].set_ylabel(lab[1] + " (standardized)")
    plt.tight_layout(); plt.show()
    print(f"{T['n_contributing']} of {model.M} transitions contribute; split is exact to {T['check']:.1e}")
    print(" rank  series  time  rel.size  |replay|  |correction|")
    for r in T["table"]:
        print(f"{r['rank']:5d}  {r['series']:6d}  {r['time']:4d}  {r['share']:8.1%}  {r['replay']:8.4f}  {r['correction']:10.4f}")


# ----------------------------------------------------------------------------------------------------------------
# 3. Sweeping the bandwidths: memorization <-> generalization
# ----------------------------------------------------------------------------------------------------------------
def sweep_bandwidths(train, val=None, lags=1, lag_step=1, val_frac=0.2,
                     sigma_min_grid=(0.003, 0.01, 0.03, 0.1, 0.3), sigma_grid=(0.0, 0.01, 0.03, 0.1, 0.3),
                     ode_steps=100, topk="auto", plot=True, seed=0, ncols=4):
    """For each (sigma_min, sigma): one-step validation CRPS, effective number of transitions, share of the
    velocity carried by the score correction (both averaged over the Euler steps of the validation particles'
    actual paths), and the distance from each one-step forecast sample to the nearest stored successor, relative
    to the typical spacing of the bank (0 = lands on a stored state). That distance measures departure from the
    stored states, not good generalization: noise, extrapolation and integration error also raise it, so read it
    together with the CRPS. More transitions in play is likewise not better by itself."""
    if val is None:
        train, val = _split(np.asarray(train, float), val_frac, (lags - 1) * lag_step)
    base = FreeFM(train, lags, lag_step, topk=topk)
    spacing = None
    out = {k: np.zeros((len(sigma_min_grid), len(sigma_grid))) for k in ("crps", "n_eff", "corr_share", "novelty")}
    for a, s_min in enumerate(sigma_min_grid):
        for b, s in enumerate(sigma_grid):
            m = FreeFM(train, lags, lag_step, s_min, s, topk, ode_steps, scale=(base.mu, base.sd))
            if spacing is None:                                  # median nearest-neighbour distance in the bank
                X1 = m.X1[:, -m.d:][:: max(1, m.M // 1500)]
                dd = ((X1[:, None] - X1[None]) ** 2).sum(-1); np.fill_diagonal(dd, np.inf)
                near = np.sqrt(dd.min(1)); near = near[near > 0]          # repeated values would give 0
                spacing = np.median(near) if len(near) else np.nan
            diag = {}
            crps, Z, V0, _ = m.one_step_crps(val, seed=seed, diag=diag)
            out["crps"][a, b] = crps
            nn = np.sqrt(((Z.reshape(-1, m.d)[:, None] - m.X1[None, :, -m.d:]) ** 2).sum(-1).min(1))
            out["novelty"][a, b] = np.median(nn) / spacing
            out["n_eff"][a, b], out["corr_share"][a, b] = np.mean(diag["n_eff"]), np.mean(diag["corr_share"])
    out.update(sigma_min_grid=np.array(sigma_min_grid), sigma_grid=np.array(sigma_grid))
    if plot:
        if ncols == 4:
            fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
        else:
            fig, ax = plt.subplots(2, 2, figsize=(11, 8)); ax = ax.ravel()
        specs = [("crps", "validation CRPS (lower is better)", "viridis_r", True),
                 ("n_eff", "effective transitions 1/Σα²", "magma", True),
                 ("corr_share", "share of velocity from correction", "magma", False),
                 ("novelty", "distance from stored successors", "magma", True)]
        for a, (key, title, cmap, log) in zip(ax, specs):
            with np.errstate(divide="ignore", invalid="ignore"):
                Mv = np.where(out[key] > 0, np.log10(out[key]), np.nan) if log else out[key]
            Mv = np.where(np.isfinite(Mv), Mv, np.nan)
            im = a.imshow(Mv, cmap=cmap, origin="lower", aspect="auto")
            a.set_xticks(range(len(sigma_grid))); a.set_xticklabels([f"{s:g}" for s in sigma_grid])
            a.set_yticks(range(len(sigma_min_grid))); a.set_yticklabels([f"{s:g}" for s in sigma_min_grid])
            a.set_xlabel("σ"); a.set_ylabel("σ_min"); a.set_title(title + (" (log₁₀)" if log else ""), fontsize=10.5)
            a.grid(False); plt.colorbar(im, ax=a, fraction=0.046, pad=0.03)
            lo_, hi_ = np.nanmin(Mv), np.nanmax(Mv)
            for i in range(Mv.shape[0]):
                for j in range(Mv.shape[1]):
                    u = (Mv[i, j] - lo_) / (hi_ - lo_ + 1e-12)
                    u = 1 - u if cmap.endswith("_r") else u
                    a.text(j, i, f"{out[key][i, j]:.2g}", ha="center", va="center", fontsize=7.5,
                           color="k" if u > 0.6 else "w")
        i, j = np.unravel_index(np.argmin(out["crps"]), out["crps"].shape)
        ax[0].scatter([j], [i], marker="s", s=260, facecolors="none", edgecolors=COLORS["accent"], lw=2)
        plt.tight_layout(); plt.show()
    return out


# ----------------------------------------------------------------------------------------------------------------
# 4. What does a trained neural FM model learn? A small MLP on the same objective, in NumPy
# ----------------------------------------------------------------------------------------------------------------
class _MLP:
    """Tiny MLP v_theta(t, z) with SiLU activations, trained by Adam (hand-written backprop)."""

    def __init__(self, D, width=128, seed=0):
        r = np.random.default_rng(seed)
        sizes = [D + 1, width, width, D]
        self.W = [r.standard_normal((a, b)) * np.sqrt(1 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.k = 0

    def __call__(self, z, t, cache=False):
        x = np.concatenate([z, np.broadcast_to(np.atleast_1d(t), (len(z),))[:, None] * np.ones((len(z), 1))], 1)
        acts, pre = [x], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = acts[-1] @ W + b
            pre.append(a)
            acts.append(a if i == len(self.W) - 1 else a / (1 + np.exp(-a)))
        return (acts[-1], acts, pre) if cache else acts[-1]

    def step(self, z, t, target, lr=1e-3):
        y, acts, pre = self(z, t, cache=True)
        g = 2 * (y - target) / len(z)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i], gb[i] = acts[i].T @ g, g.sum(0)
            if i:
                a = pre[i - 1]; s = 1 / (1 + np.exp(-a))
                g = (g @ self.W[i].T) * (s + a * s * (1 - s))
        self.k += 1
        for p, gp, m, v in zip(self.W + self.b, gW + gb, self.m, self.v):
            m *= 0.9; m += 0.1 * gp; v *= 0.999; v += 0.001 * gp ** 2
            p -= lr * (m / (1 - 0.9 ** self.k)) / (np.sqrt(v / (1 - 0.999 ** self.k)) + 1e-8)
        return float(((y - target) ** 2).sum(1).mean())


def train_neural_fm(model, steps=4000, batch=256, width=128, lr=2e-3, seed=0, verbose=True):
    """Train v_theta on the conditional flow matching loss over the same bridges FreeFM uses.
    The closed-form FreeFM field is the exact minimizer of this loss, so the gap between the two is what the
    network does not (or cannot) learn."""
    rng = np.random.default_rng(seed)
    net = _MLP(model.D, width, seed)
    Delta = model.X1 - model.X0
    for k in range(steps):
        j = rng.integers(model.M, size=batch); t = rng.random(batch)[:, None]
        c2 = model.sigma_min ** 2 + model.sigma ** 2 * t * (1 - t)
        G = model.sigma ** 2 * (1 - 2 * t) / (2 * c2)
        xi = rng.standard_normal((batch, model.D))
        z = (1 - t) * model.X0[j] + t * model.X1[j] + np.sqrt(c2) * xi
        target = Delta[j] + G * np.sqrt(c2) * xi                  # u_j(t, z)
        lr_k = lr * 0.5 * (1 + np.cos(np.pi * k / steps))         # cosine decay
        loss = net.step(z, t[:, 0], target, lr_k)
        if verbose and (k + 1) % max(1, steps // 4) == 0:
            print(f"  step {k + 1:5d}  FM loss {loss:.3g}")
    return net


def compare_neural_fm(model, test=None, horizon=None, net=None, n_samples=50, steps=4000, seed=0, plot=True):
    """Compare the closed-form field with a trained neural FM model: velocity gap along flow time on the
    bridges and at points pushed off them, and the forecasts of both (same initial particles, same integrator).
    The gap is measured against the dense field, the exact minimizer of the training loss; if the model uses
    top-k aggregation, the gap of the top-k field to the dense one is shown as well."""
    rng = np.random.default_rng(seed)
    if net is None:
        net = train_neural_fm(model, steps=steps, seed=seed)
    ts = np.linspace(0.025, 0.975, 20)
    gap = {"on bridges": [], "off data": []}
    topk_gap = []
    j = rng.integers(model.M, size=400)
    truncated = model.topk is not None and model.topk < model.M
    for t in ts:
        c2, _, m = model.bridge(t)
        on = m[j] + np.sqrt(c2) * rng.standard_normal((400, model.D))
        off = m[j] + max(0.3, 5 * np.sqrt(c2)) * rng.standard_normal((400, model.D))   # pushed off the bridges
        for name, z in (("on bridges", on), ("off data", off)):
            topk0 = model.topk
            model.topk = None                                     # dense reference field
            try:
                vf = model.velocity(z, t)
            finally:
                model.topk = topk0
            vn = net(z, t)
            gap[name].append(np.linalg.norm(vn - vf, axis=1).mean() / np.linalg.norm(vf, axis=1).mean())
            if truncated and name == "on bridges":
                topk_gap.append(np.linalg.norm(model.velocity(z, t) - vf, axis=1).mean() / np.linalg.norm(vf, axis=1).mean())
    res = dict(net=net, t=ts, gap={k: np.array(v) for k, v in gap.items()})
    if truncated:
        res["topk_gap"] = np.array(topk_gap)
    if test is not None or horizon is not None:
        H = len(test) if test is not None else horizon
        rng_f = np.random.default_rng(seed)                      # the same initial particles as model.forecast
        z = model.last_state + model.sigma_min * rng_f.standard_normal((n_samples, model.D))
        out, h = [], 1.0 / model.ode_steps
        for _ in range(H):
            for i in range(model.ode_steps):
                z = z + h * net(z, i * h)
            out.append(z.copy())
        res["neural_samples"] = model.to_raw(np.stack(out))
        res["freefm_samples"] = model.forecast(H, n_samples, seed=seed)
        if test is not None:
            test = np.asarray(test, float).reshape(H, -1)
            for k in ("neural", "freefm"):
                res[k + "_mse"] = float(np.mean((res[k + "_samples"].mean(1) - test) ** 2))
                res[k + "_crps"] = float(np.mean([_crps(res[k + "_samples"][h], test[h]) for h in range(H)]))
    if plot:
        ncol = 2 if "neural_samples" in res else 1
        fig, ax = plt.subplots(1, ncol, figsize=(6.2 * ncol, 3.8), squeeze=False)
        ax = ax[0]
        ax[0].plot(ts, res["gap"]["on bridges"], color=COLORS["mean"], lw=2, label="on the bridges (training data)")
        ax[0].plot(ts, res["gap"]["off data"], color=COLORS["correction"], lw=2, label="pushed off the bridges")
        if truncated and res["topk_gap"].max() > 1e-6:
            ax[0].plot(ts, res["topk_gap"], ":", color=COLORS["mean"], lw=1.6, label=f"top-{model.topk} FreeFM vs dense")
        elif truncated:                                          # too small to draw on this scale
            ax[0].plot([], [], ":", color=COLORS["mean"], label=f"top-{model.topk} FreeFM vs dense: below 1e-6")
        _plain_log(ax[0]); ax[0].set_xlabel("flow time t")
        ax[0].set_title("relative gap to the dense field v̂"); ax[0].legend(fontsize=8)
        if ncol == 2:
            tt = np.arange(H)
            if test is not None:
                ax[1].plot(tt, test[:, 0], color=COLORS["truth"], lw=1.4, label="ground truth")
            for k, c, lab in (("freefm", COLORS["mean"], "FreeFM"), ("neural", COLORS["neural"], "neural FM")):
                S = res[k + "_samples"][..., 0]
                ax[1].fill_between(tt, *np.quantile(S, [0.1, 0.9], axis=1), color=c, alpha=0.2, lw=0)
                extra = f" (MSE {res[k + '_mse']:.3g}, CRPS {res[k + '_crps']:.3g})" if test is not None else ""
                ax[1].plot(tt, S.mean(1), "--", color=c, lw=1.6, label=lab + extra)
            ax[1].set_xlabel("forecast step"); ax[1].set_ylabel("y[0]")
            ax[1].set_title("same objective, two forecasters"); ax[1].legend(fontsize=8)
        plt.tight_layout(); plt.show()
    return res


if __name__ == "__main__":
    # Example on a chaotic system, all three coordinates observed. Replace y with your own series, e.g.
    #   y = np.loadtxt("my_series.csv", delimiter=",")
    def lorenz(T, dt=0.01, s=(1.0, 1.0, 1.0)):
        s, out = np.array(s), np.zeros((T, 3))
        f = lambda s: np.array([10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]])
        for i in range(T):
            out[i] = s
            k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return out
    y = lorenz(4500)[500:]
    train, test = y[:-150], y[-150:]
    res = freefm_forecast(train, test)
    explain_step(res["model"])
    sweep_bandwidths(train)
    compare_neural_fm(res["model"], test)

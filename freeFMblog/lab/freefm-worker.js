/* FreeFM in the browser: the same algorithm as freefm_lab.py (freefm_forecast), run in a Web Worker.
   Standardize -> delay-embed -> choose (sigma_min, sigma) by one-step CRPS on the last 20% of train ->
   rebuild the memory bank from all of train -> roll out a particle ensemble with the closed-form velocity
     v(t, z) = sum_j alpha_j(t, z) [Delta_j + G_t (z - m_t^j)],  alpha = softmax(-|z - m_t^j|^2 / 2 c_t^2).
   Bandwidths: best one-step CRPS among those whose short multi-step rollout stays bounded (pickStable).
   Attention is exact (dense); weights below exp(-50) of the largest are skipped. */
'use strict';

/* ---------- random numbers (seeded, so a run is reproducible) ---------- */
function makeRng(seed) {
  var a = seed >>> 0, spare = null;
  function uni() {
    a = (a + 0x6D2B79F5) >>> 0;
    var t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function normal() {
    if (spare !== null) { var s = spare; spare = null; return s; }
    var u = 0, v = 0;
    while (u === 0) u = uni();
    v = uni();
    var r = Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * v;
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  }
  return { uni: uni, normal: normal };
}

/* ---------- data handling ---------- */
function stats(y, T, d) {
  var mu = new Float64Array(d), sd = new Float64Array(d), i, k;
  for (i = 0; i < T; i++) for (k = 0; k < d; k++) mu[k] += y[i * d + k];
  for (k = 0; k < d; k++) mu[k] /= T;
  for (i = 0; i < T; i++) for (k = 0; k < d; k++) { var e = y[i * d + k] - mu[k]; sd[k] += e * e; }
  for (k = 0; k < d; k++) sd[k] = Math.sqrt(sd[k] / T) + 1e-12;
  return { mu: mu, sd: sd };
}

/* standardize and delay-embed rows [from, to) of y: state k = (y[k-(L-1)s], ..., y[k]) -> N x D, D = L*d */
function embed(y, from, to, d, mu, sd, L, s) {
  var span = (L - 1) * s, N = (to - from) - span, D = L * d;
  if (N < 1) return { E: new Float64Array(0), N: 0, D: D };
  var E = new Float64Array(N * D);
  for (var n = 0; n < N; n++)
    for (var l = 0; l < L; l++) {
      var row = from + n + l * s;
      for (var k = 0; k < d; k++) E[n * D + l * d + k] = (y[row * d + k] - mu[k]) / sd[k];
    }
  return { E: E, N: N, D: D };
}

function makeBank(emb) {
  var M = emb.N - 1, D = emb.D, X0 = emb.E.subarray(0, M * D), Delta = new Float64Array(M * D);
  for (var i = 0; i < M * D; i++) Delta[i] = emb.E[i + D] - emb.E[i];
  return { X0: X0, Delta: Delta, M: M, D: D };
}

/* ---------- the closed-form field ---------- */
function velocity(z, B, t, bank, smin, sig, out, logit) {
  var M = bank.M, D = bank.D, X0 = bank.X0, Dl = bank.Delta;
  var c2 = smin * smin + sig * sig * t * (1 - t), G = sig * sig * (1 - 2 * t) / (2 * c2), inv = 1 / (2 * c2);
  var accR = new Float64Array(D), accM = new Float64Array(D);
  for (var b = 0; b < B; b++) {
    var zo = b * D, best = -Infinity, j, k;
    for (j = 0; j < M; j++) {
      var o = j * D, d2 = 0;
      for (k = 0; k < D; k++) { var e = z[zo + k] - (X0[o + k] + t * Dl[o + k]); d2 += e * e; }
      var lg = -d2 * inv;
      logit[j] = lg;
      if (lg > best) best = lg;
    }
    var wsum = 0;
    for (k = 0; k < D; k++) { accR[k] = 0; accM[k] = 0; }
    for (j = 0; j < M; j++) {
      var x = logit[j] - best;
      if (x < -50) continue;
      var w = Math.exp(x), oj = j * D;
      wsum += w;
      for (k = 0; k < D; k++) { accR[k] += w * Dl[oj + k]; accM[k] += w * (X0[oj + k] + t * Dl[oj + k]); }
    }
    for (k = 0; k < D; k++) out[zo + k] = accR[k] / wsum + G * (z[zo + k] - accM[k] / wsum);
  }
}

/* one forecast step: Euler from t = 0 to t = 1, in place */
function flow(z, B, bank, smin, sig, steps, buf, logit) {
  var h = 1 / steps, n = B * bank.D;
  for (var i = 0; i < steps; i++) {
    velocity(z, B, i * h, bank, smin, sig, buf, logit);
    for (var q = 0; q < n; q++) z[q] += h * buf[q];
  }
}

/* sample CRPS of S samples (stride D, newest block of d coordinates) against y, averaged over coordinates */
function crps(Z, S, D, d, y, yo) {
  var tot = 0;
  for (var k = 0; k < d; k++) {
    var c = D - d + k, t1 = 0, t2 = 0, i, j;
    for (i = 0; i < S; i++) t1 += Math.abs(Z[i * D + c] - y[yo + k]);
    for (i = 0; i < S; i++) for (j = 0; j < S; j++) t2 += Math.abs(Z[i * D + c] - Z[j * D + c]);
    tot += t1 / S - 0.5 * t2 / (S * S);
  }
  return tot / d;
}

function quantile(sorted, q) {
  var pos = q * (sorted.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/* Among the bandwidth pairs, best one-step score first, take the first whose multi-step forecast stays bounded:
   a short rollout (up to 50 steps, 8 particles) from the end of the fitting rows must stay within twice the most
   extreme standardized value seen in the fitting rows (and at least 8 standard deviations). A small sigma_min with a
   large sigma can score well on one step and still blow up when steps compound. */
function pickStable(sel, y, d, mu, sd, L, s, nFit, H, steps, seed, progress) {
  var order = sel.scores.filter(function (x) { return isFinite(x.crps); }).sort(function (a, b) { return a.crps - b.crps; });
  var e = embed(y, 0, nFit, d, mu, sd, L, s), start = e.E.subarray((e.N - 1) * e.D, e.N * e.D), K = Math.max(1, Math.min(H, 50));
  var lim = 8, j, k;
  for (j = 0; j < nFit; j++) for (k = 0; k < d; k++) lim = Math.max(lim, 2 * Math.abs((y[j * d + k] - mu[k]) / sd[k]));
  for (var c = 0; c < order.length; c++) {
    var ro = rolloutRaw(start, sel.fitBank, K, 8, order[c].sigmaMin, order[c].sigma, steps, seed + 500 + c), ok = true;
    for (var i = 0; i < ro.length && ok; i++) if (!(Math.abs(ro[i]) <= lim)) ok = false;
    if (ok) { order[c].stable = true; return order[c]; }
    order[c].stable = false;
    if (progress) progress({ phase: 'stability', done: c + 1, total: order.length });
  }
  throw new Error('Every bandwidth setting made the forecast blow up on the end of train.txt. Try fewer delays, or check the data for outliers.');
}
/* standardized rollout, for the stability check: returns all particle coordinates after each step */
function rolloutRaw(start, bank, K, S, smin, sig, steps, seed) {
  var D = bank.D, fr = makeRng(seed), z = new Float64Array(S * D), fb = new Float64Array(S * D), logit = new Float64Array(bank.M), out = new Float64Array(K * S * D), i, k;
  for (i = 0; i < S; i++) for (k = 0; k < D; k++) z[i * D + k] = start[k] + smin * fr.normal();
  for (var h = 0; h < K; h++) { flow(z, S, bank, smin, sig, steps, fb, logit); out.set(z, h * S * D); if (!isFinite(z[0])) break; }
  return out;
}

/* ---------- the whole pipeline ---------- */
function run(opt, progress) {
  var y = opt.train, T = opt.T, d = opt.d, L = opt.lags || 1, s = opt.lagStep || 1;
  var S = opt.nSamples || 50, steps = opt.odeSteps || 100, valFrac = opt.valFrac || 0.2;
  var gMin = opt.sigmaMinGrid || [0.01, 0.03, 0.1], gSig = opt.sigmaGrid || [0.01, 0.03, 0.1];
  var H = opt.test ? opt.H : opt.horizon, span = (L - 1) * s;
  var nFit = Math.floor(T * (1 - valFrac));
  if (nFit - span - 1 < 0 || nFit - span < 3 || T - nFit < 2)
    throw new Error('train.txt has ' + T + ' rows, too few for a delay window of ' + span + ' steps. Use more data or smaller lags.');
  var st = stats(y, T, d), mu = st.mu, sd = st.sd;

  /* 1. bandwidths by one-step validation CRPS; this step scales with the fitting rows only, so the validation rows
        play no part in it */
  var stF = stats(y, nFit, d);
  var fitBank = makeBank(embed(y, 0, nFit, d, stF.mu, stF.sd, L, s));
  var val = embed(y, nFit - span - 1, T, d, stF.mu, stF.sd, L, s), D = val.D;
  var nPairs = val.N - 1, Sv = 8, rng = makeRng(opt.seed || 0), pairs = [];
  for (var p = 0; p < nPairs; p++) pairs.push(p);
  for (p = nPairs - 1; p > 0; p--) { var r = Math.floor(rng.uni() * (p + 1)), tmp = pairs[p]; pairs[p] = pairs[r]; pairs[r] = tmp; }
  pairs = pairs.slice(0, Math.min(100, nPairs));
  var V = pairs.length, logit = new Float64Array(Math.max(fitBank.M, T)), scores = [], best = null;
  var total = gMin.length * gSig.length, done = 0;
  for (var a = 0; a < gMin.length; a++) for (var b = 0; b < gSig.length; b++) {
    var smin = gMin[a], sig = gSig[b], vr = makeRng((opt.seed || 0) + 1 + done);
    var Z = new Float64Array(V * Sv * D), buf = new Float64Array(V * Sv * D);
    for (var v = 0; v < V; v++) for (var i = 0; i < Sv; i++) for (var k = 0; k < D; k++)
      Z[(v * Sv + i) * D + k] = val.E[pairs[v] * D + k] + smin * vr.normal();
    flow(Z, V * Sv, fitBank, smin, sig, steps, buf, logit);
    var sc = 0;
    for (v = 0; v < V; v++) sc += crps(Z.subarray(v * Sv * D, (v + 1) * Sv * D), Sv, D, d, val.E, (pairs[v] + 1) * D + D - d);
    sc /= V;
    if (!isFinite(sc)) sc = Infinity;                 /* a diverging setting never wins */
    scores.push({ sigmaMin: smin, sigma: sig, crps: sc });
    if (!best || sc < best.crps) best = scores[scores.length - 1];
    done++;
    progress({ phase: 'select', done: done, total: total, sigmaMin: smin, sigma: sig });
  }

  best = pickStable({ scores: scores, fitBank: fitBank }, y, d, stF.mu, stF.sd, L, s, nFit, H, steps, opt.seed || 0, progress);

  /* 2. full memory bank, particle rollout */
  var emb = embed(y, 0, T, d, mu, sd, L, s), bank = makeBank(emb);
  var fr = makeRng((opt.seed || 0) + 1000), z = new Float64Array(S * D), fb = new Float64Array(S * D);
  var last = (emb.N - 1) * D;
  for (i = 0; i < S; i++) for (k = 0; k < D; k++) z[i * D + k] = emb.E[last + k] + best.sigmaMin * fr.normal();
  var mean = new Float64Array(H * d), q10 = new Float64Array(H * d), q90 = new Float64Array(H * d);
  var col = new Float64Array(S), mse = 0, crpsSum = 0, raw = new Float64Array(S * D);
  logit = new Float64Array(bank.M);
  for (var hh = 0; hh < H; hh++) {
    flow(z, S, bank, best.sigmaMin, best.sigma, steps, fb, logit);
    for (k = 0; k < d; k++) {
      var c = D - d + k, m = 0;
      for (i = 0; i < S; i++) { col[i] = z[i * D + c] * sd[k] + mu[k]; raw[i * D + c] = col[i]; m += col[i]; }
      m /= S;
      var sorted = Array.prototype.slice.call(col).sort(function (u, w) { return u - w; });
      mean[hh * d + k] = m; q10[hh * d + k] = quantile(sorted, 0.1); q90[hh * d + k] = quantile(sorted, 0.9);
      if (opt.test) { var e = m - opt.test[hh * d + k]; mse += e * e; }
    }
    if (opt.test) crpsSum += crps(raw, S, D, d, opt.test, hh * d);
    if (hh % 5 === 4 || hh === H - 1) progress({ phase: 'forecast', done: hh + 1, total: H });
  }
  for (i = 0; i < H * d; i++) {
    var kk = i % d, lim = 50 * sd[kk];
    if (!isFinite(mean[i]) || !isFinite(q10[i]) || !isFinite(q90[i]) || Math.abs(q10[i] - mu[kk]) > lim || Math.abs(q90[i] - mu[kk]) > lim)
      throw new Error('The forecast diverged. Try fewer lags or more Euler steps per forecast step in Options, or check the data for outliers.');
  }
  var res = { mean: mean, q10: q10, q90: q90, H: H, d: d, sigmaMin: best.sigmaMin, sigma: best.sigma,
              valCrps: best.crps, scores: scores, M: bank.M };
  if (opt.test) { res.mse = mse / (H * d); res.crps = crpsSum / H; }
  return res;
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof module === 'undefined') {
  self.onmessage = function (ev) {
    try {
      var t0 = Date.now();
      var res = run(ev.data, function (p) { self.postMessage({ type: 'progress', p: p }); });
      res.seconds = (Date.now() - t0) / 1000;
      self.postMessage({ type: 'result', res: res });
    } catch (err) {
      self.postMessage({ type: 'error', message: err.message || String(err) });
    }
  };
}
if (typeof module !== 'undefined') module.exports = { run: run, embed: embed, makeBank: makeBank, velocity: velocity, stats: stats };

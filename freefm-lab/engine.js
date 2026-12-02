/* FreeFM Lab engine: FreeFM in a Web Worker, plus the evidence the app shows.
   The forecaster is the same algorithm as freefm_lab.py (freefm_forecast) and freeFMblog/lab/freefm-worker.js
   (here the tuning step also scales with the rows before its validation window only):
   standardize -> delay-embed -> choose (sigma_min, sigma) by one-step CRPS on the last 20% of train ->
   rebuild the memory bank from all of train -> roll out a particle ensemble with the closed-form velocity
     v(t, z) = sum_j alpha_j(t, z) [Delta_j + G_t (z - m_t^j)],  alpha = softmax(-|z - m_t^j|^2 / 2 c_t^2).
   On top of the forecast it returns:
     - attribution: for every forecast step, the attention weights alpha_j averaged over the Euler path and the
       particles, so each step can be traced to the past transitions (moments in train.txt) it was computed from;
     - familiarity: distance from the latest state to its nearest past state, against the nearest-neighbour
       distances of past states among themselves;
     - band check: coverage of the 10-90% band on test.txt, or, without test.txt, on a backtest that repeats the
       whole procedure on the part of train.txt before the backtest window;
     - baselines (with test.txt), all fitted on train.txt: train mean, last value held flat, repeating the last
       cycle when the series has one (period from the autocorrelation), and an automatic ARIMA per column.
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

/* ---------- the closed-form field ----------
   att (optional): { acc: Float64Array(M), scale, neff } accumulates scale * alpha_j for every particle, and
   the sum over particles of the effective number of transitions 1 / sum_j alpha_j^2. */
function velocity(z, B, t, bank, smin, sig, out, logit, att) {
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
      if (x < -50) { logit[j] = 0; continue; }
      var w = Math.exp(x), oj = j * D;
      logit[j] = w;
      wsum += w;
      for (k = 0; k < D; k++) { accR[k] += w * Dl[oj + k]; accM[k] += w * (X0[oj + k] + t * Dl[oj + k]); }
    }
    for (k = 0; k < D; k++) out[zo + k] = accR[k] / wsum + G * (z[zo + k] - accM[k] / wsum);
    if (att) {
      var sq = 0, f = att.scale / wsum;
      for (j = 0; j < M; j++) if (logit[j] > 0) { var a = logit[j] / wsum; att.acc[j] += f * logit[j]; sq += a * a; }
      att.neff += 1 / sq;
    }
  }
}

/* one forecast step: Euler from t = 0 to t = 1, in place */
function flow(z, B, bank, smin, sig, steps, buf, logit, att) {
  var h = 1 / steps, n = B * bank.D;
  for (var i = 0; i < steps; i++) {
    velocity(z, B, i * h, bank, smin, sig, buf, logit, att);
    for (var q = 0; q < n; q++) z[q] += h * buf[q];
  }
}

/* sample CRPS of S samples (stride D, newest block of d coordinates) against y, averaged over coordinates;
   perCol (optional) receives each coordinate's CRPS */
function crps(Z, S, D, d, y, yo, perCol) {
  var tot = 0;
  for (var k = 0; k < d; k++) {
    var c = D - d + k, t1 = 0, t2 = 0, i, j;
    for (i = 0; i < S; i++) t1 += Math.abs(Z[i * D + c] - y[yo + k]);
    for (i = 0; i < S; i++) for (j = 0; j < S; j++) t2 += Math.abs(Z[i * D + c] - Z[j * D + c]);
    var ck = t1 / S - 0.5 * t2 / (S * S);
    if (perCol) perCol[k] += ck;
    tot += ck;
  }
  return tot / d;
}

function quantile(sorted, q) {
  var pos = q * (sorted.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}


/* ---------- pieces of the pipeline ---------- */
function checkSizes(T, L, s, valFrac) {
  var span = (L - 1) * s, nFit = Math.floor(T * (1 - valFrac));
  if (nFit - span - 1 < 0 || nFit - span < 3 || T - nFit < 2)
    throw new Error('train.txt has ' + T + ' rows, too few for a delay window of ' + span + ' steps. Use more data or fewer delays.');
  return { span: span, nFit: nFit };
}

/* choose (sigma_min, sigma) by one-step validation CRPS on rows [nFit, T) with a bank built from rows [0, nFit) */
function selectBandwidths(y, T, d, mu, sd, L, s, nFit, steps, seed, gMin, gSig, nPairs, Sv, progress) {
  var span = (L - 1) * s;
  var fitBank = makeBank(embed(y, 0, nFit, d, mu, sd, L, s));
  var val = embed(y, nFit - span - 1, T, d, mu, sd, L, s), D = val.D;
  var nP = val.N - 1, rng = makeRng(seed), pairs = [], p;
  for (p = 0; p < nP; p++) pairs.push(p);
  for (p = nP - 1; p > 0; p--) { var r = Math.floor(rng.uni() * (p + 1)), tmp = pairs[p]; pairs[p] = pairs[r]; pairs[r] = tmp; }
  pairs = pairs.slice(0, Math.min(nPairs, nP));
  var V = pairs.length, logit = new Float64Array(Math.max(fitBank.M, 1)), scores = [], best = null;
  var total = gMin.length * gSig.length, done = 0;
  for (var a = 0; a < gMin.length; a++) for (var b = 0; b < gSig.length; b++) {
    var smin = gMin[a], sig = gSig[b], vr = makeRng(seed + 1 + done);
    var Z = new Float64Array(V * Sv * D), buf = new Float64Array(V * Sv * D), v, i, k;
    for (v = 0; v < V; v++) for (i = 0; i < Sv; i++) for (k = 0; k < D; k++)
      Z[(v * Sv + i) * D + k] = val.E[pairs[v] * D + k] + smin * vr.normal();
    flow(Z, V * Sv, fitBank, smin, sig, steps, buf, logit);
    var sc = 0;
    for (v = 0; v < V; v++) sc += crps(Z.subarray(v * Sv * D, (v + 1) * Sv * D), Sv, D, d, val.E, (pairs[v] + 1) * D + D - d);
    sc /= V;
    if (!isFinite(sc)) sc = Infinity;                 /* a diverging setting never wins */
    scores.push({ sigmaMin: smin, sigma: sig, crps: sc });
    if (!best || sc < best.crps) best = scores[scores.length - 1];
    done++;
    if (progress) progress({ phase: 'select', done: done, total: total });
  }
  return { best: best, scores: scores, fitBank: fitBank };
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
/* choose (sigma_min, sigma) from rows [0, T) of y and nothing after: the scale and the stability limit come from the
   fitting rows [0, nFit), and the one-step CRPS is measured on the validation rows [nFit, T) */
function tune(y, T, d, L, s, valFrac, steps, seed, gMin, gSig, nPairs, Sv, H, progress) {
  var sz = checkSizes(T, L, s, valFrac), st = stats(y, sz.nFit, d);
  var sel = selectBandwidths(y, T, d, st.mu, st.sd, L, s, sz.nFit, steps, seed, gMin, gSig, nPairs, Sv, progress);
  var best = pickStable(sel, y, d, st.mu, st.sd, L, s, sz.nFit, H, steps, seed, progress);
  return { best: best, scores: sel.scores, nFit: sz.nFit, span: sz.span };
}

/* standardized rollout, for the stability check: returns all particle coordinates after each step */
function rolloutRaw(start, bank, K, S, smin, sig, steps, seed) {
  var D = bank.D, fr = makeRng(seed), z = new Float64Array(S * D), fb = new Float64Array(S * D), logit = new Float64Array(bank.M), out = new Float64Array(K * S * D), i, k;
  for (i = 0; i < S; i++) for (k = 0; k < D; k++) z[i * D + k] = start[k] + smin * fr.normal();
  for (var h = 0; h < K; h++) { flow(z, S, bank, smin, sig, steps, fb, logit); out.set(z, h * S * D); if (!isFinite(z[0])) break; }
  return out;
}

/* roll S particles forward H steps from the embedded state start; returns mean / q10 / q90 (H x d, raw units),
   the raw samples (H x S x d) and, when att is true, the attribution of every step */
function rollout(start, bank, H, S, d, mu, sd, smin, sig, steps, seed, att, progress, phase) {
  var D = bank.D, fr = makeRng(seed), z = new Float64Array(S * D), fb = new Float64Array(S * D), i, k;
  for (i = 0; i < S; i++) for (k = 0; k < D; k++) z[i * D + k] = start[k] + smin * fr.normal();
  var mean = new Float64Array(H * d), q10 = new Float64Array(H * d), q90 = new Float64Array(H * d);
  var samples = new Float64Array(H * S * d), col = new Float64Array(S), logit = new Float64Array(bank.M);
  var steps_att = att ? [] : null, A = att ? { acc: new Float64Array(bank.M), scale: 0, neff: 0 } : null;
  for (var hh = 0; hh < H; hh++) {
    if (A) { A.acc.fill(0); A.scale = 1 / (S * steps); A.neff = 0; }
    flow(z, S, bank, smin, sig, steps, fb, logit, A);
    for (k = 0; k < d; k++) {
      var c = D - d + k, m = 0;
      for (i = 0; i < S; i++) { col[i] = z[i * D + c] * sd[k] + mu[k]; samples[(hh * S + i) * d + k] = col[i]; m += col[i]; }
      m /= S;
      var sorted = Array.prototype.slice.call(col).sort(function (u, w) { return u - w; });
      mean[hh * d + k] = m; q10[hh * d + k] = quantile(sorted, 0.1); q90[hh * d + k] = quantile(sorted, 0.9);
    }
    if (A) steps_att.push(summarizeAttention(A.acc, A.neff / (S * steps)));
    if (progress && (hh % 5 === 4 || hh === H - 1)) progress({ phase: phase, done: hh + 1, total: H });
  }
  for (i = 0; i < H * d; i++) {
    var kk = i % d, lim = 50 * sd[kk];
    if (!isFinite(mean[i]) || !isFinite(q10[i]) || !isFinite(q90[i]) || Math.abs(q10[i] - mu[kk]) > lim || Math.abs(q90[i] - mu[kk]) > lim)
      throw new Error('The forecast diverged. Try fewer delays or more Euler steps, or check the data for outliers.');
  }
  return { mean: mean, q10: q10, q90: q90, samples: samples, att: steps_att };
}

/* the pooled weights of one forecast step: top transitions, how concentrated they are */
function summarizeAttention(acc, neffPath) {
  var M = acc.length, idx = [], j, sum = 0, sq = 0, over1 = 0;
  for (j = 0; j < M; j++) { var a = acc[j]; if (a > 0) { sum += a; sq += a * a; if (a >= 0.01) over1++; idx.push(j); } }
  idx.sort(function (u, v) { return acc[v] - acc[u]; });
  var top = idx.slice(0, 10).map(function (j) { return { j: j, w: acc[j] / sum }; });
  return { top: top, neffPath: neffPath, neffPooled: sum * sum / sq, over1: over1 };
}

/* steps within which states count as "the same situation": the decorrelation time of the data (first lag where the
   mean autocorrelation drops below 1/e), at least the delay window, at most a tenth of train.txt */
function decorrelation(y, T, d, span) {
  var n = Math.min(T, 5000), from = T - n, maxLag = Math.min(500, Math.floor(n / 4)), cols = [], k, i, lag;
  for (k = 0; k < d; k++) {
    var mu = 0; for (i = from; i < T; i++) mu += y[i * d + k]; mu /= n;
    var x = new Float64Array(n), v = 0; for (i = 0; i < n; i++) { x[i] = y[(from + i) * d + k] - mu; v += x[i] * x[i]; }
    cols.push({ x: x, v: v });
  }
  var w = maxLag;
  for (lag = 1; lag <= maxLag; lag++) {
    var a = 0;
    for (k = 0; k < d; k++) { var c = cols[k], s = 0; for (i = 0; i + lag < n; i++) s += c.x[i] * c.x[i + lag]; a += c.v > 0 ? s / c.v : 0; }
    if (a / d < 1 / Math.E) { w = lag; break; }
  }
  return Math.max(span + 1, Math.min(w, Math.floor(T / 10)));
}

/* nearest-neighbour distance of the latest state to genuinely earlier situations (states within w steps of it are
   skipped, a Theiler window), against the same distance for past states among themselves */
function familiarity(bank, last, seed, w) {
  var M = bank.M, D = bank.D, X = bank.X0, j, k, best = Infinity, bestJ = -1;
  w = Math.max(1, Math.min(w || 1, Math.floor(M / 2)));
  for (j = 0; j <= M - w; j++) {
    var d2 = 0, o = j * D;
    for (k = 0; k < D; k++) { var e = X[o + k] - last[k]; d2 += e * e; }
    if (d2 < best) { best = d2; bestJ = j; }
  }
  var rng = makeRng(seed + 7), n = Math.min(400, M), pick = [], ref = [];
  if (n === M) for (j = 0; j < M; j++) pick.push(j);
  else { var seen = {}; while (pick.length < n) { var r = Math.floor(rng.uni() * M); if (!seen[r]) { seen[r] = 1; pick.push(r); } } }
  for (var p = 0; p < pick.length; p++) {
    var i = pick[p], oi = i * D, b2 = Infinity;
    for (j = 0; j < M; j++) {
      if (Math.abs(i - j) < w) continue;
      var e2 = 0, oj = j * D;
      for (k = 0; k < D; k++) { var e = X[oi + k] - X[oj + k]; e2 += e * e; if (e2 >= b2) break; }
      if (e2 < b2) b2 = e2;
    }
    ref.push(Math.sqrt(b2));
  }
  ref.sort(function (u, v) { return u - v; });
  var out = { w: w, dist: Math.sqrt(best), nearest: bestJ, typical: quantile(ref, 0.5), p95: quantile(ref, 0.95), p99: quantile(ref, 0.99), max: ref[ref.length - 1] };
  out.status = out.dist <= out.p95 ? 'familiar' : out.dist <= out.p99 ? 'unusual' : 'unfamiliar';
  return out;
}

/* period of the strongest cycle in column k of y (rows [0, T)), from the autocorrelation; 0 if none */
function detectPeriod(y, T, d, k) {
  var n = Math.min(T, 5000), from = T - n, mu = 0, i, lag;
  for (i = from; i < T; i++) mu += y[i * d + k];
  mu /= n;
  var x = new Float64Array(n), v = 0;
  for (i = 0; i < n; i++) { x[i] = y[(from + i) * d + k] - mu; v += x[i] * x[i]; }
  if (v <= 0) return 0;
  var maxLag = Math.min(Math.floor(n / 3), 2000), acf = new Float64Array(maxLag + 2);
  for (lag = 1; lag <= maxLag + 1; lag++) { var s = 0; for (i = 0; i + lag < n; i++) s += x[i] * x[i + lag]; acf[lag] = s / v; }
  var bestLag = 0, bestVal = 0.3;                         /* a cycle must explain a fair share of the variance */
  for (lag = 2; lag <= maxLag; lag++)
    if (acf[lag] > acf[lag - 1] && acf[lag] >= acf[lag + 1] && acf[lag] > bestVal) { bestVal = acf[lag]; bestLag = lag; }
  return bestLag;
}

/* ---------- ARIMA baseline (fitted on train.txt only) ----------
   Per column, on at most the last ARIMA_MAXN rows: the number of differences d (0, 1 or 2) by repeated KPSS
   level-stationarity tests at the 5% level, as in auto.arima; then p, q in 0..3 by AICc, with a mean when d = 0 (always:
   the conditional likelihood barely sees a missing mean, so it must not be optional), a drift tried both ways when d = 1,
   and no constant when d = 2. Estimation by conditional sum of squares, every model
   conditioning on the same first ARIMA_MAXP values so that AICc values are comparable; stationarity and invertibility
   are built in by parametrising both polynomials through partial autocorrelations in (-1, 1). Forecasts are
   undifferenced back to the data's scale; the 80% interval comes from the psi-weights. */
var ARIMA_MAXN = 2000, ARIMA_MAXP = 3, ARIMA_MAXQ = 3, KPSS_CRIT_5 = 0.463, Z90 = 1.2815515655446004;

/* KPSS statistic for level stationarity, Bartlett long-run variance with lag floor(3 sqrt(n) / 13) */
function kpssLevel(x) {
  var n = x.length, mu = 0, i, k;
  for (i = 0; i < n; i++) mu += x[i];
  mu /= n;
  var S = 0, eta = 0, s2 = 0, e = new Float64Array(n);
  for (i = 0; i < n; i++) { e[i] = x[i] - mu; S += e[i]; eta += S * S; s2 += e[i] * e[i]; }
  var l = Math.floor(3 * Math.sqrt(n) / 13);
  for (k = 1; k <= l; k++) { var g = 0; for (i = k; i < n; i++) g += e[i] * e[i - k]; s2 += 2 * (1 - k / (l + 1)) * g; }
  s2 /= n;
  return s2 > 0 ? eta / (n * n * s2) : 0;
}
function diff1(x) { var o = new Float64Array(x.length - 1); for (var i = 1; i < x.length; i++) o[i - 1] = x[i] - x[i - 1]; return o; }

/* unconstrained u -> coefficients a with 1 - sum_j a_j z^j free of roots in the closed unit disc (Durbin-Levinson
   recursion on partial autocorrelations tanh(u_k)) */
function pacfToCoef(u) {
  var m = u.length, a = new Float64Array(m), tmp = new Float64Array(m), k, j;
  for (k = 0; k < m; k++) {
    var r = Math.tanh(u[k]);
    for (j = 0; j < k; j++) tmp[j] = a[j] - r * a[k - 1 - j];
    for (j = 0; j < k; j++) a[j] = tmp[j];
    a[k] = r;
  }
  return a;
}

/* residuals of (w_t - mu) = sum_i phi_i (w_{t-i} - mu) + e_t + sum_j theta_j e_{t-j}, for t >= m0 (e_t = 0 before) */
function cssResid(w, mu, phi, theta, m0, e) {
  var n = w.length, p = phi.length, q = theta.length, ss = 0, t, i, j;
  for (t = 0; t < n; t++) {
    if (t < m0) { e[t] = 0; continue; }
    var v = w[t] - mu;
    for (i = 0; i < p; i++) v -= phi[i] * (w[t - 1 - i] - mu);
    for (j = 0; j < q; j++) v -= theta[j] * e[t - 1 - j];
    e[t] = v; ss += v * v;
  }
  return ss;
}

/* solve A x = b (small dense system) by Gaussian elimination with partial pivoting; null if singular */
function solveLin(A, b) {
  var n = b.length, M = A.map(function (r, i) { return r.slice().concat([b[i]]); }), i, j, k;
  for (k = 0; k < n; k++) {
    var piv = k; for (i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[piv][k])) piv = i;
    if (!(Math.abs(M[piv][k]) > 1e-300)) return null;
    var tmp = M[k]; M[k] = M[piv]; M[piv] = tmp;
    for (i = k + 1; i < n; i++) { var f = M[i][k] / M[k][k]; for (j = k; j <= n; j++) M[i][j] -= f * M[k][j]; }
  }
  var x = new Array(n);
  for (i = n - 1; i >= 0; i--) { var sm = M[i][n]; for (j = i + 1; j < n; j++) sm -= M[i][j] * x[j]; x[i] = sm / M[i][i]; }
  return x;
}

/* least squares: coefficients of y on the columns of X (rows of X are observations) */
function ols(X, y) {
  var m = X[0].length, A = [], b = new Array(m).fill(0), i, j, t;
  for (i = 0; i < m; i++) A.push(new Array(m).fill(0));
  for (t = 0; t < X.length; t++) for (i = 0; i < m; i++) { b[i] += X[t][i] * y[t]; for (j = 0; j < m; j++) A[i][j] += X[t][i] * X[t][j]; }
  for (i = 0; i < m; i++) A[i][i] += 1e-10 * (A[i][i] + 1e-12);
  return solveLin(A, b);
}

/* inverse of pacfToCoef: coefficients -> unconstrained u (partial autocorrelations clipped inside (-1, 1)) */
function coefToU(a) {
  var m = a.length, cur = Array.prototype.slice.call(a), u = new Array(m), k, j;
  for (k = m - 1; k >= 0; k--) {
    var r = Math.max(-0.98, Math.min(0.98, cur[k])), prev = new Array(k);
    for (j = 0; j < k; j++) prev[j] = (cur[j] + r * cur[k - 1 - j]) / (1 - r * r);
    u[k] = 0.5 * Math.log((1 + r) / (1 - r));
    cur = prev;
  }
  return u;
}

/* Hannan-Rissanen starting values: a long autoregression gives residual estimates, then w is regressed on its own
   lags and the lagged residuals */
function hannanRissanen(w, p, q, mu) {
  var n = w.length, x = new Float64Array(n), t, i, j;
  for (t = 0; t < n; t++) x[t] = w[t] - mu;
  var m = Math.max(p + q, Math.min(20, Math.floor(n / 10))), ehat = new Float64Array(n);
  if (q > 0 && n > 3 * m + 10) {
    var X = [], Y = [];
    for (t = m; t < n; t++) { var row = []; for (i = 1; i <= m; i++) row.push(x[t - i]); X.push(row); Y.push(x[t]); }
    var c = ols(X, Y);
    if (c) for (t = m; t < n; t++) { var v = x[t]; for (i = 1; i <= m; i++) v -= c[i - 1] * x[t - i]; ehat[t] = v; }
  }
  var s0 = Math.max(p, q > 0 ? m + q : 0), X2 = [], Y2 = [];
  if (n - s0 < 3 * (p + q) + 10) return null;
  for (t = s0; t < n; t++) { var r2 = []; for (i = 1; i <= p; i++) r2.push(x[t - i]); for (j = 1; j <= q; j++) r2.push(ehat[t - j]); X2.push(r2); Y2.push(x[t]); }
  var b = ols(X2, Y2); if (!b) return null;
  return coefToU(b.slice(0, p)).concat(coefToU(b.slice(p).map(function (th) { return -th; })));
}

/* Levenberg-Marquardt on a residual function res(x) -> Float64Array, with a forward-difference Jacobian */
function levMar(res, x0, maxIter) {
  var x = x0.slice(), n = x.length, r = res(x), ss = 0, i, j, t, lam = 1e-3;
  for (t = 0; t < r.length; t++) ss += r[t] * r[t];
  if (!isFinite(ss)) return { x: x, f: Infinity };
  for (var it = 0; it < maxIter; it++) {
    var J = [];
    for (j = 0; j < n; j++) {
      var h = 1e-6 * Math.max(1, Math.abs(x[j])), xp = x.slice(); xp[j] += h;
      var rp = res(xp), col = new Float64Array(r.length);
      for (t = 0; t < r.length; t++) col[t] = (rp[t] - r[t]) / h;
      J.push(col);
    }
    var A = [], g = new Array(n).fill(0);
    for (i = 0; i < n; i++) { A.push(new Array(n).fill(0)); for (t = 0; t < r.length; t++) g[i] += J[i][t] * r[t]; }
    for (i = 0; i < n; i++) for (j = i; j < n; j++) { var sm = 0; for (t = 0; t < r.length; t++) sm += J[i][t] * J[j][t]; A[i][j] = A[j][i] = sm; }
    var improved = false;
    for (var tries = 0; tries < 12; tries++) {
      var Al = A.map(function (row, k) { var c = row.slice(); c[k] += lam * (row[k] + 1e-12); return c; });
      var dx = solveLin(Al, g.map(function (v) { return -v; }));
      if (!dx) { lam *= 10; continue; }
      var xn = x.map(function (v, k) { return v + dx[k]; }), rn = res(xn), sn = 0;
      for (t = 0; t < rn.length; t++) sn += rn[t] * rn[t];
      if (isFinite(sn) && sn < ss) {
        var rel = (ss - sn) / ss; x = xn; r = rn; ss = sn; lam = Math.max(lam / 3, 1e-12); improved = true;
        if (rel < 1e-13) return { x: x, f: ss };
        break;
      }
      lam *= 4;
    }
    if (!improved) break;
  }
  return { x: x, f: ss };
}

/* fit ARIMA(p, d, q) by CSS to the differenced series w; returns the model with its AICc. Starts: zero,
   Hannan-Rissanen, and any warm starts given (the fitted smaller models with a zero partial autocorrelation appended,
   which reproduce those models exactly, so a larger model never fits worse than a smaller one); the best fit is kept. */
function arimaFit(w, p, q, withConst, warm) {
  var n = w.length, m0 = ARIMA_MAXP, neff = n - m0, e = new Float64Array(n), mw = 0, sw = 0, i;
  for (i = 0; i < n; i++) mw += w[i];
  mw /= n;
  for (i = 0; i < n; i++) sw += (w[i] - mw) * (w[i] - mw);
  sw = Math.sqrt(sw / n) || 1;
  function unpack(x) {
    var phi = pacfToCoef(x.slice(0, p)), a = pacfToCoef(x.slice(p, p + q)), theta = new Float64Array(q);
    for (var j = 0; j < q; j++) theta[j] = -a[j];
    return { phi: phi, theta: theta, mu: withConst ? mw + sw * x[p + q] : 0 };
  }
  function res(x) { var m = unpack(x); cssResid(w, m.mu, m.phi, m.theta, m0, e); return e.slice(m0); }
  var dim = p + q + (withConst ? 1 : 0), best = { x: [], f: Infinity }, starts = [new Array(dim).fill(0)];
  var hr = (p + q > 0) ? hannanRissanen(w, p, q, withConst ? mw : 0) : null;
  if (hr) starts.push(withConst ? hr.concat([0]) : hr);
  (warm || []).forEach(function (x0) { if (x0 && x0.length === dim) starts.push(x0.slice()); });
  if (dim === 0) best = { x: [], f: cssResid(w, 0, [], [], m0, e) };
  else starts.forEach(function (x0) { var r = levMar(res, x0, 400); if (r.f < best.f) best = r; });
  var mod = unpack(best.x), ss = cssResid(w, mod.mu, mod.phi, mod.theta, m0, e), s2 = ss / neff;
  var k = dim + 1, ll = -0.5 * neff * (Math.log(2 * Math.PI * s2) + 1);
  mod.p = p; mod.q = q; mod.constant = withConst; mod.sigma2 = s2; mod.resid = e; mod.ss = ss; mod.x = best.x.slice();
  mod.aicc = -2 * ll + 2 * k + (neff - k - 1 > 0 ? 2 * k * (k + 1) / (neff - k - 1) : Infinity);
  return mod;
}

/* automatic ARIMA on one column x; forecast H steps: mean, q10, q90 */
function arimaAuto(xFull, H) {
  var x = xFull.length > ARIMA_MAXN ? xFull.subarray(xFull.length - ARIMA_MAXN) : xFull;
  var levels = [x], dd = 0;
  while (dd < 2 && levels[dd].length > 20 && kpssLevel(levels[dd]) > KPSS_CRIT_5) { levels.push(diff1(levels[dd])); dd++; }
  var w = levels[dd], best = null, p, q, c, fitted = {};
  /* warm start from a fitted smaller model: insert a zero partial autocorrelation at the new AR or MA position */
  function grow(m, addAR) {
    if (!m) return null;
    var ar = m.x.slice(0, m.p), ma = m.x.slice(m.p, m.p + m.q), rest = m.x.slice(m.p + m.q);
    return (addAR ? ar.concat([0]) : ar).concat(addAR ? ma : ma.concat([0])).concat(rest);
  }
  for (p = 0; p <= ARIMA_MAXP; p++) for (q = 0; q <= ARIMA_MAXQ; q++) for (c = 0; c < 2; c++) {
    if ((dd === 0 && c === 0) || (dd === 2 && c === 1)) continue;
    if (w.length - ARIMA_MAXP <= p + q + 3) continue;
    var m = arimaFit(w, p, q, c === 1, [grow(fitted[(p - 1) + ',' + q + ',' + c], true), grow(fitted[p + ',' + (q - 1) + ',' + c], false)]);
    fitted[p + ',' + q + ',' + c] = m;
    if (!best || m.aicc < best.aicc) best = m;
  }
  /* forecast the differenced series, then undifference */
  var n = w.length, P = best.p, Q = best.q, ext = new Float64Array(n + H), fw = new Float64Array(H), h, i, j;
  ext.set(w);
  for (h = 0; h < H; h++) {
    var t = n + h, v = best.mu;
    for (i = 0; i < P; i++) v += best.phi[i] * (ext[t - 1 - i] - best.mu);
    for (j = 0; j < Q; j++) { var tj = t - 1 - j; if (tj < n) v += best.theta[j] * best.resid[tj]; }
    ext[t] = v; fw[h] = v;
  }
  var cur = fw;
  for (var lev = dd - 1; lev >= 0; lev--) {
    var base = levels[lev], acc = base[base.length - 1], out = new Float64Array(H);
    for (h = 0; h < H; h++) { acc += cur[h]; out[h] = acc; }
    cur = out;
  }
  /* psi-weights of phi(B)(1 - B)^d y = theta(B) e */
  var A = [1]; for (i = 0; i < P; i++) A.push(-best.phi[i]);
  for (var r = 0; r < dd; r++) { var B2 = A.concat([0]); for (i = A.length; i >= 1; i--) B2[i] -= A[i - 1]; A = B2; }
  var phiStar = A.slice(1).map(function (a) { return -a; }), psi = new Float64Array(H), cum = 0;
  psi[0] = 1;
  for (j = 1; j < H; j++) {
    var s = j <= Q ? best.theta[j - 1] : 0;
    for (i = 1; i <= Math.min(j, phiStar.length); i++) s += phiStar[i - 1] * psi[j - i];
    psi[j] = s;
  }
  var q10 = new Float64Array(H), q90 = new Float64Array(H);
  for (h = 0; h < H; h++) { cum += psi[h] * psi[h]; var sdh = Math.sqrt(best.sigma2 * cum); q10[h] = cur[h] - Z90 * sdh; q90[h] = cur[h] + Z90 * sdh; }
  return { mean: cur, q10: q10, q90: q90, order: [best.p, dd, best.q], constant: best.constant, phi: Array.from(best.phi), theta: Array.from(best.theta),
           mu: best.mu, sigma2: best.sigma2, aicc: best.aicc, nUsed: x.length };
}

/* baselines on test: train mean, last value, repeat last cycle, automatic ARIMA; RMSE per column */
function baselines(y, T, d, test, H) {
  var out = [], k, i;
  function rmse(pred) {
    var r = new Float64Array(d);
    for (k = 0; k < d; k++) { var s = 0; for (i = 0; i < H; i++) { var e = pred(i, k) - test[i * d + k]; s += e * e; } r[k] = Math.sqrt(s / H); }
    return r;
  }
  var mu = new Float64Array(d);
  for (i = 0; i < T; i++) for (k = 0; k < d; k++) mu[k] += y[i * d + k] / T;
  out.push({ id: 'mean', rmse: rmse(function (i, k) { return mu[k]; }) });
  out.push({ id: 'last', rmse: rmse(function (i, k) { return y[(T - 1) * d + k]; }) });
  var P = [], any = false;
  for (k = 0; k < d; k++) { P.push(detectPeriod(y, T, d, k)); if (P[k] > 1) any = true; }
  if (any) out.push({ id: 'cycle', period: P, rmse: rmse(function (i, k) {
    var p = P[k]; if (p < 2) return y[(T - 1) * d + k];          /* no cycle in this column: last value */
    return y[(T - p + (i % p)) * d + k];
  }) });
  var fits = [], col = new Float64Array(T);
  for (k = 0; k < d; k++) { for (i = 0; i < T; i++) col[i] = y[i * d + k]; fits.push(arimaAuto(col, H)); }
  var cov = new Float64Array(d);
  for (k = 0; k < d; k++) { var hit = 0; for (i = 0; i < H; i++) { var v = test[i * d + k]; if (v >= fits[k].q10[i] && v <= fits[k].q90[i]) hit++; } cov[k] = hit / H; }
  out.push({ id: 'arima', orders: fits.map(function (f) { return f.order; }), constants: fits.map(function (f) { return f.constant; }),
             coverage: cov, rmse: rmse(function (i, k) { return fits[k].mean[i]; }) });
  return out;
}

function coverage(test, q10, q90, H, d) {
  var c = new Float64Array(d), k, i;
  for (k = 0; k < d; k++) { var n = 0; for (i = 0; i < H; i++) { var v = test[i * d + k]; if (v >= q10[i * d + k] && v <= q90[i * d + k]) n++; } c[k] = n / H; }
  return c;
}

/* ---------- the whole pipeline ---------- */
function run(opt, progress) {
  var y = opt.train, T = opt.T, d = opt.d, L = opt.lags || 1, s = opt.lagStep || 1, seed = opt.seed || 0;
  var S = opt.nSamples || 50, steps = opt.odeSteps || 100, valFrac = opt.valFrac || 0.2;
  var gMin = opt.sigmaMinGrid || [0.01, 0.03, 0.1], gSig = opt.sigmaGrid || [0.01, 0.03, 0.1];
  var H = opt.test ? opt.H : opt.horizon, sz = checkSizes(T, L, s, valFrac), nFit = sz.nFit, i, k;

  /* 1. bandwidths by one-step validation CRPS, using train.txt only */
  var tn = tune(y, T, d, L, s, valFrac, steps, seed, gMin, gSig, 100, 8, H, progress), best = tn.best;

  /* 2. full memory bank (scaled with all of train.txt, all of which is known when forecasting), familiarity of the
        latest state, particle rollout with attribution */
  var st = stats(y, T, d), mu = st.mu, sd = st.sd;
  var full = embed(y, 0, T, d, mu, sd, L, s), emb = makeBank(full);
  var last = full.E.subarray((full.N - 1) * full.D, full.N * full.D);
  progress({ phase: 'familiar', done: 0, total: 1 });
  var fam = familiarity(emb, last, seed, decorrelation(y, T, d, sz.span));
  fam.nearestRow = fam.nearest + sz.span + 1;
  var ro = rollout(last, emb, H, S, d, mu, sd, best.sigmaMin, best.sigma, steps, seed + 1000, true, progress, 'forecast');
  var att = ro.att.map(function (a) {
    return { neffPath: a.neffPath, neffPooled: a.neffPooled, over1: a.over1,
             top: a.top.map(function (t) { return { row: t.j + sz.span + 1, w: t.w }; }) };   /* row: the value that came next */
  });
  var res = { mean: ro.mean, q10: ro.q10, q90: ro.q90, H: H, d: d, T: T, sigmaMin: best.sigmaMin, sigma: best.sigma,
              valCrps: best.crps, scores: tn.scores, unstable: tn.scores.filter(function (x) { return x.stable === false; }).length, M: emb.M, span: sz.span, lags: L, lagStep: s,
              familiarity: fam, attribution: att, sd: Array.prototype.slice.call(sd) };

  /* 3. scores against test.txt, or a backtest on the end of train.txt */
  if (opt.test) {
    var mse = 0, crpsSum = 0, perCol = new Float64Array(d), rmseCol = new Float64Array(d), raw = new Float64Array(S * L * d), Dd = L * d;
    for (var hh = 0; hh < H; hh++) {
      for (i = 0; i < S; i++) for (k = 0; k < d; k++) raw[i * Dd + Dd - d + k] = ro.samples[(hh * S + i) * d + k];
      crpsSum += crps(raw, S, Dd, d, opt.test, hh * d, perCol);
      for (k = 0; k < d; k++) { var e = ro.mean[hh * d + k] - opt.test[hh * d + k]; mse += e * e; rmseCol[k] += e * e; }
    }
    for (k = 0; k < d; k++) { rmseCol[k] = Math.sqrt(rmseCol[k] / H); perCol[k] /= H; }
    res.mse = mse / (H * d); res.crps = crpsSum / H; res.crpsCol = perCol; res.rmseCol = rmseCol;
    res.coverage = coverage(opt.test, ro.q10, ro.q90, H, d); res.coverageOn = 'test';
    if (progress) progress({ phase: 'baselines', done: 0, total: 1 });
    res.baselines = baselines(y, T, d, opt.test, H);
  } else {
    /* repeat the whole procedure on the rows before the backtest window: choose bandwidths there, then forecast the
       window, so nothing in the window has influenced the check */
    var Hb = Math.min(H, T - nFit, 200), yb = y.subarray(0, nFit * d), tb = null;
    try { tb = tune(yb, nFit, d, L, s, valFrac, steps, seed, gMin, gSig, 100, 8, Hb, null); } catch (err) { tb = null; }
    var bBest = tb ? tb.best : best, stB = stats(y, nFit, d), bEmb = embed(y, 0, nFit, d, stB.mu, stB.sd, L, s), bBank = makeBank(bEmb);
    var bLast = bEmb.E.subarray((bEmb.N - 1) * bEmb.D, bEmb.N * bEmb.D);
    var bt = rollout(bLast, bBank, Hb, S, d, stB.mu, stB.sd, bBest.sigmaMin, bBest.sigma, steps, seed + 2000, false, progress, 'backtest');
    res.coverage = coverage(y.subarray(nFit * d, (nFit + Hb) * d), bt.q10, bt.q90, Hb, d); res.coverageOn = 'backtest'; res.backtestH = Hb;
    res.backtestRetuned = !!tb;      /* false only when the earlier rows were too few to choose bandwidths on their own */
  }
  return res;
}

/* try a few delay settings on the end of train.txt (never on test.txt) and rank them by backtest CRPS, averaged over up
   to three consecutive backtest windows of H rows. For each setting the bandwidths are chosen once, on the rows before
   the first window; each window is then forecast from the rows before it, so every window is out of sample. For speed
   only the most recent SUGGEST_ROWS rows of train.txt are used. */
/* Suggest compares settings with at most 20 Euler steps per forecast step, for speed (the forecast itself defaults to 100) */
var SUGGEST_ROWS = 2000, SUGGEST_MAXH = 200;
function suggest(opt, progress) {
  var d = opt.d, s = opt.lagStep || 1, seed = opt.seed || 0, steps = Math.min(opt.odeSteps || 20, 20);
  var T = Math.min(opt.T, SUGGEST_ROWS), y = opt.train.subarray((opt.T - T) * d, opt.T * d);
  var H = Math.max(1, Math.min(opt.H || opt.horizon || 48, SUGGEST_MAXH)), K = 3;
  while (K > 1 && T - K * H < 60) K--;
  if (T - K * H < 20) throw new Error('train.txt is too short to compare delay settings.');
  var T0 = T - K * H;                                                          /* rows before the first window */
  /* consecutive delays (spacing 1); 3, 5 or 9 delays at the spacing set in the app, if above 1; and, when the rows
     before the first window show a cycle of P >= 4 rows (the most common cycle across columns), 3, 5 or 9 delays
     spaced P/8 or P/4 apart, so a few delays reach back a quarter to two cycles. The list does not depend on the
     spacing an example fills in, so an example's default is what Suggest returns from any starting setting. */
  var cand = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24].map(function (L) { return { lags: L, lagStep: 1 }; });
  var per = {}, P = 0, k, spacings = s > 1 ? [s] : [];
  for (k = 0; k < d; k++) { var pk = detectPeriod(y, T0, d, k); if (pk) per[pk] = (per[pk] || 0) + 1; }
  for (var pp in per) if (!P || per[pp] > per[P] || (per[pp] === per[P] && +pp < P)) P = +pp;
  if (P >= 4) spacings.push(Math.ceil(P / 8), Math.ceil(P / 4));
  spacings.forEach(function (sp) {
    if (sp > 1 && !cand.some(function (x) { return x.lagStep === sp; })) [3, 5, 9].forEach(function (L) { cand.push({ lags: L, lagStep: sp }); });
  });
  cand = cand.filter(function (x) { return (x.lags - 1) * x.lagStep < Math.floor(T0 * 0.8) / 4 && x.lags * d <= 120; });
  var out = [];
  for (var c = 0; c < cand.length; c++) {
    var L = cand[c].lags, sc0 = cand[c].lagStep;
    try {
      var tn = tune(y.subarray(0, T0 * d), T0, d, L, sc0, 0.2, steps, seed, [0.01, 0.03, 0.1], [0.01, 0.03, 0.1], 40, 4, H, null), sc = 0;
      for (var w = 0; w < K; w++) {
        var Tw = T0 + w * H, st = stats(y, Tw, d), e = embed(y, 0, Tw, d, st.mu, st.sd, L, sc0), bank = makeBank(e);
        var ro = rollout(e.E.subarray((e.N - 1) * e.D, e.N * e.D), bank, H, 16, d, st.mu, st.sd, tn.best.sigmaMin, tn.best.sigma, steps, seed + 3000 + w, false, null);
        var raw = new Float64Array(16 * L * d), Dd = L * d, sw = 0;
        for (var hh = 0; hh < H; hh++) {
          for (var i = 0; i < 16; i++) for (var k = 0; k < d; k++) raw[i * Dd + Dd - d + k] = (ro.samples[(hh * 16 + i) * d + k] - st.mu[k]) / st.sd[k];
          var tz = new Float64Array(d); for (k = 0; k < d; k++) tz[k] = (y[(Tw + hh) * d + k] - st.mu[k]) / st.sd[k];
          sw += crps(raw, 16, Dd, d, tz, 0);
        }
        sc += sw / H;
      }
      out.push({ lags: L, lagStep: sc0, crps: sc / K });
    } catch (err) { /* this setting does not fit the data (or diverged in a window): skip it */ }
    if (progress) progress({ phase: 'suggest', done: c + 1, total: cand.length });
  }
  if (!out.length) throw new Error('No delay setting fits train.txt; use more data.');
  out.sort(function (a, b) { return a.crps - b.crps; });
  return { ranked: out, horizon: H, windows: K, rows: T, period: P };
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof module === 'undefined') {
  self.onmessage = function (ev) {
    try {
      var t0 = Date.now(), job = ev.data, post = function (p) { self.postMessage({ type: 'progress', p: p }); };
      var res = job.task === 'suggest' ? suggest(job, post) : run(job, post);
      res.seconds = (Date.now() - t0) / 1000;
      self.postMessage({ type: 'result', task: job.task || 'run', res: res });
    } catch (err) {
      self.postMessage({ type: 'error', message: err.message || String(err) });
    }
  };
}
if (typeof module !== 'undefined')
  module.exports = { run: run, suggest: suggest, embed: embed, makeBank: makeBank, velocity: velocity, stats: stats,
                     familiarity: familiarity, decorrelation: decorrelation, detectPeriod: detectPeriod, baselines: baselines, flow: flow,
                     kpssLevel: kpssLevel, pacfToCoef: pacfToCoef, cssResid: cssResid, arimaFit: arimaFit, arimaAuto: arimaAuto };

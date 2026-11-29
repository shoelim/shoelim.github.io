/* FreeFM Lab engine: FreeFM in a Web Worker, plus the evidence the app shows.
   The forecaster is the same algorithm as freefm_lab.py (freefm_forecast) and freeFMblog/lab/freefm-worker.js:
   standardize -> delay-embed -> choose (sigma_min, sigma) by one-step CRPS on the last 20% of train ->
   rebuild the memory bank from all of train -> roll out a particle ensemble with the closed-form velocity
     v(t, z) = sum_j alpha_j(t, z) [Delta_j + G_t (z - m_t^j)],  alpha = softmax(-|z - m_t^j|^2 / 2 c_t^2).
   On top of the forecast it returns:
     - attribution: for every forecast step, the attention weights alpha_j averaged over the Euler path and the
       particles, so each step can be traced to the past transitions (moments in train.txt) it was computed from;
     - familiarity: distance from the latest state to its nearest past state, against the nearest-neighbour
       distances of past states among themselves;
     - band check: coverage of the 10-90% band on test.txt, or, without test.txt, on a backtest that forecasts
       the end of train.txt from the part before it;
     - simple rules (with test.txt): train mean, last value held flat, and repeating the last cycle when the
       series has one (period detected from the autocorrelation of train.txt).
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

function median(a) { var s = Array.prototype.slice.call(a).sort(function (u, v) { return u - v; }); return quantile(s, 0.5); }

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
   extreme standardized value seen in train.txt (and at least 8 standard deviations). A small sigma_min with a large sigma can score well on one step and still blow up
   when steps compound. */
function pickStable(sel, y, d, mu, sd, L, s, nFit, H, steps, seed, progress) {
  var order = sel.scores.filter(function (x) { return isFinite(x.crps); }).sort(function (a, b) { return a.crps - b.crps; });
  var e = embed(y, 0, nFit, d, mu, sd, L, s), start = e.E.subarray((e.N - 1) * e.D, e.N * e.D), K = Math.max(1, Math.min(H, 50));
  var lim = 8, T = y.length / d, j, k;
  for (j = 0; j < T; j++) for (k = 0; k < d; k++) lim = Math.max(lim, 2 * Math.abs((y[j * d + k] - mu[k]) / sd[k]));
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

/* baselines on test: train mean, last value, repeat last cycle; RMSE per column */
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
  var S = opt.nSamples || 50, steps = opt.odeSteps || 20, valFrac = opt.valFrac || 0.2;
  var gMin = opt.sigmaMinGrid || [0.01, 0.03, 0.1], gSig = opt.sigmaGrid || [0.01, 0.03, 0.1];
  var H = opt.test ? opt.H : opt.horizon, sz = checkSizes(T, L, s, valFrac), nFit = sz.nFit, i, k;
  var st = stats(y, T, d), mu = st.mu, sd = st.sd;

  /* 1. bandwidths by one-step validation CRPS */
  var sel = selectBandwidths(y, T, d, mu, sd, L, s, nFit, steps, seed, gMin, gSig, 100, 8, progress);
  var best = pickStable(sel, y, d, mu, sd, L, s, nFit, H, steps, seed, progress);

  /* 2. full memory bank, familiarity of the latest state, particle rollout with attribution */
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
              valCrps: best.crps, scores: sel.scores, unstable: sel.scores.filter(function (x) { return x.stable === false; }).length, M: emb.M, span: sz.span, lags: L, lagStep: s,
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
    res.baselines = baselines(y, T, d, opt.test, H);
  } else {
    var Hb = Math.min(H, T - nFit, 200);
    var fitEmb = embed(y, 0, nFit, d, mu, sd, L, s), fitLast = fitEmb.E.subarray((fitEmb.N - 1) * fitEmb.D, fitEmb.N * fitEmb.D);
    var bt = rollout(fitLast, sel.fitBank, Hb, S, d, mu, sd, best.sigmaMin, best.sigma, steps, seed + 2000, false, progress, 'backtest');
    res.coverage = coverage(y.subarray(nFit * d, (nFit + Hb) * d), bt.q10, bt.q90, Hb, d); res.coverageOn = 'backtest'; res.backtestH = Hb;
  }
  return res;
}

/* try a few delay settings on the end of train.txt (never on test.txt) and rank them by backtest CRPS */
function suggest(opt, progress) {
  var y = opt.train, T = opt.T, d = opt.d, s = opt.lagStep || 1, seed = opt.seed || 0, steps = Math.min(opt.odeSteps || 20, 20);
  var cand = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24].filter(function (L) { return (L - 1) * s < Math.floor(T * 0.8) / 4 && L * d <= 120; });
  var H = Math.max(1, Math.min(opt.H || opt.horizon || 48, 48)), out = [];
  if (T - H < 20) throw new Error('train.txt is too short to compare delay settings.');
  var tr = y.subarray(0, (T - H) * d), Tt = T - H, truth = y.subarray(Tt * d, T * d);
  for (var c = 0; c < cand.length; c++) {
    var L = cand[c];
    try {
      var sz = checkSizes(Tt, L, s, 0.2), st = stats(tr, Tt, d);
      var sel = selectBandwidths(tr, Tt, d, st.mu, st.sd, L, s, sz.nFit, steps, seed, [0.01, 0.03, 0.1], [0.01, 0.03, 0.1], 40, 4, null);
      sel.best = pickStable(sel, tr, d, st.mu, st.sd, L, s, sz.nFit, H, steps, seed, null);
      var bank = makeBank(embed(tr, 0, Tt, d, st.mu, st.sd, L, s)), e = embed(tr, 0, Tt, d, st.mu, st.sd, L, s);
      var ro = rollout(e.E.subarray((e.N - 1) * e.D, e.N * e.D), bank, H, 16, d, st.mu, st.sd, sel.best.sigmaMin, sel.best.sigma, steps, seed + 3000, false, null);
      var sc = 0, raw = new Float64Array(16 * L * d), Dd = L * d;
      for (var hh = 0; hh < H; hh++) {
        for (var i = 0; i < 16; i++) for (var k = 0; k < d; k++) raw[i * Dd + Dd - d + k] = (ro.samples[(hh * 16 + i) * d + k] - st.mu[k]) / st.sd[k];
        var tz = new Float64Array(d); for (k = 0; k < d; k++) tz[k] = (truth[hh * d + k] - st.mu[k]) / st.sd[k];
        sc += crps(raw, 16, Dd, d, tz, 0);
      }
      out.push({ lags: L, crps: sc / H });
    } catch (err) { /* this setting does not fit the data: skip it */ }
    if (progress) progress({ phase: 'suggest', done: c + 1, total: cand.length });
  }
  if (!out.length) throw new Error('No delay setting fits train.txt; use more data.');
  out.sort(function (a, b) { return a.crps - b.crps; });
  return { ranked: out, horizon: H };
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
                     familiarity: familiarity, decorrelation: decorrelation, detectPeriod: detectPeriod, baselines: baselines, flow: flow };

/* Exact empirical flow-matching sampler for the "Hidden Biases" explorer (runs in a Web Worker).
   Variance-floored affine path: s_t = 1 - (1 - smin) t, conditional velocity (x_i - (1 - smin) z) / s_t,
   posterior weights w_i ∝ K((z - t x_i) / s_t), with K the source density (Gaussian or coordinate-wise Student-t).
   Flux-null correction (Gaussian kernel only): r^A_t(z) = s_t^2 sum_i w_i omega J (z - t x_i), J = 90° rotation. */
'use strict';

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
    var u = 0; while (u === 0) u = uni();
    var r = Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * uni();
    spare = r * Math.sin(th); return r * Math.cos(th);
  }
  return { uni: uni, normal: normal };
}

/* ---------- datasets (same generating rules as the paper's notebook) ---------- */
function makeData(name, n, rng) {
  var X = new Float64Array(2 * n), i;
  if (name === 'moons') {                                 /* sklearn make_moons(noise=0.08), then standardized */
    var nOut = Math.floor(n / 2), nIn = n - nOut;
    for (i = 0; i < nOut; i++) { var a = Math.PI * i / (nOut - 1); X[2 * i] = Math.cos(a); X[2 * i + 1] = Math.sin(a); }
    for (i = 0; i < nIn; i++) { var b = Math.PI * i / (nIn - 1); X[2 * (nOut + i)] = 1 - Math.cos(b); X[2 * (nOut + i) + 1] = 1 - Math.sin(b) - 0.5; }
    for (i = 0; i < 2 * n; i++) X[i] += 0.08 * rng.normal();
    var mx = 0, my = 0; for (i = 0; i < n; i++) { mx += X[2 * i]; my += X[2 * i + 1]; } mx /= n; my /= n;
    var ss = 0; for (i = 0; i < n; i++) { X[2 * i] -= mx; X[2 * i + 1] -= my; ss += X[2 * i] * X[2 * i] + X[2 * i + 1] * X[2 * i + 1]; }
    var sd = Math.sqrt(ss / (2 * n)); for (i = 0; i < 2 * n; i++) X[i] /= sd;
  } else if (name === 'gauss8') {
    for (i = 0; i < n; i++) {
      var k = Math.floor(rng.uni() * 8), ang = 2 * Math.PI * k / 8;
      X[2 * i] = 2 * Math.cos(ang) + 0.3 * rng.normal(); X[2 * i + 1] = 2 * Math.sin(ang) + 0.3 * rng.normal();
    }
  } else {                                                /* checkerboard on [-2, 2]^2 */
    i = 0;
    while (i < n) {
      var x = -2 + 4 * rng.uni(), y = -2 + 4 * rng.uni();
      if ((Math.floor(x + 2) + Math.floor(y + 2)) % 2 === 0) { X[2 * i] = x; X[2 * i + 1] = y; i++; }
    }
  }
  return X;
}

function sampleSource(n, nu, rng) {
  var Z = new Float64Array(2 * n);
  for (var i = 0; i < 2 * n; i++) {
    var g = rng.normal();
    if (nu) { var c = 0; for (var k = 0; k < nu; k++) { var e = rng.normal(); c += e * e; } g /= Math.sqrt(c / nu); }
    Z[i] = g;
  }
  return Z;
}

/* log K(u) up to a constant (constants cancel in the posterior weights) */
function logK(u0, u1, nu) {
  if (!nu) return -0.5 * (u0 * u0 + u1 * u1);
  return -0.5 * (nu + 1) * (Math.log1p(u0 * u0 / nu) + Math.log1p(u1 * u1 / nu));
}

/* velocity at one point; writes into out[0], out[1] */
function velocity(z0, z1, t, X, N, nu, omega, smin, lw, out) {
  var s = 1 - (1 - smin) * t, best = -Infinity, i;
  for (i = 0; i < N; i++) {
    var l = logK((z0 - t * X[2 * i]) / s, (z1 - t * X[2 * i + 1]) / s, nu);
    lw[i] = l; if (l > best) best = l;
  }
  var ws = 0, mx = 0, my = 0, rx = 0, ry = 0;
  for (i = 0; i < N; i++) {
    var d = lw[i] - best; if (d < -60) continue;
    var w = Math.exp(d); ws += w; mx += w * X[2 * i]; my += w * X[2 * i + 1];
  }
  mx /= ws; my /= ws;
  var vx = (mx - (1 - smin) * z0) / s, vy = (my - (1 - smin) * z1) / s;
  if (omega) {                                           /* sum_i w_i J (z - t x_i) = J (z - t xbar) */
    rx = -(z1 - t * my); ry = (z0 - t * mx);
    vx += s * s * omega * rx; vy += s * s * omega * ry;
  }
  out[0] = vx; out[1] = vy;
}

function density(z0, z1, t, X, N, nu, smin) {
  var s = 1 - (1 - smin) * t, p = 0;
  for (var i = 0; i < N; i++) p += Math.exp(logK((z0 - t * X[2 * i]) / s, (z1 - t * X[2 * i + 1]) / s, nu));
  return p / (N * s * s);
}

function quantile(sorted, q) {
  var pos = q * (sorted.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function run(o, progress) {
  var N = 500, M = o.M || 1000, show = Math.min(o.show || 600, M), steps = 100, T = 0.97, smin = 0.02;
  var rngD = makeRng(o.seed + 11), X = makeData(o.dataset, N, rngD);
  var rngS = makeRng(o.seed + 23);
  /* system A: baseline (Gaussian source, no correction). System B: corrected or heavy-tailed. */
  var A = { nu: 0, omega: 0 }, B = o.mode === 'flux' ? { nu: 0, omega: o.omega } : { nu: o.nu, omega: 0 };
  var Z0A = sampleSource(M, 0, rngS);
  var Z0B = o.mode === 'flux' ? Float64Array.from(Z0A) : sampleSource(M, B.nu, makeRng(o.seed + 37));
  var sys = [A, B], Z0 = [Z0A, Z0B], lw = new Float64Array(N), out = new Float64Array(2), dt = T / steps;
  var res = { X: X, N: N, show: show, steps: steps, T: T, traj: [], E: [], angle0: [] };
  for (var k = 0; k < 2; k++) {
    var S = sys[k], Z = Float64Array.from(Z0[k]), E = new Float64Array(M);
    var traj = new Float32Array((steps + 1) * show * 2);
    for (var j = 0; j < show * 2; j++) traj[j] = Z[j];
    for (var st = 0; st < steps; st++) {
      var t = st * dt;
      for (var p = 0; p < M; p++) {
        velocity(Z[2 * p], Z[2 * p + 1], t, X, N, S.nu, S.omega, smin, lw, out);
        E[p] += dt * (out[0] * out[0] + out[1] * out[1]);
        Z[2 * p] += dt * out[0]; Z[2 * p + 1] += dt * out[1];
      }
      traj.set(Z.subarray(0, show * 2), (st + 1) * show * 2);
      if (st % 10 === 9) progress({ phase: 'flow', done: k * steps + st + 1, total: 2 * steps });
    }
    for (p = 0; p < M; p++) if (!isFinite(E[p])) throw new Error('A trajectory diverged. Try a smaller strength.');
    res.traj.push(traj); res.E.push(E);
    var ang = new Float32Array(show);
    for (p = 0; p < show; p++) ang[p] = (Math.atan2(Z0[k][2 * p + 1], Z0[k][2 * p]) + Math.PI) / (2 * Math.PI);
    res.angle0.push(ang);
  }
  /* density keyframes on a grid (the background of each panel) */
  var G = 64, K = 26, L = 3.2, dens = [];
  for (k = 0; k < 2; k++) {
    var nuK = sys[k].nu, frames = [];
    if (k === 1 && o.mode === 'flux') { dens.push(dens[0]); break; }   /* flux-null: identical density path */
    for (var f = 0; f < K; f++) {
      var tf = T * f / (K - 1), img = new Float32Array(G * G), mxv = 0;
      for (var gy = 0; gy < G; gy++) for (var gx = 0; gx < G; gx++) {
        var v = density(-L + 2 * L * (gx + 0.5) / G, L - 2 * L * (gy + 0.5) / G, tf, X, N, nuK, smin);
        img[gy * G + gx] = v; if (v > mxv) mxv = v;
      }
      for (j = 0; j < G * G; j++) img[j] = Math.sqrt(img[j] / mxv);
      frames.push(img);
      progress({ phase: 'density', done: k * K + f + 1, total: o.mode === 'flux' ? K : 2 * K });
    }
    dens.push(frames);
  }
  res.dens = dens; res.G = G; res.K = K; res.L = L;
  /* energy summaries and survival curves */
  res.stats = []; res.surv = [];
  for (k = 0; k < 2; k++) {
    var sorted = Array.prototype.slice.call(res.E[k]).sort(function (u, w) { return u - w; });
    res.stats.push({ median: quantile(sorted, 0.5), q90: quantile(sorted, 0.9), q99: quantile(sorted, 0.99) });
    var us = [], sf = [];
    for (var q = 0; q <= 60; q++) {
      var thr = quantile(sorted, 0.5 + 0.49 * q / 60), cnt = 0;
      for (p = 0; p < M; p++) if (res.E[k][p] > thr) cnt++;
      if (thr > 0 && cnt > 0) { us.push(thr); sf.push(cnt / M); }
    }
    res.surv.push({ u: us, s: sf });
  }
  delete res.E;
  return res;
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof module === 'undefined') {
  self.onmessage = function (ev) {
    try {
      var t0 = Date.now(), res = run(ev.data, function (p) { self.postMessage({ type: 'progress', p: p }); });
      res.seconds = (Date.now() - t0) / 1000;
      self.postMessage({ type: 'result', res: res });
    } catch (err) { self.postMessage({ type: 'error', message: err.message || String(err) }); }
  };
}
if (typeof module !== 'undefined') module.exports = { run: run, velocity: velocity, makeData: makeData, density: density };

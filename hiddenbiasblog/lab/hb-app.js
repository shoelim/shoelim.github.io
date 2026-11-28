/* "Explore it yourself" panel for the Hidden Biases post: runs lab/hb-worker.js and animates the two samplers. */
(function () {
  'use strict';
  var app = document.getElementById('hb-app');
  if (!app || !window.Worker) return;
  app.classList.add('ffm-app');

  app.innerHTML =
    '<div class="hb-controls">' +
      '<label><span class="ffm-label">Dataset</span><select class="hb-dataset">' +
        '<option value="moons">Two moons</option><option value="gauss8">8 Gaussians</option><option value="checker">Checkerboard</option></select></label>' +
      '<label><span class="ffm-label">Compare</span><select class="hb-mode">' +
        '<option value="flux">Flux-null correction</option><option value="source">Heavy-tailed source</option></select></label>' +
      '<label class="hb-omega"><span class="ffm-label">Strength <span class="hb-sym">ω</span> = <b class="hb-omega-val">5</b></span>' +
        '<input type="range" class="hb-omega-in" min="0" max="8" step="0.5" value="5"></label>' +
      '<label class="hb-nu" hidden><span class="ffm-label">Source</span><select class="hb-nu-in">' +
        '<option value="10">Student-t, ν = 10</option><option value="5">Student-t, ν = 5</option><option value="2" selected>Student-t, ν = 2</option></select></label>' +
    '</div>' +
    '<p class="ffm-line"><button type="button" class="ffm-btn ffm-run hb-run">Run</button>' +
      '<span class="ffm-hint hb-hint">500 training points, 1,000 particles, σ<sub>min</sub> = 0.02, T = 0.97, 100 Euler steps.</span></p>' +
    '<div class="ffm-progress" hidden><div class="ffm-bar"><span></span></div><p class="ffm-status" aria-live="polite"></p></div>' +
    '<div class="ffm-error" role="alert" hidden></div>' +
    '<div class="hb-out" hidden>' +
      '<div class="hb-panels">' +
        '<figure class="hb-panel"><figcaption class="hb-title hb-title-a"></figcaption><canvas class="hb-canvas" role="img"></canvas></figure>' +
        '<figure class="hb-panel"><figcaption class="hb-title hb-title-b"></figcaption><canvas class="hb-canvas" role="img"></canvas></figure>' +
      '</div>' +
      '<div class="ffm-controls">' +
        '<button type="button" class="ffm-btn hb-play">Pause</button>' +
        '<input type="range" class="ffm-scrub hb-scrub" min="0" max="100" value="0" aria-label="Flow time">' +
        '<span class="ffm-step hb-time">t = 0.00</span>' +
      '</div>' +
      '<p class="hb-note"></p>' +
      '<div class="hb-energy"><canvas class="hb-chart" role="img" aria-label="Survival curves of the integrated kinetic energy for the two samplers"></canvas>' +
        '<div class="hb-stats"></div></div>' +
    '</div>';

  function $(s) { return app.querySelector(s); }
  var state = { res: null, worker: null, frame: 0, playing: false, raf: 0, t0: 0, f0: 0, opts: null, imgs: null, imgTheme: '' };

  function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function hex(c) {
    c = c.replace('#', ''); if (c.length === 3) c = c.split('').map(function (x) { return x + x; }).join('');
    return [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)];
  }

  /* ---------- controls ---------- */
  $('.hb-mode').addEventListener('change', function () {
    var flux = this.value === 'flux';
    $('.hb-omega').hidden = !flux; $('.hb-nu').hidden = flux;
  });
  $('.hb-omega-in').addEventListener('input', function () { $('.hb-omega-val').textContent = this.value; });
  $('.hb-run').addEventListener('click', start);

  function start() {
    if (state.worker) state.worker.terminate();
    stop(); hide('.ffm-error');
    var o = { dataset: $('.hb-dataset').value, mode: $('.hb-mode').value, omega: +$('.hb-omega-in').value,
              nu: +$('.hb-nu-in').value, seed: 1, M: 1000, show: 600 };
    state.opts = o;
    var w;
    try { w = new Worker('lab/hb-worker.js'); } catch (e) { showError('Could not start the computation in this browser.'); return; }
    state.worker = w;
    $('.hb-run').disabled = true; show('.ffm-progress'); setProgress(0, 'Integrating the two samplers…');
    w.onmessage = function (ev) {
      var m = ev.data;
      if (m.type === 'progress') {
        var p = m.p;
        if (p.phase === 'flow') setProgress(0.75 * p.done / p.total, 'Integrating the two samplers: step ' + Math.ceil(p.done / 2) + ' of 100…');
        else setProgress(0.75 + 0.25 * p.done / p.total, 'Computing the density path…');
      } else if (m.type === 'result') { done(); state.res = m.res; state.imgs = null; showResult(); }
      else if (m.type === 'error') { done(); showError(m.message); }
    };
    w.onerror = function (e) { done(); showError('The computation stopped: ' + (e.message || 'unknown error')); };
    w.postMessage(o);
  }
  function done() { if (state.worker) state.worker.terminate(); state.worker = null; $('.hb-run').disabled = false; hide('.ffm-progress'); }
  function setProgress(f, text) { $('.ffm-bar span').style.width = Math.round(100 * f) + '%'; $('.ffm-status').textContent = text; }
  function show(s) { $(s).hidden = false; }
  function hide(s) { $(s).hidden = true; }
  function showError(t) { var e = $('.ffm-error'); e.textContent = t; e.hidden = false; }

  /* ---------- results ---------- */
  function fmt(x) { return x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2); }

  function showResult() {
    var r = state.res, o = state.opts, flux = o.mode === 'flux';
    $('.hb-title-a').innerHTML = 'Gaussian source, exact velocity <i>v̂</i>';
    $('.hb-title-b').innerHTML = flux ? 'Same source, <i>v̂</i> + flux-null <i>r<sup>A</sup></i>, ω = ' + o.omega
                                      : 'Student-<i>t</i><sub>' + o.nu + '</sub> source and kernel';
    $('.hb-note').innerHTML = flux
      ? 'Both panels share the same density path $\\hat p_t$ (background) and the same starting particles, coloured by initial angle. Only the particle dynamics differ.'
      : 'Each panel shows its own density path in the background. The heavy-tailed source starts with far-out particles, which carry the large energies.';
    var cv = app.querySelectorAll('.hb-canvas');
    cv[0].setAttribute('aria-label', 'Animation of particles under the exact empirical velocity, with a Gaussian source');
    cv[1].setAttribute('aria-label', flux ? 'Animation of the same particles under the flux-null corrected velocity, over the same density'
                                          : 'Animation of particles with a Student-t source and kernel');
    var a = r.stats[0], b = r.stats[1];
    $('.hb-stats').innerHTML =
      '<table><thead><tr><th>integrated energy $E_T$</th><th>median</th><th>90%</th><th>99%</th></tr></thead><tbody>' +
      '<tr><td><i class="sw sw-a"></i>left panel</td><td>' + fmt(a.median) + '</td><td>' + fmt(a.q90) + '</td><td>' + fmt(a.q99) + '</td></tr>' +
      '<tr><td><i class="sw sw-b"></i>right panel</td><td>' + fmt(b.median) + '</td><td>' + fmt(b.q90) + '</td><td>' + fmt(b.q99) + '</td></tr>' +
      '</tbody></table><p class="ffm-hint">The 99% quantile is ' + (b.q99 / a.q99).toFixed(1) + '× larger on the right. Computed in ' +
      r.seconds.toFixed(1) + ' s.</p>';
    show('.hb-out');
    if (window.renderMathInElement) {
      try { window.renderMathInElement(app, { delimiters: [{ left: '$', right: '$', display: false }], throwOnError: false }); } catch (e) {}
    }
    $('.hb-scrub').max = r.steps;
    size(); drawChart(); play(0);
  }

  /* ---------- drawing ---------- */
  function size() {
    var dpr = window.devicePixelRatio || 1;
    Array.prototype.forEach.call(app.querySelectorAll('.hb-canvas'), function (c) {
      var w = c.clientWidth || 300; c.width = Math.round(w * dpr); c.height = Math.round(w * dpr); c.style.height = w + 'px';
    });
    var ch = $('.hb-chart'), cw = ch.clientWidth || 400, h = Math.round(Math.max(170, Math.min(240, cw * 0.55)));
    ch.width = Math.round(cw * dpr); ch.height = Math.round(h * dpr); ch.style.height = h + 'px';
  }

  function densityImages() {
    var theme = document.documentElement.getAttribute('data-theme') || 'bright';
    if (state.imgs && state.imgTheme === theme) return state.imgs;
    var r = state.res, G = r.G, lo = hex(cssVar('--bg-2') || '#ffffff'), hi = hex(cssVar('--accent') || '#1d7aa3');
    var top = theme === 'dark' ? [232, 247, 252] : [8, 60, 84];
    state.imgs = r.dens.map(function (frames) {
      return frames.map(function (img) {
        var c = document.createElement('canvas'); c.width = G; c.height = G;
        var g = c.getContext('2d'), id = g.createImageData(G, G);
        for (var i = 0; i < G * G; i++) {
          var v = img[i], col = [0, 0, 0];
          for (var k = 0; k < 3; k++) col[k] = v < 0.7 ? lo[k] + (hi[k] - lo[k]) * (v / 0.7) : hi[k] + (top[k] - hi[k]) * ((v - 0.7) / 0.3);
          id.data[4 * i] = col[0]; id.data[4 * i + 1] = col[1]; id.data[4 * i + 2] = col[2]; id.data[4 * i + 3] = 255;
        }
        g.putImageData(id, 0, 0); return c;
      });
    });
    state.imgTheme = theme; return state.imgs;
  }

  function draw(f) {
    var r = state.res; if (!r) return;
    var imgs = densityImages(), t = r.T * f / r.steps, kf = Math.round(t / r.T * (r.K - 1));
    Array.prototype.forEach.call(app.querySelectorAll('.hb-canvas'), function (c, k) {
      var g = c.getContext('2d'), W = c.width, L = r.L, sc = W / (2 * L);
      g.imageSmoothingEnabled = true; g.drawImage(imgs[k][kf], 0, 0, W, W);
      var tr = r.traj[k], ang = r.angle0[k], base = f * r.show * 2, s = Math.max(1.6, W / 240);
      for (var p = 0; p < r.show; p++) {
        var x = (tr[base + 2 * p] + L) * sc, y = (L - tr[base + 2 * p + 1]) * sc;
        if (x < -2 || y < -2 || x > W + 2 || y > W + 2) continue;
        g.fillStyle = 'hsl(' + Math.round(ang[p] * 360) + ',80%,58%)';
        g.fillRect(x - s / 2, y - s / 2, s, s);
      }
    });
    $('.hb-scrub').value = f; $('.hb-time').textContent = 't = ' + t.toFixed(2);
  }

  function drawChart() {
    var r = state.res, c = $('.hb-chart'), g = c.getContext('2d'), dpr = window.devicePixelRatio || 1;
    var W = c.width / dpr, H = c.height / dpr, pl = 46, pr = 12, pt = 10, pb = 30;
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    var us = r.surv[0].u.concat(r.surv[1].u), x0 = Math.log10(Math.min.apply(null, us)), x1 = Math.log10(Math.max.apply(null, us));
    var y0 = -2.05, y1 = Math.log10(0.55);
    function X(u) { return pl + (Math.log10(u) - x0) / (x1 - x0) * (W - pl - pr); }
    function Y(s) { return pt + (y1 - Math.log10(s)) / (y1 - y0) * (H - pt - pb); }
    g.font = '11px ' + (cssVar('--sans') || 'sans-serif'); g.fillStyle = cssVar('--muted'); g.strokeStyle = cssVar('--border'); g.lineWidth = 1;
    [0.01, 0.1, 0.5].forEach(function (s) {
      g.beginPath(); g.moveTo(pl, Y(s)); g.lineTo(W - pr, Y(s)); g.stroke();
      g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText(String(s), pl - 6, Y(s));
    });
    for (var e = Math.floor(x0); e <= Math.ceil(x1); e++) {
      [1, 2, 5].forEach(function (m) {
        var u = m * Math.pow(10, e); if (Math.log10(u) < x0 || Math.log10(u) > x1) return;
        g.beginPath(); g.moveTo(X(u), pt); g.lineTo(X(u), H - pb); g.stroke();
        g.textAlign = 'center'; g.textBaseline = 'top'; g.fillText(String(u), X(u), H - pb + 5);
      });
    }
    g.textAlign = 'center'; g.fillText('threshold u (log scale)', pl + (W - pl - pr) / 2, H - 13);
    g.save(); g.translate(12, pt + (H - pt - pb) / 2); g.rotate(-Math.PI / 2); g.textBaseline = 'middle'; g.fillText('P(E_T > u)', 0, 0); g.restore();
    [[r.surv[0], cssVar('--accent') || '#1d7aa3', []], [r.surv[1], '#e8915a', [6, 4]]].forEach(function (d) {
      g.strokeStyle = d[1]; g.lineWidth = 2.2; g.setLineDash(d[2]); g.beginPath();
      d[0].u.forEach(function (u, i) { var x = X(u), y = Y(d[0].s[i]); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
      g.stroke(); g.setLineDash([]);
    });
  }

  /* ---------- animation ---------- */
  function tick(now) {
    if (!state.playing) return;
    var r = state.res, f = Math.min(r.steps, state.f0 + Math.floor((now - state.t0) / 6000 * r.steps));
    if (f !== state.frame) { state.frame = f; draw(f); }
    if (f >= r.steps) { state.playing = false; label(); return; }
    state.raf = requestAnimationFrame(tick);
  }
  function play(f) {
    stop();
    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) { state.frame = state.res.steps; draw(state.frame); label(); return; }
    state.frame = f; state.f0 = f; state.t0 = performance.now(); state.playing = true; draw(f); label();
    state.raf = requestAnimationFrame(tick);
  }
  function stop() { state.playing = false; cancelAnimationFrame(state.raf); label(); }
  function label() { var b = $('.hb-play'); if (b) b.textContent = state.playing ? 'Pause' : 'Play'; }
  $('.hb-play').addEventListener('click', function () {
    if (!state.res) return;
    if (state.playing) stop(); else play(state.frame >= state.res.steps ? 0 : state.frame);
  });
  $('.hb-scrub').addEventListener('input', function () { stop(); state.frame = +this.value; draw(state.frame); });
  window.addEventListener('resize', function () { if (state.res) { size(); draw(state.frame); drawChart(); } });
  new MutationObserver(function () { if (state.res) { draw(state.frame); drawChart(); } })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  /* run the default comparison once, when the panel first scrolls into view */
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      if (entries.some(function (e) { return e.isIntersecting; })) { io.disconnect(); if (!state.res && !state.worker) start(); }
    }, { rootMargin: '200px' });
    io.observe(app);
  }
})();

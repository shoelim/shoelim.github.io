/* In-page FreeFM forecaster: load train.txt / test.txt, run FreeFM in a Web Worker, animate the forecast. */
(function () {
  'use strict';
  var app = document.getElementById('ffm-app');
  if (!app || !window.Worker) return;

  /* ---------- markup ---------- */
  app.innerHTML =
    '<div class="ffm-files">' +
      dropZone('train', 'train.txt', 'the observed past') +
      dropZone('test', 'test.txt', 'what came next (optional)') +
    '</div>' +
    '<p class="ffm-line"><button type="button" class="ffm-btn ffm-example">Use example data</button>' +
      '<button type="button" class="ffm-btn ffm-clear" hidden>Clear files</button>' +
      '<span class="ffm-hint">Lorenz-63, 3 columns: 3,850 rows to learn from, 150 to forecast</span></p>' +
    '<div class="ffm-cols" hidden><span class="ffm-label">Columns to plot</span><span class="ffm-colboxes"></span></div>' +
    '<details class="ffm-adv"><summary>Options</summary><div class="ffm-grid">' +
      num('horizon', 'Steps to forecast (only without test.txt)', 100, 1, 5000) +
      num('lags', 'Delays in the state (lags; try 3 for one column)', 1, 1, 20) +
      num('lagStep', 'Spacing between delays (lag_step)', 1, 1, 200) +
      num('nSamples', 'Particles', 50, 5, 400) +
      num('odeSteps', 'Euler steps per forecast step', 100, 2, 200) +
    '</div></details>' +
    '<p class="ffm-line"><button type="button" class="ffm-btn ffm-run" disabled>Run forecast</button>' +
      '<button type="button" class="ffm-btn ffm-cancel" hidden>Cancel</button>' +
      '<span class="ffm-hint ffm-runhint">Load train.txt first.</span></p>' +
    '<div class="ffm-progress" hidden><div class="ffm-bar"><span></span></div><p class="ffm-status" aria-live="polite"></p></div>' +
    '<div class="ffm-error" role="alert" hidden></div>' +
    '<div class="ffm-out" hidden>' +
      '<p class="ffm-metrics"></p>' +
      '<div class="ffm-legend">' +
        '<span><i class="sw sw-train"></i>train</span><span class="lg-truth"><i class="sw sw-truth"></i>test (ground truth)</span>' +
        '<span><i class="sw sw-band"></i>10–90% band</span><span><i class="sw sw-mean"></i>FreeFM mean</span>' +
      '</div>' +
      '<div class="ffm-plots"></div>' +
      '<div class="ffm-controls">' +
        '<button type="button" class="ffm-btn ffm-play" aria-label="Pause">Pause</button>' +
        '<input type="range" class="ffm-scrub" min="0" max="1" value="0" aria-label="Forecast step">' +
        '<span class="ffm-step"></span>' +
      '</div>' +
      '<p class="ffm-line ffm-downloads"><span class="ffm-label">Download</span>' +
        '<button type="button" class="ffm-btn ffm-dl" data-what="mean">forecast_mean.txt</button>' +
        '<button type="button" class="ffm-btn ffm-dl" data-what="q10">forecast_q10.txt</button>' +
        '<button type="button" class="ffm-btn ffm-dl" data-what="q90">forecast_q90.txt</button>' +
        '<button type="button" class="ffm-btn ffm-dl" data-what="png">forecast.png</button></p>' +
    '</div>';

  function dropZone(role, name, sub) {
    return '<label class="ffm-drop" data-role="' + role + '"><input type="file" accept=".txt,.csv,.dat,.tsv,text/plain">' +
      '<span class="ffm-drop-name">' + name + '</span><span class="ffm-drop-sub">' + sub + '</span>' +
      '<span class="ffm-drop-info">Choose or drop the file</span></label>';
  }
  function num(key, label, val, min, max) {
    return '<label><span>' + label + '</span><input type="number" data-opt="' + key + '" value="' + val +
      '" min="' + min + '" max="' + max + '" step="1"></label>';
  }
  function $(sel) { return app.querySelector(sel); }
  function $$(sel) { return Array.prototype.slice.call(app.querySelectorAll(sel)); }

  var state = { train: null, test: null, res: null, worker: null, dims: [] };

  /* ---------- reading the files ---------- */
  function parse(text, name) {
    var rows = [], cols = -1, lines = text.split(/\r?\n/), n = 0;
    for (var i = 0; i < lines.length; i++) {
      var ln = lines[i].trim();
      if (!ln || ln.charAt(0) === '#') continue;
      n++;
      var parts = ln.replace(/[,;]/g, ' ').split(/\s+/).filter(Boolean), row = [];
      for (var k = 0; k < parts.length; k++) {
        var v = Number(parts[k]);
        if (!isFinite(v)) throw new Error(name + ', line ' + (i + 1) + ': "' + ln.slice(0, 50) + '" is not all numbers. ' +
          'Remove any header row (or start it with #) and any missing values.');
        row.push(v);
      }
      if (cols < 0) cols = row.length;
      else if (row.length !== cols) throw new Error(name + ', line ' + (i + 1) + ': ' + row.length + ' columns, but the first row has ' +
        cols + '. Every row needs one value per column.');
      rows.push(row);
    }
    if (!rows.length) throw new Error(name + ' is empty.');
    var flat = new Float64Array(rows.length * cols);
    for (i = 0; i < rows.length; i++) for (k = 0; k < cols; k++) flat[i * cols + k] = rows[i][k];
    return { y: flat, T: rows.length, d: cols, name: name };
  }

  function setFile(role, data) {
    if (state.worker) { finish(); $('.ffm-progress').hidden = true; }   /* new data: stop a run on the old data */
    state[role] = data;
    state.res = null;
    var zone = $('.ffm-drop[data-role="' + role + '"]');
    zone.classList.toggle('loaded', !!data);
    zone.querySelector('.ffm-drop-info').textContent = data ?
      (data.name + ': ' + data.T.toLocaleString() + ' rows × ' + data.d + ' column' + (data.d > 1 ? 's' : '')) :
      'Choose or drop the file';
    refresh();
  }

  function readFile(role, file) {
    hideError();
    var fr = new FileReader();
    fr.onload = function () {
      try { setFile(role, parse(String(fr.result), file.name)); } catch (e) { setFile(role, null); showError(e.message); }
    };
    fr.onerror = function () { showError('Could not read ' + file.name + '.'); };
    fr.readAsText(file);
  }

  $$('.ffm-drop').forEach(function (zone) {
    var role = zone.getAttribute('data-role'), input = zone.querySelector('input');
    input.addEventListener('change', function () { if (input.files[0]) readFile(role, input.files[0]); input.value = ''; });
    zone.addEventListener('dragover', function (e) { e.preventDefault(); zone.classList.add('over'); });
    zone.addEventListener('dragleave', function () { zone.classList.remove('over'); });
    zone.addEventListener('drop', function (e) {
      e.preventDefault(); zone.classList.remove('over');
      if (e.dataTransfer.files[0]) readFile(role, e.dataTransfer.files[0]);
    });
  });

  $('.ffm-example').addEventListener('click', function () {
    hideError();
    var btn = this; btn.disabled = true;
    Promise.all(['example/train.txt', 'example/test.txt'].map(function (u) {
      return fetch(u).then(function (r) { if (!r.ok) throw new Error('Could not load ' + u); return r.text(); });
    })).then(function (txt) {
      setFile('train', parse(txt[0], 'train.txt'));
      setFile('test', parse(txt[1], 'test.txt'));
    }).catch(function (e) { showError(e.message); }).then(function () { btn.disabled = false; });
  });

  $('.ffm-clear').addEventListener('click', function () {
    if (state.worker) finish();
    stopAnim(); hideError(); setFile('train', null); setFile('test', null);
  });

  /* ---------- columns and the run button ---------- */
  function defaultDims(d) { if (d > 4) return [0, 1, 2]; var a = []; for (var k = 0; k < d; k++) a.push(k); return a; }

  function refresh() {
    var tr = state.train, te = state.test, hint = '', ok = !!tr;
    if (!tr) hint = 'Load train.txt first.';
    else if (te && te.d !== tr.d) { ok = false; hint = 'train.txt has ' + tr.d + ' columns but test.txt has ' + te.d + '; they must match.'; }
    else hint = te ? 'Forecasts ' + te.T + ' steps and compares them with test.txt.' :
      'No test.txt: forecasts the number of steps set in Options.';
    $('.ffm-run').disabled = !ok || !!state.worker;
    $('.ffm-clear').hidden = !tr && !te;
    $('.ffm-runhint').textContent = hint;
    var box = $('.ffm-colboxes');
    if (tr) {
      if (box.getAttribute('data-d') !== String(tr.d)) {
        state.dims = defaultDims(tr.d);
        var html = '';
        for (var k = 0; k < tr.d; k++)
          html += '<label><input type="checkbox" value="' + k + '"' + (state.dims.indexOf(k) >= 0 ? ' checked' : '') + '>column ' + k + '</label>';
        box.innerHTML = html; box.setAttribute('data-d', String(tr.d));
        $$('.ffm-colboxes input').forEach(function (cb) { cb.addEventListener('change', onDims); });
      }
      $('.ffm-cols').hidden = false;
    } else { $('.ffm-cols').hidden = true; box.removeAttribute('data-d'); }
    if (!state.res) $('.ffm-out').hidden = true;
  }

  function onDims() {
    var sel = $$('.ffm-colboxes input').filter(function (c) { return c.checked; }).map(function (c) { return +c.value; });
    if (!sel.length) { this.checked = true; return; }          /* keep at least one column */
    state.dims = sel;
    if (state.res) { buildPlots(); draw(anim.frame); }
  }

  function opt(key) {
    var el = $('input[data-opt="' + key + '"]'), v = Math.round(Number(el.value));
    var lo = Number(el.min), hi = Number(el.max);
    if (!isFinite(v)) v = Number(el.defaultValue);
    v = Math.min(hi, Math.max(lo, v)); el.value = v; return v;
  }

  $('.ffm-run').addEventListener('click', function () {
    var tr = state.train, te = state.test;
    if (!tr) return;
    hideError(); stopAnim();
    var msg = {
      train: tr.y, T: tr.T, d: tr.d, test: te ? te.y : null, H: te ? te.T : 0, horizon: opt('horizon'),
      lags: opt('lags'), lagStep: opt('lagStep'), nSamples: opt('nSamples'), odeSteps: opt('odeSteps'), seed: 0
    };
    var w;
    try { w = new Worker('lab/freefm-worker.js'); } catch (e) { showError('Could not start the computation in this browser.'); return; }
    state.worker = w; state.res = null;
    $('.ffm-out').hidden = true; $('.ffm-progress').hidden = false; $('.ffm-cancel').hidden = false;
    setProgress(0, 'Choosing the bandwidths on the last 20% of train.txt…');
    refresh();
    var M = tr.T, D = tr.d * msg.lags, H = msg.test ? msg.H : msg.horizon;
    var cost = (9 * 800 * msg.odeSteps * 0.8 * M + H * msg.odeSteps * msg.nSamples * M) * D;
    if (cost > 3e10) setProgress(0, 'This is a large problem: it may take a few minutes. Choosing the bandwidths…');
    w.onmessage = function (ev) {
      var m = ev.data;
      if (m.type === 'progress') {
        var p = m.p;
        if (p.phase === 'select')
          setProgress(0.45 * p.done / p.total, 'Choosing the bandwidths: ' + p.done + ' of ' + p.total + ' settings tried…');
        else if (p.phase === 'stability')
          setProgress(0.45, 'Checking that the chosen bandwidths give a stable forecast…');
        else setProgress(0.45 + 0.55 * p.done / p.total, 'Forecasting: step ' + p.done + ' of ' + p.total + '…');
      } else if (m.type === 'result') {
        finish(); state.res = m.res; showResult();
      } else if (m.type === 'error') {
        finish(); showError(m.message);
      }
    };
    w.onerror = function (e) { finish(); showError('The computation stopped: ' + (e.message || 'unknown error')); };
    w.postMessage(msg);
  });

  $('.ffm-cancel').addEventListener('click', function () { finish(); setProgress(0, ''); $('.ffm-progress').hidden = true; });

  function finish() {
    if (state.worker) state.worker.terminate();
    state.worker = null; $('.ffm-cancel').hidden = true; $('.ffm-progress').hidden = true; refresh();
  }
  function setProgress(f, text) {
    $('.ffm-bar span').style.width = Math.round(100 * f) + '%';
    if (text) $('.ffm-status').textContent = text;
  }
  function showError(t) { var e = $('.ffm-error'); e.textContent = t; e.hidden = false; }
  function hideError() { $('.ffm-error').hidden = true; }

  /* ---------- results ---------- */
  function fmt(x) { return String(Number(x.toPrecision(4))); }

  function showResult() {
    var r = state.res, te = state.test;
    var txt = 'Bandwidths chosen on the end of train.txt: σ<sub>min</sub> = ' + r.sigmaMin + ', σ = ' + r.sigma +
      '. Memory bank: ' + r.M.toLocaleString() + ' transitions. ';
    if (te) txt += 'Against test.txt: <strong>MSE ' + fmt(r.mse) + '</strong>, <strong>CRPS ' + fmt(r.crps) + '</strong>. ';
    txt += '(' + r.seconds.toFixed(1) + ' s)';
    $('.ffm-metrics').innerHTML = txt;
    $('.lg-truth').hidden = !te;
    $('.ffm-out').hidden = false;
    var sc = $('.ffm-scrub'); sc.max = r.H; sc.value = 0;
    buildPlots();
    playFrom(0);
  }

  var panels = [];
  function buildPlots() {
    var box = $('.ffm-plots'); box.innerHTML = ''; panels = [];
    state.dims.forEach(function (k) {
      var c = document.createElement('canvas');
      c.className = 'ffm-canvas';
      c.setAttribute('role', 'img');
      c.setAttribute('aria-label', 'Forecast of column ' + k + ' with its 10 to 90 percent band' + (state.test ? ', against the ground truth' : ''));
      box.appendChild(c);
      panels.push({ k: k, canvas: c, range: rangeFor(k) });
    });
    sizeCanvases();
  }

  function rangeFor(k) {
    var tr = state.train, te = state.test, r = state.res, d = tr.d, H = r.H;
    var ctx = Math.min(tr.T, Math.max(2 * H, 20)), lo = Infinity, hi = -Infinity, i, v;
    function see(x) { if (x < lo) lo = x; if (x > hi) hi = x; }
    for (i = tr.T - ctx; i < tr.T; i++) see(tr.y[i * d + k]);
    for (i = 0; i < H; i++) { see(r.q10[i * d + k]); see(r.q90[i * d + k]); see(r.mean[i * d + k]); if (te) see(te.y[i * d + k]); }
    if (hi - lo < 1e-12) { hi += 1; lo -= 1; }
    v = 0.08 * (hi - lo);
    return { x0: tr.T - ctx, x1: tr.T + H - 1, y0: lo - v, y1: hi + v };
  }

  function sizeCanvases() {
    var dpr = window.devicePixelRatio || 1, w = $('.ffm-plots').clientWidth || 600;
    var h = Math.round(Math.max(150, Math.min(210, w * 0.3)));
    panels.forEach(function (p) {
      p.canvas.style.height = h + 'px';
      p.canvas.width = Math.round(w * dpr); p.canvas.height = Math.round(h * dpr);
      p.w = w; p.h = h; p.dpr = dpr;
    });
  }

  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function niceTicks(a, b, n) {
    var span = b - a, step = Math.pow(10, Math.floor(Math.log10(span / n))), err = span / n / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    var out = [], t = Math.ceil(a / step) * step;
    for (; t <= b + 1e-9 * span; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
    return out;
  }

  function drawPanel(p, f, colors, bg) {
    var g = p.canvas.getContext('2d'), w = p.w, h = p.h, R = p.range, k = p.k;
    var tr = state.train, te = state.test, r = state.res, d = tr.d;
    var padL = 46, padR = 10, padT = 10, padB = 24;
    function X(x) { return padL + (x - R.x0) / (R.x1 - R.x0) * (w - padL - padR); }
    function Y(y) { return padT + (1 - (y - R.y0) / (R.y1 - R.y0)) * (h - padT - padB); }
    g.setTransform(p.dpr, 0, 0, p.dpr, 0, 0);
    g.fillStyle = bg; g.fillRect(0, 0, w, h);
    g.font = '11px ' + (cssVar('--sans') || 'sans-serif'); g.lineWidth = 1;
    /* grid and ticks */
    g.strokeStyle = colors.grid; g.fillStyle = colors.tick; g.textAlign = 'right'; g.textBaseline = 'middle';
    niceTicks(R.y0, R.y1, 4).forEach(function (t) {
      g.beginPath(); g.moveTo(padL, Y(t)); g.lineTo(w - padR, Y(t)); g.stroke();
      g.fillText(String(Number(t.toPrecision(6))), padL - 6, Y(t));
    });
    g.textAlign = 'center'; g.textBaseline = 'top';
    niceTicks(R.x0, R.x1, Math.max(3, Math.floor(w / 110))).forEach(function (t) { g.fillText(String(t), X(t), h - padB + 6); });
    g.save(); g.translate(11, padT + (h - padT - padB) / 2); g.rotate(-Math.PI / 2);
    g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(tr.d > 1 ? 'column ' + k : 'y', 0, 0); g.restore();
    g.save(); g.beginPath(); g.rect(padL, padT, w - padL - padR, h - padT - padB); g.clip();
    /* forecast start */
    g.setLineDash([2, 3]); g.strokeStyle = colors.tick;
    g.beginPath(); g.moveTo(X(tr.T - 0.5), padT); g.lineTo(X(tr.T - 0.5), h - padB); g.stroke(); g.setLineDash([]);
    /* train context */
    g.strokeStyle = colors.train; g.lineWidth = 1.4; g.beginPath();
    for (var i = R.x0; i < tr.T; i++) { var yy = Y(tr.y[i * d + k]); if (i === R.x0) g.moveTo(X(i), yy); else g.lineTo(X(i), yy); }
    g.stroke();
    var lastX = tr.T - 1, lastY = tr.y[(tr.T - 1) * d + k];
    if (f > 0) {
      /* band */
      g.fillStyle = colors.band; g.beginPath(); g.moveTo(X(lastX), Y(lastY));
      for (i = 0; i < f; i++) g.lineTo(X(tr.T + i), Y(r.q90[i * d + k]));
      for (i = f - 1; i >= 0; i--) g.lineTo(X(tr.T + i), Y(r.q10[i * d + k]));
      g.closePath(); g.fill();
      /* ground truth */
      if (te) {
        g.strokeStyle = colors.truth; g.lineWidth = 1.6; g.beginPath(); g.moveTo(X(lastX), Y(lastY));
        for (i = 0; i < f; i++) g.lineTo(X(tr.T + i), Y(te.y[i * d + k]));
        g.stroke();
      }
      /* forecast mean */
      g.strokeStyle = colors.mean; g.lineWidth = 1.9; g.setLineDash([6, 4]); g.beginPath(); g.moveTo(X(lastX), Y(lastY));
      for (i = 0; i < f; i++) g.lineTo(X(tr.T + i), Y(r.mean[i * d + k]));
      g.stroke(); g.setLineDash([]);
      if (f < r.H) {
        g.fillStyle = colors.mean; g.beginPath(); g.arc(X(tr.T + f - 1), Y(r.mean[(f - 1) * d + k]), 3.2, 0, 2 * Math.PI); g.fill();
      }
    }
    g.restore();
  }

  function palette() {
    return { train: cssVar('--faint') || '#888', truth: cssVar('--heading') || '#000', mean: cssVar('--accent') || '#1d7aa3',
             band: cssVar('--accent-soft') || 'rgba(29,122,163,.28)', grid: cssVar('--border') || '#ddd', tick: cssVar('--muted') || '#666' };
  }

  function draw(f) {
    if (!state.res) return;
    var colors = palette(), bg = cssVar('--bg-2') || '#fff';
    panels.forEach(function (p) { drawPanel(p, f, colors, bg); });
    $('.ffm-scrub').value = f;
    $('.ffm-step').textContent = 'step ' + f + ' / ' + state.res.H;
  }

  /* ---------- animation ---------- */
  var anim = { frame: 0, playing: false, raf: 0, t0: 0, f0: 0 };
  function duration() { return Math.min(9000, Math.max(3000, state.res.H * 35)); }
  function tick(now) {
    if (!anim.playing) return;
    var H = state.res.H, f = Math.min(H, anim.f0 + Math.floor((now - anim.t0) / duration() * H));
    if (f !== anim.frame) { anim.frame = f; draw(f); }
    if (f >= H) { anim.playing = false; setPlayLabel(); return; }
    anim.raf = requestAnimationFrame(tick);
  }
  function playFrom(f) {
    stopAnim();
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduce) { anim.frame = state.res.H; draw(anim.frame); setPlayLabel(); return; }
    anim.frame = f; anim.f0 = f; anim.t0 = performance.now(); anim.playing = true; draw(f); setPlayLabel();
    anim.raf = requestAnimationFrame(tick);
  }
  function stopAnim() { anim.playing = false; cancelAnimationFrame(anim.raf); setPlayLabel(); }
  function setPlayLabel() {
    var b = $('.ffm-play'); if (!b) return;
    b.textContent = anim.playing ? 'Pause' : 'Play'; b.setAttribute('aria-label', anim.playing ? 'Pause' : 'Play');
  }
  $('.ffm-play').addEventListener('click', function () {
    if (!state.res) return;
    if (anim.playing) { stopAnim(); return; }
    playFrom(anim.frame >= state.res.H ? 0 : anim.frame);
  });
  $('.ffm-scrub').addEventListener('input', function () { stopAnim(); anim.frame = +this.value; draw(anim.frame); });

  window.addEventListener('resize', function () { if (state.res) { sizeCanvases(); draw(anim.frame); } });
  new MutationObserver(function () { if (state.res) draw(anim.frame); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  /* ---------- downloads ---------- */
  function save(name, blob) {
    var a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  }
  $$('.ffm-dl').forEach(function (b) {
    b.addEventListener('click', function () {
      var r = state.res, what = b.getAttribute('data-what');
      if (!r) return;
      if (what === 'png') {
        var gap = 8, W = panels[0].canvas.width, Ht = 0;
        panels.forEach(function (p) { Ht += p.canvas.height + gap * p.dpr; });
        var c = document.createElement('canvas'); c.width = W; c.height = Ht;
        var g = c.getContext('2d'); g.fillStyle = cssVar('--bg') || '#fff'; g.fillRect(0, 0, W, Ht);
        var colors = palette(), bg = cssVar('--bg-2') || '#fff', y = 0;
        panels.forEach(function (p) { drawPanel(p, r.H, colors, bg); g.drawImage(p.canvas, 0, y); y += p.canvas.height + gap * p.dpr; });
        draw(anim.frame);
        c.toBlob(function (blob) { save('forecast.png', blob); });
        return;
      }
      var arr = r[what], lines = [];
      for (var i = 0; i < r.H; i++) {
        var row = [];
        for (var k = 0; k < r.d; k++) row.push(String(Number(arr[i * r.d + k].toPrecision(6))));
        lines.push(row.join('\t'));
      }
      save('forecast_' + what + '.txt', new Blob([lines.join('\n') + '\n'], { type: 'text/plain' }));
    });
  });

  refresh();
})();

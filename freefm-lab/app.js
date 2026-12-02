/* FreeFM Lab: the app. Loads train.txt / test.txt (or a bundled real dataset), runs FreeFM in a Web Worker
   (engine.js), and shows the forecast, the evidence behind each step ("Why this forecast?") and a trust report.
   Nothing leaves the browser. */
(function () {
  'use strict';
  if (!window.Worker) return;

  /* ===================================================================== data */
  var EXAMPLES = [
    { id: 'nyc-taxi', title: 'NYC taxi', desc: 'Passengers per hour · daily and weekly rhythm', rows: '2,664 → 24 rows', lags: 9, lagStep: 21, start: '2014-07-01 00:00', stepN: 1, stepU: 'hour' },
    { id: 'santafe-laser', title: 'Santa Fe laser', desc: 'Chaotic lab laser · the test window ends in a sudden collapse', rows: '1,000 → 100 rows', lags: 6 },
    { id: 'sunspots', title: 'Sunspots', desc: 'Yearly sunspot number · the 11-year cycle', rows: '280 → 11 rows', lags: 12, start: '1700', stepN: 1, stepU: 'year' },
    { id: 'elnino-sst', title: 'El Niño SST', desc: 'Pacific sea temperature (°C) · monthly', rows: '672 → 12 rows', lags: 16, start: '1950-01', stepN: 1, stepU: 'month' },
    { id: 'beijing-air', title: 'Beijing air', desc: 'PM2.5, dew point, temperature, pressure, wind · daily', rows: '1,795 → 7 rows · 5 columns', lags: 2, start: '2010-01-01', stepN: 1, stepU: 'day' },
    { id: 'lorenz', title: 'Lorenz-63', desc: 'The classic chaotic system · simulated', rows: '3,850 → 150 rows · 3 columns', lags: 1 }
  ];
  var BASE_NAMES = { mean: 'Average of train.txt', last: 'Last value, held flat', cycle: 'Repeat the last cycle', arima: 'ARIMA' };
  var state = { train: null, test: null, res: null, resFor: null, worker: null, dims: [0], step: 1, view: 'start',
                example: null, time: null, frame: 0, playing: false, raf: 0, dirty: false };

  function $(s, el) { return (el || document).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }

  /* ===================================================================== reading files */
  /* Reads plain text or CSV. Accepts, and says so: a header row of names, a first column of dates or labels (dates also
     give the start time and step), ";" as the separator with decimal commas. Refuses, with the fix: missing values,
     rows of different lengths, any other text. */
  function isNum(t) { return t !== '' && isFinite(Number(t)); }
  var MISSING = /^(|nan|na|n\/a|null|none|-|\?)$/i;
  function numOrGap(t) { return isNum(t) || MISSING.test(t); }        /* for spotting headers: a gap is not text */
  function parse(text, name) {
    var lines = text.split(/\r?\n/), raw = [], firstComment = null, notes = [], i, k;
    /* the separator: ";" (then "," is the decimal mark), else ",", else tab, else spaces */
    var data = lines.filter(function (l) { var t = l.trim(); return t && t.charAt(0) !== '#'; });
    var has = function (c) { return data.some(function (l) { return l.indexOf(c) >= 0; }); };
    var semi = has(';'), sep = semi ? ';' : has(',') ? ',' : has('\t') ? '\t' : null;
    var allTrail = !!sep && data.every(function (l) { return l.trim().slice(-1) === sep; });
    for (i = 0; i < lines.length; i++) {
      var ln = lines[i].trim();
      if (!ln) continue;
      if (ln.charAt(0) === '#') { if (firstComment === null && !raw.length) firstComment = ln.slice(1).trim(); continue; }
      var tok = (sep ? ln.split(sep) : ln.split(/\s+/)).map(function (t) { t = t.trim().replace(/^"(.*)"$/, '$1').trim(); return semi ? t.replace(/,/g, '.') : t; });
      if (allTrail && tok.length > 1 && tok[tok.length - 1] === '') tok.pop();   /* every row ends with the separator */
      raw.push({ n: i + 1, text: ln, tok: tok });
    }
    if (semi) notes.push('read “;” as the separator and “,” as the decimal mark');
    if (!raw.length) throw new Error(name + ' has no rows of numbers.');
    /* a first column of dates or labels: every row starts with text and the rest is numbers */
    function lead(tok) { return isNum(tok[0]) ? 0 : dateTokens(tok); }
    var labelCol = raw.length > 1 && raw.slice(1).every(function (r) { var l = lead(r.tok); return l > 0 && r.tok.length > l && r.tok.slice(l).every(numOrGap); });
    var dateCol = labelCol && raw.slice(1).slice(0, 3).every(function (r) { var t = parseStart(dateToken(r.tok)); return t !== null && !isNaN(t); });
    /* a header row: the first row has text where the next rows have numbers */
    var header = null, rows = [], cols = -1;
    var body = raw.slice(1), first = raw[0];
    var bodyNumeric = body.length > 0 && body.every(function (r) { return r.tok.slice(labelCol ? lead(r.tok) : 0).every(numOrGap); });
    var firstIsData = labelCol ? (lead(first.tok) > 0 && first.tok.slice(lead(first.tok)).every(isNum)) : first.tok.every(isNum);
    if (!firstIsData && bodyNumeric) { header = first.tok; raw = body; notes.push('used the first line as column names'); }
    if (labelCol) notes.push(dateCol ? 'took the first column as the time of each row' : 'ignored the first column (labels)');
    for (i = 0; i < raw.length; i++) {
      var r = raw[i], toks = labelCol ? r.tok.slice(lead(r.tok)) : r.tok, row = [];
      for (k = 0; k < toks.length; k++) {
        if (!isNum(toks[k])) {
          var shown = '“' + r.text.slice(0, 40) + (r.text.length > 40 ? '…' : '') + '”';
          if (MISSING.test(toks[k]))
            throw new Error(name + ', line ' + r.n + ': ' + (toks[k] === '' ? 'an empty value' : '“' + toks[k] + '”') + ' is not a number. Fill or remove missing values first: rows must be evenly spaced in time with no gaps.');
          if (!i && !header)
            throw new Error(name + ', line ' + r.n + ': ' + shown + ' is not all numbers. If it is a header, the rows below it must be numbers; or start it with # to keep it as a note.');
          throw new Error(name + ', line ' + r.n + ': ' + shown + ' is not all numbers. Every value must be a plain number (a first column of dates is fine).');
        }
        row.push(Number(toks[k]));
      }
      if (cols < 0) cols = row.length;
      else if (row.length !== cols)
        throw new Error(name + ', line ' + r.n + ': ' + row.length + ' values, but the first row has ' + cols + '. Every row needs one value per column.');
      rows.push(row);
    }
    var y = new Float64Array(rows.length * cols);
    for (i = 0; i < rows.length; i++) for (k = 0; k < cols; k++) y[i * cols + k] = rows[i][k];
    var names = null;
    if (header) { var h = header.slice(header.length - cols); if (h.length === cols) names = h; }
    else if (firstComment) { var t = firstComment.split(/[\s,;]+/).filter(Boolean); if (t.length === cols) names = t; }
    if (names) names = names.map(function (x) { return x.replace(/_/g, ' '); });
    var time = dateCol ? inferTime(dateToken(raw[0].tok), raw.length > 1 ? dateToken(raw[1].tok) : null) : null;
    return { y: y, T: rows.length, d: cols, name: name, names: names, notes: notes, time: time };
  }
  /* a date may be one token (2014-07-01T00:30) or two (2014-07-01 00:30:00) */
  function dateTokens(tok) { return tok.length > 2 && /^\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?$/.test(tok[1]) ? 2 : 1; }
  function dateToken(tok) { return tok.slice(0, dateTokens(tok)).join(' '); }
  function inferTime(a, b) {
    var t0 = parseStart(a), t1 = b ? parseStart(b) : null;
    if (t0 === null || isNaN(t0) || t1 === null || isNaN(t1) || t1 <= t0) return null;
    var d0 = new Date(t0), d1 = new Date(t1), months = (d1.getUTCFullYear() - d0.getUTCFullYear()) * 12 + d1.getUTCMonth() - d0.getUTCMonth();
    if (d0.getUTCDate() === d1.getUTCDate() && months > 0 && t1 - t0 >= 27 * 864e5) return months % 12 === 0 ? { start: a, n: months / 12, unit: 'year' } : { start: a, n: months, unit: 'month' };
    var ms = t1 - t0, units = [['week', 6048e5], ['day', 864e5], ['hour', 36e5], ['minute', 6e4]];
    for (var u = 0; u < units.length; u++) if (ms % units[u][1] === 0) return { start: a, n: ms / units[u][1], unit: units[u][0] };
    return null;
  }
  function colName(k) { var n = state.train && state.train.names; return n ? n[k] : (state.train && state.train.d > 1 ? 'column ' + (k + 1) : 'value'); }

  /* ===================================================================== time labels */
  var DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'], MONS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  var UNIT_MS = { minute: 6e4, hour: 36e5, day: 864e5, week: 6048e5 };
  function parseStart(s) {
    s = (s || '').trim(); if (!s) return null;
    var m = s.match(/^(\d{4})(?:[-/](\d{1,2})(?:[-/](\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z)?)?)?)?$/);
    if (!m) return NaN;
    var t = Date.UTC(+m[1], m[2] ? +m[2] - 1 : 0, m[3] ? +m[3] : 1, m[4] ? +m[4] : 0, m[5] ? +m[5] : 0);
    return isFinite(t) ? t : NaN;
  }
  function readTime() {
    var t0 = parseStart($('#o-start').value), n = Math.max(1, Math.round(+$('#o-stepN').value || 1)), u = $('#o-stepU').value;
    if (t0 === null) return null;
    if (isNaN(t0)) return 'bad';
    return { t0: t0, n: n, unit: u };
  }
  function timeOf(row) {
    var t = state.time; if (!t) return null;
    if (UNIT_MS[t.unit]) return new Date(t.t0 + row * t.n * UNIT_MS[t.unit]);
    var d = new Date(t.t0);
    if (t.unit === 'month') d.setUTCMonth(d.getUTCMonth() + row * t.n); else d.setUTCFullYear(d.getUTCFullYear() + row * t.n);
    return d;
  }
  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function fmtLong(row) {
    var t = state.time, d = timeOf(row);
    if (!d) return 'row ' + (row + 1).toLocaleString('en');
    var day = DAYS[d.getUTCDay()] + ' ' + d.getUTCDate() + ' ' + MONS[d.getUTCMonth()] + ' ' + d.getUTCFullYear();
    if (t.unit === 'minute' || t.unit === 'hour') return day + ', ' + pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes());
    if (t.unit === 'day') return day;
    if (t.unit === 'week') return 'week of ' + d.getUTCDate() + ' ' + MONS[d.getUTCMonth()] + ' ' + d.getUTCFullYear();
    if (t.unit === 'month') return MONS[d.getUTCMonth()] + ' ' + d.getUTCFullYear();
    return String(d.getUTCFullYear());
  }
  function plural(n, w) { return n + ' ' + w + (n === 1 ? '' : 's'); }
  function duration(rows) {
    var t = state.time;
    if (!t) return plural(rows, 'step');
    var n = rows * t.n, u = t.unit;
    if (u === 'minute' && n % 60 === 0) { n /= 60; u = 'hour'; }
    if (u === 'hour' && n % 24 === 0 && n >= 48) { n /= 24; u = 'day'; }
    if (u === 'day' && n % 7 === 0 && n >= 14 && n < 28) { n /= 7; u = 'week'; }
    if (u === 'month' && n % 12 === 0) { n /= 12; u = 'year'; }
    return plural(n, u);
  }
  /* "round" times for tick marks; returns [{row, label}] or null when no time is set */
  var TICK_STEPS = [[1, 'm'], [5, 'm'], [10, 'm'], [15, 'm'], [30, 'm'], [1, 'h'], [2, 'h'], [3, 'h'], [6, 'h'], [12, 'h'], [1, 'd'], [2, 'd'], [7, 'd'], [14, 'd'],
                    [1, 'M'], [2, 'M'], [3, 'M'], [6, 'M'], [1, 'y'], [2, 'y'], [5, 'y'], [10, 'y'], [20, 'y'], [50, 'y'], [100, 'y'], [200, 'y']];
  var APPROX = { m: 6e4, h: 36e5, d: 864e5, M: 2.63e9, y: 3.156e10 };
  function timeTicks(x0, x1, maxN) {
    if (!state.time) return null;
    var span = timeOf(x1) - timeOf(x0), rowMs = (timeOf(x0 + 1) - timeOf(x0)) * 0.999;
    for (var c = 0; c < TICK_STEPS.length; c++) {
      var k = TICK_STEPS[c][0], u = TICK_STEPS[c][1], len = k * APPROX[u];
      if (len < rowMs || span / len > maxN) continue;
      var out = [];
      for (var r = Math.ceil(x0); r <= x1; r++) {
        var d = timeOf(r), mi = d.getUTCMinutes(), h = d.getUTCHours(), day = Math.floor(d.getTime() / 864e5), ok;
        if (u === 'm') ok = (h * 60 + mi) % k === 0;
        else if (u === 'h') ok = mi === 0 && h % k === 0;
        else if (u === 'd') ok = mi === 0 && h === 0 && (k === 7 || k === 14 ? d.getUTCDay() === 1 && Math.floor((day + 3) / 7) % (k / 7) === 0 : day % k === 0);
        else if (u === 'M') ok = mi === 0 && h === 0 && d.getUTCDate() === 1 && d.getUTCMonth() % k === 0;
        else ok = mi === 0 && h === 0 && d.getUTCDate() === 1 && d.getUTCMonth() === 0 && d.getUTCFullYear() % k === 0;
        if (ok) out.push({ row: r, label: tickLabel(d, u, k, span) });
        if (out.length > maxN * 2) break;
      }
      if (out.length >= 2 && out.length <= maxN + 1) return out;
    }
    return null;
  }
  function tickLabel(d, u, k, span) {
    if (u === 'm' || u === 'h') return d.getUTCHours() === 0 && d.getUTCMinutes() === 0 ? d.getUTCDate() + ' ' + MONS[d.getUTCMonth()] : pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes());
    if (u === 'd') return span <= 21 * 864e5 ? DAYS[d.getUTCDay()] + ' ' + d.getUTCDate() : d.getUTCDate() + ' ' + MONS[d.getUTCMonth()];
    if (u === 'M') return d.getUTCMonth() === 0 ? MONS[0] + ' ' + d.getUTCFullYear() : MONS[d.getUTCMonth()];
    return String(d.getUTCFullYear());
  }
  function niceTicks(a, b, n) {
    var sp = b - a; if (!(sp > 0)) return [a];
    var step = Math.pow(10, Math.floor(Math.log10(sp / n))), err = sp / n / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    var out = [];
    for (var t = Math.ceil(a / step) * step; t <= b + 1e-9 * sp; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
    return out;
  }
  function xTicks(x0, x1, maxN) {
    return timeTicks(x0, x1, maxN) || niceTicks(x0 + 1, x1 + 1, maxN).filter(function (v) { return v === Math.round(v); })
      .map(function (v) { return { row: v - 1, label: v.toLocaleString('en') }; });
  }

  /* ===================================================================== numbers */
  function fmtNum(v) {
    if (!isFinite(v)) return '–';
    var a = Math.abs(v);
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 0 : 1).replace(/\.0$/, '') + 'M';
    if (a >= 1e4) return (v / 1e3).toFixed(a >= 1e5 ? 0 : 1).replace(/\.0$/, '') + 'k';
    if (a >= 100) return Math.round(v).toLocaleString('en');
    return String(Number(v.toPrecision(3)));
  }
  function fmtTick(v) { var a = Math.abs(v); if (a >= 1e4) return fmtNum(v); return String(Number(v.toPrecision(6))); }
  function pct(x) { return Math.round(100 * x) + '%'; }
  function ordinal(n) { return n + (n === 1 ? 'st' : n === 2 ? 'nd' : n === 3 ? 'rd' : 'th'); }
  function mean(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s / a.length; }

  /* ===================================================================== views and routing */
  function setView(v, focus) {
    if (['start', 'forecast', 'why', 'trust'].indexOf(v) < 0) v = 'start';
    state.view = v;
    $$('main > section').forEach(function (s) { s.hidden = s.getAttribute('data-view') !== v; });
    $$('.tab').forEach(function (t) { if (t.getAttribute('data-view') === v) t.setAttribute('aria-current', 'page'); else t.removeAttribute('aria-current'); });
    if (v === 'why') renderWhy();
    if (v === 'trust') renderTrust();
    if (v === 'forecast' && state.res) { renderForecast(); }
    if (location.hash !== '#' + v) history.replaceState(null, '', '#' + v);
    if (focus) { var h = $('#view-' + v + ' h1'); if (h) { h.setAttribute('tabindex', '-1'); h.focus({ preventScroll: false }); } window.scrollTo(0, 0); }
  }
  window.addEventListener('hashchange', function () { setView(location.hash.slice(1)); });
  $$('.tab').forEach(function (t) { t.addEventListener('click', function (e) { e.preventDefault(); setView(t.getAttribute('data-view'), true); }); });
  $('.brand').addEventListener('click', function (e) { e.preventDefault(); setView('start', true); });
  function markTabs() { $$('.tab[data-view="why"], .tab[data-view="trust"]').forEach(function (t) { t.classList.toggle('is-off', !state.res); }); }

  /* ===================================================================== theme */
  function applyTheme(mode) {
    var root = document.documentElement;
    if (mode === 'dark') root.setAttribute('data-theme', 'dark'); else root.removeAttribute('data-theme');
    var m = document.querySelector('meta[name="theme-color"]'); if (m) m.setAttribute('content', mode === 'dark' ? '#1b1d20' : '#fcfcfc');
    var b = $('#theme-btn'); b.textContent = mode === 'dark' ? 'Bright' : 'Dark';
    b.setAttribute('aria-label', 'Switch to ' + (mode === 'dark' ? 'bright' : 'dark') + ' display');
  }
  $('#theme-btn').addEventListener('click', function () {
    var mode = document.documentElement.getAttribute('data-theme') === 'dark' ? 'bright' : 'dark';
    applyTheme(mode); try { localStorage.setItem('display', mode); } catch (e) {}
  });
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'bright');

  /* ===================================================================== loading data */
  function setFile(role, data, keepExample) {
    if (state.worker) cancelRun();
    if (!keepExample && state.example) { state.example = null; $('#o-start').value = ''; }
    state[role] = data; state.res = null; state.step = 1; markTabs();
    if (role === 'train') state.dims = defaultDims(data ? data.d : 1);
    if (role === 'train' && data && data.time && !state.example) {        /* dates in the file: use them */
      $('#o-start').value = data.time.start.replace('T', ' ').replace(/Z$/, '');
      $('#o-stepN').value = data.time.n; $('#o-stepU').value = data.time.unit;
    }
    $$('.drop[data-role="' + role + '"], .minidrop[data-role="' + role + '"]').forEach(function (z) {
      z.classList.toggle('loaded', !!data);
      z.querySelector('.info').textContent = data ? (data.name !== role + '.txt' ? data.name + ': ' : '') + data.T.toLocaleString('en') + ' rows × ' + plural(data.d, 'column') + (data.names ? ' (' + data.names.join(', ') + ')' : '') + (data.notes && data.notes.length ? '. Note: ' + data.notes.join('; ') + '.' : '') :
        (z.classList.contains('drop') ? 'Choose or drop the file' : role === 'train' ? 'Choose or drop the file' : 'Optional: what came next');
    });
    refresh(); renderForecast();
  }
  function defaultDims(d) { var a = []; for (var k = 0; k < Math.min(d, 3); k++) a.push(k); return a; }
  function readFile(role, file) {
    hideErrors();
    var fr = new FileReader();
    fr.onload = function () {
      try { setFile(role, parse(String(fr.result), file.name)); }
      catch (e) { setFile(role, null); showError(e.message); }
    };
    fr.onerror = function () { showError('Could not read ' + file.name + '.'); };
    fr.readAsText(file);
  }
  $$('.drop, .minidrop').forEach(function (zone) {
    var role = zone.getAttribute('data-role'), input = zone.querySelector('input');
    input.addEventListener('change', function () { if (input.files[0]) readFile(role, input.files[0]); input.value = ''; });
    zone.addEventListener('dragover', function (e) { e.preventDefault(); zone.classList.add('over'); });
    zone.addEventListener('dragleave', function () { zone.classList.remove('over'); });
    zone.addEventListener('drop', function (e) { e.preventDefault(); zone.classList.remove('over'); if (e.dataTransfer.files[0]) readFile(role, e.dataTransfer.files[0]); });
  });
  $('#start-go').addEventListener('click', function () { setView('forecast', true); });
  $('#clear-btn').addEventListener('click', function () { hideErrors(); setFile('train', null); setFile('test', null); });

  function loadExample(id) {
    var ex = EXAMPLES.filter(function (e) { return e.id === id; })[0]; if (!ex) return;
    hideErrors();
    Promise.all(['train', 'test'].map(function (r) {
      return fetch('examples/' + id + '/' + r + '.txt').then(function (x) { if (!x.ok) throw new Error('Could not load the ' + ex.title + ' example.'); return x.text(); });
    })).then(function (txt) {
      state.example = ex;
      setFile('train', parse(txt[0], 'train.txt'), true); setFile('test', parse(txt[1], 'test.txt'), true);
      $('#o-lags').value = ex.lags; $('#o-lagStep').value = ex.lagStep || 1;
      $('#o-start').value = ex.start || ''; $('#o-stepN').value = ex.stepN || 1; $('#o-stepU').value = ex.stepU || 'hour';
      $('#suggest-out').hidden = true;
      setView('forecast', true); startRun();
    }).catch(function (e) { showError(e.message); });
  }
  $('#examples').innerHTML = EXAMPLES.map(function (e) {
    return '<button type="button" class="card example" data-ex="' + e.id + '"><b>' + e.title + '</b><span>' + e.desc + '</span><span class="mono">' + e.rows + '</span></button>';
  }).join('');
  $('#example-chips').innerHTML = EXAMPLES.map(function (e) { return '<button type="button" class="chip" data-ex="' + e.id + '" aria-pressed="false">' + e.title + '</button>'; }).join('');
  $$('[data-ex]').forEach(function (b) { b.addEventListener('click', function () { loadExample(b.getAttribute('data-ex')); }); });

  /* ===================================================================== settings, run button */
  function opt(id) {
    var el = $('#o-' + id), v = Math.round(Number(el.value)), lo = Number(el.min), hi = Number(el.max);
    if (!isFinite(v)) v = Number(el.defaultValue);
    v = Math.min(hi, Math.max(lo, v)); el.value = v; return v;
  }
  function refresh() {
    var tr = state.train, te = state.test, hint = '', ok = !!tr;
    if (!tr) hint = 'Load train.txt first, or pick an example.';
    else if (te && te.d !== tr.d) { ok = false; hint = 'train.txt has ' + plural(tr.d, 'column') + ' but test.txt has ' + te.d + '. Every row of both files needs one value per column, in the same order.'; }
    else hint = te ? 'Forecasts the ' + te.T.toLocaleString('en') + ' rows of test.txt and scores them.' : 'No test.txt: forecasts the number of steps set above. Add test.txt to score the forecast.';
    if (state.res && state.dirty) hint = 'Settings changed since this forecast: run it again to update.';
    $('#run-btn').disabled = !ok || !!state.worker;
    $('#suggest-btn').disabled = !ok || !!state.worker;
    $('#start-go').disabled = !tr;
    $('#clear-btn').hidden = !tr && !te;
    $('#run-hint').textContent = hint;
    $('#horizon-field').hidden = !!te;
    $$('#example-chips .chip').forEach(function (c) { c.setAttribute('aria-pressed', state.example && state.example.id === c.getAttribute('data-ex') ? 'true' : 'false'); });
  }
  $$('#view-forecast .side input, #view-forecast .side select').forEach(function (el) {
    if (el.type === 'file') return;
    el.addEventListener('change', function () {
      if (/o-(start|stepN|stepU)/.test(el.id)) { var t = readTime(); if (t !== 'bad') { state.time = t; if (state.res) renderForecast(); } }
      else if (state.res) state.dirty = true;
      refresh();
    });
  });
  function showError(t) { var e = state.view === 'start' ? $('#start-error') : $('#run-error'); e.textContent = t; e.hidden = false; }
  function hideErrors() { $('#start-error').hidden = true; $('#run-error').hidden = true; }

  /* ===================================================================== running */
  function startRun() {
    var tr = state.train, te = state.test;
    if (!tr || (te && te.d !== tr.d)) return;
    var t = readTime();
    if (t === 'bad') { showError('Start time: use a date like 2014-07-01, 2014-07-01 13:00, 2014-07 or 2014.'); return; }
    state.time = t; hideErrors(); stopAnim();
    var msg = { train: tr.y, T: tr.T, d: tr.d, test: te ? te.y : null, H: te ? te.T : 0, horizon: opt('horizon'), lags: opt('lags'),
                lagStep: opt('lagStep'), nSamples: opt('nSamples'), odeSteps: opt('odeSteps'), seed: 0 };
    var span = (msg.lags - 1) * msg.lagStep;
    if (tr.T - span < 20) { showError('train.txt has ' + tr.T + ' rows, too few for ' + msg.lags + ' delays ' + msg.lagStep + ' apart. Use fewer delays or more data.'); return; }
    var w = spawn(msg, function (res) {
      state.res = res; state.resFor = { lags: msg.lags, lagStep: msg.lagStep }; state.dirty = false; state.step = 1; state.popOpen = false;
      markTabs(); renderForecast(true); refresh();
    });
    if (!w) return;
    var M = tr.T, D = tr.d * msg.lags, H = msg.test ? msg.H : msg.horizon;
    var cost = (9 * 800 * msg.odeSteps * 0.8 * M + H * msg.odeSteps * msg.nSamples * M + 400 * M) * D;
    setProgress(0, cost > 3e10 ? 'This is a large problem: it may take a few minutes. Choosing the bandwidths…' : 'Choosing the bandwidths on the last 20% of train.txt…');
  }
  function spawn(msg, done) {
    var w;
    try { w = new Worker('engine.js'); } catch (e) { showError('Could not start the computation in this browser.'); return null; }
    state.worker = w; $('#progress-box').hidden = false; refresh();
    w.onmessage = function (ev) {
      var m = ev.data;
      if (m.type === 'progress') {
        var p = m.p;
        if (p.phase === 'select') setProgress(0.4 * p.done / p.total, 'Choosing the bandwidths: ' + p.done + ' of ' + p.total + ' settings tried…');
        else if (p.phase === 'stability') setProgress(0.4, 'Checking that the chosen bandwidths give a stable forecast…');
        else if (p.phase === 'familiar') setProgress(0.42, 'Comparing the latest state with the past…');
        else if (p.phase === 'forecast') setProgress(0.45 + 0.45 * p.done / p.total, 'Forecasting: step ' + p.done + ' of ' + p.total + '…');
        else if (p.phase === 'baselines') setProgress(0.92, 'Fitting the baselines, including ARIMA, on train.txt…');
        else if (p.phase === 'backtest') setProgress(0.9 + 0.1 * p.done / p.total, 'Checking the band on the end of train.txt: step ' + p.done + ' of ' + p.total + '…');
        else if (p.phase === 'suggest') setProgress(p.done / p.total, 'Trying delay settings on the end of train.txt: ' + p.done + ' of ' + p.total + '…');
      } else if (m.type === 'result') { finish(); done(m.res); }
      else if (m.type === 'error') { finish(); showError(m.message); }
    };
    w.onerror = function (e) { finish(); showError('The computation stopped: ' + (e.message || 'unknown error')); };
    w.postMessage(msg);
    return w;
  }
  function finish() { if (state.worker) state.worker.terminate(); state.worker = null; $('#progress-box').hidden = true; refresh(); }
  function cancelRun() { finish(); setProgress(0, ''); }
  function setProgress(f, text) { $('#progress-box .progress span').style.width = Math.round(100 * f) + '%'; if (text) $('#progress-text').textContent = text; }
  $('#run-btn').addEventListener('click', startRun);
  $('#cancel-btn').addEventListener('click', cancelRun);
  $('#suggest-btn').addEventListener('click', function () {
    var tr = state.train; if (!tr) return;
    hideErrors();
    var msg = { task: 'suggest', train: tr.y, T: tr.T, d: tr.d, H: state.test ? state.test.T : opt('horizon'), lagStep: opt('lagStep'), odeSteps: opt('odeSteps'), seed: 0 };
    setProgress(0, 'Trying delay settings on the end of train.txt…');
    spawn(msg, function (res) {
      var out = $('#suggest-out'), r = res.ranked.slice(0, 4);
      out.innerHTML = '<span class="muted">Average of ' + (res.windows > 1 ? res.windows + ' backtests' : 'a backtest') + ' on the last ' + plural(res.windows * res.horizon, 'row') + ' of train.txt' +
        (res.rows < tr.T ? ' (using its last ' + res.rows.toLocaleString('en') + ' rows)' : '') + '; test.txt is never used. Best first:</span><ol>' +
        r.map(function (x, i) { return '<li><span>' + plural(x.lags, 'delay') + (x.lags > 1 && x.lagStep > 1 ? ', ' + x.lagStep + ' rows apart' : '') + (i === 0 ? ' <b>best</b>' : '') + '</span><button type="button" class="btn small" data-lags="' + x.lags + '" data-lagstep="' + x.lagStep + '">Use</button></li>'; }).join('') + '</ol>';
      out.hidden = false;
      $$('button[data-lags]', out).forEach(function (b) { b.addEventListener('click', function () { $('#o-lags').value = b.getAttribute('data-lags'); $('#o-lagStep').value = b.getAttribute('data-lagstep'); if (state.res) state.dirty = true; refresh(); $('#run-btn').focus(); }); });
    });
  });

  /* ===================================================================== scores used by several views */
  function scoreRows() {
    var r = state.res; if (!r || !r.baselines) return null;
    var rows = [{ id: 'freefm', name: 'FreeFM (' + plural(r.lags, 'delay') + (r.lags > 1 && r.lagStep > 1 ? ', ' + r.lagStep + ' rows apart' : '') + ')', rmse: r.rmseCol }];
    r.baselines.forEach(function (b) {
      var name = BASE_NAMES[b.id];
      if (b.id === 'cycle') {
        var ps = b.period.filter(function (p) { return p > 1; }), same = ps.every(function (p) { return p === ps[0]; });
        name += same ? ' (every ' + duration(ps[0]) + ')' : ' (detected per column)';
      }
      if (b.id === 'arima') name += r.d === 1 ? ' (' + b.orders[0].join(', ') + (b.orders[0][1] === 1 && b.constants[0] ? ', with drift' : '') + ')' : ' (order chosen per column)';
      rows.push({ id: b.id, name: name, rmse: b.rmse });
    });
    rows.forEach(function (row) { var s = 0; for (var k = 0; k < r.d; k++) s += row.rmse[k] / r.sd[k]; row.norm = s / r.d; });
    var sorted = rows.slice().sort(function (a, b) { return a.norm - b.norm; });
    rows.forEach(function (row) { row.rank = sorted.indexOf(row) + 1; });
    return rows;
  }
  function coverageStatus(c) {
    if (c < 0.7) return { cls: 'watch', label: 'Too narrow', text: 'less often than promised: the band is too narrow, so the forecast is more uncertain than it looks.' };
    if (c > 0.92) return { cls: 'watch', label: 'Too wide', text: 'more often than promised: the band is wider than it needs to be.' };
    if (c >= 0.8) return { cls: 'good', label: 'Good', text: c > 0.85 ? 'a little more often than promised: the band errs on the cautious side.' : 'about as often as promised.' };
    return { cls: 'good', label: 'Good', text: 'a little less often than promised: the band is slightly narrow.' };
  }
  /* the band's verdict over all columns: the average can look fine while columns disagree */
  function bandVerdict(r) {
    var c = mean(r.coverage), overall = coverageStatus(c);
    if (r.d === 1) return { c: c, cls: overall.cls, label: overall.label, text: overall.text };
    var per = Array.prototype.map.call(r.coverage, function (v) { return coverageStatus(v); });
    var flagged = per.filter(function (x) { return x.cls !== 'good'; });
    if (!flagged.length) return { c: c, cls: 'good', label: 'Good', text: overall.text };
    var same = flagged.every(function (x) { return x.label === flagged[0].label; }) && flagged.length === per.length;
    var parts = per.map(function (x, k) { return esc(colName(k)) + ' ' + pct(r.coverage[k]) + (x.cls === 'good' ? '' : ' (' + x.label.toLowerCase() + ')'); });
    return { c: c, cls: 'watch', label: same ? flagged[0].label : 'Mixed', text: 'it varies by column: ' + parts.join(', ') + '.', perCol: true };
  }
  var ICON = {
    good: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M5 12l5 5 9-10"/></svg>',
    watch: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16.5v.5"/></svg>',
    bad: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/></svg>',
    info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M4 12h12M12 6l6 6-6 6"/></svg>'
  };
  function pill(cls, label) { return '<span class="pill ' + cls + '">' + ICON[cls] + esc(label) + '</span>'; }
  function famInfo(f) {
    if (f.status === 'familiar') return { cls: 'good', label: 'Familiar' };
    if (f.status === 'unusual') return { cls: 'watch', label: 'Unusual' };
    return { cls: 'bad', label: 'Unfamiliar' };
  }
  /* the first step's strongest match is the stretch just before the forecast starts: nothing genuinely earlier fits */
  function selfMatch() { var r = state.res; if (!r || !r.attribution[0] || !r.attribution[0].top[0]) return false; return r.attribution[0].top[0].row >= r.T - r.familiarity.w; }

  /* ===================================================================== forecast view */
  var renderId = 0;
  function renderForecast(fresh) {
    var body = $('#fc-body'), r = state.res, tr = state.train, te = state.test;
    $('#fc-alert').innerHTML = '';
    $('#bw-line').hidden = !r;
    if (!r || !tr) {
      $('#fc-title').textContent = state.example ? state.example.title : 'Forecast';
      $('#fc-sub').textContent = '';
      body.innerHTML = '<div class="card placeholder"><b style="color:var(--heading)">No forecast yet</b><span>' +
        (tr ? 'Check the settings on the left, then run the forecast.' : 'Load train.txt (and optionally test.txt) or pick one of the real datasets, then run the forecast.') + '</span></div>';
      return;
    }
    $('#bw-line').innerHTML = 'Bandwidths chosen on the end of train.txt: <span class="mono nowrap">σ_min ' + r.sigmaMin + ', σ ' + r.sigma + '</span>. Memory bank: ' + r.M.toLocaleString('en') + ' transitions. (' + r.seconds.toFixed(1) + ' s on this device)';
    $('#fc-title').textContent = (state.example ? state.example.title : 'Your data') + ': the next ' + duration(r.H);
    $('#fc-sub').textContent = state.time ? fmtLong(r.T) + ' – ' + fmtLong(r.T + r.H - 1) : 'rows ' + (r.T + 1).toLocaleString('en') + '–' + (r.T + r.H).toLocaleString('en');
    var f = r.familiarity, fi = famInfo(f);
    if (f.status !== 'familiar') {
      $('#fc-alert').innerHTML = '<div class="alert' + (f.status === 'unusual' ? ' watch' : '') + '" role="alert"><b>' +
        (f.status === 'unusual' ? ICON.watch : ICON.bad) +
        (f.status === 'unusual' ? 'Less familiar situation: check the evidence' : 'Unfamiliar situation: treat this forecast with caution') + '</b><span>' +
        'The latest stretch of your data is further from anything in train.txt than ' + (f.status === 'unusual' ? '95%' : '99%') + ' of past states are from each other. FreeFM can only replay what it has seen' +
        (selfMatch() ? '; here its strongest match is the stretch just before the forecast starts, so there is little to replay.' : '.') +
        ' <a href="#trust" data-go="trust">See the trust report</a>.</span></div>';
      wireGo($('#fc-alert'));
    }
    var html = '';
    if (r.d > 1) html += '<div class="chips" role="group" aria-label="Columns to show"><span class="small muted" style="align-self:center;margin-right:4px">Columns to show</span>' +
      Array.apply(null, { length: r.d }).map(function (_, k) {
        return '<label class="chip' + (state.dims.indexOf(k) >= 0 ? ' on' : '') + '"><input type="checkbox" data-col="' + k + '"' + (state.dims.indexOf(k) >= 0 ? ' checked' : '') + '>' + esc(colName(k)) + '</label>';
      }).join('') + '</div>';
    html += '<section class="card chartcard"><div class="legend"><span><i class="l-train"></i>train</span>' + (te ? '<span><i class="l-truth"></i>actual (test.txt)</span>' : '') +
      '<span><i class="l-mean"></i>FreeFM mean</span><span><i class="l-band"></i>10–90% band</span></div><div id="panels"></div>' +
      '<div class="controls"><button type="button" class="btn small" id="play-btn">Play</button><input type="range" id="scrub" min="0" max="' + r.H + '" value="' + r.H + '" aria-label="Forecast step shown"><span class="mono small muted" id="step-lbl"></span></div>' +
      '<p class="small muted">Click or tap the forecast (or focus the chart and use the arrow keys) to pick a step, then see which moments of your past data it was built from.</p></section>';
    html += metricsHTML();
    if (r.d > 1 && r.baselines) html += '<section class="card box"><h2 class="lbl">Each column against test.txt</h2>' + columnTable() + '</section>';
    html += '<div class="downloads"><span class="lbl" style="margin-right:4px">Download</span>' +
      ['mean', 'q10', 'q90'].map(function (w) { return '<button type="button" class="btn small" data-dl="' + w + '">forecast_' + w + '.txt</button>'; }).join('') +
      '<button type="button" class="btn small" data-dl="png">forecast.png</button><button type="button" class="btn small" data-dl="evidence">evidence.csv</button></div>';
    body.innerHTML = html;
    $$('input[data-col]', body).forEach(function (cb) {
      cb.addEventListener('change', function () {
        var sel = $$('input[data-col]', body).filter(function (c) { return c.checked; }).map(function (c) { return +c.getAttribute('data-col'); });
        if (!sel.length) { cb.checked = true; return; }
        state.dims = sel; renderForecast();
      });
    });
    wireGo(body);
    $('#play-btn').addEventListener('click', function () { if (state.playing) stopAnim(); else playFrom(state.frame >= r.H ? 0 : state.frame); });
    $('#scrub').addEventListener('input', function () { stopAnim(); state.frame = +this.value; drawFrame(); });
    $$('[data-dl]', body).forEach(function (b) { b.addEventListener('click', function () { download(b.getAttribute('data-dl')); }); });
    buildPanels();
    if (fresh) playFrom(0); else { if (!state.playing) state.frame = r.H; drawFrame(); }
  }
  function wireGo(el) { $$('[data-go]', el).forEach(function (a) { a.addEventListener('click', function (e) { e.preventDefault(); setView(a.getAttribute('data-go'), true); }); }); }

  function metricsHTML() {
    var r = state.res, te = state.test, rows = scoreRows(), html = '<div class="metrics">';
    var bv = bandVerdict(r), c = bv.c, cs = bv;
    function card(lbl, big, sub, badge, link) {
      return '<div class="card metric"><span class="lbl">' + lbl + '</span><span class="big"><span>' + big + '</span>' + (badge || '') + '</span><p>' + sub + '</p>' + (link || '') + '</div>';
    }
    if (te) {
      if (r.d === 1) {
        var rm = r.rmseCol[0], lvl = mean(te.y), allPos = Array.prototype.every.call(te.y, function (v) { return v >= 0; });
        html += card('Typical error', fmtNum(rm), 'Root-mean-square error against test.txt' + (allPos && lvl > 0 ? ': ' + pct(rm / lvl) + ' of the average level of ' + fmtNum(lvl) + '.' : ', in the units of your data.'));
        html += card('CRPS', fmtNum(r.crps), 'Scores the whole band, not just the mean. Lower is better; same units as the data.');
      } else {
        var nr = 0, nc = 0; for (var k = 0; k < r.d; k++) { nr += r.rmseCol[k] / r.sd[k] / r.d; nc += r.crpsCol[k] / r.sd[k] / r.d; }
        html += card('Typical error', nr.toFixed(2), 'Average over columns of the root-mean-square error, in units of each column\'s spread in train.txt. Per column below.');
        html += card('CRPS', nc.toFixed(2), 'Scores the whole band, not just the mean, in the same spread units. Lower is better.');
      }
    }
    html += card('Band coverage', pct(c), (r.coverageOn === 'test' ? (r.d === 1 ? 'of the ' + r.H.toLocaleString('en') + ' test steps' : 'of the test values (average over columns)') :
      'in a backtest on the last ' + plural(r.backtestH, 'row') + ' of train.txt') + ' fell inside the 80% band' + (bv.perCol ? '; ' + bv.text : '.'), pill(cs.cls, cs.label));
    if (rows) {
      var me = rows[0];
      html += card('Against baselines', ordinal(me.rank) + ' of ' + rows.length, me.rank === 1 ? 'FreeFM beats every baseline on this test.' :
        '“' + esc(rows.filter(function (x) { return x.rank === 1; })[0].name) + '” is more accurate here.', pill(me.rank === 1 ? 'good' : 'watch', me.rank === 1 ? 'Best' : 'Watch'),
        '<a href="#trust" data-go="trust" class="small">See the trust report →</a>');
    } else html += card('Against baselines', '–', 'Add test.txt to score the forecast and compare it with standard baselines, including ARIMA.');
    return html + '</div>';
  }
  function columnTable() {
    var r = state.res, rows = scoreRows(), html = '<div class="tablewrap"><table class="data"><thead><tr><th scope="col">Column</th>';
    rows.forEach(function (row) { html += '<th scope="col">' + esc(row.id === 'freefm' ? 'FreeFM' : BASE_NAMES[row.id]) + '</th>'; });
    html += '<th scope="col">80% band coverage</th></tr></thead><tbody>';
    for (var k = 0; k < r.d; k++) {
      var cs = coverageStatus(r.coverage[k]);
      html += '<tr><td>' + esc(colName(k)) + '</td>' + rows.map(function (row) { return '<td class="num">' + fmtNum(row.rmse[k]) + '</td>'; }).join('') +
        '<td><span class="mono" style="color:var(--heading)">' + pct(r.coverage[k]) + '</span> <span class="small" style="color:var(--' + cs.cls + ');font-weight:600">' + cs.label + '</span></td></tr>';
    }
    return html + '</tbody></table></div><p class="small muted">Root-mean-square error per column, in each column\'s own units. Lower is better.</p>';
  }

  /* ---------- forecast charts (SVG; colours come from the theme) ---------- */
  var panels = [];
  function buildPanels() {
    var box = $('#panels'); if (!box) return;
    var r = state.res, tr = state.train, te = state.test, W = Math.max(280, box.clientWidth || 600), id = ++renderId;
    var narrow = W < 520, Hpx = narrow ? 180 : Math.round(Math.max(190, Math.min(250, W * 0.27)));
    var pl = 50, pr = 12, pt = 12, pb = 26, ctx = Math.min(tr.T, Math.max(2 * r.H, 48)), x0 = tr.T - ctx, x1 = tr.T - 1 + r.H, d = r.d;
    panels = []; box.innerHTML = '';
    state.dims.forEach(function (k, pi) {
      var lo = Infinity, hi = -Infinity, i;
      function see(v) { if (v < lo) lo = v; if (v > hi) hi = v; }
      for (i = x0; i < tr.T; i++) see(tr.y[i * d + k]);
      for (i = 0; i < r.H; i++) { see(r.q10[i * d + k]); see(r.q90[i * d + k]); see(r.mean[i * d + k]); if (te) see(te.y[i * d + k]); }
      if (hi - lo < 1e-12) { hi += 1; lo -= 1; }
      var padv = 0.06 * (hi - lo); lo -= padv; hi += padv;
      var X = function (x) { return pl + (x - x0) / (x1 - x0) * (W - pl - pr); }, Y = function (v) { return pt + (1 - (v - lo) / (hi - lo)) * (Hpx - pt - pb); };
      var g = '', ty = niceTicks(lo, hi, narrow ? 3 : 4);
      ty.forEach(function (t) { g += '<line class="grid" x1="' + pl + '" x2="' + (W - pr) + '" y1="' + Y(t).toFixed(1) + '" y2="' + Y(t).toFixed(1) + '"/><text x="' + (pl - 6) + '" y="' + (Y(t) + 4).toFixed(1) + '" text-anchor="end">' + fmtTick(t) + '</text>'; });
      xTicks(x0, x1, Math.max(3, Math.floor((W - pl) / (narrow ? 80 : 95)))).forEach(function (t) { var xp = X(t.row); g += '<text x="' + xp.toFixed(1) + '" y="' + (Hpx - 8) + '" text-anchor="' + (xp > W - 34 ? 'end' : 'middle') + '">' + esc(t.label) + '</text>'; });
      var trn = [], mn = [], tru = [], up = [], dn = [];
      for (i = x0; i < tr.T; i++) trn.push(X(i).toFixed(1) + ',' + Y(tr.y[i * d + k]).toFixed(1));
      var lx = X(tr.T - 1).toFixed(1), ly = Y(tr.y[(tr.T - 1) * d + k]).toFixed(1);
      mn.push(lx + ',' + ly); tru.push(lx + ',' + ly); up.push(lx + ',' + ly);
      for (i = 0; i < r.H; i++) {
        var xx = X(tr.T + i).toFixed(1);
        mn.push(xx + ',' + Y(r.mean[i * d + k]).toFixed(1)); up.push(xx + ',' + Y(r.q90[i * d + k]).toFixed(1)); dn.unshift(xx + ',' + Y(r.q10[i * d + k]).toFixed(1));
        if (te) tru.push(xx + ',' + Y(te.y[i * d + k]).toFixed(1));
      }
      var cid = 'clip' + id + '_' + pi, sx = X(tr.T - 0.5).toFixed(1);
      var svg = '<svg class="chart" viewBox="0 0 ' + W + ' ' + Hpx + '" width="' + W + '" height="' + Hpx + '" tabindex="0" role="img" aria-label="' +
        esc(colName(k) + ': the end of train.txt, then the ' + duration(r.H) + ' FreeFM forecast mean and its 10 to 90 percent band' + (te ? ', against the actual values' : '') + '. Use the left and right arrow keys to pick a forecast step.') + '">' +
        '<defs><clipPath id="' + cid + '"><rect x="' + lx + '" y="0" width="0" height="' + Hpx + '"/></clipPath></defs>' + g +
        '<line class="s-split" x1="' + sx + '" x2="' + sx + '" y1="' + pt + '" y2="' + (Hpx - pb) + '"/>' +
        '<polyline class="s-train" points="' + trn.join(' ') + '"/>' +
        '<g clip-path="url(#' + cid + ')"><polygon class="s-band" points="' + up.concat(dn).join(' ') + '"/>' + (te ? '<polyline class="s-truth" points="' + tru.join(' ') + '"/>' : '') +
        '<polyline class="s-mean" points="' + mn.join(' ') + '"/></g>' +
        '<line class="s-mark" x1="0" x2="0" y1="' + pt + '" y2="' + (Hpx - pb) + '" stroke-dasharray="3 3" visibility="hidden"/><circle class="s-sel" r="5.5" cx="0" cy="0" visibility="hidden"/>' +
        '<rect class="s-hit" x="' + sx + '" y="' + pt + '" width="' + (W - pr - sx) + '" height="' + (Hpx - pt - pb) + '"/></svg>';
      var div = document.createElement('div'); div.className = 'panel';
      div.innerHTML = (r.d > 1 ? '<div class="panel-name">' + esc(colName(k)) + '</div>' : '') + svg + (pi === 0 ? '<div class="card pop" hidden></div>' : '');
      box.appendChild(div);
      var el = $('svg', div), p = { k: k, svg: el, clip: $('#' + cid + ' rect', div), X: X, Y: Y, lx: +lx, W: W, H: Hpx, div: div, pop: $('.pop', div) };
      panels.push(p);
      $('.s-hit', el).addEventListener('click', function (ev) {
        var bb = el.getBoundingClientRect(), x = (ev.clientX - bb.left) * W / bb.width;
        var row = x0 + (x - pl) / (W - pl - pr) * (x1 - x0);
        selectStep(Math.round(row) - tr.T + 1);
      });
      el.addEventListener('keydown', function (ev) {
        if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') { ev.preventDefault(); selectStep(state.step + (ev.key === 'ArrowRight' ? 1 : -1)); }
        else if (ev.key === 'Enter') { ev.preventDefault(); setView('why', true); }
      });
    });
  }
  function selectStep(h) {
    var r = state.res; if (!r) return;
    state.step = Math.max(1, Math.min(r.H, h)); state.popOpen = true;
    if (state.frame < state.step) { stopAnim(); state.frame = r.H; }
    drawFrame();
  }
  function drawFrame() {
    var r = state.res, te = state.test, tr = state.train; if (!r) return;
    var f = state.frame;
    panels.forEach(function (p, pi) {
      p.clip.setAttribute('width', Math.max(0, p.X(tr.T - 1 + f) - p.lx + 0.5));
      var show = f >= state.step, sx = p.X(tr.T - 1 + state.step), sy = p.Y(r.mean[(state.step - 1) * r.d + p.k]);
      var mk = $('.s-mark', p.svg), c = $('.s-sel', p.svg);
      mk.setAttribute('x1', sx); mk.setAttribute('x2', sx); c.setAttribute('cx', sx); c.setAttribute('cy', sy);
      mk.setAttribute('visibility', show ? 'visible' : 'hidden'); c.setAttribute('visibility', show ? 'visible' : 'hidden');
      if (p.pop) {
        p.pop.hidden = !(show && state.popOpen);
        if (show && state.popOpen) {
          var k = p.k, h = state.step, i = (h - 1) * r.d + k;
          p.pop.innerHTML = '<b>' + esc(fmtLong(tr.T - 1 + h)) + '</b><span>step ' + h + ' · forecast <span class="mono" style="color:var(--mean)">' + fmtNum(r.mean[i]) + '</span>' +
            (te ? ' · actual <span class="mono" style="color:var(--heading)">' + fmtNum(te.y[i]) + '</span>' : '') + '</span><span class="muted">band ' + fmtNum(r.q10[i]) + ' to ' + fmtNum(r.q90[i]) + '</span>' +
            '<button type="button">Why this forecast? →</button>';
          $('button', p.pop).addEventListener('click', function () { setView('why', true); });
          var bb = p.svg.getBoundingClientRect(), scale = bb.width / p.W || 1, px = sx * scale, py = sy * scale;
          var left = px + 14, w = 250; if (left + w > bb.width) left = Math.max(0, px - w - 14);
          p.pop.style.left = left + 'px'; p.pop.style.top = Math.max(0, Math.min(py - 30, bb.height - 110)) + 'px';
        }
      }
    });
    var sc = $('#scrub'); if (sc) sc.value = f;
    var sl = $('#step-lbl'); if (sl) sl.textContent = 'step ' + f + ' / ' + r.H;
  }
  function duration_ms() { return Math.min(9000, Math.max(3000, state.res.H * 35)); }
  function playFrom(f) {
    stopAnim();
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduce) { state.frame = state.res.H; drawFrame(); return; }
    state.frame = f; state.playing = true; var t0 = performance.now(), f0 = f, H = state.res.H;
    $('#play-btn').textContent = 'Pause';
    (function tick(now) {
      if (!state.playing) return;
      var nf = Math.min(H, f0 + Math.floor((now - t0) / duration_ms() * H));
      if (nf !== state.frame) { state.frame = nf; drawFrame(); }
      if (nf >= H) { stopAnim(); return; }
      state.raf = requestAnimationFrame(tick);
    })(t0);
    drawFrame();
  }
  function stopAnim() { state.playing = false; cancelAnimationFrame(state.raf); var b = $('#play-btn'); if (b) b.textContent = 'Play'; }
  var rz = 0;
  window.addEventListener('resize', function () { clearTimeout(rz); rz = setTimeout(function () { if (state.res && state.view === 'forecast') { buildPanels(); drawFrame(); } if (state.view === 'why' && state.res) whyMain(); }, 150); });

  /* ===================================================================== why view */
  function renderWhy() {
    var root = $('#why-root'), r = state.res, te = state.test;
    if (!r) { root.innerHTML = '<div class="mainc"><h1>Why this forecast?</h1><div class="card placeholder"><span>Run a forecast first: then every step can be traced to the moments of your past data it was built from.</span><a class="btn" href="#forecast" data-go="forecast">Go to the forecast</a></div></div>'; wireGo(root); return; }
    var k = state.dims[0];
    root.innerHTML = '<aside class="why-side"><h1 class="lbl" style="font-family:var(--sans)">Forecast step</h1>' +
      '<div class="card box"><b style="color:var(--heading);font-size:17px" id="w-when"></b><span class="small muted" id="w-sub"></span>' +
      '<div class="stepper"><button type="button" class="btn small" id="w-prev" aria-label="Previous step">◀</button><input type="range" id="w-step" min="1" max="' + r.H + '" value="' + state.step + '" aria-label="Forecast step"><button type="button" class="btn small" id="w-next" aria-label="Next step">▶</button></div>' +
      '<div class="chips"><button type="button" class="chip" data-jump="1">First step</button>' + (te ? '<button type="button" class="chip" data-jump="miss">Biggest miss</button>' : '') + '<button type="button" class="chip" data-jump="' + r.H + '">Last step</button></div></div>' +
      (r.d > 1 ? '<label class="field">Column shown<select id="w-col">' + Array.apply(null, { length: r.d }).map(function (_, j) { return '<option value="' + j + '"' + (j === k ? ' selected' : '') + '>' + esc(colName(j)) + '</option>'; }).join('') + '</select></label>' : '') +
      '<p class="small muted">These are FreeFM\'s own attention weights over the transitions in train.txt, averaged along the flow and over the forecast paths: the forecast is computed from them, not explained after the fact.</p>' +
      '<a class="btn" href="#forecast" data-go="forecast">← Back to the forecast</a></aside><div class="mainc" id="w-main"></div>';
    wireGo(root);
    function go(h) { state.step = Math.max(1, Math.min(r.H, h)); $('#w-step').value = state.step; whyMain(); }
    $('#w-step').addEventListener('input', function () { go(+this.value); });
    $('#w-prev').addEventListener('click', function () { go(state.step - 1); });
    $('#w-next').addEventListener('click', function () { go(state.step + 1); });
    $$('[data-jump]', root).forEach(function (b) {
      b.addEventListener('click', function () {
        var j = b.getAttribute('data-jump'), kk = state.dims[0];
        if (j === 'miss') { var best = -1, bi = 1; for (var q = 0; q < r.H; q++) { var e = Math.abs(r.mean[q * r.d + kk] - te.y[q * r.d + kk]); if (e > best) { best = e; bi = q + 1; } } go(bi); }
        else go(+j);
      });
    });
    var wc = $('#w-col'); if (wc) wc.addEventListener('change', function () { var j = +wc.value; state.dims = [j].concat(state.dims.filter(function (x) { return x !== j; })); whyMain(); });
    whyMain();
  }
  function whyMain() {
    var r = state.res, tr = state.train, te = state.test, h = state.step, a = r.attribution[h - 1], k = state.dims[0];
    var top = a.top.filter(function (t) { return t.w >= 0.005; }).slice(0, 6);
    var i = (h - 1) * r.d + k, big = a.top.filter(function (t) { return t.w >= 0.05; }).length;
    $('#w-when').textContent = fmtLong(tr.T - 1 + h);
    $('#w-sub').textContent = 'step ' + h + ' of ' + r.H + ' · ' + (h === 1 ? 'the first step ahead' : duration(h) + ' ahead');
    var headline, aside;
    var nb = Math.max(1, Math.min(3, big)), share = 0; a.top.slice(0, nb).forEach(function (t) { share += t.w; });
    if (share >= 0.9) { headline = 'Built from ' + plural(nb, 'past moment'); aside = 'effective number of moments <span class="mono" style="color:var(--heading)">' + a.neffPooled.toFixed(1) + '</span>'; }
    else { var s6 = 0; a.top.slice(0, 6).forEach(function (t) { s6 += t.w; }); headline = 'Spread over many past moments'; aside = 'top 6 give <span class="mono" style="color:var(--heading)">' + pct(s6) + '</span>'; }
    var explain = h === 1 ?
      'The latest stretch of your data (' + (r.span === 0 ? 'the last row' : 'the last ' + plural(r.span + 1, 'row') + (r.lagStep > 1 ? ', every ' + r.lagStep + ' rows' : '')) + ') looks most like these moments in train.txt, so FreeFM applies the change that came next after each of them to where your data is now, weighted by how close each match is.' :
      'At step ' + h + ' the forecast paths start from FreeFM\'s own earlier steps. Each path applies the change that followed one or two past moments; different paths follow different ones, and these are the moments they draw on most.';
    var vals = 'Forecast <span class="mono" style="color:var(--mean)">' + fmtNum(r.mean[i]) + '</span>' + (te ? '; it actually turned out <span class="mono" style="color:var(--heading)">' + fmtNum(te.y[i]) + '</span>' : '') + (r.d > 1 ? ' (' + esc(colName(k)) + ')' : '') + '.';
    var warn = '';
    if (r.familiarity.status === 'unfamiliar' && h <= 3)
      warn = '<div class="alert"><b>' + ICON.bad + 'Weak evidence</b><span>The latest stretch is unlike anything in train.txt' + (selfMatch() ? ', and the strongest match is the stretch just before the forecast starts' : '') + ', so these matches are poor. <a href="#trust" data-go="trust">See the trust report</a>.</span></div>';
    var bars = top.map(function (t) {
      var then = state.dims.slice(0, 3).map(function (kk) {
        var a = tr.y[(t.row - 1) * r.d + kk], b = tr.y[t.row * r.d + kk], dlt = b - a;
        return (r.d > 1 ? esc(colName(kk)) + ' ' : '') + fmtNum(a) + ' → ' + fmtNum(b) + ' (' + (dlt >= 0 ? '+' : '−') + fmtNum(Math.abs(dlt)) + ')';
      }).join(' · ');
      return '<div class="bar"><span class="t">' + esc(fmtLong(t.row)) + '</span><span class="track"><span style="width:' + (100 * t.w).toFixed(1) + '%"></span></span><span class="w">' + (100 * t.w).toFixed(1) + '%</span><span class="then">then ' + then + '</span></div>';
    }).join('');
    var main = $('#w-main');
    main.innerHTML = warn + '<section class="card why-card" aria-live="polite"><div class="why-head"><h2>' + headline + '</h2><span class="small muted">' + aside + '</span></div>' +
      '<p style="max-width:780px">' + explain + ' ' + vals + '</p><div class="bars">' + bars + '</div>' +
      '<div class="multiples" id="w-mult"></div><div><span class="lbl">Where they sit in train.txt</span><div id="w-tl"></div></div></section>';
    wireGo(main);
    drawMultiples(top.slice(0, 3), k); drawTimeline(top, k);
  }
  function drawMultiples(top, k) {
    var r = state.res, tr = state.train, te = state.test, d = r.d, h = state.step, c = tr.T - 1 + h;
    var lead = Math.min(Math.max(r.span + 1, 12), 72), after = 12, W = 300, Hm = 78;
    function val(row) {                                   /* data, or the forecast mean after train.txt */
      if (row < 0) return null;
      if (row < tr.T) return tr.y[row * d + k];
      var s = row - tr.T; return s < r.H ? r.mean[s * d + k] : null;
    }
    var lo = Infinity, hi = -Infinity, sets = [], q;
    var now = [], truth = [];
    for (q = c - lead; q <= c + after; q++) { var v = val(q); now.push(v); if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } if (te && q >= tr.T && q - tr.T < r.H) { var tv = te.y[(q - tr.T) * d + k]; truth.push([q, tv]); lo = Math.min(lo, tv); hi = Math.max(hi, tv); } }
    top.forEach(function (t) { var s = []; for (q = t.row - lead; q <= t.row + after; q++) { var v = q >= 0 && q < tr.T ? tr.y[q * d + k] : null; s.push(v); if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } } sets.push({ t: t, s: s }); });
    if (hi - lo < 1e-12) { hi += 1; lo -= 1; }
    var X = function (j) { return (j / (lead + after) * W).toFixed(1); }, Y = function (v) { return (Hm - 6 - (v - lo) / (hi - lo) * (Hm - 12)).toFixed(1); }, cut = X(lead - 0.5);
    function line(arr, cls, from) { var pts = []; arr.forEach(function (v, j) { if (v !== null && (from === undefined || j >= from)) pts.push(X(j) + ',' + Y(v)); }); return pts.length > 1 ? '<polyline class="' + cls + '" points="' + pts.join(' ') + '"/>' : ''; }
    var nowObs = now.map(function (v, j) { return c - lead + j < tr.T ? v : null; });
    var nowFc = now.map(function (v, j) { return c - lead + j >= tr.T - 1 ? v : null; });
    var truthArr = now.map(function (_, j) { var row = c - lead + j; if (row === tr.T - 1) return tr.y[row * d + k]; var m = truth.filter(function (x) { return x[0] === row; })[0]; return m ? m[1] : null; });
    var figs = '<figure><figcaption>Now: up to ' + esc(fmtLong(c)) + '</figcaption><svg class="mini" viewBox="0 0 ' + W + ' ' + Hm + '" role="img" aria-label="Your data before this forecast step' + (te ? ', the actual values' : '') + ' and the forecast mean"><line class="cut" x1="' + cut + '" x2="' + cut + '" y1="0" y2="' + Hm + '"/>' +
      line(nowObs, 'now') + (te ? line(truthArr, 'now') : '') + line(nowFc, 'fc') + '</svg></figure>';
    sets.forEach(function (st) {
      figs += '<figure><figcaption>' + esc(fmtLong(st.t.row)) + ' · ' + pct(st.t.w) + '</figcaption><svg class="mini" viewBox="0 0 ' + W + ' ' + Hm + '" role="img" aria-label="' + esc('train.txt around ' + fmtLong(st.t.row)) + '"><line class="cut" x1="' + cut + '" x2="' + cut + '" y1="0" y2="' + Hm + '"/>' + line(st.s, 'past') + '</svg></figure>';
    });
    $('#w-mult').innerHTML = figs;
  }
  function drawTimeline(top, k) {
    var r = state.res, tr = state.train, d = r.d, box = $('#w-tl'), W = Math.max(280, box.clientWidth || 700), Hm = 90, n = tr.T, i;
    var lo = Infinity, hi = -Infinity; for (i = 0; i < n; i++) { var v = tr.y[i * d + k]; if (v < lo) lo = v; if (v > hi) hi = v; }
    if (hi - lo < 1e-12) { hi += 1; lo -= 1; }
    var X = function (row) { return (row / Math.max(1, n - 1) * W).toFixed(1); }, Y = function (v) { return (Hm - 4 - (v - lo) / (hi - lo) * (Hm - 8)).toFixed(1); };
    var buckets = Math.min(n, Math.floor(W)), pts = [];
    for (var b = 0; b < buckets; b++) {
      var a0 = Math.floor(b * n / buckets), a1 = Math.max(a0 + 1, Math.floor((b + 1) * n / buckets)), mn = Infinity, mx = -Infinity, imn = a0, imx = a0;
      for (i = a0; i < a1; i++) { var y = tr.y[i * d + k]; if (y < mn) { mn = y; imn = i; } if (y > mx) { mx = y; imx = i; } }
      if (imn <= imx) { pts.push(X(imn) + ',' + Y(mn)); if (imx !== imn) pts.push(X(imx) + ',' + Y(mx)); } else { pts.push(X(imx) + ',' + Y(mx)); pts.push(X(imn) + ',' + Y(mn)); }
    }
    var marks = top.filter(function (t) { return t.w >= 0.01; }).map(function (t) {
      return '<line class="mk" x1="' + X(t.row) + '" x2="' + X(t.row) + '" y1="0" y2="' + Hm + '" stroke-width="' + Math.max(2.5, 12 * t.w).toFixed(1) + '" opacity="' + (0.55 + 0.45 * t.w).toFixed(2) + '"><title>' + esc(fmtLong(t.row)) + ': ' + pct(t.w) + '</title></line>';
    }).join('');
    var ticks = xTicks(0, n - 1, Math.max(3, Math.floor(W / 110))).map(function (t) { var xp = +X(t.row); return '<text x="' + xp + '" y="' + (Hm + 14) + '" text-anchor="' + (xp > W - 34 ? 'end' : xp < 34 ? 'start' : 'middle') + '">' + esc(t.label) + '</text>'; }).join('');
    box.innerHTML = '<svg class="timeline" viewBox="0 0 ' + W + ' ' + (Hm + 20) + '" width="' + W + '" height="' + (Hm + 20) + '" role="img" aria-label="' + esc('All of train.txt (' + colName(k) + ') with the contributing moments marked') + '"><polyline class="tl" points="' + pts.join(' ') + '"/>' + marks + ticks + '</svg>';
  }

  /* ===================================================================== trust view */
  function renderTrust() {
    var root = $('#trust-root'), r = state.res;
    if (!r) { root.innerHTML = '<h1>Can you trust this forecast?</h1><div class="card placeholder"><span>Run a forecast first: the trust report checks it in four ways.</span><a class="btn" href="#forecast" data-go="forecast">Go to the forecast</a></div>'; wireGo(root); return; }
    var bv = bandVerdict(r), c = bv.c, cs = bv, f = r.familiarity, fi = famInfo(f), rows = scoreRows();
    var nep = mean(r.attribution.map(function (a) { return a.neffPath; })), over = r.attribution.map(function (a) { return a.over1; }).sort(function (u, v) { return u - v; });
    var medOver = over[Math.floor(over.length / 2)], first2 = r.attribution[0] && (r.attribution[0].top[0].w + (r.attribution[0].top[1] ? r.attribution[0].top[1].w : 0)) >= 0.9;
    function check(title, st, big, body, extra) { return '<section class="card check"><div class="check-head"><h2>' + title + '</h2>' + st + '</div><span class="big">' + big + '</span><p>' + body + '</p>' + (extra || '') + '</section>'; }
    var covText = (r.coverageOn === 'test' ? (r.d === 1 ? 'The 80% band contained the actual value in ' + Math.round(c * r.H) + ' of the ' + r.H + ' test steps: ' : 'Across the columns, the 80% band contained the actual value ' + pct(c) + ' of the time: ') :
      'In a backtest that forecasts the last ' + plural(r.backtestH, 'row') + ' of train.txt from the rows before it' + (r.backtestRetuned ? ', with the bandwidths chosen again from those rows only' : ' (too few earlier rows to choose the bandwidths again, so this check is optimistic)') + ', the 80% band contained the actual value ' + pct(c) + ' of the time: ') + cs.text;
    if (r.d > 1 && !bv.perCol) covText += ' Per column: ' + Array.prototype.map.call(r.coverage, function (v, k) { return esc(colName(k)) + ' ' + pct(v); }).join(', ') + '.';
    var Sx = function (v) { return Math.min(100, v / Math.max(f.p99 * 1.25, f.dist * 1.08) * 100).toFixed(1) + '%'; };
    var scale = '<div class="scale"><div class="track"><div class="base"></div><div class="ok" style="width:' + Sx(f.p95) + '"></div><div class="warn" style="left:' + Sx(f.p95) + ';width:calc(' + Sx(f.p99) + ' - ' + Sx(f.p95) + ')"></div>' +
      '<div class="typ" style="left:' + Sx(f.typical) + '"></div><div class="now" style="left:' + Sx(f.dist) + ';background:var(--' + (fi.cls === 'good' ? 'evidence' : fi.cls) + ')"></div></div>' +
      '<div class="legend-row"><span>typical ' + f.typical.toFixed(2) + ' · 95% within ' + f.p95.toFixed(2) + ' · 99% within ' + f.p99.toFixed(2) + '</span><span>now ' + f.dist.toFixed(2) + '</span></div></div>';
    var famText = 'Distance from the latest state to the closest earlier situation in train.txt (' + esc(fmtLong(f.nearestRow - 1)) + '), in standardised units, compared with how far past states sit from their nearest neighbours. States less than ' + plural(f.w, 'step') + ' apart count as the same situation and are skipped. ' +
      (f.status === 'familiar' ? 'It is inside the range of past states, so FreeFM is matching, not guessing.' :
       f.status === 'unusual' ? 'It is further than 95% of past states are from each other: the matches are weaker than usual, so check the evidence.' :
       'It is further than 99% of past states are from each other. FreeFM can only replay what it has seen' + (selfMatch() ? ', and its strongest match is the stretch just before the forecast starts' : '') + ', so treat the forecast with caution.');
    var html = '<div class="sec-head"><h1 style="font-size:28px">Can you trust this forecast?</h1><p class="muted">Four checks on ' + esc(state.example ? 'the ' + state.example.title + ' forecast' : 'your forecast') + ', computed on this device.</p></div><div class="checks">';
    html += check('Is the band reliable?', pill(cs.cls, cs.label), pct(c), covText);
    html += check('Has it seen a situation like this?', pill(fi.cls, fi.label), f.dist.toFixed(2), famText, scale);
    html += check('How does it build the forecast?', pill('info', 'Replays the past'), nep.toFixed(1) + ' · ' + medOver,
      'Each forecast path follows about ' + nep.toFixed(1) + ' past moments at a time; across its paths, FreeFM draws on about ' + medOver + ' past moments per step (median, those with at least 1% weight). Each step re-applies a change that followed a similar past state, so every path replays past patterns of change, and the band comes from paths following different ones. Because it replays changes rather than values, a poor match can carry the forecast outside the range seen in train.txt.' +
      (first2 ? ' The first step leans on just ' + (r.attribution[0].top[0].w >= 0.95 ? 'one past moment' : 'two past moments') + ': ' : ' ') + '<a href="#why" data-go="why">see Why this forecast?</a>');
    if (rows) {
      var me = rows[0], best = rows.filter(function (x) { return x.rank === 1; })[0];
      var table = '<div class="tablewrap"><table class="data"><thead><tr><th scope="col">Forecast</th><th scope="col">' + (r.d === 1 ? 'Typical error' : 'Error ÷ spread') + '</th><th scope="col"><span class="sr-only">Rank</span></th></tr></thead><tbody>' +
        rows.slice().sort(function (a, b) { return a.rank - b.rank; }).map(function (row) {
          return '<tr class="' + (row.id === 'freefm' ? 'me' : '') + '"><td>' + esc(row.name) + '</td><td class="num">' + (r.d === 1 ? fmtNum(row.rmse[0]) : row.norm.toFixed(2)) + '</td><td class="small">' + (row.rank === 1 ? 'best' : '') + '</td></tr>';
        }).join('') + '</tbody></table></div>';
      var ratio = best.norm / me.norm, body = me.rank === 1 ? 'FreeFM is more accurate than every baseline on test.txt.' :
        '“' + esc(best.name) + '” is ' + (ratio < 0.5 ? (1 / ratio).toFixed(1) + ' times' : pct(1 - ratio) + '') + ' more accurate here. ' +
        (best.id === 'cycle' ? 'The series repeats closely from cycle to cycle, and FreeFM\'s window of ' + plural(r.span + 1, 'row') + ' may be too short to tell where in the longer cycle it is.' :
         best.id === 'arima' ? 'A linear model tracks this stretch better: here the series behaves close to linearly, where classical models are hard to beat. Other delay settings may help.' :
         'A simple baseline doing better is a reason to try other delay settings.');
      var ar = r.baselines.filter(function (b) { return b.id === 'arima'; })[0];
      if (ar) table += '<p class="small muted">ARIMA is fitted to each column of train.txt, with its order chosen automatically (AICc). Its own 80% band contained the actual value ' +
        pct(mean(ar.coverage)) + ' of the time; FreeFM\'s, ' + pct(c) + '.</p>';
      html += check('Does it beat the baselines?', pill(me.rank === 1 ? 'good' : 'watch', me.rank === 1 ? 'Yes' : 'Not here'), ordinal(me.rank) + ' of ' + rows.length, body, table);
    } else html += check('Does it beat the baselines?', pill('info', 'Needs test.txt'), '–', 'Add test.txt (what came next) to compare FreeFM with four baselines: the average of train.txt, the last value held flat, repeating the last cycle, and an ARIMA model fitted to train.txt.');
    html += '</div><p class="small muted">' + (r.d === 1 ? 'Typical error is the root-mean-square error against test.txt. ' : 'For several columns, errors are divided by each column\'s spread in train.txt and averaged. ') +
      'Familiarity uses the same standardised, delay-embedded states that FreeFM matches on.</p>';
    root.innerHTML = html; wireGo(root);
  }

  /* ===================================================================== downloads */
  function save(name, blob) {
    var a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  }
  function download(what) {
    var r = state.res, tr = state.train; if (!r) return;
    var head = '# ' + Array.apply(null, { length: r.d }).map(function (_, k) { return colName(k).replace(/\s+/g, '_'); }).join(' ') + '\n', lines = [], i, k;
    if (what === 'png') return downloadPng();
    if (what === 'evidence') {
      lines.push('step,time,rank,moment_row,moment_time,weight');
      r.attribution.forEach(function (a, s) {
        a.top.forEach(function (t, j) { if (t.w >= 0.001) lines.push([s + 1, '"' + fmtLong(tr.T + s) + '"', j + 1, t.row + 1, '"' + fmtLong(t.row) + '"', t.w.toFixed(4)].join(',')); });
      });
      return save('evidence.csv', new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }));
    }
    for (i = 0; i < r.H; i++) { var row = []; for (k = 0; k < r.d; k++) row.push(String(Number(r[what][i * r.d + k].toPrecision(6)))); lines.push(row.join('\t')); }
    save('forecast_' + what + '.txt', new Blob([head + lines.join('\n') + '\n'], { type: 'text/plain' }));
  }
  function downloadPng() {
    var svgs = panels.map(function (p) { return p.svg; }); if (!svgs.length) return;
    var css = getComputedStyle(document.documentElement), bg = css.getPropertyValue('--bg').trim() || '#fff', scale = 2, gap = 8;
    var W = panels[0].W, Htot = 0; panels.forEach(function (p) { Htot += p.H + gap; });
    var canvas = document.createElement('canvas'); canvas.width = W * scale; canvas.height = Htot * scale;
    var g = canvas.getContext('2d'); g.fillStyle = bg; g.fillRect(0, 0, canvas.width, canvas.height);
    var y = 0, left = svgs.length;
    svgs.forEach(function (svg, si) {
      var clone = svg.cloneNode(true), orig = svg.querySelectorAll('*'), copy = clone.querySelectorAll('*');
      for (var i = 0; i < orig.length; i++) {
        var cs = getComputedStyle(orig[i]);
        ['fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'font-size', 'font-family', 'opacity'].forEach(function (pr) { copy[i].setAttribute(pr, cs.getPropertyValue(pr)); });
      }
      $$('.s-hit, .s-sel, .s-mark', clone).forEach(function (n) { n.remove(); });
      clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
      var img = new Image(), yy = y; y += panels[si].H + gap;
      img.onload = function () { g.drawImage(img, 0, yy * scale, W * scale, panels[si].H * scale); if (--left === 0) canvas.toBlob(function (b) { save('forecast.png', b); }); };
      img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(clone));
    });
  }

  /* ===================================================================== start */
  refresh(); markTabs();
  setView((location.hash || '#start').slice(1));
  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1'))
    navigator.serviceWorker.register('sw.js').catch(function () {});
})();

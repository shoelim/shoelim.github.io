/* FreeFM Lab service worker: keeps the app and its example data on the device, so it opens and runs offline.
   Pages are fetched fresh when online (so updates show up); everything else is served from the cache and
   refreshed in the background. Bump VERSION when the file list changes. */
'use strict';
var VERSION = 'freefm-lab-v1';
var EXAMPLES = ['nyc-taxi', 'santafe-laser', 'sunspots', 'elnino-sst', 'beijing-air', 'lorenz'];
var FILES = ['./', 'app.css', 'app.js', 'engine.js', 'manifest.json', 'icons/icon-192.png', 'icons/icon-512.png',
  '/assets/fonts/blog/source-serif-4-latin-600-normal.woff2', '/assets/fonts/blog/inter-latin-400-normal.woff2',
  '/assets/fonts/blog/inter-latin-500-normal.woff2', '/assets/fonts/blog/inter-latin-600-normal.woff2',
  '/assets/fonts/blog/jetbrains-mono-latin-400-normal.woff2'];
EXAMPLES.forEach(function (e) { FILES.push('examples/' + e + '/train.txt', 'examples/' + e + '/test.txt'); });

self.addEventListener('install', function (ev) {
  ev.waitUntil(caches.open(VERSION).then(function (c) {
    return Promise.all(FILES.map(function (f) { return c.add(f).catch(function () {}); }));   /* one missing file must not block the rest */
  }).then(function () { return self.skipWaiting(); }));
});

self.addEventListener('activate', function (ev) {
  ev.waitUntil(caches.keys().then(function (keys) {
    return Promise.all(keys.filter(function (k) { return k.indexOf('freefm-lab-') === 0 && k !== VERSION; }).map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});

self.addEventListener('fetch', function (ev) {
  var req = ev.request, url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  var inScope = url.pathname.indexOf('/freefm-lab/') === 0 || url.pathname.indexOf('/assets/fonts/blog/') === 0;
  if (!inScope) return;
  if (req.mode === 'navigate') {                         /* the page: network first, cached copy when offline */
    ev.respondWith(fetch(req).then(function (res) {
      var copy = res.clone(); caches.open(VERSION).then(function (c) { c.put('./', copy); });
      return res;
    }).catch(function () { return caches.match('./'); }));
    return;
  }
  ev.respondWith(caches.match(req).then(function (hit) {  /* files: cache first, refreshed in the background */
    var net = fetch(req).then(function (res) {
      if (res.ok) { var copy = res.clone(); caches.open(VERSION).then(function (c) { c.put(req, copy); }); }
      return res;
    }).catch(function () { return hit || Response.error(); });
    return hit || net;
  }));
});

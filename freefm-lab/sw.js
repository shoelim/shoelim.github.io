/* FreeFM Lab service worker: keeps the app and its example data on the device, so it opens and runs offline.
   Online, everything is fetched fresh (and the cache refreshed), so an update never mixes old and new files;
   offline, the cached copies are used. Bump VERSION when the file list changes. */
'use strict';
var VERSION = 'freefm-lab-v7';
var EXAMPLES = ['nyc-taxi', 'santafe-laser', 'sunspots', 'elnino-sst', 'beijing-air', 'lorenz'];
var FILES = ['./', 'qa/', 'app.css', 'app.js', 'engine.js', 'manifest.json', 'icons/icon-192.png', 'icons/icon-512.png',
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
  /* network first, so the page and its scripts always come from the same version when online; the cached copy
     when offline. Scripts, styles and data are revalidated with the server ('no-cache'), so the browser's own HTTP
     cache cannot hand back an older copy of one file next to newer copies of the others right after an update. */
  /* the app's own page is stored under './' (whatever #view or ?query it was opened with); other pages, such as qa/,
     under their own address, so they never take its place */
  var root = new URL(self.registration.scope).pathname;
  var key = req.mode !== 'navigate' ? req : (url.pathname === root || url.pathname === root + 'index.html') ? './' : url.pathname;
  var net = req.mode === 'navigate' ? req : new Request(req, { cache: 'no-cache' });
  ev.respondWith(fetch(net).then(function (res) {
    if (res.ok) { var copy = res.clone(); caches.open(VERSION).then(function (c) { c.put(key, copy); }); }
    return res;
  }).catch(function () {
    return caches.match(key).then(function (hit) { return hit || Response.error(); });
  }));
});

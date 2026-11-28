/* Shared behaviour for the blog posts (freeFMblog, hiddenbiasblog).
   - Bright/Dark switch: same localStorage key ("display") as the rest of the site, Dark by default.
     The initial theme is applied by an inline script in the page <head> to avoid a flash.
   - Contents: highlights the section currently on screen.
   - Videos: click to pause/play; paused when the reader prefers reduced motion.
   - Math: rendered with the self-hosted KaTeX auto-render extension. */
(function () {
  var root = document.documentElement;

  /* ---- Bright / Dark ---- */
  var buttons = document.querySelectorAll('.display-toggle button');
  function setMode(mode) {
    if (mode === 'dark') { root.setAttribute('data-theme', 'dark'); } else { root.removeAttribute('data-theme'); }
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', mode === 'dark' ? '#1b1d20' : '#fcfcfc');
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].setAttribute('aria-pressed', buttons[i].getAttribute('data-display') === mode ? 'true' : 'false');
    }
  }
  setMode(root.getAttribute('data-theme') === 'dark' ? 'dark' : 'bright');
  for (var b = 0; b < buttons.length; b++) {
    buttons[b].addEventListener('click', function () {
      var mode = this.getAttribute('data-display');
      setMode(mode);
      try { localStorage.setItem('display', mode); } catch (e) {}
    });
  }

  /* ---- Contents highlighting ---- */
  var links = document.querySelectorAll('.toc a');
  var sections = [];
  for (var l = 0; l < links.length; l++) {
    var el = document.getElementById(links[l].getAttribute('href').slice(1));
    if (el) sections.push({ el: el, link: links[l] });
  }
  function updateActive() {
    var current = sections[0];
    for (var s = 0; s < sections.length; s++) {
      if (sections[s].el.getBoundingClientRect().top <= 120) current = sections[s];
    }
    /* at the very bottom the last headings can't reach the top of the window: select the last entry */
    if (window.innerHeight + window.pageYOffset >= document.documentElement.scrollHeight - 4) {
      current = sections[sections.length - 1];
    }
    for (var k = 0; k < links.length; k++) links[k].classList.remove('active');
    if (current) current.link.classList.add('active');
  }
  window.addEventListener('scroll', updateActive, { passive: true });
  updateActive();

  /* ---- Videos ---- */
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var videos = document.querySelectorAll('figure video');
  for (var v = 0; v < videos.length; v++) {
    if (reduce) { videos[v].removeAttribute('autoplay'); videos[v].pause(); }
    videos[v].addEventListener('click', function () { if (this.paused) { this.play(); } else { this.pause(); } });
  }

  /* ---- Math ---- */
  function renderMath() {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false },
          { left: '$', right: '$', display: false }
        ],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
        throwOnError: false
      });
      /* keep punctuation right after inline math on the same line */
      var ks = document.querySelectorAll('.katex');
      for (var i = 0; i < ks.length; i++) {
        var box = ks[i].parentNode;
        if (!box || ks[i].closest('.katex-display')) continue;
        var n = box.nextSibling;
        if (n && n.nodeType === 3 && /^[.,;:)]/.test(n.data)) {
          var p = n.data.match(/^[.,;:)]+/)[0];
          var w = document.createElement('span');
          w.style.whiteSpace = 'nowrap';
          box.parentNode.insertBefore(w, box);
          w.appendChild(box);
          w.appendChild(document.createTextNode(p));
          n.data = n.data.slice(p.length);
        }
      }
      root.classList.add('math-ready');
    }
  }
  if (window.renderMathInElement) { renderMath(); } else { window.addEventListener('load', renderMath); }
})();

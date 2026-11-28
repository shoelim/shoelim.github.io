/* Bright / Dark display switch.
   Dark is the default. A visitor's saved choice ('bright' or 'dark') is applied early by
   an inline script in _includes/head.html (so pages don't flash); this file wires up the buttons. */
(function () {
  var root = document.documentElement;
  var buttons = document.querySelectorAll('.display-toggle__btn');

  var meta = document.querySelector('meta[name="theme-color"]');

  function apply(mode) {
    if (mode === 'dark') {
      root.setAttribute('data-theme', 'dark');
    } else {
      root.removeAttribute('data-theme');
    }
    if (meta) meta.setAttribute('content', mode === 'dark' ? '#1b1d20' : '#ffffff');   /* phone browser bar */
    for (var i = 0; i < buttons.length; i++) {
      var on = buttons[i].getAttribute('data-display') === mode;
      buttons[i].setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }

  apply(root.getAttribute('data-theme') === 'dark' ? 'dark' : 'bright');

  for (var i = 0; i < buttons.length; i++) {
    buttons[i].addEventListener('click', function () {
      var mode = this.getAttribute('data-display');
      apply(mode);
      try { localStorage.setItem('display', mode); } catch (e) {}
    });
  }
})();

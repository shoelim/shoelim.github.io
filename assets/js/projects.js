/* Tag filter for the Projects page (/projects/).
   Buttons carry data-filter="<tag-slug>"; projects carry data-tags="slug slug ...".
   The active filter is kept in the URL hash, e.g. /projects/#flow-matching. */
(function () {
  var buttons = document.querySelectorAll('.projects-filter__btn');
  if (!buttons.length) return;
  var projects = document.querySelectorAll('.project');
  var years = document.querySelectorAll('.projects-year');
  var empty = document.querySelector('.projects-empty');

  function toggle(el, hide) {
    if (hide) { el.classList.add('is-hidden'); } else { el.classList.remove('is-hidden'); }
  }

  function apply(tag) {
    var known = false;
    for (var i = 0; i < buttons.length; i++) {
      if (buttons[i].getAttribute('data-filter') === tag) known = true;
    }
    if (!known) tag = 'all';

    for (var b = 0; b < buttons.length; b++) {
      buttons[b].setAttribute('aria-pressed', buttons[b].getAttribute('data-filter') === tag ? 'true' : 'false');
    }
    var shown = 0;
    for (var p = 0; p < projects.length; p++) {
      var tags = ' ' + (projects[p].getAttribute('data-tags') || '') + ' ';
      var match = tag === 'all' || tags.indexOf(' ' + tag + ' ') !== -1;
      toggle(projects[p], !match);
      if (match) shown++;
    }
    for (var y = 0; y < years.length; y++) {
      toggle(years[y], !years[y].querySelector('.project:not(.is-hidden)'));
    }
    if (empty) toggle(empty, shown > 0);
    return tag;
  }

  for (var i = 0; i < buttons.length; i++) {
    buttons[i].addEventListener('click', function () {
      var tag = apply(this.getAttribute('data-filter'));
      if (window.history && history.replaceState) {
        history.replaceState(null, '', tag === 'all' ? location.pathname : '#' + tag);
      }
    });
  }

  function fromHash() {
    apply(decodeURIComponent(location.hash.replace(/^#/, '')) || 'all');
  }

  window.addEventListener('hashchange', fromHash);
  fromHash();
})();

// Light or dark theme, kept in step with the No Spoon Labs blog (LoveIt theme).
// The blog stores the reader's choice in localStorage 'theme' and sets theme="dark" on <body>.
// Order: the parent page's body (when embedded on the same origin), then the stored choice, then the system setting.

const media = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

function parentBody() {
  try {
    if (window.parent && window.parent !== window && window.parent.document && window.parent.document.body) {
      return window.parent.document.body;
    }
  } catch {
    /* cross-origin parent: not readable */
  }
  return null;
}

function stored() {
  try {
    const v = window.localStorage.getItem('theme');
    return v === 'dark' || v === 'light' ? v : null;
  } catch {
    return null;
  }
}

function current() {
  const body = parentBody();
  const attr = body && body.getAttribute('theme');
  if (attr === 'dark' || attr === 'light') return attr;
  return stored() || (media && media.matches ? 'dark' : 'light');
}

function apply() {
  const t = current();
  const root = document.documentElement;
  if (root.getAttribute('data-theme') !== t) root.setAttribute('data-theme', t);
  root.style.colorScheme = t;
}

/** Apply the theme now and follow every later change. */
export function initTheme() {
  apply();
  window.addEventListener('storage', (e) => {
    if (e.key === 'theme' || e.key === null) apply();
  });
  if (media) {
    if (media.addEventListener) media.addEventListener('change', apply);
    else if (media.addListener) media.addListener(apply);
  }
  const body = parentBody();
  if (body && window.MutationObserver) {
    try {
      new MutationObserver(apply).observe(body, { attributes: true, attributeFilter: ['theme'] });
    } catch {
      /* ignore */
    }
  }
}

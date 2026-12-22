// Talking to the blog post when the app runs inside its iframe (see layouts/shortcodes/app.html).

export const EMBEDDED = window.self !== window.top;

/** Message types the post listens for. */
export const HEIGHT_MESSAGE = 'nsl-puzzles-height';
export const SCROLL_MESSAGE = 'nsl-puzzles-scroll';

/** Send a message to the post; does nothing outside an iframe. */
export function tellParent(msg) {
  if (!EMBEDDED) return;
  try {
    window.parent.postMessage(msg, '*');
  } catch {
    /* ignore */
  }
}

/**
 * Ask the post to scroll so that `el` is fully in view. Waits two frames first, so the new app height
 * has been sent and the frame has grown before the post scrolls.
 */
export function revealInParent(el) {
  if (!EMBEDDED) return;
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      if (!el.isConnected) return;
      const r = el.getBoundingClientRect();
      tellParent({ type: SCROLL_MESSAGE, top: r.top + window.scrollY, bottom: r.bottom + window.scrollY });
    }),
  );
}

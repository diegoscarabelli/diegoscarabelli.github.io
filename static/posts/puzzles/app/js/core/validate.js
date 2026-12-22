// Checks every generated puzzle must pass. Used by the tests and, in development, by the app.

/**
 * Return a list of problems with a puzzle; empty means valid.
 * A puzzle: { prompt, stem, options: [{ html, label? }], answer, hint, explanation, layout? }.
 * An option's label is its screen-reader text without a letter: the app adds "A: " and so on.
 */
export function problems(p) {
  const out = [];
  if (!p || typeof p !== 'object') return ['not an object'];
  for (const k of ['prompt', 'hint', 'explanation']) {
    if (typeof p[k] !== 'string' || !p[k].trim()) out.push(`missing ${k}`);
  }
  if (typeof p.stem !== 'string') out.push('stem must be a string (may be empty)');
  if (!Array.isArray(p.options) || p.options.length < 2 || p.options.length > 6) out.push('need 2 to 6 options');
  else {
    const seen = new Set();
    p.options.forEach((o, i) => {
      if (!o || typeof o.html !== 'string' || !o.html) out.push(`option ${i} has no html`);
      else if (seen.has(o.html)) out.push(`option ${i} repeats another option`);
      else seen.add(o.html);
    });
    if (!Number.isInteger(p.answer) || p.answer < 0 || p.answer >= p.options.length) out.push('answer index out of range');
  }
  const all = [p.prompt, p.stem, p.hint, p.explanation, ...(p.options || []).map((o) => o && o.html)].join(' ');
  if (/undefined|NaN|\[object Object\]|Infinity/.test(all)) out.push('markup contains undefined, NaN or Infinity');
  return out;
}

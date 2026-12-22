// Keeps the model behind a puzzle (its answer data) out of the plain puzzle object.

/** Field names a generator may attach for the tests: the model behind the stem, the options and the answer. */
const MODEL_FIELDS = ['meta', 'data', 'model'];

/**
 * Make the model fields of a puzzle non-enumerable, so they do not show in JSON, spreads or key lists.
 * The tests can still read them by name.
 */
export function hideModel(p) {
  if (!p || typeof p !== 'object') return p;
  for (const key of MODEL_FIELDS) {
    const d = Object.getOwnPropertyDescriptor(p, key);
    if (d && d.enumerable) Object.defineProperty(p, key, { value: d.value, enumerable: false, writable: false, configurable: false });
  }
  return p;
}

/** Puzzle types whose generate() returns puzzles with the model fields hidden. */
export const withHiddenModels = (types) => types.map((t) => ({ ...t, generate: (rng, level) => hideModel(t.generate(rng, level)) }));

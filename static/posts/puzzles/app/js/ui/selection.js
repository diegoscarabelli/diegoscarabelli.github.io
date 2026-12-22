// The set of puzzle types the player picked: turning a saved value into type ids, and naming a set briefly.
// Pure functions (no DOM), so tests can run them in Node.
import { plural } from '../core/draw.js';

const FAMILY_PREFIX = 'family:';

/** Short family names for the picker's summary line. Other families use the first word of their name. */
const SHORT = {
  shapes: 'Shapes',
  patterns: 'Patterns',
  grids: 'Grids',
  oddone: 'Odd one out',
  numbers: 'Numbers',
  pencil: 'Pencil puzzles',
  paths: 'Paths',
  computing: 'Computing',
  logic: 'Logic',
};
const shortName = (fam) => SHORT[fam.id] || fam.name.split(' ')[0];

/** Families that have at least one type (empty families are never shown or counted). */
export const visibleFamilies = (families) => families.filter((f) => f.types && f.types.length);

/**
 * Turn a saved selection into a list of known type ids, in catalog order.
 * saved: 'all' or an array of type ids and 'family:<id>' entries (from older saves). Unknown ids are dropped
 * (types may be renamed); an empty result means every type.
 */
export function resolveTypes(saved, families) {
  const fams = visibleFamilies(families);
  const all = fams.flatMap((f) => f.types.map((t) => t.id));
  if (!Array.isArray(saved)) return all;
  const want = new Set();
  for (const x of saved) {
    if (typeof x !== 'string') continue;
    if (x.startsWith(FAMILY_PREFIX)) {
      const fam = fams.find((f) => f.id === x.slice(FAMILY_PREFIX.length));
      if (fam) fam.types.forEach((t) => want.add(t.id));
    } else want.add(x);
  }
  const ids = all.filter((id) => want.has(id));
  return ids.length ? ids : all;
}

/** True when the ids cover every type. */
export const isAll = (ids, families) => {
  const set = new Set(ids);
  return visibleFamilies(families).every((f) => f.types.every((t) => set.has(t.id)));
};

/** The value to save: 'all' when every type is picked (so new types join in later), else the ids. */
export const toSaved = (ids, families) => (isAll(ids, families) ? 'all' : [...ids]);

/**
 * A short name for a set of types, such as "All types", "Mirror images", "Shapes in space",
 * "Shapes, Numbers + 2 types", "All but Dice" or "23 types".
 */
export function summaryFor(ids, families) {
  const set = new Set(ids);
  const fams = visibleFamilies(families);
  const types = fams.flatMap((f) => f.types);
  const picked = types.filter((t) => set.has(t.id));
  const k = picked.length;
  const n = types.length;
  if (!n) return 'No types';
  if (k === 0 || k === n) return 'All types';
  if (k === 1) return picked[0].name;
  // A few left out: name what is missing.
  if (n - k === 1) return `All but ${types.find((t) => !set.has(t.id)).name}`;
  if (n - k <= 3) return `All but ${plural(n - k, 'type')}`;
  const full = fams.filter((f) => f.types.every((t) => set.has(t.id)));
  const loose = k - full.reduce((sum, f) => sum + f.types.length, 0);
  if (full.length === 1 && loose === 0) return full[0].name;
  if (full.length === 0 && k === 2) {
    const joined = `${picked[0].name}, ${picked[1].name}`;
    if (joined.length <= 28) return joined;
  }
  if (full.length >= 1 && full.length <= 2) {
    const head = full.map(shortName).join(', ');
    return loose ? `${head} + ${plural(loose, 'type')}` : head;
  }
  return plural(k, 'type');
}

/**
 * Choose the next type for free play: first a family, evenly among the families that have a type in
 * `candidates`, then a type within it. So a family with many types does not crowd out a small one.
 * `candidates` are type specs with a `family` field; `rng` has `pick`.
 */
export function pickBalanced(rng, candidates) {
  const fams = [...new Set(candidates.map((t) => t.family))];
  const fam = rng.pick(fams);
  return rng.pick(candidates.filter((t) => t.family === fam));
}

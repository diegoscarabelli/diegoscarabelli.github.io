// The list of puzzle families and types. Each family module exports an array of type specs:
// { id, name, family, generate(rng, level) => puzzle } (see js/core/validate.js for the puzzle shape).
import shapes from './families/shapes.js';
import patterns from './families/patterns.js';
import grids from './families/grids.js';
import oddone from './families/oddone.js';
import numbers from './families/numbers.js';
import paths from './families/paths.js';
import logic from './families/logic.js';

export const FAMILIES = [
  { id: 'shapes', name: 'Shapes in space', types: shapes },
  { id: 'patterns', name: 'Patterns and series', types: patterns },
  { id: 'grids', name: 'Grids and rules', types: grids },
  { id: 'oddone', name: 'Odd one out', types: oddone },
  { id: 'numbers', name: 'Numbers', types: numbers },
  { id: 'paths', name: 'Paths and robots', types: paths },
  { id: 'logic', name: 'Logic', types: logic },
];

export const TYPES = FAMILIES.flatMap((f) => f.types);
export const typeById = (id) => TYPES.find((t) => t.id === id);

/** Plain-word age band for a level from 1 to 10. */
export const ageBand = (level) => (level <= 3 ? 'ages 4 to 6' : level <= 5 ? 'ages 7 to 9' : level <= 7 ? 'ages 10 to 13' : level <= 9 ? 'teens and adults' : 'expert');

// The list of puzzle families and types. Each family module exports an array of type specs:
// { id, name, family, generate(rng, level) => puzzle } (see js/core/validate.js for the puzzle shape).
// Several modules may add types to the same family: types are grouped by their `family` field.
import shapes from './families/shapes.js';
import shapesMore from './families/shapes_more.js';
import patterns from './families/patterns.js';
import patternsMore from './families/patterns_more.js';
import grids from './families/grids.js';
import oddone from './families/oddone.js';
import numbers from './families/numbers.js';
import numbersMore from './families/numbers_more.js';
import pencilNumbers from './families/pencil_numbers.js';
import pencilRegions from './families/pencil_regions.js';
import paths from './families/paths.js';
import pathsMore from './families/paths_more.js';
import computingSteps from './families/computing_steps.js';
import computingData from './families/computing_data.js';
import logic from './families/logic.js';
import logicMore from './families/logic_more.js';

const FAMILY_LIST = [
  { id: 'shapes', name: 'Shapes in space' },
  { id: 'patterns', name: 'Patterns and series' },
  { id: 'grids', name: 'Grids and rules' },
  { id: 'oddone', name: 'Odd one out' },
  { id: 'numbers', name: 'Numbers' },
  { id: 'pencil', name: 'Pencil puzzles' },
  { id: 'paths', name: 'Paths and robots' },
  { id: 'computing', name: 'Computing' },
  { id: 'logic', name: 'Logic' },
];

const ALL = [
  shapes, shapesMore, patterns, patternsMore, grids, oddone, numbers, numbersMore,
  pencilNumbers, pencilRegions, paths, pathsMore, computingSteps, computingData, logic, logicMore,
].flat();

export const FAMILIES = FAMILY_LIST.map((f) => ({ ...f, types: ALL.filter((t) => t.family === f.id) }));

export const TYPES = FAMILIES.flatMap((f) => f.types);
export const typeById = (id) => TYPES.find((t) => t.id === id);

/** Plain-word age band for a level from 1 to 10. */
export const ageBand = (level) => (level <= 3 ? 'ages 4 to 6' : level <= 5 ? 'ages 7 to 9' : level <= 7 ? 'ages 10 to 13' : level <= 9 ? 'teens and adults' : 'expert');

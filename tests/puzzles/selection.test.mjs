// The type selection: reading saved values (old and new shapes) and naming a selection briefly.
import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveTypes, summaryFor, toSaved, isAll } from '../../static/posts/puzzles/app/js/ui/selection.js';

const t = (id, name) => ({ id, name });
const FAMILIES = [
  { id: 'shapes', name: 'Shapes in space', types: [t('turned', 'Turned shapes'), t('mirror', 'Mirror images'), t('cubes', 'Cube nets')] },
  { id: 'empty', name: 'Empty family', types: [] },
  { id: 'numbers', name: 'Numbers', types: [t('dice', 'Dice'), t('counting', 'Counting')] },
  { id: 'paths', name: 'Paths and robots', types: [t('mazes', 'Mazes'), t('robots', 'Robot programs')] },
  { id: 'logic', name: 'Logic', types: [t('sudoku', 'Mini sudoku'), t('grids', 'Logic grids'), t('clues', 'Positions and clues')] },
];
const ALL = ['turned', 'mirror', 'cubes', 'dice', 'counting', 'mazes', 'robots', 'sudoku', 'grids', 'clues'];

test('saved values resolve to known ids in catalog order', () => {
  assert.deepEqual(resolveTypes('all', FAMILIES), ALL);
  assert.deepEqual(resolveTypes(undefined, FAMILIES), ALL);
  assert.deepEqual(resolveTypes(['mazes', 'dice'], FAMILIES), ['dice', 'mazes']);
  assert.deepEqual(resolveTypes(['family:numbers'], FAMILIES), ['dice', 'counting']);
  assert.deepEqual(resolveTypes(['renamed', 'dice'], FAMILIES), ['dice']);
  assert.deepEqual(resolveTypes(['renamed'], FAMILIES), ALL, 'nothing known left means all');
  assert.deepEqual(resolveTypes(['family:empty'], FAMILIES), ALL);
  assert.deepEqual(resolveTypes([], FAMILIES), ALL);
});

test('all types save as "all", others as ids', () => {
  assert.equal(toSaved(ALL, FAMILIES), 'all');
  assert.ok(isAll(ALL, FAMILIES));
  assert.deepEqual(toSaved(['dice'], FAMILIES), ['dice']);
});

test('summaries are short and name the selection', () => {
  const s = (ids) => summaryFor(ids, FAMILIES);
  assert.equal(s(ALL), 'All types');
  assert.equal(s(['mirror']), 'Mirror images');
  assert.equal(s(['turned', 'mirror', 'cubes']), 'Shapes in space');
  assert.equal(s(['turned', 'mirror', 'cubes', 'dice', 'counting']), 'Shapes, Numbers');
  assert.equal(s(['turned', 'mirror', 'cubes', 'dice', 'counting', 'mazes']), 'Shapes, Numbers + 1 type');
  assert.equal(s(['turned', 'mirror', 'cubes', 'mazes']), 'Shapes + 1 type');
  assert.equal(s(['dice', 'mazes']), 'Dice, Mazes');
  assert.equal(s(['turned', 'robots']), '2 types', 'two long names fall back to a count');
  assert.equal(s(ALL.filter((x) => x !== 'dice')), 'All but Dice');
  assert.equal(s(ALL.filter((x) => x !== 'dice' && x !== 'mazes')), 'All but 2 types');
  assert.equal(s(['turned', 'mirror', 'dice', 'counting', 'mazes']), 'Numbers + 3 types');
  assert.equal(s(['turned', 'dice', 'mazes', 'sudoku']), '4 types');
});

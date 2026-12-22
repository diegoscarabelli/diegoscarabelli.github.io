// Every type is registered once, under a known family, with a working generate function.
import test from 'node:test';
import assert from 'node:assert/strict';
import { FAMILIES, TYPES } from '../../static/posts/puzzles/app/js/registry.js';

test('type ids are unique', () => {
  const ids = TYPES.map((t) => t.id);
  assert.equal(new Set(ids).size, ids.length, `duplicate ids: ${ids.filter((id, i) => ids.indexOf(id) !== i)}`);
});

test('every type belongs to a listed family', () => {
  const famIds = new Set(FAMILIES.map((f) => f.id));
  const grouped = FAMILIES.reduce((n, f) => n + f.types.length, 0);
  assert.equal(grouped, TYPES.length);
  for (const t of TYPES) {
    assert.ok(famIds.has(t.family), `${t.id} has unknown family ${t.family}`);
    assert.equal(typeof t.generate, 'function', `${t.id} has no generate`);
    assert.ok(t.name && t.name.trim(), `${t.id} has no name`);
  }
});

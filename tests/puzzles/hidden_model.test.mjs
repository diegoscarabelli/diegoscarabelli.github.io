// The model behind each puzzle (its answer data) is kept out of the plain puzzle object.
import test from 'node:test';
import assert from 'node:assert/strict';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { TYPES } from '../../static/posts/puzzles/app/js/registry.js';

test('every type: model fields are not enumerable (not in keys, spreads or JSON)', () => {
  for (const t of TYPES) {
    for (const level of [1, 5, 10]) {
      const p = t.generate(makeRng(31 + level), level);
      for (const key of ['meta', 'data', 'model']) {
        assert.ok(!Object.keys(p).includes(key), `${t.id} level ${level}: ${key} is enumerable`);
        assert.ok(!(key in JSON.parse(JSON.stringify(p))), `${t.id} level ${level}: ${key} is in the JSON`);
      }
    }
  }
});

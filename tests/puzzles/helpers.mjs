// Shared test helpers for puzzle generators. Run all tests with: node --test tests/puzzles/
import assert from 'node:assert/strict';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';

/**
 * Generate `perLevel` puzzles of one type at every level 1 to 10 and check each one.
 * `check(puzzle, level, seed)` may add type-specific assertions (for example, a solver proving one answer).
 */
export function sweep(type, { perLevel = 200, check } = {}) {
  for (let level = 1; level <= 10; level++) {
    for (let i = 0; i < perLevel; i++) {
      const seed = level * 100003 + i;
      const p = type.generate(makeRng(seed), level);
      const bad = problems(p);
      assert.deepEqual(bad, [], `${type.id} level ${level} seed ${seed}: ${bad.join('; ')}`);
      if (check) check(p, level, seed);
    }
  }
}

/** The same seed and level must give the same puzzle. */
export function deterministic(type) {
  for (let level = 1; level <= 10; level++) {
    const a = type.generate(makeRng(42 + level), level);
    const b = type.generate(makeRng(42 + level), level);
    assert.deepEqual(a, b, `${type.id} level ${level} is not deterministic`);
  }
}

/** Index of the answer option is spread across positions (no fixed answer slot). */
export function answerSpread(type, level = 5, n = 300) {
  const counts = new Map();
  for (let i = 0; i < n; i++) {
    const p = type.generate(makeRng(7000 + i), level);
    counts.set(p.answer, (counts.get(p.answer) || 0) + 1);
  }
  assert.ok(counts.size >= 2, `${type.id}: the answer always sits in the same slot`);
}

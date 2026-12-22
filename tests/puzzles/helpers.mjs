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

/**
 * CPU time used by this test process so far, in ms. Speed checks use it instead of wall-clock time,
 * because `node --test` runs the test files in parallel and other processes would otherwise slow
 * the clock without the puzzle code being any slower.
 */
export function cpuNow() {
  const u = process.cpuUsage();
  return (u.user + u.system) / 1000;
}

/**
 * Speed check: `n` puzzles of a type at `level` must take less than `budgetMs`. Robust on a busy
 * machine: it measures CPU time (see cpuNow), and after a short warm-up it times up to three runs and keeps the fastest, and the budget is
 * multiplied by the PUZZLE_TIME_SCALE environment variable when set (for slow or shared machines).
 */
export function fastEnough(type, { seed = 900, budgetMs, n = 200, level = 10 } = {}) {
  const scale = Number(process.env.PUZZLE_TIME_SCALE) || 1;
  const limit = budgetMs * scale;
  for (let i = 0; i < 10; i++) type.generate(makeRng(seed + n + i), level);
  let best = Infinity;
  for (let run = 0; run < 3 && best >= limit; run++) {
    const t0 = cpuNow();
    for (let i = 0; i < n; i++) type.generate(makeRng(seed + i), level);
    best = Math.min(best, cpuNow() - t0);
  }
  assert.ok(best < limit, `${type.id}: ${n} puzzles at level ${level} took ${Math.round(best)} ms (limit ${Math.round(limit)} ms)`);
}

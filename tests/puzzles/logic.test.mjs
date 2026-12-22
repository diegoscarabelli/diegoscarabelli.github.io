// Tests for the logic family. Each check solves the puzzle again with its own simple solver.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import logic from '../../static/posts/puzzles/app/js/families/logic.js';

const byId = Object.fromEntries(logic.map((t) => [t.id, t]));

/** All permutations of 0..n-1. */
function perms(n) {
  if (n === 0) return [[]];
  const out = [];
  for (const p of perms(n - 1)) for (let i = 0; i <= p.length; i++) out.push([...p.slice(0, i), n - 1, ...p.slice(i)]);
  return out;
}

const answerLabel = (p) => p.options[p.answer].label;

// ---------- positions ----------

/** Clue check written separately from the generator. order[spot] = animal. */
function posHolds(cl, order, n, kind) {
  const at = (a) => order.indexOf(a);
  const near = (a, b) => {
    const d = Math.abs(at(a) - at(b));
    return d === 1 || (kind === 'table' && d === n - 1);
  };
  switch (cl.k) {
    case 'at': return at(cl.a) === cl.p;
    case 'notAt': return at(cl.a) !== cl.p;
    case 'atEnd': return [0, n - 1].includes(at(cl.a));
    case 'next': return near(cl.a, cl.b);
    case 'notNext': return !near(cl.a, cl.b);
    case 'justBefore': return at(cl.b) - at(cl.a) === 1;
    case 'before': return at(cl.a) < at(cl.b);
    case 'between': return Math.min(at(cl.b), at(cl.c)) < at(cl.a) && at(cl.a) < Math.max(at(cl.b), at(cl.c));
    case 'across': return Math.abs(at(cl.a) - at(cl.b)) === n / 2;
    default: throw new Error(cl.k);
  }
}

function checkPositions(p, level) {
  const { n, kind, names, clues, ask, answerName } = p.meta;
  const fits = perms(n).filter((o) => clues.every((cl) => posHolds(cl, o, n, kind)));
  assert.equal(fits.length, 1, `positions level ${level}: ${fits.length} orders fit`);
  assert.equal(names[fits[0][ask]], answerName);
  assert.equal(answerLabel(p), answerName);
  // Every clue is needed.
  clues.forEach((_, i) => {
    const rest = clues.filter((__, j) => j !== i);
    assert.ok(perms(n).filter((o) => rest.every((cl) => posHolds(cl, o, n, kind))).length > 1, 'a clue is not needed');
  });
  assert.equal((p.stem.match(/<li[ >]/g) || []).length, clues.length);
  if (level <= 3) assert.equal(n, 3);
  else if (level <= 6) assert.equal(n, 4);
  else assert.ok(n >= 5);
}

// ---------- mini sudoku ----------

/** Plain backtracking in reading order; counts solutions up to 2. */
function countGrid({ n, box, givens, ineqs, cages }) {
  const g = givens.slice();
  let count = 0, sol = null;
  const ok = (i) => {
    const r = Math.floor(i / n), c = i % n, v = g[i];
    for (let k = 0; k < n; k++) {
      if (k !== c && g[r * n + k] === v) return false;
      if (k !== r && g[k * n + c] === v) return false;
    }
    if (box) {
      const [bw, bh] = box;
      const br = r - (r % bh), bc = c - (c % bw);
      for (let y = br; y < br + bh; y++) for (let x = bc; x < bc + bw; x++) if (y * n + x !== i && g[y * n + x] === v) return false;
    }
    for (const [a, b] of ineqs) if (g[a] && g[b] && !(g[a] < g[b])) return false;
    for (const cg of cages) {
      const vals = cg.cells.map((x) => g[x]);
      const s = vals.reduce((t, x) => t + x, 0);
      if (vals.every(Boolean) ? s !== cg.sum : s >= cg.sum) return false;
    }
    return true;
  };
  const rec = (i) => {
    if (count >= 2) return;
    if (i === n * n) { count++; sol = g.slice(); return; }
    if (givens[i]) { rec(i + 1); return; }
    for (let v = 1; v <= n; v++) {
      g[i] = v;
      if (ok(i)) rec(i + 1);
      g[i] = 0;
    }
  };
  for (let i = 0; i < n * n; i++) if (givens[i] && !ok(i)) return { count: 0 };
  rec(0);
  return { count, sol };
}

function checkSudoku(p, level) {
  const m = p.meta;
  const { count, sol } = countGrid(m);
  assert.equal(count, 1, `mini_sudoku level ${level}: ${count} solutions`);
  assert.equal(m.givens[m.star], 0, 'star cell must be empty');
  assert.equal(sol[m.star], m.value);
  assert.equal(answerLabel(p), String(m.value));
  assert.equal(p.options.length, m.n);
  // A 1-cell sum cage gives its number away, so there are none, and the star is never alone in a cage.
  for (const cg of m.cages) assert.ok(cg.cells.length >= 2, `mini_sudoku level ${level}: 1-cell cage`);
  const starCage = m.cages.find((cg) => cg.cells.includes(m.star));
  if (m.cages.length) assert.ok(starCage && starCage.cells.length >= 2, 'star is alone in a cage');
  // Level 7+: the star is not forced by its own row and column.
  if (level >= 7) {
    const r = Math.floor(m.star / m.n), c = m.star % m.n;
    const seen = new Set();
    for (let k = 0; k < m.n; k++) { seen.add(m.givens[r * m.n + k]); seen.add(m.givens[k * m.n + c]); }
    seen.delete(0);
    assert.ok(seen.size < m.n - 1, 'star is forced by its row and column');
  }
  if (level === 1) {
    const r = Math.floor(m.star / m.n);
    for (let k = 0; k < m.n; k++) if (r * m.n + k !== m.star) assert.ok(m.givens[r * m.n + k], 'level 1 row must be full');
  }
}

// ---------- logic grids ----------

/** Solve by trying whole permutations per category, checking clues once their categories are filled. */
function countLogic({ n, K, clues }) {
  const P = perms(n);
  const sol = [];
  let count = 0, first = null;
  const catsOf = (cl) => (cl.k === 'or' || cl.k === 'nor' ? [cl.c] : [cl.x.c, cl.y.c].filter((c) => c >= 0));
  const holds = (cl) => {
    if (cl.k === 'or') return sol[cl.c][cl.p] === cl.v1 || sol[cl.c][cl.p] === cl.v2;
    const who = (it) => (it.c < 0 ? it.v : sol[it.c].indexOf(it.v));
    return cl.k === 'eq' ? who(cl.x) === who(cl.y) : who(cl.x) !== who(cl.y);
  };
  const ready = Array.from({ length: K }, (_, c) => clues.filter((cl) => Math.max(...catsOf(cl)) === c));
  const rec = (c) => {
    if (count >= 2) return;
    if (c === K) { count++; first = sol.map((s) => s.slice()); return; }
    for (const p of P) {
      sol[c] = p;
      if (ready[c].every(holds)) rec(c + 1);
    }
    sol.length = c;
  };
  rec(0);
  return { count, first };
}

function checkLogic(p, level) {
  const m = p.meta;
  const { count, first } = countLogic(m);
  assert.equal(count, 1, `logic_grids level ${level}: ${count} solutions`);
  const { q } = m;
  let want;
  if (q.t === 'who') want = m.people[first[q.c].indexOf(q.v)];
  else {
    const person = q.t === 'attr' ? q.p : first[q.c2].indexOf(q.v);
    want = m.values[q.c][first[q.c][person]];
  }
  assert.equal(answerLabel(p), want);
  assert.equal((p.stem.match(/<li[ >]/g) || []).length, m.clues.length);
  if (level >= 4 && level <= 6) assert.deepEqual([m.n, m.K], [3, 2]);
  if (level >= 7 && level <= 8) assert.deepEqual([m.n, m.K], [4, 3]);
  if (level >= 9) assert.ok((m.n === 5 && m.K === 3) || (m.n === 4 && m.K === 4));
}

const checks = { positions_and_clues: checkPositions, mini_sudoku: checkSudoku, logic_grids: checkLogic };

for (const type of logic) {
  test(`${type.id}: valid and provably correct at every level`, () => {
    sweep(type, { perLevel: 200, check: checks[type.id] });
  });
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position varies`, () => answerSpread(type));
  test(`${type.id}: 200 puzzles at level 10 are fast`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) type.generate(makeRng(9000 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 1500, `${type.id} took ${ms.toFixed(0)} ms`);
  });
  test(`${type.id}: no em dashes in text`, () => {
    for (let level = 1; level <= 10; level++) {
      const p = type.generate(makeRng(5 + level), level);
      assert.ok(!/\u2014| -- /.test([p.prompt, p.hint, p.explanation, p.stem.replace(/var\(--[a-z-]+\)/g, '')].join(' ')), `${type.id} level ${level}`);
    }
  });
}

test('family has the three logic types', () => {
  assert.deepEqual(Object.keys(byId).sort(), ['logic_grids', 'mini_sudoku', 'positions_and_clues']);
  for (const t of logic) assert.equal(t.family, 'logic');
});

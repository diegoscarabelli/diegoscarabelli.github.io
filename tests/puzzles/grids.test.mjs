// Tests for the "Grids and rules" family: picture grids, number grids and analogies.
// Each solver below is written apart from the generator: it reads the hidden puzzle model and proves that
// exactly one option fits the rules, and that option is the marked answer.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import grids from '../../static/posts/puzzles/app/js/families/grids.js';

const type = (id) => grids.find((t) => t.id === id);
const transpose = (g) => g[0].map((_, c) => g.map((row) => row[c]));
const allEqual = (a) => a.every((v) => v === a[0]);

/** Count options whose value is the answer's value, for attributes where options differ. */
function majorityAttrs(options, answer, attrs) {
  const out = [];
  for (const a of attrs) {
    const vals = options.map((o) => JSON.stringify(o[a]));
    if (allEqual(vals)) continue;
    const same = vals.filter((v) => v === vals[answer]).length;
    out.push({ attr: a, strictMajority: same > options.length / 2 });
  }
  return out;
}

// ----- picture grids -----

const SIZES = ['small', 'medium', 'large'];

function pgRuleHolds(rule, grid) {
  const vals = grid.map((row) => row.map((f) => f[rule.attr]));
  if (rule.kind === 'fixed') return vals.flat().every((v) => v === rule.value);
  const lines = rule.dir === 'col' ? transpose(vals) : vals;
  const cross = rule.dir === 'col' ? vals : transpose(vals);
  switch (rule.kind) {
    case 'constant':
      return lines.every(allEqual);
    case 'progression': {
      const num = (v) => (rule.attr === 'size' ? SIZES.indexOf(v) : v);
      const diffs = lines.flatMap((l) => l.slice(1).map((v, i) => num(v) - num(l[i])));
      return allEqual(diffs) && diffs[0] !== 0;
    }
    case 'distribution': {
      const set = (l) => [...new Set(l)].sort().join();
      return lines.every((l) => new Set(l).size === l.length && set(l) === set(lines[0]))
        && cross.every((l) => new Set(l).size === l.length);
    }
    case 'arithmetic':
      return lines.every(([a, b, c]) => (rule.op === 'add' ? c === a + b : c === a - b));
    case 'lines':
      return lines.every(([a, b, c]) => (rule.op === 'xor' ? c === (a ^ b) : c === (a | b)));
    default:
      throw new Error(`unknown rule ${rule.kind}`);
  }
}

function checkPictureGrid(p, level, seed) {
  const m = p.model;
  assert.equal(m.options.length, p.options.length);
  const n = m.n;
  const fits = m.options.map((opt) => {
    const grid = m.cells.map((row, r) => row.map((f, c) => (r === n - 1 && c === n - 1 ? opt : f)));
    return m.rules.every((rule) => pgRuleHolds(rule, grid));
  });
  assert.deepEqual(fits.map((f, i) => (f ? i : -1)).filter((i) => i >= 0), [p.answer], `picture_grids level ${level} seed ${seed}: options that fit ${fits}`);
  const keys = m.options.map((o) => JSON.stringify(o));
  assert.equal(new Set(keys).size, keys.length, 'two options have the same features');
}

test('picture_grids: valid at every level, one provable answer', () => {
  sweep(type('picture_grids'), { perLevel: 200, check: checkPictureGrid });
});

test('picture_grids: no feature gives the answer away by majority (levels 6+)', () => {
  const attrs = ['shape', 'color', 'count', 'size', 'fill', 'lines'];
  for (let level = 6; level <= 10; level++) {
    for (let i = 0; i < 200; i++) {
      const p = type('picture_grids').generate(makeRng(level * 9001 + i), level);
      const maj = majorityAttrs(p.model.options, p.answer, attrs);
      // The brief's rule: at least one feature where the answer is not the strict majority.
      assert.ok(maj.some((x) => !x.strictMajority), `level ${level} seed ${i}: answer is the majority on every feature`);
      // Stronger: on every feature that varies among the options.
      assert.ok(maj.every((x) => !x.strictMajority), `level ${level} seed ${i}: majority on ${maj.filter((x) => x.strictMajority).map((x) => x.attr)}`);
    }
  }
});

// ----- number grids -----

/** Independent checks for each rule id on one full line (param rules get the shared constant from `k`). */
const LAST = {
  add: (r) => r.slice(0, -1).reduce((a, b) => a + b, 0),
  sub: (r) => r[0] - r.slice(1, -1).reduce((a, b) => a + b, 0),
  mul: (r) => r.slice(0, -1).reduce((a, b) => a * b, 1),
  div: ([a, b]) => a / b,
  dsum: ([a, b]) => 2 * (a + b),
  a2b: ([a, b]) => 2 * a + b,
  ab2: ([a, b]) => a + 2 * b,
  mula: ([a, b]) => a * b - a,
  mulpa: ([a, b]) => a * b + a,
  mulb: ([a, b]) => a * b - b,
  sqa: ([a, b]) => a * a + b,
  sqs: ([a, b]) => a * a - b,
  ddiff: ([a, b]) => 2 * (a - b),
  mss: ([a, b]) => a * b - a - b,
  mas: ([a, b]) => a * b + a + b,
  abmc: ([a, b, c]) => a * b - c,
  abpc: ([a, b, c]) => a * b + c,
  apbc: ([a, b, c]) => (a + b) * c,
  ambc: ([a, b, c]) => (a - b) * c,
  abc: ([a, b, c]) => a + b - c,
};
const PARAM = {
  addk: (r) => r.at(-1) - LAST.add(r),
  mulk: (r) => r.at(-1) - LAST.mul(r),
  sumconst: (r) => r.reduce((a, b) => a + b, 0),
  stepk: (r) => (allEqual(r.slice(1).map((v, i) => v - r[i])) ? r[1] - r[0] : NaN),
  ratiok: (r) => (allEqual(r.slice(1).map((v, i) => v / r[i])) ? r[1] / r[0] : NaN),
};

function lineRuleHolds(id, lines) {
  if (LAST[id]) return lines.every((r) => r.at(-1) === LAST[id](r));
  const ks = lines.map(PARAM[id]);
  return ks.every((k) => !Number.isNaN(k)) && allEqual(ks);
}

/** Line length each fixed-arity rule needs (other rules take any length of 3 or more). */
const ARITY = {
  div: 3, dsum: 3, a2b: 3, ab2: 3, mula: 3, mulpa: 3, mulb: 3, sqa: 3, sqs: 3, ddiff: 3, mss: 3, mas: 3,
  abmc: 4, abpc: 4, apbc: 4, ambc: 4, abc: 4,
};

/** Length of the lines a rule runs along (rows for row rules, columns for column rules). */
const lineLength = (m) => (m.orient === 'row' ? m.grid[0].length : m.grid.length);

/** Simple rules a player might try, along rows and columns. */
const SIMPLE = ['add', 'sub', 'mul', 'sumconst', 'stepk'];

function gridFits(id, orient, g) {
  return lineRuleHolds(id, orient === 'row' ? g : transpose(g));
}

const MAGIC_LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

/** Solve a 3x3 magic square with gaps by filling lines with one gap; return the cells or null on a contradiction. */
function solveMagic(cells) {
  const v = cells.slice();
  let S = null;
  for (let changed = true; changed;) {
    changed = false;
    for (const L of MAGIC_LINES) {
      const known = L.filter((i) => v[i] !== null);
      if (known.length === 3) {
        const s = known.reduce((a, i) => a + v[i], 0);
        if (S === null) { S = s; changed = true; } else if (s !== S) return null;
      } else if (known.length === 2 && S !== null) {
        const gap = L.find((i) => v[i] === null);
        v[gap] = S - known.reduce((a, i) => a + v[i], 0);
        changed = true;
      }
    }
  }
  return v.every((x) => x !== null) ? v : null;
}

function checkNumberGrid(p, level, seed) {
  const m = p.model;
  const tag = `number_grids level ${level} seed ${seed}`;
  assert.equal(m.options.length, p.options.length);
  const plug = (x) => m.grid.map((row, r) => row.map((v, c) => (r === m.hole[0] && c === m.hole[1] ? x : v)));
  if (m.kind === 'magic') {
    const ok = m.options.map((x) => solveMagic(plug(x).flat()) !== null);
    assert.deepEqual(ok.map((f, i) => (f ? i : -1)).filter((i) => i >= 0), [p.answer], `${tag}: magic options that fit ${ok}`);
    return;
  }
  if (ARITY[m.ruleId]) assert.equal(lineLength(m), ARITY[m.ruleId], `${tag}: rule ${m.ruleId} on ${m.orient}s of the wrong length`);
  m.options.forEach((x, i) => {
    const g = plug(x);
    if (i === p.answer) {
      assert.ok(gridFits(m.ruleId, m.orient, g), `${tag}: the answer ${x} breaks rule ${m.ruleId}`);
    } else {
      assert.ok(!gridFits(m.ruleId, m.orient, g), `${tag}: option ${x} also fits ${m.ruleId}`);
      for (const id of SIMPLE) {
        for (const o of ['row', 'col']) assert.ok(!gridFits(id, o, g), `${tag}: option ${x} fits ${id} along ${o}s`);
      }
    }
  });
  assert.ok(m.options.every((x) => Number.isInteger(x) && x >= 0), `${tag}: options must be whole numbers`);
}

test('number_grids: valid at every level, one provable answer', () => {
  sweep(type('number_grids'), { perLevel: 200, check: checkNumberGrid });
});

test('number_grids: line length always matches the rule arity, rows and columns', () => {
  const seen = new Set();
  for (let level = 6; level <= 10; level++) {
    for (let i = 0; i < 400; i++) {
      const m = type('number_grids').generate(makeRng(level * 7919 + i), level).model;
      if (m.kind === 'magic' || !ARITY[m.ruleId]) continue;
      seen.add(`${ARITY[m.ruleId]}-${m.orient}`);
      assert.equal(lineLength(m), ARITY[m.ruleId], `level ${level} seed ${level * 7919 + i}: rule ${m.ruleId} along ${m.orient}s`);
    }
  }
  for (const k of ['3-row', '3-col', '4-row', '4-col']) assert.ok(seen.has(k), `no ${k} grid was generated`);
});

test('number_grids: valid at high seeds (from 1e6, 300 per level), including past failures', () => {
  const t = type('number_grids');
  for (const [level, seed] of [[8, 1800766], [9, 5900238]]) checkNumberGrid(t.generate(makeRng(seed), level), level, seed);
  for (let level = 1; level <= 10; level++) {
    for (let i = 0; i < 300; i++) {
      const seed = 1e6 + level * 100003 + i;
      const p = t.generate(makeRng(seed), level);
      assert.deepEqual(problems(p), [], `level ${level} seed ${seed}`);
      checkNumberGrid(p, level, seed);
    }
  }
});

// ----- analogies -----

function analogyAnswerFits(A, B, C, D) {
  for (const k of Object.keys(A)) {
    if (A[k] === B[k]) {
      if (D[k] !== C[k]) return false;
    } else if (k === 'rot') {
      if (D.rot !== (C.rot + B.rot - A.rot + 360) % 360) return false;
    } else if (k === 'count') {
      if (D.count !== C.count + B.count - A.count) return false;
    } else if (k === 'mirror') {
      if (D.mirror !== !C.mirror) return false;
    } else if (C[k] !== A[k] || D[k] !== B[k]) {
      return false;
    }
  }
  return true;
}

function checkAnalogy(p, level, seed) {
  const { A, B, C, options } = p.model;
  assert.equal(options.length, p.options.length);
  const fits = options.map((D) => analogyAnswerFits(A, B, C, D));
  assert.deepEqual(fits.map((f, i) => (f ? i : -1)).filter((i) => i >= 0), [p.answer], `analogies level ${level} seed ${seed}`);
  const changes = Object.keys(A).filter((k) => A[k] !== B[k]).length;
  const want = level <= 3 ? [1] : level <= 6 ? [2] : [3, 4];
  assert.ok(want.includes(changes), `analogies level ${level}: ${changes} changes`);
  // A flip is only drawn on figures that sit upright or upside down, so "flip" always looks like a flip.
  if (A.mirror !== B.mirror) assert.ok([0, 180].includes(C.rot));
}

test('analogies: valid at every level, one provable answer', () => {
  sweep(type('analogies'), { perLevel: 200, check: checkAnalogy });
});

test('analogies: no feature gives the answer away by majority (levels 6+)', () => {
  const attrs = ['shape', 'color', 'size', 'fill', 'count', 'rot', 'mirror', 'part'];
  for (let level = 6; level <= 10; level++) {
    for (let i = 0; i < 200; i++) {
      const p = type('analogies').generate(makeRng(level * 7001 + i), level);
      const maj = majorityAttrs(p.model.options, p.answer, attrs);
      assert.ok(maj.some((x) => !x.strictMajority), `level ${level} seed ${i}: answer is the majority on every feature`);
      assert.ok(maj.every((x) => !x.strictMajority), `level ${level} seed ${i}: majority on ${maj.filter((x) => x.strictMajority).map((x) => x.attr)}`);
    }
  }
});

// ----- shared -----

for (const t of grids) {
  test(`${t.id}: deterministic and answer slot spread`, () => {
    deterministic(t);
    answerSpread(t);
    answerSpread(t, 9);
  });

  test(`${t.id}: 200 puzzles at level 10 in well under 2 s`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(55555 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 1500, `${t.id} took ${Math.round(ms)} ms`);
  });

  test(`${t.id}: no em dashes and short kid prompts at levels 1 to 3`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 30; i++) {
        const p = t.generate(makeRng(level * 31 + i), level);
        for (const s of [p.prompt, p.hint, p.explanation]) assert.ok(!/\u2014|--/.test(s), `em dash in "${s}"`);
        if (level <= 3) assert.ok(p.prompt.split(/\s+/).length <= 20, `long kid prompt: ${p.prompt}`);
      }
    }
  });
}

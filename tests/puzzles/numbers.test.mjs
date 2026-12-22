// Tests for the numbers family. Each check solves the puzzle again from its model with code
// written here (not imported from the generator) and confirms exactly one option is right.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import types from '../../static/posts/puzzles/app/js/families/numbers.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const correctValue = (p) => p.data.values[p.answer];

/** Evaluate 'A+B*C' with JavaScript itself, letters as values. */
const evalExpr = (expr, v) => Function('v', `return ${expr.replace(/[A-F]/g, (c) => `v[${c.charCodeAt(0) - 65}]`)};`)(v);

function* tuples(k, top) {
  const v = new Array(k).fill(1);
  while (true) {
    yield v;
    let i = 0;
    while (i < k && v[i] === top) v[i++] = 1;
    if (i === k) return;
    v[i]++;
  }
}

// ---------- shape equations ----------
function checkEquations(p) {
  const { lines, rhs, ask, top, values } = p.data;
  const k = Math.max(...(lines.join('') + ask).match(/[A-F]/g).map((c) => c.charCodeAt(0) - 64));
  const asked = new Set();
  for (const v of tuples(k, top)) {
    if (lines.every((ln, i) => evalExpr(ln, v) === rhs[i])) asked.add(evalExpr(ask, v));
  }
  assert.equal(asked.size, 1, `not unique: ${lines} = ${rhs}`);
  const [ans] = asked;
  assert.equal(correctValue(p), ans);
  assert.equal(values.filter((x) => x === ans).length, 1);
}

// ---------- balance scales ----------
function checkScales(p) {
  const { k, models, ask, top, values } = p.data;
  const asked = new Set();
  for (const v of tuples(k, top)) {
    const w = (s) => [...s].reduce((t, c) => t + v[c.charCodeAt(0) - 65], 0);
    if (!models.every((m) => w(m.left) + m.extraL === w(m.right) + m.extraR)) continue;
    let a;
    if (ask[0] === 'value') a = v[ask[1]];
    else if (ask[0] === 'sum') a = v.reduce((x, y) => x + y, 0);
    else if (ask[0] === 'ratio') a = v[ask[2]] / v[ask[1]];
    else {
      const best = ask[0] === 'heavy' ? Math.max(...v) : Math.min(...v);
      a = v.filter((x) => x === best).length === 1 ? v.indexOf(best) : 'tie';
    }
    asked.add(a);
  }
  assert.equal(asked.size, 1, `scales not unique: ${JSON.stringify(models)} ${ask}`);
  const [ans] = asked;
  assert.ok(Number.isInteger(ans), `answer ${ans} is not a whole number`);
  assert.equal(correctValue(p), ans);
  assert.equal(values.filter((x) => x === ans).length, 1);
}

// ---------- counting ----------
function gridCount(g, rects) {
  // Independent: a rectangle is present when every unit edge on its border is drawn.
  const edge = (x1, y1, x2, y2) => (y1 === y2 ? g.hEdge[y1][Math.min(x1, x2)] : g.vEdge[Math.min(y1, y2)][x1]);
  let c = 0;
  for (let w = 1; w <= g.w; w++) for (let h = 1; h <= g.h; h++) {
    if (!rects && w !== h) continue;
    for (let x = 0; x + w <= g.w; x++) for (let y = 0; y + h <= g.h; y++) {
      let ok = true;
      for (let i = 0; i < w; i++) ok = ok && edge(x + i, y, x + i + 1, y) && edge(x + i, y + h, x + i + 1, y + h);
      for (let j = 0; j < h; j++) ok = ok && edge(x, y + j, x, y + j + 1) && edge(x + w, y + j, x + w, y + j + 1);
      if (ok) c++;
    }
  }
  return c;
}
const choose2 = (n) => (n * (n - 1)) / 2;
function checkCounting(p) {
  const d = p.data;
  let ans;
  if (d.mode === 'objects') ans = d.objs.filter((o) => o.kind === d.target && (!d.targetColor || o.color === d.targetColor)).length;
  else if (d.mode === 'triangles') ans = (d.m + 1) * choose2(d.k + 2); // choose 2 of the k + 2 lines from the top, per strip
  else ans = gridCount(d.grid, d.mode === 'rectangles');
  assert.equal(correctValue(p), ans, `counting ${d.mode}`);
  assert.equal(d.values.filter((x) => x === ans).length, 1);
}

test('triangle fan formula matches known figures', () => {
  // k lines from the top give C(k + 2, 2) triangles; each line across adds one more copy.
  assert.equal(choose2(1 + 2), 3);
  assert.equal(2 * choose2(2 + 2), 12);
});

// ---------- dice ----------
const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const key = (v) => v.join(',');
/** The 24 rotations, built by repeating quarter turns about x and z (independent of the generator). */
const ROTS = (() => {
  const rx = ([x, y, z]) => [x, -z || 0, y];
  const rz = ([x, y, z]) => [-y || 0, x, z];
  const seen = new Map();
  const start = DIRS.map((d) => d.slice());
  const queue = [start];
  seen.set(key(start.flat()), start);
  while (queue.length) {
    const cur = queue.shift();
    for (const f of [rx, rz]) {
      const nxt = cur.map(f);
      const kk = key(nxt.flat());
      if (!seen.has(kk)) { seen.set(kk, nxt); queue.push(nxt); }
    }
  }
  return [...seen.values()]; // each entry: where each of DIRS goes
})();
test('there are 24 cube rotations', () => assert.equal(ROTS.length, 24));
const at = (img, nums, dir) => nums[img.findIndex((d) => key(d) === key(dir))];
const views = (nums) => new Set(ROTS.map((img) => key([at(img, nums, [0, 0, 1]), at(img, nums, [0, -1, 0]), at(img, nums, [1, 0, 0])])));

function checkDice(p) {
  const d = p.data;
  let ans;
  switch (d.mode) {
    case 'pick': case 'onemore': ans = d.target; break;
    case 'add2': case 'add3': ans = d.dice.reduce((a, b) => a + b, 0); break;
    case 'diff': ans = d.dice[0] - d.dice[1]; break;
    case 'missing': {
      const fits = d.values.filter((v) => d.dice.some((x, i) => x === v && d.dice.reduce((a, b) => a + b, 0) - x + v === d.total));
      assert.ok(fits.length >= 1);
      ans = correctValue(p);
      // Only one shown option makes the total.
      const shown = d.dice.reduce((a, b) => a + b, 0) - ans;
      assert.equal(d.values.filter((v) => shown + v === d.total).length, 1);
      break;
    }
    case 'bottoms': ans = 14 - d.dice[0] - d.dice[1]; break;
    case 'neighbor': ans = 7 - d.target; break;
    case 'hidden1': case 'tower': {
      let hidden = 0;
      d.dice.forEach((die, i) => die.forEach((f) => {
        const seen = key(f.d) === '0,-1,0' || key(f.d) === '1,0,0' || (i === d.count - 1 && key(f.d) === '0,0,1');
        if (!seen) hidden += f.num;
      }));
      ans = hidden;
      break;
    }
    case 'view': {
      const vs = views(d.nums);
      const ok = d.values.map((v) => vs.has(key(v)));
      assert.equal(ok.filter(Boolean).length, 1, 'exactly one possible view');
      assert.ok(ok[p.answer]);
      return;
    }
    case 'special': {
      const keys = d.views.map(key);
      const opp = new Set();
      const perm = (a, k = 0) => {
        if (k === a.length) {
          const vs = views(a);
          if (keys.every((kk) => vs.has(kk))) opp.add(a[a.indexOf(d.x) ^ 1]);
          return;
        }
        for (let i = k; i < a.length; i++) { [a[k], a[i]] = [a[i], a[k]]; perm(a, k + 1); [a[k], a[i]] = [a[i], a[k]]; }
      };
      perm([1, 2, 3, 4, 5, 6]);
      assert.equal(opp.size, 1);
      [ans] = opp;
      break;
    }
    default: assert.fail(`unknown dice mode ${d.mode}`);
  }
  assert.equal(correctValue(p), ans, `dice ${d.mode}`);
  if (typeof ans === 'number') assert.equal(d.values.filter((x) => x === ans).length, 1);
}

const checks = { shape_equations: checkEquations, balance_scales: checkScales, counting: checkCounting, dice: checkDice };

for (const t of types) {
  test(`${t.id}: every level is valid and solved`, () => sweep(t, { perLevel: t.id === 'dice' ? 120 : 200, check: checks[t.id] }));
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position varies`, () => answerSpread(t));
  test(`${t.id}: 200 puzzles at level 10 are fast`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(900 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 2000, `${t.id} took ${Math.round(ms)} ms`);
  });
}

test('the family has the four types', () => {
  assert.deepEqual(Object.keys(byId).sort(), ['balance_scales', 'counting', 'dice', 'shape_equations']);
  for (const t of types) assert.equal(t.family, 'numbers');
});

test('no em dashes in user-facing text', () => {
  for (const t of types) for (let level = 1; level <= 10; level++) for (let i = 0; i < 30; i++) {
    const p = t.generate(makeRng(i * 31 + level), level);
    assert.ok(!/\u2014/.test([p.prompt, p.hint, p.explanation].join(' ')), `${t.id} ${level}`);
  }
});

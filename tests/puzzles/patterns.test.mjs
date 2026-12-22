// Tests for the patterns family. Each check solves the puzzle from the model's shown data with its own solver.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import patterns, {
  colorPatternModel, renderColorPattern,
  numberSeriesModel, renderNumberSeries,
  pictureSeriesModel, renderPictureSeries,
} from '../../static/posts/puzzles/app/js/families/patterns.js';

const byId = Object.fromEntries(patterns.map((t) => [t.id, t]));
const mod = (a, m) => ((a % m) + m) % m;

// ---- Color patterns ------------------------------------------------------------------------

/** Predictions of every period p (up to half the row) that agrees with the known values. */
function periodic(vals, t) {
  const total = Math.max(vals.length, t + 1);
  const out = new Set();
  for (let p = 1; p <= total / 2; p++) {
    let ok = true;
    let pred;
    for (let i = 0; i < vals.length && ok; i++) {
      if (vals[i] === null) continue;
      for (let j = i + p; j < vals.length; j += p) if (vals[j] !== null && vals[j] !== vals[i]) ok = false;
      if ((t - i) % p === 0) pred = vals[i];
    }
    if (ok && pred !== undefined) out.add(pred);
  }
  return out;
}

/** Solve a growing row: groups start with the first value; count the other value in each group. */
function growing(vals, t) {
  const a = vals[0];
  const out = new Set();
  for (const guess of new Set(vals.filter((v) => v !== null))) {
    const row = vals.slice();
    while (row.length <= t) row.push(null);
    row[t] = guess;
    const filled = row.slice(0, Math.max(t + 1, vals.length));
    if (filled.some((v) => v === null)) continue;
    const groups = [];
    for (const v of filled) {
      if (v === a) groups.push(0);
      else groups[groups.length - 1]++;
    }
    const full = groups.slice(0, -1);
    const k0 = full[0];
    const fits = full.every((g, i) => g === k0 + i) && groups.at(-1) <= k0 + groups.length - 1;
    if (fits) out.add(guess);
  }
  return out;
}

function checkColor(p, level, seed) {
  const m = colorPatternModel(makeRng(seed), level);
  assert.deepEqual(renderColorPattern(m), p);
  const shown = m.items.length - (m.isMid ? 0 : 1);
  const target = m.options[m.answer];
  for (const k of ['color', 'shape', 'fill']) {
    const vals = m.items.slice(0, shown).map((it, i) => (i === m.t ? null : it[k]));
    const isGrow = m.attrs[k] && m.attrs[k].grow;
    const preds = isGrow ? growing(vals, m.t) : periodic(vals, m.t);
    assert.deepEqual([...preds], [target[k]], `seed ${seed} level ${level}: ${k} not unique`);
  }
  m.options.forEach((o, i) => {
    if (i !== m.answer) assert.ok(['color', 'shape', 'fill'].some((k) => o[k] !== target[k]), `seed ${seed}: option ${i} equals answer`);
  });
}

// ---- Number series -------------------------------------------------------------------------

const PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73];

/** Terms of a rule, written independently of the generator. */
function expected(rule, n) {
  const t = [];
  for (let i = 0; i < n; i++) {
    const prev = t[i - 1];
    let v;
    switch (rule.kind) {
      case 'add': v = rule.a + i * rule.d; break;
      case 'mul': v = rule.a * Math.pow(rule.r, i); break;
      case 'alt': v = i === 0 ? rule.a : prev + (i % 2 === 1 ? rule.d1 : rule.d2); break;
      case 'grow': v = i === 0 ? rule.a : prev + rule.d0 + rule.e * (i - 1); break;
      case 'square': v = Math.pow(rule.n0 + i, 2) + rule.c; break;
      case 'cube': v = Math.pow(rule.n0 + i, 3) + rule.c; break;
      case 'affine': v = i === 0 ? rule.a : prev * rule.m + rule.c; break;
      case 'fib': v = i === 0 ? rule.a : i === 1 ? rule.b : prev + t[i - 2]; break;
      case 'diffmul': v = i === 0 ? rule.a : prev + rule.d0 * Math.pow(rule.r, i - 1); break;
      case 'altops': {
        const op = i % 2 === 1 ? rule.op1 : rule.op2;
        v = i === 0 ? rule.a : op.k === 'add' ? prev + op.v : prev * op.v;
        break;
      }
      case 'inter': {
        const s = i % 2 === 0 ? rule.even : rule.odd;
        const j = (i - (i % 2)) / 2;
        v = s.kind === 'add' ? s.a + j * s.d : s.a * Math.pow(s.r, j);
        break;
      }
      case 'prime': v = PRIMES[rule.k + i] + rule.c; break;
      case 'primediff': v = i === 0 ? rule.a : prev + PRIMES[rule.k + i - 1]; break;
      default: throw new Error(rule.kind);
    }
    t.push(v);
  }
  return t;
}

// A smaller, separately written set of alternative rules: none may give a different answer.
const d1 = (t) => t.slice(1).map((x, i) => x - t[i]);
const same = (a) => a.length > 0 && a.every((x) => x === a[0]);
const alternatives = [
  (t) => (t.length >= 3 && same(d1(t)) ? t.at(-1) + d1(t)[0] : null),
  (t) => (t.length >= 5 && same(d1(d1(t))) ? t.at(-1) + d1(t).at(-1) + d1(d1(t))[0] : null),
  (t) => (t.length >= 4 && t.slice(2).every((x, i) => x === t[i] + t[i + 1]) ? t.at(-1) + t.at(-2) : null),
  (t) => (t.length >= 3 && t[0] !== 0 && t[1] % t[0] === 0 && t.slice(1).every((x, i) => x === t[i] * (t[1] / t[0])) ? t.at(-1) * (t[1] / t[0]) : null),
  (t) => {
    if (t.length < 5) return null;
    const d = d1(t);
    return d.every((x, i) => x === d[i % 2]) ? t.at(-1) + d[(d.length) % 2] : null;
  },
];

function checkNumber(p, level, seed) {
  const m = numberSeriesModel(makeRng(seed), level);
  assert.deepEqual(renderNumberSeries(m), p);
  assert.deepEqual(m.terms, expected(m.rule, m.terms.length), `seed ${seed}: terms do not follow the rule`);
  const ans = m.terms[m.t];
  assert.equal(m.options[m.answer], ans);
  assert.equal(new Set(m.options).size, m.options.length);
  if (m.isMid) {
    const known = m.terms.filter((_, i) => i !== m.t);
    const lo = Math.min(...known), hi = Math.max(...known), span = hi - lo + 10;
    for (let v = Math.max(0, lo - span); v <= hi + span; v++) {
      if (v === ans) continue;
      const t = m.terms.slice();
      t[m.t] = v;
      for (const f of alternatives) {
        const r = f(t.slice(0, -1));
        assert.ok(r === null || r !== t.at(-1), `seed ${seed} level ${level}: ${v} also fits the hole`);
      }
    }
  } else {
    const before = m.terms.slice(0, m.t);
    for (const f of alternatives) {
      const r = f(before);
      assert.ok(r === null || r === ans, `seed ${seed} level ${level}: another rule gives ${r} instead of ${ans}`);
    }
  }
  if (m.dots) assert.ok(m.options.every((v) => v >= 1 && v <= 10));
}

// ---- Picture series ------------------------------------------------------------------------

/** Next state of one element from its shown states: constant step or steps growing by a constant. */
function solveSteps(seq, M) {
  const norm = (x) => (M ? mod(x, M) : x);
  const d = d1(seq).map(norm);
  const preds = new Set();
  if (same(d)) preds.add(norm(seq.at(-1) + d[0]));
  const dd = d1(d).map(norm);
  if (d.length >= 3 && same(dd)) preds.add(norm(seq.at(-1) + d.at(-1) + dd[0]));
  if (d.length >= 3 && d.every((x, i) => x === d[i % 2])) preds.add(norm(seq.at(-1) + d[d.length % 2]));
  return preds;
}

function checkPicture(p, level, seed) {
  const m = pictureSeriesModel(makeRng(seed), level);
  assert.deepEqual(renderPictureSeries(m), p);
  const target = m.options[m.answer];
  m.els.forEach((el, e) => {
    const seq = m.states.slice(0, m.frames).map((s) => s[e]);
    // Recompute the shown states from the element's rule.
    seq.forEach((s, f) => {
      let x = el.s0;
      for (let i = 0; i < f; i++) x += el.a + el.b * i;
      assert.equal(s, el.M ? mod(x, el.M) : x);
    });
    assert.deepEqual([...solveSteps(seq, el.M)], [target[e]], `seed ${seed} level ${level}: element ${e} not unique`);
  });
  m.options.forEach((o, i) => {
    if (i !== m.answer) assert.notDeepEqual(o, target, `seed ${seed}: option ${i} equals answer`);
  });
}

// ---- Tests ---------------------------------------------------------------------------------

const checks = { color_patterns: checkColor, number_series: checkNumber, picture_series: checkPicture };

for (const type of patterns) {
  test(`${type.id}: 200 valid puzzles per level, each solved independently`, () => {
    sweep(type, { perLevel: 200, check: checks[type.id] });
  });
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position varies`, () => {
    for (const level of [1, 5, 10]) answerSpread(type, level);
  });
  test(`${type.id}: 200 puzzles at level 10 in well under 2 s`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) type.generate(makeRng(900 + i), 10);
    assert.ok(performance.now() - t0 < 1500);
  });
  test(`${type.id}: no em dashes and short kid prompts`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 30; i++) {
        const p = type.generate(makeRng(level * 31 + i), level);
        for (const s of [p.prompt, p.hint, p.explanation]) assert.ok(!/\u2014|--/.test(s), s);
        if (level <= 3) assert.ok(p.prompt.split(' ').length <= 14, p.prompt);
      }
    }
  });
}

test('every type is registered with the patterns family', () => {
  assert.deepEqual(Object.keys(byId).sort(), ['color_patterns', 'number_series', 'picture_series']);
  for (const t of patterns) assert.equal(t.family, 'patterns');
});

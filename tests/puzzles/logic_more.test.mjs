// Tests for the second set of logic types. Each answer is checked by a solver written here, apart from the
// generator: every possible world (culprit, truth assignment, code, order) or every option is tried.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/logic_more.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const picked = (p) => p.meta.values[p.answer];

// ---------- truth_liars ----------
function checkTruth(p) {
  const m = p.meta;
  const n = m.names.length;
  if (m.kind === 'cake') {
    const said = (st, c) => (st.k === 'notMe' ? c !== st.s : st.k === 'did' ? c === st.a : c !== st.a);
    const fits = m.names.filter((_, c) => {
      const t = m.sts.filter((st) => said(st, c)).length;
      return m.rule === 'truth1' ? t === 1 : n - t === m.rule;
    });
    assert.deepEqual(fits, [picked(p)]);
    return;
  }
  const holds = (st, w) => {
    const liars = w.filter((x) => !x).length;
    return {
      liar: () => !w[st.a], truth: () => w[st.a], same: () => w[st.a] === w[st.s], diff: () => w[st.a] !== w[st.s],
      count: () => liars === st.m, atLeast: () => liars >= st.m, both: () => !w[st.a] && !w[st.b], either: () => !w[st.a] || !w[st.b],
    }[st.k]();
  };
  const fits = [];
  for (let mask = 0; mask < 1 << n; mask++) {
    const w = [...Array(n)].map((_, i) => !!(mask & (1 << i)));
    if (m.sts.every((st) => holds(st, w) === w[st.s])) fits.push(w.map((x) => (x ? 'T' : 'L')).join(''));
  }
  assert.deepEqual(fits, [picked(p)]);
}

// ---------- code_breaker ----------
function fb(g, s) {
  let exact = 0, common = 0;
  g.forEach((x, i) => (exact += x === s[i] ? 1 : 0));
  for (let c = 0; c < 6; c++) common += Math.min(g.filter((x) => x === c).length, s.filter((x) => x === c).length);
  return [exact, common - exact];
}
function checkCode(p) {
  const m = p.meta;
  const fits = (code) => m.rows.every((r) => {
    const f = fb(r.g.split(',').map(Number), code);
    return f[0] === r.f[0] && (m.exactOnly ? r.f[1] === 0 : f[1] === r.f[1]);
  });
  const all = [];
  const rec = (pre) => {
    if (pre.length === m.p) return all.push(pre);
    for (let c = 0; c < m.c; c++) if (m.rep || !pre.includes(c)) rec([...pre, c]);
  };
  rec([]);
  const ok = all.filter(fits).map((c) => c.join(','));
  assert.deepEqual(ok, [picked(p)]);
}

// ---------- meets_conditions ----------
function checkPick(p) {
  const m = p.meta;
  const parse = (key) => {
    const [color, body, eyes, hat, legs, smile] = key.split('|');
    return { color, body, eyes: +eyes, hat: hat === 'true', legs: +legs, smile: smile === 'true' };
  };
  const ok = (mon, c) => {
    if (c.t === 'or') return ok(mon, c.a) || ok(mon, c.b);
    if (c.t === 'xor') return ok(mon, c.a) !== ok(mon, c.b);
    if (c.t === 'more') return mon.eyes > c.v;
    return c.pos ? mon[c.t] === c.v : mon[c.t] !== c.v;
  };
  const fits = m.monsters.map(parse).map((mon) => m.conds.every((c) => ok(mon, c)));
  assert.deepEqual(fits.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [p.answer]);
  // Every condition rules out at least one monster.
  m.conds.forEach((c) => assert.ok(m.monsters.map(parse).some((mon) => !ok(mon, c)), 'a condition rules nothing out'));
}

// ---------- order_clues ----------
function perms(n) {
  if (n === 0) return [[]];
  const out = [];
  for (const q of perms(n - 1)) for (let i = 0; i <= q.length; i++) out.push([...q.slice(0, i), n - 1, ...q.slice(i)]);
  return out;
}
const permCache = {};
function checkOrder(p) {
  const { n, names, clues, rank } = p.meta;
  const list = (permCache[n] ||= perms(n)); // list[k][person] = rank
  const holds = (cl, r) => ({
    more: () => r[cl.a] < r[cl.b], ahead: () => r[cl.a] < r[cl.b], less: () => r[cl.a] > r[cl.b], just: () => r[cl.b] - r[cl.a] === 1,
    gap: () => r[cl.b] - r[cl.a] === cl.d, notNext: () => Math.abs(r[cl.a] - r[cl.b]) !== 1, at: () => r[cl.a] === cl.p,
    between: () => Math.min(r[cl.b], r[cl.c]) < r[cl.a] && r[cl.a] < Math.max(r[cl.b], r[cl.c]),
  }[cl.k]());
  const who = new Set(list.filter((r) => clues.every((cl) => holds(cl, r))).map((r) => names[r.indexOf(rank)]));
  assert.deepEqual([...who], [picked(p)]);
}

// ---------- card_rule ----------
function checkRule(p) {
  const m = p.meta;
  const { rule } = m;
  const P = (s) => (s === rule.shape) !== rule.notP;
  const Q = (c) => (c === rule.color) !== rule.notQ;
  if (m.kind === 'break') {
    m.values.forEach((v, i) => {
      const [c, s] = v.split(' ');
      assert.equal(P(s) && !Q(c), i === p.answer, v);
    });
    return;
  }
  // A card must be turned when some hidden side would break the rule.
  const shapes = ['circle', 'square', 'triangle', 'star', 'heart'];
  const colors = ['red', 'blue', 'yellow', 'green', 'purple', 'orange'];
  const must = m.cards.map((k, i) => {
    const risky = k.t === 'shape' ? colors.some((c) => P(k.v) && !Q(c)) : shapes.some((s) => P(s) && !Q(k.v));
    return risky ? 'ABCDEF'[i] : '';
  }).join('');
  assert.equal(picked(p), must);
}

// ---------- following_directions ----------
function checkDirs(p) {
  const { w, h, conds, values } = p.meta;
  const parse = (key) => ({ w, h, items: key.split('|').map((s) => {
    const [, k, c, x, y] = s.match(/^([a-z]+?)(red|blue|yellow|green|purple|orange)(\d)(\d)$/);
    return { k, c, x: +x, y: +y };
  }) });
  const ok = (d, sc) => {
    const at = (k) => sc.items.find((it) => it.k === k);
    const A = at(d.a), B = d.b && at(d.b), C = d.c && at(d.c);
    const adj = B && Math.abs(A.x - B.x) + Math.abs(A.y - B.y) === 1;
    switch (d.t) {
      case 'left': return A.y === B.y && A.x < B.x;
      case 'right': return A.y === B.y && A.x > B.x;
      case 'above': return A.x === B.x && A.y < B.y;
      case 'below': return A.x === B.x && A.y > B.y;
      case 'nextTo': return adj;
      case 'notNextTo': return !adj;
      case 'end': return d.side === 'left' ? A.x === 0 : A.x === w - 1;
      case 'middle': return 2 * A.x === w - 1;
      case 'corner': return [0, w - 1].includes(A.x) && [0, h - 1].includes(A.y);
      case 'center': return 2 * A.x === w - 1 && 2 * A.y === h - 1;
      case 'color': return A.c === d.color;
      case 'between': return A.y === B.y && B.y === C.y && (A.x - B.x) * (A.x - C.x) < 0;
      case 'under': return sc.items.some((it) => it.x === A.x && it.y === A.y + 1 && it.c === d.color);
      case 'sameRow': return A.y === B.y;
      default: throw new Error(d.t);
    }
  };
  const fits = values.map((v) => conds.every((d) => ok(d, parse(v))));
  assert.deepEqual(fits.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [p.answer]);
}

const checks = { truth_liars: checkTruth, code_breaker: checkCode, meets_conditions: checkPick, order_clues: checkOrder, card_rule: checkRule, following_directions: checkDirs };

for (const type of types) {
  test(`${type.id}: valid and provably correct at every level`, () => sweep(type, { perLevel: 200, check: checks[type.id] }));
  test(`${type.id}: valid at high seeds (from 1e6, 300 per level)`, () => {
    for (let level = 1; level <= 10; level++) for (let i = 0; i < 300; i++) {
      const seed = 1e6 + level * 100003 + i;
      const p = type.generate(makeRng(seed), level);
      assert.deepEqual(problems(p), [], `${type.id} level ${level} seed ${seed}`);
      checks[type.id](p, level, seed);
    }
  });
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position varies`, () => {
    answerSpread(type);
    answerSpread(type, 2);
    answerSpread(type, 9);
  });
  test(`${type.id}: 200 puzzles at level 10 are fast`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) type.generate(makeRng(9000 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 1500, `${type.id} took ${ms.toFixed(0)} ms`);
  });
  test(`${type.id}: no em dashes and no hidden model in the plain puzzle`, () => {
    for (let level = 1; level <= 10; level++) {
      const p = type.generate(makeRng(5 + level), level);
      assert.ok(!/\u2014| -- /.test([p.prompt, p.hint, p.explanation, p.stem].join(' ')), `${type.id} level ${level}`);
      assert.ok(!('meta' in JSON.parse(JSON.stringify(p))));
    }
  });
}

test('the six types are in the logic family', () => {
  assert.deepEqual(Object.keys(byId).sort(), ['card_rule', 'code_breaker', 'following_directions', 'meets_conditions', 'order_clues', 'truth_liars']);
  for (const t of types) assert.equal(t.family, 'logic');
});

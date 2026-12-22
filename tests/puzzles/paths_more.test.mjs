// Tests for the second set of paths types. Each answer is checked by a solver written here, apart from the
// generator (plain enumeration where the generator uses dynamic programming or Kruskal).
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/paths_more.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const picked = (p) => p.meta.values[p.answer];

// ---------- count_paths: walk every route ----------
function countDag(n, edges, s, t) {
  let count = 0;
  const go = (u) => {
    if (u === t) return count++;
    for (const [a, b] of edges) if (a === u) go(b);
  };
  go(s);
  return count;
}
function countGrid(w, h, closed, via) {
  const shut = new Set(closed.map(([a, b]) => `${a}-${b}`));
  let count = 0;
  const go = (x, y, passed) => {
    const id = y * (w + 1) + x;
    if (id === via) passed = true;
    if (x === w && y === h) return void (passed && count++);
    if (x < w && !shut.has(`${id}-${id + 1}`)) go(x + 1, y, passed);
    if (y < h && !shut.has(`${id}-${id + w + 1}`)) go(x, y + 1, passed);
  };
  go(0, 0, via < 0);
  return count;
}
function checkCount(p) {
  const m = p.meta;
  const want = m.kind === 'dag' ? countDag(m.n, m.edges, m.s, m.t) : countGrid(m.w, m.h, m.closed, m.via);
  assert.equal(picked(p), want);
  assert.ok(want >= 2);
}

// ---------- best_path: every path ----------
function checkBest(p) {
  const { r, c, vals, kind, question } = p.meta;
  const paths = [];
  const rec = (s, x, y, t) => {
    t += vals[y * c + x];
    if (x === c - 1 && y === r - 1) return paths.push({ s, t });
    if (x < c - 1) rec(s + 'R', x + 1, y, t);
    if (y < r - 1) rec(s + 'D', x, y + 1, t);
  };
  rec('', 0, 0, 0);
  const better = (a, b) => (kind === 'least' ? a < b : a > b);
  const best = paths.reduce((a, b) => (better(b.t, a.t) ? b : a));
  assert.equal(paths.filter((q) => q.t === best.t).length, 1, 'best path is unique');
  if (question === 'total') assert.equal(picked(p), best.t);
  else {
    assert.equal(picked(p), best.s);
    p.meta.values.forEach((v, i) => i !== p.answer && assert.ok(better(best.t, paths.find((q) => q.s === v).t)));
  }
}

// ---------- reachability: depth-first search ----------
function reach(n, edges, oneWay, s) {
  const seen = new Set([s]);
  const st = [s];
  while (st.length) {
    const u = st.pop();
    edges.forEach(([a, b], k) => {
      const v = a === u ? b : b === u && !oneWay[k] ? a : -1;
      if (v >= 0 && !seen.has(v)) { seen.add(v); st.push(v); }
    });
  }
  return seen;
}
function checkReach(p) {
  const { kind, n, edges, oneWay, starts, names } = p.meta;
  const sets = starts.map((s) => reach(n, edges, oneWay, s));
  const node = (l) => names.indexOf(l);
  if (kind === 'one') {
    const ok = p.meta.values.filter((l) => sets[0].has(node(l)));
    assert.deepEqual(ok, [picked(p)]);
  } else {
    const others = [...Array(n).keys()].filter((v) => !starts.includes(v));
    const fit = kind === 'both' ? others.filter((v) => sets.every((s) => s.has(v))) : others.filter((v) => sets.every((s) => !s.has(v)));
    assert.deepEqual(fit.map((v) => names[v]), [picked(p)]);
  }
  p.meta.values.forEach((l) => assert.ok(!starts.includes(node(l)), 'a start is not an option'));
}

// ---------- visit_all: brute force over orders ----------
function hamRoutes(n, doors) {
  const has = new Set(doors.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`));
  const out = [];
  const used = new Array(n).fill(false);
  const seq = [];
  const go = () => {
    if (seq.length === n) return out.push(seq.slice());
    for (let v = 0; v < n; v++) {
      if (used[v]) continue;
      const u = seq[seq.length - 1];
      if (seq.length && !has.has(`${Math.min(u, v)}-${Math.max(u, v)}`)) continue;
      used[v] = true; seq.push(v); go(); seq.pop(); used[v] = false;
    }
  };
  go();
  return out;
}
function checkVisit(p) {
  const m = p.meta;
  const n = m.w * m.h;
  if (m.kind === 'impossible') {
    const none = m.values.map((doors) => hamRoutes(n, doors).length === 0);
    assert.deepEqual(none.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [p.answer]);
    return;
  }
  const routes = hamRoutes(n, m.doors);
  if (m.kind === 'route') {
    const ok = new Set(routes.filter((r) => r[0] === m.s).map((r) => r.join()));
    m.values.forEach((seq, i) => assert.equal(ok.has(seq.join()), i === p.answer));
  } else {
    const starts = [...new Set(routes.filter((r) => r[n - 1] === m.t).map((r) => r[0]))];
    assert.deepEqual(starts.map((v) => m.names[v]), [picked(p)]);
  }
}

// ---------- cheapest_network: every subset of roads ----------
function joined(n, roads) {
  const root = [...Array(n).keys()];
  const find = (a) => (root[a] === a ? a : (root[a] = find(root[a])));
  for (const [a, b] of roads) root[find(a)] = find(b);
  return new Set(root.map((_, i) => find(i))).size === 1;
}
function cheapestTree(n, edges, w, forced) {
  let best = Infinity, count = 0, bestSet = null;
  const E = edges.length;
  const pick = [];
  const go = (k) => {
    if (pick.length === n - 1) {
      if (forced >= 0 && !pick.includes(forced)) return;
      if (!joined(n, pick.map((i) => edges[i]))) return;
      const cost = pick.reduce((s, i) => s + w[i], 0);
      if (cost < best) { best = cost; count = 1; bestSet = pick.slice(); } else if (cost === best) count++;
      return;
    }
    for (let i = k; i < E; i++) { pick.push(i); go(i + 1); pick.pop(); }
  };
  go(0);
  return { best, count, set: bestSet };
}
function checkNetwork(p) {
  const m = p.meta;
  const { n, edges } = m;
  if (m.kind === 'close') {
    m.values.forEach((k, i) => assert.equal(joined(n, edges.filter((_, j) => j !== k)), i === p.answer));
    return;
  }
  if (m.kind === 'count') {
    // Largest set of roads whose removal keeps every town joined.
    let most = 0;
    for (let mask = 0; mask < 1 << edges.length; mask++) {
      const left = edges.filter((_, j) => !(mask & (1 << j)));
      if (joined(n, left)) most = Math.max(most, edges.length - left.length);
    }
    assert.equal(picked(p), most);
    return;
  }
  const t = cheapestTree(n, edges, m.w, m.kind === 'total' ? m.forced : -1);
  assert.equal(t.count, 1, 'cheapest network is unique');
  if (m.kind === 'notneeded') m.values.forEach((k, i) => assert.equal(!t.set.includes(k), i === p.answer));
  else assert.equal(picked(p), t.best);
}

// ---------- meeting_point: every candidate ----------
function checkMeeting(p) {
  const m = p.meta;
  let scores;
  if (m.kind === 'graph') {
    const { n, edges, w } = m;
    const d = [...Array(n)].map((_, i) => [...Array(n)].map((__, j) => (i === j ? 0 : Infinity)));
    edges.forEach(([a, b], k) => { d[a][b] = Math.min(d[a][b], w[k]); d[b][a] = Math.min(d[b][a], w[k]); });
    for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) d[i][j] = Math.min(d[i][j], d[i][k] + d[k][j]);
    scores = [...Array(n).keys()].map((v) => ({ name: m.names[v], walks: m.homes.map((h) => d[h][v]) }));
  } else {
    const dist = (a, b) => (m.kind === 'line' ? Math.abs(a - b) : Math.abs((a % m.size) - (b % m.size)) + Math.abs(Math.floor(a / m.size) - Math.floor(b / m.size)));
    scores = m.cands.map((c, i) => ({ name: 'ABCDEFGH'[i], walks: m.homes.map((h) => dist(h, c)) }));
  }
  scores.forEach((s) => (s.v = m.measure === 'max' ? Math.max(...s.walks) : s.walks.reduce((a, b) => a + b, 0)));
  const best = Math.min(...scores.map((s) => s.v));
  const at = scores.filter((s) => s.v === best);
  assert.equal(at.length, 1, 'best meeting place is unique');
  assert.equal(picked(p), at[0].name);
}

const checks = { count_paths: checkCount, best_path: checkBest, reachability: checkReach, visit_all: checkVisit, cheapest_network: checkNetwork, meeting_point: checkMeeting };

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
  test(`${type.id}: level 10 puzzles are fast`, () => {
    // Per-puzzle average over a batch, after a warm-up, best of two runs: other tests running at the
    // same time can slow one run down, so the budget (25 ms a puzzle) is generous; the aim is about 7 ms.
    for (let i = 0; i < 10; i++) type.generate(makeRng(9000 - 1 - i), 10);
    const run = () => {
      const t0 = performance.now();
      for (let i = 0; i < 100; i++) type.generate(makeRng(9000 + i), 10);
      return (performance.now() - t0) / 100;
    };
    const ms = Math.min(run(), run());
    assert.ok(ms < 25, `${type.id} took ${ms.toFixed(1)} ms a puzzle`);
  });
  test(`${type.id}: no em dashes and no hidden model in the plain puzzle`, () => {
    for (let level = 1; level <= 10; level++) {
      const p = type.generate(makeRng(5 + level), level);
      assert.ok(!/\u2014| -- /.test([p.prompt, p.hint, p.explanation, p.stem].join(' ')), `${type.id} level ${level}`);
      assert.ok(!('meta' in JSON.parse(JSON.stringify(p))));
    }
  });
}

test('the six types are in the paths family', () => {
  assert.deepEqual(Object.keys(byId).sort(), ['best_path', 'cheapest_network', 'count_paths', 'meeting_point', 'reachability', 'visit_all']);
  for (const t of types) assert.equal(t.family, 'paths');
});

/** True when the answer holds the strict plurality value in every part (the I-RAVEN guess works). */
function answerIsMajority(parts, answer) {
  for (let i = 0; i < parts[answer].length; i++) {
    const counts = new Map();
    for (const p of parts) counts.set(p[i], (counts.get(p[i]) || 0) + 1);
    const mine = counts.get(parts[answer][i]);
    for (const [v, c] of counts) if (v !== parts[answer][i] && c >= mine) return false;
  }
  return true;
}

test('visit_all: the right walk is not the step-by-step majority of the walks', () => {
  const type = byId.visit_all;
  for (const level of [1, 2, 3, 4]) {
    let hits = 0, n = 0;
    for (let i = 0; i < 300; i++) {
      const p = type.generate(makeRng(level * 6007 + i), level);
      if (p.meta.kind !== 'route') continue;
      n++;
      if (answerIsMajority(p.meta.values, p.answer)) hits++;
    }
    assert.ok(n >= 100, `level ${level}: only ${n} route puzzles`);
    assert.ok(hits / n < 0.5, `level ${level}: the answer is the majority in ${hits} of ${n}`);
  }
});

test('count_paths: three-digit numbers get the wide two-column layout', () => {
  let big = 0;
  for (let i = 0; i < 200; i++) {
    const p = byId.count_paths.generate(makeRng(8100 + i), 10);
    const wide = p.meta.values.some((v) => v >= 100);
    if (wide) big++;
    assert.equal(p.layout, wide ? 'grid' : 'row');
  }
  assert.ok(big > 0, 'no three-digit options at level 10');
});

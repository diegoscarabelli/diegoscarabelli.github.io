// Tests for computing_data.js (layers, before and after, stacks, sorting machines, sorting trees, guess the
// number, water jugs, who wins, towers, parking lot). Each answer is checked by a solver written here, apart
// from the generator: brute force over orders, simulations, breadth-first searches and game-tree search.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/computing_data.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));

function perms(n) {
  if (n === 0) return [[]];
  const out = [];
  for (const p of perms(n - 1)) for (let i = 0; i <= p.length; i++) out.push([...p.slice(0, i), n - 1, ...p.slice(i)]);
  return out;
}

// ---------- Layers: the order is fixed when each piece is seen lying on the one before it ----------

function geom(p) {
  if (p.kind === 'circle') return { c: [p.cx, p.cy, p.r] };
  if (p.kind === 'stick') {
    const a = (p.rot * Math.PI) / 180;
    const ux = Math.cos(a), uy = Math.sin(a);
    return { poly: [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([s, t]) => [p.cx + (s * p.len * ux) / 2 - (t * p.wid * uy) / 2, p.cy + (s * p.len * uy) / 2 + (t * p.wid * ux) / 2]) };
  }
  const n = { square: 4, triangle: 3, star: 10, pentagon: 5, hexagon: 6 }[p.kind];
  const rot = p.rot + (p.kind === 'square' ? 45 : p.kind === 'hexagon' ? 30 : 0);
  const rr = (i) => (p.kind === 'star' ? (i % 2 ? p.r * 0.55 : p.r * 1.1) : p.r);
  return { poly: [...Array(n).keys()].map((i) => [p.cx + rr(i) * Math.cos(((rot - 90 + (360 * i) / n) * Math.PI) / 180), p.cy + rr(i) * Math.sin(((rot - 90 + (360 * i) / n) * Math.PI) / 180)]) };
}
function inside(g, x, y) {
  if (g.c) return Math.hypot(x - g.c[0], y - g.c[1]) < g.c[2];
  let ins = false;
  const P = g.poly;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
    if (P[i][1] > y !== P[j][1] > y && x < ((P[j][0] - P[i][0]) * (y - P[i][1])) / (P[j][1] - P[i][1]) + P[i][0]) ins = !ins;
  }
  return ins;
}

function checkLayers(p) {
  const m = p.meta;
  const n = m.pieces.length;
  const g = m.pieces.map(geom);
  const looks = new Set(m.pieces.map((q) => `${q.color} ${q.kind}`));
  assert.equal(looks.size, n, 'every piece looks different');
  // For each piece, the cells where it is the top piece, and for each next pair the cells where both lie and
  // the later one is on top (a 3 px raster, independent of the generator's own checks).
  const topCount = new Array(n).fill(0), area = new Array(n).fill(0), pairTop = new Array(n).fill(0), pairBoth = new Array(n).fill(0);
  const box = g.map((q) => (q.c ? [q.c[0] - q.c[2], q.c[1] - q.c[2], q.c[0] + q.c[2], q.c[1] + q.c[2]] : [Math.min(...q.poly.map((v) => v[0])), Math.min(...q.poly.map((v) => v[1])), Math.max(...q.poly.map((v) => v[0])), Math.max(...q.poly.map((v) => v[1]))]));
  for (let y = 1; y < 260; y += 4) {
    for (let x = 1; x < 340; x += 4) {
      let top = -1;
      const covers = [];
      for (let i = 0; i < n; i++) if (x >= box[i][0] && x <= box[i][2] && y >= box[i][1] && y <= box[i][3] && inside(g[i], x, y)) (covers.push(i), (top = i), area[i]++);
      if (top >= 0) topCount[top]++;
      for (let i = 0; i + 1 < n; i++) {
        if (covers.includes(i) && covers.includes(i + 1)) {
          pairBoth[i]++;
          if (top === i + 1) pairTop[i]++;
        }
      }
    }
  }
  for (let i = 0; i < n; i++) assert.ok(topCount[i] / area[i] > 0.18, `piece ${i} is mostly hidden`);
  for (let i = 0; i + 1 < n; i++) assert.ok(pairTop[i] >= 4, `piece ${i + 1} is not seen lying on piece ${i}`);
  const want = { first: 0, last: n - 1, nth: m.place, after: m.ref + 1, before: m.ref - 1 }[m.question];
  assert.equal(m.values[p.answer], want);
  assert.equal(new Set(m.values).size, m.values.length);
}

// ---------- Before and after: brute force over every order ----------

function checkBeforeAfter(p) {
  const m = p.meta;
  const good = perms(m.n).filter((o) => m.rules.every(([a, b]) => o.indexOf(a) < o.indexOf(b)));
  assert.ok(good.length >= 1);
  const always = (item, place) => good.every((o) => o[place] === item);
  if (m.question === 'first' || m.question === 'last') {
    const place = m.question === 'first' ? 0 : m.n - 1;
    m.values.forEach((v, i) => assert.equal(always(v, place), i === p.answer, `option ${i}`));
  } else if (m.question === 'place') {
    m.values.forEach((v, i) => assert.equal(always(v, m.place), i === p.answer, `option ${i}`));
  } else if (m.question === 'order') {
    m.values.forEach((o, i) => assert.equal(good.some((g) => g.join() === o.join()), i === p.answer, `option ${i}`));
  } else {
    assert.equal(m.values[p.answer], good.length);
    assert.equal(new Set(m.values).size, m.values.length);
  }
}

// ---------- Stacks and queues ----------

const name = (b) => (b.num == null ? `${b.color} ball` : `ball ${b.num}`);
function canStack(order) {
  // Try every way to push 1..n and pop, by recursion.
  const n = order.length;
  const rec = (next, st, k) => {
    if (k === n) return true;
    if (st.length && st[st.length - 1] === order[k] && rec(next, st.slice(0, -1), k + 1)) return true;
    if (next <= n && rec(next + 1, [...st, next], k)) return true;
    return false;
  };
  return rec(1, [], 0);
}

function checkStacks(p) {
  const m = p.meta;
  if (m.kind === 'stack_orders') {
    m.values.forEach((o, i) => {
      assert.deepEqual(o.slice().sort((a, b) => a - b), [...Array(m.n).keys()].map((x) => x + 1));
      assert.equal(canStack(o), m.notPossible ? i !== p.answer : i === p.answer, `option ${i}`);
    });
    return;
  }
  const box = [], out = [];
  for (const s of m.steps) {
    if (s.op === 'in') box.push(name(s.ball));
    else {
      assert.ok(box.length, 'take from an empty container');
      out.push(m.container === 'stack' ? box.pop() : box.shift());
    }
  }
  if (m.question === 'order') m.values.forEach((o, i) => assert.equal(o.join() === out.join(), i === p.answer));
  else {
    const idx = { first: 0, second: 1, last: out.length - 1, lastout: out.length - 1 }[m.question];
    assert.equal(m.values[p.answer], out[idx]);
    assert.equal(new Set(m.values).size, m.values.length);
  }
}

// ---------- Sorting machines ----------

function checkSorting(p) {
  const m = p.meta;
  if (m.kind === 'network') {
    const v = m.vals.slice();
    for (const [i, j] of m.bars) {
      assert.ok(i < j);
      if (v[i] > v[j]) [v[i], v[j]] = [v[j], v[i]];
    }
    if (m.ask === 'all') m.values.forEach((o, i) => assert.equal(o.join() === v.join(), i === p.answer));
    else {
      assert.equal(m.values[p.answer], v[m.ask]);
      assert.equal(new Set(m.values).size, m.values.length);
    }
  } else if (m.kind === 'bubble') {
    let v = m.row.slice();
    for (let k = 0; k < m.passes; k++) for (let i = 0; i + 1 < v.length; i++) if (v[i] > v[i + 1]) [v[i], v[i + 1]] = [v[i + 1], v[i]];
    m.values.forEach((o, i) => assert.equal(o.join() === v.join(), i === p.answer));
  } else {
    // Fewest neighbor swaps by breadth-first search over orders.
    const goal = m.row.slice().sort((a, b) => a - b).join();
    const dist = new Map([[m.row.join(), 0]]);
    const q = [m.row];
    let best = null;
    for (let h = 0; h < q.length && best == null; h++) {
      const cur = q[h];
      if (cur.join() === goal) best = dist.get(cur.join());
      for (let i = 0; i + 1 < cur.length; i++) {
        const nx = cur.slice();
        [nx[i], nx[i + 1]] = [nx[i + 1], nx[i]];
        if (!dist.has(nx.join())) (dist.set(nx.join(), dist.get(cur.join()) + 1), q.push(nx));
      }
    }
    assert.equal(m.values[p.answer], best);
  }
}

// ---------- Sorting trees ----------

function leafOf(node, item) {
  while (node.leaf == null) node = item[node.q.attr] === node.q.value ? node.yes : node.no;
  return node.leaf;
}
function checkTree(p) {
  const m = p.meta;
  if (m.question === 'where') assert.equal(p.answer, leafOf(m.tree, m.item));
  else if (m.question === 'which') m.values.forEach((it, i) => assert.equal(leafOf(m.tree, it) === m.target, i === p.answer, `option ${i}`));
  else {
    // Put each option in place of the hidden question; only the answer sends every shown shape to its box.
    const tree = JSON.parse(JSON.stringify(m.tree));
    const slot = m.hiddenPath.reduce((node, turn) => node[turn], tree);
    assert.deepEqual(slot.q, m.hidden, 'hidden question is in the tree');
    m.values.forEach((q, i) => {
      slot.q = q;
      const fits = m.shown.every((s) => leafOf(tree, s.item) === s.leaf);
      assert.equal(fits, i === p.answer, `option ${i}`);
    });
  }
}

// ---------- Guess the number ----------

function insertAll(keys) {
  let root = null;
  for (const k of keys) {
    if (!root) root = { k, l: null, r: null };
    else {
      let c = root;
      while (true) {
        const s = k < c.k ? 'l' : 'r';
        if (!c[s]) {
          c[s] = { k, l: null, r: null };
          break;
        }
        c = c[s];
      }
    }
  }
  return root;
}
const ser = (n) => (n ? `(${ser(n.l)}${n.k}${ser(n.r)})` : '.');

function checkSearch(p) {
  const m = p.meta;
  if (m.kind === 'bst_where') {
    let c = insertAll(m.keys), parent, side;
    while (c) {
      parent = c.k;
      side = m.x < c.k ? 'left' : 'right';
      c = m.x < c.k ? c.l : c.r;
    }
    assert.deepEqual(m.slots[p.answer], { parent, side });
  } else if (m.kind === 'bst_build') {
    const right = ser(insertAll(m.keys));
    m.values.forEach((v, i) => assert.equal(v === right, i === p.answer));
  } else if (m.kind === 'bst_path') {
    const path = [];
    for (let c = insertAll(m.keys); c; c = m.x < c.k ? c.l : c.r) {
      path.push(c.k);
      if (c.k === m.x) break;
    }
    m.values.forEach((v, i) => assert.equal(v.join() === path.join(), i === p.answer));
  } else if (m.kind === 'halving_sim') {
    let lo = 1, hi = m.N, g = 0;
    for (;;) {
      const mid = Math.floor((lo + hi) / 2);
      g++;
      if (mid === m.secret) break;
      if (mid < m.secret) lo = mid + 1;
      else hi = mid - 1;
    }
    assert.equal(m.values[p.answer], g);
  } else {
    // Worst case with the best plan: w(N) = 1 + w of the bigger half left after the middle guess.
    const w = (N) => (N <= 0 ? 0 : 1 + w(Math.floor(N / 2)));
    assert.equal(m.values[p.answer], w(m.N));
  }
}

// ---------- Water jugs ----------

function jugReach(caps, start, tap) {
  const dist = new Map([[start.join(), 0]]);
  const q = [start];
  for (let h = 0; h < q.length; h++) {
    const s = q[h];
    const nexts = [];
    for (let i = 0; i < caps.length; i++) {
      for (let j = 0; j < caps.length; j++) {
        if (i === j) continue;
        const t = s.slice();
        const m = Math.min(t[i], caps[j] - t[j]);
        t[i] -= m;
        t[j] += m;
        nexts.push(t);
      }
      if (tap) nexts.push(s.map((v, k) => (k === i ? caps[i] : v)), s.map((v, k) => (k === i ? 0 : v)));
    }
    for (const t of nexts) if (!dist.has(t.join())) (dist.set(t.join(), dist.get(s.join()) + 1), q.push(t));
  }
  return dist;
}

function checkJugs(p) {
  const m = p.meta;
  if (m.kind === 'jug_steps') {
    let s = m.start.slice();
    for (const st of m.steps) {
      if (st === 'empty B') s = [s[0], 0];
      else {
        const x = Math.min(s[0], m.caps[1] - s[1]);
        s = [s[0] - x, s[1] + x];
      }
    }
    assert.equal(m.values[p.answer], s[0]);
    return;
  }
  const dist = jugReach(m.caps, m.start, m.kind === 'jug_tap');
  if (m.kind === 'jug_cannot') {
    const seen = new Set([...dist.keys()].flatMap((k) => k.split(',').map(Number)));
    m.values.forEach((v, i) => assert.equal(!seen.has(v), i === p.answer, `option ${i}`));
    return;
  }
  let best = Infinity;
  for (const [k, d] of dist) if (k.split(',').map(Number).includes(m.x)) best = Math.min(best, d);
  assert.equal(m.values[p.answer], best);
}

// ---------- Who wins: minimax over the whole game ----------

function checkGame(p) {
  const m = p.meta;
  const memo = new Map();
  const moves = (st) => {
    const out = [];
    if (m.kind === 'take_one') for (const k of m.S) if (k <= st[0]) out.push([st[0] - k]);
    if (m.kind === 'piles') st.forEach((v, i) => {
      for (let k = 1; k <= v && (!m.maxTake || k <= m.maxTake); k++) out.push(st.map((x, j) => (j === i ? x - k : x)));
    });
    return out;
  };
  // Player to move wins? In misère play, the player who takes the last stick loses.
  const wins = (st) => {
    const key = st.join();
    if (!memo.has(key)) {
      const ms = moves(st);
      memo.set(key, ms.length ? ms.some((s) => !wins(s)) : m.misere && st.every((v) => v === 0));
    }
    return memo.get(key);
  };
  const after = m.values.map((v) => (m.kind === 'take_one' ? [m.piles[0] - v] : m.piles.map((x, j) => (j === v[0] ? x - v[1] : x))));
  after.forEach((st) => assert.ok(st.every((x) => x >= 0), 'legal move'));
  after.forEach((st, i) => assert.equal(!wins(st), i === p.answer, `option ${i}`));
}

// ---------- Towers ----------

function hanoiFrom(pegOf) {
  // Breadth-first search from the given position to "all on peg 2".
  const n = pegOf.length;
  const moves = (s) => {
    const out = [];
    const top = [n, n, n];
    for (let d = n - 1; d >= 0; d--) top[s[d]] = d;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) if (a !== b && top[a] < top[b]) out.push([a, b, s.map((p, d) => (d === top[a] ? b : p))]);
    return out;
  };
  const dist = new Map([[pegOf.join(), 0]]);
  const q = [pegOf];
  for (let h = 0; h < q.length; h++) for (const [, , t] of moves(q[h])) if (!dist.has(t.join())) (dist.set(t.join(), dist.get(q[h].join()) + 1), q.push(t));
  return { d: dist.get(new Array(n).fill(2).join()), moves };
}

function checkTowers(p) {
  const m = p.meta;
  if (m.kind === 'towers_legal') {
    m.values.forEach((st, i) => {
      assert.equal(st.flat().length, m.n);
      const ok = st.every((s) => s.every((d, j) => j === 0 || s[j - 1] > d));
      assert.equal(ok, i === p.answer, `option ${i}`);
    });
  } else if (m.kind === 'towers_fewest') assert.equal(m.values[p.answer], hanoiFrom(m.pegOf).d);
  else {
    const { d, moves } = hanoiFrom(m.pegOf);
    const legal = moves(m.pegOf);
    // An option that breaks the rule (bigger disc on a smaller one) is wrong.
    m.values.forEach(([a, b], i) => {
      const mv = legal.find((x) => x[0] === a && x[1] === b);
      assert.equal(!!mv && hanoiFrom(mv[2]).d === d - 1, i === p.answer, `option ${i}`);
    });
  }
}

// ---------- Parking lot ----------

function lotSearch(n, cars, start) {
  const k = cars.length;
  const key = (s) => s.reduce((a, v) => a * n + v, 0);
  const next = (s) => {
    const occ = new Uint8Array(n * n);
    s.forEach((v, i) => {
      for (let j = 0; j < cars[i].len; j++) occ[cars[i].h ? cars[i].y * n + v + j : (v + j) * n + cars[i].x] = 1;
    });
    const out = [];
    for (let i = 0; i < k; i++) {
      const c = cars[i];
      for (const dir of [-1, 1]) {
        for (let v = s[i] + dir; v >= 0 && v + c.len <= n; v += dir) {
          const cell = dir < 0 ? v : v + c.len - 1;
          if (occ[c.h ? c.y * n + cell : cell * n + c.x]) break;
          const t = s.slice();
          t[i] = v;
          out.push([i, t]);
        }
      }
    }
    return out;
  };
  const dist = new Map([[key(start), 0]]);
  const q = [start];
  for (let h = 0; h < q.length; h++) {
    if (q[h][0] === n - 2) return { d: dist.get(key(q[h])), next };
    for (const [, t] of next(q[h])) if (!dist.has(key(t))) (dist.set(key(t), dist.get(key(q[h])) + 1), q.push(t));
  }
  return { d: Infinity, next };
}

function checkParking(p, level) {
  const m = p.meta;
  const n = m.n;
  const cells = new Set();
  for (const c of m.cars) {
    for (let j = 0; j < c.len; j++) {
      const [x, y] = c.h ? [c.x + j, c.y] : [c.x, c.y + j];
      assert.ok(x >= 0 && y >= 0 && x < n && y < n, 'car on the board');
      assert.ok(!cells.has(`${x},${y}`), 'cars do not overlap');
      cells.add(`${x},${y}`);
    }
  }
  assert.ok(m.cars[0].h && m.cars[0].len === 2, 'red car lies across');
  const start = m.cars.map((c) => (c.h ? c.x : c.y));
  const { d, next } = lotSearch(n, m.cars, start);
  assert.ok(d >= 2 && d < Infinity);
  if (m.question === 'fewest') {
    assert.equal(m.values[p.answer], d);
    if (level >= 8) assert.ok(d >= 7, 'hard levels need long solutions');
  } else {
    const firsts = new Set(next(start).filter(([, t]) => lotSearch(n, m.cars, t).d === d - 1).map(([i]) => i));
    assert.deepEqual([...firsts], [m.values[p.answer]]);
    assert.notEqual(m.values[p.answer], 0);
  }
}

const checks = {
  layer_order: checkLayers,
  before_after: checkBeforeAfter,
  stacks: checkStacks,
  sorting_machine: checkSorting,
  decision_tree: checkTree,
  search_tree: checkSearch,
  water_jugs: checkJugs,
  two_player: checkGame,
  towers: checkTowers,
  sliding_cars: checkParking,
};

test('the module has the ten computing types, all in the computing family', () => {
  assert.deepEqual(types.map((t) => t.id), Object.keys(checks));
  for (const t of types) assert.equal(t.family, 'computing');
});

for (const type of types) {
  const check = checks[type.id];
  test(`${type.id}: valid and solver-checked at every level`, () => sweep(type, { perLevel: 200, check }));
  test(`${type.id}: valid and solver-checked at high seeds`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 300; i++) {
        const seed = 1e6 + level * 7919 + i;
        const p = type.generate(makeRng(seed), level);
        assert.deepEqual(problems(p), [], `${type.id} level ${level} seed ${seed}`);
        check(p, level, seed);
      }
    }
  });
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position spread`, () => {
    answerSpread(type, 2);
    answerSpread(type, 5);
    answerSpread(type, 10);
  });
  test(`${type.id}: level 10 puzzles are fast`, () => {
    // Per-puzzle average over a batch, after a warm-up, best of two runs: other tests running at the
    // same time can slow one run down, so the budget (25 ms a puzzle) is generous; the aim is about 7 ms.
    for (let i = 0; i < 10; i++) type.generate(makeRng(900 - 1 - i), 10);
    const run = () => {
      const t0 = performance.now();
      for (let i = 0; i < 100; i++) type.generate(makeRng(900 + i), 10);
      return (performance.now() - t0) / 100;
    };
    const ms = Math.min(run(), run());
    assert.ok(ms < 25, `${type.id} took ${ms.toFixed(1)} ms a puzzle`);
  });
}

test('every type covers its variants', () => {
  const kinds = new Set();
  for (let level = 1; level <= 10; level++) {
    for (let i = 0; i < 80; i++) {
      for (const t of types) {
        const m = t.generate(makeRng(53 * level + i), level).meta;
        kinds.add(`${m.kind}${m.question ? `:${m.question}` : ''}`);
      }
    }
  }
  const want = [
    'layers:first', 'layers:last', 'layers:nth', 'layers:after', 'layers:before',
    'before_after:first', 'before_after:last', 'before_after:order', 'before_after:place', 'before_after:count',
    'stack_steps:first', 'stack_steps:lastout', 'stack_steps:order', 'stack_orders',
    'network', 'bubble', 'swaps',
    'decision_tree:where', 'decision_tree:which', 'decision_tree:missing',
    'bst_where', 'bst_build', 'bst_path', 'halving_sim', 'halving_worst',
    'jug_steps', 'jug_tap', 'jug_three', 'jug_cannot',
    'take_one', 'piles',
    'towers_legal', 'towers_fewest', 'towers_next',
    'parking:first', 'parking:fewest',
  ];
  for (const k of want) assert.ok(kinds.has(k), `missing ${k}`);
});

test('stacks use both the tube and the pipe; layers use both shapes and sticks', () => {
  const containers = new Set(), pieces = new Set();
  for (let level = 2; level <= 7; level++) {
    for (let i = 0; i < 60; i++) {
      const s = byId.stacks.generate(makeRng(level * 31 + i), level).meta;
      if (s.container) containers.add(s.container);
      const l = byId.layer_order.generate(makeRng(level * 37 + i), level).meta;
      pieces.add(l.pieces[0].kind === 'stick' ? 'stick' : 'shape');
    }
  }
  assert.deepEqual([...containers].sort(), ['queue', 'stack']);
  assert.deepEqual([...pieces].sort(), ['shape', 'stick']);
});

test('enough options: at least 3 at levels 1 to 5 and at least 4 from level 6', () => {
  for (const type of types) {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 150; i++) {
        const p = type.generate(makeRng(level * 4441 + i), level);
        const want = level >= 6 ? 4 : 3;
        assert.ok(p.options.length >= want, `${type.id} level ${level} seed ${i}: ${p.options.length} options`);
      }
    }
  }
});

test('sorted number options: the answer takes every place in the row', () => {
  // The answer's place among sorted number options must not be predictable (never or always at an end).
  for (const type of types) {
    for (const level of [3, 5, 7, 10]) {
      const ranks = new Map();
      for (let i = 0; i < 300; i++) {
        const p = type.generate(makeRng(level * 6007 + i), level);
        const nums = p.options.map((o) => /^<span class="pz-num">(\d+)<\/span>$/.exec(o.html)).map((m) => (m ? Number(m[1]) : null));
        if (nums.some((v) => v === null)) continue;
        const sorted = nums.every((v, k) => k === 0 || nums[k - 1] < v);
        if (!sorted) continue;
        const key = `${nums.length}:${p.answer}`;
        ranks.set(key, (ranks.get(key) || 0) + 1);
      }
      const byN = new Map();
      for (const [key, c] of ranks) {
        const n = Number(key.split(':')[0]);
        byN.set(n, (byN.get(n) || 0) + c);
      }
      for (const [n, total] of byN) {
        if (total < 100) continue;
        for (let r = 0; r < n; r++) {
          const c = ranks.get(`${n}:${r}`) || 0;
          assert.ok(c / total >= 0.05, `${type.id} level ${level}: with ${n} sorted options the answer is in place ${r + 1} in only ${c} of ${total}`);
        }
      }
    }
  }
});

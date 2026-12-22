// Tests for computing_steps.js (machines, turtle, flow charts, counting out, shell game, paint bucket,
// secret codes, binary cards, lights and switches). Each check re-runs the rule with a simulator written
// here, apart from the generator, and proves that exactly one option is right.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread, fastEnough } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/computing_steps.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const k = (v) => JSON.stringify(v);
const AL = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

/** Exactly one value satisfies `isRight`, and it is the one at the answer index. */
function onlyAnswer(p, isRight, what) {
  const hits = p.meta.values.map((v, i) => (isRight(v) ? i : -1)).filter((i) => i >= 0);
  assert.deepEqual(hits, [p.answer], `${what}: right options ${hits}, answer ${p.answer}`);
}

/** Every puzzle type at high seeds too (300 per level from 1e6). */
function highSweep(type, check) {
  for (let level = 1; level <= 10; level++) {
    for (let i = 0; i < 300; i++) {
      const seed = 1e6 + level * 1009 + i;
      const p = type.generate(makeRng(seed), level);
      assert.deepEqual(problems(p), [], `${type.id} L${level} seed ${seed}`);
      check(p, level, seed);
    }
  }
}

// ---------------------------------------------------------------- machines
function machine(m, row) {
  const out = [];
  if (m.t === 'reverse') return [...row].reverse();
  if (m.t === 'rotate') return [...row.slice(1), row[0]];
  row.forEach((it, i) => {
    const c = { ...it };
    if (m.t === 'paint') c.c = m.c;
    if (m.t === 'stamp') c.s = m.s;
    if (m.t === 'grow') c.b = true;
    if (m.t === 'shrink') c.b = false;
    if (m.t === 'recolor' && c.c === m.from) c.c = m.to;
    if (m.t === 'reshape' && c.s === m.from) c.s = m.to;
    if (m.t === 'drop' && c.c === m.c) return;
    if (m.t === 'dropShape' && c.s === m.s) return;
    if (m.t === 'drop2' && i % 2 === 1) return;
    out.push(c);
  });
  return out;
}
const runAll = (ms, row) => ms.reduce((r, m) => machine(m, r), row);
function checkMachines(p) {
  const m = p.meta;
  if (m.mode === 'missing') {
    onlyAnswer(p, (cand) => k(runAll(m.machines.map((x, j) => (j === m.missingAt ? cand : x)), m.input)) === k(m.output), 'machines missing');
    assert.equal(k(runAll(m.machines, m.input)), k(m.output));
  } else {
    const out = runAll(m.machines, m.input);
    onlyAnswer(p, (v) => k(v) === k(out), 'machines');
  }
}

// ---------------------------------------------------------------- turtle
function turtle(prog) {
  let x = 0, y = 0, h = 0, step = 1;
  const segs = new Set();
  const R = (n) => Math.round(n * 1000) / 1000 + 0;
  const go = (dx, dy, n) => {
    for (let i = 0; i < n; i++) {
      const a = `${R(x)},${R(y)}`;
      x = R(x + dx);
      y = R(y + dy);
      const b = `${x},${y}`;
      segs.add(a < b ? a + b : b + a);
    }
  };
  const run = (list) => {
    for (const c of list) {
      if (c.t === 'go') go([0, 1, 0, -1][c.d], [-1, 0, 1, 0][c.d], c.n);
      else if (c.t === 'fd' || c.t === 'fdv') go(Math.sin((h * Math.PI) / 180), -Math.cos((h * Math.PI) / 180), c.t === 'fd' ? c.n : step);
      else if (c.t === 'rt') h += c.a;
      else if (c.t === 'lt') h -= c.a;
      else if (c.t === 'set') step = c.v;
      else if (c.t === 'inc') step += c.k;
      else if (c.t === 'rep') for (let i = 0; i < c.n; i++) run(c.body);
    }
  };
  run(prog);
  return [...segs].sort().join(' ');
}
function checkTurtle(p) {
  const truth = turtle(p.meta.prog);
  onlyAnswer(p, (prog) => turtle(prog) === truth, 'turtle');
}

// ---------------------------------------------------------------- flow charts
function sortInto(node, it) {
  while (!node.leaf) {
    const q = node.q;
    const yes = q.a === 'c' ? it.c === q.v : q.a === 's' ? it.s === q.v : it.b;
    node = yes ? node.yes : node.no;
  }
  return node.leaf;
}
const cond = (c, n) => ({ even: n % 2 === 0, gt: n > c.k, lt: n < c.k, eq: n === c.k })[c.t];
const op = (o, n) => ({ add: n + o.k, sub: n - o.k, mul: n * o.k, half: n / 2, mul1: o.k * n + 1 })[o.t];
function chart(ch, n) {
  if (!ch.loop) {
    n = op(cond(ch.c1, n) ? ch.y1 : ch.n1, n);
    return { out: op(cond(ch.c2, n) ? ch.y2 : ch.n2, n), steps: 2 };
  }
  for (let s = 1; s <= 14; s++) {
    n = op(cond(ch.c1, n) ? ch.y1 : ch.n1, n);
    if (!Number.isInteger(n) || n < 0 || n > 999) return null;
    if (cond(ch.c2, n)) return { out: n, steps: s };
  }
  return null;
}
function checkFlow(p) {
  const m = p.meta;
  if (m.mode === 'which_basket') onlyAnswer(p, (b) => b === sortInto(m.tree, m.item), 'flow basket');
  else if (m.mode === 'which_item') {
    const target = p.prompt.match(/basket ([A-Z])\?/)[1];
    onlyAnswer(p, (it) => sortInto(m.tree, it) === target, 'flow item');
  } else if (m.mode === 'count') {
    const target = p.prompt.match(/basket ([A-Z])\?/)[1];
    const n = m.row.filter((it) => sortInto(m.tree, it) === target).length;
    onlyAnswer(p, (v) => v === n, 'flow count');
  } else if (m.mode === 'number' || m.mode === 'loop_out') onlyAnswer(p, (v) => v === chart(m.chart, m.n0).out, 'flow number');
  else if (m.mode === 'loop_steps') onlyAnswer(p, (v) => v === chart(m.chart, m.n0).steps, 'flow steps');
  else onlyAnswer(p, (s) => fullRun(m.chart, s) === m.target, 'flow start');
}
/**
 * A loop chart run with no step cap: the number it stops at, or 'never' when n repeats. Runs that leave
 * 0..1e6 or stop being whole numbers fail the test, since they prove nothing either way.
 */
function fullRun(ch, n) {
  const seen = new Set([n]);
  for (;;) {
    n = op(cond(ch.c1, n) ? ch.y1 : ch.n1, n);
    assert.ok(Number.isInteger(n) && n >= 0 && n <= 1e6, `flow start: run not decided (n = ${n})`);
    if (cond(ch.c2, n)) return n;
    if (seen.has(n)) return 'never';
    seen.add(n);
  }
}

// ---------------------------------------------------------------- counting out
function josephus(n, step, start) {
  const ring = [...Array(n).keys()];
  const order = [];
  let i = start;
  while (ring.length) {
    i = (i + step - 1) % ring.length;
    order.push(ring.splice(i, 1)[0]);
  }
  return order;
}
function checkCounting(p) {
  const m = p.meta;
  const right = m.mode.startsWith('stop') ? (m.start + m.c - 1) % m.n : josephus(m.n, m.k, m.start)[m.ask];
  onlyAnswer(p, (l) => l === AL[right], 'counting');
}

// ---------------------------------------------------------------- shell game
function checkSwaps(p) {
  const m = p.meta;
  const cups = [...Array(m.n).keys()];
  for (let r = 0; r < m.reps; r++) for (const [a, b] of m.swaps) [cups[a], cups[b]] = [cups[b], cups[a]];
  const end = cups.indexOf(m.start);
  onlyAnswer(p, (l) => l === AL[end], 'swaps');
}

// ---------------------------------------------------------------- paint bucket
function flood(grid, w, cell, color) {
  const out = grid.slice();
  const old = grid[cell];
  if (old === color) return out;
  const stack = [cell];
  while (stack.length) {
    const i = stack.pop();
    if (out[i] !== old) continue;
    out[i] = color;
    const x = i % w;
    if (x > 0) stack.push(i - 1);
    if (x < w - 1) stack.push(i + 1);
    if (i >= w) stack.push(i - w);
    if (i + w < grid.length) stack.push(i + w);
  }
  return out;
}
function fewestPours(grid, w, colors) {
  let layer = [grid];
  const seen = new Set([k(grid)]);
  for (let d = 0; d < 25; d++) {
    if (layer.some((g) => g.every((c) => c === g[0]))) return d;
    const next = [];
    for (const g of layer) for (const c of colors) {
      const n = flood(g, w, 0, c);
      if (!seen.has(k(n))) (seen.add(k(n)), next.push(n));
    }
    layer = next;
  }
  return -1;
}
function checkFlood(p) {
  const m = p.meta;
  if (m.mode === 'picture') onlyAnswer(p, (g) => k(g) === k(flood(m.grid, m.w, m.cell, m.color)), 'flood picture');
  else if (m.mode === 'count') {
    const n = flood(m.grid, m.w, m.cell, m.color).filter((c, i) => c !== m.grid[i]).length;
    onlyAnswer(p, (v) => v === n, 'flood count');
  } else if (m.mode === 'two') {
    const g = flood(flood(m.grid, m.w, m.cell, m.color), m.w, m.cell2, m.color2);
    onlyAnswer(p, (v) => v === g.filter((c) => c === m.color2).length, 'flood two');
  } else onlyAnswer(p, (v) => v === fewestPours(m.grid, m.w, m.colors), 'flood-it');
}

// ---------------------------------------------------------------- codes
const shift = (w, f) => [...w].map((ch, i) => AL[(((AL.indexOf(ch) + f(i)) % 26) + 26) % 26]).join('');
function checkCodes(p) {
  const m = p.meta;
  if (m.mode === 'beads_decode' || m.mode === 'beads_encode') {
    const out = m.msg.map((s) => m.to[m.from.findIndex((f) => k(f) === k(s))]);
    onlyAnswer(p, (v) => k(v) === k(out), 'beads');
  } else if (m.mode === 'symbols_encode') onlyAnswer(p, (v) => k(v) === k([...m.word].map((l) => m.symOf[l])), 'symbols encode');
  else if (m.mode === 'symbols_decode') {
    const word = m.msg.map((s) => Object.keys(m.symOf).find((l) => k(m.symOf[l]) === k(s))).join('');
    onlyAnswer(p, (v) => v === word, 'symbols decode');
  } else if (m.mode === 'grid') {
    const code = [...m.word].map((l) => `${Math.floor(m.cells.indexOf(l) / m.size) + 1}${(m.cells.indexOf(l) % m.size) + 1}`).join(' ');
    onlyAnswer(p, (v) => v === code, 'grid code');
  } else if (m.mode === 'shift') onlyAnswer(p, (v) => v === shift(m.word, () => m.k), 'shift');
  else if (m.mode === 'growing') onlyAnswer(p, (v) => v === shift(m.word, (i) => i + 1), 'growing');
  else {
    let out = '';
    for (let c = 0; c < m.k; c++) for (let i = c; i < m.word.length; i += m.k) out += m.word[i];
    onlyAnswer(p, (v) => v === out, 'columns');
  }
}

// ---------------------------------------------------------------- binary
const num = (bits) => bits.reduce((v, b) => v * 2 + b, 0);
function runs(pic) {
  const out = [];
  let cur = 0, n = 0;
  for (const v of pic) {
    if (v === cur) n++;
    else {
      out.push(n);
      cur = v;
      n = 1;
    }
  }
  out.push(n);
  return out;
}
function checkBinary(p) {
  const m = p.meta;
  if (m.mode === 'count' || m.mode === 'read_lamps') onlyAnswer(p, (v) => v === num(m.bits), 'binary read');
  else if (m.mode === 'which_cards' || m.mode === 'which_lamps') onlyAnswer(p, (v) => num(v) === m.n, 'binary pick');
  else if (m.mode === 'parity') {
    const s = m.s;
    const fixed = (name) => {
      const g = m.shown.slice();
      g[(Number(name.slice(1)) - 1) * s + AL.indexOf(name[0])] ^= 1;
      for (let i = 0; i < s; i++) {
        let r = 0, c = 0;
        for (let j = 0; j < s; j++) (r ^= g[i * s + j]), (c ^= g[j * s + i]);
        if (r || c) return false;
      }
      return true;
    };
    onlyAnswer(p, fixed, 'parity');
  } else if (m.mode === 'rle_rows') onlyAnswer(p, (pic) => k([...Array(m.w)].map((_, y) => runs(pic.slice(y * m.w, y * m.w + m.w)))) === k(m.codeLines), 'rle rows');
  else onlyAnswer(p, (pic) => k(runs(pic)) === k(m.codeLines.flat()), 'rle all');
}

// ---------------------------------------------------------------- gates
const GF = { AND: (a, b) => a && b, OR: (a, b) => a || b, XOR: (a, b) => a !== b, NOT: (a) => !a, WIRE: (a) => a };
function circuit(c, inputs) {
  let v = inputs;
  for (const layer of c.layers) v = layer.map((g) => GF[g.op](v[g.ins[0]], v[g.ins[1]]));
  return c.lamps.map((i) => v[i]);
}
const allSettings = (m) => [...Array(2 ** m).keys()].map((n) => [...Array(m)].map((_, i) => !!((n >> (m - 1 - i)) & 1)));
function checkGates(p) {
  const m = p.meta;
  if (m.mode === 'kids') {
    const on = m.rows.map((r) => (r.kind === 'series' ? r.sw.every(Boolean) : r.kind === 'parallel' ? r.sw[0] || r.sw[1] : (r.sw[0] || r.sw[1]) && r.sw[2]));
    onlyAnswer(p, (l) => on[AL.indexOf(l)], 'kids circuit');
  } else if (m.mode === 'lamps') onlyAnswer(p, (v) => k(v) === k(circuit(m.circuit, m.states)), 'lamps');
  else if (m.mode === 'setting') onlyAnswer(p, (s) => circuit(m.circuit, s)[0], 'setting');
  else onlyAnswer(p, (v) => v === allSettings(m.circuit.m).filter((s) => circuit(m.circuit, s)[0]).length, 'count');
}

const CHECKS = {
  machine_pipeline: checkMachines,
  turtle_drawing: checkTurtle,
  flow_chart: checkFlow,
  counting_out: checkCounting,
  swap_tracing: checkSwaps,
  flood_fill: checkFlood,
  symbol_code: checkCodes,
  binary_pictures: checkBinary,
  logic_gates: checkGates,
};

test('every type is in the computing family and has a check', () => {
  assert.deepEqual(types.map((t) => t.id).sort(), Object.keys(CHECKS).sort());
  for (const t of types) assert.equal(t.family, 'computing');
});

for (const t of types) {
  test(`${t.id}: 200 per level, answers proved by an independent simulator`, () => sweep(t, { perLevel: 200, check: CHECKS[t.id] }));
  test(`${t.id}: high seeds`, () => highSweep(t, CHECKS[t.id]));
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position spreads`, () => {
    for (const level of [1, 5, 10]) answerSpread(t, level);
  });
  test(`${t.id}: puzzles at level 10 are fast`, () => fastEnough(t, { seed: 500, n: 100, budgetMs: 2500 }));
  test(`${t.id}: at least 3 options up to level 5 and 4 from level 6`, () => {
    for (let level = 1; level <= 10; level++) for (let i = 0; i < 60; i++) {
      const n = t.generate(makeRng(level * 4049 + i), level).options.length;
      assert.ok(n >= (level <= 5 ? 3 : 4), `${t.id} L${level} has ${n} options`);
    }
  });
}

// ---------------------------------------------------------------- no vote finds the answer
/** Is the answer the strict majority value at every part, over all options? */
function answerIsVote(values, answer, partsOf) {
  const ps = values.map(partsOf);
  const len = Math.max(...ps.map((p) => p.length));
  for (let i = 0; i < len; i++) {
    const counts = new Map();
    for (const p of ps) counts.set(k(p[i]), (counts.get(k(p[i])) || 0) + 1);
    const mine = k(ps[answer][i]);
    for (const [v, c] of counts) if (v !== mine && c >= counts.get(mine)) return false;
  }
  return true;
}
const flat = (prog) => prog.flatMap((c) => (c.body ? [k({ ...c, body: c.body.length }), ...flat(c.body)] : [k(c)]));
const VOTE = [
  ['turtle_drawing', [10], flat],
  ['flood_fill', [1, 2, 3], (g) => g],
  ['symbol_code', [1, 2, 3, 4, 5, 6], (v) => (typeof v !== 'string' ? v : v.includes(' ') ? v.split(' ') : [...v])],
];
for (const [id, levels, partsOf] of VOTE) {
  test(`${id}: a part-by-part vote over the options finds the answer in under half the puzzles`, () => {
    for (const level of levels) {
      let hits = 0;
      for (let i = 0; i < 200; i++) {
        const p = byId[id].generate(makeRng(level * 6007 + i), level);
        if (answerIsVote(p.meta.values, p.answer, partsOf)) hits++;
      }
      assert.ok(hits < 100, `${id} L${level}: the vote finds the answer in ${hits} of 200`);
    }
  });
}

test('turtle_drawing: every option has its own label', () => {
  for (let level = 1; level <= 10; level++) for (let i = 0; i < 100; i++) {
    const labels = byId.turtle_drawing.generate(makeRng(level * 337 + i), level).options.map((o) => o.label);
    assert.equal(new Set(labels).size, labels.length, `L${level}: ${labels.join(' | ')}`);
  }
});

test('user-facing text has no em dashes', () => {
  for (const t of types) for (let level = 1; level <= 10; level++) {
    const p = t.generate(makeRng(77 + level), level);
    const all = [p.prompt, p.hint, p.explanation, p.stem, ...p.options.map((o) => o.html + (o.label || ''))].join(' ');
    assert.ok(!all.includes('—'), `${t.id} L${level} has an em dash`);
  }
});

test('byId lookup works', () => assert.ok(byId.flow_chart));

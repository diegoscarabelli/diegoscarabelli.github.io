// Tests for patterns_more.js. Each check solves the puzzle again from its hidden `meta` with a solver written here.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/patterns_more.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const mod = (a, m) => ((a % m) + m) % m;

/** Answer guessable from the attribute-wise majority (I-RAVEN flaw), written independently. */
function majorityPicksAnswer(options, answer, attrs) {
  const winners = options.map((_, i) => i).filter((i) => attrs.every((a) => {
    const vals = options.map((o) => o[a]);
    if (new Set(vals).size < 2) return true;
    const count = (v) => vals.filter((x) => x === v).length;
    const best = Math.max(...vals.map(count));
    return count(options[i][a]) === best && vals.filter((v) => count(v) === best && v !== options[i][a]).length === 0;
  }));
  return winners.length === 1 && winners[0] === answer;
}

// ---- Letter series -------------------------------------------------------------------------

/** Signed step between letters, round the alphabet. */
const step = (a, b) => { const d = mod(b - a, 26); return d > 12 ? d - 26 : d; };

/** Does a letter sequence follow a simple letter rule? (Own list of rules.) */
function lettersFollowRule(s) {
  const d = s.slice(1).map((v, i) => step(s[i], v));
  const periodic = (p, min) => d.length >= min && d.every((x, i) => x === d[i % p]);
  if (periodic(1, 2) || periodic(2, 4) || periodic(3, 6)) return true;
  if (d.length >= 3 && d.every((x, i) => i < 2 || x - d[i - 1] === d[1] - d[0])) return true;
  if (s.length >= 6) {
    const sub = (k) => s.filter((_, i) => i % 2 === k);
    const even = (q) => q.slice(1).every((v, i) => step(q[i], v) === step(q[0], q[1]));
    if (even(sub(0)) && even(sub(1))) return true;
  }
  return false;
}

function numbersFollowRule(n, l) {
  const d = n.slice(1).map((v, i) => v - n[i]);
  if (d.length >= 2 && d.every((x) => x === d[0])) return true;
  if (d.length >= 4 && d.every((x, i) => x === d[i % 2])) return true;
  if (d.length >= 3 && d.every((x, i) => i < 2 || x - d[i - 1] === d[1] - d[0])) return true;
  if (n[0] > 0 && n.every((v, i) => i === 0 || v === n[i - 1] * (n[1] / n[0])) && Number.isInteger(n[1] / n[0]) && n[1] / n[0] > 1) return true;
  if (n.every((v, i) => v - l[i] === n[0] - l[0])) return true;
  if (n.every((v, i) => v + l[i] === n[0] + l[0])) return true;
  return false;
}

function checkLetter(p, level, seed) {
  const m = p.meta;
  const ans = m.options[m.answer];
  const truth = m.terms[m.t];
  assert.deepEqual(ans, truth, `seed ${seed}: answer is not the hidden term`);
  // The terms follow the stated rule.
  const L = m.terms.map((x) => x.l);
  const r = m.rule;
  L.forEach((v, i) => {
    let want;
    if (r.kind === 'inter') want = i % 2 === 0 ? r.a + (i / 2) * r.e1 : r.b + ((i - 1) / 2) * r.e2;
    else {
      want = r.a;
      for (let j = 0; j < i; j++) want += r.kind === 'step' ? r.d : r.kind === 'alt' ? r.ds[j % 2] : r.kind === 'p3' ? r.ds[j % 3] : r.d0 + r.e * j;
    }
    assert.equal(v, mod(want, 26), `seed ${seed}: term ${i} breaks the rule`);
  });
  // Exactly one letter (and number) fits some rule.
  const fitsL = [];
  for (let c = 0; c < 26; c++) if (lettersFollowRule(L.map((v, i) => (i === m.t ? c : v)))) fitsL.push(c);
  assert.deepEqual(fitsL, [truth.l], `seed ${seed} level ${level}: letters ${fitsL}`);
  if (m.nr) {
    const N = m.terms.map((x) => x.n);
    const fitsN = [];
    for (let c = 0; c <= 2 * Math.max(...N) + 40; c++) if (numbersFollowRule(N.map((v, i) => (i === m.t ? c : v)), L)) fitsN.push(c);
    assert.deepEqual(fitsN, [truth.n], `seed ${seed} level ${level}: numbers ${fitsN}`);
    assert.ok(!majorityPicksAnswer(m.options, m.answer, ['l', 'n']), `seed ${seed}: majority gives the answer away`);
  }
  const keys = m.options.map((o) => `${o.l}|${o.n}`);
  assert.equal(new Set(keys).size, keys.length);
  if (level <= 3) assert.ok(!m.wrapped && m.nr === null);
  if (level >= 9) assert.ok(m.nr || ['grow', 'inter'].includes(r.kind));
}

// ---- Number analogies ----------------------------------------------------------------------

const ruleValue = (r, x) => {
  const p = r.p;
  switch (r.fam) {
    case 'add': return x + p.k;
    case 'mul': return x * p.k;
    case 'div': return x / p.k;
    case 'aff': return p.a * x + p.b;
    case 'divadd': return x / p.a + p.b;
    case 'subfrom': return p.k - x;
    case 'sq': return x * x;
    case 'sqb': return x * x + p.b;
    case 'xnext': return x * (x + 1);
    case 'xprev': return x * (x - 1);
    case 'tri': return (x * (x + 1)) / 2;
    default: throw new Error(r.fam);
  }
};
const COMPLEXITY = { add: 1, mul: 1, div: 1, aff: 2, divadd: 2, subfrom: 2, sq: 2, sqb: 3, xnext: 3, xprev: 3, tri: 3 };

/** Every competitor rule (brute force over parameters) up to a complexity, as functions. */
function competitors(maxC, ex) {
  const out = [];
  const [x0, y0] = ex[0];
  out.push({ c: 1, f: (x) => x + (y0 - x0) });
  for (let k = 2; k <= 12; k++) out.push({ c: 1, f: (x) => x * k }, { c: 1, f: (x) => (x % k === 0 ? x / k : null) });
  for (let a = -12; a <= 12; a++) {
    if (a === 0 || a === 1) continue;
    out.push({ c: 2, f: (x) => a * x + (y0 - a * x0) });
    if (a >= 2 && x0 % a === 0) out.push({ c: 2, f: (x) => (x % a === 0 ? x / a + (y0 - x0 / a) : null) });
  }
  out.push({ c: 2, f: (x) => x0 + y0 - x }, { c: 2, f: (x) => x * x });
  out.push({ c: 3, f: (x) => x * x + (y0 - x0 * x0) }, { c: 3, f: (x) => x * (x + 1) }, { c: 3, f: (x) => x * (x - 1) }, { c: 3, f: (x) => (x * (x + 1)) / 2 });
  return out.filter((r) => r.c <= maxC);
}

function checkAnalogy(p, level, seed) {
  const m = p.meta;
  for (const [x, y] of m.examples) assert.equal(ruleValue(m.rule, x), y, `seed ${seed}: example breaks the rule`);
  const ans = ruleValue(m.rule, m.x);
  assert.equal(m.options[m.answer], ans);
  const maxC = m.examples.length === 3 ? 3 : Math.max(COMPLEXITY[m.rule.fam], level >= 6 ? 2 : 1);
  for (const r of competitors(maxC, m.examples)) {
    if (!m.examples.every(([x, y]) => r.f(x) === y)) continue;
    const v = r.f(m.x);
    if (v !== null) assert.equal(v, ans, `seed ${seed} level ${level}: another rule gives ${v}`);
  }
  assert.equal(new Set(m.options).size, m.options.length);
  assert.ok(m.options.every((v) => Number.isInteger(v) && v >= 0));
  if (level <= 2) assert.ok(m.dots && m.options.every((v) => v >= 1 && v <= 10));
  if (level >= 8) assert.ok(COMPLEXITY[m.rule.fam] >= 2);
}

// ---- Shifting grid -------------------------------------------------------------------------

function checkCyclic(p, level, seed) {
  const m = p.meta;
  const { n, cells, hole } = m;
  const [hr, hc] = hole;
  const ans = m.options[m.answer];
  for (const a of ['shape', 'color', 'count', 'fill']) {
    const preds = new Set();
    for (let s = 0; s < n; s++) {
      // Every row is the row above moved s places right.
      let ok = true;
      for (let r = 1; r < n && ok; r++) {
        for (let c = 0; c < n; c++) {
          const here = r === hr && c === hc ? null : cells[r][c][a];
          const src = r - 1 === hr && mod(c - s, n) === hc ? null : cells[r - 1][mod(c - s, n)][a];
          if (here !== null && src !== null && here !== src) ok = false;
        }
      }
      if (!ok) continue;
      // Follow the chain from the row above (or below) to fill the hole.
      preds.add(hr > 0 ? cells[hr - 1][mod(hc - s, n)][a] : cells[hr + 1][mod(hc + s, n)][a]);
    }
    assert.deepEqual([...preds], [ans[a]], `seed ${seed} level ${level}: ${a} predictions ${[...preds]}`);
  }
  // Each row holds n different figures.
  for (const row of cells) assert.equal(new Set(row.map((f) => JSON.stringify(f))).size, n);
  const keys = m.options.map((f) => JSON.stringify(f));
  assert.equal(new Set(keys).size, keys.length);
  if (m.vary.length > 1 && !(level <= 3 || level === 6)) assert.ok(!majorityPicksAnswer(m.options, m.answer, m.vary), `seed ${seed}: majority gives the answer away`);
  assert.equal(n, [1, 2, 3, 4, 5, 7, 9].includes(level) ? 3 : 4);
}

// ---- Complete the set ----------------------------------------------------------------------

const FEATS = ['count', 'shape', 'color', 'fill'];
const makesSet = (a, b, c) => FEATS.every((k) => new Set([a[k], b[k], c[k]]).size !== 2);

function checkSet(p, level, seed) {
  const m = p.meta;
  const cards = m.options;
  assert.equal(new Set(cards.map((c) => JSON.stringify(c))).size, cards.length);
  if (m.mode === 'complete') {
    const [a, b] = m.given;
    const good = cards.map((c, i) => (makesSet(a, b, c) ? i : -1)).filter((i) => i >= 0);
    assert.deepEqual(good, [m.answer], `seed ${seed}: ${good.length} cards complete the set`);
    assert.ok(!majorityPicksAnswer(cards, m.answer, m.feats), `seed ${seed}: majority gives the answer away`);
  } else {
    const lonely = cards.map((c, i) => {
      for (let j = 0; j < cards.length; j++) for (let k = j + 1; k < cards.length; k++) if (j !== i && k !== i && makesSet(c, cards[j], cards[k])) return false;
      return true;
    });
    assert.deepEqual(lonely.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [m.answer], `seed ${seed}: lonely cards`);
  }
  // Features not in play never change.
  for (const k of FEATS.filter((f) => !m.feats.includes(f))) assert.equal(new Set([...cards, ...m.given].map((c) => c[k])).size, 1);
  if (level <= 2) assert.equal(m.feats.length, 2);
  if (level >= 6) assert.equal(m.feats.length + (level === 7 ? 1 : 0), 4);
}

// ---- Rule machines -------------------------------------------------------------------------

/** All chains reachable from start, one bead at a time, never longer than maxLen (depth-first, own code). */
function reach(start, rules, maxLen) {
  const seen = new Set();
  const stack = [start.join(' ')];
  while (stack.length) {
    const s = stack.pop();
    if (seen.has(s)) continue;
    seen.add(s);
    const beads = s.split(' ');
    beads.forEach((b, i) => {
      for (const r of rules) {
        if (r.from !== b) continue;
        const t = [...beads.slice(0, i), ...r.to, ...beads.slice(i + 1)];
        if (t.length <= maxLen) stack.push(t.join(' '));
      }
    });
  }
  return seen;
}

function checkRewrite(p, level, seed) {
  const m = p.meta;
  const keys = m.options.map((c) => c.join(' '));
  assert.equal(new Set(keys).size, keys.length);
  if (m.mode === 'grow') {
    let chain = m.start;
    for (let i = 0; i < m.steps; i++) {
      const next = [];
      for (const b of chain) next.push(...(m.rules[b] || [b]));
      chain = next;
    }
    const good = keys.map((k, i) => (k === chain.join(' ') ? i : -1)).filter((i) => i >= 0);
    assert.deepEqual(good, [m.answer], `seed ${seed}: grow answer`);
    assert.ok(level <= 5);
  } else {
    assert.ok(m.rules.every((r) => r.to.length >= 1));
    const maxLen = Math.max(...m.options.map((c) => c.length));
    const all = reach(m.start, m.rules, maxLen);
    const made = keys.map((k) => all.has(k));
    const want = m.ask === 'can' ? true : false;
    const hits = made.map((x, i) => (x === want ? i : -1)).filter((i) => i >= 0);
    assert.deepEqual(hits, [m.answer], `seed ${seed} level ${level}: ${m.ask} options ${made}`);
    // The explanation's path is a real derivation.
    for (let i = 1; i < m.path.length; i++) {
      const a = m.path[i - 1], b = m.path[i];
      const ok = a.some((bead, j) => m.rules.some((r) => r.from === bead && [...a.slice(0, j), ...r.to, ...a.slice(j + 1)].join(' ') === b.join(' ')));
      assert.ok(ok, `seed ${seed}: bad path step`);
    }
    assert.ok(level >= 6);
  }
}

// ---- One change at a time ------------------------------------------------------------------

const diffCount = (a, b) => ['color', 'eyes', 'mouth', 'hat'].filter((k) => a[k] !== b[k]).length;
const faceId = (f) => JSON.stringify(['color', 'eyes', 'mouth', 'hat'].map((k) => f[k]));
function chainOk(row, noRepeat) {
  for (let i = 1; i < row.length; i++) if (diffCount(row[i - 1], row[i]) !== 1) return false;
  return !noRepeat || new Set(row.map(faceId)).size === row.length;
}

function checkGray(p, level, seed) {
  const m = p.meta;
  let good;
  if (m.mode === 'next') good = m.options.map((f, i) => (chainOk([...m.row, f], m.noRepeat) ? i : -1));
  else if (m.mode === 'gap') good = m.options.map((f, i) => (chainOk(m.row.map((x, j) => (j === m.t ? f : x)), m.noRepeat) ? i : -1));
  else {
    assert.ok(!chainOk(m.row, m.noRepeat));
    good = m.row.map((_, i) => (chainOk(m.row.filter((__, j) => j !== i), m.noRepeat) ? i : -1));
    assert.deepEqual(m.options, m.row);
  }
  good = good.filter((i) => i >= 0);
  assert.deepEqual(good, [m.answer], `seed ${seed} level ${level} (${m.mode}): good ${good}`);
  if (m.mode !== 'remove') assert.ok(chainOk(m.row.filter(Boolean), m.noRepeat) || m.mode === 'gap');
  assert.equal(new Set(m.options.map(faceId)).size, m.options.length);
  if (level >= 5) assert.ok(m.noRepeat);
  // The prompt states the no-repeat rule exactly when it is in force.
  assert.equal(/no face comes back/.test(p.prompt), m.noRepeat);
}

// ---- Tests ---------------------------------------------------------------------------------

const checks = { letter_series: checkLetter, number_analogies: checkAnalogy, cyclic_grid: checkCyclic, set_cards: checkSet, rewrite_rules: checkRewrite, gray_steps: checkGray };

for (const type of types) {
  test(`${type.id}: 200 valid puzzles per level, each solved independently`, () => {
    sweep(type, { perLevel: 200, check: checks[type.id] });
  });
  test(`${type.id}: high seeds (from 1e6, 300 per level)`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 300; i++) {
        const seed = 1e6 + level * 7919 + i * 13;
        const p = type.generate(makeRng(seed), level);
        assert.deepEqual(problems(p), [], `${type.id} level ${level} seed ${seed}`);
        checks[type.id](p, level, seed);
      }
    }
  });
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position varies`, () => {
    for (const level of [1, 5, 10]) answerSpread(type, level);
  });
  test(`${type.id}: 200 puzzles at level 10 in well under 2 s`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) type.generate(makeRng(900 + i), 10);
    assert.ok(performance.now() - t0 < 1000);
  });
  test(`${type.id}: plain text: no em dashes, screen-reader labels on every option`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 30; i++) {
        const p = type.generate(makeRng(level * 31 + i), level);
        for (const s of [p.prompt, p.hint, p.explanation, ...p.options.map((o) => o.label)]) {
          assert.ok(!/\u2014|--/.test(s), s);
          assert.ok(!/\b1 (dots|shapes|letters|circles|squares|triangles|stars|hearts|diamonds)\b/.test(s), `bad plural: ${s}`);
        }
        assert.ok(p.options.every((o) => o.label && o.label.startsWith('Answer ')));
      }
    }
  });
}

test('the I-RAVEN check catches a one-attribute-off option set', () => {
  const opts = [{ a: 1, b: 1 }, { a: 2, b: 1 }, { a: 1, b: 2 }, { a: 3, b: 1 }];
  assert.ok(majorityPicksAnswer(opts, 0, ['a', 'b']));
  assert.ok(!majorityPicksAnswer([{ a: 1, b: 1 }, { a: 2, b: 1 }, { a: 2, b: 2 }, { a: 1, b: 3 }], 0, ['a', 'b']));
});

test('types have their families and do not reuse the first 24 ids', () => {
  assert.deepEqual(types.map((t) => [t.id, t.family]), [
    ['letter_series', 'patterns'], ['number_analogies', 'grids'], ['cyclic_grid', 'grids'],
    ['set_cards', 'oddone'], ['rewrite_rules', 'patterns'], ['gray_steps', 'patterns'],
  ]);
  const first = ['turned_shapes', 'mirror_images', 'paper_folding', 'cube_nets', 'shadows', 'two_pieces', 'color_patterns', 'number_series',
    'picture_series', 'picture_grids', 'number_grids', 'analogies', 'odd_one_out', 'groups_and_rules', 'shape_equations', 'balance_scales',
    'counting', 'dice', 'mazes', 'robot_programs', 'shortest_route', 'positions_and_clues', 'mini_sudoku', 'logic_grids'];
  for (const t of types) assert.ok(byId[t.id] && !first.includes(t.id) && t.name);
});

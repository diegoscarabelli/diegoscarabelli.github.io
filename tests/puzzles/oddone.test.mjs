// Tests for the "odd one out" family. Run: node --test tests/puzzles/oddone.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import types, { buildOddOne, buildGroup, _internal } from '../../static/posts/puzzles/app/js/families/oddone.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));

// ---- Independent property readers (do not reuse the generator's code) ----

const norm = (cs) => {
  const mx = Math.min(...cs.map((c) => c[0]));
  const my = Math.min(...cs.map((c) => c[1]));
  return cs.map(([x, y]) => `${x - mx},${y - my}`).sort().join(' ');
};
const same = (a, b) => norm(a) === norm(b);
const rot90 = (cs) => cs.map(([x, y]) => [y, -x]);
const mirrors = [(c) => [-c[0], c[1]], (c) => [c[0], -c[1]], (c) => [c[1], c[0]], (c) => [-c[1], -c[0]]];
const foldable = (cs) => mirrors.some((m) => same(cs, cs.map(m)));
const turnable = (cs) => same(cs, rot90(cs)) || same(cs, rot90(rot90(cs)));
const rotationsOf = (cs) => {
  const out = [cs];
  for (let i = 0; i < 3; i++) out.push(rot90(out[out.length - 1]));
  return out;
};
const freeKey = (cs) => {
  const all = [...rotationsOf(cs), ...rotationsOf(cs.map(([x, y]) => [-x, y]))].map(norm);
  return all.sort()[0];
};
const SIDES = { triangle: 3, square: 4, pentagon: 5, hexagon: 6 };

const READERS = {
  single: (f) => ({ kind: f.kind, color: f.color, fill: f.fill, size: f.size, count: f.count, dir: f.dir }),
  nest: (f) => ({ outer: f.outer, inner: f.inner, oc: f.oc, ic: f.ic, match: f.outer === f.inner, colorMatch: f.oc === f.ic }),
  polydots: (f) => ({ sides: SIDES[f.kind], dots: f.dots, color: f.color, eq: f.dots === SIDES[f.kind], diff: f.dots - SIDES[f.kind], even: f.dots % 2 }),
  fold: (f) => ({ fold: foldable(f.cells), turn: turnable(f.cells), n: f.cells.length, color: f.color, piece: freeKey(f.cells) }),
  pair: (f) => {
    const r = rotationsOf(f.left).findIndex((o) => same(o, f.right));
    return { turned: r > 0, quarter: r, color: f.color, piece: freeKey(f.left), n: f.left.length };
  },
};

/** Every property that splits the pictures 1 against the rest, mapped to the lone picture. */
function lonePictures(template, figs) {
  const rows = figs.map(READERS[template]);
  const hits = [];
  for (const prop of Object.keys(rows[0])) {
    const vals = rows.map((r) => JSON.stringify(r[prop]));
    for (let i = 0; i < vals.length; i++) {
      const rest = vals.filter((_, j) => j !== i);
      if (vals[i] !== rest[0] && rest.every((v) => v === rest[0])) hits.push([prop, i]);
    }
  }
  return hits;
}

/** Options consistent with every property all three examples share. */
function fittingOptions(template, examples, options) {
  const ex = examples.map(READERS[template]);
  const common = Object.keys(ex[0]).filter((p) => ex.every((r) => JSON.stringify(r[p]) === JSON.stringify(ex[0][p])));
  return options
    .map((f, i) => [READERS[template](f), i])
    .filter(([r]) => common.every((p) => JSON.stringify(r[p]) === JSON.stringify(ex[0][p])))
    .map(([, i]) => i);
}

// ---- Tests ----

test('piece pools are sound', () => {
  assert.ok(_internal.SYM_PIECES.length >= 10);
  assert.ok(_internal.ASYM_PIECES.length >= 10);
  for (const p of _internal.SYM_PIECES) assert.ok(foldable(p));
  for (const p of _internal.ASYM_PIECES) assert.ok(!foldable(p) && !turnable(p));
});

test('odd_one_out: valid at every level, exactly one lone picture', () => {
  sweep(byId.odd_one_out, {
    perLevel: 200,
    check(p, level, seed) {
      const { figs, template, puzzle } = buildOddOne(makeRng(seed), level);
      assert.deepEqual(puzzle, p);
      const hits = lonePictures(template, figs);
      assert.ok(hits.length > 0, `level ${level} seed ${seed}: no rule singles out a picture`);
      for (const [prop, i] of hits) assert.equal(i, p.answer, `level ${level} seed ${seed}: ${prop} singles out picture ${i}, answer is ${p.answer}`);
      if (level >= 2) {
        const props = new Set(hits.map(([prop]) => prop));
        // Only the rule (and, for the dots template, its yes/no form) may single out the answer.
        assert.ok(props.size === 1 || (template === 'polydots' && [...props].every((x) => x === 'eq' || x === 'diff')) || (template === 'pair' && [...props].every((x) => x === 'turned' || x === 'quarter')),
          `level ${level} seed ${seed}: several clues single out the answer (${[...props]})`);
      }
      const n = p.options.length;
      assert.ok(n >= 4 && n <= 6);
      if (level <= 3) assert.equal(n, 4);
    },
  });
});

test('groups_and_rules: valid at every level, exactly one option fits', () => {
  sweep(byId.groups_and_rules, {
    perLevel: 200,
    check(p, level, seed) {
      const { examples, figs, template, puzzle } = buildGroup(makeRng(seed), level);
      assert.deepEqual(puzzle, p);
      assert.deepEqual(fittingOptions(template, examples, figs), [p.answer], `level ${level} seed ${seed}`);
      assert.ok(p.stem.startsWith('<svg'));
      assert.ok(p.options.length >= 3 && p.options.length <= 5);
    },
  });
});

for (const t of types) {
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position spread`, () => answerSpread(t));
  test(`${t.id}: every level uses its relation templates`, () => {
    const seen = new Set();
    const build = t.id === 'odd_one_out' ? buildOddOne : buildGroup;
    for (let i = 0; i < 200; i++) seen.add(build(makeRng(900 + i), 9).template);
    for (const tpl of ['nest', 'polydots', 'fold', 'pair']) assert.ok(seen.has(tpl), `${t.id} level 9 never uses ${tpl}`);
  });
  test(`${t.id}: 200 puzzles at level 10 well under 2 s`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(31337 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 1500, `${ms.toFixed(0)} ms`);
  });
  test(`${t.id}: no em dashes in text`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 30; i++) {
        const p = t.generate(makeRng(level * 7 + i), level);
        for (const s of [p.prompt, p.hint, p.explanation]) assert.ok(!/\u2014|--/.test(s), s);
      }
    }
  });
}

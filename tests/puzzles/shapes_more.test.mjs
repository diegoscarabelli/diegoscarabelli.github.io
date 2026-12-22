// Tests for the second "Shapes in space" file (overlay, fold and cut, same cube, block buildings,
// turned blocks, missing piece, fill the shape). Each check re-solves the puzzle from its model (meta)
// with solvers written here, separately from the generator, and proves exactly one option is right.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/shapes_more.js';

function exactlyAnswer(p, isRight, what) {
  const right = p.options.map((_, i) => isRight(i));
  assert.equal(right.filter(Boolean).length, 1, `${what}: ${right.filter(Boolean).length} options are right`);
  assert.ok(right[p.answer], `${what}: the marked answer is not the right one`);
}
const sorted = (arr) => arr.slice().sort().join(' ');

// ---- overlay: move each card by its own transform, then stack ----
function overlayResult({ mode, n, layers, tfs }) {
  const m = mode === 'lines' ? 2 : n - 1;
  const move = (tf, [x, y]) => (tf === 'cw' ? [m - y, x] : tf === 'ccw' ? [y, m - x] : tf === 'half' ? [m - x, m - y] : tf === 'flip' ? [m - x, y] : [x, y]);
  const placed = layers.map((L, i) => {
    if (mode === 'slots') return L.map((it) => `${move(tfs[i], it.s).join(',')}:${it.k}:${it.c}`);
    if (mode === 'cells') return L.map((c) => move(tfs[i], c.split(',').map(Number)).join(','));
    return L.map((seg) => seg.split('-').map((q) => move(tfs[i], q.split(',').map(Number)).join(',')).sort().join('-'));
  });
  if (mode !== 'cells') return sorted([...new Set(placed.flat())]);
  const odd = new Map();
  for (const L of placed) for (const c of L) odd.set(c, !odd.get(c));
  return sorted([...odd].filter(([, v]) => v).map(([c]) => c));
}
const ovOptionKey = (mode, L) => sorted(mode === 'slots' ? L.map((it) => `${it.s.join(',')}:${it.k}:${it.c}`) : L);

// ---- fold and cut: mirror the cut across each fold, last fold first ----
function unfoldCut({ folds, cut }) {
  let cs = new Set(cut.map((c) => c.join(',')));
  for (const f of folds.slice().reverse()) {
    for (const key of [...cs]) {
      const [x, y] = key.split(',').map(Number);
      cs.add((f.axis === 'V' ? [2 * f.at - 1 - x, y] : [x, 2 * f.at - 1 - y]).join(','));
    }
  }
  return sorted([...cs]);
}

// ---- cubes: the 24 turns as signed permutation matrices with determinant 1 ----
const TURNS = (() => {
  const out = [];
  for (const p of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]) for (const sx of [1, -1]) for (const sy of [1, -1]) for (const sz of [1, -1]) {
    const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    M[0][p[0]] = sx; M[1][p[1]] = sy; M[2][p[2]] = sz;
    const det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
    if (det === 1) out.push(M);
  }
  return out;
})();
const app = (M, v) => M.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const SHOWN = [[0, 0, 1], [0, -1, 0], [1, 0, 0]];
const fkey = (f) => `${f.color}:${f.mark || ''}:${f.p ? f.p.join(',') : ''}`;
function cubeViews(cube) {
  return TURNS.map((M) => {
    const t = cube.map((f) => ({ ...f, n: app(M, f.n), p: f.p && app(M, f.p) }));
    return SHOWN.map((n) => fkey(t.find((f) => f.n.join() === n.join()))).join('|');
  });
}

// ---- blocks: towers, views and which cubes show ----
function towerCubes(b) {
  const out = [];
  for (let x = 0; x < b.w; x++) for (let y = 0; y < b.d; y++) for (let z = 0; z < b.h[x][y]; z++) out.push([x, y, z, b.c[x][y]]);
  return out;
}
/** A flat view, as the column heights (and colors) a viewer sees from one side. */
function flatView(b, kind) {
  const { w, d, h, c } = b;
  if (kind === 'top') { const rows = []; for (let y = d - 1; y >= 0; y--) rows.push([...Array(w)].map((_, x) => (h[x][y] ? c[x][y] : null))); return JSON.stringify(rows); }
  const cols = [];
  if (kind === 'front') for (let x = 0; x < w; x++) { const col = []; for (let z = 0; ; z++) { let y = 0; while (y < d && h[x][y] <= z) y++; if (y === d) break; col.push(c[x][y]); } cols.push(col); }
  if (kind === 'right') for (let y = 0; y < d; y++) { const col = []; for (let z = 0; ; z++) { let x = w - 1; while (x >= 0 && h[x][y] <= z) x--; if (x < 0) break; col.push(c[x][y]); } cols.push(col); }
  return JSON.stringify(cols);
}
/** Cubes that show: some point on a visible face has a clear line toward the viewer (direction 1, -1, 1). */
function visibleCount(cubes) {
  const set = new Set(cubes.map((q) => q.slice(0, 3).join(',')));
  const inside = (p) => set.has(p.map(Math.floor).join(','));
  let seen = 0;
  for (const [x, y, z] of cubes) {
    const pts = [];
    for (const a of [0.2, 0.5, 0.8]) for (const b of [0.2, 0.5, 0.8]) pts.push([x + a, y + b, z + 1.001], [x + a, y - 0.001, z + b], [x + 1.001, y + a, z + b]);
    const clear = pts.some((p) => { for (let t = 0.05; t < 30; t += 0.05) if (inside([p[0] + t, p[1] - t, p[2] + t])) return false; return true; });
    if (clear) seen++;
  }
  return seen;
}

// ---- figures of cubes: canonical form over the 24 turns ----
const figCanon = (f) => {
  const keys = TURNS.map((M) => {
    const g = f.map((q) => [...app(M, q.slice(0, 3)), q[3]]);
    const m = [0, 1, 2].map((i) => Math.min(...g.map((q) => q[i])));
    return g.map((q) => [q[0] - m[0], q[1] - m[1], q[2] - m[2], q[3]].join(',')).sort().join(';');
  });
  return keys.sort()[0];
};

// ---- missing piece: rebuild the gap from the rule ----
const TURNK = { t0: 't1', t1: 't2', t2: 't3', t3: 't0' }, FLIPK = { t0: 't1', t1: 't0', t2: 't3', t3: 't2' }, VFLIPK = { t0: 't3', t3: 't0', t1: 't2', t2: 't1' };
const mapK = (v, m) => { const [c, k] = v.split(':'); return `${c}:${m[k] || k}`; };
function fillGap({ rule, grid, hole }) {
  const H = grid.length, W = grid[0].length;
  const out = [];
  for (let y = hole.y; y < hole.y + hole.k; y++) {
    const row = [];
    for (let x = hole.x; x < hole.x + hole.k; x++) {
      let vals = [];
      if (rule.kind === 'period' || rule.kind === 'layers') {
        const per = rule.kind === 'period' ? [rule.p] : [rule.a, rule.b];
        const parts = per.map(([px, py]) => {
          const seen = new Set();
          for (let yy = 0; yy < H; yy++) for (let xx = 0; xx < W; xx++) if (grid[yy][xx] && (xx - x) % px === 0 && (yy - y) % py === 0) seen.add(grid[yy][xx]);
          return [...seen];
        });
        if (rule.kind === 'period') vals = parts[0];
        else {
          const colors = new Set(parts[0].map((v) => v.split(':')[0]));
          const kinds = new Set(parts[1].map((v) => v.split(':')[1]));
          assert.equal(colors.size, 1, 'the color layer is not consistent');
          assert.equal(kinds.size, 1, 'the dot layer is not consistent');
          vals = [`${[...colors][0]}:${[...kinds][0]}`];
        }
      } else if (rule.kind === 'mirror') {
        const imgs = [[W - 1 - x, y, [FLIPK]]];
        if (rule.axes === 'vh') imgs.push([x, H - 1 - y, [VFLIPK]], [W - 1 - x, H - 1 - y, [FLIPK, VFLIPK]]);
        vals = [...new Set(imgs.filter(([a, b]) => grid[b][a]).map(([a, b, ms]) => ms.reduce((v, m) => mapK(v, m), grid[b][a])))];
      } else {
        // Quarter turns: cell (x, y) turned clockwise about the center lands on (W - 1 - y, x), its picture turned once.
        let px = x, py = y;
        const seen = new Set();
        for (let r = 1; r <= 3; r++) {
          [px, py] = [W - 1 - py, px];
          // The cell at (px, py) is the gap cell turned r times; turn it back by 4 - r more turns.
          if (grid[py][px]) { let v = grid[py][px]; for (let i = 0; i < 4 - r; i++) v = mapK(v, TURNK); seen.add(v); }
        }
        vals = [...seen];
      }
      assert.equal(vals.length, 1, `gap cell ${x},${y} is not fixed by the rule (${vals.join(' ')})`);
      row.push(vals[0]);
    }
    out.push(row);
  }
  return out.map((r) => r.join(' ')).join('/');
}

// ---- fill the shape: exact cover by trying every placement of the next piece ----
function variants(cells, flips) {
  const out = new Map();
  let c = cells.map((q) => q.slice(0, 2));
  for (let f = 0; f < (flips ? 2 : 1); f++) {
    for (let r = 0; r < 4; r++) {
      const mx = Math.min(...c.map((q) => q[0])), my = Math.min(...c.map((q) => q[1]));
      const n = c.map(([x, y]) => [x - mx, y - my]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      out.set(n.join(';'), n);
      c = c.map(([x, y]) => [y, -x]);
    }
    c = c.map(([x, y]) => [-x, y]);
  }
  return [...out.values()];
}
function tiles(region, pieces, flips) {
  const R = new Set(region.map((q) => q.join(',')));
  if (pieces.reduce((a, p) => a + p.length, 0) !== region.length) return false;
  const cells = region.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const vars = pieces.map((p) => variants(p, flips));
  const used = new Set();
  const left = pieces.map(() => true);
  // The first uncovered cell (by column, then row) must be covered by some cell of some unused piece.
  const rec = () => {
    const first = cells.find((c) => !used.has(c.join(',')));
    if (!first) return true;
    for (let i = 0; i < pieces.length; i++) {
      if (!left[i]) continue;
      for (const v of vars[i]) for (const [cx, cy] of v) {
        const placed = v.map(([x, y]) => `${x - cx + first[0]},${y - cy + first[1]}`);
        if (!placed.every((c) => R.has(c) && !used.has(c))) continue;
        placed.forEach((c) => used.add(c));
        left[i] = false;
        if (rec()) return true;
        left[i] = true;
        placed.forEach((c) => used.delete(c));
      }
    }
    return false;
  };
  return rec();
}

const CHECKS = {
  overlay(p) {
    const want = overlayResult(p.meta);
    exactlyAnswer(p, (i) => ovOptionKey(p.meta.mode, p.meta.options[i].layer) === want, 'overlay');
    if (p.meta.mode === 'lines') p.options.forEach((o, i) => assert.equal((o.html.match(/<line /g) || []).length, p.meta.options[i].layer.length));
  },
  fold_and_cut(p) {
    const want = unfoldCut(p.meta);
    exactlyAnswer(p, (i) => sorted(p.meta.options[i].holes.map((c) => c.join(','))) === want, 'fold and cut');
  },
  cube_rotation(p) {
    const { cube, twoViews, stemKeys } = p.meta;
    const views = cubeViews(cube);
    const stemColors = new Set(stemKeys[0].split('|').map((s) => s.split(':')[0]));
    // With one picture only the three faces seen count: the cube may be turned about that corner.
    const ok = new Set(twoViews ? views : views.filter((v) => v.split('|').every((s) => stemColors.has(s.split(':')[0]))));
    for (const k of stemKeys) assert.ok(views.includes(k), 'a stem picture is not a view of the cube');
    if (twoViews) assert.equal(new Set(stemKeys.join('|').split('|').map((s) => s.split(':')[0])).size, 6, 'the two stem pictures do not show all six faces');
    exactlyAnswer(p, (i) => ok.has(p.meta.options[i].view.map(fkey).join('|')), 'cube');
    assert.ok(!stemKeys.includes(p.meta.options[p.answer].view.map(fkey).join('|')), 'the answer repeats a stem picture');
  },
  block_views(p) {
    const m = p.meta;
    if (m.mode === 'view') {
      const want = flatView(m.building, m.look);
      const key = (v) => JSON.stringify(v.kind === 'top' ? v.rows : v.cols);
      exactlyAnswer(p, (i) => key(m.options[i].view) === want, 'view');
    } else if (m.mode === 'count' || m.mode === 'hidden') {
      const cubes = towerCubes(m.building);
      const want = m.mode === 'count' ? cubes.length : cubes.length - visibleCount(cubes);
      exactlyAnswer(p, (i) => m.options[i].value === want, m.mode);
    } else if (m.mode === 'match') {
      const kinds = ['top', 'front', 'right'];
      const want = kinds.map((k, j) => JSON.stringify(k === 'top' ? m.views[j].rows : m.views[j].cols));
      exactlyAnswer(p, (i) => kinds.every((k, j) => flatView(m.options[i].building, k) === want[j]), 'match');
    } else {
      // Largest building: each tower on the top view as tall as both side views allow; check it fits.
      const top = m.views[0].rows, F = m.views[1].cols.map((c) => c.length), Rv = m.views[2].cols.map((c) => c.length);
      const d = top.length, w = top[0].length;
      const h = [...Array(w)].map((_, x) => [...Array(d)].map((__, y) => (top[d - 1 - y][x] ? Math.min(F[x], Rv[y]) : 0)));
      const b = { w, d, h, c: h.map((r) => r.map(() => 'blue')) };
      assert.deepEqual(flatView(b, 'front'), JSON.stringify(F.map((n) => Array(n).fill('blue'))));
      assert.deepEqual(flatView(b, 'right'), JSON.stringify(Rv.map((n) => Array(n).fill('blue'))));
      const want = h.flat().reduce((a, v) => a + v, 0);
      exactlyAnswer(p, (i) => m.options[i].value === want, 'max');
    }
  },
  block_rotation(p, level) {
    const c = figCanon(p.meta.fig);
    assert.equal(figCanon(p.meta.stem), c, 'the stem is not the figure');
    exactlyAnswer(p, (i) => figCanon(p.meta.options[i].fig) === c, 'figure');
    if (level >= 4) assert.notEqual(figCanon(p.meta.fig.map((q) => [-q[0], q[1], q[2], q[3]])), c, 'the figure is its own mirror image');
  },
  pattern_completion(p) {
    const want = fillGap(p.meta);
    exactlyAnswer(p, (i) => p.meta.options[i].patch.map((r) => r.join(' ')).join('/') === want, 'pattern');
  },
  tiling(p) {
    const m = p.meta;
    if (m.mode === 'copies') {
      exactlyAnswer(p, (i) => tiles(m.region, Array(m.copies).fill(m.options[i].piece), m.flips), 'copies');
    } else {
      exactlyAnswer(p, (i) => tiles(m.region, m.options[i].pieces, m.flips), 'set');
    }
  },
};


for (const t of types) {
  test(`${t.id}: every level gives valid puzzles with exactly one right answer`, () => {
    sweep(t, { perLevel: 200, check: CHECKS[t.id] });
  });
  test(`${t.id}: high seeds also give valid puzzles`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 300; i++) {
        const seed = 1e6 + level * 7919 + i;
        const p = t.generate(makeRng(seed), level);
        const bad = problems(p);
        assert.deepEqual(bad, [], `${t.id} level ${level} seed ${seed}: ${bad.join('; ')}`);
        CHECKS[t.id](p, level, seed);
      }
    }
  });
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position varies`, () => answerSpread(t));
  test(`${t.id}: fast enough (200 puzzles at level 10)`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(9000 + i), 10);
    assert.ok(performance.now() - t0 < 1500, `${t.id} took ${Math.round(performance.now() - t0)} ms`);
  });
  test(`${t.id}: options count grows with level`, () => {
    const n = (lv) => t.generate(makeRng(5), lv).options.length;
    assert.ok(n(1) <= n(10));
  });
  test(`${t.id}: no em dashes in player text`, () => {
    for (let level = 1; level <= 10; level++) {
      const p = t.generate(makeRng(77 + level), level);
      for (const s of [p.prompt, p.hint, p.explanation, ...p.options.map((o) => o.label || '')]) assert.ok(!/\u2014|--/.test(s), s);
    }
  });
}

test('block_views: a counting puzzle at level 6 hides at least one cube', () => {
  const t = types.find((x) => x.id === 'block_views');
  for (let i = 0; i < 50; i++) {
    const p = t.generate(makeRng(300 + i), 6);
    const cubes = towerCubes(p.meta.building);
    assert.ok(visibleCount(cubes) < cubes.length, 'a counting puzzle should hide at least one cube');
  }
});

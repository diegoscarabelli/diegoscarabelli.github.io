// Tests for the number pencil puzzles. Each check solves the puzzle again with its own solver, written
// apart from the generator, and proves the full solution is unique and gives the star's value.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import pencil from '../../static/posts/puzzles/app/js/families/pencil_numbers.js';

const answerValue = (p) => Number(p.options[p.answer].label);

/** Shared option checks: 3 to 6 numbers, all different, from small to big, the answer is the value. */
function checkOptions(p, level) {
  const vals = p.options.map((o) => Number(o.label));
  assert.ok(vals.length >= 3 && vals.length <= 6, `${vals.length} options`);
  vals.forEach((v, i) => { if (i) assert.ok(v > vals[i - 1], `options not sorted: ${vals}`); });
  assert.equal(answerValue(p), p.meta.value);
  if (level >= 8) assert.ok(vals.length >= 4, 'experts get at least 4 options');
}

const nbrs = (i, R, C) => {
  const r = Math.floor(i / C), c = i % C;
  return [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]].filter(([y, x]) => y >= 0 && y < R && x >= 0 && x < C).map(([y, x]) => y * C + x);
};

// ---------- number paths ----------

/** All number paths (up to 2), walking backward from N to 1. */
function solveNumberPath(n, givens) {
  const N = n * n;
  const where = new Map();
  givens.forEach((v, i) => { if (v) where.set(v, i); });
  const taken = new Set();
  const out = [];
  const grid = new Array(N).fill(0);
  const go = (v, cell) => {
    if (out.length > 1) return;
    if (v === 1) { out.push(grid.slice()); return; }
    // Next given below v: is it still reachable in time?
    for (const x of nbrs(cell, n, n)) {
      if (taken.has(x)) continue;
      if (givens[x] && givens[x] !== v - 1) continue;
      if (where.has(v - 1) && where.get(v - 1) !== x) continue;
      let ok = true;
      for (let g = v - 2; g >= 1; g--) {
        if (!where.has(g)) continue;
        const t = where.get(g);
        const d = Math.abs(Math.floor(t / n) - Math.floor(x / n)) + Math.abs((t % n) - (x % n));
        ok = d <= v - 1 - g && (v - 1 - g - d) % 2 === 0;
        break;
      }
      if (!ok) continue;
      taken.add(x); grid[x] = v - 1;
      go(v - 1, x);
      taken.delete(x); grid[x] = 0;
    }
  };
  const end = where.get(N);
  taken.add(end); grid[end] = N;
  go(N, end);
  return out;
}

function checkNumberPaths(p, level) {
  const { n, givens, star, value } = p.meta;
  const N = n * n;
  assert.ok(givens.includes(1) && givens.includes(N), '1 and N are given');
  const sols = solveNumberPath(n, givens);
  assert.equal(sols.length, 1, `number_paths level ${level}: ${sols.length} paths`);
  assert.equal(sols[0][star], value);
  assert.equal(givens[star], 0);
  checkOptions(p, level);
  if (level >= 7) assert.ok(!givens.includes(value - 1) && !givens.includes(value + 1), 'the star\'s path neighbors are not given');
  assert.equal(n, [0, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7][level]);
}

// ---------- pyramids ----------

/** Exact rank and solution of a small linear system with integer rows (fractions as [num, den] BigInt). */
function solveLinear(rows, rhs, cols) {
  const m = rows.map((r, i) => [...r.map(BigInt), BigInt(rhs[i])].map((x) => [x, 1n]));
  const gcd = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a || 1n; };
  const norm = ([a, b]) => { if (b < 0n) { a = -a; b = -b; } const g = gcd(a, b); return [a / g, b / g]; };
  const sub = (x, y) => norm([x[0] * y[1] - y[0] * x[1], x[1] * y[1]]);
  const mul = (x, y) => norm([x[0] * y[0], x[1] * y[1]]);
  const div = (x, y) => norm([x[0] * y[1], x[1] * y[0]]);
  let rank = 0;
  const pivCol = [];
  for (let c = 0; c < cols && rank < m.length; c++) {
    const piv = m.findIndex((row, i) => i >= rank && row[c][0] !== 0n);
    if (piv < 0) continue;
    [m[rank], m[piv]] = [m[piv], m[rank]];
    for (let i = 0; i < m.length; i++) {
      if (i === rank || m[i][c][0] === 0n) continue;
      const f = div(m[i][c], m[rank][c]);
      m[i] = m[i].map((x, j) => sub(x, mul(f, m[rank][j])));
    }
    pivCol.push(c);
    rank++;
  }
  // Inconsistent rows would read 0 = something.
  const consistent = m.slice(rank).every((row) => row[cols][0] === 0n);
  const x = new Array(cols).fill(null);
  pivCol.forEach((c, i) => { x[c] = div(m[i][cols], m[i][c]); });
  return { rank, consistent, x };
}

const binom = (n, k) => { let r = 1; for (let j = 0; j < k; j++) r = (r * (n - j)) / (j + 1); return r; };

function pyramidIds(b) {
  const ids = [];
  for (let r = 0; r < b; r++) for (let k = 0; k < b - r; k++) ids.push([r, k]);
  return ids;
}

function fullPyramid(bottom, op) {
  const rows = [bottom];
  for (let r = 1; r < bottom.length; r++) {
    const prev = rows[r - 1];
    rows.push(prev.slice(1).map((y, k) => (op === 'sum' ? prev[k] + y : Math.abs(prev[k] - y))));
  }
  return rows.flat();
}

/** Every difference pyramid using each list number once and matching the givens (up to 2). */
function solveDiffList(b, list, givens) {
  const out = [];
  const pool = new Set(list);
  // fullPyramid of a partial bottom gives a smaller pyramid; map its ids to the big one.
  const solveFrom = (bottom) => {
    if (out.length > 1) return;
    const len = bottom.length;
    const small = fullPyramid(bottom, 'diff');
    const smallIds = pyramidIds(len);
    const bigIds = pyramidIds(b);
    const vals = new Map();
    let ok = true;
    smallIds.forEach(([r, k], j) => {
      const id = bigIds.findIndex(([rr, kk]) => rr === r && kk === k);
      const v = small[j];
      if (!pool.has(v) || [...vals.values()].includes(v) || (givens[id] !== null && givens[id] !== v)) ok = false;
      vals.set(id, v);
    });
    if (!ok) return;
    if (len === b) { out.push(small); return; }
    for (const x of list) if (!bottom.includes(x)) solveFrom([...bottom, x]);
  };
  solveFrom([]);
  return out;
}

function checkPyramid(p, level) {
  const { b, op, list, givens, star, value } = p.meta;
  const M = (b * (b + 1)) / 2;
  assert.equal(givens.length, M);
  assert.equal(givens[star], null);
  if (list) {
    const sols = solveDiffList(b, list, givens);
    assert.equal(sols.length, 1, `pyramid level ${level}: ${sols.length} solutions`);
    assert.equal(sols[0][star], value);
    if (level >= 7) {
      // The star never shares a triangle with two given blocks.
      const ids = pyramidIds(b);
      const id = (r, k) => ids.findIndex(([rr, kk]) => rr === r && kk === k);
      for (let r = 1; r < b; r++) for (let k = 0; k < b - r; k++) {
        const t = [id(r, k), id(r - 1, k), id(r - 1, k + 1)];
        if (t.includes(star)) assert.ok(t.filter((x) => x !== star).some((x) => givens[x] === null), 'star is solved by one triangle');
      }
    }
  } else if (op === 'diff') {
    const bottom = givens.slice(0, b);
    assert.ok(bottom.every((x) => x !== null), 'difference pyramids without a list give the bottom row');
    assert.equal(fullPyramid(bottom, 'diff')[star], value);
  } else {
    // Sum pyramid: every block is a fixed mix of the bottom row; the givens must pin the bottom row.
    const ids = pyramidIds(b);
    const rows = [], rhs = [];
    ids.forEach(([r, k], i) => {
      if (givens[i] === null) return;
      const row = new Array(b).fill(0);
      for (let j = 0; j <= r; j++) row[k + j] = binom(r, j);
      rows.push(row);
      rhs.push(givens[i]);
    });
    const { rank, consistent, x } = solveLinear(rows, rhs, b);
    assert.ok(consistent);
    assert.equal(rank, b, `sum pyramid level ${level} is not pinned down`);
    const bottom = x.map(([a, d]) => { assert.equal(d, 1n, 'bottom values are whole numbers'); return Number(a); });
    assert.ok(bottom.every((v) => v > 0));
    assert.equal(fullPyramid(bottom, 'sum')[star], value);
  }
  checkOptions(p, level);
}

// ---------- sum blobs ----------

/** Number of ways (up to 2) to split the grid into connected blobs adding up to T; also the first. */
function solveBlobs(R, C, vals, T) {
  const N = R * C;
  const owner = new Array(N).fill(-1);
  const out = [];
  const rec = (k) => {
    if (out.length > 1) return;
    const u = owner.indexOf(-1);
    if (u < 0) { out.push(owner.slice()); return; }
    // Grow blobs from u one cell at a time; a blob is kept once (by its sorted key).
    const seen = new Set();
    const grow = (set, sum) => {
      const key = [...set].sort((a, b) => a - b).join();
      if (seen.has(key)) return;
      seen.add(key);
      if (sum === T) {
        for (const x of set) owner[x] = k;
        rec(k + 1);
        for (const x of set) owner[x] = -1;
        return;
      }
      for (const x of set) for (const y of nbrs(x, R, C)) {
        if (owner[y] === -1 && !set.has(y) && sum + vals[y] <= T) grow(new Set([...set, y]), sum + vals[y]);
        if (out.length > 1) return;
      }
    };
    grow(new Set([u]), vals[u]);
  };
  rec(0);
  return out;
}

function checkBlobs(p, level) {
  const { mode, R, C, T, vals, regionOf, star, value } = p.meta;
  if (mode === 'fill') {
    assert.ok(level <= 3);
    const blob = vals.map((_, i) => i).filter((i) => regionOf[i] === regionOf[star]);
    for (let k = 0; k <= Math.max(...regionOf); k++) {
      const s = vals.reduce((a, v, i) => a + (regionOf[i] === k ? v : 0), 0);
      assert.equal(s, T, 'every drawn blob adds up to the target');
    }
    assert.equal(value, T - blob.filter((i) => i !== star).reduce((a, i) => a + vals[i], 0));
    assert.equal(vals[star], value);
  } else {
    assert.ok(level >= 4);
    const sols = solveBlobs(R, C, vals, T);
    assert.equal(sols.length, 1, `sum blobs level ${level}: ${sols.length} splits`);
    const size = sols[0].filter((x) => x === sols[0][star]).length;
    assert.equal(size, value);
  }
  checkOptions(p, level);
}

// ---------- math cages ----------

function cageMakes(op, target, vs) {
  if (op === '+') return vs.reduce((a, x) => a + x, 0) === target;
  if (op === '×') return vs.reduce((a, x) => a * x, 1) === target;
  const hi = Math.max(...vs), lo = Math.min(...vs);
  return op === '−' ? hi - lo === target : hi === lo * target;
}

/** KenKen solutions (up to 2), filling cells in reading order. */
function solveKenken(n, cages, givens) {
  const N = n * n;
  const cageOf = new Array(N);
  cages.forEach((cg, k) => cg.cells.forEach((c) => { cageOf[c] = k; }));
  const last = cages.map((cg) => Math.max(...cg.cells));
  const g = givens.slice();
  const out = [];
  const rec = (i) => {
    if (out.length > 1) return;
    if (i === N) { out.push(g.slice()); return; }
    const r = Math.floor(i / n), c = i % n;
    const vals = givens[i] ? [givens[i]] : [...Array(n).keys()].map((k) => k + 1);
    for (const v of vals) {
      let ok = true;
      for (let k = 0; k < n && ok; k++) {
        if (k !== c && g[r * n + k] === v && (k < c || givens[r * n + k])) ok = false;
        if (k !== r && g[k * n + c] === v && (k < r || givens[k * n + c])) ok = false;
      }
      if (!ok) continue;
      g[i] = v;
      const cg = cages[cageOf[i]];
      if (last[cageOf[i]] === i) ok = cageMakes(cg.op, cg.target, cg.cells.map((x) => g[x]));
      else if (cg.op === '+') ok = cg.cells.filter((x) => x <= i).reduce((a, x) => a + g[x], 0) < cg.target;
      else if (cg.op === '×') ok = cg.target % cg.cells.filter((x) => x <= i).reduce((a, x) => a * g[x], 1) === 0;
      if (ok) rec(i + 1);
      g[i] = givens[i];
    }
  };
  rec(0);
  return out;
}

function checkKenken(p, level) {
  const { n, cages, givens, star, value } = p.meta;
  assert.equal(givens[star], 0);
  const sols = solveKenken(n, cages, givens);
  assert.equal(sols.length, 1, `kenken level ${level}: ${sols.length} solutions`);
  assert.equal(sols[0][star], value);
  assert.ok(cages.every((cg) => cg.cells.length >= 2), 'no one-cell cages');
  if (level <= 2) assert.ok(cages.every((cg) => level === 2 || cg.op === '+'));
  if (level >= 7) {
    // The star's cage alone (with the givens) allows more than one number at the star.
    const cg = cages.find((c) => c.cells.includes(star));
    const seen = new Set();
    const vals = [];
    const rec = (j) => {
      if (j === cg.cells.length) { if (cageMakes(cg.op, cg.target, vals)) seen.add(vals[cg.cells.indexOf(star)]); return; }
      const c = cg.cells[j];
      for (let v = 1; v <= n; v++) {
        const clash = cg.cells.slice(0, j).some((d, q) => vals[q] === v && (Math.floor(d / n) === Math.floor(c / n) || d % n === c % n));
        const r = Math.floor(c / n), col = c % n;
        const lineGiven = [...Array(n).keys()].some((k) => (r * n + k !== c && givens[r * n + k] === v) || (k * n + col !== c && givens[k * n + col] === v));
        if (clash || lineGiven || (givens[c] && givens[c] !== v)) continue;
        vals[j] = v;
        rec(j + 1);
      }
    };
    rec(0);
    assert.ok(seen.size >= 2, 'the star is fixed by its own cage');
  }
  checkOptions(p, level);
}

// ---------- magic figures ----------

/** Fillings (up to 2) placing each list number once so every line adds up to S. */
function solveMagic(lines, P, list, S, givens) {
  const vals = givens.slice();
  const out = [];
  const used = new Set(givens.filter(Boolean));
  const rec = (p) => {
    if (out.length > 1) return;
    if (p === P) { out.push(vals.slice()); return; }
    const opts = givens[p] ? [givens[p]] : list.filter((x) => !used.has(x));
    for (const x of opts) {
      vals[p] = x;
      if (!givens[p]) used.add(x);
      const ok = lines.every((ln) => {
        const known = ln.filter((q) => q <= p);
        const s = known.reduce((a, q) => a + vals[q], 0);
        return known.length === ln.length ? s === S : s < S;
      });
      if (ok) rec(p + 1);
      if (!givens[p]) used.delete(x);
      vals[p] = givens[p];
    }
  };
  rec(0);
  return out;
}

function checkMagic(p, level) {
  const { lines, positions, list, S, givens, star, value } = p.meta;
  assert.equal(givens[star], 0);
  const sols = solveMagic(lines, positions, list, S, givens);
  assert.equal(sols.length, 1, `magic level ${level}: ${sols.length} fillings`);
  assert.equal(sols[0][star], value);
  if (level >= 7) {
    for (const ln of lines) {
      if (ln.includes(star)) assert.ok(ln.some((q) => q !== star && !givens[q]), 'a line through the star is complete');
    }
  }
  if (level <= 3) assert.ok(lines.some((ln) => ln.includes(star) && ln.every((q) => q === star || givens[q])));
  checkOptions(p, level);
}

// ---------- deka dots ----------

/** Deka dot fillings (up to 2), cells in reading order. */
function solveDeka(R, C, dots, side, givens) {
  const N = R * C;
  const g = givens.map((v) => (v === null ? -1 : v));
  const out = [];
  const lastOf = dots.map((d) => Math.max(...d));
  const rec = (i) => {
    if (out.length > 1) return;
    if (i === N) { out.push(g.slice()); return; }
    const opts = givens[i] !== null ? [givens[i]] : [...Array(10).keys()];
    for (const v of opts) {
      g[i] = v;
      let ok = !side || nbrs(i, R, C).every((x) => (x > i && givens[x] === null) || g[x] !== v);
      for (let k = 0; k < dots.length && ok; k++) {
        if (!dots[k].includes(i)) continue;
        const s = dots[k].filter((x) => x <= i || givens[x] !== null).reduce((a, x) => a + g[x], 0);
        ok = lastOf[k] <= i ? s === 10 : s <= 10;
      }
      if (ok) rec(i + 1);
      g[i] = givens[i] === null ? -1 : givens[i];
    }
  };
  rec(0);
  return out;
}

function checkDeka(p, level) {
  const { R, C, dots, side, givens, star, value } = p.meta;
  assert.equal(givens[star], null);
  const sols = solveDeka(R, C, dots, side, givens);
  assert.equal(sols.length, 1, `deka level ${level}: ${sols.length} fillings`);
  assert.equal(sols[0][star], value);
  assert.equal(side, level >= 3);
  if (level >= 7) for (const d of dots) if (d.includes(star)) assert.ok(d.some((c) => c !== star && givens[c] === null));
  if (level <= 3) assert.ok(dots.some((d) => d.includes(star) && d.every((c) => c === star || givens[c] !== null)));
  checkOptions(p, level);
}

// ---------- factor caves ----------

/** Open cells seen across and up/down from cell i (itself included). walls[i] = 1 for a wall. */
function sight(n, walls, i) {
  const r = Math.floor(i / n), c = i % n;
  const run = (dr, dc) => { let k = 0, y = r + dr, x = c + dc; while (y >= 0 && y < n && x >= 0 && x < n && !walls[y * n + x]) { k++; y += dr; x += dc; } return k; };
  return [1 + run(0, -1) + run(0, 1), 1 + run(-1, 0) + run(1, 0)];
}

/** Wall layouts (up to 2) that fit every clue, built one row at a time. */
function solveCave(n, clues, star) {
  const rowsOk = [];
  for (let m = 0; m < 1 << n; m++) if (!(m & (m << 1))) rowsOk.push(m);
  const walls = new Array(n * n).fill(0);
  const out = [];
  const joined = () => {
    const open = walls.map((w, i) => (w ? -1 : i)).filter((i) => i >= 0);
    const seen = new Set([open[0]]);
    const st = [open[0]];
    while (st.length) for (const y of nbrs(st.pop(), n, n)) if (!walls[y] && !seen.has(y)) { seen.add(y); st.push(y); }
    return seen.size === open.length;
  };
  const rec = (r, prev) => {
    if (out.length > 1) return;
    if (r === n) {
      if (!joined()) return;
      for (let i = 0; i < n * n; i++) if (clues[i]) { const [h, v] = sight(n, walls, i); if (h * v !== clues[i]) return; }
      out.push(walls.slice());
      return;
    }
    for (const m of rowsOk) {
      if (m & prev) continue;
      let ok = true;
      for (let c = 0; c < n; c++) {
        walls[r * n + c] = (m >> c) & 1;
        if (walls[r * n + c] && (clues[r * n + c] || r * n + c === star)) ok = false;
      }
      // Rows so far: across counts are final; up/down counts so far must not pass the clue.
      for (let i = 0; i < (r + 1) * n && ok; i++) {
        if (!clues[i]) continue;
        const [h] = sight(n, walls, i);
        if (clues[i] % h) { ok = false; break; }
        const rr = Math.floor(i / n), c = i % n;
        let up = 0, y = rr - 1; while (y >= 0 && !walls[y * n + c]) { up++; y--; }
        let down = 0; y = rr + 1; while (y <= r && !walls[y * n + c]) { down++; y++; }
        const closed = y <= r || y === n;
        const v = 1 + up + down;
        if (closed ? v !== clues[i] / h : v > clues[i] / h) ok = false;
      }
      if (ok) rec(r + 1, m);
    }
    for (let c = 0; c < n; c++) walls[r * n + c] = 0;
  };
  rec(0, 0);
  return out;
}

function checkCave(p, level) {
  const { n, show, star, value } = p.meta;
  if (show) {
    assert.ok(level <= 3);
    const [h, v] = sight(n, p.meta.walls, star);
    assert.equal(value, { row: h, plus: h + v - 1, times: h * v }[p.meta.ask]);
    assert.ok(!p.meta.walls[star]);
  } else {
    const { clues } = p.meta;
    assert.equal(clues[star], 0);
    const sols = solveCave(n, clues, star);
    assert.equal(sols.length, 1, `cave level ${level}: ${sols.length} layouts`);
    const [h, v] = sight(n, sols[0], star);
    assert.equal(h * v, value);
    if (level >= 7) {
      for (let k = 0; k < n; k++) {
        assert.equal(clues[Math.floor(star / n) * n + k], 0, 'a clue in the star\'s row');
        assert.equal(clues[k * n + (star % n)], 0, 'a clue in the star\'s column');
      }
    }
  }
  checkOptions(p, level);
}

// ---------- the tests ----------

const CHECKS = {
  number_paths: checkNumberPaths,
  difference_pyramids: checkPyramid,
  sum_blobs: checkBlobs,
  kenken: checkKenken,
  magic_figures: checkMagic,
  deka_dots: checkDeka,
  factor_cave: checkCave,
};

test('every pencil number type has a solver check', () => {
  assert.deepEqual(pencil.map((t) => t.id).sort(), Object.keys(CHECKS).sort());
  for (const t of pencil) assert.equal(t.family, 'pencil');
});

for (const t of pencil) {
  const check = CHECKS[t.id];
  test(`${t.id}: sweep with an independent solver`, () => sweep(t, { perLevel: 200, check }));
  test(`${t.id}: high seeds`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 300; i++) {
        const seed = 1e6 + level * 7919 + i;
        const p = t.generate(makeRng(seed), level);
        assert.deepEqual(problems(p), [], `${t.id} level ${level} seed ${seed}`);
        check(p, level, seed);
      }
    }
  });
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position varies`, () => { for (const level of [1, 5, 10]) answerSpread(t, level); });
  test(`${t.id}: 200 puzzles at level 10 in under 2 s`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(555 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 2000, `${t.id}: ${ms.toFixed(0)} ms`);
  });
}

test('prompts are plain: no em dashes, no hidden fields in JSON', () => {
  for (const t of pencil) {
    for (const level of [1, 4, 7, 10]) {
      const p = t.generate(makeRng(99 + level), level);
      for (const s of [p.prompt, p.hint, p.explanation]) assert.ok(!/\u2014|--/.test(s), `${t.id}: dash in "${s}"`);
      assert.ok(!('meta' in JSON.parse(JSON.stringify(p))));
    }
  }
});

test('levels 1 to 3 keep prompts short for young players', () => {
  for (const t of pencil) {
    for (const level of [1, 2, 3]) {
      const p = t.generate(makeRng(7 + level), level);
      assert.ok(p.options.length <= 4, `${t.id} level ${level}: ${p.options.length} options`);
    }
  }
});


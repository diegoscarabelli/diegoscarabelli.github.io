// Pencil puzzles with numbers (Beast Academy style arithmetic grids): number paths, difference and sum
// pyramids, sum blobs, math cages (KenKen), magic figures, deka dots and factor caves.
// Every puzzle shows a full puzzle with some numbers given and asks for the value at the star.
// Each one is built from a random solved state; clues are then removed while a solver still finds
// exactly one solution, so the star's value is proved. Each puzzle carries `meta` (plain data, hidden
// from the app by core/hidden.js) so the tests can solve it again with their own solver.

import { svg, shape, text, line, rect, numberOption, plural, INK, SUB, CELL, LINE } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

/** Side neighbors of cell i in an R by C grid. */
function neighbors(i, R, C) {
  const r = Math.floor(i / C), c = i % C;
  const out = [];
  for (const [dr, dc] of DIRS) {
    const rr = r + dr, cc = c + dc;
    if (rr >= 0 && rr < R && cc >= 0 && cc < C) out.push(rr * C + cc);
  }
  return out;
}

const tableCache = new Map();
/** Neighbor lists for every cell of an R by C grid (shared; do not change them). */
function neighborTable(R, C) {
  const key = R * 100 + C;
  if (!tableCache.has(key)) tableCache.set(key, Array.from({ length: R * C }, (_, i) => neighbors(i, R, C)));
  return tableCache.get(key);
}

/** How many answer options a level gets: 3 for young players, up to 6 for experts. */
const optionCount = (level) => (level <= 3 ? 3 : level <= 5 ? 4 : level <= 7 ? 5 : level <= 9 ? 5 : 6);

/**
 * Number options: the answer plus wrong values, first from `preferred` (typical mistakes, in order),
 * then from numbers close to the answer. Options are sorted from small to big.
 * Values outside [min, max] are never used.
 */
function numberChoices(rng, value, preferred, count, { min = 0, max = Infinity } = {}) {
  const pool = [];
  const ok = (x) => Number.isInteger(x) && x >= min && x <= max && x !== value && !pool.includes(x);
  for (const x of preferred) if (pool.length < count - 1 && ok(x)) pool.push(x);
  for (let d = 1; pool.length < count - 1 && d < 200; d++) {
    for (const x of rng.shuffle([value - d, value + d])) if (pool.length < count - 1 && ok(x)) pool.push(x);
  }
  const vals = [value, ...pool].sort((a, b) => a - b);
  return {
    options: vals.map((v) => ({ html: numberOption(v), label: String(v) })),
    answer: vals.indexOf(value),
  };
}

/** The yellow star that marks the asked cell. */
const star = (cx, cy, r) => shape('star', cx, cy, r, { color: 'yellow', sw: 2 });

/** Draw a rectangular grid of cells. `content(i, x, y, s)` returns the markup inside each cell. */
function drawCells(R, C, s, ox, oy, { fill = () => CELL, content = () => '' } = {}) {
  let out = '';
  for (let i = 0; i < R * C; i++) {
    const r = Math.floor(i / C), c = i % C;
    out += rect(ox + c * s, oy + r * s, s, s, { fill: fill(i), stroke: LINE, sw: 1.5 });
  }
  out += rect(ox, oy, C * s, R * s, { stroke: INK, sw: 3 });
  for (let i = 0; i < R * C; i++) {
    const r = Math.floor(i / C), c = i % C;
    out += content(i, ox + c * s, oy + r * s, s);
  }
  return out;
}

/** Wall cells in factor caves: a color that reads as solid in light and dark themes. */
const WALL = 'var(--pz-blue)';

/** "row 2, column 3" for cell i. */
const where = (i, C) => `row ${Math.floor(i / C) + 1}, column ${(i % C) + 1}`;

// ---------------------------------------------------------------------------
// 1. Number paths (Numbrix): 1 to N through side-touching cells
// ---------------------------------------------------------------------------

/** A random path through every cell of an n by n grid (backbite moves on a snake). */
function randomHamiltonPath(rng, n) {
  const N = n * n;
  const nb = neighborTable(n, n);
  let path = [];
  for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) path.push(r * n + (r % 2 ? n - 1 - k : k));
  const pos = new Array(N);
  const reindex = () => path.forEach((c, k) => { pos[c] = k; });
  reindex();
  const moves = 20 * N;
  for (let m = 0; m < moves; m++) {
    if (rng.chance(0.5)) { path.reverse(); reindex(); }
    const end = path[N - 1];
    const cands = nb[end].filter((x) => pos[x] !== N - 2);
    const x = rng.pick(cands);
    const i = pos[x];
    const tail = path.slice(i + 1).reverse();
    path = path.slice(0, i + 1).concat(tail);
    for (let k = i + 1; k < N; k++) pos[path[k]] = k;
  }
  return path;
}

/**
 * Count number-path solutions (up to `limit`). givens: array of N values (0 = blank); 1 and N are given.
 * Walks from 1 upward; a step must reach the next given number in time (distance and parity).
 */
function countNumberPaths(n, givens, limit = 2) {
  const N = n * n;
  const nb = neighborTable(n, n);
  const cellOf = new Array(N + 1).fill(-1);
  givens.forEach((v, i) => { if (v) cellOf[v] = i; });
  const nextGiven = new Array(N + 2).fill(-1); // smallest given value >= v
  for (let v = N; v >= 1; v--) nextGiven[v] = cellOf[v] >= 0 ? v : nextGiven[v + 1];
  const used = new Array(N).fill(false);
  const dist = (a, b) => Math.abs(Math.floor(a / n) - Math.floor(b / n)) + Math.abs((a % n) - (b % n));
  let count = 0;
  let first = null;
  const at = new Array(N + 1);
  const deadEnd = (cell) => {
    // A blank cell with one free way in can only be the last cell of the path, which is given.
    for (const x of nb[cell]) {
      if (used[x] || givens[x]) continue;
      let free = 0;
      for (const y of nb[x]) if (!used[y] || y === cell) free++;
      if (free < 2) return true;
    }
    return false;
  };
  const rec = (v, cell) => {
    if (v === N) {
      count++;
      if (!first) first = at.slice();
      return;
    }
    const w = v + 1;
    const g = nextGiven[w];
    const targets = cellOf[w] >= 0 ? [cellOf[w]] : nb[cell];
    for (const x of targets) {
      if (used[x] || (givens[x] && givens[x] !== w)) continue;
      if (cellOf[w] >= 0 && !nb[cell].includes(x)) continue;
      if (g > w) {
        const d = dist(x, cellOf[g]);
        if (d > g - w || (d - (g - w)) % 2) continue;
      }
      used[x] = true;
      at[w] = x;
      if (!deadEnd(x)) rec(w, x);
      used[x] = false;
      if (count >= limit) return;
    }
  };
  used[cellOf[1]] = true;
  at[1] = cellOf[1];
  rec(1, cellOf[1]);
  return { count, first };
}

/** Level knobs for number_paths: grid size, givens left, and where the star may sit. */
function pathLevel(level) {
  return [
    null,
    { n: 3, givens: 6, star: 'between' },
    { n: 3, givens: 4, star: 'next' },
    { n: 4, givens: 8, star: 'next' },
    { n: 4, givens: 6, star: 'any' },
    { n: 5, givens: 11, star: 'any' },
    { n: 5, givens: 8, star: 'any' },
    { n: 6, givens: 13, star: 'deep' },
    { n: 6, givens: 10, star: 'deep' },
    { n: 7, givens: 16, star: 'deep' },
    { n: 7, givens: 12, star: 'deep' },
  ][level];
}

/**
 * Number paths. The numbers 1 to N fill the grid so each number touches the next one by a side.
 * Knobs: 1-2 = 3x3 (the star sits between two given neighbors at level 1, next to one at level 2);
 * 3-4 = 4x4; 5-6 = 5x5; 7-8 = 6x6; 9-10 = 7x7 with fewer givens. 1 and N are always given.
 * From level 7 the numbers just before and after the star are not given, so it needs a longer chain.
 */
function generateNumberPaths(rng, level) {
  const cfg = pathLevel(level);
  const { n } = cfg;
  const N = n * n;
  const nb = neighborTable(n, n);
  for (let attempt = 0; attempt < 50; attempt++) {
    const path = randomHamiltonPath(rng, n);
    const sol = new Array(N);
    path.forEach((c, k) => { sol[c] = k + 1; });
    const givens = sol.slice();
    let left = N;
    for (const i of rng.shuffle([...Array(N).keys()])) {
      if (left <= cfg.givens) break;
      if (sol[i] === 1 || sol[i] === N) continue;
      givens[i] = 0;
      if (countNumberPaths(n, givens).count === 1) left--;
      else givens[i] = sol[i];
    }
    const blanks = [...Array(N).keys()].filter((i) => !givens[i]);
    const givenNear = (i, v) => nb[i].some((x) => givens[x] === v);
    const cands = blanks.filter((i) => {
      const v = sol[i];
      const lo = givenNear(i, v - 1), hi = givenNear(i, v + 1);
      if (cfg.star === 'between') return lo && hi;
      if (cfg.star === 'next') return lo !== hi;
      if (cfg.star === 'deep') return !lo && !hi;
      return true;
    });
    if (!cands.length) continue;
    const st = rng.pick(cands);
    const value = sol[st];
    const missing = blanks.map((i) => sol[i]).filter((v) => v !== value).sort((a, b) => Math.abs(a - value) - Math.abs(b - value));
    const nearGiven = nb[st].map((x) => givens[x]).filter(Boolean);
    const preferred = [...nearGiven.flatMap((g) => [g + 1, g - 1]), ...missing];
    const { options, answer } = numberChoices(rng, value, preferred, optionCount(level), { min: 2, max: N - 1 });
    const s = Math.min(70, 320 / n);
    const ox = (340 - n * s) / 2, oy = 10;
    const body = drawCells(n, n, s, ox, oy, {
      content: (i, x, y, sz) => (i === st ? star(x + sz / 2, y + sz / 2, sz * 0.3)
        : givens[i] ? text(x + sz / 2, y + sz / 2, String(givens[i]), { size: sz * (N > 9 ? 0.42 : 0.48) }) : ''),
    });
    const stem = svg(340, n * s + 20, body, `A ${n} by ${n} grid with some numbers from 1 to ${N}. ${where(st, n)} has a star.`);
    const prompt = level <= 3
      ? `Write 1 to ${N} in the grid. Each number touches the next one by a side. Which number goes in the star?`
      : `Fill in 1 to ${N} so that each number touches the next one by a side, making one path through every cell. Which number goes in the star?`;
    const hint = cfg.star === 'between' ? 'Look at the numbers next to the star. Which number fits between two of them?'
      : cfg.star === 'next' ? 'Find the number next to the star. What comes just before or just after it?'
        : 'Start where a gap between two given numbers leaves only one way to go. Each finished stretch of path makes the next one easier.';
    const explanation = cfg.star === 'deep'
      ? `Only one path fits all the givens. It reaches the star at step ${value}, between ${value - 1} and ${value + 1}.`
      : `The path goes ${value - 1}, then the star, then ${value + 1}, so the star is ${value}.`;
    return {
      prompt, stem, options, answer, hint, explanation, layout: 'row',
      meta: { n, givens, star: st, value },
    };
  }
  throw new Error(`number_paths level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------
// 2. Difference pyramids (and sum pyramids for young players and algebra)
// ---------------------------------------------------------------------------

/** Blocks of a pyramid with `b` blocks in the bottom row: list of [row, k], row 0 at the bottom. */
function pyramidCells(b) {
  const cells = [];
  for (let r = 0; r < b; r++) for (let k = 0; k < b - r; k++) cells.push([r, k]);
  return cells;
}
const pid = (b, r, k) => r * b - (r * (r - 1)) / 2 + k;

/** All block values from the bottom row. op 'sum' or 'diff'. */
function buildPyramid(bottom, op) {
  const b = bottom.length;
  const vals = bottom.slice();
  for (let r = 1; r < b; r++) {
    for (let k = 0; k < b - r; k++) {
      const x = vals[pid(b, r - 1, k)], y = vals[pid(b, r - 1, k + 1)];
      vals.push(op === 'sum' ? x + y : Math.abs(x - y));
    }
  }
  return vals;
}

/** Triangles of a pyramid: [parent, left child, right child] block ids. */
function pyramidTriangles(b) {
  const tri = [];
  for (let r = 1; r < b; r++) for (let k = 0; k < b - r; k++) tri.push([pid(b, r, k), pid(b, r - 1, k), pid(b, r - 1, k + 1)]);
  return tri;
}

/**
 * Sum pyramid: the round in which simple steps (two blocks of a triangle known, so the third is known)
 * reach block `target`; Infinity if they never do.
 */
function sumPropagationRound(b, known0, target) {
  const known = known0.slice();
  const tri = pyramidTriangles(b);
  for (let round = 1; round <= 20; round++) {
    if (known[target]) return round - 1;
    const add = [];
    for (const t of tri) {
      const k = t.filter((x) => known[x]).length;
      if (k === 2) add.push(t.find((x) => !known[x]));
    }
    if (!add.length) return Infinity;
    for (const x of add) known[x] = true;
  }
  return known[target] ? 20 : Infinity;
}

/** Rank of the rows (block coefficient vectors over the bottom row) of the given blocks. */
function sumRank(b, given) {
  const coef = [];
  for (let r = 0; r < b; r++) {
    for (let k = 0; k < b - r; k++) {
      const v = new Array(b).fill(0);
      let c = 1;
      for (let j = 0; j <= r; j++) { v[k + j] = c; c = (c * (r - j)) / (j + 1); }
      coef.push(v);
    }
  }
  const m = given.map((g) => coef[g].slice());
  let rank = 0;
  for (let col = 0; col < b && rank < m.length; col++) {
    let piv = -1;
    for (let i = rank; i < m.length; i++) if (Math.abs(m[i][col]) > 1e-9) { piv = i; break; }
    if (piv < 0) continue;
    [m[rank], m[piv]] = [m[piv], m[rank]];
    for (let i = 0; i < m.length; i++) {
      if (i === rank) continue;
      const f = m[i][col] / m[rank][col];
      for (let j = col; j < b; j++) m[i][j] -= f * m[rank][j];
    }
    rank++;
  }
  return rank;
}

/** Count difference pyramids that use each number of `list` once and match the givens (up to `limit`). */
function countDiffList(b, list, givens, limit = 2) {
  const inList = new Set(list);
  const used = new Set();
  const vals = new Array(givens.length).fill(0);
  let count = 0;
  let first = null;
  const rec = (i) => {
    if (i === b) {
      count++;
      if (!first) first = vals.slice();
      return;
    }
    const opts = givens[pid(b, 0, i)] ? [givens[pid(b, 0, i)]] : list;
    for (const x of opts) {
      if (used.has(x)) continue;
      const added = [];
      let ok = true;
      vals[pid(b, 0, i)] = x;
      used.add(x);
      added.push(x);
      for (let r = 1; r <= i && ok; r++) {
        const k = i - r;
        const v = Math.abs(vals[pid(b, r - 1, k)] - vals[pid(b, r - 1, k + 1)]);
        const id = pid(b, r, k);
        if (!inList.has(v) || used.has(v) || (givens[id] && givens[id] !== v)) ok = false;
        else { vals[id] = v; used.add(v); added.push(v); }
      }
      if (ok) rec(i + 1);
      for (const v of added) used.delete(v);
      if (count >= limit) return;
    }
  };
  rec(0);
  return { count, first };
}

/** A random difference pyramid whose blocks are all different numbers from 1 to `max`. */
function randomDistinctDiffPyramid(rng, b, max) {
  const all = [...Array(max).keys()].map((k) => k + 1);
  for (let attempt = 0; attempt < 200; attempt++) {
    const g = new Array((b * (b + 1)) / 2).fill(0);
    const { first } = countDiffListRandom(rng, b, all, g);
    if (first) return first;
  }
  return null;
}

/** Like countDiffList with free numbers (any distinct numbers from `pool`), trying them in random order; returns the first. */
function countDiffListRandom(rng, b, pool, givens) {
  const used = new Set();
  const vals = new Array(givens.length).fill(0);
  let first = null;
  let steps = 0;
  const rec = (i) => {
    if (i === b) { first = vals.slice(); return; }
    for (const x of rng.shuffle(pool)) {
      if (used.has(x) || ++steps > 4000) continue;
      const added = [x];
      let ok = true;
      vals[pid(b, 0, i)] = x;
      used.add(x);
      for (let r = 1; r <= i && ok; r++) {
        const k = i - r;
        const v = Math.abs(vals[pid(b, r - 1, k)] - vals[pid(b, r - 1, k + 1)]);
        if (v === 0 || used.has(v)) ok = false;
        else { vals[pid(b, r, k)] = v; used.add(v); added.push(v); }
      }
      if (ok) rec(i + 1);
      for (const v of added) used.delete(v);
      if (first) return;
    }
  };
  rec(0);
  return { first };
}

/** Level knobs for difference_pyramids. */
function pyramidLevel(level, rng) {
  switch (level) {
    case 1: return { op: 'sum', b: 3, max: 5, star: 'up1' };
    case 2: return { op: 'sum', b: 3, max: 6, star: 'down1' };
    case 3: return { op: 'diff', b: 3, max: 12, star: 'up' };
    case 4: return { op: 'sum', b: 4, max: 9, star: 'chain', depth: [2, 3] };
    case 5: return { op: 'difflist', b: 3, max: 9, givens: 2, star: 'any' };
    case 6: return rng.pick([{ op: 'sum', b: 4, max: 12, star: 'chain', depth: [3, 9] }, { op: 'diff', b: 4, max: 20, star: 'up' }]);
    case 7: return { op: 'difflist', b: 4, max: 14, givens: 3, star: 'deep' };
    case 8: return { op: 'sum', b: 4, max: 15, star: 'algebra' };
    case 9: return rng.pick([{ op: 'difflist', b: 4, max: 13, givens: 2, star: 'deep' }, { op: 'sum', b: 5, max: 12, star: 'algebra' }]);
    default: return rng.pick([{ op: 'difflist', b: 5, max: 18, givens: 4, star: 'deep' }, { op: 'sum', b: 5, max: 15, star: 'algebra' }]);
  }
}

/** Draw a pyramid with given numbers, blank blocks and the star. */
function drawPyramid(b, givens, st) {
  const w = Math.min(62, 330 / b), h = Math.min(46, w * 0.75);
  const W = Math.max(340, b * w + 10);
  const H = b * h + 16;
  let out = '';
  for (const [r, k] of pyramidCells(b)) {
    const id = pid(b, r, k);
    const x = (W - (b - r) * w) / 2 + k * w;
    const y = 8 + (b - 1 - r) * h;
    out += rect(x, y, w, h, { fill: CELL, stroke: INK, sw: 2, rx: 3 });
    if (id === st) out += star(x + w / 2, y + h / 2, h * 0.3);
    else if (givens[id] !== null && givens[id] !== undefined) out += text(x + w / 2, y + h / 2, String(givens[id]), { size: h * (String(givens[id]).length > 2 ? 0.4 : 0.48) });
  }
  return svg(W, H, out, `A pyramid of blocks, ${b} on the bottom row. One block has a star.`);
}

/**
 * Difference pyramids. Each block holds the difference (or, in sum pyramids, the sum) of the two blocks
 * under it. Knobs: 1 = 3-row sum pyramid, add two blocks; 2 = subtract to go down; 3 = difference pyramid
 * built up from a full bottom row; 4 and 6 = 4-row sum pyramids needing a chain of steps; 5, 7, 9, 10 =
 * difference pyramids using a list of different numbers once each (Exoo style), few blocks given;
 * 8 to 10 = sum pyramids where no simple step reaches the star (it needs algebra).
 * From level 7 the star never shares a triangle with two given blocks.
 */
function generatePyramid(rng, level) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const cfg = pyramidLevel(level, rng);
    const { b, op } = cfg;
    const M = (b * (b + 1)) / 2;
    const tri = pyramidTriangles(b);
    let vals, givenIds, st, list = null;
    if (op === 'difflist') {
      vals = randomDistinctDiffPyramid(rng, b, cfg.max);
      if (!vals) continue;
      list = vals.slice().sort((x, y) => x - y);
      const givens = vals.slice();
      let left = M;
      for (const i of rng.shuffle([...Array(M).keys()])) {
        if (left <= cfg.givens) break;
        givens[i] = 0;
        if (countDiffList(b, list, givens).count === 1) left--;
        else givens[i] = vals[i];
      }
      givenIds = [...Array(M).keys()].filter((i) => givens[i]);
      const local = (i) => tri.some((t) => t.includes(i) && t.filter((x) => x !== i).every((x) => givens[x]));
      const cands = [...Array(M).keys()].filter((i) => !givens[i] && (cfg.star !== 'deep' || !local(i)));
      if (!cands.length) continue;
      st = rng.pick(cands);
    } else {
      const bottom = [];
      while (bottom.length < b) {
        const x = rng.int(1, cfg.max);
        if (op === 'sum' || !bottom.includes(x)) bottom.push(x);
      }
      vals = buildPyramid(bottom, op === 'diff' ? 'diff' : 'sum');
      if (op === 'diff') {
        if (vals.some((v) => v === 0)) continue;
        givenIds = [...Array(b).keys()];
        const cands = [...Array(M).keys()].filter((i) => i >= b + (level >= 6 ? b - 1 : 0));
        st = rng.pick(cands);
      } else if (cfg.star === 'up1') {
        givenIds = [...Array(b).keys()];
        st = rng.pick([...Array(b - 1).keys()].map((k) => b + k));
      } else {
        // Pick b given blocks that fix the pyramid, and a star that fits the level's rule.
        let found = false;
        for (let t = 0; t < 60 && !found; t++) {
          const g = rng.sample([...Array(M).keys()], b);
          if (sumRank(b, g) < b) continue;
          const known = new Array(M).fill(false);
          g.forEach((x) => { known[x] = true; });
          const cands = [...Array(M).keys()].filter((i) => {
            if (known[i]) return false;
            const d = sumPropagationRound(b, known, i);
            if (cfg.star === 'down1') return d === 1 && tri.some((t3) => t3[0] !== i && t3.includes(i) && known[t3[0]]);
            if (cfg.star === 'chain') return d >= cfg.depth[0] && d <= cfg.depth[1];
            return d === Infinity;
          });
          if (cands.length) { givenIds = g; st = rng.pick(cands); found = true; }
        }
        if (!found) continue;
      }
    }
    const value = vals[st];
    const givens = new Array(M).fill(null);
    for (const i of givenIds) givens[i] = vals[i];
    // Wrong options: the sum instead of the difference (or the other way), neighbors' values, off by one.
    const near = tri.filter((t) => t.includes(st)).flatMap((t) => t.filter((x) => x !== st).map((x) => vals[x]));
    const preferred = [];
    for (const t of tri) {
      if (!t.includes(st)) continue;
      const [p, l, r] = t.map((x) => vals[x]);
      if (t[0] === st) preferred.push(op === 'sum' ? Math.abs(l - r) : l + r);
      else preferred.push(op === 'sum' ? p + (t[1] === st ? r : l) : p + (t[1] === st ? r : l), Math.abs(p - (t[1] === st ? r : l)));
    }
    if (list) preferred.push(...list.filter((x) => !givenIds.some((g) => vals[g] === x)));
    preferred.push(...near, value + 1, value - 1);
    const { options, answer } = numberChoices(rng, value, rng.shuffle(preferred.slice(0, 4)).concat(preferred.slice(4)), optionCount(level), list ? { min: 1, max: Math.max(...list) + 1 } : { min: op === 'sum' ? 1 : 0 });
    const rule = op === 'sum' ? 'Each block is the sum of the two blocks under it.' : 'Each block is the difference of the two blocks under it (the bigger minus the smaller).';
    const listText = list ? ` Use each of these numbers once: ${list.join(', ')}.` : '';
    const prompt = level <= 3
      ? `${op === 'sum' ? 'Each block is the two blocks under it added together.' : 'Each block is the bigger of the two blocks under it minus the smaller.'} Which number goes in the star?`
      : `${rule}${listText} Which number goes in the star?`;
    let hint, explanation;
    if (list) {
      hint = 'The biggest number in the list can only sit on the bottom row: it is never a difference of two smaller numbers. Try the places it can go.';
      explanation = `Only one way uses every number once: it puts ${value} in the star.`;
    } else if (cfg.star === 'algebra') {
      hint = 'No block can be found in one step. Call one blank block x, write the other blocks with x, and use a given block to find x.';
      explanation = `Writing the blanks with one unknown gives a single answer, and the star comes out as ${value}.`;
    } else if (cfg.star === 'up1' || cfg.star === 'up') {
      hint = op === 'sum' ? 'Add the two blocks under the star.' : 'Work up from the bottom row, one block at a time.';
      explanation = op === 'sum'
        ? `The blocks under the star are ${tri.find((t) => t[0] === st).slice(1).map((x) => vals[x]).join(' and ')}, and they add up to ${value}.`
        : `Working up from the bottom row, each block is the difference of the two under it, and the star comes out as ${value}.`;
    } else if (cfg.star === 'down1') {
      hint = 'Find a block above the star. Take away the block beside the star.';
      explanation = `The block above the star is the star plus its neighbor, so the star is ${value}.`;
    } else {
      hint = 'Look for a triangle of three blocks where two are known. Fill in the third, then repeat.';
      explanation = `Filling in one block at a time from the givens reaches the star: it is ${value}.`;
    }
    return {
      prompt, stem: drawPyramid(b, givens, st), options, answer, hint, explanation, layout: 'row',
      meta: { b, op: op === 'sum' ? 'sum' : 'diff', list, givens, star: st, value },
    };
  }
  throw new Error(`difference_pyramids level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------
// Region helpers (sum blobs and math cages)
// ---------------------------------------------------------------------------

/**
 * Split an R by C grid into random regions of side-touching cells with sizes from `sizes`.
 * A region left with one cell joins its smallest neighbor, so no region has a single cell.
 * Returns a list of regions (sorted cell lists).
 */
function randomRegions(rng, R, C, sizes) {
  const N = R * C;
  const nb = neighborTable(R, C);
  const regionOf = new Array(N).fill(-1);
  const regions = [];
  for (const start of rng.shuffle([...Array(N).keys()])) {
    if (regionOf[start] >= 0) continue;
    const size = rng.pick(sizes);
    const cells = [start];
    regionOf[start] = regions.length;
    while (cells.length < size) {
      const fr = [];
      for (const c of cells) for (const x of nb[c]) if (regionOf[x] < 0 && !fr.includes(x)) fr.push(x);
      if (!fr.length) break;
      const x = rng.pick(fr);
      regionOf[x] = regions.length;
      cells.push(x);
    }
    regions.push(cells);
  }
  regions.forEach((cells, k) => {
    if (cells.length !== 1) return;
    const c = cells[0];
    let best = -1;
    for (const x of nb[c]) {
      const o = regionOf[x];
      if (o !== k && (best < 0 || regions[o].length < regions[best].length)) best = o;
    }
    regions[best].push(c);
    regionOf[c] = best;
    regions[k] = [];
  });
  return regions.filter((r) => r.length).map((r) => r.sort((a, b) => a - b));
}

/** Thick lines on the borders between regions (and a thick outer border). */
function regionBorders(R, C, s, ox, oy, regionOf, sw = 3.5) {
  let out = '';
  for (let r = 0; r < R; r++) {
    for (let c = 0; c < C; c++) {
      const i = r * C + c;
      if (c < C - 1 && regionOf[i] !== regionOf[i + 1]) out += line(ox + (c + 1) * s, oy + r * s, ox + (c + 1) * s, oy + (r + 1) * s, { sw });
      if (r < R - 1 && regionOf[i] !== regionOf[i + C]) out += line(ox + c * s, oy + (r + 1) * s, ox + (c + 1) * s, oy + (r + 1) * s, { sw });
    }
  }
  return out + rect(ox, oy, C * s, R * s, { stroke: INK, sw: sw });
}

// ---------------------------------------------------------------------------
// 3. Sum blobs: split the grid into blobs that each add up to the target
// ---------------------------------------------------------------------------

/** Every blob (connected set of free cells) that holds cell u and adds up to T. */
function blobsThrough(u, free, vals, T, nb) {
  const out = [];
  const seen = new Set();
  const rec = (cells, sum) => {
    const key = cells.slice().sort((a, b) => a - b).join(',');
    if (seen.has(key)) return;
    seen.add(key);
    if (sum === T) { out.push(cells); return; }
    for (const c of cells) {
      for (const x of nb[c]) {
        if (free[x] && !cells.includes(x) && sum + vals[x] <= T) rec([...cells, x], sum + vals[x]);
      }
    }
  };
  rec([u], vals[u]);
  return out;
}

/** Count ways to split the grid into blobs adding up to T (up to `limit`). */
function countBlobSplits(R, C, vals, T, limit = 2) {
  const N = R * C;
  const nb = neighborTable(R, C);
  const free = new Array(N).fill(true);
  let count = 0;
  let first = null;
  const blobOf = new Array(N).fill(-1);
  const rec = (k) => {
    const u = free.indexOf(true);
    if (u < 0) {
      count++;
      if (!first) first = blobOf.slice();
      return;
    }
    for (const b of blobsThrough(u, free, vals, T, nb)) {
      for (const x of b) { free[x] = false; blobOf[x] = k; }
      rec(k + 1);
      for (const x of b) { free[x] = true; blobOf[x] = -1; }
      if (count >= limit) return;
    }
  };
  rec(0);
  return { count, first };
}

/** Level knobs for sum_blobs: fill = blobs drawn, find the star; split = blobs hidden, find the star's blob size. */
function blobLevel(level) {
  return [
    null,
    { mode: 'fill', R: 2, C: 3, T: 5, sizes: [2] },
    { mode: 'fill', R: 3, C: 3, T: 10, sizes: [2, 3] },
    { mode: 'fill', R: 3, C: 4, T: 10, sizes: [3, 4], starMin: 3 },
    { mode: 'split', R: 3, C: 3, T: 10, sizes: [2, 3] },
    { mode: 'split', R: 3, C: 4, T: 10, sizes: [2, 3, 4] },
    { mode: 'split', R: 4, C: 4, T: 12, sizes: [2, 3, 4] },
    { mode: 'split', R: 4, C: 4, T: 15, sizes: [2, 3, 4, 5], deep: true },
    { mode: 'split', R: 4, C: 5, T: 15, sizes: [2, 3, 4, 5], deep: true },
    { mode: 'split', R: 5, C: 5, T: 20, sizes: [3, 4, 5], deep: true, least: 2 },
    { mode: 'split', R: 5, C: 6, T: 20, sizes: [3, 4, 5], deep: true, least: 2 },
  ][level];
}

/** Random whole numbers of at least `least` that add up to T, one per cell. */
function splitTotal(rng, T, k, least = 1) {
  const S = T - k * (least - 1);
  const cuts = rng.sample([...Array(S - 1).keys()].map((x) => x + 1), k - 1).sort((a, b) => a - b);
  const parts = [];
  let prev = 0;
  for (const c of [...cuts, S]) { parts.push(c - prev + least - 1); prev = c; }
  return rng.shuffle(parts);
}

/**
 * Sum blobs. A blob is a group of side-touching cells; every blob adds up to the same target.
 * Knobs: 1-3 = the blobs are drawn and one number is missing (target 5, then 10, then blobs of 3-4 cells);
 * 4-10 = the blobs are hidden: split the grid and say how many cells the star's blob has
 * (3x3 up to 5x6 grids, targets 10 to 20). From level 7 the star's cell alone fits blobs of
 * different sizes, so the rest of the grid decides.
 */
function generateSumBlobs(rng, level) {
  const cfg = blobLevel(level);
  const { R, C, T } = cfg;
  const N = R * C;
  const nb = neighborTable(R, C);
  for (let attempt = 0; attempt < 300; attempt++) {
    const regions = randomRegions(rng, R, C, cfg.sizes);
    if (regions.some((r) => r.length > T || r.length > Math.max(...cfg.sizes) + 1)) continue;
    const vals = new Array(N);
    const regionOf = new Array(N);
    regions.forEach((cells, k) => {
      const parts = splitTotal(rng, T, cells.length, cfg.least || 1);
      cells.forEach((c, j) => { vals[c] = parts[j]; regionOf[c] = k; });
    });
    const s = Math.min(70, 320 / C, 300 / R);
    const ox = (340 - C * s) / 2, oy = 10;
    if (cfg.mode === 'fill') {
      const cands = [...Array(N).keys()].filter((i) => regions[regionOf[i]].length >= (cfg.starMin || 2));
      const st = rng.pick(cands);
      const value = vals[st];
      const others = regions[regionOf[st]].filter((x) => x !== st).map((x) => vals[x]);
      const preferred = [T - others[0], value + 1, value - 1, others.reduce((a, x) => a + x, 0)];
      const { options, answer } = numberChoices(rng, value, preferred, optionCount(level), { min: 1, max: T });
      const body = drawCells(R, C, s, ox, oy, {
        content: (i, x, y, sz) => (i === st ? star(x + sz / 2, y + sz / 2, sz * 0.3) : text(x + sz / 2, y + sz / 2, String(vals[i]), { size: sz * 0.48 })),
      }) + regionBorders(R, C, s, ox, oy, regionOf);
      return {
        prompt: `The numbers in each blob add up to ${T}. Which number goes in the star?`,
        stem: svg(340, R * s + 20, body, `A ${R} by ${C} grid split into blobs by thick lines. ${where(st, C)} has a star.`),
        options, answer, layout: 'row',
        hint: `Add the other numbers in the star's blob. How many more make ${T}?`,
        explanation: others.length === 1
          ? `The other number in the star's blob is ${others[0]}, and ${T} - ${others[0]} = ${value}.`
          : `The star's blob has ${others.join(' + ')} = ${others.reduce((a, x) => a + x, 0)}, and ${T} - ${others.reduce((a, x) => a + x, 0)} = ${value}.`,
        meta: { mode: 'fill', R, C, T, vals, regionOf, star: st, value },
      };
    }
    // Hidden blobs: the split must be the only one.
    const solved = countBlobSplits(R, C, vals, T);
    if (solved.count !== 1) continue;
    const free = new Array(N).fill(true);
    const cands = [...Array(N).keys()].filter((i) => {
      const sizes = new Set(blobsThrough(i, free, vals, T, nb).map((b) => b.length));
      return cfg.deep ? sizes.size >= 2 : true;
    });
    if (!cands.length) continue;
    const st = rng.pick(cands);
    const value = regions[regionOf[st]].length;
    const localSizes = [...new Set(blobsThrough(st, free, vals, T, nb).map((b) => b.length))];
    const { options, answer } = numberChoices(rng, value, rng.shuffle(localSizes), optionCount(level), { min: 1, max: Math.max(8, value + 3) });
    const body = drawCells(R, C, s, ox, oy, {
      // The star's cell keeps its number: a thick yellow frame and a small star in the corner mark it.
      content: (i, x, y, sz) => (i === st ? rect(x + 4, y + 4, sz - 8, sz - 8, { stroke: 'var(--pz-yellow-line)', sw: 4, rx: 4 }) : '')
        + text(x + sz / 2, y + sz / 2, String(vals[i]), { size: sz * 0.44 })
        + (i === st ? star(x + sz * 0.2, y + sz * 0.2, sz * 0.13) : ''),
    });
    const blob = regions[regionOf[st]];
    return {
      prompt: `Split the grid into blobs of side-touching cells. Every blob adds up to ${T}, and every cell is in one blob. How many cells are in the blob with the star?`,
      stem: svg(340, R * s + 20, body, `A ${R} by ${C} grid of numbers. The cell at ${where(st, C)} has a star.`),
      options, answer, layout: 'row',
      hint: cfg.deep
        ? `Start in a corner: list the ways its cell can reach ${T}. A choice that leaves a cell with no way to make ${T} is wrong.`
        : `Big numbers have few partners. Find the cells that can only make ${T} one way first.`,
      explanation: `The only full split puts the star's cell with ${blob.filter((x) => x !== st).map((x) => vals[x]).join(', ')}: ${blob.map((x) => vals[x]).join(' + ')} = ${T}, so its blob has ${plural(value, 'cell')}.`,
      meta: { mode: 'split', R, C, T, vals, regionOf, star: st, value },
    };
  }
  throw new Error(`sum_blobs level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------
// 4. Math cages (KenKen): a Latin square with cage targets and signs
// ---------------------------------------------------------------------------

/** Does a full set of cage values make the cage's target with its sign? */
function cageHolds(op, target, vs) {
  if (op === '+') return vs.reduce((a, x) => a + x, 0) === target;
  if (op === '×') return vs.reduce((a, x) => a * x, 1) === target;
  const [a, b] = [Math.max(...vs), Math.min(...vs)];
  if (op === '−') return a - b === target;
  return a === b * target;
}

/** Can a cage still make its target? vs = values so far, left = blank cells, n = biggest number. */
function cageCanHold(op, target, vs, left, n) {
  if (!left) return cageHolds(op, target, vs);
  if (op === '+') {
    const s = vs.reduce((a, x) => a + x, 0);
    return s + left <= target && s + left * n >= target;
  }
  if (op === '×') return target % vs.reduce((a, x) => a * x, 1) === 0;
  return true;
}

/** Count KenKen solutions (up to `limit`). givens: N values, 0 = blank. cages: [{ cells, op, target }]. */
function countKenken(n, cages, givens, limit = 2, rng = null) {
  const N = n * n;
  const cageOf = new Array(N);
  cages.forEach((cg, k) => cg.cells.forEach((c) => { cageOf[c] = k; }));
  const g = givens.slice();
  const rows = new Array(n).fill(0), cols = new Array(n).fill(0);
  for (let i = 0; i < N; i++) if (g[i]) { rows[Math.floor(i / n)] |= 1 << g[i]; cols[i % n] |= 1 << g[i]; }
  let count = 0;
  let first = null;
  const fits = (i, v) => {
    const cg = cages[cageOf[i]];
    const vs = [v];
    let left = 0;
    for (const c of cg.cells) if (c !== i) { if (g[c]) vs.push(g[c]); else left++; }
    return cageCanHold(cg.op, cg.target, vs, left, n);
  };
  const rec = () => {
    let best = -1, bestVals = null;
    for (let i = 0; i < N; i++) {
      if (g[i]) continue;
      const used = rows[Math.floor(i / n)] | cols[i % n];
      const vs = [];
      for (let v = 1; v <= n; v++) if (!(used & (1 << v)) && fits(i, v)) vs.push(v);
      if (!vs.length) return;
      if (!bestVals || vs.length < bestVals.length) { best = i; bestVals = vs; if (vs.length === 1) break; }
    }
    if (best < 0) {
      count++;
      if (!first) first = g.slice();
      return;
    }
    const r = Math.floor(best / n), c = best % n;
    for (const v of rng ? rng.shuffle(bestVals) : bestVals) {
      g[best] = v; rows[r] |= 1 << v; cols[c] |= 1 << v;
      rec();
      g[best] = 0; rows[r] &= ~(1 << v); cols[c] &= ~(1 << v);
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first };
}

/** A random Latin square of size n. */
function randomLatin(rng, n) {
  const free = { cells: [...Array(n * n).keys()], op: '+', target: (n * n * (n + 1)) / 2 };
  return countKenken(n, [free], new Array(n * n).fill(0), 1, rng).first;
}

/** Level knobs for kenken. */
function kenkenLevel(level) {
  return [
    null,
    { n: 3, ops: ['+'], sizes: [2], givens: 5, star: 'partner' },
    { n: 3, ops: ['+', '−'], sizes: [2], givens: 4, star: 'partner' },
    { n: 4, ops: ['+', '−'], sizes: [2, 2, 3], givens: 4, star: 'any' },
    { n: 4, ops: ['+', '−', '×'], sizes: [2, 2, 3], givens: 2, star: 'any' },
    { n: 4, ops: ['+', '−', '×', '÷'], sizes: [2, 2, 3], givens: 0, star: 'any' },
    { n: 5, ops: ['+', '−', '×', '÷'], sizes: [2, 2, 3], givens: 2, star: 'any' },
    { n: 5, ops: ['+', '−', '×', '÷'], sizes: [2, 2, 3], givens: 0, star: 'deep' },
    { n: 5, ops: ['+', '−', '×', '÷'], sizes: [2, 3, 3], givens: 0, star: 'deep' },
    { n: 6, ops: ['+', '−', '×', '÷'], sizes: [2, 2, 3], givens: 0, star: 'deep' },
    { n: 6, ops: ['+', '−', '×', '÷'], sizes: [2, 3, 3, 4], givens: 0, star: 'deep' },
  ][level];
}

/** Values the star can take when only its own cage (and the givens in its lines) is used. */
function cageOnlyValues(n, cage, givens, st) {
  const out = new Set();
  const cells = cage.cells;
  const vals = new Array(cells.length);
  const rec = (j) => {
    if (j === cells.length) {
      if (cageHolds(cage.op, cage.target, vals)) out.add(vals[cells.indexOf(st)]);
      return;
    }
    const c = cells[j], r = Math.floor(c / n), k = c % n;
    for (let v = 1; v <= n; v++) {
      if (givens[c] && givens[c] !== v) continue;
      let ok = true;
      for (let t = 0; t < n && ok; t++) {
        if ((r * n + t !== c && givens[r * n + t] === v) || (t * n + k !== c && givens[t * n + k] === v)) ok = false;
      }
      for (let q = 0; q < j && ok; q++) {
        const d = cells[q];
        if (vals[q] === v && (Math.floor(d / n) === r || d % n === k)) ok = false;
      }
      if (!ok) continue;
      vals[j] = v;
      rec(j + 1);
    }
  };
  rec(0);
  return out;
}

const OP_WORDS = { '+': 'add up to', '−': 'have a difference of', '×': 'multiply to', '÷': 'divide to make' };

/**
 * Math cages (KenKen). Each row and column has 1 to n once; the numbers in each thick-lined cage make
 * its target with its sign. Knobs: 1-2 = 3x3 with + (then also −), the star's cage partner is given;
 * 3-5 = 4x4 adding −, × and ÷, fewer givens; 6 = 5x5; 7-8 = 5x5 with no givens; 9-10 = 6x6, bigger
 * cages. From level 7 the star's own cage allows more than one number there, so other cages decide.
 */
function generateKenken(rng, level) {
  const cfg = kenkenLevel(level);
  const { n } = cfg;
  const N = n * n;
  for (let attempt = 0; attempt < 200; attempt++) {
    const sol = randomLatin(rng, n);
    const cages = randomRegions(rng, n, n, cfg.sizes).map((cells) => {
      const vs = cells.map((c) => sol[c]);
      const ops = cfg.ops.filter((op) => {
        if (op === '−' || op === '÷') return cells.length === 2 && (op === '−' || Math.max(...vs) % Math.min(...vs) === 0);
        if (op === '×') return vs.reduce((a, x) => a * x, 1) <= 200;
        return true;
      });
      // ÷ is rare, so take it whenever it fits; otherwise pick a sign at random.
      const op = ops.includes('÷') && rng.chance(0.6) ? '÷' : rng.pick(ops);
      const target = op === '+' ? vs.reduce((a, x) => a + x, 0) : op === '×' ? vs.reduce((a, x) => a * x, 1)
        : op === '−' ? Math.max(...vs) - Math.min(...vs) : Math.max(...vs) / Math.min(...vs);
      return { cells, op, target };
    });
    if (cages.some((cg) => cg.cells.length > Math.max(...cfg.sizes) + 1)) continue;
    const givens = sol.slice();
    let left = N;
    if (countKenken(n, cages, givens).count !== 1) continue;
    for (const i of rng.shuffle([...Array(N).keys()])) {
      if (left <= cfg.givens) break;
      givens[i] = 0;
      if (countKenken(n, cages, givens).count === 1) left--;
      else givens[i] = sol[i];
    }
    if (left > cfg.givens + (cfg.star === 'deep' ? 1 : 3)) continue;
    const cageOf = new Array(N);
    cages.forEach((cg, k) => cg.cells.forEach((c) => { cageOf[c] = k; }));
    const cands = [...Array(N).keys()].filter((i) => {
      if (givens[i]) return false;
      const cg = cages[cageOf[i]];
      if (cfg.star === 'partner') return cg.cells.length === 2 && cg.cells.every((c) => c === i || givens[c]);
      const local = cageOnlyValues(n, cg, givens, i);
      return cfg.star === 'deep' ? local.size >= 2 : true;
    });
    if (!cands.length) continue;
    const st = rng.pick(cands);
    const value = sol[st];
    const cg = cages[cageOf[st]];
    const local = [...cageOnlyValues(n, cg, new Array(N).fill(0), st)];
    const { options, answer } = numberChoices(rng, value, rng.shuffle(local), Math.min(n, optionCount(level) + (level >= 4 ? 1 : 0)), { min: 1, max: n });
    // Drawing: thick cage borders, target and sign in each cage's top-left cell.
    const s = Math.min(n <= 3 ? 72 : 64, 320 / n);
    const ox = (340 - n * s) / 2, oy = 10;
    const body = drawCells(n, n, s, ox, oy, {
      content: (i, x, y, sz) => (i === st ? star(x + sz / 2, y + sz * 0.58, sz * 0.24)
        : givens[i] ? text(x + sz / 2, y + sz * 0.58, String(givens[i]), { size: sz * 0.42 }) : ''),
    }) + regionBorders(n, n, s, ox, oy, cageOf) + cages.map((c) => {
      const f = c.cells[0];
      const label = level <= 1 ? String(c.target) : `${c.target}${c.op}`;
      return text(ox + (f % n) * s + 5, oy + Math.floor(f / n) * s + 12, label, { size: Math.max(12, s * 0.2), anchor: 'start' });
    }).join('');
    const nums = n === 3 ? '1, 2 and 3' : `1 to ${n}`;
    const prompt = level <= 1
      ? `Each row and column has ${nums}, one time each. The numbers in each thick box add up to its small number. Which number goes in the star?`
      : `Each row and column has ${nums} once. The numbers in each cage make its small number with its sign (+ add, − subtract, × multiply, ÷ divide). Which number goes in the star?`;
    const partner = cg.cells.filter((c) => c !== st).map((c) => sol[c]);
    const hint = cfg.star === 'partner'
      ? `The star's cage ${OP_WORDS[cg.op]} ${cg.target}. You know the other number in it.`
      : cfg.star === 'deep'
        ? 'The star\'s cage alone allows more than one number. Fill cages with only one way first, then use the rows and columns.'
        : 'Start with cages that can only be filled one way, then use the rows and columns.';
    const explanation = cfg.star === 'partner'
      ? `The cage's other number is ${partner[0]}, and ${cg.op === '+' ? `${partner[0]} + ${value}` : `${Math.max(value, partner[0])} − ${Math.min(value, partner[0])}`} = ${cg.target}. Its row and column allow only ${value}.`
      : `Only one way fills the whole grid, and it puts ${value} in the star.`;
    return {
      prompt, stem: svg(340, n * s + 20, body, `A ${n} by ${n} grid split into cages with targets. ${where(st, n)} has a star.`),
      options, answer, hint, explanation, layout: 'row',
      meta: { n, cages, givens, star: st, value },
    };
  }
  throw new Error(`kenken level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------
// 5. Magic figures: numbers on lines that all add up to the same total
// ---------------------------------------------------------------------------

/** Wheel: a center and k spokes; each line goes through the center. */
function wheelFigure(k) {
  const pts = [[170, 150]];
  for (let j = 0; j < 2 * k; j++) {
    const a = ((-90 + (180 * j) / k) * Math.PI) / 180;
    pts.push([170 + 120 * Math.cos(a), 150 + 120 * Math.sin(a)]);
  }
  const lines = [];
  for (let j = 0; j < k; j++) lines.push([1 + j, 0, 1 + j + k]);
  return { kind: 'wheel', pts, lines, W: 340, H: 300, lineWord: 'line of 3' };
}

/** Triangle with m circles on each side (corners shared). */
function triangleFigure(m) {
  const A = [170, 28], B = [30, 272], C = [310, 272];
  const pts = [];
  const lines = [[], [], []];
  const corners = [A, B, C];
  const id = (p) => {
    const k = pts.findIndex((q) => Math.abs(q[0] - p[0]) < 0.5 && Math.abs(q[1] - p[1]) < 0.5);
    if (k >= 0) return k;
    pts.push(p);
    return pts.length - 1;
  };
  for (let s = 0; s < 3; s++) {
    const P = corners[s], Q = corners[(s + 1) % 3];
    for (let t = 0; t < m; t++) lines[s].push(id([P[0] + ((Q[0] - P[0]) * t) / (m - 1), P[1] + ((Q[1] - P[1]) * t) / (m - 1)]));
  }
  return { kind: 'triangle', pts, lines, W: 340, H: 300, lineWord: `side of ${m}` };
}

/** 3 by 3 magic square: rows, columns and both diagonals. */
function squareFigure() {
  const pts = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) pts.push([95 + c * 75, 47 + r * 75]);
  const lines = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
  return { kind: 'square', pts, lines, W: 340, H: 245, lineWord: 'row, column and diagonal' };
}

/** Six-pointed star: 6 tips and 6 inner crossings; each of the 6 lines holds 4 circles. */
function hexagramFigure() {
  const cx = 170, cy = 165, R = 150;
  const pts = [];
  for (let k = 0; k < 6; k++) {
    const a = ((-90 + 60 * k) * Math.PI) / 180;
    pts.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
  }
  for (let k = 0; k < 6; k++) {
    const a = ((-60 + 60 * k) * Math.PI) / 180;
    pts.push([cx + (R / Math.sqrt(3)) * Math.cos(a), cy + (R / Math.sqrt(3)) * Math.sin(a)]);
  }
  const lines = [];
  for (const [a, b] of [[0, 2], [2, 4], [4, 0], [1, 3], [3, 5], [5, 1]]) {
    const [x1, y1] = pts[a], [x2, y2] = pts[b];
    const on = [];
    for (let k = 6; k < 12; k++) {
      const [x, y] = pts[k];
      const cross = Math.abs((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / Math.hypot(x2 - x1, y2 - y1);
      if (cross < 1) on.push(k);
    }
    on.sort((p, q) => Math.hypot(pts[p][0] - x1, pts[p][1] - y1) - Math.hypot(pts[q][0] - x1, pts[q][1] - y1));
    lines.push([a, ...on, b]);
  }
  return { kind: 'star', pts, lines, W: 340, H: 330, lineWord: 'line of 4' };
}

/**
 * Count ways to place each number of `list` once so every line adds up to S (up to `limit`).
 * givens: value per position (0 = blank). With `rng`, tries numbers in random order and gives up
 * (no `first`) after 2000 steps, so the caller can start again.
 */
function countMagic(fig, list, S, givens, limit = 2, rng = null) {
  const P = fig.pts.length;
  const linesOf = Array.from({ length: P }, () => []);
  fig.lines.forEach((ln, k) => ln.forEach((p) => linesOf[p].push(k)));
  const vals = givens.slice();
  const used = new Set(givens.filter(Boolean));
  const asc = list.slice().sort((a, b) => a - b);
  let steps = 0;
  let count = 0;
  let first = null;
  const lineOk = (k) => {
    let s = 0, blank = 0;
    for (const p of fig.lines[k]) if (vals[p]) s += vals[p]; else blank++;
    if (blank === 0) return s === S;
    if (s >= S) return false;
    if (blank === 1) return list.includes(S - s) && !used.has(S - s);
    // The blanks need numbers not used yet: the smallest and the biggest of those bound the line.
    let lo = 0, hi = 0;
    for (let j = 0, got = 0; j < asc.length && got < blank; j++) if (!used.has(asc[j])) { lo += asc[j]; got++; }
    for (let j = asc.length - 1, got = 0; j >= 0 && got < blank; j--) if (!used.has(asc[j])) { hi += asc[j]; got++; }
    return s + lo <= S && s + hi >= S;
  };
  const rec = () => {
    let best = -1, bestFill = -1;
    for (let p = 0; p < P; p++) {
      if (vals[p]) continue;
      // The place on the fullest line next, so lines are checked early.
      const fill = Math.max(...linesOf[p].map((k) => fig.lines[k].filter((q) => vals[q]).length / fig.lines[k].length), 0);
      if (fill > bestFill) { best = p; bestFill = fill; }
    }
    if (best < 0) {
      count++;
      if (!first) first = vals.slice();
      return;
    }
    // A random search that gets stuck gives up, and the caller starts again with a new order.
    if (rng && ++steps > 2000) { count = limit; return; }
    for (const x of rng ? rng.shuffle(list) : list) {
      if (used.has(x)) continue;
      vals[best] = x;
      used.add(x);
      if (linesOf[best].every(lineOk)) rec();
      vals[best] = 0;
      used.delete(x);
      if (count >= limit) return;
    }
  };
  if (fig.lines.every((ln, k) => lineOk(k))) rec();
  return { count, first };
}

/** Level knobs for magic_figures. */
function magicLevel(level, rng) {
  // `totals`: the line totals that have a filling (found once by full search; a search for a total
  // with no filling is slow, so the generator only tries these).
  const to = (n) => [...Array(n).keys()].map((k) => k + 1);
  const T3 = [9, 10, 11, 12], T4 = [17, 19, 20, 21, 23];
  const big = () => rng.pick([
    { fig: hexagramFigure(), list: to(12), totals: [26] },
    { fig: triangleFigure(5), list: to(12), totals: [28, 29, 30, 31, 32, 33, 34, 35, 36, 37] },
  ]);
  switch (level) {
    case 1: return { fig: wheelFigure(2), list: to(5), totals: [8, 9, 10], givens: 4, star: 'line' };
    case 2: return { fig: triangleFigure(3), list: to(6), totals: T3, givens: 4, star: 'line' };
    case 3: return { fig: squareFigure(), list: to(9), totals: [15], givens: 6, star: 'line' };
    case 4: return { fig: wheelFigure(3), list: to(7), totals: [10, 12, 14], givens: 3, star: 'any' };
    case 5: return { fig: triangleFigure(3), list: to(6), totals: T3, givens: 2, star: 'any' };
    case 6: return { fig: triangleFigure(4), list: to(9), totals: T4, givens: 4, star: 'any' };
    case 7: {
      // A magic square of any skip-counting list: every line adds up to 3 times the middle number.
      const a = rng.int(1, 6), d = rng.int(1, 3);
      return { fig: squareFigure(), list: to(9).map((k) => a + d * (k - 1)), totals: [3 * (a + 4 * d)], givens: 2, star: 'deep' };
    }
    case 8: return { fig: triangleFigure(4), list: to(9), totals: T4, givens: 3, star: 'deep' };
    case 9: return { ...big(), givens: 5, star: 'deep' };
    default: return { ...big(), givens: 4, star: 'deep' };
  }
}

/** Draw a magic figure: lines (or a grid for the square), circles, given numbers and the star. */
function drawMagic(fig, givens, st) {
  let out = '';
  if (fig.kind === 'square') {
    for (let p = 0; p < 9; p++) out += rect(fig.pts[p][0] - 37.5, fig.pts[p][1] - 37.5, 75, 75, { fill: CELL, stroke: INK, sw: 2.5 });
  } else {
    for (const ln of fig.lines) {
      const a = fig.pts[ln[0]], b = fig.pts[ln[ln.length - 1]];
      out += line(a[0], a[1], b[0], b[1], { color: SUB, sw: 3 });
    }
    for (const [x, y] of fig.pts) out += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="21" fill="${CELL}" stroke="${INK}" stroke-width="2.5"/>`;
  }
  fig.pts.forEach(([x, y], p) => {
    if (p === st) out += star(x, y, 14);
    else if (givens[p]) out += text(x, y, String(givens[p]), { size: givens[p] > 9 ? 19 : 22 });
  });
  const what = fig.kind === 'square' ? 'A 3 by 3 square' : fig.kind === 'wheel' ? 'A wheel of circles' : fig.kind === 'star' ? 'A six-pointed star of circles' : 'A triangle of circles';
  return svg(fig.W, fig.H, out, `${what} with some numbers. One place has a star.`);
}

/**
 * Magic figures. Each number of a list goes in one place so that every line adds up to the same total.
 * Knobs: 1 = wheel of 5, the star's line has its other numbers; 2 = triangle of 6; 3 = 3x3 magic square;
 * 4-6 = wheel of 7, triangles of 6 and 9 with few givens; 7 = magic square of a skip-counting list;
 * 8 = triangle of 9; 9-10 = six-pointed star (1 to 12, lines of 26) or triangle of 12.
 * From level 7 no line through the star has all its other numbers given.
 */
function generateMagic(rng, level) {
  for (let attempt = 0; attempt < 100; attempt++) {
    const cfg = magicLevel(level, rng);
    const { fig, list } = cfg;
    const P = fig.pts.length;
    const sorted = list.slice().sort((a, b) => a - b);
    let S = 0, sol = null;
    for (let k = 0; k < 40 && !sol; k++) {
      S = rng.pick(cfg.totals);
      sol = countMagic(fig, list, S, new Array(P).fill(0), 1, rng).first;
    }
    if (!sol) continue;
    const givens = sol.slice();
    let left = P;
    for (const p of rng.shuffle([...Array(P).keys()])) {
      if (left <= cfg.givens) break;
      givens[p] = 0;
      if (countMagic(fig, list, S, givens).count === 1) left--;
      else givens[p] = sol[p];
    }
    const lineDone = (p) => fig.lines.some((ln) => ln.includes(p) && ln.every((q) => q === p || givens[q]));
    const cands = [...Array(P).keys()].filter((p) => !givens[p] && (cfg.star === 'line' ? lineDone(p) : cfg.star === 'deep' ? !lineDone(p) : true));
    if (!cands.length) continue;
    const st = rng.pick(cands);
    const value = sol[st];
    // Wrong options: numbers not yet placed (each looks possible), then the total minus a partial line.
    const unplaced = list.filter((x) => !givens.includes(x));
    const partial = fig.lines.filter((ln) => ln.includes(st)).map((ln) => S - ln.filter((q) => q !== st && givens[q]).reduce((a, q) => a + givens[q], 0));
    const { options, answer } = numberChoices(rng, value, rng.shuffle(unplaced).concat(partial), optionCount(level), { min: sorted[0], max: sorted[sorted.length - 1] });
    const fromOne = list.every((x, k) => x === k + 1);
    const listText = fromOne ? `1 to ${list.length}` : list.join(', ');
    const lines = fig.kind === 'square' ? 'Every row, column and diagonal' : fig.kind === 'triangle' ? 'Every side' : 'Every line';
    const prompt = level <= 3
      ? `${lines} adds up to ${S}. Use each number from ${listText} once. Which number goes in the star?`
      : `Use each number ${fromOne ? `from ${listText}` : `in ${listText}`} once. ${lines} adds up to ${S}. Which number goes in the star?`;
    const starLine = fig.lines.find((ln) => ln.includes(st) && ln.every((q) => q === st || givens[q]));
    const hint = cfg.star === 'line'
      ? `Find a line through the star where the other numbers are shown. How much more makes ${S}?`
      : cfg.star === 'deep'
        ? 'Lines that share a place must work together. Try the biggest unplaced number in each spot and see which lines can still reach the total.'
        : `Find a line with only one blank. Then use the numbers left over.`;
    const explanation = starLine
      ? `The line through the star has ${starLine.filter((q) => q !== st).map((q) => givens[q]).join(' + ')} = ${S - value}, and ${S} - ${S - value} = ${value}.`
      : `Only one way places every number so each line makes ${S}, and it puts ${value} in the star.`;
    return {
      prompt, stem: drawMagic(fig, givens, st), options, answer, hint, explanation, layout: 'row',
      meta: { lines: fig.lines, positions: P, list, S, givens, star: st, value },
    };
  }
  throw new Error(`magic_figures level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------
// 6. Deka dots: the boxes around each dot add up to 10
// ---------------------------------------------------------------------------

/** Count deka dot solutions (up to `limit`). dots: lists of cells; side: same digit may not touch. */
function countDeka(R, C, dots, side, givens, limit = 2, rng = null) {
  const N = R * C;
  const nb = neighborTable(R, C);
  const dotsOf = Array.from({ length: N }, () => []);
  dots.forEach((d, k) => d.forEach((c) => dotsOf[c].push(k)));
  const g = givens.map((v) => (v === null ? -1 : v));
  let count = 0;
  let first = null;
  const allowed = (i) => {
    const out = [];
    for (let v = 0; v <= 9; v++) {
      if (side && nb[i].some((x) => g[x] === v)) continue;
      let ok = true;
      for (const k of dotsOf[i]) {
        let s = v, blank = 0;
        for (const c of dots[k]) if (c !== i) { if (g[c] >= 0) s += g[c]; else blank++; }
        if (s > 10 || s + 9 * blank < 10) { ok = false; break; }
      }
      if (ok) out.push(v);
    }
    return out;
  };
  const rec = () => {
    let best = -1, bestVals = null;
    for (let i = 0; i < N; i++) {
      if (g[i] >= 0) continue;
      const vs = allowed(i);
      if (!vs.length) return;
      if (!bestVals || vs.length < bestVals.length) { best = i; bestVals = vs; if (vs.length === 1) break; }
    }
    if (best < 0) {
      count++;
      if (!first) first = g.slice();
      return;
    }
    for (const v of rng ? rng.shuffle(bestVals) : bestVals) {
      g[best] = v;
      rec();
      g[best] = -1;
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first };
}

/** Level knobs for deka_dots. */
function dekaLevel(level) {
  return [
    null,
    { R: 2, C: 2, vertex: 1, edge: 0, side: false, givens: 3, star: 'dot' },
    { R: 2, C: 3, vertex: 1, edge: 0, side: false, givens: 4, star: 'dot' },
    { R: 3, C: 3, vertex: 0.8, edge: 0.25, side: true, givens: 5, star: 'dot' },
    { R: 3, C: 3, vertex: 0.8, edge: 0.25, side: true, givens: 4, star: 'any' },
    { R: 3, C: 4, vertex: 0.8, edge: 0.25, side: true, givens: 5, star: 'any' },
    { R: 3, C: 4, vertex: 0.85, edge: 0.3, side: true, givens: 4, star: 'any' },
    { R: 4, C: 4, vertex: 0.85, edge: 0.3, side: true, givens: 6, star: 'deep' },
    { R: 4, C: 4, vertex: 0.9, edge: 0.35, side: true, givens: 5, star: 'deep' },
    { R: 4, C: 5, vertex: 0.9, edge: 0.35, side: true, givens: 7, star: 'deep' },
    { R: 5, C: 5, vertex: 0.9, edge: 0.35, side: true, givens: 8, star: 'deep' },
  ][level];
}

/**
 * Deka dots. Each box holds a digit 0 to 9; the boxes around each dot add up to 10 (a dot on a corner
 * touches 4 boxes, a dot on a side touches 2), and from level 3 boxes that share a side never hold the
 * same digit. Knobs: 1 = one dot, 4 boxes (make ten); 2 = 2x3; 3-4 = 3x3; 5-6 = 3x4; 7-8 = 4x4;
 * 9 = 4x5; 10 = 5x5, with fewer givens. From level 7 no dot around the star has all its other boxes given.
 */
function generateDeka(rng, level) {
  const cfg = dekaLevel(level);
  const { R, C } = cfg;
  const N = R * C;
  for (let attempt = 0; attempt < 200; attempt++) {
    const dots = [];
    for (let r = 1; r < R; r++) for (let c = 1; c < C; c++) {
      if (rng.chance(cfg.vertex)) dots.push({ kind: 'v', r, c, cells: [(r - 1) * C + c - 1, (r - 1) * C + c, r * C + c - 1, r * C + c] });
    }
    // A side dot never sits on the side of a corner dot's 4 boxes: those two would make 10 and the
    // other two would both be 0 while sharing a side.
    const vAt = (r, c) => dots.some((d) => d.kind === 'v' && d.r === r && d.c === c);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      if (c < C - 1 && !vAt(r, c + 1) && !vAt(r + 1, c + 1) && rng.chance(cfg.edge)) dots.push({ kind: 'h', r, c, cells: [r * C + c, r * C + c + 1] });
      if (r < R - 1 && !vAt(r + 1, c) && !vAt(r + 1, c + 1) && rng.chance(cfg.edge)) dots.push({ kind: 'd', r, c, cells: [r * C + c, (r + 1) * C + c] });
    }
    if (!dots.length) continue;
    // Every box must touch a dot.
    if ([...Array(N).keys()].some((i) => !dots.some((d) => d.cells.includes(i)))) continue;
    const cellLists = dots.map((d) => d.cells);
    const sol = countDeka(R, C, cellLists, true, new Array(N).fill(null), 1, rng).first;
    if (!sol) continue;
    const givens = sol.slice();
    let left = N;
    for (const i of rng.shuffle([...Array(N).keys()])) {
      if (left <= cfg.givens) break;
      givens[i] = null;
      if (countDeka(R, C, cellLists, cfg.side, givens).count === 1) left--;
      else givens[i] = sol[i];
    }
    if (left > cfg.givens + 4) continue;
    const dotDone = (i) => cellLists.some((d) => d.includes(i) && d.every((c) => c === i || givens[c] !== null));
    // Young players never get 0 as the answer.
    const cands = [...Array(N).keys()].filter((i) => givens[i] === null && (level > 2 || sol[i] > 0)
      && (cfg.star === 'dot' ? dotDone(i) : cfg.star === 'deep' ? !dotDone(i) : true));
    if (!cands.length) continue;
    const st = rng.pick(cands);
    const value = sol[st];
    const nb = neighbors(st, R, C);
    const partial = cellLists.filter((d) => d.includes(st)).map((d) => 10 - d.filter((c) => c !== st && givens[c] !== null).reduce((a, c) => a + givens[c], 0));
    const preferred = [...partial, ...nb.map((x) => givens[x]).filter((x) => x !== null)];
    const { options, answer } = numberChoices(rng, value, preferred, optionCount(level), { min: 0, max: 9 });
    const s = Math.min(72, 320 / C, 300 / R);
    const ox = (340 - C * s) / 2, oy = 14;
    let body = drawCells(R, C, s, ox, oy, {
      content: (i, x, y, sz) => (i === st ? star(x + sz / 2, y + sz / 2, sz * 0.28)
        : givens[i] !== null ? text(x + sz / 2, y + sz / 2, String(givens[i]), { size: sz * 0.46 }) : ''),
    });
    for (const d of dots) {
      const x = d.kind === 'v' ? ox + d.c * s : d.kind === 'h' ? ox + (d.c + 1) * s : ox + (d.c + 0.5) * s;
      const y = d.kind === 'v' ? oy + d.r * s : d.kind === 'h' ? oy + (d.r + 0.5) * s : oy + (d.r + 1) * s;
      body += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(s * 0.1).toFixed(1)}" fill="var(--pz-blue)" stroke="${INK}" stroke-width="1.5"/>`;
    }
    const prompt = level <= 2
      ? 'The boxes that touch each dot add up to 10. Which number goes in the star?'
      : 'Put a digit from 0 to 9 in each box. The boxes that touch each dot add up to 10. Boxes that share a side never hold the same digit. Which digit goes in the star?';
    const doneDot = cellLists.find((d) => d.includes(st) && d.every((c) => c === st || givens[c] !== null));
    const hint = cfg.star === 'dot'
      ? 'Find a dot next to the star whose other boxes are filled. How much more makes 10?'
      : 'Find a dot with only one empty box and fill it. Each new digit helps the dots next to it.';
    const explanation = doneDot
      ? `The other boxes at that dot add up to ${10 - value}, and 10 - ${10 - value} = ${value}.`
      : `Only one way fills every box, and it puts ${value} in the star.`;
    return {
      prompt, stem: svg(340, R * s + 28, body, `A ${R} by ${C} grid of boxes with dots on the lines. ${where(st, C)} has a star.`),
      options, answer, hint, explanation, layout: 'row',
      meta: { R, C, dots: cellLists, side: cfg.side, givens, star: st, value },
    };
  }
  throw new Error(`deka_dots level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------
// 7. Factor caves: each number is (open cells seen across) times (open cells seen up and down)
// ---------------------------------------------------------------------------

/** Open cells cell i sees in its row and in its column, itself included. state: 1 = wall. */
function caveSight(n, state, i) {
  const r = Math.floor(i / n), c = i % n;
  let h = 1, v = 1;
  for (let k = c - 1; k >= 0 && state[r * n + k] !== 1; k--) h++;
  for (let k = c + 1; k < n && state[r * n + k] !== 1; k++) h++;
  for (let k = r - 1; k >= 0 && state[k * n + c] !== 1; k--) v++;
  for (let k = r + 1; k < n && state[k * n + c] !== 1; k++) v++;
  return [h, v];
}

/** Are all open cells (state 0, or not 1 when `loose`) joined through non-wall cells? */
function caveConnected(n, state) {
  const N = n * n;
  const start = state.findIndex((x) => x === 0);
  if (start < 0) return true;
  const nb = neighborTable(n, n);
  const seen = new Array(N).fill(false);
  const stack = [start];
  seen[start] = true;
  while (stack.length) {
    const x = stack.pop();
    for (const y of nb[x]) if (!seen[y] && state[y] !== 1) { seen[y] = true; stack.push(y); }
  }
  return state.every((x, i) => x !== 0 || seen[i]);
}

/**
 * Count factor cave solutions (up to `limit`). clues: N values (0 = no clue). open: cells known to be open.
 * Rules: clue cells are open; walls never share a side; all open cells are joined.
 */
function countCave(n, clues, open = [], limit = 2) {
  const N = n * n;
  const nb = neighborTable(n, n);
  const state = new Array(N).fill(-1);
  clues.forEach((v, i) => { if (v) state[i] = 0; });
  for (const i of open) state[i] = 0;
  const clueCells = [...Array(N).keys()].filter((i) => clues[i]);
  const lineClues = Array.from({ length: N }, (_, i) => clueCells.filter((j) => Math.floor(j / n) === Math.floor(i / n) || j % n === i % n));
  const range = (i, dr, dc) => {
    let lo = 0, hi = 0, stillOpen = true;
    let r = Math.floor(i / n) + dr, c = (i % n) + dc;
    while (r >= 0 && r < n && c >= 0 && c < n) {
      const s = state[r * n + c];
      if (s === 1) break;
      if (s === 0 && stillOpen) lo++; else stillOpen = false;
      hi++;
      r += dr; c += dc;
    }
    return [lo, hi];
  };
  const clueOk = (j) => {
    const [l0, l1] = range(j, 0, -1), [r0, r1] = range(j, 0, 1), [u0, u1] = range(j, -1, 0), [d0, d1] = range(j, 1, 0);
    const hmin = 1 + l0 + r0, hmax = 1 + l1 + r1, vmin = 1 + u0 + d0, vmax = 1 + u1 + d1;
    for (let h = hmin; h <= hmax; h++) if (clues[j] % h === 0 && clues[j] / h >= vmin && clues[j] / h <= vmax) return true;
    return false;
  };
  const order = [...Array(N).keys()].filter((i) => state[i] < 0);
  let count = 0;
  let first = null;
  const rec = (k) => {
    if (k === order.length) {
      if (!caveConnected(n, state)) return;
      count++;
      if (!first) first = state.slice();
      return;
    }
    const i = order[k];
    for (const v of [0, 1]) {
      if (v === 1 && nb[i].some((x) => state[x] === 1)) continue;
      state[i] = v;
      if (lineClues[i].every(clueOk) && (v === 0 || caveConnected(n, state))) rec(k + 1);
      state[i] = -1;
      if (count >= limit) return;
    }
  };
  if (clueCells.every(clueOk)) rec(0);
  return { count, first };
}

/** Level knobs for factor_cave. show = walls drawn; ask = row (count across), plus (count across and down), times. */
function caveLevel(level) {
  return [
    null,
    { n: 4, show: true, ask: 'row' },
    { n: 4, show: true, ask: 'plus' },
    { n: 4, show: true, ask: 'times' },
    { n: 4, clues: 6, star: 'any' },
    { n: 5, clues: 8, star: 'any' },
    { n: 5, clues: 6, star: 'any' },
    { n: 5, clues: 6, star: 'deep' },
    { n: 6, clues: 9, star: 'deep' },
    { n: 6, clues: 7, star: 'deep' },
    { n: 7, clues: 9, star: 'deep' },
  ][level];
}

/** Random walls: never side by side, open cells stay joined, about `p` of the cells. */
function randomWalls(rng, n, p) {
  const N = n * n;
  const nb = neighborTable(n, n);
  const state = new Array(N).fill(0);
  for (const i of rng.shuffle([...Array(N).keys()])) {
    if (!rng.chance(p) || nb[i].some((x) => state[x] === 1)) continue;
    state[i] = 1;
    if (!caveConnected(n, state)) state[i] = 0;
  }
  return state;
}

/**
 * Factor caves. Some cells are cave walls. A number counts the open cells it sees across its row
 * (itself included, stopping at walls) times the open cells it sees up and down its column.
 * Knobs: 1-3 = the walls are drawn: count across (1), across plus down (2), across times down (3);
 * 4-10 = the walls are hidden and must be found from the numbers (walls never touch by a side, open
 * cells are all joined), 4x4 up to 7x7. From level 7 no number shares a row or column with the star.
 */
function generateCave(rng, level) {
  const cfg = caveLevel(level);
  const { n } = cfg;
  const N = n * n;
  for (let attempt = 0; attempt < 300; attempt++) {
    const sol = randomWalls(rng, n, 0.32);
    const walls = sol.filter((x) => x === 1).length;
    if (walls < Math.floor(N / 6)) continue;
    const s = Math.min(70, 320 / n);
    const ox = (340 - n * s) / 2, oy = 10;
    if (cfg.show) {
      const cands = [...Array(N).keys()].filter((i) => {
        if (sol[i]) return false;
        const [h, v] = caveSight(n, sol, i);
        return cfg.ask === 'row' ? h >= 2 : h >= 2 && v >= 2;
      });
      if (!cands.length) continue;
      const st = rng.pick(cands);
      const [h, v] = caveSight(n, sol, st);
      const value = cfg.ask === 'row' ? h : cfg.ask === 'plus' ? h + v - 1 : h * v;
      // Wrong options: off by one (the star not counted, or counted twice), and added instead of multiplied.
      const preferred = rng.shuffle(cfg.ask === 'row' ? [h - 1, h + 1, h + 2] : cfg.ask === 'plus' ? [h + v, h + v - 2, h * v] : [h + v - 1, (h - 1) * (v - 1), h * (v + 1), (h + 1) * v]);
      const { options, answer } = numberChoices(rng, value, preferred, optionCount(level), { min: 1 });
      const body = drawCells(n, n, s, ox, oy, {
        fill: (i) => (sol[i] ? WALL : CELL),
        content: (i, x, y, sz) => (i === st ? star(x + sz / 2, y + sz / 2, sz * 0.28) : ''),
      });
      const prompt = cfg.ask === 'row'
        ? 'Count the white cells the star can see to the left and right, up to a blue wall or the edge. Count the star cell too. How many?'
        : cfg.ask === 'plus'
          ? 'Count the white cells the star can see left, right, up and down, up to a blue wall or the edge. Count the star cell once. How many?'
          : 'The star\'s number is (white cells it sees across its row) times (white cells it sees up and down its column), counting itself each time and stopping at blue walls. What is the star\'s number?';
      const explanation = cfg.ask === 'row'
        ? `The star sees ${plural(h, 'white cell')} across its row, itself included.`
        : cfg.ask === 'plus'
          ? `It sees ${h - 1} across and ${v - 1} up and down, plus itself: ${h - 1} + ${v - 1} + 1 = ${value}.`
          : `Across its row it sees ${h} cells and up and down ${v} cells (each counting itself), and ${h} × ${v} = ${value}.`;
      return {
        prompt, options, answer, layout: 'row',
        stem: svg(340, n * s + 20, body, `A ${n} by ${n} cave with blue wall cells. ${where(st, n)} has a star.`),
        hint: 'Move your finger from the star in each direction until you reach a wall or the edge.',
        explanation,
        meta: { n, show: true, ask: cfg.ask, walls: sol, star: st, value },
      };
    }
    const openCells = [...Array(N).keys()].filter((i) => !sol[i]);
    const clues = new Array(N).fill(0);
    for (const i of openCells) clues[i] = caveSight(n, sol, i).reduce((a, x) => a * x, 1);
    if (countCave(n, clues).count !== 1) continue;
    let left = openCells.length;
    for (const i of rng.shuffle(openCells)) {
      if (left <= cfg.clues) break;
      const keep = clues[i];
      clues[i] = 0;
      if (countCave(n, clues).count === 1) left--;
      else clues[i] = keep;
    }
    if (left > cfg.clues + 3) continue;
    const lineClue = (i) => clues.some((v, j) => v && (Math.floor(j / n) === Math.floor(i / n) || j % n === i % n));
    const cands = openCells.filter((i) => !clues[i] && (cfg.star !== 'deep' || !lineClue(i)));
    if (!cands.length) continue;
    const st = rng.pick(cands);
    const [h, v] = caveSight(n, sol, st);
    const value = h * v;
    // Wrong options: added instead of multiplied, itself not counted, and what other open layouts would give.
    const preferred = [h + v - 1, h + v, (h - 1) * (v - 1), h * (v + 1), (h + 1) * v, (h - 1) * v, h * (v - 1)];
    const { options, answer } = numberChoices(rng, value, preferred, optionCount(level), { min: 1, max: n * n });
    const body = drawCells(n, n, s, ox, oy, {
      content: (i, x, y, sz) => (i === st ? star(x + sz / 2, y + sz / 2, sz * 0.28)
        : clues[i] ? text(x + sz / 2, y + sz / 2, String(clues[i]), { size: sz * 0.44 }) : ''),
    });
    return {
      prompt: 'Shade some cells as cave walls. Walls never share a side, all open cells stay joined, and numbered cells and the star are open. Each number is (open cells it sees across its row) times (open cells it sees up and down), counting itself each time. What number belongs in the star?',
      stem: svg(340, n * s + 20, body, `A ${n} by ${n} cave grid with some numbers. ${where(st, n)} has a star.`),
      options, answer, layout: 'row',
      hint: cfg.star === 'deep'
        ? 'Begin with the biggest numbers: they see far, so their rows and columns have few walls. Then place walls where a small number needs them.'
        : 'A number like 1 × something or a prime number tells you one direction is blocked right away. Place those walls first.',
      explanation: `Only one set of walls fits every number. The star then sees ${h} across and ${v} up and down, so its number is ${h} × ${v} = ${value}.`,
      meta: { n, show: false, clues, walls: sol, star: st, value },
    };
  }
  throw new Error(`factor_cave level ${level}: no puzzle found`);
}

export default withHiddenModels([
  { id: 'number_paths', name: 'Number paths', family: 'pencil', generate: generateNumberPaths },
  { id: 'difference_pyramids', name: 'Difference pyramids', family: 'pencil', generate: generatePyramid },
  { id: 'sum_blobs', name: 'Sum blobs', family: 'pencil', generate: generateSumBlobs },
  { id: 'kenken', name: 'Math cages', family: 'pencil', generate: generateKenken },
  { id: 'magic_figures', name: 'Magic figures', family: 'pencil', generate: generateMagic },
  { id: 'deka_dots', name: 'Deka dots', family: 'pencil', generate: generateDeka },
  { id: 'factor_cave', name: 'Factor caves', family: 'pencil', generate: generateCave },
]);

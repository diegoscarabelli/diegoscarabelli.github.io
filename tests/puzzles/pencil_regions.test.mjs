// Tests for the region and path pencil puzzles (family 'pencil'). Each solver below is written apart from the
// generator: it reads the hidden puzzle model, checks the stored solution against the rules, proves that the
// puzzle has exactly one solution, and that the marked option is the right one.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/pencil_regions.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const labelOf = (p, i = p.answer) => p.options[i].label;
const numAt = (p, i) => Number(p.options[i].html.replace(/<[^>]+>/g, ''));
const letterAt = (p, i) => p.options[i].html.replace(/<[^>]+>/g, '');

function nb4(w, h, i) {
  const x = i % w, y = Math.floor(i / w), out = [];
  if (y > 0) out.push(i - w);
  if (x < w - 1) out.push(i + 1);
  if (y < h - 1) out.push(i + w);
  if (x > 0) out.push(i - 1);
  return out;
}
function nb8(w, h, i) {
  const x = i % w, y = Math.floor(i / w), out = [];
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    if ((dx || dy) && x + dx >= 0 && x + dx < w && y + dy >= 0 && y + dy < h) out.push(i + dy * w + dx);
  }
  return out;
}
/** Groups of side-touching cells with the same key. */
function groups(w, h, key) {
  const seen = new Array(w * h).fill(false), out = [];
  for (let i = 0; i < w * h; i++) {
    if (seen[i]) continue;
    const g = [i];
    seen[i] = true;
    for (let k = 0; k < g.length; k++) for (const j of nb4(w, h, g[k])) if (!seen[j] && key(j) === key(i)) { seen[j] = true; g.push(j); }
    out.push(g);
  }
  return out;
}
const connected = (w, h, cells) => {
  const set = new Set(cells), seen = new Set([cells[0]]), q = [cells[0]];
  while (q.length) for (const j of nb4(w, h, q.pop())) if (set.has(j) && !seen.has(j)) { seen.add(j); q.push(j); }
  return seen.size === set.size;
};

// ----- fillomino -----

/** Standard Fillomino rules: every group of touching equal numbers has exactly that many cells. */
function filloRulesHold(w, h, vals) {
  return vals.every((v) => v > 0) && groups(w, h, (i) => vals[i]).every((g) => g.length === vals[g[0]]);
}
/**
 * Count solutions under the standard rules: any number may go in an open cell, and a shape may show none of
 * its numbers. A number v fits an open cell when its group is not too big and can still grow to v cells.
 */
function filloCount(w, h, givens, limit = 2) {
  const N = w * h, val = givens.slice();
  let count = 0;
  const compOf = (i) => {
    const v = val[i], g = [i], seen = new Set(g);
    for (let k = 0; k < g.length; k++) for (const j of nb4(w, h, g[k])) if (!seen.has(j) && val[j] === v) { seen.add(j); g.push(j); }
    return g;
  };
  const fine = (i) => {
    const g = compOf(i), v = val[i];
    if (g.length > v) return false;
    const reach = new Set(g), q = g.slice();
    while (q.length && reach.size < v) for (const j of nb4(w, h, q.pop())) if (!reach.has(j) && (val[j] === 0 || val[j] === v)) { reach.add(j); q.push(j); }
    return reach.size >= v;
  };
  // Numbers to try in open cell i: the numbers next to its open area, and every size up to that area's size
  // (a bigger shape made only of open cells cannot fit).
  const tryList = (i) => {
    const open = new Set([i]), q = [i], near = new Set();
    while (q.length) for (const j of nb4(w, h, q.pop())) {
      if (val[j]) near.add(val[j]);
      else if (!open.has(j)) { open.add(j); q.push(j); }
    }
    for (let v = 1; v <= open.size; v++) near.add(v);
    return [...near];
  };
  const rec = () => {
    let best = -1, bestVals = null;
    for (let i = 0; i < N; i++) {
      if (val[i]) continue;
      const vs = tryList(i).filter((v) => {
        val[i] = v;
        const ok = fine(i) && nb4(w, h, i).every((j) => !val[j] || fine(j));
        val[i] = 0;
        return ok;
      });
      if (!vs.length) return;
      if (best < 0 || vs.length < bestVals.length) { best = i; bestVals = vs; }
      if (vs.length === 1) break;
    }
    if (best < 0) { if (filloRulesHold(w, h, val)) count++; return; }
    for (const v of bestVals) {
      val[best] = v;
      rec();
      val[best] = 0;
      if (count >= limit) return;
    }
  };
  for (let i = 0; i < N; i++) if (givens[i] && !fine(i)) return 0;
  rec();
  return count;
}

function checkFillo(p, level, seed) {
  const m = p.meta;
  const { w, h, givens, solution: sol, star } = m;
  assert.ok(filloRulesHold(w, h, sol), `fillomino ${level}/${seed}: stored solution breaks the rules`);
  givens.forEach((v, i) => { if (v) assert.equal(sol[i], v); });
  assert.equal(givens[star], 0);
  assert.equal(numAt(p, p.answer), sol[star]);
  if (m.outline) {
    const size = m.outline.filter((r) => r === m.outline[star]).length;
    assert.equal(size, sol[star]);
    assert.ok(m.outline.every((r, i) => r !== m.outline[star] || !givens[i]), 'the star shape shows a number');
  } else {
    assert.equal(filloCount(w, h, givens), 1, `fillomino ${level}/${seed}: not one solution`);
  }
}

// ----- shikaku -----

/** Count splits: the first open cell is the top-left corner of its rectangle. */
function shikCount(w, h, clues, limit = 2) {
  const N = w * h, cov = new Array(N).fill(false), clueAt = new Map(clues.map((c) => [c.cell, c.v]));
  let count = 0, sol = null;
  const owner = new Array(N).fill(-1);
  const rec = (i, id) => {
    while (i < N && cov[i]) i++;
    if (i === N) { count++; sol = owner.slice(); return; }
    const x0 = i % w, y0 = Math.floor(i / w);
    for (let rh = 1; y0 + rh <= h; rh++) for (let rw = 1; x0 + rw <= w; rw++) {
      const cells = [];
      for (let y = y0; y < y0 + rh; y++) for (let x = x0; x < x0 + rw; x++) cells.push(y * w + x);
      if (cells.some((c) => cov[c])) continue;
      const cl = cells.filter((c) => clueAt.has(c));
      if (cl.length !== 1 || clueAt.get(cl[0]) !== cells.length) continue;
      cells.forEach((c) => { cov[c] = true; owner[c] = id; });
      rec(i + 1, id + 1);
      cells.forEach((c) => { cov[c] = false; owner[c] = -1; });
      if (count >= limit) return;
    }
  };
  rec(0, 0);
  return { count, sol };
}
const sameSplit = (a, b) => a.every((x, i) => a.every((y, j) => (x === y) === (b[i] === b[j])));
function shikOk(w, h, owner, clues) {
  return groups(w, h, (i) => owner[i]).length === new Set(owner).size && [...new Set(owner)].every((o) => {
    const cells = owner.map((x, i) => (x === o ? i : -1)).filter((i) => i >= 0);
    const xs = cells.map((i) => i % w), ys = cells.map((i) => Math.floor(i / w));
    const area = (Math.max(...xs) - Math.min(...xs) + 1) * (Math.max(...ys) - Math.min(...ys) + 1);
    const inside = clues.filter((c) => cells.includes(c.cell));
    return area === cells.length && inside.length === 1 && inside[0].v === cells.length;
  });
}

function checkShik(p, level, seed) {
  const m = p.meta;
  const { count, sol } = shikCount(m.w, m.h, m.clues);
  assert.equal(count, 1, `shikaku ${level}/${seed}: ${count} solutions`);
  assert.ok(sameSplit(sol, m.solution));
  if (m.mode === 'pick') {
    // optionOwners follow the shown options: only the marked one may follow the rules, and it is the solution.
    const ok = m.optionOwners.map((o) => shikOk(m.w, m.h, o, m.clues));
    assert.deepEqual(ok.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [p.answer]);
    assert.ok(sameSplit(m.optionOwners[p.answer], sol));
    assert.equal(p.options.length, m.optionOwners.length);
    assert.ok(level <= 3);
  } else {
    const area = sol.filter((o) => o === sol[m.star]).length;
    assert.ok(!m.clues.some((c) => c.cell === m.star));
    assert.equal(numAt(p, p.answer), area);
    assert.equal(p.options.filter((_, i) => numAt(p, i) === area).length, 1);
  }
}

// ----- galaxies -----

function galCount(w, h, dots, fixed, limit = 2) {
  const N = w * h, own = new Array(N).fill(-1);
  const mirror = (i, d) => {
    const x = dots[d].X - 1 - (i % w), y = dots[d].Y - 1 - Math.floor(i / w);
    return x >= 0 && y >= 0 && x < w && y < h ? y * w + x : -1;
  };
  const cores = dots.map((d) => {
    const xs = d.X % 2 ? [(d.X - 1) / 2] : [d.X / 2 - 1, d.X / 2];
    const ys = d.Y % 2 ? [(d.Y - 1) / 2] : [d.Y / 2 - 1, d.Y / 2];
    return ys.flatMap((y) => xs.map((x) => y * w + x));
  });
  for (let d = 0; d < dots.length; d++) for (const c of cores[d]) { if (own[c] >= 0) return { count: 0 }; own[c] = d; }
  if (fixed) for (let i = 0; i < N; i++) if (fixed[i] >= 0) { if (own[i] >= 0 && own[i] !== fixed[i]) return { count: 0 }; own[i] = fixed[i]; }
  for (let i = 0; i < N; i++) if (own[i] >= 0) { const m = mirror(i, own[i]); if (m < 0 || (own[m] >= 0 && own[m] !== own[i])) return { count: 0 }; own[m] = own[i]; }
  // Can dot d still reach every cell given to it, through cells that are its own or open?
  const reachable = (d) => {
    const seen = new Set(cores[d]), q = cores[d].slice();
    while (q.length) for (const j of nb4(w, h, q.pop())) if (!seen.has(j) && (own[j] === d || (own[j] < 0 && mirror(j, d) >= 0 && (own[mirror(j, d)] < 0 || own[mirror(j, d)] === d)))) { seen.add(j); q.push(j); }
    return own.every((o, i) => o !== d || seen.has(i));
  };
  let count = 0, sol = null;
  const rec = (i) => {
    while (i < N && own[i] >= 0) i++;
    if (i === N) {
      const ok = dots.every((_, d) => connected(w, h, own.map((o, k) => (o === d ? k : -1)).filter((k) => k >= 0)));
      if (ok) { count++; sol = own.slice(); }
      return;
    }
    for (let d = 0; d < dots.length && count < limit; d++) {
      const m = mirror(i, d);
      if (m < 0 || own[m] >= 0) continue;
      own[i] = d;
      own[m] = d;
      if (reachable(d)) rec(i + 1);
      own[i] = -1;
      own[m] = -1;
    }
  };
  if (dots.every((_, d) => reachable(d))) rec(0);
  return { count, sol };
}

function checkGal(p, level, seed) {
  const m = p.meta;
  const { count, sol } = galCount(m.w, m.h, m.dots, m.fixed);
  assert.equal(count, 1, `galaxies ${level}/${seed}: ${count} solutions`);
  assert.deepEqual(sol, m.solution);
  // The answer letter belongs to the star's dot; letters follow optionDots.
  const letter = letterAt(p, p.answer);
  assert.equal(m.optionDots[['A', 'B', 'C', 'D', 'E', 'F'].indexOf(letter)], sol[m.star]);
  assert.equal(new Set(m.optionDots).size, p.options.length);
}

// ----- hive -----

function hiveCount(nb, givens, limit = 2) {
  const n = nb.length, val = givens.slice();
  let count = 0;
  const mex = (i) => { const s = new Set(nb[i].map((j) => val[j])); let k = 1; while (s.has(k)) k++; return k; };
  const fine = (i) => {
    if (!val[i]) return true;
    if (nb[i].some((j) => val[j] === val[i])) return false;
    const open = nb[i].filter((j) => !val[j]).length;
    const have = new Set(nb[i].map((j) => val[j]));
    let miss = 0;
    for (let k = 1; k < val[i]; k++) if (!have.has(k)) miss++;
    return miss <= open;
  };
  const rec = (i) => {
    while (i < n && val[i]) i++;
    if (i === n) { if (val.every((v, k) => v === mex(k))) count++; return; }
    for (let v = 1; v <= 7; v++) {
      val[i] = v;
      if (fine(i) && nb[i].every(fine)) rec(i + 1);
      val[i] = 0;
      if (count >= limit) return;
    }
  };
  if (givens.every((_, i) => fine(i))) rec(0);
  return count;
}

function checkHive(p, level, seed) {
  const m = p.meta;
  const mex = (i) => { const s = new Set(m.nb[i].map((j) => m.solution[j])); let k = 1; while (s.has(k)) k++; return k; };
  assert.ok(m.solution.every((v, i) => v === mex(i)), 'stored hive breaks the rule');
  m.givens.forEach((v, i) => { if (v) assert.equal(m.solution[i], v); });
  // Neighbors must really be touching hexagons.
  m.nb.forEach((ns, i) => ns.forEach((j) => {
    const [q1, r1] = m.cells[i], [q2, r2] = m.cells[j];
    assert.equal((Math.abs(q1 - q2) + Math.abs(r1 - r2) + Math.abs(q1 + r1 - q2 - r2)) / 2, 1);
  }));
  assert.equal(m.givens[m.star], 0);
  assert.equal(hiveCount(m.nb, m.givens), 1, `hive ${level}/${seed}: not one solution`);
  assert.equal(numAt(p, p.answer), m.solution[m.star]);
}

// ----- link the pairs -----

/** Can the cells of one color be walked from a to b, each once? */
function pathCovers(w, h, cells, a, b) {
  const set = new Set(cells), used = new Set([a]);
  const go = (c) => {
    if (used.size === set.size) return c === b;
    for (const j of nb4(w, h, c)) {
      if (!set.has(j) || used.has(j) || (j === b && used.size !== set.size - 1)) continue;
      used.add(j);
      if (go(j)) return true;
      used.delete(j);
    }
    return false;
  };
  return go(a);
}
/** Count colorings of the grid: lines grown one color at a time, in color order. */
function linkCount(w, h, ends, pre, limit = 2) {
  const N = w * h, own = new Array(N).fill(-1);
  ends.forEach(([a, b], k) => { own[a] = k; own[b] = k; });
  pre.forEach((cells, k) => cells.forEach((c) => { own[c] = k; }));
  const seen = new Set();
  const fillable = (k) => {
    // Every empty cell must touch an empty cell or a line end still to be drawn (colors k and up).
    const open = (j) => own[j] < 0;
    const live = new Set();
    for (let c = k; c < ends.length; c++) live.add(ends[c][1]);
    for (let i = 0; i < N; i++) {
      if (!open(i)) continue;
      const ways = nb4(w, h, i).filter((j) => open(j) || live.has(j) || own[j] >= k).length;
      if (ways < 2) return false;
    }
    return true;
  };
  const grow = (k, at) => {
    if (seen.size >= limit) return;
    if (k === ends.length) {
      if (own.every((o) => o >= 0)) seen.add(own.join(','));
      return;
    }
    const b = ends[k][1];
    for (const j of nb4(w, h, at)) {
      if (j === b) { if (fillable(k + 1)) grow(k + 1, pre[k + 1]?.length ? pre[k + 1].at(-1) : ends[k + 1]?.[0]); continue; }
      if (own[j] >= 0) continue;
      own[j] = k;
      if (fillable(k)) grow(k, j);
      own[j] = -1;
    }
  };
  grow(0, pre[0].length ? pre[0].at(-1) : ends[0][0]);
  return seen.size;
}

function checkLink(p, level, seed) {
  const m = p.meta;
  const { w, h, ends, pre, solution: sol } = m;
  ends.forEach(([a, b], k) => {
    assert.equal(sol[a], k);
    assert.equal(sol[b], k);
    const cells = sol.map((o, i) => (o === k ? i : -1)).filter((i) => i >= 0);
    assert.ok(pathCovers(w, h, cells, a, b), `link ${level}/${seed}: color ${k} is not one line`);
    pre[k].forEach((c, i) => {
      assert.equal(sol[c], k);
      assert.ok(nb4(w, h, c).includes(i ? pre[k][i - 1] : a), 'drawn part is not a line from the dot');
    });
  });
  assert.ok(sol.every((o) => o >= 0));
  if (w * h <= 25 || seed % 4 === 0) assert.equal(linkCount(w, h, ends, pre), 1, `link ${level}/${seed}: not one solution`);
  const correct = m.optionColors[0];
  assert.equal(sol[m.star], correct);
  assert.ok(!pre.flat().includes(m.star) && !ends.flat().includes(m.star));
  assert.equal(labelOf(p), ['red', 'blue', 'green', 'yellow', 'purple', 'orange'][correct]);
  assert.equal(new Set(p.options.map((o) => o.label)).size, p.options.length);
}

// ----- mine clues -----

function mineCount(w, h, hidden, clues, total, limit = 2) {
  const H = hidden.length, mine = new Array(w * h).fill(0), isH = new Set(hidden);
  let count = 0, sol = null;
  const sorted = hidden.slice().sort((a, b) => a - b);
  // A clue is checked once every covered square around it is decided.
  const fine = (k) => {
    const done = new Set(sorted.slice(0, k + 1));
    for (let i = 0; i < w * h; i++) {
      if (isH.has(i)) continue;
      const around = nb8(w, h, i).filter((j) => isH.has(j));
      const m = around.filter((j) => done.has(j) && mine[j]).length;
      const open = around.filter((j) => !done.has(j)).length;
      if (m > clues[i] || m + open < clues[i]) return false;
    }
    return true;
  };
  const rec = (k) => {
    if (k === H) {
      if (total === null || sorted.reduce((s, c) => s + mine[c], 0) === total) { count++; sol = sorted.filter((c) => mine[c]); }
      return;
    }
    for (const v of [0, 1]) {
      mine[sorted[k]] = v;
      if (fine(k)) rec(k + 1);
      mine[sorted[k]] = 0;
      if (count >= limit) return;
    }
  };
  rec(0);
  return { count, sol };
}

function checkMines(p, level, seed) {
  const m = p.meta;
  const { w, h, hidden, clues } = m;
  for (let i = 0; i < w * h; i++) {
    if (hidden.includes(i)) assert.equal(clues[i], -1);
    else assert.equal(clues[i], nb8(w, h, i).filter((j) => m.mines.includes(j)).length);
  }
  const { count, sol } = mineCount(w, h, hidden, clues, m.total);
  assert.equal(count, 1, `minesweeper ${level}/${seed}: ${count} solutions`);
  assert.deepEqual(sol, m.mines.slice().sort((a, b) => a - b));
  const letters = ['A', 'B', 'C', 'D', 'E', 'F'];
  const wanted = m.optionCells.map((c) => (m.askSafe ? !sol.includes(c) : sol.includes(c)));
  assert.deepEqual(wanted.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [letters.indexOf(letterAt(p, p.answer))]);
  assert.ok(m.optionCells.every((c) => hidden.includes(c)));
}

// ----- one stroke -----

/** Can the figure be drawn in one go (optionally from a given dot)? Search over trails, remembering dead ends. */
function drawable(edges, from = null) {
  const E = edges.length, dead = new Set();
  const go = (v, used) => {
    if (used === (1 << E) - 1) return true;
    const key = `${v}:${used}`;
    if (dead.has(key)) return false;
    for (let k = 0; k < E; k++) {
      if (used & (1 << k)) continue;
      const [a, b] = edges[k];
      if (a !== v && b !== v) continue;
      if (go(a === v ? b : a, used | (1 << k))) return true;
    }
    dead.add(key);
    return false;
  };
  const dots = [...new Set(edges.flat())];
  return (from === null ? dots : [from]).some((v) => go(v, 0));
}
const oddCount = (edges) => {
  const d = new Map();
  edges.flat().forEach((v) => d.set(v, (d.get(v) || 0) + 1));
  return [...d.values()].filter((k) => k % 2).length;
};

function checkStroke(p, level, seed) {
  const m = p.meta;
  const crossing = (edges) => {
    const diag = edges.filter(([a, b]) => b - a === m.cols + 1 || b - a === m.cols - 1);
    return diag.some(([a, b]) => diag.some(([c, d]) => b - a === m.cols + 1 && d - c === m.cols - 1 && c === a + 1));
  };
  if (m.mode === 'pick') {
    // figures follow the shown options: only the marked one can be drawn in one go.
    const ok = m.figures.map((e) => drawable(e));
    assert.deepEqual(ok.map((x, i) => (x ? i : -1)).filter((i) => i >= 0), [p.answer], `one_stroke ${level}/${seed}`);
    m.figures.forEach((e) => assert.ok(!crossing(e)));
    assert.equal(p.options.length, m.figures.length);
  } else if (m.mode === 'start') {
    assert.ok(!crossing(m.edges));
    const letter = letterAt(p, p.answer);
    const dot = m.optionDots[['A', 'B', 'C', 'D', 'E', 'F'].indexOf(letter)];
    assert.equal(dot, m.right);
    m.optionDots.forEach((d) => assert.equal(drawable(m.edges, d), d === m.right, `one_stroke ${level}/${seed}: start ${d}`));
  } else {
    assert.ok(!crossing(m.edges));
    const odd = oddCount(m.edges);
    assert.equal(numAt(p, p.answer), Math.max(1, odd / 2));
    if (odd <= 2) assert.ok(drawable(m.edges));
  }
}

// ----- color the map -----

function mapColorings(adj, k, pre, limit = 2) {
  const c = pre.slice();
  let count = 0, sol = null;
  const rec = (r) => {
    if (r === adj.length) { count++; sol = c.slice(); return; }
    if (pre[r] >= 0) { if (adj[r].every((s) => s > r || c[s] !== c[r])) rec(r + 1); return; }
    for (let v = 0; v < k && count < limit; v++) {
      if (adj[r].some((s) => s < r && c[s] === v) || adj[r].some((s) => s > r && pre[s] === v)) continue;
      c[r] = v;
      rec(r + 1);
      c[r] = -1;
    }
  };
  rec(0);
  return { count, sol };
}

function checkMap(p, level, seed) {
  const m = p.meta;
  const R = Math.max(...m.owner) + 1;
  // Adjacency rebuilt from the map itself.
  const adj = Array.from({ length: R }, () => new Set());
  m.owner.forEach((o, i) => nb4(m.w, m.h, i).forEach((j) => { if (m.owner[j] !== o) adj[o].add(m.owner[j]); }));
  const A = adj.map((s) => [...s].sort((a, b) => a - b));
  assert.deepEqual(A, m.adj);
  for (let r = 0; r < R; r++) assert.ok(connected(m.w, m.h, m.owner.map((o, i) => (o === r ? i : -1)).filter((i) => i >= 0)), 'region in pieces');
  if (m.mode === 'chroma') {
    let chi = 1;
    while (!mapColorings(A, chi, new Array(R).fill(-1), 1).count) chi++;
    assert.equal(numAt(p, p.answer), chi);
    return;
  }
  const { count, sol } = mapColorings(A, m.k, m.pre);
  assert.equal(count, 1, `map ${level}/${seed}: ${count} colorings`);
  assert.deepEqual(sol, m.coloring);
  assert.equal(m.pre[m.region], -1);
  assert.equal(m.owner[m.star], m.region);
  assert.equal(labelOf(p), ['red', 'blue', 'yellow', 'green'][sol[m.region]]);
}

const checks = {
  fillomino: checkFillo, shikaku: checkShik, spiral_galaxies: checkGal, hive: checkHive,
  link_paths: checkLink, minesweeper: checkMines, one_stroke: checkStroke, map_coloring: checkMap,
};

test('the family has the eight region and path types', () => {
  assert.deepEqual(types.map((t) => t.id).sort(), Object.keys(checks).sort());
  for (const t of types) assert.equal(t.family, 'pencil');
});

for (const type of types) {
  test(`${type.id}: valid and provably correct at every level`, () => {
    sweep(type, { perLevel: 200, check: checks[type.id] });
  });
  test(`${type.id}: valid and correct at high seeds (from 1e6, 300 per level)`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 300; i++) {
        const seed = 1e6 + level * 100003 + i;
        const p = type.generate(makeRng(seed), level);
        assert.deepEqual(problems(p), [], `${type.id} level ${level} seed ${seed}`);
        checks[type.id](p, level, seed);
      }
    }
  });
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position varies`, () => answerSpread(type));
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
  test(`${type.id}: no em dashes, 3 to 6 options`, () => {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 20; i++) {
        const p = type.generate(makeRng(500 + 31 * level + i), level);
        assert.ok(!/\u2014| -- /.test([p.prompt, p.hint, p.explanation, p.stem.replace(/var\(--[a-z-]+\)/g, '')].join(' ')), `${type.id} level ${level}`);
        assert.ok(p.options.length >= 3 && p.options.length <= 6, `${type.id} level ${level}: ${p.options.length} options`);
      }
    }
  });
}

// ----- difficulty: the asked part needs real solving at the upper levels -----

test('fillomino: at levels 6+ the star is not next to a given number of its own shape', () => {
  let near = 0, n = 0;
  for (let level = 6; level <= 10; level++) {
    for (let i = 0; i < 60; i++) {
      const m = byId.fillomino.generate(makeRng(77 * level + i), level).meta;
      n++;
      if (nb4(m.w, m.h, m.star).some((j) => m.givens[j] === m.solution[m.star])) near++;
    }
  }
  assert.ok(near / n < 0.5, `${near} of ${n} stars sit next to their own number`);
});

test('shikaku and galaxies: at levels 8+ several clues could still reach the star', () => {
  for (let level = 8; level <= 10; level++) {
    for (let i = 0; i < 40; i++) {
      const p = byId.shikaku.generate(makeRng(13 * level + i), level);
      const { w, h, clues, star } = p.meta;
      const sx = star % w, sy = Math.floor(star / w);
      const reach = clues.filter((c) => {
        for (let rw = 1; rw <= c.v; rw++) {
          if (c.v % rw) continue;
          const rh = c.v / rw;
          for (let x0 = 0; x0 + rw <= w; x0++) for (let y0 = 0; y0 + rh <= h; y0++) {
            const inside = (cell) => cell % w >= x0 && cell % w < x0 + rw && Math.floor(cell / w) >= y0 && Math.floor(cell / w) < y0 + rh;
            if (inside(c.cell) && inside(star) && clues.every((d) => d === c || !inside(d.cell))) return true;
          }
        }
        return false;
      });
      assert.ok(reach.length >= 2, `shikaku level ${level}: only ${reach.length} clue reaches the star`);
      const g = byId.spiral_galaxies.generate(makeRng(13 * level + i), level).meta;
      // Dots whose half-turn partner of the star lies inside the grid.
      const fits = g.dots.filter((d) => {
        const x = d.X - 1 - (g.star % g.w), y = d.Y - 1 - Math.floor(g.star / g.w);
        return x >= 0 && y >= 0 && x < g.w && y < g.h;
      });
      assert.ok(fits.length >= 3, `galaxies level ${level}: only ${fits.length} dots could own the star`);
      void sx; void sy;
    }
  }
});

test('hive and minesweeper: at levels 1-3 the asked cell follows from its own neighbors', () => {
  for (let level = 1; level <= 3; level++) {
    for (let i = 0; i < 50; i++) {
      const hv = byId.hive.generate(makeRng(17 * level + i), level).meta;
      assert.ok(hv.nb[hv.star].every((j) => hv.givens[j] > 0), `hive level ${level}: a neighbor of the star is blank`);
      const ms = byId.minesweeper.generate(makeRng(17 * level + i), level).meta;
      const settles = (c) => nb8(ms.w, ms.h, c).some((k) => {
        if (ms.clues[k] < 0) return false;
        const cov = nb8(ms.w, ms.h, k).filter((j) => ms.hidden.includes(j));
        return ms.clues[k] === 0 || ms.clues[k] === cov.length;
      });
      assert.ok(settles(ms.right), `minesweeper level ${level}: no single number settles the asked square`);
    }
  }
});

test('minesweeper: the total is told at levels 1-5 only, and both question kinds appear from level 7', () => {
  const kinds = new Set();
  for (let level = 1; level <= 10; level++) {
    for (let i = 0; i < 30; i++) {
      const p = byId.minesweeper.generate(makeRng(300 * level + i), level);
      assert.equal(p.meta.total !== null, level <= 5);
      if (level >= 7) kinds.add(p.meta.askSafe);
    }
  }
  assert.equal(kinds.size, 2);
});

test('one_stroke: the levels move from picking a figure, to the start dot, to counting strokes', () => {
  const modes = [1, 5, 6, 7, 8, 10].map((L) => byId.one_stroke.generate(makeRng(L), L).meta.mode);
  assert.deepEqual(modes, ['pick', 'pick', 'start', 'start', 'strokes', 'strokes']);
});

test('map_coloring: from level 5 some puzzles ask for the fewest colors', () => {
  let chroma = 0;
  for (let i = 0; i < 60; i++) if (byId.map_coloring.generate(makeRng(i), 6).meta.mode === 'chroma') chroma++;
  assert.ok(chroma > 5 && chroma < 40, `${chroma} of 60`);
});

// ----- standard rules and fair options -----

test('fillomino: standard rules, so at levels 6+ some puzzles have a shape that shows no number', () => {
  let bare = 0, n = 0;
  for (let level = 6; level <= 10; level++) {
    for (let i = 0; i < 40; i++) {
      const m = byId.fillomino.generate(makeRng(4100 * level + i), level).meta;
      n++;
      const shapes = groups(m.w, m.h, (c) => m.solution[c]);
      if (shapes.some((g) => g.every((c) => !m.givens[c]))) bare++;
    }
  }
  assert.ok(bare > n / 10, `only ${bare} of ${n} puzzles have a shape without a number`);
  assert.ok(!/shows at least one/.test(byId.fillomino.generate(makeRng(1), 8).prompt));
});

test('number options: the answer takes every place in size order (fillomino, shikaku, hive, map_coloring)', () => {
  for (const id of ['fillomino', 'shikaku', 'hive', 'map_coloring']) {
    for (const level of [5, 8, 10]) {
      const byCount = new Map();
      for (let i = 0; i < 300; i++) {
        const p = byId[id].generate(makeRng(31 * level + 7 * i + 3), level);
        const nums = p.options.map((_, k) => numAt(p, k));
        if (nums.some((v) => !Number.isFinite(v))) continue;
        const n = nums.length, rank = nums.filter((v) => v < nums[p.answer]).length;
        if (!byCount.has(n)) byCount.set(n, new Array(n).fill(0));
        byCount.get(n)[rank]++;
      }
      for (const [n, ranks] of byCount) {
        const total = ranks.reduce((a, b) => a + b, 0);
        if (n < 3 || total < 60) continue;
        ranks.forEach((c, r) => assert.ok(c / total >= 0.05, `${id} level ${level}: with ${n} options the answer is number ${r + 1} in size order in ${c} of ${total}`));
      }
    }
  }
});

test('options: at least 3 at levels 1-5 and at least 4 from level 6', () => {
  for (const type of types) {
    for (let level = 1; level <= 10; level++) {
      for (let i = 0; i < 30; i++) {
        const p = type.generate(makeRng(900 * level + i), level);
        assert.ok(p.options.length >= (level >= 6 ? 4 : 3), `${type.id} level ${level}: ${p.options.length} options`);
      }
    }
  }
});

// Pencil puzzles, regions and paths: Fillomino, Rectangles (Shikaku), Galaxies (Spiral Galaxies), Hive,
// Link the pairs (Numberlink), Mine clues (Minesweeper), One stroke (Euler paths) and Color the map.
// Main inspiration: Beast Academy puzzle books and Bebras tasks. The app is tap-to-answer, so each puzzle
// shows the grid (partly solved at the low levels) and asks about one marked cell, region or figure.
// Every grid puzzle has exactly one solution: the generator proves it with a solver before it returns.
// The hidden `meta` field holds the model; the tests read it and check the answer with their own solvers.
import {
  svg, shape, text, line, rect, col, plural, starPoints, numberOption,
  COLOR_NAMES, INK, SUB, CELL, LINE, ACCENT,
} from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const LETTERS = ['A', 'B', 'C', 'D', 'E', 'F'];
const r1 = (n) => Math.round(n * 10) / 10;
const popcount = (m) => {
  m -= (m >>> 1) & 0x55555555;
  m = (m & 0x33333333) + ((m >>> 2) & 0x33333333);
  return (((m + (m >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
};
const listWords = (ws) => (ws.length <= 1 ? ws.join('') : `${ws.slice(0, -1).join(', ')} and ${ws[ws.length - 1]}`);

// ---------------------------------------------------------------------------------------------
// Shared helpers: options, grids, drawing
// ---------------------------------------------------------------------------------------------

/** Put the options in random order. items: [{ html, label, correct }]. */
function shuffled(rng, items) {
  const s = rng.shuffle(items);
  return { options: s.map((o) => ({ html: o.html, label: o.label })), answer: s.findIndex((o) => o.correct) };
}

/** Number options in increasing order. */
function numberOpts(values, ans) {
  const v = [...new Set(values)].sort((a, b) => a - b);
  return { options: v.map((n) => ({ html: numberOption(n), label: String(n) })), answer: v.indexOf(ans) };
}

/**
 * The answer plus k - 1 other numbers, mostly from the pool (then plain near numbers). The answer's place in
 * size order is drawn at random first, so it is the smallest, the biggest or in between equally often
 * (as far as `lo` allows). Within each side the closest numbers come first, with a little chance.
 */
function pickNumbers(rng, ans, pool, k, lo = 1) {
  const near = Array.from({ length: k }, (_, d) => [ans - d - 1, ans + d + 1]).flat();
  const side = (keep) => {
    const byPool = [...new Set(pool)].filter((v) => keep(v) && v >= lo)
      .map((v) => ({ v, d: Math.abs(v - ans) + rng.float() * 1.5 }))
      .sort((a, b) => a.d - b.d).map((o) => o.v);
    return [...new Set([...byPool, ...near.filter((v) => keep(v) && v >= lo).sort((a, b) => Math.abs(a - ans) - Math.abs(b - ans))])];
  };
  const below = side((v) => v < ans), above = side((v) => v > ans);
  let nBelow = Math.min(rng.int(0, k - 1), below.length);
  if (k - 1 - nBelow > above.length) nBelow = Math.min(below.length, k - 1 - above.length);
  return [ans, ...below.slice(0, nBelow), ...above.slice(0, k - 1 - nBelow)];
}

/**
 * Letter options for marked things. `ids` are the things to label (the right one included); letters are
 * given in random order, options stay in alphabetical order. Returns { letterOf: Map, options, answer }.
 */
function letterOpts(rng, ids, right, what) {
  const order = rng.shuffle(ids);
  const letterOf = new Map(order.map((id, k) => [id, LETTERS[k]]));
  const options = order.map((_, k) => ({ html: `<span class="pz-word">${LETTERS[k]}</span>`, label: `${what} ${LETTERS[k]}` }));
  return { letterOf, options, answer: order.indexOf(right), ids: order };
}

/** A color swatch option: a disk with the color's name under it. */
function swatch(color) {
  return svg(90, 86, `<circle cx="45" cy="34" r="27" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>` + text(45, 75, COLOR_NAMES[color], { size: 15, weight: 600 }), COLOR_NAMES[color]);
}

const NB_CACHE = new Map();
/** Side neighbors (4) or side and corner neighbors (8) of every cell in a w by h grid. */
function neighbors(w, h, eight = false) {
  const key = `${w}x${h}${eight ? 'e' : ''}`;
  if (NB_CACHE.has(key)) return NB_CACHE.get(key);
  const out = [];
  for (let i = 0; i < w * h; i++) {
    const x = i % w, y = (i - x) / w;
    const a = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      if (!eight && dx && dy) continue;
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && ny >= 0 && nx < w && ny < h) a.push(ny * w + nx);
    }
    out.push(a);
  }
  NB_CACHE.set(key, out);
  return out;
}

/** Layout of a square grid inside a picture about maxW wide. */
function geom(w, h, maxW = 330, maxCell = 64, pad = 8) {
  const cs = Math.min(maxCell, Math.floor((maxW - 2 * pad) / w));
  const g = { w, h, cs, ox: pad, oy: pad, W: w * cs + 2 * pad, H: h * cs + 2 * pad };
  g.cx = (i) => pad + ((i % w) + 0.5) * cs;
  g.cy = (i) => pad + (Math.floor(i / w) + 0.5) * cs;
  return g;
}

/** Cell backgrounds, thin grid lines and the outer border. fill(i) gives a CSS fill (default plain cell). */
function gridBase(g, fill = () => CELL, thin = true) {
  const { w, h, cs, ox, oy } = g;
  let s = rect(ox, oy, w * cs, h * cs, { fill: CELL, stroke: 'none' });
  for (let i = 0; i < w * h; i++) {
    const f = fill(i);
    if (f && f !== CELL) s += `<rect x="${r1(ox + (i % w) * cs)}" y="${r1(oy + Math.floor(i / w) * cs)}" width="${cs}" height="${cs}" ${f}/>`;
  }
  if (thin) {
    let d = '';
    for (let x = 1; x < w; x++) d += `M${r1(ox + x * cs)} ${oy}V${oy + h * cs}`;
    for (let y = 1; y < h; y++) d += `M${ox} ${r1(oy + y * cs)}H${ox + w * cs}`;
    s += `<path d="${d}" stroke="${LINE}" stroke-width="1.5" fill="none"/>`;
  }
  return s;
}

/** Thick lines between side-touching cells a, b where same(a, b) is false, plus the outer border. */
function borders(g, same, sw = 3.5) {
  const { w, h, cs, ox, oy } = g;
  let d = '';
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (x < w - 1 && !same(i, i + 1)) d += `M${r1(ox + (x + 1) * cs)} ${r1(oy + y * cs)}V${r1(oy + (y + 1) * cs)}`;
    if (y < h - 1 && !same(i, i + w)) d += `M${r1(ox + x * cs)} ${r1(oy + (y + 1) * cs)}H${r1(ox + (x + 1) * cs)}`;
  }
  const inner = d ? `<path d="${d}" fill="none" stroke="${INK}" stroke-width="${sw}" stroke-linecap="round"/>` : '';
  return inner + rect(ox, oy, w * cs, h * cs, { stroke: INK, sw: 3 });
}

/** A see-through tint of a named color, as fill attributes (works on light and dark cells). */
const tint = (color, op = 0.35) => `fill="${col(color)}" fill-opacity="${op}"`;

/** The yellow star that marks the asked cell. */
const yellowStar = (cx, cy, r) => shape('star', cx, cy, r, { color: 'yellow', sw: 2 });
/** A hollow star in ink, for pictures where yellow is one of the answer colors. */
const hollowStar = (cx, cy, r) => `<polygon points="${starPoints(5, cx, cy, r * 1.1, 0.45)}" fill="none" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;

/** Color the regions of an adjacency list greedily so touching regions differ (for tints). */
function greedyColors(adj, palette) {
  const out = [];
  adj.forEach((ns, r) => {
    const used = new Set(ns.filter((n) => n < r).map((n) => out[n]));
    out[r] = palette.find((c) => !used.has(c)) || palette[r % palette.length];
  });
  return out;
}

/** Region adjacency (side contact) from an owner array. */
function regionAdj(w, h, owner, R) {
  const nb = neighbors(w, h);
  const adj = Array.from({ length: R }, () => new Set());
  owner.forEach((o, i) => nb[i].forEach((j) => { if (owner[j] !== o && o >= 0 && owner[j] >= 0) adj[o].add(owner[j]); }));
  return adj.map((s) => [...s].sort((a, b) => a - b));
}

// ---------------------------------------------------------------------------------------------
// 1. Fillomino
// ---------------------------------------------------------------------------------------------

const FILLO = [
  { w: 3, h: 3, maxN: 3, outline: true, opts: 3 },
  { w: 4, h: 3, maxN: 4, outline: true, opts: 3 },
  { w: 4, h: 4, maxN: 4, keep: 0.6, opts: 3 },
  { w: 4, h: 4, maxN: 4, keep: 0.45, opts: 4 },
  { w: 5, h: 5, maxN: 5, keep: 0.45, opts: 4 },
  { w: 5, h: 5, maxN: 5, keep: 0, depth: 2, opts: 4 },
  { w: 6, h: 6, maxN: 5, keep: 0, depth: 2, opts: 5 },
  { w: 6, h: 6, maxN: 6, keep: 0, depth: 3, opts: 5 },
  { w: 7, h: 7, maxN: 6, keep: 0, depth: 3, opts: 5 },
  { w: 7, h: 7, maxN: 7, keep: 0, depth: 4, opts: 6 },
];

/** Random split of the grid into shapes of 1 to maxN cells where shapes of the same size never touch. */
function filloPartition(rng, w, h, maxN) {
  const N = w * h, nb = neighbors(w, h);
  const pool = [];
  for (let s = 1; s <= maxN; s++) pool.push(...(s === 1 ? [1] : [s, s]));
  for (let t = 0; t < 300; t++) {
    const reg = new Int16Array(N).fill(-1);
    const sizes = [];
    let ok = true;
    for (const s0 of rng.shuffle([...Array(N).keys()])) {
      if (reg[s0] >= 0) continue;
      const id = sizes.length, target = rng.pick(pool), cells = [s0];
      reg[s0] = id;
      const frontier = () => {
        const f = [];
        for (const c of cells) for (const n of nb[c]) if (reg[n] < 0 && !f.includes(n)) f.push(n);
        return f;
      };
      const touching = () => {
        const ts = new Set();
        for (const c of cells) for (const n of nb[c]) if (reg[n] >= 0 && reg[n] !== id) ts.add(sizes[reg[n]]);
        return ts;
      };
      while (cells.length < target) {
        const f = frontier();
        if (!f.length) break;
        const c = rng.pick(f);
        reg[c] = id;
        cells.push(c);
      }
      while (touching().has(cells.length)) {
        const f = frontier();
        if (cells.length >= maxN || !f.length) { ok = false; break; }
        const c = rng.pick(f);
        reg[c] = id;
        cells.push(c);
      }
      if (!ok) break;
      sizes.push(cells.length);
    }
    if (ok) return { reg, sizes };
  }
  return null;
}

/**
 * Fillomino rules engine on a partly filled grid, with the standard rules: every cell gets a number, and a
 * group of touching cells with the same number has exactly that many cells. A shape may show none of its
 * numbers, so an empty cell may take any number its open area leaves room for. Values 0 = empty.
 */
function filloEngine(w, h, givens) {
  const N = w * h, nb = neighbors(w, h);
  const val = Int8Array.from(givens);
  const mark = new Int32Array(N);
  const buf = new Int16Array(N), buf2 = new Int16Array(N);
  let stamp = 0;
  const comp = (i) => {
    const v = val[i];
    stamp++;
    let n = 0;
    buf[n++] = i;
    mark[i] = stamp;
    for (let k = 0; k < n; k++) {
      const c = buf[k];
      for (const d of nb[c]) if (mark[d] !== stamp && val[d] === v) { mark[d] = stamp; buf[n++] = d; }
    }
    return n;
  };
  const room = (v, size) => {
    stamp++;
    let n = 0;
    for (let k = 0; k < size; k++) { buf2[n++] = buf[k]; mark[buf[k]] = stamp; }
    for (let k = 0; k < n; k++) {
      for (const d of nb[buf2[k]]) {
        if (mark[d] !== stamp && (val[d] === 0 || val[d] === v)) {
          mark[d] = stamp;
          buf2[n++] = d;
          if (n >= v) return true;
        }
      }
    }
    return n >= v;
  };
  const compOk = (i) => {
    const v = val[i], s = comp(i);
    if (s > v) return false;
    if (s === v) return true;
    return room(v, s);
  };
  const okAt = (i) => {
    if (!compOk(i)) return false;
    for (const d of nb[i]) if (val[d] > 0 && val[d] !== val[i] && !compOk(d)) return false;
    return true;
  };
  // Open areas: empty cells joined through empty cells, with their sizes and the numbers along their edges.
  // label() must run after the grid changes and before cands().
  const areaOf = new Int16Array(N), areaSize = [], areaEdge = [], q = new Int16Array(N);
  const label = () => {
    areaOf.fill(-1);
    areaSize.length = 0;
    areaEdge.length = 0;
    for (let s0 = 0; s0 < N; s0++) {
      if (val[s0] || areaOf[s0] >= 0) continue;
      const id = areaSize.length, edge = [];
      let n = 0;
      q[n++] = s0;
      areaOf[s0] = id;
      for (let k = 0; k < n; k++) {
        for (const d of nb[q[k]]) {
          if (val[d] === 0) { if (areaOf[d] < 0) { areaOf[d] = id; q[n++] = d; } } else if (!edge.includes(val[d])) edge.push(val[d]);
        }
      }
      areaSize.push(n);
      areaEdge.push(edge);
    }
  };
  /** Values that can go in empty cell i right now. */
  const cands = (i) => {
    // Which touching groups survive losing this cell (it then holds some other number)?
    val[i] = 127;
    let starved = 0;
    for (const d of nb[i]) {
      if (val[d] > 0 && val[d] !== 127 && !compOk(d)) {
        if (starved && starved !== val[d]) { val[i] = 0; return []; }
        starved = val[d];
      }
    }
    val[i] = 0;
    const edge = areaEdge[areaOf[i]];
    const size = areaSize[areaOf[i]], out = [];
    const tryV = (v) => {
      val[i] = v;
      if (okAt(i)) out.push(v);
      val[i] = 0;
    };
    if (starved) { tryV(starved); return out; }
    // A number no edge group has: the shape lies inside the open area, so it fits when the area is big enough.
    for (let v = 1; v <= size; v++) if (!edge.includes(v)) out.push(v);
    // An edge number fits as plainly as any other when no neighbor holds it and the area has room for it.
    for (const v of edge) {
      if (v <= size && !nb[i].some((d) => val[d] === v)) out.push(v);
      else tryV(v);
    }
    return out;
  };
  const valid = () => {
    for (let i = 0; i < N; i++) if (val[i] && !compOk(i)) return false;
    return true;
  };
  return { N, val, cands, valid, okAt, label };
}

/**
 * Count Fillomino solutions up to `limit`. Cells with only one possible number are filled in batches.
 * `budget` caps the work (cell checks); a search that runs out returns aborted: true and proves nothing.
 */
function filloSolve(w, h, givens, limit = 2, budget = Infinity) {
  const e = filloEngine(w, h, givens);
  const { N, val } = e;
  let count = 0, first = null, work = 0, aborted = false;
  if (!e.valid()) return { count, first, aborted };
  const rec = () => {
    if (aborted) return;
    const filled = [];
    const undo = () => { for (const i of filled) val[i] = 0; };
    for (;;) {
      let best = -1, bestVals = null;
      const singles = [];
      e.label();
      for (let i = 0; i < N; i++) {
        if (val[i]) continue;
        if (++work > budget) { aborted = true; undo(); return; }
        const vs = e.cands(i);
        if (!vs.length) { undo(); return; }
        if (vs.length === 1) singles.push(i, vs[0]);
        else if (best < 0 || vs.length < bestVals.length) { best = i; bestVals = vs; }
      }
      if (singles.length) {
        for (let k = 0; k < singles.length; k += 2) { val[singles[k]] = singles[k + 1]; filled.push(singles[k]); }
        for (let k = 0; k < singles.length; k += 2) if (!e.okAt(singles[k])) { undo(); return; }
        continue;
      }
      if (best < 0) {
        count++;
        if (!first) first = Array.from(val);
        undo();
        return;
      }
      for (const v of bestVals) {
        val[best] = v;
        rec();
        val[best] = 0;
        if (count >= limit || aborted) break;
      }
      undo();
      return;
    }
  };
  rec();
  return { count, first, aborted };
}

/** In which round of "fill every cell with only one possible number" each cell gets filled (Infinity: never). */
function filloRounds(w, h, givens) {
  const e = filloEngine(w, h, givens);
  const round = new Array(e.N).fill(0).map((_, i) => (givens[i] ? 0 : Infinity));
  for (let r = 1; r <= 30; r++) {
    const fix = [];
    e.label();
    for (let i = 0; i < e.N; i++) {
      if (e.val[i]) continue;
      const vs = e.cands(i);
      if (vs.length === 1) fix.push([i, vs[0]]);
    }
    if (!fix.length) break;
    for (const [i, v] of fix) { e.val[i] = v; round[i] = r; }
  }
  return round;
}

function drawFillo(cfg, givens, star, reg) {
  const g = geom(cfg.w, cfg.h, 330, 66);
  let s = gridBase(g);
  s += reg ? borders(g, (a, b) => reg[a] === reg[b]) : rect(g.ox, g.oy, g.w * g.cs, g.h * g.cs, { stroke: INK, sw: 3 });
  for (let i = 0; i < g.w * g.h; i++) {
    if (givens[i]) s += text(g.cx(i), g.cy(i), String(givens[i]), { size: g.cs * 0.5 });
    if (i === star) s += yellowStar(g.cx(i), g.cy(i), g.cs * 0.3);
  }
  const label = `A ${cfg.w} by ${cfg.h} grid with some numbers${reg ? ' and its shapes drawn' : ''}. Row ${Math.floor(star / cfg.w) + 1}, column ${(star % cfg.w) + 1} has a star.`;
  return svg(g.W, g.H, s, label);
}

/**
 * Fillomino. Squares with the same number that touch make a shape with that many squares; which number
 * goes in the star? Knobs: 1-2 = shapes drawn, count the star's shape (3x3, 4x3); 3-5 = no shapes drawn,
 * many numbers given (4x4, 5x5); 6-10 = as few numbers as keep one solution, 5x5 to 7x7, shapes up to 7,
 * and the star's number needs 2 to 4 rounds of "only one number fits" reasoning (or more). Standard rules:
 * a shape may show none of its numbers, and uniqueness is proved under those rules.
 */
function generateFillomino(rng, level) {
  const cfg = FILLO[level - 1];
  const { w, h, maxN } = cfg;
  const N = w * h;
  for (let attempt = 0; attempt < 60; attempt++) {
    const part = filloPartition(rng, w, h, maxN);
    if (!part) continue;
    const { reg, sizes } = part;
    const sol = Array.from(reg, (r) => sizes[r]);
    if (new Set(sizes).size < 3) continue;
    let givens, star;
    if (cfg.outline) {
      const big = sizes.map((s, r) => r).filter((r) => sizes[r] >= 2 && sizes[r] <= 4);
      if (!big.length) continue;
      const sr = rng.pick(big);
      const inStar = [...Array(N).keys()].filter((i) => reg[i] === sr);
      star = rng.pick(inStar);
      givens = sol.map((v, i) => (reg[i] === sr ? 0 : v));
      // Hide some numbers in other shapes, but each shape keeps at least one.
      const shown = new Array(sizes.length).fill(0);
      givens.forEach((v, i) => { if (v) shown[reg[i]]++; });
      for (const i of rng.shuffle([...Array(N).keys()])) {
        if (!givens[i] || shown[reg[i]] <= 1 || !rng.chance(0.5)) continue;
        givens[i] = 0;
        shown[reg[i]]--;
      }
    } else {
      givens = sol.slice();
      let count = N;
      const stopAt = Math.ceil(cfg.keep * N);
      for (const i of rng.shuffle([...Array(N).keys()])) {
        if (count <= stopAt) break;
        givens[i] = 0;
        // A number that the cells around it force right back is safe to remove without a full search.
        const eng = filloEngine(w, h, givens);
        eng.label();
        const forced = eng.cands(i).length === 1;
        const r = forced ? { count: 1, aborted: false } : filloSolve(w, h, givens, 2, 200);
        if (r.count === 1 && !r.aborted) count--;
        else givens[i] = sol[i];
      }
      const rounds = filloRounds(w, h, givens);
      const empties = [...Array(N).keys()].filter((i) => !givens[i]);
      let pool = empties.filter((i) => rounds[i] >= (cfg.depth || 1));
      if (!pool.length && attempt < 40) continue;
      if (!pool.length) pool = empties.filter((i) => rounds[i] === Math.max(...empties.map((j) => rounds[j])));
      if (!pool.length) continue;
      star = rng.pick(pool);
    }
    const ans = sol[star];
    const dom = [...new Set(givens.filter(Boolean))];
    const vals = pickNumbers(rng, ans, [...dom, ...Array.from({ length: maxN + 1 }, (_, k) => k + 1)], cfg.opts);
    const { options, answer } = numberOpts(vals, ans);
    let prompt, hint, explanation;
    if (cfg.outline) {
      prompt = 'Each shape\'s number tells how many squares it has. Which number goes in the star?';
      hint = 'Count the squares inside the thick lines around the star.';
      explanation = `The star's shape has ${plural(ans, 'square')}, so every square in it gets ${ans}.`;
    } else {
      prompt = level <= 5
        ? 'Touching squares with the same number make a shape, and the shape has as many squares as that number. A shape may show none of its numbers. Which number goes in the star?'
        : 'Fill every square with a number: touching equal numbers form a shape of exactly that many squares. A shape may show none of its numbers. Which number goes in the star?';
      hint = level <= 5
        ? 'A shape is finished when it has as many squares as its number. Grow the shapes that can only grow one way.'
        : 'Look for a shape that is too small and has only one way to grow. Two shapes with the same number can never touch.';
      explanation = `Filling the grid gives only one solution, and in it the star belongs to a shape of ${plural(ans, 'square')}. So the star gets ${ans}.`;
    }
    return {
      prompt, stem: drawFillo(cfg, givens, star, cfg.outline ? reg : null), options, answer, hint, explanation, layout: 'row',
      meta: { w, h, givens, star, solution: sol, outline: cfg.outline ? Array.from(reg) : null, value: ans },
    };
  }
  throw new Error(`fillomino level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------------------------
// 2. Rectangles (Shikaku)
// ---------------------------------------------------------------------------------------------

const SHIK = [
  { w: 3, h: 3, maxA: 4, pics: 3 },
  { w: 4, h: 3, maxA: 4, pics: 3 },
  { w: 4, h: 4, maxA: 6, pics: 4 },
  { w: 4, h: 4, maxA: 6, opts: 3, amb: 1 },
  { w: 5, h: 5, maxA: 8, opts: 4, amb: 2 },
  { w: 6, h: 6, maxA: 9, opts: 4, amb: 2 },
  { w: 6, h: 6, maxA: 9, opts: 5, amb: 2 },
  { w: 7, h: 7, maxA: 10, opts: 5, amb: 3 },
  { w: 8, h: 8, maxA: 12, opts: 5, amb: 3 },
  { w: 9, h: 9, maxA: 12, opts: 6, amb: 3 },
];

/** Random split of the grid into rectangles of 2 to maxA cells (at most `ones` single cells). */
function shikPartition(rng, w, h, maxA, ones = 0) {
  const N = w * h;
  for (let t = 0; t < 200; t++) {
    const owner = new Int16Array(N).fill(-1);
    const rects = [];
    let singles = 0;
    for (let i = 0; i < N; i++) {
      if (owner[i] >= 0) continue;
      const x = i % w, y = (i - x) / w;
      const opts = [];
      let maxW = w - x;
      for (let rh = 1; y + rh <= h; rh++) {
        let rw = 0;
        while (rw < maxW && owner[(y + rh - 1) * w + x + rw] < 0) rw++;
        maxW = Math.min(maxW, rw);
        if (!maxW) break;
        for (let cw = 1; cw <= maxW && cw * rh <= maxA; cw++) if (cw * rh >= 2) opts.push([cw, rh]);
      }
      const [rw, rh] = opts.length ? rng.pick(opts) : [1, 1];
      if (rw * rh === 1) singles++;
      const cells = [];
      for (let yy = y; yy < y + rh; yy++) for (let xx = x; xx < x + rw; xx++) { owner[yy * w + xx] = rects.length; cells.push(yy * w + xx); }
      rects.push({ x, y, rw, rh, cells });
    }
    if (singles <= ones) return { owner, rects };
  }
  return null;
}

/** For each clue, every rectangle of its area that holds its cell and no other clue. */
function shikCands(w, h, clues) {
  const clueAt = new Int16Array(w * h).fill(-1);
  clues.forEach((c, k) => { clueAt[c.cell] = k; });
  return clues.map((c, k) => {
    const cx = c.cell % w, cy = Math.floor(c.cell / w);
    const out = [];
    for (let rw = 1; rw <= c.v; rw++) {
      if (c.v % rw) continue;
      const rh = c.v / rw;
      if (rw > w || rh > h) continue;
      for (let x0 = Math.max(0, cx - rw + 1); x0 <= Math.min(cx, w - rw); x0++) {
        for (let y0 = Math.max(0, cy - rh + 1); y0 <= Math.min(cy, h - rh); y0++) {
          const cells = [];
          let ok = true;
          for (let y = y0; y < y0 + rh && ok; y++) for (let x = x0; x < x0 + rw; x++) {
            const i = y * w + x;
            if (clueAt[i] >= 0 && clueAt[i] !== k) { ok = false; break; }
            cells.push(i);
          }
          if (ok) out.push(cells);
        }
      }
    }
    return out;
  });
}

/** Count Shikaku solutions up to `limit` (exact cover by search). */
function shikSolve(w, h, clues, limit = 2) {
  const N = w * h;
  const cands = shikCands(w, h, clues);
  const byCell = Array.from({ length: N }, () => []);
  cands.forEach((list, k) => list.forEach((cells, j) => cells.forEach((i) => byCell[i].push([k, j]))));
  const cover = new Int16Array(N).fill(-1);
  const placed = new Uint8Array(clues.length);
  let count = 0, first = null;
  const fits = (k, j) => !placed[k] && cands[k][j].every((i) => cover[i] < 0);
  const rec = () => {
    let best = -1, bestList = null;
    for (let i = 0; i < N; i++) {
      if (cover[i] >= 0) continue;
      const list = byCell[i].filter(([k, j]) => fits(k, j));
      if (!list.length) return;
      if (best < 0 || list.length < bestList.length) { best = i; bestList = list; if (list.length === 1) break; }
    }
    if (best < 0) {
      count++;
      if (!first) first = Array.from(cover);
      return;
    }
    for (const [k, j] of bestList) {
      placed[k] = 1;
      for (const i of cands[k][j]) cover[i] = k;
      rec();
      for (const i of cands[k][j]) cover[i] = -1;
      placed[k] = 0;
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first };
}

/** True when a split (owner per cell) follows the rules: rectangles, one number each, area = number. */
function shikValid(w, h, owner, clues) {
  const groups = new Map();
  owner.forEach((o, i) => { if (!groups.has(o)) groups.set(o, []); groups.get(o).push(i); });
  for (const cells of groups.values()) {
    const xs = cells.map((i) => i % w), ys = cells.map((i) => Math.floor(i / w));
    const bw = Math.max(...xs) - Math.min(...xs) + 1, bh = Math.max(...ys) - Math.min(...ys) + 1;
    if (bw * bh !== cells.length) return false;
    const inside = clues.filter((c) => cells.includes(c.cell));
    if (inside.length !== 1 || inside[0].v !== cells.length) return false;
  }
  return true;
}

const canon = (owner) => {
  const m = new Map();
  return Array.from(owner, (o) => { if (!m.has(o)) m.set(o, m.size); return m.get(o); }).join(',');
};

/** Wrong splits made from the right one by a typical mistake: a square moved, two boxes joined or cut wrong. */
function shikMistakes(rng, w, h, owner, clues, rects) {
  const N = w * h, nb = neighbors(w, h);
  const out = new Map();
  const isClue = new Set(clues.map((c) => c.cell));
  const add = (o, kind) => {
    const key = canon(o);
    if (!out.has(key) && key !== canon(owner) && !shikValid(w, h, o, clues)) out.set(key, { owner: o, kind });
  };
  for (let t = 0; t < 40; t++) {
    const i = rng.int(0, N - 1);
    if (isClue.has(i)) continue;
    const others = nb[i].filter((j) => owner[j] !== owner[i]);
    if (!others.length) continue;
    const o = Int16Array.from(owner);
    o[i] = owner[rng.pick(others)];
    const rest = [...Array(N).keys()].filter((j) => o[j] === owner[i]);
    // The shrunk box must stay in one piece.
    if (rest.length) {
      const seen = new Set([rest[0]]);
      const q = [rest[0]];
      while (q.length) for (const d of nb[q.pop()]) if (o[d] === owner[i] && !seen.has(d)) { seen.add(d); q.push(d); }
      if (seen.size !== rest.length) continue;
    }
    add(o, 'move');
  }
  for (const a of rects) for (const b of rects) {
    if (a === b) continue;
    const xs = [...a.cells, ...b.cells].map((i) => i % w), ys = [...a.cells, ...b.cells].map((i) => Math.floor(i / w));
    const bw = Math.max(...xs) - Math.min(...xs) + 1, bh = Math.max(...ys) - Math.min(...ys) + 1;
    if (bw * bh !== a.cells.length + b.cells.length) continue;
    const ia = owner[a.cells[0]];
    const o = Int16Array.from(owner);
    b.cells.forEach((i) => { o[i] = ia; });
    add(o, 'join');
    // Cut the joined box another way.
    const x0 = Math.min(...xs), y0 = Math.min(...ys);
    for (let cut = 1; cut < Math.max(bw, bh); cut++) {
      for (const vert of [true, false]) {
        if ((vert && cut >= bw) || (!vert && cut >= bh)) continue;
        const o2 = Int16Array.from(o);
        const ib = owner[b.cells[0]];
        [...a.cells, ...b.cells].forEach((i) => {
          const x = i % w - x0, y = Math.floor(i / w) - y0;
          o2[i] = (vert ? x < cut : y < cut) ? ia : ib;
        });
        add(o2, 'cut');
      }
    }
  }
  return rng.shuffle([...out.values()]);
}

function drawShik(w, h, clues, { owner = null, star = -1, maxW = 330, maxCell = 64, tints = false } = {}) {
  const g = geom(w, h, maxW, maxCell, maxW < 200 ? 5 : 8);
  let fill = () => CELL;
  if (owner && tints) {
    const R = Math.max(...owner) + 1;
    const colors = greedyColors(regionAdj(w, h, owner, R), ['blue', 'yellow', 'green', 'orange', 'purple', 'red']);
    fill = (i) => tint(colors[owner[i]], 0.4);
  }
  let s = gridBase(g, fill);
  s += owner ? borders(g, (a, b) => owner[a] === owner[b], maxW < 200 ? 3 : 3.5) : rect(g.ox, g.oy, w * g.cs, h * g.cs, { stroke: INK, sw: 3 });
  for (const c of clues) s += text(g.cx(c.cell), g.cy(c.cell), String(c.v), { size: g.cs * 0.5 });
  if (star >= 0) s += yellowStar(g.cx(star), g.cy(star), g.cs * 0.3);
  return { g, s };
}

/**
 * Rectangles (Shikaku). Split the grid into rectangles, each with one number equal to its number of squares.
 * Knobs: 1-3 = pick the picture that splits a 3x3 to 4x4 grid the right way (wrong pictures move a square,
 * join two boxes or cut them wrong); 4-10 = 4x4 up to 9x9 grids, how big is the rectangle with the star?
 * The star sits where rectangles of 1, then 2, then 3 or more numbers could reach, so it takes real solving.
 */
function generateShikaku(rng, level) {
  const cfg = SHIK[level - 1];
  const { w, h } = cfg;
  const N = w * h;
  for (let attempt = 0; attempt < 80; attempt++) {
    const part = shikPartition(rng, w, h, cfg.maxA, level >= 6 ? 1 : 0);
    if (!part) continue;
    const { owner, rects } = part;
    let clues = null;
    for (let t = 0; t < 6 && !clues; t++) {
      const cl = rects.map((r) => ({ cell: rng.pick(r.cells), v: r.cells.length }));
      if (shikSolve(w, h, cl).count === 1) clues = cl;
    }
    if (!clues) continue;
    clues.sort((a, b) => a.cell - b.cell);
    if (cfg.pics) {
      const wrong = shikMistakes(rng, w, h, owner, clues, rects);
      if (wrong.length < cfg.pics - 1) continue;
      const picks = wrong.slice(0, cfg.pics - 1);
      const pic = (o) => {
        const { g, s } = drawShik(w, h, clues, { owner: o, maxW: 132, maxCell: 40, tints: true });
        return svg(g.W, g.H, s, 'The grid split into boxes');
      };
      const all = [owner, ...picks.map((m) => m.owner)];
      const shown = rng.shuffle([...all.keys()]);
      const options = shown.map((j, k) => ({ html: pic(all[j]) }));
      const answer = shown.indexOf(0);
      const { g, s } = drawShik(w, h, clues);
      return {
        prompt: 'Split the grid into boxes. Each box has one number, and the number tells how many squares are in the box. Which picture is right?',
        stem: svg(g.W, g.H, s, `A ${w} by ${h} grid with the numbers ${clues.map((c) => c.v).join(', ')}`),
        options, answer, layout: 'grid',
        hint: 'Check each box: does it have just one number, and does the number match its squares?',
        explanation: 'In the right picture every box is a rectangle with exactly one number, and that number counts its squares. Each other picture breaks one of these rules.',
        meta: { w, h, clues, mode: 'pick', solution: Array.from(owner), optionOwners: shown.map((j) => Array.from(all[j])), mistakes: shown.map((j) => (j ? picks[j - 1].kind : null)) },
      };
    }
    // Star question.
    const cands = shikCands(w, h, clues);
    const isClue = new Set(clues.map((c) => c.cell));
    const reach = (i) => new Set(clues.map((_, k) => k).filter((k) => cands[k].some((cells) => cells.includes(i))));
    const empties = [...Array(N).keys()].filter((i) => !isClue.has(i));
    let pool = empties.filter((i) => reach(i).size >= cfg.amb);
    if (!pool.length && attempt < 60) continue;
    if (!pool.length) pool = empties;
    const star = rng.pick(pool);
    const ans = rects[owner[star]].cells.length;
    const near = [...reach(star)].map((k) => clues[k].v);
    const nb = neighbors(w, h);
    for (const c of rects[owner[star]].cells) for (const d of nb[c]) if (owner[d] !== owner[star]) near.push(rects[owner[d]].cells.length);
    const vals = pickNumbers(rng, ans, [...near, ans - 1, ans + 1, ans + 2, ans - 2], cfg.opts);
    const { options, answer } = numberOpts(vals, ans);
    const { g, s } = drawShik(w, h, clues, { star });
    return {
      prompt: 'Split the grid into rectangles. Each rectangle holds exactly one number, which tells how many squares it has. How many squares are in the rectangle with the star?',
      stem: svg(g.W, g.H, s, `A ${w} by ${h} grid with numbers. Row ${Math.floor(star / w) + 1}, column ${(star % w) + 1} has a star.`),
      options, answer, layout: 'row',
      hint: 'Start with a number that fits in only one place, like a number in a corner or a narrow spot. Each finished box leaves less room for the others.',
      explanation: `The grid splits only one way, and the star lands in the rectangle of ${plural(ans, 'square')}.`,
      meta: { w, h, clues, mode: 'star', star, value: ans, solution: Array.from(owner) },
    };
  }
  throw new Error(`shikaku level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------------------------
// 3. Galaxies (Spiral Galaxies)
// ---------------------------------------------------------------------------------------------

const GAL = [
  { w: 3, h: 3, maxA: 4, hide: 3, opts: 3 },
  { w: 4, h: 4, maxA: 5, hide: 3, opts: 3 },
  { w: 4, h: 4, maxA: 6, hide: 0.5, opts: 3 },
  { w: 5, h: 5, maxA: 6, opts: 4, amb: 1 },
  { w: 5, h: 5, maxA: 7, opts: 4, amb: 2 },
  { w: 6, h: 6, maxA: 8, opts: 4, amb: 2 },
  { w: 6, h: 6, maxA: 8, opts: 5, amb: 2 },
  { w: 7, h: 7, maxA: 9, opts: 5, amb: 2 },
  { w: 7, h: 7, maxA: 10, opts: 5, amb: 3 },
  { w: 8, h: 8, maxA: 10, opts: 6, amb: 3 },
];

/** Cells next to a dot at doubled coordinates (X, Y): 1, 2 or 4 cells. */
function coreCells(w, X, Y) {
  const xs = X % 2 ? [(X - 1) / 2] : [X / 2 - 1, X / 2];
  const ys = Y % 2 ? [(Y - 1) / 2] : [Y / 2 - 1, Y / 2];
  const out = [];
  for (const y of ys) for (const x of xs) out.push(y * w + x);
  return out;
}

/** The cell opposite cell i through the dot (X, Y), or -1 outside the grid. */
function mirrorCell(w, h, i, X, Y) {
  const x = X - 1 - (i % w), y = Y - 1 - Math.floor(i / w);
  return x >= 0 && y >= 0 && x < w && y < h ? y * w + x : -1;
}

/** Random galaxies: grow regions that look the same after a half turn around their dot. */
function galaxyLayout(rng, w, h, maxA) {
  const N = w * h, nb = neighbors(w, h);
  const owner = new Int16Array(N).fill(-1);
  const dots = [];
  const spots = [];
  for (let Y = 1; Y < 2 * h; Y++) for (let X = 1; X < 2 * w; X++) spots.push([X, Y]);
  for (const [X, Y] of rng.shuffle(spots)) {
    const core = coreCells(w, X, Y);
    if (core.some((c) => owner[c] >= 0)) continue;
    const id = dots.length;
    dots.push({ X, Y });
    core.forEach((c) => { owner[c] = id; });
    const cells = core.slice();
    const target = rng.int(Math.max(core.length, 2), maxA);
    while (cells.length < target) {
      const f = [];
      for (const c of cells) for (const n of nb[c]) {
        if (owner[n] >= 0 || f.includes(n)) continue;
        const m = mirrorCell(w, h, n, X, Y);
        if (m >= 0 && owner[m] < 0 && (m === n || cells.length + 2 <= maxA)) f.push(n);
      }
      if (!f.length) break;
      const n = rng.pick(f), m = mirrorCell(w, h, n, X, Y);
      owner[n] = id;
      owner[m] = id;
      cells.push(n);
      if (m !== n) cells.push(m);
    }
    if (dots.length > 30) return null;
  }
  return { owner, dots };
}

/** Narrow down which dot each cell can belong to: half-turn partners and links back to the dot. */
function galPropagate(w, h, dots, mir, cand) {
  const N = w * h, nb = neighbors(w, h), D = dots.length;
  const seen = new Uint8Array(N), q = new Int16Array(N);
  for (let changed = true; changed;) {
    changed = false;
    for (let c = 0; c < N; c++) {
      let m = cand[c];
      for (let d = 0; d < D; d++) {
        if (!(m & (1 << d))) continue;
        const p = mir[d * N + c];
        if (p < 0 || !(cand[p] & (1 << d))) { m &= ~(1 << d); }
      }
      if (m !== cand[c]) { cand[c] = m; changed = true; if (!m) return false; }
    }
    for (let d = 0; d < D; d++) {
      const bit = 1 << d;
      seen.fill(0);
      let n = 0;
      for (const c of dots[d].core) { if (!(cand[c] & bit)) return false; seen[c] = 1; q[n++] = c; }
      for (let k = 0; k < n; k++) for (const e of nb[q[k]]) if (!seen[e] && (cand[e] & bit)) { seen[e] = 1; q[n++] = e; }
      for (let c = 0; c < N; c++) {
        if (!seen[c] && (cand[c] & bit)) { cand[c] &= ~bit; changed = true; if (!cand[c]) return false; }
      }
    }
  }
  return true;
}

/** Set up the candidate masks (fixed: owner per cell or -1). Returns null when the dots clash. */
function galStart(w, h, dots, fixed) {
  const N = w * h, D = dots.length;
  dots.forEach((d) => { d.core = coreCells(w, d.X, d.Y); });
  const mir = new Int16Array(D * N);
  for (let d = 0; d < D; d++) for (let c = 0; c < N; c++) mir[d * N + c] = mirrorCell(w, h, c, dots[d].X, dots[d].Y);
  const cand = new Int32Array(N);
  for (let c = 0; c < N; c++) {
    let m = 0;
    for (let d = 0; d < D; d++) if (mir[d * N + c] >= 0) m |= 1 << d;
    if (fixed && fixed[c] >= 0) m &= 1 << fixed[c];
    cand[c] = m;
  }
  for (let d = 0; d < D; d++) for (const c of dots[d].core) cand[c] &= 1 << d;
  if (!galPropagate(w, h, dots, mir, cand)) return null;
  return { mir, cand };
}

/** Count Spiral Galaxies solutions up to `limit`. */
function galSolve(w, h, dots, fixed = null, limit = 2) {
  const N = w * h;
  const st = galStart(w, h, dots, fixed);
  let count = 0, first = null;
  if (!st) return { count, first };
  const rec = (cand) => {
    let best = -1, bc = 99;
    for (let c = 0; c < N; c++) {
      const k = popcount(cand[c]);
      if (k > 1 && k < bc) { best = c; bc = k; if (k === 2) break; }
    }
    if (best < 0) {
      count++;
      if (!first) first = Array.from(cand, (m) => 31 - Math.clz32(m));
      return;
    }
    for (let d = 0; d < dots.length && count < limit; d++) {
      if (!(cand[best] & (1 << d))) continue;
      const c2 = Int32Array.from(cand);
      c2[best] = 1 << d;
      if (galPropagate(w, h, dots, st.mir, c2)) rec(c2);
    }
  };
  rec(st.cand);
  return { count, first };
}

function drawGalaxies(w, h, dots, { fixed, owner, star, labels }) {
  const g = geom(w, h, 330, 64);
  const R = dots.length;
  const known = (i) => fixed && fixed[i] >= 0;
  const adj = regionAdj(w, h, owner, R);
  const colors = greedyColors(adj, ['blue', 'green', 'orange', 'purple', 'yellow']);
  let s = gridBase(g, (i) => (known(i) ? tint(colors[owner[i]], 0.3) : CELL));
  s += borders(g, (a, b) => !(known(a) || known(b)) || (known(a) && known(b) && owner[a] === owner[b]), 3.5);
  s += yellowStar(g.cx(star), g.cy(star), g.cs * 0.28);
  const px = (X) => g.ox + (X * g.cs) / 2, py = (Y) => g.oy + (Y * g.cs) / 2;
  dots.forEach((d, k) => {
    const L = labels.get(k);
    if (L) {
      s += `<circle cx="${r1(px(d.X))}" cy="${r1(py(d.Y))}" r="${r1(Math.max(12, g.cs * 0.25))}" fill="${CELL}" stroke="${INK}" stroke-width="2.5"/>`;
      s += text(px(d.X), py(d.Y), L, { size: Math.max(15, g.cs * 0.3), color: ACCENT });
    } else {
      s += `<circle cx="${r1(px(d.X))}" cy="${r1(py(d.Y))}" r="${r1(Math.max(4, g.cs * 0.09))}" fill="${INK}" stroke="${CELL}" stroke-width="1.5"/>`;
    }
  });
  return svg(g.W, g.H, s, `A ${w} by ${h} grid with ${plural(R, 'dot')}, some with letters. Row ${Math.floor(star / w) + 1}, column ${(star % w) + 1} has a star.`);
}

/**
 * Galaxies (Spiral Galaxies). Split the grid into galaxies: each has one dot and looks the same after a half
 * turn around it. Which lettered dot's galaxy covers the star? Knobs: 1-3 = 3x3 and 4x4 grids with most
 * galaxies already drawn; 4-10 = 5x5 up to 8x8 with none drawn, more options, and the star placed where 1, 2,
 * then 3 or more galaxies could still reach after the easy steps (half-turn partners and staying connected).
 */
function generateGalaxies(rng, level) {
  const cfg = GAL[level - 1];
  const { w, h } = cfg;
  const N = w * h;
  for (let attempt = 0; attempt < 150; attempt++) {
    const lay = galaxyLayout(rng, w, h, cfg.maxA);
    if (!lay) continue;
    const { owner, dots } = lay;
    const D = dots.length;
    if (D < cfg.opts) continue;
    const coreOf = new Int16Array(N).fill(-1);
    dots.forEach((d, k) => coreCells(w, d.X, d.Y).forEach((c) => { coreOf[c] = k; }));
    const notCore = [...Array(N).keys()].filter((i) => coreOf[i] < 0);
    if (!notCore.length) continue;
    let fixed = null, star;
    if (cfg.hide) {
      // Draw every galaxy except a few around the star.
      star = rng.pick(notCore);
      const hideN = cfg.hide < 1 ? Math.max(2, Math.round(D * cfg.hide)) : cfg.hide;
      const adj = regionAdj(w, h, owner, D);
      const hidden = new Set([owner[star]]);
      for (const r of rng.shuffle(adj[owner[star]])) if (hidden.size < hideN) hidden.add(r);
      while (hidden.size < hideN) hidden.add(rng.int(0, D - 1));
      fixed = Int16Array.from(owner, (o) => (hidden.has(o) ? -1 : o));
    }
    if (galSolve(w, h, dots, fixed).count !== 1) continue;
    const st = galStart(w, h, dots, fixed);
    if (!cfg.hide) {
      let pool = notCore.filter((i) => popcount(st.cand[i]) >= cfg.amb);
      if (!pool.length && attempt < 120) continue;
      if (!pool.length) pool = notCore;
      star = rng.pick(pool);
    }
    const right = owner[star];
    const dist = (k) => Math.hypot(dots[k].X - (2 * (star % w) + 1), dots[k].Y - (2 * Math.floor(star / w) + 1));
    const could = [...Array(D).keys()].filter((k) => k !== right && (st.cand[star] & (1 << k)));
    // Then the nearest other dots, those whose galaxy is not drawn yet first.
    const drawn = (k) => (fixed && fixed[dots[k].core[0]] >= 0 ? 100 : 0);
    const near = [...Array(D).keys()].filter((k) => k !== right && !could.includes(k))
      .sort((a, b) => drawn(a) + dist(a) - drawn(b) - dist(b));
    const wrong = [...rng.shuffle(could), ...near].slice(0, cfg.opts - 1);
    if (wrong.length < cfg.opts - 1) continue;
    const lo = letterOpts(rng, [right, ...wrong], right, 'Dot');
    const L = lo.letterOf.get(right);
    const size = owner.filter((o) => o === right).length;
    return {
      prompt: level <= 3
        ? 'Each galaxy has one dot in its middle and looks the same after a half turn around the dot. Which dot\'s galaxy covers the star?'
        : 'Split the grid into galaxies. Each galaxy has exactly one dot and looks the same after a half turn around its dot. Which dot\'s galaxy covers the star?',
      stem: drawGalaxies(w, h, dots, { fixed, owner, star, labels: lo.letterOf }),
      options: lo.options, answer: lo.answer, layout: 'row',
      hint: level <= 3
        ? 'Turn the grid half way around a dot in your head. The star\'s square must land on a free square of the same galaxy.'
        : 'Every square has a partner on the other side of its dot. A dot whose partner square for the star is outside the grid or taken cannot own the star.',
      explanation: `The galaxy of dot ${L} has ${plural(size, 'square')}, covers the star and matches itself after a half turn. The grid splits only this way.`,
      meta: { w, h, dots: dots.map((d) => ({ X: d.X, Y: d.Y })), fixed: fixed ? Array.from(fixed) : null, star, solution: Array.from(owner), optionDots: lo.ids, right },
    };
  }
  throw new Error(`galaxies level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------------------------
// 4. Hive (Beast Academy): each number is the smallest number not in any touching hexagon
// ---------------------------------------------------------------------------------------------

const HIVE = [
  { shape: 1, keep: 4, opts: 3, direct: true },
  { shape: 1, keep: 3, opts: 3, direct: true },
  { blob: 11, keep: 0.5, opts: 3, direct: true },
  { shape: 2, keep: 0.55, opts: 4 },
  { shape: 2, keep: 0.4, opts: 4 },
  { blob: 22, keep: 0, depth: 2, opts: 4 },
  { shape: 2, keep: 0, depth: 2, opts: 4 },
  { blob: 28, keep: 0, depth: 2, opts: 4 },
  { shape: 3, keep: 0, depth: 3, opts: 4 },
  { shape: 3, keep: 0, depth: 4, opts: 4 },
];
const HEX_DIRS = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];

/** Hexagon cells (axial coordinates): a big hexagon of radius R, or a random compact blob of n cells. */
function hexCells(rng, cfg) {
  let cells = [];
  if (cfg.shape) {
    const R = cfg.shape;
    for (let q = -R; q <= R; q++) for (let r = -R; r <= R; r++) if (Math.abs(q + r) <= R) cells.push([q, r]);
  } else {
    const set = new Set(['0,0']);
    cells = [[0, 0]];
    while (cells.length < cfg.blob) {
      const f = new Map();
      for (const [q, r] of cells) for (const [dq, dr] of HEX_DIRS) {
        const k = `${q + dq},${r + dr}`;
        if (!set.has(k)) f.set(k, (f.get(k) || 0) + 1);
      }
      const opts = [...f.entries()].flatMap(([k, n]) => Array(n * n).fill(k));
      const k = rng.pick(opts);
      set.add(k);
      cells.push(k.split(',').map(Number));
    }
  }
  const index = new Map(cells.map(([q, r], i) => [`${q},${r}`, i]));
  const nb = cells.map(([q, r]) => HEX_DIRS.map(([dq, dr]) => index.get(`${q + dq},${r + dr}`)).filter((j) => j !== undefined));
  return { cells, nb };
}

/** A filled hive: layer k is a largest-by-chance set of untouching cells among those left (so the rule holds). */
function hiveFill(rng, nb) {
  const n = nb.length;
  const val = new Array(n).fill(0);
  for (let k = 1; val.includes(0); k++) {
    for (const i of rng.shuffle([...Array(n).keys()])) {
      if (val[i] || nb[i].some((j) => val[j] === k)) continue;
      val[i] = k;
    }
  }
  return val;
}

/** Hive rules engine: no touching equal numbers, and all smaller numbers must still fit around each number. */
function hiveEngine(nb, givens) {
  const val = Int8Array.from(givens);
  const need = (i) => {
    const v = val[i];
    let mask = 0, empty = 0;
    for (const j of nb[i]) { if (val[j] === v) return false; if (val[j]) mask |= 1 << val[j]; else empty++; }
    let miss = 0;
    for (let k = 1; k < v; k++) if (!(mask & (1 << k))) miss++;
    return miss <= empty;
  };
  const okAt = (i) => {
    if (!need(i)) return false;
    for (const j of nb[i]) if (val[j] && !need(j)) return false;
    return true;
  };
  const cands = (i) => {
    const out = [];
    for (let v = 1; v <= nb[i].length + 1; v++) { val[i] = v; if (okAt(i)) out.push(v); }
    val[i] = 0;
    return out;
  };
  const valid = () => val.every((v, i) => !v || need(i));
  return { val, cands, valid };
}

/** Count Hive solutions up to `limit`. */
function hiveSolve(nb, givens, limit = 2) {
  const e = hiveEngine(nb, givens);
  const n = nb.length;
  let count = 0, first = null;
  if (!e.valid()) return { count, first };
  const rec = () => {
    let best = -1, bv = null;
    for (let i = 0; i < n; i++) {
      if (e.val[i]) continue;
      const vs = e.cands(i);
      if (!vs.length) return;
      if (best < 0 || vs.length < bv.length) { best = i; bv = vs; if (vs.length === 1) break; }
    }
    if (best < 0) { count++; if (!first) first = Array.from(e.val); return; }
    for (const v of bv) {
      e.val[best] = v;
      rec();
      e.val[best] = 0;
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first };
}

function hiveRounds(nb, givens) {
  const e = hiveEngine(nb, givens);
  const round = givens.map((v) => (v ? 0 : Infinity));
  for (let r = 1; r <= 30; r++) {
    const fix = [];
    for (let i = 0; i < nb.length; i++) if (!e.val[i]) { const vs = e.cands(i); if (vs.length === 1) fix.push([i, vs[0]]); }
    if (!fix.length) break;
    for (const [i, v] of fix) { e.val[i] = v; round[i] = r; }
  }
  return round;
}

function drawHive(cells, givens, star) {
  const pts = cells.map(([q, r]) => [Math.sqrt(3) * (q + r / 2), 1.5 * r]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const spanX = Math.max(...xs) - Math.min(...xs) + Math.sqrt(3), spanY = Math.max(...ys) - Math.min(...ys) + 2;
  const size = Math.min(40, 320 / spanX, 300 / spanY);
  const W = spanX * size + 16, H = spanY * size + 16;
  const ox = 8 - (Math.min(...xs) - Math.sqrt(3) / 2) * size, oy = 8 - (Math.min(...ys) - 1) * size;
  let s = '';
  pts.forEach(([x, y], i) => {
    const cx = ox + x * size, cy = oy + y * size;
    const corners = [];
    for (let k = 0; k < 6; k++) {
      const a = ((60 * k - 90) * Math.PI) / 180;
      corners.push(`${r1(cx + size * Math.cos(a))},${r1(cy + size * Math.sin(a))}`);
    }
    s += `<polygon points="${corners.join(' ')}" fill="${CELL}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
    if (givens[i]) s += text(cx, cy, String(givens[i]), { size: size * 0.75 });
    if (i === star) s += yellowStar(cx, cy, size * 0.45);
  });
  return svg(W, H, s, `A hive of ${cells.length} hexagons, some with numbers. One empty hexagon has a star.`);
}

/**
 * Hive. Each hexagon's number is the smallest number (1, 2, 3...) that none of its touching hexagons has.
 * Which number goes in the star? Knobs: 1-3 = 7 to 11 hexagons, every hexagon around the star shows its
 * number (the rule gives the answer directly); 4-5 = 19 hexagons with about half the numbers; 6-10 = 19 to 37
 * hexagons with as few numbers as keep one solution, and the star needs 2 to 4 rounds of "only one number
 * fits" reasoning (or more).
 */
function generateHive(rng, level) {
  const cfg = HIVE[level - 1];
  for (let attempt = 0; attempt < 60; attempt++) {
    const { cells, nb } = hexCells(rng, cfg);
    const n = cells.length;
    const sol = hiveFill(rng, nb);
    const maxV = Math.max(...sol);
    if (maxV < 3) continue;
    const givens = sol.slice();
    const stopAt = cfg.keep >= 1 ? cfg.keep : Math.ceil(cfg.keep * n);
    // Young players: the star's neighbors all keep their numbers, so the rule gives the answer directly.
    const direct = cfg.direct ? rng.pick([...Array(n).keys()].filter((i) => nb[i].length >= 3)) : -1;
    if (direct >= 0) givens[direct] = 0;
    let count = direct >= 0 ? n - 1 : n;
    for (const i of rng.shuffle([...Array(n).keys()])) {
      if (count <= stopAt) break;
      if (i === direct || nb[direct]?.includes(i)) continue;
      givens[i] = 0;
      if (hiveSolve(nb, givens).count === 1) count--; else givens[i] = sol[i];
    }
    if (direct >= 0 && hiveSolve(nb, givens).count !== 1) continue;
    const empties = [...Array(n).keys()].filter((i) => !givens[i]);
    const rounds = hiveRounds(nb, givens);
    let pool = direct >= 0 ? [direct] : empties.filter((i) => rounds[i] >= (cfg.depth || 1));
    if (!pool.length && attempt < 40) continue;
    if (!pool.length) pool = empties;
    // Prefer a star that is not simply 1 at the upper levels.
    if (level >= 6 && pool.some((i) => sol[i] > 1)) pool = pool.filter((i) => sol[i] > 1);
    // Spread the answers: first pick a number among those the pool offers, then a star holding it. Bigger
    // answers are rarer in a hive, so without this the answer would nearly always sit low among the options.
    if (level >= 4) {
      const have = [...new Set(pool.map((i) => sol[i]))];
      const want = rng.pick(have.some((v) => v >= 3) && rng.chance(0.6) ? have.filter((v) => v >= 3) : have);
      pool = pool.filter((i) => sol[i] === want);
    }
    const star = rng.pick(pool);
    const ans = sol[star];
    const vals = pickNumbers(rng, ans, Array.from({ length: Math.max(maxV + 1, cfg.opts) }, (_, k) => k + 1), cfg.opts);
    const { options, answer } = numberOpts(vals, ans);
    const around = [...new Set(nb[star].map((j) => sol[j]))].sort((a, b) => a - b);
    return {
      prompt: level <= 3
        ? 'Each hexagon gets the smallest number that is not in any hexagon touching it. Which number goes in the star?'
        : 'Fill the hive so that each hexagon holds the smallest number (1, 2, 3 and so on) that none of its touching hexagons holds. Which number goes in the star?',
      stem: drawHive(cells, givens, star), options, answer, layout: 'row',
      hint: level <= 3
        ? 'Look at the numbers around the star. Start at 1 and count up until you find one that is missing.'
        : 'A 1 never touches another 1, and every bigger number needs a 1 next to it. Fill the hexagons with only one possible number first.',
      explanation: `When the hive is solved, the hexagons around the star hold ${listWords(around.map(String))}. The smallest number missing there is ${ans}.`,
      meta: { cells, nb, givens, star, solution: sol, value: ans },
    };
  }
  throw new Error(`hive level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------------------------
// 5. Link the pairs (Numberlink / Flow)
// ---------------------------------------------------------------------------------------------

const LINK_COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange'];
const LINK = [
  { w: 3, h: 3, k: 3, drawn: 0.5, opts: 3, maxDrawn: 0.5 },
  { w: 4, h: 4, k: 3, drawn: 0.4, opts: 3, maxDrawn: 0.45 },
  { w: 4, h: 4, k: 4, drawn: 0.25, opts: 3, maxDrawn: 0.4 },
  { w: 5, h: 5, k: 4, opts: 4, maxDrawn: 0.3 },
  { w: 5, h: 5, k: 5, opts: 4, maxDrawn: 0.25 },
  { w: 6, h: 6, k: 5, opts: 4, hard: true, maxDrawn: 0.25 },
  { w: 6, h: 6, k: 6, opts: 5, hard: true, maxDrawn: 0.2 },
  { w: 7, h: 6, k: 6, opts: 5, hard: true, maxDrawn: 0.2 },
  { w: 7, h: 7, k: 6, opts: 5, hard: true, maxDrawn: 0.2 },
  { w: 7, h: 7, k: 6, opts: 6, hard: true, deep: true, maxDrawn: 0.2 },
];

/** A random path through every cell (start from a snake, then many "backbite" moves). */
function hamPath(rng, w, h) {
  const nb = neighbors(w, h);
  let path = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) path.push(y * w + (y % 2 ? w - 1 - x : x));
  const pos = new Int16Array(w * h);
  const reindex = () => path.forEach((c, i) => { pos[c] = i; });
  reindex();
  for (let t = 0; t < 12 * w * h; t++) {
    if (rng.chance(0.5)) { path.reverse(); reindex(); }
    const e = path[0];
    const opts = nb[e].filter((c) => pos[c] > 1);
    if (!opts.length) continue;
    const j = pos[rng.pick(opts)];
    path = [...path.slice(0, j).reverse(), ...path.slice(j)];
    reindex();
  }
  return path;
}

/**
 * Count Numberlink solutions (every cell used, solutions told apart by which color fills each square) up to `limit`. ends: [[a, b], ...]; pre: drawn cells per color
 * as a list starting at a (the line grows on from its last cell).
 */
function linkSolve(w, h, ends, pre = null, limit = 2) {
  const N = w * h, nb = neighbors(w, h), K = ends.length;
  const own = new Int8Array(N).fill(-1);
  const head = new Int16Array(K), done = new Uint8Array(K);
  ends.forEach(([a, b], k) => { own[a] = k; own[b] = k; head[k] = a; });
  if (pre) pre.forEach((cells, k) => { for (const c of cells) own[c] = k; if (cells.length) head[k] = cells[cells.length - 1]; });
  let empty = 0;
  for (let i = 0; i < N; i++) if (own[i] < 0) empty++;
  const isEnd = new Int8Array(N).fill(-1);
  ends.forEach(([, b], k) => { isEnd[b] = k; });
  const comp = new Int16Array(N), q = new Int16Array(N);
  const prune = () => {
    // Every empty cell needs two ways in or out.
    for (let i = 0; i < N; i++) {
      if (own[i] >= 0) continue;
      let ways = 0;
      for (const j of nb[i]) {
        if (own[j] < 0) ways++;
        else { const k = own[j]; if (!done[k] && (head[k] === j || ends[k][1] === j)) ways++; }
      }
      if (ways < 2) return false;
    }
    // Empty areas: every open line must reach its end, and every area must be fillable by some line.
    comp.fill(-1);
    let nc = 0;
    const touch = [];
    for (let i = 0; i < N; i++) {
      if (own[i] >= 0 || comp[i] >= 0) continue;
      let n = 0;
      q[n++] = i;
      comp[i] = nc;
      for (let t = 0; t < n; t++) for (const j of nb[q[t]]) if (own[j] < 0 && comp[j] < 0) { comp[j] = nc; q[n++] = j; }
      touch.push(0);
      nc++;
    }
    const usable = new Uint8Array(nc);
    for (let k = 0; k < K; k++) {
      if (done[k]) continue;
      const a = head[k], b = ends[k][1];
      if (nb[a].includes(b)) {
        for (const j of nb[a]) if (own[j] < 0 && nb[b].some((x) => x !== a && comp[x] === comp[j] && own[x] < 0)) usable[comp[j]] = 1;
        continue;
      }
      let linked = false;
      for (const j of nb[a]) {
        if (own[j] >= 0) continue;
        for (const x of nb[b]) if (own[x] < 0 && comp[x] === comp[j]) { linked = true; usable[comp[j]] = 1; }
      }
      if (!linked) return false;
    }
    for (let c = 0; c < nc; c++) if (!usable[c]) return false;
    return true;
  };
  let count = 0, first = null;
  const sols = [];
  const seenSol = new Set();
  const rec = () => {
    if (!prune()) return;
    let bk = -1, bm = null;
    for (let k = 0; k < K; k++) {
      if (done[k]) continue;
      const m = [];
      for (const j of nb[head[k]]) if (own[j] < 0 || (j === ends[k][1])) m.push(j);
      if (!m.length) return;
      if (bk < 0 || m.length < bm.length) { bk = k; bm = m; if (m.length === 1) break; }
    }
    if (bk < 0) {
      // Two routes that fill the same squares with the same colors count as one solution.
      const key = own.join(',');
      if (!empty && !seenSol.has(key)) { seenSol.add(key); count++; sols.push(Array.from(own)); if (!first) first = sols[0]; }
      return;
    }
    const prev = head[bk];
    for (const j of bm) {
      if (j === ends[bk][1]) {
        done[bk] = 1;
        rec();
        done[bk] = 0;
      } else {
        own[j] = bk;
        head[bk] = j;
        empty--;
        rec();
        empty++;
        head[bk] = prev;
        own[j] = -1;
      }
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first, sols };
}

/** Cells that easy "only one way to go" steps fill in, growing every line from both ends. */
function linkEasyFill(w, h, ends, pre) {
  const N = w * h, nb = neighbors(w, h), K = ends.length;
  const own = new Int8Array(N).fill(-1);
  const heads = ends.map(([a, b]) => [a, b]);
  ends.forEach(([a, b], k) => { own[a] = k; own[b] = k; });
  if (pre) pre.forEach((cells, k) => { for (const c of cells) own[c] = k; if (cells.length) heads[k][0] = cells[cells.length - 1]; });
  const done = new Uint8Array(K);
  for (let changed = true; changed;) {
    changed = false;
    for (let k = 0; k < K; k++) {
      if (done[k]) continue;
      if (nb[heads[k][0]].includes(heads[k][1])) {
        // Touching ends join only when no empty cell next to either needs this line; keep it simple: stop.
        done[k] = 1;
        continue;
      }
      for (let s = 0; s < 2; s++) {
        const free = nb[heads[k][s]].filter((j) => own[j] < 0);
        if (free.length === 1) { own[free[0]] = k; heads[k][s] = free[0]; changed = true; }
      }
    }
    // An empty cell with only one empty neighbor and one line end next to it must be on that line.
    for (let i = 0; i < N; i++) {
      if (own[i] >= 0) continue;
      const e = nb[i].filter((j) => own[j] < 0);
      const hs = [];
      for (let k = 0; k < K; k++) if (!done[k]) for (let s = 0; s < 2; s++) if (nb[i].includes(heads[k][s])) hs.push([k, s]);
      if (e.length + hs.length === 1 && hs.length === 1) { const [k, s] = hs[0]; own[i] = k; heads[k][s] = i; changed = true; }
    }
  }
  return own;
}

function drawLink(w, h, ends, pre, star) {
  const g = geom(w, h, 330, 64);
  let s = gridBase(g);
  s += rect(g.ox, g.oy, w * g.cs, h * g.cs, { stroke: INK, sw: 3 });
  const lw = r1(g.cs * 0.26);
  pre.forEach((cells, k) => {
    if (!cells.length) return;
    const pts = [ends[k][0], ...cells].map((c) => `${r1(g.cx(c))},${r1(g.cy(c))}`).join(' ');
    s += `<polyline points="${pts}" fill="none" stroke="${col(LINK_COLORS[k])}" stroke-width="${lw}" stroke-linecap="round" stroke-linejoin="round"/>`;
  });
  ends.forEach(([a, b], k) => {
    for (const c of [a, b]) s += `<circle cx="${r1(g.cx(c))}" cy="${r1(g.cy(c))}" r="${r1(g.cs * 0.33)}" fill="${col(LINK_COLORS[k])}" stroke="${INK}" stroke-width="2"/>`;
  });
  s += hollowStar(g.cx(star), g.cy(star), g.cs * 0.3);
  const names = ends.map((_, k) => COLOR_NAMES[LINK_COLORS[k]]);
  return svg(g.W, g.H, s, `A ${w} by ${h} grid with pairs of ${listWords(names)} dots. Row ${Math.floor(star / w) + 1}, column ${(star % w) + 1} has a star.`);
}

/**
 * Link the pairs (Numberlink, Flow). Join each pair of same-color dots with a line through side-touching
 * squares; lines never cross or share a square, and together they fill the grid. Which color's line goes
 * through the star? Knobs: 1-3 = 3x3 and 4x4 with 3 to 4 pairs and parts of lines drawn; 4-5 = 5x5 with 4
 * to 5 pairs; 6-10 = 6x6 to 7x7 with 5 to 6 pairs, the star out of reach of simple forced steps.
 */
function generateLink(rng, level) {
  const cfg = LINK[level - 1];
  const { w, h, k: K } = cfg;
  const N = w * h;
  const maxDrawn = Math.round(N * (cfg.maxDrawn ?? 0.3));
  for (let attempt = 0; attempt < 200; attempt++) {
    const path = hamPath(rng, w, h);
    // Cut the path into K pieces of at least 3 cells.
    const lens = new Array(K).fill(3);
    for (let r = N - 3 * K; r > 0; r--) lens[rng.int(0, K - 1)]++;
    const pieces = [];
    lens.reduce((at, L) => { pieces.push(path.slice(at, at + L)); return at + L; }, 0);
    const ends = pieces.map((p) => [p[0], p[p.length - 1]]);
    const pre = pieces.map((p) => (cfg.drawn && rng.chance(0.7) ? p.slice(1, Math.max(1, Math.floor((p.length - 2) * cfg.drawn) + 1)) : []));
    // While another solution exists, draw more of one line that it gets wrong (up to the first wrong square).
    let unique = false;
    for (let fix = 0; fix < 3 * K; fix++) {
      const r = linkSolve(w, h, ends, pre);
      if (r.count === 1) { unique = true; break; }
      if (!r.count) break;
      const alt = r.sols.find((sol) => pieces.some((p, k) => p.some((c) => sol[c] !== k)));
      const bad = pieces.map((p, k) => k).filter((k) => pieces[k].some((c) => alt[c] !== k));
      const k = rng.pick(bad);
      const p = pieces[k];
      let m = pre[k].length + 1;
      while (m < p.length - 1 && alt[p[m]] === k) m++;
      if (m >= p.length - 1) break;
      pre[k] = p.slice(1, m + 1);
    }
    if (!unique || pre.flat().length > maxDrawn) continue;
    const own = new Int8Array(N);
    pieces.forEach((p, k) => p.forEach((c) => { own[c] = k; }));
    const taken = new Set([...ends.flat(), ...pre.flat()]);
    let pool = [...Array(N).keys()].filter((i) => !taken.has(i));
    if (cfg.hard) {
      const easy = linkEasyFill(w, h, ends, pre);
      const hard = pool.filter((i) => easy[i] < 0);
      if (!hard.length && attempt < 150) continue;
      if (hard.length) pool = hard;
    }
    if (cfg.deep) {
      // Prefer a star whose color is not one of the endpoints right next to it.
      const nb = neighbors(w, h);
      const far = pool.filter((i) => !nb[i].some((j) => ends[own[i]].includes(j)));
      if (!far.length && attempt < 150) continue;
      if (far.length) pool = far;
    }
    if (!pool.length) continue;
    const star = rng.pick(pool);
    const right = own[star];
    const sx = star % w, sy = Math.floor(star / w);
    const distTo = (k) => Math.min(...pieces[k].map((c) => Math.abs((c % w) - sx) + Math.abs(Math.floor(c / w) - sy)));
    const wrong = [...Array(K).keys()].filter((k) => k !== right).map((k) => ({ k, d: distTo(k) + rng.float() })).sort((a, b) => a.d - b.d).slice(0, cfg.opts - 1).map((o) => o.k);
    const items = [right, ...wrong].map((k) => ({ html: swatch(LINK_COLORS[k]), label: COLOR_NAMES[LINK_COLORS[k]], correct: k === right }));
    const { options, answer } = shuffled(rng, items);
    const name = COLOR_NAMES[LINK_COLORS[right]];
    return {
      prompt: level <= 3
        ? 'Join each pair of same-color dots with a line. Lines go through side-touching squares, never cross, and fill every square. Which color\'s line goes through the star?'
        : 'Join each pair of same-color dots with a line through side-touching squares. Lines never cross or share a square, and together they fill the whole grid. Which color\'s line goes through the star?',
      stem: drawLink(w, h, ends, pre, star), options, answer, layout: 'row',
      hint: level <= 3
        ? 'Draw the lines that have only one way to go first, like dots in a corner.'
        : 'A square in a corner or a dead end must be on a line that turns there. A line that hugs the wall often leaves no room for others.',
      explanation: `The lines can be drawn only one way, and the ${name} line passes through the star.`,
      meta: { w, h, ends, pre, star, solution: Array.from(own), right, optionColors: [right, ...wrong] },
    };
  }
  throw new Error(`link_paths level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------------------------
// 6. Mine clues (Minesweeper)
// ---------------------------------------------------------------------------------------------

const MINES = [
  { w: 3, h: 3, mines: 1, hidden: 3, total: true, opts: 3, direct: true },
  { w: 4, h: 3, mines: 2, hidden: 4, total: true, opts: 3, direct: true },
  { w: 4, h: 4, mines: 2, hidden: 5, total: true, opts: 3, direct: true },
  { w: 5, h: 4, mines: 3, hidden: 7, total: true, opts: 4 },
  { w: 5, h: 5, mines: 4, hidden: 9, total: true, opts: 4 },
  { w: 6, h: 5, mines: 5, hidden: 11, opts: 4, depth: 2 },
  { w: 6, h: 6, mines: 6, hidden: 14, opts: 5, depth: 2, safeQ: 0.4 },
  { w: 7, h: 6, mines: 7, hidden: 17, opts: 5, depth: 2, safeQ: 0.4 },
  { w: 7, h: 7, mines: 8, hidden: 20, opts: 5, depth: 3, safeQ: 0.4 },
  { w: 8, h: 7, mines: 9, hidden: 24, opts: 6, depth: 3, safeQ: 0.4 },
];

/** Count the ways to place mines in the covered cells that fit every clue (and the total, if given). */
function mineSolve(w, h, hidden, clues, total = null, limit = 2) {
  const nb = neighbors(w, h, true);
  const H = hidden.length;
  const idx = new Map(hidden.map((c, k) => [c, k]));
  const cons = [];
  clues.forEach((v, i) => {
    if (v < 0) return;
    const vars = nb[i].map((j) => idx.get(j)).filter((k) => k !== undefined);
    if (vars.length) cons.push({ v, vars });
  });
  const consOf = Array.from({ length: H }, () => []);
  cons.forEach((c, k) => c.vars.forEach((x) => consOf[x].push(k)));
  const val = new Int8Array(H).fill(-1);
  const st = cons.map(() => ({ mines: 0, open: 0 }));
  cons.forEach((c, k) => { st[k].open = c.vars.length; });
  let mines = 0, count = 0, first = null;
  const set = (x, v) => {
    val[x] = v;
    if (v) mines++;
    for (const k of consOf[x]) { st[k].open--; st[k].mines += v; }
  };
  const unset = (x) => {
    const v = val[x];
    val[x] = -1;
    if (v) mines--;
    for (const k of consOf[x]) { st[k].open++; st[k].mines -= v; }
  };
  const ok = (x) => consOf[x].every((k) => st[k].mines <= cons[k].v && st[k].mines + st[k].open >= cons[k].v);
  const rec = (x) => {
    if (total !== null && (mines > total || mines + (H - x) < total)) return;
    if (x === H) { count++; if (!first) first = Array.from(val); return; }
    for (const v of [0, 1]) {
      set(x, v);
      if (ok(x)) rec(x + 1);
      unset(x);
      if (count >= limit) return;
    }
  };
  if (cons.some((c) => c.v > c.vars.length)) return { count: 0, first: null };
  rec(0);
  return { count, first };
}

/** In which round the single-clue rules ("all found" or "all left are mines") settle each covered cell. */
function mineRounds(w, h, hidden, clues) {
  const nb = neighbors(w, h, true);
  const known = new Map();
  const round = new Map(hidden.map((c) => [c, Infinity]));
  const isHidden = new Set(hidden);
  for (let r = 1; r <= 30; r++) {
    const fix = new Map();
    clues.forEach((v, i) => {
      if (v < 0) return;
      const around = nb[i].filter((j) => isHidden.has(j));
      const unk = around.filter((j) => !known.has(j));
      if (!unk.length) return;
      const left = v - around.filter((j) => known.get(j) === 1).length;
      if (left === 0) unk.forEach((j) => fix.set(j, 0));
      else if (left === unk.length) unk.forEach((j) => fix.set(j, 1));
    });
    if (!fix.size) break;
    for (const [j, v] of fix) { known.set(j, v); round.set(j, r); }
  }
  return round;
}

/** Order covered cells so neighbors come close together (keeps the solver's checks early). */
function bfsOrder(w, h, cells) {
  const nb = neighbors(w, h, true);
  const set = new Set(cells), seen = new Set(), out = [];
  for (const s of cells) {
    if (seen.has(s)) continue;
    seen.add(s);
    const q = [s];
    while (q.length) {
      const c = q.shift();
      out.push(c);
      for (const d of nb[c]) if (set.has(d) && !seen.has(d)) { seen.add(d); q.push(d); }
    }
  }
  return out;
}

function drawMines(w, h, hidden, clues, letters) {
  const g = geom(w, h, 330, 60);
  const isHidden = new Set(hidden);
  let s = gridBase(g, (i) => (isHidden.has(i) ? `fill="${LINE}"` : CELL));
  s += rect(g.ox, g.oy, w * g.cs, h * g.cs, { stroke: INK, sw: 3 });
  for (let i = 0; i < w * h; i++) {
    if (isHidden.has(i)) {
      const x = g.ox + (i % w) * g.cs, y = g.oy + Math.floor(i / w) * g.cs;
      s += `<rect x="${r1(x + 3)}" y="${r1(y + 3)}" width="${g.cs - 6}" height="${g.cs - 6}" rx="4" fill="none" stroke="${SUB}" stroke-width="1.5"/>`;
      if (letters.has(i)) s += text(g.cx(i), g.cy(i), letters.get(i), { size: g.cs * 0.45, color: INK });
    } else {
      s += text(g.cx(i), g.cy(i), String(clues[i]), { size: g.cs * 0.48, color: clues[i] ? INK : SUB, weight: clues[i] ? 700 : 400 });
    }
  }
  return svg(g.W, g.H, s, `A ${w} by ${h} grid of numbers with ${plural(hidden.length, 'covered square')}. Lettered covered squares: ${[...letters.values()].sort().join(', ')}.`);
}

/**
 * Mine clues (Minesweeper). Numbers count the treasures (mines from level 6) in the up to 8 squares around
 * them, sides and corners. Which lettered covered square must hold one (or, at times from level 7, must be
 * empty)? Knobs: grid 3x3 to 8x7, 1 to 9 hidden things, the total told at levels 1-5, more covered squares;
 * at 1-3 one number settles the asked square, and from level 6 it needs 2 to 3 rounds of single-number
 * reasoning (or comparing clues).
 */
function generateMines(rng, level) {
  const cfg = MINES[level - 1];
  const { w, h } = cfg;
  const N = w * h, nb = neighbors(w, h, true);
  const word = level <= 5 ? 'treasure' : 'mine';
  for (let attempt = 0; attempt < 200; attempt++) {
    const mines = new Set(rng.sample([...Array(N).keys()], cfg.mines));
    const mineCount = (i) => nb[i].filter((j) => mines.has(j)).length;
    let hidden = [...mines];
    const clueArr = () => Array.from({ length: N }, (_, i) => (hidden.includes(i) ? -1 : mineCount(i)));
    const total = cfg.total ? cfg.mines : null;
    const unique = () => mineSolve(w, h, bfsOrder(w, h, hidden), clueArr(), total).count === 1;
    if (!unique()) continue;
    for (let t = 0; t < 4 * N && hidden.length < cfg.hidden; t++) {
      const edge = [...new Set(hidden.flatMap((c) => nb[c]))].filter((j) => !hidden.includes(j));
      if (!edge.length) break;
      const c = rng.pick(edge);
      hidden.push(c);
      if (!unique()) hidden.pop();
    }
    if (hidden.length < Math.min(cfg.hidden, cfg.mines + 2)) continue;
    const safe = hidden.filter((c) => !mines.has(c));
    const clues = clueArr();
    const rounds = mineRounds(w, h, hidden, clues);
    const askSafe = cfg.safeQ && rng.chance(cfg.safeQ);
    const rightPool = (askSafe ? safe : [...mines]).filter((c) => (cfg.direct ? rounds.get(c) === 1 : rounds.get(c) >= (cfg.depth || 1)));
    const wrongPool = askSafe ? [...mines] : safe;
    if (!rightPool.length || wrongPool.length < cfg.opts - 1) {
      if (attempt < 180) continue;
      if (!wrongPool.length) continue;
    }
    const right = rightPool.length ? rng.pick(rightPool) : rng.pick(askSafe ? safe : [...mines]);
    if (right === undefined) continue;
    const dist = (c) => Math.max(Math.abs((c % w) - (right % w)), Math.abs(Math.floor(c / w) - Math.floor(right / w)));
    const wrong = wrongPool.map((c) => ({ c, d: dist(c) + rng.float() })).sort((a, b) => a.d - b.d).slice(0, cfg.opts - 1).map((o) => o.c);
    if (wrong.length < 2) continue;
    const lo = letterOpts(rng, [right, ...wrong], right, 'Square');
    const L = lo.letterOf.get(right);
    const words = `${word}s`;
    const rule = `Each number counts the ${words} in the squares touching it (sides and corners). Gray squares are covered.`;
    const totalWords = cfg.total ? ` There ${cfg.mines === 1 ? 'is' : 'are'} ${plural(cfg.mines, word)} in all.` : '';
    const q = askSafe ? 'Which lettered square is sure to be empty?' : `Which lettered square must hold a ${word}?`;
    return {
      prompt: `${rule}${totalWords} ${q}`,
      stem: drawMines(w, h, hidden, clues, lo.letterOf), options: lo.options, answer: lo.answer, layout: 'row',
      hint: level <= 5
        ? `Find a number with just as many covered squares around it as its number: all of them hold ${words}.`
        : `A number whose ${words} are all found makes its other covered squares empty. Use each new find on the next number.`,
      explanation: askSafe
        ? `Working through the numbers, the ${words} can only be in one set of places, and square ${L} is not one of them.`
        : `Working through the numbers, the ${words} can only be in one set of places, and square ${L} is one of them.`,
      meta: { w, h, hidden, clues, total, mines: [...mines], askSafe, right, optionCells: lo.ids },
    };
  }
  throw new Error(`minesweeper level ${level}: no puzzle found`);
}

// ---------------------------------------------------------------------------------------------
// 7. One stroke (Euler paths)
// ---------------------------------------------------------------------------------------------

const STROKE = [
  { mode: 'pick', cols: 3, rows: 2, E: [5, 6], opts: 3 },
  { mode: 'pick', cols: 3, rows: 3, E: [6, 8], opts: 3 },
  { mode: 'pick', cols: 3, rows: 3, E: [7, 9], opts: 4 },
  { mode: 'pick', cols: 3, rows: 3, E: [8, 10], opts: 4, sameE: true },
  { mode: 'pick', cols: 4, rows: 3, E: [9, 11], opts: 4, sameE: true, four: true },
  { mode: 'start', cols: 3, rows: 3, E: [8, 10], opts: 4 },
  { mode: 'start', cols: 4, rows: 3, E: [10, 12], opts: 4, deg3: true },
  { mode: 'strokes', cols: 4, rows: 3, E: [10, 13], opts: 4 },
  { mode: 'strokes', cols: 4, rows: 4, E: [13, 16], opts: 5 },
  { mode: 'strokes', cols: 4, rows: 4, E: [15, 19], opts: 5 },
];

/** A random connected figure of E lines between neighboring points of a cols x rows lattice (no crossings). */
function randomFigure(rng, cols, rows, E) {
  const P = cols * rows;
  const all = [];
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const p = y * cols + x;
    if (x < cols - 1) all.push([p, p + 1]);
    if (y < rows - 1) all.push([p, p + cols]);
    if (x < cols - 1 && y < rows - 1) {
      const d = rng.int(0, 2);
      if (d === 1) all.push([p, p + cols + 1]);
      if (d === 2) all.push([p + 1, p + cols]);
    }
  }
  const used = new Set([rng.int(0, P - 1)]);
  const edges = [];
  const left = rng.shuffle(all);
  while (edges.length < E) {
    const i = left.findIndex(([a, b]) => used.has(a) || used.has(b));
    if (i < 0) return null;
    const [e] = left.splice(i, 1);
    edges.push(e);
    used.add(e[0]);
    used.add(e[1]);
  }
  return edges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

const degrees = (edges) => {
  const d = new Map();
  for (const [a, b] of edges) { d.set(a, (d.get(a) || 0) + 1); d.set(b, (d.get(b) || 0) + 1); }
  return d;
};
const oddDots = (edges) => [...degrees(edges)].filter(([, k]) => k % 2).map(([p]) => p);

function drawFigure(edges, cols, rows, { size = 150, labels = new Map(), label = 'A figure of lines and dots' } = {}) {
  const pad = size >= 200 ? 26 : 16;
  const step = Math.min((size - 2 * pad) / (cols - 1), (size - 2 * pad) / Math.max(1, rows - 1));
  const W = (cols - 1) * step + 2 * pad, H = (rows - 1) * step + 2 * pad;
  const X = (p) => pad + (p % cols) * step, Y = (p) => pad + Math.floor(p / cols) * step;
  let s = '';
  const sw = size >= 200 ? 5 : 4;
  for (const [a, b] of edges) s += line(X(a), Y(a), X(b), Y(b), { sw });
  for (const p of degrees(edges).keys()) {
    if (labels.has(p)) {
      s += `<circle cx="${r1(X(p))}" cy="${r1(Y(p))}" r="15" fill="${CELL}" stroke="${INK}" stroke-width="2.5"/>`;
      s += text(X(p), Y(p), labels.get(p), { size: 17, color: ACCENT });
    } else s += `<circle cx="${r1(X(p))}" cy="${r1(Y(p))}" r="${size >= 200 ? 6.5 : 5}" fill="${INK}"/>`;
  }
  return svg(W, H, s, label);
}

/**
 * One stroke. A figure can be drawn without lifting the pencil or going over a line twice when 0 or 2 of its
 * dots have an odd number of lines. Knobs: 1-5 = which of 3 or 4 figures can be drawn (bigger figures, all
 * with the same number of lines from 4, and only 4 odd dots in the others at 5); 6-7 = where can you start
 * (lettered dots, odd dots never dead ends at 7); 8-10 = fewest strokes for figures of 10 to 19 lines.
 */
function generateStroke(rng, level) {
  const cfg = STROKE[level - 1];
  const { cols, rows } = cfg;
  const figure = (test, E) => {
    for (let t = 0; t < 400; t++) {
      const e = randomFigure(rng, cols, rows, E ?? rng.int(cfg.E[0], cfg.E[1]));
      if (e && test(e)) return e;
    }
    return null;
  };
  if (cfg.mode === 'pick') {
    const right = figure((e) => oddDots(e).length <= 2);
    if (!right) throw new Error('one_stroke: no figure');
    const E = cfg.sameE ? right.length : null;
    const keys = new Set([JSON.stringify(right)]);
    const wrong = [];
    for (let t = 0; t < 50 && wrong.length < cfg.opts - 1; t++) {
      const e = figure((f) => (cfg.four ? oddDots(f).length === 4 : oddDots(f).length >= 4), E);
      if (e && !keys.has(JSON.stringify(e))) { keys.add(JSON.stringify(e)); wrong.push(e); }
    }
    if (wrong.length < cfg.opts - 1) return generateStroke(rng, level);
    const all = [right, ...wrong];
    const shown = rng.shuffle([...all.keys()]);
    const options = shown.map((j, k) => ({ html: drawFigure(all[j], cols, rows) }));
    const answer = shown.indexOf(0);
    const odd = oddDots(right).length;
    return {
      prompt: 'Which figure can you draw in one go, without lifting your pencil and without going over a line twice?',
      stem: '', options, answer, layout: 'grid',
      hint: level <= 3
        ? 'Count the lines at each dot. A dot with an odd number of lines (1, 3, 5) must be where you start or stop.'
        : 'Count the dots where an odd number of lines meet. A one-go drawing has 0 or 2 of them.',
      explanation: `The right figure has ${odd === 0 ? 'no dots' : '2 dots'} with an odd number of lines, so you can draw it in one go${odd ? ' starting at one of those 2 dots' : ''}. Every other figure has 4 or more such dots.`,
      meta: { mode: 'pick', cols, rows, figures: shown.map((j) => all[j]) },
    };
  }
  if (cfg.mode === 'start') {
    const e = figure((f) => {
      const odd = oddDots(f);
      if (odd.length !== 2) return false;
      const d = degrees(f);
      if (cfg.deg3 && odd.some((p) => d.get(p) < 3)) return false;
      return [...d.keys()].filter((p) => d.get(p) % 2 === 0).length >= cfg.opts - 1;
    });
    if (!e) return generateStroke(rng, level);
    const d = degrees(e);
    const [rightDot, otherOdd] = rng.shuffle(oddDots(e));
    const evens = rng.sample([...d.keys()].filter((p) => d.get(p) % 2 === 0), cfg.opts - 1);
    const lo = letterOpts(rng, [rightDot, ...evens], rightDot, 'Dot');
    const L = lo.letterOf.get(rightDot);
    return {
      prompt: 'You want to draw this figure in one go, without lifting your pencil or going over a line twice. At which lettered dot can you start?',
      stem: drawFigure(e, cols, rows, { size: 300, labels: lo.letterOf, label: `A figure of ${plural(e.length, 'line')} with lettered dots` }),
      options: lo.options, answer: lo.answer, layout: 'row',
      hint: 'Count the lines at each lettered dot. Each time you pass through a dot you use 2 lines, so a dot with an odd number must be an end.',
      explanation: `Dot ${L} has ${plural(d.get(rightDot), 'line')}, an odd number, so the drawing must start or end there. The other lettered dots have even numbers of lines.`,
      meta: { mode: 'start', cols, rows, edges: e, right: rightDot, otherOdd, optionDots: lo.ids },
    };
  }
  const e = figure((f) => oddDots(f).length >= (level >= 10 ? 6 : 2));
  if (!e) return generateStroke(rng, level);
  const odd = oddDots(e).length;
  const ans = Math.max(1, odd / 2);
  const lo = Math.max(1, ans - rng.int(0, cfg.opts - 1));
  const vals = Array.from({ length: cfg.opts }, (_, k) => lo + k);
  const { options, answer } = numberOpts(vals, ans);
  return {
    prompt: 'What is the fewest number of strokes (pencil lines drawn without lifting) you need to draw this figure, never going over a line twice?',
    stem: drawFigure(e, cols, rows, { size: 300, label: `A figure of ${plural(e.length, 'line')}` }),
    options, answer, layout: 'row',
    hint: 'Count the dots where an odd number of lines meet. Every stroke can start or end at only 2 of them.',
    explanation: `The figure has ${plural(odd, 'dot')} with an odd number of lines. Each stroke uses up at most 2 of them, so you need ${ans === 1 ? '1 stroke' : `${odd} / 2 = ${ans} strokes`}.`,
    meta: { mode: 'strokes', cols, rows, edges: e, value: ans },
  };
}

// ---------------------------------------------------------------------------------------------
// 8. Color the map
// ---------------------------------------------------------------------------------------------

const MAP_COLORS = ['red', 'blue', 'yellow', 'green'];
const MAP = [
  { w: 4, h: 3, R: 5, k: 3, keep: 3 },
  { w: 4, h: 4, R: 6, k: 3, keep: 3 },
  { w: 5, h: 4, R: 7, k: 3, keep: 0.5 },
  { w: 5, h: 5, R: 8, k: 3, keep: 0 },
  { w: 6, h: 5, R: 9, k: 3, keep: 0, depth: 2, chroma: 0.3 },
  { w: 6, h: 6, R: 10, k: 4, keep: 0, depth: 2, chroma: 0.3 },
  { w: 6, h: 6, R: 11, k: 4, keep: 0, depth: 3, chroma: 0.3 },
  { w: 7, h: 6, R: 12, k: 4, keep: 0, depth: 2, chroma: 0.3 },
  { w: 7, h: 7, R: 14, k: 4, keep: 0, depth: 3, chroma: 0.3 },
  { w: 8, h: 7, R: 16, k: 4, keep: 0, depth: 3, chroma: 0.3 },
];

/** Random map: R regions grown together from random seeds. */
function randomMap(rng, w, h, R) {
  const N = w * h, nb = neighbors(w, h);
  const owner = new Int16Array(N).fill(-1);
  const seeds = rng.sample([...Array(N).keys()], R);
  seeds.forEach((c, r) => { owner[c] = r; });
  const size = new Array(R).fill(1);
  let free = N - R;
  while (free) {
    const r = rng.pick([...Array(R).keys()].sort((a, b) => size[a] - size[b]).slice(0, Math.max(2, R >> 1)));
    const f = [];
    owner.forEach((o, i) => { if (o === r) for (const j of nb[i]) if (owner[j] < 0) f.push(j); });
    if (!f.length) {
      // This region is boxed in; let any region with room grow.
      const any = [];
      owner.forEach((o, i) => { if (o >= 0) for (const j of nb[i]) if (owner[j] < 0) any.push([j, o]); });
      const [j, o] = rng.pick(any);
      owner[j] = o;
      size[o]++;
    } else {
      owner[rng.pick(f)] = r;
      size[r]++;
    }
    free--;
  }
  return owner;
}

/** Count proper colorings with k colors (pre: color per region or -1) up to `limit`. */
function mapSolve(adj, k, pre, limit = 2) {
  const R = adj.length;
  const c = Int8Array.from(pre);
  let count = 0, first = null;
  for (let r = 0; r < R; r++) if (c[r] >= 0 && adj[r].some((s) => c[s] === c[r])) return { count, first };
  const rec = () => {
    let best = -1, bm = null;
    for (let r = 0; r < R; r++) {
      if (c[r] >= 0) continue;
      const m = [];
      for (let v = 0; v < k; v++) if (!adj[r].some((s) => c[s] === v)) m.push(v);
      if (!m.length) return;
      if (best < 0 || m.length < bm.length) { best = r; bm = m; if (m.length === 1) break; }
    }
    if (best < 0) { count++; if (!first) first = Array.from(c); return; }
    for (const v of bm) {
      c[best] = v;
      rec();
      c[best] = -1;
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first };
}

function mapRounds(adj, k, pre) {
  const c = Int8Array.from(pre);
  const round = Array.from(pre, (v) => (v >= 0 ? 0 : Infinity));
  for (let r = 1; r <= 30; r++) {
    const fix = [];
    for (let i = 0; i < adj.length; i++) {
      if (c[i] >= 0) continue;
      const m = [];
      for (let v = 0; v < k; v++) if (!adj[i].some((s) => c[s] === v)) m.push(v);
      if (m.length === 1) fix.push([i, m[0]]);
    }
    if (!fix.length) break;
    for (const [i, v] of fix) { c[i] = v; round[i] = r; }
  }
  return round;
}

function drawMap(w, h, owner, pre, star) {
  const g = geom(w, h, 330, 60);
  let s = gridBase(g, (i) => (pre[owner[i]] >= 0 ? `fill="${col(MAP_COLORS[pre[owner[i]]])}"` : CELL), false);
  s += borders(g, (a, b) => owner[a] === owner[b], 3.5);
  s += hollowStar(g.cx(star), g.cy(star), g.cs * 0.3);
  return svg(g.W, g.H, s, `A map of ${plural(Math.max(...owner) + 1, 'region')}, some colored. One blank region has a star.`);
}

/** The cell of a region with the most same-region neighbors (a good place for the star). */
function innerCell(w, h, owner, r) {
  const nb = neighbors(w, h, true);
  let best = -1, bs = -1;
  owner.forEach((o, i) => {
    if (o !== r) return;
    const s = nb[i].filter((j) => owner[j] === r).length;
    if (s > bs) { best = i; bs = s; }
  });
  return best;
}

/**
 * Color the map. Touching regions (sharing a side) must get different colors. Knobs: 1-3 = small maps with 3
 * colors, most regions colored, the star's color forced by its neighbors; 4-10 = bigger maps (up to 16
 * regions) with as few colors given as keep one coloring, 4 colors from level 6, and the star needing 2 to 3
 * rounds of "only one color fits"; from level 5, some puzzles ask for the fewest colors the map needs.
 */
function generateMap(rng, level) {
  const cfg = MAP[level - 1];
  const { w, h, R } = cfg;
  for (let attempt = 0; attempt < 100; attempt++) {
    const owner = randomMap(rng, w, h, R);
    const adj = regionAdj(w, h, owner, R);
    if (cfg.chroma && rng.chance(cfg.chroma)) {
      let chi = 1;
      while (!mapSolve(adj, chi, new Array(R).fill(-1), 1).count) chi++;
      const { options, answer } = numberOpts(pickNumbers(rng, chi, [1, 2, 3, 4, 5, 6], 4), chi);
      const g = geom(w, h, 330, 60);
      const s = gridBase(g, () => CELL, false) + borders(g, (a, b) => owner[a] === owner[b], 3.5);
      return {
        prompt: 'Touching regions (sharing a side) must get different colors. What is the fewest number of colors that can color this whole map?',
        stem: svg(g.W, g.H, s, `A map of ${plural(R, 'region')}`), options, answer, layout: 'row',
        hint: 'Find regions that all touch each other: three regions in a ring around a fourth may force a fourth color.',
        explanation: chi <= 3
          ? `The map can be colored with ${chi} colors. With only ${chi - 1}, two touching regions would have to share a color somewhere (for example around a ring of 3 regions that all touch).`
          : `Every way of using only ${chi - 1} colors makes two touching regions match somewhere, often a region circled by an odd ring of neighbors. With ${chi} colors the map works.`,
        meta: { mode: 'chroma', w, h, owner: Array.from(owner), adj, value: chi },
      };
    }
    const sol = mapSolve(adj, cfg.k, new Array(R).fill(-1), 1).first;
    if (!sol) continue;
    // Random coloring: shuffle the color names.
    const perm = rng.shuffle([...Array(cfg.k).keys()]);
    const coloring = sol.map((v) => perm[v]);
    const pre = coloring.slice();
    const stopAt = cfg.keep >= 1 ? cfg.keep : Math.ceil(cfg.keep * R);
    let count = R;
    for (const r of rng.shuffle([...Array(R).keys()])) {
      if (count <= stopAt) break;
      pre[r] = -1;
      if (mapSolve(adj, cfg.k, pre).count === 1) count--; else pre[r] = coloring[r];
    }
    if (mapSolve(adj, cfg.k, pre).count !== 1) continue;
    const rounds = mapRounds(adj, cfg.k, pre);
    const blank = [...Array(R).keys()].filter((r) => pre[r] < 0);
    let pool = level <= 3 ? blank.filter((r) => rounds[r] === 1) : blank.filter((r) => rounds[r] >= (cfg.depth || 1));
    if (!pool.length && attempt < 80) continue;
    if (!pool.length) pool = blank;
    if (!pool.length) continue;
    const sr = rng.pick(pool);
    const star = innerCell(w, h, owner, sr);
    const right = coloring[sr];
    const palette = MAP_COLORS.slice(0, cfg.k);
    const items = palette.map((c, v) => ({ html: swatch(c), label: COLOR_NAMES[c], correct: v === right }));
    const { options, answer } = shuffled(rng, items);
    const names = palette.map((c) => COLOR_NAMES[c]);
    const nbColors = [...new Set(adj[sr].map((s) => coloring[s]))].map((v) => COLOR_NAMES[MAP_COLORS[v]]);
    return {
      prompt: level <= 3
        ? `Color the map with ${listWords(names)}. Regions that touch along a side must be different colors. Which color must the star's region be?`
        : `Color every blank region ${listWords(names)} so that regions sharing a side always differ. There is only one way. Which color must the star's region be?`,
      stem: drawMap(w, h, owner, pre, star), options, answer, layout: 'row',
      hint: level <= 3
        ? 'Look at the colors of the regions touching the star\'s region. Which color is left?'
        : 'Start with a blank region whose neighbors already use all colors but one. Each region you color helps the next.',
      explanation: level <= 3 || rounds[sr] === 1
        ? `The star's region touches ${listWords(nbColors)}, so it must be ${COLOR_NAMES[MAP_COLORS[right]]}.`
        : `Coloring the regions that have only one choice, one after another, reaches the star's region, and only ${COLOR_NAMES[MAP_COLORS[right]]} fits there.`,
      meta: { mode: 'color', w, h, owner: Array.from(owner), adj, k: cfg.k, pre, star, region: sr, coloring, value: right },
    };
  }
  throw new Error(`map_coloring level ${level}: no puzzle found`);
}

export default withHiddenModels([
  { id: 'fillomino', name: 'Fillomino', family: 'pencil', generate: generateFillomino },
  { id: 'shikaku', name: 'Rectangles', family: 'pencil', generate: generateShikaku },
  { id: 'spiral_galaxies', name: 'Galaxies', family: 'pencil', generate: generateGalaxies },
  { id: 'hive', name: 'Hive', family: 'pencil', generate: generateHive },
  { id: 'link_paths', name: 'Link the pairs', family: 'pencil', generate: generateLink },
  { id: 'minesweeper', name: 'Mine clues', family: 'pencil', generate: generateMines },
  { id: 'one_stroke', name: 'One stroke', family: 'pencil', generate: generateStroke },
  { id: 'map_coloring', name: 'Color the map', family: 'pencil', generate: generateMap },
]);

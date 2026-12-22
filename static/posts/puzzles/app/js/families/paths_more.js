// Paths and robots, part 2: counting routes, best paths on a grid, one-way reachability, tours that visit
// every place, cheapest networks and best meeting points. Main inspiration: Bebras tasks on paths and graphs
// (count the paths, best-value path, do they meet, Hamiltonian tour, spanning tree, meeting point).
// Every answer is proved by a full search (dynamic programming, enumeration of paths or tours, Kruskal)
// before the puzzle is returned. Each puzzle carries `meta` (plain data) so the tests can solve it again.
import { svg, shape, text, line, rect, arrow, col, plural, INK, SUB, PAPER, CELL, LINE, ACCENT, wordOption, numberOption } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';
import { numberDistractors } from '../core/choices.js';

const LETTERS = 'ABCDEFGHIJKLMNOP';
const r1 = (n) => Math.round(n * 10) / 10;

/** Put the right option and the wrong ones in random order. items: [{ html, label, value, correct }]. */
function finish(rng, items) {
  const s = rng.shuffle(items);
  return { options: s.map((o) => ({ html: o.html, label: o.label })), answer: s.findIndex((o) => o.correct), values: s.map((o) => o.value) };
}

/** Letter options in alphabetical order (the letters sit in random places on the picture). */
function letterOptions(letters, right, what) {
  const sorted = letters.slice().sort();
  return { options: sorted.map((l) => ({ html: wordOption(l), label: `${what} ${l}` })), answer: sorted.indexOf(right), values: sorted };
}

/**
 * Number options: the answer plus k - 1 distinct positive wrong values. Typical mistakes from `cands` come
 * first on each side; the count below the answer is random, so its place in size order gives nothing away.
 * Returns null when there are not enough values.
 */
function numberItems(rng, ans, cands, k, unit) {
  let wrong;
  try {
    wrong = numberDistractors(rng, ans, cands.filter((v) => Number.isInteger(v) && v > 0), k, { min: 1 });
  } catch {
    return null;
  }
  return [ans, ...wrong].map((v, i) => ({ html: numberOption(v), label: unit ? plural(v, unit) : String(v), value: v, correct: i === 0 }));
}

// ---------------------------------------------------------------------------------------------
// Road maps (shared by reachability, cheapest network and meeting point)
// ---------------------------------------------------------------------------------------------

function segCross(a, b, c, d) {
  const o = (p, q, r) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
  return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
}
function distPointSeg(p, a, b) {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (vx * vx + vy * vy)));
  return Math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy);
}

/** A random planar road map: points spread out, short roads that never cross, connected, `extra` loops. */
function roadMap(rng, n, extra) {
  const W = 340, H = 250, pad = 26;
  const minD = n <= 6 ? 80 : n <= 8 ? 70 : 62;
  let pts;
  for (;;) {
    pts = [];
    for (let k = 0; k < 400 && pts.length < n; k++) {
      const p = [rng.int(pad, W - pad), rng.int(pad, H - pad)];
      if (pts.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) >= minD)) pts.push(p);
    }
    if (pts.length === n) break;
  }
  const cand = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) cand.push([i, j, Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])]);
  cand.sort((a, b) => a[2] - b[2]);
  const planar = [];
  for (const [i, j, len] of cand) {
    if (len > 190) continue;
    if (planar.some(([a, b]) => a !== i && a !== j && b !== i && b !== j && segCross(pts[a], pts[b], pts[i], pts[j]))) continue;
    if (pts.some((p, k) => k !== i && k !== j && distPointSeg(p, pts[i], pts[j]) < 28)) continue;
    planar.push([i, j]);
  }
  const root = [...Array(n).keys()];
  const find = (a) => (root[a] === a ? a : (root[a] = find(root[a])));
  const edges = [];
  const rest = [];
  for (const e of rng.shuffle(planar)) {
    const a = find(e[0]), b = find(e[1]);
    if (a !== b) {
      root[a] = b;
      edges.push(e);
    } else rest.push(e);
  }
  if (edges.length !== n - 1 || rest.length < extra) return null;
  edges.push(...rest.slice(0, extra));
  // Every road gets a label (a length or an arrow) at its middle: keep labels clear of towns and of each other.
  const mids = edges.map(([a, b]) => [(pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2]);
  for (let i = 0; i < mids.length; i++) {
    if (pts.some((p) => Math.hypot(p[0] - mids[i][0], p[1] - mids[i][1]) < 26)) return null;
    if (edges.some(([a, b], j) => j !== i && distPointSeg(mids[i], pts[a], pts[b]) < 13)) return null;
    for (let j = i + 1; j < mids.length; j++) if (Math.hypot(mids[i][0] - mids[j][0], mids[i][1] - mids[j][1]) < 28) return null;
  }
  return { pts, edges };
}

/** Letters for towns, from left to right, so letters are easy to find. */
function townNames(pts) {
  const order = [...Array(pts.length).keys()].sort((a, b) => pts[a][0] - pts[b][0] || pts[a][1] - pts[b][1]);
  const names = [];
  order.forEach((v, i) => (names[v] = LETTERS[i]));
  return names;
}

/**
 * Draw a road map. opts: w (road lengths or null), oneWay (per road: true when it runs a to b only),
 * names, fill (town index to color name), roadColor (per road color name), bold (road index drawn thick), label.
 */
function drawMap(pts, edges, opts) {
  const { w = null, oneWay = null, names, fill = {}, roadColor = null, bold = -1, label, houses = {} } = opts;
  const R = 15;
  let out = '';
  edges.forEach(([a, b], k) => {
    const color = roadColor ? col(roadColor[k]) : k === bold ? ACCENT : SUB;
    const sw = roadColor ? 7 : k === bold ? 7 : 4;
    if (oneWay && oneWay[k]) {
      const [x1, y1] = pts[a], [x2, y2] = pts[b];
      const d = Math.hypot(x2 - x1, y2 - y1);
      const ux = (x2 - x1) / d, uy = (y2 - y1) / d;
      out += line(x1 + ux * R, y1 + uy * R, x2 - ux * R, y2 - uy * R, { color, sw });
      // The arrow head sits in the middle of the road, where it is easy to see.
      const mx = (x1 + x2) / 2 + ux * 9, my = (y1 + y2) / 2 + uy * 9;
      out += arrow(mx - ux * 20, my - uy * 20, mx, my, { color: INK, sw: 0.1, head: 15 });
    } else out += line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], { color, sw });
  });
  if (w) {
    edges.forEach(([a, b], k) => {
      const mx = (pts[a][0] + pts[b][0]) / 2, my = (pts[a][1] + pts[b][1]) / 2;
      const lw = String(w[k]).length > 1 ? 26 : 20;
      out += rect(mx - lw / 2, my - 10, lw, 20, { fill: PAPER, stroke: LINE, sw: 1, rx: 5 });
      out += text(mx, my, w[k], { size: 14, weight: 700 });
    });
  }
  pts.forEach((p, i) => {
    if (houses[i]) {
      // A friend's home: a small house on top of the town.
      const c = houses[i];
      out += `<polygon points="${p[0] - 17},${p[1] - 4} ${p[0]},${p[1] - 20} ${p[0] + 17},${p[1] - 4}" fill="${col(c)}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>`;
      out += rect(p[0] - 13, p[1] - 4, 26, 20, { fill: CELL, sw: 2 });
      out += text(p[0], p[1] + 6, names[i], { size: 13 });
      return;
    }
    const f = fill[i];
    if (f) out += `<circle cx="${p[0]}" cy="${p[1]}" r="${R}" fill="${PAPER}"/>`;
    out += `<circle cx="${p[0]}" cy="${p[1]}" r="${R}" fill="${f ? col(f) : CELL}" ${f ? 'fill-opacity="0.6"' : ''} stroke="${INK}" stroke-width="2.5"/>`;
    out += text(p[0], p[1], names[i], { size: 15 });
  });
  return svg(340, 250, out, label);
}

/** Shortest distances from s (Dijkstra on a small map). */
function dijkstra(n, edges, w, s) {
  const dist = new Array(n).fill(Infinity);
  const done = new Array(n).fill(false);
  dist[s] = 0;
  for (let it = 0; it < n; it++) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!done[i] && (u < 0 || dist[i] < dist[u])) u = i;
    if (u < 0 || dist[u] === Infinity) break;
    done[u] = true;
    edges.forEach(([a, b], k) => {
      const v = a === u ? b : b === u ? a : -1;
      if (v >= 0 && dist[u] + w[k] < dist[v]) dist[v] = dist[u] + w[k];
    });
  }
  return dist;
}

// ---------------------------------------------------------------------------------------------
// 1. Count the paths
// ---------------------------------------------------------------------------------------------

const COUNT = [
  { mode: 'dag', sizes: [[1, 2, 1], [1, 2, 2, 1]], opts: 3 },
  { mode: 'dag', sizes: [[1, 2, 2, 1], [1, 3, 2, 1], [1, 2, 3, 1]], opts: 3 },
  { mode: 'dag', sizes: [[1, 2, 3, 1], [1, 3, 3, 1], [1, 2, 2, 2, 1]], opts: 4 },
  { mode: 'mix', sizes: [[1, 3, 3, 2, 1], [1, 2, 3, 2, 1]], grid: [2, 2, 1], opts: 4 },
  { mode: 'grid', grid: [3, 2, 1], opts: 4 },
  { mode: 'mix', sizes: [[1, 3, 4, 3, 1], [1, 3, 3, 3, 1]], grid: [3, 3, 2], opts: 5 },
  { mode: 'grid', grid: [4, 3, 2], opts: 5 },
  { mode: 'grid', grid: [4, 4, 3], via: 0.4, opts: 5 },
  { mode: 'grid', grid: [5, 4, 3], via: 0.6, opts: 6 },
  { mode: 'grid', grid: [5, 5, 4], via: 0.7, opts: 6 },
];

/** Layered one-way network: columns of dots, arrows only to the next column, no two arrows cross. */
function dagNetwork(rng, sizes) {
  const cols = [];
  let id = 0;
  for (const s of sizes) cols.push([...Array(s)].map(() => id++));
  const edges = [];
  for (let c = 0; c + 1 < cols.length; c++) {
    const A = cols[c], B = cols[c + 1];
    let i = 0, j = 0;
    edges.push([A[0], B[0]]);
    while (i < A.length - 1 || j < B.length - 1) {
      const m = [];
      if (i < A.length - 1) m.push('i');
      if (j < B.length - 1) m.push('j');
      if (i < A.length - 1 && j < B.length - 1) m.push('b');
      const step = rng.pick(m);
      if (step !== 'j') i++;
      if (step !== 'i') j++;
      edges.push([A[i], B[j]]);
    }
  }
  return { cols, edges, n: id };
}

/** Ways to reach every dot of a layered network from dot 0 (dots are numbered column by column). */
function dagWays(n, edges, skip = -1) {
  const ways = new Array(n).fill(0);
  ways[0] = 1;
  const sorted = edges.map((e, k) => [...e, k]).sort((a, b) => a[0] - b[0]);
  for (const [a, b, k] of sorted) if (k !== skip) ways[b] += ways[a];
  return ways;
}

function dagCountPuzzle(rng, level, cfg) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const sizes = rng.pick(cfg.sizes);
    const { cols, edges, n } = dagNetwork(rng, sizes);
    const ways = dagWays(n, edges);
    const t = n - 1;
    const ans = ways[t];
    if (ans < 2 || (level <= 2 && ans > 4) || ans > 12) continue;
    // A typical slip: forgetting one branch.
    const forgot = edges.map((_, k) => dagWays(n, edges, k)[t]).filter((v) => v > 0 && v < ans);
    const items = numberItems(rng, ans, [rng.pick(forgot.length ? forgot : [ans - 1]), ans + 1, ans - 1, edges.length, n - 2, ans + 2], cfg.opts, 'way');
    if (!items) continue;
    const W = 330, H = 220;
    const xs = (c) => 30 + (c * (W - 60)) / (cols.length - 1);
    const pos = [];
    cols.forEach((ids, c) => ids.forEach((v, i) => (pos[v] = [xs(c), H / 2 + (i - (ids.length - 1) / 2) * 62])));
    let out = '';
    for (const [a, b] of edges) {
      const [x1, y1] = pos[a], [x2, y2] = pos[b];
      const d = Math.hypot(x2 - x1, y2 - y1);
      const ux = (x2 - x1) / d, uy = (y2 - y1) / d;
      out += arrow(x1 + ux * 17, y1 + uy * 17, x2 - ux * 19, y2 - uy * 19, { color: INK, sw: 3, head: 12 });
    }
    for (let v = 0; v < n; v++) {
      const [x, y] = pos[v];
      if (v === 0) out += shape('circle', x, y, 15, { color: 'blue' });
      else if (v === t) out += shape('star', x, y, 17, { color: 'yellow' });
      else out += `<circle cx="${x}" cy="${y}" r="11" fill="${CELL}" stroke="${INK}" stroke-width="2.5"/>`;
    }
    const { options, answer, values } = finish(rng, items);
    return {
      prompt: level <= 3 ? 'Follow the arrows from the blue dot to the star. How many different ways are there?' : 'Moving only along the arrows, how many different ways lead from the blue dot to the star?',
      stem: svg(W, H, out, `A network of ${plural(n, 'dot')} joined by ${plural(edges.length, 'arrow')}, from a blue dot to a star`),
      options,
      answer,
      layout: countLayout(values),
      hint: level <= 3 ? 'Trace each way with your finger. Start with the top way, then try the next one down.' : 'Write on each dot how many ways reach it: add up the numbers of the dots whose arrows point to it.',
      explanation: `There are ${plural(ans, 'way')}. The ways into each dot add up, and they add up to ${ans} at the star.`,
      meta: { kind: 'dag', n, edges, s: 0, t, values },
    };
  }
  throw new Error('count paths: no network found');
}

/** Two wide columns when a number has three digits or more, so big numbers keep space around them. */
const countLayout = (values) => (values.some((v) => Math.abs(v) >= 100) ? 'grid' : 'row');

/** Right and down street segments of a w by h block grid. Corner id = y * (w + 1) + x. */
function gridSegments(w, h) {
  const segs = [];
  for (let y = 0; y <= h; y++) for (let x = 0; x <= w; x++) {
    const id = y * (w + 1) + x;
    if (x < w) segs.push([id, id + 1]);
    if (y < h) segs.push([id, id + w + 1]);
  }
  return segs;
}

/** Number of right-and-down walks between two corners that avoid closed segments. */
function gridWays(w, h, closed, from, to) {
  const N = (w + 1) * (h + 1);
  const ways = new Array(N).fill(0);
  ways[from] = 1;
  const shut = new Set(closed.map(([a, b]) => `${a}-${b}`));
  for (let id = from + 1; id < N; id++) {
    const x = id % (w + 1);
    if (x > 0 && !shut.has(`${id - 1}-${id}`)) ways[id] += ways[id - 1];
    if (id - w - 1 >= 0 && !shut.has(`${id - w - 1}-${id}`)) ways[id] += ways[id - w - 1];
  }
  return ways[to];
}

function gridCountPuzzle(rng, level, cfg) {
  const [w, h, k] = cfg.grid;
  const N = (w + 1) * (h + 1);
  const S = 0, T = N - 1;
  const segs = gridSegments(w, h);
  const free = gridWays(w, h, [], S, T);
  for (let attempt = 0; attempt < 300; attempt++) {
    const nClosed = rng.int(Math.max(0, k - 1), k);
    const closed = rng.sample(segs, nClosed).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const total = gridWays(w, h, closed, S, T);
    if (total < 3) continue;
    // Every closed street must matter.
    const without = closed.map((_, i) => gridWays(w, h, closed.filter((__, j) => j !== i), S, T));
    if (without.some((v) => v === total)) continue;
    let via = -1, ans = total, a = 0, b = 0;
    if (cfg.via && rng.chance(cfg.via)) {
      const inner = [];
      for (let id = 0; id < N; id++) {
        const x = id % (w + 1), y = (id - x) / (w + 1);
        if (x > 0 && y > 0 && x < w && y < h) inner.push(id);
      }
      const p = rng.pick(inner);
      a = gridWays(w, h, closed, S, p);
      b = gridWays(w, h, closed, p, T);
      if (a < 2 || b < 2 || a * b === total) continue;
      via = p;
      ans = a * b;
    }
    if (ans < 3 || ans > 150) continue;
    const cands = via >= 0 ? [total, a + b, ans + 1, ans - 1, ans + a, ans - b, ans + 2] : [free, ...without, ans + 1, ans - 1, ans + 2, ans - 2];
    const items = numberItems(rng, ans, cands, cfg.opts, 'way');
    if (!items) continue;
    const cs = Math.min(70, Math.floor(270 / Math.max(w, h)));
    const ox = (330 - w * cs) / 2, oy = 22;
    const P = (id) => [ox + (id % (w + 1)) * cs, oy + Math.floor(id / (w + 1)) * cs];
    let out = '';
    for (const [p, q] of segs) out += line(...P(p), ...P(q), { color: SUB, sw: 6 });
    for (const [p, q] of closed) {
      const [x1, y1] = P(p), [x2, y2] = P(q);
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const horiz = y1 === y2;
      out += horiz ? rect(mx - 5, my - 15, 10, 30, { fill: col('red'), stroke: INK, sw: 1.5, rx: 2 }) : rect(mx - 15, my - 5, 30, 10, { fill: col('red'), stroke: INK, sw: 1.5, rx: 2 });
    }
    if (via >= 0) out += `<circle cx="${P(via)[0]}" cy="${P(via)[1]}" r="11" fill="none" stroke="var(--pz-yellow-line)" stroke-width="6"/>`;
    out += shape('circle', ...P(S), 13, { color: 'blue' });
    out += shape('star', ...P(T), 16, { color: 'yellow' });
    const { options, answer, values } = finish(rng, items);
    const rules = `${closed.length ? ' A red bar closes a street.' : ''}${via >= 0 ? ' Every way must pass through the yellow ring.' : ''}`;
    return {
      prompt: `Walking only right or down along the streets, how many different ways lead from the blue dot to the star?${rules}`,
      stem: svg(330, oy + h * cs + 22, out, `A street grid of ${w} by ${h} blocks${closed.length ? ` with ${plural(closed.length, 'closed street')}` : ''}`),
      options,
      answer,
      layout: countLayout(values),
      hint: via >= 0 ? 'Count the ways from the dot to the ring, then from the ring to the star. Each first part goes with each second part.' : 'Write a number on each corner: the ways from the corner on its left plus the ways from the corner above it.',
      explanation:
        via >= 0
          ? `There are ${plural(a, 'way')} to the ring and ${plural(b, 'way')} from the ring to the star, so ${a} × ${b} = ${ans}.`
          : `Adding the ways into each corner, from the top left, gives ${ans} at the star.${closed.length ? ` With no closed streets there would be ${free}.` : ''}`,
      meta: { kind: 'grid', w, h, closed, via, values },
    };
  }
  throw new Error('count paths: no grid found');
}

/**
 * Count the paths. Level knobs: levels 1 to 3 are one-way networks of 4 to 8 dots (2 to 12 ways, no arrows
 * crossing); level 4 mixes bigger networks with a 2 by 2 street grid; from level 5 street grids grow from
 * 3 by 2 to 5 by 5 blocks with up to 4 closed streets (each one changes the count); levels 8 to 10 often add
 * a corner every way must pass. Options grow from 3 to 6 numbers, wrong ones from a forgotten branch, the
 * count with no closed streets, or the sum instead of the product.
 */
function generateCountPaths(rng, level) {
  const cfg = COUNT[level - 1];
  if (cfg.mode === 'dag' || (cfg.mode === 'mix' && rng.chance(0.5))) return dagCountPuzzle(rng, level, cfg);
  return gridCountPuzzle(rng, level, cfg);
}

// ---------------------------------------------------------------------------------------------
// 2. Best path (moving only right and down)
// ---------------------------------------------------------------------------------------------

const BEST = [
  { r: 2, c: 3, max: 3, mode: 'pick', opts: 3 },
  { r: 3, c: 3, max: 3, mode: 'pick', opts: 3 },
  { r: 3, c: 3, max: 4, mode: 'pick', opts: 4 },
  { r: 3, c: 3, max: 6, mode: 'mix', opts: 4 },
  { r: 3, c: 4, max: 9, mode: 'mix', opts: 4 },
  { r: 4, c: 4, max: 9, mode: 'mix', opts: 5 },
  { r: 4, c: 5, max: 9, mode: 'num', opts: 5, least: 0.4 },
  { r: 5, c: 5, max: 12, mode: 'num', opts: 5, least: 0.4 },
  { r: 5, c: 6, max: 15, mode: 'num', opts: 6, least: 0.4 },
  { r: 6, c: 6, max: 19, mode: 'num', opts: 6, least: 0.5 },
];

/** Every right-and-down path through an r by c grid, as strings of R and D. */
function monotonePaths(r, c) {
  const out = [];
  const rec = (s, R, D) => {
    if (R === c - 1 && D === r - 1) return out.push(s);
    if (R < c - 1) rec(s + 'R', R + 1, D);
    if (D < r - 1) rec(s + 'D', R, D + 1);
  };
  rec('', 0, 0);
  return out;
}

/** Cells visited by a path (cell id = y * c + x), including the first and the last. */
function pathCells(p, c) {
  let x = 0, y = 0;
  const out = [0];
  for (const m of p) {
    if (m === 'R') x++;
    else y++;
    out.push(y * c + x);
  }
  return out;
}

const pathWords = (p) => p.split('').map((m) => (m === 'R' ? 'right' : 'down')).join(', ');

/** The greedy walk: always step to the better of the two next squares. */
function greedyPath(vals, r, c, least) {
  let x = 0, y = 0, s = '';
  while (x < c - 1 || y < r - 1) {
    const right = x < c - 1 ? vals[y * c + x + 1] : null;
    const down = y < r - 1 ? vals[(y + 1) * c + x] : null;
    const goRight = down === null || (right !== null && (least ? right <= down : right >= down));
    if (goRight) { x++; s += 'R'; } else { y++; s += 'D'; }
  }
  return s;
}

function drawCoinGrid(vals, r, c, cs, ox, oy, pics, least, path) {
  let out = '';
  for (let y = 0; y < r; y++) for (let x = 0; x < c; x++) {
    const v = vals[y * c + x];
    const X = ox + x * cs, Y = oy + y * cs;
    out += rect(X, Y, cs, cs, { fill: CELL, stroke: LINE, sw: 1.5 });
    if (pics) {
      // Coins drawn as yellow dots, so the youngest players can count them.
      const spots = [[], [[0, 0]], [[-0.2, -0.2], [0.2, 0.2]], [[-0.22, -0.2], [0.22, -0.2], [0, 0.2]], [[-0.2, -0.2], [0.2, -0.2], [-0.2, 0.2], [0.2, 0.2]]][v];
      for (const [dx, dy] of spots) out += `<circle cx="${r1(X + cs / 2 + dx * cs)}" cy="${r1(Y + cs / 2 + dy * cs)}" r="${r1(cs * 0.14)}" fill="${col('yellow')}" stroke="${INK}" stroke-width="1.5"/>`;
    } else out += text(X + cs / 2, Y + cs / 2, v, { size: Math.min(24, cs * 0.45), color: least ? col('red') : INK });
  }
  out += rect(ox, oy, c * cs, r * cs, { stroke: INK, sw: 3 });
  if (path) {
    const pts = pathCells(path, c).map((id) => `${r1(ox + (id % c) * cs + cs / 2)},${r1(oy + Math.floor(id / c) * cs + cs / 2)}`);
    out += `<polyline points="${pts.join(' ')}" fill="none" stroke="${ACCENT}" stroke-width="${r1(cs * 0.16)}" stroke-opacity="0.75" stroke-linecap="round" stroke-linejoin="round"/>`;
  }
  return out;
}

/**
 * Best path. Level knobs: grids grow from 2 by 3 (level 1) to 6 by 6 (level 10); levels 1 to 3 draw coins as dots
 * and ask which drawn path collects the most; levels 4 to 6 mix that with "what is the most" numbers; from level 7
 * some grids are tolls (least cost). The best path is unique, and from level 4 the greedy walk is never best.
 */
function generateBestPath(rng, level) {
  const cfg = BEST[level - 1];
  const { r, c } = cfg;
  const all = monotonePaths(r, c);
  const pics = level <= 3;
  for (let attempt = 0; attempt < 300; attempt++) {
    const least = !!cfg.least && rng.chance(cfg.least);
    const lo = least || level >= 4 ? 1 : 0;
    const vals = [...Array(r * c)].map(() => rng.int(lo, cfg.max));
    const total = (p) => pathCells(p, c).reduce((s, id) => s + vals[id], 0);
    const scored = all.map((p) => ({ p, t: total(p) })).sort((a, b) => (least ? a.t - b.t : b.t - a.t));
    const best = scored[0];
    if (scored[1].t === best.t) continue;
    const greedy = greedyPath(vals, r, c, least);
    const greedyT = total(greedy);
    // From level 4 the greedy walk must be a trap.
    if (level >= 4 && greedy === best.p) continue;
    const pick = cfg.mode === 'pick' || (cfg.mode === 'mix' && rng.chance(0.35));
    let items;
    if (pick) {
      const edgeA = 'R'.repeat(c - 1) + 'D'.repeat(r - 1), edgeB = 'D'.repeat(r - 1) + 'R'.repeat(c - 1);
      const wrong = [...new Set([greedy, edgeA, edgeB, ...rng.shuffle(all)])].filter((p) => p !== best.p).slice(0, cfg.opts - 1);
      if (wrong.length < cfg.opts - 1) continue;
      const cs = Math.min(44, Math.floor(150 / c));
      items = [best.p, ...wrong].map((p, i) => ({
        html: svg(c * cs + 6, r * cs + 6, drawCoinGrid(vals, r, c, cs, 3, 3, pics, least, p), `Path: ${pathWords(p)}`),
        label: `Path: ${pathWords(p)}`,
        value: p,
        correct: i === 0,
      }));
    } else {
      const second = scored.find((s) => s.t !== best.t).t;
      items = numberItems(rng, best.t, [greedyT, second, best.t + 1, best.t - 1, total('R'.repeat(c - 1) + 'D'.repeat(r - 1)), best.t + 2], cfg.opts, least ? null : 'coin');
      if (!items) continue;
    }
    const cs = Math.min(64, Math.floor(280 / Math.max(r, c)));
    const ox = (340 - c * cs) / 2, oy = 6;
    let out = drawCoinGrid(vals, r, c, cs, ox, oy, pics, least, null);
    out += arrow(ox - 26, oy + cs / 2, ox - 4, oy + cs / 2, { color: col('blue'), sw: 4, head: 11 });
    out += arrow(ox + c * cs - cs / 2, oy + r * cs + 2, ox + c * cs - cs / 2, oy + r * cs + 22, { color: col('blue'), sw: 4, head: 11 });
    const stem = svg(340, oy + r * cs + 26, out, `A ${r} by ${c} grid of squares, each with a number of ${least ? 'toll coins to pay' : 'coins'}`);
    const { options, answer, values } = finish(rng, items);
    const prompt = least
      ? pick
        ? 'You pay the number on every square you step on. Moving only right or down, which path costs the least?'
        : 'Enter at the top left and leave at the bottom right, moving only right or down. You pay the number on every square you step on. What is the least you can pay?'
      : pick
        ? level <= 3
          ? 'Go from the top left square to the bottom right square, moving only right or down. Which path picks up the most coins?'
          : 'Moving only right or down, which path collects the most coins?'
        : 'Enter at the top left and leave at the bottom right, moving only right or down. What is the most coins you can collect?';
    return {
      prompt,
      stem,
      options,
      answer,
      layout: pick ? 'grid' : 'row',
      hint: level <= 3 ? 'Count the coins along each path, then pick the biggest pile.' : `Write on each square the ${least ? 'least' : 'most'} you can have when you reach it: its number plus the ${least ? 'smaller' : 'bigger'} of the totals above and to its left.`,
      explanation: `The path ${pathWords(best.p)} ${least ? 'costs' : 'collects'} ${best.t}, the ${least ? 'least' : 'most'} of all paths.${greedy !== best.p ? ` Always stepping to the ${least ? 'cheaper' : 'richer'} next square ${least ? 'costs' : 'collects only'} ${greedyT}.` : ''}`,
      meta: { kind: least ? 'least' : 'most', r, c, vals, question: pick ? 'path' : 'total', values },
    };
  }
  throw new Error('best path: no grid found');
}

// ---------------------------------------------------------------------------------------------
// 3. Who can meet? (one-way roads)
// ---------------------------------------------------------------------------------------------

const REACH = [
  { n: 5, mode: ['one'], opts: 3, two: 0 },
  { n: 5, mode: ['one'], opts: 3, two: 0 },
  { n: 6, mode: ['one'], opts: 4, two: 0 },
  { n: 6, mode: ['one', 'both'], opts: 4, two: 0 },
  { n: 7, mode: ['both'], opts: 4, two: 0 },
  { n: 7, mode: ['both'], opts: 5, two: 0.15 },
  { n: 8, mode: ['both', 'none'], opts: 5, two: 0.2 },
  { n: 8, mode: ['both', 'none'], opts: 5, two: 0.25 },
  { n: 9, mode: ['both', 'none'], opts: 6, two: 0.25 },
  { n: 10, mode: ['both', 'none'], opts: 6, two: 0.3 },
];

/** Places reachable from s along roads (oneWay[k] true: only a to b). */
function reachable(n, edges, oneWay, s) {
  const seen = new Set([s]);
  const q = [s];
  while (q.length) {
    const u = q.shift();
    edges.forEach(([a, b], k) => {
      let v = -1;
      if (a === u) v = b;
      else if (b === u && !oneWay[k]) v = a;
      if (v >= 0 && !seen.has(v)) {
        seen.add(v);
        q.push(v);
      }
    });
  }
  return seen;
}

const START_COLORS = ['green', 'red', 'purple'];
const START_WORDS = ['green', 'red', 'purple'];

/**
 * Who can meet? Level knobs: 5 to 10 places on a map of one-way roads; levels 1 to 4 ask which listed place one
 * beaver can reach (exactly one can); from level 4 two beavers and the one place both reach; from level 7 also the
 * one place none of 2 or 3 beavers reach; from level 6 some roads go both ways. 3 to 6 letter options.
 */
function generateReach(rng, level) {
  const cfg = REACH[level - 1];
  const { n } = cfg;
  for (let attempt = 0; attempt < 500; attempt++) {
    const map = roadMap(rng, n, Math.round(n * 0.4) + 1);
    if (!map) continue;
    const { pts, edges } = map;
    const oneWay = edges.map(() => !rng.chance(cfg.two));
    // Each road runs a to b; flip some so arrows point both ways across the map.
    const dirEdges = edges.map(([a, b]) => (rng.chance(0.5) ? [a, b] : [b, a]));
    const mode = rng.pick(cfg.mode);
    const k = mode === 'one' ? 1 : mode === 'both' ? 2 : rng.int(2, 3);
    const starts = rng.sample([...Array(n).keys()], k);
    const sets = starts.map((s) => reachable(n, dirEdges, oneWay, s));
    const others = [...Array(n).keys()].filter((v) => !starts.includes(v));
    let right, wrongPool;
    if (mode === 'one') {
      const yes = others.filter((v) => sets[0].has(v));
      const no = others.filter((v) => !sets[0].has(v));
      if (!yes.length || no.length < cfg.opts - 1) continue;
      // The answer is not next to the start, so the child must follow more than one arrow.
      const far = yes.filter((v) => !dirEdges.some(([a, b], e) => (a === starts[0] && b === v) || (!oneWay[e] && b === starts[0] && a === v)));
      if (level >= 2 && !far.length) continue;
      right = rng.pick(level >= 2 ? far : yes);
      wrongPool = no;
    } else if (mode === 'both') {
      const both = others.filter((v) => sets[0].has(v) && sets[1].has(v));
      if (both.length !== 1) continue;
      right = both[0];
      const one = others.filter((v) => v !== right && (sets[0].has(v) || sets[1].has(v)));
      if (one.length < 2) continue;
      wrongPool = [...rng.shuffle(one), ...rng.shuffle(others.filter((v) => v !== right && !one.includes(v)))];
    } else {
      const none = others.filter((v) => sets.every((s) => !s.has(v)));
      if (none.length !== 1) continue;
      right = none[0];
      // Places that only one traveler reaches are the near misses.
      wrongPool = rng.shuffle(others.filter((v) => v !== right)).sort((a, b) => sets.filter((s) => s.has(a)).length - sets.filter((s) => s.has(b)).length);
    }
    if (wrongPool.length < cfg.opts - 1) continue;
    const names = townNames(pts);
    const chosen = [right, ...wrongPool.slice(0, cfg.opts - 1)];
    const { options, answer, values } = letterOptions(chosen.map((v) => names[v]), names[right], 'Place');
    const fill = {};
    starts.forEach((s, i) => (fill[s] = START_COLORS[i]));
    const twoWay = oneWay.some((o) => !o);
    const rule = `Follow the arrows: roads are one-way.${twoWay ? ' A road with no arrow goes both ways.' : ''}`;
    const sw = starts.map((s, i) => `${START_WORDS[i]} place ${names[s]}`);
    let prompt, hint, explanation;
    if (mode === 'one') {
      prompt = level <= 3 ? `A beaver starts at the green place. It can only go the way the arrows point. Which of these places can it reach?` : `A beaver starts at the green place ${names[starts[0]]}. ${rule} Which of these places can it reach?`;
      hint = 'Put your finger on the green place and move only the way the arrows point.';
      explanation = `From ${names[starts[0]]} the arrows lead to ${names[right]}. No arrows lead to the other places on the list.`;
    } else if (mode === 'both') {
      prompt = `Two beavers start at the ${sw[0]} and the ${sw[1]}. ${rule} Which place can both of them reach?`;
      hint = 'Mark every place the first beaver can reach. Then follow the second beaver and look for a marked place.';
      explanation = `${names[right]} is the only place both beavers can reach. The other places can be reached by one beaver at most.`;
    } else {
      prompt = `Beavers start at the ${sw.slice(0, -1).join(', the ')} and the ${sw[sw.length - 1]}. ${rule} Which place can none of them reach?`;
      hint = 'Mark every place each beaver can reach. One place stays unmarked.';
      explanation = `No arrows lead to ${names[right]} from any start. Every other place can be reached by at least one beaver.`;
    }
    return {
      prompt,
      stem: drawMap(pts, dirEdges, { oneWay, names, fill, label: `A map of ${plural(n, 'place')} joined by roads, most of them one-way` }),
      options,
      answer,
      layout: 'row',
      hint,
      explanation,
      meta: { kind: mode, n, edges: dirEdges, oneWay, starts, names, values },
    };
  }
  throw new Error('reachability: no map found');
}

// ---------------------------------------------------------------------------------------------
// 4. Visit every place (Hamiltonian paths through rooms)
// ---------------------------------------------------------------------------------------------

const VISIT = [
  { w: 2, h: 2, modes: ['route'], opts: 3 },
  { w: 3, h: 2, modes: ['route'], opts: 3 },
  { w: 3, h: 2, modes: ['route'], opts: 4 },
  { w: 3, h: 3, modes: ['route', 'start'], opts: 4 },
  { w: 3, h: 3, modes: ['start'], opts: 4 },
  { w: 3, h: 3, modes: ['start', 'impossible'], opts: 4 },
  { w: 4, h: 3, modes: ['start', 'impossible'], opts: 5 },
  { w: 4, h: 3, modes: ['start', 'impossible'], opts: 5 },
  { w: 4, h: 4, modes: ['start', 'impossible'], opts: 6 },
  { w: 4, h: 4, modes: ['start', 'impossible'], opts: 6 },
];

/** Rooms in a w by h block, joined by doors: a random spanning tree plus `extra` more doors. */
function roomLayout(rng, w, h, extra) {
  const n = w * h;
  const all = [];
  for (let id = 0; id < n; id++) {
    if (id % w < w - 1) all.push([id, id + 1]);
    if (id + w < n) all.push([id, id + w]);
  }
  const root = [...Array(n).keys()];
  const find = (a) => (root[a] === a ? a : (root[a] = find(root[a])));
  const doors = [], rest = [];
  for (const e of rng.shuffle(all)) {
    const a = find(e[0]), b = find(e[1]);
    if (a !== b) { root[a] = b; doors.push(e); } else rest.push(e);
  }
  doors.push(...rest.slice(0, extra));
  return doors.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

/** Every route that visits each room once, as lists of rooms (stops at `cap` routes). */
function hamPaths(n, doors, cap = 5000) {
  const adj = Array.from({ length: n }, () => []);
  for (const [a, b] of doors) { adj[a].push(b); adj[b].push(a); }
  const out = [];
  const seen = new Array(n).fill(false);
  const path = [];
  const go = (u) => {
    if (out.length >= cap) return;
    seen[u] = true;
    path.push(u);
    if (path.length === n) out.push(path.slice());
    else for (const v of adj[u]) if (!seen[v]) go(v);
    path.pop();
    seen[u] = false;
  };
  for (let s = 0; s < n; s++) go(s);
  return out;
}

function drawRooms(w, h, doors, cs, ox, oy, opts = {}) {
  const { names = null, mark = {} } = opts;
  const has = new Set(doors.map(([a, b]) => `${a}-${b}`));
  let out = rect(ox, oy, w * cs, h * cs, { fill: CELL, stroke: 'none' });
  for (const [id, c] of Object.entries(mark)) {
    const x = id % w, y = Math.floor(id / w);
    out += rect(ox + x * cs + 3, oy + y * cs + 3, cs - 6, cs - 6, { fill: col(c), stroke: 'none', rx: 4 }).replace('/>', ' fill-opacity="0.45"/>');
  }
  // A door is an opening: only a thin pale line marks the room edge there. A wall is a thick dark line.
  let walls = '', open = '';
  for (let id = 0; id < w * h; id++) {
    const x = id % w, y = Math.floor(id / w);
    const X = ox + x * cs, Y = oy + y * cs;
    if (x < w - 1) {
      const seg = `M${r1(X + cs)} ${r1(Y)}V${r1(Y + cs)}`;
      if (has.has(`${id}-${id + 1}`)) open += seg;
      else walls += seg;
    }
    if (y < h - 1) {
      const seg = `M${r1(X)} ${r1(Y + cs)}H${r1(X + cs)}`;
      if (has.has(`${id}-${id + w}`)) open += seg;
      else walls += seg;
    }
  }
  out += `<path d="${open}" fill="none" stroke="${LINE}" stroke-width="1.5" stroke-dasharray="4 4"/>`;
  out += `<path d="${walls}" fill="none" stroke="${INK}" stroke-width="${cs > 50 ? 5 : 4}" stroke-linecap="round"/>`;
  out += rect(ox, oy, w * cs, h * cs, { stroke: INK, sw: cs > 50 ? 5 : 4 });
  if (names) for (let id = 0; id < w * h; id++) out += text(ox + (id % w) * cs + cs / 2, oy + Math.floor(id / w) * cs + cs / 2, names[id], { size: Math.min(22, cs * 0.36) });
  return out;
}

const isRoute = (seq, n, doors) => {
  const has = new Set(doors.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`));
  return seq.length === n && new Set(seq).size === n && seq.every((v, i) => i === 0 || has.has(`${Math.min(v, seq[i - 1])}-${Math.max(v, seq[i - 1])}`));
};

/**
 * Visit every place. Level knobs: floor plans grow from 2 by 2 to 4 by 4 rooms; levels 1 to 4 ask which walk from
 * the green room visits every room once (wrong walks cross a wall, miss a room or repeat one); from level 4 the
 * walk must end in the yellow room and exactly one start works; from level 6 also which plan has no such walk.
 */
function generateVisitAll(rng, level) {
  const cfg = VISIT[level - 1];
  const { w, h } = cfg;
  const n = w * h;
  const cs = Math.min(78, Math.floor(300 / Math.max(w, h + 0.4)));
  const ox = (330 - w * cs) / 2, oy = 6;
  const mode = rng.pick(cfg.modes);
  for (let attempt = 0; attempt < 400; attempt++) {
    if (mode === 'impossible') {
      // Several floor plans; exactly one has no route through every room.
      const k = Math.min(cfg.opts, 4);
      const plans = [];
      let bad = null;
      for (let t = 0; t < 200 && plans.length < k; t++) {
        const doors = roomLayout(rng, w, h, rng.int(0, Math.floor(n / 4)));
        const key = doors.map((d) => d.join('-')).join(',');
        if (plans.some((p) => p.key === key)) continue;
        const ok = hamPaths(n, doors, 1).length > 0;
        if (!ok && !bad) { bad = { doors, key }; plans.push(bad); } else if (ok && plans.length < k - (bad ? 0 : 1)) plans.push({ doors, key });
      }
      if (!bad || plans.length < k) continue;
      const ocs = Math.floor(116 / Math.max(w, h));
      const items = plans.map((p) => ({
        html: svg(w * ocs + 8, h * ocs + 8, drawRooms(w, h, p.doors, ocs, 4, 4), `A floor plan of ${n} rooms`),
        label: 'Floor plan',
        value: p.doors,
        correct: p === bad,
      }));
      // Screen-reader labels must not give the answer away: number the plans instead.
      const { options, answer, values } = finish(rng, items);
      options.forEach((o, i) => (o.label = `Floor plan ${i + 1}`));
      return {
        prompt: 'In which museum can you NOT walk through every room exactly once? You may start in any room. Walk only through the gaps in the thick walls.',
        stem: '',
        options,
        answer,
        layout: 'grid',
        hint: 'A room with only one way out must be the first or the last room of the walk. Count those rooms on each plan.',
        explanation: 'In that museum every walk misses a room or passes a room twice. The other museums each have a walk through every room once.',
        meta: { kind: 'impossible', w, h, values },
      };
    }
    const doors = roomLayout(rng, w, h, rng.int(1, Math.max(1, Math.floor(n / 3))));
    const paths = hamPaths(n, doors);
    if (!paths.length || paths.length >= 5000) continue;
    const names = rng.shuffle(LETTERS.slice(0, n).split(''));
    if (mode === 'route') {
      const s = rng.pick(paths)[0];
      const fromS = paths.filter((p) => p[0] === s);
      const right = rng.pick(fromS);
      // Wrong routes: one step goes through a wall, a room is missed, or a room is visited twice.
      const editsOf = (base) => {
        const out = [];
        for (let i = 1; i + 1 < n; i++) {
          const sw = base.slice();
          [sw[i], sw[i + 1]] = [sw[i + 1], sw[i]];
          out.push(sw);
        }
        // A room visited twice: step back into a room seen two steps before.
        for (let i = 2; i < n; i++) {
          const seq = base.slice();
          seq[i] = base[i - 2];
          out.push(seq);
        }
        const short = base.slice(0, -1);
        out.push([...short, short[short.length - 2]]);
        return out;
      };
      const seenKeys = new Set([right.join()]);
      const fresh = (seq) => !seenKeys.has(seq.join()) && !isRoute(seq, n, doors) && seq[0] === s;
      const wrong = rng.shuffle(editsOf(right)).filter((seq) => fresh(seq) && seenKeys.add(seq.join()));
      const k = cfg.opts - 1;
      if (wrong.length < k) continue;
      // The wrong walks form a tree (I-RAVEN): a root walk m1 one slip away, some walks one more slip away
      // from m1 that keep one of its changes, and the rest one slip away from the answer. So the answer is not
      // the step-by-step majority of the options.
      const root = wrong[0];
      const changed = root.map((v, i) => (v !== right[i] ? i : -1)).filter((i) => i >= 0);
      const kidCount = Math.ceil((k - 1) / 2);
      const kids = rng.shuffle(editsOf(root)).filter((seq) => fresh(seq) && changed.some((i) => seq[i] === root[i]) && seenKeys.add(seq.join())).slice(0, kidCount);
      if (kids.length < kidCount && attempt < 300) continue;
      const pickWrong = [root, ...kids, ...wrong.slice(1)].slice(0, k);
      const seqText = (seq) => seq.map((v) => names[v]).join(' → ');
      const items = [right, ...pickWrong].map((seq, i) => ({ html: wordOption(seqText(seq)), label: `Route ${seq.map((v) => names[v]).join(', ')}`, value: seq, correct: i === 0 }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: `Start in the green room ${names[s]}. Which walk goes through every room ${level <= 3 ? 'just' : 'exactly'} once? Walk only through the gaps in the thick walls.`,
        stem: svg(330, oy + h * cs + 6, drawRooms(w, h, doors, cs, ox, oy, { names, mark: { [s]: 'green' } }), `A floor plan of ${n} rooms with letters, joined by doors`),
        options,
        answer,
        layout: 'list',
        hint: 'Check each walk step by step: is there a gap between the two rooms? Is any room missed or visited twice?',
        explanation: `${seqText(right)} uses only gaps in the walls and visits all ${n} rooms once. Each other walk crosses a wall, misses a room or visits one twice.`,
        meta: { kind: 'route', w, h, doors, s, values },
      };
    }
    // Start mode: the walk must end in the star room; exactly one start room works.
    const ends = {};
    for (const p of paths) {
      (ends[p[n - 1]] ||= new Set()).add(p[0]);
    }
    const goodEnds = Object.keys(ends).map(Number).filter((t) => ends[t].size === 1);
    if (!goodEnds.length) continue;
    const t = rng.pick(goodEnds);
    const s = [...ends[t]][0];
    const pool = rng.shuffle([...Array(n).keys()].filter((v) => v !== s && v !== t));
    // Rooms with one door are the tempting wrong starts.
    const deg = (v) => doors.filter((d) => d.includes(v)).length;
    pool.sort((a, b) => deg(a) - deg(b));
    const chosen = [s, ...pool.slice(0, cfg.opts - 1)];
    const { options, answer, values } = letterOptions(chosen.map((v) => names[v]), names[s], 'Room');
    const stemOut = drawRooms(w, h, doors, cs, ox, oy, { names, mark: { [t]: 'yellow' } });
    const route = paths.find((p) => p[0] === s && p[n - 1] === t);
    return {
      prompt: `A guard walks through every room exactly once, passing only through gaps in the thick walls, and ends in the yellow room ${names[t]}. In which room must the guard start?`,
      stem: svg(330, oy + h * cs + 6, stemOut, `A floor plan of ${n} rooms with letters, joined by doors`),
      options,
      answer,
      layout: 'row',
      hint: 'A room with only one way out can only be the first or the last room of the walk.',
      explanation: `Only from ${names[s]} can the guard visit every room and end in ${names[t]}: ${route.map((v) => names[v]).join(' → ')}.`,
      meta: { kind: 'start', w, h, doors, t, names, values },
    };
  }
  throw new Error('visit all: no plan found');
}

// ---------------------------------------------------------------------------------------------
// 5. Connect the towns (spanning trees)
// ---------------------------------------------------------------------------------------------

const NET = [
  { n: 5, mode: 'close', opts: 3 },
  { n: 6, mode: 'close', opts: 3 },
  { n: 6, mode: 'close', opts: 4 },
  { n: 5, mode: ['count', 'notneeded'], opts: 4, wMax: 9 },
  { n: 6, mode: ['notneeded', 'total'], opts: 4, wMax: 9 },
  { n: 6, mode: ['total'], opts: 4, wMax: 12 },
  { n: 7, mode: ['total', 'notneeded'], opts: 5, wMax: 15 },
  { n: 8, mode: ['total'], opts: 5, wMax: 19 },
  { n: 8, mode: ['total', 'forced'], opts: 6, wMax: 19 },
  { n: 9, mode: ['total', 'forced'], opts: 6, wMax: 25 },
];
const ROAD_COLORS = ['red', 'blue', 'yellow', 'green', 'purple', 'orange'];

/** Kruskal: the cheapest set of roads joining every town (road lengths all differ). forced: road index kept first. */
function kruskal(n, edges, w, forced = -1) {
  const root = [...Array(n).keys()];
  const find = (a) => (root[a] === a ? a : (root[a] = find(root[a])));
  const order = edges.map((_, k) => k).sort((a, b) => w[a] - w[b]);
  if (forced >= 0) order.unshift(forced);
  const tree = [];
  for (const k of order) {
    const a = find(edges[k][0]), b = find(edges[k][1]);
    if (a !== b) { root[a] = b; tree.push(k); }
  }
  return tree;
}

const connected = (n, edges) => {
  const seen = new Set([0]);
  const q = [0];
  while (q.length) {
    const u = q.shift();
    for (const [a, b] of edges) {
      const v = a === u ? b : b === u ? a : -1;
      if (v >= 0 && !seen.has(v)) { seen.add(v); q.push(v); }
    }
  }
  return seen.size === n;
};

/**
 * Connect the towns. Level knobs: levels 1 to 3 have colored roads and one loop (which road can close); level 4
 * asks how many roads can close or which road the cheapest network skips; from level 5 the cheapest total of a
 * spanning network (costs all differ, so it is unique), maps of 6 to 9 towns; levels 9 and 10 often force one road.
 */
function generateNetwork(rng, level) {
  const cfg = NET[level - 1];
  const { n } = cfg;
  const mode = Array.isArray(cfg.mode) ? rng.pick(cfg.mode) : cfg.mode;
  for (let attempt = 0; attempt < 400; attempt++) {
    const extra = mode === 'close' ? 1 : mode === 'count' ? rng.int(2, 3) : Math.min(4, Math.round(n * 0.5) + 1);
    const map = roadMap(rng, n, extra);
    if (!map) continue;
    const { pts, edges } = map;
    if (mode === 'close' && edges.length > ROAD_COLORS.length) continue;
    const names = townNames(pts);
    const roadName = (k) => `${names[edges[k][0]]}–${names[edges[k][1]]}`.split('–').sort().join('–');
    if (mode === 'close') {
      const bridge = edges.map((_, k) => !connected(n, edges.filter((__, j) => j !== k)));
      const loopRoads = edges.map((_, k) => k).filter((k) => !bridge[k]);
      const bridges = edges.map((_, k) => k).filter((k) => bridge[k]);
      if (bridges.length < cfg.opts - 1) continue;
      const roadColor = rng.sample(ROAD_COLORS, edges.length);
      const right = rng.pick(loopRoads);
      const chosen = [right, ...rng.sample(bridges, cfg.opts - 1)];
      const items = chosen.map((k, i) => ({
        html: svg(110, 50, line(14, 22, 96, 22, { color: col(roadColor[k]), sw: 9 }) + text(55, 42, roadColor[k], { size: 13, weight: 600, color: SUB }), `The ${roadColor[k]} road`),
        label: `The ${roadColor[k]} road`,
        value: k,
        correct: i === 0,
      }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: 'Workers must close one road. Which road can they close so that you can still drive from every town to every other town?',
        stem: drawMap(pts, edges, { names, roadColor, label: `A map of ${plural(n, 'town')} joined by ${edges.length} colored roads` }),
        options,
        answer,
        layout: 'row',
        hint: 'Look for roads that go around in a loop. If one road of a loop closes, you can drive the other way around.',
        explanation: `The ${roadColor[right]} road is part of a loop, so the towns stay joined the other way around. Closing any other road on the list cuts a town off.`,
        meta: { kind: 'close', n, edges, values },
      };
    }
    const w = rng.sample([...Array(cfg.wMax).keys()].map((i) => i + 1), edges.length);
    if (w.length < edges.length) continue;
    const label = `A map of ${plural(n, 'town')} joined by ${plural(edges.length, 'possible road')}, each marked with its cost`;
    if (mode === 'count') {
      const ans = edges.length - n + 1;
      const items = numberItems(rng, ans, [ans + 1, ans - 1, n - 1, edges.length - n, ans + 2], cfg.opts, 'road');
      if (!items) continue;
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: 'What is the largest number of roads you can close so that you can still drive from every town to every other town?',
        stem: drawMap(pts, edges, { names, label: `A map of ${plural(n, 'town')} joined by ${plural(edges.length, 'road')}` }),
        options,
        answer,
        layout: 'row',
        hint: 'To join every town you need one road less than the number of towns, as long as the roads make no loop.',
        explanation: `${n} towns need ${n - 1} roads with no loop to stay joined. There are ${edges.length} roads, so ${edges.length} − ${n - 1} = ${ans} can close.`,
        meta: { kind: 'count', n, edges, values },
      };
    }
    const tree = kruskal(n, edges, w);
    const cost = tree.reduce((s, k) => s + w[k], 0);
    if (mode === 'notneeded') {
      const outRoads = edges.map((_, k) => k).filter((k) => !tree.includes(k));
      if (!outRoads.length) continue;
      // The tempting wrong answers are the most expensive roads that are needed.
      const needed = tree.slice().sort((a, b) => w[b] - w[a]);
      const right = rng.pick(outRoads);
      // The answer must not simply be the most expensive road on the map.
      if (w[right] === Math.max(...w)) continue;
      const chosen = [right, ...needed.slice(0, cfg.opts - 1)];
      if (chosen.length < cfg.opts) continue;
      const items = chosen.map((k, i) => ({ html: wordOption(roadName(k)), label: `Road ${roadName(k).replace('–', ' to ')}`, value: k, correct: i === 0 }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: 'The town council builds the cheapest set of roads that joins every town. The numbers are the costs. Which road will it NOT build?',
        stem: drawMap(pts, edges, { w, names, label }),
        options,
        answer,
        layout: 'row',
        hint: 'Build the cheapest road first, then the next cheapest, but skip any road that joins two towns already joined.',
        explanation: `Road ${roadName(right)} (${w[right]}) closes a loop of cheaper roads, so it is not needed. The cheapest network costs ${cost}.`,
        meta: { kind: 'notneeded', n, edges, w, values },
      };
    }
    let forced = -1, ans = cost;
    if (mode === 'forced') {
      const cand = edges.map((_, k) => k).filter((k) => !tree.includes(k));
      if (!cand.length) continue;
      forced = rng.pick(cand);
      const t2 = kruskal(n, edges, w, forced);
      ans = t2.reduce((s, k) => s + w[k], 0);
    }
    // Wrong totals: the n - 1 cheapest roads even when they make a loop, a network one swap from the best, all roads.
    const cheapest = w.slice().sort((a, b) => a - b).slice(0, n - 1).reduce((s, x) => s + x, 0);
    let swap = Infinity;
    const base = forced >= 0 ? kruskal(n, edges, w, forced) : tree;
    for (let k = 0; k < edges.length; k++) {
      if (base.includes(k)) continue;
      for (const j of base) {
        if (j === forced) continue;
        const t = base.filter((x) => x !== j).map((x) => edges[x]).concat([edges[k]]);
        if (connected(n, t)) swap = Math.min(swap, ans - w[j] + w[k]);
      }
    }
    const items = numberItems(rng, ans, [forced >= 0 ? cost : cheapest, swap, cheapest, ans + 1, ans - 1, ans + 2, ans - 2, ans + 3], cfg.opts);
    if (!items) continue;
    const { options, answer, values } = finish(rng, items);
    const fx = forced >= 0 ? ` The road ${roadName(forced)} must be one of them.` : '';
    return {
      prompt: `Some roads must be built so that you can drive from every town to every other town. The numbers are the costs.${fx} What is the cheapest total cost?`,
      stem: drawMap(pts, edges, { w, names, bold: forced, label }),
      options,
      answer,
      layout: 'row',
      hint: `${forced >= 0 ? `Start with road ${roadName(forced)}. ` : ''}Take roads from cheapest to most expensive, and skip any road that joins two towns already joined.`,
      explanation: `Taking the cheapest road that does not close a loop, again and again, joins all ${n} towns for ${ans}.${forced >= 0 ? ` Without road ${roadName(forced)} it would be ${cost}.` : ''}`,
      meta: { kind: 'total', n, edges, w, forced, values },
    };
  }
  throw new Error('network: no map found');
}

// ---------------------------------------------------------------------------------------------
// 6. Best meeting point
// ---------------------------------------------------------------------------------------------

const MEET = [
  { mode: 'line', friends: 3, cands: 3, len: 8, opts: 3 },
  { mode: 'line', friends: 3, cands: 4, len: 9, opts: 4 },
  { mode: 'line', friends: 4, cands: 4, len: 10, opts: 4 },
  { mode: 'grid', size: 4, friends: 3, cands: 4, opts: 4 },
  { mode: 'grid', size: 5, friends: 4, cands: 4, opts: 4 },
  { mode: 'grid', size: 5, friends: 4, cands: 5, opts: 5, max: 0.3 },
  { mode: 'graph', n: 7, friends: 3, opts: 5 },
  { mode: 'graph', n: 8, friends: 3, opts: 5, max: 0.3 },
  { mode: 'graph', n: 8, friends: 4, opts: 6, max: 0.4 },
  { mode: 'graph', n: 9, friends: 4, opts: 6, max: 0.5 },
];
const FRIEND_COLORS = ['red', 'blue', 'green', 'purple'];

/** Pick the unique best candidate by total (sum) or by the longest single walk (max). */
function bestMeeting(dists, measure) {
  const score = dists.map((d) => (measure === 'max' ? Math.max(...d) : d.reduce((s, x) => s + x, 0)));
  const best = Math.min(...score);
  const at = score.map((s, i) => (s === best ? i : -1)).filter((i) => i >= 0);
  return { score, best, unique: at.length === 1, at: at[0] };
}

/**
 * Best meeting point. Level knobs: levels 1 to 3 houses on one street and 3 to 4 lettered spots; levels 4 to 6 a
 * street grid (walking distance in blocks); levels 7 to 10 road maps with lengths. Most ask for the least total
 * walk; from level 6 some ask to make the longest walk shortest. The best spot is unique.
 */
function generateMeeting(rng, level) {
  const cfg = MEET[level - 1];
  for (let attempt = 0; attempt < 500; attempt++) {
    const measure = cfg.max && rng.chance(cfg.max) ? 'max' : 'sum';
    let stem, cands, dists, names, homes, xy;
    if (cfg.mode === 'line') {
      homes = rng.sample([...Array(cfg.len + 1).keys()], cfg.friends).sort((a, b) => a - b);
      cands = rng.sample([...Array(cfg.len + 1).keys()].filter((x) => !homes.includes(x)), cfg.cands).sort((a, b) => a - b);
      dists = cands.map((p) => homes.map((h) => Math.abs(h - p)));
      names = cands.map((_, i) => LETTERS[i]);
      const W = 340, x0 = 22, step = (W - 44) / cfg.len, y = 92;
      let out = line(x0, y, x0 + cfg.len * step, y, { color: SUB, sw: 6 });
      for (let i = 0; i <= cfg.len; i++) out += line(x0 + i * step, y - 7, x0 + i * step, y + 7, { color: INK, sw: 2 });
      homes.forEach((hx, i) => {
        const X = x0 + hx * step;
        out += `<polygon points="${r1(X - 15)},${y - 32} ${r1(X)},${y - 48} ${r1(X + 15)},${y - 32}" fill="${col(FRIEND_COLORS[i])}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>`;
        out += rect(X - 11, y - 32, 22, 20, { fill: CELL, sw: 2 });
      });
      cands.forEach((cx, i) => {
        const X = x0 + cx * step;
        out += `<circle cx="${r1(X)}" cy="${y + 28}" r="13" fill="${CELL}" stroke="${ACCENT}" stroke-width="3"/>`;
        out += text(X, y + 28, names[i], { size: 15 });
      });
      stem = svg(W, 146, out, `A street with ${cfg.friends} houses and ${cfg.cands} meeting spots marked with letters`);
    } else if (cfg.mode === 'grid') {
      const N = cfg.size;
      const ids = rng.sample([...Array(N * N).keys()], cfg.friends + cfg.cands);
      homes = ids.slice(0, cfg.friends);
      cands = ids.slice(cfg.friends).sort((a, b) => a - b);
      xy = (id) => [id % N, Math.floor(id / N)];
      dists = cands.map((c) => homes.map((h) => Math.abs(xy(c)[0] - xy(h)[0]) + Math.abs(xy(c)[1] - xy(h)[1])));
      names = cands.map((_, i) => LETTERS[i]);
      const cs = Math.floor(270 / (N - 1)), ox = (330 - (N - 1) * cs) / 2, oy = 30;
      let out = '';
      for (let i = 0; i < N; i++) {
        out += line(ox, oy + i * cs, ox + (N - 1) * cs, oy + i * cs, { color: SUB, sw: 5 });
        out += line(ox + i * cs, oy, ox + i * cs, oy + (N - 1) * cs, { color: SUB, sw: 5 });
      }
      homes.forEach((hid, i) => {
        const [x, y] = xy(hid), X = ox + x * cs, Y = oy + y * cs;
        out += `<polygon points="${X - 16},${Y - 2} ${X},${Y - 18} ${X + 16},${Y - 2}" fill="${col(FRIEND_COLORS[i])}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>`;
        out += rect(X - 12, Y - 2, 24, 18, { fill: CELL, sw: 2 });
      });
      cands.forEach((cid, i) => {
        const [x, y] = xy(cid);
        out += `<circle cx="${ox + x * cs}" cy="${oy + y * cs}" r="14" fill="${CELL}" stroke="${ACCENT}" stroke-width="3"/>`;
        out += text(ox + x * cs, oy + y * cs, names[i], { size: 15 });
      });
      stem = svg(330, oy + (N - 1) * cs + 26, out, `A grid of streets with ${cfg.friends} houses and ${cfg.cands} meeting spots marked with letters`);
    } else {
      const map = roadMap(rng, cfg.n, Math.min(4, Math.round(cfg.n * 0.5) + 1));
      if (!map) continue;
      const { pts, edges } = map;
      const w = edges.map(() => rng.int(1, level >= 9 ? 12 : 9));
      const homes = rng.sample([...Array(cfg.n).keys()], cfg.friends);
      const all = [...Array(cfg.n).keys()];
      const fromHome = homes.map((h) => dijkstra(cfg.n, edges, w, h));
      const allD = all.map((v) => fromHome.map((d) => d[v]));
      const res = bestMeeting(allD, measure);
      if (!res.unique) continue;
      // The other measure must point somewhere else from level 8, so it is a real trap.
      const other = bestMeeting(allD, measure === 'max' ? 'sum' : 'max');
      if (level >= 8 && other.unique && other.at === res.at && attempt < 400) continue;
      const tn = townNames(pts);
      const pool = rng.shuffle(all.filter((v) => v !== res.at)).sort((a, b) => res.score[a] - res.score[b]);
      if (other.at !== res.at && other.unique) pool.unshift(other.at);
      const chosen = [...new Set([res.at, ...pool])].slice(0, cfg.opts);
      const houses = {};
      homes.forEach((h, i) => (houses[h] = FRIEND_COLORS[i]));
      const { options, answer, values } = letterOptions(chosen.map((v) => tn[v]), tn[res.at], 'Town');
      const ds = allD[res.at];
      return {
        prompt:
          measure === 'max'
            ? `Friends live in the towns with houses and want to meet in one town. The numbers are the lengths of the roads. Where should they meet so that the longest walk of any friend is as short as possible?`
            : `Friends live in the towns with houses and want to meet in one town. The numbers are the lengths of the roads. Where should they meet so that their walks add up to the least?`,
        stem: drawMap(pts, edges, { w, names: tn, houses, label: `A map of ${plural(cfg.n, 'town')} with ${cfg.friends} friends' houses and road lengths` }),
        options,
        answer,
        layout: 'row',
        hint: 'For each town, find the shortest walk from every house to it. Then compare the towns.',
        explanation:
          measure === 'max'
            ? `At ${tn[res.at]} the walks are ${ds.join(', ')}, so the longest is ${res.best}. Every other town makes someone walk farther.${other.unique && other.at !== res.at ? ` ${tn[other.at]} has the smallest total, which is a different question.` : ''}`
            : `At ${tn[res.at]} the walks are ${ds.join(' + ')} = ${res.best}, less than at any other town.${other.unique && other.at !== res.at ? ` ${tn[other.at]} makes the longest walk shortest, which is a different question.` : ''}`,
        meta: { kind: 'graph', n: cfg.n, edges, w, homes, measure, names: tn, values },
      };
    }
    const res = bestMeeting(dists, measure);
    if (!res.unique) continue;
    // The best spot is not simply the middle spot of the list, from level 2.
    if (level >= 2 && cfg.mode === 'line' && res.at === Math.floor(cands.length / 2) && rng.chance(0.5)) continue;
    const { options, answer, values } = letterOptions(names, names[res.at], 'Spot');
    const ds = dists[res.at];
    const kid = level <= 3;
    return {
      prompt:
        cfg.mode === 'line'
          ? kid
            ? 'Friends live in the houses. They want to meet at one of the letters. Where is the walking, all added up, the least?'
            : 'Friends want to meet at one of the lettered spots. Each mark on the street is one block. Where do their walks add up to the least?'
          : measure === 'max'
            ? 'Friends walk along the streets from their houses to meet at one of the lettered corners. Where is the longest walk of any friend as short as possible?'
            : 'Friends walk along the streets from their houses to meet at one of the lettered corners. Where do their walks add up to the least?',
      stem,
      options,
      answer,
      layout: 'row',
      hint: kid ? 'Count the marks from each house to a letter. Add them up and try every letter.' : 'For each spot, count the blocks from every house (along the streets) and add them up.',
      explanation:
        measure === 'max'
          ? `At ${names[res.at]} the walks are ${ds.join(', ')} blocks, so the longest is ${res.best}. Every other spot makes someone walk farther.`
          : `At ${names[res.at]} the walks are ${ds.join(' + ')} = ${plural(res.best, 'block')}, the least of all the spots.`,
      meta: { kind: cfg.mode, measure, homes, cands, size: cfg.size || 0, values },
    };
  }
  throw new Error('meeting point: no puzzle found');
}

export default withHiddenModels([
  { id: 'count_paths', name: 'Count the paths', family: 'paths', generate: generateCountPaths },
  { id: 'best_path', name: 'Best path', family: 'paths', generate: generateBestPath },
  { id: 'reachability', name: 'Who can meet?', family: 'paths', generate: generateReach },
  { id: 'visit_all', name: 'Visit every place', family: 'paths', generate: generateVisitAll },
  { id: 'cheapest_network', name: 'Connect the towns', family: 'paths', generate: generateNetwork },
  { id: 'meeting_point', name: 'Best meeting point', family: 'paths', generate: generateMeeting },
]);

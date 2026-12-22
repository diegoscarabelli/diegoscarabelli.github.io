// Computing, part one: ordering, data structures and games, in the style of the Bebras tasks.
// Types: layers, before and after rules, stacks and queues, sorting machines, sorting trees,
// guess the number (search trees and halving), water jugs, take-away games, towers and a parking lot.
// Every answer is proved by a simulation or a full search (breadth-first search, game-tree search,
// brute force over orders) before the puzzle is returned. Each puzzle carries `meta` (plain data,
// hidden by core/hidden.js) so the tests can check the answer with their own solver.
import { svg, shape, text, line, rect, arrow, col, paint, regPoints, starPoints, plural, INK, SUB, CELL, LINE, ACCENT, wordOption, numberOption } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const r1 = (n) => Math.round(n * 10) / 10;
const LETTERS = 'ABCDEFGHIJKLMNOP';
const ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth'];
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** Put the right option and the wrong ones in random order. items: [{ html, label, value, correct }]. */
function finish(rng, items) {
  const s = rng.shuffle(items);
  return { options: s.map((o) => ({ html: o.html, label: o.label })), answer: s.findIndex((o) => o.correct), values: s.map((o) => o.value) };
}

/** Number options: the right value plus wrong values (deduplicated, positive), in random order. */
function numberChoices(rng, right, wrongs, k, what = '') {
  const seen = new Set([right]);
  const pool = [];
  for (const w of rng.shuffle(wrongs)) {
    if (Number.isInteger(w) && w >= 0 && !seen.has(w)) {
      seen.add(w);
      pool.push(w);
    }
  }
  for (let d = 1; pool.length < k - 1 && d < 40; d++) {
    for (const w of [right + d, right - d]) if (w >= 0 && !seen.has(w) && pool.length < k - 1) (seen.add(w), pool.push(w));
  }
  const items = [right, ...pool.slice(0, k - 1)].map((v, i) => ({ html: numberOption(v), label: what ? `${v} ${what}` : String(v), value: v, correct: i === 0 }));
  return finish(rng, items);
}

/**
 * Options sorted by number (small to large). The answer's place in the sorted row is drawn at random
 * first, then wrong values are picked below and above it (named mistakes first, then near numbers), so
 * neither the smallest, the biggest nor the middle option gives the answer away. Counts of things
 * (`what` given) stay at 1 or more.
 */
function sortedNumberChoices(rng, right, wrongs, k, what, min = what ? 1 : 0) {
  const ok = (v) => Number.isInteger(v) && v >= min && v !== right;
  const named = [...new Set(wrongs.filter(ok))];
  const side = (below) => {
    const pick = rng.shuffle(named.filter((v) => (below ? v < right : v > right)));
    for (let d = 1; d < 40; d++) {
      const v = below ? right - d : right + d;
      if (ok(v) && !pick.includes(v)) pick.push(v);
    }
    return pick;
  };
  const lower = side(true), upper = side(false);
  // A rank drawn evenly from the ranks possible (upper always has room).
  const rank = rng.int(0, Math.min(k - 1, lower.length));
  const vals = [...lower.slice(0, rank), right, ...upper.slice(0, k - 1 - rank)].sort((a, b) => a - b);
  return {
    options: vals.map((v) => ({ html: numberOption(v), label: what ? plural(v, what) : String(v) })),
    answer: vals.indexOf(right),
    values: vals,
  };
}

/** All permutations of 0..n-1 (cached). */
const permCache = new Map();
function permutations(n) {
  if (permCache.has(n)) return permCache.get(n);
  const out = [];
  const a = [...Array(n).keys()];
  const rec = (k) => {
    if (k === n) return void out.push(a.slice());
    for (let i = k; i < n; i++) {
      [a[k], a[i]] = [a[i], a[k]];
      rec(k + 1);
      [a[k], a[i]] = [a[i], a[k]];
    }
  };
  rec(0);
  permCache.set(n, out);
  return out;
}

// ---------------------------------------------------------------------------------------------
// Tokens: colored shapes that stand for items (tasks, balls, cards)
// ---------------------------------------------------------------------------------------------

const TOKEN_KINDS = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond'];
const TOKEN_COLORS = ['red', 'blue', 'yellow', 'green', 'purple', 'orange'];

/** n tokens with distinct colors and distinct kinds (n at most 6). */
function pickTokens(rng, n) {
  const kinds = rng.sample(TOKEN_KINDS, n);
  const colors = rng.sample(TOKEN_COLORS, n);
  return kinds.map((kind, i) => ({ kind, color: colors[i], name: `${colors[i]} ${kind}` }));
}

/** Letter tiles (for more than 6 items). */
function letterTokens(rng, n) {
  return [...Array(n).keys()].map((i) => ({ letter: LETTERS[i], color: TOKEN_COLORS[i % 6], name: LETTERS[i] }));
}

/** Draw a token centered at (cx, cy) with radius r. */
function drawToken(t, cx, cy, r) {
  if (t.letter) {
    return rect(cx - r, cy - r, 2 * r, 2 * r, { fill: CELL, stroke: `var(--pz-${t.color}-line)`, sw: 3.5, rx: r * 0.3 }) + text(cx, cy + 1, t.letter, { size: r * 1.15 });
  }
  return shape(t.kind, cx, cy, r * 0.92, { color: t.color, sw: 2 });
}

/** A token as an option picture. */
const tokenOption = (t) => ({ html: svg(64, 64, drawToken(t, 32, 32, 24), t.name), label: t.name });

/** A row of tokens (an order) as one picture; small gaps between them. */
function tokenStrip(list, size = 30) {
  const gap = 10;
  const w = list.length * size + (list.length - 1) * gap + 8;
  let out = '';
  list.forEach((t, i) => (out += drawToken(t, 4 + size / 2 + i * (size + gap), size / 2 + 4, size / 2 - 1)));
  return svg(w, size + 8, out, list.map((t) => t.name).join(', '));
}

// ---------------------------------------------------------------------------------------------
// 1. Layers: overlapping cut-out shapes, which was put down first or last
// ---------------------------------------------------------------------------------------------

const LAYER_KINDS = ['circle', 'square', 'triangle', 'star', 'pentagon', 'hexagon'];
const LAYER_N = [3, 3, 4, 5, 5, 6, 7, 8, 9, 10];
const LAYER_W = 340;
const LAYER_H = 260;

/** Outline of a layer piece: { circle: [cx, cy, r] } or { poly: [[x, y], ...] }. */
function layerGeom(p) {
  if (p.kind === 'circle') return { circle: [p.cx, p.cy, p.r] };
  if (p.kind === 'stick') {
    const a = (p.rot * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
    const hl = p.len / 2, hw = p.wid / 2;
    return { poly: [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]].map(([x, y]) => [p.cx + x * c - y * s, p.cy + x * s + y * c]) };
  }
  const star = p.kind === 'star';
  const n = { square: 4, triangle: 3, star: 10, pentagon: 5, hexagon: 6 }[p.kind];
  const rot = p.rot + (p.kind === 'square' ? 45 : p.kind === 'hexagon' ? 30 : 0);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = ((-90 + rot + (360 * i) / n) * Math.PI) / 180;
    const rr = star ? (i % 2 ? p.r * 0.55 : p.r * 1.1) : p.r;
    pts.push([p.cx + rr * Math.cos(a), p.cy + rr * Math.sin(a)]);
  }
  return { poly: pts };
}

function segDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

/** Signed depth of a point inside a piece: positive inside (distance to the edge), negative outside. */
function depthIn(g, x, y) {
  if (g.circle) return g.circle[2] - Math.hypot(x - g.circle[0], y - g.circle[1]);
  const pts = g.poly;
  let inside = false, d = Infinity;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    d = Math.min(d, segDist(x, y, xi, yi, xj, yj));
  }
  return inside ? d : -d;
}

/** Points along the outline of a piece, about `step` apart. */
function outlinePoints(g, step = 3) {
  const out = [];
  if (g.circle) {
    const [cx, cy, r] = g.circle;
    const n = Math.ceil((2 * Math.PI * r) / step);
    for (let i = 0; i < n; i++) out.push([cx + r * Math.cos((2 * Math.PI * i) / n), cy + r * Math.sin((2 * Math.PI * i) / n)]);
    return out;
  }
  const pts = g.poly;
  for (let i = 0; i < pts.length; i++) {
    const [ax, ay] = pts[i], [bx, by] = pts[(i + 1) % pts.length];
    const n = Math.ceil(Math.hypot(bx - ax, by - ay) / step);
    for (let k = 0; k < n; k++) out.push([ax + ((bx - ax) * k) / n, ay + ((by - ay) * k) / n]);
  }
  return out;
}

const LSTEP = 6;
const LCW = Math.ceil(LAYER_W / LSTEP);
const LCH = Math.ceil(LAYER_H / LSTEP);

/** Grid cells (index list) that lie inside a piece, sampled 6 px apart. */
function pieceCells(g) {
  const xs = g.circle ? [g.circle[0] - g.circle[2], g.circle[0] + g.circle[2]] : [Math.min(...g.poly.map((p) => p[0])), Math.max(...g.poly.map((p) => p[0]))];
  const ys = g.circle ? [g.circle[1] - g.circle[2], g.circle[1] + g.circle[2]] : [Math.min(...g.poly.map((p) => p[1])), Math.max(...g.poly.map((p) => p[1]))];
  const out = [];
  for (let cy = Math.max(0, Math.floor(ys[0] / LSTEP)); cy < Math.min(LCH, Math.ceil(ys[1] / LSTEP) + 1); cy++) {
    for (let cx = Math.max(0, Math.floor(xs[0] / LSTEP)); cx < Math.min(LCW, Math.ceil(xs[1] / LSTEP) + 1); cx++) {
      if (depthIn(g, cx * LSTEP + 3, cy * LSTEP + 3) > 0) out.push(cy * LCW + cx);
    }
  }
  return out;
}

/**
 * Layout state while pieces are put down: which piece is on top in each grid cell, how many cells each piece
 * covers, and for each piece j the points of its outline that run well inside piece j - 1 and are still in
 * view (the sign that j lies on j - 1).
 */
function layerState() {
  return { geoms: [], top: new Int8Array(LCW * LCH).fill(-1), area: [], ev: [] };
}

/** The state after putting down one more piece (the old state is not changed). */
function addLayer(st, g) {
  const i = st.geoms.length;
  const top = st.top.slice();
  const cellsIn = pieceCells(g);
  for (const c of cellsIn) top[c] = i;
  const ev = st.ev.map((pts) => pts.filter(([x, y]) => depthIn(g, x, y) <= -3));
  ev.push(i > 0 ? outlinePoints(g).filter(([x, y]) => depthIn(st.geoms[i - 1], x, y) >= 4) : []);
  return { geoms: [...st.geoms, g], top, area: [...st.area, cellsIn.length], ev };
}

/** Share of each piece still in view. */
function visibleShares(st) {
  const seen = new Array(st.geoms.length).fill(0);
  for (const t of st.top) if (t >= 0) seen[t]++;
  return seen.map((s, i) => (st.area[i] ? s / st.area[i] : 0));
}

/** The pieces for a layers puzzle, in the order they were put down. Each one has a distinct look. */
function layerPieces(rng, n, sticks) {
  const looks = [];
  if (sticks) for (const c of rng.sample(TOKEN_COLORS, n)) looks.push({ kind: 'stick', color: c });
  else {
    const colors = [];
    for (let i = 0; i < n; i++) colors.push(TOKEN_COLORS[i % 6]);
    const kinds = rng.sample(LAYER_KINDS, Math.min(6, n));
    const shuffledColors = rng.shuffle(TOKEN_COLORS);
    for (let i = 0; i < n; i++) {
      // Up to 6 pieces: all colors and kinds differ. Past 6, a color comes back with a new kind.
      const color = shuffledColors[i % 6];
      const kind = i < 6 ? kinds[i] : rng.pick(LAYER_KINDS.filter((k) => !looks.some((l) => l.color === color && l.kind === k) && k !== kinds[i % 6]));
      looks.push({ kind, color });
    }
  }
  return rng.shuffle(looks);
}

function layerName(p) {
  return p.kind === 'stick' ? `${p.color} stick` : `${p.color} ${p.kind}`;
}

function drawLayerPiece(p, sw = 2.5) {
  const g = layerGeom(p);
  if (g.circle) return `<circle cx="${r1(g.circle[0])}" cy="${r1(g.circle[1])}" r="${r1(g.circle[2])}" ${paint(p.color, 'solid', sw)}/>`;
  return `<polygon points="${g.poly.map(([x, y]) => `${r1(x)},${r1(y)}`).join(' ')}" ${paint(p.color, 'solid', sw)} stroke-linejoin="round"/>`;
}

function layerIcon(p) {
  const q = p.kind === 'stick' ? { ...p, cx: 32, cy: 32, len: 54, wid: 12, rot: -35 } : { ...p, cx: 32, cy: p.kind === 'triangle' ? 36 : 32, r: 25, rot: 0 };
  return { html: svg(64, 64, drawLayerPiece(q, 2), layerName(p)), label: layerName(p) };
}

/** A candidate place for piece `look`, close to the piece before it so the two overlap. */
function layerCandidate(rng, look, prev, r) {
  if (look.kind === 'stick') {
    const q = { ...look, len: rng.int(180, 230), wid: 20, rot: rng.int(0, 179), cx: rng.int(110, LAYER_W - 110), cy: rng.int(85, LAYER_H - 85) };
    if (prev && Math.abs(((q.rot - prev.rot + 270) % 180) - 90) > 55) return null; // cross at a clear angle
    if (layerGeom(q).poly.some(([x, y]) => x < 4 || y < 4 || x > LAYER_W - 4 || y > LAYER_H - 4)) return null;
    return q;
  }
  const q = { ...look, r: r * (0.9 + 0.2 * rng.float()), rot: rng.int(-12, 12), cx: 0, cy: 0 };
  if (!prev) {
    q.cx = rng.int(Math.ceil(q.r) + 4, Math.floor(LAYER_W - q.r - 4));
    q.cy = rng.int(Math.ceil(q.r) + 4, Math.floor(LAYER_H - q.r - 4));
    return q;
  }
  const a = rng.float() * 2 * Math.PI, d = (prev.r + q.r) * (0.45 + 0.3 * rng.float());
  q.cx = prev.cx + d * Math.cos(a);
  q.cy = prev.cy + d * Math.sin(a);
  if (q.cx < q.r + 4 || q.cy < q.r + 4 || q.cx > LAYER_W - q.r - 4 || q.cy > LAYER_H - q.r - 4) return null;
  return q;
}

/**
 * Place the pieces one by one so each one clearly lies on the piece put down just before it (a long stretch
 * of its outline crosses that piece in view) and every piece stays well in view.
 */
function placeLayers(rng, looks) {
  const n = looks.length;
  const r = n <= 3 ? 62 : n <= 5 ? 54 : n <= 7 ? 47 : 42;
  const minShare = n <= 4 ? 0.45 : n <= 7 ? 0.32 : 0.25;
  for (let attempt = 0; attempt < 60; attempt++) {
    const pieces = [];
    let st = layerState();
    for (let i = 0; i < n; i++) {
      let best = null, bestScore = -1;
      for (let t = 0; t < 14; t++) {
        const q = layerCandidate(rng, looks[i], pieces[i - 1], r);
        if (!q) continue;
        const next = addLayer(st, layerGeom(q));
        if (next.ev.some((pts, j) => j > 0 && pts.length < (j === i ? 10 : 8))) continue;
        const minS = i > 0 ? Math.min(...visibleShares(next).slice(0, i)) : 1;
        if (minS < minShare) continue;
        if (minS > bestScore) (best = [q, next]), (bestScore = minS);
        if (minS > 0.6) break;
      }
      if (!best) break;
      pieces.push(best[0]);
      st = best[1];
    }
    if (pieces.length === n) return pieces;
  }
  return null;
}

/**
 * Layers. Level knobs: the number of pieces (3 at levels 1 and 2, up to 10 at level 10); levels 1 to 3 ask
 * for the first or last piece with 3 options; levels 4 to 6 add sticks (pick-up sticks) and ask which piece
 * was put down second or right after another one; from level 7 the question asks for a middle place
 * (third, fourth, ...) or the piece just before another one, with 5 options.
 */
function generateLayers(rng, level) {
  const n = LAYER_N[level - 1];
  const sticks = level >= 4 && level <= 7 && n <= 6 && rng.chance(0.4);
  let pieces = null;
  for (let t = 0; t < 20 && !pieces; t++) pieces = placeLayers(rng, layerPieces(rng, n, sticks));
  if (!pieces) throw new Error('layers: no layout found');
  const names = pieces.map(layerName);
  const kinds = level <= 3 ? ['first', 'last'] : level <= 6 ? ['first', 'last', 'nth', 'after'] : ['nth', 'after', 'before', 'nth'];
  const q = rng.pick(kinds);
  let ans, prompt, why, ref = null;
  const noun = sticks ? 'stick' : 'shape';
  if (q === 'first') {
    ans = 0;
    prompt = level <= 3 ? `Shapes were put down one at a time. Which ${noun} was put down first?` : `Which ${noun} was put down first?`;
    why = `The ${names[0]} lies under every ${noun} that touches it, so it came first.`;
  } else if (q === 'last') {
    ans = n - 1;
    prompt = level <= 3 ? `Shapes were put down one at a time. Which ${noun} was put down last?` : `Which ${noun} was put down last?`;
    why = `Nothing lies on the ${names[n - 1]}, and it lies on the ${names[n - 2]}, so it came last.`;
  } else if (q === 'nth') {
    ans = level <= 6 ? 1 : rng.int(2, n - 3);
    prompt = `The ${noun}s were put down one at a time. Which one was put down ${ORD[ans]}?`;
    why = `From the bottom up the order is ${names.slice(0, ans + 1).join(', ')}. The ${names[ans]} is ${ORD[ans]}.`;
  } else if (q === 'after') {
    const k = rng.int(0, n - 2);
    ref = k;
    ans = k + 1;
    prompt = `Which ${noun} was put down right after the ${names[k]}?`;
    why = `From the bottom up the order is ${names.slice(0, k + 2).join(', ')}. The ${names[k + 1]} comes right after the ${names[k]}.`;
  } else {
    const k = rng.int(1, n - 1);
    ref = k;
    ans = k - 1;
    prompt = `Which ${noun} was put down right before the ${names[k]}?`;
    why = `From the bottom up the order is ${names.slice(0, k + 1).join(', ')}. The ${names[k - 1]} comes right before the ${names[k]}.`;
  }
  const k = level <= 3 ? 3 : level <= 6 ? 4 : 5;
  // Wrong options: the pieces next to the answer in the order first (the usual slip), then others.
  const others = [...Array(n).keys()].filter((i) => i !== ans).sort((a, b) => Math.abs(a - ans) - Math.abs(b - ans) || rng.float() - 0.5);
  const chosen = [ans, ...others.slice(0, k - 1)];
  const { options, answer, values } = finish(
    rng,
    chosen.map((i) => ({ ...layerIcon(pieces[i]), value: i, correct: i === ans })),
  );
  // Crop the picture to the pieces.
  const pts = pieces.flatMap((p) => {
    const g = layerGeom(p);
    return g.circle ? [[g.circle[0] - g.circle[2], g.circle[1] - g.circle[2]], [g.circle[0] + g.circle[2], g.circle[1] + g.circle[2]]] : g.poly;
  });
  const x0 = Math.min(...pts.map((v) => v[0])) - 6, y0 = Math.min(...pts.map((v) => v[1])) - 6;
  const bw = Math.max(...pts.map((v) => v[0])) - x0 + 6, bh = Math.max(...pts.map((v) => v[1])) - y0 + 6;
  const drawOrder = `<g transform="translate(${r1(-x0)} ${r1(-y0)})">${pieces.map((p) => drawLayerPiece(p)).join('')}</g>`;
  return {
    prompt,
    stem: svg(bw, bh, drawOrder, `${plural(n, noun)} lying on top of each other: ${rng.shuffle(names).join(', ')}`),
    options,
    answer,
    layout: 'row',
    hint: level <= 3 ? `Look at where two ${noun}s cross. The one you see whole was put down later.` : `Find a ${noun} that lies on nothing, then the one that lies only on it, and so on.`,
    explanation: why,
    meta: { kind: 'layers', question: q, ref, place: ans, pieces: pieces.map((p) => ({ ...p })), values },
  };
}

// ---------------------------------------------------------------------------------------------
// 2. Before and after: "X comes before Y" rules (a topological order)
// ---------------------------------------------------------------------------------------------

const BA_N = [3, 3, 4, 4, 5, 6, 6, 7, 7, 8];

/** Does an order (list of items) keep every rule [a, b] (a before b)? */
function keepsRules(order, rules) {
  const pos = new Map(order.map((x, i) => [x, i]));
  return rules.every(([a, b]) => pos.get(a) < pos.get(b));
}

/** Number of orders of 0..n-1 that keep every rule (dynamic programming over sets of placed items). */
function countOrders(n, rules) {
  const need = new Array(n).fill(0);
  for (const [a, b] of rules) need[b] |= 1 << a;
  const ways = new Array(1 << n).fill(0);
  ways[0] = 1;
  for (let m = 0; m < 1 << n; m++) {
    if (!ways[m]) continue;
    for (let i = 0; i < n; i++) if (!(m & (1 << i)) && (need[i] & m) === need[i]) ways[m | (1 << i)] += ways[m];
  }
  return ways[(1 << n) - 1];
}

/** Every order of 0..n-1 that keeps the rules (n at most 8). */
function allOrders(n, rules) {
  const need = new Array(n).fill(0);
  for (const [a, b] of rules) need[b] |= 1 << a;
  const out = [];
  const cur = [];
  const rec = (m) => {
    if (cur.length === n) return void out.push(cur.slice());
    for (let i = 0; i < n; i++) {
      if (m & (1 << i) || (need[i] & m) !== need[i]) continue;
      cur.push(i);
      rec(m | (1 << i));
      cur.pop();
    }
  };
  rec(0);
  return out;
}

/** Random rules that a hidden order `truth` keeps: some neighbor pairs and some longer jumps. */
function randomRules(rng, truth, count) {
  const n = truth.length;
  const pairs = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([truth[i], truth[j], j - i]);
  const near = rng.shuffle(pairs.filter((p) => p[2] <= 2));
  const far = rng.shuffle(pairs.filter((p) => p[2] > 2));
  const out = [];
  for (const p of [...near, ...far]) {
    if (out.length >= count) break;
    // Skip a rule that already follows from the others (it would add nothing).
    if (countOrders(n, out) === countOrders(n, [...out, [p[0], p[1]]])) continue;
    out.push([p[0], p[1]]);
  }
  return out;
}

function drawRules(items, rules) {
  const cols = rules.length <= 4 ? 2 : 3;
  const cw = 120, rh = 52;
  const rows = Math.ceil(rules.length / cols);
  let out = '';
  rules.forEach(([a, b], i) => {
    const x = (i % cols) * cw + 8, y = Math.floor(i / cols) * rh + 6;
    out += rect(x, y, cw - 14, rh - 10, { fill: CELL, stroke: LINE, sw: 1.5, rx: 10 });
    out += drawToken(items[a], x + 24, y + (rh - 10) / 2, 15) + arrow(x + 44, y + (rh - 10) / 2, x + 66, y + (rh - 10) / 2, { color: SUB }) + drawToken(items[b], x + 84, y + (rh - 10) / 2, 15);
  });
  const label = rules.map(([a, b]) => `${items[a].name} before ${items[b].name}`).join('; ');
  return svg(cols * cw + 2, rows * rh + 4, out, `Rules: ${label}`);
}

/** A wrong order made from a right one by moving one item, so it breaks at least one rule. */
function brokenOrder(rng, order, rules) {
  for (let t = 0; t < 60; t++) {
    const o = order.slice();
    const i = rng.int(0, o.length - 1);
    const [x] = o.splice(i, 1);
    o.splice(rng.int(0, o.length), 0, x);
    if (!keepsRules(o, rules)) return o;
  }
  return null;
}

/**
 * Before and after. Level knobs: items (3 at level 1 up to 8 at level 10) and rules. Levels 1 to 4 ask which
 * item must come first or last (the rules leave exactly one choice); from level 3 the player picks the one
 * order (of 4, then 5) that keeps every rule, each wrong order breaking a rule; from level 6 the player also
 * finds which item must be in a given place in every good order; levels 8 to 10 ask how many orders keep
 * every rule (2 to 12 of them).
 */
function generateBeforeAfter(rng, level) {
  const n = BA_N[level - 1];
  const items = n <= 6 ? pickTokens(rng, n) : letterTokens(rng, n);
  const kinds = level <= 2 ? ['first', 'last'] : level <= 4 ? ['first', 'last', 'order'] : level <= 5 ? ['order'] : level <= 7 ? ['order', 'place'] : ['order', 'place', 'count', 'count'];
  const q = rng.pick(kinds);
  for (let attempt = 0; attempt < 300; attempt++) {
    const truth = rng.shuffle([...Array(n).keys()]);
    const ruleCount = q === 'count' ? rng.int(n - 2, n + 1) : rng.int(n - 1, n + Math.floor(level / 3));
    const rules = randomRules(rng, truth, ruleCount);
    const orders = allOrders(n, rules);
    const inDeg = (i) => rules.filter(([, b]) => b === i).length;
    const outDeg = (i) => rules.filter(([a]) => a === i).length;
    const k = level <= 3 ? 3 : level <= 6 ? 4 : 5;
    const stem = drawRules(items, rules);
    const base = { stem, meta: { kind: 'before_after', question: q, n, rules: rules.map((r) => r.slice()) } };
    const rulesText = level <= 3 ? 'An arrow means the first one must come before the second.' : 'Each card says which one must come before which.';
    if (q === 'first' || q === 'last') {
      const free = [...Array(n).keys()].filter((i) => (q === 'first' ? inDeg(i) : outDeg(i)) === 0);
      if (free.length !== 1 || orders.length < 2) continue;
      const right = free[0];
      const wrong = rng.shuffle([...Array(n).keys()].filter((i) => i !== right)).slice(0, k - 1);
      const { options, answer, values } = finish(rng, [right, ...wrong].map((i) => ({ ...tokenOption(items[i]), value: i, correct: i === right })));
      const other = wrong[0];
      return {
        ...base,
        prompt: `${rulesText} Which one must come ${q}?`,
        options,
        answer,
        layout: 'row',
        hint: q === 'first' ? 'Look for the one that no arrow points to.' : 'Look for the one that no arrow starts from.',
        explanation: q === 'first' ? `No arrow points to the ${items[right].name}, so nothing has to come before it. Every other one has something before it.` : `No arrow starts from the ${items[right].name}, so nothing has to come after it. Every other one has something after it.`,
        meta: { ...base.meta, values, other },
      };
    }
    if (q === 'order') {
      const right = rng.pick(orders);
      const wrongs = [];
      const seen = new Set([right.join()]);
      for (let t = 0; t < 40 && wrongs.length < k - 1; t++) {
        const w = brokenOrder(rng, rng.chance(0.7) ? right : rng.pick(orders), rules);
        if (w && !seen.has(w.join())) (seen.add(w.join()), wrongs.push(w));
      }
      if (wrongs.length < k - 1) continue;
      const strip = (o) => ({ html: tokenStrip(o.map((i) => items[i]), n <= 5 ? 32 : 26), label: o.map((i) => items[i].name).join(', ') });
      const { options, answer, values } = finish(rng, [right, ...wrongs].map((o, i) => ({ ...strip(o), value: o, correct: i === 0 })));
      return {
        ...base,
        prompt: `${rulesText} Which line-up keeps every rule?`,
        options,
        answer,
        layout: 'list',
        hint: 'Check each card against each line-up. One broken rule is enough to rule a line-up out.',
        explanation: `In this line-up every item comes before the items its cards point to. Each other line-up puts some item after one it must come before.`,
        meta: { ...base.meta, values },
      };
    }
    if (q === 'place') {
      if (orders.length < 3) continue;
      const fixed = [];
      for (let p = 1; p < n - 1; p++) if (orders.every((o) => o[p] === orders[0][p])) fixed.push(p);
      if (!fixed.length) continue;
      const p = rng.pick(fixed);
      const right = orders[0][p];
      const wrong = rng.shuffle([...Array(n).keys()].filter((i) => i !== right)).slice(0, k - 1);
      const { options, answer, values } = finish(rng, [right, ...wrong].map((i) => ({ ...tokenOption(items[i]), value: i, correct: i === right })));
      const before = rules.filter(([, b]) => b === right).length;
      return {
        ...base,
        prompt: `${rulesText} Which one must be ${ORD[p]} in line, whatever good order you pick?`,
        options,
        answer,
        layout: 'row',
        hint: 'For each item, count what must come before it and what must come after it.',
        explanation: `Exactly ${plural(p, 'item')} must come before the ${items[right].name} and all the others must come after it, so it is always ${ORD[p]}.`,
        meta: { ...base.meta, place: p, values, before },
      };
    }
    // count
    const c = orders.length;
    if (c < 2 || c > 12) continue;
    const { options, answer, values } = numberChoices(rng, c, [c - 1, c + 1, c * 2, c - 2, c + 2], k, '');
    return {
      ...base,
      prompt: `${rulesText} How many different line-ups keep every rule?`,
      options,
      answer,
      layout: 'row',
      hint: 'Some items are fixed in place. Find the ones that can swap, and count the ways.',
      explanation: `There are exactly ${c} line-ups that keep every rule. For example: ${orders[0].map((i) => items[i].name).join(', ')}.`,
      meta: { ...base.meta, values },
    };
  }
  throw new Error('before_after: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 3. Stacks and queues
// ---------------------------------------------------------------------------------------------

/** A ball: plain color at the low levels, a number in a colored ring later. */
function drawBall(b, cx, cy, r) {
  if (b.num == null) return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r1(r)}" ${paint(b.color, 'solid', 2)}/>`;
  return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r1(r - 1.5)}" fill="${CELL}" stroke="var(--pz-${b.color}-line)" stroke-width="4"/>` + text(cx, cy + 1, String(b.num), { size: r * 1.05 });
}

const ballName = (b) => (b.num == null ? `${b.color} ball` : `ball ${b.num}`);
const ballOption = (b) => ({ html: svg(60, 60, drawBall(b, 30, 30, 22), ballName(b)), label: ballName(b) });

function ballStrip(list, size = 34) {
  const gap = 8;
  const w = list.length * size + (list.length - 1) * gap + 8;
  let out = '';
  list.forEach((b, i) => (out += drawBall(b, 4 + size / 2 + i * (size + gap), size / 2 + 4, size / 2 - 1)));
  return svg(w, size + 8, out, list.map(ballName).join(', '));
}

/** The tube (a stack, closed at the bottom) or the pipe (a queue, in at the right, out at the left), with balls in it. */
function drawContainer(kind, balls, x, y, cap) {
  const r = 18, d = 2 * r + 4;
  let out = '';
  if (kind === 'stack') {
    const h = cap * d + 14, w = d + 12;
    out += `<path d="M${x} ${y} L${x} ${y + h} L${x + w} ${y + h} L${x + w} ${y}" fill="${CELL}" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>`;
    balls.forEach((b, i) => (out += drawBall(b, x + w / 2, y + h - 4 - r - 2 - i * d, r)));
    return { out, w, h };
  }
  const w = cap * d + 14, h = d + 12;
  out += rect(x, y, w, h, { fill: CELL, stroke: 'none' }) + line(x, y, x + w, y, { sw: 3 }) + line(x, y + h, x + w, y + h, { sw: 3 });
  balls.forEach((b, i) => (out += drawBall(b, x + 7 + r + 2 + i * d, y + h / 2, r)));
  out += text(x + w + 4, y + h + 16, 'in', { size: 20, color: SUB, anchor: 'end' }) + text(x - 4, y + h + 16, 'out', { size: 20, color: SUB, anchor: 'start' });
  return { out, w, h };
}

/** A list of steps: an "in" card shows the ball going in, an "out" card shows a ball leaving. */
function drawSteps(steps, x0, y0, perRow) {
  const cw = 58, ch = 92;
  let out = '';
  steps.forEach((s, i) => {
    const x = x0 + (i % perRow) * (cw + 8), y = y0 + Math.floor(i / perRow) * (ch + 10);
    out += rect(x, y, cw, ch, { fill: CELL, stroke: LINE, sw: 1.5, rx: 10 });
    if (s.op === 'in') out += drawBall(s.ball, x + cw / 2, y + 25, 18) + arrow(x + cw / 2, y + 46, x + cw / 2, y + 62, { color: SUB, sw: 2.5, head: 8 }) + text(x + cw / 2, y + 77, 'in', { size: 20, color: SUB });
    else out += `<circle cx="${x + cw / 2}" cy="${y + 25}" r="18" fill="none" stroke="${SUB}" stroke-width="2" stroke-dasharray="4 3"/>` + arrow(x + cw / 2, y + 62, x + cw / 2, y + 46, { color: ACCENT, sw: 2.5, head: 8 }) + text(x + cw / 2, y + 77, 'out', { size: 20, color: ACCENT });
  });
  return { out, w: Math.min(steps.length, perRow) * (cw + 8), h: Math.ceil(steps.length / perRow) * (ch + 10) };
}

/** Run steps on a stack or a queue. Returns the balls taken out, in order, and what is left. */
function runSteps(kind, steps) {
  const box = [];
  const out = [];
  for (const s of steps) {
    if (s.op === 'in') box.push(s.ball);
    else out.push(kind === 'stack' ? box.pop() : box.shift());
  }
  return { out, left: box };
}

/** Can the cars 1..n, pushed in order into a siding (a stack), leave in this order? */
function stackCanMake(order) {
  const st = [];
  let next = 1;
  for (const want of order) {
    while (next <= want) st.push(next++);
    if (st[st.length - 1] !== want) return false;
    st.pop();
  }
  return true;
}

/** A random order that a stack can make from 1..n. */
function randomStackOrder(rng, n) {
  const st = [], out = [];
  let next = 1;
  while (out.length < n) {
    if (next <= n && (!st.length || rng.chance(0.5))) st.push(next++);
    else out.push(st.pop());
  }
  return out;
}

const numStrip = (o) => ballStrip(o.map((num, i) => ({ num, color: TOKEN_COLORS[(num - 1) % 6] })), o.length <= 6 ? 32 : 28);

/** Levels 1 to 6: balls go in and out of a tube or a pipe. */
function stackStepsPuzzle(rng, level) {
  const kind = level === 1 ? 'stack' : level <= 3 ? (rng.chance(0.65) ? 'stack' : 'queue') : rng.chance(0.6) ? 'stack' : 'queue';
  const n = [3, 4, 4, 5, 5, 6][level - 1];
  const numbered = level >= 4;
  const colors = rng.sample(TOKEN_COLORS, Math.min(6, n));
  const balls = [...Array(n).keys()].map((i) => ({ color: colors[i % colors.length], num: numbered ? i + 1 : null }));
  if (!numbered) for (let i = 0; i < n; i++) balls[i].num = null;
  const rule = kind === 'stack' ? 'Balls drop into a tube that is closed at the bottom. Only the top ball can come out.' : 'Balls roll into a pipe at the right and come out at the left, in the order they went in.';
  const k = Math.min(n, level <= 3 ? 3 : 4);
  let steps, q;
  if (level <= 2) {
    // All balls go in, then some come out.
    steps = [...balls.map((ball) => ({ op: 'in', ball })), ...Array(n).fill({ op: 'out' })];
    q = level === 1 ? 'first' : rng.pick(['first', 'second', 'last']);
  } else {
    for (let t = 0; t < 100; t++) {
      const st = [];
      let inside = 0, next = 0;
      const outs = level === 3 ? 2 : rng.int(3, n - 1);
      while (next < n || st.filter((s) => s.op === 'out').length < outs) {
        const canOut = inside > 0 && st.filter((s) => s.op === 'out').length < outs;
        if (next < n && (!canOut || rng.chance(0.55))) (st.push({ op: 'in', ball: balls[next++] }), inside++);
        else if (canOut) (st.push({ op: 'out' }), inside--);
        else break;
      }
      if (st[st.length - 1].op !== 'out') continue;
      // The question must depend on the rule: a stack and a queue give different answers.
      const a = runSteps('stack', st), b = runSteps('queue', st);
      if (a.out[a.out.length - 1] === b.out[b.out.length - 1]) continue;
      steps = st;
      break;
    }
    if (!steps) return null;
    q = level <= 4 ? 'lastout' : rng.pick(['lastout', 'order']);
  }
  const res = runSteps(kind, steps);
  const other = runSteps(kind === 'stack' ? 'queue' : 'stack', steps);
  const shown = level <= 2 ? steps.filter((s) => s.op === 'in') : steps;
  // At most 5 cards a row keeps the picture narrow, so the 20-unit labels stay readable (about 11 px) on a phone.
  const perRow = Math.ceil(shown.length / Math.ceil(shown.length / 5));
  const sp = drawSteps(shown, 0, 0, perRow);
  const cont = drawContainer(kind, [], 0, 0, kind === 'stack' ? Math.min(n, 4) : Math.min(n, 4));
  const gap = 28;
  const W = sp.w + gap + cont.w + 30;
  const H = Math.max(sp.h, cont.h + (kind === 'stack' ? 8 : 40)) + 6;
  const stem = svg(W, H, `<g transform="translate(4 4)">${sp.out}</g><g transform="translate(${sp.w + gap + 14} ${kind === 'stack' ? 8 : 20})">${cont.out}</g>`, `${kind === 'stack' ? 'A tube' : 'A pipe'} and the steps: ${shown.map((s) => (s.op === 'in' ? `${ballName(s.ball)} in` : 'one ball out')).join(', ')}`);
  const meta = { kind: 'stack_steps', container: kind, question: q, steps: steps.map((s) => (s.op === 'in' ? { op: 'in', ball: { ...s.ball } } : { op: 'out' })) };
  if (q === 'order') {
    const right = res.out;
    const cands = [other.out, right.slice().reverse(), right.slice(0, -2).concat(right.slice(-2).reverse()), [right[1], right[0], ...right.slice(2)]];
    const seen = new Set([right.map(ballName).join()]);
    const wrongs = [];
    for (const c of cands) if (!seen.has(c.map(ballName).join())) (seen.add(c.map(ballName).join()), wrongs.push(c));
    const { options, answer, values } = finish(rng, [right, ...wrongs.slice(0, 3)].map((o, i) => ({ html: ballStrip(o), label: o.map(ballName).join(', '), value: o.map(ballName), correct: i === 0 })));
    return {
      prompt: `${rule} The steps go from left to right. In what order do the balls come out?`,
      stem, options, answer, layout: 'list',
      hint: 'Draw the balls inside after each step. Cross a ball out when it leaves.',
      explanation: `They come out as ${right.map(ballName).join(', ')}. ${kind === 'stack' ? 'Each time, the ball that went in last of those still inside comes out.' : 'Each time, the ball that has waited longest comes out.'}`,
      meta: { ...meta, values },
    };
  }
  const idx = q === 'first' ? 0 : q === 'second' ? 1 : res.out.length - 1;
  const right = res.out[idx];
  const wrong = rng.shuffle(balls.filter((b) => b !== right));
  // The answer the other rule would give comes first among the wrong options.
  const o = other.out[idx];
  const pool = [o !== right ? o : null, ...wrong].filter((b, i, a) => b && b !== right && a.indexOf(b) === i).slice(0, k - 1);
  const { options, answer, values } = finish(rng, [right, ...pool].map((b) => ({ ...ballOption(b), value: ballName(b), correct: b === right })));
  const which = q === 'lastout' ? 'at the last "out" step' : q === 'last' ? 'last' : q;
  return {
    prompt: level <= 2 ? `${rule} The balls go in from left to right. Which ball comes out ${which}?` : `${rule} The steps go from left to right. Which ball comes out ${which}?`,
    stem, options, answer, layout: 'row',
    hint: kind === 'stack' ? 'The ball that went in last sits on top.' : 'The ball that went in first leaves first.',
    explanation: `The balls come out as ${res.out.map(ballName).join(', ')}, so the ${ballName(right)} comes out ${which}.`,
    meta: { ...meta, index: idx, values },
  };
}

/** Levels 7 to 10: cars 1 to n drive into a dead-end siding; which leaving order can (or cannot) happen. */
function stackOrdersPuzzle(rng, level) {
  const n = [5, 6, 6, 7][level - 7];
  const notPossible = level >= 9 && rng.chance(0.6);
  const k = level <= 8 ? 4 : 5;
  const good = [], bad = [];
  const seen = new Set();
  const add = (o) => {
    const key = o.join();
    if (seen.has(key)) return;
    seen.add(key);
    (stackCanMake(o) ? good : bad).push(o);
  };
  for (let t = 0; t < 400 && (good.length < k || bad.length < k); t++) {
    const base = randomStackOrder(rng, n);
    add(base);
    // A small change to a good order (swap two neighbors) often makes an order the siding cannot give.
    const i = rng.int(0, n - 2);
    const w = base.slice();
    [w[i], w[i + 1]] = [w[i + 1], w[i]];
    add(w);
  }
  if (good.length < k || bad.length < k) return null;
  const right = notPossible ? bad[0] : good[0];
  const wrongs = notPossible ? good.slice(1, k) : bad.slice(0, k - 1);
  const { options, answer, values } = finish(rng, [right, ...wrongs].map((o, i) => ({ html: numStrip(o), label: o.join(', '), value: o, correct: i === 0 })));
  const ins = [...Array(n).keys()].map((i) => ({ num: i + 1, color: TOKEN_COLORS[i % 6] }));
  const cont = drawContainer('stack', [], 0, 0, 3);
  const strip = ballStrip(ins, 30);
  const stripW = n * 38 + 8;
  const stem = svg(stripW + cont.w + 60, Math.max(cont.h + 10, 60), `${strip.replace(/^<svg[^>]*>|<\/svg>$/g, '')}${arrow(stripW + 4, 23, stripW + 36, 23, { color: SUB })}<g transform="translate(${stripW + 44} 4)">${cont.out}</g>`, `Cars 1 to ${n} wait in a line and a dead-end siding that holds them`);
  const rule = `Cars 1 to ${n} arrive in this order. Each car either drives straight on, or into a dead-end siding first; only the car nearest the open end of the siding can leave it.`;
  return {
    prompt: notPossible ? `${rule} Which leaving order can NOT happen?` : `${rule} Which leaving order can happen?`,
    stem, options, answer, layout: 'list',
    hint: 'Follow each order car by car. To let a car leave, park every smaller car that is still waiting; a parked car must be the nearest to leave next.',
    explanation: notPossible
      ? `In ${right.join(', ')}, some car must leave while a car parked after it still blocks the siding. The other orders work.`
      : `${right.join(', ')} works: park cars until the next one to leave is the nearest in the siding. Each other order needs a car that is blocked by one parked after it.`,
    meta: { kind: 'stack_orders', n, notPossible, values },
  };
}

/**
 * Stacks. Level knobs: level 1 drops 3 balls into a tube and asks which comes out first; level 2 has 4 balls
 * and also the pipe (a queue); levels 3 to 6 mix "in" and "out" steps (5 to 10 steps) and ask which ball
 * leaves at the last step or the whole leaving order, always where a stack and a queue would differ;
 * levels 7 to 10 ask which leaving order a dead-end siding can make from cars 1 to n (5 to 7 cars), and at
 * levels 9 and 10 often which order it can NOT make.
 */
function generateStacks(rng, level) {
  for (let t = 0; t < 50; t++) {
    const p = level <= 6 ? stackStepsPuzzle(rng, level) : stackOrdersPuzzle(rng, level);
    if (p) return p;
  }
  throw new Error('stacks: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 4. Sorting machines: compare-and-swap networks, bubble passes, fewest swaps
// ---------------------------------------------------------------------------------------------

/** Run a network: at each bar [i, j] (i above j) the smaller number goes to the upper wire i. */
function runNetwork(vals, bars, skip = -1, upBig = false) {
  const v = vals.slice();
  bars.forEach(([i, j], k) => {
    if (k === skip) return;
    if (upBig ? v[i] < v[j] : v[i] > v[j]) [v[i], v[j]] = [v[j], v[i]];
  });
  return v;
}

function drawNetwork(vals, bars, ask) {
  const n = vals.length;
  const gap = n <= 4 ? 52 : 44;
  const colW = 38;
  const x0 = 56, x1 = x0 + 20 + bars.length * colW;
  const W = x1 + 70, H = (n - 1) * gap + 50;
  let out = '';
  for (let i = 0; i < n; i++) {
    const y = 25 + i * gap;
    out += line(x0, y, x1, y, { color: SUB, sw: 3 });
    out += rect(8, y - 17, 40, 34, { fill: CELL, stroke: INK, sw: 2, rx: 8 }) + text(28, y + 1, String(vals[i]), { size: 20 });
    if (ask === 'all' || ask === i) out += arrow(x1, y, x1 + 18, y, { color: ACCENT }) + rect(x1 + 22, y - 17, 40, 34, { fill: 'none', stroke: ACCENT, sw: 2, rx: 8, dash: '5 4' }) + text(x1 + 42, y + 1, '?', { size: 20, color: ACCENT });
  }
  bars.forEach(([i, j], k) => {
    const x = x0 + 20 + k * colW + colW / 2;
    const ya = 25 + i * gap, yb = 25 + j * gap;
    out += line(x, ya, x, yb, { sw: 3.5 }) + `<circle cx="${x}" cy="${ya}" r="6" fill="${INK}"/><circle cx="${x}" cy="${yb}" r="6" fill="${INK}"/>`;
  });
  return svg(W, H, out, `A sorting machine with ${plural(n, 'line')} and ${plural(bars.length, 'bar')}. Numbers going in from the top: ${vals.join(', ')}`);
}

function inversions(a) {
  let c = 0;
  for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) if (a[i] > a[j]) c++;
  return c;
}

/** One bubble pass from left to right (or right to left), swapping neighbors that are out of order. */
function bubblePass(a, leftToRight = true, stopEarly = 0) {
  const v = a.slice();
  if (leftToRight) for (let i = 0; i + 1 < v.length - stopEarly; i++) (v[i] > v[i + 1] && ([v[i], v[i + 1]] = [v[i + 1], v[i]]));
  else for (let i = v.length - 2; i >= 0; i--) (v[i] > v[i + 1] && ([v[i], v[i + 1]] = [v[i + 1], v[i]]));
  return v;
}

function numberRow(a) {
  const s = 40, g = 6;
  let out = '';
  a.forEach((v, i) => (out += rect(2 + i * (s + g), 2, s, s, { fill: CELL, stroke: INK, sw: 2, rx: 8 }) + text(2 + i * (s + g) + s / 2, 2 + s / 2 + 1, String(v), { size: 19 })));
  return svg(a.length * (s + g) - g + 4, s + 4, out, a.join(', '));
}

const NET_N = [3, 3, 3, 4, 4, 4, 5, 5, 6, 6];
const NET_BARS = [1, 2, 3, 3, 4, 5, 6, 7, 8, 10];

function networkPuzzle(rng, level) {
  const n = NET_N[level - 1];
  const nb = NET_BARS[level - 1];
  const maxV = level <= 3 ? 9 : level <= 6 ? 20 : 50;
  for (let t = 0; t < 300; t++) {
    const vals = rng.sample([...Array(maxV).keys()].map((x) => x + 1), n);
    const bars = [];
    while (bars.length < nb) {
      const span = level <= 3 ? 1 : rng.int(1, Math.min(n - 1, level <= 6 ? 2 : 3));
      const i = rng.int(0, n - 1 - span);
      const b = [i, i + span];
      const last = bars[bars.length - 1];
      if (last && last[0] === b[0] && last[1] === b[1]) continue;
      bars.push(b);
    }
    const res = runNetwork(vals, bars);
    const sorted = vals.slice().sort((a, b) => a - b);
    const askAll = level >= 7 && rng.chance(0.4);
    if (askAll) {
      const right = res;
      if (right.join() === sorted.join()) continue;
      const cands = [sorted, runNetwork(vals, bars, -1, true), ...bars.map((_, k) => runNetwork(vals, bars, k))];
      const seen = new Set([right.join()]);
      const wrongs = [];
      for (const c of rng.shuffle(cands)) if (!seen.has(c.join())) (seen.add(c.join()), wrongs.push(c));
      if (wrongs.length < 3) continue;
      const k = level >= 9 ? 5 : 4;
      const { options, answer, values } = finish(rng, [right, ...wrongs.slice(0, k - 1)].map((o, i) => ({ html: numberRow(o), label: o.join(', '), value: o, correct: i === 0 })));
      return {
        prompt: 'At each bar, two numbers meet. If the bigger one is on the upper line, they swap, so the smaller one goes up. What comes out, from top to bottom?',
        stem: drawNetwork(vals, bars, 'all'),
        options, answer, layout: 'list',
        hint: 'Work through the bars from left to right and write down the numbers on every line after each bar.',
        explanation: `After the last bar the lines hold ${right.join(', ')} from top to bottom. This machine does not sort everything.`,
        meta: { kind: 'network', vals, bars, ask: 'all', values },
      };
    }
    const touched = [...new Set(bars.flat())];
    const ask = rng.pick(touched);
    const right = res[ask];
    if (right === vals[ask]) continue;
    if (level >= 4 && right === sorted[ask] && rng.chance(0.7)) continue;
    const wrongs = [vals[ask], sorted[ask], runNetwork(vals, bars, -1, true)[ask], ...bars.map((_, k) => runNetwork(vals, bars, k)[ask])].filter((w) => w !== right);
    const k = Math.min(n, level <= 3 ? 3 : 4);
    const pool = [...new Set(wrongs)].filter((w) => vals.includes(w));
    for (const v of rng.shuffle(vals)) if (!pool.includes(v) && v !== right) pool.push(v);
    const opts = [right, ...pool.slice(0, k - 1)].sort((a, b) => a - b);
    return {
      prompt: level <= 3 ? 'At each bar, the two numbers swap if the bigger one is on top, so the smaller one goes up. Which number comes out at the "?"?' : 'At each bar, two numbers meet. If the bigger one is on the upper line, they swap, so the smaller one goes up. Which number comes out at the "?"?',
      stem: drawNetwork(vals, bars, ask),
      options: opts.map((v) => ({ html: numberOption(v), label: String(v) })),
      answer: opts.indexOf(right),
      layout: 'row',
      hint: 'Go from left to right. At each bar, compare the two numbers on its lines and swap them if needed.',
      explanation: `Following the bars from left to right, ${right} ends on the marked line. The lines end as ${res.join(', ')} from top to bottom.`,
      meta: { kind: 'network', vals, bars, ask, values: opts },
    };
  }
  return null;
}

function bubblePuzzle(rng, level) {
  const n = level <= 5 ? 5 : level <= 7 ? 6 : 7;
  const passes = level <= 6 ? 1 : 2;
  for (let t = 0; t < 200; t++) {
    const a = rng.sample([...Array(level <= 5 ? 12 : 30).keys()].map((x) => x + 1), n);
    let right = a;
    for (let p = 0; p < passes; p++) right = bubblePass(right);
    const sorted = a.slice().sort((x, y) => x - y);
    if (right.join() === sorted.join() || right.join() === a.join()) continue;
    const cands = [sorted, bubblePass(a, false), passes === 1 ? bubblePass(bubblePass(a)) : bubblePass(a), bubblePass(a, true, 1)];
    if (passes === 2) cands.push(bubblePass(bubblePass(a, false), false), bubblePass(bubblePass(bubblePass(a))));
    const seen = new Set([right.join(), a.join()]);
    const wrongs = [];
    for (const c of cands) if (!seen.has(c.join())) (seen.add(c.join()), wrongs.push(c));
    if (wrongs.length < 3) continue;
    const k = 4;
    const { options, answer, values } = finish(rng, [right, ...wrongs.slice(0, k - 1)].map((o, i) => ({ html: numberRow(o), label: o.join(', '), value: o, correct: i === 0 })));
    const passText = passes === 1 ? 'one pass' : 'two passes';
    return {
      prompt: `In one pass, a robot walks from left to right. It compares each two neighbors and swaps them if the left one is bigger. What does the row look like after ${passText}?`,
      stem: numberRow(a),
      options, answer, layout: 'list',
      hint: 'The robot carries the biggest number it has met so far toward the right. Do one pair at a time.',
      explanation: `After ${passText} the row is ${right.join(', ')}. ${passes === 1 ? 'The biggest number has moved to the end, but the row is not sorted yet.' : 'The two biggest numbers have reached the end.'}`,
      meta: { kind: 'bubble', row: a, passes, values },
    };
  }
  return null;
}

function swapsPuzzle(rng, level) {
  const n = level <= 8 ? 5 : level === 9 ? 6 : 7;
  for (let t = 0; t < 100; t++) {
    const a = rng.sample([...Array(20).keys()].map((x) => x + 1), n);
    const c = inversions(a);
    if (c < n - 1 || c > n * 2 + 2) continue;
    // Wrong counts: the number of out-of-place cards, and off-by-one counts.
    const misplaced = a.filter((v, i) => v !== a.slice().sort((x, y) => x - y)[i]).length;
    const { options, answer, values } = sortedNumberChoices(rng, c, [misplaced, c - 1, c + 1, c + 2, c - 2], level >= 9 ? 5 : 4, '');
    return {
      prompt: 'A swap trades two neighbors. What is the fewest number of swaps that puts the row in order from small to large?',
      stem: numberRow(a),
      options, answer, layout: 'row',
      hint: 'Every pair of numbers in the wrong order needs exactly one swap to fix, and one swap fixes only one such pair.',
      explanation: `There are ${plural(c, 'pair')} in the wrong order (a bigger number left of a smaller one). Each swap of neighbors fixes exactly one pair, so ${c} swaps are needed, and they are enough.`,
      meta: { kind: 'swaps', row: a, values },
    };
  }
  return null;
}

/**
 * Sorting machines. Level knobs: levels 1 to 3 use a machine of 3 lines with 1 to 3 bars between neighbor
 * lines and numbers up to 9; levels 4 to 6 use 4 lines with bars that skip a line, or a bubble pass on a row
 * of 5 or 6; levels 7 to 10 use 5 or 6 lines and up to 10 bars (sometimes asking for the whole output, from a
 * machine that does not sort fully), two bubble passes, or the fewest swaps of neighbors to sort a row of 5 to
 * 7 numbers.
 */
function generateSorting(rng, level) {
  const kinds = level <= 3 ? ['net'] : level <= 6 ? ['net', 'net', 'bubble'] : level <= 7 ? ['net', 'bubble'] : level === 8 ? ['net', 'bubble', 'swaps'] : ['net', 'swaps'];
  for (let t = 0; t < 20; t++) {
    const k = rng.pick(kinds);
    const p = k === 'net' ? networkPuzzle(rng, level) : k === 'bubble' ? bubblePuzzle(rng, level) : swapsPuzzle(rng, level);
    if (p) return p;
  }
  throw new Error('sorting_machine: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 5. Sorting trees: yes/no question trees that send shapes to boxes
// ---------------------------------------------------------------------------------------------

const DT_NODES = [2, 2, 2, 3, 3, 4, 4, 5, 5, 5];

/** Does an item answer yes to a question { attr, value }? */
const dtYes = (item, q) => item[q.attr] === q.value;

/** The leaf (box index) an item reaches. Tree nodes: { q, yes, no } or { leaf }. */
function dtLeaf(node, item) {
  while (node.leaf == null) node = dtYes(item, node.q) ? node.yes : node.no;
  return node.leaf;
}

const dtQuestionText = (q) => (q.attr === 'color' ? `${q.value}?` : q.attr === 'kind' ? `${q.value}?` : q.attr === 'size' ? 'big?' : 'hollow?');

function dtItemName(it) {
  return `${it.size === 'small' ? 'small ' : it.size === 'big' && it.useSize ? 'big ' : ''}${it.fill === 'hollow' ? 'hollow ' : ''}${it.color} ${it.kind}`;
}

function drawDtItem(it, cx, cy, big = 20) {
  const r = it.size === 'small' ? big * 0.58 : big;
  return shape(it.kind, cx, cy, r, { color: it.color, fill: it.fill === 'hollow' ? 'outline' : 'solid', sw: 2 });
}

/** An ink outline of a shape kind (the question "is it this shape?"). */
function kindOutline(kind, cx, cy, r) {
  const st = `fill="none" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"`;
  if (kind === 'circle') return `<circle cx="${cx}" cy="${cy}" r="${r}" ${st}/>`;
  if (kind === 'square') return `<rect x="${r1(cx - r * 0.85)}" y="${r1(cy - r * 0.85)}" width="${r1(r * 1.7)}" height="${r1(r * 1.7)}" ${st}/>`;
  if (kind === 'triangle') return `<polygon points="${regPoints(3, cx, cy + r * 0.15, r * 1.1)}" ${st}/>`;
  return `<polygon points="${starPoints(5, cx, cy, r * 1.1)}" ${st}/>`;
}

/** The picture inside a question node. */
function dtQuestionArt(q, cx, cy) {
  if (q.attr === 'color') return `<circle cx="${cx - 9}" cy="${cy}" r="11" fill="${col(q.value)}" stroke="${INK}" stroke-width="2"/>` + text(cx + 14, cy + 1, '?', { size: 20 });
  if (q.attr === 'kind') return kindOutline(q.value, cx - 9, cy, 11) + text(cx + 14, cy + 1, '?', { size: 20 });
  return text(cx, cy + 1, dtQuestionText(q), { size: 15 });
}

/** Lay out the tree: leaves from left to right, each question above the middle of its two children. */
function dtLayout(root) {
  const nodes = [];
  let leafX = 0;
  const walk = (nd, depth) => {
    nd.depth = depth;
    if (nd.leaf != null) nd.x = leafX++;
    else {
      walk(nd.yes, depth + 1);
      walk(nd.no, depth + 1);
      nd.x = (nd.yes.x + nd.no.x) / 2;
    }
    nodes.push(nd);
  };
  walk(root, 0);
  return { nodes, leaves: leafX, depth: Math.max(...nodes.map((n) => n.depth)) };
}

function drawTree(root, { hide = null, leafItems = null, item = null } = {}) {
  const { nodes, leaves, depth } = dtLayout(root);
  const colW = leafItems ? 84 : 74, rowH = 74;
  const left = item ? 92 : 0;
  const W = left + leaves * colW + 8, leafH = leafItems ? 64 : 44;
  const H = depth * rowH + leafH + 26;
  const px = (n) => left + 4 + n.x * colW + colW / 2;
  const py = (n) => 26 + n.depth * rowH;
  let out = '';
  for (const n of nodes) {
    if (n.leaf != null) continue;
    for (const [child, word] of [[n.yes, 'yes'], [n.no, 'no']]) {
      const x1 = px(n), y1 = py(n) + 17, x2 = px(child), y2 = py(child) - (child.leaf != null ? 6 : 17);
      out += line(x1, y1, x2, y2, { color: SUB, sw: 2.5 });
      out += text((x1 + x2) / 2 + (word === 'yes' ? -14 : 14), (y1 + y2) / 2 - 4, word, { size: 13, color: SUB });
    }
  }
  for (const n of nodes) {
    const x = px(n), y = py(n);
    if (n.leaf != null) {
      const w = colW - 10;
      out += rect(x - w / 2, y - 6, w, leafH, { fill: CELL, stroke: INK, sw: 2.5, rx: 8 });
      if (leafItems) {
        const its = leafItems[n.leaf];
        its.forEach((it, i) => (out += drawDtItem(it, x - (its.length - 1) * 16 + i * 32, y + 18, 13)));
        out += text(x, y + leafH - 13, LETTERS[n.leaf], { size: 13, color: SUB });
      } else out += text(x, y + leafH / 2 - 6, LETTERS[n.leaf], { size: 20, color: ACCENT });
    } else if (n === hide) {
      out += rect(x - 32, y - 17, 64, 34, { fill: 'none', stroke: ACCENT, sw: 2.5, rx: 10, dash: '6 4' }) + text(x, y + 1, '?', { size: 20, color: ACCENT });
    } else {
      out += rect(x - 32, y - 17, 64, 34, { fill: CELL, stroke: INK, sw: 2, rx: 10 }) + dtQuestionArt(n.q, x, y);
    }
  }
  if (item) out += rect(6, 6, 76, 76, { fill: 'none', stroke: SUB, sw: 2, rx: 10, dash: '5 4' }) + drawDtItem(item, 44, 44, 24) + arrow(82, 44, left + px(root) - left - 36, 26, { color: SUB, sw: 2 });
  const qs = nodes.filter((n) => n.leaf == null && n !== hide).map((n) => dtQuestionText(n.q)).join(', ');
  return svg(W, Math.max(H, item ? 90 : 0), out, `A question tree with ${plural(leaves, 'box', 'boxes')}. Questions: ${qs}`);
}

/** A random tree with m questions; no question repeats an attribute asked above it. */
function randomTree(rng, m, attrs) {
  const leaves = [{ leaf: 0, path: [] }];
  const root = leaves[0];
  for (let k = 0; k < m; k++) {
    const cand = leaves.filter((l) => l.path.length < attrs.length);
    if (!cand.length) return null;
    const l = rng.pick(cand);
    const free = attrs.filter((a) => !l.path.includes(a.attr));
    const a = rng.pick(free);
    const q = { attr: a.attr, value: rng.pick(a.values) };
    const yes = { leaf: 0, path: [...l.path, a.attr] }, no = { leaf: 0, path: [...l.path, a.attr] };
    delete l.leaf;
    l.q = q;
    l.yes = yes;
    l.no = no;
    leaves.splice(leaves.indexOf(l), 1, yes, no);
  }
  // Number the boxes from left to right.
  let i = 0;
  const number = (n) => (n.q ? (number(n.yes), number(n.no)) : (n.leaf = i++));
  number(root);
  const clean = (n) => (n.q ? { q: n.q, yes: clean(n.yes), no: clean(n.no) } : { leaf: n.leaf });
  return clean(root);
}

/** The yes/no turns from the top of a tree down to a node. */
function nodePath(node, target, path = []) {
  if (node === target) return path;
  if (node.leaf != null) return null;
  return nodePath(node.yes, target, [...path, 'yes']) || nodePath(node.no, target, [...path, 'no']);
}

function allItems(attrs) {
  let out = [{}];
  for (const a of attrs) out = out.flatMap((it) => a.values.map((v) => ({ ...it, [a.attr]: v })));
  return out;
}

/**
 * Sorting trees. Level knobs: questions in the tree (2 at levels 1 to 3, up to 5), what they ask about (color and
 * shape at levels 1 to 3, then size from level 4 and hollow or solid from level 6), and the question: which
 * box a shape lands in (all levels), which shape lands in a given box (from level 5, wrong shapes differ in one
 * or two features), and from level 7 which question is hidden under "?" when the boxes show what landed in them.
 */
function generateDecisionTree(rng, level) {
  const nColors = level <= 4 ? 2 : 3, nKinds = level <= 4 ? 2 : 3;
  const colors = rng.sample(TOKEN_COLORS, nColors), kinds = rng.sample(['circle', 'square', 'triangle', 'star'], nKinds);
  const attrs = [{ attr: 'color', values: colors }, { attr: 'kind', values: kinds }];
  if (level >= 4) attrs.push({ attr: 'size', values: ['big'] });
  if (level >= 6) attrs.push({ attr: 'fill', values: ['hollow'] });
  const full = attrs.map((a) => ({ ...a, all: a.attr === 'size' ? ['big', 'small'] : a.attr === 'fill' ? ['solid', 'hollow'] : a.values }));
  const universe = allItems(full.map((a) => ({ attr: a.attr, values: a.all })));
  const m = DT_NODES[level - 1];
  const kindsQ = level <= 4 ? ['where'] : level <= 6 ? ['where', 'which'] : level === 7 ? ['where', 'which', 'missing'] : ['which', 'missing'];
  const qk = rng.pick(kindsQ);
  for (let attempt = 0; attempt < 200; attempt++) {
    const tree = randomTree(rng, m, attrs);
    if (!tree) continue;
    const leaves = m + 1;
    const meta = { kind: 'decision_tree', question: qk, tree: JSON.parse(JSON.stringify(tree)) };
    const hint = level <= 3 ? 'Start at the top. Answer each question and follow the "yes" or "no" line.' : 'Follow the lines from the top: at each question take the "yes" line or the "no" line.';
    if (qk === 'where') {
      const item = rng.pick(universe);
      const right = dtLeaf(tree, item);
      const letters = [...Array(leaves).keys()];
      return {
        prompt: level <= 3 ? 'Which box does this shape go to?' : 'The tree sorts shapes into boxes. Which box does this shape go to?',
        stem: drawTree(tree, { item }),
        options: letters.map((l) => ({ html: wordOption(LETTERS[l]), label: `Box ${LETTERS[l]}` })),
        answer: right,
        layout: 'row',
        hint,
        explanation: `The ${dtItemName({ ...item, useSize: level >= 4 })} follows the answers to box ${LETTERS[right]}.`,
        meta: { ...meta, item, values: letters },
      };
    }
    if (qk === 'which') {
      const target = rng.int(0, leaves - 1);
      const ins = universe.filter((it) => dtLeaf(tree, it) === target);
      const outs = universe.filter((it) => dtLeaf(tree, it) !== target);
      if (!ins.length || outs.length < 4) continue;
      const right = rng.pick(ins);
      const diff = (a, b) => full.filter((f) => a[f.attr] !== b[f.attr]).length;
      // Wrong shapes: mostly one feature away from the answer, plus some two features away.
      const near = rng.shuffle(outs.filter((o) => diff(o, right) === 1));
      const far = rng.shuffle(outs.filter((o) => diff(o, right) === 2));
      const k = level >= 8 ? 5 : 4;
      const wrong = [...near.slice(0, k - 3), ...far, ...near.slice(k - 3)].slice(0, k - 1);
      if (wrong.length < k - 1) continue;
      const opt = (it) => ({ html: svg(64, 64, drawDtItem(it, 32, 32, 24), dtItemName({ ...it, useSize: level >= 4 })), label: dtItemName({ ...it, useSize: level >= 4 }) });
      const { options, answer, values } = finish(rng, [right, ...wrong].map((it, i) => ({ ...opt(it), value: it, correct: i === 0 })));
      return {
        prompt: `The tree sorts shapes into boxes. Which shape lands in box ${LETTERS[target]}?`,
        stem: drawTree(tree),
        options, answer, layout: 'row',
        hint: `Read the path from box ${LETTERS[target]} up to the top: each line tells you one thing the shape must be or must not be.`,
        explanation: `The ${dtItemName({ ...right, useSize: level >= 4 })} answers the questions the way that leads to box ${LETTERS[target]}. Each other shape gets one answer wrong on the way.`,
        meta: { ...meta, target, values },
      };
    }
    // missing: hide one question; the boxes show the shapes that landed in them.
    const { nodes } = dtLayout(tree);
    const inner = nodes.filter((n) => n.leaf == null);
    const hide = rng.pick(inner);
    const leafItems = [...Array(leaves).keys()].map((l) => rng.shuffle(universe.filter((it) => dtLeaf(tree, it) === l)).slice(0, 2));
    if (leafItems.some((l) => !l.length)) continue;
    const shown = leafItems.flatMap((l, i) => l.map((it) => [it, i]));
    const allQs = full.flatMap((a) => a.values.map((v) => ({ attr: a.attr, value: v })));
    const fits = (q) => {
      const saved = hide.q;
      hide.q = q;
      const ok = shown.every(([it, l]) => dtLeaf(tree, it) === l);
      hide.q = saved;
      return ok;
    };
    const good = allQs.filter(fits);
    if (good.length !== 1) continue;
    const bad = rng.shuffle(allQs.filter((q) => !fits(q)));
    const k = Math.min(level >= 9 ? 5 : 4, 1 + bad.length);
    if (k < 4) continue;
    const qOpt = (q) => ({ html: svg(76, 40, rect(6, 3, 64, 34, { fill: CELL, stroke: INK, sw: 2, rx: 10 }) + dtQuestionArt(q, 38, 20), `Question: ${dtQuestionText(q)}`), label: dtQuestionText(q) });
    const right = good[0];
    const { options, answer, values } = finish(rng, [right, ...bad.slice(0, k - 1)].map((q, i) => ({ ...qOpt(q), value: q, correct: i === 0 })));
    const savedQ = hide.q;
    const stem = drawTree(tree, { hide, leafItems });
    hide.q = savedQ;
    return {
      prompt: 'The boxes show some shapes that this tree sorted. Which question is hidden under the "?"?',
      stem, options, answer, layout: 'row',
      hint: 'Look at the shapes below the "?": those on the "yes" side share something that those on the "no" side do not have.',
      explanation: `Only "${dtQuestionText(right)}" sends every shown shape to the box it is in.`,
      meta: { ...meta, hidden: hide.q, hiddenPath: nodePath(tree, hide), shown: shown.map(([it, l]) => ({ item: it, leaf: l })), values },
    };
  }
  throw new Error('decision_tree: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 6. Guess the number: binary search trees and halving
// ---------------------------------------------------------------------------------------------

/** Insert keys in order into a binary search tree (smaller to the left). Nodes: { key, left, right }. */
function bstBuild(keys, bigLeft = false) {
  let root = null;
  for (const k of keys) {
    const node = { key: k, left: null, right: null };
    if (!root) {
      root = node;
      continue;
    }
    let cur = root;
    for (;;) {
      const goLeft = bigLeft ? k > cur.key : k < cur.key;
      const side = goLeft ? 'left' : 'right';
      if (!cur[side]) {
        cur[side] = node;
        break;
      }
      cur = cur[side];
    }
  }
  return root;
}

/** A tree as a short text key (to compare tree shapes and labels). */
const bstKey = (n) => (n ? `(${bstKey(n.left)}${n.key}${bstKey(n.right)})` : '.');
const bstHeight = (n) => (n ? 1 + Math.max(bstHeight(n.left), bstHeight(n.right)) : 0);

/** The keys looked at on the way to `k` (the search path). */
function bstPath(root, k) {
  const out = [];
  for (let cur = root; cur; cur = k < cur.key ? cur.left : cur.right) {
    out.push(cur.key);
    if (cur.key === k) break;
  }
  return out;
}

/**
 * Draw a tree. Each node sits at its in-order place from left to right. `slots` (optional) is a list of
 * { parent, side, letter } empty places drawn as dashed boxes.
 */
function drawBst(root, { slots = [], scale = 1, mark = null } = {}) {
  const order = [];
  const walk = (n, d) => {
    if (!n) return;
    walk(n.left, d + 1);
    order.push([n, d]);
    walk(n.right, d + 1);
  };
  walk(root, 0);
  const pos = new Map();
  const colW = 46 * scale, rowH = 56 * scale, r = 17 * scale;
  // Slots take a column between their neighbors, so spread columns by in-order index with slot gaps.
  const cols = [];
  for (const [n, d] of order) {
    for (const s of slots) if (s.parent === n && s.side === 'left') cols.push({ slot: s, d: d + 1 });
    cols.push({ node: n, d });
    for (const s of slots) if (s.parent === n && s.side === 'right') cols.push({ slot: s, d: d + 1 });
  }
  const W = cols.length * colW + 8;
  const H = (Math.max(...cols.map((c) => c.d)) + 1) * rowH + 4;
  cols.forEach((c, i) => {
    const xy = [4 + i * colW + colW / 2, 4 + r + 4 + c.d * rowH];
    if (c.node) pos.set(c.node, xy);
    else c.slot.xy = xy;
  });
  let out = '';
  const link = (a, b) => (out += line(a[0], a[1], b[0], b[1], { color: SUB, sw: 2.5 }));
  for (const [n] of order) {
    if (n.left) link(pos.get(n), pos.get(n.left));
    if (n.right) link(pos.get(n), pos.get(n.right));
  }
  for (const s of slots) link(pos.get(s.parent), s.xy);
  for (const [n] of order) {
    const [x, y] = pos.get(n);
    out += `<circle cx="${r1(x)}" cy="${r1(y)}" r="${r1(r)}" fill="${CELL}" stroke="${mark && mark.includes(n.key) ? ACCENT : INK}" stroke-width="${mark && mark.includes(n.key) ? 4 : 2.5}"/>` + text(x, y + 1, String(n.key), { size: 16 * scale });
  }
  for (const s of slots) {
    const [x, y] = s.xy;
    out += rect(x - r, y - r, 2 * r, 2 * r, { fill: CELL, stroke: ACCENT, sw: 2, rx: 6, dash: '5 4' }) + text(x, y + 1, s.letter, { size: 16 * scale, color: ACCENT });
  }
  const label = `A number tree: ${order.map(([n]) => n.key).join(', ')}${slots.length ? `, with empty places ${slots.map((s) => s.letter).join(', ')}` : ''}`;
  return svg(W, H, out, label);
}

/** Every empty place in a tree: { parent, side }. */
function emptyPlaces(root) {
  const out = [];
  const walk = (n) => {
    if (!n) return;
    walk(n.left);
    if (!n.left) out.push({ parent: n, side: 'left' });
    if (!n.right) out.push({ parent: n, side: 'right' });
    walk(n.right);
  };
  walk(root);
  return out;
}

/** Where a new key goes in a tree. */
function placeFor(root, k) {
  let cur = root;
  for (;;) {
    const side = k < cur.key ? 'left' : 'right';
    if (!cur[side]) return { parent: cur, side };
    cur = cur[side];
  }
}

const BST_RULE = 'In this tree, smaller numbers are always down to the left and bigger numbers down to the right.';

function bstWherePuzzle(rng, level) {
  const n = [2, 2, 3, 5, 6, 7][level - 1];
  const maxV = level <= 3 ? 9 : 40;
  for (let t = 0; t < 100; t++) {
    const pool = rng.sample([...Array(maxV).keys()].map((x) => x + 1), n + 1);
    const keys = pool.slice(0, n), x = pool[n];
    const root = bstBuild(keys);
    if (level >= 4 && bstHeight(root) < 3) continue;
    const places = emptyPlaces(root);
    const right = placeFor(root, x);
    const ri = places.findIndex((p) => p.parent === right.parent && p.side === right.side);
    const k = Math.min(places.length, level <= 3 ? 3 : 5);
    // Show the right place and its nearest neighbors in left-to-right order.
    let lo = Math.max(0, ri - rng.int(0, k - 1));
    lo = Math.min(lo, places.length - k);
    const shown = places.slice(lo, lo + k).map((p, i) => ({ ...p, letter: LETTERS[i] }));
    const answer = ri - lo;
    return {
      prompt: level <= 3 ? `Smaller numbers go down to the left, bigger numbers go down to the right. Where does ${x} go?` : `${BST_RULE} Where does ${x} go?`,
      stem: drawBst(root, { slots: shown }),
      options: shown.map((s) => ({ html: wordOption(s.letter), label: `Place ${s.letter}` })),
      answer,
      layout: 'row',
      hint: `Start at the top. Is ${x} smaller or bigger? Go left or right and ask again.`,
      explanation: `On the way down, ${x} is compared with ${bstPath(root, x).join(', ')}, and ends in place ${shown[answer].letter}.`,
      meta: { kind: 'bst_where', keys, x, slots: shown.map((s) => ({ parent: s.parent.key, side: s.side })), values: shown.map((s) => s.letter) },
    };
  }
  return null;
}

function bstBuildPuzzle(rng, level) {
  const n = level <= 5 ? 5 : 6;
  for (let t = 0; t < 100; t++) {
    const keys = rng.sample([...Array(30).keys()].map((x) => x + 1), n);
    const right = bstBuild(keys);
    if (bstHeight(right) < 3 || bstHeight(right) > 4) continue;
    const cands = [bstBuild(keys.slice().reverse()), bstBuild(keys, true), bstBuild([keys[1], keys[0], ...keys.slice(2)]), bstBuild([keys[0], ...keys.slice(1).reverse()]), bstBuild(keys.slice().sort((a, b) => a - b).slice(0, 1).concat(keys.filter((k) => k !== Math.min(...keys))))];
    const seen = new Set([bstKey(right)]);
    const wrongs = [];
    for (const c of cands) if (!seen.has(bstKey(c)) && bstHeight(c) <= 5) (seen.add(bstKey(c)), wrongs.push(c));
    if (wrongs.length < 3) continue;
    const { options, answer, values } = finish(rng, [right, ...wrongs.slice(0, 3)].map((tr, i) => ({ html: drawBst(tr, { scale: 0.8 }), label: `Tree ${bstKey(tr)}`, value: bstKey(tr), correct: i === 0 })));
    return {
      prompt: `Numbers are added to an empty tree in this order: ${keys.join(', ')}. Each new number starts at the top and goes left if it is smaller, right if it is bigger, until it finds an empty place. Which tree do you get?`,
      stem: '',
      options, answer, layout: 'grid',
      hint: 'The first number is always at the top. Add the others one by one.',
      explanation: `${keys[0]} is at the top, and each later number goes down by comparing, then stays in the first empty place it reaches.`,
      meta: { kind: 'bst_build', keys, values },
    };
  }
  return null;
}

function bstPathPuzzle(rng, level) {
  const n = level <= 6 ? 7 : 9;
  for (let t = 0; t < 100; t++) {
    const keys = rng.sample([...Array(60).keys()].map((x) => x + 1), n);
    const root = bstBuild(keys);
    if (bstHeight(root) < 4 || bstHeight(root) > 5) continue;
    const deep = keys.filter((k) => bstPath(root, k).length >= 3);
    const x = rng.pick(deep);
    const right = bstPath(root, x);
    const sorted = keys.slice().sort((a, b) => a - b);
    const cands = [
      ...keys.filter((k) => k !== x).map((k) => bstPath(root, k)).filter((p) => p.length >= 2 && p[p.length - 1] !== x).map((p) => [...p.slice(0, -1), x]),
      sorted.slice(0, sorted.indexOf(x) + 1).slice(-right.length),
      right.slice(0, -2).concat(right.slice(-1)),
    ];
    const seen = new Set([right.join()]);
    const wrongs = [];
    for (const c of rng.shuffle(cands)) if (c.length && !seen.has(c.join())) (seen.add(c.join()), wrongs.push(c));
    if (wrongs.length < 3) continue;
    const k = level >= 7 ? 5 : 4;
    const { options, answer, values } = finish(rng, [right, ...wrongs.slice(0, k - 1)].map((o, i) => ({ html: numberRow(o), label: o.join(', '), value: o, correct: i === 0 })));
    return {
      prompt: `${BST_RULE} To find ${x}, you start at the top. Which numbers do you look at, in order?`,
      stem: drawBst(root),
      options, answer, layout: 'list',
      hint: `At each number, ${x} tells you to go left (smaller) or right (bigger).`,
      explanation: `From the top: ${right.join(', ')}. At each step ${x} is compared and the search goes left or right.`,
      meta: { kind: 'bst_path', keys, x, values },
    };
  }
  return null;
}

function halvingPuzzle(rng, level) {
  if (level <= 7 || rng.chance(0.5)) {
    // One player always guesses the middle; how many guesses for this secret number?
    const N = level <= 7 ? rng.pick([15, 20, 31]) : rng.pick([50, 63, 100, 127]);
    const secret = rng.int(1, N);
    let lo = 1, hi = N, g = 0;
    const guesses = [];
    for (;;) {
      const mid = Math.floor((lo + hi) / 2);
      guesses.push(mid);
      g++;
      if (mid === secret) break;
      if (mid < secret) lo = mid + 1;
      else hi = mid - 1;
    }
    if (g < 3) return null;
    const { options, answer, values } = sortedNumberChoices(rng, g, [g - 1, g + 1, Math.ceil(Math.log2(N + 1)), g + 2], 4, 'guess');
    return {
      prompt: `Sam hides a number from 1 to ${N}. Pia always guesses the middle of the numbers still possible (rounding down), and Sam says "higher", "lower" or "yes". The hidden number is ${secret}. How many guesses does Pia make, the last one included?`,
      stem: '',
      options, answer, layout: 'row',
      hint: 'Write down the smallest and the biggest number still possible after each guess.',
      explanation: `Pia guesses ${guesses.join(', ')}: that is ${plural(g, 'guess', 'guesses')}.`,
      meta: { kind: 'halving_sim', N, secret, values },
    };
  }
  const N = rng.pick([20, 30, 50, 64, 100, 200, 500, 1000]);
  const g = Math.ceil(Math.log2(N + 1));
  const { options, answer, values } = sortedNumberChoices(rng, g, [g - 1, g + 1, Math.floor(Math.log2(N)) === g ? g + 2 : Math.floor(Math.log2(N)), g + 2], 4, 'guess');
  return {
    prompt: `A number from 1 to ${N} is hidden. After each guess you hear "higher", "lower" or "yes". With the best plan, how many guesses are always enough to find it, the last one included?`,
    stem: '',
    options, answer, layout: 'row',
    hint: 'Each guess at the middle cuts what is left about in half. How many halvings until one number is left?',
    explanation: `${plural(g, 'guess', 'guesses')} can tell apart up to ${2 ** g - 1} numbers (1 + 2 + 4 + ...), and ${plural(g - 1, 'guess', 'guesses')} only ${2 ** (g - 1) - 1}, fewer than ${N}.`,
    meta: { kind: 'halving_worst', N, values },
  };
}

/**
 * Guess the number. Level knobs: levels 1 to 3 ask where a new number goes in a number tree of 1 to 3 numbers
 * (3 places to pick from); levels 4 to 6 use trees of 5 to 7 numbers, ask which tree an insertion order builds,
 * or which numbers a search looks at; levels 7 to 10 ask for the search path in a 9-number tree, or the number
 * of guesses when halving 1 to N (one game traced, or the worst case with the best plan, N up to 1000).
 */
function generateSearch(rng, level) {
  const kinds = level <= 3 ? ['where'] : level <= 5 ? ['where', 'build', 'path'] : level <= 6 ? ['where', 'build', 'path', 'halving'] : level <= 7 ? ['path', 'halving', 'build'] : ['path', 'halving', 'halving'];
  for (let t = 0; t < 30; t++) {
    const k = rng.pick(kinds);
    const p = k === 'where' ? bstWherePuzzle(rng, level) : k === 'build' ? bstBuildPuzzle(rng, level) : k === 'path' ? bstPathPuzzle(rng, level) : halvingPuzzle(rng, level);
    if (p) return p;
  }
  throw new Error('search_tree: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 7. Water jugs: pouring until one jug is empty or full
// ---------------------------------------------------------------------------------------------

/** Pour from jug i into jug j until i is empty or j is full. */
function pour(st, caps, i, j) {
  const v = st.slice();
  const m = Math.min(v[i], caps[j] - v[j]);
  v[i] -= m;
  v[j] += m;
  return v;
}

/** Every state one step away. withTap: also fill a jug from the tap or empty it out. */
function jugMoves(st, caps, withTap) {
  const out = [];
  for (let i = 0; i < caps.length; i++) {
    for (let j = 0; j < caps.length; j++) if (i !== j && st[i] > 0 && st[j] < caps[j]) out.push(pour(st, caps, i, j));
    if (withTap) {
      if (st[i] < caps[i]) out.push(st.map((v, k) => (k === i ? caps[i] : v)));
      if (st[i] > 0) out.push(st.map((v, k) => (k === i ? 0 : v)));
    }
  }
  return out;
}

/** Breadth-first search: fewest steps from `start` to every reachable state. */
function jugBfs(start, caps, withTap) {
  const dist = new Map([[start.join(), 0]]);
  const q = [start];
  for (let h = 0; h < q.length; h++) {
    const d = dist.get(q[h].join());
    for (const nx of jugMoves(q[h], caps, withTap)) {
      const key = nx.join();
      if (!dist.has(key)) (dist.set(key, d + 1), q.push(nx));
    }
  }
  return dist;
}

/** Fewest steps until some jug holds exactly `x` (Infinity if never). */
function jugFewest(dist, x) {
  let best = Infinity;
  for (const [key, d] of dist) if (key.split(',').map(Number).includes(x)) best = Math.min(best, d);
  return best;
}

function drawJugs(caps, st, names) {
  const unit = Math.max(12, Math.min(26, Math.floor(170 / Math.max(...caps))));
  const w = 58, gap = 34;
  const H = Math.max(...caps) * unit + 56;
  let out = '';
  caps.forEach((c, i) => {
    const x = 14 + i * (w + gap), h = c * unit, y = H - 34 - h;
    out += rect(x, y, w, h, { fill: CELL, stroke: 'none' });
    if (st[i] > 0) out += `<rect x="${x}" y="${y + h - st[i] * unit}" width="${w}" height="${st[i] * unit}" fill="${col('blue')}" fill-opacity="0.6"/>`;
    for (let k = 1; k < c; k++) out += line(x, y + h - k * unit, x + 12, y + h - k * unit, { color: SUB, sw: 1.5 });
    out += `<path d="M${x} ${y - 6} L${x} ${y + h} L${x + w} ${y + h} L${x + w} ${y - 6}" fill="none" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>`;
    out += text(x + w / 2, H - 20, `${names[i]}: ${c} L`, { size: 14, weight: 700 });
  });
  const label = caps.map((c, i) => `jug ${names[i]} holds ${plural(c, 'liter')} and has ${st[i]} in it`).join('; ');
  return svg(14 + caps.length * (w + gap) - gap + 14, H, out, label);
}

const JUG_NAMES = ['A', 'B', 'C'];
const stateText = (st) => st.map((v, i) => `${JUG_NAMES[i]} ${v}`).join(', ');

function jugPourPuzzle(rng, level) {
  // Level 3 (three steps) uses bigger jugs, so what is left is not nearly always 1 liter.
  const a = level === 3 ? rng.int(6, 10) : rng.int(level === 1 ? 3 : 4, level === 1 ? 5 : 7);
  const b = rng.int(level === 1 ? 1 : 2, a - 1);
  const caps = [a, b];
  let st = [a, 0];
  const steps = [];
  const nSteps = level === 1 ? 1 : level === 2 ? rng.int(1, 2) : 3;
  for (let k = 0; k < nSteps; k++) {
    if (k % 2 === 0) {
      if (!st[0] || st[1] === b) return null;
      st = pour(st, caps, 0, 1);
      steps.push('pour A into B');
    } else {
      st = [st[0], 0];
      steps.push('empty B');
    }
  }
  const right = st[0];
  if (right === 0 && level >= 2) return null;
  const wrongs = [a - b, b, a - st[1], right + 1, right - 1].filter((w) => w !== right && w >= 0 && w <= a);
  const { options, answer, values } = sortedNumberChoices(rng, right, wrongs, level === 1 ? 3 : 4, 'liter', 0);
  const stepText = steps.length === 1 ? 'You pour jug A into jug B until B is full.' : `You do this, in order: ${steps.join(', then ')}. A pour stops when one jug is empty or full.`;
  return {
    prompt: `${stepText} How many liters are left in jug A?`,
    stem: drawJugs(caps, [a, 0], JUG_NAMES),
    options, answer, layout: 'row',
    hint: 'Each mark is one liter. B can only take as much as it has room for.',
    explanation: `After ${steps.join(', ')}, jug A has ${plural(right, 'liter')} left.`,
    meta: { kind: 'jug_steps', caps, start: [a, 0], steps, values },
  };
}

const JUG_RANGE = { 4: [2, 3], 5: [3, 4], 6: [4, 5], 7: [5, 6], 8: [6, 8], 9: [6, 9], 10: [7, 11] };

function jugFewestPuzzle(rng, level, three) {
  const [lo, hi] = JUG_RANGE[level];
  for (let t = 0; t < 200; t++) {
    let caps, start;
    if (three) {
      const c = rng.int(3, 6), b = rng.int(c + 1, 9);
      const a = rng.int(b + 1, b + c);
      caps = [a, b, c];
      start = [a, 0, 0];
    } else {
      const a = rng.int(3, level <= 5 ? 7 : 11), b = rng.int(2, a - 1);
      caps = [a, b];
      start = [0, 0];
    }
    const dist = jugBfs(start, caps, !three);
    const targets = [];
    for (let x = 1; x < caps[0]; x++) {
      if (caps.includes(x) || start.includes(x)) continue;
      const d = jugFewest(dist, x);
      if (d >= lo && d <= hi) targets.push([x, d]);
    }
    if (!targets.length) continue;
    const [x, d] = rng.pick(targets);
    const { options, answer, values } = sortedNumberChoices(rng, d, [d - 1, d + 1, d + 2, d - 2], level >= 9 ? 5 : 4, 'step');
    const rules = three ? `Jug A is full and B and C are empty. A step pours one jug into another until the first is empty or the second is full.` : 'Both jugs start empty. A step is one of: fill a jug from the tap, empty a jug out, or pour one jug into the other until the first is empty or the second is full.';
    return {
      prompt: `${rules} What is the fewest number of steps to get exactly ${plural(x, 'liter')} in one jug?`,
      stem: drawJugs(caps, start, JUG_NAMES),
      options, answer, layout: 'row',
      hint: three ? 'Write the amounts as three numbers and list every state you can reach in 1 step, then in 2 steps, and so on.' : 'Try both plans: start by filling the big jug, or start by filling the small jug. Count the steps of each.',
      explanation: `The shortest way takes ${plural(d, 'step')}. Listing every state reachable in 1 step, then 2 steps, and so on shows that no shorter way exists.`,
      meta: { kind: three ? 'jug_three' : 'jug_tap', caps, start, x, values },
    };
  }
  return null;
}

function jugCannotPuzzle(rng, level) {
  for (let t = 0; t < 200; t++) {
    const c = rng.int(2, 6), b = rng.int(c + 1, 10);
    const a = rng.int(b + 1, 12);
    if (a > b + c + 2) continue;
    const caps = [a, b, c], start = [a, 0, 0];
    const dist = jugBfs(start, caps, false);
    const seen = new Set();
    for (const key of dist.keys()) for (const v of key.split(',').map(Number)) seen.add(v);
    const candidates = [...Array(a).keys()].slice(1).filter((x) => !caps.includes(x));
    const no = candidates.filter((x) => !seen.has(x));
    // Reachable amounts that take a few steps (not the trivial ones).
    const yes = candidates.filter((x) => seen.has(x) && jugFewest(dist, x) >= 2);
    if (no.length < 1 || yes.length < 3) continue;
    const right = rng.pick(no);
    const k = level >= 9 ? 5 : 4;
    const wrongs = rng.sample(yes, Math.min(yes.length, k - 1));
    const opts = [right, ...wrongs].sort((p, q) => p - q);
    return {
      prompt: 'Jug A is full and B and C are empty. You may only pour one jug into another, until the first is empty or the second is full. Which amount can you never get in any jug?',
      stem: drawJugs(caps, start, JUG_NAMES),
      options: opts.map((v) => ({ html: numberOption(v), label: plural(v, 'liter') })),
      answer: opts.indexOf(right),
      layout: 'row',
      hint: 'List every state you can reach, step by step, until no new state appears. Note every amount you see.',
      explanation: `Every reachable state was listed, and none has ${plural(right, 'liter')} in a jug. Each other amount shows up in some state.`,
      meta: { kind: 'jug_cannot', caps, start, values: opts },
    };
  }
  return null;
}

/**
 * Water jugs. Level knobs: levels 1 to 3 follow 1 to 3 given steps with two jugs (up to 10 liters) and ask what is left;
 * levels 4 to 7 ask the fewest steps (with a tap and a drain) to measure an amount, 2 to 6 steps; levels 7 to
 * 10 add three jugs with no tap (6 to 11 steps) and "which amount can you never get" (the full search of
 * states proves it).
 */
function generateJugs(rng, level) {
  for (let t = 0; t < 200; t++) {
    let p;
    if (level <= 3) p = jugPourPuzzle(rng, level);
    else if (level <= 6) p = jugFewestPuzzle(rng, level, false);
    else {
      const k = rng.pick(level === 7 ? ['tap', 'tap', 'cannot'] : ['tap', 'three', 'three', 'cannot']);
      p = k === 'cannot' ? jugCannotPuzzle(rng, level) : jugFewestPuzzle(rng, level, k === 'three');
    }
    if (p) return p;
  }
  throw new Error('water_jugs: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 8. Who wins? Take-away games, solved by a full game-tree search
// ---------------------------------------------------------------------------------------------

/**
 * Winning positions of a game with piles. `moves(state)` lists next states; a player with no move loses
 * (normal play) or, in misère play, the player who takes the last stick loses. Returns win(state) -> bool.
 */
function gameSolver(moves, misere) {
  const memo = new Map();
  const win = (st) => {
    const key = st.join();
    if (memo.has(key)) return memo.get(key);
    const nx = moves(st);
    let w;
    if (!nx.length) w = misere; // misère: the other player took the last stick, so the player to move wins
    else w = nx.some((s) => !win(s));
    memo.set(key, w);
    return w;
  };
  return win;
}

function drawPiles(piles, names) {
  const sw = 12, gap = 6;
  const maxH = 70;
  let out = '';
  let x = 10;
  const xs = [];
  piles.forEach((n, p) => {
    const start = x;
    for (let i = 0; i < n; i++) {
      out += `<rect x="${x}" y="10" width="${sw}" height="${maxH}" rx="5" fill="${col('orange')}" stroke="${INK}" stroke-width="2"/>`;
      x += sw + gap + (i % 5 === 4 ? 6 : 0);
    }
    xs.push((start + x - gap) / 2);
    x += 30;
  });
  if (names) xs.forEach((cx, p) => (out += text(cx, maxH + 28, `${names[p]}: ${piles[p]}`, { size: 15 })));
  return svg(x - 20, maxH + (names ? 42 : 18), out, piles.map((n, p) => `${names ? `pile ${names[p]}: ` : ''}${plural(n, 'stick')}`).join(', '));
}

function singlePileMoves(S) {
  return (st) => S.filter((k) => k <= st[0]).map((k) => [st[0] - k]);
}

function nimMoves(maxTake) {
  return (st) => {
    const out = [];
    st.forEach((n, p) => {
      for (let k = 1; k <= Math.min(n, maxTake); k++) out.push(st.map((v, q) => (q === p ? v - k : v)));
    });
    return out;
  };
}

/**
 * Who wins? Level knobs: levels 1 to 3 have one pile of 3 to 9 sticks, take 1, 2 or 3, the last stick
 * wins; levels 4 and 5 do the same from up to 13 sticks; levels 6 and 7 use sets of four moves (like 1, 3,
 * 4 or 5) and sometimes the last stick loses; levels 8 to 10 use 2 or 3 piles (take any number, or up to 3, from one
 * pile). Every puzzle has exactly one winning move, found by searching the whole game.
 */
function generateTwoPlayer(rng, level) {
  for (let attempt = 0; attempt < 300; attempt++) {
    if (level <= 7) {
      // Every take-able amount is an option: 3 of them up to level 5, 4 from level 6.
      const S = level <= 5 ? [1, 2, 3] : rng.pick([[1, 2, 3, 4], [1, 3, 4, 5], [1, 2, 4, 5], [1, 2, 3, 5], [2, 3, 4, 5], [1, 2, 4, 6]]);
      const misere = level >= 6 && S.includes(1) && rng.chance(0.4);
      const maxN = [6, 7, 9, 10, 13, 15, 20][level - 1];
      const n = rng.int(level === 1 ? 3 : 4, maxN);
      const win = gameSolver(singlePileMoves(S), misere);
      const legal = S.filter((k) => k <= n);
      if (legal.length < S.length) continue;
      const good = legal.filter((k) => !win([n - k]));
      if (good.length !== 1) continue;
      const right = good[0];
      const opts = legal.slice().sort((a, b) => a - b);
      const losing = [...Array(n).keys()].filter((m) => !win([m]));
      const ruleTake = S.length === 2 ? `${S[0]} or ${S[1]}` : `${S.slice(0, -1).join(', ')} or ${S[S.length - 1]}`;
      const end = misere ? 'Whoever takes the last stick loses.' : 'Whoever takes the last stick wins.';
      const leave = n - right;
      return {
        prompt: level <= 3 ? `Two players take turns. On your turn, take ${ruleTake} sticks. ${end} You go first. How many do you take to be sure to win?` : `Two players take turns. On a turn you take ${ruleTake} sticks${S.includes(1) ? '' : ' (if you cannot, you lose)'}. ${end} You go first. How many do you take so that you can always win?`,
        stem: drawPiles([n]),
        options: opts.map((k) => ({ html: numberOption(k), label: `Take ${k}` })),
        answer: opts.indexOf(right),
        layout: 'row',
        hint: level <= 3 ? 'Think about what is left for your friend. Which number of sticks is bad for the player whose turn it is?' : 'Work up from small piles: mark each number of sticks as a win or a loss for the player whose turn it is.',
        explanation: `Take ${right} and leave ${plural(leave, 'stick')}. ${leave === 0 ? 'You took the last stick.' : `From ${leave}, whatever your friend does, you can always answer so you win. Losing numbers to leave are ${losing.slice(0, 6).join(', ')}${losing.length > 6 ? ', ...' : ''}.`} Any other move lets your friend win.`,
        meta: { kind: 'take_one', S, misere, piles: [n], values: opts },
      };
    }
    // Several piles: take from one pile.
    const nPiles = level === 8 ? 2 : 3;
    const maxTake = level === 10 && rng.chance(0.5) ? 3 : Infinity;
    const piles = [...Array(nPiles)].map(() => rng.int(1, level === 8 ? 7 : 6));
    const misere = level >= 9 && rng.chance(0.3);
    const moves = nimMoves(maxTake);
    const win = gameSolver(moves, misere);
    const all = [];
    piles.forEach((n, p) => {
      for (let k = 1; k <= Math.min(n, maxTake); k++) all.push({ p, k, st: piles.map((v, q) => (q === p ? v - k : v)) });
    });
    const good = all.filter((m) => !win(m.st));
    if (good.length !== 1 || all.length < 4) continue;
    const right = good[0];
    // Wrong moves: the same pile with a different amount, and moves on other piles.
    const wrong = rng.shuffle(all.filter((m) => m !== right)).sort((a, b) => (a.p === right.p ? 0 : 1) - (b.p === right.p ? 0 : 1));
    const k = level >= 9 ? 5 : 4;
    const chosen = [right, ...wrong.slice(0, Math.min(k - 1, 2)), ...rng.shuffle(wrong.slice(2)).slice(0, k - 3)].slice(0, k);
    const names = JUG_NAMES;
    const moveText = (m) => `${m.k} from ${names[m.p]}`;
    const opts = chosen.slice().sort((a, b) => a.p - b.p || a.k - b.k);
    const take = maxTake === 3 ? '1, 2 or 3 sticks from one pile' : 'any number of sticks (at least 1) from one pile';
    const end = misere ? 'Whoever takes the last stick loses.' : 'Whoever takes the last stick wins.';
    return {
      prompt: `Two players take turns. On a turn you take ${take}. ${end} You go first. Which move lets you always win?`,
      stem: drawPiles(piles, names),
      options: opts.map((m) => ({ html: wordOption(moveText(m)), label: `Take ${moveText(m)}` })),
      answer: opts.indexOf(right),
      layout: 'row',
      hint: 'Leave your friend a position where every move they make lets you answer with a winning move. Pairs of equal piles are a good start.',
      explanation: `Taking ${moveText(right)} leaves ${right.st.join(', ')}, a losing position for the player to move: a search of every possible game shows you can always answer. Every other move leaves a position your friend can win.`,
      meta: { kind: 'piles', maxTake: maxTake === Infinity ? 0 : maxTake, misere, piles, values: opts.map((m) => [m.p, m.k]) },
    };
  }
  throw new Error('two_player: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 9. Towers (Tower of Hanoi)
// ---------------------------------------------------------------------------------------------

const PEGS = ['A', 'B', 'C'];

/** Stacks (bottom to top, disc 0 is the smallest) from a list giving the peg of each disc. */
function pegStacks(pegOf) {
  const st = [[], [], []];
  for (let d = pegOf.length - 1; d >= 0; d--) st[pegOf[d]].push(d);
  return st;
}

/** Legal moves from a state: [from, to, nextState]. */
function hanoiMoves(pegOf) {
  const st = pegStacks(pegOf);
  const out = [];
  for (let a = 0; a < 3; a++) {
    if (!st[a].length) continue;
    const d = st[a][st[a].length - 1];
    for (let b = 0; b < 3; b++) {
      if (a === b) continue;
      const top = st[b][st[b].length - 1];
      if (top != null && top < d) continue;
      out.push([a, b, pegOf.map((p, i) => (i === d ? b : p))]);
    }
  }
  return out;
}

const hanoiCache = new Map();
/** Fewest moves from every state of n discs to "all on peg C" (breadth-first search from the goal). */
function hanoiDist(n) {
  if (hanoiCache.has(n)) return hanoiCache.get(n);
  const goal = new Array(n).fill(2);
  const dist = new Map([[goal.join(''), 0]]);
  const q = [goal];
  for (let h = 0; h < q.length; h++) {
    const d = dist.get(q[h].join(''));
    for (const [, , nx] of hanoiMoves(q[h])) if (!dist.has(nx.join(''))) (dist.set(nx.join(''), d + 1), q.push(nx));
  }
  hanoiCache.set(n, dist);
  return dist;
}

/** Draw pegs with stacks (bottom to top lists of disc sizes, 0 smallest), n discs in all. */
function drawTowers(stacks, n, { w = 300, labels = true, goal = true } = {}) {
  const pegGap = w / 3;
  const dh = n <= 3 ? 20 : n <= 4 ? 17 : 14;
  const H = (n + 1) * dh + 24 + (labels ? 22 : 0);
  const base = (n + 1) * dh + 16;
  const maxW = pegGap - 10, minW = Math.max(22, maxW * 0.32);
  let out = rect(4, base, w - 8, 7, { fill: SUB, stroke: 'none', rx: 3 });
  for (let p = 0; p < 3; p++) {
    const cx = pegGap * p + pegGap / 2;
    out += rect(cx - 3.5, base - (n + 0.6) * dh, 7, (n + 0.6) * dh, { fill: SUB, stroke: 'none', rx: 3 });
    stacks[p].forEach((d, i) => {
      const dw = n === 1 ? maxW * 0.6 : minW + ((maxW - minW) * d) / (n - 1);
      out += rect(cx - dw / 2, base - (i + 1) * dh, dw, dh - 2, { fill: col(TOKEN_COLORS[d % 6]), stroke: INK, sw: 2, rx: 6 });
    });
    if (labels) out += text(cx, base + 22, PEGS[p] + (goal && p === 2 ? ' (goal)' : ''), { size: 15, color: goal && p === 2 ? ACCENT : INK });
  }
  const desc = stacks.map((s, p) => `peg ${PEGS[p]}: ${s.length ? s.map((d) => `disc ${d + 1}`).join(', ') : 'empty'}`).join('; ');
  return svg(w, H, out, `Pegs and discs, bottom to top, disc 1 the smallest. ${desc}`);
}

function towersLegalPuzzle(rng, level) {
  const n = level === 1 ? 2 : 3;
  const k = level === 1 ? 3 : 4;
  const key = (s) => s.map((p) => p.join('.')).join('|');
  for (let t = 0; t < 100; t++) {
    const right = pegStacks([...Array(n)].map(() => rng.int(0, 2)));
    const seen = new Set([key(right)]);
    const wrongs = [];
    for (let u = 0; u < 200 && wrongs.length < k - 1; u++) {
      // Put the discs on the pegs in random order: some bigger disc ends on a smaller one.
      const st = [[], [], []];
      for (const d of rng.shuffle([...Array(n).keys()])) st[rng.int(0, 2)].push(d);
      const ok = st.every((s) => s.every((d, i) => i === 0 || s[i - 1] > d));
      if (ok || seen.has(key(st))) continue;
      seen.add(key(st));
      wrongs.push(st);
    }
    if (wrongs.length < k - 1) continue;
    const { options, answer, values } = finish(rng, [right, ...wrongs].map((st, i) => ({ html: drawTowers(st, n, { w: 150, labels: false }), label: st.map((s, p) => `peg ${PEGS[p]}: ${s.length ? s.map((d) => d + 1).join(', ') : 'empty'}`).join('; '), value: st, correct: i === 0 })));
    return {
      prompt: 'A bigger disc may never sit on a smaller disc. Which picture follows the rule?',
      stem: '',
      options, answer, layout: 'grid',
      hint: 'On each peg, the discs must get smaller going up.',
      explanation: 'In this picture every disc sits on a bigger disc or on the ground. Each other picture has a bigger disc on a smaller one.',
      meta: { kind: 'towers_legal', n, values },
    };
  }
  return null;
}

const HANOI = {
  2: [2, [1, 3]], 3: [3, [2, 4]], 4: [3, [3, 5]], 5: [3, [4, 7]], 6: [4, [5, 9]], 7: [4, [7, 12]], 8: [4, [9, 15]], 9: [5, [12, 22]], 10: [5, [16, 31]],
};

function towersFewestPuzzle(rng, level, next) {
  const [n, [lo, hi]] = HANOI[level];
  const dist = hanoiDist(n);
  const nn = level === 6 && rng.chance(0.4) ? 3 : n;
  const D = nn === n ? dist : hanoiDist(nn);
  const pool = [...D.entries()].filter(([, d]) => d >= (nn === n ? lo : 4) && d <= (nn === n ? hi : 7));
  for (let t = 0; t < 50; t++) {
    const [key, d] = rng.pick(pool);
    const pegOf = key.split('').map(Number);
    const stacks = pegStacks(pegOf);
    if (next) {
      const moves = hanoiMoves(pegOf);
      const good = moves.filter(([, , nx]) => D.get(nx.join('')) === d - 1);
      // Options: every move of a top disc, including ones that break the rule (a usual slip), at least 4.
      const tops = [0, 1, 2].filter((a) => stacks[a].length);
      const opts = tops.flatMap((a) => [0, 1, 2].filter((b) => b !== a).map((b) => [a, b]));
      if (good.length !== 1 || opts.length < 4) continue;
      const right = opts.findIndex(([a, b]) => a === good[0][0] && b === good[0][1]);
      return {
        prompt: `Move all the discs to peg C. Move one top disc at a time, and never put a bigger disc on a smaller one. What is the first move of the shortest way?`,
        stem: drawTowers(stacks, nn),
        options: opts.map(([a, b]) => ({ html: wordOption(`${PEGS[a]} to ${PEGS[b]}`), label: `Move the top disc from ${PEGS[a]} to ${PEGS[b]}` })),
        answer: right,
        layout: 'row',
        hint: 'The biggest disc that is not yet on C has to get there. What must happen to the discs above it first?',
        explanation: `${PEGS[opts[right][0]]} to ${PEGS[opts[right][1]]} starts the shortest way, which takes ${plural(d, 'move')} in all. Each other move either puts a bigger disc on a smaller one or makes the way longer.`,
        meta: { kind: 'towers_next', n: nn, pegOf, values: opts },
      };
    }
    const { options, answer, values } = sortedNumberChoices(rng, d, [d - 1, d + 1, d + 2, 2 ** nn - 1, d - 2], level >= 8 ? 5 : 4, 'move');
    return {
      prompt: level <= 3 ? 'Move all the discs to peg C, one top disc at a time. A bigger disc may never sit on a smaller one. What is the fewest number of moves?' : 'Move all the discs to peg C. Move one top disc at a time, and never put a bigger disc on a smaller one. What is the fewest number of moves?',
      stem: drawTowers(stacks, nn),
      options, answer, layout: 'row',
      hint: 'Think about the biggest disc that is not on C yet: everything above it must first go to the third peg.',
      explanation: `The shortest way takes ${plural(d, 'move')}; a search of every position confirms there is no shorter one.`,
      meta: { kind: 'towers_fewest', n: nn, pegOf, values },
    };
  }
  return null;
}

/**
 * Towers. Level knobs: level 1 asks which picture of 2 discs follows the rule (no bigger disc on a smaller
 * one), level 2 the same with 3 discs or the fewest moves for 2 discs; levels 3 to 5 ask the fewest moves to
 * bring 3 discs to peg C from a given position (2 to 7 moves); levels 6 to 10 grow to 4 and 5 discs (up to 31
 * moves) and also ask for the first move of the shortest way.
 */
function generateTowers(rng, level) {
  for (let t = 0; t < 30; t++) {
    let p;
    if (level === 1 || (level === 2 && rng.chance(0.5))) p = towersLegalPuzzle(rng, level);
    else p = towersFewestPuzzle(rng, level, level >= 5 && rng.chance(0.4));
    if (p) return p;
  }
  throw new Error('towers: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 10. Parking lot: sliding cars (Rush Hour style), solved by breadth-first search
// ---------------------------------------------------------------------------------------------

/** Cars: { x, y, len, h } (h: horizontal). Car 0 is the red car, horizontal, in the exit row. */
function carCells(c, pos) {
  const out = [];
  for (let i = 0; i < c.len; i++) out.push(c.h ? [pos + i, c.y] : [c.x, pos + i]);
  return out;
}

/**
 * Every position the cars can reach from the given one (moves can be undone, so this is one connected set),
 * with the fewest moves left to get the red car to the exit from each, by breadth-first search from all goal
 * positions. Returns null when the set is too big, or { states, toGoal, adj } (toGoal -1: no way out).
 */
function parkingSpace(n, cars, limit = 8000) {
  const k = cars.length;
  const pow = new Array(k);
  for (let i = k - 1, m = 1; i >= 0; i--, m *= n) pow[i] = m;
  const start = cars.reduce((a, c) => a * n + (c.h ? c.x : c.y), 0);
  const grid = new Int8Array(n * n);
  const pos = new Int8Array(k);
  const index = new Map([[start, 0]]);
  const states = [start];
  const adjCar = [], adjTo = [];
  for (let h = 0; h < states.length; h++) {
    if (states.length > limit) return null;
    const e = states[h];
    let rest = e;
    for (let i = k - 1; i >= 0; i--) (pos[i] = rest % n), (rest = Math.floor(rest / n));
    grid.fill(-1);
    for (let i = 0; i < k; i++) {
      const c = cars[i];
      for (let j = 0; j < c.len; j++) grid[c.h ? c.y * n + pos[i] + j : (pos[i] + j) * n + c.x] = i;
    }
    const lc = [], lt = [];
    for (let i = 0; i < k; i++) {
      const c = cars[i], p = pos[i];
      for (let dir = -1; dir <= 1; dir += 2) {
        for (let s = 1; ; s++) {
          const np = p + dir * s;
          if (np < 0 || np + c.len > n) break;
          const edge = dir < 0 ? np : np + c.len - 1;
          if (grid[c.h ? c.y * n + edge : edge * n + c.x] !== -1) break;
          const q = e + (np - p) * pow[i];
          let j = index.get(q);
          if (j === undefined) (j = states.length), index.set(q, j), states.push(q);
          lc.push(i);
          lt.push(j);
        }
      }
    }
    adjCar.push(lc);
    adjTo.push(lt);
  }
  const toGoal = new Int32Array(states.length).fill(-1);
  const q = [];
  const redGoal = (n - 2) * pow[0];
  states.forEach((e, i) => Math.floor(e / pow[0]) * pow[0] === redGoal && ((toGoal[i] = 0), q.push(i)));
  for (let h = 0; h < q.length; h++) {
    for (const j of adjTo[q[h]]) if (toGoal[j] < 0) (toGoal[j] = toGoal[q[h]] + 1), q.push(j);
  }
  const decode = (e) => {
    const out = new Array(k);
    for (let i = k - 1; i >= 0; i--) (out[i] = e % n), (e = Math.floor(e / n));
    return out;
  };
  return { states, toGoal, adjCar, adjTo, decode };
}

/** The cars whose move starts a shortest way out from state s. */
function firstMovers(space, s) {
  const d = space.toGoal[s];
  const out = new Set();
  space.adjTo[s].forEach((j, m) => space.toGoal[j] === d - 1 && out.add(space.adjCar[s][m]));
  return [...out];
}

/**
 * Random cars on an n by n board. The red car sits at the left of its row; the first cars placed stand
 * across its way out (that is what makes a puzzle), the rest go anywhere.
 */
function randomLot(rng, n, count, trucks) {
  const row = n <= 4 ? 1 : 2;
  const grid = new Int8Array(n * n).fill(0);
  const red = { x: 0, y: row, len: 2, h: true };
  const cars = [red];
  carCells(red, red.x).forEach(([x, y]) => (grid[y * n + x] = 1));
  const blockers = Math.min(count, rng.int(1, n <= 4 ? 1 : n - 3));
  const blockCols = rng.sample([...Array(n - 2).keys()].map((x) => x + 2), blockers);
  for (let t = 0; t < 300 && cars.length < count + 1; t++) {
    const len = trucks && rng.chance(0.3) ? 3 : 2;
    let c;
    if (cars.length <= blockers) {
      // A vertical car across the exit row.
      const x = blockCols[cars.length - 1];
      c = { x, y: rng.int(Math.max(0, row - len + 1), Math.min(row, n - len)), len, h: false };
    } else {
      const h = rng.chance(0.45);
      c = h ? { x: rng.int(0, n - len), y: rng.int(0, n - 1), len, h } : { x: rng.int(0, n - 1), y: rng.int(0, n - len), len, h };
      if (h && c.y === row) continue; // a horizontal car in the exit row would block it for good
    }
    const cells = carCells(c, c.h ? c.x : c.y);
    if (cells.some(([x, y]) => grid[y * n + x])) continue;
    cells.forEach(([x, y]) => (grid[y * n + x] = 1));
    cars.push(c);
  }
  return cars.length === count + 1 ? { cars, row } : null;
}

const LOT = [
  // [board size, other cars, trucks, fewest moves range]; levels 8 to 10 start from LOT_HARD layouts.
  [4, [2, 2], false, [2, 2]],
  [4, [2, 3], false, [2, 3]],
  [5, [3, 4], false, [3, 4]],
  [5, [4, 5], false, [3, 5]],
  [5, [5, 6], true, [4, 6]],
  [6, [6, 8], true, [4, 6]],
  [6, [6, 8], true, [5, 7]],
  [6, null, true, [7, 10]],
  [6, null, true, [9, 12]],
  [6, null, true, [11, 16]],
];

/**
 * 6 by 6 layouts with a deep set of positions (some 13 or more moves from the exit), found by the same random
 * search offline, because random boards that deep are rare (about 1 in 50) and slow to find. Each car is 4
 * characters: h or v (across or up and down), length, column, row; the red car comes first. A puzzle takes one
 * layout, maybe mirrors it top to bottom, and starts from a random reachable position of the wanted difficulty.
 */
const LOT_HARD = [
  "h202v250v204v341v223h320h225v221v210h244v332h203", "h202v240v250v221h310v224v203h244v332",
  "h222v230v224h210h335v211h334h313v252h240h241", "h212v251h244h245v341v214h225h224h223h203",
  "h212v233v224v341h235h221v200h205v251v302h244", "h202v330v242v320v213v203h215h241v244h223h240",
  "h212v220v351v231v244h330v201v213h233h315v210v223", "h212v243v253v232h331v220v202v213h224v210",
  "h212v353h213v233h330v243h201v302v231h235h205v220", "h202v244v251v321h204h220v353h233v200h315h224",
  "h202v224v340v250h310v352h234h245v221", "h202v221v241h314v250v352h320v210v232h335",
  "h202v232v353h240h315v251v321h220v242v200v244h231", "h212v351h244h233v224v234h245h213v231",
  "h202v242v200v321v252h331v244h315h230h210", "h202v242v322v232v353h231h305v203h220v200h211v234",
  "h202v231v222v242v240h235h324v251v213h211h305v200", "h202v240v231v221v210v323h220h234h233",
  "h232v250v333v322v352h245h310v204v211v240v201v214", "h212v241v232v220h304h240h325h234h205v253h303v300",
  "h202v242v251v332v222v220h214v203v353", "h202v231v222v243v220h325h241v200v254h314v252h240",
  "h202v322v232v242v234v251v253h231v210", "h202v342v221v203h300h224v250h315h213h230v252",
  "h202v331v241v221h335v210v250v252v214v303h320v224", "h202v222v342v232v220v352v204h224v250h235",
  "h202v242v252v230v333v254v244v203v320h240h213h205", "h202v222v241v332v224v243h205h221v210",
  "h222v233v341h315v310h203v220v204h244", "h222v234v341v252h210h244v213v211h221h223h215",
  "h202v320v231v242h240h324v252v254h205h241h325v213", "h212v230v340v220h234v232h200v213v202v224",
  "h202v222v250v332h211v224v340h244h310", "h202v242v222v200h210v313h324h230v231v350",
  "h212v253v243v220h305h204h331h224v202v232h200h335", "h202v322v242v231h230v233v244h205h225v210",
  "h202v221v240h224h300v232v342v203h325v230", "h212v341v252h313h244v234h210v224h311h230v250",
  "h202v221v240v252v242v200h220v223v250", "h202v230v340v221v204v250h323v252h300h215h334h245",
  "h202v230v222v252v342h210v200h325h304v240", "h212v350v240h200v223h334h220v232h245v313",
  "h212v243v330h225h224v241h240h245v220v214", "h212v223v330v202h225h333h300h205v251v244v254",
  "h232v333v351v323v200v240v221h210h245v202", "h212v220h240v230v241v204v351h323v234h203v201",
  "h202v230v240h203v223h210h333v221v200", "h202v340h225v322v214v232h210h234v230",
  "h232v251v230v221v343v312v253v302v210h223h240", "h212v340v223v232h220h200h215h244v350h245h311v234",
  "h202v233v221v252h244v340h225h245h310v223v250", "h202v232v241v222h314h245h215v200v230h211v243h240",
  "h202v222v350h244v240h243v313h245h300h224v203", "h202v241v254v233v210h315v321v244h243v231v251",
  "h202v230v250v233v321v242h225v204h300v252h203h245", "h202v340v221h324h300v352h225v330v250v203",
  "h202v231v253v222h240h335v313h241h220v243v210h224", "h202v331v254h301h210v222h243v313h230h224v241",
  "h202v233h245h225v320h304v352h330v242", "h202v244v233v353v321v231h241v204v242h315",
  "h202v320v342h213v251v234v210v253v232h231", "h212v242v230v223h240h234v220v251v232v254",
  "h212v220h330v243v241h224h201v231v202", "h212v252v220h240v242h205h313h201v203v224v330h234",
];

function hardLot(rng) {
  const code = rng.pick(LOT_HARD);
  const flip = rng.chance(0.5);
  const cars = [];
  for (let i = 0; i < code.length; i += 4) {
    const h = code[i] === 'h', len = +code[i + 1], x = +code[i + 2], y = +code[i + 3];
    cars.push({ x, y: flip ? (h ? 5 - y : 6 - len - y) : y, len, h });
  }
  return { cars, row: cars[0].y };
}

const CAR_COLORS = ['blue', 'yellow', 'green', 'purple', 'orange'];

function drawLot(n, cars, row) {
  const cs = n <= 4 ? 58 : n === 5 ? 50 : 44;
  const m = 10;
  const W = n * cs + 2 * m + 30, H = n * cs + 2 * m;
  let out = rect(m, m, n * cs, n * cs, { fill: CELL, stroke: INK, sw: 3, rx: 6 });
  for (let i = 1; i < n; i++) out += line(m + i * cs, m, m + i * cs, m + n * cs, { color: LINE, sw: 1 }) + line(m, m + i * cs, m + n * cs, m + i * cs, { color: LINE, sw: 1 });
  // The exit: a gap in the right wall at the red car's row.
  out += line(m + n * cs, m + row * cs + 3, m + n * cs, m + (row + 1) * cs - 3, { color: CELL, sw: 5 });
  out += arrow(m + n * cs + 4, m + row * cs + cs / 2, m + n * cs + 26, m + row * cs + cs / 2, { color: ACCENT });
  cars.forEach((c, i) => {
    const x = m + c.x * cs + 4, y = m + c.y * cs + 4;
    const w = (c.h ? c.len : 1) * cs - 8, h = (c.h ? 1 : c.len) * cs - 8;
    out += rect(x, y, w, h, { fill: col(c.color), stroke: INK, sw: 2.5, rx: 10 });
    if (c.label) out += `<circle cx="${r1(x + w / 2)}" cy="${r1(y + h / 2)}" r="${r1(cs * 0.24)}" fill="${CELL}" stroke="${INK}" stroke-width="1.5"/>` + text(x + w / 2, y + h / 2 + 1, c.label, { size: cs * 0.3 });
  });
  const desc = cars.map((c) => `${c.name} ${c.h ? 'across' : 'up and down'} at column ${c.x + 1}, row ${c.y + 1}`).join('; ');
  return svg(W, H, out, `A ${n} by ${n} parking lot with the exit on the right of row ${row + 1}. ${desc}`);
}

function carIcon(c) {
  const out = rect(6, 16, 60, 32, { fill: col(c.color), stroke: INK, sw: 2.5, rx: 9 }) + (c.label ? `<circle cx="36" cy="32" r="11" fill="${CELL}" stroke="${INK}" stroke-width="1.5"/>` + text(36, 33, c.label, { size: 14 }) : '');
  return { html: svg(72, 64, out, c.name), label: c.name };
}

/**
 * Parking lot. Level knobs (see LOT): board size (4 by 4 up to 6 by 6), the number of other cars (2 to 12,
 * trucks of length 3 from level 5) and the range of the fewest moves (2 at level 1, up to 16 at level 10).
 * Levels 1 to 4 ask which car has to move first (exactly one car starts every shortest way; the red car is
 * one of the wrong options); levels 3 to 10 ask the fewest number of moves (at least 4), where sliding one
 * car any distance is one move.
 */
function generateParking(rng, level) {
  const [n, carRange, trucks, [lo, hi]] = LOT[level - 1];
  const [cLo, cHi] = carRange || [];
  const q = level <= 2 ? 'first' : level <= 4 ? rng.pick(['first', 'fewest']) : 'fewest';
  let best = null;
  for (let attempt = 0; attempt < 300 && !best; attempt++) {
    const lot = cLo == null ? hardLot(rng) : randomLot(rng, n, rng.int(cLo, cHi), trucks);
    if (!lot) continue;
    const space = parkingSpace(n, lot.cars, cLo == null ? 8000 : 4000);
    if (!space) continue;
    // Start from a position of the wanted difficulty: any reachable position can be the puzzle.
    let cands = [];
    // A number question needs at least 4 moves, so the answer can take any place among 4 sorted options.
    const low = q === 'fewest' ? Math.max(lo, 4) : lo;
    space.toGoal.forEach((d, i) => d >= low && d <= hi && cands.push(i));
    if (q === 'first' && lot.cars.length < (level <= 2 ? 3 : 4)) continue;
    if (q === 'first') cands = cands.filter((i) => {
      const f = firstMovers(space, i);
      return f.length === 1 && f[0] !== 0;
    });
    if (!cands.length) continue;
    // Prefer the hardest positions in range.
    const top = Math.max(...cands.map((i) => space.toGoal[i]));
    const pick = rng.pick(cLo == null ? cands : cands.filter((i) => space.toGoal[i] >= top - 1));
    const pos = space.decode(space.states[pick]);
    const cars = lot.cars.map((c, i) => (c.h ? { ...c, x: pos[i] } : { ...c, y: pos[i] }));
    best = { cars, row: lot.row, res: { D: space.toGoal[pick], firstCars: firstMovers(space, pick) } };
  }
  if (!best) throw new Error('sliding_cars: no puzzle found');
  const { cars, row, res } = best;
  const labeled = cars.length > CAR_COLORS.length + 1;
  cars[0].color = 'red';
  cars[0].name = 'the red car';
  const colorOrder = rng.shuffle(CAR_COLORS);
  for (let i = 1; i < cars.length; i++) {
    cars[i].color = colorOrder[(i - 1) % CAR_COLORS.length];
    cars[i].label = labeled ? LETTERS[i - 1] : '';
    cars[i].name = labeled ? `car ${cars[i].label}` : `the ${cars[i].color} ${cars[i].len === 3 ? 'truck' : 'car'}`;
  }
  const stem = drawLot(n, cars, row);
  const meta = { kind: 'parking', question: q, n, cars: cars.map((c) => ({ x: c.x, y: c.y, len: c.len, h: c.h })) };
  const rule = 'Cars slide only forward or backward along their length.';
  if (q === 'first') {
    const right = res.firstCars[0];
    // Wrong options: other cars, and the red car itself (moving it first is the usual slip).
    const others = rng.shuffle([...Array(cars.length).keys()].filter((i) => i !== right));
    const chosen = [right, ...others.slice(0, (level <= 2 ? 3 : 4) - 1)];
    const { options, answer, values } = finish(rng, chosen.map((i) => ({ ...carIcon(cars[i]), value: i, correct: i === right })));
    return {
      prompt: level <= 2 ? `${rule} The red car wants to drive out at the arrow. Which car must move first?` : `${rule} To get the red car out at the arrow in the fewest moves, which car moves first?`,
      stem, options, answer, layout: 'row',
      hint: 'Look at what stands between the red car and the arrow. Can it move out of the way right now?',
      explanation: `The shortest way takes ${plural(res.D, 'move')}, the red car's drive out included, and it starts by moving ${cars[right].name}.`,
      meta: { ...meta, values },
    };
  }
  const { options, answer, values } = sortedNumberChoices(rng, res.D, [res.D - 1, res.D + 1, res.D + 2, res.D - 2], level >= 8 ? 5 : 4, 'move');
  return {
    prompt: `${rule} Sliding one car any distance is one move, and the red car's drive out to the arrow counts too. What is the fewest number of moves to get the red car out?`,
    stem, options, answer, layout: 'row',
    hint: 'Start from the cars in the red car\'s way. For each one, ask what must move so it can get out of the way.',
    explanation: `The red car gets out in ${plural(res.D, 'move')}. A search of every position the cars can reach shows no shorter way.`,
    meta: { ...meta, values },
  };
}
export default withHiddenModels([{ id: 'layer_order', name: 'Layers', family: 'computing', generate: generateLayers },{ id: 'before_after', name: 'Before and after', family: 'computing', generate: generateBeforeAfter },{ id: 'stacks', name: 'Stacks', family: 'computing', generate: generateStacks },{ id: 'sorting_machine', name: 'Sorting machines', family: 'computing', generate: generateSorting },{ id: 'decision_tree', name: 'Sorting trees', family: 'computing', generate: generateDecisionTree },{ id: 'search_tree', name: 'Guess the number', family: 'computing', generate: generateSearch },{ id: 'water_jugs', name: 'Water jugs', family: 'computing', generate: generateJugs },{ id: 'two_player', name: 'Who wins?', family: 'computing', generate: generateTwoPlayer },{ id: 'towers', name: 'Towers', family: 'computing', generate: generateTowers },{ id: 'sliding_cars', name: 'Parking lot', family: 'computing', generate: generateParking }]);

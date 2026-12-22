// Shapes in space, part 2: overlay, fold and cut, same cube, block buildings, turned blocks,
// missing piece and fill the shape. Every generator keeps a small model of its picture (segments,
// cells, cube faces, blocks, pieces) in `meta`, and builds each wrong option from a typical mistake.
// The tests re-solve every puzzle from `meta` with their own solvers and prove one option is right.
import { svg, col, shape, text, numberOption, plural, COLORS, INK, SUB, PAPER, PAPER_LINE, HOLE, CELL, LINE, ACCENT } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';
import { numberDistractors } from '../core/choices.js';

const FAMILY = 'shapes';
const LETTERS = 'ABCDEF';
const r1 = (n) => Math.round(n * 10) / 10;
const byLevel = (arr, level) => arr[Math.min(arr.length, Math.max(1, level)) - 1];
const pale = (name) => `var(--pz-${name}-pale)`;

/**
 * Shuffle the options and build the puzzle object.
 * items: [{ html, desc, correct, meta }]; explain(letter) returns the explanation text.
 */
function finish(rng, { prompt, stem, items, hint, explain, layout = 'grid', meta = {} }) {
  const opts = rng.shuffle(items);
  const answer = opts.findIndex((o) => o.correct);
  return {
    prompt,
    stem,
    options: opts.map((o) => ({ html: o.html, label: o.desc })),
    answer,
    hint,
    explanation: explain(LETTERS[answer]),
    layout,
    meta: { ...meta, options: opts.map((o) => o.meta) },
  };
}

/**
 * Pick up to k items from candidates in priority groups, skipping ones `same` says repeat an accepted
 * one, and ones `ok` rejects (checked last, so a costly check runs only on candidates that could be picked).
 */
function pickDistinct(rng, groups, k, accepted, same, ok = () => true) {
  const out = [];
  for (const group of groups) {
    for (const c of rng.shuffle(group)) {
      if (out.length >= k) return out;
      if (!c) continue;
      if ([...accepted, ...out].some((o) => same(o, c))) continue;
      if (!ok(c)) continue;
      out.push(c);
    }
  }
  return out;
}

/** Join phrases as "a, b or c". */
function listOr(ws) {
  if (ws.length <= 1) return ws.join('');
  return `${ws.slice(0, -1).join(', ')} or ${ws[ws.length - 1]}`;
}

/** Distinct "why" words of the wrong options, in a fixed order, for the explanation. */
function whyList(wrong, order) {
  const seen = order.filter(([why]) => wrong.some((w) => w.why === why)).map(([, words]) => words);
  return listOr(seen);
}

/** Number options: the answer and distinct wrong values from `cands` ({ v, why }), sorted small to large. */
function numberItems(rng, answer, cands, k) {
  const vals = numberDistractors(rng, answer, cands.map((c) => c.v), k, { min: 0 });
  const wrong = vals.map((v) => ({ v, why: (cands.find((c) => c.v === v) || {}).why || 'off' }));
  return [{ v: answer, correct: true }, ...wrong].sort((a, b) => a.v - b.v);
}

// ---------------------------------------------------------------------------------------------
// Polyomino helpers. A cell is [x, y] or [x, y, extra]; y grows downward (screen coordinates).

const N4 = [[1, 0], [-1, 0], [0, 1], [0, -1]];
function norm(cs) {
  let mx = Infinity, my = Infinity;
  for (const c of cs) { if (c[0] < mx) mx = c[0]; if (c[1] < my) my = c[1]; }
  return cs.map((c) => { const d = c.slice(); d[0] -= mx; d[1] -= my; return d; }).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
}
const keyOf = (cs) => norm(cs).map((c) => c.join(',')).join(';');
const rot = (cs) => cs.map(([x, y, ...r]) => [-y, x, ...r]);
const rotN = (cs, n) => { let o = cs; for (let i = 0; i < ((n % 4) + 4) % 4; i++) o = rot(o); return norm(o); };
const flipX = (cs) => cs.map(([x, y, ...r]) => [-x, y, ...r]);
const rotKeys = (cs) => new Set([0, 1, 2, 3].map((n) => keyOf(rotN(cs, n))));
const allKeys = (cs) => new Set([...rotKeys(cs), ...rotKeys(flipX(cs))]);
const FREE_KEYS = new Map();
/** One key shared by all turns and flips of a shape (memoized: tiling calls it often). */
const freeKey = (cs) => {
  const k = keyOf(cs);
  if (!FREE_KEYS.has(k)) FREE_KEYS.set(k, [...allKeys(cs)].sort()[0]);
  return FREE_KEYS.get(k);
};
const has = (cs, x, y) => cs.some((c) => c[0] === x && c[1] === y);
const bbox = (cs) => {
  const n = norm(cs);
  return [Math.max(...n.map((c) => c[0])) + 1, Math.max(...n.map((c) => c[1])) + 1];
};
function connected(cs) {
  if (!cs.length) return false;
  const seen = new Set([`${cs[0][0]},${cs[0][1]}`]);
  const stack = [cs[0]];
  while (stack.length) {
    const [x, y] = stack.pop();
    for (const [dx, dy] of N4) {
      const k = `${x + dx},${y + dy}`;
      if (!seen.has(k) && has(cs, x + dx, y + dy)) { seen.add(k); stack.push([x + dx, y + dy]); }
    }
  }
  return seen.size === cs.length;
}
/** A random connected shape of n cells that fits a maxW x maxH box. */
function randomPoly(rng, n, maxW = 4, maxH = maxW) {
  for (let t = 0; t < 200; t++) {
    const cs = [[0, 0]];
    let guard = 0;
    while (cs.length < n && guard++ < 400) {
      const [x, y] = rng.pick(cs);
      const [dx, dy] = rng.pick(N4);
      if (has(cs, x + dx, y + dy)) continue;
      const [w, h] = bbox([...cs, [x + dx, y + dy]]);
      if (w > maxW || h > maxH) continue;
      cs.push([x + dx, y + dy]);
    }
    if (cs.length === n) return norm(cs);
  }
  throw new Error('randomPoly failed');
}
/** All free polyominoes of n cells (turns and flips count as the same piece). */
const POLY_CACHE = new Map();
function polyominoes(n) {
  if (POLY_CACHE.has(n)) return POLY_CACHE.get(n);
  let shapes = [[[0, 0]]];
  for (let m = 2; m <= n; m++) {
    const next = new Map();
    for (const s of shapes) for (const [x, y] of s) for (const [dx, dy] of N4) {
      if (has(s, x + dx, y + dy)) continue;
      const t = norm([...s, [x + dx, y + dy]]);
      const fk = freeKey(t);
      if (!next.has(fk)) next.set(fk, t);
    }
    shapes = [...next.values()];
  }
  POLY_CACHE.set(n, shapes);
  return shapes;
}

/** Turn icon: a circular arrow (cw = clockwise). */
function turnIcon(cx, cy, r, cw) {
  const a0 = cw ? -150 : -30, a1 = cw ? 60 : 120;
  const p = (a) => [cx + r * Math.cos((a * Math.PI) / 180), cy + r * Math.sin((a * Math.PI) / 180)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1);
  const [hx, hy] = p(a1 + (cw ? -1 : 1));
  const ang = Math.atan2(y1 - hy, x1 - hx);
  const h = 9;
  const head = [[x1 + h * Math.cos(ang), y1 + h * Math.sin(ang)], [x1 + (h / 1.6) * Math.cos(ang + 2.2), y1 + (h / 1.6) * Math.sin(ang + 2.2)], [x1 + (h / 1.6) * Math.cos(ang - 2.2), y1 + (h / 1.6) * Math.sin(ang - 2.2)]];
  return `<path d="M${r1(x0)} ${r1(y0)} A${r} ${r} 0 1 ${cw ? 1 : 0} ${r1(x1)} ${r1(y1)}" fill="none" stroke="${ACCENT}" stroke-width="3"/><polygon points="${head.map((q) => q.map(r1).join(',')).join(' ')}" fill="${ACCENT}"/>`;
}
/** Flip icon: a double-headed arrow left and right. */
function flipIcon(cx, cy, w) {
  const h = 8, x0 = cx - w / 2, x1 = cx + w / 2;
  return `<line x1="${r1(x0 + h)}" y1="${cy}" x2="${r1(x1 - h)}" y2="${cy}" stroke="${ACCENT}" stroke-width="3"/>` +
    `<polygon points="${r1(x0)},${cy} ${r1(x0 + h + 2)},${cy - 6} ${r1(x0 + h + 2)},${cy + 6}" fill="${ACCENT}"/>` +
    `<polygon points="${r1(x1)},${cy} ${r1(x1 - h - 2)},${cy - 6} ${r1(x1 - h - 2)},${cy + 6}" fill="${ACCENT}"/>`;
}
const opText = (x, y, s) => text(x, y, s, { size: 26, color: SUB });

// ---------------------------------------------------------------------------------------------
// 1. Overlay. See-through cards are stacked. Three kinds of card:
//    'slots': small shapes in a g x g grid of places (kid levels);
//    'lines': line segments joining the points of a 3 x 3 dot grid;
//    'cells': colored squares in an n x n grid, where two colored squares on top of each other cancel.

const OV_TF = {
  cw: (n) => ([x, y]) => [n - y, x],
  ccw: (n) => ([x, y]) => [y, n - x],
  half: (n) => ([x, y]) => [n - x, n - y],
  flip: (n) => ([x, y]) => [n - x, y],
};
const TF_WORDS = { cw: 'a quarter turn clockwise', ccw: 'a quarter turn counterclockwise', half: 'a half turn', flip: 'flipped over, left to right' };
const ptKey = (p) => p.join(',');
const segKey = (a, b) => [ptKey(a), ptKey(b)].sort().join('-');
const segPts = (k) => k.split('-').map((s) => s.split(',').map(Number));
const ALL_SEGS = (() => {
  const out = [];
  for (let x = 0; x <= 2; x++) for (let y = 0; y <= 2; y++) {
    if (x < 2) out.push(segKey([x, y], [x + 1, y]));
    if (y < 2) out.push(segKey([x, y], [x, y + 1]));
    if (x < 2 && y < 2) { out.push(segKey([x, y], [x + 1, y + 1])); out.push(segKey([x + 1, y], [x, y + 1])); }
  }
  return out;
})();
const setKey = (s) => [...s].sort().join(' ');

/** Move a card's contents by a transform name ('' = unchanged). */
function tfLayer(mode, layer, tf, n) {
  if (!tf) return layer;
  if (mode === 'lines') { const f = OV_TF[tf](2); return layer.map((k) => { const [a, b] = segPts(k); return segKey(f(a), f(b)); }); }
  if (mode === 'cells') { const f = OV_TF[tf](n - 1); return layer.map((k) => ptKey(f(k.split(',').map(Number)))); }
  const f = OV_TF[tf](n - 1);
  return layer.map((it) => ({ ...it, s: f(it.s) }));
}
/** Stack the cards: union for slots and lines, cancel (odd count) for cells. */
function stack(mode, layers) {
  if (mode === 'slots') {
    const m = new Map();
    for (const L of layers) for (const it of L) m.set(ptKey(it.s), it);
    return [...m.values()];
  }
  if (mode === 'lines') return [...new Set(layers.flat())];
  const cnt = new Map();
  for (const L of layers) for (const k of L) cnt.set(k, (cnt.get(k) || 0) + 1);
  return [...cnt].filter(([, c]) => c % 2 === 1).map(([k]) => k);
}
const ovKey = (mode, layer) => (mode === 'slots' ? setKey(layer.map((it) => `${ptKey(it.s)}:${it.k}:${it.c}`)) : setKey(layer));

/** One card at (ox, oy), size S. */
function cardMarkup(mode, layer, ox, oy, S, n, color) {
  let s = `<rect x="${r1(ox)}" y="${r1(oy)}" width="${S}" height="${S}" rx="8" fill="${CELL}" stroke="${SUB}" stroke-width="2"/>`;
  if (mode === 'slots') {
    const c = S / n;
    for (const it of layer) s += shape(it.k, ox + (it.s[0] + 0.5) * c, oy + (it.s[1] + 0.5) * c, c * 0.34, { color: it.c });
    return s;
  }
  if (mode === 'cells') {
    const pad = S * 0.1, c = (S - 2 * pad) / n;
    for (let x = 0; x < n; x++) for (let y = 0; y < n; y++) s += `<rect x="${r1(ox + pad + x * c)}" y="${r1(oy + pad + y * c)}" width="${r1(c)}" height="${r1(c)}" fill="${layer.includes(`${x},${y}`) ? col(color) : 'none'}" stroke="${LINE}" stroke-width="1.5"/>`;
    return s;
  }
  const pad = S * 0.16, c = (S - 2 * pad) / 2;
  const P = ([x, y]) => [ox + pad + x * c, oy + pad + y * c];
  for (const k of layer) {
    const [a, b] = segPts(k).map(P);
    s += `<line x1="${r1(a[0])}" y1="${r1(a[1])}" x2="${r1(b[0])}" y2="${r1(b[1])}" stroke="${INK}" stroke-width="${r1(S / 22)}" stroke-linecap="round"/>`;
  }
  for (let x = 0; x <= 2; x++) for (let y = 0; y <= 2; y++) { const [px, py] = P([x, y]); s += `<circle cx="${r1(px)}" cy="${r1(py)}" r="${r1(S / 40)}" fill="${SUB}"/>`; }
  return s;
}

function overlayStem(mode, layers, tfs, n, color) {
  const L = layers.length;
  const S = L === 2 ? 96 : 86, gap = 28;
  const top = tfs.some(Boolean) ? 34 : 6;
  const W = (L + 1) * S + L * gap + 12;
  const H = S + top + 8;
  let s = '';
  layers.forEach((layer, i) => {
    const ox = 6 + i * (S + gap);
    s += cardMarkup(mode, layer, ox, top, S, n, color);
    if (tfs[i] === 'flip') s += flipIcon(ox + S / 2, top / 2 + 2, 40);
    else if (tfs[i]) s += turnIcon(ox + S / 2, top / 2 + 2, 11, tfs[i] !== 'ccw');
    s += opText(ox + S + gap / 2, top + S / 2, i === L - 1 ? '=' : '+');
  });
  const qx = 6 + L * (S + gap);
  s += `<rect x="${qx}" y="${top}" width="${S}" height="${S}" rx="8" fill="none" stroke="${SUB}" stroke-width="2" stroke-dasharray="6 5"/>` + text(qx + S / 2, top + S / 2, '?', { size: S * 0.5, color: SUB });
  return svg(W, H, s, `${plural(L, 'see-through card')} stacked on top of each other`);
}
const ovOption = (mode, layer, n, color) => svg(120, 120, cardMarkup(mode, layer, 6, 6, 108, n, color), 'a card');

/**
 * Overlay: see-through cards are stacked; which picture shows the result?
 * Level knobs: L1 two cards of small shapes in a 2 x 2 grid, one shape each; L2 a 3 x 3 grid, two
 * shapes each; L3 three cards. L4-5 two line cards (2-3, then 3-4 lines each); L6 three line cards;
 * L7 two line cards, one turned first; L8 three line cards, one turned or flipped first. L9 two cards
 * of colored squares (3 x 3) that cancel where they meet; L10 the same on 4 x 4 with one card turned.
 * Options 3 (L1-2), 4 (L3-5), 5 (L6-8), 6 (L9-10). Wrong options: a card left out, a line or shape
 * missing or extra, a shape moved, the card not turned (or turned the wrong way), and for squares
 * "both kept" (no cancelling) or "only the overlap".
 */
function genOverlay(rng, level) {
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 6, 6], level);
  const mode = level <= 3 ? 'slots' : level <= 8 ? 'lines' : 'cells';
  const nLayers = byLevel([2, 2, 3, 2, 2, 3, 2, 3, 2, 2], level);
  const n = mode === 'slots' ? (level === 1 ? 2 : 3) : mode === 'cells' ? (level === 9 ? 3 : 4) : 3;
  const color = rng.pick(['purple', 'blue', 'green', 'red']);
  for (;;) {
    let layers;
    const tfs = new Array(nLayers).fill('');
    if (mode === 'slots') {
      const per = level === 1 ? 1 : level === 2 ? 2 : rng.int(1, 2);
      const spots = rng.sample(Array.from({ length: n * n }, (_, i) => [i % n, Math.floor(i / n)]), per * nLayers);
      const kinds = rng.sample(['circle', 'square', 'triangle', 'star', 'heart', 'diamond'], per * nLayers);
      const cols = rng.shuffle(COLORS);
      layers = [];
      for (let i = 0; i < nLayers; i++) layers.push(spots.slice(i * per, (i + 1) * per).map((s, j) => ({ s, k: kinds[i * per + j], c: cols[(i * per + j) % 6] })));
    } else if (mode === 'lines') {
      const per = level === 4 ? [2, 3] : level === 5 ? [3, 4] : [2, 3];
      layers = Array.from({ length: nLayers }, () => rng.sample(ALL_SEGS, rng.int(per[0], per[1])));
      if (level >= 7) tfs[rng.int(0, nLayers - 1)] = level === 7 ? rng.pick(['cw', 'ccw']) : rng.pick(['cw', 'ccw', 'half', 'flip']);
    } else {
      const all = Array.from({ length: n * n }, (_, i) => `${i % n},${Math.floor(i / n)}`);
      layers = Array.from({ length: nLayers }, () => rng.sample(all, rng.int(n === 3 ? 3 : 5, n === 3 ? 4 : 7)));
      if (level === 10) tfs[1] = rng.pick(['cw', 'ccw']);
    }
    const placed = layers.map((L, i) => tfLayer(mode, L, tfs[i], n));
    const answer = stack(mode, placed);
    const ak = ovKey(mode, answer);
    // Each card must add something, and a turn must change its card.
    if (placed.some((_, i) => ovKey(mode, stack(mode, placed.filter((__, j) => j !== i))) === ak)) continue;
    if (tfs.some((t, i) => t && ovKey(mode, placed[i]) === ovKey(mode, layers[i]))) continue;
    if (mode === 'cells') {
      const both = placed[0].filter((c) => placed[1].includes(c));
      if (both.length < 1 || answer.length < 2) continue;
    }
    if (mode === 'lines' && answer.length > 9) continue;

    const C = { leftOut: [], missing: [], extra: [], moved: [], notTurned: [], wrongTurn: [], union: [], overlap: [], changed: [] };
    placed.forEach((_, i) => C.leftOut.push({ L: stack(mode, placed.filter((__, j) => j !== i)), why: 'leftOut' }));
    if (mode === 'slots') {
      const kinds = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond'];
      const empty = [];
      for (let x = 0; x < n; x++) for (let y = 0; y < n; y++) if (!answer.some((it) => it.s[0] === x && it.s[1] === y)) empty.push([x, y]);
      answer.forEach((it, i) => {
        C.missing.push({ L: answer.filter((_, j) => j !== i), why: 'missingShape' });
        if (empty.length) C.moved.push({ L: answer.map((o, j) => (j === i ? { ...o, s: rng.pick(empty) } : o)), why: 'moved' });
        const other = kinds.filter((kk) => !answer.some((o) => o.k === kk));
        if (other.length) C.changed.push({ L: answer.map((o, j) => (j === i ? { ...o, k: rng.pick(other) } : o)), why: 'changed' });
      });
      // One shape too many: a shape that is on no card, or one of the shapes shown twice.
      const unused = kinds.filter((kk) => !answer.some((o) => o.k === kk));
      for (const s of empty) {
        if (unused.length) C.extra.push({ L: [...answer, { s, k: rng.pick(unused), c: rng.pick(COLORS) }], why: 'extraShape' });
        C.extra.push({ L: [...answer, { ...rng.pick(answer), s }], why: 'doubled' });
      }
    } else if (mode === 'lines') {
      const out = ALL_SEGS.filter((s) => !answer.includes(s));
      for (const s of answer) C.missing.push({ L: answer.filter((x) => x !== s), why: 'missing' });
      for (const s of rng.sample(out, 4)) C.extra.push({ L: [...answer, s], why: 'extra' });
      for (let t = 0; t < 3; t++) {
        const a = rng.pick(answer), b = rng.pick(out);
        C.extra.push({ L: [...answer.filter((x) => x !== a), b], why: 'swapped' });
      }
      const ti = tfs.findIndex(Boolean);
      if (ti >= 0) {
        C.notTurned.push({ L: stack(mode, placed.map((L, i) => (i === ti ? layers[i] : L))), why: 'notTurned' });
        for (const other of ['cw', 'ccw', 'half', 'flip'].filter((t) => t !== tfs[ti])) C.wrongTurn.push({ L: stack(mode, placed.map((L, i) => (i === ti ? tfLayer(mode, layers[i], other, n) : L))), why: 'wrongTurn' });
      }
    } else {
      C.union.push({ L: [...new Set(placed.flat())], why: 'union' });
      C.overlap.push({ L: placed[0].filter((c) => placed[1].includes(c)), why: 'overlap' });
      const all = Array.from({ length: n * n }, (_, i) => `${i % n},${Math.floor(i / n)}`);
      for (let t = 0; t < 4; t++) {
        const c = rng.pick(all);
        C.changed.push({ L: answer.includes(c) ? answer.filter((x) => x !== c) : [...answer, c], why: 'changed' });
      }
      if (tfs[1]) {
        C.notTurned.push({ L: stack(mode, [placed[0], layers[1]]), why: 'notTurned' });
        C.wrongTurn.push({ L: stack(mode, [placed[0], tfLayer(mode, layers[1], tfs[1] === 'cw' ? 'ccw' : 'cw', n)]), why: 'wrongTurn' });
      }
    }
    // Options with more items than the answer come first, in a random number, so the answer is not
    // simply the picture with the most shapes or lines.
    const valid = (c) => c.L.length > 0 && ovKey(mode, c.L) !== ak;
    const more = rng.sample(C.extra.filter((c) => valid(c) && c.L.length > answer.length), rng.int(0, k - 1));
    const groups = mode === 'slots'
      ? (level === 1 ? [more, C.leftOut, C.moved, C.changed] : [C.leftOut.slice(0, 1), more, C.moved, C.changed, C.missing, C.leftOut])
      : mode === 'lines'
        ? (level <= 6 ? [C.leftOut.slice(0, 1), more, C.missing, C.extra, C.leftOut] : [C.notTurned, C.wrongTurn.slice(0, 1), more, C.missing, C.extra, C.wrongTurn])
        : [C.union, C.overlap, C.notTurned, C.wrongTurn, C.changed];
    const wrong = pickDistinct(rng, groups.map((g) => g.filter(valid)), k - 1, [{ L: answer }], (a, b) => ovKey(mode, a.L) === ovKey(mode, b.L));
    if (wrong.length < k - 1) continue;

    const desc = (L) => (mode === 'slots' ? `a card with ${plural(L.length, 'shape')}` : mode === 'lines' ? `a card with ${plural(L.length, 'line')}` : `a card with ${plural(L.length, 'colored square')}`);
    const items = [
      { html: ovOption(mode, answer, n, color), desc: desc(answer), correct: true, meta: { layer: answer } },
      ...wrong.map((w) => ({ html: ovOption(mode, w.L, n, color), desc: desc(w.L), correct: false, meta: { layer: w.L, why: w.why } })),
    ];
    const ti = tfs.findIndex(Boolean);
    const prompt = mode === 'slots'
      ? (level === 1 ? 'Put the two see-through cards on top of each other. What do you see?' : 'Put the see-through cards on top of each other. What do you see?')
      : mode === 'lines'
        ? (ti < 0 ? 'The see-through cards are stacked. Which picture shows the result?' : `The card with the blue arrow is ${tfs[ti] === 'flip' ? 'flipped over, left to right' : `turned ${TF_WORDS[tfs[ti]]}`} first. Then the cards are stacked. Which picture shows the result?`)
        : `The cards are stacked. Where two colored squares land on each other, they cancel out and leave a gap.${tfs[1] ? ` The card with the blue arrow is turned ${TF_WORDS[tfs[1]]} first.` : ''} Which picture shows the result?`;
    const hint = mode === 'slots'
      ? 'Every shape on every card shows. Check each place in the grid, one by one.'
      : mode === 'lines'
        ? (ti < 0 ? 'Every line from every card shows. Check the lines around one dot at a time.' : 'First draw the turned card in your head. Then add every line from every card.')
        : 'Check one square at a time: colored on one card stays colored, colored on both becomes a gap.';
    const WHY = [['leftOut', 'leave out a card'], ['missing', 'miss a line'], ['extra', 'add a line that is on no card'], ['extraShape', 'add a shape that is on no card'], ['doubled', 'show a shape twice'], ['missingShape', 'miss a shape'], ['swapped', 'swap a line for another'], ['moved', 'move a shape'], ['changed', 'change a shape'], ['notTurned', 'forget to turn the card'], ['wrongTurn', 'turn the card the wrong way'], ['union', 'keep the squares that should cancel'], ['overlap', 'keep only the squares that should cancel']];
    return finish(rng, {
      prompt,
      stem: overlayStem(mode, layers, tfs, n, color),
      items,
      hint,
      explain: (L) => {
        let s = mode === 'cells' ? `Option ${L} keeps each square that is colored on exactly one card.` : `Option ${L} shows everything from every card${ti >= 0 ? ', with the marked card moved first' : ''}.`;
        const w = whyList(wrong, WHY);
        if (w) s += ` The other pictures ${w}.`;
        return s;
      },
      meta: { mode, n, layers, tfs },
    });
  }
}

// ---------------------------------------------------------------------------------------------
// 2. Fold and cut. The sheet is a G x G grid of cells; sheet coordinates u, v run from 0 to G.
// A fold is { axis: 'V' | 'H', at, s, d }: the fold line is u = at (V) or v = at (H); the side where
// s * (u - at) > 0 stays put, the other side folds over onto it; d is the width that folds over.

const foldLineF = (f) => (u, v) => (f.axis === 'V' ? u - f.at : v - f.at);
const keepFn = (f) => (u, v) => f.s * foldLineF(f)(u, v);
const reflectPt = (f, [u, v]) => (f.axis === 'V' ? [2 * f.at - u, v] : [u, 2 * f.at - v]);
const reflectCell = (f, [x, y]) => (f.axis === 'V' ? [2 * f.at - 1 - x, y] : [x, 2 * f.at - 1 - y]);
/** The wrong "copy, do not mirror" move: slide the cell across the fold instead of mirroring it. */
const copyCell = (f, [x, y]) => {
  const side = (f.axis === 'V' ? x : y) >= f.at ? -1 : 1;
  return f.axis === 'V' ? [x + side * f.d, y] : [x, y + side * f.d];
};
const cellsKey = (cs) => cs.map((c) => c.join(',')).sort().join(';');
const uniqCells = (cs) => [...new Map(cs.map((c) => [c.join(','), c])).values()];

/** Open the folds, last fold first: each cut cell gets its mirror twin. `maps[i]` can replace fold i's move. */
function openSheet(cut, folds, maps = []) {
  let cs = cut.slice();
  for (let i = folds.length - 1; i >= 0; i--) {
    if (maps[i] === 'skip') continue;
    const m = maps[i] || ((c) => reflectCell(folds[i], c));
    cs = uniqCells([...cs, ...cs.map(m)]);
  }
  return cs;
}

function clipPoly(poly, f) {
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const P = poly[i], Q = poly[(i + 1) % poly.length];
    const fp = f(P[0], P[1]), fq = f(Q[0], Q[1]);
    if (fp >= -1e-9) out.push(P);
    if ((fp > 1e-9 && fq < -1e-9) || (fp < -1e-9 && fq > 1e-9)) {
      const t = fp / (fp - fq);
      out.push([P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])]);
    }
  }
  return out.filter((p, i) => { const q = out[(i + 1) % out.length]; return out.length < 2 || Math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-6; });
}
const centroid = (poly) => [poly.reduce((a, p) => a + p[0], 0) / poly.length, poly.reduce((a, p) => a + p[1], 0) / poly.length];
const polyPts = (poly, ox, oy, sc) => poly.map(([u, v]) => `${r1(ox + u * sc)},${r1(oy + v * sc)}`).join(' ');

function curvedArrow(p0, p1, bend, color = ACCENT) {
  const mx = (p0[0] + p1[0]) / 2, my = (p0[1] + p1[1]) / 2;
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], len = Math.hypot(dx, dy) || 1;
  const c = [mx - (dy / len) * bend * len, my + (dx / len) * bend * len];
  const a = Math.atan2(p1[1] - c[1], p1[0] - c[0]), h = 10;
  const head = [p1, [p1[0] - h * Math.cos(a - 0.45), p1[1] - h * Math.sin(a - 0.45)], [p1[0] - h * Math.cos(a + 0.45), p1[1] - h * Math.sin(a + 0.45)]];
  const end = [p1[0] - h * 0.7 * Math.cos(a), p1[1] - h * 0.7 * Math.sin(a)];
  return `<path d="M${r1(p0[0])} ${r1(p0[1])} Q${r1(c[0])} ${r1(c[1])} ${r1(end[0])} ${r1(end[1])}" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round"/><polygon points="${head.map((q) => q.map(r1).join(',')).join(' ')}" fill="${color}"/>`;
}

/** Edges of a cell set: for each cell side whose neighbor `outside(nx, ny)` says is not in the set. */
function cellEdges(cs, ox, oy, sc, isOut, attrs) {
  const set = new Set(cs.map((c) => c.join(',')));
  let s = '';
  for (const [x, y] of cs) {
    const sides = [[0, -1, x, y, x + 1, y], [0, 1, x, y + 1, x + 1, y + 1], [-1, 0, x, y, x, y + 1], [1, 0, x + 1, y, x + 1, y + 1]];
    for (const [dx, dy, x1, y1, x2, y2] of sides) {
      if (set.has(`${x + dx},${y + dy}`) || !isOut(x + dx, y + dy)) continue;
      s += `<line x1="${r1(ox + x1 * sc)}" y1="${r1(oy + y1 * sc)}" x2="${r1(ox + x2 * sc)}" y2="${r1(oy + y2 * sc)}" ${attrs}/>`;
    }
  }
  return s;
}

/** The stem: one panel per fold (fold line dashed, curved arrow), then the folded sheet with the cut. */
function cutStem(G, folds, cut) {
  const P = folds.length === 1 ? 116 : folds.length === 2 ? 96 : 86;
  const gap = folds.length === 3 ? 24 : 32;
  const W = (folds.length + 1) * P + folds.length * gap + 16;
  const H = P + 16;
  const sc = P / G;
  const SQ = [[0, 0], [G, 0], [G, G], [0, G]];
  const parts = [];
  let region = SQ;
  folds.forEach((fold, i) => {
    const ox = 8 + i * (P + gap), oy = 8;
    if (i > 0) parts.push(`<polygon points="${polyPts(SQ, ox, oy, sc)}" fill="none" stroke="${SUB}" stroke-width="1.5" stroke-dasharray="5 4"/>`);
    parts.push(`<polygon points="${polyPts(region, ox, oy, sc)}" fill="${PAPER}" stroke="${PAPER_LINE}" stroke-width="2.5"/>`);
    const kept = clipPoly(region, keepFn(fold));
    const moving = clipPoly(region, (u, v) => -keepFn(fold)(u, v));
    const onLine = kept.filter(([u, v]) => Math.abs(foldLineF(fold)(u, v)) < 1e-6);
    if (onLine.length >= 2) {
      const [a, b] = [onLine[0], onLine[onLine.length - 1]];
      parts.push(`<line x1="${r1(ox + a[0] * sc)}" y1="${r1(oy + a[1] * sc)}" x2="${r1(ox + b[0] * sc)}" y2="${r1(oy + b[1] * sc)}" stroke="${INK}" stroke-width="2" stroke-dasharray="6 4"/>`);
    }
    const m = centroid(moving);
    const t = reflectPt(fold, m);
    parts.push(curvedArrow([ox + m[0] * sc, oy + m[1] * sc], [ox + t[0] * sc, oy + t[1] * sc], 0.35));
    const ax = ox + P + 5;
    parts.push(`<line x1="${ax}" y1="${oy + P / 2}" x2="${ax + gap - 15}" y2="${oy + P / 2}" stroke="${SUB}" stroke-width="2"/><polygon points="${ax + gap - 10},${oy + P / 2} ${ax + gap - 17},${oy + P / 2 - 5} ${ax + gap - 17},${oy + P / 2 + 5}" fill="${SUB}"/>`);
    region = kept;
  });
  const ox = 8 + folds.length * (P + gap), oy = 8;
  parts.push(`<polygon points="${polyPts(SQ, ox, oy, sc)}" fill="none" stroke="${SUB}" stroke-width="1.5" stroke-dasharray="5 4"/>`);
  parts.push(`<polygon points="${polyPts(region, ox, oy, sc)}" fill="${PAPER}" stroke="${PAPER_LINE}" stroke-width="2.5"/>`);
  for (const [x, y] of cut) parts.push(`<rect x="${r1(ox + x * sc - 0.3)}" y="${r1(oy + y * sc - 0.3)}" width="${r1(sc + 0.6)}" height="${r1(sc + 0.6)}" fill="${HOLE}"/>`);
  const inside = (x, y) => folds.every((f) => keepFn(f)(x + 0.5, y + 0.5) > 0) && x >= 0 && y >= 0 && x < G && y < G;
  parts.push(cellEdges(cut, ox, oy, sc, inside, `stroke="${INK}" stroke-width="2" stroke-dasharray="5 3" stroke-linecap="round"`));
  return svg(W, H, parts.join(''), `The paper is folded ${['', 'once', 'twice', 'three times'][folds.length]}, then a shape is cut out`);
}

/** True if the paper left after cutting is still one piece. */
function paperWhole(G, holes) {
  const set = new Set(holes.map((c) => c.join(',')));
  const paper = [];
  for (let x = 0; x < G; x++) for (let y = 0; y < G; y++) if (!set.has(`${x},${y}`)) paper.push([x, y]);
  return paper.length > 0 && connected(paper);
}

/** An opened sheet with its holes. */
function openSvg(G, holes) {
  const S = 108, o = 6, sc = S / G;
  const set = new Set(holes.map((c) => c.join(',')));
  const paper = [];
  for (let x = 0; x < G; x++) for (let y = 0; y < G; y++) if (!set.has(`${x},${y}`)) paper.push([x, y]);
  let s = paper.map(([x, y]) => `<rect x="${r1(o + x * sc - 0.3)}" y="${r1(o + y * sc - 0.3)}" width="${r1(sc + 0.6)}" height="${r1(sc + 0.6)}" fill="${PAPER}"/>`).join('');
  s += cellEdges(paper, o, o, sc, () => true, `stroke="${INK}" stroke-width="1.8" stroke-linecap="round"`);
  return svg(120, 120, s, `an open sheet with ${plural(holes.length, 'square')} cut away`);
}

/** Folds for a level: G, then the list of folds with the sides that stay put. */
function makeFolds(rng, level) {
  const G = level <= 4 ? 6 : level <= 8 ? 8 : 12;
  const s = () => rng.pick([1, -1]);
  if (level <= 4) {
    const axis = level === 1 ? 'V' : rng.pick(['V', 'H']);
    return { G, folds: [{ axis, at: G / 2, s: s(), d: G / 2 }] };
  }
  const a = level <= 6 ? 'V' : rng.pick(['V', 'H']);
  const b = a === 'V' ? 'H' : 'V';
  const folds = [{ axis: a, at: G / 2, s: s(), d: G / 2 }, { axis: b, at: G / 2, s: s(), d: G / 2 }];
  if (level >= 9) {
    const c = rng.pick(['V', 'H']);
    const prev = folds.find((f) => f.axis === c);
    folds.push({ axis: c, at: G / 2 + prev.s * (G / 4), s: s(), d: G / 4 });
  }
  return { G, folds };
}
/** The same fold on the other axis, through the middle of the part being folded. */
function otherAxis(G, folds, i) {
  const f = folds[i];
  const axis = f.axis === 'V' ? 'H' : 'V';
  let lo = 0, hi = G;
  for (const g of folds.slice(0, i)) if (g.axis === axis) { if (g.s > 0) lo = g.at; else hi = g.at; }
  return { axis, at: (lo + hi) / 2, s: 1, d: (hi - lo) / 2 };
}

/**
 * Fold and cut: the paper is folded, a shape is cut out, and the paper is opened.
 * Level knobs: L1 one fold down the middle, a cut of 2-3 squares on the fold, 3 options; L2 the fold
 * can also go across; L3 cuts of 3-4 squares, 4 options; L4 a second small cut away from the fold.
 * L5-6 two folds (in half, then in half again) on an 8 x 8 sheet, 4-5 options; L7-8 two cuts;
 * L9-10 three folds on a 12 x 12 sheet, 6 options. Wrong options: the sheet not opened, the cut copied (slid) instead of
 * mirrored, mirrored on the wrong line, a fold forgotten, and the cut a square different.
 */
function genFoldCut(rng, level) {
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 6, 6], level);
  for (;;) {
    const { G, folds } = makeFolds(rng, level);
    const spots = [];
    // Cuts stay off the outer edge of the sheet, so every cut opens into a hole.
    for (let x = 1; x < G - 1; x++) for (let y = 1; y < G - 1; y++) if (folds.every((f) => keepFn(f)(x + 0.5, y + 0.5) > 0)) spots.push([x, y]);
    const inSpots = (x, y) => spots.some((c) => c[0] === x && c[1] === y);
    const touches = (c) => folds.some((f) => { const r = reflectCell(f, c); return Math.abs(r[0] - c[0]) + Math.abs(r[1] - c[1]) === 1; });
    const grow = (start, m, avoid) => {
      const cs = [start];
      for (let g = 0; cs.length < m && g < 60; g++) {
        const [x, y] = rng.pick(cs);
        const [dx, dy] = rng.pick(N4);
        if (!inSpots(x + dx, y + dy) || has(cs, x + dx, y + dy) || avoid.some((a) => Math.abs(a[0] - x - dx) + Math.abs(a[1] - y - dy) <= 1)) continue;
        cs.push([x + dx, y + dy]);
      }
      return cs;
    };
    const m = byLevel([[2, 3], [3, 3], [3, 4], [3, 4], [3, 4], [3, 5], [3, 4], [3, 4], [2, 3], [2, 3]], level);
    const first = grow(rng.pick(spots.filter(touches)), rng.int(m[0], m[1]), []);
    let cut = first;
    if (level === 4 || level === 7 || level === 8 || level === 10) {
      const free = spots.filter(([x, y]) => !first.some((a) => Math.abs(a[0] - x) + Math.abs(a[1] - y) <= 1));
      if (!free.length) continue;
      cut = [...first, ...grow(rng.pick(free), level === 10 ? 1 : level === 4 ? rng.int(1, 2) : rng.int(2, 3), first)];
    }
    if (cut.length >= spots.length - 1) continue;
    const answer = openSheet(cut, folds);
    if (answer.length > G * G * 0.45 || !paperWhole(G, answer)) continue;
    const ak = cellsKey(answer);
    const last = folds.length - 1;
    const C = { notOpened: [], copied: [], wrongAxis: [], forgot: [], changed: [] };
    C.notOpened.push({ cs: cut, why: 'notOpened' });
    folds.forEach((f, i) => {
      C.copied.push({ cs: openSheet(cut, folds, folds.map((g, j) => (j === i ? (c) => copyCell(g, c) : null))), why: 'copied' });
      const alt = otherAxis(G, folds, i);
      C.wrongAxis.push({ cs: openSheet(cut, folds, folds.map((g, j) => (j === i ? (c) => reflectCell(alt, c) : null))), why: 'wrongAxis' });
      if (folds.length > 1) C.forgot.push({ cs: openSheet(cut, folds, folds.map((g, j) => (j === i ? 'skip' : null))), why: 'forgot' });
    });
    for (let t = 0; t < 12; t++) {
      const i = rng.int(0, cut.length - 1);
      const rest = cut.filter((_, j) => j !== i);
      const nb = [];
      for (const [x, y] of cut) for (const [dx, dy] of N4) if (inSpots(x + dx, y + dy) && !has(cut, x + dx, y + dy)) nb.push([x + dx, y + dy]);
      const changed = rng.chance(0.5) && rest.length ? rest : [...cut, rng.pick(nb.length ? nb : cut)];
      C.changed.push({ cs: openSheet(uniqCells(changed), folds), why: 'changed' });
    }
    // Keep the "copied" sheet only where it differs from the wrong-line one, then order by level.
    const groups = level <= 2 ? [C.notOpened, C.copied, C.changed] : folds.length === 1 ? [C.copied, C.wrongAxis, C.notOpened, C.changed]
      : [C.forgot.slice(0, 1), C.copied.slice(last), C.wrongAxis.slice(last), C.changed, C.forgot, C.copied, C.wrongAxis];
    const valid = (c) => c.cs.length && paperWhole(G, c.cs) && cellsKey(c.cs) !== ak;
    const wrong = pickDistinct(rng, groups.map((g) => g.filter(valid)), k - 1, [{ cs: answer }], (a, b) => cellsKey(a.cs) === cellsKey(b.cs));
    if (wrong.length < k - 1) continue;
    const items = [
      { html: openSvg(G, answer), desc: `an open sheet with ${plural(answer.length, 'square')} cut away`, correct: true, meta: { holes: answer } },
      ...wrong.map((w) => ({ html: openSvg(G, w.cs), desc: `an open sheet with ${plural(w.cs.length, 'square')} cut away`, correct: false, meta: { holes: w.cs, why: w.why } })),
    ];
    const kid = level <= 3;
    const WHY = [['notOpened', 'are not opened'], ['copied', 'copy the cut without mirroring it'], ['wrongAxis', 'mirror it on the wrong line'], ['forgot', 'forget a fold'], ['changed', 'change the shape of the cut']];
    return finish(rng, {
      prompt: kid ? 'We fold the paper and cut out the dotted shape. What does the paper look like when we open it?' : `The paper is folded ${['', 'once', 'twice', 'three times'][folds.length]} and the dotted shape is cut out through all the layers. Which picture shows the paper opened?`,
      stem: cutStem(G, folds, cut),
      items,
      hint: kid ? 'The scissors cut both layers. When you open the paper, the cut shows up again on the other side of the fold, like in a mirror.' : 'Open the folds one at a time, last fold first. Each fold line works like a mirror for the cut.',
      explain: (L) => `Option ${L} is right: each fold line is a mirror, so opening it copies the cut, flipped, onto the other side. The other pictures ${whyList(wrong, WHY)}.`,
      meta: { G, folds, cut },
    });
  }
}

// ---------------------------------------------------------------------------------------------
// 3. Same cube? A cube is six faces { n, color, mark, p }: n is the outward normal, p the world
// direction the mark points to (null for no mark). World axes: X east, Y north (away), Z up.
// The picture shows the top, front (south) and right (east) faces.

const mmul = (A, B) => { const C = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C.push(A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j]); return C; };
const mapply = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];
const ID = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const vkey = (v) => v.join(',');
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vadd = (a, b, t = 1) => [a[0] + t * b[0], a[1] + t * b[1], a[2] + t * b[2]];
/** The 24 turns of a cube, as 3 x 3 matrices. */
const ROTS = (() => {
  const gens = [[0, 0, 1, 0, 1, 0, -1, 0, 0], [1, 0, 0, 0, 0, -1, 0, 1, 0], [0, -1, 0, 1, 0, 0, 0, 0, 1]];
  const seen = new Map([[ID.join(), ID]]);
  const q = [ID];
  while (q.length) { const M = q.shift(); for (const g of gens) { const N = mmul(g, M); if (!seen.has(N.join())) { seen.set(N.join(), N); q.push(N); } } }
  return [...seen.values()];
})();
/** Turns about the vertical axis only (the cube or block spins on the table). */
const SPINS = ROTS.filter((M) => M[8] === 1);
const MIRROR_X = [-1, 0, 0, 0, 1, 0, 0, 0, 1];
const AXES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

const CMARKS = {
  arrow: { ptr: [0, -1], draw: `<polygon points="50,12 82,48 62,48 62,88 38,88 38,48 18,48" fill="${INK}"/>` },
  dot: { ptr: [-1, -1], draw: `<circle cx="27" cy="27" r="14" fill="${INK}"/>` },
  stripe: { ptr: [0, -1], draw: `<rect x="0" y="0" width="100" height="26" fill="${INK}"/>` },
};
const turnPtr = ([x, y], k) => { let p = [x, y]; for (let i = 0; i < k; i++) p = [-p[1], p[0]]; return p; };
/** The three faces the picture shows, with their picture axes: A is picture-right, B picture-down. */
const CSLOTS = [
  { n: [0, 0, 1], A: [1, 0, 0], B: [0, -1, 0], c: [0.5, 0.5, 1] },
  { n: [0, -1, 0], A: [1, 0, 0], B: [0, 0, -1], c: [0.5, 0, 0.5] },
  { n: [1, 0, 0], A: [0, 1, 0], B: [0, 0, -1], c: [1, 0.5, 0.5] },
];
const SLOT_WORDS = ['top', 'front', 'right'];
/** A frame (A, B) for any face normal, used to set a mark's direction. */
const frameFor = (n) => { const s = CSLOTS.find((c) => vkey(c.n) === vkey(n)); if (s) return s; const m = CSLOTS.find((c) => vkey(c.n) === vkey(n.map((a) => -a))); return { A: m.A, B: m.B.map((a) => -a) }; };
const worldPtr = (mark, dir, A, B) => { const p = turnPtr(CMARKS[mark].ptr, dir); return [0, 1, 2].map((i) => A[i] * p[0] + B[i] * p[1]); };

const turnCube = (M, cube) => cube.map((f) => ({ ...f, n: mapply(M, f.n), p: f.p && mapply(M, f.p) }));
/** What the picture shows: the face on each of the three slots. */
const cubeView = (cube) => CSLOTS.map((s) => cube.find((f) => vkey(f.n) === vkey(s.n)));
const faceKey = (f) => `${f.color}:${f.mark || ''}:${f.p ? vkey(f.p) : ''}`;
const viewKey = (v) => v.map(faceKey).join('|');

function cubeSvg(view, size = 120, label = 'a cube') {
  return svg(size, size, cubeBody(view, size), label);
}
function cubeBody(view, size) {
  const s = 46, c = Math.cos(Math.PI / 6);
  const ox = (size - 2 * c * s) / 2, oy = 1.5 * s + (size - 2 * s) / 2;
  const P = ([X, Y, Z]) => [ox + (X + Y) * c * s, oy + (X - Y) * 0.5 * s - Z * s];
  const L = ([X, Y, Z]) => [(X + Y) * c * s, (X - Y) * 0.5 * s - Z * s];
  const body = view.map((f, i) => {
    const { A, B } = CSLOTS[i];
    const corner = P(vadd(vadd(CSLOTS[i].c, A, -0.5), B, -0.5));
    const a = L(A), b = L(B);
    const m = [a[0], a[1], b[0], b[1]].map((q) => +(q / 100).toFixed(4));
    let face = `<rect x="0" y="0" width="100" height="100" fill="${col(f.color)}" stroke="${INK}" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
    if (f.mark) {
      const dir = [0, 1, 2, 3].find((d) => vkey(worldPtr(f.mark, d, A, B)) === vkey(f.p));
      face += `<g transform="rotate(${dir * 90} 50 50)">${CMARKS[f.mark].draw}</g>`;
    }
    return `<g transform="matrix(${m.join(' ')} ${r1(corner[0])} ${r1(corner[1])})">${face}</g>`;
  }).join('');
  return body;
}

/** A random cube with six colors; `marked` faces get a mark pointing a random way. */
function randomCube(rng, nMarked, kinds) {
  const colors = rng.shuffle(COLORS);
  const marked = new Set(rng.sample([0, 1, 2, 3, 4, 5], nMarked));
  return AXES.map((n, i) => {
    const f = { n, color: colors[i], mark: null, p: null };
    if (marked.has(i)) {
      const { A, B } = frameFor(n);
      f.mark = rng.pick(kinds);
      f.p = worldPtr(f.mark, rng.int(0, 3), A, B);
    }
    return f;
  });
}

/**
 * Same cube? L1-3: one picture of a cube; which picture shows the same cube, only turned? All
 * options show the same three faces, so only their order around the corner (and the marks) matter.
 * L1-2 plain colors; the three hidden faces share one color, so a color that is on no face can
 * show up in a wrong option (L1: both wrong options have one face in a new color; L2: one of them,
 * the other is a mirror image). L3 arrows on the faces (wrong: mirror images, an arrow turned).
 * L4+: two pictures show all six faces; which option is the same cube? Wrong options: the mirror
 * cube, two opposite faces seen together, two faces swapped, a mark turned. L4-5 plain colors,
 * L6 marks on three faces, L7+ marks on all faces (L9-10 also dots and stripes). Options 3 (L1-2),
 * 4 (L3-5), 5 (L6-8), 6 (L9-10).
 */
function genCubeTurn(rng, level) {
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 6, 6], level);
  const kinds = level >= 9 ? ['arrow', 'dot', 'stripe'] : ['arrow'];
  for (;;) {
    const twoViews = level >= 4;
    const nMarked = level <= 2 ? 0 : level === 3 ? 6 : level <= 5 ? 0 : level === 6 ? 3 : 6;
    let base = turnCube(rng.pick(ROTS), randomCube(rng, nMarked, kinds));
    const v1 = cubeView(base);
    const C = { mirror: [], opposite: [], swapped: [], turned: [], newColor: [] };
    if (level <= 2) {
      // The hidden faces share one color; the two colors left over are on no face of the cube.
      const seenColors = v1.map((f) => f.color);
      const hidden = base.filter((f) => !seenColors.includes(f.color)).map((f) => f.color);
      base = base.map((f) => (seenColors.includes(f.color) ? f : { ...f, color: hidden[0] }));
      C.newColors = hidden.slice(1);
    }
    let answer, valid, stem, stemKeys;
    if (!twoViews) {
      // Turns that keep the same three faces in view: the three turns about the corner.
      const corner = ROTS.filter((M) => CSLOTS.every((s) => CSLOTS.some((t) => vkey(mapply(M, s.n)) === vkey(t.n))));
      valid = new Set(corner.map((M) => viewKey(cubeView(turnCube(M, base)))));
      answer = cubeView(turnCube(rng.pick(corner.filter((M) => M !== ID && M.join() !== ID.join())), base));
      const mirrored = turnCube([0, -1, 0, -1, 0, 0, 0, 0, 1], base);
      for (const M of corner) C.mirror.push({ v: cubeView(turnCube(M, mirrored)), why: 'mirror' });
      stem = cubeSvg(v1, 150, 'a cube with three colored faces');
      stemKeys = [viewKey(v1)];
      if (level <= 2) for (let i = 0; i < 3; i++) for (const c of C.newColors) C.newColor.push({ v: answer.map((f, j) => (j === i ? { ...f, color: c } : f)), why: 'newColor' });
    } else {
      valid = new Set(ROTS.map((M) => viewKey(cubeView(turnCube(M, base)))));
      // A second view that shows the three hidden faces.
      const opp = ROTS.filter((M) => { const t = turnCube(M, base); const seen = new Set(cubeView(t).map((f) => f.color)); return v1.every((f) => !seen.has(f.color)); });
      const v2 = cubeView(turnCube(rng.pick(opp), base));
      stemKeys = [viewKey(v1), viewKey(v2)];
      const choices = ROTS.map((M) => cubeView(turnCube(M, base))).filter((v) => !stemKeys.includes(viewKey(v)));
      answer = rng.pick(choices);
      const mirrorCube = turnCube(MIRROR_X, base).map((f) => ({ ...f }));
      for (let t = 0; t < 6; t++) C.mirror.push({ v: cubeView(turnCube(rng.pick(ROTS), mirrorCube)), why: 'mirror' });
      stem = svg(270, 130, `<g transform="translate(5 5)">${cubeBody(v1, 120)}</g><g transform="translate(145 5)">${cubeBody(v2, 120)}</g>`, 'two pictures of the same cube, showing all six faces');
      for (let t = 0; t < 8; t++) {
        const v = cubeView(turnCube(rng.pick(ROTS), base));
        const i = rng.int(0, 2), j = rng.pick([0, 1, 2].filter((x) => x !== i));
        const o = base.find((f) => vkey(f.n) === vkey(base.find((g) => g.color === v[j].color).n.map((a) => -a)));
        const { A, B } = CSLOTS[i];
        const w = v.slice();
        w[i] = { ...o, n: CSLOTS[i].n, p: o.mark ? worldPtr(o.mark, rng.int(0, 3), A, B) : null };
        C.opposite.push({ v: w, why: 'opposite' });
      }
    }
    // Swap two faces (their marks keep the same direction on the picture), or turn one mark.
    for (let t = 0; t < 8; t++) {
      const v = twoViews ? cubeView(turnCube(rng.pick(ROTS), base)) : answer;
      const i = rng.int(0, 2), j = rng.pick([0, 1, 2].filter((x) => x !== i));
      const moveTo = (f, from, to) => {
        if (!f.mark) return { ...f, n: CSLOTS[to].n };
        const dir = [0, 1, 2, 3].find((d) => vkey(worldPtr(f.mark, d, CSLOTS[from].A, CSLOTS[from].B)) === vkey(f.p));
        return { ...f, n: CSLOTS[to].n, p: worldPtr(f.mark, dir, CSLOTS[to].A, CSLOTS[to].B) };
      };
      const w = v.slice();
      w[i] = moveTo(v[j], j, i); w[j] = moveTo(v[i], i, j);
      if (twoViews) C.swapped.push({ v: w, why: 'swapped' });
      const marked = [0, 1, 2].filter((x) => v[x].mark);
      if (marked.length) {
        const x = rng.pick(marked);
        const u = v.slice();
        let p = v[x].p;
        for (let r = rng.int(1, 3); r > 0; r--) p = cross(CSLOTS[x].n, p);
        u[x] = { ...v[x], p };
        C.turned.push({ v: u, why: 'turned' });
      }
    }
    const groups = !twoViews ? (level === 1 ? [C.newColor] : level === 2 ? [rng.shuffle(C.newColor).slice(0, 1), C.mirror] : [C.mirror.slice(0, 1), C.turned, C.mirror])
      : level <= 5 ? [C.opposite.slice(0, 1), C.mirror.slice(0, 1), C.opposite, C.swapped, C.mirror]
        : [C.mirror.slice(0, 1), C.turned.slice(0, 1), C.swapped.slice(0, 1), C.opposite.slice(0, 1), C.turned, C.mirror, C.swapped];
    const ak = viewKey(answer);
    const wrong = pickDistinct(rng, groups.map((g) => g.filter((c) => !valid.has(viewKey(c.v)))), k - 1, [{ v: answer }], (a, b) => viewKey(a.v) === viewKey(b.v));
    if (wrong.length < k - 1 || !valid.has(ak)) continue;
    const items = [
      { html: cubeSvg(answer), desc: 'a cube', correct: true, meta: { view: answer } },
      ...wrong.map((w) => ({ html: cubeSvg(w.v), desc: 'a cube', correct: false, meta: { view: w.v, why: w.why } })),
    ];
    const WHY = [['newColor', 'have a color that is on no face of the cube'], ['mirror', 'show the mirror image of the cube'], ['opposite', 'show two opposite faces side by side'], ['swapped', 'have two faces swapped'], ['turned', 'have a mark turned the wrong way']];
    return finish(rng, {
      prompt: !twoViews ? (level <= 2 ? 'Turn the cube. Which picture shows the same cube?' : 'Turn the cube. Which picture shows the same cube? Watch the arrows.') : 'These two pictures show one cube from two sides. Which picture shows the same cube, only turned?',
      stem,
      items,
      hint: level === 1 ? 'Look at the colors first: the same cube shows the same three colors.' : !twoViews ? 'Go around the corner where the three faces meet. The colors must come in the same order.' : level <= 5 ? 'Each face has one opposite face: you never see the two together. Then check the order of the colors around the corner.' : 'Pick one face and its neighbors: when the cube turns, the neighbors stay in the same order around it, and the marks turn with their faces.',
      explain: (L) => `Option ${L} is the same cube, turned. The other pictures ${whyList(wrong, WHY)}.`,
      meta: { twoViews, cube: base, stemKeys },
    });
  }
}

// ---------------------------------------------------------------------------------------------
// Unit cubes drawn in isometric view, seen from the front (south), right (east) and above.
// A block is { x, y, z, c }: x east, y north (away from the viewer), z up; c is its color.

const ISO_C = Math.cos(Math.PI / 6);
const isoP = ([X, Y, Z]) => [(X + Y) * ISO_C, (X - Y) * 0.5 - Z];
const FACE_TRIS = {
  top: [[[1, 0, 1], [0, 0, 1], [0, 1, 1]], [[1, 0, 1], [0, 1, 1], [1, 1, 1]]],
  front: [[[1, 0, 1], [0, 0, 1], [0, 0, 0]], [[1, 0, 1], [0, 0, 0], [1, 0, 0]]],
  right: [[[1, 0, 1], [1, 1, 1], [1, 1, 0]], [[1, 0, 1], [1, 1, 0], [1, 0, 0]]],
};
const triKey = (q, tri) => {
  let u = 0, w = 0;
  for (const [a, b, c] of tri) { const X = q.x + a, Y = q.y + b, Z = q.z + c; u += X + Y; w += X - Y - 2 * Z; }
  return `${u},${w}`;
};
/** Which block owns each small triangle of the picture (the nearest one wins). */
function triOwners(blocks) {
  const own = new Map();
  blocks.forEach((q, i) => {
    const depth = q.x - q.y + q.z;
    for (const tris of Object.values(FACE_TRIS)) for (const tri of tris) {
      const key = triKey(q, tri);
      const o = own.get(key);
      if (o === undefined || blocks[o].x - blocks[o].y + blocks[o].z < depth) own.set(key, i);
    }
  });
  return own;
}
/** Indices of the blocks that show at least a little in the picture. */
function seenBlocks(blocks) { return new Set(triOwners(blocks).values()); }
/** True if the top face of block i shows in full. */
function topShows(blocks, i, own = triOwners(blocks)) { return FACE_TRIS.top.every((t) => own.get(triKey(blocks[i], t)) === i); }

/**
 * Markup for blocks fitted into a W x H box. opts: floor [w, d] draws the floor grid; marks: extra
 * points to keep inside the box ([[X, Y, Z]]) with `extra(T)` drawing on top (T maps world to box).
 */
function isoMarkup(blocks, W, H, opts = {}) {
  const { floor, maxS = 40, pad = 8, keep = [], extra } = opts;
  const pts = [...keep];
  for (const q of blocks) for (const a of [0, 1]) for (const b of [0, 1]) for (const c of [0, 1]) pts.push([q.x + a, q.y + b, q.z + c]);
  if (floor) for (const a of [0, floor[0]]) for (const b of [0, floor[1]]) pts.push([a, b, 0]);
  const P = pts.map(isoP);
  const minX = Math.min(...P.map((p) => p[0])), maxX = Math.max(...P.map((p) => p[0]));
  const minY = Math.min(...P.map((p) => p[1])), maxY = Math.max(...P.map((p) => p[1]));
  const s = Math.min(maxS, (W - 2 * pad) / (maxX - minX), (H - 2 * pad) / (maxY - minY));
  const ox = (W - (maxX - minX) * s) / 2 - minX * s, oy = (H - (maxY - minY) * s) / 2 - minY * s;
  const T = (p) => { const [a, b] = isoP(p); return [ox + a * s, oy + b * s]; };
  const poly = (ps, attrs) => `<polygon points="${ps.map((p) => T(p).map(r1).join(',')).join(' ')}" ${attrs}/>`;
  let out = '';
  if (floor) for (let x = 0; x < floor[0]; x++) for (let y = 0; y < floor[1]; y++) out += poly([[x, y, 0], [x + 1, y, 0], [x + 1, y + 1, 0], [x, y + 1, 0]], `fill="none" stroke="${LINE}" stroke-width="1.5"`);
  const set = new Set(blocks.map((q) => `${q.x},${q.y},${q.z}`));
  const sorted = blocks.slice().sort((a, b) => (a.x - a.y + a.z) - (b.x - b.y + b.z) || a.z - b.z);
  const sw = r1(Math.max(1.2, Math.min(2, s / 18)));
  for (const q of sorted) {
    const { x, y, z } = q;
    const fill = `fill="${col(q.c)}" stroke="${INK}" stroke-width="${sw}" stroke-linejoin="round"`;
    if (!set.has(`${x},${y},${z + 1}`)) { const f = [[x, y, z + 1], [x + 1, y, z + 1], [x + 1, y + 1, z + 1], [x, y + 1, z + 1]]; out += poly(f, fill) + poly(f, 'fill="white" fill-opacity="0.38" stroke="none"'); }
    if (!set.has(`${x},${y - 1},${z}`)) out += poly([[x, y, z], [x + 1, y, z], [x + 1, y, z + 1], [x, y, z + 1]], fill);
    if (!set.has(`${x + 1},${y},${z}`)) { const f = [[x + 1, y, z], [x + 1, y + 1, z], [x + 1, y + 1, z + 1], [x + 1, y, z + 1]]; out += poly(f, fill) + poly(f, 'fill="black" fill-opacity="0.22" stroke="none"'); }
  }
  if (extra) out += extra(T, s);
  return out;
}

// ---------------------------------------------------------------------------------------------
// 4. Block buildings. A building is a w x d grid of towers: h[x][y] cubes high, all in color c[x][y].
// Row y = 0 is the front. Views: 'top', 'front', 'right', and (only for wrong options) 'back', 'left'.

const towerBlocks = (b) => {
  const out = [];
  for (let x = 0; x < b.w; x++) for (let y = 0; y < b.d; y++) for (let z = 0; z < b.h[x][y]; z++) out.push({ x, y, z, c: b.c[x][y] });
  return out;
};
const total = (b) => b.h.flat().reduce((a, v) => a + v, 0);
/** A view as a list of columns, each a list of colors from the ground up (top view: rows from the back). */
function viewOf(b, kind) {
  const { w, d, h, c } = b;
  if (kind === 'top') {
    const rows = [];
    for (let y = d - 1; y >= 0; y--) rows.push(Array.from({ length: w }, (_, x) => (h[x][y] > 0 ? c[x][y] : null)));
    return { kind, rows };
  }
  const lines = kind === 'front' ? Array.from({ length: w }, (_, x) => Array.from({ length: d }, (__, y) => [x, y]))
    : kind === 'back' ? Array.from({ length: w }, (_, i) => Array.from({ length: d }, (__, y) => [w - 1 - i, d - 1 - y]))
      : kind === 'right' ? Array.from({ length: d }, (_, y) => Array.from({ length: w }, (__, x) => [w - 1 - x, y]))
        : Array.from({ length: d }, (_, i) => Array.from({ length: w }, (__, x) => [x, d - 1 - i]));
  // Each line lists the towers from nearest to farthest; the nearest tower tall enough shows.
  const cols = lines.map((ln) => {
    const top = Math.max(0, ...ln.map(([x, y]) => h[x][y]));
    return Array.from({ length: top }, (_, z) => { const [x, y] = ln.find(([xx, yy]) => h[xx][yy] > z); return c[x][y]; });
  });
  return { kind: 'side', cols };
}
const vKey = (v) => JSON.stringify(v.kind === 'top' ? v.rows : v.cols);
/** Plain words for a flat view, the same form for every view so the words do not single one out. */
function viewWords(v) {
  if (v.kind === 'top') return `a flat view, rows from the back: ${v.rows.map((row) => row.map((cc) => cc || 'empty').join(', ')).join('; ')}`;
  return `a flat view, columns from the left: ${v.cols.map((cc) => (cc.length ? cc.join(' under ') : 'empty')).join('; ')}`;
}

function viewMarkup(v, ox, oy, W, H, maxS = 26) {
  let s = '';
  if (v.kind === 'top') {
    const R = v.rows.length, Cn = v.rows[0].length;
    const sz = Math.min(maxS, (W - 8) / Cn, (H - 8) / R);
    const x0 = ox + (W - Cn * sz) / 2, y0 = oy + (H - R * sz) / 2;
    v.rows.forEach((row, r) => row.forEach((cc, x) => {
      s += `<rect x="${r1(x0 + x * sz)}" y="${r1(y0 + r * sz)}" width="${r1(sz)}" height="${r1(sz)}" fill="${cc ? col(cc) : 'none'}" stroke="${cc ? INK : LINE}" stroke-width="${cc ? 2 : 1.5}"${cc ? '' : ' stroke-dasharray="3 3"'}/>`;
    }));
    return s;
  }
  const Cn = v.cols.length, R = Math.max(1, ...v.cols.map((cc) => cc.length));
  const sz = Math.min(maxS, (W - 8) / Cn, (H - 12) / R);
  const x0 = ox + (W - Cn * sz) / 2, gy = oy + H - 6 - (H - 12 - R * sz) / 2;
  v.cols.forEach((cc, x) => cc.forEach((k, z) => { s += `<rect x="${r1(x0 + x * sz)}" y="${r1(gy - (z + 1) * sz)}" width="${r1(sz)}" height="${r1(sz)}" fill="${col(k)}" stroke="${INK}" stroke-width="2"/>`; }));
  s += `<line x1="${r1(x0 - 6)}" y1="${r1(gy + 1.5)}" x2="${r1(x0 + Cn * sz + 6)}" y2="${r1(gy + 1.5)}" stroke="${SUB}" stroke-width="3" stroke-linecap="round"/>`;
  return s;
}
const VIEW_NAMES = { top: 'the top', front: 'the front', right: 'the right side' };
const viewSvg = (v) => svg(120, 120, viewMarkup(v, 4, 4, 112, 112), 'a flat view of blocks');

/** All tower tops show in full (so the picture tells every height). */
function topsShow(b) {
  const blocks = towerBlocks(b);
  const own = triOwners(blocks);
  for (let x = 0; x < b.w; x++) for (let y = 0; y < b.d; y++) {
    if (!b.h[x][y]) continue;
    const i = blocks.findIndex((q) => q.x === x && q.y === y && q.z === b.h[x][y] - 1);
    if (!topShows(blocks, i, own)) return false;
  }
  return true;
}

/** The building in isometric view, with the floor grid and an arrow for the asked view. */
function buildingSvg(b, W, H, look, label) {
  const top = Math.max(...b.h.flat());
  const arrows = {
    front: { from: [b.w / 2, -2.2, 0.5], to: [b.w / 2, -0.35, 0.5], word: 'front' },
    right: { from: [b.w + 2.2, b.d / 2, 0.5], to: [b.w + 0.35, b.d / 2, 0.5], word: 'right' },
    top: { from: [b.w / 2, b.d / 2, top + 2.2], to: [b.w / 2, b.d / 2, top + 0.4], word: 'top' },
  };
  const a = look && arrows[look];
  const extra = a ? (T) => {
    const p0 = T(a.from), p1 = T(a.to);
    const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]), h = 11;
    const head = [p1, [p1[0] - h * Math.cos(ang - 0.45), p1[1] - h * Math.sin(ang - 0.45)], [p1[0] - h * Math.cos(ang + 0.45), p1[1] - h * Math.sin(ang + 0.45)]];
    const lx = p0[0] - Math.cos(ang) * 4, ly = p0[1] - Math.sin(ang) * 12;
    return `<line x1="${r1(p0[0])}" y1="${r1(p0[1])}" x2="${r1(p1[0] - 8 * Math.cos(ang))}" y2="${r1(p1[1] - 8 * Math.sin(ang))}" stroke="${ACCENT}" stroke-width="3.5" stroke-linecap="round"/><polygon points="${head.map((q) => q.map(r1).join(',')).join(' ')}" fill="${ACCENT}"/>` + text(lx, ly, a.word, { size: 15, color: ACCENT });
  } : null;
  const keep = a ? [a.from, [a.from[0], a.from[1], a.from[2] + 0.9]] : [];
  return svg(W, H, isoMarkup(towerBlocks(b), W, H, { floor: [b.w, b.d], keep, extra, maxS: 38 }), label);
}

function randomBuilding(rng, w, d, hMin, hMax, colors, minFilled = 0) {
  for (let t = 0; t < 400; t++) {
    const h = Array.from({ length: w }, () => Array.from({ length: d }, () => rng.int(hMin, hMax)));
    const c = Array.from({ length: w }, () => Array.from({ length: d }, () => rng.pick(colors)));
    const b = { w, d, h, c };
    if (h.flat().filter((v) => v > 0).length < minFilled) continue;
    if (!h.some((col0) => col0.some((v) => v > 0))) continue;
    // Keep the frame tight: the front row, back row, left and right columns each hold a tower.
    if (!h[0].some((v) => v) || !h[w - 1].some((v) => v) || !h.some((cc) => cc[0]) || !h.some((cc) => cc[d - 1])) continue;
    if (topsShow(b)) return b;
  }
  return null;
}
const hKey = (b) => b.h.map((r) => r.join('')).join('|');
const cloneB = (b, h) => ({ ...b, h: h.map((r) => r.slice()) });

/**
 * Block buildings. L1-5: which picture shows the building from the front, the right side or the top?
 * L1 three towers in a row (from the front), L2 2 x 2, L3 3 x 2, L4-5 3 x 3 with gaps, up to 4 high.
 * Wrong options: the view from another side (back, left, another face), and the view with one
 * column too high or too low. L6: how many cubes (some are hidden under others)? L7: how many cubes
 * can you not see? L8-9: three flat views; which building do they show? (wrong buildings match only
 * some views). L10: three flat views; what is the largest number of cubes the building can have?
 * Options 3 (L1-2), 4 (L3-4, L6, L8), 5 (L5, L7, L9-10).
 */
function genBlocks(rng, level) {
  const k = byLevel([3, 3, 4, 4, 5, 4, 5, 4, 5, 5], level);
  for (;;) {
    if (level <= 5) {
      const [w, d, hMin, hMax] = byLevel([[3, 1, 1, 3], [2, 2, 1, 2], [3, 2, 1, 3], [3, 3, 0, 3], [3, 3, 0, 4]], level);
      const ncol = level === 1 ? 3 : level <= 3 ? 3 : 4;
      const palette = rng.sample(COLORS, ncol);
      const b = randomBuilding(rng, w, d, hMin, hMax, palette, w * d - 2);
      if (!b) continue;
      if (level === 1) { const cs = rng.shuffle(palette); b.c = [[cs[0]], [cs[1]], [cs[2]]]; }
      const kinds = level === 1 ? ['front'] : level === 2 ? ['front', 'top'] : ['front', 'top', 'right'];
      const look = rng.pick(kinds);
      const answer = viewOf(b, look);
      const ak = vKey(answer);
      const C = { other: [], changed: [] };
      const opposite = { front: 'back', right: 'left', top: '' }[look];
      for (const kd of ['front', 'top', 'right', 'back', 'left']) if (kd !== look) C.other.push({ v: viewOf(b, kd), why: kd === opposite ? 'otherSide' : 'otherView' });
      for (let x = 0; x < w; x++) for (let y = 0; y < d; y++) for (const dh of [-1, 1]) {
        const nh = b.h[x][y] + dh;
        if (nh < (level <= 3 ? 1 : 0) || nh > hMax + 1) continue;
        const v = viewOf(cloneB(b, b.h.map((r, i) => r.map((hv, j) => (i === x && j === y ? nh : hv)))), look);
        C.changed.push({ v, why: 'changed' });
      }
      if (look === 'top') for (let t = 0; t < 6; t++) {
        const x = rng.int(0, w - 1), y = rng.int(0, d - 1);
        const other = palette.filter((cc) => cc !== b.c[x][y]);
        if (!b.h[x][y] || !other.length) continue;
        C.changed.push({ v: viewOf({ ...b, c: b.c.map((r, i) => r.map((cc, j) => (i === x && j === y ? rng.pick(other) : cc))) }, 'top'), why: 'recolored' });
      }
      const groups = look === 'top' ? [C.changed, C.other] : [C.other.filter((o) => o.why === 'otherSide'), C.changed, C.other];
      const wrong = pickDistinct(rng, groups.map((g) => g.filter((o) => vKey(o.v) !== ak)), k - 1, [{ v: answer }], (a, bb) => vKey(a.v) === vKey(bb.v));
      if (wrong.length < k - 1) continue;
      const items = [
        { html: viewSvg(answer), desc: viewWords(answer), correct: true, meta: { view: answer } },
        ...wrong.map((o) => ({ html: viewSvg(o.v), desc: viewWords(o.v), correct: false, meta: { view: o.v, why: o.why } })),
      ];
      const kid = level <= 3;
      const WHY = [['otherSide', 'show the building from the opposite side'], ['otherView', 'show it from another side'], ['changed', 'have a tower too tall or too short'], ['recolored', 'have a tower in the wrong color']];
      return finish(rng, {
        prompt: kid ? `Look from where the arrow points. What do you see from ${VIEW_NAMES[look]}?` : `Which picture shows the building seen from ${VIEW_NAMES[look]}, where the arrow points?`,
        stem: buildingSvg(b, 260, 230, look, 'a building made of cubes'),
        items,
        hint: look === 'top' ? 'From the top you see only the top of each tower, laid out like a map.' : 'Stand where the arrow is. Count how tall each tower is, from left to right. A tall tower in front hides a short one behind it.',
        explain: (L) => `Option ${L} shows the building from ${VIEW_NAMES[look]}. The others ${whyList(wrong, WHY)}.`,
        layout: 'grid',
        meta: { mode: 'view', look, building: b },
      });
    }
    if (level <= 7) {
      const color = rng.pick(COLORS);
      const b = randomBuilding(rng, 3, rng.pick([2, 3]), level === 6 ? 1 : 0, 3, [color], 5);
      if (!b) continue;
      const blocks = towerBlocks(b);
      const seen = seenBlocks(blocks).size;
      const all = blocks.length;
      const hidden = all - seen;
      if (hidden < 1 || all > 18) continue;
      const askHidden = level === 7;
      const answer = askHidden ? hidden : all;
      const cands = askHidden ? [{ v: seen, why: 'seen' }, { v: all, why: 'all' }, { v: hidden + 1 }, { v: hidden - 1 }, { v: hidden + 2 }]
        : [{ v: seen, why: 'seen' }, { v: all + 1 }, { v: all - 1 }, { v: b.h.flat().filter((v) => v).length, why: 'towers' }, { v: all + 2 }];
      const nums = numberItems(rng, answer, [cands[0], ...rng.shuffle(cands.slice(1))], k);
      const items = nums.map((o) => ({ html: numberOption(o.v), desc: String(o.v), correct: !!o.correct, meta: { value: o.v } }));
      return finish(rng, {
        prompt: askHidden ? 'How many cubes in this building can you not see at all? Every cube sits on the floor or on another cube.' : 'How many cubes make this building? Every cube sits on the floor or on another cube.',
        stem: buildingSvg(b, 240, 200, null, 'a building made of cubes'),
        items,
        hint: 'Count tower by tower: look at the top of each tower and count down to the floor.',
        explain: () => `The towers hold ${b.h.flat().filter((v) => v).join(' + ')} = ${plural(all, 'cube')}. You can see ${seen} of them${askHidden ? `, so ${plural(hidden, 'cube is', 'cubes are')} hidden` : `; ${hidden} more ${hidden === 1 ? 'hides' : 'hide'} below or behind`}.`,
        layout: 'row',
        meta: { mode: askHidden ? 'hidden' : 'count', building: b, answer },
      });
    }
    // L8-10: three flat views of a one-color building.
    const color = rng.pick(['blue', 'green', 'orange', 'purple']);
    const b = randomBuilding(rng, 3, 3, 0, level === 8 ? 3 : 4, [color], 6);
    if (!b) continue;
    const views = ['top', 'front', 'right'].map((kd) => viewOf(b, kd));
    const vk = views.map(vKey);
    const stemW = 330;
    const labels = ['Top', 'Front', 'Right'];
    let stem = '';
    views.forEach((v, i) => { stem += text(10 + i * 108 + 50, 12, labels[i], { size: 14, color: SUB }) + viewMarkup(v, 10 + i * 108, 22, 100, 100, 22); });
    stem = svg(stemW, 126, stem, 'the building seen from the top, the front and the right');
    if (level === 10) {
      const F = views[1].cols.map((cc) => cc.length), R = views[2].cols.map((cc) => cc.length);
      let max = 0;
      for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) if (b.h[x][y] > 0) max += Math.min(F[x], R[y]);
      const cands = [{ v: total(b), why: 'one' }, { v: F.reduce((a, v) => a + v, 0) + R.reduce((a, v) => a + v, 0), why: 'sum' }, { v: max - 1 }, { v: max + 1 }, { v: max + 2 }];
      if (total(b) === max) continue;
      const nums = numberItems(rng, max, cands, k);
      const items = nums.map((o) => ({ html: numberOption(o.v), desc: String(o.v), correct: !!o.correct, meta: { value: o.v } }));
      return finish(rng, {
        prompt: 'These are three flat views of a building made of cubes. What is the largest number of cubes the building can have?',
        stem,
        items,
        hint: 'A tower can be no taller than the front view allows in its column, and no taller than the right view allows in its row.',
        explain: () => `Each tower on the top view can be as tall as the smaller of its front and right heights. Adding these gives ${max}.`,
        layout: 'row',
        meta: { mode: 'max', views, answer: max },
      });
    }
    const C = [];
    for (let t = 0; t < 60; t++) {
      const h = b.h.map((r) => r.slice());
      const x = rng.int(0, 2), y = rng.int(0, 2);
      const r = rng.int(0, 2);
      if (r === 0) h[x][y] = Math.max(0, h[x][y] + rng.pick([-1, 1, 2]));
      else if (r === 1) { const x2 = rng.int(0, 2), y2 = rng.int(0, 2); [h[x][y], h[x2][y2]] = [h[x2][y2], h[x][y]]; }
      else { h[x][y] = Math.max(0, h[x][y] - 1); const x2 = rng.int(0, 2), y2 = rng.int(0, 2); h[x2][y2] += 1; }
      const nb = cloneB(b, h);
      if (Math.max(...h.flat()) > 4 || !topsShow(nb)) continue;
      const miss = ['top', 'front', 'right'].filter((kd, i) => vKey(viewOf(nb, kd)) !== vk[i]);
      if (!miss.length) continue;
      C.push({ b: nb, miss, why: miss.length === 1 ? 'one' : 'more' });
    }
    const groups = level === 8 ? [C] : [C.filter((o) => o.why === 'one'), C];
    const wrong = pickDistinct(rng, groups, k - 1, [{ b }], (a, bb) => hKey(a.b) === hKey(bb.b));
    if (wrong.length < k - 1) continue;
    const items = [
      { html: buildingSvg(b, 130, 120, null, 'a building'), desc: 'a building', correct: true, meta: { building: b } },
      ...wrong.map((o) => ({ html: buildingSvg(o.b, 130, 120, null, 'a building'), desc: 'a building', correct: false, meta: { building: o.b, why: o.why } })),
    ];
    return finish(rng, {
      prompt: 'These are three flat views of a building made of cubes. Which building is it?',
      stem,
      items,
      hint: 'Check one view at a time and cross out each building that does not fit it.',
      explain: (L) => `Option ${L} matches the top, front and right views. Every other building gets at least one view wrong.`,
      meta: { mode: 'match', views },
    });
  }
}

// ---------------------------------------------------------------------------------------------
// 5. Turned blocks. A figure is a list of unit cubes [x, y, z, color]; it is drawn in isometric view.

const normFig = (f) => {
  const m = [0, 1, 2].map((i) => Math.min(...f.map((q) => q[i])));
  return f.map((q) => [q[0] - m[0], q[1] - m[1], q[2] - m[2], q[3]]);
};
const figKey = (f) => normFig(f).map((q) => q.join(',')).sort().join(';');
const turnFig = (M, f) => f.map((q) => [...mapply(M, q), q[3]]);
const figTurnKeys = (f) => new Set(ROTS.map((M) => figKey(turnFig(M, f))));
const mirrorFig = (f) => f.map((q) => [-q[0], q[1], q[2], q[3]]);
const hasQ = (f, p) => f.some((q) => q[0] === p[0] && q[1] === p[1] && q[2] === p[2]);

/** A chain of cubes made of straight arms at right angles. planar: all in one flat layer. */
function chainFigure(rng, n, planar) {
  for (let t = 0; t < 200; t++) {
    const f = [[0, 0, 0]];
    let prev = null;
    while (f.length < n) {
      const dirs = AXES.filter((a) => (!prev || (a[0] * prev[0] + a[1] * prev[1] + a[2] * prev[2] === 0)) && (!planar || a[2] === 0));
      const dir = rng.pick(dirs);
      const len = Math.min(n - f.length, rng.int(1, planar && n <= 4 ? 2 : 3));
      let ok = true;
      for (let i = 0; i < len; i++) {
        const last = f[f.length - 1];
        const p = vadd(last, dir);
        if (hasQ(f, p)) { ok = false; break; }
        f.push(p);
      }
      if (!ok) break;
      prev = dir;
    }
    if (f.length === n) return f;
  }
  return null;
}
/** Move one end cube of the chain to another free spot next to the figure (a different figure). */
function moveCube(rng, f) {
  for (let t = 0; t < 30; t++) {
    const i = rng.int(0, f.length - 1);
    const rest = f.filter((_, j) => j !== i);
    const conn = (() => { const seen = new Set([0]); const st = [0]; while (st.length) { const a = rest[st.pop()]; rest.forEach((b, j) => { if (!seen.has(j) && Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]) === 1) { seen.add(j); st.push(j); } }); } return seen.size === rest.length; })();
    if (!conn) continue;
    const spots = [];
    for (const q of rest) for (const a of AXES) { const p = vadd(q, a); if (!hasQ(rest, p) && !(p[0] === f[i][0] && p[1] === f[i][1] && p[2] === f[i][2])) spots.push(p); }
    const p = rng.pick(spots);
    return [...rest, [...p, f[i][3]]];
  }
  return null;
}
/** Every cube shows a little in the picture, and the figure is not too flat on screen. */
function drawable(f) {
  const blocks = normFig(f).map((q) => ({ x: q[0], y: q[1], z: q[2], c: q[3] }));
  const cnt = new Map();
  for (const i of triOwners(blocks).values()) cnt.set(i, (cnt.get(i) || 0) + 1);
  return blocks.every((_, i) => (cnt.get(i) || 0) >= 2);
}
function figSvg(f, W, H, label) {
  const blocks = normFig(f).map((q) => ({ x: q[0], y: q[1], z: q[2], c: q[3] }));
  return svg(W, H, isoMarkup(blocks, W, H, { maxS: 30 }), label);
}
/** A drawable turn of a figure from the given set of turns. */
function showTurned(rng, f, turns) {
  for (const M of rng.shuffle(turns)) { const g = turnFig(M, f); if (drawable(g)) return g; }
  return null;
}

/**
 * Turned blocks: which option is the same figure of cubes, only turned?
 * Level knobs: L1 three cubes in an L, each a different color, spun on the table; wrong options have
 * colors swapped. L2 four flat cubes, two colors. L3 four cubes, one color, turned any way; wrong
 * options are other figures. L4-10 chains of 5 to 9 cubes that bend in 3D (Shepard-Metzler style):
 * L4-5 spun on the table, L6+ turned any way; wrong options are mirror images (always wrong: the figure
 * is never its own mirror image) and figures with one cube moved. Options 3 (L1-2), 4 (L3-4),
 * 5 (L5-8), 6 (L9-10).
 */
function genBlockTurn(rng, level) {
  const k = byLevel([3, 3, 4, 4, 5, 5, 5, 5, 6, 6], level);
  const n = byLevel([3, 4, 4, 5, 6, 7, 7, 8, 9, 9], level);
  for (;;) {
    const planar = level <= 3;
    let f = chainFigure(rng, n, planar);
    if (!f) continue;
    const palette = rng.sample(COLORS, 3);
    if (level === 1) f = f.map((q, i) => [...q, palette[i]]);
    else if (level === 2) { const two = rng.sample([0, 1, 2, 3], 2); f = f.map((q, i) => [...q, two.includes(i) ? palette[0] : palette[1]]); }
    else f = f.map((q) => [...q, palette[0]]);
    const same = figTurnKeys(f);
    if (level >= 4 && same.has(figKey(mirrorFig(f)))) continue;
    if (level === 1 && same.size < 24) continue;
    const stemFig = showTurned(rng, f, level <= 5 ? SPINS : ROTS);
    if (!stemFig) continue;
    const turns = level === 3 || level >= 6 ? ROTS : SPINS;
    const answer = showTurned(rng, f, turns.filter((M) => figKey(turnFig(M, f)) !== figKey(stemFig)));
    if (!answer || figKey(answer) === figKey(stemFig)) continue;
    const C = { mirror: [], moved: [], colors: [] };
    for (let t = 0; t < 6; t++) { const g = showTurned(rng, mirrorFig(f), turns); if (g) C.mirror.push({ f: g, why: 'mirror' }); }
    for (let t = 0; t < 8; t++) { const m = moveCube(rng, f); if (m) { const g = showTurned(rng, m, turns); if (g) C.moved.push({ f: g, why: 'moved' }); } }
    if (level <= 2) for (let t = 0; t < 8; t++) {
      const i = rng.int(0, n - 1), j = rng.int(0, n - 1);
      if (f[i][3] === f[j][3]) continue;
      const g = showTurned(rng, f.map((q, x) => (x === i ? [...q.slice(0, 3), f[j][3]] : x === j ? [...q.slice(0, 3), f[i][3]] : q)), turns);
      if (g) C.colors.push({ f: g, why: 'colors' });
    }
    const groups = level <= 2 ? [C.colors, C.moved] : level === 3 ? [C.moved] : level <= 5 ? [C.mirror.slice(0, 1), C.moved.slice(0, 1), C.mirror, C.moved] : [C.mirror.slice(0, 2), C.moved.slice(0, 1), C.mirror, C.moved];
    const wrong = pickDistinct(rng, groups.map((g) => g.filter((c) => !same.has(figKey(c.f)))), k - 1, [{ f: answer }], (a, b) => figKey(a.f) === figKey(b.f));
    if (wrong.length < k - 1) continue;
    const items = [
      { html: figSvg(answer, 130, 120, 'a figure of cubes'), desc: `a figure of ${n} cubes`, correct: true, meta: { fig: answer } },
      ...wrong.map((w) => ({ html: figSvg(w.f, 130, 120, 'a figure of cubes'), desc: `a figure of ${w.f.length} cubes`, correct: false, meta: { fig: w.f, why: w.why } })),
    ];
    const WHY = [['mirror', 'are mirror images, which no turn can make'], ['moved', 'have a cube in another place'], ['colors', 'have colors in the wrong places']];
    const kid = level <= 3;
    return finish(rng, {
      prompt: kid ? 'Which one is the same block, just turned?' : level <= 5 ? 'The figure spins around on the table. Which option is the same figure?' : 'Which option is the same figure of cubes, only turned?',
      stem: figSvg(stemFig, 170, 150, 'a figure made of cubes'),
      items,
      hint: kid ? 'Find the corner of the block. Then check which cubes sit on each side of it.' : 'Follow the arms from one end: count the cubes in each arm, and check which way each bend goes. A mirror image bends the other way.',
      explain: (L) => `Option ${L} is the same figure, turned. The others ${whyList(wrong, WHY)}.`,
      meta: { fig: f, stem: stemFig },
    });
  }
}

// ---------------------------------------------------------------------------------------------
// 6. Missing piece. A design is a grid of cells; a cell is "color:kind" with kind f (filled),
// e (empty), o (a dot), d (filled with a light dot), or t0-t3 (half the cell filled, the corner
// t0 top left, t1 top right, t2 bottom right, t3 bottom left).

const TURN_KIND = { t0: 't1', t1: 't2', t2: 't3', t3: 't0' };
const FLIP_KIND = { t0: 't1', t1: 't0', t2: 't3', t3: 't2' };
const VFLIP_KIND = { t0: 't3', t3: 't0', t1: 't2', t2: 't1' };
const cellTf = (v, map) => { const [c, kd] = v.split(':'); return `${c}:${map[kd] || kd}`; };
/** Patch transforms: (cells k x k as rows) turned clockwise, flipped left-right, flipped top-bottom. */
const patchTurn = (P) => P[0].map((_, x) => P.map((row) => row[x]).reverse().map((v) => cellTf(v, TURN_KIND)));
const patchFlip = (P) => P.map((row) => row.slice().reverse().map((v) => cellTf(v, FLIP_KIND)));
const patchVFlip = (P) => P.slice().reverse().map((row) => row.map((v) => cellTf(v, VFLIP_KIND)));
const patchKey = (P) => P.map((r) => r.join(' ')).join('/');
const getPatch = (grid, x0, y0, k) => Array.from({ length: k }, (_, y) => Array.from({ length: k }, (__, x) => grid[y0 + y][x0 + x]));

function cellMarkup(v, x, y, s) {
  const [c, kd] = v.split(':');
  const X = r1(x), Y = r1(y), S = r1(s);
  let out = `<rect x="${X}" y="${Y}" width="${S}" height="${S}" fill="${CELL}"/>`;
  const C = c === 'none' ? CELL : col(c);
  if (kd === 'f' || kd === 'd') out += `<rect x="${X}" y="${Y}" width="${S}" height="${S}" fill="${C}"/>`;
  if (kd === 'd') out += `<circle cx="${r1(x + s / 2)}" cy="${r1(y + s / 2)}" r="${r1(s * 0.2)}" fill="${CELL}" stroke="${INK}" stroke-width="1.5"/>`;
  if (kd === 'o') out += `<circle cx="${r1(x + s / 2)}" cy="${r1(y + s / 2)}" r="${r1(s * 0.3)}" fill="${C}" stroke="${INK}" stroke-width="1.5"/>`;
  if (kd[0] === 't') {
    const P = [[x, y], [x + s, y], [x + s, y + s], [x, y + s]];
    const i = +kd[1];
    const tri = [P[i], P[(i + 1) % 4], P[(i + 3) % 4]];
    out += `<polygon points="${tri.map((p) => p.map(r1).join(',')).join(' ')}" fill="${C}"/>`;
  }
  return out;
}
function gridMarkup(grid, ox, oy, s, hole) {
  let out = '';
  grid.forEach((row, y) => row.forEach((v, x) => {
    if (hole && x >= hole.x && x < hole.x + hole.k && y >= hole.y && y < hole.y + hole.k) return;
    out += cellMarkup(v, ox + x * s, oy + y * s, s);
  }));
  const W = grid[0].length, H = grid.length;
  for (let x = 0; x <= W; x++) out += `<line x1="${r1(ox + x * s)}" y1="${oy}" x2="${r1(ox + x * s)}" y2="${r1(oy + H * s)}" stroke="${LINE}" stroke-width="1"/>`;
  for (let y = 0; y <= H; y++) out += `<line x1="${ox}" y1="${r1(oy + y * s)}" x2="${r1(ox + W * s)}" y2="${r1(oy + y * s)}" stroke="${LINE}" stroke-width="1"/>`;
  if (hole) {
    const hx = ox + hole.x * s, hy = oy + hole.y * s, hs = hole.k * s;
    out += `<rect x="${r1(hx)}" y="${r1(hy)}" width="${r1(hs)}" height="${r1(hs)}" fill="${CELL}" stroke="${SUB}" stroke-width="2.5" stroke-dasharray="6 4"/>` + text(hx + hs / 2, hy + hs / 2, '?', { size: hs * 0.45, color: SUB });
  }
  out += `<rect x="${ox}" y="${oy}" width="${r1(W * s)}" height="${r1(H * s)}" fill="none" stroke="${INK}" stroke-width="2"/>`;
  return out;
}
const patchSvg = (P) => {
  const k = P.length, s = 104 / k;
  return svg(120, 120, gridMarkup(P, 8, 8, s), `a piece of ${k} by ${k} squares`);
};

/** Fill a grid from a function. */
const makeGrid = (W, H, f) => Array.from({ length: H }, (_, y) => Array.from({ length: W }, (__, x) => f(x, y)));
const randTile = (rng, w, h, vals) => {
  for (;;) {
    const t = makeGrid(w, h, () => rng.pick(vals));
    // The tile must use more than one value in each row and column direction, so the period is real.
    if (new Set(t.flat()).size < Math.min(2, vals.length)) continue;
    return t;
  }
};
/** Smallest period of a tile along x and y (so the rule the player sees is the true one). */
function truePeriod(tile) {
  const h = tile.length, w = tile[0].length;
  let px = w, py = h;
  for (let p = 1; p < w; p++) if (w % p === 0 && tile.every((row) => row.every((v, x) => v === row[x % p]))) { px = p; break; }
  for (let p = 1; p < h; p++) if (h % p === 0 && tile.every((row, y) => row.every((v, x) => v === tile[y % p][x]))) { py = p; break; }
  return [px, py];
}

/**
 * Missing piece: a design has a square piece cut out; which piece fills the gap?
 * Level knobs: L1 stripes in two colors, 2 x 2 gap, 3 options; L2 stripes in three colors or a
 * checkerboard; L3 a repeating tile of 2 x 2 cells with dots and empty cells, 4 options; L4 a 2 x 2 tile
 * of half-filled cells; L5 a tile of up to 3 x 3 cells in two colors, 5 options. L6 a quilt that is mirror symmetric left to right;
 * L7 symmetric both ways, 3 x 3 gap; L8 symmetric under quarter turns. L9-10 two patterns laid over
 * each other with different repeats (colors and dots), 6 options at L10. Wrong options: the piece
 * from a nearby spot, the piece turned or flipped, the mirror part copied without flipping, and one
 * cell changed.
 */
function genPattern(rng, level) {
  const k = byLevel([3, 3, 4, 4, 5, 5, 5, 5, 5, 6], level);
  for (;;) {
    const cols = rng.sample(COLORS, 3);
    let grid, rule, hk = 2, W, H;
    if (level <= 5) {
      let tile;
      if (level === 1) { const tw = rng.pick([[2, 1], [1, 2]]); tile = tw[0] === 2 ? [[`${cols[0]}:f`, `${cols[1]}:f`]] : [[`${cols[0]}:f`], [`${cols[1]}:f`]]; }
      else if (level === 2) {
        const r = rng.int(0, 2);
        tile = r === 0 ? [[`${cols[0]}:f`, `${cols[1]}:f`, `${cols[2]}:f`]] : r === 1 ? [[`${cols[0]}:f`], [`${cols[1]}:f`], [`${cols[2]}:f`]] : [[`${cols[0]}:f`, `${cols[1]}:f`], [`${cols[1]}:f`, `${cols[0]}:f`]];
      } else if (level === 3) tile = randTile(rng, 2, 2, [`${cols[0]}:f`, `${cols[1]}:o`, `${cols[0]}:o`, 'none:e']);
      else if (level === 4) tile = randTile(rng, 2, 2, ['t0', 't1', 't2', 't3', 'f', 'e'].map((kd) => `${kd === 'e' ? 'none' : cols[0]}:${kd}`));
      else tile = randTile(rng, rng.pick([2, 3]), rng.pick([2, 3]), ['t0', 't1', 't2', 't3'].map((kd) => `${cols[0]}:${kd}`).concat([`${cols[1]}:f`, 'none:e', `${cols[1]}:o`]));
      const [px, py] = truePeriod(tile);
      W = level <= 2 ? 6 : 7; H = level <= 2 ? 5 : 6;
      grid = makeGrid(W, H, (x, y) => tile[y % tile.length][x % tile[0].length]);
      rule = { kind: 'period', p: [px, py] };
      if (level >= 3 && (px === 1 || py === 1)) continue;
    } else if (level <= 8) {
      W = 8; H = level === 6 ? 6 : 8; hk = level === 6 ? 2 : 3;
      const vals = ['t0', 't1', 't2', 't3', 'f', 't0', 't1', 't2', 't3'].map((kd) => `${rng.pick(cols.slice(0, 2))}:${kd}`).concat(['none:e', 'none:e']);
      const q = makeGrid(W / 2, H / 2, () => rng.pick(vals));
      if (level === 6) {
        const half = makeGrid(W / 2, H, () => rng.pick(vals));
        grid = makeGrid(W, H, (x, y) => (x < W / 2 ? half[y][x] : cellTf(half[y][W - 1 - x], FLIP_KIND)));
        rule = { kind: 'mirror', axes: 'v' };
      } else if (level === 7) {
        grid = makeGrid(W, H, (x, y) => {
          const mx = x >= W / 2, my = y >= H / 2;
          let v = q[my ? H - 1 - y : y][mx ? W - 1 - x : x];
          if (mx) v = cellTf(v, FLIP_KIND);
          if (my) v = cellTf(v, VFLIP_KIND);
          return v;
        });
        rule = { kind: 'mirror', axes: 'vh' };
      } else {
        // Quarter-turn symmetry: the top-left quarter, turned about the center for the others.
        grid = makeGrid(W, H, () => null);
        for (let y = 0; y < H / 2; y++) for (let x = 0; x < W / 2; x++) {
          let v = q[y][x], px = x, py = y;
          for (let r = 0; r < 4; r++) { grid[py][px] = v; [px, py] = [W - 1 - py, px]; v = cellTf(v, TURN_KIND); }
        }
        rule = { kind: 'rot4' };
      }
      const flat = grid.flat();
      if (new Set(flat).size < 4) continue;
    } else {
      hk = level === 9 ? 2 : 3;
      W = 8; H = 7;
      const a = rng.pick([[3, 1], [1, 3], [2, 3], [3, 2]]);
      const b = rng.pick([[2, 2], [2, 1], [1, 2], [3, 3]].filter((t) => t[0] !== a[0] || t[1] !== a[1]));
      const ta = randTile(rng, a[0], a[1], cols);
      const tb = randTile(rng, b[0], b[1], [true, false]);
      if (truePeriod(ta).join() !== a.join() || truePeriod(tb).join() !== b.join()) continue;
      grid = makeGrid(W, H, (x, y) => `${ta[y % a[1]][x % a[0]]}:${tb[y % b[1]][x % b[0]] ? 'd' : 'f'}`);
      rule = { kind: 'layers', a, b };
    }
    const hx = rng.int(0, W - hk), hy = rng.int(0, H - hk);
    const hole = { x: hx, y: hy, k: hk };
    const inHole = (x, y) => x >= hx && x < hx + hk && y >= hy && y < hy + hk;
    // Every gap cell must be known from a cell the player can see.
    const images = (x, y) => {
      if (rule.kind === 'mirror') return rule.axes === 'v' ? [[W - 1 - x, y]] : [[W - 1 - x, y], [x, H - 1 - y], [W - 1 - x, H - 1 - y]];
      if (rule.kind === 'rot4') { const out = []; let px = x, py = y; for (let r = 0; r < 3; r++) { [px, py] = [W - 1 - py, px]; out.push([px, py]); } return out; }
      return null;
    };
    let known = true;
    for (let y = hy; y < hy + hk && known; y++) for (let x = hx; x < hx + hk && known; x++) {
      if (rule.kind === 'period' || rule.kind === 'layers') {
        const ps = rule.kind === 'period' ? [rule.p] : [rule.a, rule.b];
        for (const [px, py] of ps) {
          let found = false;
          for (let yy = 0; yy < H && !found; yy++) for (let xx = 0; xx < W && !found; xx++) if (!inHole(xx, yy) && (xx - x) % px === 0 && (yy - y) % py === 0) found = true;
          if (!found) known = false;
        }
      } else if (!images(x, y).some(([a, b]) => !inHole(a, b))) known = false;
    }
    if (!known) continue;
    const answer = getPatch(grid, hx, hy, hk);
    const ak = patchKey(answer);
    if (new Set(answer.flat()).size < 2) continue;
    const C = { offset: [], turned: [], flipped: [], copied: [], changed: [] };
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      if ((!dx && !dy) || hx + dx < 0 || hy + dy < 0 || hx + dx + hk > W || hy + dy + hk > H) continue;
      C.offset.push({ P: getPatch(grid, hx + dx, hy + dy, hk), why: 'offset' });
    }
    let t = answer;
    for (let r = 0; r < 3; r++) { t = patchTurn(t); C.turned.push({ P: t, why: 'turned' }); }
    C.flipped.push({ P: patchFlip(answer), why: 'flipped' }, { P: patchVFlip(answer), why: 'flipped' });
    if (rule.kind === 'mirror' || rule.kind === 'rot4') {
      // The cells from the mirror spot, copied as they are instead of flipped.
      const [ix, iy] = rule.kind === 'rot4' ? [W - hy - hk, hx] : [W - hx - hk, hy];
      if (ix >= 0 && iy >= 0 && ix + hk <= W && iy + hk <= H) C.copied.push({ P: getPatch(grid, ix, iy, hk), why: 'copied' });
      if (rule.axes === 'vh') C.copied.push({ P: getPatch(grid, hx, H - hy - hk, hk), why: 'copied' });
    }
    const vals = [...new Set(grid.flat())];
    for (let i = 0; i < 8; i++) {
      const x = rng.int(0, hk - 1), y = rng.int(0, hk - 1);
      const P = answer.map((row) => row.slice());
      P[y][x] = rng.pick(vals.filter((v) => v !== answer[y][x]));
      C.changed.push({ P, why: 'changed' });
    }
    const groups = level <= 5 || level >= 9 ? [C.offset.slice(0, 2), C.turned.slice(0, 1), C.changed.slice(0, 1), C.flipped, C.offset, C.turned, C.changed]
      : [C.copied, C.flipped.slice(0, 1), C.turned.slice(0, 1), C.offset.slice(0, 1), C.changed.slice(0, 1), C.flipped, C.turned, C.offset];
    const wrong = pickDistinct(rng, groups.map((g) => g.filter((c) => patchKey(c.P) !== ak)), k - 1, [{ P: answer }], (a, b) => patchKey(a.P) === patchKey(b.P));
    if (wrong.length < k - 1) continue;
    const s = Math.min(36, Math.floor(300 / W));
    const stem = svg(W * s + 12, H * s + 12, gridMarkup(grid, 6, 6, s, hole), 'a design with a square piece missing');
    const items = [
      { html: patchSvg(answer), desc: `a piece of ${hk} by ${hk} squares`, correct: true, meta: { patch: answer } },
      ...wrong.map((w) => ({ html: patchSvg(w.P), desc: `a piece of ${hk} by ${hk} squares`, correct: false, meta: { patch: w.P, why: w.why } })),
    ];
    const kid = level <= 3;
    const WHY = [['offset', 'come from another spot of the design'], ['turned', 'are turned'], ['flipped', 'are flipped over'], ['copied', 'copy the matching part without mirroring it'], ['changed', 'have a square that does not fit']];
    const ruleWords = rule.kind === 'period' ? 'The design repeats the same small block over and over' : rule.kind === 'mirror' ? (rule.axes === 'v' ? 'The design is a mirror image of itself, left to right' : 'The design is a mirror image of itself, left to right and top to bottom') : rule.kind === 'rot4' ? 'The design looks the same after a quarter turn' : 'The colors repeat in one pattern and the dots in another';
    return finish(rng, {
      prompt: kid ? 'Which piece fills the gap?' : 'Which piece fills the gap so the design is complete?',
      stem,
      items,
      hint: kid ? 'Look at the squares around the gap. The pattern keeps going inside it.' : rule.kind === 'period' ? 'Find the small block that repeats, then fill the gap with it.' : rule.kind === 'layers' ? 'Look at the colors and the dots separately: each one repeats in its own way.' : 'Look for the symmetry of the whole design. The part that matches the gap is somewhere else, mirrored or turned.',
      explain: (L) => `${ruleWords}, so option ${L} fills the gap. The other pieces ${whyList(wrong, WHY)}.`,
      meta: { rule, grid: grid.map((row, y) => row.map((v, x) => (inHole(x, y) ? null : v))), hole },
    });
  }
}

// ---------------------------------------------------------------------------------------------
// 7. Fill the shape. A region and pieces are polyominoes ([[x, y], ...]).

/** All placements of a piece's orientations (turns, plus flips if allowed), as normalized cell lists. */
const ORIENT_CACHE = new Map();
function orientations(p, flips) {
  const ck = `${keyOf(p)}|${flips}`;
  if (!ORIENT_CACHE.has(ck)) {
    const keys = flips ? allKeys(p) : rotKeys(p);
    ORIENT_CACHE.set(ck, [...keys].map((k) => k.split(';').map((s) => s.split(',').map(Number))));
  }
  return ORIENT_CACHE.get(ck);
}
/**
 * Exact cover: can the pieces (each used once; or `copies` copies of pieces[0]) fill the region?
 * Cells are bits of a number (regions have at most 30 cells); each placement of a piece is a mask,
 * filed under its first cell in reading order, which must be the first empty cell when it is placed.
 */
function canFill(region, pieces, flips, copies = 0) {
  const area = pieces.reduce((a, p) => a + p.length, 0);
  if (copies ? pieces[0].length * copies !== region.length : area !== region.length) return false;
  const order = region.map((c) => [c[0], c[1]]).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  const n = order.length;
  const mx = Math.min(...order.map((c) => c[0])), my = Math.min(...order.map((c) => c[1]));
  const GW = Math.max(...order.map((c) => c[0])) - mx + 1, GH = Math.max(...order.map((c) => c[1])) - my + 1;
  const index = new Int8Array(GW * GH).fill(-1);
  order.forEach(([x, y], i) => { index[(y - my) * GW + x - mx] = i; });
  const at = (x, y) => (x < mx || y < my || x - mx >= GW || y - my >= GH ? -1 : index[(y - my) * GW + x - mx]);
  const full = n === 32 ? 0xffffffff : (2 ** n) - 1;
  const kinds = copies ? [pieces[0]] : pieces;
  const pk = kinds.map((p) => keyOf(p));
  // byFirst[i][cell]: masks of piece i's placements whose first cell is `cell`.
  const byFirst = kinds.map((p) => {
    const out = Array.from({ length: n }, () => []);
    for (const o of orientations(p, flips)) {
      const [ax, ay] = o[0];
      for (let c = 0; c < n; c++) {
        let mask = 0, ok = true;
        for (const [x, y] of o) {
          const j = at(x - ax + order[c][0], y - ay + order[c][1]);
          if (j < c) { ok = false; break; }
          mask |= 1 << j;
        }
        if (ok) out[c].push(mask >>> 0);
      }
    }
    return out;
  });
  const used = kinds.map(() => false);
  const go = (filled) => {
    if (filled === full) return true;
    let c = 0;
    while ((filled >>> c) & 1) c++;
    for (let i = 0; i < kinds.length; i++) {
      if (!copies && used[i]) continue;
      if (!copies && pk.slice(0, i).some((q, j) => !used[j] && q === pk[i])) continue;
      for (const m of byFirst[i][c]) {
        if ((filled & m) !== 0) continue;
        used[i] = true;
        if (go((filled | m) >>> 0)) return true;
        used[i] = false;
      }
    }
    return false;
  };
  return go(0);
}

/** A region made of pieces of the given sizes, grown one after another next to each other. */
function growRegion(rng, sizes, maxW, maxH) {
  for (let t = 0; t < 200; t++) {
    const taken = new Map();
    const pieces = [];
    let ok = true;
    let bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    for (const n of sizes) {
      const cells = [];
      const free = (x, y) => !taken.has(`${x},${y}`) && !has(cells, x, y);
      let start;
      if (!pieces.length) start = [0, 0];
      else {
        const edge = [];
        for (const key of taken.keys()) { const [x, y] = key.split(',').map(Number); for (const [dx, dy] of N4) if (free(x + dx, y + dy)) edge.push([x + dx, y + dy]); }
        start = rng.pick(edge);
      }
      cells.push(start);
      bx0 = Math.min(bx0, start[0]); bx1 = Math.max(bx1, start[0]); by0 = Math.min(by0, start[1]); by1 = Math.max(by1, start[1]);
      for (let g = 0; cells.length < n && g < 80; g++) {
        const [x, y] = rng.pick(cells), [dx, dy] = rng.pick(N4);
        if (!free(x + dx, y + dy)) continue;
        const nx = x + dx, ny = y + dy;
        if (Math.max(bx1, nx) - Math.min(bx0, nx) + 1 > maxW || Math.max(by1, ny) - Math.min(by0, ny) + 1 > maxH) continue;
        bx0 = Math.min(bx0, nx); bx1 = Math.max(bx1, nx); by0 = Math.min(by0, ny); by1 = Math.max(by1, ny);
        cells.push([x + dx, y + dy]);
      }
      if (cells.length < n) { ok = false; break; }
      cells.forEach((c) => taken.set(`${c[0]},${c[1]}`, pieces.length));
      pieces.push(cells);
    }
    if (!ok) continue;
    const region = [...taken.keys()].map((k) => k.split(',').map(Number));
    return { region: norm(region), pieces: pieces.map(norm) };
  }
  return null;
}
/** A region made of `copies` copies of one piece. */
function growCopies(rng, piece, copies, flips, maxW, maxH) {
  const ors = orientations(piece, flips);
  for (let t = 0; t < 200; t++) {
    const list = rng.pick(ors).map((c) => [c[0], c[1]]);
    const taken = new Set(list.map((c) => `${c[0]},${c[1]}`));
    let placed = 1;
    for (let g = 0; placed < copies && g < 200; g++) {
      const o = rng.pick(ors);
      const [ex, ey] = rng.pick(list), [dx, dy] = rng.pick(N4);
      const [ax, ay] = rng.pick(o);
      const cells = o.map(([x, y]) => [x - ax + ex + dx, y - ay + ey + dy]);
      if (cells.some(([x, y]) => taken.has(`${x},${y}`))) continue;
      const all = list.concat(cells);
      const w = Math.max(...all.map((c) => c[0])) - Math.min(...all.map((c) => c[0])) + 1;
      const h = Math.max(...all.map((c) => c[1])) - Math.min(...all.map((c) => c[1])) + 1;
      if (w > maxW || h > maxH) continue;
      cells.forEach(([x, y]) => { taken.add(`${x},${y}`); list.push([x, y]); });
      placed++;
    }
    if (placed === copies) return norm(list);
  }
  return null;
}
/** True if the region surrounds an empty cell. */
function hasHole(cs) {
  const [w, h] = bbox(cs);
  const n = norm(cs);
  const out = new Set();
  const st = [];
  for (let x = -1; x <= w; x++) for (let y = -1; y <= h; y++) if (x === -1 || y === -1 || x === w || y === h) { out.add(`${x},${y}`); st.push([x, y]); }
  while (st.length) { const [x, y] = st.pop(); for (const [dx, dy] of N4) { const nx = x + dx, ny = y + dy; if (nx < -1 || ny < -1 || nx > w || ny > h || out.has(`${nx},${ny}`) || has(n, nx, ny)) continue; out.add(`${nx},${ny}`); st.push([nx, ny]); } }
  return out.size + n.length < (w + 2) * (h + 2);
}

function regionMarkup(cs, ox, oy, s) {
  let out = cs.map(([x, y]) => `<rect x="${r1(ox + x * s)}" y="${r1(oy + y * s)}" width="${r1(s)}" height="${r1(s)}" fill="${pale('yellow')}" stroke="${LINE}" stroke-width="1"/>`).join('');
  out += cellEdges(cs, ox, oy, s, () => true, `stroke="${INK}" stroke-width="3" stroke-linecap="round"`);
  return out;
}
function pieceMarkup(cs, ox, oy, s, color) {
  return cs.map(([x, y]) => `<rect x="${r1(ox + x * s)}" y="${r1(oy + y * s)}" width="${r1(s)}" height="${r1(s)}" rx="2" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>`).join('');
}
const PIECE_COLORS = ['blue', 'red', 'green', 'orange', 'purple', 'yellow'];
/** A set of pieces side by side in one wide picture. */
function setSvg(pieces, s, label) {
  const gap = s * 0.7;
  const dims = pieces.map(bbox);
  const W = dims.reduce((a, d) => a + d[0] * s, 0) + gap * (pieces.length - 1) + 16;
  const H = Math.max(...dims.map((d) => d[1])) * s + 16;
  let x = 8, out = '';
  pieces.forEach((p, i) => { out += pieceMarkup(p, x, 8 + (H - 16 - dims[i][1] * s) / 2, s, PIECE_COLORS[i % 6]); x += dims[i][0] * s + gap; });
  return svg(W, H, out, label);
}

/**
 * Fill the shape. L1-5, L7-8, L10: which set of pieces fills the shape exactly (no gaps, no overlaps)?
 * L1 two pieces (3 or 4 squares), L2-3 three pieces, L4-5 three pieces of 3-4 squares, L7-8 four
 * pieces, L10 five pieces. Pieces may be turned; from L6 they may also be flipped over. Wrong sets:
 * at L1-3 a set with too many or too few squares; from L4 every set has the right number of squares,
 * with one or two pieces swapped for others of the same size or (when flips are not allowed) mirrored.
 * L6 and L9: which single piece fills the shape with N copies? (L6 four copies of a 3-4 square piece,
 * L9 four or five copies of a 4-5 square piece, flips allowed.) Options 3 (L1-2), 4 (L3-5), 5 (L6-9),
 * 6 (L10). Every answer and every wrong option is checked with an exact-cover search.
 */
function genTiling(rng, level) {
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 5, 6], level);
  const flips = level >= 6;
  for (;;) {
    if (level === 6 || level === 9) {
      const size = level === 6 ? rng.pick([3, 4]) : rng.pick([4, 5]);
      const copies = level === 6 ? 4 : rng.pick([4, 5]);
      const pool = polyominoes(size).filter((p) => Math.max(...bbox(p)) > 1 || size <= 3);
      const piece = rng.pick(pool);
      const region = growCopies(rng, piece, copies, flips, 6, 6);
      if (!region || hasHole(region)) continue;
      const others = [];
      for (const p of rng.shuffle(pool)) if (others.length < k - 1 && freeKey(p) !== freeKey(piece) && !canFill(region, [p], flips, copies)) others.push(p);
      if (others.length < k - 1) continue;
      const wrong = others.map((p) => rotN(p, rng.int(0, 3)));
      const shown = rotN(piece, rng.int(0, 3));
      const s = 22;
      const one = (p) => { const [w, h] = bbox(p); return svg(120, 120, pieceMarkup(p, (120 - w * s) / 2, (120 - h * s) / 2, s, 'blue'), `a piece of ${size} squares`); };
      const items = [
        { html: one(shown), desc: `a piece of ${size} squares`, correct: true, meta: { piece: shown } },
        ...wrong.map((p) => ({ html: one(p), desc: `a piece of ${size} squares`, correct: false, meta: { piece: p } })),
      ];
      const [rw, rh] = bbox(region);
      const rs = Math.min(34, Math.floor(260 / Math.max(rw, rh)));
      return finish(rng, {
        prompt: `Which piece can fill the shape exactly, using ${copies} copies of it? You may turn and flip the copies.`,
        stem: svg(rw * rs + 16, rh * rs + 16, regionMarkup(region, 8, 8, rs), `a shape of ${region.length} squares`),
        items,
        hint: 'Start in a corner or a narrow spot of the shape: only a few ways of placing a piece fit there.',
        explain: (L) => `${copies} copies of piece ${L} fill the shape with no gaps. No way of placing copies of the other pieces fills it.`,
        meta: { mode: 'copies', region, copies, flips },
      });
    }
    const sizes = byLevel([[2, 3], [2, 2, 3], [2, 3, 3], [3, 3, 4], [3, 4, 4], null, [3, 3, 4, 4], [3, 4, 4, 4], null, [3, 4, 4, 4, 5]], level);
    const g = growRegion(rng, rng.shuffle(sizes), level <= 3 ? 4 : 5, level <= 3 ? 3 : 5);
    if (!g || hasHole(g.region)) continue;
    const { region, pieces } = g;
    // Shown pieces are turned at random (and flipped, where flips are allowed).
    const show = (p) => rotN(flips && rng.chance(0.5) ? flipX(p) : p, rng.int(0, 3));
    const setKey2 = (ps) => ps.map(freeKey).sort().join('+') + (flips ? '' : `|${ps.map((p) => [...rotKeys(p)].sort()[0]).sort().join('+')}`);
    const keyed = (c) => { if (!c.key) c.key = setKey2(c.ps); return c.key; };
    const answer = rng.shuffle(pieces).map(show);
    const C = { area: [], swapped: [], mirrored: [] };
    for (let t = 0; t < 30; t++) {
      const i = rng.int(0, answer.length - 1);
      const n = answer[i].length;
      if (level <= 3 && t % 2 === 0) {
        const m = Math.max(1, n + rng.pick([-1, 1]));
        const alt = rng.pick(polyominoes(m));
        C.area.push({ ps: answer.map((p, j) => (j === i ? show(alt) : p)), why: 'area' });
      }
      const fk = freeKey(answer[i]);
      const same = polyominoes(n).filter((p) => freeKey(p) !== fk);
      if (same.length) C.swapped.push({ ps: answer.map((p, j) => (j === i ? show(rng.pick(same)) : p)), why: 'swapped' });
      if (!flips) {
        const mir = rotN(flipX(answer[i]), rng.int(0, 3));
        if (!rotKeys(answer[i]).has(keyOf(mir))) C.mirrored.push({ ps: answer.map((p, j) => (j === i ? mir : p)), why: 'mirrored' });
      }
    }
    // Some wrong sets change two pieces, so the right set is not simply the one most like the others.
    C.twice = C.swapped.slice(0, 10).map((c) => {
      const i = rng.int(0, c.ps.length - 1);
      const same = polyominoes(c.ps[i].length).filter((p) => freeKey(p) !== freeKey(c.ps[i]));
      if (!same.length) return null;
      return { ps: c.ps.map((p, j) => (j === i ? show(rng.pick(same)) : p)), why: 'swapped' };
    });
    const groups = level <= 3 ? [C.area.slice(0, 1), C.swapped.slice(0, 1), C.area, C.swapped]
      : flips ? [C.swapped.slice(0, 2), C.twice, C.swapped] : [C.mirrored.slice(0, 1), C.swapped.slice(0, 1), C.twice.slice(0, 1), C.mirrored, C.swapped, C.twice];
    const ak = setKey2(answer);
    // A wrong set must truly fail; the exact-cover check runs only for sets that would be picked.
    const tried = new Map();
    const fails = (c) => { const key = keyed(c); if (!tried.has(key)) tried.set(key, key !== ak && !canFill(region, c.ps, flips)); return tried.get(key); };
    const picked = pickDistinct(rng, groups, k - 1, [{ ps: answer }], (a, b) => keyed(a) === keyed(b), fails);
    if (picked.length < k - 1) continue;
    // Each set is shown in its own random order, so a piece's place and color say nothing.
    const wrong = picked.map((w) => ({ ...w, ps: rng.shuffle(w.ps) }));
    const all = [answer, ...wrong.map((w) => w.ps)];
    const s = Math.min(26, Math.floor(280 / Math.max(...all.map((ps) => ps.reduce((a, p) => a + bbox(p)[0] + 0.7, 0)))));
    const label = (ps) => `${plural(ps.length, 'piece')} of ${ps.map((p) => p.length).join(', ')} squares`;
    const items = [
      { html: setSvg(answer, s, label(answer)), desc: label(answer), correct: true, meta: { pieces: answer } },
      ...wrong.map((w) => ({ html: setSvg(w.ps, s, label(w.ps)), desc: label(w.ps), correct: false, meta: { pieces: w.ps, why: w.why } })),
    ];
    const [rw, rh] = bbox(region);
    const rs = Math.min(40, Math.floor(240 / Math.max(rw, rh)));
    const kid = level <= 3;
    const WHY = [['area', 'cover too many or too few squares'], ['swapped', 'have a piece that does not fit'], ['mirrored', 'need a piece flipped over, which is not allowed']];
    return finish(rng, {
      prompt: kid ? 'Which pieces fill the shape with no gaps? You may turn the pieces.' : flips ? 'Which set of pieces fills the shape exactly? You may turn and flip the pieces.' : 'Which set of pieces fills the shape exactly? You may turn the pieces, but not flip them over.',
      stem: svg(rw * rs + 16, rh * rs + 16, regionMarkup(region, 8, 8, rs), `a shape of ${region.length} squares`),
      items,
      hint: kid ? 'Count the squares in the shape and in the pieces first. Then try to place the pieces.' : 'Count the squares first. Then start with the piece that fits only one way, often in a corner.',
      explain: (L) => `The pieces of option ${L} fill all ${region.length} squares. The other sets ${whyList(wrong, WHY)}.`,
      layout: 'list',
      meta: { mode: 'set', region, flips },
    });
  }
}

export default withHiddenModels([
  { id: 'overlay', name: 'Overlay', family: FAMILY, generate: genOverlay },
  { id: 'fold_and_cut', name: 'Fold and cut', family: FAMILY, generate: genFoldCut },
  { id: 'cube_rotation', name: 'Same cube?', family: FAMILY, generate: genCubeTurn },
  { id: 'block_views', name: 'Block buildings', family: FAMILY, generate: genBlocks },
  { id: 'block_rotation', name: 'Turned blocks', family: FAMILY, generate: genBlockTurn },
  { id: 'pattern_completion', name: 'Missing piece', family: FAMILY, generate: genPattern },
  { id: 'tiling', name: 'Fill the shape', family: FAMILY, generate: genTiling },
]);

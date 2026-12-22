// Logic family: positions and clues, mini sudoku (Latin squares and variants), logic grids.
// Every puzzle is built from a random solution, then clues are added until a solver finds exactly
// one solution, then clues that are not needed are removed. Each puzzle carries `meta` (plain data)
// so the tests can check the answer with their own solver.

import { svg, shape, text, line, rect, esc, col, wordOption, numberOption, COLORS, INK, SUB, CELL, LINE, ACCENT } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth'];
const NUM_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six'];

/** All permutations of 0..n-1 (cached). */
const permCache = new Map();
function permutations(n) {
  if (permCache.has(n)) return permCache.get(n);
  const out = [];
  const a = [...Array(n).keys()];
  const rec = (k) => {
    if (k === n) { out.push(a.slice()); return; }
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

/** A small inline picture that sits in a line of text (fixed size, so stem CSS cannot stretch it). */
function inlineIcon(content, w = 24, h = 24) {
  return `<svg viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" style="width:1.25em;height:1.25em;vertical-align:-0.28em;display:inline-block" aria-hidden="true">${content}</svg>`;
}

/** Colored dot marker for an animal or item in clue text. */
const dot = (color) => inlineIcon(`<circle cx="12" cy="12" r="9" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>`);

/** A numbered clue list. Each clue is already-safe HTML. */
function clueList(items) {
  const lis = items.map((h) => `<li style="margin:0.25em 0">${h}</li>`).join('');
  return `<ol class="pz-clues" style="text-align:left;margin:0.6em auto 0;padding-left:1.6em;max-width:34em;line-height:1.45">${lis}</ol>`;
}

/** Wrap stem parts in one block. */
const stemBlock = (...parts) => `<div class="pz-logic">${parts.join('')}</div>`;

// ---------------------------------------------------------------------------
// 1. Positions and clues
// ---------------------------------------------------------------------------

const ANIMALS = ['cat', 'dog', 'fox', 'owl', 'bee', 'pig', 'hen', 'frog', 'duck', 'goat'];

/** Level knobs for positions_and_clues. */
function positionsLevel(level, rng) {
  switch (level) {
    case 1: return { n: 3, kind: 'row', kinds: ['at'] };
    case 2: return { n: 3, kind: 'row', kinds: ['at', 'justBefore'] };
    case 3: return { n: 3, kind: rng.pick(['row', 'stack']), kinds: ['at', 'justBefore', 'next'] };
    case 4: return { n: 4, kind: 'row', kinds: ['atEnd', 'next', 'justBefore', 'before'], late: ['at'] };
    case 5: return { n: 4, kind: rng.pick(['row', 'stack']), kinds: ['next', 'justBefore', 'before', 'between', 'notAt', 'atEnd'], late: ['at'] };
    case 6: return { n: 4, kind: rng.pick(['row', 'stack', 'table']), kinds: ['next', 'justBefore', 'before', 'between', 'notNext', 'notAt', 'across'], late: ['at'] };
    case 7: return { n: 5, kind: rng.pick(['row', 'stack']), kinds: ['next', 'justBefore', 'before', 'between', 'notNext', 'notAt'], late: ['at'], minimal: true };
    case 8: return { n: 5, kind: rng.pick(['row', 'stack', 'table']), kinds: ['next', 'justBefore', 'before', 'between', 'notNext', 'notAt', 'across'], late: ['at'], minimal: true };
    case 9: return { n: 6, kind: rng.pick(['row', 'stack', 'table']), kinds: ['next', 'justBefore', 'before', 'between', 'notNext', 'notAt', 'across'], late: ['at'], minimal: true };
    default: return { n: 6, kind: rng.pick(['row', 'stack', 'table']), kinds: ['before', 'between', 'notNext', 'notAt', 'next', 'across'], late: ['justBefore', 'at'], minimal: true };
  }
}

/**
 * Does a clue hold for an order? pos[a] is the spot of animal a.
 * Spots: row 0 = far left; stack 0 = top; table seats 0..n-1 clockwise, seat n-1 next to seat 0.
 */
export function positionClueHolds(cl, pos, n, kind) {
  const adj = (x, y) => {
    const d = Math.abs(pos[x] - pos[y]);
    return kind === 'table' ? d === 1 || d === n - 1 : d === 1;
  };
  switch (cl.k) {
    case 'at': return pos[cl.a] === cl.p;
    case 'notAt': return pos[cl.a] !== cl.p;
    case 'atEnd': return pos[cl.a] === 0 || pos[cl.a] === n - 1;
    case 'next': return adj(cl.a, cl.b);
    case 'notNext': return !adj(cl.a, cl.b);
    case 'justBefore': return pos[cl.b] === pos[cl.a] + 1;
    case 'before': return pos[cl.a] < pos[cl.b];
    case 'between': return (pos[cl.b] < pos[cl.a] && pos[cl.a] < pos[cl.c]) || (pos[cl.c] < pos[cl.a] && pos[cl.a] < pos[cl.b]);
    case 'across': return Math.abs(pos[cl.a] - pos[cl.b]) === n / 2;
    default: throw new Error(`unknown clue ${cl.k}`);
  }
}

/** Every true clue of the allowed kinds for the order `pos`. */
function positionCandidates(kinds, pos, n, kind) {
  const out = [];
  const order = []; // order[spot] = animal
  pos.forEach((p, a) => { order[p] = a; });
  for (const k of kinds) {
    if (kind === 'table' && ['atEnd', 'justBefore', 'before', 'between'].includes(k)) continue;
    if (k === 'across' && (kind !== 'table' || n % 2)) continue;
    for (let a = 0; a < n; a++) {
      if (k === 'at') out.push({ k, a, p: pos[a] });
      if (k === 'atEnd' && (pos[a] === 0 || pos[a] === n - 1)) out.push({ k, a });
      // Seat numbers at a table are only anchors, so "not in seat 4" clues are left out there.
      if (k === 'notAt' && kind !== 'table') for (let p = 0; p < n; p++) if (p !== pos[a] && (p === 0 || p === n - 1 || n <= 4)) out.push({ k, a, p });
      for (let b = 0; b < n; b++) {
        if (b === a) continue;
        const cl = { k, a, b };
        if (['next', 'notNext', 'across'].includes(k) && a > b) continue;
        if (['next', 'notNext', 'justBefore', 'before', 'across'].includes(k) && positionClueHolds(cl, pos, n, kind)) out.push(cl);
        if (k === 'between') {
          for (let c = b + 1; c < n; c++) {
            if (c === a) continue;
            const bc = { k, a, b, c };
            if (positionClueHolds(bc, pos, n, kind)) out.push(bc);
          }
        }
      }
    }
  }
  return out;
}

/** Orders (as pos arrays) that satisfy every clue. */
function positionSolutions(clues, n, kind, list = permutations(n)) {
  return list.filter((pos) => clues.every((cl) => positionClueHolds(cl, pos, n, kind)));
}

/** Words for a spot, used in clues and the question. */
function spotWords(p, n, kind) {
  if (kind === 'row') {
    if (p === 0) return 'on the far left';
    if (p === n - 1) return 'on the far right';
    if (n === 3) return 'in the middle';
    return `in spot ${p + 1}`;
  }
  if (kind === 'stack') {
    if (p === 0) return 'on top';
    if (p === n - 1) return 'at the bottom';
    if (n === 3) return 'in the middle';
    return `${ORD[p]} from the top`;
  }
  return `in seat ${p + 1}`;
}

/** One clue as HTML with animal markers. */
function positionClueHtml(cl, names, colors, n, kind) {
  const A = (i, first) => `${dot(colors[i])} <b>${first ? 'The' : 'the'} ${esc(names[i])}</b>`;
  const be = kind === 'table' ? 'sits' : 'is';
  const notBe = kind === 'table' ? 'does not sit' : 'is not';
  switch (cl.k) {
    case 'at': return `${A(cl.a, true)} ${be} ${spotWords(cl.p, n, kind)}.`;
    case 'notAt': return `${A(cl.a, true)} ${notBe} ${spotWords(cl.p, n, kind)}.`;
    case 'atEnd': return kind === 'stack' ? `${A(cl.a, true)} is on top or at the bottom.` : `${A(cl.a, true)} is at one end of the row.`;
    case 'next': return `${A(cl.a, true)} ${be} next to ${A(cl.b)}.`;
    case 'notNext': return `${A(cl.a, true)} ${notBe} next to ${A(cl.b)}.`;
    case 'justBefore': return kind === 'stack' ? `${A(cl.a, true)} is just above ${A(cl.b)}.` : `${A(cl.a, true)} is just left of ${A(cl.b)}.`;
    case 'before': return kind === 'stack' ? `${A(cl.a, true)} is somewhere above ${A(cl.b)}.` : `${A(cl.a, true)} is somewhere left of ${A(cl.b)}.`;
    case 'between': return `${A(cl.a, true)} is somewhere between ${A(cl.b)} and ${A(cl.c)}.`;
    case 'across': return `${A(cl.a, true)} sits across the table from ${A(cl.b)}.`;
    default: return '';
  }
}

/** Picture of the empty spots with the asked one marked. */
function positionPicture(n, kind, ask, names, colors) {
  const cast = names.map((nm, i) => `${dot(colors[i])} ${esc(nm)}`).join('&nbsp;&nbsp; ');
  const castHtml = `<p class="pz-cast" style="margin:0 0 0.4em">${cast}</p>`;
  const slot = (x, y, w, h, i) => i === ask
    ? rect(x, y, w, h, { stroke: ACCENT, sw: 3, rx: 8, dash: '6 4', fill: CELL }) + text(x + w / 2, y + h / 2, '?', { size: h * 0.55, color: ACCENT })
    : rect(x, y, w, h, { stroke: SUB, sw: 2, rx: 8, fill: CELL });
  let pic;
  if (kind === 'row') {
    const w = Math.min(64, 300 / n - 10), h = 56, gap = 10;
    const total = n * w + (n - 1) * gap, x0 = (340 - total) / 2;
    let c = '';
    for (let i = 0; i < n; i++) {
      const x = x0 + i * (w + gap);
      c += slot(x, 22, w, h, i) + text(x + w / 2, 94, String(i + 1), { size: 14, color: SUB, weight: 600 });
    }
    c += text(x0, 8, 'left', { size: 13, color: SUB, weight: 600, anchor: 'start' }) + text(x0 + total, 8, 'right', { size: 13, color: SUB, weight: 600, anchor: 'end' });
    pic = svg(340, 104, c, `A row of ${n} spots, numbered 1 to ${n} from left to right. Spot ${ask + 1} is marked with a question mark.`);
  } else if (kind === 'stack') {
    const w = 110, h = n <= 4 ? 40 : 34, gap = 6;
    const total = n * h + (n - 1) * gap;
    let c = text(170, 10, 'top', { size: 13, color: SUB, weight: 600 });
    for (let i = 0; i < n; i++) c += slot(115, 22 + i * (h + gap), w, h, i);
    c += text(170, 22 + total + 14, 'bottom', { size: 13, color: SUB, weight: 600 });
    pic = svg(340, total + 46, c, `A stack of ${n} boxes from top to bottom. Box ${ask + 1} from the top is marked with a question mark.`);
  } else {
    const cx = 170, cy = 110, R = 78, r = 22;
    let c = `<circle cx="${cx}" cy="${cy}" r="${R - 36}" fill="${CELL}" stroke="${SUB}" stroke-width="2"/>`;
    for (let i = 0; i < n; i++) {
      const a = (-90 + (360 * i) / n) * Math.PI / 180;
      const x = cx + R * Math.cos(a), y = cy + R * Math.sin(a);
      c += i === ask
        ? `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${CELL}" stroke="${ACCENT}" stroke-width="3" stroke-dasharray="6 4"/>` + text(x, y, '?', { size: 22, color: ACCENT })
        : `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${CELL}" stroke="${SUB}" stroke-width="2"/>` + text(x, y, String(i + 1), { size: 16, color: SUB, weight: 600 });
    }
    c += text(cx, cy, 'table', { size: 12, color: SUB, weight: 600 });
    pic = svg(340, 220, c, `A round table with ${n} seats numbered 1 to ${n} going clockwise. Seat ${ask + 1} is marked with a question mark.`);
  }
  return castHtml + pic;
}

/**
 * Positions and clues. Animals stand in a row, a stack, or around a table; numbered clues fix one order.
 * Knobs: 1-3 three animals and direct clues (at a spot, just left of); 4-6 four animals and indirect clues
 * (next to, somewhere left of, between, not at); 7-10 five or six animals, negative clues, direct "at" clues
 * only when nothing else works, and a minimal clue set (every clue is needed).
 */
function generatePositions(rng, level) {
  const cfg = positionsLevel(level, rng);
  const { n, kind } = cfg;
  const names = rng.sample(ANIMALS, n);
  const colors = rng.sample(COLORS, n);
  const order = rng.shuffle([...Array(n).keys()]); // order[spot] = animal
  const pos = [];
  order.forEach((a, p) => { pos[a] = p; });

  const pool = rng.shuffle(positionCandidates(cfg.kinds, pos, n, kind));
  const late = rng.shuffle(positionCandidates(cfg.late || [], pos, n, kind));
  let alive = permutations(n);
  const clues = [];
  for (const cl of [...pool, ...late]) {
    if (alive.length === 1) break;
    const next = alive.filter((p) => positionClueHolds(cl, p, n, kind));
    if (next.length < alive.length) { clues.push(cl); alive = next; }
  }
  if (alive.length !== 1) throw new Error('positions: clue pool did not fix one order');
  // Remove clues that are not needed. Direct clues go first so harder puzzles keep the indirect ones.
  const tryOrder = rng.shuffle(clues.map((_, i) => i)).sort((x, y) => (clues[y].k === 'at') - (clues[x].k === 'at'));
  const keep = new Set(clues.map((_, i) => i));
  for (const i of tryOrder) {
    keep.delete(i);
    const rest = clues.filter((_, j) => keep.has(j));
    if (positionSolutions(rest, n, kind).length !== 1) keep.add(i);
  }
  const finalClues = rng.shuffle(clues.filter((_, j) => keep.has(j)));

  // Ask about a spot that no clue names directly, if there is one.
  const direct = new Set(finalClues.filter((c) => c.k === 'at').map((c) => c.p));
  const open = [...Array(n).keys()].filter((p) => !direct.has(p));
  const ask = rng.pick(open.length ? open : [...Array(n).keys()]);
  const who = order[ask];

  const optionOrder = rng.shuffle([...Array(n).keys()]);
  const options = optionOrder.map((a) => ({ html: wordOption(names[a]), label: names[a] }));
  const answer = optionOrder.indexOf(who);

  const where = kind === 'table' ? `sits in seat ${ask + 1}` : `is ${spotWords(ask, n, kind)}`;
  const setting = kind === 'row' ? `${cap(NUM_WORDS[n])} animals stand in a row.`
    : kind === 'stack' ? `${cap(NUM_WORDS[n])} animals sit in a stack of boxes, one in each box.`
      : `${cap(NUM_WORDS[n])} animals sit around a round table. The seats are numbered clockwise.`;
  const prompt = level <= 3
    ? `${setting} Read the clues. Who ${where}?`
    : `${setting} Use all the clues. Who ${where}?`;
  const orderWords = order.map((a) => names[a]).join(', ');
  const dirWords = kind === 'row' ? 'from left to right' : kind === 'stack' ? 'from top to bottom' : 'from seat 1 clockwise';
  const firstDirect = finalClues.find((c) => c.k === 'at' || c.k === 'atEnd');
  const hint = level <= 3
    ? 'Start with a clue that tells you exactly where one animal is. Then place the others.'
    : firstDirect
      ? 'Start with the clue that pins one animal down, then test each place that is left for the others.'
      : kind === 'table'
        ? 'Put one animal in a seat, then try each choice for its neighbors and cross out the ones that break a clue.'
        : 'Try the animals that have only a few possible places first. A "not" clue removes choices.';
  const explanation = `The only order that fits every clue is ${orderWords} (${dirWords}). So the ${names[who]} ${where}.`;

  const stem = stemBlock(positionPicture(n, kind, ask, names, colors), clueList(finalClues.map((c) => positionClueHtml(c, names, colors, n, kind))));
  return {
    prompt, stem, options, answer, hint, explanation, layout: 'row',
    meta: { n, kind, names, clues: finalClues, ask, answerName: names[who] },
  };
}

// ---------------------------------------------------------------------------
// 2. Mini sudoku: Latin squares, sudoku with boxes, greater-than signs, sum cages
// ---------------------------------------------------------------------------

/**
 * Build the constraint model for a grid puzzle.
 * spec: { n, box: [bw, bh] | null, ineqs: [[i, j]] meaning value(i) < value(j), cages: [{ cells, sum }] }.
 */
function gridModel(spec) {
  const { n, box = null, ineqs = [], cages = [] } = spec;
  const N = n * n;
  const peers = [];
  for (let i = 0; i < N; i++) {
    const r = Math.floor(i / n), c = i % n;
    const s = new Set();
    for (let k = 0; k < n; k++) { s.add(r * n + k); s.add(k * n + c); }
    if (box) {
      const [bw, bh] = box;
      const br = Math.floor(r / bh) * bh, bc = Math.floor(c / bw) * bw;
      for (let y = br; y < br + bh; y++) for (let x = bc; x < bc + bw; x++) s.add(y * n + x);
    }
    s.delete(i);
    peers.push([...s]);
  }
  const less = Array.from({ length: N }, () => []); // cells that must be bigger than i
  const more = Array.from({ length: N }, () => []); // cells that must be smaller than i
  for (const [a, b] of ineqs) { less[a].push(b); more[b].push(a); }
  const cageOf = new Array(N).fill(-1);
  cages.forEach((cg, k) => cg.cells.forEach((i) => { cageOf[i] = k; }));
  return { n, N, peers, less, more, cages, cageOf, full: (1 << (n + 1)) - 2 };
}

const bitCount = (m) => { let c = 0; while (m) { m &= m - 1; c++; } return c; };

/** Allowed values (bitmask) for empty cell i given the current grid. */
function allowed(model, grid, i) {
  const { n, peers, less, more, cages, cageOf } = model;
  let m = model.full;
  for (const p of peers[i]) if (grid[p]) m &= ~(1 << grid[p]);
  if (!m) return 0;
  let lo = 1, hi = n;
  for (const j of less[i]) if (grid[j]) hi = Math.min(hi, grid[j] - 1); else hi = Math.min(hi, n - 1);
  for (const j of more[i]) if (grid[j]) lo = Math.max(lo, grid[j] + 1); else lo = Math.max(lo, 2);
  const k = cageOf[i];
  if (k >= 0) {
    const cg = cages[k];
    let s = 0, empty = 0;
    for (const c of cg.cells) if (grid[c]) s += grid[c]; else empty++;
    const rest = empty - 1;
    lo = Math.max(lo, cg.sum - s - rest * n);
    hi = Math.min(hi, cg.sum - s - rest);
  }
  if (lo > hi) return 0;
  const range = ((1 << (hi + 1)) - 1) & ~((1 << lo) - 1);
  return m & range;
}

/**
 * Count solutions up to `limit`. grid: array of N values (0 = empty), changed in place and restored.
 * With `rng`, values are tried in random order and the first solution is returned (for building a random grid).
 */
function solveGrid(model, grid, limit = 2, rng = null) {
  let count = 0;
  let first = null;
  const rec = () => {
    let best = -1, bestMask = 0, bestCount = 99;
    for (let i = 0; i < model.N; i++) {
      if (grid[i]) continue;
      const m = allowed(model, grid, i);
      const c = bitCount(m);
      if (c === 0) return;
      if (c < bestCount) { best = i; bestMask = m; bestCount = c; if (c === 1) break; }
    }
    if (best < 0) {
      count++;
      if (!first) first = grid.slice();
      return;
    }
    let vals = [];
    for (let v = 1; v <= model.n; v++) if (bestMask & (1 << v)) vals.push(v);
    if (rng) vals = rng.shuffle(vals);
    for (const v of vals) {
      grid[best] = v;
      rec();
      grid[best] = 0;
      if (count >= limit) return;
    }
  };
  rec();
  return { count, first };
}

/**
 * In which round of simple single-cell reasoning (naked and hidden singles in rows, columns, boxes, with
 * cage sums limiting each cell) the cell gets fixed. Greater-than signs are left out on purpose.
 */
function singlesRound(model, start, cell, box) {
  const { n, N } = model;
  const g = start.slice();
  const plain = gridModel({ n, box, cages: model.cages });
  const houses = [];
  for (let r = 0; r < n; r++) houses.push([...Array(n).keys()].map((c) => r * n + c));
  for (let c = 0; c < n; c++) houses.push([...Array(n).keys()].map((r) => r * n + c));
  if (box) {
    const [bw, bh] = box;
    for (let by = 0; by < n; by += bh) for (let bx = 0; bx < n; bx += bw) {
      const h = [];
      for (let y = by; y < by + bh; y++) for (let x = bx; x < bx + bw; x++) h.push(y * n + x);
      houses.push(h);
    }
  }
  for (let round = 1; round <= 12; round++) {
    const fix = new Map();
    for (let i = 0; i < N; i++) {
      if (g[i]) continue;
      const m = allowed(plain, g, i);
      if (bitCount(m) === 1) fix.set(i, Math.log2(m));
    }
    for (const h of houses) {
      for (let v = 1; v <= n; v++) {
        if (h.some((i) => g[i] === v)) continue;
        const spots = h.filter((i) => !g[i] && (allowed(plain, g, i) & (1 << v)));
        if (spots.length === 1) fix.set(spots[0], v);
      }
    }
    if (fix.has(cell)) return round;
    if (!fix.size) return Infinity;
    for (const [i, v] of fix) g[i] = v;
  }
  return Infinity;
}

/** Level knobs for mini_sudoku. Each entry: variant, size, boxes, givens target, star rule. */
function sudokuLevel(level, rng) {
  const L = (variant, n, extra = {}) => ({ variant, n, box: null, signs: 0, ...extra });
  switch (level) {
    case 1: return L('latin', 3, { givens: 6, star: 'row' });
    case 2: return L('latin', 3, { givens: 4, star: 'rowcol' });
    case 3: return L('latin', 4, { givens: 9, star: 'rowcol' });
    case 4: return rng.pick([L('sudoku', 4, { box: [2, 2], givens: 7, star: 'house' }), L('latin', 4, { givens: 7, star: 'rowcol' })]);
    case 5: return rng.pick([
      L('sudoku', 4, { box: [2, 2], givens: 5, star: 'any' }),
      L('greater', 4, { signs: 0.45, givens: 3, star: 'any' }),
      L('sum', 3, { givens: 0, star: 'any', cageMax: 2 }),
    ]);
    case 6: return rng.pick([
      L('greater', 4, { signs: 0.4, givens: 2, star: 'any' }),
      L('sum', 4, { box: [2, 2], givens: 1, star: 'any', cageMax: 3 }),
      L('latin', 5, { givens: 13, star: 'rowcol' }),
    ]);
    case 7: return rng.pick([
      L('sudoku', 6, { box: [3, 2], givens: 16, star: 'deep', depth: 2 }),
      L('greater', 5, { signs: 0.4, givens: 5, star: 'deep', depth: 2 }),
      L('sum', 4, { box: [2, 2], givens: 0, star: 'deep', depth: 2, cageMax: 3 }),
    ]);
    case 8: return rng.pick([
      L('sudoku', 6, { box: [3, 2], givens: 13, star: 'deep', depth: 2 }),
      L('greater', 5, { signs: 0.35, givens: 3, star: 'deep', depth: 2 }),
      L('sum', 5, { givens: 2, star: 'deep', depth: 2, cageMax: 3 }),
    ]);
    case 9: return rng.pick([
      L('sudoku', 6, { box: [3, 2], givens: 10, star: 'deep', depth: 3 }),
      L('greater', 5, { signs: 0.35, givens: 1, star: 'deep', depth: 3, pruneSigns: true }),
      L('sum', 6, { box: [3, 2], givens: 2, star: 'deep', depth: 3, cageMax: 3 }),
    ]);
    default: return rng.pick([
      L('sudoku', 6, { box: [3, 2], givens: 8, star: 'deep', depth: 3 }),
      L('greater', 6, { signs: 0.35, givens: 2, star: 'deep', depth: 3, pruneSigns: true }),
      L('sum', 6, { box: [3, 2], givens: 0, star: 'deep', depth: 3, cageMax: 3 }),
    ]);
  }
}

/** Split the grid into random cages of side-touching cells, mostly up to maxSize; a lone cell joins a neighboring cage, so a cage can be larger and none has 1 cell. */
function randomCages(rng, n, sol, maxSize) {
  const N = n * n;
  const taken = new Array(N).fill(false);
  const cages = [];
  for (const start of rng.shuffle([...Array(N).keys()])) {
    if (taken[start]) continue;
    const size = maxSize === 2 ? 2 : rng.pick([2, 2, 3, 3, 2]);
    const cells = [start];
    taken[start] = true;
    while (cells.length < size) {
      const nb = [];
      for (const c of cells) {
        const r = Math.floor(c / n), k = c % n;
        for (const [dr, dk] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const rr = r + dr, kk = k + dk;
          if (rr >= 0 && rr < n && kk >= 0 && kk < n && !taken[rr * n + kk]) nb.push(rr * n + kk);
        }
      }
      if (!nb.length) break;
      const pick = rng.pick(nb);
      taken[pick] = true;
      cells.push(pick);
    }
    cages.push(cells);
  }
  // A 1-cell cage gives its number away: join each one to its smallest neighboring cage.
  const cageOf = new Array(N).fill(-1);
  cages.forEach((cells, k) => cells.forEach((c) => { cageOf[c] = k; }));
  cages.forEach((cells, k) => {
    if (cells.length !== 1) return;
    const c = cells[0], r = Math.floor(c / n), col = c % n;
    let best = -1;
    for (const [dr, dk] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const rr = r + dr, kk = col + dk;
      if (rr < 0 || rr >= n || kk < 0 || kk >= n) continue;
      const o = cageOf[rr * n + kk];
      if (o !== k && (best < 0 || cages[o].length < cages[best].length)) best = o;
    }
    cages[best].push(c);
    cageOf[c] = best;
    cages[k] = [];
  });
  return cages.filter((cells) => cells.length).map((cells) => ({
    cells: cells.sort((a, b) => a - b),
    sum: cells.reduce((s, c) => s + sol[c], 0),
  }));
}

/** Set of given values that a cell's houses show (row, column, and box if asked). */
function seenValues(n, box, givens, cell, withBox) {
  const r = Math.floor(cell / n), c = cell % n;
  const seen = new Set();
  for (let k = 0; k < n; k++) {
    if (givens[r * n + k]) seen.add(givens[r * n + k]);
    if (givens[k * n + c]) seen.add(givens[k * n + c]);
  }
  if (withBox && box) {
    const [bw, bh] = box;
    const br = Math.floor(r / bh) * bh, bc = Math.floor(c / bw) * bw;
    for (let y = br; y < br + bh; y++) for (let x = bc; x < bc + bw; x++) if (givens[y * n + x]) seen.add(givens[y * n + x]);
  }
  return seen;
}

/** Cells that fit the star rule of the level. */
function starCandidates(cfg, model, givens, rowGiven) {
  const { n, box } = cfg;
  const out = [];
  for (let i = 0; i < n * n; i++) {
    if (givens[i]) continue;
    // A star alone in a sum cage would be given away by the cage's sum.
    const cg = model.cageOf[i];
    if (cg >= 0 && model.cages[cg].cells.length === 1) continue;
    const r = Math.floor(i / n), c = i % n;
    const rowFull = rowGiven(r) === n - 1;
    let colCount = 0;
    for (let k = 0; k < n; k++) if (givens[k * n + c]) colCount++;
    const rc = seenValues(n, box, givens, i, false).size === n - 1;
    const house = seenValues(n, box, givens, i, true).size === n - 1;
    let ok;
    switch (cfg.star) {
      case 'row': ok = rowFull; break;
      case 'rowcol': ok = rc && !rowFull && colCount < n - 1; break;
      case 'house': ok = house && !rc; break;
      case 'any': ok = !rowFull && colCount < n - 1; break;
      default: ok = !rc && !house && singlesRound(model, givens, i, box) >= cfg.depth;
    }
    if (ok) out.push(i);
  }
  return out;
}

/** Build one grid puzzle: random solution, signs or cages, givens removed while the solution stays unique. */
function buildGrid(rng, cfg) {
  const { n, box } = cfg;
  const N = n * n;
  const sol = solveGrid(gridModel({ n, box }), new Array(N).fill(0), 1, rng).first;
  let ineqs = [];
  if (cfg.variant === 'greater') {
    for (let i = 0; i < N; i++) {
      const r = Math.floor(i / n), c = i % n;
      for (const j of [c < n - 1 ? i + 1 : -1, r < n - 1 ? i + n : -1]) {
        if (j >= 0 && rng.chance(cfg.signs)) ineqs.push(sol[i] < sol[j] ? [i, j] : [j, i]);
      }
    }
  }
  const cages = cfg.variant === 'sum' ? randomCages(rng, n, sol, cfg.cageMax) : [];
  const givens = sol.slice();
  let model = gridModel({ n, box, ineqs, cages });
  if (solveGrid(model, givens.slice()).count !== 1) return null;
  let left = N;
  for (const i of rng.shuffle([...Array(N).keys()])) {
    if (left <= cfg.givens) break;
    givens[i] = 0;
    if (solveGrid(model, givens.slice()).count === 1) left--;
    else givens[i] = sol[i];
  }
  if (cfg.pruneSigns) {
    for (const s of rng.shuffle(ineqs.slice())) {
      const fewer = ineqs.filter((x) => x !== s);
      const m = gridModel({ n, box, ineqs: fewer, cages });
      if (solveGrid(m, givens.slice()).count === 1) { ineqs = fewer; model = m; }
    }
  }
  return { sol, givens, ineqs, cages, model };
}

/** Draw the grid with givens, star, boxes, signs and cages. */
function drawGrid(cfg, g, star) {
  const { n, box, variant } = cfg;
  const gap = variant === 'greater' ? 20 : 0;
  const s = Math.min(n <= 3 ? 70 : n === 4 ? 62 : n === 5 ? 54 : 48, (320 - (n - 1) * gap) / n);
  const total = n * s + (n - 1) * gap;
  const ox = (340 - total) / 2, oy = 10;
  const X = (c) => ox + c * (s + gap), Y = (r) => oy + r * (s + gap);
  let c = '';
  for (let i = 0; i < n * n; i++) {
    const r = Math.floor(i / n), k = i % n;
    if (gap) c += rect(X(k), Y(r), s, s, { fill: CELL, stroke: INK, sw: 2, rx: 6 });
    else c += rect(X(k), Y(r), s, s, { fill: CELL, stroke: LINE, sw: 1.5 });
  }
  if (!gap) {
    // Outer border and box lines.
    c += rect(ox, oy, total, total, { stroke: INK, sw: 3 });
    if (box) {
      const [bw, bh] = box;
      for (let k = bw; k < n; k += bw) c += line(X(k), oy, X(k), oy + total, { sw: 3 });
      for (let r = bh; r < n; r += bh) c += line(ox, Y(r), ox + total, Y(r), { sw: 3 });
    }
  }
  // Cages: dashed borders inside the cells, with the sum in the top-left corner (drawn last, over the star).
  let labels = '';
  if (g.cages.length) {
    const ins = 5;
    const cageOf = g.model.cageOf;
    g.cages.forEach((cg, idx) => {
      for (const i of cg.cells) {
        const r = Math.floor(i / n), k = i % n;
        const same = (rr, kk) => rr >= 0 && rr < n && kk >= 0 && kk < n && cageOf[rr * n + kk] === idx;
        const x0 = X(k), y0 = Y(r), x1 = x0 + s, y1 = y0 + s;
        const L = !same(r, k - 1), R = !same(r, k + 1), T = !same(r - 1, k), B = !same(r + 1, k);
        const o = { color: INK, sw: 1.6, dash: '4 3' };
        if (T) c += line(L ? x0 + ins : x0, y0 + ins, R ? x1 - ins : x1, y0 + ins, o);
        if (B) c += line(L ? x0 + ins : x0, y1 - ins, R ? x1 - ins : x1, y1 - ins, o);
        if (L) c += line(x0 + ins, T ? y0 + ins : y0, x0 + ins, B ? y1 - ins : y1, o);
        if (R) c += line(x1 - ins, T ? y0 + ins : y0, x1 - ins, B ? y1 - ins : y1, o);
      }
      const f = cg.cells[0];
      const fr = Math.floor(f / n), fk = f % n;
      labels += `<rect x="${(X(fk) + ins + 1).toFixed(1)}" y="${(Y(fr) + ins + 1).toFixed(1)}" width="${(String(cg.sum).length * 8 + 6)}" height="15" fill="${CELL}"/>`;
      labels += text(X(fk) + ins + 4, Y(fr) + ins + 9, String(cg.sum), { size: 13, anchor: 'start', weight: 700 });
    });
  }
  // Greater-than signs in the gaps. The open side faces the bigger number.
  for (const [a, b] of g.ineqs) {
    const ra = Math.floor(a / n), ka = a % n, rb = Math.floor(b / n), kb = b % n;
    const o = `fill="none" stroke="${INK}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"`;
    if (ra === rb) {
      const x = X(Math.min(ka, kb)) + s + gap / 2, y = Y(ra) + s / 2;
      const d = ka < kb ? 1 : -1; // a < b with a on the left: "<" opens to the right
      c += `<polyline points="${x + 4 * d},${y - 6} ${x - 4 * d},${y} ${x + 4 * d},${y + 6}" ${o}/>`;
    } else {
      const x = X(ka) + s / 2, y = Y(Math.min(ra, rb)) + s + gap / 2;
      const d = ra < rb ? 1 : -1; // smaller on top: opens downward
      c += `<polyline points="${x - 6},${y + 4 * d} ${x},${y - 4 * d} ${x + 6},${y + 4 * d}" ${o}/>`;
    }
  }
  for (let i = 0; i < n * n; i++) {
    const r = Math.floor(i / n), k = i % n;
    // In a cage grid numbers and the star sit lower and smaller so the corner sum stays clear.
    const caged = g.cages.length > 0;
    const cx = X(k) + s / 2, cy = Y(r) + (caged ? s * 0.62 : s / 2);
    if (g.givens[i]) c += text(caged ? X(k) + s * 0.56 : cx, cy, String(g.givens[i]), { size: s * (caged ? 0.42 : 0.48) });
    if (i === star) c += caged
      ? shape('star', X(k) + s * 0.56, cy, s * 0.22, { color: 'yellow', sw: 2 })
      : shape('star', cx, cy, s * 0.28, { color: 'yellow', sw: 2 });
  }
  c += labels;
  const kindWords = variant === 'greater' ? ' with greater-than signs' : variant === 'sum' ? ' with sum cages' : box ? ` with ${box[0]} by ${box[1]} boxes` : '';
  const label = `A ${n} by ${n} number grid${kindWords}. Row ${Math.floor(star / n) + 1}, column ${(star % n) + 1} has a star.`;
  return svg(340, total + 20, c, label);
}

/**
 * Mini sudoku. A star marks one empty cell; which number goes there?
 * Knobs: 1 = 3x3 Latin square, star's row has the other two numbers; 2-3 = star found from its row and
 * column together (3x3, then 4x4); 4 = 4x4 sudoku with 2x2 boxes; 5-6 = greater-than signs, Sumdoku cages,
 * 5x5 squares; 7-10 = 6x6 sudoku with 2x3 boxes, 5x5 and 6x6 greater-than grids, Sumdoku with few or no
 * givens. From level 7 the star is never forced by its own row and column; at 9-10 simple single-cell
 * reasoning needs at least three rounds (or the signs and cages) to reach it.
 */
function generateSudoku(rng, level) {
  let cfg, g, star;
  for (let attempt = 0; attempt < 60; attempt++) {
    cfg = sudokuLevel(level, rng);
    g = buildGrid(rng, cfg);
    if (!g) continue;
    const rowGiven = (r) => g.givens.slice(r * cfg.n, r * cfg.n + cfg.n).filter(Boolean).length;
    const cands = starCandidates(cfg, g.model, g.givens, rowGiven);
    if (cands.length) { star = rng.pick(cands); break; }
    g = null;
  }
  if (!g) throw new Error(`mini_sudoku level ${level}: no puzzle found`);
  const { n, box, variant } = cfg;
  const value = g.sol[star];
  const options = [...Array(n).keys()].map((k) => ({ html: numberOption(k + 1), label: String(k + 1) }));
  const answer = value - 1;
  const nums = n === 3 ? '1, 2 and 3' : `1 to ${n}`;
  const rule = level <= 3
    ? `Each row and each column has ${nums}, one time each.`
    : box ? `Each row, column and thick-lined box has ${nums} once.` : `Each row and column has ${nums} once.`;
  const extra = variant === 'greater' ? ' The open side of each sign faces the bigger number.'
    : variant === 'sum' ? ' The small number in each dashed cage is the sum of its cells.' : '';
  const prompt = level <= 3 ? `${rule} Which number goes in the star?` : `${rule}${extra} Which number goes in the star?`;
  const r = Math.floor(star / n), c = star % n;
  const rowVals = [...Array(n).keys()].map((k) => g.givens[r * n + k]).filter(Boolean).sort();
  const rcVals = [...seenValues(n, box, g.givens, star, false)].sort();
  let hint, explanation;
  if (cfg.star === 'row') {
    hint = 'Look at the row with the star. Which number is missing?';
    explanation = `The star's row already has ${rowVals.join(' and ')}, so the missing number is ${value}.`;
  } else if (cfg.star === 'rowcol') {
    hint = 'Look at the star\'s row and its column together. Which number is in neither?';
    explanation = `The star's row and column already show ${rcVals.join(', ')}. The only number left is ${value}.`;
  } else if (cfg.star === 'house') {
    hint = 'Look at the star\'s row, its column and its box together.';
    explanation = `The star's row, column and box already show ${[...seenValues(n, box, g.givens, star, true)].sort().join(', ')}, so only ${value} is left.`;
  } else {
    hint = variant === 'greater' ? 'Start where a sign leaves few choices: a cell smaller than another can never be the biggest number.'
      : variant === 'sum' ? 'Start with a small cage: a sum of 3 in two cells must be 1 and 2. Then fill the rows and columns.'
        : 'Fill the cells that have only one possible number first. Each new number helps the star.';
    explanation = `Solving the whole grid gives only one solution, and it puts ${value} in the star cell (row ${r + 1}, column ${c + 1}).`;
  }
  return {
    prompt, stem: drawGrid(cfg, g, star), options, answer, hint, explanation, layout: 'row',
    meta: { n, box, variant, givens: g.givens, ineqs: g.ineqs, cages: g.cages, star, value },
  };
}

// ---------------------------------------------------------------------------
// 3. Logic grids (who has which pet, color, drink...)
// ---------------------------------------------------------------------------

const KIDS = ['Ana', 'Ben', 'Cora', 'Dev', 'Eli', 'Finn', 'Gia', 'Hugo', 'Ivy', 'Jay', 'Kim', 'Leo', 'Mia', 'Noor', 'Omar', 'Pia', 'Ravi', 'Sam', 'Tess', 'Uma', 'Zoe'];

/** Attribute categories with the phrases used in clues and questions. */
const CATEGORIES = [
  {
    id: 'pet', title: 'Pets', values: ['cat', 'dog', 'fish', 'bird', 'rabbit', 'turtle'],
    has: (v) => `has the ${v}`, not: (v) => `does not have the ${v}`, who: (v) => `the ${v}'s owner`,
    or: (a, b) => `has the ${a} or the ${b}`, q: (x) => `Which pet does ${x} have?`, qWho: (v) => `Who has the ${v}?`,
  },
  {
    id: 'color', title: 'Colors', values: ['red', 'blue', 'green', 'yellow', 'purple', 'orange'],
    has: (v) => `likes ${v} best`, not: (v) => `does not like ${v} best`, who: (v) => `the one who likes ${v} best`,
    or: (a, b) => `likes ${a} or ${b} best`, q: (x) => `Which color does ${x} like best?`, qWho: (v) => `Who likes ${v} best?`,
  },
  {
    id: 'drink', title: 'Drinks', values: ['milk', 'juice', 'tea', 'water', 'cocoa', 'lemonade'],
    has: (v) => `drinks ${v}`, not: (v) => `does not drink ${v}`, who: (v) => `the one who drinks ${v}`,
    or: (a, b) => `drinks ${a} or ${b}`, q: (x) => `What does ${x} drink?`, qWho: (v) => `Who drinks ${v}?`,
  },
  {
    id: 'fruit', title: 'Fruits', values: ['apple', 'banana', 'pear', 'grape', 'plum', 'cherry'],
    has: (v) => `eats the ${v}`, not: (v) => `does not eat the ${v}`, who: (v) => `the one who eats the ${v}`,
    or: (a, b) => `eats the ${a} or the ${b}`, q: (x) => `Which fruit does ${x} eat?`, qWho: (v) => `Who eats the ${v}?`,
  },
  {
    id: 'music', title: 'Instruments', values: ['drum', 'flute', 'piano', 'violin', 'guitar', 'harp'],
    has: (v) => `plays the ${v}`, not: (v) => `does not play the ${v}`, who: (v) => `the one who plays the ${v}`,
    or: (a, b) => `plays the ${a} or the ${b}`, q: (x) => `Which instrument does ${x} play?`, qWho: (v) => `Who plays the ${v}?`,
  },
];

/** Sticker category for levels 1-3: colored shapes the child can see. */
const STICKERS = [['star', 'yellow'], ['heart', 'red'], ['circle', 'blue'], ['triangle', 'green'], ['square', 'purple'], ['diamond', 'orange']];

/**
 * Evaluate a logic-grid clue on a partial assignment. Returns false only when the clue is already broken.
 * attr[c][p] = value index (or -1); owner[c][v] = person (or -1). Items: { c: -1, v: person } or { c, v }.
 */
function gridClueOk(cl, attr, owner) {
  const own = (it) => (it.c < 0 ? it.v : owner[it.c][it.v]);
  if (cl.k === 'nor') {
    const a = attr[cl.c][cl.p];
    return a < 0 || (a !== cl.v1 && a !== cl.v2);
  }
  if (cl.k === 'or') {
    const a = attr[cl.c][cl.p];
    if (a >= 0) return a === cl.v1 || a === cl.v2;
    return !(owner[cl.c][cl.v1] >= 0 && owner[cl.c][cl.v2] >= 0);
  }
  const o1 = own(cl.x), o2 = own(cl.y);
  if (o1 >= 0 && o2 >= 0) return cl.k === 'eq' ? o1 === o2 : o1 !== o2;
  if (cl.k === 'eq') {
    if (o1 >= 0 && cl.y.c >= 0 && attr[cl.y.c][o1] >= 0) return false;
    if (o2 >= 0 && cl.x.c >= 0 && attr[cl.x.c][o2] >= 0) return false;
  }
  return true;
}

/** Count solutions of a logic grid (n people, K categories) up to `limit`; returns { count, first }. */
function solveLogicGrid(n, K, clues, limit = 2) {
  const attr = Array.from({ length: K }, () => new Array(n).fill(-1));
  const owner = Array.from({ length: K }, () => new Array(n).fill(-1));
  let count = 0, first = null;
  const rec = (c, p) => {
    if (c === K) { count++; if (!first) first = attr.map((a) => a.slice()); return; }
    const [nc, np] = p + 1 === n ? [c + 1, 0] : [c, p + 1];
    for (let v = 0; v < n; v++) {
      if (owner[c][v] >= 0) continue;
      attr[c][p] = v; owner[c][v] = p;
      if (clues.every((cl) => gridClueOk(cl, attr, owner))) rec(nc, np);
      attr[c][p] = -1; owner[c][v] = -1;
      if (count >= limit) return;
    }
  };
  rec(0, 0);
  return { count, first };
}

/** Level knobs for logic_grids. */
function gridLevel(level, rng) {
  switch (level) {
    case 1: return { n: 3, K: 1, kids: true, kinds: ['pos', 'neg'], late: [] };
    case 2: return { n: 3, K: 1, kids: true, kinds: ['neg', 'pos'], late: [] };
    case 3: return { n: 3, K: 1, kids: true, kinds: ['neg', 'or'], late: ['pos'] };
    case 4: return { n: 3, K: 2, kinds: ['pos', 'neg', 'link'], late: [] };
    case 5: return { n: 3, K: 2, kinds: ['neg', 'link', 'linkNeg'], late: ['pos'] };
    case 6: return { n: 3, K: 2, kinds: ['neg', 'link', 'linkNeg', 'or'], late: ['pos'] };
    case 7: return { n: 4, K: 3, kinds: ['neg', 'link', 'linkNeg', 'or'], late: ['pos'] };
    case 8: return { n: 4, K: 3, kinds: ['neg', 'linkNeg', 'link', 'or'], late: ['pos'], hardQ: true };
    case 9: return rng.chance(0.5)
      ? { n: 5, K: 3, kinds: ['neg', 'link', 'linkNeg', 'or'], late: ['pos'], hardQ: true }
      : { n: 4, K: 4, kinds: ['neg', 'link', 'linkNeg', 'or'], late: ['pos'], hardQ: true };
    default: return rng.chance(0.5)
      ? { n: 5, K: 3, kinds: ['neg', 'linkNeg', 'or', 'link'], late: ['pos'], hardQ: true, prunePos: true }
      : { n: 4, K: 4, kinds: ['neg', 'linkNeg', 'or', 'link'], late: ['pos'], hardQ: true, prunePos: true };
  }
}

/** All true clues of the given kinds for the solution sol[c][p]. */
function gridCandidates(kinds, sol, n, K) {
  const out = [];
  const ownerOf = (c, v) => sol[c].indexOf(v);
  for (const k of kinds) {
    for (let c = 0; c < K; c++) {
      for (let p = 0; p < n; p++) {
        for (let v = 0; v < n; v++) {
          const it = { c, v };
          if (k === 'pos' && sol[c][p] === v) out.push({ k: 'eq', x: { c: -1, v: p }, y: it });
          if (k === 'neg' && sol[c][p] !== v) out.push({ k: 'neq', x: { c: -1, v: p }, y: it });
          if (k === 'or' && n >= 3 && sol[c][p] !== v) out.push({ k: 'or', p, c, v1: sol[c][p], v2: v, swap: (p + v) % 2 === 1 });
        }
      }
      for (let c2 = c + 1; c2 < K; c2++) {
        for (let v = 0; v < n; v++) for (let v2 = 0; v2 < n; v2++) {
          const same = ownerOf(c, v) === ownerOf(c2, v2);
          if (k === 'link' && same) out.push({ k: 'eq', x: { c, v }, y: { c: c2, v: v2 } });
          if (k === 'linkNeg' && !same) out.push({ k: 'neq', x: { c, v }, y: { c: c2, v: v2 } });
        }
      }
    }
  }
  return out;
}

/**
 * Logic grids. Each person has one item of each kind; plain-word clues fix who has what.
 * Knobs: 1-3 three children and three stickers (pictures), two or three clues ("has", "does not have",
 * "or"); 4-6 three people and two kinds of things (pet, color, drink...), with "the cat's owner likes blue"
 * links; 7-8 four people and three kinds; 9-10 five people and three kinds, or four people and four kinds,
 * with mostly negative and linking clues and questions that join two kinds ("What does the cat's owner drink?").
 */
function generateLogicGrid(rng, level) {
  const cfg = gridLevel(level, rng);
  const { n, K } = cfg;
  const people = rng.sample(KIDS, n);
  let cats;
  if (cfg.kids) {
    const st = rng.sample(STICKERS, n);
    cats = [{
      id: 'sticker', title: 'Stickers', values: st.map(([s, c]) => `${c} ${s}`), shapes: st,
      has: (v) => `has the ${v}`, not: (v) => `does not have the ${v}`, who: (v) => `the child with the ${v}`,
      or: (a, b) => `has the ${a} or the ${b}`, q: (x) => `Which sticker does ${x} have?`, qWho: (v) => `Who has the ${v}?`,
    }];
  } else {
    cats = rng.sample(CATEGORIES, K).map((c) => ({ ...c, values: rng.sample(c.values, n) }));
  }
  const sol = cats.map(() => rng.shuffle([...Array(n).keys()])); // sol[c][p] = value index

  const pool = rng.shuffle(gridCandidates(cfg.kinds, sol, n, K));
  const late = rng.shuffle(gridCandidates(cfg.late, sol, n, K));
  const clues = [];
  for (const cl of [...pool, ...late]) {
    // Add a clue only if the clues so far do not already imply it.
    if (solveLogicGrid(n, K, [...clues, negateClue(cl)], 1).count === 0) continue;
    clues.push(cl);
    if (solveLogicGrid(n, K, clues, 2).count === 1) break;
  }
  if (solveLogicGrid(n, K, clues, 2).count !== 1) throw new Error('logic grid: no unique solution');
  // Prune clues that are not needed. Direct "has" clues are tried first at the hardest levels.
  const isPos = (cl) => cl.k === 'eq' && cl.x.c < 0;
  let idx = rng.shuffle(clues.map((_, i) => i));
  if (cfg.prunePos || cfg.late.includes('pos')) idx = idx.sort((a, b) => isPos(clues[b]) - isPos(clues[a]));
  const keep = new Set(clues.map((_, i) => i));
  for (const i of idx) {
    keep.delete(i);
    if (solveLogicGrid(n, K, clues.filter((_, j) => keep.has(j)), 2).count !== 1) keep.add(i);
  }
  const finalClues = rng.shuffle(clues.filter((_, j) => keep.has(j)));

  // Pick the question. Avoid one that a single "has" clue answers directly.
  const directPairs = new Set(finalClues.filter(isPos).map((cl) => `${cl.x.v}:${cl.y.c}`));
  const qs = [];
  for (let c = 0; c < K; c++) {
    for (let p = 0; p < n; p++) {
      if (directPairs.has(`${p}:${c}`)) continue;
      qs.push({ t: 'attr', c, p }, { t: 'who', c, v: sol[c][p] });
      if (K >= 2) for (let c2 = 0; c2 < K; c2++) if (c2 !== c) qs.push({ t: 'link', c, c2, v: sol[c2][p], p });
    }
  }
  let pickFrom = qs;
  if (cfg.hardQ && qs.some((q) => q.t === 'link')) pickFrom = qs.filter((q) => q.t === 'link');
  else if (!cfg.hardQ) pickFrom = qs.filter((q) => q.t !== 'link');
  if (!pickFrom.length) pickFrom = [{ t: 'attr', c: 0, p: 0 }];
  const q = rng.pick(pickFrom);

  const vName = (c, v) => cats[c].values[v];
  let prompt, optVals, correct, optKind;
  if (q.t === 'who') {
    prompt = cats[q.c].qWho(vName(q.c, q.v));
    optKind = 'person'; optVals = [...Array(n).keys()]; correct = sol[q.c].indexOf(q.v);
  } else {
    const subject = q.t === 'attr' ? people[q.p] : cats[q.c2].who(vName(q.c2, q.v));
    prompt = cats[q.c].q(subject);
    optKind = q.c; optVals = [...Array(n).keys()]; correct = sol[q.c][q.p];
  }
  const ordered = rng.shuffle(optVals);
  const answer = ordered.indexOf(correct);
  const stickerSvg = (v, size = 110) => {
    const [s, colr] = cats[0].shapes[v];
    return svg(size, size * 0.8, shape(s, size / 2, size * 0.4, size * 0.28, { color: colr }), `${colr} ${s}`);
  };
  const options = ordered.map((v) => {
    if (optKind === 'person') return { html: wordOption(people[v]), label: people[v] };
    if (cfg.kids) return { html: stickerSvg(v), label: vName(0, v) };
    return { html: wordOption(vName(optKind, v)), label: vName(optKind, v) };
  });

  // Clue text.
  const itemHtml = (it, start) => {
    if (it.c < 0) return `<b>${esc(people[it.v])}</b>`;
    const phrase = cats[it.c].who(vName(it.c, it.v));
    return esc(start ? cap(phrase) : phrase);
  };
  const icon = (v) => {
    const [s, colr] = cats[0].shapes[v];
    return inlineIcon(shape(s, 12, 12, 9, { color: colr, sw: 1.5 }));
  };
  const valHtml = (c, v) => (cfg.kids ? `${icon(v)} ${esc(vName(c, v))}` : esc(vName(c, v)));
  const verb = (c, v, neg) => {
    const word = vName(c, v);
    const phrase = neg ? cats[c].not(word) : cats[c].has(word);
    return esc(phrase).replace(esc(word), valHtml(c, v));
  };
  const clueHtml = (cl) => {
    if (cl.k === 'or') {
      const [a, b] = cl.swap ? [cl.v2, cl.v1] : [cl.v1, cl.v2];
      const phrase = esc(cats[cl.c].or(vName(cl.c, a), vName(cl.c, b)))
        .replace(esc(vName(cl.c, a)), valHtml(cl.c, a)).replace(new RegExp(`(or (the )?)${esc(vName(cl.c, b))}`), `$1${valHtml(cl.c, b)}`);
      return `<b>${esc(people[cl.p])}</b> ${phrase}.`;
    }
    return `${itemHtml(cl.x, true)} ${verb(cl.y.c, cl.y.v, cl.k === 'neq')}.`;
  };

  let intro;
  if (cfg.kids) {
    const w = 340, step = w / n;
    let c = '';
    for (let i = 0; i < n; i++) {
      const x = step * (i + 0.5);
      const [s, colr] = cats[0].shapes[i];
      c += shape(s, x, 34, 22, { color: colr });
      c += text(x, 74, cats[0].values[i], { size: 13, color: SUB, weight: 600 });
    }
    c += line(20, 92, w - 20, 92, { color: LINE, sw: 1.5 });
    for (let i = 0; i < n; i++) {
      const x = step * (i + 0.5);
      c += `<circle cx="${x.toFixed(1)}" cy="122" r="16" fill="${CELL}" stroke="${INK}" stroke-width="2"/>`;
      c += `<circle cx="${(x - 5).toFixed(1)}" cy="119" r="2" fill="${INK}"/><circle cx="${(x + 5).toFixed(1)}" cy="119" r="2" fill="${INK}"/>`;
      c += `<path d="M${(x - 6).toFixed(1)} 127 Q${x.toFixed(1)} 133 ${(x + 6).toFixed(1)} 127" fill="none" stroke="${INK}" stroke-width="2" stroke-linecap="round"/>`;
      c += text(x, 154, people[i], { size: 16 });
    }
    intro = `<p style="margin:0 0 0.3em">Each child gets one sticker.</p>` + svg(w, 166, c, `Stickers: ${cats[0].values.join(', ')}. Children: ${people.join(', ')}.`);
  } else {
    const rows = [['People', people], ...cats.map((c) => [c.title, c.values])]
      .map(([t, vals]) => `<tr><th style="text-align:left;padding:0.1em 0.8em 0.1em 0;font-weight:600;color:${SUB}">${esc(t)}</th><td>${vals.map(esc).join(', ')}</td></tr>`).join('');
    intro = `<p style="margin:0 0 0.3em">Each person has exactly one of each kind, and no two people share.</p><table class="pz-cats" style="margin:0 auto;border-collapse:collapse;text-align:left">${rows}</table>`;
  }
  const stem = stemBlock(intro, clueList(finalClues.map(clueHtml)));

  const solWords = people.map((nm, p) => `${nm}: ${cats.map((c, k) => vName(k, sol[k][p])).join(', ')}`).join('; ');
  const ansWord = optKind === 'person' ? people[correct] : vName(optKind, correct);
  const hasNeg = finalClues.some((cl) => cl.k === 'neq');
  const hint = cfg.kids
    ? hasNeg
      ? 'Use the "does not have" clues to cross out stickers. The sticker that is left belongs to that child.'
      : 'Match the children the clues tell you about first. The last sticker goes to the last child.'
    : level <= 6
      ? 'Draw a small grid of people and things. Put an X for every "not" clue; a row with one empty box is solved.'
      : 'Make a grid for each pair of kinds. Every X removes a choice, and a linking clue copies what you know from one grid to another.';
  const explanation = `The only way to match everything is ${solWords}. So the answer is ${ansWord}.`;
  return {
    prompt: cfg.kids ? `${prompt} Read the clues.` : prompt,
    stem, options, answer, hint, explanation,
    layout: optKind === 'person' || !cfg.kids ? 'row' : 'grid',
    meta: { n, K, people, values: cats.map((c) => c.values), clues: finalClues, q, answerValue: correct, optKind },
  };
}

/** The opposite of a clue (used to test whether a clue adds anything). 'nor' means neither value. */
function negateClue(cl) {
  if (cl.k === 'eq') return { ...cl, k: 'neq' };
  if (cl.k === 'neq') return { ...cl, k: 'eq' };
  return { k: 'nor', p: cl.p, c: cl.c, v1: cl.v1, v2: cl.v2 };
}

export default withHiddenModels([
  { id: 'positions_and_clues', name: 'Positions and clues', family: 'logic', generate: generatePositions },
  { id: 'mini_sudoku', name: 'Mini sudoku', family: 'logic', generate: generateSudoku },
  { id: 'logic_grids', name: 'Logic grids', family: 'logic', generate: generateLogicGrid },
]);

// Computing, part 1: algorithms and codes, in the style of the Bebras computing challenge.
// Machines, turtle drawing, flow charts, counting out, shell game, paint bucket, secret codes,
// binary cards and lights and switches. Levels 1 to 3 use simple picture versions (Bebras has
// nothing for ages 4 to 5). Every answer comes from a simulation of the rule, and each puzzle
// carries `meta` (plain data, hidden from the app) so the tests can check it with their own simulator.
import { svg, shape, text, line, rect, arrow, col, plural, INK, SUB, CELL, LINE, ACCENT, HOLE, PAPER_LINE, wordOption, numberOption } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';
import { numberDistractors } from '../core/choices.js';

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
const r1 = (n) => Math.round(n * 10) / 10;
const key = (v) => JSON.stringify(v);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** Put the right option and the wrong ones in random order. items: [{ html, label, value, correct }]. */
function finish(rng, items) {
  const s = rng.shuffle(items);
  return { options: s.map((o) => ({ html: o.html, label: o.label })), answer: s.findIndex((o) => o.correct), values: s.map((o) => o.value) };
}

/** Up to k wrong candidates ({ value, why }) whose value differs from the answer and from each other. */
function pickWrong(answer, cands, k, keyOf = key) {
  const seen = new Set([keyOf(answer)]);
  const out = [];
  for (const c of cands) {
    if (c.value === null || c.value === undefined) continue;
    const kk = keyOf(c.value);
    if (seen.has(kk)) continue;
    seen.add(kk);
    out.push(c);
    if (out.length === k) break;
  }
  return out;
}

/**
 * Is the answer the strict per-part majority of the options? When every wrong option changes one
 * part of the answer, it is, and the answer can be found by a vote without solving (the I-RAVEN flaw).
 */
function answerIsMajority(values, answer, partsOf) {
  const ps = values.map(partsOf);
  const len = Math.max(...ps.map((p) => p.length));
  for (let i = 0; i < len; i++) {
    const counts = new Map();
    for (const p of ps) counts.set(key(p[i]), (counts.get(key(p[i])) || 0) + 1);
    const mine = key(ps[answer][i]);
    for (const [v, n] of counts) if (v !== mine && n >= counts.get(mine)) return false;
  }
  return true;
}

/**
 * k wrong values built as a tree: a root one slip from the answer, some children one more slip from
 * the root, and the rest single slips from the answer. The root's change is then shared by at least as
 * many options as the answer's value, so no vote over the parts finds the answer. `slips(v)` lists
 * values one slip from v; `ok(v)` says a value may be shown as wrong. Returns null when no such set is found.
 */
function treeWrong(rng, ans, slips, k, { keyOf = key, partsOf, ok = () => true } = {}) {
  const ak = keyOf(ans);
  const fine = (v) => keyOf(v) !== ak && ok(v);
  const first = rng.shuffle(slips(ans)).filter(fine);
  const tried = new Set();
  for (const root of first.slice(0, 12)) {
    if (tried.has(keyOf(root))) continue;
    tried.add(keyOf(root));
    const seen = new Set([ak, keyOf(root)]);
    const out = [root];
    const take = (list, n) => {
      for (const v of list) {
        if (out.length >= n) break;
        if (seen.has(keyOf(v)) || !fine(v)) continue;
        seen.add(keyOf(v));
        out.push(v);
      }
    };
    take(rng.shuffle(slips(root)), 1 + rng.int(Math.ceil((k - 1) / 2), k - 1));
    take(first, k);
    if (out.length < k) continue;
    const vals = [ans, ...out];
    if (!answerIsMajority(vals, 0, partsOf)) return out;
  }
  return null;
}

/** Number options: the answer and wrong numbers (named mistakes first, then near numbers). */
function numberChoices(rng, answer, named, k, min = 0) {
  // The count of wrong numbers below the answer is random, so its place in size order gives nothing away.
  const wrong = numberDistractors(rng, answer, named, k + 1, { min }).map((v) => ({ value: v }));
  const items = [{ value: answer, correct: true }, ...wrong].map((o) => ({ ...o, html: numberOption(o.value), label: String(o.value) }));
  return finish(rng, items);
}

/** Letter options in alphabetical order; the answer index follows the letter. */
function letterOptions(letters, right, what) {
  const sorted = letters.slice().sort();
  return { options: sorted.map((l) => ({ html: wordOption(l), label: `${what} ${l}` })), answer: sorted.indexOf(right), values: sorted };
}

/** A shape drawn as a plain ink outline (a mold or a symbol with no color). */
function inkShape(kind, cx, cy, r, sw = 2.5, dash = '') {
  return shape(kind, cx, cy, r).replace(/fill="[^"]*" stroke="[^"]*" stroke-width="[^"]*"/, `fill="none" stroke="${INK}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ''} stroke-linejoin="round"`);
}

/** A cross drawn over a spot. */
const cross = (cx, cy, s, sw = 3) => line(cx - s, cy - s, cx + s, cy + s, { sw }) + line(cx - s, cy + s, cx + s, cy - s, { sw });

/** A paint drop of a color. */
function drop(cx, cy, s, color) {
  const d = `M${r1(cx)} ${r1(cy - s)}C${r1(cx + 0.75 * s)} ${r1(cy - 0.1 * s)} ${r1(cx + 0.75 * s)} ${r1(cy + 0.75 * s)} ${r1(cx)} ${r1(cy + 0.75 * s)}C${r1(cx - 0.75 * s)} ${r1(cy + 0.75 * s)} ${r1(cx - 0.75 * s)} ${r1(cy - 0.1 * s)} ${r1(cx)} ${r1(cy - s)}Z`;
  return `<path d="${d}" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>`;
}

// =============================================================================================
// 1. Machines
// =============================================================================================

const M_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart'];
const M_COLORS = ['red', 'blue', 'yellow', 'green'];

/** Apply one machine to a row of items { s: shape, c: color, b: big }. */
function applyMachine(m, row) {
  switch (m.t) {
    case 'paint': return row.map((it) => ({ ...it, c: m.c }));
    case 'stamp': return row.map((it) => ({ ...it, s: m.s }));
    case 'grow': return row.map((it) => ({ ...it, b: true }));
    case 'shrink': return row.map((it) => ({ ...it, b: false }));
    case 'recolor': return row.map((it) => (it.c === m.from ? { ...it, c: m.to } : it));
    case 'reshape': return row.map((it) => (it.s === m.from ? { ...it, s: m.to } : it));
    case 'drop': return row.filter((it) => it.c !== m.c);
    case 'keep': return row.filter((it) => it.c === m.c);
    case 'dropShape': return row.filter((it) => it.s !== m.s);
    case 'keepShape': return row.filter((it) => it.s === m.s);
    case 'reverse': return row.slice().reverse();
    case 'drop2': return row.filter((_, i) => i % 2 === 0);
    case 'drop1': return row.filter((_, i) => i % 2 === 1);
    case 'rotate': return row.length ? [...row.slice(1), row[0]] : row;
    case 'rotateBack': return row.length ? [row[row.length - 1], ...row.slice(0, -1)] : row;
    default: throw new Error(`unknown machine ${m.t}`);
  }
}
const runMachines = (ms, row) => ms.reduce((r, m) => applyMachine(m, r), row);

/** The machine a player gets wrong by a typical slip, or null. */
function misread(m) {
  switch (m.t) {
    case 'drop': return { t: 'keep', c: m.c };
    case 'dropShape': return { t: 'keepShape', s: m.s };
    case 'drop2': return { t: 'drop1' };
    case 'rotate': return { t: 'rotateBack' };
    case 'recolor': return { t: 'recolor', from: m.to, to: m.from };
    case 'reshape': return { t: 'reshape', from: m.to, to: m.from };
    case 'grow': return { t: 'shrink' };
    case 'shrink': return { t: 'grow' };
    default: return null;
  }
}

/** Short label shown under a machine. */
function machineLabel(m) {
  switch (m.t) {
    case 'paint': return `paint ${m.c}`;
    case 'stamp': return `make ${m.s}`;
    case 'grow': return 'make big';
    case 'shrink': return 'make small';
    case 'recolor': return `${m.from} → ${m.to}`;
    case 'reshape': return `${m.from} → ${m.to}`;
    case 'drop': return `no ${m.c}`;
    case 'dropShape': return `no ${m.s}s`;
    case 'reverse': return 'reverse';
    case 'drop2': return 'every 2nd out';
    case 'rotate': return 'first to end';
    default: return m.t;
  }
}

/** What a machine does, in words for the explanation. */
function machineWords(m) {
  switch (m.t) {
    case 'paint': return `it becomes ${m.c}`;
    case 'stamp': return `it becomes a ${m.s}`;
    case 'grow': return 'everything gets big';
    case 'shrink': return 'everything gets small';
    case 'recolor': return `${m.from} ones turn ${m.to}`;
    case 'reshape': return `each ${m.from} turns into a ${m.to}`;
    case 'drop': return `${m.c} ones are taken out`;
    case 'dropShape': return `${m.s}s are taken out`;
    case 'reverse': return 'the row turns around';
    case 'drop2': return 'every 2nd shape is taken out';
    case 'rotate': return 'the first shape moves to the end';
    default: return m.t;
  }
}

/** The picture inside a machine box centered at (cx, cy). */
function machineIcon(m, cx, cy) {
  const ar = (x1, x2) => arrow(x1, cy, x2, cy, { sw: 2, head: 7, color: SUB });
  switch (m.t) {
    case 'paint': return drop(cx, cy - 1, 15, m.c);
    case 'stamp': return inkShape(m.s, cx, cy, 14, 2.5, '4 3');
    case 'grow': return `<circle cx="${cx - 17}" cy="${cy}" r="5" fill="${SUB}"/>` + ar(cx - 9, cx + 2) + `<circle cx="${cx + 15}" cy="${cy}" r="11" fill="${SUB}"/>`;
    case 'shrink': return `<circle cx="${cx - 15}" cy="${cy}" r="11" fill="${SUB}"/>` + ar(cx - 2, cx + 9) + `<circle cx="${cx + 17}" cy="${cy}" r="5" fill="${SUB}"/>`;
    case 'recolor': return shape('circle', cx - 18, cy, 9, { color: m.from }) + ar(cx - 7, cx + 7) + shape('circle', cx + 18, cy, 9, { color: m.to });
    case 'reshape': return inkShape(m.from, cx - 19, cy, 9, 2) + ar(cx - 8, cx + 7) + inkShape(m.to, cx + 19, cy, 9, 2);
    case 'drop': return shape('circle', cx, cy, 12, { color: m.c }) + cross(cx, cy, 13);
    case 'dropShape': return inkShape(m.s, cx, cy, 12, 2) + cross(cx, cy, 13);
    case 'reverse': return arrow(cx - 20, cy - 7, cx + 20, cy - 7, { sw: 2.5, head: 8 }) + arrow(cx + 20, cy + 7, cx - 20, cy + 7, { sw: 2.5, head: 8 });
    case 'drop2': {
      let out = '';
      for (let i = 0; i < 4; i++) {
        const x = cx - 21 + i * 14;
        out += `<circle cx="${x}" cy="${cy}" r="5" fill="${SUB}"/>`;
        if (i % 2) out += cross(x, cy, 6, 2.2);
      }
      return out;
    }
    case 'rotate': {
      let out = '';
      for (let i = 0; i < 3; i++) out += `<circle cx="${cx - 18 + i * 13}" cy="${cy + 7}" r="5" fill="${i ? SUB : ACCENT}"/>`;
      out += `<polyline points="${cx - 18},${cy} ${cx - 18},${cy - 11} ${cx + 21},${cy - 11} ${cx + 21},${cy - 1}" fill="none" stroke="${ACCENT}" stroke-width="2.5" stroke-linejoin="round"/>`;
      out += `<polygon points="${cx + 21},${cy + 7} ${cx + 16},${cy - 2} ${cx + 26},${cy - 2}" fill="${ACCENT}"/>`;
      return out;
    }
    default: return '';
  }
}

const MB_W = 74, MB_H = 52;
function machineBox(m, x, y, withLabel) {
  let out = rect(x, y, MB_W, MB_H, { fill: CELL, stroke: INK, sw: 2.5, rx: 9 });
  out += rect(x + 10, y - 7, 12, 7, { fill: LINE, stroke: INK, sw: 1.5, rx: 2 });
  out += machineIcon(m, x + MB_W / 2, y + MB_H / 2);
  if (withLabel) out += text(x + MB_W / 2, y + MB_H + 12, machineLabel(m), { size: 10.5, weight: 600, color: SUB });
  return out;
}

const itemR = (it, big = 17, small = 10) => (it.b ? big : small);
const itemWords = (it, sized) => `${sized ? (it.b ? 'big ' : 'small ') : ''}${it.c} ${it.s}`;
const rowWords = (row, sized = true) => (row.length ? row.map((it) => itemWords(it, sized)).join(', ') : 'nothing');

function drawRow(row, cx, cy, gap = 42) {
  const x0 = cx - ((row.length - 1) * gap) / 2;
  return row.map((it, i) => shape(it.s, x0 + i * gap, cy, itemR(it), { color: it.c })).join('');
}

function rowOption(row, slots) {
  const w = Math.max(slots, 1) * 40 + 8;
  return svg(w, 46, drawRow(row, w / 2, 23, 40), rowWords(row));
}

function randomItems(rng, n, sized) {
  for (let t = 0; t < 100; t++) {
    const row = [];
    for (let i = 0; i < n; i++) row.push({ s: rng.pick(M_SHAPES), c: rng.pick(M_COLORS), b: sized ? rng.chance(0.5) : true });
    if (new Set(row.map((it) => it.c)).size >= 2 && new Set(row.map((it) => it.s)).size >= 2) return row;
  }
  return null;
}

/** A random machine of one of the kinds that changes this row (and leaves at least two items). */
function rowMachine(rng, row, kinds) {
  for (let t = 0; t < 40; t++) {
    const kind = rng.pick(kinds);
    const colors = [...new Set(row.map((it) => it.c))];
    const shapes = [...new Set(row.map((it) => it.s))];
    let m;
    if (kind === 'recolor') {
      const from = rng.pick(colors);
      m = { t: 'recolor', from, to: rng.pick(M_COLORS.filter((c) => c !== from)) };
    } else if (kind === 'reshape') {
      const from = rng.pick(shapes);
      m = { t: 'reshape', from, to: rng.pick(M_SHAPES.filter((s) => s !== from)) };
    } else if (kind === 'size') m = { t: row.some((it) => !it.b) && (rng.chance(0.5) || row.every((it) => !it.b)) ? 'grow' : 'shrink' };
    else if (kind === 'drop') m = { t: 'drop', c: rng.pick(colors) };
    else if (kind === 'dropShape') m = { t: 'dropShape', s: rng.pick(shapes) };
    else m = { t: kind };
    const out = applyMachine(m, row);
    if (out.length < 2 || key(out) === key(row)) continue;
    return m;
  }
  return null;
}

const MACH = [
  { single: true, n: 1, opts: 3 },
  { single: true, n: 2, opts: 4 },
  { single: true, n: 3, opts: 4 },
  { len: [3, 4], n: [2, 2], opts: 4, kinds: ['recolor', 'size', 'drop', 'reverse'] },
  { len: [4, 5], n: [2, 3], opts: 4, kinds: ['recolor', 'reshape', 'size', 'drop', 'dropShape', 'reverse'] },
  { len: [5, 5], n: [3, 3], opts: 4, kinds: ['recolor', 'reshape', 'size', 'drop', 'dropShape', 'reverse', 'drop2', 'rotate'], order: true },
  { len: [5, 6], n: [3, 3], opts: 5, kinds: ['recolor', 'reshape', 'size', 'drop', 'dropShape', 'reverse', 'drop2', 'rotate'], order: true },
  { len: [6, 6], n: [4, 4], opts: 5, kinds: ['recolor', 'reshape', 'size', 'drop', 'dropShape', 'reverse', 'drop2', 'rotate'], order: true },
  { len: [5, 6], n: [3, 3], opts: 4, kinds: ['recolor', 'reshape', 'size', 'drop', 'dropShape', 'reverse', 'drop2', 'rotate'], missing: true },
  { len: [6, 7], n: [4, 4], opts: 5, kinds: ['recolor', 'reshape', 'size', 'drop', 'dropShape', 'reverse', 'drop2', 'rotate'], missing: true },
];

/** Wrong outputs: machines skipped, swapped, in reverse order or misread. */
function machineMistakes(ms, input) {
  const out = [];
  for (let i = 0; i < ms.length; i++) out.push({ value: runMachines(ms.filter((_, j) => j !== i), input), why: 'skip' });
  for (let i = 0; i + 1 < ms.length; i++) {
    const sw = ms.slice();
    [sw[i], sw[i + 1]] = [sw[i + 1], sw[i]];
    out.push({ value: runMachines(sw, input), why: 'order' });
  }
  if (ms.length > 2) out.push({ value: runMachines(ms.slice().reverse(), input), why: 'order' });
  ms.forEach((m, i) => {
    const w = misread(m);
    if (w) out.push({ value: runMachines(ms.map((x, j) => (j === i ? w : x)), input), why: 'misread' });
  });
  out.push({ value: input, why: 'input' });
  return out;
}

function singleMachines(rng, level) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const item = { s: rng.pick(M_SHAPES), c: rng.pick(M_COLORS), b: level < 3 || rng.chance(0.5) };
    let ms;
    if (level === 1) ms = [rng.chance(0.5) ? { t: 'paint', c: rng.pick(M_COLORS.filter((c) => c !== item.c)) } : { t: 'stamp', s: rng.pick(M_SHAPES.filter((s) => s !== item.s)) }];
    else if (level === 2) ms = rng.shuffle([{ t: 'paint', c: rng.pick(M_COLORS.filter((c) => c !== item.c)) }, { t: 'stamp', s: rng.pick(M_SHAPES.filter((s) => s !== item.s)) }]);
    else {
      const [c1, c2] = rng.sample(M_COLORS.filter((c) => c !== item.c), 2);
      const third = rng.chance(0.5) ? { t: 'stamp', s: rng.pick(M_SHAPES.filter((s) => s !== item.s)) } : { t: item.b ? 'shrink' : 'grow' };
      ms = rng.shuffle([{ t: 'paint', c: c1 }, { t: 'paint', c: c2 }, third]);
    }
    const out = runMachines(ms, [item]);
    let cands = machineMistakes(ms, [item]);
    if (level === 1) {
      const it = out[0];
      cands = [
        { value: [item], why: 'input' },
        { value: [{ ...it, c: rng.pick(M_COLORS.filter((c) => c !== it.c && c !== item.c)) }], why: 'color' },
        { value: [{ ...it, s: rng.pick(M_SHAPES.filter((s) => s !== it.s && s !== item.s)) }], why: 'shape' },
      ];
    }
    const k = MACH[level - 1].opts - 1;
    const wrong = pickWrong(out, rng.shuffle(cands), k);
    if (wrong.length < k) continue;
    const sized = level >= 3;
    const opt = (row) => svg(72, 72, shape(row[0].s, 36, 36, itemR(row[0], 26, 15), { color: row[0].c }), itemWords(row[0], sized));
    const items = [{ value: out, correct: true }, ...wrong].map((o) => ({ ...o, html: opt(o.value), label: itemWords(o.value[0], sized) }));
    const { options, answer, values } = finish(rng, items);
    // Stem: the shape, then the machines from left to right, then a question mark.
    const gapA = 20;
    const w = 50 + ms.length * (gapA + MB_W) + gapA + 50;
    let body = shape(item.s, 25, 46, itemR(item, 22, 13), { color: item.c });
    let x = 50;
    for (const m of ms) {
      body += arrow(x + 2, 46, x + gapA - 2, 46, { sw: 2.5, head: 8, color: SUB });
      body += machineBox(m, x + gapA, 20, false);
      x += gapA + MB_W;
    }
    body += arrow(x + 2, 46, x + gapA - 2, 46, { sw: 2.5, head: 8, color: SUB });
    body += `<rect x="${x + gapA + 3}" y="24" width="44" height="44" rx="8" fill="none" stroke="${SUB}" stroke-width="2" stroke-dasharray="6 5"/>` + text(x + gapA + 25, 46, '?', { size: 24, color: SUB });
    const stem = svg(w, 84, body, `A ${itemWords(item, sized)} goes through ${plural(ms.length, 'machine')}: ${ms.map(machineLabel).join(', then ')}`);
    return {
      prompt: level === 1 ? 'The shape goes into the machine. What comes out?' : 'The shape goes through the machines from left to right. What comes out?',
      stem,
      options,
      answer,
      layout: 'row',
      hint: level === 1 ? 'Look at the picture on the machine. It changes one thing.' : 'Follow the shape one machine at a time. If two machines paint, the last one wins.',
      explanation: `Machine by machine: ${ms.map(machineWords).join(', then ')}. So out comes a ${itemWords(out[0], sized)}.`,
      meta: { kind: 'machines', mode: 'single', input: [item], machines: ms, values },
    };
  }
  throw new Error('machines: no single puzzle');
}

function rowMachines(rng, level) {
  const cfg = MACH[level - 1];
  for (let attempt = 0; attempt < 300; attempt++) {
    const n = rng.int(cfg.len[0], cfg.len[1]);
    const sized = rng.chance(0.6);
    const input = randomItems(rng, n, sized);
    if (!input) continue;
    const count = rng.int(cfg.n[0], cfg.n[1]);
    const ms = [];
    let row = input;
    const kinds = cfg.kinds.filter((k) => sized || k !== 'size');
    for (let i = 0; i < count; i++) {
      const m = rowMachine(rng, row, kinds.filter((k) => !ms.length || (k !== ms[ms.length - 1].t && !(k === 'size' && ['grow', 'shrink'].includes(ms[ms.length - 1].t)))));
      if (!m) break;
      ms.push(m);
      row = applyMachine(m, row);
    }
    if (ms.length !== count) continue;
    const output = row;
    if (cfg.order) {
      // The order must matter: doing the machines in another order gives another row.
      const sw = machineMistakes(ms, input).filter((c) => c.why === 'order');
      if (!sw.some((c) => key(c.value) !== key(output))) continue;
    }
    const k = cfg.opts - 1;
    let options, answer, values, prompt, hint, explanation;
    const slots = Math.max(input.length, 2);
    let missingAt = -1;
    if (!cfg.missing) {
      const cands = machineMistakes(ms, input).filter((c) => c.value.length);
      const wrong = pickWrong(output, rng.shuffle(cands), k);
      if (wrong.length < k) continue;
      const items = [{ value: output, correct: true }, ...wrong].map((o) => ({ ...o, html: rowOption(o.value, slots), label: rowWords(o.value) }));
      ({ options, answer, values } = finish(rng, items));
      prompt = 'The row of shapes goes through the machines from left to right. Which row comes out?';
      hint = 'Work out the row after the first machine, then after the next one. The order of the machines matters.';
      explanation = `Machine by machine: ${ms.map(machineWords).join('; then ')}.`;
    } else {
      missingAt = rng.int(0, ms.length - 1);
      const truth = ms[missingAt];
      const before = runMachines(ms.slice(0, missingAt), input);
      const others = [];
      for (let t = 0; t < 60 && others.length < 12; t++) {
        const m = rowMachine(rng, before, cfg.kinds);
        if (m) others.push(m);
      }
      const w0 = misread(truth);
      const cands = (w0 && w0.t !== 'keep' && w0.t !== 'keepShape' && w0.t !== 'drop1' && w0.t !== 'rotateBack' ? [w0] : []).concat(others).map((m) => ({ value: m }));
      // A wrong machine must give a different final row, so only one machine fits.
      const fits = (m) => key(runMachines(ms.map((x, j) => (j === missingAt ? m : x)), input)) === key(output);
      const wrong = pickWrong(truth, cands.filter((c) => !fits(c.value)), k, (m) => machineLabel(m));
      if (wrong.length < k) continue;
      const opt = (m) => svg(124, MB_H + 30, machineBox(m, 25, 10, true), `Machine: ${machineLabel(m)}`);
      const items = [{ value: truth, correct: true }, ...wrong].map((o) => ({ ...o, html: opt(o.value), label: `Machine: ${machineLabel(o.value)}` }));
      ({ options, answer, values } = finish(rng, items));
      prompt = 'The top row goes through the machines from left to right, and the bottom row comes out. Which machine is missing?';
      hint = 'Run the machines you can see. Compare the row before the gap with the row after it.';
      explanation = `The missing machine is "${machineLabel(truth)}": ${machineWords(truth)}. With it, the row comes out exactly as shown; every other machine gives a different row.`;
    }
    // Stem: input row, the machines, the output (or a question box).
    const W = Math.max(ms.length * MB_W + (ms.length - 1) * 24, slots * 42) + 24;
    const cx = W / 2;
    let body = drawRow(input, cx, 30);
    body += arrow(cx, 54, cx, 76, { sw: 2.5, head: 8, color: SUB });
    const mx0 = cx - (ms.length * MB_W + (ms.length - 1) * 24) / 2;
    ms.forEach((m, i) => {
      const x = mx0 + i * (MB_W + 24);
      if (i === missingAt) body += `<rect x="${r1(x)}" y="88" width="${MB_W}" height="${MB_H}" rx="9" fill="none" stroke="${SUB}" stroke-width="2.5" stroke-dasharray="6 5"/>` + text(x + MB_W / 2, 114, '?', { size: 26, color: SUB });
      else body += machineBox(m, x, 88, true);
      if (i) body += arrow(x - 21, 114, x - 3, 114, { sw: 2, head: 6, color: SUB });
    });
    body += arrow(cx, 160, cx, 184, { sw: 2.5, head: 8, color: SUB });
    if (cfg.missing) body += drawRow(output, cx, 210);
    else body += `<rect x="${r1(cx - 60)}" y="190" width="120" height="44" rx="8" fill="none" stroke="${SUB}" stroke-width="2" stroke-dasharray="6 5"/>` + text(cx, 212, '?', { size: 24, color: SUB });
    const label = `Row in: ${rowWords(input)}. Machines: ${ms.map((m, i) => (i === missingAt ? 'a missing machine' : machineLabel(m))).join(', then ')}.${cfg.missing ? ` Row out: ${rowWords(output)}.` : ''}`;
    return {
      prompt,
      stem: svg(W, 240, body, label),
      options,
      answer,
      layout: cfg.missing ? 'grid' : 'list',
      hint,
      explanation,
      meta: { kind: 'machines', mode: cfg.missing ? 'missing' : 'rows', input, machines: ms, missingAt, output: cfg.missing ? output : undefined, values },
    };
  }
  throw new Error('machines: no row puzzle');
}

/**
 * Machines. Levels 1 to 3: one shape goes through 1, 2 or 3 picture machines (paint, mold, grow), and
 * from level 3 two paint machines make the order matter. Levels 4 to 8: a row of 3 to 6 shapes goes
 * through 2 to 4 machines (recolor, take out a color, reverse, every 2nd out, first to end); wrong rows
 * come from skipping, swapping or misreading a machine. Levels 9 and 10: find the missing machine.
 */
function generateMachines(rng, level) {
  return MACH[level - 1].single ? singleMachines(rng, level) : rowMachines(rng, level);
}

// =============================================================================================
// 2. Turtle drawing
// =============================================================================================

const GDX = [0, 1, 0, -1];
const GDY = [-1, 0, 1, 0];
const ARROW_WORDS = ['up', 'right', 'down', 'left'];
const rd = (n) => Math.round(n * 1000) / 1000 + 0;

/**
 * Run a turtle program. Commands: go (d, n) moves n steps in a fixed direction; fd (n) moves forward;
 * rt / lt (a) turn by a degrees; rep (n, body) repeats; set (v) sets the step; fdv moves forward by the
 * step; inc (k) adds k to the step. The turtle starts at (0, 0) facing up.
 * Returns the visited points and the set of unit segments (each move is cut into unit pieces).
 */
function turtleRun(prog) {
  let x = 0, y = 0, h = 0, step = 1, guard = 0;
  const pts = [[0, 0]];
  const segs = new Set();
  const move = (dx, dy, n) => {
    for (let i = 0; i < n; i++) {
      const nx = rd(x + dx), ny = rd(y + dy);
      const a = `${rd(x)},${rd(y)}`, b = `${nx},${ny}`;
      segs.add(a < b ? `${a}|${b}` : `${b}|${a}`);
      x = nx;
      y = ny;
    }
    pts.push([x, y]);
  };
  const fwd = (n) => move(Math.sin((h * Math.PI) / 180), -Math.cos((h * Math.PI) / 180), n);
  const exec = (list) => {
    for (const c of list) {
      if (++guard > 5000) throw new Error('turtle: program too long');
      if (c.t === 'go') move(GDX[c.d], GDY[c.d], c.n);
      else if (c.t === 'fd') fwd(c.n);
      else if (c.t === 'rt') h += c.a;
      else if (c.t === 'lt') h -= c.a;
      else if (c.t === 'set') step = c.v;
      else if (c.t === 'fdv') fwd(step);
      else if (c.t === 'inc') step += c.k;
      else if (c.t === 'rep') for (let i = 0; i < c.n; i++) exec(c.body);
    }
  };
  exec(prog);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return { pts, key: [...segs].sort().join(' '), segCount: segs.size, minX: Math.min(...xs), maxX: Math.max(...xs), minY: Math.min(...ys), maxY: Math.max(...ys), end: [rd(x), rd(y)] };
}

const clone = (v) => JSON.parse(JSON.stringify(v));
function nodesOf(list, out = []) {
  for (const c of list) {
    out.push(c);
    if (c.body) nodesOf(c.body, out);
  }
  return out;
}

const T_ANGLES = [45, 60, 72, 90, 120, 135, 144];

/** Programs one slip away from prog: a count off by one, a turn the other way, another angle, a step missed. */
function turtleMutants(prog, square = false) {
  const res = [];
  const count = nodesOf(prog).length;
  for (let i = 0; i < count; i++) {
    const node = nodesOf(prog)[i];
    const edits = [];
    if (node.t === 'go') {
      edits.push((c) => (c.n += 1));
      if (node.n > 1) edits.push((c) => (c.n -= 1));
      edits.push((c) => (c.d = (c.d + 2) % 4));
      edits.push((c) => (c.d = (c.d + 1) % 4));
    } else if (node.t === 'fd') {
      edits.push((c) => (c.n += 1));
      if (node.n > 1) edits.push((c) => (c.n -= 1));
    } else if (node.t === 'rt' || node.t === 'lt') {
      edits.push((c) => (c.t = c.t === 'rt' ? 'lt' : 'rt'));
      const alts = T_ANGLES.filter((a) => a !== node.a);
      if (!square) edits.push((c) => (c.a = alts[(i * 7 + c.a) % alts.length]));
      if (!square) edits.push((c) => (c.a = alts[(i * 3 + 1) % alts.length]));
    } else if (node.t === 'rep') {
      edits.push((c) => (c.n += 1));
      if (node.n > 2) edits.push((c) => (c.n -= 1));
    } else if (node.t === 'inc') {
      edits.push((c) => (c.k += 1));
      if (node.k > 1) edits.push((c) => (c.k -= 1));
    } else if (node.t === 'set') edits.push((c) => (c.v += 1));
    for (const e of edits) {
      const cl = clone(prog);
      e(nodesOf(cl)[i]);
      res.push(cl);
    }
  }
  // A command left out (top level only, when there are several).
  if (prog.length > 2) for (let i = 0; i < prog.length; i++) if (prog[i].t !== 'set') res.push(prog.filter((_, j) => j !== i));
  // Every turn the other way.
  const mirror = clone(prog);
  for (const c of nodesOf(mirror)) {
    if (c.t === 'rt' || c.t === 'lt') c.t = c.t === 'rt' ? 'lt' : 'rt';
    if (c.t === 'go' && c.d % 2) c.d = (c.d + 2) % 4;
  }
  res.push(mirror);
  return res;
}

/**
 * A drawing in words for screen readers: its lines, its size and where the pen stops. Two different
 * drawings of one puzzle are never given the same words (the generator skips a picture whose words repeat).
 */
function turtleWords(r) {
  const num = (v) => String(Math.round(Math.abs(v) * 10) / 10);
  const w = r.maxX - r.minX, h = r.maxY - r.minY;
  const [ex, ey] = r.end;
  const at = Math.abs(ex) < 0.05 && Math.abs(ey) < 0.05
    ? 'ends at the start'
    : `ends ${[Math.abs(ex) >= 0.05 ? `${num(ex)} ${ex > 0 ? 'right' : 'left'}` : '', Math.abs(ey) >= 0.05 ? `${num(ey)} ${ey > 0 ? 'down' : 'up'}` : ''].filter(Boolean).join(' and ')} from the start`;
  return `${plural(r.segCount, 'unit line')}, ${num(w)} wide and ${num(h)} tall, ${at}`;
}

/** A program as a flat list of command words, in order (for comparing programs part by part). */
const progTokens = (prog) => nodesOf(prog).map((c) => `${c.t} ${c.n ?? c.a ?? c.v ?? c.k ?? ''} ${c.d ?? ''}`);

/** Program as text lines (indented). */
function progLines(prog, ind = '') {
  const out = [];
  for (const c of prog) {
    if (c.t === 'fd') out.push(`${ind}forward ${c.n}`);
    else if (c.t === 'rt') out.push(`${ind}turn right ${c.a}°`);
    else if (c.t === 'lt') out.push(`${ind}turn left ${c.a}°`);
    else if (c.t === 'set') out.push(`${ind}step = ${c.v}`);
    else if (c.t === 'fdv') out.push(`${ind}forward step`);
    else if (c.t === 'inc') out.push(`${ind}step = step + ${c.k}`);
    else if (c.t === 'go') out.push(`${ind}${ARROW_WORDS[c.d]} ${c.n}`);
    else if (c.t === 'rep') out.push(`${ind}repeat ${c.n} times:`, ...progLines(c.body, `${ind}    `));
  }
  return out;
}

/** Program as one line, for options. */
function progInline(prog) {
  return prog
    .map((c) => {
      if (c.t === 'fd') return `forward ${c.n}`;
      if (c.t === 'rt') return `right ${c.a}°`;
      if (c.t === 'lt') return `left ${c.a}°`;
      if (c.t === 'set') return `step = ${c.v}`;
      if (c.t === 'fdv') return 'forward step';
      if (c.t === 'inc') return `step + ${c.k}`;
      if (c.t === 'go') return `${ARROW_WORDS[c.d]} ${c.n}`;
      return `repeat ${c.n}: [${progInline(c.body)}]`;
    })
    .join(', ');
}

/** A code card: the program as text lines. */
function codeCard(lines, ox, oy) {
  const lh = 22;
  const w = Math.max(...lines.map((l) => l.length)) * 9.2 + 28;
  const h = lines.length * lh + 16;
  let out = rect(ox, oy, w, h, { fill: CELL, stroke: SUB, sw: 1.5, rx: 8 });
  lines.forEach((l, i) => {
    const ind = l.length - l.trimStart().length;
    out += text(ox + 14 + ind * 6, oy + 8 + lh / 2 + i * lh, l.trimStart(), { size: 16, weight: 600, anchor: 'start' });
  });
  return { out, w, h };
}

/** Arrow tiles for an absolute-arrow program (levels 1 to 3). */
function arrowTiles(prog, ox, oy, maxW) {
  const T = 40;
  const tile = (c) => {
    const w = T + 20;
    return {
      w,
      draw: (x, y) =>
        rect(x, y, w, T, { fill: CELL, stroke: PAPER_LINE, sw: 2.5, rx: 7 }) +
        arrow(x + T / 2 - GDX[c.d] * 11, y + T / 2 - GDY[c.d] * 11, x + T / 2 + GDX[c.d] * 11, y + T / 2 + GDY[c.d] * 11, { sw: 3.5, head: 11 }) +
        text(x + T + 4, y + T / 2, c.n, { size: 19 }),
    };
  };
  const toks = prog.map((c) => {
    if (c.t === 'go') return tile(c);
    const inner = c.body.map(tile);
    const w = 34 + inner.reduce((s, t) => s + t.w + 6, 0) + 4;
    return {
      w,
      draw: (x, y) => {
        let out = rect(x, y - 5, w, T + 10, { fill: 'none', stroke: ACCENT, sw: 2.5, rx: 10 }) + text(x + 18, y + T / 2, `${c.n}×`, { size: 18, color: ACCENT });
        let ix = x + 34;
        for (const t of inner) {
          out += t.draw(ix, y);
          ix += t.w + 6;
        }
        return out;
      },
    };
  });
  let x = 0, y = 5, wMax = 0, out = '';
  for (const t of toks) {
    if (x > 0 && x + t.w > maxW) {
      x = 0;
      y += T + 16;
    }
    out += t.draw(ox + x, oy + y);
    x += t.w + 8;
    wMax = Math.max(wMax, x - 8);
  }
  return { out, w: wMax, h: y + T + 5 };
}

/** Draw a turtle drawing in a box of size S with unit u, centered on its own bounds. */
function turtlePicture(run, u, S, opts = {}) {
  const { grid = false, heading = false, label = 'A drawing' } = opts;
  const cx = S / 2 - ((run.minX + run.maxX) / 2) * u;
  const cy = S / 2 - ((run.minY + run.maxY) / 2) * u;
  const X = (x) => r1(cx + x * u), Y = (y) => r1(cy + y * u);
  let out = '';
  if (grid) {
    for (let gx = Math.floor(run.minX) - 1; gx <= Math.ceil(run.maxX) + 1; gx++) {
      for (let gy = Math.floor(run.minY) - 1; gy <= Math.ceil(run.maxY) + 1; gy++) {
        const px = cx + gx * u, py = cy + gy * u;
        if (px > 3 && px < S - 3 && py > 3 && py < S - 3) out += `<circle cx="${r1(px)}" cy="${r1(py)}" r="1.8" fill="${LINE}"/>`;
      }
    }
  }
  out += `<polyline points="${run.pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(' ')}" fill="none" stroke="${INK}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
  if (heading) out += `<polygon points="${X(0)},${r1(Y(0) - 9)} ${r1(X(0) - 6)},${r1(Y(0) + 4)} ${r1(X(0) + 6)},${r1(Y(0) + 4)}" fill="${col('green')}" stroke="${INK}" stroke-width="1.5"/>`;
  else out += `<circle cx="${X(0)}" cy="${Y(0)}" r="6" fill="${col('green')}" stroke="${INK}" stroke-width="1.5"/>`;
  return svg(S, S, out, label);
}

/** Shared unit so all drawings of one puzzle are drawn at the same scale. */
const turtleUnit = (runs, S, capU) => Math.min(capU, ...runs.map((r) => (S - 26) / Math.max(1, r.maxX - r.minX, r.maxY - r.minY)));

const turn = (rng, a) => ({ t: rng.chance(0.5) ? 'rt' : 'lt', a });
const POLYS = [[3, 120], [4, 90], [5, 72], [5, 144], [6, 60], [8, 45], [8, 135]];

/** A random program for a level (before checks). */
function turtleProgram(rng, level) {
  const goes = (n) => {
    const out = [];
    let last = -1;
    for (let i = 0; i < n; i++) {
      const d = rng.pick([0, 1, 2, 3].filter((x) => x !== last && (last < 0 || x !== (last + 2) % 4)));
      out.push({ t: 'go', d, n: rng.int(1, 3) });
      last = d;
    }
    return out;
  };
  if (level === 1) return goes(rng.int(2, 3));
  if (level === 2) return goes(rng.int(3, 4));
  if (level === 3) {
    const a = rng.pick([0, 1, 2, 3]);
    const b = rng.pick([(a + 1) % 4, (a + 3) % 4]);
    return [{ t: 'rep', n: rng.int(2, 3), body: [{ t: 'go', d: a, n: rng.int(1, 2) }, { t: 'go', d: b, n: rng.int(1, 2) }] }];
  }
  if (level === 4) {
    const k = rng.int(0, 2);
    if (k === 0) return [{ t: 'rep', n: rng.int(3, 4), body: [{ t: 'fd', n: rng.int(1, 3) }, turn(rng, 90)] }];
    if (k === 1) {
      const r = rng.chance(0.5);
      return [{ t: 'rep', n: rng.int(2, 4), body: [{ t: 'fd', n: rng.int(1, 2) }, { t: r ? 'rt' : 'lt', a: 90 }, { t: 'fd', n: rng.int(1, 2) }, { t: r ? 'lt' : 'rt', a: 90 }] }];
    }
    const r = rng.chance(0.5) ? 'rt' : 'lt';
    return [{ t: 'rep', n: 2, body: [{ t: 'fd', n: rng.int(1, 3) }, { t: r, a: 90 }, { t: 'fd', n: rng.int(1, 3) }, { t: r, a: 90 }] }];
  }
  if (level === 5) {
    const body = [{ t: 'fd', n: rng.int(1, 3) }, turn(rng, 90), { t: 'fd', n: rng.int(1, 3) }, turn(rng, 90)];
    const prog = [{ t: 'rep', n: rng.int(3, 4), body }];
    if (rng.chance(0.4)) prog.push({ t: 'fd', n: rng.int(1, 2) });
    return prog;
  }
  if (level === 6) {
    const [n, a] = rng.pick(POLYS);
    return [{ t: 'rep', n, body: [{ t: 'fd', n: rng.int(2, 3) }, { t: rng.chance(0.75) ? 'rt' : 'lt', a }] }];
  }
  if (level === 7) {
    return [{ t: 'rep', n: rng.int(3, 6), body: [{ t: 'fd', n: rng.int(1, 3) }, turn(rng, rng.pick(T_ANGLES)), { t: 'fd', n: rng.int(1, 3) }, turn(rng, rng.pick(T_ANGLES))] }];
  }
  if (level === 8) {
    const [m, b] = rng.pick([[4, 90], [3, 120], [6, 60], [2, 90]]);
    const n = rng.int(3, 6);
    return [{ t: 'rep', n, body: [{ t: 'rep', n: m, body: [{ t: 'fd', n: rng.int(1, 2) }, { t: 'rt', a: b }] }, { t: rng.chance(0.5) ? 'rt' : 'lt', a: rng.pick([45, 60, 72, 90, 120]) }] }];
  }
  if (level === 9) {
    return [{ t: 'set', v: rng.int(1, 2) }, { t: 'rep', n: rng.int(5, 8), body: [{ t: 'fdv' }, turn(rng, rng.pick([90, 90, 120, 60])), { t: 'inc', k: rng.int(1, 2) }] }];
  }
  return turtleProgram(rng, rng.pick([6, 7, 8, 9]));
}

const TURTLE_OPTS = [3, 4, 4, 4, 4, 4, 4, 5, 5, 5];

/**
 * Turtle drawing. Levels 1 to 3: arrow cards (up 2, right 3), from level 3 inside a repeat block.
 * Levels 4 and 5: forward and 90 degree turns in a loop. Level 6: polygons and stars. Level 7: two
 * turns per loop at mixed angles. Level 8: a loop inside a loop. Level 9: a spiral whose step grows.
 * Level 10: the picture is given and the player picks the program. Wrong drawings come from one slip:
 * a count off by one, a turn the other way, another angle or a command left out.
 */
function generateTurtle(rng, level) {
  const k = TURTLE_OPTS[level - 1] - 1;
  for (let attempt = 0; attempt < 300; attempt++) {
    const prog = turtleProgram(rng, level);
    const run = turtleRun(prog);
    const size = Math.max(run.maxX - run.minX, run.maxY - run.minY);
    if (run.segCount < (level <= 2 ? 3 : 5) || size > (level <= 5 ? 8 : 14)) continue;
    // Wrong drawings stay near the right one in size, so all pictures can share one scale.
    const ok = (r) => r.segCount >= 2 && Math.max(r.maxX - r.minX, r.maxY - r.minY) <= Math.max(size * 1.5, size + 2);
    const cands = rng.shuffle(turtleMutants(prog, level <= 5)).map((p) => ({ p, r: turtleRun(p) })).filter((c) => ok(c.r));
    const seen = new Set([run.key]);
    const seenText = new Set([progInline(prog)]);
    // Pictures are told apart by their spoken description too, so every option has its own label.
    const seenWords = new Set([turtleWords(run)]);
    const wrong = [];
    for (const c of cands) {
      if (seen.has(c.r.key) || seenText.has(progInline(c.p)) || seenWords.has(turtleWords(c.r))) continue;
      seen.add(c.r.key);
      seenText.add(progInline(c.p));
      seenWords.add(turtleWords(c.r));
      wrong.push(c);
      if (wrong.length === k) break;
    }
    if (wrong.length < k) continue;
    const relative = level >= 4;
    const grid = level <= 5;
    if (level === 10) {
      // Program options: wrong programs form a tree of slips, so a vote over the commands does not find the answer.
      const tree = treeWrong(rng, prog, (p) => turtleMutants(p), k, {
        keyOf: progInline,
        partsOf: progTokens,
        ok: (p) => {
          const r = turtleRun(p);
          return r.key !== run.key && ok(r);
        },
      });
      if (!tree) continue;
      wrong.splice(0, wrong.length, ...tree.map((p) => ({ p, r: turtleRun(p) })));
      const items = [{ p: prog, r: run, correct: true }, ...wrong].map((o) => ({ html: wordOption(progInline(o.p)), label: progInline(o.p), value: o.p, correct: !!o.correct }));
      const { options, answer, values } = finish(rng, items);
      const u = turtleUnit([run], 220, 30);
      return {
        prompt: 'The turtle starts at the green arrow, facing up, and draws a line as it moves. Which program draws this picture?',
        stem: turtlePicture(run, u, 220, { heading: true, label: 'A drawing made by the turtle' }),
        options,
        answer,
        layout: 'list',
        hint: 'Count the lines and look at the corners. Run each program in your head for one or two loops and compare.',
        explanation: `"${progInline(prog)}" draws exactly this picture (${plural(run.segCount, 'unit line')}). Each other program has a slip: a count, an angle or a turn direction is different.`,
        meta: { kind: 'turtle', mode: 'which_program', prog, values },
      };
    }
    const runs = [run, ...wrong.map((c) => c.r)];
    const u = turtleUnit(runs, 130, level <= 5 ? 26 : 22);
    const pic = (r) => turtlePicture(r, u, 130, { grid, heading: relative, label: `A drawing: ${turtleWords(r)}` });
    const items = [{ p: prog, r: run, correct: true }, ...wrong].map((o) => ({ html: pic(o.r), label: `Drawing: ${turtleWords(o.r)}`, value: o.p, correct: !!o.correct }));
    const { options, answer, values } = finish(rng, items);
    let stemBody, w, h;
    if (!relative) {
      const t = arrowTiles(prog, 10, 6, 320);
      stemBody = t.out;
      w = t.w + 20;
      h = t.h + 12;
    } else {
      const c = codeCard(progLines(prog), 4, 4);
      stemBody = c.out;
      w = c.w + 8;
      h = c.h + 8;
    }
    return {
      prompt: relative
        ? 'The turtle starts at the green arrow, facing up, and draws a line as it moves. Which picture does this program draw?'
        : level === 3
          ? 'The pen starts at the green dot. It does the arrows in the box again and again, as many times as the number says. Which picture does it draw?'
          : 'The pen starts at the green dot. It moves the way the arrows say, as many steps as the numbers say. Which picture does it draw?',
      stem: svg(w, h, stemBody, `Program: ${progLines(prog).map((l) => l.trim()).join(', ')}`),
      options,
      answer,
      layout: 'grid',
      hint: relative ? 'Draw it on paper one command at a time. Turns are from the turtle’s point of view: check which way each turn goes.' : 'Follow the arrows with your finger, one step for each number.',
      explanation: relative
        ? `Following the program draws ${plural(run.segCount, 'unit line')}${run.end[0] === 0 && run.end[1] === 0 ? ' and ends back at the start' : ''}. The other pictures each come from one slip, such as a turn the wrong way or a count off by one.`
        : `The arrows say ${progLines(prog).map((l) => l.trim().replace(/:$/, '')).join(', ')}. Only this picture follows them from the green dot.`,
      meta: { kind: 'turtle', mode: 'which_picture', prog, values },
    };
  }
  throw new Error('turtle: no puzzle found');
}

// =============================================================================================
// 3. Flow charts
// =============================================================================================

const F_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart'];
const F_COLORS = ['red', 'blue', 'yellow', 'green'];

/** Does an item { s, c, b } answer yes to a question { a: 'c' | 's' | 'b', v }? */
const askItem = (q, it) => (q.a === 'c' ? it.c === q.v : q.a === 's' ? it.s === q.v : it.b);
const qWords = (q) => (q.a === 'c' ? `Is it ${q.v}?` : q.a === 's' ? `Is it a ${q.v}?` : 'Is it big?');

/** Follow the chart from the top; returns the basket letter. */
function sortItem(node, it) {
  while (!node.leaf) node = askItem(node.q, it) ? node.yes : node.no;
  return node.leaf;
}

/** Build a decision tree. plan: a nested spec of 'q' nodes ({ yes, no }) and leaves (null). */
function buildTree(rng, plan, attrs, used = []) {
  if (!plan) return { leaf: '?' };
  const a = rng.pick(attrs.filter((x) => !used.includes(x)));
  const q = a === 'c' ? { a, v: rng.pick(F_COLORS) } : a === 's' ? { a, v: rng.pick(F_SHAPES) } : { a };
  return { q, yes: buildTree(rng, plan.yes, attrs, [...used, a]), no: buildTree(rng, plan.no, attrs, [...used, a]) };
}

/** Give leaves letters from left to right (yes on the left). */
function letterLeaves(node, next = { i: 0 }) {
  if (node.leaf) node.leaf = LETTERS[next.i++];
  else {
    letterLeaves(node.yes, next);
    letterLeaves(node.no, next);
  }
  return next.i;
}

function treeQuestions(node, out = []) {
  if (!node.leaf) {
    out.push(node.q);
    treeQuestions(node.yes, out);
    treeQuestions(node.no, out);
  }
  return out;
}

/** A random item, often matching a question in the tree so every basket can be reached. */
function flowItem(rng, tree, sized) {
  const qs = treeQuestions(tree);
  const cq = qs.filter((q) => q.a === 'c'), sq = qs.filter((q) => q.a === 's');
  return {
    c: cq.length && rng.chance(0.5) ? rng.pick(cq).v : rng.pick(F_COLORS),
    s: sq.length && rng.chance(0.5) ? rng.pick(sq).v : rng.pick(F_SHAPES),
    b: sized ? rng.chance(0.5) : true,
  };
}

function basketIcon(cx, cy, letter) {
  const d = `M${cx - 24} ${cy - 13}L${cx + 24} ${cy - 13}L${cx + 18} ${cy + 15}L${cx - 18} ${cy + 15}Z`;
  return `<path d="${d}" fill="${CELL}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>` + text(cx, cy + 1, letter, { size: 18 });
}

function questionIcon(q, cx, cy) {
  const diamond = `<polygon points="${cx},${cy - 25} ${cx + 36},${cy} ${cx},${cy + 25} ${cx - 36},${cy}" fill="${CELL}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
  let inner;
  if (q.a === 'c') inner = shape('circle', cx - 7, cy, 9, { color: q.v });
  else if (q.a === 's') inner = inkShape(q.v, cx - 7, cy, 9, 2.2);
  else inner = text(cx - 6, cy, 'big', { size: 13 });
  return diamond + inner + text(cx + (q.a === 'b' ? 15 : 11), cy, '?', { size: 17 });
}

/** Draw the tree: questions as diamonds, yes to the left, no to the right, baskets at the leaves. */
function drawTree(tree, top, item) {
  const leaves = [];
  const depth = (n) => (n.leaf ? 0 : 1 + Math.max(depth(n.yes), depth(n.no)));
  const D = depth(tree);
  const pos = new Map();
  const place = (n, d) => {
    if (n.leaf) {
      leaves.push(n);
      pos.set(n, { x: leaves.length - 1, d });
      return leaves.length - 1;
    }
    const a = place(n.yes, d + 1), b = place(n.no, d + 1);
    const x = (a + b) / 2;
    pos.set(n, { x, d });
    return x;
  };
  place(tree, 0);
  const sp = Math.min(84, 320 / leaves.length);
  const W = Math.max(leaves.length * sp + 30, 200);
  const X = (i) => W / 2 + (i - (leaves.length - 1) / 2) * sp;
  const Y = (d) => top + 30 + d * 74;
  let out = '';
  const walk = (n) => {
    const p = pos.get(n);
    if (n.leaf) {
      out += basketIcon(X(p.x), Y(p.d), n.leaf);
      return;
    }
    for (const [child, word] of [[n.yes, 'yes'], [n.no, 'no']]) {
      const c = pos.get(child);
      const x1 = X(p.x), y1 = Y(p.d) + 25, x2 = X(c.x), y2 = Y(c.d) - (child.leaf ? 15 : 26);
      out += arrow(x1, y1, x2, y2, { sw: 2, head: 8, color: SUB });
      const mx = (x1 + x2) / 2 + (word === 'yes' ? -14 : 14), my = (y1 + y2) / 2 - 4;
      out += text(mx, my, word, { size: 12, weight: 700, color: SUB });
      walk(child);
    }
    out += questionIcon(n.q, X(p.x), Y(p.d));
  };
  walk(tree);
  if (item) out += arrow(X(pos.get(tree).x), top - 6, X(pos.get(tree).x), Y(0) - 27, { sw: 2, head: 8, color: SUB });
  return { out, W, H: Y(D) + 22 };
}

const treeWords = (tree) => {
  const qs = treeQuestions(tree);
  return `A sorting chart with ${plural(qs.length, 'question')}: ${qs.map(qWords).join(' ')}`;
};

const itemOption = (it, sized) => svg(72, 72, shape(it.s, 36, 36, itemR(it, 25, 14), { color: it.c }), itemWords(it, sized));

// Plans: chain2 has two questions in a row; full2 has three; deep3 has four.
const P_ONE = { yes: null, no: null };
const P_CHAIN_YES = { yes: { yes: null, no: null }, no: null };
const P_CHAIN_NO = { yes: null, no: { yes: null, no: null } };
const P_FULL = { yes: { yes: null, no: null }, no: { yes: null, no: null } };
const P_DEEP = [
  { yes: { yes: { yes: null, no: null }, no: null }, no: { yes: null, no: null } },
  { yes: { yes: null, no: null }, no: { yes: null, no: { yes: null, no: null } } },
  { yes: { yes: null, no: { yes: null, no: null } }, no: { yes: null, no: null } },
  { yes: { yes: null, no: null }, no: { yes: { yes: null, no: null }, no: null } },
];

function sortingPuzzle(rng, level) {
  const sized = level >= 3;
  const attrs = sized ? ['c', 's', 'b'] : ['c', 's'];
  for (let attempt = 0; attempt < 300; attempt++) {
    const plan = level === 1 ? P_ONE : level <= 3 ? rng.pick([P_CHAIN_YES, P_CHAIN_NO]) : level === 5 ? rng.pick(P_DEEP) : P_FULL;
    const tree = buildTree(rng, plan, attrs);
    const nLeaves = letterLeaves(tree);
    const baskets = LETTERS.slice(0, nLeaves).split('');
    const mode = level === 1 || level === 3 ? 'which_item' : level === 6 ? 'count' : 'which_basket';
    let options, answer, values, prompt, stemItem = null, extra = '', explanation, label;
    if (mode === 'which_basket') {
      const target = rng.pick(baskets);
      let it = null;
      for (let t = 0; t < 400 && !it; t++) {
        const c = flowItem(rng, tree, sized);
        if (sortItem(tree, c) === target) it = c;
      }
      if (!it) continue;
      stemItem = it;
      ({ options, answer, values } = letterOptions(baskets, target, 'Basket'));
      prompt = 'This shape starts at the top and follows the arrows: yes or no at each question. Which basket does it land in?';
      explanation = `Answer each question for the ${itemWords(it, sized)} and follow yes or no. It lands in basket ${target}.`;
      label = `${treeWords(tree)}. The shape is a ${itemWords(it, sized)}.`;
    } else if (mode === 'which_item') {
      const target = rng.pick(baskets);
      const k = level === 1 ? 2 : 3;
      const right = [], wrong = [];
      for (let t = 0; t < 600 && (right.length < 1 || wrong.length < k); t++) {
        const c = flowItem(rng, tree, sized);
        const lands = sortItem(tree, c);
        if (lands === target) right.push(c);
        else wrong.push({ value: c, lands });
      }
      if (!right.length) continue;
      // Prefer wrong shapes that land in different baskets.
      const byBasket = [];
      const seenB = new Set();
      for (const w of wrong) if (!seenB.has(w.lands)) (seenB.add(w.lands), byBasket.push(w));
      const picked = pickWrong(right[0], [...byBasket, ...wrong], k);
      if (picked.length < k) continue;
      const items = [{ value: right[0], correct: true }, ...picked].map((o) => ({ ...o, html: itemOption(o.value, sized), label: itemWords(o.value, sized) }));
      ({ options, answer, values } = finish(rng, items));
      prompt = `Each shape starts at the top and follows the arrows: yes or no at each question. Which shape lands in basket ${target}?`;
      explanation = `The ${itemWords(right[0], sized)} answers the questions so that it reaches basket ${target}. The others land in other baskets.`;
      label = treeWords(tree);
    } else {
      const row = [];
      for (let i = 0; i < 6; i++) row.push(flowItem(rng, tree, sized));
      const counts = Object.fromEntries(baskets.map((b) => [b, 0]));
      for (const it of row) counts[sortItem(tree, it)]++;
      const target = rng.pick(baskets.filter((b) => counts[b] >= 1));
      const n = counts[target];
      ({ options, answer, values } = numberChoices(rng, n, baskets.filter((b) => b !== target).map((b) => counts[b]), 3, 0));
      prompt = `All six shapes go through the sorting chart. How many land in basket ${target}?`;
      explanation = `Sort each shape: ${baskets.map((b) => `${plural(counts[b], 'shape')} in ${b}`).join(', ')}. So ${plural(n, 'shape')} ${n === 1 ? 'lands' : 'land'} in basket ${target}.`;
      label = `${treeWords(tree)}. Shapes: ${rowWords(row, sized)}.`;
      extra = drawRow(row, 0, 0, 44);
      stemItem = row;
    }
    const top = mode === 'which_item' ? 6 : 64;
    const t = drawTree(tree, top, mode !== 'which_item');
    let body = t.out;
    if (mode === 'which_basket') body += shape(stemItem.s, t.W / 2, 30, itemR(stemItem, 22, 13), { color: stemItem.c });
    if (mode === 'count') body += `<g transform="translate(${r1(t.W / 2)} 28)">${extra}</g>`;
    const W = Math.max(t.W, mode === 'count' ? 6 * 44 + 10 : 0);
    if (W > t.W) body = `<g transform="translate(${r1((W - t.W) / 2)} 0)">${body}</g>`;
    return {
      prompt,
      stem: svg(W, t.H, body, label),
      options,
      answer,
      layout: 'row',
      hint: level <= 3 ? 'Start at the top. Answer the question, then follow the yes or no arrow.' : 'Take one shape at a time and answer each question on its way down.',
      explanation,
      meta: { kind: 'flow', mode, tree, item: mode === 'which_basket' ? stemItem : null, row: mode === 'count' ? stemItem : null, values },
    };
  }
  throw new Error('flow: no sorting puzzle');
}

// Number flow charts (levels 7 to 10).
const condWords = (c) => (c.t === 'even' ? 'Is n even?' : c.t === 'gt' ? `Is n > ${c.k}?` : c.t === 'lt' ? `Is n < ${c.k}?` : `Is n = ${c.k}?`);
const testCond = (c, n) => (c.t === 'even' ? n % 2 === 0 : c.t === 'gt' ? n > c.k : c.t === 'lt' ? n < c.k : n === c.k);
const opWords = (o) => (o.t === 'add' ? `n = n + ${o.k}` : o.t === 'sub' ? `n = n − ${o.k}` : o.t === 'mul' ? `n = n × ${o.k}` : o.t === 'half' ? 'n = n ÷ 2' : `n = ${o.k} × n + 1`);
const doOp = (o, n) => (o.t === 'add' ? n + o.k : o.t === 'sub' ? n - o.k : o.t === 'mul' ? n * o.k : o.t === 'half' ? n / 2 : o.k * n + 1);

/** Run a number chart. Straight: D1 then D2 once. Loop: D1, then stop if D2 says yes, else go round. */
function runChart(ch, n0, cap = 14) {
  let n = n0;
  const trail = [n];
  if (!ch.loop) {
    n = doOp(testCond(ch.c1, n) ? ch.y1 : ch.n1, n);
    trail.push(n);
    n = doOp(testCond(ch.c2, n) ? ch.y2 : ch.n2, n);
    trail.push(n);
    return { out: n, steps: 2, trail };
  }
  for (let s = 1; s <= cap; s++) {
    n = doOp(testCond(ch.c1, n) ? ch.y1 : ch.n1, n);
    trail.push(n);
    if (!Number.isInteger(n) || n < 0 || n > 999) return null;
    if (testCond(ch.c2, n)) return { out: n, steps: s, trail };
  }
  return null;
}

/**
 * Where a loop chart really ends, with no step cap: { out } when it stops, { never: true } when n
 * comes back to a number it had before (so it goes round for ever), null when n leaves 0..9999 or
 * stops being a whole number (not proven either way).
 */
function chartEnd(ch, n0) {
  let n = n0;
  const seen = new Set([n]);
  for (;;) {
    n = doOp(testCond(ch.c1, n) ? ch.y1 : ch.n1, n);
    if (!Number.isInteger(n) || n < 0 || n > 9999) return null;
    if (testCond(ch.c2, n)) return { out: n };
    if (seen.has(n)) return { never: true };
    seen.add(n);
  }
}

function randomChart(rng, loop) {
  const c1 = rng.chance(0.55) ? { t: 'even' } : { t: 'gt', k: rng.int(5, 15) };
  let y1, n1;
  if (c1.t === 'even') {
    y1 = { t: 'half' };
    n1 = rng.pick([{ t: 'mul1', k: 3 }, { t: 'add', k: rng.pick([1, 3, 5]) }, { t: 'add', k: 1 }]);
  } else {
    y1 = rng.chance(0.5) ? { t: 'sub', k: rng.int(2, 6) } : { t: 'half' };
    if (y1.t === 'half') {
      c1.t = 'even';
      delete c1.k;
    }
    n1 = rng.chance(0.5) ? { t: 'mul', k: 2 } : { t: 'add', k: rng.int(3, 9) };
  }
  if (!loop) {
    const c2 = rng.pick([{ t: 'gt', k: rng.int(6, 20) }, { t: 'even' }, { t: 'lt', k: rng.int(6, 20) }]);
    const y2 = c2.t === 'even' ? { t: 'half' } : rng.pick([{ t: 'sub', k: rng.int(2, 7) }, { t: 'add', k: rng.int(2, 9) }]);
    const n2 = rng.pick([{ t: 'mul', k: 2 }, { t: 'add', k: rng.int(1, 9) }, { t: 'mul', k: 3 }]);
    return { loop, c1, y1, n1, c2, y2, n2 };
  }
  const c2 = rng.pick([{ t: 'lt', k: rng.int(2, 9) }, { t: 'eq', k: 1 }, { t: 'gt', k: rng.int(30, 60) }]);
  return { loop, c1, y1, n1, c2 };
}

/** Draw a number chart: start box, question 1 with its two boxes, then question 2. */
function drawChart(ch, n0) {
  const box = (cx, cy, w, s, accent) => rect(cx - w / 2, cy - 16, w, 32, { fill: accent ? 'none' : CELL, stroke: accent ? ACCENT : INK, sw: 2, rx: 8 }) + text(cx, cy, s, { size: 14, weight: 600 });
  const diamond = (cx, cy, s) => `<polygon points="${cx},${cy - 29} ${cx + 70},${cy} ${cx},${cy + 29} ${cx - 70},${cy}" fill="${CELL}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>` + text(cx, cy, s, { size: 13.5, weight: 600 });
  const lab = (x, y, s, anchor = 'middle') => text(x, y, s, { size: 12, color: SUB, anchor });
  const A = { sw: 2, head: 8, color: SUB };
  let out = box(140, 24, 130, `start: n = ${n0}`, true);
  out += arrow(140, 40, 140, 62, A);
  out += diamond(140, 92, condWords(ch.c1));
  out += arrow(210, 92, 240, 92, A) + lab(225, 82, 'yes');
  out += box(296, 92, 108, opWords(ch.y1));
  out += arrow(140, 121, 140, 144, A) + lab(148, 133, 'no', 'start');
  out += box(140, 160, 124, opWords(ch.n1));
  out += line(296, 108, 296, 196, { color: SUB, sw: 2 }) + arrow(296, 196, 144, 196, A);
  out += arrow(140, 176, 140, 213, A);
  out += diamond(140, 243, condWords(ch.c2));
  let H;
  if (ch.loop) {
    out += arrow(210, 243, 240, 243, A) + lab(225, 233, 'yes');
    out += box(296, 243, 108, 'stop: show n', true);
    out += lab(148, 282, 'no', 'start');
    out += `<polyline points="140,272 140,292 22,292 22,51" fill="none" stroke="${SUB}" stroke-width="2" stroke-linejoin="round"/>` + arrow(22, 51, 136, 51, A);
    H = 304;
  } else {
    out += arrow(210, 243, 240, 243, A) + lab(225, 233, 'yes');
    out += box(296, 243, 108, opWords(ch.y2));
    out += arrow(140, 272, 140, 296, A) + lab(148, 284, 'no', 'start');
    out += box(140, 312, 124, opWords(ch.n2));
    out += line(296, 259, 296, 350, { color: SUB, sw: 2 }) + arrow(296, 350, 144, 350, A);
    out += arrow(140, 328, 140, 364, A);
    out += box(140, 381, 110, 'out: ?', true);
    H = 402;
  }
  const words = ch.loop
    ? `Start with n = ${n0}. ${condWords(ch.c1)} If yes, ${opWords(ch.y1)}; if no, ${opWords(ch.n1)}. Then: ${condWords(ch.c2)} If yes, stop; if no, go back to the first question.`
    : `Start with n = ${n0}. ${condWords(ch.c1)} If yes, ${opWords(ch.y1)}; if no, ${opWords(ch.n1)}. Then: ${condWords(ch.c2)} If yes, ${opWords(ch.y2)}; if no, ${opWords(ch.n2)}.`;
  return svg(352, H, out, words);
}

function numberChartPuzzle(rng, level) {
  const loop = level >= 8;
  const stepRange = level === 8 ? [2, 5] : level === 9 ? [3, 7] : [4, 9];
  for (let attempt = 0; attempt < 600; attempt++) {
    const ch = randomChart(rng, loop);
    if (!loop) {
      let n0 = rng.int(3, 20);
      // Sometimes the number lands right on a "greater than" line, to test > against ≥.
      if (ch.c1.t === 'gt' && rng.chance(0.3)) n0 = ch.c1.k;
      const res = runChart(ch, n0);
      if (res.out < 0 || res.out > 200 || !Number.isInteger(res.out)) continue;
      if (ch.c1.t === 'even' && ch.y1.t !== 'half') continue;
      if (ch.c2.t === 'even' && ch.y2.t !== 'half') continue;
      const n1 = res.trail[1];
      const named = [
        doOp(testCond(ch.c2, doOp(testCond(ch.c1, n0) ? ch.n1 : ch.y1, n0)) ? ch.y2 : ch.n2, doOp(testCond(ch.c1, n0) ? ch.n1 : ch.y1, n0)),
        doOp(testCond(ch.c2, n1) ? ch.n2 : ch.y2, n1),
        n1,
      ];
      const { options, answer, values } = numberChoices(rng, res.out, named, 3, 0);
      return {
        prompt: 'Follow the flow chart from the start. What number comes out?',
        stem: drawChart(ch, n0),
        options,
        answer,
        layout: 'row',
        hint: 'Answer the first question for the start number, do that box, then answer the second question for the new number.',
        explanation: `n goes ${res.trail.join(' → ')}. So the number that comes out is ${res.out}.`,
        meta: { kind: 'flow', mode: 'number', chart: ch, n0, values },
      };
    }
    if (level < 10) {
      const n0 = rng.int(3, 30);
      const res = runChart(ch, n0);
      if (!res || res.steps < stepRange[0] || res.steps > stepRange[1]) continue;
      if (testCond(ch.c2, n0)) continue;
      if (level === 8) {
        const prev = res.trail[res.trail.length - 2];
        const more = doOp(testCond(ch.c1, res.out) ? ch.y1 : ch.n1, res.out);
        const { options, answer, values } = numberChoices(rng, res.out, [prev, more], 3, 0);
        return {
          prompt: 'Follow the flow chart from the start, going round until it says stop. What number does it show?',
          stem: drawChart(ch, n0),
          options,
          answer,
          layout: 'row',
          hint: 'Write down n after each box. Check the stop question every time you reach it.',
          explanation: `n goes ${res.trail.join(' → ')}, and then the stop question says yes. So it shows ${res.out}.`,
          meta: { kind: 'flow', mode: 'loop_out', chart: ch, n0, values },
        };
      }
      const { options, answer, values } = numberChoices(rng, res.steps, [res.steps + 1, res.steps - 1], 3, 1);
      return {
        prompt: 'Follow the flow chart from the start until it says stop. How many times does n change?',
        stem: drawChart(ch, n0),
        options,
        answer,
        layout: 'row',
        hint: 'Count one change for each box you pass through. Check the stop question after each change.',
        explanation: `n goes ${res.trail.join(' → ')}: that is ${plural(res.steps, 'change')} before the stop question says yes.`,
        meta: { kind: 'flow', mode: 'loop_steps', chart: ch, n0, values },
      };
    }
    // Level 10: which start number gives this output?
    const s = rng.int(4, 30);
    const res = runChart(ch, s);
    if (!res || res.steps < stepRange[0] || res.steps > stepRange[1] || testCond(ch.c2, s)) continue;
    // A wrong start number must be proven to end elsewhere: the capped run above cannot tell
    // "never stops" from "stops after many steps", so each one is run to the end (or to a repeat).
    const proven = (v) => {
      const e = chartEnd(ch, v);
      return e !== null && (e.never || e.out !== res.out);
    };
    const near = [1, 2, 3, 4, 5, 6].flatMap((d) => [s - d, s + d]).concat([s * 2]).filter((v) => v >= 2 && proven(v));
    const below = rng.shuffle(near.filter((v) => v < s)), above = rng.shuffle(near.filter((v) => v > s));
    const lo = Math.max(0, 4 - above.length), hi = Math.min(4, below.length);
    if (lo > hi) continue;
    const kb = rng.int(lo, hi);
    const wrong = [...below.slice(0, kb), ...above.slice(0, 4 - kb)].map((v) => ({ value: v }));
    const items = [{ value: s, correct: true }, ...wrong].map((o) => ({ ...o, html: numberOption(o.value), label: String(o.value) }));
    const { options, answer, values } = finish(rng, items);
    const ch2 = clone(ch);
    return {
      prompt: `Which start number makes this flow chart stop and show ${res.out}?`,
      stem: drawChart(ch2, '?'),
      options,
      answer,
      layout: 'row',
      hint: 'Try each start number. Write down n after each box until the stop question says yes.',
      explanation: `Starting at ${s}, n goes ${res.trail.join(' → ')} and stops at ${res.out}. The other start numbers stop at a different number or never stop.`,
      meta: { kind: 'flow', mode: 'which_start', chart: ch, target: res.out, values },
    };
  }
  throw new Error('flow: no number chart');
}

/**
 * Flow charts. Levels 1 to 6: a sorting chart of yes/no questions about color, shape and size, with
 * baskets at the ends: one question (level 1), two in a row (2 and 3), three (4 and 6), four (5).
 * The player finds the basket for a shape, the shape for a basket, or counts a row of six (level 6).
 * Levels 7 to 10: number charts: two questions in a row (7), a loop until a stop question (8), how
 * many times n changes (9), and which start number gives an output (10).
 */
function generateFlow(rng, level) {
  return level <= 6 ? sortingPuzzle(rng, level) : numberChartPuzzle(rng, level);
}

// =============================================================================================
// 4. Counting out
// =============================================================================================

const RING_COLORS = ['red', 'blue', 'green', 'orange', 'purple', 'yellow'];

/** Children 0..n-1 in a circle; count k from `start` (start is 1). Returns the order in which they leave. */
function countOut(n, k, start = 0) {
  const ring = [...Array(n).keys()];
  const order = [];
  let i = start;
  while (ring.length) {
    i = (i + k - 1) % ring.length;
    order.push(ring.splice(i, 1)[0]);
    if (i === ring.length) i = 0;
  }
  return order;
}

function drawCircle(n, start, gone = []) {
  const R = n <= 6 ? 96 : n <= 10 ? 112 : 128;
  const cr = n <= 8 ? 21 : n <= 12 ? 18 : 15;
  const S = 2 * (R + cr) + 46;
  const c = S / 2;
  let out = '';
  // A clockwise arrow in the middle.
  const ar = R * 0.42;
  const a0 = (-150 * Math.PI) / 180, a1 = (-30 * Math.PI) / 180;
  const p0 = [c + ar * Math.cos(a0), c + ar * Math.sin(a0)], p1 = [c + ar * Math.cos(a1), c + ar * Math.sin(a1)];
  out += `<path d="M${r1(p0[0])} ${r1(p0[1])}A${r1(ar)} ${r1(ar)} 0 0 1 ${r1(p1[0])} ${r1(p1[1])}" fill="none" stroke="${ACCENT}" stroke-width="3"/>`;
  const tx = -Math.sin(a1), ty = Math.cos(a1);
  out += `<polygon points="${r1(p1[0] + tx * 10)},${r1(p1[1] + ty * 10)} ${r1(p1[0] - ty * 6)},${r1(p1[1] + tx * 6)} ${r1(p1[0] + ty * 6)},${r1(p1[1] - tx * 6)}" fill="${ACCENT}"/>`;
  for (let i = 0; i < n; i++) {
    const a = ((-90 + (360 * i) / n) * Math.PI) / 180;
    const x = c + R * Math.cos(a), y = c + R * Math.sin(a);
    const out_ = gone.includes(i);
    out += `<circle cx="${r1(x)}" cy="${r1(y)}" r="${cr}" fill="${CELL}" stroke="var(--pz-${RING_COLORS[i % RING_COLORS.length]}-line)" stroke-width="4"${out_ ? ' stroke-dasharray="4 4" opacity="0.5"' : ''}/>`;
    out += text(x, y + 1, LETTERS[i], { size: cr * 0.95 });
    if (i === start) {
      const ox = c + (R + cr + 12) * Math.cos(a), oy = c + (R + cr + 12) * Math.sin(a);
      out += shape('star', ox, oy, 9, { color: 'yellow', sw: 1.5 });
    }
  }
  return { out, S };
}

const COUNT_CFG = [
  { n: [4, 4], mode: 'stop' },
  { n: [4, 5], mode: 'stop_wrap' },
  { n: [5, 5], k: [2, 3], mode: 'second' },
  { n: [5, 5], k: [2, 2], mode: 'last', opts: 5 },
  { n: [6, 6], k: [2, 3], mode: 'last', opts: 4 },
  { n: [7, 7], k: [3, 4], mode: 'last', opts: 5 },
  { n: [8, 8], k: [3, 5], mode: 'nth', opts: 5 },
  { n: [10, 10], k: [3, 6], mode: 'last', opts: 5 },
  { n: [12, 12], k: [3, 7], mode: 'last', opts: 6 },
  { n: [15, 16], k: [4, 9], mode: 'last', opts: 6 },
];
const ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth'];

/**
 * Counting out. Children stand in a circle, lettered clockwise; a star marks where counting starts.
 * Level 1: count to a number up to 4 and say where you stop; level 2: the count goes round the circle.
 * Level 3: every k-th child sits down; who sits down second. Levels 4 to 10: who is left at the end
 * (level 7: who leaves 4th or 5th), with 5 to 16 children and steps up to 9. Wrong answers are the
 * results for a step one bigger or smaller, for counting the start child as 0, and other leavers.
 */
function generateCounting(rng, level) {
  const cfg = COUNT_CFG[level - 1];
  for (let attempt = 0; attempt < 200; attempt++) {
    const n = rng.int(cfg.n[0], cfg.n[1]);
    const start = level >= 6 ? rng.int(0, n - 1) : 0;
    const letters = LETTERS.slice(0, n).split('');
    const pic = drawCircle(n, start);
    const S = `${letters[start]}`;
    let right, wrongs = [], prompt, explanation, hint;
    if (cfg.mode === 'stop' || cfg.mode === 'stop_wrap') {
      const c = cfg.mode === 'stop' ? rng.int(2, n) : rng.int(n + 1, 2 * n - 1);
      right = letters[(start + c - 1) % n];
      prompt = `Count around the circle the way the arrow points. Start at the star: ${S} is 1. Where do you say ${c}?`;
      hint = 'Touch each child as you count. Keep going around if you need to.';
      explanation = `Counting 1 to ${c} from ${S} stops at ${right}.`;
      const { options, answer, values } = letterOptions(letters, right, 'Child');
      return { prompt, stem: svg(pic.S, pic.S, pic.out, `${n} children in a circle, ${letters.join(', ')}, clockwise. Counting starts at ${S}.`), options, answer, layout: 'row', hint, explanation, meta: { kind: 'counting', mode: cfg.mode, n, start, c, values } };
    }
    const k = rng.int(cfg.k[0], cfg.k[1]);
    const order = countOut(n, k, start);
    let ask;
    if (cfg.mode === 'second') ask = 1;
    else if (cfg.mode === 'nth') ask = rng.int(3, 4);
    else ask = n - 1;
    right = letters[order[ask]];
    const alt = (kk, st = start) => letters[countOut(n, kk, st)[ask]];
    const named = [alt(k + 1), k > 2 ? alt(k - 1) : null, alt(k, (start + 1) % n), letters[order[ask - 1]], ask + 1 < n ? letters[order[ask + 1]] : null, letters[order[0]]];
    if (cfg.mode === 'second') {
      // Everyone is an option for small circles.
      const { options, answer, values } = letterOptions(letters, right, 'Child');
      prompt = `Count around the circle the way the arrow points, starting at the star (${S} is 1). Child number ${k} sits down. Then start again at the next child and count to ${k}. Who sits down next?`;
      hint = 'Skip the child who sat down when you count the second time.';
      explanation = `First ${letters[order[0]]} sits down, then counting from the next child reaches ${right}.`;
      return { prompt, stem: svg(pic.S, pic.S, pic.out, `${n} children in a circle, ${letters.join(', ')}, clockwise. Counting starts at ${S}.`), options, answer, layout: 'row', hint, explanation, meta: { kind: 'counting', mode: cfg.mode, n, k, start, ask, values } };
    }
    const kOpts = cfg.opts - 1;
    const cands = [...named.filter(Boolean), ...rng.shuffle(letters)].map((l) => ({ value: l }));
    wrongs = pickWrong(right, cands, kOpts);
    if (wrongs.length < kOpts) continue;
    const { options, answer, values } = letterOptions([right, ...wrongs.map((w) => w.value)], right, 'Child');
    const what = cfg.mode === 'nth' ? `Who is the ${ORDINAL[ask]} to leave?` : 'Who is left at the end?';
    prompt = `Count around the circle the way the arrow points, starting at the star (${S} is 1). Every ${ORDINAL[k - 1]} child leaves the circle, and counting goes on from the next child. ${what}`;
    hint = 'Cross out each child who leaves, and keep counting from the next one. Do not count children who have left.';
    explanation = `They leave in this order: ${order.slice(0, cfg.mode === 'nth' ? ask + 1 : n - 1).map((i) => letters[i]).join(', ')}${cfg.mode === 'nth' ? '' : `. ${right} is left`}.`;
    return { prompt, stem: svg(pic.S, pic.S, pic.out, `${n} children in a circle, ${letters.join(', ')}, clockwise. Counting starts at ${S}.`), options, answer, layout: 'row', hint, explanation, meta: { kind: 'counting', mode: cfg.mode, n, k, start, ask, values } };
  }
  throw new Error('counting: no puzzle');
}

// =============================================================================================
// 5. Shell game (swap tracing)
// =============================================================================================

const SWAP_CFG = [
  { n: 3, s: 1 }, { n: 3, s: 2 }, { n: 3, s: 3 }, { n: 4, s: 4 }, { n: 4, s: 5 },
  { n: 5, s: 6 }, { n: 5, s: 7 }, { n: 4, s: 3, reps: [2, 2] }, { n: 5, s: 4, reps: [3, 3] }, { n: 5, s: 4, reps: [5, 9] },
];

/** Where the ball is after the swaps (each swap exchanges the cups at two places), done `reps` times. */
function trackBall(p, swaps, reps = 1) {
  const trail = [p];
  for (let r = 0; r < reps; r++) {
    for (const [a, b] of swaps) p = p === a ? b : p === b ? a : p;
    trail.push(p);
  }
  return { end: p, trail };
}

function cupAt(cx, by, lifted, ball) {
  let out = '';
  if (ball) out += shape('circle', cx, by - 12, 11, { color: 'yellow', sw: 2 });
  const y = by - (lifted ? 34 : 0);
  const d = `M${cx - 22} ${y}L${cx - 15} ${y - 44}L${cx + 15} ${y - 44}L${cx + 22} ${y}Z`;
  out += `<path d="${d}" fill="${col('red')}" stroke="${INK}" stroke-width="2.2" stroke-linejoin="round"/>`;
  return out;
}

/**
 * Shell game. A yellow ball sits under one cup (shown lifted); then the cups at two places swap, step
 * by step. Levels 1 to 3: 3 cups and 1 to 3 swaps; 4 to 7: 4 or 5 cups and 4 to 7 swaps; 8 and 9: a
 * short list done 2 or 3 times; 10: a list done 5 to 9 times, where spotting the repeat cycle helps.
 */
function generateSwaps(rng, level) {
  const cfg = SWAP_CFG[level - 1];
  const n = cfg.n;
  for (let attempt = 0; attempt < 100; attempt++) {
    const p0 = rng.int(0, n - 1);
    const swaps = [];
    let p = p0;
    for (let i = 0; i < cfg.s; i++) {
      let a, b;
      for (let t = 0; t < 30; t++) {
        a = rng.int(0, n - 1);
        b = rng.int(0, n - 2);
        if (b >= a) b++;
        if (level === 1 && a !== p && b !== p) continue;
        const last = swaps[swaps.length - 1];
        if (last && Math.min(a, b) === Math.min(...last) && Math.max(a, b) === Math.max(...last)) continue;
        break;
      }
      swaps.push([Math.min(a, b), Math.max(a, b)]);
      p = p === a ? b : p === b ? a : p;
    }
    const reps = cfg.reps ? rng.int(cfg.reps[0], cfg.reps[1]) : 1;
    const { end, trail } = trackBall(p0, swaps, reps);
    if (level >= 2 && !swaps.some(([a, b]) => a === p0 || b === p0)) continue;
    if (cfg.reps && trackBall(p0, swaps, 1).end === p0) continue;
    // Stem: cups in a row with the ball under the lifted cup, then one line per swap.
    const gap = 62;
    const W = Math.max(n * gap + 70, 260);
    const xs = [...Array(n).keys()].map((i) => W / 2 - 10 + (i - (n - 1) / 2) * gap);
    let body = '';
    for (let i = 0; i < n; i++) {
      body += cupAt(xs[i], 98, i === p0, i === p0);
      body += text(xs[i], 116, LETTERS[i], { size: 16, color: SUB });
    }
    let y = 158;
    swaps.forEach(([a, b], s) => {
      body += text(16, y, `${s + 1}.`, { size: 13, color: SUB, anchor: 'start' });
      for (let i = 0; i < n; i++) body += `<circle cx="${r1(xs[i])}" cy="${y}" r="5" fill="${i === a || i === b ? ACCENT : LINE}"/>`;
      const x1 = xs[a] + 8, x2 = xs[b] - 8, mid = (x1 + x2) / 2;
      const h = 7 + (b - a) * 2;
      body += `<path d="M${r1(x1)} ${y - 4}Q${r1(mid)} ${y - 4 - 2 * h} ${r1(x2)} ${y - 4}" fill="none" stroke="${ACCENT}" stroke-width="2.5"/>`;
      body += `<polygon points="${r1(x1 - 2)},${y - 1} ${r1(x1 + 7)},${y - 6} ${r1(x1 + 1)},${y - 12}" fill="${ACCENT}"/><polygon points="${r1(x2 + 2)},${y - 1} ${r1(x2 - 7)},${y - 6} ${r1(x2 - 1)},${y - 12}" fill="${ACCENT}"/>`;
      y += 34;
    });
    if (cfg.reps) {
      const top = 140, bot = y - 22;
      const bx = xs[n - 1] + 26;
      body += `<polyline points="${bx},${top} ${bx + 8},${top} ${bx + 8},${bot} ${bx},${bot}" fill="none" stroke="${INK}" stroke-width="2"/>`;
      body += text(bx + 12, (top + bot) / 2, `${reps}×`, { size: 18, anchor: 'start' });
    }
    const H = y - 12;
    const letters = LETTERS.slice(0, n).split('');
    const { options, answer, values } = letterOptions(letters, LETTERS[end], 'Place');
    const swapWords = swaps.map(([a, b]) => `${LETTERS[a]} and ${LETTERS[b]}`).join('; ');
    const prompt = cfg.reps
      ? `The ball starts under the lifted cup. Each arrow swaps the cups at two places. All the swaps, in order, are done ${reps} times. Where is the ball at the end?`
      : level === 1
        ? 'The ball is under the lifted cup. The arrow swaps two cups. Where is the ball now?'
        : 'The ball starts under the lifted cup. Each arrow swaps the cups at two places, one swap after another. Where is the ball at the end?';
    const explanation = cfg.reps
      ? `After each round of swaps the ball is at ${trail.map((i) => LETTERS[i]).join(' → ')}.${reps >= 5 ? ' The places repeat in a cycle, which makes many rounds quick to work out.' : ''}`
      : `Follow only the cup with the ball: ${[p0, ...swaps.map((_, i) => trackBall(p0, swaps.slice(0, i + 1)).end)].map((i) => LETTERS[i]).join(' → ')}.`;
    return {
      prompt,
      stem: svg(W + 30, H, body, `${n} cups at places ${letters.join(', ')}. The ball starts at ${LETTERS[p0]}. Swaps: ${swapWords}${cfg.reps ? `, done ${reps} times` : ''}.`),
      options,
      answer,
      layout: 'row',
      hint: cfg.reps ? 'Find where the ball is after one round. Then do the round again from there.' : 'Only the cup with the ball matters. A swap that does not touch its place leaves it where it is.',
      explanation,
      meta: { kind: 'swaps', n, start: p0, swaps, reps, values },
    };
  }
  throw new Error('swaps: no puzzle');
}

// =============================================================================================
// 6. Paint bucket (flood fill)
// =============================================================================================

const FF_COLORS = ['red', 'blue', 'yellow', 'green'];

/** Cells joined to i by sides (or also corners when diag) that have the same color. */
function region(grid, w, h, i, diag = false) {
  const c = grid[i];
  const seen = new Set([i]);
  const q = [i];
  while (q.length) {
    const j = q.pop();
    const x = j % w, y = (j - x) / w;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dy) continue;
        if (!diag && dx && dy) continue;
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const k = ny * w + nx;
        if (!seen.has(k) && grid[k] === c) (seen.add(k), q.push(k));
      }
    }
  }
  return seen;
}

function fill(grid, w, h, i, color) {
  const out = grid.slice();
  for (const j of region(grid, w, h, i)) out[j] = color;
  return out;
}

function randomGrid(rng, w, h, colors, clump = 0.45) {
  const g = [];
  for (let i = 0; i < w * h; i++) {
    const x = i % w;
    if (rng.chance(clump) && i > 0) g.push(rng.chance(0.5) && x > 0 ? g[i - 1] : i >= w ? g[i - w] : g[i - 1]);
    else g.push(rng.pick(colors));
  }
  return g;
}

function bucketMark(cx, cy, s, color, num) {
  return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r1(s)}" fill="${CELL}" stroke="${INK}" stroke-width="2"/>` + (num ? text(cx, cy + 0.5, num, { size: s * 1.15 }) : drop(cx, cy + s * 0.12, s * 0.68, color));
}

function drawGridColors(grid, w, h, cs, ox, oy) {
  let out = '';
  for (let i = 0; i < w * h; i++) {
    const x = i % w, y = (i - x) / w;
    out += `<rect x="${r1(ox + x * cs)}" y="${r1(oy + y * cs)}" width="${cs}" height="${cs}" fill="${col(grid[i])}" stroke="${INK}" stroke-width="1.5"/>`;
  }
  return out;
}

const gridWords = (grid, w) => {
  const rows = [];
  for (let y = 0; y < grid.length / w; y++) rows.push(grid.slice(y * w, y * w + w).join(' '));
  return rows.join('; ');
};

/** Fewest clicks on the top left square to make the grid one color (breadth-first search). */
function floodItMin(grid, w, h, colors) {
  const all = w * h;
  const start = { g: grid, n: region(grid, w, h, 0).size, path: [] };
  if (start.n === all) return { min: 0, path: [] };
  let layer = [start];
  const seen = new Set([key(grid)]);
  for (let d = 1; d <= 20; d++) {
    const next = [];
    for (const s of layer) {
      for (const c of colors) {
        if (c === s.g[0]) continue;
        const g = fill(s.g, w, h, 0, c);
        const n = region(g, w, h, 0).size;
        if (n === s.n) continue;
        if (n === all) return { min: d, path: [...s.path, c] };
        const k = key(g);
        if (seen.has(k)) continue;
        seen.add(k);
        next.push({ g, n, path: [...s.path, c] });
      }
    }
    layer = next;
  }
  return null;
}

const FF_CFG = [
  { w: 4, colors: 2, mode: 'picture', opts: 3 },
  { w: 4, colors: 3, mode: 'picture', opts: 4 },
  { w: 5, colors: 3, mode: 'picture', opts: 4 },
  { w: 5, colors: 3, mode: 'count', opts: 4 },
  { w: 6, colors: 3, mode: 'count', opts: 4 },
  { w: 6, colors: 3, mode: 'two', opts: 4 },
  { w: 7, colors: 4, mode: 'two', opts: 5 },
  { w: 4, colors: 3, mode: 'floodit', opts: 4, min: 3 },
  { w: 5, colors: 3, mode: 'floodit', opts: 4, min: 4 },
  { w: 5, colors: 4, mode: 'floodit', opts: 5, min: 5 },
];

/**
 * Paint bucket. The bucket pours a new color on one square, and the paint spreads to every square of
 * the same color joined to it by a side. Levels 1 to 3: pick the picture after painting (wrong pictures
 * paint every square of that color, spread across corners, or paint one square only). Levels 4 and 5:
 * how many squares change. Levels 6 and 7: two pours in a row, where the second one meets the merged
 * area. Levels 8 to 10: the fewest pours on the top left square to make the whole grid one color.
 */
function generateFlood(rng, level) {
  const cfg = FF_CFG[level - 1];
  const w = cfg.w, h = cfg.w;
  const cs = Math.min(46, Math.floor(300 / w));
  for (let attempt = 0; attempt < 400; attempt++) {
    const colors = rng.sample(FF_COLORS, cfg.colors);
    const grid = randomGrid(rng, w, h, colors);
    if (new Set(grid).size < cfg.colors) continue;
    const gw = w * cs;
    if (cfg.mode === 'floodit') {
      const res = floodItMin(grid, w, h, colors);
      if (!res || res.min < cfg.min || res.min > cfg.min + 3) continue;
      const regions = new Set();
      const seenCells = new Set();
      for (let i = 0; i < w * h; i++) if (!seenCells.has(i)) { for (const j of region(grid, w, h, i)) seenCells.add(j); regions.add(i); }
      const { options, answer, values } = numberChoices(rng, res.min, [res.min - 1, res.min + 1, regions.size - 1], cfg.opts - 1, 1);
      const body = drawGridColors(grid, w, h, cs, 10, 10) + bucketMark(10 + cs / 2, 10 + cs / 2, cs * 0.32, colors[0], '');
      return {
        prompt: 'Each pour on the top left square paints it a new color, and the paint fills its whole joined area, which grows as it meets squares of that color. What is the fewest pours to make the whole grid one color?',
        stem: svg(gw + 20, gw + 20, body, `A ${w} by ${w} grid of colors, row by row: ${gridWords(grid, w)}`),
        options,
        answer,
        layout: 'row',
        hint: 'Pick the color that joins the most squares, but check whether another color opens a bigger area for the next pour.',
        explanation: `${plural(res.min, 'pour')} is enough: ${res.path.join(', then ')}. Fewer pours cannot reach every color area.`,
        meta: { kind: 'flood', mode: 'floodit', grid, w, h, colors, values },
      };
    }
    const cell = rng.int(0, w * h - 1);
    const old = grid[cell];
    const reg = region(grid, w, h, cell);
    if (reg.size < 2) continue;
    const newColor = cfg.mode === 'picture' && level === 1 ? rng.pick(FF_COLORS.filter((c) => !colors.includes(c))) : rng.pick(FF_COLORS.filter((c) => c !== old));
    const after = fill(grid, w, h, cell, newColor);
    const sameAll = grid.map((c) => (c === old ? newColor : c));
    const diagReg = region(grid, w, h, cell, true);
    if (cfg.mode === 'picture') {
      if (key(sameAll) === key(after)) continue;
      // Spill: one extra square next to the area gets painted too.
      let extra = -1;
      for (const i of rng.shuffle([...reg])) {
        const x = i % w, y = (i - x) / w;
        const nb = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dx, dy]) => [x + dx, y + dy]).filter(([a, b]) => a >= 0 && b >= 0 && a < w && b < h).map(([a, b]) => b * w + a).filter((j) => !reg.has(j) && grid[j] !== newColor);
        if (nb.length) {
          extra = rng.pick(nb);
          break;
        }
      }
      // Slips, each applied to any picture: paint every square of the old color, spread across
      // corners, paint the poured square only, spill onto one more square. Wrong pictures are one or
      // two slips from the answer, built as a tree so no square-by-square vote finds the answer.
      const slips = (g) => [
        g.map((c, i) => (grid[i] === old ? newColor : c)),
        g.map((c, i) => (diagReg.has(i) ? newColor : c)),
        g.map((c, i) => (reg.has(i) && i !== cell ? old : c)),
        ...(extra >= 0 ? [g.map((c, i) => (i === extra ? newColor : c))] : []),
      ];
      const k = cfg.opts - 1;
      const tree = treeWrong(rng, after, slips, k, { partsOf: (g) => g });
      if (!tree) continue;
      const wrong = tree.map((v) => ({ value: v }));
      const ocs = Math.floor(120 / w);
      const pic = (g) => svg(ocs * w + 6, ocs * w + 6, drawGridColors(g, w, h, ocs, 3, 3), `Grid: ${gridWords(g, w)}`);
      const items = [{ value: after, correct: true }, ...wrong].map((o) => ({ ...o, html: pic(o.value), label: `Grid: ${gridWords(o.value, w)}` }));
      const { options, answer, values } = finish(rng, items);
      const cx = 10 + (cell % w) * cs + cs / 2, cy = 10 + Math.floor(cell / w) * cs + cs / 2;
      const body = drawGridColors(grid, w, h, cs, 10, 10) + bucketMark(cx, cy, cs * 0.34, newColor);
      return {
        prompt: `The paint bucket pours ${newColor} on the marked square. The paint spreads to every ${old} square that touches it by a side, and on from there. Which picture shows the grid after?`,
        stem: svg(gw + 20, gw + 20, body, `A ${w} by ${w} grid, row by row: ${gridWords(grid, w)}. ${cap(newColor)} paint is poured on row ${Math.floor(cell / w) + 1}, column ${(cell % w) + 1}.`),
        options,
        answer,
        layout: 'grid',
        hint: 'Paint only spreads through sides, not corners, and only through squares of the same color.',
        explanation: `${plural(reg.size, `${old} square`)} join the marked one by sides, so all of them turn ${newColor}. Other ${old} squares are cut off.`,
        meta: { kind: 'flood', mode: 'picture', grid, w, h, cell, color: newColor, values },
      };
    }
    if (cfg.mode === 'count') {
      const named = [[...grid].filter((c) => c === old).length, diagReg.size];
      if (named[0] === reg.size || reg.size < 4) continue;
      const { options, answer, values } = numberChoices(rng, reg.size, named, cfg.opts - 1, 1);
      const cx = 10 + (cell % w) * cs + cs / 2, cy = 10 + Math.floor(cell / w) * cs + cs / 2;
      const body = drawGridColors(grid, w, h, cs, 10, 10) + bucketMark(cx, cy, cs * 0.34, newColor);
      return {
        prompt: `The paint bucket pours ${newColor} on the marked square. The paint spreads to every ${old} square joined to it by sides. How many squares change color?`,
        stem: svg(gw + 20, gw + 20, body, `A ${w} by ${w} grid, row by row: ${gridWords(grid, w)}. ${cap(newColor)} paint is poured on row ${Math.floor(cell / w) + 1}, column ${(cell % w) + 1}.`),
        options,
        answer,
        layout: 'row',
        hint: 'Paint only spreads through sides, not corners.',
        explanation: `The marked square and the ${old} squares joined to it by sides make ${plural(reg.size, 'square')}.`,
        meta: { kind: 'flood', mode: 'count', grid, w, h, cell, color: newColor, values },
      };
    }
    // Two pours: the second lands inside the first area after it has grown.
    const grown = region(after, w, h, cell);
    if (grown.size <= reg.size) continue;
    const cell2 = rng.pick([...grown].filter((i) => i !== cell));
    const color2 = rng.pick(FF_COLORS.filter((c) => c !== newColor && colors.includes(c)));
    const final = fill(after, w, h, cell2, color2);
    const count = final.filter((c) => c === color2).length;
    const noMerge = grid.map((c, i) => (reg.has(i) ? color2 : c)).filter((c) => c === color2).length;
    const second = fill(grid, w, h, cell2, color2).filter((c) => c === color2).length;
    const { options, answer, values } = numberChoices(rng, count, [noMerge, second, after.filter((c) => c === color2).length], cfg.opts - 1, 1);
    const pos = (i) => [10 + (i % w) * cs + cs / 2, 10 + Math.floor(i / w) * cs + cs / 2];
    const body = drawGridColors(grid, w, h, cs, 10, 10) + bucketMark(...pos(cell), cs * 0.32, newColor, '1') + bucketMark(...pos(cell2), cs * 0.32, color2, '2');
    return {
      prompt: `First the bucket pours ${newColor} on square 1. Then it pours ${color2} on square 2. Each time the paint spreads to every square of the same color joined by sides. How many squares are ${color2} at the end?`,
      stem: svg(gw + 20, gw + 20, body, `A ${w} by ${w} grid, row by row: ${gridWords(grid, w)}. Pour 1, ${newColor}, on row ${Math.floor(cell / w) + 1}, column ${(cell % w) + 1}. Pour 2, ${color2}, on row ${Math.floor(cell2 / w) + 1}, column ${(cell2 % w) + 1}.`),
      options,
      answer,
      layout: 'row',
      hint: 'After the first pour, the new area joins any squares of its new color. The second pour fills that bigger area.',
      explanation: `The first pour makes a ${newColor} area of ${plural(grown.size, 'square')} (it joins the ${newColor} squares it touches). The second pour turns that whole area ${color2}, so ${count} squares are ${color2}.`,
      meta: { kind: 'flood', mode: 'two', grid, w, h, cell, color: newColor, cell2, color2, values },
    };
  }
  throw new Error('flood: no puzzle');
}

// =============================================================================================
// 7. Secret codes
// =============================================================================================

const WORDS4 = (
  'BALL BELL BILL FALL TALL TELL WALL WELL CALL CELL HALL HILL FILL MILL PILL SAND BAND HAND LAND WIND KIND MIND FIND ' +
  'BIRD BARK PARK DARK MARK LAKE CAKE MAKE BAKE TAKE RAKE BIKE LIKE HIKE KITE BITE NOSE ROSE HOSE BONE CONE TONE ' +
  'FISH DISH WISH SHIP SHOP STOP SPOT SLOT SNOW SLOW BLOW GLOW FLOW GROW FROG FLAG DRUM BOAT COAT GOAT BEAR PEAR ' +
  'DEAR NEAR HEAR YEAR MOON SOON NOON ROOF BOOK COOK LOOK HOOK FOOT ROOT BOOT TREE FREE SEED FEED NEED DUCK LUCK ' +
  'LOCK ROCK SOCK RAIN MAIN GAME NAME SAME CAME TIME LIME LION KING RING SING WING SONG LONG CAMP LAMP JUMP BUMP ' +
  'PUMP MILK SILK GOLD COLD BOLD HOLD FOLD TOLD WOLF GIFT LIFT SOFT CORN HORN WORM FARM HARM WARM CART PART DART'
).split(' ');
const WORDS5 = 'APPLE BEACH BREAD CHAIR CLOUD DREAM EAGLE FROST GRAPE HORSE HOUSE LEMON LIGHT MAPLE MUSIC NIGHT OCEAN PIANO QUEEN RIVER ROBOT SHEEP SMILE SNAKE STONE TIGER TRAIN WATER WHALE ZEBRA'.split(' ');
const WORDS6 = 'GARDEN PLANET ROCKET FOREST BUTTER CASTLE DRAGON FLOWER PENCIL PUZZLE RABBIT SILVER WINTER SUMMER TURTLE MONKEY ORANGE PURPLE BRIDGE CANDLE JUNGLE KITTEN MARKET PIRATE SPIDER TOMATO WIZARD YELLOW BASKET CIRCLE'.split(' ');

const SYM_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond', 'pentagon', 'hexagon'];
const SYM_COLORS = ['red', 'blue', 'green', 'orange', 'purple', 'yellow'];
const BEAD_COLORS = ['red', 'blue', 'yellow', 'green'];
const ENC_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart'];

const shiftChar = (ch, k) => LETTERS[(((LETTERS.indexOf(ch) + k) % 26) + 26) % 26];
const caesar = (w, k) => w.split('').map((ch) => shiftChar(ch, k)).join('');
const growing = (w, k0 = 1, dir = 1) => w.split('').map((ch, i) => shiftChar(ch, dir * (k0 + i))).join('');
/** Write the word in rows of k letters, then read each column from top to bottom, left column first. */
function columns(w, k, rightToLeft = false, bottomUp = false) {
  const rows = [];
  for (let i = 0; i < w.length; i += k) rows.push(w.slice(i, i + k));
  let out = '';
  const cols = [...Array(k).keys()];
  if (rightToLeft) cols.reverse();
  for (const c of cols) {
    const rs = bottomUp ? rows.slice().reverse() : rows;
    for (const r of rs) if (r[c]) out += r[c];
  }
  return out;
}

const hamming = (a, b) => [...a].filter((ch, i) => ch !== b[i]).length;

function symRow(syms, s = 40, r = 14) {
  const w = syms.length * s + 8;
  return svg(w, s + 6, syms.map((sy, i) => sy.ink ? inkShape(sy.s, 4 + s / 2 + i * s, (s + 6) / 2, r, 2.5) : shape(sy.s, 4 + s / 2 + i * s, (s + 6) / 2, r, { color: sy.c })).join(''), syms.map(symWords).join(', '));
}
const symWords = (sy) => (sy.ink ? sy.s : sy.bead ? `${sy.c} bead` : `${sy.c} ${sy.s}`);
const bead = (c) => ({ s: 'circle', c, bead: true });
const inkSym = (s) => ({ s, ink: true });
const drawSym = (sy, cx, cy, r) => (sy.ink ? inkShape(sy.s, cx, cy, r, 2.5) : shape(sy.s, cx, cy, r, { color: sy.c }));

/** A code table: pairs (left = right) laid out in up to `perRow` columns. */
function codeTable(pairs, ox, oy, perRow, drawLeft, drawRight) {
  const cw = 76, rh = 42;
  let out = '';
  pairs.forEach(([a, b], i) => {
    const x = ox + (i % perRow) * cw, y = oy + Math.floor(i / perRow) * rh;
    out += rect(x, y, cw - 6, rh - 6, { fill: CELL, stroke: LINE, sw: 1.5, rx: 6 });
    out += drawLeft(a, x + 18, y + (rh - 6) / 2) + text(x + 35, y + (rh - 6) / 2, '=', { size: 15, color: SUB }) + drawRight(b, x + 53, y + (rh - 6) / 2);
  });
  return { out, w: Math.min(pairs.length, perRow) * cw, h: Math.ceil(pairs.length / perRow) * rh };
}

function alphabetStrip(ox, oy) {
  let out = '';
  for (let i = 0; i < 26; i++) {
    const x = ox + (i % 13) * 25, y = oy + Math.floor(i / 13) * 28;
    out += rect(x, y, 23, 25, { fill: CELL, stroke: LINE, sw: 1.2, rx: 4 }) + text(x + 11.5, y + 13, LETTERS[i], { size: 14, weight: 600 });
  }
  return out;
}

/** Mistakes when reading a symbol string: one symbol read as its neighbor in the table, two swapped, reversed. */
function symbolMistakes(rng, seq, tableSyms) {
  const out = [];
  const eq = (a, b) => key(a) === key(b);
  for (let i = 0; i < seq.length; i++) {
    const at = tableSyms.findIndex((s) => eq(s, seq[i]));
    for (const d of [1, -1]) {
      const nb = tableSyms[(at + d + tableSyms.length) % tableSyms.length];
      out.push({ value: seq.map((s, j) => (j === i ? nb : s)), why: 'misread' });
    }
  }
  for (let i = 0; i + 1 < seq.length; i++) {
    const sw = seq.slice();
    [sw[i], sw[i + 1]] = [sw[i + 1], sw[i]];
    out.push({ value: sw, why: 'swap' });
  }
  out.push({ value: seq.slice().reverse(), why: 'reverse' });
  return rng.shuffle(out);
}

/**
 * Secret codes. Levels 1 to 3: a key of colored beads and shapes; read 3 or 4 beads (1, 2) or write a
 * row of shapes as beads (3). Level 4: write a word with a symbol key. Level 5: read a symbol message
 * (every option is a real word). Level 6: a letter grid where each letter is its row and column number.
 * Level 7: move each letter 1 to 3 places on in the alphabet. Level 8: the same, with the shift found
 * from an example. Level 9: write in rows and read in columns. Level 10: a shift that grows by one each letter.
 */
function generateCodes(rng, level) {
  for (let attempt = 0; attempt < 300; attempt++) {
    if (level <= 3) {
      const n = level === 1 ? 3 : 4;
      const colors = rng.sample(BEAD_COLORS, n);
      const shapes = rng.sample(ENC_SHAPES, n);
      const len = level === 1 ? 3 : 4;
      const idx = [...Array(len)].map(() => rng.int(0, n - 1));
      if (new Set(idx).size < Math.min(3, len - 1)) continue;
      const decode = level <= 2;
      const from = decode ? colors.map(bead) : shapes.map(inkSym);
      const to = decode ? shapes.map(inkSym) : colors.map(bead);
      const msg = idx.map((i) => from[i]);
      const ans = idx.map((i) => to[i]);
      const k = level === 1 ? 2 : 3;
      const tree = treeWrong(rng, ans, (v) => symbolMistakes(rng, v, to).map((c) => c.value), k, { partsOf: (v) => v });
      if (!tree) continue;
      const wrong = tree.map((v) => ({ value: v }));
      const items = [{ value: ans, correct: true }, ...wrong].map((o) => ({ ...o, html: symRow(o.value), label: o.value.map(symWords).join(', ') }));
      const { options, answer, values } = finish(rng, items);
      const tbl = codeTable(from.map((f, i) => [f, to[i]]), 0, 0, 4, (a, x, y) => drawSym(a, x, y, 11), (b, x, y) => drawSym(b, x, y, 11));
      const W = Math.max(tbl.w, len * 44 + 70) + 20;
      let body = `<g transform="translate(${r1((W - tbl.w) / 2)} 6)">${tbl.out}</g>`;
      const y = tbl.h + 40;
      const x0 = W / 2 - ((len - 1) * 44) / 2 - 20;
      msg.forEach((sy, i) => (body += drawSym(sy, x0 + i * 44, y, 15)));
      body += arrow(x0 + (len - 1) * 44 + 24, y, x0 + (len - 1) * 44 + 48, y, { sw: 2.5, head: 8, color: SUB }) + text(x0 + (len - 1) * 44 + 62, y, '?', { size: 22, color: SUB });
      return {
        prompt: decode ? 'The key shows which shape each bead means. What do these beads say?' : 'The key shows which bead stands for each shape. Which beads write this row of shapes?',
        stem: svg(W, y + 26, body, `Key: ${from.map((f, i) => `${symWords(f)} means ${symWords(to[i])}`).join(', ')}. Message: ${msg.map(symWords).join(', ')}.`),
        options,
        answer,
        layout: 'list',
        hint: 'Look up each one in the key, from left to right.',
        explanation: `Reading the key from left to right: ${msg.map((m, i) => `${symWords(m)} is ${symWords(ans[i])}`).join(', ')}.`,
        meta: { kind: 'codes', mode: decode ? 'beads_decode' : 'beads_encode', from, to, msg, values },
      };
    }
    if (level === 4 || level === 5) {
      const word = rng.pick(WORDS4);
      let words = [word];
      if (level === 5) {
        const near = rng.shuffle(WORDS4.filter((x) => x !== word && hamming(x, word) <= 2));
        const pool = [];
        for (const x of near) {
          const letters = new Set([...word, ...pool.join(''), ...x]);
          if (letters.size <= 8) pool.push(x);
          if (pool.length === 3) break;
        }
        if (pool.length < 3) continue;
        words = [word, ...pool];
      }
      const letters = [...new Set(words.join(''))];
      while (letters.length < 6) {
        const l = rng.pick(LETTERS.split(''));
        if (!letters.includes(l)) letters.push(l);
      }
      const sorted = letters.slice().sort();
      const shapes = rng.sample(SYM_SHAPES, sorted.length);
      const colors = rng.shuffle(SYM_COLORS);
      const symOf = Object.fromEntries(sorted.map((l, i) => [l, { s: shapes[i], c: colors[i % colors.length] }]));
      const tableSyms = sorted.map((l) => symOf[l]);
      const tbl = codeTable(sorted.map((l) => [l, symOf[l]]), 0, 0, 4, (a, x, y) => text(x, y, a, { size: 18 }), (b, x, y) => drawSym(b, x, y, 11));
      const W = Math.max(tbl.w, 260) + 20;
      let body = `<g transform="translate(${r1((W - tbl.w) / 2)} 6)">${tbl.out}</g>`;
      const y = tbl.h + 40;
      const keyWords = sorted.map((l) => `${l} is ${symWords(symOf[l])}`).join(', ');
      if (level === 4) {
        const ans = [...word].map((l) => symOf[l]);
        const tree = treeWrong(rng, ans, (v) => symbolMistakes(rng, v, tableSyms).map((c) => c.value), 3, { partsOf: (v) => v });
        if (!tree) continue;
        const wrong = tree.map((v) => ({ value: v }));
        const items = [{ value: ans, correct: true }, ...wrong].map((o) => ({ ...o, html: symRow(o.value), label: o.value.map(symWords).join(', ') }));
        const { options, answer, values } = finish(rng, items);
        body += text(W / 2 - 30, y, word, { size: 26 }) + arrow(W / 2 + 12, y, W / 2 + 38, y, { sw: 2.5, head: 8, color: SUB }) + text(W / 2 + 52, y, '?', { size: 22, color: SUB });
        return {
          prompt: `Use the key to write the word ${word} in symbols. Which row is right?`,
          stem: svg(W, y + 26, body, `Key: ${keyWords}. Word: ${word}.`),
          options,
          answer,
          layout: 'list',
          hint: 'Find each letter in the key, in order, and check every symbol: shape and color.',
          explanation: `${[...word].map((l) => `${l} is ${symWords(symOf[l])}`).join(', ')}.`,
          meta: { kind: 'codes', mode: 'symbols_encode', symOf, word, values },
        };
      }
      const msg = [...word].map((l) => symOf[l]);
      const x0 = W / 2 - ((msg.length - 1) * 44) / 2 - 20;
      msg.forEach((sy, i) => (body += drawSym(sy, x0 + i * 44, y, 15)));
      body += arrow(x0 + (msg.length - 1) * 44 + 24, y, x0 + (msg.length - 1) * 44 + 48, y, { sw: 2.5, head: 8, color: SUB }) + text(x0 + (msg.length - 1) * 44 + 62, y, '?', { size: 22, color: SUB });
      const items = words.map((wd, i) => ({ value: wd, correct: i === 0, html: wordOption(wd), label: wd }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: 'Use the key to read the secret message. What word is it?',
        stem: svg(W, y + 26, body, `Key: ${keyWords}. Message: ${msg.map(symWords).join(', ')}.`),
        options,
        answer,
        layout: 'grid',
        hint: 'All the words look alike. Look up every symbol, including its color.',
        explanation: `${msg.map((m, i) => `${symWords(m)} is ${word[i]}`).join(', ')}: the word is ${word}.`,
        meta: { kind: 'codes', mode: 'symbols_decode', symOf, msg, values },
      };
    }
    if (level === 6) {
      const word = rng.pick(WORDS4);
      const size = rng.chance(0.5) ? 3 : 4;
      const letters = [...new Set(word)];
      const pool = rng.shuffle(LETTERS.split('').filter((l) => !letters.includes(l)));
      const cells = rng.shuffle([...letters, ...pool.slice(0, size * size - letters.length)]);
      const at = (l) => cells.indexOf(l);
      const code = (w, swap = false) => [...w].map((l) => {
        const r = Math.floor(at(l) / size) + 1, c = (at(l) % size) + 1;
        return swap ? `${c}${r}` : `${r}${c}`;
      }).join(' ');
      const ans = code(word);
      if (code(word, true) === ans) continue;
      // Slips on a { w, swap } reading: column before row, the word backwards, a letter read from a
      // neighboring square. Wrong options form a tree of slips, so no vote over the pairs finds the answer.
      const slips = ({ w, swap }) => {
        const out = [{ w, swap: !swap }, { w: [...w].reverse().join(''), swap }];
        for (let i = 0; i < w.length; i++) {
          const j = at(w[i]);
          for (const nb of [j + 1, j - 1, j + size, j - size]) if (nb >= 0 && nb < size * size) out.push({ w: w.slice(0, i) + cells[nb] + w.slice(i + 1), swap });
        }
        return out;
      };
      const asCode = (r) => code(r.w, r.swap);
      const tree = treeWrong(rng, { w: word, swap: false }, slips, 3, { keyOf: asCode, partsOf: (r) => asCode(r).split(' ') });
      if (!tree) continue;
      const wrong = tree.map((r) => ({ value: asCode(r) }));
      const items = [{ value: ans, correct: true }, ...wrong].map((o) => ({ ...o, html: wordOption(o.value), label: o.value }));
      const { options, answer, values } = finish(rng, items);
      const cs = 40, ox = 40, oy = 30;
      let body = '';
      for (let i = 0; i < size; i++) {
        body += text(ox + i * cs + cs / 2, oy - 14, i + 1, { size: 15, color: ACCENT }) + text(ox - 16, oy + i * cs + cs / 2, i + 1, { size: 15, color: ACCENT });
      }
      cells.forEach((l, i) => (body += rect(ox + (i % size) * cs, oy + Math.floor(i / size) * cs, cs, cs, { fill: CELL, stroke: INK, sw: 1.5 }) + text(ox + (i % size) * cs + cs / 2, oy + Math.floor(i / size) * cs + cs / 2, l, { size: 18 })));
      const gx = ox + size * cs + 24;
      body += text(gx, oy + (size * cs) / 2, word, { size: 26, anchor: 'start' }) + arrow(gx + 74, oy + (size * cs) / 2, gx + 98, oy + (size * cs) / 2, { sw: 2.5, head: 8, color: SUB }) + text(gx + 112, oy + (size * cs) / 2, '?', { size: 22, color: SUB });
      return {
        prompt: `Each letter is written as two numbers: its row number (left side), then its column number (top). How is ${word} written?`,
        stem: svg(gx + 130, oy + size * cs + 10, body, `A ${size} by ${size} letter grid, row by row: ${cells.join(' ')}. Word: ${word}.`),
        options,
        answer,
        layout: 'list',
        hint: 'Row first, then column. Rows go across, numbered down the left side.',
        explanation: `${[...word].map((l) => `${l} is in row ${Math.floor(at(l) / size) + 1}, column ${(at(l) % size) + 1}`).join('; ')}. So ${word} is ${ans}.`,
        meta: { kind: 'codes', mode: 'grid', cells, size, word, values },
      };
    }
    if (level === 7 || level === 8) {
      const word = rng.pick(rng.chance(0.5) ? WORDS4 : WORDS5);
      const k = level === 7 ? rng.int(1, 3) : rng.int(2, 9);
      const ans = caesar(word, k);
      const cands = [{ value: caesar(word, -k) }, { value: caesar(word, k + 1) }, { value: caesar(word, k - 1 || k + 2) }, { value: caesar(word, k + 2) }].filter((c) => c.value !== word);
      const wrong = pickWrong(ans, cands, 3);
      if (wrong.length < 3) continue;
      const items = [{ value: ans, correct: true }, ...wrong].map((o) => ({ ...o, html: wordOption(o.value), label: o.value.split('').join(' ') }));
      const { options, answer, values } = finish(rng, items);
      let body = alphabetStrip(10, 8);
      let prompt, label, explanation;
      if (level === 7) {
        prompt = `In this code, each letter moves ${plural(k, 'place')} on in the alphabet (after Z comes A again). How is ${word} written?`;
        body += text(170, 92, `${word}  →  ?`, { size: 24 });
        label = `The alphabet. Word: ${word}.`;
        explanation = `Each letter moves ${k} on: ${[...word].map((l) => `${l} to ${shiftChar(l, k)}`).join(', ')}. So ${word} is ${ans}.`;
      } else {
        let ex;
        do ex = rng.pick(WORDS4); while (ex === word);
        prompt = `In a secret code, ${ex} is written ${caesar(ex, k)}. Every letter moves the same number of places on in the alphabet (after Z comes A). How is ${word} written?`;
        body += text(170, 92, `${word}  →  ?`, { size: 24 });
        label = `The alphabet. Example: ${ex} is written ${caesar(ex, k)}. Word: ${word}.`;
        explanation = `${ex[0]} becomes ${shiftChar(ex[0], k)}, so each letter moves ${k} on. Then ${word} is ${ans}.`;
      }
      return {
        prompt,
        stem: svg(345, 110, body, label),
        options,
        answer,
        layout: 'grid',
        hint: level === 7 ? 'Find each letter in the alphabet and count on. Check the direction.' : 'Count how far the first letter of the example moves. Every letter moves the same way.',
        explanation,
        meta: { kind: 'codes', mode: 'shift', word, k, values },
      };
    }
    if (level === 9) {
      const word = rng.pick(WORDS6);
      const k = rng.pick([2, 3]);
      const ans = columns(word, k);
      const cands = [columns(word, 5 - k), columns(word, k, true), columns(word, k, false, true), word.split('').reverse().join('')].map((v) => ({ value: v })).filter((c) => c.value !== word);
      const wrong = pickWrong(ans, cands, 3);
      if (wrong.length < 3) continue;
      const items = [{ value: ans, correct: true }, ...wrong].map((o) => ({ ...o, html: wordOption(o.value), label: o.value.split('').join(' ') }));
      const { options, answer, values } = finish(rng, items);
      // Stem: the word and an empty grid with k columns and arrows down each column.
      const rows = word.length / k;
      const cs = 34, ox = 190, oy = 18;
      let body = text(90, oy + (rows * cs) / 2, word, { size: 26 });
      for (let r = 0; r < rows; r++) for (let c = 0; c < k; c++) body += rect(ox + c * cs, oy + r * cs, cs, cs, { fill: CELL, stroke: INK, sw: 1.5 });
      for (let c = 0; c < k; c++) body += arrow(ox + c * cs + cs / 2, oy + rows * cs + 6, ox + c * cs + cs / 2, oy + rows * cs + 26, { sw: 2.2, head: 7, color: ACCENT });
      return {
        prompt: `To hide a word, write it in rows of ${k} letters, one row under the other. Then read each column from top to bottom, starting with the left column. How is ${word} written?`,
        stem: svg(ox + k * cs + 20, oy + rows * cs + 34, body, `Word: ${word}. An empty grid with ${k} columns and ${rows} rows.`),
        options,
        answer,
        layout: 'grid',
        hint: 'Write the letters into the grid first, row by row. Then read down.',
        explanation: `The rows are ${word.match(new RegExp(`.{${k}}`, 'g')).join(', ')}. Reading down the columns gives ${ans}.`,
        meta: { kind: 'codes', mode: 'columns', word, k, values },
      };
    }
    const word = rng.pick(WORDS5);
    const ans = growing(word, 1);
    const cands = [growing(word, 0), caesar(word, 1), growing(word, 1, -1), growing(word, 2)].map((v) => ({ value: v })).filter((c) => c.value !== word);
    const wrong = pickWrong(ans, cands, 4);
    if (wrong.length < 4) continue;
    const items = [{ value: ans, correct: true }, ...wrong].map((o) => ({ ...o, html: wordOption(o.value), label: o.value.split('').join(' ') }));
    const { options, answer, values } = finish(rng, items);
    const body = alphabetStrip(10, 8) + text(170, 92, `${word}  →  ?`, { size: 24 });
    return {
      prompt: `In this code the 1st letter moves 1 place on in the alphabet, the 2nd moves 2 places, the 3rd moves 3, and so on (after Z comes A). How is ${word} written?`,
      stem: svg(345, 110, body, `The alphabet. Word: ${word}.`),
      options,
      answer,
      layout: 'grid',
      hint: 'Each letter moves a different amount. Count carefully and wrap from Z back to A.',
      explanation: `${[...word].map((l, i) => `${l} + ${i + 1} = ${shiftChar(l, i + 1)}`).join(', ')}. So ${word} is ${ans}.`,
      meta: { kind: 'codes', mode: 'growing', word, values },
    };
  }
  throw new Error('codes: no puzzle');
}

// =============================================================================================
// 8. Binary cards (and parity, run-length codes)
// =============================================================================================

const bitsOf = (n, len) => [...Array(len)].map((_, i) => (n >> (len - 1 - i)) & 1);
const valueOf = (bits) => bits.reduce((v, b) => v * 2 + b, 0);

function dotCard(x, y, w, h, value, up) {
  if (!up) return rect(x, y, w, h, { fill: col('blue'), stroke: INK, sw: 2, rx: 6 }) + rect(x + 6, y + 6, w - 12, h - 12, { fill: 'none', stroke: CELL, sw: 1.5, rx: 4, dash: '4 3' });
  let out = rect(x, y, w, h, { fill: CELL, stroke: INK, sw: 2, rx: 6 });
  const grid = { 1: [1, 1], 2: [1, 2], 4: [2, 2], 8: [2, 4], 16: [4, 4] }[value];
  const [cols, rows] = grid;
  const r = Math.min(w / (cols * 3.2), h / (rows * 3.2), 6);
  for (let i = 0; i < value; i++) {
    const c = i % cols, rr = Math.floor(i / cols);
    out += `<circle cx="${r1(x + (w * (c + 0.5)) / cols)}" cy="${r1(y + (h * (rr + 0.5)) / rows)}" r="${r1(r)}" fill="${INK}"/>`;
  }
  return out;
}

function cardRow(bits, cw = 46, ch = 64, gap = 8) {
  const len = bits.length;
  let out = '';
  bits.forEach((b, i) => (out += dotCard(4 + i * (cw + gap), 4, cw, ch, 2 ** (len - 1 - i), !!b)));
  return { out, w: len * (cw + gap) - gap + 8, h: ch + 8 };
}

const cardWords = (bits) => {
  const up = bits.map((b, i) => (b ? 2 ** (bits.length - 1 - i) : 0)).filter(Boolean);
  return up.length ? `Cards showing ${up.join(', ')}` : 'All cards face down';
};

function lamp(cx, cy, on, r = 15) {
  if (!on) return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r}" fill="${HOLE}" stroke="${SUB}" stroke-width="2.5"/>`;
  let out = '';
  for (let a = 0; a < 8; a++) {
    const t = (a * Math.PI) / 4;
    out += line(cx + Math.cos(t) * (r + 3), cy + Math.sin(t) * (r + 3), cx + Math.cos(t) * (r + 8), cy + Math.sin(t) * (r + 8), { color: 'var(--pz-yellow-line)', sw: 2.5 });
  }
  return out + `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r}" fill="${col('yellow')}" stroke="${INK}" stroke-width="2"/>`;
}

function lampRow(bits, values = false) {
  let out = '';
  const s = 46;
  bits.forEach((b, i) => {
    out += lamp(4 + s / 2 + i * s, values ? 46 : 26, !!b);
    if (values) out += text(4 + s / 2 + i * s, 12, 2 ** (bits.length - 1 - i), { size: 14, color: SUB });
  });
  return { out, w: bits.length * s + 8, h: values ? 72 : 52 };
}
const lampWords = (bits) => `Lamps: ${bits.map((b) => (b ? 'on' : 'off')).join(', ')}`;

/** Run-length code of a picture row: runs alternate blank, blue, blank, ..., starting with blank. */
function rowRuns(row) {
  const out = [];
  let cur = 0, n = 0;
  for (const v of row) {
    if (v === cur) n++;
    else {
      out.push(n);
      cur = v;
      n = 1;
    }
  }
  out.push(n);
  return out;
}
function pixelPicture(pic, w, h, cs, ox = 3, oy = 3) {
  let out = '';
  for (let i = 0; i < w * h; i++) {
    const x = i % w, y = (i - x) / w;
    out += `<rect x="${r1(ox + x * cs)}" y="${r1(oy + y * cs)}" width="${cs}" height="${cs}" fill="${pic[i] ? col('blue') : CELL}" stroke="${LINE}" stroke-width="1.2"/>`;
  }
  return out + rect(ox, oy, w * cs, h * cs, { stroke: INK, sw: 2 });
}

function randomPicture(rng, w, h) {
  const p = [];
  for (let i = 0; i < w * h; i++) {
    const x = i % w;
    if (i >= w && rng.chance(0.45)) p.push(p[i - w]);
    else if (x > 0 && rng.chance(0.4)) p.push(p[i - 1]);
    else p.push(rng.chance(0.5) ? 1 : 0);
  }
  return p;
}
const transpose = (p, w) => p.map((_, i) => p[(i % w) * w + Math.floor(i / w)]);
const picWords = (p, w) => {
  const rows = [];
  for (let y = 0; y < p.length / w; y++) rows.push(p.slice(y * w, y * w + w).map((v) => (v ? 'blue' : 'blank')).join(' '));
  return `Picture, row by row: ${rows.join('; ')}`;
};

/** Whole-picture runs read row by row, with runs carrying on into the next row. */
const picRuns = (p) => rowRuns(p);
function snake(p, w) {
  const out = p.slice();
  for (let y = 1; y < p.length / w; y += 2) for (let x = 0; x < w; x++) out[y * w + x] = p[y * w + (w - 1 - x)];
  return out;
}

/**
 * Binary cards. Dot cards worth 1, 2, 4, 8 (and 16) dots, face up or down. Levels 1 and 3: count the dots
 * showing (3 then 4 cards); 2 and 4: which cards show a number. Levels 5 and 6: lamps read as a binary
 * number (values written above the lamps at 5, only the rule at 6); 7: which lamps show a number.
 * Level 8: every row and column had an even number of blue tiles, then one tile flipped: find it.
 * Levels 9 and 10: draw a picture from its run-length code (row by row at 9, one long list at 10).
 */
function generateBinary(rng, level) {
  for (let attempt = 0; attempt < 300; attempt++) {
    if (level === 1 || level === 3) {
      const len = level === 1 ? 3 : 4;
      const n = rng.int(1, 2 ** len - 1);
      const bits = bitsOf(n, len);
      const up = bits.filter(Boolean).length;
      if (up < 2) continue;
      const { options, answer, values } = numberChoices(rng, n, [up, 2 ** len - 1, n + 1], level === 1 ? 2 : 3, 1);
      const r = cardRow(bits, 56, 76, 12);
      return {
        prompt: 'How many dots can you see on the cards?',
        stem: svg(r.w, r.h, r.out, `${cardWords(bits)}; the other cards are face down`),
        options,
        answer,
        layout: 'row',
        hint: 'Only count the cards that are face up. A blue card is face down.',
        explanation: `The face-up cards show ${bits.map((b, i) => (b ? 2 ** (len - 1 - i) : 0)).filter(Boolean).join(' + ')} = ${n} dots.`,
        meta: { kind: 'binary', mode: 'count', bits, values },
      };
    }
    if (level === 2 || level === 4) {
      const len = level === 2 ? 3 : 4;
      const n = rng.int(1, 2 ** len - 1);
      const bits = bitsOf(n, len);
      const cands = rng.shuffle([n + 1, n - 1, n + 2, n - 2, valueOf(bits.slice().reverse()), n ^ 1, n ^ 2]).filter((v) => v >= 1 && v < 2 ** len).map((v) => ({ value: bitsOf(v, len) }));
      const k = 3;
      const wrong = pickWrong(bits, cands, k);
      if (wrong.length < k) continue;
      const opt = (b) => {
        const r = cardRow(b, 34, 48, 6);
        return svg(r.w, r.h, r.out, cardWords(b));
      };
      const items = [{ value: bits, correct: true }, ...wrong].map((o) => ({ ...o, html: opt(o.value), label: cardWords(o.value) }));
      const { options, answer, values } = finish(rng, items);
      const all = cardRow(bitsOf(2 ** len - 1, len), 46, 64, 10);
      return {
        prompt: `Here are the cards, all face up. Which cards show exactly ${n} dots when the others are turned face down?`,
        stem: svg(all.w, all.h, all.out, `Cards with ${bitsOf(2 ** len - 1, len).map((_, i) => 2 ** (len - 1 - i)).join(', ')} dots`),
        options,
        answer,
        layout: 'grid',
        hint: `Start with the biggest card that is not more than ${n}, then add smaller cards.`,
        explanation: `${bits.map((b, i) => (b ? 2 ** (len - 1 - i) : 0)).filter(Boolean).join(' + ')} = ${n}.`,
        meta: { kind: 'binary', mode: 'which_cards', n, values },
      };
    }
    if (level === 5 || level === 6) {
      const len = level === 5 ? 5 : 6;
      const n = rng.int(5, 2 ** len - 2);
      const bits = bitsOf(n, len);
      const on = bits.filter(Boolean).length;
      if (on < 2 || valueOf(bits.slice().reverse()) === n) continue;
      const flip = 2 ** rng.int(0, len - 1);
      const { options, answer, values } = numberChoices(rng, n, [valueOf(bits.slice().reverse()), on, n ^ flip], level === 5 ? 3 : 4, 0);
      const r = lampRow(bits, level === 5);
      return {
        prompt: level === 5 ? 'Each lamp that is on adds the number above it. What number do the lamps show?' : 'The right lamp is worth 1, and each lamp is worth twice the lamp to its right. Lamps that are on add their worth. What number do the lamps show?',
        stem: svg(r.w, r.h, r.out, `${lampWords(bits)}${level === 5 ? `; worth ${bits.map((_, i) => 2 ** (len - 1 - i)).join(', ')}` : ''}`),
        options,
        answer,
        layout: 'row',
        hint: level === 5 ? 'Add only the numbers above the lamps that are on.' : `Write the worth above each lamp first: 1, 2, 4, 8 from the right.`,
        explanation: `The lamps that are on are worth ${bits.map((b, i) => (b ? 2 ** (len - 1 - i) : 0)).filter(Boolean).join(' + ')} = ${n}.`,
        meta: { kind: 'binary', mode: 'read_lamps', bits, values },
      };
    }
    if (level === 7) {
      const len = 6;
      const n = rng.int(9, 62);
      const bits = bitsOf(n, len);
      const cands = rng.shuffle([valueOf(bits.slice().reverse()), n + 1, n - 1, n ^ 4, n ^ 8, n ^ 2]).filter((v) => v >= 1 && v < 64).map((v) => ({ value: bitsOf(v, len) }));
      const wrong = pickWrong(bits, cands, 4);
      if (wrong.length < 4) continue;
      const opt = (b) => {
        const r = lampRow(b);
        return svg(r.w, r.h, r.out, lampWords(b));
      };
      const items = [{ value: bits, correct: true }, ...wrong].map((o) => ({ ...o, html: opt(o.value), label: lampWords(o.value) }));
      const { options, answer, values } = finish(rng, items);
      const r = lampRow(bitsOf(0, len), true);
      return {
        prompt: `Each lamp that is on adds the number above it. Which row of lamps shows ${n}?`,
        stem: svg(r.w, r.h, r.out, `Six lamps worth ${bits.map((_, i) => 2 ** (len - 1 - i)).join(', ')}`),
        options,
        answer,
        layout: 'list',
        hint: `Take the biggest worth that fits in ${n}, then the biggest that fits in what is left, and so on.`,
        explanation: `${n} = ${bits.map((b, i) => (b ? 2 ** (len - 1 - i) : 0)).filter(Boolean).join(' + ')}, so those lamps are on.`,
        meta: { kind: 'binary', mode: 'which_lamps', n, values },
      };
    }
    if (level === 8) {
      const s = 5;
      const g = [];
      for (let y = 0; y < s - 1; y++) {
        const row = [...Array(s - 1)].map(() => (rng.chance(0.5) ? 1 : 0));
        row.push(row.reduce((a, b) => a ^ b, 0));
        g.push(...row);
      }
      for (let x = 0; x < s; x++) g.push(g.filter((_, i) => i % s === x).reduce((a, b) => a ^ b, 0));
      const flip = rng.int(0, s * s - 1);
      const shown = g.slice();
      shown[flip] ^= 1;
      const name = (i) => `${LETTERS[i % s]}${Math.floor(i / s) + 1}`;
      const fx = flip % s, fy = Math.floor(flip / s);
      const rowCells = rng.shuffle([...Array(s).keys()].filter((x) => x !== fx).map((x) => fy * s + x));
      const colCells = rng.shuffle([...Array(s).keys()].filter((y) => y !== fy).map((y) => y * s + fx));
      const wrong = [rowCells[0], colCells[0], rowCells[1], colCells[1]];
      const items = [flip, ...wrong].map((i, j) => ({ value: name(i), correct: j === 0, html: wordOption(name(i)), label: `Tile ${name(i)}` }));
      const { options, answer, values } = finish(rng, items);
      const cs = 44, ox = 30, oy = 28;
      let body = '';
      for (let i = 0; i < s; i++) body += text(ox + i * cs + cs / 2, oy - 14, LETTERS[i], { size: 15, color: SUB }) + text(ox - 15, oy + i * cs + cs / 2, i + 1, { size: 15, color: SUB });
      for (let i = 0; i < s * s; i++) body += rect(ox + (i % s) * cs, oy + Math.floor(i / s) * cs, cs, cs, { fill: shown[i] ? col('blue') : CELL, stroke: INK, sw: 1.5 });
      return {
        prompt: 'Every row and every column had an even number of blue tiles. Then one tile was flipped (blue to white, or white to blue). Which tile was it?',
        stem: svg(ox + s * cs + 10, oy + s * cs + 10, body, `A ${s} by ${s} grid of tiles, columns A to E, rows 1 to 5. Blue tiles: ${shown.map((v, i) => (v ? name(i) : '')).filter(Boolean).join(', ')}`),
        options,
        answer,
        layout: 'row',
        hint: 'Count the blue tiles in each row and each column. Look for the row and the column with an odd count.',
        explanation: `Row ${fy + 1} and column ${LETTERS[fx]} are the only ones with an odd number of blue tiles. They cross at ${name(flip)}.`,
        meta: { kind: 'binary', mode: 'parity', shown, s, values },
      };
    }
    // Levels 9 and 10: run-length codes.
    const w = level === 9 ? 5 : 6;
    const pic = randomPicture(rng, w, w);
    const ones = pic.filter(Boolean).length;
    if (ones < w * 1.5 || ones > w * w - w * 1.5) continue;
    const inv = pic.map((v) => 1 - v);
    const cands = [];
    let codeLines;
    if (level === 9) {
      codeLines = [...Array(w)].map((_, y) => rowRuns(pic.slice(y * w, y * w + w)));
      cands.push({ value: transpose(pic, w) }, { value: inv }, { value: pic.map((_, i) => pic[Math.floor(i / w) * w + (w - 1 - (i % w))]) });
    } else {
      const runs = picRuns(pic);
      codeLines = [];
      for (let i = 0; i < runs.length; i += 6) codeLines.push(runs.slice(i, i + 6));
      cands.push({ value: transpose(pic, w) }, { value: snake(pic, w) }, { value: inv });
    }
    // One run off by one: move a boundary inside one row.
    for (let t = 0; t < 10; t++) {
      const i = rng.int(1, w * w - 1);
      if (pic[i] !== pic[i - 1] && i % w) {
        const off = pic.slice();
        off[i] = pic[i - 1];
        cands.push({ value: off });
        break;
      }
    }
    const k = level === 9 ? 3 : 4;
    const wrong = pickWrong(pic, rng.shuffle(cands), k);
    if (wrong.length < k) continue;
    const ocs = Math.floor(110 / w);
    const opt = (p) => svg(ocs * w + 6, ocs * w + 6, pixelPicture(p, w, w, ocs), picWords(p, w));
    const items = [{ value: pic, correct: true }, ...wrong].map((o) => ({ ...o, html: opt(o.value), label: picWords(o.value, w) }));
    const { options, answer, values } = finish(rng, items);
    let body = '';
    codeLines.forEach((l, i) => (body += text(16, 20 + i * 26, l.join(', '), { size: 18, anchor: 'start' })));
    const stemW = Math.max(...codeLines.map((l) => l.join(', ').length)) * 10 + 40;
    return {
      prompt:
        level === 9
          ? `Each line of numbers codes one row of a ${w} by ${w} picture: first how many blank squares, then how many blue, then blank, and so on. A row that starts with blue begins with 0. Which picture is it?`
          : `One list of numbers codes a whole ${w} by ${w} picture, read row by row from the top, left to right. The numbers count blank squares, then blue, then blank, and so on, and a run can go on into the next row. Which picture is it?`,
      stem: svg(Math.max(stemW, 120), codeLines.length * 26 + 14, body, `Code: ${codeLines.map((l) => l.join(', ')).join('; ')}`),
      options,
      answer,
      layout: 'grid',
      hint: level === 9 ? 'Draw one row at a time. The first number is always blank squares, even when it is 0.' : `Every row has ${w} squares. When a count runs past the end of a row, carry the rest into the next row.`,
      explanation: level === 9 ? 'Drawing each row from its numbers gives this picture. Wrong pictures read columns instead of rows, swap the colors, or miscount one run.' : 'Filling squares row by row with the counts, switching color after each number, gives this picture.',
      meta: { kind: 'binary', mode: level === 9 ? 'rle_rows' : 'rle_all', codeLines, w, values },
    };
  }
  throw new Error('binary: no puzzle');
}

// =============================================================================================
// 9. Lights and switches (logic gates)
// =============================================================================================

/** Lamp rows for levels 1 to 3: each row is a battery, switches and a lamp. */
const rowLit = (r) => (r.kind === 'series' ? r.sw.every(Boolean) : r.kind === 'parallel' ? r.sw.some(Boolean) : (r.sw[0] || r.sw[1]) && r.sw[2]);

function switchAt(x, y, closed) {
  const dots = `<circle cx="${x - 15}" cy="${y}" r="3.5" fill="${INK}"/><circle cx="${x + 15}" cy="${y}" r="3.5" fill="${INK}"/>`;
  return dots + (closed ? line(x - 15, y, x + 15, y, { sw: 3.5, color: ACCENT }) : line(x - 15, y, x + 9, y - 16, { sw: 3.5, color: ACCENT }));
}

function circuitRow(r, y, letter) {
  const W = { sw: 2.5 };
  let out = '';
  // Battery on the left, lamp on the right, wire back along the bottom.
  out += line(30, y, 30, y + 21, W) + line(30, y + 29, 30, y + 52, W);
  out += line(18, y + 21, 42, y + 21, { sw: 3 }) + line(24, y + 29, 36, y + 29, { sw: 5 });
  out += line(30, y + 52, 280, y + 52, W) + line(280, y + 38, 280, y + 52, W) + line(280, y, 280, y + 12, W);
  out += `<circle cx="280" cy="${y + 25}" r="13" fill="${CELL}" stroke="${INK}" stroke-width="2.5"/>` + `<path d="M273 ${y + 29}Q276 ${y + 18} 280 ${y + 27}Q284 ${y + 18} 287 ${y + 29}" fill="none" stroke="${SUB}" stroke-width="1.5"/>`;
  out += text(306, y + 25, letter, { size: 18 });
  const top = (segs) => segs.map(([a, b]) => line(a, y, b, y, W)).join('');
  const par = (x0, x1, a, b) => {
    const m = (x0 + x1) / 2;
    return line(x0, y, x0, y + 26, W) + line(x1, y, x1, y + 26, W) + line(x0, y, m - 15, y, W) + line(m + 15, y, x1, y, W) + line(x0, y + 26, m - 15, y + 26, W) + line(m + 15, y + 26, x1, y + 26, W) + switchAt(m, y, a) + switchAt(m, y + 26, b);
  };
  if (r.kind === 'series') {
    const xs = r.sw.length === 1 ? [155] : [115, 195];
    let last = 30;
    const segs = [];
    for (const x of xs) {
      segs.push([last, x - 15]);
      last = x + 15;
    }
    segs.push([last, 280]);
    out += top(segs) + xs.map((x, i) => switchAt(x, y, r.sw[i])).join('');
  } else if (r.kind === 'parallel') out += top([[30, 110], [200, 280]]) + par(110, 200, r.sw[0], r.sw[1]);
  else out += top([[30, 80], [170, 205], [235, 280]]) + par(80, 170, r.sw[0], r.sw[1]) + switchAt(220, y, r.sw[2]);
  return out;
}

const GATE_WORDS = { AND: 'AND: on when both inputs are on', OR: 'OR: on when one or both are on', XOR: 'XOR: on when exactly one is on', NOT: 'NOT: turns on to off, off to on' };
const GATE_FN = { AND: (a, b) => a && b, OR: (a, b) => a || b, XOR: (a, b) => a !== b, NOT: (a) => !a, WIRE: (a) => a };

/** Values of every node, layer by layer; returns the lamp values. */
function evalCircuit(c, inputs) {
  let prev = inputs.map(Boolean);
  for (const layer of c.layers) prev = layer.map((g) => GATE_FN[g.op](prev[g.ins[0]], prev[g.ins[1]]));
  return c.lamps.map((i) => prev[i]);
}

const settings = (m) => [...Array(2 ** m).keys()].map((n) => bitsOf(n, m).map(Boolean));
const settingWords = (s) => (s.some(Boolean) ? s.map((v, i) => (v ? LETTERS[i] : '')).filter(Boolean).join(' and ') + ' on' : 'all off');

/** A random layered circuit: sizes[k] nodes in layer k; every switch and every node feeds the next layer. */
function randomCircuit(rng, m, sizes, ops, lamps) {
  for (let t = 0; t < 200; t++) {
    const layers = [];
    let prevN = m;
    let ok = true;
    sizes.forEach((n, li) => {
      const layer = [];
      for (let i = 0; i < n; i++) {
        const op = rng.pick(li === 0 || prevN === 1 ? ops : ops.concat(['AND', 'OR']));
        if (op === 'NOT' || op === 'WIRE' || prevN === 1) layer.push({ op: op === 'WIRE' || op === 'NOT' ? op : 'NOT', ins: [rng.int(0, prevN - 1)] });
        else {
          const [a, b] = rng.sample([...Array(prevN).keys()], 2).sort((x, y) => x - y);
          layer.push({ op, ins: [a, b] });
        }
      }
      const used = new Set(layer.flatMap((g) => g.ins));
      if (used.size < prevN) ok = false;
      // A layer of only pass-through wires adds nothing.
      if (layer.every((g) => g.op === 'WIRE')) ok = false;
      layers.push(layer);
      prevN = n;
    });
    if (!ok) continue;
    const c = { m, layers, lamps: lamps || [...Array(prevN).keys()] };
    // Every lamp must depend on the switches (not always on or always off).
    const all = settings(m).map((s) => evalCircuit(c, s));
    if (c.lamps.some((_, i) => all.every((v) => v[i]) || all.every((v) => !v[i]))) continue;
    return c;
  }
  return null;
}

/** Circuits one slip away: a gate read as another kind. */
function circuitMisreads(c) {
  const out = [];
  c.layers.forEach((layer, li) =>
    layer.forEach((g, gi) => {
      const alts = g.op === 'AND' ? ['OR'] : g.op === 'OR' ? ['AND'] : g.op === 'XOR' ? ['OR'] : g.op === 'NOT' ? ['WIRE'] : [];
      for (const a of alts) {
        const cl = clone(c);
        cl.layers[li][gi].op = a;
        out.push(cl);
      }
    }),
  );
  return out;
}

function drawGates(c, states) {
  const L = c.layers.length;
  const GW = 54, G = 66, SLOT = 62;
  const rows = Math.max(c.m, ...c.layers.map((l) => l.length));
  const H0 = rows * SLOT;
  const ys = (n) => [...Array(n).keys()].map((i) => 14 + (H0 / n) * (i + 0.5));
  const colLeft = (k) => 64 + G * k + GW * (k - 1);
  const lampX = colLeft(L) + GW + 34;
  let out = '';
  // Switches.
  const sy = ys(c.m);
  sy.forEach((y, i) => {
    out += text(12, y, LETTERS[i], { size: 17 });
    if (states) {
      const on = states[i];
      out += rect(24, y - 11, 38, 22, { fill: on ? col('green') : HOLE, stroke: on ? INK : SUB, sw: 2, rx: 11 });
      out += `<circle cx="${on ? 51 : 35}" cy="${r1(y)}" r="7" fill="${on ? CELL : SUB}"/>`;
      out += text(43, y + 21, on ? 'on' : 'off', { size: 11, weight: 600, color: SUB });
    } else out += rect(24, y - 12, 38, 24, { fill: CELL, stroke: INK, sw: 2, rx: 6 }) + text(43, y, '?', { size: 14, color: SUB });
  });
  let prevY = sy, prevRight = () => 62;
  c.layers.forEach((layer, li) => {
    const k = li + 1;
    const gy = ys(layer.length);
    const left = colLeft(k);
    const srcX = li === 0 ? 62 : colLeft(k - 1) + GW;
    const wires = [];
    layer.forEach((g, gi) => {
      const ins = g.ins.slice().sort((a, b) => prevY[a] - prevY[b]);
      ins.forEach((s, j) => wires.push({ s, sy: prevY[s], ty: ins.length === 1 ? gy[gi] : gy[gi] + (j ? 9 : -9) }));
    });
    wires.sort((a, b) => a.ty - b.ty || a.sy - b.sy);
    const fan = {};
    wires.forEach((w, j) => {
      w.xm = srcX + ((left - srcX) * (j + 1)) / (wires.length + 1);
      (fan[w.s] = fan[w.s] || []).push(w.xm);
    });
    for (const w of wires) {
      out += `<polyline points="${r1(srcX)},${r1(w.sy)} ${r1(w.xm)},${r1(w.sy)} ${r1(w.xm)},${r1(w.ty)} ${left},${r1(w.ty)}" fill="none" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>`;
      if (fan[w.s].length > 1 && w.xm < Math.max(...fan[w.s])) out += `<circle cx="${r1(w.xm)}" cy="${r1(w.sy)}" r="3.5" fill="${INK}"/>`;
    }
    layer.forEach((g, gi) => {
      if (g.op === 'WIRE') out += line(left, gy[gi], left + GW, gy[gi], { sw: 2 });
      else out += rect(left, gy[gi] - 18, GW, 36, { fill: CELL, stroke: INK, sw: 2.2, rx: 7 }) + text(left + GW / 2, gy[gi], g.op, { size: 13 });
    });
    prevY = gy;
    prevRight = () => left + GW;
  });
  c.lamps.forEach((ni, li) => {
    const y = prevY[ni];
    out += line(prevRight(), y, lampX - 14, y, { sw: 2 });
    out += lamp(lampX, y, false, 13);
    if (c.lamps.length > 1) out += text(lampX + 26, y, li + 1, { size: 15, color: SUB });
  });
  const opsUsed = ['AND', 'OR', 'XOR', 'NOT'].filter((op) => c.layers.some((l) => l.some((g) => g.op === op)));
  const W = Math.max(lampX + 40, 250);
  opsUsed.forEach((op, i) => (out += text(8, H0 + 32 + i * 18, GATE_WORDS[op], { size: 12.5, weight: 600, color: SUB, anchor: 'start' })));
  const label = `Switches ${LETTERS.slice(0, c.m).split('').join(', ')}${states ? ` (${states.map((v, i) => `${LETTERS[i]} ${v ? 'on' : 'off'}`).join(', ')})` : ''} feed ${c.layers.flat().filter((g) => g.op !== 'WIRE').map((g) => g.op).join(', ')} gates and ${plural(c.lamps.length, 'lamp')}.`;
  return svg(W, H0 + 26 + opsUsed.length * 18, out, label);
}

function lampPattern(bits) {
  const r = lampRow(bits);
  let out = r.out;
  if (bits.length > 1) bits.forEach((_, i) => (out += text(4 + 23 + i * 46, 60, i + 1, { size: 13, color: SUB })));
  return svg(r.w, bits.length > 1 ? 70 : 52, out, lampWords(bits));
}

function settingRow(s) {
  let out = '';
  s.forEach((on, i) => {
    const x = 6 + i * 62;
    out += text(x + 8, 20, LETTERS[i], { size: 16 });
    out += rect(x + 18, 9, 38, 22, { fill: on ? col('green') : HOLE, stroke: on ? INK : SUB, sw: 2, rx: 11 }) + `<circle cx="${on ? x + 45 : x + 29}" cy="20" r="7" fill="${on ? CELL : SUB}"/>`;
  });
  return svg(s.length * 62 + 6, 40, out, `Switches: ${s.map((v, i) => `${LETTERS[i]} ${v ? 'on' : 'off'}`).join(', ')}`);
}

const GATE_CFG = [
  { kids: 1 }, { kids: 2 }, { kids: 3 },
  { m: 2, sizes: [2], ops: ['AND', 'OR'], mode: 'lamps' },
  { m: 3, sizes: [3], ops: ['AND', 'OR', 'NOT'], mode: 'lamps' },
  { m: 3, sizes: [3, 2], ops: ['AND', 'OR', 'NOT', 'WIRE'], mode: 'lamps' },
  { m: 3, sizes: [2, 1], ops: ['AND', 'OR', 'NOT', 'WIRE'], mode: 'setting', opts: 4 },
  { m: 4, sizes: [2, 1], ops: ['AND', 'OR', 'XOR', 'NOT'], mode: 'setting', opts: 5 },
  { m: 3, sizes: [3, 2, 1], ops: ['AND', 'OR', 'NOT', 'WIRE'], mode: 'count' },
  { m: 4, sizes: [3, 2, 1], ops: ['AND', 'OR', 'XOR', 'NOT', 'WIRE'], mode: 'count' },
];

function kidsCircuits(rng, level) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const n = level === 3 ? 4 : 3;
    const rows = [];
    for (let i = 0; i < n; i++) {
      const kind = level === 3 ? rng.pick(['series', 'parallel', 'mix']) : 'series';
      const count = kind === 'mix' ? 3 : kind === 'parallel' ? 2 : level === 1 ? rng.int(1, 2) : 2;
      rows.push({ kind, sw: [...Array(count)].map(() => rng.chance(0.5)) });
    }
    const lit = rows.map(rowLit);
    if (lit.filter(Boolean).length !== 1) continue;
    // Wrong rows should be close: one switch away from lighting.
    if (level >= 2 && rows.some((r, i) => !lit[i] && r.sw.filter((v) => !v).length > 1 && r.kind === 'series')) continue;
    if (level === 3 && new Set(rows.map((r) => r.kind)).size < 2) continue;
    const letters = LETTERS.slice(0, n).split('');
    const right = letters[lit.indexOf(true)];
    let body = '';
    rows.forEach((r, i) => (body += circuitRow(r, 14 + i * 78, letters[i])));
    const { options, answer, values } = letterOptions(letters, right, 'Lamp');
    return {
      prompt: level === 3 ? 'A lamp lights when the electricity can go all the way around: from the battery, through closed switches, to the lamp and back. Some wires split into two paths. Which lamp is on?' : 'A lamp lights only when every switch on its wire is closed (flat), so the electricity can go all the way around. Which lamp is on?',
      stem: svg(330, n * 78 + 6, body, rows.map((r, i) => `Lamp ${letters[i]}: ${r.kind === 'mix' ? 'two switches side by side, then one more' : r.kind === 'parallel' ? 'two switches side by side' : plural(r.sw.length, 'switch', 'switches') + ' in a row'}, ${r.sw.map((v) => (v ? 'closed' : 'open')).join(', ')}`).join('. ')),
      options,
      answer,
      layout: 'row',
      hint: level === 3 ? 'Where the wire splits, one closed switch is enough for that part.' : 'Look for the lamp whose switches are all closed.',
      explanation: `Only lamp ${right} has a closed path all the way around. Every other lamp has a gap where a switch is open.`,
      meta: { kind: 'gates', mode: 'kids', rows, values },
    };
  }
  throw new Error('gates: no kids puzzle');
}

/**
 * Lights and switches. Levels 1 to 3: picture circuits with a battery, switches and a lamp per row;
 * which lamp is on (switches in a row at 1 and 2; side-by-side paths at 3). Levels 4 to 6: switches
 * set on or off feed AND, OR and NOT gates; which lamps are on (one layer at 4 and 5, two at 6).
 * Levels 7 and 8: which switch setting lights the lamp (exactly one option does). Levels 9 and 10:
 * how many of the 8 or 16 settings light the lamp, through three layers (with XOR at 10).
 */
function generateGates(rng, level) {
  const cfg = GATE_CFG[level - 1];
  if (cfg.kids) return kidsCircuits(rng, level);
  for (let attempt = 0; attempt < 300; attempt++) {
    const c = randomCircuit(rng, cfg.m, cfg.sizes, cfg.ops);
    if (!c) continue;
    if (cfg.ops.includes('XOR') && !c.layers.some((l) => l.some((g) => g.op === 'XOR'))) continue;
    if (cfg.mode === 'lamps') {
      const states = [...Array(cfg.m)].map(() => rng.chance(0.5));
      const pat = evalCircuit(c, states);
      const nl = pat.length;
      const allPats = settings(nl);
      const cands = [...circuitMisreads(c).map((cc) => ({ value: evalCircuit(cc, states) })), ...rng.shuffle(allPats).map((p) => ({ value: p }))];
      const k = Math.min(3, 2 ** nl - 1);
      const wrong = pickWrong(pat, cands, k);
      if (wrong.length < k) continue;
      if (level === 6 && circuitMisreads(c).every((cc) => key(evalCircuit(cc, states)) === key(pat))) continue;
      const items = [{ value: pat, correct: true }, ...wrong].map((o) => ({ ...o, html: lampPattern(o.value), label: lampWords(o.value) }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: nl > 1 ? 'The switches are set as shown. Each gate sends on or off along its wire to the right. Which lamps are on?' : 'The switches are set as shown. Is the lamp on?',
        stem: drawGates(c, states),
        options,
        answer,
        layout: 'grid',
        hint: 'Work from left to right. Write on or off next to every wire, then read each gate with its rule.',
        explanation: `With ${settingWords(states)}, the gates give ${pat.map((v, i) => `lamp ${i + 1} ${v ? 'on' : 'off'}`).join(', ')}.`,
        meta: { kind: 'gates', mode: 'lamps', circuit: c, states, values },
      };
    }
    const all = settings(cfg.m);
    const lit = all.filter((s) => evalCircuit(c, s)[0]);
    const dark = all.filter((s) => !evalCircuit(c, s)[0]);
    if (cfg.mode === 'setting') {
      const k = cfg.opts - 1;
      if (!lit.length || dark.length < k) continue;
      const right = rng.pick(lit);
      // Prefer wrong settings that a misread gate would light, then settings one switch away.
      const mis = circuitMisreads(c);
      const tempting = dark.filter((s) => mis.some((cc) => evalCircuit(cc, s)[0]));
      const near = dark.filter((s) => hamming(s.map(Number).join(''), right.map(Number).join('')) === 1);
      const wrong = pickWrong(right, [...rng.shuffle(tempting), ...rng.shuffle(near), ...rng.shuffle(dark)].map((s) => ({ value: s })), k);
      if (wrong.length < k) continue;
      const items = [{ value: right, correct: true }, ...wrong].map((o) => ({ ...o, html: settingRow(o.value), label: `Switches: ${settingWords(o.value)}` }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: 'Each gate sends on or off along its wire to the right. Which setting of the switches lights the lamp?',
        stem: drawGates(c, null),
        options,
        answer,
        layout: 'list',
        hint: 'Try each setting. Write on or off next to every wire, from left to right.',
        explanation: `With ${settingWords(right)}, the lamp is on. Each other setting leaves it off.`,
        meta: { kind: 'gates', mode: 'setting', circuit: c, values },
      };
    }
    const n = lit.length;
    if (n < (level === 10 ? 3 : 1) || n > all.length - (level === 10 ? 3 : 1)) continue;
    const misCounts = circuitMisreads(c).map((cc) => all.filter((s) => evalCircuit(cc, s)[0]).length);
    const { options, answer, values } = numberChoices(rng, n, [all.length - n, ...misCounts], 3, 0);
    return {
      prompt: `The switches can be set in ${all.length} different ways. For how many of them is the lamp on?`,
      stem: drawGates(c, null),
      options,
      answer,
      layout: 'row',
      hint: 'Work out what each gate needs to be on. Or list every setting in order and check each one.',
      explanation: `The lamp is on for ${plural(n, 'setting')}: ${lit.map(settingWords).join('; ')}.`,
      meta: { kind: 'gates', mode: 'count', circuit: c, values },
    };
  }
  throw new Error('gates: no puzzle');
}

// =============================================================================================

export default withHiddenModels([
  { id: 'machine_pipeline', name: 'Machines', family: 'computing', generate: generateMachines },
  { id: 'turtle_drawing', name: 'Turtle drawing', family: 'computing', generate: generateTurtle },
  { id: 'flow_chart', name: 'Flow charts', family: 'computing', generate: generateFlow },
  { id: 'counting_out', name: 'Counting out', family: 'computing', generate: generateCounting },
  { id: 'swap_tracing', name: 'Shell game', family: 'computing', generate: generateSwaps },
  { id: 'flood_fill', name: 'Paint bucket', family: 'computing', generate: generateFlood },
  { id: 'symbol_code', name: 'Secret codes', family: 'computing', generate: generateCodes },
  { id: 'binary_pictures', name: 'Binary cards', family: 'computing', generate: generateBinary },
  { id: 'logic_gates', name: 'Lights and switches', family: 'computing', generate: generateGates },
]);

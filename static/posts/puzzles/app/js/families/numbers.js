// Numbers family: shape equations, balance scales, counting and dice.
// Every generator keeps its model in `data` so the tests can solve each puzzle again on their own.

import { svg, shape, text, line, rect, numberOption, col, plural, INK, SUB, CELL, ACCENT } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const FAMILY = 'numbers';
const LETTERS = 'ABCDEF';
const r1 = (n) => Math.round(n * 10) / 10;

// ---------- Shared helpers ----------

/** Options count by level: 3 at the youngest levels, up to 6 at the top. */
const optionCount = (level, rng) => (level <= 1 ? 3 : level <= 3 ? rng.pick([3, 4]) : level <= 5 ? 4 : level <= 7 ? 5 : rng.pick([5, 6]));

/**
 * Number options: the answer plus wrong values taken first from `mistakes` (typical errors),
 * then from numbers near the answer. Values below `min` are skipped.
 */
function numberChoices(rng, answer, mistakes, n, min = 0) {
  const vals = [answer];
  const add = (v) => {
    if (vals.length < n && Number.isInteger(v) && v >= min && !vals.includes(v)) vals.push(v);
  };
  rng.shuffle(mistakes.slice(0, n + 1)).forEach(add);
  mistakes.forEach(add);
  for (let d = 1; vals.length < n; d++) {
    const s = rng.chance(0.5) ? 1 : -1;
    add(answer + s * d);
    add(answer - s * d);
  }
  const order = rng.shuffle(vals);
  return {
    options: order.map((v, i) => ({ html: numberOption(v), label: `Answer ${LETTERS[i]}: ${v}` })),
    answer: order.indexOf(answer),
    values: order,
  };
}

/** Picture options from items [{ html, name, value, correct }]; returns options, answer index and values. */
function pictureChoices(rng, items) {
  const order = rng.shuffle(items);
  return {
    options: order.map((it, i) => ({ html: it.html, label: `Answer ${LETTERS[i]}: ${it.name}` })),
    answer: order.findIndex((it) => it.correct),
    values: order.map((it) => it.value),
  };
}


/** Distinct (kind, color) pairs for objects that stand for unknowns. */
const OBJ_KINDS = ['triangle', 'circle', 'square', 'star', 'heart', 'hexagon'];
const OBJ_COLORS = ['blue', 'red', 'green', 'orange', 'purple', 'yellow'];
function pickObjects(rng, k) {
  const kinds = rng.sample(OBJ_KINDS, k);
  const colors = rng.sample(OBJ_COLORS, k);
  return kinds.map((kind, i) => ({ kind, color: colors[i] }));
}

// ---------- Expressions (shape equations and scales) ----------

/** Compile 'A+A*B-C' (letters A..F, + - *, usual order of operations) into a function of a value array. */
export function compileExpr(expr) {
  const terms = [];
  let sign = 1;
  let factors = [];
  for (const ch of expr) {
    if (ch === '+' || ch === '-') {
      terms.push({ sign, f: factors });
      factors = [];
      sign = ch === '+' ? 1 : -1;
    } else if (ch !== '*') factors.push(ch.charCodeAt(0) - 65);
  }
  terms.push({ sign, f: factors });
  return (v) => {
    let s = 0;
    for (const t of terms) {
      let p = 1;
      for (const i of t.f) p *= v[i];
      s += t.sign * p;
    }
    return s;
  };
}

const varCount = (exprs) => Math.max(...exprs.join('').split('').filter((c) => c >= 'A' && c <= 'F').map((c) => c.charCodeAt(0) - 64));

/** Every value array in [1..hi[i]]^k for which `ok` holds (k up to 4). */
function bruteForce(k, hi, ok, limit = Infinity) {
  const out = [];
  const v = new Array(k).fill(1);
  const rec = (i) => {
    if (out.length >= limit) return;
    if (i === k) {
      if (ok(v)) out.push(v.slice());
      return;
    }
    for (let x = 1; x <= hi[i]; x++) {
      v[i] = x;
      rec(i + 1);
    }
  };
  rec(0);
  return out;
}

// ---------- 1. Shape equations ----------

// Each level lists templates: equation lines, the asked expression, and the value range.
// `bound` says the hidden values are stated in the prompt (needed once minus or times appear).
const SE_LEVELS = {
  1: { lo: 1, hi: 5, t: [{ lines: ['A+A'], ask: 'A', hint: 'Two same shapes share the number fairly. Split it into two equal parts.' }] },
  2: {
    lo: 1, hi: 5,
    t: [
      { lines: ['A+A+A'], ask: 'A', hint: 'Three same shapes share the number. Split it into three equal parts.' },
      { lines: ['A+A'], ask: 'A', lo: 3, hi: 9, hint: 'Two same shapes share the number. Split it into two equal parts.' },
    ],
  },
  3: {
    lo: 2, hi: 8,
    t: [
      { lines: ['A+A+A'], ask: 'A', hint: 'Three same shapes share the number. Try a number and add it three times.' },
      { lines: ['A+A+A+A'], ask: 'A', hi: 5, hint: 'Four same shapes share the number. Try a number and add it four times.' },
    ],
  },
  4: {
    lo: 1, hi: 9,
    t: [
      { lines: ['A+A', 'A+B'], ask: 'B', hint: 'Start with the line that has only one kind of shape.' },
      { lines: ['A+A+A', 'B+A'], ask: 'B', hint: 'Start with the line that has only one kind of shape.' },
      { lines: ['A+A', 'B+B+A'], ask: 'B', hint: 'Find the first shape from the top line, then take it away in the next line.' },
    ],
  },
  5: {
    lo: 1, hi: 10,
    t: [
      { lines: ['A+A+A', 'A+B+B'], ask: 'B', hint: 'Find the first shape from the top line, then take it away in the next line.' },
      { lines: ['A+A', 'B+A+A'], ask: 'B+B', hint: 'The second line has the top line inside it.' },
      { lines: ['A+B', 'A+A+B'], ask: 'B', hint: 'Compare the two lines. What is the difference between them?' },
    ],
  },
  6: {
    lo: 1, hi: 10,
    t: [
      { lines: ['A+A', 'A+B', 'B+C'], ask: 'C', hint: 'Go line by line: each line gives you one new shape.' },
      { lines: ['A+A+A', 'A+B+B', 'C+B'], ask: 'C', hint: 'Go line by line: each line gives you one new shape.' },
      { lines: ['A+A', 'B+A+A', 'C+C+B'], ask: 'C+A', hint: 'Go line by line: each line gives you one new shape.' },
    ],
  },
  7: {
    lo: 1, hi: 12,
    t: [
      { lines: ['A+B', 'B+C', 'A+C'], ask: 'A+B+C', hint: 'Add all three lines. Each shape is counted twice.' },
      { lines: ['A+B', 'B+C', 'A+C'], ask: 'B', hint: 'Add all three lines. Each shape is counted twice. Then take one line away.' },
      { lines: ['A+B+C', 'A+B', 'B+C'], ask: 'B', hint: 'The first line is the whole group. Compare it with the other two lines.' },
      { lines: ['A+A+B', 'A+B', 'B+C+C'], ask: 'C', hint: 'Compare the first two lines to find one shape.' },
    ],
  },
  8: {
    lo: 1, hi: 9, bound: true,
    t: [
      { lines: ['A*A', 'A*B', 'B-C'], ask: 'C', hint: 'Which number times itself gives the first number?' },
      { lines: ['A*B', 'A+B', 'A-B'], ask: 'B', hint: 'Find two numbers that multiply to the first number and add to the second.' },
      { lines: ['A+A+A', 'A*B', 'C-B'], ask: 'C', hint: 'Start with the line that has only one kind of shape.' },
      { lines: ['A*A', 'B*B', 'A*B-C'], ask: 'C', hint: 'Which number times itself gives each of the first two numbers?' },
    ],
  },
  9: {
    lo: 1, hi: 9, bound: true,
    t: [
      { lines: ['A*B', 'A+B', 'C*A'], ask: 'C', hint: 'List the pairs that multiply to the first number. Which pair fits the other lines?' },
      { lines: ['A+B', 'A-B', 'B*C'], ask: 'C', hint: 'Add the first two lines: the second shape cancels out.' },
      { lines: ['A*B', 'B*C', 'A+C'], ask: 'B', hint: 'Look for a number that divides both products.' },
      { lines: ['A*A-B', 'B+C', 'A*C'], ask: 'B', hint: 'Try each possible number for the first shape.' },
    ],
  },
  10: {
    lo: 1, hi: 12, bound: true,
    t: [
      { lines: ['A+A+B', 'B+B+C', 'C+C+A'], ask: 'A+B+C', hint: 'Add all three lines. How many of each shape do you get?' },
      { lines: ['A*B', 'B*C', 'A*C'], ask: 'A*B*C', hint: 'Multiply all three lines. Each shape appears twice.' },
      { lines: ['A*B+C', 'A+B+C', 'A*C'], ask: 'B', hint: 'Take the second line away from the first. What is left uses only two of the shapes?' },
      { lines: ['A*B-C', 'A+B+C', 'B*C'], ask: 'A', hint: 'Try the pairs that multiply to the last number.' },
    ],
  },
};

const OP_SYM = { '+': '+', '-': '\u2212', '*': '\u00d7' };

/** One equation row: shapes and operators, then '=' and the right side. Returns markup and width. */
function eqRow(expr, rhs, y, objs, rhsColor = INK) {
  let x = 14;
  let out = '';
  for (const ch of expr) {
    if (OP_SYM[ch]) {
      out += text(x + 12, y, OP_SYM[ch], { size: 24 });
      x += 24;
    } else {
      const o = objs[ch.charCodeAt(0) - 65];
      out += shape(o.kind, x + 18, y, 15, { color: o.color });
      x += 36;
    }
  }
  out += text(x + 14, y, '=', { size: 24 });
  x += 28;
  const s = String(rhs);
  out += text(x + 4, y, s, { size: 26, anchor: 'start', color: rhsColor });
  x += 16 * s.length + 14;
  return { out, width: x };
}

function exprWords(expr, objs, vals) {
  return expr.replace(/[A-F]/g, (c) => String(vals[c.charCodeAt(0) - 65])).replace(/[+\-*]/g, (c) => ` ${OP_SYM[c]} `);
}

/**
 * Shape equations: each shape stands for a number; read the lines and find the asked value.
 * Knobs: 1-3 one line with equal shapes, 4-5 two lines and two shapes, 6-7 three shapes
 * (7 needs the add-all-lines trick), 8-10 times and minus with a stated range 1..9 or 1..12,
 * where lines must be combined. Uniqueness is proved by brute force over the allowed values.
 */
function genShapeEquations(rng, level) {
  const L = SE_LEVELS[level];
  for (let attempt = 0; attempt < 400; attempt++) {
    const t = rng.pick(L.t);
    const lo = t.lo ?? L.lo;
    const hi = t.hi ?? L.hi;
    const k = varCount(t.lines.concat([t.ask]));
    const pool = [];
    for (let x = lo; x <= hi; x++) pool.push(x);
    const vals = rng.sample(pool, k);
    const fs = t.lines.map(compileExpr);
    const rhs = fs.map((f) => f(vals));
    if (rhs.some((r) => r < 1)) continue;
    if (level <= 3 && rhs[0] > 20) continue;
    const askF = compileExpr(t.ask);
    const answer = askF(vals);
    if (answer < 0) continue;
    // Search space: the stated range, or (only + lines) each shape is at most the largest total.
    const top = L.bound ? hi : Math.max(...rhs);
    const sols = bruteForce(k, new Array(k).fill(top), (v) => fs.every((f, i) => f(v) === rhs[i]), 50);
    const asked = new Set(sols.map(askF));
    if (asked.size !== 1) continue;

    const objs = pickObjects(rng, k);
    const n = optionCount(level, rng);
    const mistakes = [...vals.filter((x) => x !== answer), rhs[rhs.length - 1], rhs[0], answer + 1, answer - 1, answer * 2, answer + vals[0]];
    const ch = numberChoices(rng, answer, mistakes, n, 1);

    // Stem
    let out = '';
    let w = 0;
    const rowH = 50;
    t.lines.forEach((ln, i) => {
      const r = eqRow(ln, rhs[i], 30 + i * rowH, objs);
      out += r.out;
      w = Math.max(w, r.width);
    });
    const ay = 30 + t.lines.length * rowH + 14;
    const ar = eqRow(t.ask, '?', ay, objs, ACCENT);
    w = Math.max(w, ar.width, 200);
    const sepY = ay - 30;
    out = out + line(10, sepY, w, sepY, { color: SUB, sw: 1.5, dash: '5 5' }) + ar.out;
    const H = ay + 30;
    const label = `Equations: ${t.lines.map((ln, i) => `${ln.replace(/[A-F]/g, (c) => objs[c.charCodeAt(0) - 65].kind)} = ${rhs[i]}`).join('; ')}. Find ${t.ask.replace(/[A-F]/g, (c) => objs[c.charCodeAt(0) - 65].kind)}.`;
    const stem = svg(w + 10, H, out, label);

    const name = (i) => objs[i].kind;
    const single = /^[A-F]$/.test(t.ask);
    let prompt;
    if (level <= 3) prompt = `Same shapes are the same number. What number is the ${name(0)}?`;
    else if (L.bound) prompt = `Each shape is a whole number from 1 to ${hi}. Same shapes are the same number. What goes in place of the question mark?`;
    else prompt = single ? `Each shape stands for a number. What number is the ${name(t.ask.charCodeAt(0) - 65)}?` : 'Each shape stands for a number. What goes in place of the question mark?';
    const known = objs.map((o, i) => `the ${o.kind} is ${vals[i]}`).join(', ');
    const explanation = level <= 3
      ? `${t.lines[0].split('+').map(() => answer).join(' + ')} = ${rhs[0]}, so the ${name(0)} is ${answer}.`
      : `From the lines, ${known}.${single ? '' : ` So the last line is ${exprWords(t.ask, objs, vals)} = ${answer}.`}`;
    return {
      prompt,
      stem,
      options: ch.options,
      answer: ch.answer,
      hint: t.hint,
      explanation,
      layout: 'row',
      data: { lines: t.lines, rhs, ask: t.ask, top, values: ch.values },
    };
  }
  throw new Error(`shape_equations: no puzzle at level ${level}`);
}

// ---------- 2. Balance scales ----------

// A scale is 'AB=C': objects on the left and right pans. Weights (cubes or kilograms) are added
// to the lighter side so it balances. Templates give weights directly so every scale is exact.
// ask: ['value', i] weight of object i; ['ratio', of, per] how many `of` balance one `per`;
// ['heavy'] or ['light'] which object is heaviest or lightest.
function balTemplates(level, rng) {
  const int = rng.int;
  const T = [];
  if (level === 1) {
    const a = int(1, 4), k = a <= 3 ? rng.pick([1, 2]) : 1;
    T.push({ w: [a], scales: ['A'.repeat(k) + '='], ask: ['value', 0], hint: k === 1 ? 'Count the cubes on the other side.' : 'Share the cubes fairly between the two shapes.' });
  }
  if (level === 2) {
    const a = int(2, 4), k = a === 4 ? 2 : rng.pick([2, 3]);
    T.push({ w: [a], scales: ['A'.repeat(k) + '='], ask: ['value', 0], hint: 'Share the cubes fairly between the same shapes.' });
  }
  if (level === 3) {
    const m = rng.pick([2, 3]), n = rng.pick([2, 3]);
    if (rng.chance(0.5)) T.push({ w: [m * n, n, 1], scales: ['A=' + 'B'.repeat(m), 'B=' + 'C'.repeat(n)], ask: ['ratio', 2, 0], hint: 'Swap each shape on the first scale for what it balances on the second scale.' });
    else T.push({ w: [m * n, n, 1], scales: ['A=' + 'B'.repeat(m), 'B=' + 'C'.repeat(n)], ask: [rng.pick(['heavy', 'light'])], hint: 'One shape that balances many others is heavier than each of them.' });
  }
  if (level === 4) {
    const m = rng.pick([2, 3]), b = int(1, 3);
    const r = rng.int(0, 2);
    if (r === 0) T.push({ w: [m * b, b], scales: ['A=' + 'B'.repeat(m), 'B='], ask: ['value', 0], hint: 'Find how many cubes one small shape weighs, then use the first scale.' });
    else if (r === 1) {
      const n = rng.pick([2, 3, 4]);
      T.push({ w: [m * n, n, 1], scales: ['A=' + 'B'.repeat(m), 'B=' + 'C'.repeat(n)], ask: ['ratio', 2, 0], hint: 'Swap each shape on the first scale for what it balances on the second scale.' });
    } else {
      const n = rng.pick([2, 3]);
      T.push({ w: [m, 1, m * n], scales: ['A=' + 'B'.repeat(m), 'C=' + 'A'.repeat(n)], ask: [rng.pick(['heavy', 'light'])], hint: 'One shape that balances many others is heavier than each of them.' });
    }
  }
  if (level === 5) {
    const r = rng.int(0, 2);
    if (r === 0) { const a = int(1, 4); T.push({ w: [a, 2 * a], scales: ['AA=B', 'BA='], ask: ['value', 0], hint: 'Swap the big shape on the second scale for what it balances on the first.' }); }
    else if (r === 1) { const a = int(1, 5), b = int(1, 5); if (a !== b) T.push({ w: [a, b], scales: ['AB=', 'AAB='], ask: ['value', 1], hint: 'Compare the two scales. What did the second one get extra?' }); }
    else { const m = rng.pick([2, 3]); T.push({ w: [m, 1, m + 1], scales: ['A=' + 'B'.repeat(m), 'C=AB'], ask: ['ratio', 1, 2], hint: 'Swap the shape on the second scale for what it balances on the first.' }); }
  }
  if (level === 6) {
    const r = rng.int(0, 2);
    if (r === 0) { const a = int(2, 9), b = int(2, 9); if (a !== b) T.push({ kg: true, w: [a, b], scales: ['AB=', 'AAB='], ask: ['value', 1], hint: 'Compare the two scales. What did the second one get extra?' }); }
    else if (r === 1) { const b = int(2, 8), d = int(1, 6); T.push({ kg: true, w: [b + d, b], scales: ['A=B', 'AB='], ask: ['value', rng.int(0, 1)], hint: 'The first scale tells you how much heavier one shape is.' }); }
    else { const a = int(2, 6); T.push({ kg: true, w: [a, 2 * a], scales: ['AA=B', 'BA='], ask: ['value', 1], hint: 'Swap the big shape on the second scale for what it balances on the first.' }); }
  }
  if (level === 7) {
    const r = rng.int(0, 2);
    const [a, b, c] = rng.sample([2, 3, 4, 5, 6, 7, 8, 9, 10], 3);
    if (r === 0) T.push({ kg: true, w: [a, b, c], scales: ['AB=', 'BC=', 'AC='], ask: ['value', rng.int(0, 2)], hint: 'Put everything from the three scales together: each shape is there twice.' });
    else if (r === 1) T.push({ kg: true, w: [a, b, c], scales: ['AAB=', 'AB=', 'BCC='], ask: ['value', 2], hint: 'Compare the first two scales to find one shape.' });
    else { const p = rng.pick([2, 3, 4]); T.push({ w: [p, 1, p + 1], scales: ['AB=C', 'A=' + 'B'.repeat(p)], ask: ['ratio', 1, 2], hint: 'Swap the shape on the first scale for what it balances on the second.' }); }
  }
  if (level === 8) {
    const r = rng.int(0, 2);
    if (r === 0) { const p = rng.pick([3, 5, 7]); T.push({ w: [(p + 1) / 2, 1, p], scales: ['AA=BC', 'C=' + 'B'.repeat(p)], ask: ['ratio', 1, 0], hint: 'Swap the shape that balances many small ones, then share fairly.' }); }
    else if (r === 1) { const [a, b, c] = rng.sample([2, 3, 4, 5, 6, 7, 8, 9], 3); T.push({ kg: true, w: [a, b, c], scales: ['AB=C', 'AC=', 'BC='], ask: ['value', rng.int(0, 2)], hint: 'Swap the shape on the first scale into the other scales.' }); }
    else T.push(rng.pick([
      { w: [3, 1, 2], scales: ['AB=CC', 'A=BBB'], ask: ['heavy'], hint: 'Swap shapes so everything is counted in the smallest shape.' },
      { w: [3, 2, 5], scales: ['AA=BBB', 'C=AB'], ask: [rng.pick(['heavy', 'light'])], hint: 'Swap shapes so everything is counted in one kind of shape.' },
      { w: [2, 1, 3, 4], scales: ['A=BB', 'C=AB', 'D=AA'], ask: ['heavy'], hint: 'Count every shape as a number of the smallest shape.' },
    ]));
  }
  if (level === 9) {
    const r = rng.int(0, 2);
    const [a, b, c] = rng.sample([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 3);
    if (r === 0) T.push({ kg: true, w: [a, b, c], scales: ['AAB=', 'BBC=', 'CCA='], ask: ['sum'], hint: 'Put everything from the three scales together. How many of each shape is that?' });
    else if (r === 1) { const p = rng.pick([2, 3, 4]); T.push({ w: [p, 1, p + 1, 2 * p + 1], scales: ['A=' + 'B'.repeat(p), 'AB=C', 'D=AC'], ask: ['ratio', 1, 3], hint: 'Count every shape as a number of the smallest shape, one scale at a time.' }); }
    else T.push(rng.pick([
      { w: [4, 3, 6, 2], scales: ['AB=CD', 'AD=C', 'BB=C'], ask: ['heavy'], hint: 'Use the last scale to swap shapes in the others.' },
      { w: [2, 3, 5, 4], scales: ['AB=C', 'AA=D', 'AC=BD'], ask: [rng.pick(['heavy', 'light'])], hint: 'Use the scale with only one kind of shape on a side first.' },
      { w: [3, 1, 4, 2], scales: ['AB=C', 'D=BB', 'AD=CB'], ask: ['heavy'], hint: 'Count every shape as a number of the smallest shape.' },
    ]));
  }
  if (level === 10) {
    const r = rng.int(0, 2);
    const [a, b, c] = rng.sample([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 3);
    if (r === 0) T.push({ kg: true, w: [a, b, c], scales: ['AB=C', 'AAC=', 'BC=A'], ask: ['value', rng.int(0, 2)], hint: 'Swap the shapes on one side for what they balance on another scale.' });
    else if (r === 1) T.push({ kg: true, w: [a, b, c], scales: ['AAB=', 'BBC=', 'CCA='], ask: ['value', rng.int(0, 2)], hint: 'Put everything from the three scales together to get one of each shape.' });
    else { const p = rng.pick([2, 3, 4]); T.push({ w: [1, 2 * p - 1, p], scales: ['AB=CC', 'C=' + 'A'.repeat(p)], ask: ['ratio', 0, 1], hint: 'Swap the shapes on one scale for what they balance on the other, then take away what is the same on both sides.' }); }
  }
  return T;
}

/** Totals of both pans of a scale string for weights w. */
function sideWeights(sc, w) {
  const [l, r] = sc.split('=');
  const sum = (s) => [...s].reduce((t, c) => t + w[c.charCodeAt(0) - 65], 0);
  return [sum(l), sum(r)];
}

/** Model of a scale: object counts per side and extra weight per side (always balanced). */
function balanceModel(sc, w) {
  const [l, r] = sc.split('=');
  const [wl, wr] = sideWeights(sc, w);
  return { left: l, right: r, extraL: wl < wr ? wr - wl : 0, extraR: wr < wl ? wl - wr : 0 };
}

/** Solutions of a set of scale models in weights 1..top (each object): brute force over every weight. */
export function solveScales(models, k, top) {
  const eqs = models.map((m) => {
    const c = new Array(k).fill(0);
    for (const ch of m.left) c[ch.charCodeAt(0) - 65]++;
    for (const ch of m.right) c[ch.charCodeAt(0) - 65]--;
    return { c, k0: m.extraL - m.extraR };
  });
  const ok = (v) => eqs.every(({ c, k0 }) => c.reduce((s, x, i) => s + x * v[i], k0) === 0);
  return bruteForce(k, new Array(k).fill(top), ok, 400);
}

/** The asked quantity for one weight vector, or null if it is not a whole number or not unique. */
export function askValue(ask, v) {
  if (ask[0] === 'value') return v[ask[1]];
  if (ask[0] === 'sum') return v.reduce((a, b) => a + b, 0);
  if (ask[0] === 'ratio') { const q = v[ask[2]] / v[ask[1]]; return Number.isInteger(q) ? q : null; }
  const best = ask[0] === 'heavy' ? Math.max(...v) : Math.min(...v);
  const idx = v.map((x, i) => (x === best ? i : -1)).filter((i) => i >= 0);
  return idx.length === 1 ? idx[0] : null;
}

/** Items placed on one pan, centered at cx, resting on y = base. */
function panItems(spec, extra, kg, cx, base, objs) {
  const items = [...spec].map((c) => ({ obj: objs[c.charCodeAt(0) - 65] }));
  // A kilogram weight goes first, so it sits on the pan in the bottom row.
  if (extra && kg) items.unshift({ kg: extra });
  if (extra && !kg) for (let i = 0; i < extra; i++) items.push({ cube: true });
  const n = items.length;
  const kgW = 58;
  const hasKg = items.some((it) => it.kg);
  // Largest item size whose rows fit the pan (about 140 wide) and the space above it (about 76 high).
  let s = 20, perRow = Math.ceil(n / 3);
  outer: for (const size of [34, 30, 26, 22]) {
    for (let rows = 1; rows <= 3; rows++) {
      const pr = Math.ceil(n / rows);
      const width = pr * (size + 3) + (hasKg ? kgW - size : 0);
      if (width <= 140 && rows * (size + 2) <= 76) { s = size; perRow = pr; break outer; }
    }
  }
  let out = '';
  for (let start = 0, row = 0; start < n; start += perRow, row++) {
    const rowItems = items.slice(start, start + perRow);
    const widths = rowItems.map((it) => (it.kg ? kgW : s));
    let x = cx - (widths.reduce((a, b) => a + b, 0) + 3 * (rowItems.length - 1)) / 2;
    rowItems.forEach((it, j) => {
      const cxi = x + widths[j] / 2;
      const y = base - s / 2 - row * (s + 2);
      if (it.obj) out += shape(it.obj.kind, cxi, y, s * 0.46, { color: it.obj.color });
      else if (it.cube) out += rect(cxi - s / 2 + 2, y - s / 2 + 2, s - 4, s - 4, { fill: CELL, stroke: INK, sw: 2, rx: 2 });
      else {
        out += `<polygon points="${r1(cxi - kgW / 2)},${r1(base)} ${r1(cxi + kgW / 2)},${r1(base)} ${r1(cxi + kgW / 2 - 7)},${r1(base - 32)} ${r1(cxi - kgW / 2 + 7)},${r1(base - 32)}" fill="${SUB}" stroke="${INK}" stroke-width="2"/>`;
        out += text(cxi, base - 15, `${it.kg} kg`, { size: 16, color: CELL });
      }
      x += widths[j] + 3;
    });
  }
  return out;
}

/** A balanced seesaw scale; returns markup for the box at y0 (height 112). */
function drawScale(m, y0, objs, kg) {
  const barY = y0 + 82;
  let out = '';
  out += `<polygon points="160,${barY + 4} 142,${barY + 28} 178,${barY + 28}" fill="${SUB}" stroke="${INK}" stroke-width="2"/>`;
  out += line(120, barY + 29, 200, barY + 29, { sw: 3 });
  out += rect(14, barY - 3, 292, 7, { fill: INK, stroke: INK, sw: 1, rx: 3 });
  out += panItems(m.left, m.extraL, kg, 82, barY - 4, objs);
  out += panItems(m.right, m.extraR, kg, 238, barY - 4, objs);
  return out;
}

function objectPicture(o) {
  return svg(100, 80, shape(o.kind, 50, 40, 26, { color: o.color }), o.kind);
}

/**
 * Balance scales: balanced seesaws with shapes and cubes (levels 1-5) or kilogram weights (6-10).
 * Ask a weight, how many of one shape balance another, which is heaviest or lightest, or a total.
 * Knobs: 1-2 one scale, 3-5 two scales with a substitution, 6-7 two or three scales in kg
 * (difference and add-all tricks), 8-10 three or four objects where scales must be combined.
 */
function genBalanceScales(rng, level) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const T = balTemplates(level, rng);
    if (!T.length) continue;
    const t = T[0];
    if (!t.ask) continue;
    const k = t.w.length;
    const models = t.scales.map((sc) => balanceModel(sc, t.w));
    const kg = !!t.kg;
    const top = Math.max(12, ...models.map((m) => sideWeights(`${m.left}=${m.right}`, t.w)[0] + m.extraL));
    const sols = solveScales(models, k, top);
    const answers = new Set(sols.map((v) => askValue(t.ask, v)));
    if (answers.size !== 1 || answers.has(null)) continue;
    const answer = askValue(t.ask, t.w);
    const objs = pickObjects(rng, k);
    const H = 116 * models.length;
    const stem = svg(320, H, models.map((m, i) => drawScale(m, i * 116, objs, kg)).join(''), `${plural(models.length, 'balanced scale')}: ` + models.map((m) => `${[...m.left].map((c) => objs[c.charCodeAt(0) - 65].kind).join(' and ') || 'nothing'}${m.extraL ? ` and ${kg ? `${m.extraL} kg` : plural(m.extraL, 'cube')}` : ''} balance ${[...m.right].map((c) => objs[c.charCodeAt(0) - 65].kind).join(' and ')}${m.extraR ? `${m.right ? ' and ' : ''}${kg ? `${m.extraR} kg` : plural(m.extraR, 'cube')}` : ''}`).join('; '));
    const unit = kg ? 'kg' : 'cubes';
    const nm = (i) => objs[i].kind;
    const weightsText = (base) => objs.map((o, i) => `a ${o.kind} weighs ${kg ? `${t.w[i] / base} kg` : plural(t.w[i] / base, 'cube')}`).join(', ');
    const n = optionCount(level, rng);
    let prompt, ch, explanation;
    const ask = t.ask;
    if (ask[0] === 'value') {
      const i = ask[1];
      prompt = kg ? `The scales are balanced. How many kilograms does one ${nm(i)} weigh?` : `The scales are balanced. How many cubes weigh the same as one ${nm(i)}?`;
      const mistakes = [...t.w.filter((x, j) => j !== i), ...models.map((m) => m.extraL + m.extraR), answer + 1, answer - 1];
      ch = numberChoices(rng, answer, mistakes, n, 1);
      explanation = level <= 2 ? `${models[0].left.length === 1 ? 'One' : models[0].left.length} ${nm(i)}${models[0].left.length > 1 ? 's' : ''} balance${models[0].left.length > 1 ? '' : 's'} ${plural(models[0].extraR, 'cube')}, so one ${nm(i)} weighs ${answer} ${answer === 1 ? 'cube' : 'cubes'}.` : `The scales show that ${weightsText(1)}.`;
    } else if (ask[0] === 'sum') {
      prompt = `The scales are balanced. How many kilograms do one of each shape weigh together?`;
      const total = models.reduce((s, m) => s + m.extraL + m.extraR, 0);
      ch = numberChoices(rng, answer, [total, total / 2, answer + 1, answer - 1, ...t.w], n, 1);
      explanation = `All three scales together hold three of each shape and ${total} kg, so one of each weighs ${total} \u00f7 3 = ${answer} kg.`;
    } else if (ask[0] === 'ratio') {
      const [, of, per] = ask;
      prompt = `The scales are balanced. How many ${nm(of)}s weigh the same as one ${nm(per)}?`;
      const counts = models.map((m) => Math.max(m.left.length, m.right.length));
      ch = numberChoices(rng, answer, [counts.reduce((a, b) => a + b, 0), ...counts, answer + 1, answer - 1], n, 1);
      const base = t.w[of];
      explanation = `Count everything in ${nm(of)}s: ${objs.map((o, j) => (j === of ? '' : `a ${o.kind} is ${plural(t.w[j] / base, nm(of))}`)).filter(Boolean).join(', ')}. So one ${nm(per)} balances ${plural(answer, nm(of))}.`;
    } else {
      const heavy = ask[0] === 'heavy';
      prompt = `The scales are balanced. Which shape is the ${heavy ? 'heaviest' : 'lightest'}?`;
      const minW = Math.min(...t.w);
      ch = pictureChoices(rng, objs.map((o, j) => ({ html: objectPicture(o), name: o.kind, value: j, correct: j === answer })));
      const whole = t.w.every((x) => x % minW === 0);
      const parts = objs.map((o, j) => (whole ? (t.w[j] === minW ? '' : `a ${o.kind} is ${plural(t.w[j] / minW, nm(t.w.indexOf(minW)))}`) : `a ${o.kind} is ${plural(t.w[j], 'part')}`)).filter(Boolean).join(', ');
      explanation = whole
        ? `Count every shape in ${nm(t.w.indexOf(minW))}s: ${parts}. The ${nm(answer)} is the ${heavy ? 'heaviest' : 'lightest'}.`
        : `Give the shapes weights that fit every scale: ${parts}. The ${nm(answer)} is the ${heavy ? 'heaviest' : 'lightest'}.`;
    }
    return {
      prompt,
      stem,
      options: ch.options,
      answer: ch.answer,
      hint: t.hint,
      explanation,
      layout: 'row',
      data: { k, models, ask, top, values: ch.values, unit },
    };
  }
  throw new Error(`balance_scales: no puzzle at level ${level}`);
}

// ---------- 3. Counting ----------

const COUNT_KINDS = ['circle', 'square', 'triangle', 'star', 'heart', 'hexagon'];

/** Scatter n objects with radius r in a W x H box; minimum center distance `gap`. Returns centers or null. */
function scatter(rng, n, r, gap, W = 320, H = 220) {
  const pts = [];
  for (let tries = 0; pts.length < n && tries < 4000; tries++) {
    const x = rng.int(r + 6, W - r - 6), y = rng.int(r + 6, H - r - 6);
    if (pts.every(([a, b]) => Math.hypot(a - x, b - y) >= gap)) pts.push([x, y]);
  }
  return pts.length === n ? pts : null;
}

/** Count squares (or all rectangles) whose four sides are fully drawn in a grid of unit edges. */
export function countGridShapes(g, rectangles) {
  const { w, h, hEdge, vEdge } = g;
  let c = 0;
  for (let x0 = 0; x0 < w; x0++) for (let x1 = x0 + 1; x1 <= w; x1++)
    for (let y0 = 0; y0 < h; y0++) for (let y1 = y0 + 1; y1 <= h; y1++) {
      if (!rectangles && x1 - x0 !== y1 - y0) continue;
      let ok = true;
      for (let x = x0; x < x1 && ok; x++) ok = hEdge[y0][x] && hEdge[y1][x];
      for (let y = y0; y < y1 && ok; y++) ok = vEdge[y][x0] && vEdge[y][x1];
      if (ok) c++;
    }
  return c;
}

function makeGrid(w, h) {
  return {
    w, h,
    hEdge: Array.from({ length: h + 1 }, () => new Array(w).fill(true)),
    vEdge: Array.from({ length: h }, () => new Array(w + 1).fill(true)),
  };
}

/** Intersection point of segments p1p2 and p3p4 (inclusive), or null. */
function segHit(s, t) {
  const [x1, y1, x2, y2] = s, [x3, y3, x4, y4] = t;
  const d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3);
  if (Math.abs(d) < 1e-9) return null;
  const u = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d;
  const v = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d;
  const e = 1e-7;
  if (u < -e || u > 1 + e || v < -e || v > 1 + e) return null;
  return [x1 + u * (x2 - x1), y1 + u * (y2 - y1)];
}

/** Count triangles whose three sides lie on drawn segments: three segments meeting pairwise at three different points. */
export function countTriangles(segs) {
  let c = 0;
  const same = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6;
  for (let i = 0; i < segs.length; i++) for (let j = i + 1; j < segs.length; j++) {
    const a = segHit(segs[i], segs[j]);
    if (!a) continue;
    for (let k = j + 1; k < segs.length; k++) {
      const b = segHit(segs[i], segs[k]);
      const d = segHit(segs[j], segs[k]);
      if (b && d && !same(a, b) && !same(a, d) && !same(b, d)) c++;
    }
  }
  return c;
}

/** Triangle with k lines from the top corner to the base and m lines across, parallel to the base. */
function fanFigure(rng, k, m) {
  const A = [160, 16], B = [24, 206], C = [296, 206];
  const segs = [[...A, ...B], [...A, ...C], [...B, ...C]];
  // Spread the lines evenly along the base, with a little jitter, so no sliver is too thin to see.
  for (let i = 1; i <= k; i++) {
    const f = i / (k + 1) + (rng.float() - 0.5) * (0.4 / (k + 1));
    segs.push([...A, B[0] + (C[0] - B[0]) * f, 206]);
  }
  const hs = rng.sample([0.35, 0.5, 0.65, 0.8], m);
  for (const f of hs) {
    const y = A[1] + (206 - A[1]) * f;
    const half = ((C[0] - B[0]) / 2) * f;
    segs.push([160 - half, y, 160 + half, y]);
  }
  return segs;
}

/**
 * Counting: count objects of one kind in a picture, then count shapes hidden in a line figure.
 * Knobs: 1 two kinds, 3-6 targets; 2-3 three or four kinds, more targets, mixed colors;
 * 4 count by color and shape together; 5 overlapping see-through shapes; 6-7 squares in a grid
 * or triangles in a fan; 8-10 rectangles, missing lines, fans with cross lines (every size counts).
 */
function genCounting(rng, level) {
  const n = optionCount(level, rng);
  if (level <= 5) return countObjects(rng, level, n);
  return countFigure(rng, level, n);
}

function countObjects(rng, level, n) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const kinds = rng.sample(COUNT_KINDS, level === 1 ? 2 : level <= 3 ? 3 : level === 4 ? 3 : 4);
    const target = kinds[0];
    const r = level <= 2 ? 21 : level <= 4 ? 18 : 20;
    const tCount = level === 1 ? rng.int(3, 6) : level === 2 ? rng.int(4, 8) : level === 3 ? rng.int(5, 9) : rng.int(5, 10);
    const objs = [];
    let targetColor = null;
    if (level === 4) {
      const colors = rng.sample(['red', 'blue', 'green', 'orange'], 3);
      targetColor = colors[0];
      for (let i = 0; i < tCount; i++) objs.push({ kind: target, color: targetColor });
      const sameKind = rng.int(2, 4), sameColor = rng.int(2, 4), other = rng.int(1, 3);
      for (let i = 0; i < sameKind; i++) objs.push({ kind: target, color: rng.pick(colors.slice(1)) });
      for (let i = 0; i < sameColor; i++) objs.push({ kind: rng.pick(kinds.slice(1)), color: targetColor });
      for (let i = 0; i < other; i++) objs.push({ kind: rng.pick(kinds.slice(1)), color: rng.pick(colors.slice(1)) });
    } else {
      const palette = rng.sample(['red', 'blue', 'green', 'orange', 'purple', 'yellow'], kinds.length);
      const mixed = level >= 3;
      for (let i = 0; i < tCount; i++) objs.push({ kind: target, color: mixed ? rng.pick(palette) : palette[0] });
      const others = level === 1 ? rng.int(2, 5) : level === 2 ? rng.int(4, 6) : rng.int(5, 8);
      for (let i = 0; i < others; i++) {
        const ki = rng.int(1, kinds.length - 1);
        objs.push({ kind: kinds[ki], color: mixed ? rng.pick(palette) : palette[ki] });
      }
    }
    const overlap = level === 5;
    const pts = scatter(rng, objs.length, r, overlap ? r * 1.05 : r * 2.3, 320, overlap ? 200 : 230);
    if (!pts) continue;
    const order = rng.shuffle(objs.map((o, i) => i));
    let out = '';
    for (const i of order) {
      const o = objs[i];
      const rot = level >= 3 && (o.kind === 'triangle' || o.kind === 'star') ? rng.int(-30, 30) : 0;
      out += shape(o.kind, pts[i][0], pts[i][1], r, { color: o.color, fill: overlap ? 'glass' : 'solid', rot });
    }
    const answer = objs.filter((o) => o.kind === target && (!targetColor || o.color === targetColor)).length;
    const allKind = objs.filter((o) => o.kind === target).length;
    const allColor = targetColor ? objs.filter((o) => o.color === targetColor).length : null;
    const mistakes = [answer + 1, answer - 1, allKind, allColor, objs.length - answer, answer + 2].filter((x) => x !== null);
    const ch = numberChoices(rng, answer, mistakes, n, 1);
    const what = targetColor ? `${targetColor} ${target}s` : `${target}s`;
    const stem = svg(320, overlap ? 200 : 230, out, `A picture with ${objs.length} shapes`);
    return {
      prompt: level <= 3 ? `How many ${what} can you see?` : `How many ${what} are in the picture?`,
      stem,
      options: ch.options,
      answer: ch.answer,
      hint: targetColor ? `A ${targetColor} ${target} must be ${targetColor} and a ${target}. Touch each one as you count.` : overlap ? 'Some shapes hide behind others. Look for the outlines.' : 'Touch each one as you count, so you count it once.',
      explanation: `There are ${answer} ${what}.${targetColor ? ` ${allKind - answer} other ${target}s are a different color.` : ''}`,
      layout: 'row',
      data: { mode: 'objects', objs, target, targetColor, values: ch.values },
    };
  }
  throw new Error('counting: scatter failed');
}

function drawGrid(g) {
  const s = Math.min(Math.floor(280 / g.w), Math.floor(190 / g.h), 70);
  const W = g.w * s + 30, H = g.h * s + 30;
  let out = '';
  for (let y = 0; y <= g.h; y++) for (let x = 0; x < g.w; x++) if (g.hEdge[y][x]) out += line(15 + x * s, 15 + y * s, 15 + (x + 1) * s, 15 + y * s, { sw: 3.5 });
  for (let y = 0; y < g.h; y++) for (let x = 0; x <= g.w; x++) if (g.vEdge[y][x]) out += line(15 + x * s, 15 + y * s, 15 + x * s, 15 + (y + 1) * s, { sw: 3.5 });
  return { out, W, H };
}

function countFigure(rng, level, n) {
  const kindPick = {
    6: ['squares', 'triangles'],
    7: ['squares', 'triangles'],
    8: ['squares', 'triangles', 'rectangles'],
    9: ['squares', 'triangles', 'rectangles'],
    10: ['squares', 'triangles', 'rectangles'],
  }[level];
  const kind = rng.pick(kindPick);
  let answer, stem, smallest, data, hint, removed = 0;
  if (kind === 'triangles') {
    const k = { 6: rng.int(1, 2), 7: rng.int(2, 3), 8: rng.int(2, 3), 9: 3, 10: rng.int(3, 4) }[level];
    const m = { 6: 0, 7: rng.int(0, 1), 8: 1, 9: rng.int(1, 2), 10: 2 }[level];
    const segs = fanFigure(rng, k, m);
    answer = countTriangles(segs);
    smallest = (k + 1) * (m + 1);
    stem = svg(320, 222, segs.map((s) => line(...s, { sw: 3 })).join(''), `A triangle cut by ${plural(k, 'line')} from the top${m ? ` and ${plural(m, 'line')} across` : ''}`);
    data = { mode: 'triangles', k, m, segs };
    hint = 'Count the small triangles first, then triangles made of two, three and more pieces.';
  } else {
    const sizes = {
      squares: { 6: [[2, 2], [3, 2]], 7: [[3, 3], [4, 2]], 8: [[3, 3], [4, 3]], 9: [[4, 3], [4, 4]], 10: [[4, 4], [5, 4]] },
      rectangles: { 8: [[2, 2], [3, 1], [4, 1]], 9: [[3, 2], [4, 2]], 10: [[3, 3], [4, 2], [4, 3]] },
    }[kind][level];
    const [w, h] = rng.pick(sizes);
    const g = makeGrid(w, h);
    const removals = { squares: { 6: 0, 7: 0, 8: rng.int(1, 2), 9: rng.int(1, 3), 10: rng.int(2, 4) }, rectangles: { 8: 0, 9: rng.int(0, 1), 10: rng.int(1, 3) } }[kind][level];
    const interior = [];
    for (let y = 1; y < h; y++) for (let x = 0; x < w; x++) interior.push(['h', y, x]);
    for (let y = 0; y < h; y++) for (let x = 1; x < w; x++) interior.push(['v', y, x]);
    for (const [t, y, x] of rng.sample(interior, Math.min(removals, interior.length))) (t === 'h' ? g.hEdge : g.vEdge)[y][x] = false;
    removed = removals;
    answer = countGridShapes(g, kind === 'rectangles');
    smallest = unitCells(g);
    const d = drawGrid(g);
    stem = svg(d.W, d.H, d.out, `A grid figure of ${w} by ${h} squares${removals ? ` with ${plural(removals, 'line')} missing` : ''}`);
    data = { mode: kind, grid: g };
    hint = kind === 'squares' ? 'Count the small squares, then squares of 2 by 2, then bigger ones.' : 'A square is a rectangle too. Count rectangles of each size: 1 by 1, 1 by 2, 2 by 1 and so on.';
  }
  const mistakes = [smallest, answer - 1, answer + 1, answer - 2, answer + 2, smallest + 1];
  const ch = numberChoices(rng, answer, mistakes, n, 1);
  return {
    prompt: `How many ${kind} are in this picture? Count every size, big and small.`,
    stem,
    options: ch.options,
    answer: ch.answer,
    hint,
    explanation: removed
      ? `There are ${answer} ${kind} in all. Missing lines break some shapes, so check that all four sides of each one are drawn.`
      : `There are ${answer} ${kind} in all: ${smallest} small ones and ${answer - smallest} made of several pieces.`,
    layout: 'row',
    data: { ...data, values: ch.values },
  };
}

/** Number of unit cells whose four sides are drawn (the "smallest pieces" a child counts first). */
function unitCells(g) {
  let c = 0;
  for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) if (g.hEdge[y][x] && g.hEdge[y + 1][x] && g.vEdge[y][x] && g.vEdge[y][x + 1]) c++;
  return c;
}

// ---------- 4. Dice ----------

const PIPS = {
  1: [[0, 0]],
  2: [[-1, -1], [1, 1]],
  3: [[-1, -1], [0, 0], [1, 1]],
  4: [[-1, -1], [1, -1], [-1, 1], [1, 1]],
  5: [[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]],
  6: [[-1, -1], [-1, 0], [-1, 1], [1, -1], [1, 0], [1, 1]],
};

/** A flat die face of value n centered at (cx, cy), side s. */
function face2d(n, cx, cy, s) {
  let out = rect(cx - s / 2, cy - s / 2, s, s, { fill: CELL, stroke: INK, sw: 2.5, rx: s * 0.16 });
  for (const [a, b] of PIPS[n]) out += `<circle cx="${r1(cx + a * s * 0.27)}" cy="${r1(cy + b * s * 0.27)}" r="${r1(s * 0.09)}" fill="${INK}"/>`;
  return out;
}

const facePic = (n, w = 100) => svg(w, 90, face2d(n, w / 2, 45, 70), `a die showing ${n}`);

// Cube geometry: directions are integer vectors; a die maps each direction to { num, m },
// where m is an axis inside the face that fixes how 2, 3 and 6 are turned.
const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const eq3 = (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const neg = (a) => a.map((x) => -x || 0);

/** The 24 rotation matrices of a cube. */
export const ROTATIONS = (() => {
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  const out = [];
  for (const p of perms) for (let s = 0; s < 8; s++) {
    const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) M[i][p[i]] = (s >> i) & 1 ? -1 : 1;
    const det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
    if (det === 1) out.push(M);
  }
  return out;
})();
const mul = (M, v) => M.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);

/** A die with numbers on directions: nums[i] for DIRS[i]. Markers are random axes in each face. */
function makeDie(rng, nums) {
  return DIRS.map((d, i) => {
    const axes = DIRS.filter((a) => a[0] * d[0] + a[1] * d[1] + a[2] * d[2] === 0);
    return { d, num: nums[i], m: rng.pick(axes) };
  });
}
const rotateDie = (die, M) => die.map((f) => ({ d: mul(M, f.d), num: f.num, m: mul(M, f.m) }));
const mirrorDie = (die) => die.map((f) => ({ d: [-f.d[0] || 0, f.d[1], f.d[2]], num: f.num, m: [-f.m[0] || 0, f.m[1], f.m[2]] }));
const faceAt = (die, d) => die.find((f) => eq3(f.d, d));
const TOP = [0, 0, 1], FRONT = [0, -1, 0], RIGHT = [1, 0, 0];
/** Numbers seen on top, front and right. */
export const viewOf = (die) => [faceAt(die, TOP).num, faceAt(die, FRONT).num, faceAt(die, RIGHT).num];
/** Numbers for DIRS order of a standard die (opposites add to 7), one of two mirror forms. */
const STANDARD = (mirror) => (mirror ? [4, 3, 5, 2, 1, 6] : [3, 4, 5, 2, 1, 6]);
/** For each rotation, the DIRS indices that end up on top, in front and on the right. */
const VIEW_SLOTS = ROTATIONS.map((M) => [TOP, FRONT, RIGHT].map((t) => DIRS.findIndex((d) => eq3(mul(M, d), t))));
/** All views (top, front, right) a die can show, as 't,f,r' strings; nums follows DIRS order. */
export function allViews(nums) {
  return new Set(VIEW_SLOTS.map(([t, f, r]) => `${nums[t]},${nums[f]},${nums[r]}`));
}

const ISO = (S, ox, oy) => ([x, y, z]) => [ox + (S * (x + y)) / Math.SQRT2, oy + (S * (x - y - 2 * z)) / Math.sqrt(6)];

/** Draw the three visible faces of one cube at height z0. faces: { top?, front, right } each { num, m }. */
function isoCube(P, faces, z0) {
  const quad = (pts) => pts.map((p) => P([p[0], p[1], p[2] + z0]).map(r1).join(',')).join(' ');
  const parts = [
    ['front', FRONT, [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]],
    ['right', RIGHT, [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]],
    ['top', TOP, [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
  ];
  let out = '';
  for (const [key, n, pts] of parts) {
    const f = faces[key];
    if (!f) continue;
    out += `<polygon points="${quad(pts)}" fill="${CELL}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
    const c = [0.5 + 0.5 * n[0], 0.5 + 0.5 * n[1], 0.5 + 0.5 * n[2] + z0];
    const e1 = f.m, e2 = cross(n, f.m);
    for (const [a, b] of PIPS[f.num]) {
      const pc = [0, 1, 2].map((i) => c[i] + 0.27 * (a * e1[i] + b * e2[i]));
      const poly = [];
      for (let s = 0; s < 12; s++) {
        const th = (s * Math.PI) / 6;
        poly.push(P([0, 1, 2].map((i) => pc[i] + 0.085 * (Math.cos(th) * e1[i] + Math.sin(th) * e2[i]))).map(r1).join(','));
      }
      out += `<polygon points="${poly.join(' ')}" fill="${INK}"/>`;
    }
  }
  return out;
}

const facesOf = (die) => ({ top: faceAt(die, TOP), front: faceAt(die, FRONT), right: faceAt(die, RIGHT) });

/** One die in 3D as an SVG of width w. */
function isoPic(faces, w = 130, label) {
  const S = w * 0.55;
  const P = ISO(S, (w - S * Math.SQRT2) / 2, S * 1.3 + 6);
  return svg(w, S * 1.72 + 12, isoCube(P, faces, 0), label);
}

/**
 * Dice: count, add and compare dots, then reason about hidden faces in 3D.
 * Knobs: 1 pick the die with n dots; 2 add two small dice; 3 sums or one more; 4 three dice or
 * a difference; 5 the missing die in a sum; 6 opposite faces add to 7; 7 hidden faces of one die;
 * 8 hidden faces in a tower; 9 which view fits this die (opposite pairs and mirror dice);
 * 10 an unusual die seen three times: what is opposite a number, or mirror-only views.
 */
function genDice(rng, level) {
  const n = optionCount(level, rng);
  const pickMode = { 1: ['pick'], 2: ['add2'], 3: ['add2', 'onemore'], 4: ['add3', 'diff'], 5: ['missing'], 6: ['bottoms', 'neighbor'], 7: ['hidden1'], 8: ['tower'], 9: ['view', 'tower'], 10: ['special', 'view'] }[level];
  const mode = rng.pick(pickMode);
  const row = (vals, extra = '') => {
    const s = 64, gap = 34;
    const W = vals.length * (s + gap) + (extra ? 90 : 0) + 10;
    let out = vals.map((v, i) => (v ? face2d(v, 10 + s / 2 + i * (s + gap), 50, s) : rect(10 + i * (s + gap), 18, s, s, { stroke: SUB, dash: '6 5', rx: 10 }) + text(10 + s / 2 + i * (s + gap), 50, '?', { size: 34, color: SUB }))).join('');
    for (let i = 0; i < vals.length - 1; i++) if (extra) out += text(10 + s + gap / 2 + i * (s + gap), 50, '+', { size: 22 });
    if (extra) out += text(vals.length * (s + gap) + 6, 50, extra, { size: 26, anchor: 'start' });
    return svg(Math.max(W, 160), 100, out, `Dice: ${vals.map((v) => v || 'missing').join(', ')}${extra ? ` ${extra}` : ''}`);
  };
  const base = { layout: 'row' };

  if (mode === 'pick') {
    const t = rng.int(1, 6);
    const others = rng.sample([1, 2, 3, 4, 5, 6].filter((x) => x !== t && Math.abs(x - t) <= 2), n - 1);
    const ch = pictureChoices(rng, [t, ...others].map((v) => ({ html: facePic(v), name: plural(v, 'dot'), value: v, correct: v === t })));
    return { ...base, layout: 'grid', prompt: `Which die shows ${plural(t, 'dot')}?`, stem: '', options: ch.options, answer: ch.answer, hint: 'Count the dots on each die.', explanation: `This die has ${plural(t, 'dot')}.`, data: { mode, target: t, values: ch.values } };
  }
  if (mode === 'add2' || mode === 'add3') {
    const k = mode === 'add2' ? 2 : 3;
    const hi = level === 2 ? 4 : 6;
    const vals = Array.from({ length: k }, () => rng.int(1, hi));
    const answer = vals.reduce((a, b) => a + b, 0);
    const ch = numberChoices(rng, answer, [answer + 1, answer - 1, Math.max(...vals), answer + 2], n, 1);
    return { ...base, prompt: k === 2 ? 'How many dots are there on both dice together?' : 'How many dots are there on all three dice together?', stem: row(vals), options: ch.options, answer: ch.answer, hint: 'Start with the biggest die, then count on.', explanation: `${vals.join(' + ')} = ${answer}.`, data: { mode, dice: vals, values: ch.values } };
  }
  if (mode === 'onemore') {
    const t = rng.int(1, 5);
    const pool = [t, t + 2, t - 1, t + 3].filter((x) => x >= 1 && x <= 6 && x !== t + 1);
    const vals = [t + 1, ...pool].slice(0, n);
    const ch = pictureChoices(rng, vals.map((v) => ({ html: facePic(v), name: plural(v, 'dot'), value: v, correct: v === t + 1 })));
    return { ...base, layout: 'grid', prompt: 'Which die has one more dot than this die?', stem: row([t]), options: ch.options, answer: ch.answer, hint: `Count the dots, then count one more.`, explanation: `This die has ${plural(t, 'dot')}. One more is ${t + 1}.`, data: { mode, target: t + 1, values: ch.values } };
  }
  if (mode === 'diff') {
    let [a, b] = rng.sample([1, 2, 3, 4, 5, 6], 2);
    if (a < b) [a, b] = [b, a];
    const answer = a - b;
    const ch = numberChoices(rng, answer, [a + b, answer + 1, answer - 1, a, b], n, 0);
    return { ...base, prompt: 'How many more dots does the first die have than the second die?', stem: row([a, b]), options: ch.options, answer: ch.answer, hint: 'Match the dots one to one. How many are left over?', explanation: `${a} \u2212 ${b} = ${answer}.`, data: { mode, dice: [a, b], values: ch.values } };
  }
  if (mode === 'missing') {
    const k = rng.pick([2, 3]);
    const vals = Array.from({ length: k }, () => rng.int(1, 6));
    const total = vals.reduce((a, b) => a + b, 0);
    const miss = rng.int(0, k - 1);
    const shown = vals.map((v, i) => (i === miss ? 0 : v));
    const answer = vals[miss];
    const cands = [answer, answer + 1, answer - 1, answer + 2, answer - 2, 7 - answer].filter((x, i, arr) => x >= 1 && x <= 6 && arr.indexOf(x) === i).slice(0, n);
    const ch = pictureChoices(rng, cands.map((v) => ({ html: facePic(v), name: plural(v, 'dot'), value: v, correct: v === answer })));
    return { ...base, layout: 'grid', prompt: `The dice add up to ${total}. Which die is missing?`, stem: row(shown, `= ${total}`), options: ch.options, answer: ch.answer, hint: 'Add the dice you can see. How many more do you need?', explanation: `The dice you see make ${total - answer}. ${total} \u2212 ${total - answer} = ${answer}.`, data: { mode, dice: vals, total, values: ch.values } };
  }
  if (mode === 'bottoms') {
    const vals = [rng.int(1, 6), rng.int(1, 6)];
    const answer = 14 - vals[0] - vals[1];
    const ch = numberChoices(rng, answer, [vals[0] + vals[1], 14, 12 - vals[0] - vals[1], answer + 1, answer - 1], n, 1);
    return { ...base, prompt: 'On a die, opposite faces always add up to 7. These are the tops of two dice. What do the two bottom faces add up to?', stem: row(vals), options: ch.options, answer: ch.answer, hint: 'Find the bottom of each die first: the top and the bottom make 7.', explanation: `The bottoms are ${7 - vals[0]} and ${7 - vals[1]}, and ${7 - vals[0]} + ${7 - vals[1]} = ${answer}.`, data: { mode, dice: vals, values: ch.values } };
  }
  if (mode === 'neighbor') {
    const t = rng.int(1, 6);
    const answer = 7 - t;
    const vals = rng.shuffle([1, 2, 3, 4, 5, 6].filter((x) => x !== t)).filter((x) => x !== answer).slice(0, n - 1).concat([answer]);
    const ch = numberChoices(rng, answer, vals, n, 1);
    return { ...base, prompt: `On a die, opposite faces add up to 7. Which number can never be on a face next to the ${t}?`, stem: row([t]), options: ch.options, answer: ch.answer, hint: 'A face touches every other face except one: the face opposite it.', explanation: `The face opposite ${t} is ${answer}, because ${t} + ${answer} = 7. Every other face touches the ${t}.`, data: { mode, target: t, values: ch.values } };
  }
  if (mode === 'hidden1' || mode === 'tower') {
    const count = mode === 'hidden1' ? 1 : level === 8 ? rng.int(2, 3) : rng.int(3, 4);
    const mirror = rng.chance(0.5);
    const dice = Array.from({ length: count }, () => rotateDie(makeDie(rng, STANDARD(mirror)), rng.pick(ROTATIONS)));
    const visible = [];
    dice.forEach((d, i) => {
      visible.push(faceAt(d, FRONT).num, faceAt(d, RIGHT).num);
      if (i === count - 1) visible.push(faceAt(d, TOP).num);
    });
    const vis = visible.reduce((a, b) => a + b, 0);
    const answer = 21 * count - vis;
    const S = count === 1 ? 76 : 60;
    const W = 170, H = S * (1.72 + 0.82 * (count - 1)) + 14;
    const P = ISO(S, (W - S * Math.SQRT2) / 2, H - S * 0.42 - 6);
    let out = '';
    dice.forEach((d, i) => {
      const f = facesOf(d);
      out += isoCube(P, { front: f.front, right: f.right, top: i === count - 1 ? f.top : null }, i);
    });
    const topOnly = 7 * count - faceAt(dice[count - 1], TOP).num;
    const ch = numberChoices(rng, answer, [vis, 21 * count, topOnly, answer + 1, answer - 1, 21 - vis], n, 1);
    const prompt = count === 1
      ? 'On a die, opposite faces add up to 7. What do the three faces you cannot see add up to?'
      : `${count} dice stand in a tower on a table. Opposite faces add up to 7. What do all the faces you cannot see add up to?`;
    return { ...base, prompt, stem: svg(W, H, out, `${count === 1 ? 'A die' : `A tower of ${count} dice`} showing ${visible.join(', ')}`), options: ch.options, answer: ch.answer, hint: count === 1 ? 'Each hidden face is opposite a face you see.' : 'All six faces of one die add up to 21. Take away what you can see.', explanation: `${count === 1 ? 'One die has' : `${count} dice have`} ${21 * count} dots in all. You can see ${vis}, so ${21 * count} \u2212 ${vis} = ${answer} are hidden.`, data: { mode, count, dice: dice.map((d) => d.map((f) => ({ d: f.d, num: f.num }))), values: ch.values } };
  }
  if (mode === 'view') return diceView(rng, level, n);
  return diceSpecial(rng, n);
}

/** Which picture shows the same die (standard numbers) turned another way. */
function diceView(rng, level, n) {
  const mirror = rng.chance(0.5);
  const die = makeDie(rng, STANDARD(mirror));
  const nums = DIRS.map((d) => faceAt(die, d).num);
  const views = allViews(nums);
  const ref = rotateDie(die, rng.pick(ROTATIONS));
  const refKey = viewOf(ref).join(',');
  let good;
  do good = rotateDie(die, rng.pick(ROTATIONS)); while (viewOf(good).join(',') === refKey);
  const items = [{ faces: facesOf(good), correct: true }];
  const keys = new Set([viewOf(good).join(',')]);
  const mirrored = mirrorDie(die);
  const wantMirror = level === 10 ? n - 1 : rng.int(1, 2);
  for (let t = 0; t < 200 && items.length < 1 + wantMirror; t++) {
    const d = rotateDie(mirrored, rng.pick(ROTATIONS));
    const key = viewOf(d).join(',');
    if (keys.has(key) || views.has(key)) continue;
    keys.add(key);
    items.push({ faces: facesOf(d), correct: false, why: 'mirror' });
  }
  for (let t = 0; t < 200 && items.length < n; t++) {
    // A view that shows two opposite faces at once: impossible on any normal die.
    const d = rotateDie(die, rng.pick(ROTATIONS));
    const f = facesOf(d);
    const slots = ['top', 'front', 'right'];
    const [a, b] = rng.sample(slots, 2);
    const fake = { ...f, [b]: { ...f[b], num: 7 - f[a].num } };
    const key = [fake.top.num, fake.front.num, fake.right.num].join(',');
    if (keys.has(key) || views.has(key)) continue;
    keys.add(key);
    items.push({ faces: fake, correct: false, why: 'opposite' });
  }
  const ch = pictureChoices(rng, items.map((it) => ({ html: isoPic(it.faces, 120, `a die showing ${it.faces.top.num} on top, ${it.faces.front.num} in front, ${it.faces.right.num} on the right`), name: `${it.faces.top.num}, ${it.faces.front.num}, ${it.faces.right.num}`, value: [it.faces.top.num, it.faces.front.num, it.faces.right.num], correct: it.correct })));
  const rv = viewOf(ref);
  return {
    prompt: 'Here is a die. Opposite faces add up to 7. Which picture shows the same die turned another way?',
    stem: isoPic(facesOf(ref), 170, `a die showing ${rv[0]} on top, ${rv[1]} in front, ${rv[2]} on the right`),
    options: ch.options,
    answer: ch.answer,
    layout: 'grid',
    hint: level === 10 ? 'Look at three faces that meet at a corner. Going around the corner, the numbers must come in the same order as on this die.' : 'Two opposite faces can never be seen at the same time. Then check the order of the numbers around a corner.',
    explanation: level === 10
      ? 'The wrong pictures show the mirror image of this die: the numbers go around a corner the other way, which no turn can do.'
      : 'Wrong pictures show two faces that add up to 7 (they are opposite), or the mirror image of this die, where the numbers go around a corner the other way.',
    data: { mode: 'view', nums, values: ch.values },
  };
}

/** An unusual die (numbers placed at random) seen three times; find the number opposite one face. */
function diceSpecial(rng, n0) {
  const n = Math.min(n0, 5);
  for (let attempt = 0; attempt < 300; attempt++) {
    const nums = rng.shuffle([1, 2, 3, 4, 5, 6]);
    if ([0, 2, 4].every((i) => nums[i] + nums[i + 1] === 7)) continue;
    const die = makeDie(rng, nums);
    const shots = [rng.pick(ROTATIONS), rng.pick(ROTATIONS), rng.pick(ROTATIONS)].map((M) => rotateDie(die, M));
    const vs = shots.map(viewOf);
    if (new Set(vs.map((v) => v.join(','))).size < 3) continue;
    const seen = [...new Set(vs.flat())];
    const x = rng.pick(seen);
    const opp = nums[DIRS.findIndex((d, i) => nums[i] === x) ^ 1];
    const found = specialOpposites(vs, x);
    if (found.size !== 1 || !found.has(opp)) continue;
    const neighbors = new Set();
    vs.forEach((v) => { if (v.includes(x)) v.forEach((y) => y !== x && neighbors.add(y)); });
    const W = 330, S = 54;
    let out = '';
    shots.forEach((d, i) => {
      const P = ISO(S, 8 + i * 110 + (100 - S * Math.SQRT2) / 2, S * 1.3 + 8);
      out += isoCube(P, facesOf(d), 0);
    });
    const ch = numberChoices(rng, opp, [1, 2, 3, 4, 5, 6].filter((y) => y !== x && y !== opp && y !== 7 - x).concat([7 - x]), n, 1);
    // Keep options to real faces only (1 to 6, never x itself).
    if (ch.values.some((v) => v < 1 || v > 6 || v === x)) continue;
    const simple = neighbors.size === 4;
    return {
      prompt: `This die is unusual: opposite faces do not add up to 7. All three pictures show the same die. Which number is on the face opposite the ${x}?`,
      stem: svg(W, S * 1.72 + 16, out, `Three views of one die: ${vs.map((v) => v.join(', ')).join('; ')}`),
      options: ch.options,
      answer: ch.answer,
      layout: 'row',
      hint: `List every number you see next to the ${x}. The opposite face is never next to it.`,
      explanation: simple
        ? `The pictures show ${[...neighbors].sort().join(', ')} next to the ${x}. The only number left is ${opp}, so it is opposite.`
        : `Try putting each number opposite the ${x}: only ${opp} fits all three pictures.`,
      data: { mode: 'special', views: vs, x, values: ch.values },
    };
  }
  throw new Error('dice: no special puzzle');
}

/** Every number that can be opposite x on some die (any numbering) that shows all the given views. */
export function specialOpposites(views, x) {
  const keys = views.map((v) => v.join(','));
  const out = new Set();
  const perm = (arr, k = 0) => {
    if (k === arr.length) {
      const vs = allViews(arr);
      if (keys.every((kk) => vs.has(kk))) out.add(arr[arr.indexOf(x) ^ 1]);
      return;
    }
    for (let i = k; i < arr.length; i++) {
      [arr[k], arr[i]] = [arr[i], arr[k]];
      perm(arr, k + 1);
      [arr[k], arr[i]] = [arr[i], arr[k]];
    }
  };
  perm([1, 2, 3, 4, 5, 6]);
  return out;
}

export default withHiddenModels([
  { id: 'shape_equations', name: 'Shape equations', family: FAMILY, generate: genShapeEquations },
  { id: 'balance_scales', name: 'Balance scales', family: FAMILY, generate: genBalanceScales },
  { id: 'counting', name: 'Counting', family: FAMILY, generate: genCounting },
  { id: 'dice', name: 'Dice', family: FAMILY, generate: genDice },
]);

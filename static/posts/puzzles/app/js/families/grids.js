// Grids and rules: picture grids (figure matrices), number grids and picture analogies.
//
// Every generator also attaches a hidden, non-enumerable `model` to the puzzle (the attribute values of
// each cell and option, and the rules). The app ignores it; the tests use it to prove the answer.
import {
  svg, shape, text, line, rect, arrow, questionBox, numberOption, paint, col, plural,
  COLORS, COLOR_NAMES, INK, SUB, CELL, LINE,
} from '../core/draw.js';

const LETTERS = ['A', 'B', 'C', 'D', 'E', 'F'];
const r1 = (n) => Math.round(n * 10) / 10;

/** Attach the hidden model used by the tests. */
function withModel(p, model) {
  Object.defineProperty(p, 'model', { value: model, enumerable: false });
  return p;
}

/** Join words as "a, b and c". */
function listWords(ws) {
  if (ws.length <= 1) return ws.join('');
  return `${ws.slice(0, -1).join(', ')} and ${ws[ws.length - 1]}`;
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** All subsets of size k of an array (small arrays only). */
function combos(arr, k, start = 0, acc = [], out = []) {
  if (acc.length === k) {
    out.push(acc.slice());
    return out;
  }
  for (let i = start; i <= arr.length - (k - acc.length); i++) {
    acc.push(arr[i]);
    combos(arr, k, i + 1, acc, out);
    acc.pop();
  }
  return out;
}

const bitCount = (m) => { let c = 0; while (m) { c += m & 1; m >>= 1; } return c; };

// ---------------------------------------------------------------------------------------------
// Figures: one or more copies of a shape with color, size, fill, rotation, mirror and an inner dot.
// ---------------------------------------------------------------------------------------------

/** Shapes with no mirror or turn symmetry, so every turn and flip looks different. Outlines on a unit grid. */
const CHIRAL = {
  L: { pts: [[0, 0], [1, 0], [1, 2], [2, 2], [2, 3], [0, 3]], w: 2, h: 3, dot: [0.5, 1.5] },
  P: { pts: [[0, 0], [2, 0], [2, 2], [1, 2], [1, 3], [0, 3]], w: 2, h: 3, dot: [0.5, 2.5] },
  F: { pts: [[1, 0], [3, 0], [3, 1], [2, 1], [2, 3], [1, 3], [1, 2], [0, 2], [0, 1], [1, 1]], w: 3, h: 3, dot: [1.5, 1.5] },
  flag: { pts: [[0, 3], [0, 0], [2.2, 0.75], [0.5, 1.5], [0.5, 3]], w: 2.2, h: 3, dot: [0.25, 2.4] },
};
const CHIRAL_SHAPES = Object.keys(CHIRAL);
const PLAIN_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond', 'pentagon', 'hexagon'];
const SHAPE_WORD = {
  circle: ['circle', 'circles'], square: ['square', 'squares'], triangle: ['triangle', 'triangles'],
  star: ['star', 'stars'], heart: ['heart', 'hearts'], diamond: ['diamond', 'diamonds'],
  pentagon: ['pentagon', 'pentagons'], hexagon: ['hexagon', 'hexagons'],
  L: ['L shape', 'L shapes'], P: ['P shape', 'P shapes'], F: ['F shape', 'F shapes'], flag: ['flag', 'flags'],
};
const FILL_WORD = { solid: 'solid', pale: 'light', outline: 'hollow' };
const SIZE_F = { small: 0.58, medium: 0.79, large: 1 };
const COUNT_LAYOUT = {
  1: [[0, 0]],
  2: [[-0.23, 0], [0.23, 0]],
  3: [[0, -0.21], [-0.25, 0.2], [0.25, 0.2]],
  4: [[-0.22, -0.22], [0.22, -0.22], [-0.22, 0.22], [0.22, 0.22]],
  5: [[-0.26, -0.26], [0.26, -0.26], [0, 0], [-0.26, 0.26], [0.26, 0.26]],
  6: [[-0.28, -0.2], [0, -0.2], [0.28, -0.2], [-0.28, 0.2], [0, 0.2], [0.28, 0.2]],
};
const COUNT_R = { 1: 0.3, 2: 0.19, 3: 0.17, 4: 0.16, 5: 0.14, 6: 0.12 };

/** One shape copy. Chiral shapes honor rot (degrees clockwise) and mirror (left-right flip before turning). */
function onePiece(f, cx, cy, r) {
  const opts = { color: f.color, fill: f.fill || 'solid' };
  if (CHIRAL[f.shape]) {
    const c = CHIRAL[f.shape];
    const u = (2.1 * r) / Math.max(c.w, c.h);
    const pts = c.pts.map(([x, y]) => `${r1(x - c.w / 2)},${r1(y - c.h / 2)}`).join(' ');
    const tf = `translate(${r1(cx)} ${r1(cy)}) rotate(${f.rot || 0}) scale(${r1((f.mirror ? -1 : 1) * u * 100) / 100} ${r1(u * 100) / 100})`;
    let s = `<polygon points="${pts}" ${paint(opts.color, opts.fill)} stroke-linejoin="round" vector-effect="non-scaling-stroke"/>`;
    if (f.part === 'dot') s += `<circle cx="${r1(c.dot[0] - c.w / 2)}" cy="${r1(c.dot[1] - c.h / 2)}" r="0.42" fill="${INK}"/>`;
    return `<g transform="${tf}">${s}</g>`;
  }
  let s = shape(f.shape, cx, cy, r, opts);
  if (f.part === 'dot') s += `<circle cx="${r1(cx)}" cy="${r1(cy + (f.shape === 'triangle' ? r * 0.2 : 0))}" r="${r1(Math.max(2.5, r * 0.24))}" fill="${INK}"/>`;
  return s;
}

/** All copies of a figure centered in a box of side `box`. */
function figureMarkup(f, cx, cy, box) {
  const n = f.count || 1;
  const r = box * COUNT_R[n] * SIZE_F[f.size || 'large'];
  return COUNT_LAYOUT[n].map(([dx, dy]) => onePiece(f, cx + dx * box, cy + dy * box, r)).join('');
}

/** Plain words for a figure, e.g. "3 small hollow red stars". `show` lists the attributes worth naming. */
function describeFig(f, show) {
  const n = f.count || 1;
  const w = [String(n)];
  if (show.includes('size')) w.push(f.size === 'medium' ? 'medium' : f.size);
  if (show.includes('fill') && f.fill !== 'solid') w.push(FILL_WORD[f.fill]);
  w.push(COLOR_NAMES[f.color]);
  w.push(SHAPE_WORD[f.shape][n === 1 ? 0 : 1]);
  let s = w.join(' ');
  const extra = [];
  if (f.mirror) extra.push('flipped');
  if (f.rot) extra.push(f.rot === 180 ? 'turned upside down' : f.rot === 90 ? 'turned a quarter turn right' : 'turned a quarter turn left');
  if (f.part === 'dot') extra.push(n === 1 ? 'with a dot' : 'with dots');
  if (show.includes('lines') && f.lines) extra.push(`with edge lines at the ${listWords(SIDES.filter((_, i) => f.lines & (1 << i)))}`);
  if (extra.length) s += `, ${listWords(extra)}`;
  return s;
}

// ---------------------------------------------------------------------------------------------
// Type 1: picture grids (figure matrices)
// ---------------------------------------------------------------------------------------------

const SIDES = ['top', 'right', 'bottom', 'left'];
const PG_ATTRS = ['shape', 'color', 'count', 'size', 'fill', 'lines'];
const PG_DOMAIN = {
  shape: PLAIN_SHAPES,
  color: COLORS,
  count: [1, 2, 3, 4, 5],
  size: ['small', 'medium', 'large'],
  fill: ['solid', 'pale', 'outline'],
};
const PG_DEFAULT = { count: 1, size: 'large', fill: 'solid', lines: 0 };
const ATTR_WORD = {
  shape: 'shape', color: 'color', count: 'number of shapes', size: 'size', fill: 'fill (solid, light or hollow)', lines: 'edge lines',
};
const ATTR_SHORT = { shape: 'shape', color: 'color', count: 'number', size: 'size', fill: 'fill', lines: 'edge lines' };

/** Words for one value of an attribute (used in explanations). */
function valueWord(attr, v) {
  if (attr === 'shape') return SHAPE_WORD[v][1];
  if (attr === 'color') return COLOR_NAMES[v];
  if (attr === 'fill') return FILL_WORD[v];
  return String(v);
}

const transpose = (g) => g[0].map((_, c) => g.map((row) => row[c]));
const fillGrid = (n, v) => Array.from({ length: n }, () => Array(n).fill(v));

/** Random line mask with 1 to 3 of the 4 edges. */
const randMask = (rng) => rng.pick([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);

/**
 * Values of one attribute over an n x n grid, oriented along rows (the caller transposes column rules).
 * Returns null when the random draw failed a sanity check (the caller tries again).
 */
function ruleValues(rng, rule, n) {
  const { attr, kind } = rule;
  const D = PG_DOMAIN[attr];
  if (kind === 'fixed') return fillGrid(n, rule.value);
  if (kind === 'constant') return rng.sample(D, n).map((v) => Array(n).fill(v));
  if (kind === 'distribution') {
    const vals = rng.sample(D, 3);
    const shift = rng.pick([1, 2]);
    return [0, 1, 2].map((r) => [0, 1, 2].map((c) => vals[(c + r * shift) % 3]));
  }
  if (kind === 'progression') {
    if (attr === 'size') {
      const row = rule.step > 0 ? D.slice() : D.slice().reverse();
      return [0, 1, 2].map(() => row.slice());
    }
    const lo = rule.step > 0 ? 1 : 1 + (n - 1);
    const hi = rule.step > 0 ? 5 - (n - 1) : 5;
    const same = rule.start ?? rng.int(lo, hi);
    const rows = [];
    for (let r = 0; r < n; r++) {
      const s = rule.sameStart ? same : rng.int(lo, hi);
      rows.push(Array.from({ length: n }, (_, c) => s + rule.step * c));
    }
    if (!rule.sameStart && rows.every((row) => row[0] === rows[0][0])) return null;
    return rows;
  }
  if (kind === 'arithmetic') {
    const rows = [];
    for (let r = 0; r < 3; r++) {
      let a, b;
      if (rule.op === 'add') { a = rng.int(1, 4); b = rng.int(1, 5 - a); rows.push([a, b, a + b]); }
      else { a = rng.int(2, 5); b = rng.int(1, a - 1); rows.push([a, b, a - b]); }
    }
    const isAP = (row) => row[1] - row[0] === row[2] - row[1];
    if (isAP(rows[0]) && isAP(rows[1])) return null;
    if (rows[0].join() === rows[1].join() || rows[1].join() === rows[2].join()) return null;
    return rows;
  }
  if (kind === 'lines') {
    const rows = [];
    for (let r = 0; r < 3; r++) {
      const a = randMask(rng);
      const b = randMask(rng);
      if (a === b || bitCount(a) > 3 || bitCount(b) > 3) return null;
      const c = rule.op === 'xor' ? a ^ b : a | b;
      if (c === 0 || (rule.op === 'or' && (c === a || c === b))) return null;
      rows.push([a, b, c]);
    }
    const vis = rows.slice(0, 2);
    // The visible rows must rule out the other line rules (XOR vs OR vs "first minus second").
    if (!vis.some(([a, b]) => (a & b) !== 0)) return null;
    if (rule.op === 'xor' && !vis.some(([a, b]) => (b & ~a) !== 0)) return null;
    return rows;
  }
  throw new Error(`unknown rule kind ${kind}`);
}

/** A plausible wrong value for the missing cell on one attribute (a typical mistake), or null. */
function pgAlt(rng, rule, grid, ans) {
  const n = grid.length;
  const { attr, kind } = rule;
  const val = (r, c) => grid[r][c][attr];
  // Cell "before" the missing one along the rule's direction, and the one "beside" it across.
  const prevAlong = rule.dir === 'col' ? val(n - 2, n - 1) : val(n - 1, n - 2);
  const prevAcross = rule.dir === 'col' ? val(n - 1, n - 2) : val(n - 2, n - 1);
  const D = PG_DOMAIN[attr];
  const ok = (v) => v !== undefined && v !== null && v !== ans;
  const cands = [];
  if (kind === 'fixed') {
    if (attr === 'lines') cands.push(rng.pick([1, 2, 4, 8]));
    else cands.push(...rng.shuffle(D));
  } else if (kind === 'constant') {
    cands.push(prevAcross, ...rng.shuffle(D));
  } else if (kind === 'distribution') {
    cands.push(...rng.shuffle([prevAcross, prevAlong]), ...rng.shuffle(D));
  } else if (kind === 'progression') {
    if (attr === 'count') cands.push(...rng.shuffle([ans - rule.step, ans + rule.step]).filter((v) => v >= 1 && v <= 6));
    else cands.push(...rng.shuffle(D));
  } else if (kind === 'arithmetic') {
    const a = rule.dir === 'col' ? val(0, n - 1) : val(n - 1, 0);
    const b = rule.dir === 'col' ? val(1, n - 1) : val(n - 1, 1);
    const wrong = rule.op === 'add' ? [Math.abs(a - b), a + b + 1, a + b - 1] : [a + b, a - b + 1, a - b - 1];
    cands.push(...rng.shuffle(wrong).filter((v) => v >= 1 && v <= 6));
  } else if (kind === 'lines') {
    const a = rule.dir === 'col' ? val(0, n - 1) : val(n - 1, 0);
    const b = rule.dir === 'col' ? val(1, n - 1) : val(n - 1, 1);
    const other = rule.op === 'xor' ? a | b : a ^ b;
    if (other !== 0) cands.push(other);
    cands.push(...rng.shuffle([1, 2, 4, 8]).map((bit) => ans ^ bit).filter((v) => v !== 0));
  }
  return cands.find(ok) ?? null;
}

/**
 * Pick which tree candidates become options. Candidate masks say which tree attributes take their wrong value.
 * Prefers sets where every tree attribute is changed somewhere and the answer holds no strict majority on any of
 * them (the I-RAVEN fix), so the answer cannot be found by counting values.
 */
function pickTreeMasks(rng, t, m) {
  const all = [];
  for (let k = 1; k < 1 << t; k++) all.push(k);
  const sets = rng.shuffle(combos(all, m - 1));
  const covers = (s) => [...Array(t).keys()].every((i) => s.some((mask) => mask & (1 << i)));
  const balanced = (s) => [...Array(t).keys()].every((i) => 1 + s.filter((mask) => !(mask & (1 << i))).length <= m / 2);
  return sets.find((s) => covers(s) && balanced(s)) || sets.find(covers) || sets[0];
}

/** Rule set for a level. Returns { n, rules (one per attribute), m options, t tree attributes, special }. */
function pgConfig(rng, level) {
  const kindsFor = (attr, allowed) => allowed.filter((k) => k !== 'progression' || attr === 'count' || attr === 'size');
  let n = 3, m = 4, t = 2;
  const ruled = [];
  const add = (attr, kind, extra = {}) => ruled.push({ attr, kind, dir: 'row', ...extra });
  if (level === 1) {
    n = 2; m = 3;
    const dir = rng.pick(['row', 'col']);
    add('shape', 'constant', { dir }); add('color', 'constant', { dir });
  } else if (level === 2) {
    m = 3;
    if (rng.chance(0.5)) {
      const dir = rng.pick(['row', 'col']);
      add('shape', 'constant', { dir }); add('color', 'constant', { dir });
    } else {
      add('count', 'progression', { step: 1, sameStart: true, start: 1 });
    }
  } else if (level === 3) {
    const main = rng.pick(['count', 'count', 'size']);
    const step = rng.pick([1, -1]);
    add(main, 'progression', { step, sameStart: true, start: step > 0 ? 1 : 3 });
    add('shape', 'constant'); add('color', 'constant');
  } else if (level <= 5) {
    const attrs = rng.sample(['shape', 'color', 'count', 'size', 'fill'], 2);
    attrs.forEach((a) => add(a, rng.pick(kindsFor(a, ['constant', 'progression', 'progression']))));
    if (level === 5) {
      ruled.forEach((r) => { if (r.kind === 'progression' && r.attr === 'count') r.sameStart = false; });
      if (rng.chance(0.5)) rng.pick(ruled).dir = 'col';
    }
  } else if (level <= 7) {
    t = 3;
    const attrs = rng.sample(['shape', 'color', 'count', 'size', 'fill'], 3);
    const nDist = level === 6 ? 1 : 2;
    attrs.forEach((a, i) => add(a, i < nDist ? 'distribution' : rng.pick(kindsFor(a, ['constant', 'progression', 'distribution']))));
    if (level === 7 && rng.chance(0.6)) rng.pick(ruled).dir = 'col';
  } else {
    m = 6; t = level === 10 ? 4 : 3;
    const specials = level === 10 ? ['count', 'lines'] : [rng.pick(['count', 'lines'])];
    specials.forEach((a) => add(a, a === 'count' ? 'arithmetic' : 'lines', { op: a === 'count' ? rng.pick(['add', 'sub']) : rng.pick(['xor', 'xor', 'or']) }));
    const pool = ['shape', 'color', 'size', 'fill', ...(specials.includes('count') ? [] : ['count'])];
    const others = rng.sample(pool, level === 8 ? 2 : level === 9 ? 3 : 2);
    others.forEach((a) => add(a, rng.pick(kindsFor(a, level === 10 ? ['distribution', 'progression', 'progression'] : ['constant', 'progression', 'distribution']))));
    if (level >= 9) rng.sample(ruled, level === 10 ? rng.int(1, 2) : rng.int(0, 1)).forEach((r) => { r.dir = 'col'; });
  }
  ruled.forEach((r) => { if (r.kind === 'progression' && r.step === undefined) r.step = rng.pick([1, -1]); });
  const rules = PG_ATTRS.map((attr) => {
    const r = ruled.find((x) => x.attr === attr);
    if (r) return r;
    const value = attr in PG_DEFAULT ? PG_DEFAULT[attr] : rng.pick(PG_DOMAIN[attr]);
    return { attr, kind: 'fixed', dir: 'row', value };
  });
  return { n, m, t, rules };
}

/**
 * One grid cell: frame, edge lines and the figure. The edge lines lie on the cell frame itself, so they
 * never cross the shapes (the widest layouts reach about 0.06 of the cell from the frame).
 */
function pgCell(f, x, y, B) {
  const i = 2.25; // half the bar width: the bar sits just inside the frame
  const e = 6; // stop short of the rounded corners
  let s = rect(x, y, B, B, { fill: CELL, stroke: LINE, sw: 1.5, rx: 6 });
  const bars = [
    [x + e, y + i, x + B - e, y + i], [x + B - i, y + e, x + B - i, y + B - e],
    [x + e, y + B - i, x + B - e, y + B - i], [x + i, y + e, x + i, y + B - e],
  ];
  bars.forEach((b, k) => { if (f.lines & (1 << k)) s += line(...b, { color: INK, sw: 4.5 }); });
  return s + figureMarkup(f, x + B / 2, y + B / 2, B);
}

/** Sentence for one rule, for the explanation. */
function pgRuleSentence(rule, grid, kid) {
  const way = rule.dir === 'col' ? 'column' : 'row';
  const { attr, kind } = rule;
  if (kind === 'constant') {
    if (kid) return `each ${way} keeps the same ${ATTR_SHORT[attr]}`;
    return `in each ${way} the ${ATTR_SHORT[attr]} stays the same`;
  }
  if (kind === 'progression') {
    if (attr === 'size') return `in each ${way} the shapes get ${rule.step > 0 ? 'bigger' : 'smaller'}`;
    return kid
      ? `in each ${way} the number of shapes goes ${rule.step > 0 ? 'up' : 'down'} by one`
      : `in each ${way} the number of shapes goes ${rule.step > 0 ? 'up' : 'down'} by 1`;
  }
  if (kind === 'distribution') {
    const first = rule.dir === 'col' ? transpose(grid)[0] : grid[0];
    const vals = [...new Set(first.map((f) => valueWord(attr, f[attr])))];
    return `each ${way} has each ${ATTR_SHORT[attr]} once (${listWords(vals)})`;
  }
  if (kind === 'arithmetic') {
    return rule.op === 'add'
      ? `in each ${way} the third box has as many shapes as the first two together`
      : `in each ${way} the third box has the first box's shapes minus the second box's`;
  }
  if (kind === 'lines') {
    return rule.op === 'xor'
      ? `in each ${way} the third box keeps only the edge lines found in exactly one of the first two`
      : `in each ${way} the third box has all the edge lines of the first two put together`;
  }
  return '';
}

/**
 * Picture grids: a 2x2 or 3x3 grid of figures, last cell missing; each figure attribute follows its own rule.
 * Level knobs:
 * 1: 2x2, the picture repeats along each row (or column); 3 options.
 * 2: 3x3, same picture along a row, or 1-2-3 shapes; 3 options.
 * 3: 3x3, the count (or size) grows or shrinks along each row; 4 options.
 * 4-5: two rules (constant, progression); level 5 adds column rules and varied starts.
 * 6-7: three rules including distribution of three (each value once per row and column).
 * 8-10: three or four rules including count arithmetic (add or subtract) and XOR or overlay of edge lines,
 *   rules along rows and columns; 6 options built as an attribute tree so no attribute gives the answer away.
 */
function generatePictureGrid(rng, level) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const cfg = pgConfig(rng, level);
    const { n, m, t, rules } = cfg;
    const perAttr = {};
    let failed = false;
    for (const rule of rules) {
      let g = null;
      for (let k = 0; k < 50 && !g; k++) g = ruleValues(rng, rule, n);
      if (!g) { failed = true; break; }
      perAttr[rule.attr] = rule.dir === 'col' ? transpose(g) : g;
    }
    if (failed) continue;
    const grid = Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => {
      const f = {};
      PG_ATTRS.forEach((a) => { f[a] = perAttr[a][r][c]; });
      return f;
    }));
    const answerFig = grid[n - 1][n - 1];
    // Tree attributes: ruled ones first (special rules first at high levels), then fixed ones to fill up.
    const ruledRules = rules.filter((r) => r.kind !== 'fixed');
    const order = [
      ...rng.shuffle(ruledRules.filter((r) => r.kind === 'arithmetic' || r.kind === 'lines')),
      ...rng.shuffle(ruledRules.filter((r) => r.kind !== 'arithmetic' && r.kind !== 'lines')),
      ...rng.shuffle(rules.filter((r) => r.kind === 'fixed' && r.attr !== 'lines' && r.attr !== 'count')),
    ];
    const tree = [];
    for (const rule of order) {
      if (tree.length === t) break;
      const alt = pgAlt(rng, rule, grid, answerFig[rule.attr]);
      if (alt !== null) tree.push({ rule, alt });
    }
    if (tree.length < t) continue;
    const masks = pickTreeMasks(rng, t, m);
    const optFigs = [0, ...masks].map((mask) => {
      const f = { ...answerFig };
      tree.forEach((tr, i) => { if (mask & (1 << i)) f[tr.rule.attr] = tr.alt; });
      return { fig: f, broken: tree.filter((_, i) => mask & (1 << i)).map((tr) => tr.rule.attr) };
    });
    const order2 = rng.shuffle(optFigs.map((_, i) => i));
    const opts = order2.map((i) => optFigs[i]);
    const answer = order2.indexOf(0);

    const show = [...new Set(['shape', 'color', ...ruledRules.map((r) => r.attr), ...tree.map((x) => x.rule.attr)])];
    const B = n === 2 ? 108 : 92;
    const gap = 8;
    let stem = '';
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const x = c * (B + gap) + 2, y = r * (B + gap) + 2;
        stem += r === n - 1 && c === n - 1 ? questionBox(x, y, B, B) : pgCell(grid[r][c], x, y, B);
      }
    }
    const W = n * B + (n - 1) * gap + 4;
    const stemSvg = svg(W, W, stem, `A ${n} by ${n} grid of pictures. The bottom right box is empty.`);
    const options = opts.map((o, i) => ({
      html: svg(100, 100, pgCell(o.fig, 4, 4, 92), `Answer ${LETTERS[i]}: ${describeFig(o.fig, show)}`),
      label: `Answer ${LETTERS[i]}: ${describeFig(o.fig, show)}`,
    }));

    const kid = level <= 3;
    const dirs = new Set(ruledRules.map((r) => r.dir));
    const along = dirs.size === 2 ? 'rows and columns' : dirs.has('col') ? 'columns' : 'rows';
    let prompt, hint;
    if (kid) {
      prompt = 'Which picture goes in the empty box?';
      const main = ruledRules[0];
      hint = main.kind === 'progression' && main.attr === 'count'
        ? `Count the shapes in each box of a ${main.dir === 'col' ? 'column' : 'row'}.`
        : main.kind === 'progression'
          ? 'Look at how big the shapes are along each row.'
          : `Look across each ${main.dir === 'col' ? 'column' : 'row'}. What stays the same?`;
    } else if (level <= 7) {
      prompt = 'Which picture completes the grid?';
      hint = `Check one thing at a time along the ${along}: ${listWords(ruledRules.map((r) => ATTR_SHORT[r.attr]))}.`;
    } else {
      prompt = 'Each feature follows its own rule. Which picture completes the grid?';
      hint = `Check each feature on its own along the ${along}: ${listWords(ruledRules.map((r) => ATTR_SHORT[r.attr]))}. Counts can add up or take away, and edge lines can combine.`;
    }
    const sentences = ruledRules.map((r) => pgRuleSentence(r, grid, kid));
    let explanation;
    if (level <= 2 && ruledRules.length === 2 && ruledRules.every((r) => r.kind === 'constant')) {
      explanation = `Each ${ruledRules[0].dir === 'col' ? 'column' : 'row'} shows the same picture, so the empty box needs ${describeFig(answerFig, show)}.`;
    } else {
      explanation = `${cap(listWords(sentences))}. So the missing picture is ${describeFig(answerFig, show)}.`;
    }
    const p = { prompt, stem: stemSvg, options, answer, hint, explanation, layout: 'grid' };
    return withModel(p, {
      kind: 'picture_grid', n, rules, cells: grid.map((row, r) => row.map((f, c) => (r === n - 1 && c === n - 1 ? null : f))),
      options: opts.map((o) => o.fig), broken: opts.map((o) => o.broken), treeAttrs: tree.map((x) => x.rule.attr),
    });
  }
  throw new Error(`picture_grids: could not build a level ${level} puzzle`);
}

// ---------------------------------------------------------------------------------------------
// Type 2: number grids
// ---------------------------------------------------------------------------------------------

const sum = (a) => a.reduce((x, y) => x + y, 0);
const prod = (a) => a.reduce((x, y) => x * y, 1);

/**
 * Row rules. Each gives a residual for a full row; exact rules need residual 0 in every row, param rules need the
 * same residual in every row (that residual is the hidden constant, such as the step or the common sum).
 * arity: the row length the rule needs (null = any length of 3 or more).
 */
const NG_RULES = [
  { id: 'add', exact: true, res: (r) => r.at(-1) - sum(r.slice(0, -1)) },
  { id: 'addk', exact: false, res: (r) => r.at(-1) - sum(r.slice(0, -1)) },
  { id: 'sub', exact: true, res: (r) => r.at(-1) - (r[0] - sum(r.slice(1, -1))) },
  { id: 'mul', exact: true, res: (r) => r.at(-1) - prod(r.slice(0, -1)) },
  { id: 'mulk', exact: false, res: (r) => r.at(-1) - prod(r.slice(0, -1)) },
  { id: 'div', arity: 3, exact: true, res: ([a, b, c]) => (b !== 0 && a % b === 0 ? c - a / b : null) },
  { id: 'sumconst', exact: false, res: (r) => sum(r) },
  { id: 'ap', exact: true, res: (r) => (r.every((v, i) => i < 2 || v - r[i - 1] === r[1] - r[0]) ? 0 : null) },
  { id: 'stepk', exact: false, res: (r) => (r.every((v, i) => i < 2 || v - r[i - 1] === r[1] - r[0]) ? r[1] - r[0] : null) },
  { id: 'geo', exact: true, res: (r) => (r.every((v) => v !== 0) && r.every((v, i) => i < 2 || v * r[i - 2] === r[i - 1] * r[i - 1]) ? 0 : null) },
  { id: 'ratiok', exact: false, res: (r) => (r[0] !== 0 && r[1] % r[0] === 0 && r.every((v, i) => i < 1 || v === r[i - 1] * (r[1] / r[0])) ? r[1] / r[0] : null) },
  { id: 'dsum', arity: 3, exact: true, res: ([a, b, c]) => c - 2 * (a + b) },
  { id: 'a2b', arity: 3, exact: true, res: ([a, b, c]) => c - (2 * a + b) },
  { id: 'ab2', arity: 3, exact: true, res: ([a, b, c]) => c - (a + 2 * b) },
  { id: 'mula', arity: 3, exact: true, res: ([a, b, c]) => c - (a * b - a) },
  { id: 'mulpa', arity: 3, exact: true, res: ([a, b, c]) => c - (a * b + a) },
  { id: 'mulb', arity: 3, exact: true, res: ([a, b, c]) => c - (a * b - b) },
  { id: 'sqa', arity: 3, exact: true, res: ([a, b, c]) => c - (a * a + b) },
  { id: 'sqs', arity: 3, exact: true, res: ([a, b, c]) => c - (a * a - b) },
  { id: 'ddiff', arity: 3, exact: true, res: ([a, b, c]) => c - 2 * (a - b) },
  { id: 'mss', arity: 3, exact: true, res: ([a, b, c]) => c - (a * b - a - b) },
  { id: 'mas', arity: 3, exact: true, res: ([a, b, c]) => c - (a * b + a + b) },
  { id: 'abmc', arity: 4, exact: true, res: ([a, b, c, d]) => d - (a * b - c) },
  { id: 'abpc', arity: 4, exact: true, res: ([a, b, c, d]) => d - (a * b + c) },
  { id: 'apbc', arity: 4, exact: true, res: ([a, b, c, d]) => d - (a + b) * c },
  { id: 'ambc', arity: 4, exact: true, res: ([a, b, c, d]) => d - (a - b) * c },
  { id: 'abc', arity: 4, exact: true, res: ([a, b, c, d]) => d - (a + b - c) },
];
const NG_BY_ID = Object.fromEntries(NG_RULES.map((r) => [r.id, r]));

/** Does a rule hold on every row of a full grid? */
function ruleFits(rule, rows) {
  if (rule.arity && rows[0].length !== rule.arity) return false;
  let first = null;
  for (const row of rows) {
    const v = rule.res(row);
    if (v === null || Number.isNaN(v)) return false;
    if (rule.exact ? v !== 0 : first !== null && v !== first) return false;
    if (first === null) first = v;
  }
  return true;
}

/** All whole numbers in a wide range that some library rule (along rows or columns) accepts in the hole. */
function acceptedValues(g, [hr, hc]) {
  const vals = g.flat().filter((v) => v !== null);
  const M = Math.max(...vals.map(Math.abs));
  const out = new Set();
  for (const orient of ['row', 'col']) {
    const lines = orient === 'row' ? g : transpose(g);
    const hi = orient === 'row' ? hr : hc;
    const pos = orient === 'row' ? hc : hr;
    const others = lines.filter((_, i) => i !== hi);
    const holeLine = lines[hi].slice();
    for (const rule of NG_RULES) {
      if (!ruleFits(rule, others)) continue;
      for (let x = -M - 20; x <= 3 * M + 40; x++) {
        holeLine[pos] = x;
        if (ruleFits(rule, [...others, holeLine])) out.add(x);
      }
    }
  }
  return [...out].sort((a, b) => a - b);
}

/** Row maker per rule id: returns rows (row oriented) for the given row count and length, or null. */
function makeRows(rng, id, R, C, lv) {
  const rows = [];
  const big = lv.max;
  for (let r = 0; r < R; r++) {
    let row;
    switch (id) {
      case 'stepk': {
        const k = lv.k;
        const lo = k > 0 ? 1 : 1 - k * (C - 1);
        const hi = k > 0 ? big - k * (C - 1) : big;
        if (hi < lo) return null;
        const s = lv.starts ? lv.starts[r] : rng.int(lo, hi);
        row = Array.from({ length: C }, (_, c) => s + k * c);
        break;
      }
      case 'add': {
        const init = Array.from({ length: C - 1 }, () => rng.int(1, Math.max(1, Math.floor(big / (C - 1)))));
        row = [...init, sum(init)];
        break;
      }
      case 'addk': {
        const init = Array.from({ length: C - 1 }, () => rng.int(1, Math.floor(big / (C - 1))));
        row = [...init, sum(init) + lv.k];
        break;
      }
      case 'sub': {
        const rest = Array.from({ length: C - 2 }, () => rng.int(1, Math.floor(big / C)));
        const last = rng.int(1, Math.floor(big / 2));
        row = [last + sum(rest), ...rest, last];
        break;
      }
      case 'mul': case 'mulk': {
        const init = Array.from({ length: C - 1 }, () => rng.int(2, lv.f));
        row = [...init, prod(init) + (id === 'mulk' ? lv.k : 0)];
        break;
      }
      case 'div': {
        const b = rng.int(2, lv.f), c = rng.int(2, lv.f);
        row = [b * c, b, c];
        break;
      }
      case 'sumconst': {
        const init = Array.from({ length: C - 1 }, () => rng.int(1, Math.floor(lv.S / C)));
        row = [...init, lv.S - sum(init)];
        break;
      }
      case 'ratiok': {
        const s = rng.int(1, lv.f);
        row = Array.from({ length: C }, (_, c) => s * lv.k ** c);
        break;
      }
      default: {
        const rule = NG_BY_ID[id];
        const init = Array.from({ length: C - 1 }, () => rng.int(lv.lo ?? 2, lv.f));
        row = [...init, 0];
        row[C - 1] = -rule.res(row);
        if (id === 'sqs' && init[1] >= init[0] * init[0]) return null;
      }
    }
    if (row.some((v) => !Number.isInteger(v) || v < 1)) return null;
    rows.push(row);
  }
  for (let r = 1; r < R; r++) if (rows[r].join() === rows[r - 1].join()) return null;
  return rows;
}

/** Plain-words rule description for number grids. */
function ngRuleText(id, orient, k, C) {
  const line = orient === 'row' ? 'row' : 'column';
  const last = orient === 'row' ? 'the last number' : 'the bottom number';
  const first = orient === 'row' ? 'the first' : 'the top';
  const second = orient === 'row' ? 'the second' : 'the next';
  const ab = `${first} two numbers`;
  switch (id) {
    case 'stepk':
      return orient === 'row'
        ? `each number is ${Math.abs(k)} ${k > 0 ? 'more' : 'less'} than the one to its left`
        : `each number is ${Math.abs(k)} ${k > 0 ? 'more' : 'less'} than the one above it`;
    case 'add': return C === 3 ? `in each ${line}, ${last} is ${ab} added together` : `in each ${line}, ${last} is the sum of the others`;
    case 'addk': return `in each ${line}, ${last} is the sum of the others plus ${k}`;
    case 'sub': return C === 3 ? `in each ${line}, ${last} is ${first} number minus ${second}` : `in each ${line}, ${last} is ${first} number minus the others`;
    case 'mul': return `in each ${line}, ${last} is ${C === 3 ? ab : 'the others'} multiplied`;
    case 'mulk': return `in each ${line}, ${last} is ${ab} multiplied, ${k > 0 ? 'plus' : 'minus'} ${Math.abs(k)}`;
    case 'div': return `in each ${line}, ${last} is ${first} number divided by ${second}`;
    case 'sumconst': return `every ${line} adds up to ${k}`;
    case 'ratiok': return `in each ${line}, each number is ${k} times the one before`;
    case 'dsum': return `in each ${line}, ${last} is double the sum of ${ab}`;
    case 'a2b': return `in each ${line}, ${last} is double ${first} number plus ${second}`;
    case 'ab2': return `in each ${line}, ${last} is ${first} number plus double ${second}`;
    case 'mula': return `in each ${line}, ${last} is ${ab} multiplied, minus ${first} number`;
    case 'mulpa': return `in each ${line}, ${last} is ${ab} multiplied, plus ${first} number`;
    case 'mulb': return `in each ${line}, ${last} is ${ab} multiplied, minus ${second} number`;
    case 'sqa': return `in each ${line}, ${last} is ${first} number times itself, plus ${second}`;
    case 'sqs': return `in each ${line}, ${last} is ${first} number times itself, minus ${second}`;
    case 'ddiff': return `in each ${line}, ${last} is double the difference of ${ab}`;
    case 'mss': return `in each ${line}, ${last} is ${ab} multiplied, minus both of them`;
    case 'mas': return `in each ${line}, ${last} is ${ab} multiplied, plus both of them`;
    case 'abmc': return `in each ${line}, ${last} is ${ab} multiplied, minus the third`;
    case 'abpc': return `in each ${line}, ${last} is ${ab} multiplied, plus the third`;
    case 'apbc': return `in each ${line}, ${last} is the sum of ${ab}, times the third`;
    case 'ambc': return `in each ${line}, ${last} is the difference of ${ab}, times the third`;
    case 'abc': return `in each ${line}, ${last} is ${ab} added, minus the third`;
    default: return '';
  }
}

/** Dice-style dot positions (unit square) for 1 to 9 dots. */
const DOTS = {
  1: [[0.5, 0.5]], 2: [[0.28, 0.28], [0.72, 0.72]], 3: [[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]],
  4: [[0.28, 0.28], [0.72, 0.28], [0.28, 0.72], [0.72, 0.72]],
  5: [[0.25, 0.25], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75], [0.75, 0.75]],
  6: [[0.28, 0.22], [0.72, 0.22], [0.28, 0.5], [0.72, 0.5], [0.28, 0.78], [0.72, 0.78]],
  7: [[0.25, 0.2], [0.75, 0.2], [0.25, 0.5], [0.5, 0.5], [0.75, 0.5], [0.25, 0.8], [0.75, 0.8]],
  8: [[0.25, 0.2], [0.5, 0.2], [0.75, 0.2], [0.3, 0.5], [0.7, 0.5], [0.25, 0.8], [0.5, 0.8], [0.75, 0.8]],
  9: [[0.22, 0.22], [0.5, 0.22], [0.78, 0.22], [0.22, 0.5], [0.5, 0.5], [0.78, 0.5], [0.22, 0.78], [0.5, 0.78], [0.78, 0.78]],
};
const dots = (n, x, y, s, color) => DOTS[n].map(([u, v]) => `<circle cx="${r1(x + u * s)}" cy="${r1(y + v * s)}" r="${r1(s * 0.085)}" fill="${col(color)}" stroke="${INK}" stroke-width="1.5"/>`).join('');

/** Number grid stem (numbers or dots), with the asked cell as "?" and other blanks empty. */
function ngStem(g, hole, useDots) {
  const R = g.length, C = g[0].length;
  const s = Math.min(useDots ? 92 : 70, Math.floor(330 / C));
  const rowColors = ['blue', 'red', 'green', 'purple'];
  let out = '';
  for (let r = 0; r < R; r++) {
    for (let c = 0; c < C; c++) {
      const x = c * s + 2, y = r * s + 2;
      if (r === hole[0] && c === hole[1]) { out += questionBox(x + 3, y + 3, s - 6, s - 6); continue; }
      out += rect(x, y, s, s, { fill: g[r][c] === null ? 'none' : CELL, stroke: LINE, sw: 1.5, rx: 4 });
      if (g[r][c] === null) continue;
      if (useDots) out += dots(g[r][c], x + 4, y + 4, s - 8, rowColors[r % 4]);
      else {
        const digits = String(g[r][c]).length;
        out += text(x + s / 2, y + s / 2 + 1, g[r][c], { size: digits >= 3 ? s * 0.36 : s * 0.44 });
      }
    }
  }
  const word = (v, r, c) => (r === hole[0] && c === hole[1] ? 'question mark' : v === null ? 'blank' : v);
  const rowsText = g.map((row, r) => row.map((v, c) => word(v, r, c)).join(', ')).join('; ');
  const label = useDots ? `A grid of boxes with dots. Dots in each row: ${rowsText}.` : `A number grid. Rows: ${rowsText}.`;
  return svg(C * s + 4, R * s + 4, out, label);
}

/** 3x3 magic square lines (rows, columns, diagonals) as cell index lists. */
const MAGIC_LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

/** Fill a 3x3 magic square by repeated "line with one gap" steps. Returns { cells, round[] } with the round each blank was found. */
function magicPropagate(cells) {
  const v = cells.slice();
  const round = v.map((x) => (x === null ? -1 : 0));
  let S = null;
  for (const L of MAGIC_LINES) if (L.every((i) => v[i] !== null)) { S = sum(L.map((i) => v[i])); break; }
  if (S === null) return { cells: v, round, S };
  for (let rd = 1; rd < 10; rd++) {
    const found = [];
    for (const L of MAGIC_LINES) {
      const gaps = L.filter((i) => v[i] === null);
      if (gaps.length === 1) found.push([gaps[0], S - sum(L.filter((i) => v[i] !== null).map((i) => v[i]))]);
    }
    if (!found.length) break;
    for (const [i, x] of found) if (v[i] === null) { v[i] = x; round[i] = rd; }
  }
  return { cells: v, round, S };
}

/** Grid size for a fixed-arity rule: four lines, each as long as the rule's arity, along the rule's direction. */
function ngShape(id, orient) {
  const len = NG_BY_ID[id].arity;
  return orient === 'row' ? { R: 4, C: len, orient } : { R: len, C: 4, orient };
}

/** Number grid level knobs. */
function ngConfig(rng, level) {
  const pick = rng.pick;
  switch (level) {
    case 1: return { R: 3, C: 3, id: 'stepk', orient: 'row', lv: { k: 1, max: 5 }, hole: [2, 2], dots: true, m: 3 };
    case 2: return { R: 3, C: 3, id: 'stepk', orient: pick(['row', 'col']), lv: { k: pick([1, -1]), max: 6 }, dots: true, m: 3 };
    case 3: return { R: 3, C: 3, id: 'stepk', orient: pick(['row', 'col']), lv: { k: pick([1, 2, 2, 3, -1, -2]), max: 20 }, m: 4 };
    case 4: {
      const id = pick(['add', 'add', 'sumconst', 'stepk']);
      return { R: 3, C: 3, id, orient: pick(['row', 'col']), lv: { k: pick([2, 3, 4, 5, 10]), max: id === 'stepk' ? 50 : 20, S: rng.int(10, 20) }, m: 4 };
    }
    case 5: {
      const id = pick(['add', 'sub', 'sub', 'addk', 'stepk', 'sumconst']);
      return { R: 3, C: 3, id, orient: pick(['row', 'col']), lv: { k: id === 'addk' ? pick([1, 2, 3]) : pick([3, 4, 5, 6, 10, -3, -5]), max: 50, S: rng.int(20, 40) }, m: 4 };
    }
    case 6: {
      const id = pick(['mul', 'mul', 'div', 'ratiok', 'sumconst', 'sub']);
      return { R: 3, C: 3, id, orient: pick(['row', 'col']), lv: { f: id === 'ratiok' ? 6 : 9, k: pick([2, 3]), max: 99, S: rng.int(30, 60) }, m: 5 };
    }
    case 7: {
      const id = pick(['add', 'abc', 'sumconst', 'stepk', 'mulk', 'addk']);
      const C = ['mulk', 'addk'].includes(id) ? 3 : 4;
      return { R: C, C, id, orient: pick(['row', 'col']), lv: { f: 9, k: id === 'mulk' ? pick([1, -1, 2]) : id === 'addk' ? pick([2, 3, 5]) : pick([4, 6, 7, 9, 11, 12, -4, -6]), max: id === 'stepk' ? 99 : 60, S: rng.int(30, 60) }, m: 5 };
    }
    case 8: {
      if (rng.chance(0.3)) return { magic: true, extra: 2, minRound: 1, m: 6, e: rng.int(6, 15) };
      const id = pick(['dsum', 'a2b', 'ab2', 'mula', 'mulpa', 'sqa', 'abmc', 'abpc']);
      return { ...ngShape(id, pick(['row', 'col'])), id, lv: { f: 9 }, m: 6 };
    }
    case 9: {
      if (rng.chance(0.3)) return { magic: true, extra: 3, minRound: 2, m: 6, e: rng.int(10, 25) };
      const id = pick(['dsum', 'a2b', 'ab2', 'mula', 'mulpa', 'mulb', 'sqa', 'ddiff', 'apbc', 'ambc', 'abmc']);
      const four = NG_BY_ID[id].arity === 4;
      return { ...ngShape(id, pick(['row', 'col'])), id, lv: { f: four ? 9 : 12 }, holeAnywhere: true, m: 6 };
    }
    default: {
      if (rng.chance(0.3)) return { magic: true, extra: 4, minRound: 2, m: 6, e: rng.int(15, 40) };
      const id = pick(['mss', 'mas', 'sqs', 'ddiff', 'sqa', 'mulb', 'apbc', 'ambc']);
      const four = NG_BY_ID[id].arity === 4;
      return { ...ngShape(id, pick(['row', 'col'])), id, lv: { f: four ? 12 : 15, lo: 3 }, holeEarly: true, m: 6 };
    }
  }
}

/** Pick distractor numbers: typical mistakes first, then near misses. */
function ngDistractors(rng, answer, mistakes, near, m, { min = 0, max = Infinity } = {}) {
  const ok = (v) => Number.isInteger(v) && v >= min && v <= max && v !== answer;
  const chosen = [];
  const take = (list, k) => {
    for (const v of rng.shuffle(list)) {
      if (chosen.length >= k) break;
      if (ok(v) && !chosen.includes(v)) chosen.push(v);
    }
  };
  take(mistakes, Math.ceil((m - 1) / 2));
  take(near, m - 1);
  take(mistakes, m - 1);
  for (let d = 3; chosen.length < m - 1 && d < 50; d++) take([answer + d, answer - d], m - 1);
  return chosen;
}

/** Magic square number grid (levels 8 to 10). */
function generateMagic(rng, cfg) {
  for (let attempt = 0; attempt < 400; attempt++) {
    const e = cfg.e;
    const u = rng.int(1, e - 1), q = rng.int(1, e - 1);
    const vals = [e + u, e - u - q, e + q, e - u + q, e, e + u - q, e - q, e + u + q, e - u];
    if (new Set(vals).size !== 9 || vals.some((v) => v < 1)) continue;
    // Random symmetry of the square (turns and flips keep it magic).
    let g = [vals.slice(0, 3), vals.slice(3, 6), vals.slice(6, 9)];
    for (let k = rng.int(0, 3); k > 0; k--) g = transpose(g).map((row) => row.reverse());
    if (rng.chance(0.5)) g = g.map((row) => row.slice().reverse());
    const full = g.flat();
    const blanks = rng.sample([...Array(9).keys()], cfg.extra + 1);
    const hole = blanks[0];
    const cells = full.map((v, i) => (blanks.includes(i) ? null : v));
    const res = magicPropagate(cells);
    if (res.cells.some((v) => v === null)) continue;
    if (res.round[hole] < cfg.minRound + (cfg.extra >= 4 ? 1 : 0)) continue;
    const answer = full[hole];
    const S = res.S;
    const mistakes = [];
    for (const L of MAGIC_LINES) {
      if (!L.includes(hole)) continue;
      const known = L.filter((i) => i !== hole && cells[i] !== null);
      if (known.length) mistakes.push(S - sum(known.map((i) => cells[i])));
    }
    blanks.slice(1).forEach((i) => mistakes.push(full[i]));
    mistakes.push(e, S - answer);
    const near = [answer + 1, answer - 1, answer + 2, answer - 2, answer + 3];
    const ds = ngDistractors(rng, answer, mistakes, near, cfg.m, { min: 1 });
    const opts = rng.shuffle([answer, ...ds]);
    const hr = Math.floor(hole / 3), hc = hole % 3;
    const grid = [0, 1, 2].map((r) => [0, 1, 2].map((c) => cells[r * 3 + c]));
    const firstLine = MAGIC_LINES.find((L) => L.every((i) => cells[i] !== null));
    const lineName = (L) => {
      const k = MAGIC_LINES.indexOf(L);
      return k < 3 ? `row ${k + 1}` : k < 6 ? `column ${k - 2}` : 'a diagonal';
    };
    const p = {
      prompt: 'Every row, column and diagonal adds up to the same total. Which number goes in the box with the question mark?',
      stem: ngStem(grid, [hr, hc], false),
      options: opts.map((v, i) => ({ html: numberOption(v), label: `Answer ${LETTERS[i]}: ${v}` })),
      answer: opts.indexOf(answer),
      hint: 'Add up a full line to get the total. Then fill a line that is missing just one number, and repeat.',
      explanation: `${cap(lineName(firstLine))} adds up to ${S}, so every line does. Filling the lines that miss one number at a time gives ${answer} in the question mark box.`,
      layout: 'row',
    };
    return withModel(p, { kind: 'magic', grid, hole: [hr, hc], options: opts, S });
  }
  throw new Error('magic square generation failed');
}

/**
 * Number grids: which number goes in the gap of a grid whose rows (or columns) follow one rule.
 * Level knobs:
 * 1: 3x3 of dots, each row counts up by one from 1, 2, 3; the last box is missing; 3 options.
 * 2: dots, rows or columns count up or down by one, any box missing.
 * 3: numbers to 20, rows or columns step by 1 to 3.
 * 4: sums (a + b = c), equal row sums, or steps of up to 10; numbers to 50.
 * 5: adds subtraction and "sum plus k"; numbers to 50.
 * 6: multiplication, division, times-k rows, equal sums; 5 options.
 * 7: 4x4 grids (a + b + c = d, a + b - c = d, equal sums, steps) or a * b + k.
 * 8-10: two-step rules on four rows (or columns) of 3 or 4 numbers (2(a + b), a * b - a, a * a + b, (a + b) * c and harder), the gap
 *   anywhere and at 10 in the first columns, or magic squares with more blanks; 6 options.
 * Every puzzle is checked against a library of rules (rows and columns): only the answer fits any of them.
 */
function generateNumberGrid(rng, level) {
  for (let attempt = 0; attempt < 400; attempt++) {
    const cfg = ngConfig(rng, level);
    if (cfg.magic) return generateMagic(rng, cfg);
    const { id, orient } = cfg;
    // Build rows along the rule's direction, then turn the grid for column rules.
    const len = orient === 'row' ? cfg.C : cfg.R;
    const cnt = orient === 'row' ? cfg.R : cfg.C;
    const arity = NG_BY_ID[id].arity;
    if (arity && len !== arity) throw new Error(`number grid rule ${id} needs lines of ${arity}, not ${len}`);
    if (id === 'sumconst') cfg.lv.S = cfg.lv.S ?? 20;
    const rows = makeRows(rng, id, cnt, len, cfg.lv);
    if (!rows) continue;
    const full = orient === 'row' ? rows : transpose(rows);
    const R = full.length, C = full[0].length;
    const maxV = level <= 2 ? (level === 1 ? 5 : 6) : level <= 3 ? 20 : level <= 5 ? 60 : 999;
    if (full.flat().some((v) => v > maxV)) continue;
    let hole = cfg.hole;
    if (!hole) {
      const hr = rng.int(0, R - 1), hcol = rng.int(0, C - 1);
      hole = [hr, hcol];
      // Levels 6 to 9: the gap sits at the end of its line most of the time; level 10 puts it earlier.
      const lineEnd = orient === 'row' ? [hr, C - 1] : [R - 1, hcol];
      if (cfg.holeEarly) {
        const early = orient === 'row' ? [hr, rng.int(0, C - 2)] : [rng.int(0, R - 2), hcol];
        hole = rng.chance(0.7) ? early : lineEnd;
      } else if (level >= 6 && !cfg.holeAnywhere && rng.chance(0.6)) hole = lineEnd;
    }
    const answer = full[hole[0]][hole[1]];
    const g = full.map((row) => row.slice());
    g[hole[0]][hole[1]] = null;
    const acc = acceptedValues(g, hole);
    if (acc.length !== 1 || acc[0] !== answer) continue;
    // Typical mistakes: values that make the gap's own line fit another rule, neighbors, and the step missed.
    const lineCells = orient === 'row' ? g[hole[0]] : g.map((row) => row[hole[1]]);
    const pos = orient === 'row' ? hole[1] : hole[0];
    const mistakes = [];
    const lineWork = lineCells.slice();
    for (let x = 0; x <= Math.max(...lineCells.filter((v) => v !== null)) * 3 + 10; x++) {
      lineWork[pos] = x;
      for (const id2 of ['add', 'sub', 'mul', 'ap', 'dsum', 'a2b', 'sqa', 'mula']) {
        const rule = NG_BY_ID[id2];
        if (rule.arity && rule.arity !== lineWork.length) continue;
        if (rule.res(lineWork) === 0) mistakes.push(x);
      }
    }
    const [hr, hc] = hole;
    [[hr - 1, hc], [hr + 1, hc], [hr, hc - 1], [hr, hc + 1]].forEach(([r, c]) => {
      if (r >= 0 && r < R && c >= 0 && c < C && g[r][c] !== null) mistakes.push(g[r][c]);
    });
    const k = cfg.lv.k ?? 1;
    const near = [answer + 1, answer - 1, answer + 2, answer - 2, answer + Math.abs(k), answer - Math.abs(k), answer + 10, answer - 10];
    const ds = ngDistractors(rng, answer, mistakes, near, cfg.m, { min: cfg.dots ? 1 : 0, max: cfg.dots ? 9 : Infinity });
    if (ds.length < cfg.m - 1) continue;
    const opts = rng.shuffle([answer, ...ds]);

    const param = NG_BY_ID[id].exact ? null : NG_BY_ID[id].res(rows[0]);
    const ruleText = ngRuleText(id, orient, param ?? k, len);
    const kid = level <= 3;
    let prompt, hint;
    if (cfg.dots) {
      prompt = level === 1 ? 'Each row counts up by one. How many dots go in the empty box?' : 'How many dots go in the empty box?';
      hint = 'Count the dots in each box. Do they go up or down?';
    } else if (kid) {
      prompt = 'Which number goes in the empty box?';
      hint = 'See how the numbers change from one box to the next.';
    } else {
      prompt = 'Every row, or every column, follows the same rule. Which number goes in the box with the question mark?';
      hint = level <= 7
        ? 'Compare the full rows, and also the full columns. Find a rule that works for all of them.'
        : 'Look at the full rows and columns. The rule may take two steps, such as multiplying and then adding.';
    }
    const p = {
      prompt,
      stem: ngStem(g, hole, cfg.dots),
      options: opts.map((v, i) => ({
        html: cfg.dots ? svg(80, 80, rect(2, 2, 76, 76, { fill: CELL, stroke: LINE, sw: 1.5, rx: 6 }) + dots(v, 6, 6, 68, 'blue'), plural(v, 'dot')) : numberOption(v),
        label: `Answer ${LETTERS[i]}: ${v}${cfg.dots ? ' dots' : ''}`,
      })),
      answer: opts.indexOf(answer),
      hint,
      explanation: `${cap(ruleText)}. So the missing number is ${answer}.`,
      layout: 'row',
    };
    return withModel(p, { kind: 'rule', grid: g, hole, ruleId: id, orient, options: opts });
  }
  throw new Error(`number_grids: could not build a level ${level} puzzle`);
}

// ---------------------------------------------------------------------------------------------
// Type 3: picture analogies (A is to B as C is to ?)
// ---------------------------------------------------------------------------------------------

const AN_ATTRS = ['shape', 'color', 'size', 'fill', 'count', 'rot', 'mirror', 'part'];
const AN_DOMAIN = {
  color: COLORS, size: ['small', 'large'], fill: ['solid', 'pale', 'outline'], count: [1, 2, 3, 4],
  rot: [0, 90, 180, 270], mirror: [false, true], part: ['none', 'dot'],
};

/** Words for one change from A to B. */
function changeWords(attr, a, b, kid) {
  switch (attr) {
    case 'size': return b.size === 'small' ? 'it gets smaller' : 'it gets bigger';
    case 'color': return `it turns ${COLOR_NAMES[b.color]}`;
    case 'fill': return b.fill === 'outline' ? 'it becomes hollow' : b.fill === 'pale' ? 'it becomes light' : 'it becomes solid';
    case 'count': {
      const d = b.count - a.count;
      if (kid) return d > 0 ? (d === 1 ? 'one more is added' : `${d} more are added`) : d === -1 ? 'one is taken away' : `${-d} are taken away`;
      return `the number goes from ${a.count} to ${b.count}`;
    }
    case 'rot': {
      const d = (b.rot - a.rot + 360) % 360;
      return d === 180 ? 'it turns upside down (a half turn)' : d === 90 ? 'it turns a quarter turn to the right' : 'it turns a quarter turn to the left';
    }
    case 'mirror': return 'it flips left to right (a mirror image)';
    case 'part': return b.part === 'dot' ? 'a dot is added' : 'the dot is taken away';
    case 'shape': return `the ${SHAPE_WORD[a.shape][0]} becomes a ${SHAPE_WORD[b.shape][0]}`;
    default: return '';
  }
}

/** Analogy level knobs: number of changes k, attributes where C differs from A d, options m, tree size t. */
function anConfig(rng, level) {
  const k = level <= 3 ? 1 : level <= 6 ? 2 : level <= 8 ? 3 : level === 9 ? rng.int(3, 4) : 4;
  const d = level <= 3 ? 1 : level <= 6 ? rng.int(1, 2) : rng.int(2, 3);
  const m = level <= 2 ? 3 : level <= 7 ? 4 : 6;
  const t = level <= 5 ? 2 : level <= 9 ? 3 : 4;
  const pool = level === 1 ? ['size', 'color', 'count', 'part']
    : level === 2 ? ['size', 'color', 'count', 'part', 'fill', 'shape']
      : ['size', 'color', 'count', 'part', 'fill', 'shape', 'rot', 'mirror'];
  return { k, d, m, t, pool };
}

/**
 * Analogies: A is to B as C is to which picture. A to B applies k changes (size, color, fill, count, turn, flip,
 * adding or removing a dot, shape); C differs from A in other features, which the answer keeps.
 * Level knobs: 1-3 one change (3 to 4 options); 4-6 two changes; 7-10 three or four changes with C differing from
 * A in 2 or 3 other features and 4 to 6 options. Wrong options come from an attribute tree (change missed, turned
 * the wrong way, feature copied from B), balanced so the answer is not the most common value of any feature.
 */
function generateAnalogy(rng, level) {
  for (let attempt = 0; attempt < 300; attempt++) {
    const { k, d, m, t, pool } = anConfig(rng, level);
    let T = rng.sample(pool, k);
    if (T.includes('shape') && (T.includes('rot') || T.includes('mirror'))) continue;
    if (level <= 6 && T.includes('rot') && T.includes('mirror')) continue;
    const chiral = T.includes('rot') || T.includes('mirror');
    const shapes = chiral ? CHIRAL_SHAPES : PLAIN_SHAPES;
    const A = {
      shape: rng.pick(shapes), color: rng.pick(COLORS), size: 'large', fill: 'solid', count: 1, rot: 0, mirror: false, part: 'none',
    };
    if (level >= 4) { A.fill = rng.pick(['solid', 'solid', 'pale', 'outline']); A.count = rng.pick([1, 1, 2]); }
    if (level >= 7) A.count = rng.int(1, 3);
    if (T.includes('size')) A.size = rng.pick(['small', 'large']);
    if (T.includes('part')) A.part = rng.pick(['none', 'none', 'dot']);
    if (T.includes('count')) A.count = level <= 3 ? rng.pick([1, 1, 2]) : rng.int(1, 3);
    const B = { ...A };
    const rotDelta = level <= 3 ? rng.pick([90, 180]) : rng.pick([90, 180, 270]);
    for (const a of T) {
      if (a === 'size') B.size = A.size === 'small' ? 'large' : 'small';
      if (a === 'color') B.color = rng.pick(COLORS.filter((c) => c !== A.color));
      if (a === 'fill') B.fill = rng.pick(AN_DOMAIN.fill.filter((f) => f !== A.fill));
      if (a === 'part') B.part = A.part === 'dot' ? 'none' : 'dot';
      if (a === 'shape') B.shape = rng.pick(PLAIN_SHAPES.filter((s) => s !== A.shape));
      if (a === 'mirror') B.mirror = !A.mirror;
      if (a === 'rot') B.rot = (A.rot + rotDelta) % 360;
      if (a === 'count') {
        const steps = level <= 6 ? [1, -1] : [1, -1, 2, -2];
        const ok = steps.map((s) => A.count + s).filter((c) => c >= 1 && c <= 4);
        B.count = rng.pick(ok);
      }
    }
    // C differs from A in d features that do not change.
    const distinctPool = ['shape', 'color', 'size', 'fill', 'count', 'part'].filter((a) => !T.includes(a));
    if (level >= 8 && chiral) distinctPool.push(...['rot', 'mirror'].filter((a) => !T.includes(a)));
    if (distinctPool.length < d) continue;
    const Dset = rng.sample(distinctPool, d);
    const C = { ...A };
    for (const a of Dset) {
      if (a === 'shape') C.shape = rng.pick(shapes.filter((s) => s !== A.shape));
      else if (a === 'count') C.count = rng.pick([1, 2, 3].filter((c) => c !== A.count));
      // A flip keeps its meaning only on figures that sit upright or upside down.
      else if (a === 'rot' && T.includes('mirror')) C.rot = 180;
      else C[a] = rng.pick(AN_DOMAIN[a].filter((v) => v !== A[a]));
    }
    const ans = { ...C };
    T.forEach((a) => { ans[a] = B[a]; });
    // Tree: alternatives per feature (a change missed or done wrong, or a feature copied from A and B).
    const altFor = (a) => {
      if (T.includes(a)) {
        if (a === 'rot' && rotDelta !== 180 && level >= 5 && rng.chance(0.5)) return (C.rot + 360 - rotDelta) % 360;
        if (a === 'count' && level >= 5 && rng.chance(0.5)) {
          const other = C.count - (B.count - A.count);
          if (other >= 1 && other <= 4 && other !== ans.count) return other;
        }
        return C[a];
      }
      return A[a];
    };
    const treeAttrs = [...rng.shuffle(T), ...rng.shuffle(Dset)].slice(0, t);
    if (treeAttrs.length < Math.min(t, 2)) continue;
    const tt = treeAttrs.length;
    const alts = treeAttrs.map(altFor);
    if (alts.some((v, i) => v === ans[treeAttrs[i]])) continue;
    const masks = pickTreeMasks(rng, tt, m);
    const optFigs = [0, ...masks].map((mask) => {
      const f = { ...ans };
      treeAttrs.forEach((a, i) => { if (mask & (1 << i)) f[a] = alts[i]; });
      return f;
    });
    const order = rng.shuffle(optFigs.map((_, i) => i));
    const opts = order.map((i) => optFigs[i]);
    const answer = order.indexOf(0);

    const box = 100;
    const fig = (f, x, y) => rect(x, y, box, box, { fill: CELL, stroke: LINE, sw: 1.5, rx: 8 }) + figureMarkup(f, x + box / 2, y + box / 2, box);
    const stem = fig(A, 2, 2) + arrow(110, 52, 146, 52, { color: SUB })
      + fig(B, 154, 2) + fig(C, 2, 122) + arrow(110, 172, 146, 172, { color: SUB }) + questionBox(154, 122, box, box);
    const show = ['size', 'fill'];
    const kid = level <= 3;
    const changes = T.map((a) => changeWords(a, A, B, kid));
    const prompt = kid
      ? 'The first picture changes into the second. Change the third picture the same way. Which picture do you get?'
      : 'The top pair shows a change. Which picture finishes the bottom pair in the same way?';
    const hint = kid
      ? 'What is different between the first two pictures?'
      : level <= 6
        ? 'Find the two things that change from the first picture to the second, then do both to the third.'
        : `List every change from the first picture to the second (there are ${k}). Do each one to the third picture and keep everything else as it is.`;
    const explanation = `From the first picture to the second, ${listWords(changes)}. Doing the same to the third picture gives ${describeFig(ans, show)}.`;
    const p = {
      prompt,
      stem: svg(256, 224, stem, `Picture A: ${describeFig(A, show)}. It becomes picture B: ${describeFig(B, show)}. Picture C: ${describeFig(C, show)}. Then a question mark.`),
      options: opts.map((f, i) => ({
        html: svg(100, 100, figureMarkup(f, 50, 50, 100), `Answer ${LETTERS[i]}: ${describeFig(f, show)}`),
        label: `Answer ${LETTERS[i]}: ${describeFig(f, show)}`,
      })),
      answer, hint, explanation, layout: 'grid',
    };
    return withModel(p, { kind: 'analogy', A, B, C, options: opts, changed: T, treeAttrs, attrs: AN_ATTRS });
  }
  throw new Error(`analogies: could not build a level ${level} puzzle`);
}

export default [
  { id: 'picture_grids', name: 'Picture grids', family: 'grids', generate: generatePictureGrid },
  { id: 'number_grids', name: 'Number grids', family: 'grids', generate: generateNumberGrid },
  { id: 'analogies', name: 'Analogies', family: 'grids', generate: generateAnalogy },
];

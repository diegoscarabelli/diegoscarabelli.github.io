// "Odd one out" family: figure classification puzzles.
// Two types share one engine:
//   odd_one_out       4 to 6 pictures; exactly one breaks the rule the others share.
//   groups_and_rules  3 example pictures share a rule; exactly one option shares it too (CogAT figure classification).
//
// Every picture is a small "figure" object drawn from one template. Each template lists the
// properties a solver could notice (shape, color, count, symmetry, ...). A puzzle is kept only
// when a check over every property proves the answer is the single right one (see oddOneCheck
// and groupCheck); otherwise it is built again with the same seed stream.

import { svg, shape, paint, col, regPoints, cells, rect, plural, INK, SUB, PAPER_LINE } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const r1 = (n) => Math.round(n * 10) / 10;

// ---------------------------------------------------------------------------
// Polyominoes (for the symmetry and turn-or-flip templates)
// ---------------------------------------------------------------------------

/** Shift cells so the smallest x and y are 0, sorted for stable keys. */
export function norm(cs) {
  const mx = Math.min(...cs.map((c) => c[0]));
  const my = Math.min(...cs.map((c) => c[1]));
  return cs.map(([x, y]) => [x - mx, y - my]).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
}
const pkey = (cs) => norm(cs).map((c) => c.join(',')).join(';');
/** Quarter turn clockwise (screen coordinates, y down). */
const turn = (cs) => norm(cs.map(([x, y]) => [-y, x]));
/** Mirror left to right. */
const flip = (cs) => norm(cs.map(([x, y]) => [-x, y]));
const turns = (cs) => {
  const out = [norm(cs)];
  for (let k = 1; k < 4; k++) out.push(turn(out[k - 1]));
  return out;
};
const orientations = (cs) => [...turns(cs), ...turns(flip(cs))];
const canon = (cs) => orientations(cs).map(pkey).sort()[0];
/** True when some line folds the piece onto itself. */
const hasMirror = (cs) => turns(flip(cs)).some((o) => pkey(o) === pkey(cs));
/** True when a quarter or half turn maps the piece onto itself. */
const hasTurnSym = (cs) => turns(cs).slice(1).some((o) => pkey(o) === pkey(cs));
const dims = (cs) => [Math.max(...cs.map((c) => c[0])) + 1, Math.max(...cs.map((c) => c[1])) + 1];

/** All free polyominoes with 4 to 6 cells that fit in a 4 by 4 box. */
function enumeratePieces() {
  let level = new Map([[pkey([[0, 0]]), [[0, 0]]]]);
  const all = [];
  for (let n = 2; n <= 6; n++) {
    const next = new Map();
    for (const poly of level.values()) {
      const have = new Set(poly.map((c) => c.join(',')));
      for (const [x, y] of poly) {
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const c = [x + dx, y + dy];
          if (have.has(c.join(','))) continue;
          const np = norm([...poly, c]);
          const k = canon(np);
          if (!next.has(k)) next.set(k, np);
        }
      }
    }
    level = next;
    if (n >= 4) for (const p of level.values()) if (Math.max(...dims(p)) <= 4) all.push(p);
  }
  return all;
}
const PIECES = enumeratePieces();
/** Pieces with a fold line. */
const SYM_PIECES = PIECES.filter((p) => hasMirror(p));
/** Pieces with no fold line and no turn symmetry: their mirror image is a different piece. */
const ASYM_PIECES = PIECES.filter((p) => !hasMirror(p) && !hasTurnSym(p));

// ---------------------------------------------------------------------------
// Shapes and words
// ---------------------------------------------------------------------------

const COLOR_POOL = ['red', 'blue', 'yellow', 'green', 'purple', 'orange'];
const KINDS = ['circle', 'square', 'triangle', 'star', 'heart', 'hexagon', 'arrow'];
/** Kinds whose turn is easy to see (for the direction rule). */
const DIR_KINDS = ['triangle', 'heart', 'arrow'];
const DIRS = ['up', 'right', 'down', 'left'];
const DIR_DEG = { up: 0, right: 90, down: 180, left: 270 };
const FILLS = ['solid', 'outline', 'pale'];
const SIZES = ['big', 'small'];
const COUNTS = [1, 2, 3, 4];
const NEST_KINDS = ['circle', 'square', 'triangle', 'star', 'hexagon'];
const POLY_KINDS = ['triangle', 'square', 'pentagon', 'hexagon'];
const SIDES = { triangle: 3, square: 4, pentagon: 5, hexagon: 6 };

const PLURAL = { circle: 'circles', square: 'squares', triangle: 'triangles', star: 'stars', heart: 'hearts', hexagon: 'hexagons', arrow: 'arrows', pentagon: 'pentagons' };
const FILL_ARE = { solid: 'are filled in', outline: 'are empty inside', pale: 'are lightly shaded' };
const FILL_IS = { solid: 'is filled in', outline: 'is empty inside', pale: 'is lightly shaded' };
const FILL_ADJ = { solid: 'filled', outline: 'empty', pale: 'light' };
const ATTR_WORD = { kind: 'shape', color: 'color', fill: 'filling', size: 'size', count: 'number of shapes', dir: 'direction' };
const ATTR_PLURAL = { kind: 'shapes', color: 'colors', fill: 'fillings', size: 'sizes', count: 'numbers of shapes', dir: 'directions' };

const article = (w) => (/^[aeiou]/.test(w) ? 'an' : 'a');
const listWords = (ws) => (ws.length <= 1 ? ws.join('') : `${ws.slice(0, -1).join(', ')} and ${ws[ws.length - 1]}`);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** A block arrow pointing up before its turn. */
function arrowShape(cx, cy, r, { color, fill, rot = 0, sw = 2 }) {
  const p = [[0, -1], [0.8, -0.05], [0.33, -0.05], [0.33, 0.95], [-0.33, 0.95], [-0.33, -0.05], [-0.8, -0.05]];
  const pts = p.map(([x, y]) => `${r1(cx + x * r)},${r1(cy + y * r)}`).join(' ');
  const tf = rot ? ` transform="rotate(${rot} ${r1(cx)} ${r1(cy)})"` : '';
  return `<polygon points="${pts}" ${paint(color, fill, sw)}${tf}/>`;
}

/** One shape of any kind this family uses, turned by rot degrees. */
function anyShape(kind, cx, cy, r, opts) {
  if (kind === 'arrow') return arrowShape(cx, cy, r, opts);
  if (kind === 'triangle' && opts.rot) {
    // Turn around the visual center so a turned triangle stays in its box.
    return `<polygon points="${regPoints(3, cx, cy + r * 0.15, r * 1.1, 0)}" ${paint(opts.color, opts.fill, opts.sw || 2)} transform="rotate(${opts.rot} ${r1(cx)} ${r1(cy + r * 0.15)})"/>`;
  }
  return shape(kind, cx, cy, r, opts);
}

// ---------------------------------------------------------------------------
// Templates: how a figure is drawn, described and what a solver can notice
// ---------------------------------------------------------------------------

const COPY_POS = {
  1: [[0, 0]],
  2: [[-1, 0], [1, 0]],
  3: [[0, -0.9], [-1, 0.8], [1, 0.8]],
  4: [[-1, -1], [1, -1], [-1, 1], [1, 1]],
};

/** Single template: 1 to 4 copies of a shape; attributes kind, color, fill, size, count, dir. */
const SINGLE = {
  id: 'single',
  W: 120,
  H: 120,
  props: {
    kind: (f) => f.kind,
    color: (f) => f.color,
    fill: (f) => f.fill,
    size: (f) => f.size,
    count: (f) => f.count,
    dir: (f) => f.dir,
  },
  draw(f, ox, oy) {
    const r = f.multi ? (f.size === 'big' ? 23 : 12) : f.size === 'big' ? 38 : 21;
    const step = 27;
    return COPY_POS[f.count]
      .map(([dx, dy]) => anyShape(f.kind, ox + 60 + dx * step, oy + 60 + dy * step, r, { color: f.color, fill: f.fill, rot: DIR_DEG[f.dir] }))
      .join('');
  },
  describe(f) {
    const many = f.count > 1;
    const base = `${many ? f.count : article(f.size)} ${f.size} ${f.color} ${FILL_ADJ[f.fill]} ${many ? PLURAL[f.kind] : f.kind}`;
    return f.dirActive ? `${base} pointing ${f.dir}` : base;
  },
};

/** Nest template: a small solid shape inside a big light shape. */
const NEST = {
  id: 'nest',
  W: 120,
  H: 120,
  props: {
    outer: (f) => f.outer,
    inner: (f) => f.inner,
    outerColor: (f) => f.oc,
    innerColor: (f) => f.ic,
    match: (f) => f.outer === f.inner,
    colorMatch: (f) => f.oc === f.ic,
  },
  draw(f, ox, oy) {
    const cy = oy + 60 + (f.outer === 'triangle' ? 8 : 0);
    return shape(f.outer, ox + 60, oy + 60, 46, { color: f.oc, fill: 'pale', sw: 2.5 }) + shape(f.inner, ox + 60, cy, 15, { color: f.ic, fill: 'solid' });
  },
  describe: (f) => `a small ${f.ic} ${f.inner} inside a big ${f.oc} ${f.outer}`,
};

/** Dot layout inside a polygon: ring plus an optional center dot. */
function dotPositions(n) {
  if (n === 1) return [[0, 0]];
  const ring = n >= 7 ? n - 1 : n;
  const pts = [];
  for (let i = 0; i < ring; i++) {
    const a = ((-90 + (360 * i) / ring) * Math.PI) / 180;
    pts.push([Math.cos(a), Math.sin(a)]);
  }
  if (n >= 7) pts.push([0, 0]);
  return pts;
}

/** Sides-and-dots template: a polygon with some dots inside. */
const POLYDOTS = {
  id: 'polydots',
  W: 120,
  H: 120,
  props: {
    sides: (f) => SIDES[f.kind],
    dots: (f) => f.dots,
    color: (f) => f.color,
    diff: (f) => f.dots - SIDES[f.kind],
    dotsEven: (f) => f.dots % 2 === 0,
  },
  draw(f, ox, oy) {
    const cx = ox + 60;
    const cy = oy + 60 + (f.kind === 'triangle' ? 8 : 0);
    const ringR = f.kind === 'triangle' ? 12 : 16;
    const dots = dotPositions(f.dots).map(([x, y]) => `<circle cx="${r1(cx + x * ringR)}" cy="${r1(cy + y * ringR)}" r="4.2" fill="${INK}"/>`).join('');
    return shape(f.kind, cx, oy + 60, 48, { color: f.color, fill: 'pale', sw: 2.5 }) + dots;
  },
  describe: (f) => `${article(f.color)} ${f.color} ${f.kind} with ${f.dots} ${f.dots === 1 ? 'dot' : 'dots'}`,
};

/** Draw a polyomino centered in a box. */
function drawPiece(cs, cx, cy, s, color) {
  const [w, h] = dims(cs);
  return cells(cs, cx - (w * s) / 2, cy - (h * s) / 2, s, color, 2);
}

/** Fold template: one block shape that may or may not have a fold line. */
const FOLD = {
  id: 'fold',
  W: 120,
  H: 120,
  props: {
    sym: (f) => hasMirror(f.cells),
    turnSym: (f) => hasTurnSym(f.cells),
    n: (f) => f.cells.length,
    color: (f) => f.color,
    piece: (f) => canon(f.cells),
  },
  draw: (f, ox, oy) => drawPiece(f.cells, ox + 60, oy + 60, 22, f.color),
  describe: (f) => `${article(f.color)} ${f.color} block shape made of ${f.cells.length} squares`,
};

/** Turn-or-flip template: two copies of a block shape; the right one is the left one turned or flipped. */
const PAIR = {
  id: 'pair',
  W: 170,
  H: 96,
  props: {
    turned: (f) => turns(f.left).some((o) => pkey(o) === pkey(f.right)),
    quarter: (f) => {
      const i = turns(f.left).findIndex((o) => pkey(o) === pkey(f.right));
      return i;
    },
    color: (f) => f.color,
    piece: (f) => canon(f.left),
    n: (f) => f.left.length,
  },
  draw: (f, ox, oy) =>
    drawPiece(f.left, ox + 42, oy + 48, 17, f.color) +
    `<line x1="${ox + 85}" y1="${oy + 14}" x2="${ox + 85}" y2="${oy + 82}" stroke="${SUB}" stroke-width="1.5" stroke-dasharray="3 4"/>` +
    drawPiece(f.right, ox + 128, oy + 48, 17, f.color),
  describe: (f) => `two ${f.color} block shapes made of ${f.left.length} squares each`,
};

/** A stable text key for what a figure looks like. */
const figKey = (tpl, f) => tpl.draw(f, 0, 0);

// ---------------------------------------------------------------------------
// Rules: each rule says which property is shared and how to build figures for a value
// ---------------------------------------------------------------------------

const POOLS = { kind: KINDS, color: COLOR_POOL, fill: FILLS, size: SIZES, count: COUNTS, dir: DIRS };
const ATTRS = Object.keys(POOLS);

/**
 * Attribute rule on the single template: the shared property is one attribute (prop), and the
 * attributes in `noise` change from picture to picture. Everything else is fixed for the puzzle.
 */
function attributeRule(rng, prop, noise) {
  const active = new Set([prop, ...noise]);
  const kinds = active.has('dir') ? DIR_KINDS : KINDS;
  const pool = (a) => (a === 'kind' ? kinds : POOLS[a]);
  const multi = active.has('count');
  const base = {
    kind: rng.pick(kinds),
    color: rng.pick(COLOR_POOL),
    fill: active.has('fill') ? rng.pick(FILLS) : 'solid',
    size: active.has('size') ? rng.pick(SIZES) : 'big',
    count: multi ? rng.int(1, 4) : 1,
    dir: active.has('dir') ? rng.pick(DIRS) : 'up',
    multi,
    dirActive: active.has('dir'),
  };
  const inVal = base[prop];
  return {
    tpl: SINGLE,
    prop,
    noise,
    inVal,
    make(rng2, value) {
      const f = { ...base };
      for (const a of noise) f[a] = rng2.pick(pool(a));
      f[prop] = value;
      return f;
    },
    otherVal: (rng2) => rng2.pick(pool(prop).filter((v) => v !== inVal)),
    hint(level, odd) {
      if (level <= 3) return odd ? `Look at the ${ATTR_WORD[prop]} of each one.` : `What is the same in the three pictures on top? Look at the ${ATTR_WORD[prop]}.`;
      const changing = cap(listWords(noise.map((a) => ATTR_PLURAL[a])));
      return `${changing} change on purpose. Look for one thing that ${odd ? 'all pictures but one' : 'all three pictures'} have in common.`;
    },
    explainOdd(odd) {
      const tail = noise.length ? ` The ${listWords(noise.map((a) => ATTR_PLURAL[a]))} do not matter.` : '';
      return `All the others ${areVal(prop, inVal)}. This one ${isVal(prop, odd[prop])}.${tail}`;
    },
    explainGroup() {
      const tail = noise.length ? ` The ${listWords(noise.map((a) => ATTR_PLURAL[a]))} do not matter.` : '';
      return `All three ${areVal(prop, inVal)}, and this is the only option that ${isVal(prop, inVal)}.${tail}`;
    },
  };
}

function areVal(prop, v) {
  switch (prop) {
    case 'kind': return `are ${PLURAL[v]}`;
    case 'fill': return FILL_ARE[v];
    case 'count': return `show ${v} ${v === 1 ? 'shape' : 'shapes'}`;
    case 'dir': return `point ${v}`;
    default: return `are ${v}`;
  }
}
function isVal(prop, v) {
  switch (prop) {
    case 'kind': return `is ${article(v)} ${v}`;
    case 'fill': return FILL_IS[v];
    case 'count': return `shows ${v} ${v === 1 ? 'shape' : 'shapes'}`;
    case 'dir': return `points ${v}`;
    default: return `is ${v}`;
  }
}

/** Nest rule: the small shape matches the big one (in kind or in color), or it never does. */
function nestRule(rng, prop, inVal, colorsVary) {
  const oc0 = rng.pick(COLOR_POOL);
  const ic0 = rng.pick(COLOR_POOL.filter((c) => c !== oc0));
  const what = prop === 'match' ? 'shape' : 'color';
  return {
    tpl: NEST,
    prop,
    inVal,
    make(r, value) {
      const outer = r.pick(NEST_KINDS);
      let inner;
      let oc = colorsVary ? r.pick(COLOR_POOL) : oc0;
      let ic = colorsVary ? r.pick(COLOR_POOL) : ic0;
      if (prop === 'match') inner = value ? outer : r.pick(NEST_KINDS.filter((k) => k !== outer));
      else {
        inner = r.pick(NEST_KINDS);
        ic = value ? oc : r.pick(COLOR_POOL.filter((c) => c !== oc));
      }
      return { outer, inner, oc, ic };
    },
    otherVal: () => !inVal,
    hint: () => (prop === 'match' ? 'Compare the small shape with the big shape around it.' : 'Compare the color of the small shape with the color of the big shape.'),
    explainOdd(f) {
      if (prop === 'match') {
        return inVal
          ? `In all the others, the small shape is the same kind as the big shape around it. Here ${article(f.inner)} ${f.inner} sits inside ${article(f.outer)} ${f.outer}.`
          : `In all the others, the small shape is a different kind from the big one. Only here do they match: ${article(f.inner)} ${f.inner} inside ${article(f.outer)} ${f.outer}.`;
      }
      return inVal
        ? `In all the others, the small shape has the same color as the big one. Here the colors differ.`
        : `In all the others, the small shape has a different color from the big one. Only here are both ${f.ic}.`;
    },
    explainGroup(f) {
      if (prop === 'match') {
        return inVal
          ? `In all three, the small shape is the same kind as the big one. Only this option does that: ${article(f.inner)} ${f.inner} inside ${article(f.outer)} ${f.outer}.`
          : `In all three, the small shape is a different kind from the big one. This is the only option where they differ.`;
      }
      return inVal
        ? `In all three, the small and big shapes have the same ${what}. This is the only option where they do.`
        : `In all three, the small and big shapes have different colors. This is the only option where they differ.`;
    },
  };
}

const DIFF_PHRASE = { 0: 'has as many dots as sides', 1: 'has one more dot than sides', '-1': 'has one fewer dot than sides' };

/** Sides-and-dots rule: dots = sides + d for every picture that follows it. */
function dotsRule(rng, d, colorsVary) {
  const c0 = rng.pick(COLOR_POOL);
  return {
    tpl: POLYDOTS,
    prop: 'diff',
    inVal: d,
    make(r, value) {
      const kinds = POLY_KINDS.filter((k) => SIDES[k] + value >= 1 && SIDES[k] + value <= 8);
      const kind = r.pick(kinds);
      return { kind, dots: SIDES[kind] + value, color: colorsVary ? r.pick(COLOR_POOL) : c0 };
    },
    otherVal: (r) => d + r.pick([-1, 1]),
    hint: () => 'Count the sides of each shape. Then count the dots inside it.',
    explainOdd: (f) => `Every other shape ${DIFF_PHRASE[d]}. This ${f.kind} has ${SIDES[f.kind]} sides and ${plural(f.dots, 'dot')}.`,
    explainGroup: (f) => `Each of the three ${DIFF_PHRASE[d]}. Only this option does too: a ${f.kind} with ${SIDES[f.kind]} sides and ${plural(f.dots, 'dot')}.`,
  };
}

/** Fold rule: the pictures have a fold line (or none of them do). */
function foldRule(rng, inVal, colorsVary) {
  const c0 = rng.pick(COLOR_POOL);
  return {
    tpl: FOLD,
    prop: 'sym',
    inVal,
    make(r, value) {
      const piece = r.pick(value ? SYM_PIECES : ASYM_PIECES);
      return { cells: r.pick(orientations(piece)), color: colorsVary ? r.pick(COLOR_POOL) : c0 };
    },
    otherVal: () => !inVal,
    hint: () => 'Imagine folding each shape along a straight line. Do the two halves land on each other?',
    explainOdd: () =>
      inVal
        ? 'Each of the others can be folded along a line so the two halves match exactly. This one cannot.'
        : 'None of the others can be folded so the two halves match. This one can.',
    explainGroup: () =>
      inVal
        ? 'Each of the three can be folded along a line so the two halves match. This is the only option that can.'
        : 'None of the three can be folded so the two halves match. This is the only option that cannot either.',
  };
}

/** Turn-or-flip rule: the right copy is the left one turned (or flipped, like a mirror image). */
function pairRule(rng, inVal, colorsVary) {
  const c0 = rng.pick(COLOR_POOL);
  return {
    tpl: PAIR,
    prop: 'turned',
    inVal,
    make(r, value) {
      const left = r.pick(orientations(r.pick(ASYM_PIECES)));
      const right = value ? turns(left)[r.int(1, 3)] : turns(flip(left))[r.int(0, 3)];
      return { left, right, color: colorsVary ? r.pick(COLOR_POOL) : c0 };
    },
    otherVal: () => !inVal,
    hint: () => 'Turn the left shape in your head until it looks like the right one. Is turning enough, or do you need to flip it over?',
    explainOdd: () =>
      inVal
        ? 'In all the others, the right shape is the left shape turned. Here it is flipped over like a mirror image, so no turn makes them match.'
        : 'In all the others, the right shape is a flipped (mirror) copy of the left one. Here it is only turned.',
    explainGroup: () =>
      inVal
        ? 'In all three, the right shape is the left shape turned. This is the only option like that; the others are flipped like a mirror image.'
        : 'In all three, the right shape is a flipped (mirror) copy of the left one. This is the only option like that; the others are just turned.',
  };
}

/**
 * Pick a rule for a level.
 * 1: shape only, nothing else changes. 2: shape or color, one other attribute changes.
 * 3: shape, color, filling or size, two attributes change. 4-6: any attribute (count, direction too),
 * 2 to 4 attributes change. 7: relations (small shape matches big shape; dots equal sides),
 * colors fixed. 8: adds fold lines and turn-or-flip pairs, colors change. 9-10: adds the
 * reversed forms (the rule is "never matches", dots = sides plus or minus one).
 */
function pickRule(rng, level) {
  if (level <= 6) {
    const cfg = {
      1: [['kind'], 0],
      2: [['kind', 'color'], 1],
      3: [['kind', 'color', 'fill', 'size'], 2],
      4: [['kind', 'color', 'fill', 'size', 'count', 'dir'], 2],
      5: [['color', 'fill', 'size', 'count', 'dir'], 3],
      6: [['fill', 'size', 'count', 'dir'], 4],
    }[level];
    const prop = rng.pick(cfg[0]);
    const others = level === 2 ? ['kind', 'color'].filter((a) => a !== prop) : level === 3 ? ['kind', 'color', 'fill'].filter((a) => a !== prop) : ATTRS.filter((a) => a !== prop);
    return attributeRule(rng, prop, rng.sample(others, cfg[1]));
  }
  const vary = level >= 8;
  const kinds = level === 7 ? ['nest', 'dots'] : ['nest', 'nestColor', 'dots', 'fold', 'pair'];
  const k = rng.pick(kinds);
  const flipIn = level >= 9 && rng.chance(0.4);
  switch (k) {
    case 'nest': return nestRule(rng, 'match', !flipIn, vary);
    case 'nestColor': return nestRule(rng, 'colorMatch', !flipIn, true);
    case 'dots': return dotsRule(rng, level >= 9 ? rng.pick([0, 1, -1]) : 0, vary);
    case 'fold': return foldRule(rng, !flipIn, vary);
    default: return pairRule(rng, !flipIn, vary);
  }
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

/** For each property, the index of the one figure that differs from all the others (which agree), or -1. */
export function singledOut(props, figs) {
  const out = {};
  for (const [name, fn] of Object.entries(props)) {
    const vals = figs.map((f) => JSON.stringify(fn(f)));
    out[name] = -1;
    for (let i = 0; i < vals.length; i++) {
      const rest = vals.filter((_, j) => j !== i);
      if (rest.every((v) => v === rest[0]) && vals[i] !== rest[0]) out[name] = i;
    }
  }
  return out;
}

/** Properties on which every figure in the list agrees, with the shared value. */
export function shared(props, figs) {
  const out = {};
  for (const [name, fn] of Object.entries(props)) {
    const vals = figs.map((f) => JSON.stringify(fn(f)));
    if (vals.every((v) => v === vals[0])) out[name] = vals[0];
  }
  return out;
}

const distinct = (keys) => new Set(keys).size === keys.length;

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

// The picture number in the drawing's own label keeps identical pictures apart (the app adds the letter to the button).
function optionSvg(tpl, f, i) {
  return svg(tpl.W, tpl.H, tpl.draw(f, 0, 0), `Picture ${i + 1}: ${tpl.describe(f)}`);
}

/**
 * Build an odd-one-out puzzle and the figures behind it.
 * Pictures: 4 at levels 1-3 and 7, 5 at levels 4-5 and 8-9, 6 at levels 6 and 10.
 * Kept only when the rule property singles out the answer and no property singles out any other picture;
 * from level 2 no other property may single out anything at all.
 */
export function buildOddOne(rng, level) {
  const n = { 1: 4, 2: 4, 3: 4, 4: 5, 5: 5, 6: 6, 7: 4, 8: 5, 9: 5, 10: 6 }[level];
  for (let round = 0; round < 50; round++) {
    const rule = pickRule(rng, level);
    const { tpl } = rule;
    for (let attempt = 0; attempt < 60; attempt++) {
      const pos = rng.int(0, n - 1);
      const odd = rule.make(rng, rule.otherVal(rng));
      const figs = [];
      for (let i = 0; i < n; i++) figs.push(i === pos ? odd : rule.make(rng, rule.inVal));
      if (level >= 2 && !distinct(figs.map((f) => figKey(tpl, f)))) continue;
      if (level === 1 && new Set(figs.map((f) => figKey(tpl, f))).size !== 2) continue;
      const so = singledOut(tpl.props, figs);
      if (so[rule.prop] !== pos) continue;
      const ok = Object.entries(so).every(([name, i]) => i === -1 || (i === pos && (level === 1 || name === rule.prop)));
      if (!ok) continue;
      const puzzle = {
        prompt: level <= 3 ? 'Which one is different?' : level <= 6 ? 'Which picture does not belong with the others?' : 'All pictures but one follow the same rule. Which picture breaks it?',
        stem: '',
        options: figs.map((f, i) => ({ html: optionSvg(tpl, f, i), label: tpl.describe(f) })),
        answer: pos,
        hint: rule.hint(level, true),
        explanation: rule.explainOdd(odd),
        layout: 'grid',
      };
      return { puzzle, figs, rule, template: tpl.id };
    }
  }
  throw new Error(`odd_one_out: could not build a level ${level} puzzle`);
}

/**
 * Build a groups-and-rules puzzle: 3 examples and 3 to 5 options.
 * Options: 3 at levels 1-3, 4 at levels 4-8, 5 at levels 9-10.
 * Kept only when the answer shares every property the examples share and every wrong option breaks the rule.
 * From level 2 the examples may share no property besides the rule, unless every option shares it too (fixed context).
 */
export function buildGroup(rng, level) {
  const k = level <= 3 ? 3 : level <= 8 ? 4 : 5;
  for (let round = 0; round < 50; round++) {
    const rule = pickRule(rng, level);
    const { tpl } = rule;
    for (let attempt = 0; attempt < 60; attempt++) {
      const examples = [0, 1, 2].map(() => rule.make(rng, rule.inVal));
      if (level >= 2 && !distinct(examples.map((f) => figKey(tpl, f)))) continue;
      const answerFig = rule.make(rng, rule.inVal);
      const opts = [answerFig];
      for (let i = 1; i < k; i++) opts.push(rule.make(rng, rule.otherVal(rng)));
      if (!distinct(opts.map((f) => figKey(tpl, f)))) continue;
      const common = shared(tpl.props, examples);
      const val = (name, f) => JSON.stringify(tpl.props[name](f));
      if (!Object.entries(common).every(([name, v]) => val(name, answerFig) === v)) continue;
      if (!opts.slice(1).every((f) => val(rule.prop, f) !== common[rule.prop])) continue;
      if (level >= 2) {
        const all = [...examples, ...opts];
        const extra = Object.entries(common).some(([name, v]) => name !== rule.prop && !all.every((f) => val(name, f) === v));
        if (extra) continue;
      }
      const order = rng.shuffle(opts.map((_, i) => i));
      const options = order.map((oi) => opts[oi]);
      const answer = order.indexOf(0);
      const gap = 14;
      const stemW = tpl.W * 3 + gap * 2;
      const stemBody = examples
        .map((f, i) => rect(i * (tpl.W + gap) + 1, 1, tpl.W - 2, tpl.H - 2, { stroke: PAPER_LINE, sw: 2, rx: 10 }) + tpl.draw(f, i * (tpl.W + gap), 0))
        .join('');
      const puzzle = {
        prompt: level <= 3 ? 'These three go together. Which one goes with them?' : 'The three pictures on top follow the same rule. Which option follows it too?',
        stem: svg(stemW, tpl.H, stemBody, `Three pictures that go together: ${examples.map((f) => tpl.describe(f)).join('; ')}`),
        options: options.map((f, i) => ({ html: optionSvg(tpl, f, i), label: tpl.describe(f) })),
        answer,
        hint: rule.hint(level, false),
        explanation: rule.explainGroup(answerFig),
        layout: 'grid',
      };
      return { puzzle, examples, figs: options, rule, template: tpl.id };
    }
  }
  throw new Error(`groups_and_rules: could not build a level ${level} puzzle`);
}

export default withHiddenModels([
  {
    id: 'odd_one_out',
    name: 'Odd one out',
    family: 'oddone',
    /**
     * 4 to 6 pictures, one breaks the shared rule.
     * Levels 1-3: one plain attribute (shape, color, filling, size), 0 to 2 other attributes change.
     * Levels 4-6: count and direction join; 2 to 4 attributes change to hide the rule; 5 to 6 pictures.
     * Levels 7-10: relations (inner shape matches outer, dots equal sides, fold line, turned or flipped),
     * reversed forms at 9-10, 6 pictures at 10.
     */
    generate: (rng, level) => buildOddOne(rng, level).puzzle,
  },
  {
    id: 'groups_and_rules',
    name: 'Groups and rules',
    family: 'oddone',
    /**
     * Three example pictures share a rule; pick the option that shares it (CogAT figure classification).
     * Same rule ladder as odd_one_out. Options: 3 at levels 1-3, 4 at 4-8, 5 at 9-10.
     */
    generate: (rng, level) => buildGroup(rng, level).puzzle,
  },
]);

// Exposed for tests.
export const _internal = { PIECES, SYM_PIECES, ASYM_PIECES, SIDES, TEMPLATES: { single: SINGLE, nest: NEST, polydots: POLYDOTS, fold: FOLD, pair: PAIR }, col };

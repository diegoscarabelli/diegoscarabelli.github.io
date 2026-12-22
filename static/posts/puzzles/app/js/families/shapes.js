// Shapes in space: turned shapes, mirror images, paper folding, cube nets, shadows and two pieces.
// Every generator keeps a small model of its picture (cells, holes, faces, parts) and builds each wrong
// option from a typical mistake. Each puzzle also carries `meta` (the model behind the stem and every
// option) so the tests can prove, with their own solver, that exactly one option is right.
import { svg, col, paint, regPoints, starPoints, text, COLORS, INK, SUB, PAPER, PAPER_LINE, HOLE, ACCENT } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const FAMILY = 'shapes';
const LETTERS = 'ABCDEF';
const r1 = (n) => Math.round(n * 10) / 10;
const byLevel = (arr, level) => arr[Math.min(arr.length, Math.max(1, level)) - 1];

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
    options: opts.map((o, i) => ({ html: o.html, label: String(o.desc) })),
    answer,
    hint,
    explanation: explain(LETTERS[answer]),
    layout,
    meta: { ...meta, options: opts.map((o) => o.meta) },
  };
}

/** Pick up to k items from a list of candidates in priority groups, skipping ones `same` says repeat. */
function pickDistinct(rng, groups, k, accepted, same) {
  const out = [];
  for (const group of groups) {
    for (const c of rng.shuffle(group)) {
      if (out.length >= k) return out;
      if (!c) continue;
      if ([...accepted, ...out].some((o) => same(o, c))) continue;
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

// ---------------------------------------------------------------------------------------------
// Polyomino helpers. A cell is [x, y] or [x, y, color]; y grows downward (screen coordinates).

const N4 = [[1, 0], [-1, 0], [0, 1], [0, -1]];

function norm(cs) {
  let mx = Infinity, my = Infinity;
  for (const c of cs) { if (c[0] < mx) mx = c[0]; if (c[1] < my) my = c[1]; }
  return cs.map((c) => { const d = c.slice(); d[0] -= mx; d[1] -= my; return d; }).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
}
const keyOf = (cs) => norm(cs).map((c) => c.join(',')).join(';');
/** Quarter turn clockwise on screen. */
const rot = (cs) => cs.map(([x, y, ...r]) => [-y, x, ...r]);
const rotN = (cs, n) => { let o = cs; for (let i = 0; i < ((n % 4) + 4) % 4; i++) o = rot(o); return norm(o); };
/** Mirror left and right. */
const flipX = (cs) => cs.map(([x, y, ...r]) => [-x, y, ...r]);
/** Mirror top and bottom. */
const flipY = (cs) => cs.map(([x, y, ...r]) => [x, -y, ...r]);
const rotKeys = (cs) => new Set([0, 1, 2, 3].map((n) => keyOf(rotN(cs, n))));
const allKeys = (cs) => new Set([...rotKeys(cs), ...rotKeys(flipX(cs))]);
const freeKey = (cs) => [...allKeys(cs)].sort()[0];
const isChiral = (cs) => !rotKeys(cs).has(keyOf(flipX(cs)));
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
      const next = [...cs, [x + dx, y + dy]];
      const [w, h] = bbox(next);
      if (w > maxW || h > maxH) continue;
      cs.push([x + dx, y + dy]);
    }
    if (cs.length === n) return norm(cs);
  }
  throw new Error('randomPoly failed');
}

/** The same cells with one cell taken off and put back somewhere else (still connected, a new shape). */
function moveOneCell(rng, cs, maxDim = 5) {
  const base = norm(cs);
  const fk = freeKey(base.map((c) => c.slice(0, 2)));
  for (let t = 0; t < 40; t++) {
    const i = rng.int(0, base.length - 1);
    const rest = base.filter((_, j) => j !== i);
    if (!connected(rest)) continue;
    const spots = [];
    for (const [x, y] of rest) {
      for (const [dx, dy] of N4) {
        const nx = x + dx, ny = y + dy;
        if (has(rest, nx, ny) || (nx === base[i][0] && ny === base[i][1])) continue;
        if (!spots.some((s) => s[0] === nx && s[1] === ny)) spots.push([nx, ny]);
      }
    }
    const [nx, ny] = rng.pick(spots);
    const out = norm([...rest, [nx, ny, ...base[i].slice(2)]]);
    const [w, h] = bbox(out);
    if (w > maxDim || h > maxDim) continue;
    if (freeKey(out.map((c) => c.slice(0, 2))) === fk) continue;
    return out;
  }
  return null;
}

/** Largest cell size so every shape in `list` fits a w x h box. */
function fitCell(list, w, h, maxS, pad = 8) {
  let s = maxS;
  for (const cs of list) {
    const [bw, bh] = bbox(cs);
    s = Math.min(s, (w - 2 * pad) / bw, (h - 2 * pad) / bh);
  }
  return Math.floor(s);
}

/** Cells drawn as squares; cell[2] is the color name (default `color`). */
function polyMarkup(cs, ox, oy, s, color = 'blue', sw = 2) {
  return norm(cs).map(([x, y, c]) => `<rect x="${r1(ox + x * s)}" y="${r1(oy + y * s)}" width="${r1(s)}" height="${r1(s)}" rx="2" fill="${col(c || color)}" stroke="${INK}" stroke-width="${sw}"/>`).join('');
}

/** A shape centered in a w x h box. */
function polySvg(cs, w, h, s, label, color) {
  const [bw, bh] = bbox(cs);
  return svg(w, h, polyMarkup(cs, (w - bw * s) / 2, (h - bh * s) / 2, s, color), label);
}

const TURN_WORDS = ['', 'a quarter turn clockwise', 'a half turn', 'a quarter turn counterclockwise'];

// ---------------------------------------------------------------------------------------------
// 1. Turned shapes

/**
 * Turned shapes: which option is the stem shape, only turned (never flipped)?
 * Level knobs: cells 4 (L1-2) up to 9 (L10); options 3 (L1-2), 4 (L3-4), 5 (L5-7), 6 (L8-10).
 * L1-3 wrong options: the mirror image and clearly different shapes. L4+: mirror images turned and
 * shapes with one cell moved. L8-10: two-color cells, where colors turn with the shape, plus a
 * "colors in the wrong place" option. The shape is always chiral, so a mirror image is never a turn.
 */
/** How a wrong turned-shape option differs from the shape, in the explanation's words. */
const WHY_WORDS = [
  ['mirror', 'are mirror images'],
  ['moved', 'have a moved cell'],
  ['different', 'are a different shape'],
  ['colors', 'have colors in the wrong place'],
];

function genTurned(rng, level) {
  const n = byLevel([4, 4, 5, 5, 6, 6, 7, 7, 8, 9], level);
  const k = byLevel([3, 3, 4, 4, 5, 5, 5, 6, 6, 6], level);
  const twoColor = level >= 8;
  const maxDim = n <= 5 ? 3 : 4;
  let base;
  do base = randomPoly(rng, n, maxDim); while (!isChiral(base));
  const main = rng.pick(COLORS);
  if (twoColor) {
    const second = rng.pick(COLORS.filter((c) => c !== main));
    const marked = new Set(rng.sample(base.map((_, i) => i), level === 8 ? 2 : 3));
    base = base.map((c, i) => [c[0], c[1], marked.has(i) ? second : main]);
  } else base = base.map((c) => [c[0], c[1], main]);

  const target = rotKeys(base);
  const turned = (cs) => rotN(cs, rng.int(0, 3));
  let answerTurn;
  let answer;
  for (const t of rng.shuffle([1, 2, 3])) {
    answer = rotN(base, t);
    answerTurn = t;
    if (keyOf(answer) !== keyOf(base)) break;
  }

  const mirror = [];
  for (let i = 0; i < 4; i++) mirror.push({ cs: turned(flipX(base)), why: 'mirror' });
  const moved = [];
  for (let i = 0; i < 8; i++) { const m = moveOneCell(rng, base, maxDim + 1); if (m) moved.push({ cs: turned(m), why: 'moved' }); }
  const different = [];
  for (let i = 0; i < 6; i++) {
    const d = randomPoly(rng, n + rng.pick([-1, 0, 1]), maxDim).map((c) => [c[0], c[1], main]);
    if (freeKey(d.map((c) => c.slice(0, 2))) !== freeKey(base.map((c) => c.slice(0, 2)))) different.push({ cs: turned(d), why: 'different' });
  }
  const recolor = [];
  if (twoColor) {
    for (let i = 0; i < 6; i++) {
      const a = rng.int(0, n - 1), b = rng.int(0, n - 1);
      if (base[a][2] === base[b][2]) continue;
      const r = base.map((c, j) => (j === a ? [c[0], c[1], base[b][2]] : j === b ? [c[0], c[1], base[a][2]] : c));
      recolor.push({ cs: turned(r), why: 'colors' });
    }
  }
  const groups = level <= 3 ? [mirror.slice(0, 1), different, moved] : twoColor ? [mirror.slice(0, 1), recolor.slice(0, 1), moved, mirror, recolor] : [mirror.slice(0, 1), moved, mirror];
  const valid = (c) => !target.has(keyOf(c.cs));
  const sameRot = (a, b) => rotKeys(a.cs).has(keyOf(b.cs));
  const wrong = pickDistinct(rng, groups.map((g) => g.filter(valid)), k - 1, [{ cs: answer }], sameRot);

  const all = [answer, ...wrong.map((w) => w.cs)];
  const sStem = fitCell([base], 170, 150, 34);
  const s = fitCell(all, 120, 120, 26);
  const stem = polySvg(base, 170, 150, sStem, 'The shape to turn');
  const items = [
    { html: polySvg(answer, 120, 120, s, 'a shape'), desc: 'a shape', correct: true, meta: { cells: answer } },
    ...wrong.map((w) => ({ html: polySvg(w.cs, 120, 120, s, 'a shape'), desc: 'a shape', correct: false, meta: { cells: w.cs, why: w.why } })),
  ];
  const kid = level <= 3;
  return finish(rng, {
    prompt: kid ? 'Turn the shape. Which one matches?' : twoColor ? 'Which option is the same shape, only turned? The colors turn with it.' : 'Which option is the same shape, only turned (not flipped)?',
    stem,
    items,
    hint: kid ? 'Pretend to turn the shape with your hand. You cannot flip it over.' : 'Pick one special corner or cell and follow it as you turn. A mirror image never matches by turning.',
    explain: (L) => `Option ${L} is the shape turned ${TURN_WORDS[answerTurn]}. The other options ${listOr(WHY_WORDS.filter(([why]) => wrong.some((w) => w.why === why)).map(([, words]) => words))}.`,
    meta: { stem: base },
  });
}

// ---------------------------------------------------------------------------------------------
// 2. Mirror images

const MIRROR_TF = {
  v: (cs) => flipX(cs),
  h: (cs) => flipY(cs),
};

/** A mirror drawn as a line with short hatch marks on its back side. */
function mirrorMark(x1, y1, x2, y2, back) {
  const out = [`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${ACCENT}" stroke-width="4" stroke-linecap="round"/>`];
  const len = Math.hypot(x2 - x1, y2 - y1), steps = Math.floor(len / 12);
  for (let i = 0; i <= steps; i++) {
    const t = i / steps, x = x1 + (x2 - x1) * t, y = y1 + (y2 - y1) * t;
    out.push(`<line x1="${r1(x)}" y1="${r1(y)}" x2="${r1(x + back[0] * 7 + back[1] * 5)}" y2="${r1(y + back[1] * 7 + back[0] * 5)}" stroke="${ACCENT}" stroke-width="1.5"/>`);
  }
  return out.join('');
}

/** A circular arrow showing a quarter turn (cw = clockwise). */
function turnIcon(cx, cy, r, cw) {
  const a0 = cw ? -150 : -30, a1 = cw ? 60 : 240;
  const p = (a) => [cx + r * Math.cos((a * Math.PI) / 180), cy + r * Math.sin((a * Math.PI) / 180)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1);
  const [hx, hy] = p(a1 + (cw ? -1 : 1) * 1);
  const ang = Math.atan2(y1 - hy, x1 - hx);
  const h = 9;
  const head = [[x1 + h * Math.cos(ang), y1 + h * Math.sin(ang)], [x1 + (h / 1.6) * Math.cos(ang + 2.2), y1 + (h / 1.6) * Math.sin(ang + 2.2)], [x1 + (h / 1.6) * Math.cos(ang - 2.2), y1 + (h / 1.6) * Math.sin(ang - 2.2)]];
  return `<path d="M${r1(x0)} ${r1(y0)} A${r} ${r} 0 1 ${cw ? 1 : 0} ${r1(x1)} ${r1(y1)}" fill="none" stroke="${ACCENT}" stroke-width="3"/><polygon points="${head.map((q) => q.map(r1).join(',')).join(' ')}" fill="${ACCENT}"/>`;
}

/**
 * Mirror images: how does the shape look in the mirror?
 * Level knobs: cells 4 (L1) to 9 (L10); colors 1 (L1-2), 2 (L3-6), 3 (L7-10); options 3 (L1-2),
 * 4 (L3-5), 5 (L6-8), 6 (L9-10). Mirror: vertical line (L1-4), vertical or horizontal (L5-6),
 * a mirror followed by a quarter turn (L7-10). Wrong options: the unflipped shape, the shape turned
 * instead of flipped, flipped the wrong way, turned the wrong way, and one cell moved or recolored.
 * The shape has no symmetry at all, so all eight flips and turns look different.
 */
function genMirror(rng, level) {
  const n = byLevel([4, 5, 5, 6, 6, 7, 7, 8, 8, 9], level);
  const ncol = byLevel([1, 1, 2, 2, 2, 2, 3, 3, 3, 3], level);
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 6, 6], level);
  const axis = level <= 4 ? 'v' : rng.pick(['v', 'h']);
  const turn = level >= 7 ? rng.pick([1, 3]) : 0;
  const maxDim = n <= 5 ? 3 : 4;
  const palette = rng.sample(COLORS, ncol);
  let base;
  for (;;) {
    base = randomPoly(rng, n, maxDim).map((c) => [c[0], c[1], rng.pick(palette)]);
    if (ncol > 1 && new Set(base.map((c) => c[2])).size < ncol) continue;
    if (allKeys(base).size === 8) break;
  }
  const flip = MIRROR_TF[axis];
  const other = MIRROR_TF[axis === 'v' ? 'h' : 'v'];
  const answer = rotN(flip(base), turn);
  const cands = {
    unflipped: [{ cs: rotN(base, turn), why: 'not flipped' }],
    wrongFlip: [{ cs: rotN(other(base), turn), why: 'flipped the wrong way' }],
    turned: [{ cs: rotN(base, 2), why: 'turned instead of flipped' }, ...(turn ? [{ cs: rotN(base, 4 - turn), why: 'turned only' }] : [])],
    wrongTurn: turn ? [{ cs: rotN(flip(base), 4 - turn), why: 'turned the wrong way' }, { cs: norm(flip(base)), why: 'not turned' }] : [],
    nearMiss: [],
  };
  for (let i = 0; i < 6; i++) {
    if (ncol > 1 && rng.chance(0.5)) {
      const j = rng.int(0, n - 1);
      const c = rng.pick(palette.filter((p) => p !== answer[j][2]));
      cands.nearMiss.push({ cs: answer.map((x, m) => (m === j ? [x[0], x[1], c] : x)), why: 'one cell changed' });
    } else {
      const m = moveOneCell(rng, answer, maxDim + 1);
      if (m) cands.nearMiss.push({ cs: m, why: 'one cell moved' });
    }
  }
  const groups = level <= 2 ? [cands.unflipped, cands.wrongFlip, cands.turned] : turn ? [cands.wrongTurn, cands.unflipped, cands.wrongFlip, cands.nearMiss, cands.turned] : [cands.unflipped, cands.wrongFlip, cands.turned, cands.nearMiss];
  const ak = keyOf(answer);
  const wrong = pickDistinct(rng, groups.map((g) => g.filter((c) => keyOf(c.cs) !== ak)), k - 1, [{ cs: answer }], (a, b) => keyOf(a.cs) === keyOf(b.cs));

  const all = [answer, ...wrong.map((w) => w.cs)];
  const s = fitCell(all, 120, 120, 26);
  const sStem = fitCell([base], 130, 130, 30, 0);
  const [bw, bh] = bbox(base);
  const sw = bw * sStem, sh = bh * sStem;
  let stem;
  if (axis === 'v') {
    const mx = 14 + sw + 16, W = mx + (turn ? 90 : 24), H = Math.max(120, sh + 28);
    stem = polyMarkup(base, 14, (H - sh) / 2, sStem) + mirrorMark(mx, 8, mx, H - 8, [1, 0]);
    if (turn) stem += turnIcon(mx + 50, H / 2, 22, turn === 1);
    stem = svg(W, H, stem, 'A shape next to a mirror');
  } else {
    const my = 14 + sh + 16, W = Math.max(150, sw + 28) + (turn ? 70 : 0), H = my + 24;
    const bodyW = Math.max(150, sw + 28);
    stem = polyMarkup(base, (bodyW - sw) / 2, 14, sStem) + mirrorMark(8, my, bodyW - 8, my, [0, 1]);
    if (turn) stem += turnIcon(bodyW + 34, my / 2, 22, turn === 1);
    stem = svg(W, H, stem, 'A shape above a mirror');
  }
  const items = [
    { html: polySvg(answer, 120, 120, s, 'a shape'), desc: 'a shape', correct: true, meta: { cells: answer } },
    ...wrong.map((w) => ({ html: polySvg(w.cs, 120, 120, s, 'a shape'), desc: 'a shape', correct: false, meta: { cells: w.cs, why: w.why } })),
  ];
  const kid = level <= 3;
  const where = axis === 'v' ? 'Left and right swap' : 'Top and bottom swap';
  const turnText = turn === 1 ? 'clockwise' : 'counterclockwise';
  return finish(rng, {
    prompt: kid ? 'What does the shape look like in the mirror?' : turn ? `Flip the shape in the mirror, then turn it a quarter turn ${turnText}. Which option do you get?` : 'Which option shows the shape in the mirror?',
    stem,
    items,
    hint: turn ? `First flip: ${where.toLowerCase()} in the mirror. Then turn the flipped shape ${turnText}.` : kid ? `${where} in a mirror. Look at the cell closest to the mirror.` : `${where}. Cells near the mirror stay near the mirror.`,
    explain: (L) => `Option ${L} is right. ${where} in the mirror${turn ? `, and then the picture turns a quarter turn ${turnText}` : ''}. The other options are not flipped, flipped the wrong way, turned, or have one cell changed.`,
    meta: { stem: base, axis, turn },
  });
}

// ---------------------------------------------------------------------------------------------
// 3. Paper folding. The sheet is a 6 x 6 grid of hole spots; u, v in [0, 6] are sheet coordinates.

const G = 6;
const FOLD_F = { V: (u, v) => u - 3, H: (u, v) => v - 3, D: (u, v) => u - v, A: (u, v) => u + v - 6 };
const FOLD_REFLECT = { V: (u, v) => [6 - u, v], H: (u, v) => [u, 6 - v], D: (u, v) => [v, u], A: (u, v) => [6 - v, 6 - u] };
const cellReflect = (axis, [x, y]) => {
  const [u, v] = FOLD_REFLECT[axis](x + 0.5, y + 0.5);
  return [Math.round(u - 0.5), Math.round(v - 0.5)];
};
/** The wrong "copy, do not mirror" move: slide across for straight folds, half turn for diagonal ones. */
const cellCopy = (fold, [x, y]) => {
  if (fold.axis === 'V') return [x + (x >= 3 ? -3 : 3), y];
  if (fold.axis === 'H') return [x, y + (y >= 3 ? -3 : 3)];
  return [5 - x, 5 - y];
};
const OTHER_AXIS = { V: 'H', H: 'V', D: 'A', A: 'D' };
const holeKey = (hs) => hs.map((h) => h.join(',')).sort().join(';');
const uniqHoles = (hs) => { const m = new Map(hs.map((h) => [h.join(','), h])); return [...m.values()]; };

/** Unfold: for each fold from last to first, every hole gets its mirror twin. `maps` can replace a fold's move. */
function unfold(holes, folds, maps = []) {
  let hs = holes.slice();
  for (let i = folds.length - 1; i >= 0; i--) {
    const f = maps[i] || ((h) => cellReflect(folds[i].axis, h));
    hs = uniqHoles([...hs, ...hs.map(f)]);
  }
  return hs;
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
const keepF = (fold) => (u, v) => fold.s * FOLD_F[fold.axis](u, v);
const centroid = (poly) => [poly.reduce((a, p) => a + p[0], 0) / poly.length, poly.reduce((a, p) => a + p[1], 0) / poly.length];

function curvedArrow(p0, p1, bend, color = ACCENT) {
  const mx = (p0[0] + p1[0]) / 2, my = (p0[1] + p1[1]) / 2;
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], len = Math.hypot(dx, dy) || 1;
  const c = [mx - (dy / len) * bend * len, my + (dx / len) * bend * len];
  const a = Math.atan2(p1[1] - c[1], p1[0] - c[0]), h = 10;
  const head = [p1, [p1[0] - h * Math.cos(a - 0.45), p1[1] - h * Math.sin(a - 0.45)], [p1[0] - h * Math.cos(a + 0.45), p1[1] - h * Math.sin(a + 0.45)]];
  const end = [p1[0] - h * 0.7 * Math.cos(a), p1[1] - h * 0.7 * Math.sin(a)];
  return `<path d="M${r1(p0[0])} ${r1(p0[1])} Q${r1(c[0])} ${r1(c[1])} ${r1(end[0])} ${r1(end[1])}" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round"/><polygon points="${head.map((q) => q.map(r1).join(',')).join(' ')}" fill="${color}"/>`;
}

const polyPts = (poly, ox, oy, sc) => poly.map(([u, v]) => `${r1(ox + u * sc)},${r1(oy + v * sc)}`).join(' ');
const SQUARE = [[0, 0], [6, 0], [6, 6], [0, 6]];

/** The stem: one panel per fold (fold line dashed, curved arrow), then the folded sheet with the holes. */
function foldStem(folds, holes) {
  const P = folds.length === 1 ? 112 : 92;
  const gap = 34;
  const W = (folds.length + 1) * P + folds.length * gap + 16;
  const H = P + 16;
  const sc = P / G;
  const parts = [];
  let region = SQUARE;
  folds.forEach((fold, i) => {
    const ox = 8 + i * (P + gap), oy = 8;
    if (i > 0) parts.push(`<polygon points="${polyPts(SQUARE, ox, oy, sc)}" fill="none" stroke="${SUB}" stroke-width="1.5" stroke-dasharray="5 4"/>`);
    parts.push(`<polygon points="${polyPts(region, ox, oy, sc)}" fill="${PAPER}" stroke="${PAPER_LINE}" stroke-width="2.5"/>`);
    const kept = clipPoly(region, keepF(fold));
    const moving = clipPoly(region, (u, v) => -keepF(fold)(u, v));
    const onLine = kept.filter(([u, v]) => Math.abs(FOLD_F[fold.axis](u, v)) < 1e-6);
    if (onLine.length >= 2) {
      const [a, b] = [onLine[0], onLine[onLine.length - 1]];
      parts.push(`<line x1="${r1(ox + a[0] * sc)}" y1="${r1(oy + a[1] * sc)}" x2="${r1(ox + b[0] * sc)}" y2="${r1(oy + b[1] * sc)}" stroke="${INK}" stroke-width="2" stroke-dasharray="6 4"/>`);
    }
    const m = centroid(moving);
    const t = FOLD_REFLECT[fold.axis](m[0], m[1]);
    parts.push(curvedArrow([ox + m[0] * sc, oy + m[1] * sc], [ox + t[0] * sc, oy + t[1] * sc], 0.35));
    const ax = ox + P + 6;
    parts.push(`<line x1="${ax}" y1="${oy + P / 2}" x2="${ax + gap - 16}" y2="${oy + P / 2}" stroke="${SUB}" stroke-width="2"/><polygon points="${ax + gap - 12},${oy + P / 2} ${ax + gap - 19},${oy + P / 2 - 5} ${ax + gap - 19},${oy + P / 2 + 5}" fill="${SUB}"/>`);
    region = kept;
  });
  const ox = 8 + folds.length * (P + gap), oy = 8;
  parts.push(`<polygon points="${polyPts(SQUARE, ox, oy, sc)}" fill="none" stroke="${SUB}" stroke-width="1.5" stroke-dasharray="5 4"/>`);
  parts.push(`<polygon points="${polyPts(region, ox, oy, sc)}" fill="${PAPER}" stroke="${PAPER_LINE}" stroke-width="2.5"/>`);
  for (const [x, y] of holes) parts.push(`<circle cx="${r1(ox + (x + 0.5) * sc)}" cy="${r1(oy + (y + 0.5) * sc)}" r="${r1(sc * 0.3)}" fill="${HOLE}" stroke="${INK}" stroke-width="1.5"/>`);
  return svg(W, H, parts.join(''), `The sheet is folded ${folds.length === 1 ? 'once' : 'twice'}, then holes are punched`);
}

function sheetSvg(holes) {
  const S = 104, o = 8, sc = S / G;
  const body = `<rect x="${o}" y="${o}" width="${S}" height="${S}" rx="2" fill="${PAPER}" stroke="${PAPER_LINE}" stroke-width="2.5"/>` +
    holes.map(([x, y]) => `<circle cx="${r1(o + (x + 0.5) * sc)}" cy="${r1(o + (y + 0.5) * sc)}" r="${r1(sc * 0.28)}" fill="${HOLE}" stroke="${INK}" stroke-width="1.5"/>`).join('');
  return svg(120, 120, body, `an open sheet with ${holes.length} hole${holes.length === 1 ? '' : 's'}`);
}

/**
 * Paper folding: a square sheet is folded, holes are punched through the folded part; which picture
 * shows it opened? Level knobs: L1 one straight fold left or right, 1 hole, 3 options; L2 any straight
 * fold; L3-4 two holes, 4 options; L5 also diagonal folds; L6 three holes, 5 options; L7-8 two folds
 * (half, then quarter), 1-2 holes; L9-10 two folds including two diagonal folds, 2-3 holes, 6 options.
 * Wrong options: holes not opened at all, holes copied without mirroring, mirrored on the wrong line,
 * one fold forgotten, one hole moved.
 */
function genPaper(rng, level) {
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 6, 6], level);
  const nHoles = byLevel([1, 1, 2, 2, 2, 3, 1, 2, 2, 3], level);
  const sgn = () => rng.pick([1, -1]);
  let folds;
  if (level === 1) folds = [{ axis: 'V', s: sgn() }];
  else if (level <= 4) folds = [{ axis: rng.pick(['V', 'H']), s: sgn() }];
  else if (level <= 6) folds = [{ axis: rng.pick(['V', 'H', 'D', 'A']), s: sgn() }];
  else if (level <= 8) { const a = rng.pick(['V', 'H']); folds = [{ axis: a, s: sgn() }, { axis: OTHER_AXIS[a], s: sgn() }]; }
  else { const a = rng.pick(['V', 'H', 'D', 'A']); folds = [{ axis: a, s: sgn() }, { axis: OTHER_AXIS[a], s: sgn() }]; }

  const spots = [];
  for (let x = 0; x < G; x++) for (let y = 0; y < G; y++) if (folds.every((f) => keepF(f)(x + 0.5, y + 0.5) > 0.01)) spots.push([x, y]);
  const inner = spots.filter(([x, y]) => x > 0 && y > 0 && x < G - 1 && y < G - 1);
  const holes = rng.sample(inner.length >= nHoles + 2 ? inner : spots, Math.min(nHoles, spots.length));
  const answer = unfold(holes, folds);
  const last = folds.length - 1;
  const cands = {
    notOpened: [{ hs: holes, why: 'not opened' }],
    copied: [{ hs: unfold(holes, folds, folds.map((f, i) => (i === last ? (h) => cellCopy(f, h) : null))), why: 'copied, not mirrored' }],
    wrongAxis: [{ hs: unfold(holes, folds, folds.map((f, i) => (i === last ? (h) => cellReflect(OTHER_AXIS[f.axis], h) : null))), why: 'mirrored on the wrong line' }],
    forgot: [],
    moved: [],
  };
  if (folds.length === 2) {
    cands.forgot.push({ hs: unfold(holes, [folds[1]]), why: 'first fold forgotten' });
    cands.forgot.push({ hs: unfold(holes, [folds[0]]), why: 'second fold forgotten' });
    cands.copied.push({ hs: unfold(holes, folds, [(h) => cellCopy(folds[0], h), null]), why: 'copied, not mirrored' });
    cands.wrongAxis.push({ hs: unfold(holes, folds, [(h) => cellReflect(OTHER_AXIS[folds[0].axis], h), null]), why: 'mirrored on the wrong line' });
  }
  for (let i = 0; i < 30; i++) {
    const j = rng.int(0, answer.length - 1);
    const [dx, dy] = rng.pick(N4);
    const [x, y] = [answer[j][0] + dx, answer[j][1] + dy];
    if (x < 0 || y < 0 || x >= G || y >= G || answer.some((h) => h[0] === x && h[1] === y)) continue;
    cands.moved.push({ hs: answer.map((h, m) => (m === j ? [x, y] : h)), why: 'one hole moved' });
  }
  const groups = level <= 4 ? [cands.notOpened, cands.copied, cands.wrongAxis, cands.moved] : folds.length === 2 ? [cands.forgot, cands.copied, cands.wrongAxis, cands.moved] : [cands.copied, cands.wrongAxis, cands.moved, cands.notOpened];
  const ak = holeKey(answer);
  const wrong = pickDistinct(rng, groups.map((g) => g.filter((c) => holeKey(c.hs) !== ak)), k - 1, [{ hs: answer }], (a, b) => holeKey(a.hs) === holeKey(b.hs));
  const items = [
    { html: sheetSvg(answer), desc: `a sheet with ${answer.length} holes`, correct: true, meta: { holes: answer } },
    ...wrong.map((w) => ({ html: sheetSvg(w.hs), desc: `a sheet with ${w.hs.length} hole${w.hs.length === 1 ? '' : 's'}`, correct: false, meta: { holes: w.hs, why: w.why } })),
  ];
  const kid = level <= 3;
  return finish(rng, {
    prompt: kid ? 'We fold the paper and punch a hole. What does it look like when we open it?' : `The sheet is folded ${folds.length === 1 ? 'once' : 'twice'} and holes are punched through it. Which picture shows the sheet opened?`,
    stem: foldStem(folds, holes),
    items,
    hint: kid ? 'The hole goes through both layers. When you open the paper, there is a hole on each side of the fold.' : 'Open the folds one at a time, last fold first. Each fold line works like a mirror for the holes.',
    explain: (L) => `Option ${L} is right. Each fold is a mirror line: opening it gives every hole a twin on the other side, so the open sheet has ${answer.length} holes.`,
    meta: { folds, holes },
  });
}

// ---------------------------------------------------------------------------------------------
// 4. Cube nets. The cube rolls over the net: the face that touches each cell gets that cell's picture.

const mmul = (A, B) => { const C = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C.push(A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j]); return C; };
const mapply = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];
const mT = (M) => [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];
const ID = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const vkey = (v) => v.join(',');
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vadd = (a, b, t = 1) => [a[0] + t * b[0], a[1] + t * b[1], a[2] + t * b[2]];
// World axes: X east, Y north, Z up. Net cells: x east, y south (screen down).
const ROLL = {
  '1,0': [0, 0, 1, 0, 1, 0, -1, 0, 0],
  '-1,0': [0, 0, -1, 0, 1, 0, 1, 0, 0],
  '0,-1': [1, 0, 0, 0, 0, 1, 0, -1, 0],
  '0,1': [1, 0, 0, 0, 0, -1, 0, 1, 0],
};
const ROTS = (() => {
  const gens = [ROLL['1,0'], ROLL['0,1'], [0, -1, 0, 1, 0, 0, 0, 0, 1]];
  const seen = new Map([[ID.join(), ID]]);
  const q = [ID];
  while (q.length) { const M = q.shift(); for (const g of gens) { const N = mmul(g, M); if (!seen.has(N.join())) { seen.set(N.join(), N); q.push(N); } } }
  return [...seen.values()];
})();

/** Roll a cube over the net. Returns, per cell, its body face normal and picture axes, or null if two cells land on one face. */
function foldNet(cs) {
  for (const [x, y] of cs) if (has(cs, x + 1, y) && has(cs, x, y + 1) && has(cs, x + 1, y + 1)) return null;
  const out = new Array(cs.length);
  const R0 = new Map([[0, ID]]);
  const stack = [0];
  while (stack.length) {
    const i = stack.pop();
    const R = R0.get(i), Rt = mT(R);
    out[i] = { n: mapply(Rt, [0, 0, -1]), A: mapply(Rt, [1, 0, 0]), B: mapply(Rt, [0, -1, 0]) };
    cs.forEach((c, j) => {
      if (R0.has(j)) return;
      const d = `${c[0] - cs[i][0]},${c[1] - cs[i][1]}`;
      if (ROLL[d]) { R0.set(j, mmul(ROLL[d], R)); stack.push(j); }
    });
  }
  return new Set(out.map((f) => vkey(f.n))).size === 6 ? out : null;
}

let HEXOMINOES = null;
function hexominoes() {
  if (HEXOMINOES) return HEXOMINOES;
  let shapes = [[[0, 0]]];
  for (let n = 2; n <= 6; n++) {
    const next = new Map();
    for (const s of shapes) for (const [x, y] of s) for (const [dx, dy] of N4) {
      if (has(s, x + dx, y + dy)) continue;
      const t = norm([...s, [x + dx, y + dy]]);
      const fk = freeKey(t);
      if (!next.has(fk)) next.set(fk, t);
    }
    shapes = [...next.values()];
  }
  HEXOMINOES = { nets: shapes.filter((s) => foldNet(s)), others: shapes.filter((s) => !foldNet(s)) };
  return HEXOMINOES;
}
const orient = (rng, cs) => rotN(rng.chance(0.5) ? flipX(cs) : cs, rng.int(0, 3));
const has2x2 = (cs) => cs.some(([x, y]) => has(cs, x + 1, y) && has(cs, x, y + 1) && has(cs, x + 1, y + 1));

const MARKS = {
  arrow: { ptr: [0, -1], draw: `<polygon points="50,12 82,48 62,48 62,88 38,88 38,48 18,48" fill="${INK}"/>` },
  dot: { ptr: [-1, -1], draw: `<circle cx="27" cy="27" r="14" fill="${INK}"/>` },
  stripe: { ptr: [0, -1], draw: `<rect x="0" y="0" width="100" height="26" fill="${INK}"/>` },
};
const turnPtr = ([x, y], k) => { let p = [x, y]; for (let i = 0; i < k; i++) p = [-p[1], p[0]]; return p; };

/** A face picture in a 100 x 100 box. */
function faceMarkup(face) {
  let s = `<rect x="0" y="0" width="100" height="100" fill="${col(face.color)}" stroke="${INK}" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
  if (face.mark) s += `<g transform="rotate(${face.dir * 90} 50 50)">${MARKS[face.mark].draw}</g>`;
  return s;
}

const SLOTS = [{ id: 'T', n: [0, 0, 1], c: [0.5, 0.5, 1] }, { id: 'S', n: [0, -1, 0], c: [0.5, 0, 0.5] }, { id: 'E', n: [1, 0, 0], c: [1, 0.5, 0.5] }];

/** A cube view: for each visible slot, which net cell (face) and its picture axes in the world. */
function viewFor(net, Q) {
  return SLOTS.map((slot) => {
    const b = mapply(mT(Q), slot.n);
    const f = net.findIndex((x) => vkey(x.n) === vkey(b));
    return { face: f, A: mapply(Q, net[f].A), B: mapply(Q, net[f].B) };
  });
}
function viewKey(view, faces) {
  return view.map((v) => {
    const fc = faces[v.face];
    if (!fc.mark) return `${v.face}`;
    const p = turnPtr(MARKS[fc.mark].ptr, fc.dir);
    return `${v.face}:${vkey([0, 1, 2].map((i) => v.A[i] * p[0] + v.B[i] * p[1]))}`;
  }).join('|');
}

function cubeSvg(view, faces, size = 120) {
  const s = 46, c = Math.cos(Math.PI / 6);
  const ox = (size - 2 * c * s) / 2, oy = 1.5 * s + (size - 2 * s) / 2;
  const P = ([X, Y, Z]) => [ox + (X + Y) * c * s, oy + (X - Y) * 0.5 * s - Z * s];
  const L = ([X, Y, Z]) => [(X + Y) * c * s, (X - Y) * 0.5 * s - Z * s];
  const body = view.map((v, i) => {
    const corner = P(vadd(vadd(SLOTS[i].c, v.A, -0.5), v.B, -0.5));
    const a = L(v.A), b = L(v.B);
    const m = [a[0], a[1], b[0], b[1]].map((q) => +(q / 100).toFixed(4));
    return `<g transform="matrix(${m.join(' ')} ${r1(corner[0])} ${r1(corner[1])})">${faceMarkup(faces[v.face])}</g>`;
  }).join('');
  return svg(size, size, body, 'a cube');
}

function netSvg(cs, faces, S, label) {
  const [bw, bh] = bbox(cs);
  const W = bw * S + 16, H = bh * S + 16;
  const body = cs.map(([x, y], i) => `<g transform="translate(${8 + x * S} ${8 + y * S}) scale(${S / 100})">${faceMarkup(faces[i])}</g>`).join('');
  return svg(W, H, body, label);
}

/** Plain cube used as the picture of "a box". */
function plainCube() {
  const faces = [{ color: 'yellow' }, { color: 'yellow' }, { color: 'yellow' }];
  const view = SLOTS.map((s, i) => { const A = s.id === 'T' ? [1, 0, 0] : s.id === 'S' ? [1, 0, 0] : [0, 1, 0]; return { face: i, A, B: cross(s.n, A) }; });
  return cubeSvg(view, faces, 130);
}

/**
 * Cube nets. L1-3: which flat shape folds into a box (one valid net of six squares, the rest are not
 * nets; L1 wrong shapes have a 2 x 2 block, L3 wrong shapes look close). L4+: a net with colored faces;
 * which cube can you make? L4-5 wrong cubes show two opposite faces together; L6-7 add the mirror
 * cube (two side faces swapped); L8-10 faces carry marks (arrow, dot, stripe) whose direction matters,
 * and wrong cubes have a mark turned. Options: 3 (L1-2, L4), 4 (L3, L5-6, L8), 5 (L7, L9-10).
 */
function genCube(rng, level) {
  const k = byLevel([3, 3, 4, 3, 4, 4, 5, 4, 5, 5], level);
  const { nets, others } = hexominoes();
  if (level <= 3) {
    const color = rng.pick(COLORS);
    const net = orient(rng, rng.pick(nets));
    const pool = others.filter((s) => (level === 1 ? has2x2(s) : level === 3 ? !has2x2(s) : true) && Math.max(...bbox(s)) <= 5);
    const wrong = rng.sample(pool, k - 1).map((s) => orient(rng, s));
    const all = [net, ...wrong];
    const s = fitCell(all, 120, 120, 24);
    const plain = (cs) => cs.map((c) => [c[0], c[1], color]);
    const items = [
      { html: polySvg(plain(net), 120, 120, s, 'six squares'), desc: 'six squares', correct: true, meta: { cells: net } },
      ...wrong.map((w) => ({ html: polySvg(plain(w), 120, 120, s, 'six squares'), desc: 'six squares', correct: false, meta: { cells: w } })),
    ];
    return finish(rng, {
      prompt: level <= 2 ? 'Which one folds up into a box?' : 'Which shape of six squares folds up into a closed box?',
      stem: plainCube(),
      items,
      hint: 'A box has six sides, and no two squares may land on the same side. Squares in a 2 by 2 block always bump into each other.',
      explain: (L) => `Option ${L} folds into a box: each of its six squares becomes a different side. In the other shapes two squares land on the same side.`,
      meta: { mode: 'net' },
    });
  }
  const netCells = orient(rng, rng.pick(nets));
  const folded = foldNet(netCells);
  const colors = rng.shuffle(COLORS);
  const markKinds = Object.keys(MARKS);
  const faces = netCells.map((_, i) => ({ color: colors[i] }));
  if (level >= 8) {
    const marked = level === 8 ? rng.sample([0, 1, 2, 3, 4, 5], 3) : [0, 1, 2, 3, 4, 5];
    for (const i of marked) { faces[i].mark = rng.pick(markKinds); faces[i].dir = rng.int(0, 3); }
  }
  const validKeys = new Set(ROTS.map((Q) => viewKey(viewFor(folded, Q), faces)));
  const opposite = (f) => folded.findIndex((x) => vkey(x.n) === vkey(folded[f].n.map((a) => -a)));
  const answer = viewFor(folded, rng.pick(ROTS));
  const randFrame = (n) => { const A = rng.pick([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].filter((a) => a[0] * n[0] + a[1] * n[1] + a[2] * n[2] === 0)); return { A, B: cross(n, A) }; };
  const cands = { opp: [], mirror: [], turned: [] };
  for (let t = 0; t < 6; t++) {
    const v = viewFor(folded, rng.pick(ROTS));
    const x = rng.int(0, 2), y = rng.pick([0, 1, 2].filter((i) => i !== x));
    const w = v.slice();
    w[x] = { face: opposite(v[y].face), ...randFrame(SLOTS[x].n) };
    cands.opp.push(w);
    const rz = (p) => [p[1], -p[0], p[2]], rzi = (p) => [-p[1], p[0], p[2]];
    const m = v.slice();
    m[1] = { face: v[2].face, A: rz(v[2].A), B: rz(v[2].B) };
    m[2] = { face: v[1].face, A: rzi(v[1].A), B: rzi(v[1].B) };
    cands.mirror.push(m);
    const markedSlots = [0, 1, 2].filter((i) => faces[v[i].face].mark);
    if (markedSlots.length) {
      const i = rng.pick(markedSlots), n = SLOTS[i].n;
      const tv = v.slice();
      const turnBy = rng.pick([1, 2, 3]);
      let { A, B } = v[i];
      for (let r = 0; r < turnBy; r++) { A = cross(n, A); B = cross(n, B); }
      tv[i] = { face: v[i].face, A, B };
      cands.turned.push(tv);
    }
  }
  const groups = level <= 5 ? [cands.opp] : level <= 7 ? [cands.mirror.slice(0, 1), cands.opp, cands.mirror] : level === 8 ? [cands.turned.slice(0, 1), cands.mirror.slice(0, 1), cands.opp, cands.turned] : [cands.turned.slice(0, 2), cands.mirror.slice(0, 1), cands.turned, cands.mirror, cands.opp];
  const ak = viewKey(answer, faces);
  const wrong = pickDistinct(rng, groups.map((g) => g.filter((v) => !validKeys.has(viewKey(v, faces)))), k - 1, [answer], (a, b) => viewKey(a, faces) === viewKey(b, faces));
  const [bw] = bbox(netCells);
  const S = bw >= 5 ? 44 : 50;
  const items = [
    { html: cubeSvg(answer, faces), desc: 'a cube', correct: true, meta: { view: answer } },
    ...wrong.map((w) => ({ html: cubeSvg(w, faces), desc: 'a cube', correct: false, meta: { view: w } })),
  ];
  return finish(rng, {
    prompt: level >= 8 ? 'Fold the net into a cube. Which cube can you make? Watch which way the marks point.' : 'Fold the net into a cube. Which cube can you make?',
    stem: netSvg(netCells, faces, S, 'A flat net of six squares'),
    items,
    hint: level <= 5 ? 'Find the faces that are opposite each other: they are never seen together.' : level <= 7 ? 'Opposite faces are never seen together. Then check the order of the three faces around the corner.' : 'Pick one marked face and see which neighbor its mark points to. That stays true after folding.',
    explain: (L) => `Option ${L} is a real view of the folded cube. The others ${level <= 5 ? 'show two opposite faces together' : level <= 7 ? 'show two opposite faces together or are a mirror image' : 'show two opposite faces together, are a mirror image, or have a mark turned the wrong way'}.`,
    meta: { mode: 'view', net: netCells, faces },
  });
}

// ---------------------------------------------------------------------------------------------
// 5. Shadows. An object is a few parts { k, x, y, r, rot, color } in a 100 x 100 box.

const PART_KINDS = ['circle', 'square', 'triangle', 'pentagon', 'hexagon', 'star', 'heart'];
const SYM = { circle: 0, square: 4, triangle: 3, pentagon: 5, hexagon: 6, star: 5, heart: 1 };
const CONTRAST = { circle: ['square', 'triangle', 'star'], square: ['circle', 'triangle', 'star'], triangle: ['circle', 'square', 'hexagon'], pentagon: ['triangle', 'star', 'square'], hexagon: ['triangle', 'star', 'heart'], star: ['circle', 'square', 'hexagon'], heart: ['square', 'circle', 'triangle'] };
const REACH = { circle: 1, square: 1.25, triangle: 1.25, pentagon: 1.12, hexagon: 1.06, star: 1.3, heart: 1.15 };

function partMarkup(p, attrs) {
  const { k, x, y, r, rot } = p;
  switch (k) {
    case 'circle': return `<circle cx="${r1(x)}" cy="${r1(y)}" r="${r1(r)}" ${attrs}/>`;
    case 'square': return `<polygon points="${regPoints(4, x, y, r * 1.25, rot + 45)}" ${attrs}/>`;
    case 'triangle': return `<polygon points="${regPoints(3, x, y, r * 1.25, rot)}" ${attrs}/>`;
    case 'pentagon': return `<polygon points="${regPoints(5, x, y, r * 1.12, rot)}" ${attrs}/>`;
    case 'hexagon': return `<polygon points="${regPoints(6, x, y, r * 1.06, rot + 30)}" ${attrs}/>`;
    case 'star': return `<polygon points="${starPoints(5, x, y, r * 1.3, 0.5, rot)}" ${attrs}/>`;
    case 'heart': {
      const s = (r * 1.15) / 10;
      const d = `M${r1(x)} ${r1(y + 9 * s)} C${r1(x - 15 * s)} ${r1(y - 1 * s)} ${r1(x - 8 * s)} ${r1(y - 12 * s)} ${r1(x)} ${r1(y - 5 * s)} C${r1(x + 8 * s)} ${r1(y - 12 * s)} ${r1(x + 15 * s)} ${r1(y - 1 * s)} ${r1(x)} ${r1(y + 9 * s)}Z`;
      return `<path d="${d}" ${attrs}${rot ? ` transform="rotate(${r1(rot)} ${r1(x)} ${r1(y)})"` : ''}/>`;
    }
    default: throw new Error(`unknown part ${k}`);
  }
}
const extent = (parts) => {
  const xs = parts.flatMap((p) => [p.x - p.r * REACH[p.k], p.x + p.r * REACH[p.k]]);
  const ys = parts.flatMap((p) => [p.y - p.r * REACH[p.k], p.y + p.r * REACH[p.k]]);
  return { cx: (Math.min(...xs) + Math.max(...xs)) / 2, cy: (Math.min(...ys) + Math.max(...ys)) / 2 };
};
/** Move the object so its box is centered at (50, 50); null if it does not fit a circle of radius 47. */
function recenter(parts) {
  const { cx, cy } = extent(parts);
  const out = parts.map((p) => ({ ...p, x: p.x - cx + 50, y: p.y - cy + 50 }));
  return out.every((p) => Math.hypot(p.x - 50, p.y - 50) + p.r * REACH[p.k] <= 47) ? out : null;
}
const turnObj = (parts, deg) => {
  const a = (deg * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a);
  return parts.map((p) => ({ ...p, x: 50 + (p.x - 50) * ca - (p.y - 50) * sa, y: 50 + (p.x - 50) * sa + (p.y - 50) * ca, rot: (p.rot || 0) + deg }));
};
const mirrorObj = (parts) => parts.map((p) => ({ ...p, x: 100 - p.x, rot: -(p.rot || 0) }));
/** Parts keep a fair share outside their neighbors so every part shows in the shadow. */
const spaced = (parts) => parts.every((p, i) => parts.every((q, j) => j <= i || Math.hypot(p.x - q.x, p.y - q.y) >= 0.8 * (p.r + q.r)));
const angDiff = (a, b, order) => { if (!order) return 0; const per = 360 / order; const d = ((((a - b) % per) + per) % per); return Math.min(d, per - d); };

function sameParts(A, B, tol = 2, rotTol = 4) {
  if (A.length !== B.length) return false;
  const used = new Set();
  return A.every((a) => {
    const j = B.findIndex((b, i) => !used.has(i) && b.k === a.k && Math.abs(b.r - a.r) < 0.6 && Math.hypot(b.x - a.x, b.y - a.y) < tol && angDiff(a.rot || 0, b.rot || 0, SYM[a.k]) < rotTol);
    if (j < 0) return false;
    used.add(j);
    return true;
  });
}
const partsCentroid = (P) => [P.reduce((s, p) => s + p.x, 0) / P.length, P.reduce((s, p) => s + p.y, 0) / P.length];
/** Same (or nearly the same) shadow up to sliding, and turning if allowed. Loose on purpose: near-identical counts as the same. */
function sameShadow(A, B, turns) {
  const tol = 4, rotTol = 10;
  if (A.length !== B.length) return false;
  const [ax, ay] = partsCentroid(A), [bx, by] = partsCentroid(B);
  const shift = (P, dx, dy) => P.map((p) => ({ ...p, x: p.x + dx, y: p.y + dy }));
  const A0 = shift(A, 50 - ax, 50 - ay), B0 = shift(B, 50 - bx, 50 - by);
  if (!turns) return sameParts(A0, B0, tol, rotTol);
  const far = A0.reduce((m, p) => (Math.hypot(p.x - 50, p.y - 50) > Math.hypot(m.x - 50, m.y - 50) ? p : m));
  const dA = Math.hypot(far.x - 50, far.y - 50);
  for (const b of B0) {
    if (b.k !== far.k || Math.abs(b.r - far.r) > 0.6 || Math.abs(Math.hypot(b.x - 50, b.y - 50) - dA) > tol) continue;
    const th = (Math.atan2(b.y - 50, b.x - 50) - Math.atan2(far.y - 50, far.x - 50)) * 180 / Math.PI;
    for (const d of [0, -3, 3, -6, 6]) if (sameParts(turnObj(A0, th + d), B0, tol, rotTol)) return true;
  }
  return false;
}

function makeObject(rng, n) {
  for (let t = 0; t < 400; t++) {
    const palette = rng.shuffle(COLORS);
    const k0 = rng.pick(['circle', 'square', 'hexagon', 'pentagon', 'heart']);
    const parts = [{ k: k0, x: 50, y: 50, r: rng.int(15, 19), rot: 0, color: palette[0], parent: -1 }];
    let guard = 0;
    while (parts.length < n && guard++ < 60) {
      const pi = rng.int(0, parts.length - 1), base = parts[pi];
      const k = rng.pick(PART_KINDS), r = rng.int(8, 13);
      const a = rng.float() * Math.PI * 2, d = (base.r * REACH[base.k] + r * REACH[k]) * 0.78;
      const p = { k, x: base.x + d * Math.cos(a), y: base.y + d * Math.sin(a), r, rot: rng.int(0, 11) * 15, color: palette[parts.length % palette.length], parent: pi };
      if (spaced([...parts, p])) parts.push(p);
    }
    if (parts.length < n) continue;
    const c = recenter(parts);
    if (c) return c;
  }
  throw new Error('makeObject failed');
}

/** Near-miss: one part slides around the part it hangs on. */
function movePart(rng, parts) {
  for (let t = 0; t < 20; t++) {
    const i = rng.int(1, parts.length - 1), q = parts[parts[i].parent];
    const inTree = (j) => { for (let m = j; m >= 0; m = parts[m].parent) if (m === i) return true; return false; };
    if (parts.filter((_, j) => inTree(j)).length >= parts.length - 1) continue;
    const deg = rng.pick([1, -1]) * rng.int(55, 110), da = (deg * Math.PI) / 180;
    const out = parts.map((x, j) => {
      if (!inTree(j)) return x;
      const a = Math.atan2(x.y - q.y, x.x - q.x) + da, d = Math.hypot(x.x - q.x, x.y - q.y);
      return { ...x, x: q.x + d * Math.cos(a), y: q.y + d * Math.sin(a), rot: x.rot + deg };
    });
    if (!spaced(out)) continue;
    const c = recenter(out);
    if (c) return c;
  }
  return null;
}

function shadowSvg(parts, size, label, colorful) {
  const body = parts.map((p) => partMarkup(p, colorful ? paint(p.color) + ' stroke-linejoin="round"' : `fill="${INK}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"`)).join('');
  return svg(size, size, `<g transform="scale(${size / 100})">${body}</g>`, label);
}

/**
 * Shadows: which shadow belongs to the colorful object? Level knobs: parts 3 (L1-3), 4 (L4-7),
 * 5 (L8-10); options 3 (L1-2), 4 (L3-5), 5 (L6-8), 6 (L9-10). L1-2 wrong shadows have a
 * part changed or missing; L3-5 also a part moved. From L6 every shadow is turned (quarter turns, then
 * any multiple of 45 degrees at L8-9 and 30 degrees at L10), and wrong ones include the mirror image.
 */
function genShadow(rng, level) {
  const n = byLevel([3, 3, 3, 4, 4, 4, 4, 5, 5, 5], level);
  const k = byLevel([3, 3, 4, 4, 4, 5, 5, 5, 6, 6], level);
  const turns = level >= 6;
  const step = level >= 10 ? 30 : level >= 8 ? 45 : 90;
  const obj = makeObject(rng, n);
  const clean = (P) => P.map(({ k: kk, x, y, r, rot, color, parent }) => ({ k: kk, x: r1(x), y: r1(y), r, rot: ((Math.round(rot) % 360) + 360) % 360, color, parent }));
  const turnRand = (P, avoidZero) => {
    if (!turns) return P;
    const steps = 360 / step;
    const deg = step * rng.int(avoidZero ? 1 : 0, steps - 1);
    return recenter(turnObj(P, deg)) || P;
  };
  const answer = clean(turnRand(obj, true));
  const cands = { changed: [], missing: [], moved: [], mirror: [] };
  for (let t = 0; t < 8; t++) {
    const i = rng.int(0, n - 1);
    cands.changed.push({ P: obj.map((p, j) => (j === i ? { ...p, k: rng.pick(CONTRAST[p.k]) } : p)), why: 'a part changed' });
    const mi = rng.int(1, n - 1);
    cands.missing.push({ P: obj.filter((_, j) => j !== mi), why: 'a part missing' });
    const mv = movePart(rng, obj);
    if (mv) cands.moved.push({ P: mv, why: 'a part moved' });
  }
  const mr = recenter(mirrorObj(obj));
  if (mr) {
    cands.mirror.push({ P: mr, why: 'mirror image' });
    const mm = movePart(rng, mr);
    if (mm && level >= 9) cands.mirror.push({ P: mm, why: 'mirror image' });
  }
  for (const g of Object.values(cands)) for (const c of g) c.P = clean(turnRand(c.P, false));
  const groups = level <= 2 ? [cands.changed.slice(0, 1), cands.missing] : level <= 5 ? [cands.moved.slice(0, 1), cands.changed, cands.moved, cands.missing] : [cands.mirror.slice(0, 1), cands.moved.slice(0, 1), cands.moved, cands.mirror, cands.changed];
  const wrong = pickDistinct(rng, groups.map((g) => g.filter((c) => !sameShadow(c.P, obj, turns))), k - 1, [{ P: answer }], (a, b) => sameShadow(a.P, b.P, turns));
  const items = [
    { html: shadowSvg(answer, 110, 'a shadow'), desc: 'a shadow', correct: true, meta: { parts: answer } },
    ...wrong.map((w) => ({ html: shadowSvg(w.P, 110, 'a shadow'), desc: 'a shadow', correct: false, meta: { parts: w.P, why: w.why } })),
  ];
  const kid = level <= 3;
  return finish(rng, {
    prompt: kid ? 'Which shadow belongs to this toy?' : turns ? 'Which shadow belongs to the colorful object? The shadow may be turned.' : 'Which shadow belongs to the colorful object?',
    stem: shadowSvg(clean(obj), 150, 'A colorful object made of shapes', true),
    items,
    hint: kid ? 'Count the parts and look at their shapes.' : turns ? 'Find the biggest part in each shadow, then check where the other parts sit around it, going clockwise.' : 'Check each part: its shape, and where it touches the others.',
    explain: (L) => `Option ${L} has every part of the object in the same place${turns ? ', just turned' : ''}. The other shadows have a part changed, missing or moved${turns ? ', or are mirror images' : ''}.`,
    meta: { object: clean(obj), turns },
  });
}

// ---------------------------------------------------------------------------------------------
// 6. Two pieces

// Simple pictures made of two pieces. A piece is { k, w, h, color } drawn inside its box at (x, y).
const PICTURES = [
  { name: 'house', parts: [{ k: 'tri', w: 72, h: 36, color: 'red', x: 14, y: 12 }, { k: 'rect', w: 54, h: 44, color: 'yellow', x: 23, y: 48 }] },
  { name: 'tree', parts: [{ k: 'tri', w: 60, h: 56, color: 'green', x: 20, y: 6 }, { k: 'rect', w: 16, h: 30, color: 'orange', x: 42, y: 62 }] },
  { name: 'ice cream', parts: [{ k: 'circle', w: 42, h: 42, color: 'purple', x: 29, y: 6 }, { k: 'tridown', w: 42, h: 50, color: 'orange', x: 29, y: 42 }] },
  { name: 'snowman', parts: [{ k: 'circle', w: 32, h: 32, color: 'blue', x: 34, y: 8 }, { k: 'circle', w: 52, h: 52, color: 'blue', x: 24, y: 40 }] },
  { name: 'mushroom', parts: [{ k: 'dome', w: 72, h: 36, color: 'red', x: 14, y: 18 }, { k: 'rect', w: 22, h: 34, color: 'yellow', x: 39, y: 54 }] },
  { name: 'boat', parts: [{ k: 'tri', w: 40, h: 46, color: 'yellow', x: 36, y: 6 }, { k: 'trap', w: 76, h: 24, color: 'blue', x: 12, y: 52 }] },
  { name: 'lollipop', parts: [{ k: 'circle', w: 44, h: 44, color: 'red', x: 28, y: 6 }, { k: 'rect', w: 10, h: 42, color: 'yellow', x: 45, y: 50 }] },
  { name: 'rocket', parts: [{ k: 'tri', w: 36, h: 30, color: 'red', x: 32, y: 6 }, { k: 'rect', w: 36, h: 58, color: 'blue', x: 32, y: 36 }] },
];

function pieceMarkup(p, x, y) {
  const st = paint(p.color);
  const { w, h } = p;
  switch (p.k) {
    case 'rect': return `<rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(h)}" ${st}/>`;
    case 'tri': return `<polygon points="${r1(x)},${r1(y + h)} ${r1(x + w / 2)},${r1(y)} ${r1(x + w)},${r1(y + h)}" ${st} stroke-linejoin="round"/>`;
    case 'tridown': return `<polygon points="${r1(x)},${r1(y)} ${r1(x + w)},${r1(y)} ${r1(x + w / 2)},${r1(y + h)}" ${st} stroke-linejoin="round"/>`;
    case 'circle': return `<ellipse cx="${r1(x + w / 2)}" cy="${r1(y + h / 2)}" rx="${r1(w / 2)}" ry="${r1(h / 2)}" ${st}/>`;
    case 'dome': return `<path d="M${r1(x)} ${r1(y + h)} A${r1(w / 2)} ${r1(h)} 0 0 1 ${r1(x + w)} ${r1(y + h)}Z" ${st}/>`;
    case 'trap': return `<polygon points="${r1(x)},${r1(y)} ${r1(x + w)},${r1(y)} ${r1(x + w * 0.8)},${r1(y + h)} ${r1(x + w * 0.2)},${r1(y + h)}" ${st}/>`;
    default: throw new Error(`unknown piece ${p.k}`);
  }
}
/** Key that treats a turned piece as the same piece (a triangle pointing down is a turned triangle). */
const pieceKey = (p) => {
  const k = p.k === 'tridown' ? 'tri' : p.k;
  const [a, b] = p.k === 'rect' || (p.k === 'circle') ? [Math.min(p.w, p.h), Math.max(p.w, p.h)] : [p.w, p.h];
  return `${k}:${Math.round(a)}:${Math.round(b)}`;
};
const pairKey = (pair) => pair.map(pieceKey).sort().join('+');
const KIND_SWAP = { rect: ['tri', 'circle'], tri: ['rect', 'dome'], tridown: ['rect', 'circle'], circle: ['rect', 'dome'], dome: ['circle', 'rect'], trap: ['rect', 'tri'] };

function pairSvg(pair, scale, label) {
  const W = 190, H = 110, gap = 26;
  const ws = pair.map((p) => p.w * scale);
  let x = (W - (ws[0] + ws[1] + gap)) / 2;
  const body = [];
  pair.forEach((p, i) => {
    body.push(pieceMarkup({ ...p, w: p.w * scale, h: p.h * scale }, x, H - 10 - p.h * scale));
    x += ws[i];
    if (i === 0) { body.push(text(x + gap / 2, H / 2, '+', { size: 22, color: SUB })); x += gap; }
  });
  return svg(W, H, body.join(''), label);
}

function polyPairSvg(pair, s, label) {
  const W = 200, H = 120, gap = 30;
  const dims = pair.map((p) => bbox(p));
  let x = (W - (dims[0][0] * s + dims[1][0] * s + gap)) / 2;
  const body = [];
  pair.forEach((p, i) => {
    body.push(polyMarkup(p, x, (H - dims[i][1] * s) / 2, s));
    x += dims[i][0] * s;
    if (i === 0) { body.push(text(x + gap / 2, H / 2, '+', { size: 22, color: SUB })); x += gap; }
  });
  return svg(W, H, body.join(''), label);
}

/** Can P and Q (P placed somewhere inside, Q filling the rest) make the target? flips: allow mirror images. */
function canTile(target, P, Q, flips) {
  const T = norm(target.map((c) => c.slice(0, 2)));
  const tset = new Set(T.map((c) => `${c[0]},${c[1]}`));
  const qKeys = flips ? allKeys(Q.map((c) => c.slice(0, 2))) : rotKeys(Q.map((c) => c.slice(0, 2)));
  const orients = new Map();
  const p0 = P.map((c) => c.slice(0, 2));
  for (const base of flips ? [p0, flipX(p0)] : [p0]) for (let r = 0; r < 4; r++) { const o = rotN(base, r); orients.set(keyOf(o), o); }
  for (const o of orients.values()) {
    for (const [tx, ty] of T) {
      const dx = tx - o[0][0], dy = ty - o[0][1];
      const placed = o.map(([x, y]) => `${x + dx},${y + dy}`);
      if (!placed.every((c) => tset.has(c))) continue;
      const ps = new Set(placed);
      const rest = T.filter(([x, y]) => !ps.has(`${x},${y}`));
      if (rest.length && qKeys.has(keyOf(rest))) return true;
    }
  }
  return false;
}

/** True if the shape surrounds an empty cell. */
function hasHole(cs) {
  const [w, h] = bbox(cs);
  const n = norm(cs);
  const seen = new Set();
  const stack = [[-1, -1]];
  while (stack.length) {
    const [x, y] = stack.pop();
    const k = `${x},${y}`;
    if (seen.has(k) || x < -1 || y < -1 || x > w || y > h || has(n, x, y)) continue;
    seen.add(k);
    for (const [dx, dy] of N4) stack.push([x + dx, y + dy]);
  }
  return seen.size + n.length < (w + 2) * (h + 2);
}

/** Split a connected shape into two connected pieces of sizes a and (n - a). */
function splitShape(rng, cs, a) {
  for (let t = 0; t < 60; t++) {
    const piece = [rng.pick(cs)];
    let guard = 0;
    while (piece.length < a && guard++ < 200) {
      const [x, y] = rng.pick(piece);
      const [dx, dy] = rng.pick(N4);
      if (has(cs, x + dx, y + dy) && !has(piece, x + dx, y + dy)) piece.push([x + dx, y + dy]);
    }
    if (piece.length !== a) continue;
    const rest = cs.filter(([x, y]) => !has(piece, x, y));
    if (connected(rest)) return [piece, rest];
  }
  return null;
}

/** Target shape: cells filled with a light color and outlined; grid lines inside unless `outline`. Gap cells are empty with a dashed edge. */
function targetMarkup(cs, ox, oy, s, outline, gap = []) {
  const out = [];
  for (const [x, y] of cs) {
    const isGap = has(gap, x, y);
    out.push(`<rect x="${r1(ox + x * s)}" y="${r1(oy + y * s)}" width="${s}" height="${s}" fill="${isGap ? 'none' : col('yellow')}"${outline || isGap ? '' : ` stroke="${INK}" stroke-width="1" stroke-opacity="0.45"`}/>`);
  }
  const edge = (x1, y1, x2, y2, dash) => `<line x1="${r1(ox + x1 * s)}" y1="${r1(oy + y1 * s)}" x2="${r1(ox + x2 * s)}" y2="${r1(oy + y2 * s)}" stroke="${dash ? SUB : INK}" stroke-width="${dash ? 2 : 3}"${dash ? ' stroke-dasharray="5 4"' : ''} stroke-linecap="round"/>`;
  for (const [x, y] of cs) {
    const g = has(gap, x, y);
    for (const [dx, dy, x1, y1, x2, y2] of [[0, -1, 0, 0, 1, 0], [0, 1, 0, 1, 1, 1], [-1, 0, 0, 0, 0, 1], [1, 0, 1, 0, 1, 1]]) {
      const nb = has(cs, x + dx, y + dy);
      if (!nb) out.push(edge(x + x1, y + y1, x + x2, y + y2, g));
      else if (g && !has(gap, x + dx, y + dy)) out.push(edge(x + x1, y + y1, x + x2, y + y2, true));
    }
  }
  return out.join('');
}

/**
 * Two pieces. L1-4: a picture (house, tree, ice cream...) made of two touching pieces; which pair makes
 * it? Wrong pairs swap a piece for another kind (L1-2) or change its size or proportions (L3-4).
 * L5-6: a shape with a dashed gap; which piece fills it (L6 pieces are shown turned)? Wrong pieces have
 * one cell moved or a different size. L7-10: which two pieces make the shape (target 9, 10, 11, 12 cells;
 * pieces shown turned; L10 hides the grid lines)? Wrong pairs cannot make it even if flipped over.
 * Options: 3 (L1-2), 4 (L3-5, L7), 5 (L6, L8-9), 6 (L10).
 */
function genTwoPieces(rng, level) {
  const k = byLevel([3, 3, 4, 4, 4, 5, 4, 5, 5, 6], level);
  const kid = level <= 3;
  if (level <= 4) {
    const pic = rng.pick(PICTURES);
    const pair = pic.parts.map(({ x, y, ...p }) => p);
    const variants = [];
    for (let t = 0; t < 24; t++) {
      const i = rng.int(0, 1);
      const p = { ...pair[i] };
      const mode = level <= 2 ? 'kind' : rng.pick(['kind', 'size', 'size', 'stretch']);
      if (mode === 'kind') p.k = rng.pick(KIND_SWAP[p.k]);
      else if (mode === 'size') { const f = rng.pick(level === 3 ? [0.55, 1.5] : [0.65, 1.4]); p.w *= f; p.h *= f; }
      else if (rng.chance(0.5)) p.w *= rng.pick([0.6, 1.5]); else p.h *= rng.pick([0.6, 1.5]);
      p.w = Math.round(p.w); p.h = Math.round(p.h);
      if (p.k === 'circle' && pair[i].k === 'circle' && mode === 'stretch') continue;
      variants.push({ pair: pair.map((q, j) => (j === i ? p : q)), why: mode });
    }
    const ak = pairKey(pair);
    const wrong = pickDistinct(rng, [variants.filter((v) => pairKey(v.pair) !== ak)], k - 1, [{ pair }], (a, b) => pairKey(a.pair) === pairKey(b.pair));
    const maxW = Math.max(...[pair, ...wrong.map((w) => w.pair)].map((p) => p[0].w + p[1].w));
    const maxH = Math.max(...[pair, ...wrong.map((w) => w.pair)].flatMap((p) => [p[0].h, p[1].h]));
    const scale = Math.min(1, 150 / maxW, 96 / maxH);
    const stem = svg(140, 140, `<g transform="scale(1.4)">${pic.parts.map((p) => pieceMarkup(p, p.x, p.y)).join('')}</g>`, `A picture of a ${pic.name}`);
    const items = [
      { html: pairSvg(pair, scale, 'two pieces'), desc: 'two pieces', correct: true, meta: { pair } },
      ...wrong.map((w) => ({ html: pairSvg(w.pair, scale, 'two pieces'), desc: 'two pieces', correct: false, meta: { pair: w.pair, why: w.why } })),
    ];
    return finish(rng, {
      prompt: kid ? `Which two pieces make the ${pic.name}?` : `Which two pieces fit together to make the ${pic.name} with no gaps?`,
      stem,
      items,
      hint: kid ? 'Look at the shape of each piece. Is it the right size, too?' : 'Compare each piece with the picture: its shape, and how big it is next to the other piece.',
      explain: (L) => `Option ${L} has both pieces of the ${pic.name} with the right shapes and sizes. Each other option has one piece that is a different shape or size.`,
      layout: 'grid',
      meta: { mode: 'picture', picture: pic.name, target: pair },
    });
  }
  if (level <= 6) {
    const [W, H] = level === 5 ? rng.pick([[3, 3], [4, 3]]) : rng.pick([[4, 4], [5, 3], [5, 4]]);
    const rectCells = [];
    for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) rectCells.push([x, y]);
    const g = level === 5 ? rng.int(3, 4) : rng.int(4, 5);
    let split;
    do split = splitShape(rng, rectCells, g); while (!split);
    const gapAbs = split[0];
    const gap = norm(gapAbs);
    const shown = level === 6 ? rotN(gap, rng.int(1, 3)) : gap;
    const color = rng.pick(COLORS.filter((c) => c !== 'yellow'));
    const answer = shown.map((c) => [c[0], c[1], color]);
    const fk = freeKey(gap);
    const cands = [];
    for (let t = 0; t < 20; t++) { const m = moveOneCell(rng, gap, 4); if (m) cands.push(rotN(m, level === 6 ? rng.int(0, 3) : 0)); }
    const sized = [];
    for (let t = 0; t < 12; t++) { const d = randomPoly(rng, g + rng.pick([-1, 1]), 3); sized.push(rotN(d, rng.int(0, 3))); }
    const wrong = pickDistinct(rng, [cands, sized].map((gr) => gr.filter((c) => freeKey(c) !== fk).map((c) => c.map((q) => [q[0], q[1], color]))), k - 1, [answer], (a, b) => freeKey(a.map((c) => c.slice(0, 2))) === freeKey(b.map((c) => c.slice(0, 2))));
    const all = [answer, ...wrong];
    const s = fitCell(all, 120, 120, 26);
    const S = Math.min(40, Math.floor(220 / W));
    const stem = svg(W * S + 20, H * S + 20, targetMarkup(rectCells, 10, 10, S, false, gapAbs), 'A rectangle with a missing piece');
    const items = [
      { html: polySvg(answer, 120, 120, s, 'a piece'), desc: 'a piece', correct: true, meta: { cells: answer } },
      ...wrong.map((w) => ({ html: polySvg(w, 120, 120, s, 'a piece'), desc: 'a piece', correct: false, meta: { cells: w } })),
    ];
    return finish(rng, {
      prompt: level === 6 ? 'Which piece fills the dashed gap? You may turn the piece.' : 'Which piece fills the dashed gap?',
      stem,
      items,
      hint: 'Count the squares in the gap first, then check its shape.',
      explain: (L) => `Option ${L} has the same ${g} squares in the same shape as the gap${level === 6 ? ', just turned' : ''}. The others have a square in the wrong place or the wrong number of squares.`,
      meta: { mode: 'gap', gap: gapAbs, target: rectCells },
    });
  }
  const N = byLevel([9, 9, 9, 9, 9, 9, 9, 10, 11, 12], level);
  let target, pieces;
  for (;;) {
    target = randomPoly(rng, N, N <= 8 ? 4 : 5);
    if (hasHole(target)) continue;
    const a = N <= 9 ? 4 : rng.int(Math.floor(N / 2) - 1, Math.ceil(N / 2) + 1);
    const sp = splitShape(rng, target, a);
    if (!sp) continue;
    pieces = sp.map(norm);
    if (!canTile(target, pieces[0], pieces[1], false)) continue;
    break;
  }
  const [c1, c2] = rng.sample(COLORS.filter((c) => c !== 'yellow'), 2);
  const paint2 = (pair) => [pair[0].map((c) => [c[0], c[1], c1]), pair[1].map((c) => [c[0], c[1], c2])];
  const turnPiece = (p) => rotN(p, rng.int(0, 3));
  const answer = paint2([turnPiece(pieces[0]), turnPiece(pieces[1])]);
  const cands = [];
  for (let t = 0; t < 60 && cands.length < 2 * k; t++) {
    const which = rng.int(0, 1);
    let alt;
    let pair;
    if (t >= 30 && t % 2) pair = [randomPoly(rng, pieces[0].length, 4), randomPoly(rng, pieces[1].length, 4)];
    else {
      if (rng.chance(0.7)) alt = moveOneCell(rng, pieces[which], 5);
      else alt = randomPoly(rng, pieces[which].length, 4);
      if (!alt) continue;
      pair = which === 0 ? [alt, pieces[1]] : [pieces[0], alt];
    }
    if (canTile(target, pair[0], pair[1], true)) continue;
    cands.push(paint2([turnPiece(pair[0]), turnPiece(pair[1])]));
  }
  const pk = (pair) => pair.map((p) => freeKey(p.map((c) => c.slice(0, 2)))).sort().join('+');
  const wrong = pickDistinct(rng, [cands], k - 1, [answer], (a, b) => pk(a) === pk(b));
  const all = [answer, ...wrong];
  const s = Math.floor(Math.min(22, ...all.map((pair) => { const d = pair.map(bbox); return Math.min(160 / (d[0][0] + d[1][0]), 104 / Math.max(d[0][1], d[1][1])); })));
  const [tw, th] = bbox(target);
  const S = Math.min(36, Math.floor(240 / tw), Math.floor(170 / th));
  const outline = level >= 10;
  const stem = svg(tw * S + 20, th * S + 20, targetMarkup(target, 10, 10, S, outline), `A shape made of ${N} squares`);
  const items = [
    { html: polyPairSvg(answer, s, 'two pieces'), desc: 'two pieces', correct: true, meta: { pair: answer } },
    ...wrong.map((w) => ({ html: polyPairSvg(w, s, 'two pieces'), desc: 'two pieces', correct: false, meta: { pair: w } })),
  ];
  return finish(rng, {
    prompt: 'Which two pieces fit together to make this shape? You may turn the pieces.',
    stem,
    items,
    hint: outline ? `The shape has ${N} squares. Place the bigger piece first where it fits only one way.` : 'Count the squares, then try to place the bigger piece inside the shape. Does the rest look like the other piece?',
    explain: (L) => `The two pieces in option ${L} cover the shape exactly when turned into place. In every other option, one piece has a square in the wrong place, so no way of placing them works, even flipped over.`,
    layout: 'grid',
    meta: { mode: 'pair', target },
  });
}

export default withHiddenModels([
  { id: 'turned_shapes', name: 'Turned shapes', family: FAMILY, generate: genTurned },
  { id: 'mirror_images', name: 'Mirror images', family: FAMILY, generate: genMirror },
  { id: 'paper_folding', name: 'Paper folding', family: FAMILY, generate: genPaper },
  { id: 'cube_nets', name: 'Cube nets', family: FAMILY, generate: genCube },
  { id: 'shadows', name: 'Shadows', family: FAMILY, generate: genShadow },
  { id: 'two_pieces', name: 'Two pieces', family: FAMILY, generate: genTwoPieces },
]);

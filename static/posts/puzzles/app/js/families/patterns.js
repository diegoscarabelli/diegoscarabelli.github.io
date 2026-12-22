// Patterns and series family: color patterns, number series and picture series.
// Each type has a model builder (pure data, exported for the tests) and a renderer that turns the model into a puzzle.
import { svg, shape, text, rect, arrow, line, questionBox, numberOption, col, regPoints, COLORS, INK, SUB, PAPER, LINE } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const LETTERS = 'ABCDEF';
const mod = (a, m) => ((a % m) + m) % m;
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** Put the answer among the wrong options in a random order. Returns { options, answer }. */
function shuffleIn(rng, answer, wrongs) {
  const all = rng.shuffle([{ v: answer, ok: true }, ...wrongs.map((v) => ({ v, ok: false }))]);
  return { options: all.map((o) => o.v), answer: all.findIndex((o) => o.ok) };
}

/**
 * Pick `n` wrong options. Tiers are lists of candidates built from typical mistakes; one candidate is
 * taken from each tier in turn, so the wrong options mix kinds of mistakes. `fallback()` makes extra
 * candidates only when the tiers run out. Candidates equal to the answer or to each other are skipped.
 */
function chooseWrongs(rng, tiers, n, keyOf, answer, fallback) {
  const seen = new Set([keyOf(answer)]);
  const lists = tiers.map((t) => rng.shuffle(t));
  const out = [];
  const take = (c) => {
    if (c === null || c === undefined) return false;
    const k = keyOf(c);
    if (seen.has(k)) return false;
    seen.add(k);
    out.push(c);
    return true;
  };
  let i = 0;
  while (out.length < n && lists.some((l) => l.length)) {
    const l = lists[i++ % lists.length];
    while (l.length && !take(l.shift()));
  }
  for (let tries = 0; out.length < n && tries < 500; tries++) take(fallback());
  return out;
}

/** Retry a builder that returns null on a rejected draw. */
function retry(name, build) {
  for (let i = 0; i < 300; i++) {
    const m = build();
    if (m) return m;
  }
  throw new Error(`${name}: no valid puzzle after 300 tries`);
}

// ---------------------------------------------------------------------------------------------
// 1. Color patterns
// ---------------------------------------------------------------------------------------------

const CP_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond'];
const CP_FILLS = ['solid', 'outline', 'pale'];
const KID_COLORS = ['red', 'blue', 'yellow', 'green', 'purple'];
const FILL_WORD = { solid: 'filled', outline: 'empty', pale: 'light' };
const ATTR_WORD = { color: 'colors', shape: 'shapes', fill: 'fillings' };
const TEMPLATES = {
  2: ['AB'],
  3: ['ABC', 'AAB', 'ABB'],
  4: ['AABB', 'ABCD', 'ABAC', 'AAAB', 'ABBC'],
  5: ['AABBC', 'ABCDE', 'AABAB', 'ABCBA', 'AAABB'],
};

/** A repeating unit from a template such as 'AAB', with letters mapped to distinct values from `pool`. */
function unitFromTemplate(rng, tpl, pool) {
  const letters = [...new Set(tpl)];
  const vals = rng.sample(pool, letters.length);
  return [...tpl].map((ch) => vals[letters.indexOf(ch)]);
}

/** A random unit of the given period whose distinct values fit in `pool`. */
function unitOfPeriod(rng, period, pool) {
  const ok = TEMPLATES[period].filter((t) => new Set(t).size <= pool.length);
  return unitFromTemplate(rng, rng.pick(ok), pool);
}

/** Values of a growing attribute: groups of [a, b x k] with k = k0, k0 + 1, k0 + 2, ... */
function growingValues(a, b, k0, len) {
  const out = [];
  for (let k = k0; out.length < len; k++) {
    out.push(a);
    for (let j = 0; j < k && out.length < len; j++) out.push(b);
  }
  return out;
}

/**
 * Every value a short repeating rule predicts at position `t`, for each period p up to half the row
 * that agrees with all known values. `vals` has null where the value is hidden.
 */
function periodicPredictions(vals, t) {
  const total = Math.max(vals.length, t + 1);
  const preds = new Set();
  for (let p = 1; p <= Math.floor(total / 2); p++) {
    const byPhase = new Map();
    let ok = true;
    vals.forEach((v, i) => {
      if (v === null || !ok) return;
      const k = i % p;
      if (byPhase.has(k) && byPhase.get(k) !== v) ok = false;
      else byPhase.set(k, v);
    });
    if (ok && byPhase.has(t % p)) preds.add(byPhase.get(t % p));
  }
  return preds;
}

/** Every value a growing-groups rule (k0 in 0..3, growth 1 or 2) predicts at position t. */
function growingPredictions(vals, t) {
  const known = vals.filter((v) => v !== null);
  const alphabet = [...new Set(known)];
  const preds = new Set();
  for (const a of alphabet) {
    for (const b of alphabet) {
      if (a === b) continue;
      for (let k0 = 0; k0 <= 3; k0++) {
        for (const g of [1, 2]) {
          const seq = [];
          for (let k = k0; seq.length < Math.max(t + 1, vals.length); k += g) {
            seq.push(a);
            for (let j = 0; j < k; j++) seq.push(b);
          }
          if (vals.every((v, i) => v === null || v === seq[i])) preds.add(seq[t]);
        }
      }
    }
  }
  return preds;
}

const itemKey = (it) => `${it.color}|${it.shape}|${it.fill}`;

/**
 * Data model of a color pattern. Fields: items (every position, the answer included), t (target position),
 * shownCount (positions drawn, the target included when it is in the middle), attrs (varying attributes with
 * their unit or growing rule), options (items), answer (index).
 */
export function colorPatternModel(rng, level) {
  return retry('color_patterns', () => colorTry(rng, level));
}

function colorTry(rng, level) {
  const kid = level <= 3;
  const colorPool = kid ? KID_COLORS : COLORS;
  const base = { color: rng.pick(colorPool), shape: rng.pick(kid ? ['circle', 'square', 'star', 'heart'] : CP_SHAPES), fill: 'solid' };
  const pools = { color: colorPool, shape: CP_SHAPES, fill: CP_FILLS };
  const attrs = {}; // key -> { unit, phase } or { grow: { a, b, k0 } }
  let mid = 0;
  let nOpts;
  let extra = rng.int(0, 2);

  const repeatAttrs = (keys, periods, randomPhase) => {
    keys.forEach((k, i) => {
      const unit = unitOfPeriod(rng, periods[i], pools[k]);
      attrs[k] = { unit, phase: randomPhase ? rng.int(0, unit.length - 1) : 0 };
    });
  };
  const growAttr = (key) => {
    const [a, b] = rng.sample(pools[key], 2);
    attrs[key] = { grow: { a, b, k0: rng.int(0, 1) } };
  };

  if (level <= 3) {
    const tpl = level === 1 ? 'AB' : level === 2 ? rng.pick(['AAB', 'ABB']) : rng.pick(['ABC', 'AABB']);
    const unit = unitFromTemplate(rng, tpl, colorPool);
    attrs.color = { unit, phase: 0 };
    if (rng.chance(level === 1 ? 0.5 : 0.3)) {
      // Each color always comes with its own shape: an extra cue for young children.
      const cs = [...new Set(unit)];
      const sh = rng.sample(['circle', 'square', 'star', 'heart', 'triangle'], cs.length);
      attrs.shape = { unit: unit.map((c) => sh[cs.indexOf(c)]), phase: 0 };
    }
    extra = level === 1 ? 0 : rng.int(0, tpl.length - 1);
    nOpts = level === 3 ? 4 : 3;
  } else if (level <= 5) {
    const pairs = level === 4 ? [[2, 3], [3, 2]] : [[2, 3], [3, 2], [3, 4], [4, 3], [2, 4]];
    repeatAttrs(['color', 'shape'], rng.pick(pairs), level === 5);
    mid = level === 5 ? 0.3 : 0;
    nOpts = level === 4 ? 4 : 5;
  } else if (level <= 7) {
    if (rng.chance(0.5)) {
      growAttr(rng.pick(['color', 'shape']));
      if (level === 7) repeatAttrs([attrs.color ? 'shape' : 'color'], [rng.pick([2, 3])], true);
      mid = level === 6 ? 0 : 0.5;
    } else {
      const pairs = level === 6 ? [[3, 4], [4, 3], [2, 3], [3, 2]] : [[3, 4], [4, 3], [3, 5], [5, 3], [4, 5]];
      repeatAttrs(['color', 'shape'], rng.pick(pairs), true);
      mid = level === 6 ? 1 : 0.6;
    }
    nOpts = 5;
  } else {
    const growing = level === 10 && rng.chance(0.4);
    if (growing) {
      const g = rng.pick(['color', 'shape']);
      growAttr(g);
      const others = ['color', 'shape', 'fill'].filter((k) => k !== g);
      repeatAttrs(others, rng.shuffle([2, 3]), true);
    } else {
      const periods = level === 8 ? rng.shuffle([2, 3, 4]) : rng.shuffle([3, 4, 5]);
      repeatAttrs(['color', 'shape', 'fill'], periods, true);
    }
    mid = level === 8 ? 0.4 : level === 9 ? 0.5 : 0.6;
    nOpts = level === 8 ? 5 : 6;
  }

  // Length of the row.
  const growKey = Object.keys(attrs).find((k) => attrs[k].grow);
  let total;
  if (growKey) {
    const k0 = attrs[growKey].grow.k0;
    const g3 = 3 + k0 * 3 + 3; // three groups: (1 + k0) + (2 + k0) + (3 + k0)
    total = rng.int(g3, Math.min(13, g3 + 3 + k0));
  } else {
    const maxP = Math.max(...Object.values(attrs).map((a) => a.unit.length));
    total = Math.min(12, 2 * maxP + extra);
  }
  // In the middle case the row has `total` places and one is hidden; otherwise `total` places are shown and the target is next.
  const isMid = rng.chance(mid);
  const t = isMid ? rng.int(Math.ceil(total / 3), total - 2) : total;

  const len = Math.max(total, t + 1) + 3;
  const valueRows = {};
  for (const k of ['color', 'shape', 'fill']) {
    const a = attrs[k];
    if (!a) valueRows[k] = Array(len).fill(base[k]);
    else if (a.grow) valueRows[k] = growingValues(a.grow.a, a.grow.b, a.grow.k0, len);
    else valueRows[k] = Array.from({ length: len }, (_, i) => a.unit[(i + a.phase) % a.unit.length]);
  }
  const itemAt = (i) => ({ color: valueRows.color[i], shape: valueRows.shape[i], fill: valueRows.fill[i] });
  const items = Array.from({ length: len }, (_, i) => itemAt(i));
  const answerItem = items[t];

  // The rule must be the only short rule that fits what is shown.
  for (const k of ['color', 'shape', 'fill']) {
    const vals = valueRows[k].slice(0, total).map((v, i) => (i === t ? null : v));
    const per = periodicPredictions(vals, t);
    if (attrs[k] && attrs[k].grow) {
      const gp = growingPredictions(vals, t);
      if (gp.size !== 1 || !gp.has(answerItem[k])) return null;
      if ([...per].some((v) => v !== answerItem[k])) return null;
    } else if (per.size !== 1 || !per.has(answerItem[k])) return null;
  }

  // Wrong options.
  const varying = Object.keys(attrs);
  const phaseErrors = [t - 1, t + 1, t + 2].filter((i) => i >= 0).map(itemAt);
  const altValues = (k) => {
    const a = attrs[k];
    const own = a.grow ? [a.grow.a, a.grow.b] : [...new Set(a.unit)];
    const vals = own.filter((v) => v !== answerItem[k]);
    if (kid || vals.length === 0) vals.push(rng.pick(pools[k].filter((v) => !own.includes(v))));
    return vals;
  };
  const one = [];
  for (const k of varying) for (const v of altValues(k)) one.push({ ...answerItem, [k]: v });
  const two = [];
  for (let i = 0; i < varying.length; i++) {
    for (let j = i + 1; j < varying.length; j++) {
      for (const v1 of altValues(varying[i])) for (const v2 of altValues(varying[j])) two.push({ ...answerItem, [varying[i]]: v1, [varying[j]]: v2 });
    }
  }
  const tiers = kid ? [phaseErrors, one] : two.length ? [phaseErrors, one, two] : [phaseErrors, one];
  const fallback = () => ({
    color: attrs.color ? rng.pick(pools.color) : base.color,
    shape: attrs.shape ? rng.pick(pools.shape) : base.shape,
    fill: attrs.fill ? rng.pick(pools.fill) : base.fill,
  });
  const wrongs = chooseWrongs(rng, tiers, nOpts - 1, itemKey, answerItem, fallback);
  if (wrongs.length < nOpts - 1) return null;
  const { options, answer } = shuffleIn(rng, answerItem, wrongs);
  return { level, attrs, base, items: items.slice(0, total + (isMid ? 0 : 1)), t, isMid, options, answer };
}

const itemWords = (it, showFill) => `${showFill ? FILL_WORD[it.fill] + ' ' : ''}${it.color} ${it.shape}`;

/** Render a color pattern model as a puzzle. */
export function renderColorPattern(m) {
  const showFill = !!m.attrs.fill;
  const n = m.items.length;
  const step = n > 11 ? 28 : 30;
  const r = n > 11 ? 10.5 : 11.5;
  const parts = [];
  for (let i = 0; i < n; i++) {
    const cx = 16 + i * step;
    if (i === m.t) parts.push(questionBox(cx - 13, 6, 26, 30));
    else parts.push(shape(m.items[i].shape, cx, 21, r, { color: m.items[i].color, fill: m.items[i].fill }));
  }
  const w = 32 + (n - 1) * step;
  const shownWords = m.items.slice(0, n).map((it, i) => (i === m.t ? 'question mark' : itemWords(it, showFill)));
  const stem = svg(w, 42, parts.join(''), `A row: ${shownWords.join(', ')}`);

  const options = m.options.map((it, i) => ({
    html: svg(60, 60, shape(it.shape, 30, 31, 21, { color: it.color, fill: it.fill })),
    label: `Answer ${LETTERS[i]}: ${itemWords(it, showFill)}`,
  }));

  const kid = m.level <= 3;
  const growKey = Object.keys(m.attrs).find((k) => m.attrs[k].grow);
  const prompt = m.isMid
    ? kid ? 'One is missing. Which one goes in the gap?' : 'Which piece is missing from the row?'
    : kid ? 'Look at the row. What comes next?' : 'Which piece comes next in the row?';

  let hint;
  if (kid) hint = 'Say the colors out loud. Which part keeps repeating?';
  else if (growKey) hint = 'Find where each group starts. How does each group change from the one before?';
  else if (Object.keys(m.attrs).length > 1) hint = `Look at one thing at a time: first the ${Object.keys(m.attrs).map((k) => ATTR_WORD[k]).join(', then the ')}. Each one repeats on its own.`;
  else hint = 'Find the smallest part that keeps repeating.';

  const sentences = [];
  for (const k of ['color', 'shape', 'fill']) {
    const a = m.attrs[k];
    if (!a) continue;
    const word = k === 'fill' ? (v) => FILL_WORD[v] : (v) => v;
    if (a.grow) {
      const { a: va, b: vb, k0 } = a.grow;
      const groups = [0, 1, 2].map((g) => [va, ...Array(k0 + g).fill(vb)].map(word).join(' '));
      sentences.push(`The ${ATTR_WORD[k]} come in groups that each start with ${word(va)} and have one more ${word(vb)} than the group before: ${groups.join(' / ')}, and so on.`);
    } else {
      const p = a.unit.length;
      const cycle = m.items.slice(0, p).map((it) => word(it[k]));
      sentences.push(`The ${ATTR_WORD[k]} repeat every ${p}: ${cycle.join(', ')}.`);
    }
  }
  sentences.push(`So the ${m.isMid ? 'missing' : 'next'} one is the ${itemWords(m.items[m.t], showFill)}.`);

  return { prompt, stem, options, answer: m.answer, hint, explanation: sentences.join(' '), layout: 'row' };
}

// ---------------------------------------------------------------------------------------------
// 2. Number series
// ---------------------------------------------------------------------------------------------

const PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97];

/** Terms 0..n-1 of a rule { kind, ... }. */
export function ruleTerms(rule, n) {
  const out = [];
  const r = rule;
  for (let i = 0; i < n; i++) {
    switch (r.kind) {
      case 'add': out.push(r.a + r.d * i); break;
      case 'mul': out.push(r.a * r.r ** i); break;
      case 'alt': out.push(i === 0 ? r.a : out[i - 1] + (i % 2 ? r.d1 : r.d2)); break;
      case 'grow': out.push(r.a + r.d0 * i + (r.e * i * (i - 1)) / 2); break;
      case 'square': out.push((r.n0 + i) ** 2 + r.c); break;
      case 'cube': out.push((r.n0 + i) ** 3 + r.c); break;
      case 'affine': out.push(i === 0 ? r.a : out[i - 1] * r.m + r.c); break;
      case 'fib': out.push(i === 0 ? r.a : i === 1 ? r.b : out[i - 1] + out[i - 2]); break;
      case 'diffmul': out.push(i === 0 ? r.a : out[i - 1] + r.d0 * r.r ** (i - 1)); break;
      case 'altops': {
        if (i === 0) { out.push(r.a); break; }
        const op = (i - 1) % 2 === 0 ? r.op1 : r.op2;
        out.push(op.k === 'add' ? out[i - 1] + op.v : out[i - 1] * op.v);
        break;
      }
      case 'inter': {
        const s = i % 2 === 0 ? r.even : r.odd;
        const j = Math.floor(i / 2);
        out.push(s.kind === 'add' ? s.a + s.d * j : s.a * s.r ** j);
        break;
      }
      case 'prime': out.push(PRIMES[r.k + i] + r.c); break;
      case 'primediff': out.push(i === 0 ? r.a : out[i - 1] + PRIMES[r.k + i - 1]); break;
      default: throw new Error(`unknown rule ${r.kind}`);
    }
  }
  return out;
}

const diffs = (t) => t.slice(1).map((x, i) => x - t[i]);
const allEq = (a) => a.every((x) => x === a[0]);
const near = (x, y) => Math.abs(x - y) < 1e-9;

// Rule families used to prove that a series has one answer. Each returns the next terms it predicts
// (empty when it does not fit). Each asks for enough terms that its fit is checked at least twice.
const fitArith = (t) => (t.length >= 3 && allEq(diffs(t)) ? [t.at(-1) + t[1] - t[0]] : []);
function fitGeom(t) {
  if (t.length < 3 || t[0] === 0 || t[1] === t[0]) return [];
  for (let i = 0; i + 1 < t.length; i++) if (t[i + 1] * t[0] !== t[i] * t[1]) return [];
  return [(t.at(-1) * t[1]) / t[0]];
}
function fitAltDiff(t) {
  if (t.length < 5) return [];
  const d = diffs(t);
  for (let i = 2; i < d.length; i++) if (d[i] !== d[i - 2]) return [];
  return [t.at(-1) + d[d.length - 2]];
}
function fitPoly(t, k, min) {
  if (t.length < min) return [];
  let d = t;
  const lasts = [];
  for (let j = 0; j < k; j++) {
    lasts.push(d.at(-1));
    d = diffs(d);
  }
  if (!allEq(d)) return [];
  let nxt = d[0];
  for (let j = k - 1; j >= 0; j--) nxt = lasts[j] + nxt;
  return [nxt];
}
const fitSimple = (s) => [...fitArith(s), ...fitGeom(s)];
function fitInter(t) {
  if (t.length < 6) return [];
  const ev = t.filter((_, i) => i % 2 === 0);
  const od = t.filter((_, i) => i % 2 === 1);
  const pe = fitSimple(ev);
  const po = fitSimple(od);
  if (!pe.length || !po.length) return [];
  return t.length % 2 === 0 ? pe : po;
}
function fitAffine(t) {
  if (t.length < 5 || t[1] === t[0]) return [];
  const a = (t[2] - t[1]) / (t[1] - t[0]);
  const b = t[1] - a * t[0];
  for (let i = 0; i + 1 < t.length; i++) if (!near(a * t[i] + b, t[i + 1])) return [];
  return [a * t.at(-1) + b];
}
function fitFib(t) {
  if (t.length < 4) return [];
  for (let i = 2; i < t.length; i++) if (t[i] !== t[i - 1] + t[i - 2]) return [];
  return [t.at(-1) + t.at(-2)];
}
function fitDiffGeom(t) {
  if (t.length < 5) return [];
  return fitGeom(diffs(t)).map((g) => t.at(-1) + g);
}
function fitAltOps(t) {
  if (t.length < 6) return [];
  const cands = (x, y) => {
    const c = [{ k: 'add', v: y - x }];
    if (x !== 0 && y % x === 0 && y / x !== 1) c.push({ k: 'mul', v: y / x });
    return c;
  };
  const apply = (op, x) => (op.k === 'add' ? x + op.v : x * op.v);
  const out = [];
  for (const o1 of cands(t[0], t[1])) {
    for (const o2 of cands(t[1], t[2])) {
      let ok = true;
      for (let i = 0; i + 1 < t.length && ok; i++) if (apply(i % 2 ? o2 : o1, t[i]) !== t[i + 1]) ok = false;
      if (ok) out.push(apply((t.length - 1) % 2 ? o2 : o1, t.at(-1)));
    }
  }
  return out;
}
const FITTERS = [fitArith, fitGeom, fitAltDiff, (t) => fitPoly(t, 2, 5), (t) => fitPoly(t, 3, 6), fitInter, fitAffine, fitFib, fitDiffGeom, fitAltOps];

/** Next terms predicted by every rule family that fits the terms. */
export function seriesPredictions(t) {
  return FITTERS.flatMap((f) => f(t));
}

/**
 * Values for the hidden term at index m that make some rule family fit the whole series.
 * Searches a window of whole numbers around the known terms.
 */
export function missingCandidates(terms, m) {
  const known = terms.filter((_, i) => i !== m);
  const lo = Math.min(...known);
  const hi = Math.max(...known);
  const span = hi - lo + 10;
  const out = [];
  const t = terms.slice();
  for (let v = Math.max(0, lo - span); v <= hi + span; v++) {
    t[m] = v;
    if (FITTERS.some((f) => f(t).length)) out.push(v);
  }
  return out;
}

const signed = (d) => (d >= 0 ? `+${d}` : `${d}`);
const opText = (op) => (op.k === 'add' ? (op.v >= 0 ? `add ${op.v}` : `take away ${-op.v}`) : `times ${op.v}`);

/** A plain description of a rule, and a hint that does not give it away. */
function ruleWords(r) {
  switch (r.kind) {
    case 'add':
      return { rule: r.d > 0 ? `Each number is ${r.d} more than the one before.` : `Each number is ${-r.d} less than the one before.`, hint: 'How much does each number change from the one before?' };
    case 'mul':
      return { rule: r.r === 2 ? 'Each number is double the one before.' : `Each number is ${r.r} times the one before.`, hint: 'The jumps get bigger. Try multiplying instead of adding.' };
    case 'alt':
      return { rule: `The steps take turns: ${signed(r.d1)}, then ${signed(r.d2)}, again and again.`, hint: 'Write down every jump. Do you see two jumps taking turns?' };
    case 'grow':
      return { rule: `The jumps grow by ${r.e} each time (${[0, 1, 2, 3].map((i) => signed(r.d0 + r.e * i)).join(', ')}, ...).`, hint: 'Write down the jumps between the numbers. How do the jumps change?' };
    case 'square':
      return { rule: `The numbers are ${r.n0} x ${r.n0}, ${r.n0 + 1} x ${r.n0 + 1}, ${r.n0 + 2} x ${r.n0 + 2}, and so on${r.c ? `, each ${r.c > 0 ? 'plus ' + r.c : 'minus ' + -r.c}` : ''}.`, hint: 'Think of numbers multiplied by themselves.' };
    case 'cube':
      return { rule: `The numbers are ${r.n0} x ${r.n0} x ${r.n0}, ${r.n0 + 1} x ${r.n0 + 1} x ${r.n0 + 1}, and so on${r.c ? `, each plus ${r.c}` : ''}.`, hint: 'The jumps grow fast. Think of a number times itself, times itself again.' };
    case 'affine':
      return { rule: `Each number is the one before times ${r.m}, then ${r.c >= 0 ? 'plus ' + r.c : 'minus ' + -r.c}.`, hint: 'Each number is a little more than a multiple of the one before.' };
    case 'fib':
      return { rule: 'Each number is the sum of the two numbers before it.', hint: 'Look at two numbers in a row and the number after them.' };
    case 'diffmul':
      return { rule: `The jumps are ${[0, 1, 2, 3].map((i) => r.d0 * r.r ** i).join(', ')}, ...: each jump is ${r.r === 2 ? 'double' : r.r + ' times'} the one before.`, hint: 'Write down the jumps between the numbers. How does each jump compare with the one before?' };
    case 'altops':
      return { rule: `The steps take turns: ${opText(r.op1)}, then ${opText(r.op2)}.`, hint: 'Two different steps take turns, and one of them is not adding.' };
    case 'inter': {
      const d = (s) => (s.kind === 'add' ? (s.d > 0 ? `goes up by ${s.d}` : `goes down by ${-s.d}`) : `is multiplied by ${s.r}`);
      return { rule: `Two series are mixed together. The 1st, 3rd, 5th, ... numbers: each ${d(r.even)}. The 2nd, 4th, 6th, ... numbers: each ${d(r.odd)}.`, hint: 'Cover every other number. Look at the two series one at a time.' };
    }
    case 'prime':
      return { rule: `The numbers are the prime numbers in order${r.c ? `, each plus ${r.c}` : ''} (a prime can only be divided by 1 and itself).`, hint: 'Which numbers can only be divided by 1 and by themselves?' };
    case 'primediff':
      return { rule: `The jumps are the prime numbers in order: ${PRIMES.slice(r.k, r.k + 4).map((p) => '+' + p).join(', ')}, ...`, hint: 'Write down the jumps. Do you know these numbers?' };
    default:
      throw new Error(r.kind);
  }
}

/** Pick a rule and the number of terms (target included) for a level. */
function pickNumberRule(rng, level) {
  const R = (lo, hi) => rng.int(lo, hi);
  switch (level) {
    case 1: return { rule: { kind: 'add', a: R(1, 4), d: 1 }, n: 5 };
    case 2: return rng.chance(0.5) ? { rule: { kind: 'add', a: R(1, 2), d: 2 }, n: 5 } : { rule: { kind: 'add', a: R(7, 10), d: -1 }, n: 5 };
    case 3: {
      const d = rng.pick([3, 5, 10]);
      return { rule: { kind: 'add', a: d * R(0, 4), d }, n: 5 };
    }
    case 4:
      if (rng.chance(0.3)) return { rule: { kind: 'mul', a: R(1, 5), r: 2 }, n: 6 };
      return rng.chance(0.25) ? { rule: { kind: 'add', a: R(50, 90), d: -R(2, 9) }, n: 6 } : { rule: { kind: 'add', a: R(1, 20), d: R(2, 9) }, n: 6 };
    case 5: {
      if (rng.chance(0.75)) {
        const d1 = R(2, 9);
        const d2 = rng.chance(0.6) ? -R(1, d1 - 1) : R(1, 9);
        if (d1 === d2) return null;
        return { rule: { kind: 'alt', a: R(1, 20), d1, d2 }, n: 7 };
      }
      return { rule: { kind: 'mul', a: R(1, 4), r: 3 }, n: 5 };
    }
    case 6:
      return { rule: { kind: 'grow', a: R(1, 15), d0: R(1, 4), e: rng.pick([1, 1, 2]) }, n: 6 };
    case 7:
      return rng.chance(0.5)
        ? { rule: { kind: 'square', n0: R(1, 6), c: rng.pick([0, 0, 1, -1, 2]) }, n: 6 }
        : { rule: { kind: 'affine', a: R(1, 5), m: rng.pick([2, 2, 3]), c: rng.pick([1, -1, 2, 3]) }, n: 6 };
    case 8: {
      const sub = (dec) => (dec ? { kind: 'add', a: R(30, 60), d: -R(2, 6) } : { kind: 'add', a: R(1, 20), d: R(2, 9) });
      const dec = rng.chance(0.5);
      return { rule: { kind: 'inter', even: sub(false), odd: sub(dec) }, n: rng.pick([7, 8]) };
    }
    case 9: {
      const k = rng.int(0, 2);
      if (k === 0) return { rule: { kind: 'fib', a: R(1, 6), b: R(2, 9) }, n: 7 };
      if (k === 1) return { rule: { kind: 'grow', a: R(1, 20), d0: R(1, 5), e: R(2, 4) }, n: 6 };
      return { rule: { kind: 'diffmul', a: R(1, 20), d0: R(1, 3), r: rng.pick([2, 3]) }, n: 6 };
    }
    default: {
      const k = rng.int(0, 4);
      if (k === 0) {
        const mul = { k: 'mul', v: rng.pick([2, 3]) };
        const add = { k: 'add', v: rng.pick([1, 2, 3, 4, 5, -1, -2]) };
        const [op1, op2] = rng.chance(0.5) ? [mul, add] : [add, mul];
        return { rule: { kind: 'altops', a: R(1, 6), op1, op2 }, n: 7 };
      }
      if (k === 1) return { rule: { kind: 'cube', n0: R(1, 3), c: rng.pick([0, 0, 1, 2]) }, n: 6 };
      if (k === 2) return { rule: { kind: 'prime', k: R(0, 4), c: rng.pick([0, 0, 1, 10]) }, n: 6 };
      if (k === 3) return { rule: { kind: 'primediff', a: R(1, 15), k: R(0, 2) }, n: 6 };
      return { rule: { kind: 'inter', even: { kind: 'mul', a: R(1, 3), r: 2 }, odd: { kind: 'add', a: R(5, 30), d: rng.pick([3, 4, 5, 6, 7, -3, -4]) } }, n: 8 };
    }
  }
}

/**
 * Data model of a number series. Fields: rule, terms (all shown terms with the answer at index t),
 * t (target index), isMid, dots (draw as dot groups), options (numbers), answer (index).
 */
export function numberSeriesModel(rng, level) {
  return retry('number_series', () => numberTry(rng, level));
}

function numberTry(rng, level) {
  const picked = pickNumberRule(rng, level);
  if (!picked) return null;
  const { rule, n } = picked;
  const terms = ruleTerms(rule, n + 1);
  const dots = level <= 2;
  const min = dots ? 1 : 0;
  const max = dots ? 10 : level <= 4 ? 200 : 2000;
  if (terms.slice(0, n).some((x) => x < min || x > max || !Number.isInteger(x))) return null;

  const midChance = { 6: 0.3, 7: 0.4, 8: 0.4, 9: 0.4, 10: 0.5 }[level] || 0;
  const isMid = rng.chance(midChance);
  const t = isMid ? rng.int(2, n - 2) : n - 1;
  const shown = terms.slice(0, n);
  const ans = shown[t];

  // Only one value may fit any rule family we know.
  if (isMid) {
    const c = missingCandidates(shown, t);
    if (c.some((v) => v !== ans)) return null;
  } else {
    const before = shown.slice(0, t);
    if (seriesPredictions(before).some((v) => v !== ans)) return null;
  }

  // Wrong options from typical mistakes.
  const s = shown;
  const tier0 = [];
  const tier1 = [ans + 1, ans - 1];
  if (isMid) {
    if (t >= 2) tier0.push(s[t - 1] + (s[t - 1] - s[t - 2]));
    if (t + 2 < n) tier0.push(s[t + 1] - (s[t + 2] - s[t + 1]));
    tier0.push(Math.round((s[t - 1] + s[t + 1]) / 2));
    tier0.push(s[t - 1] + (s[t + 1] - s[t]));
    tier1.push(ans + 2, ans - 2);
  } else {
    const p = s.slice(0, t);
    tier0.push(p.at(-1) + (p.at(-1) - p.at(-2))); // last jump repeated
    if (p.length >= 3) tier0.push(p.at(-1) + (p.at(-2) - p.at(-3))); // jump before last
    tier0.push(terms[t + 1]); // skipped one
    tier0.push(ans + (ans - p.at(-1)));
    if (!dots) tier0.push(p.at(-1) * 2, p.at(-1) + p.at(-2));
  }
  const nOpts = level <= 2 ? 3 : level <= 5 ? 4 : level <= 8 ? 5 : 6;
  const ok = (v) => Number.isInteger(v) && v >= min && v <= (dots ? 10 : Infinity);
  const fallback = () => ans + rng.pick([-1, 1]) * rng.int(1, dots ? 4 : Math.max(5, Math.ceil(Math.abs(ans) * 0.2)));
  const wrongs = chooseWrongs(rng, [tier0.filter(ok), tier1.filter(ok)], nOpts - 1, String, ans, () => {
    const v = fallback();
    return ok(v) ? v : null;
  });
  if (wrongs.length < nOpts - 1) return null;
  const { options, answer } = shuffleIn(rng, ans, wrongs);
  return { level, rule, terms: shown, t, isMid, dots, options, answer };
}

/** Dots for a number up to 10, in rows of 5 (like a ten frame), centered at (cx, cy). */
function dotGroup(cx, cy, n, r = 4.2) {
  const gap = r * 2.7;
  const rows = Math.ceil(n / 5);
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = Math.floor(i / 5);
    const inRow = row < rows - 1 ? 5 : n - 5 * (rows - 1);
    const x = cx + ((i % 5) - (inRow - 1) / 2) * gap;
    const y = cy + (row - (rows - 1) / 2) * gap;
    out.push(`<circle cx="${Math.round(x * 10) / 10}" cy="${Math.round(y * 10) / 10}" r="${r}" fill="${col('blue')}" stroke="${INK}" stroke-width="1.2"/>`);
  }
  return out.join('');
}

/** Render a number series model as a puzzle. */
export function renderNumberSeries(m) {
  const n = m.terms.length;
  const parts = [];
  let x = 4;
  const H = m.dots ? 46 : 40;
  for (let i = 0; i < n; i++) {
    const w = m.dots ? 66 : Math.max(42, 13 * String(m.terms[i]).length + 18);
    if (i === m.t) parts.push(questionBox(x, 3, w, H));
    else {
      parts.push(rect(x, 3, w, H, { rx: 8, stroke: LINE, sw: 1.5, fill: PAPER }));
      parts.push(m.dots ? dotGroup(x + w / 2, 3 + H / 2, m.terms[i]) : text(x + w / 2, 3 + H / 2, m.terms[i], { size: 20 }));
    }
    x += w + 7;
  }
  const label = m.terms.map((v, i) => (i === m.t ? 'question mark' : m.dots ? plural(v, 'dot') : v)).join(', ');
  const stem = svg(x - 3, H + 6, parts.join(''), m.dots ? `Groups of dots: ${label}` : `Numbers: ${label}`);
  const options = m.options.map((v, i) => ({
    html: m.dots ? svg(72, 50, dotGroup(36, 25, v, 4.8), plural(v, 'dot')) : numberOption(v),
    label: `Answer ${LETTERS[i]}: ${m.dots ? plural(v, 'dot') : v}`,
  }));
  const words = ruleWords(m.rule);
  const kid = m.level <= 3;
  let prompt;
  if (m.dots) prompt = 'Count the dots in each box. How many dots come next?';
  else if (m.isMid) prompt = 'Which number is missing?';
  else prompt = kid ? 'What number comes next?' : 'Which number comes next in the series?';
  const what = m.dots ? plural(m.terms[m.t], 'dot') : m.terms[m.t];
  const explanation = `${words.rule} So the ${m.isMid ? 'missing number' : 'next one'} is ${what}.`;
  const hint = m.dots ? 'Count the dots in each box. Does each box have more or fewer than the one before?' : words.hint;
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: 'row' };
}

// ---------------------------------------------------------------------------------------------
// 3. Picture series
// ---------------------------------------------------------------------------------------------

// The 8 outer cells of a 3x3 frame, clockwise from the top-left corner.
const RING = [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1]];
const MARKERS = [
  { shape: 'circle', color: 'red' },
  { shape: 'triangle', color: 'blue' },
  { shape: 'star', color: 'yellow' },
  { shape: 'square', color: 'green' },
  { shape: 'heart', color: 'purple' },
];

/** State of an element at frame f: start plus the sum of its steps a, a + b, a + 2b, ... */
export function elementState(el, f) {
  const s = el.s0 + el.a * f + (el.b * f * (f - 1)) / 2;
  return el.M ? mod(s, el.M) : s;
}

/** Signed step on a cycle of M, in the range -M/2 < d <= M/2. */
const signedStep = (d, M) => {
  const x = mod(d, M);
  return x > M / 2 ? x - M : x;
};

/**
 * Every next state that a simple step rule predicts from the shown states of one element:
 * a constant step, steps that grow by a constant, or two steps taking turns (all on a cycle of M, or plain counts if M is 0).
 */
export function stepPredictions(states, M) {
  const norm = (x) => (M ? mod(x, M) : x);
  const d = diffs(states).map(norm);
  const preds = new Set();
  const last = states.at(-1);
  if (d.length >= 2 && allEq(d)) preds.add(norm(last + d[0]));
  if (d.length >= 3) {
    const dd = diffs(d).map(norm);
    if (allEq(dd)) preds.add(norm(last + d.at(-1) + dd[0]));
    let alt = true;
    for (let i = 2; i < d.length; i++) if (d[i] !== d[i - 2]) alt = false;
    if (alt) preds.add(norm(last + d[d.length - 2]));
  }
  return preds;
}

const ARROW_WORDS = { 1: 'an eighth of a turn', 2: 'a quarter turn', 3: 'three eighths of a turn', 4: 'half a turn' };

/** Pick the moving elements for a level. Each: { type, M, s0, a, b, shape?, color? }. */
function pickElements(rng, level) {
  const dir = () => (rng.chance(0.5) ? 1 : -1);
  const markers = rng.shuffle(MARKERS);
  let mi = 0;
  const marker = (a, b = 0, s0 = rng.int(0, 7)) => ({ type: 'marker', M: 8, s0, a, b, ...markers[mi++] });
  const shade = (a, b = 0, s0 = rng.int(0, 7)) => ({ type: 'shade', M: 8, s0, a, b, color: 'orange' });
  const arrowEl = (a, b = 0) => ({ type: 'arrow', M: 8, s0: rng.int(0, 7), a, b });
  const sides = () => ({ type: 'sides', M: 0, s0: 3, a: 1, b: 0, color: 'green' });
  const constStep = () => dir() * rng.pick([1, 1, 2, 3]);
  const growStep = () => {
    const d = dir();
    return { a: d * rng.pick([1, 1, 2]), b: d };
  };
  const center = (allowSides) => {
    const k = rng.int(0, allowSides ? 2 : 1);
    return k === 0 ? arrowEl(constStep()) : k === 1 ? shade(constStep()) : sides();
  };
  switch (level) {
    case 1: return { els: [marker(2, 0, 2 * rng.int(0, 3))], frames: 4 };
    case 2: {
      const k = rng.int(0, 2);
      return { els: [k === 0 ? { ...arrowEl(2), s0: 2 * rng.int(0, 3) } : k === 1 ? shade(2, 0, 2 * rng.int(0, 3)) : marker(1)], frames: 4 };
    }
    case 3: {
      const k = rng.int(0, 3);
      if (k === 0) return { els: [sides()], frames: 3 };
      return { els: [k === 1 ? arrowEl(rng.pick([1, 2])) : marker(rng.pick([1, 2, -1]))], frames: 4 };
    }
    case 4: {
      const k = rng.int(0, 2);
      return { els: [k === 0 ? marker(constStep()) : k === 1 ? arrowEl(constStep()) : shade(constStep())], frames: 4 };
    }
    case 5: return { els: [marker(constStep()), center(true)], frames: 4 };
    case 6: {
      const a1 = constStep();
      let a2 = constStep();
      while (a2 === a1) a2 = constStep();
      return { els: [marker(a1), rng.chance(0.5) ? marker(a2) : shade(a2)], frames: 5 };
    }
    case 7: return { els: [marker(constStep()), marker(constStep()), center(true)], frames: 5 };
    case 8: {
      const g = growStep();
      return { els: rng.shuffle([marker(g.a, g.b), marker(constStep()), center(false)]), frames: 5 };
    }
    case 9: {
      const g = growStep();
      return { els: [marker(g.a, g.b), marker(constStep()), shade(constStep()), arrowEl(constStep())], frames: 5 };
    }
    default: {
      const g1 = growStep();
      const g2 = growStep();
      return { els: [marker(g1.a, g1.b), marker(constStep()), shade(constStep()), arrowEl(g2.a, g2.b)], frames: 5 };
    }
  }
}

const stateKey = (st) => st.join(',');

/**
 * Data model of a picture series. Fields: els (moving elements), frames (number shown), states
 * (states[f][e] for frames 0..frames, the last one is the answer), options (state lists), answer (index).
 */
export function pictureSeriesModel(rng, level) {
  return retry('picture_series', () => pictureTry(rng, level));
}

function pictureTry(rng, level) {
  const { els, frames } = pickElements(rng, level);
  const states = Array.from({ length: frames + 1 }, (_, f) => els.map((el) => elementState(el, f)));
  const ans = states[frames];
  // Every element must move, and its rule must be the only simple rule that fits.
  for (let e = 0; e < els.length; e++) {
    const el = els[e];
    const seq = states.slice(0, frames).map((s) => s[e]);
    if (el.M && diffs(seq).some((d) => mod(d, el.M) === 0)) return null;
    const p = stepPredictions(seq, el.M);
    if (p.size !== 1 || !p.has(ans[e])) return null;
  }
  // Two markers or the arrow must not look the same in two frames in a row by accident: fine, they differ in kind.

  // Wrong options: one element makes a typical mistake, or two elements do.
  const prev = states[frames - 1];
  const alts = els.map((el, e) => {
    const norm = (x) => (el.M ? mod(x, el.M) : x);
    const step = el.M ? signedStep(ans[e] - prev[e], el.M) : ans[e] - prev[e];
    const u = step >= 0 ? 1 : -1;
    const lastStep = el.M ? signedStep(prev[e] - states[frames - 2][e], el.M) : prev[e] - states[frames - 2][e];
    const list = [prev[e], norm(ans[e] + u), norm(ans[e] - u), norm(prev[e] - step), norm(prev[e] + lastStep)];
    return [...new Set(list)].filter((v) => v !== ans[e] && (el.M || v >= 3));
  });
  const one = [];
  els.forEach((_, e) => alts[e].forEach((v) => one.push(ans.map((x, j) => (j === e ? v : x)))));
  const two = [];
  for (let i = 0; i < els.length; i++) {
    for (let j = i + 1; j < els.length; j++) {
      for (const vi of alts[i]) for (const vj of alts[j]) two.push(ans.map((x, k) => (k === i ? vi : k === j ? vj : x)));
    }
  }
  const nOpts = level <= 2 ? 3 : level <= 4 ? 4 : level <= 7 ? 5 : 6;
  const fallback = () => els.map((el, e) => (el.M ? rng.int(0, el.M - 1) : Math.max(3, ans[e] + rng.int(-2, 2))));
  const wrongs = chooseWrongs(rng, two.length ? [one, two] : [one], nOpts - 1, stateKey, ans, fallback);
  if (wrongs.length < nOpts - 1) return null;
  const { options, answer } = shuffleIn(rng, ans, wrongs);
  return { level, els, frames, states, options, answer };
}

/** Markup of one frame at (x, y) with side `size` for a list of element states. */
function frameMarkup(x, y, size, els, st) {
  const c = size / 3;
  const out = [rect(x, y, size, size, { fill: PAPER, stroke: INK, sw: 1.6, rx: 4 })];
  els.forEach((el, e) => {
    if (el.type !== 'shade') return;
    const [gx, gy] = RING[st[e]];
    out.push(`<rect x="${x + gx * c}" y="${y + gy * c}" width="${c}" height="${c}" fill="${col(el.color)}" fill-opacity="0.55"/>`);
  });
  for (let i = 1; i < 3; i++) {
    out.push(line(x + i * c, y, x + i * c, y + size, { color: LINE, sw: 1 }));
    out.push(line(x, y + i * c, x + size, y + i * c, { color: LINE, sw: 1 }));
  }
  const cx = x + 1.5 * c;
  const cy = y + 1.5 * c;
  els.forEach((el, e) => {
    if (el.type === 'arrow') {
      const ang = ((st[e] * 45 - 90) * Math.PI) / 180;
      const L = c * 0.42;
      out.push(arrow(cx - L * Math.cos(ang), cy - L * Math.sin(ang), cx + L * Math.cos(ang), cy + L * Math.sin(ang), { sw: Math.max(2, c / 12), head: c * 0.3 }));
    } else if (el.type === 'sides') {
      out.push(`<polygon points="${regPoints(st[e], cx, cy, c * 0.42)}" fill="${col(el.color)}" stroke="${INK}" stroke-width="1.5"/>`);
    }
  });
  // Markers: when several share a cell, place them side by side.
  const byCell = new Map();
  els.forEach((el, e) => {
    if (el.type !== 'marker') return;
    if (!byCell.has(st[e])) byCell.set(st[e], []);
    byCell.get(st[e]).push(el);
  });
  const OFF = { 1: [[0, 0]], 2: [[-0.22, 0], [0.22, 0]], 3: [[-0.22, -0.2], [0.22, -0.2], [0, 0.22]] };
  for (const [pos, list] of byCell) {
    const [gx, gy] = RING[pos];
    const r = list.length === 1 ? c * 0.3 : c * 0.19;
    list.forEach((el, k) => {
      const [ox, oy] = OFF[list.length][k];
      out.push(shape(el.shape, x + (gx + 0.5 + ox) * c, y + (gy + 0.5 + oy) * c, r, { color: el.color, sw: 1.3 }));
    });
  }
  return out.join('');
}

function elementName(el) {
  if (el.type === 'marker') return `the ${el.color} ${el.shape}`;
  if (el.type === 'shade') return 'the shaded square';
  if (el.type === 'arrow') return 'the arrow';
  return 'the shape';
}

function moveWords(el, frames, kid) {
  if (el.type === 'sides') return 'The shape gets one more side each time.';
  const dirWord = (s) => (s > 0 ? 'clockwise' : 'counterclockwise');
  const name = elementName(el);
  const Name = name[0].toUpperCase() + name.slice(1);
  if (el.b === 0) {
    const s = signedStep(el.a, 8);
    if (el.type === 'arrow') return `${Name} turns ${ARROW_WORDS[Math.abs(s)]} ${dirWord(s)} each time.`;
    if (kid) return `${Name} moves ${plural(Math.abs(s), 'step')} around the edge each time, ${s > 0 ? 'the way clock hands go' : 'the opposite way to clock hands'}.`;
    return `${Name} moves ${plural(Math.abs(s), 'step')} ${dirWord(s)} each time.`;
  }
  const steps = Array.from({ length: frames }, (_, i) => Math.abs(el.a + el.b * i));
  const shown = steps.slice(0, frames - 1).join(', then ');
  const unit = el.type === 'arrow' ? 'eighths of a turn' : 'steps';
  const verb = el.type === 'arrow' ? 'turns' : 'moves';
  return `${Name} ${verb} ${shown} ${unit} ${dirWord(el.a)}, so next it ${verb} ${steps[frames - 1]}.`;
}

/** Render a picture series model as a puzzle. */
export function renderPictureSeries(m) {
  const size = 60;
  const gap = 8;
  const parts = [];
  for (let f = 0; f < m.frames; f++) parts.push(frameMarkup(2 + f * (size + gap), 2, size, m.els, m.states[f]));
  parts.push(questionBox(2 + m.frames * (size + gap), 2, size, size));
  const w = 4 + (m.frames + 1) * size + m.frames * gap;
  const stem = svg(w, size + 4, parts.join(''), `${m.frames} pictures in a row, then a question mark`);
  const options = m.options.map((st, i) => ({
    html: svg(104, 104, frameMarkup(2, 2, 100, m.els, st)),
    label: `Answer ${LETTERS[i]}`,
  }));
  const kid = m.level <= 3;
  const only = m.els.length === 1 ? m.els[0] : null;
  let prompt;
  if (kid && only && only.type === 'marker') prompt = `The ${only.color} ${only.shape} moves each time. Where does it go next?`;
  else if (kid && only && only.type === 'sides') prompt = 'The shape changes each time. What comes next?';
  else if (kid) prompt = 'Look how the picture changes. What comes next?';
  else prompt = 'The pictures change step by step. Which picture comes next?';
  let hint;
  if (kid) hint = 'Look at the last two pictures. What changed? Do the same thing once more.';
  else if (m.els.some((el) => el.b !== 0)) hint = 'Follow one thing at a time. Count how far it moves each time: are the moves always the same size?';
  else if (m.els.length > 1) hint = 'Follow one thing at a time across all the pictures, then put them together.';
  else hint = 'Count how far it moves between two pictures in a row.';
  const explanation = m.els.map((el) => moveWords(el, m.frames, kid)).join(' ');
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: 'grid' };
}

// ---------------------------------------------------------------------------------------------

export default withHiddenModels([
  {
    id: 'color_patterns',
    name: 'Color patterns',
    family: 'patterns',
    /**
     * What comes next (or what is missing) in a row of colored shapes.
     * Levels: 1 AB; 2 AAB or ABB; 3 ABC or AABB (colors, sometimes with a matching shape); 4-5 color and shape
     * repeating with different periods (5 can hide a middle item); 6-7 growing groups (A B, A B B, ...) or two
     * cycles with a hidden middle item; 8-10 color, shape and filling repeating with three different periods
     * (up to 3, 4 and 5), or a growing group with two cycles at 10. Options: 3 at 1-2, up to 6 at 9-10.
     */
    generate: (rng, level) => renderColorPattern(colorPatternModel(rng, level)),
  },
  {
    id: 'number_series',
    name: 'Number series',
    family: 'patterns',
    /**
     * Next (or missing) number in a series. Levels: 1 +1 and 2 +2 or -1, both as dot groups; 3 count by 3, 5 or 10;
     * 4 +k or doubling; 5 alternating steps or x3; 6 growing steps; 7 squares or x2+1 style; 8 two interleaved series;
     * 9 Fibonacci-like, second differences, or jumps that multiply; 10 alternating operations, cubes, primes,
     * prime jumps, or an interleaved add and multiply. A missing middle term appears from level 6.
     * Every series is checked so that no other rule family gives a different answer.
     */
    generate: (rng, level) => renderNumberSeries(numberSeriesModel(rng, level)),
  },
  {
    id: 'picture_series',
    name: 'Picture series',
    family: 'patterns',
    /**
     * A 3x3 picture changes step by step: markers move around the edge, a shaded square moves, an arrow turns,
     * a shape gains a side. Levels: 1-3 one element (corner jumps, quarter turns, one more side); 4 one element at
     * any speed or direction; 5-6 two elements; 7 three; 8 three with one growing step (1, 2, 3, ...);
     * 9 four with one growing; 10 four with two growing. Options: 3 at 1-2, up to 6 at 8-10.
     */
    generate: (rng, level) => renderPictureSeries(pictureSeriesModel(rng, level)),
  },
]);

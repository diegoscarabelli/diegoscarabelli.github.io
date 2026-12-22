// More pattern, grid and odd-one-out types:
//   letter_series     (patterns) letters, or letters with numbers, that follow a rule
//   number_analogies  (grids)    3 -> 6, 5 -> 10, 7 -> ? (CogAT style number pairs)
//   cyclic_grid       (grids)    each row is the row above, shifted (NNAT serial reasoning)
//   set_cards         (oddone)   SET style cards: complete a set, or find the card in no set
//   rewrite_rules     (patterns) bead rules: what the chain becomes, or which chain the rules can make
//   gray_steps        (patterns) faces that change exactly one thing at each step
// Every puzzle carries `meta` (plain data, hidden by core/hidden.js) so the tests can solve it again.
import { svg, shape, text, rect, line, arrow, questionBox, numberOption, col, paint, plural, INK, SUB, CELL, LINE, HOLE } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const LETTERS = 'ABCDEF';
const mod = (a, m) => ((a % m) + m) % m;
const r1 = (n) => Math.round(n * 10) / 10;

/** Put the answer among the wrong options in a random order. Returns { options, answer }. */
function shuffleIn(rng, answer, wrongs) {
  const all = rng.shuffle([{ v: answer, ok: true }, ...wrongs.map((v) => ({ v, ok: false }))]);
  return { options: all.map((o) => o.v), answer: all.findIndex((o) => o.ok) };
}

/**
 * Pick up to `n` wrong options. Tiers are lists of candidates built from typical mistakes; one candidate is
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
  for (let tries = 0; fallback && out.length < n && tries < 500; tries++) take(fallback());
  return out;
}

/** Retry a builder that returns null on a rejected draw. */
function retry(name, build) {
  for (let i = 0; i < 400; i++) {
    const m = build();
    if (m) return m;
  }
  throw new Error(`${name}: no valid puzzle after 400 tries`);
}

/**
 * True when the answer could be guessed without solving (the I-RAVEN flaw): for every attribute that varies
 * among the options, the answer's value is the single most common one.
 */
export function majorityGivesAway(options, answer, attrs) {
  let varied = 0;
  for (const a of attrs) {
    const counts = new Map();
    for (const o of options) counts.set(o[a], (counts.get(o[a]) || 0) + 1);
    if (counts.size < 2) continue;
    varied++;
    const mine = counts.get(options[answer][a]);
    for (const [v, c] of counts) if (v !== options[answer][a] && c >= mine) return false;
  }
  return varied > 0;
}

/** Join words as "a, b and c". */
function listWords(ws) {
  return ws.length <= 1 ? ws.join('') : `${ws.slice(0, -1).join(', ')} and ${ws.at(-1)}`;
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** Dots for a number up to 10, in rows of 5, centered at (cx, cy). */
function dotGroup(cx, cy, n, r = 4.4, color = 'blue') {
  const gap = r * 2.7;
  const rows = Math.ceil(n / 5);
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = Math.floor(i / 5);
    const inRow = row < rows - 1 ? 5 : n - 5 * (rows - 1);
    const x = cx + ((i % 5) - (inRow - 1) / 2) * gap;
    const y = cy + (row - (rows - 1) / 2) * gap;
    out.push(`<circle cx="${r1(x)}" cy="${r1(y)}" r="${r}" fill="${col(color)}" stroke="${INK}" stroke-width="1.2"/>`);
  }
  return out.join('');
}

// ---------------------------------------------------------------------------------------------
// 1. Letter series
// ---------------------------------------------------------------------------------------------

const ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
/** Signed step from letter a to letter b, going round the alphabet: -13 to 12. */
const sdiff = (a, b) => mod(b - a + 13, 26) - 13;
const lDiffs = (s) => s.slice(1).map((v, i) => sdiff(s[i], v));
const constant = (a) => a.every((x) => x === a[0]);

/** True when a letter index sequence follows one of the letter rules (same step, alternating, cycle of 3, growing, two series). */
export function letterSeqFits(seq) {
  const d = lDiffs(seq);
  if (d.length >= 2 && constant(d)) return true;
  if (d.length >= 4 && d.every((x, i) => x === d[i % 2])) return true;
  if (d.length >= 6 && d.every((x, i) => x === d[i % 3])) return true;
  if (d.length >= 3 && constant(lDiffs(d).map((x, i) => d[i + 1] - d[i]))) return true;
  if (seq.length >= 6) {
    const ev = seq.filter((_, i) => i % 2 === 0), od = seq.filter((_, i) => i % 2 === 1);
    if (constant(lDiffs(ev)) && constant(lDiffs(od))) return true;
  }
  return false;
}

/** True when a number sequence follows a number rule, alone or tied to the letters. */
export function numberSeqFits(nums, lets) {
  const d = nums.slice(1).map((v, i) => v - nums[i]);
  if (d.length >= 2 && constant(d)) return true;
  if (d.length >= 4 && d.every((x, i) => x === d[i % 2])) return true;
  if (d.length >= 3 && constant(d.slice(1).map((x, i) => x - d[i]))) return true;
  if (nums.length >= 3 && nums[0] > 0 && nums[1] % nums[0] === 0 && nums[1] / nums[0] >= 2 && nums.every((v, i) => i === 0 || v === nums[i - 1] * (nums[1] / nums[0]))) return true;
  if (nums.length >= 3 && constant(nums.map((v, i) => v - lets[i]))) return true;
  if (nums.length >= 3 && constant(nums.map((v, i) => v + lets[i]))) return true;
  return false;
}

/** Letter indexes that some rule explains at position t (the others fixed). */
function explainedLetters(seq, t) {
  const out = [];
  for (let c = 0; c < 26; c++) {
    const s = seq.slice();
    s[t] = c;
    if (letterSeqFits(s)) out.push(c);
  }
  return out;
}

/** Numbers that some rule explains at position t. */
function explainedNumbers(nums, lets, t, hi) {
  const out = [];
  for (let c = 0; c <= hi; c++) {
    const s = nums.slice();
    s[t] = c;
    if (numberSeqFits(s, lets)) out.push(c);
  }
  return out;
}

/** Letter steps for each rule: the step from term i to term i + 1. */
function letterStep(rule, i) {
  switch (rule.kind) {
    case 'step': return rule.d;
    case 'alt': return rule.ds[i % 2];
    case 'p3': return rule.ds[i % 3];
    case 'grow': return rule.d0 + rule.e * i;
    default: throw new Error(rule.kind);
  }
}

function letterTerms(rule, n) {
  if (rule.kind === 'inter') {
    return Array.from({ length: n }, (_, i) => (i % 2 === 0 ? rule.a + (i / 2) * rule.e1 : rule.b + ((i - 1) / 2) * rule.e2));
  }
  const out = [rule.a];
  for (let i = 1; i < n; i++) out.push(out[i - 1] + letterStep(rule, i - 1));
  return out;
}

function numberTerms(nr, lets) {
  return lets.map((l, i) => {
    switch (nr.kind) {
      case 'pos': return l + 1;
      case 'rev': return 26 - l;
      case 'add': return nr.a + nr.d * i;
      case 'grow': return nr.a + nr.d0 * i + (nr.e * i * (i - 1)) / 2;
      case 'double': return nr.a * 2 ** i;
      default: throw new Error(nr.kind);
    }
  });
}

const nz = (rng, lo, hi) => rng.pick([-1, 1]) * rng.int(lo, hi);

/** Letter rule and length for a level. */
function pickLetterRule(rng, level) {
  switch (level) {
    case 1: return { rule: { kind: 'step', d: 1 }, n: 4, wrap: false };
    case 2: return { rule: { kind: 'step', d: 1 }, n: 5, wrap: false };
    case 3: return { rule: { kind: 'step', d: rng.pick([-1, 2]) }, n: 5, wrap: false };
    case 4: return { rule: { kind: 'step', d: rng.pick([2, -2, 3]) }, n: 5, wrap: false };
    case 5: return rng.chance(0.5)
      ? { rule: { kind: 'step', d: rng.pick([3, -3, 4, -2]) }, n: 5, wrap: false }
      : { rule: { kind: 'alt', ds: rng.shuffle([1, 2]) }, n: 6, wrap: false };
    case 6: {
      if (rng.chance(0.5)) {
        const ds = [nz(rng, 1, 3), nz(rng, 1, 3)];
        return { rule: { kind: 'alt', ds }, n: 6, wrap: true };
      }
      return { rule: { kind: 'grow', d0: rng.pick([1, 2]), e: 1 }, n: 6, wrap: false };
    }
    case 7: {
      const k = rng.pick(['inter', 'grow', 'alt']);
      if (k === 'inter') return { rule: { kind: 'inter', e1: nz(rng, 1, 3), e2: nz(rng, 1, 3) }, n: 7, wrap: true };
      if (k === 'grow') return { rule: { kind: 'grow', d0: rng.pick([1, 2, -1, -2]), e: 0 }, n: 6, wrap: true, growSign: true };
      return { rule: { kind: 'alt', ds: [nz(rng, 1, 4), nz(rng, 2, 5)] }, n: 7, wrap: true };
    }
    case 8: {
      const k = rng.pick(['p3', 'inter', 'grow']);
      if (k === 'p3') return { rule: { kind: 'p3', ds: [nz(rng, 1, 3), nz(rng, 1, 4), nz(rng, 1, 3)] }, n: 8, wrap: true };
      if (k === 'inter') return { rule: { kind: 'inter', e1: nz(rng, 1, 4), e2: nz(rng, 2, 5) }, n: 8, wrap: true };
      return { rule: { kind: 'grow', d0: rng.pick([1, 2, 3]), e: 2 }, n: 6, wrap: true, growSign: true };
    }
    case 9: {
      if (rng.chance(0.4)) return { rule: { kind: 'grow', d0: rng.pick([1, 2]), e: rng.pick([1, 2]) }, n: 6, wrap: true, growSign: true };
      const lr = rng.chance(0.5) ? { kind: 'step', d: nz(rng, 2, 4) } : { kind: 'alt', ds: [nz(rng, 1, 3), nz(rng, 1, 4)] };
      return { rule: lr, n: 6, wrap: false, nums: rng.pick(['pos', 'add', 'double']) };
    }
    default: {
      if (rng.chance(0.3)) return { rule: { kind: 'inter', e1: nz(rng, 2, 5), e2: nz(rng, 1, 4) }, n: 8, wrap: true };
      const lr = rng.pick([{ kind: 'alt', ds: [nz(rng, 1, 4), nz(rng, 2, 5)] }, { kind: 'grow', d0: rng.pick([1, 2]), e: 1 }, { kind: 'p3', ds: [nz(rng, 1, 3), nz(rng, 1, 3), nz(rng, 1, 3)] }]);
      return { rule: lr, n: lr.kind === 'p3' ? 7 : 6, wrap: false, nums: rng.pick(['pos', 'rev', 'grow', 'add']) };
    }
  }
}

/**
 * Data model of a letter series. Fields: level, rule (letter rule), nr (number rule or null), lets (letter
 * indexes of every term, unwrapped), terms ({ l, n } with l in 0..25), t (hidden position), isMid, options
 * ({ l, n }), answer (index), wrapped (the series goes past Z or before A).
 */
export function letterSeriesModel(rng, level) {
  return retry('letter_series', () => letterTry(rng, level));
}

function letterTry(rng, level) {
  const cfg = pickLetterRule(rng, level);
  const rule = cfg.rule;
  if (rule.kind === 'alt' && (rule.ds[0] === rule.ds[1] || rule.ds[0] === -rule.ds[1])) return null;
  if (rule.kind === 'p3' && (new Set(rule.ds).size < 2 || rule.ds.reduce((a, b) => a + b) === 0)) return null;
  if (rule.kind === 'inter' && rule.e1 === rule.e2) return null;
  if (rule.kind === 'grow' && cfg.growSign) {
    // Growing jumps, forward or backward.
    if (rule.e === 0) rule.e = Math.sign(rule.d0);
    else rule.e *= Math.sign(rule.d0) || 1;
  }
  const n = cfg.n;
  // Start letter: chosen so that unwrapped series stay inside A..Z when wrapping is not allowed.
  if (rule.kind === 'inter') {
    rule.a = rng.int(0, 25);
    rule.b = rng.int(0, 25);
  } else rule.a = rng.int(0, 25);
  let lets = letterTerms(rule, n);
  if (!cfg.wrap) {
    const lo = Math.min(...lets), hi = Math.max(...lets);
    if (hi - lo > 25) return null;
    const shift = rng.int(-lo, 25 - hi);
    lets = lets.map((v) => v + shift);
    if (rule.kind === 'inter') { rule.a += shift; rule.b += shift; } else rule.a += shift;
    if (level <= 2 && Math.max(...lets) > 14) return null; // keep the first letters for young children
  }
  const steps = lDiffs(lets.map((v) => mod(v, 26)));
  if (steps.some((d) => d === 0)) return null;
  if (rule.kind !== 'inter' && steps.some((d, i) => Math.abs(lets[i + 1] - lets[i]) > 12)) return null;
  const wrapped = lets.some((v) => v < 0 || v > 25);
  const L = lets.map((v) => mod(v, 26));
  let nr = null;
  let N = null;
  if (cfg.nums) {
    const k = cfg.nums;
    if (k === 'add') nr = { kind: 'add', a: rng.int(1, 9), d: rng.pick([2, 3, 4, 5, 10]) };
    else if (k === 'double') nr = { kind: 'double', a: rng.int(1, 3) };
    else if (k === 'grow') nr = { kind: 'grow', a: rng.int(1, 5), d0: rng.int(1, 3), e: 1 };
    else nr = { kind: k };
    N = numberTerms(nr, L);
  }
  const isMid = level === 2 ? rng.chance(0.5) : level >= 5 && rng.chance(level >= 8 ? 0.4 : 0.25);
  const t = isMid ? rng.int(level === 2 ? 1 : 2, n - 2) : n - 1;
  const ex = explainedLetters(L, t);
  if (ex.length !== 1 || ex[0] !== L[t]) return null;
  if (N) {
    const hi = Math.max(...N) * 2 + 30;
    const exN = explainedNumbers(N, L, t, hi);
    if (exN.length !== 1 || exN[0] !== N[t]) return null;
  }
  const terms = L.map((l, i) => ({ l, n: N ? N[i] : null }));
  const ans = terms[t];

  // Wrong letters from typical mistakes.
  const prev = t > 0 ? L[t - 1] : null;
  const dIn = sdiff(L[t - 1], L[t]);
  const letterWrongs = [
    [mod(L[t] + 1, 26), mod(L[t] - 1, 26)],
    [mod(prev - dIn, 26), mod(prev + Math.sign(dIn), 26)],
    [mod(L[t] + Math.sign(dIn), 26), mod(L[t] - 2 * Math.sign(dIn), 26), mod(L[t] + 2, 26)],
  ];
  if (rule.kind === 'alt' || rule.kind === 'p3') letterWrongs.push(rule.ds.map((d) => mod(prev + d, 26)));
  if (rule.kind === 'inter') letterWrongs.push([mod(prev + (t % 2 ? rule.e1 : rule.e2), 26), mod(L[t - 2] + 0, 26)]);
  if (isMid) letterWrongs.push([L[t - 1], L[t + 1]]);
  if (rule.kind === 'grow') letterWrongs.push([mod(prev + sdiff(L[t - 2], L[t - 1]), 26)]);

  const nOpts = level <= 2 ? 3 : level <= 6 ? 4 : level <= 8 ? 5 : rng.pick([5, 6]);
  let options;
  let answer;
  if (!N) {
    const wrongs = chooseWrongs(rng, letterWrongs, nOpts - 1, (x) => x, L[t], () => rng.int(0, 25));
    ({ options, answer } = shuffleIn(rng, L[t], wrongs));
    options = options.map((l) => ({ l, n: null }));
  } else {
    // Letter and number: wrong options built as a tree, so neither part alone gives the answer away.
    const dn = N[t] - N[t - 1];
    const nWrongs = [...new Set([N[t] + 1, N[t] - 1, N[t - 1] - dn, N[t - 1] + 1, N[t] + 2, L[t], L[t] + 2, 27 - L[t]].filter((v) => v >= 0 && v !== N[t]))];
    const lWrongs = [...new Set(letterWrongs.flat().filter((v) => v !== L[t]))];
    let tries = 0;
    for (;;) {
      if (++tries > 60) return null;
      const ls = rng.sample(lWrongs, 2), ns = rng.sample(nWrongs, 2);
      const pool = [
        { l: ls[0], n: N[t] }, { l: ls[0], n: ns[0] }, { l: L[t], n: ns[0] },
        { l: ls[1], n: ns[0] }, { l: ls[1], n: N[t] }, { l: L[t], n: ns[1] },
      ].slice(0, nOpts - 1);
      ({ options, answer } = shuffleIn(rng, ans, pool));
      const keys = options.map((o) => `${o.l}|${o.n}`);
      if (new Set(keys).size !== keys.length) continue;
      if (!majorityGivesAway(options, answer, ['l', 'n'])) break;
    }
  }
  return { level, rule, nr, lets, terms, t, isMid, options, answer, wrapped, kid: level <= 3 };
}

const termText = (it) => `${ALPHA[it.l]}${it.n === null ? '' : it.n}`;
const jumpWord = (d) => (Math.abs(d) === 1 ? `1 letter ${d > 0 ? 'forward' : 'back'}` : `${Math.abs(d)} letters ${d > 0 ? 'forward' : 'back'}`);

function letterRuleWords(m) {
  const r = m.rule;
  let s;
  switch (r.kind) {
    case 'step':
      if (r.d === 1) s = 'Each letter comes right after the one before it in the alphabet.';
      else if (r.d === -1) s = 'The letters go backward in the alphabet, one at a time.';
      else s = `Each letter is ${jumpWord(r.d)} from the one before${Math.abs(r.d) === 2 ? ', skipping one letter' : ''}.`;
      break;
    case 'alt': s = `The jumps take turns: ${jumpWord(r.ds[0])}, then ${jumpWord(r.ds[1])}.`; break;
    case 'p3': s = `The jumps repeat in threes: ${r.ds.map(jumpWord).join(', then ')}.`; break;
    case 'grow': {
      const js = [0, 1, 2, 3].map((i) => Math.abs(r.d0 + r.e * i));
      s = `The jumps grow each time: ${js.join(', ')} letters ${r.d0 > 0 ? 'forward' : 'back'}, and so on.`;
      break;
    }
    case 'inter': s = `Two series take turns. The 1st, 3rd, 5th letters go ${jumpWord(r.e1)} each time; the 2nd, 4th, 6th go ${jumpWord(r.e2)}.`; break;
    default: throw new Error(r.kind);
  }
  if (m.wrapped) s += ' After Z the alphabet starts again at A.';
  if (m.nr) {
    const nr = m.nr;
    const ns = {
      pos: 'Each number is the place of its letter in the alphabet (A is 1, B is 2).',
      rev: 'Each number counts the letter from the end of the alphabet (Z is 1, Y is 2).',
      add: `The numbers go up by ${nr.d} each time.`,
      double: 'Each number is double the one before.',
      grow: `The numbers go up by ${nr.d0}, then ${nr.d0 + 1}, then ${nr.d0 + 2}, and so on.`,
    }[nr.kind];
    s += ` ${ns}`;
  }
  return s;
}

/** Render a letter series model as a puzzle. */
export function renderLetterSeries(m) {
  const n = m.terms.length;
  const pairs = m.terms.some((it) => it.n !== null);
  const W = pairs ? 52 : m.kid ? 46 : 40;
  const H = m.kid ? 52 : 42;
  const KIDC = ['red', 'blue', 'green', 'purple', 'orange', 'red', 'blue'];
  const parts = [];
  let x = 4;
  for (let i = 0; i < n; i++) {
    if (i === m.t) parts.push(questionBox(x, 3, W, H));
    else {
      parts.push(rect(x, 3, W, H, { rx: 8, fill: CELL, stroke: m.kid ? `var(--pz-${KIDC[i]}-line)` : LINE, sw: m.kid ? 3 : 1.5 }));
      parts.push(text(x + W / 2, 3 + H / 2, termText(m.terms[i]), { size: m.kid ? 28 : 22 }));
    }
    x += W + 7;
  }
  let h = H + 6;
  const w = Math.max(x - 3, m.kid ? 340 : 0);
  if (m.kid) {
    // The alphabet as a help strip for young children.
    const step = 330 / 26;
    for (let i = 0; i < 26; i++) parts.push(text(6 + step * (i + 0.5), H + 26, ALPHA[i], { size: 11, weight: 600, color: SUB }));
    h += 30;
  }
  const label = m.terms.map((it, i) => (i === m.t ? 'question mark' : termText(it))).join(', ');
  const stem = svg(w, h, parts.join(''), `Series: ${label}`);
  const options = m.options.map((o, i) => ({ html: numberOption(termText(o)), label: `Answer ${LETTERS[i]}: ${termText(o)}` }));
  let prompt;
  if (m.kid) prompt = m.isMid ? 'Which letter is missing?' : 'Which letter comes next?';
  else if (m.nr) prompt = m.isMid ? 'Which letter and number are missing from the series?' : 'Which letter and number come next in the series?';
  else prompt = m.isMid ? 'Which letter is missing from the series?' : 'Which letter comes next in the series?';
  let hint;
  if (m.kid) hint = 'Say the alphabet. Find the last letter, then look at the letter next to it.';
  else if (m.rule.kind === 'inter') hint = 'Look at every other letter: the 1st, 3rd and 5th, then the 2nd, 4th and 6th.';
  else if (m.nr) hint = 'Solve the letters and the numbers separately. Count how many letters each step jumps.';
  else hint = 'Count how many letters each step jumps, forward or back. Do the jumps repeat or grow?';
  const what = termText(m.terms[m.t]);
  const explanation = `${letterRuleWords(m)} So the ${m.isMid ? 'missing one' : 'next one'} is ${what}.`;
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: 'row', meta: m };
}

// ---------------------------------------------------------------------------------------------
// 2. Number analogies
// ---------------------------------------------------------------------------------------------

const isInt = (v) => Number.isInteger(v);

/**
 * Rule families: `c` is the complexity (1 one step, 2 two steps or times itself, 3 harder),
 * fit(examples) finds the parameters from the example pairs (or null), f(p, x) applies the rule (null if not whole).
 */
const NA_FAMILIES = [
  { id: 'add', c: 1, fit: ([[x, y]]) => (y !== x ? { k: y - x } : null), f: (p, x) => x + p.k },
  { id: 'mul', c: 1, fit: ([[x, y]]) => (x !== 0 && isInt(y / x) && y / x >= 2 ? { k: y / x } : null), f: (p, x) => x * p.k },
  { id: 'div', c: 1, fit: ([[x, y]]) => (y !== 0 && isInt(x / y) && x / y >= 2 ? { k: x / y } : null), f: (p, x) => (isInt(x / p.k) ? x / p.k : null) },
  {
    id: 'aff', c: 2,
    fit: ([[x0, y0], [x1, y1]]) => { const a = (y1 - y0) / (x1 - x0); return isInt(a) && a !== 0 && a !== 1 ? { a, b: y0 - a * x0 } : null; },
    f: (p, x) => p.a * x + p.b,
  },
  {
    id: 'divadd', c: 2,
    fit: ([[x0, y0], [x1, y1]]) => { const a = (x1 - x0) / (y1 - y0); return isInt(a) && a >= 2 && isInt(x0 / a) ? { a, b: y0 - x0 / a } : null; },
    f: (p, x) => (isInt(x / p.a) ? x / p.a + p.b : null),
  },
  { id: 'subfrom', c: 2, fit: ([[x, y]]) => ({ k: x + y }), f: (p, x) => p.k - x },
  { id: 'sq', c: 2, fit: () => ({}), f: (p, x) => x * x },
  { id: 'sqb', c: 3, fit: ([[x, y]]) => ({ b: y - x * x }), f: (p, x) => x * x + p.b },
  { id: 'xnext', c: 3, fit: () => ({}), f: (p, x) => x * (x + 1) },
  { id: 'xprev', c: 3, fit: () => ({}), f: (p, x) => x * (x - 1) },
  { id: 'tri', c: 3, fit: () => ({}), f: (p, x) => (x * (x + 1)) / 2 },
];
const NA_FAM = Object.fromEntries(NA_FAMILIES.map((f) => [f.id, f]));

/** Every answer that a rule of complexity up to maxC, fitting all the examples, gives for x. */
export function analogyPredictions(examples, x, maxC) {
  const out = new Set();
  for (const fam of NA_FAMILIES) {
    if (fam.c > maxC) continue;
    const p = fam.fit(examples);
    if (!p) continue;
    if (!examples.every(([a, b]) => fam.f(p, a) === b)) continue;
    const v = fam.f(p, x);
    if (v !== null) out.add(v);
  }
  return out;
}

/** Rule for a level: { fam, p, form } where form picks the words for two-step rules. */
function pickAnalogyRule(rng, level) {
  const add = (lo, hi, neg) => ({ fam: 'add', p: { k: neg && rng.chance(0.4) ? -rng.int(lo, hi) : rng.int(lo, hi) } });
  switch (level) {
    case 1: return { ...add(1, 1), dots: true, max: 8 };
    case 2: return { ...add(1, 2, true), dots: true, max: 9 };
    case 3: return { ...add(2, 9, true), max: 20 };
    case 4: return rng.pick([{ fam: 'mul', p: { k: rng.pick([2, 3]) }, max: 40 }, { fam: 'div', p: { k: 2 }, max: 40 }, { ...add(5, 15, true), max: 40 }]);
    case 5: return rng.pick([{ fam: 'mul', p: { k: rng.int(2, 6) }, max: 80 }, { fam: 'div', p: { k: rng.int(2, 5) }, max: 80 }, { ...add(11, 40, true), max: 99 }]);
    case 6: return rng.pick([
      { fam: 'aff', p: { a: rng.pick([2, 3]), b: nz(rng, 1, 3) }, form: 'mulAdd', max: 60 },
      { fam: 'divadd', p: { a: 2, b: nz(rng, 1, 4) }, form: 'divAdd', max: 60 },
      { fam: 'sq', p: {}, max: 100, three: true },
    ]);
    case 7: return rng.pick([
      { fam: 'aff', p: { a: rng.int(2, 5), b: nz(rng, 1, 9) }, form: 'mulAdd', max: 99 },
      { fam: 'aff', p: { a: rng.int(2, 4), b: 0 }, form: 'addMul', max: 99 },
      { fam: 'subfrom', p: { k: rng.int(20, 60) }, max: 60 },
      { fam: 'divadd', p: { a: rng.int(2, 4), b: nz(rng, 1, 9) }, form: 'divAdd', max: 99 },
    ]);
    case 8: return rng.pick([
      { fam: 'aff', p: { a: rng.int(3, 9), b: nz(rng, 2, 15) }, form: 'mulAdd', max: 150 },
      { fam: 'aff', p: { a: rng.int(2, 5), b: 0 }, form: rng.pick(['addMul', 'subMul']), max: 150 },
      { fam: 'sqb', p: { b: nz(rng, 1, 9) }, max: 150, three: true },
      { fam: 'xnext', p: {}, max: 150, three: true },
    ]);
    case 9: return rng.pick([
      { fam: 'sqb', p: { b: nz(rng, 2, 20) }, max: 200, three: true },
      { fam: 'xprev', p: {}, max: 200, three: true },
      { fam: 'xnext', p: {}, max: 200, three: true },
      { fam: 'aff', p: { a: -rng.int(2, 4), b: rng.int(40, 90) }, form: 'subMul', max: 200 },
      { fam: 'divadd', p: { a: rng.int(3, 6), b: nz(rng, 5, 20) }, form: 'divAdd', max: 200 },
    ]);
    default: return rng.pick([
      { fam: 'sqb', p: { b: nz(rng, 5, 30) }, max: 300, three: true },
      { fam: 'tri', p: {}, max: 300, three: true },
      { fam: 'xprev', p: {}, max: 300, three: true },
      { fam: 'aff', p: { a: rng.int(6, 12), b: nz(rng, 10, 40) }, form: 'mulAdd', max: 300, three: true },
      { fam: 'aff', p: { a: rng.int(3, 7), b: 0 }, form: rng.pick(['addMul', 'subMul']), max: 300, three: true },
    ]);
  }
}

/** Plain words for a rule, as a verb phrase ("times 2, then add 1"). */
function analogyWords(r) {
  const { fam, p } = r;
  switch (fam) {
    case 'add': return p.k > 0 ? `add ${p.k}` : `take away ${-p.k}`;
    case 'mul': return p.k === 2 ? 'double it' : `times ${p.k}`;
    case 'div': return p.k === 2 ? 'halve it' : `divide by ${p.k}`;
    case 'aff': {
      if (r.form === 'addMul' || r.form === 'subMul') {
        const s = r.shift;
        return `${s > 0 ? `add ${s}` : `take away ${-s}`}, then times ${p.a}`;
      }
      if (p.a < 0) return `take ${-p.a} times the number away from ${p.b}`;
      return `times ${p.a}, then ${p.b > 0 ? `add ${p.b}` : `take away ${-p.b}`}`;
    }
    case 'divadd': return `${p.a === 2 ? 'halve it' : `divide by ${p.a}`}, then ${p.b > 0 ? `add ${p.b}` : `take away ${-p.b}`}`;
    case 'subfrom': return `take it away from ${p.k}`;
    case 'sq': return 'times itself';
    case 'sqb': return `times itself, then ${p.b > 0 ? `add ${p.b}` : `take away ${-p.b}`}`;
    case 'xnext': return 'times the next number up';
    case 'xprev': return 'times the number just below it';
    case 'tri': return 'add up all the numbers from 1 to it';
    default: throw new Error(fam);
  }
}

/**
 * Data model of a number analogy. Fields: level, rule ({ fam, p, form, shift }), examples ([[x, y], ...]),
 * x (the last input), dots, maxC (complexity checked), options (numbers), answer (index).
 */
export function numberAnalogyModel(rng, level) {
  return retry('number_analogies', () => analogyTry(rng, level));
}

function analogyTry(rng, level) {
  const r = pickAnalogyRule(rng, level);
  if (r.form === 'addMul' || r.form === 'subMul') {
    const s = r.form === 'addMul' ? rng.int(1, 6) : -rng.int(1, 6);
    r.shift = s;
    r.p = { a: r.p.a, b: r.p.a * s };
  }
  const fam = NA_FAM[r.fam];
  const nEx = r.three ? 3 : 2;
  const lo = r.dots ? 1 : 2;
  const hiX = r.dots ? 7 : Math.min(r.max, level <= 3 ? 15 : level <= 5 ? 30 : level <= 7 ? 25 : 20);
  // Inputs of divide rules are multiples of the divisor.
  const unit = r.fam === 'div' ? r.p.k : r.fam === 'divadd' ? r.p.a : 1;
  const xs = rng.sample(Array.from({ length: hiX - lo + 1 }, (_, i) => lo + i), nEx + 1).map((v) => v * unit);
  const ys = xs.map((x) => fam.f(r.p, x));
  if (ys.some((y) => y === null || y < 0 || y > r.max)) return null;
  if (xs.some((x) => x > r.max)) return null;
  if (r.dots && (ys.some((y) => y < 1 || y > 10) || xs.some((x) => x > 10))) return null;
  if (xs.slice(0, -1).some((x, i) => x === ys[i])) return null;
  const examples = xs.slice(0, nEx).map((x, i) => [x, ys[i]]);
  const x = xs[nEx];
  const ans = ys[nEx];
  const maxC = nEx === 3 ? 3 : Math.max(NA_FAM[r.fam].c, level >= 6 ? 2 : 1);
  const preds = analogyPredictions(examples, x, maxC);
  if (preds.size !== 1 || !preds.has(ans)) return null;
  const [[x0, y0]] = examples;

  // Wrong answers from typical mistakes.
  const tiers = [
    [x + (y0 - x0), isInt(y0 / x0) && x0 ? (x * y0) / x0 : null], // a rule that fits the first pair only
    [ans + 1, ans - 1],
    [],
    [examples.at(-1)[1], ans + 2, ans - 2],
  ];
  const p = r.p;
  if (r.fam === 'add') tiers[2].push(x - p.k, x + p.k + (p.k > 0 ? 1 : -1));
  if (r.fam === 'mul') tiers[2].push(x + p.k, x * (p.k + 1));
  if (r.fam === 'div') tiers[2].push(x - p.k, x * p.k);
  if (r.fam === 'aff') tiers[2].push(p.a * x, x + p.b, r.shift !== undefined ? p.a * x + r.shift : (x + p.b) * p.a);
  if (r.fam === 'divadd') tiers[2].push(x / p.a, (x + p.b) / p.a, x / p.a - p.b);
  if (r.fam === 'subfrom') tiers[2].push(y0 - x, p.k - x0, p.k + x);
  if (r.fam === 'sq') tiers[2].push(2 * x, x * x + 1, x * x - x);
  if (r.fam === 'sqb') tiers[2].push(x * x, x * x - p.b, 2 * x + p.b);
  if (r.fam === 'xnext') tiers[2].push(x * x, x * (x + 2), x * (x - 1));
  if (r.fam === 'xprev') tiers[2].push(x * x, x * (x + 1), (x - 1) * (x - 2));
  if (r.fam === 'tri') tiers[2].push(x * x, (x * (x - 1)) / 2, x * (x + 1));
  const okV = (v) => v !== null && isInt(v) && v >= (r.dots ? 1 : 0) && (!r.dots || v <= 10) && !preds.has(v);
  const clean = tiers.map((t) => t.filter(okV));
  const nOpts = level <= 2 ? 3 : level <= 4 ? 4 : level <= 8 ? 5 : 6;
  const wrongs = chooseWrongs(rng, clean, nOpts - 1, (v) => v, ans, () => {
    const v = ans + rng.int(-Math.max(3, Math.ceil(ans / 5)), Math.max(3, Math.ceil(ans / 5)));
    return okV(v) ? v : null;
  });
  if (wrongs.length < nOpts - 1) return null;
  const { options, answer } = shuffleIn(rng, ans, wrongs);
  return { level, rule: r, examples, x, dots: !!r.dots, maxC, options, answer };
}

/** Render a number analogy model as a puzzle. */
export function renderNumberAnalogy(m) {
  const rows = [...m.examples, [m.x, null]];
  const rowH = m.dots ? 62 : 46;
  const boxW = m.dots ? 90 : Math.max(56, 14 * Math.max(...rows.flat().filter((v) => v !== null).map((v) => String(v).length)) + 24);
  const gapA = 56;
  const W = boxW * 2 + gapA + 8;
  const parts = [];
  rows.forEach(([a, b], i) => {
    const y = 4 + i * (rowH + 8);
    const box = (bx, v) => {
      if (v === null) return questionBox(bx, y, boxW, rowH);
      return rect(bx, y, boxW, rowH, { rx: 8, fill: CELL, stroke: LINE, sw: 1.5 }) + (m.dots ? dotGroup(bx + boxW / 2, y + rowH / 2, v, 5.6) : text(bx + boxW / 2, y + rowH / 2, v, { size: 22 }));
    };
    parts.push(box(4, a));
    parts.push(arrow(4 + boxW + 10, y + rowH / 2, 4 + boxW + gapA - 10, y + rowH / 2, { color: SUB }));
    parts.push(box(4 + boxW + gapA, b));
  });
  const H = rows.length * (rowH + 8);
  const say = (v) => (m.dots ? plural(v, 'dot') : String(v));
  const label = `${rows.map(([a, b]) => `${say(a)} goes to ${b === null ? 'question mark' : say(b)}`).join('; ')}`;
  const stem = svg(W, H, parts.join(''), label);
  const options = m.options.map((v, i) => ({
    html: m.dots ? svg(90, 60, dotGroup(45, 30, v, 6), plural(v, 'dot')) : numberOption(v),
    label: `Answer ${LETTERS[i]}: ${say(v)}`,
  }));
  const words = analogyWords(m.rule);
  const ans = m.options[m.answer];
  let prompt;
  if (m.dots) prompt = 'Each pair changes the same way. How many dots go in the empty box?';
  else prompt = `Each number on the left changes into the number on the right by the same rule. What does ${m.x} change into?`;
  let hint;
  if (m.dots) hint = 'Count the dots in each pair. How many more, or fewer, are on the right?';
  else if (m.examples.length === 3) hint = 'Find one rule that works for every pair, not only the first one.';
  else if (m.rule.fam === 'add' || m.rule.fam === 'mul' || m.rule.fam === 'div') hint = 'Look at the first pair: did it get bigger or smaller? Check your idea on the second pair.';
  else hint = 'An easy rule may fit the first pair but not the second. Try two steps, like times something and then add something.';
  const explanation = `The rule is: ${words}. ${m.examples.map(([a, b]) => `${a} \u2192 ${b}`).join(', ')}. So ${m.x} \u2192 ${ans}.`;
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: m.dots ? 'grid' : 'row', meta: m };
}

// ---------------------------------------------------------------------------------------------
// 3. Shifting grid (serial reasoning)
// ---------------------------------------------------------------------------------------------

const CG_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond'];
const CG_COLORS = ['red', 'blue', 'yellow', 'green', 'purple'];
const CG_FILLS = ['solid', 'pale', 'outline'];
const CG_POOLS = { shape: CG_SHAPES, color: CG_COLORS, count: [1, 2, 3, 4], fill: CG_FILLS };
const CG_ATTRS = ['shape', 'color', 'count', 'fill'];
const CG_WORD = { shape: 'shapes', color: 'colors', count: 'numbers of shapes', fill: 'fillings' };

/** Value of attribute spec `a` at row r, column c: row r is row 0 moved `s` places right, r times. */
const cgValue = (a, r, c, n) => (a.vals ? a.vals[mod(c - a.s * r, n)] : a.fixed);

function cgConfig(rng, level) {
  // [grid size, varying attributes, shifts may differ, hole anywhere]
  switch (level) {
    case 1: return { n: 3, vary: [rng.pick(['color', 'shape'])], link: true, hole: 'corner', nOpts: 3 };
    case 2: return { n: 3, vary: [rng.pick(['color', 'shape'])], link: true, hole: 'lastRow', nOpts: 3 };
    case 3: return { n: 3, vary: ['shape', 'color'], link: true, hole: 'any', nOpts: 4 };
    case 4: return { n: 3, vary: rng.sample(['shape', 'color', 'count'], 2), same: true, hole: 'any', nOpts: 4 };
    case 5: return { n: 3, vary: rng.sample(['shape', 'color', 'count'], 2), hole: 'any', nOpts: 5 };
    case 6: return { n: 4, vary: rng.sample(['shape', 'color'], 2), link: true, hole: 'any', nOpts: 5 };
    case 7: return { n: 3, vary: ['shape', 'color', rng.pick(['count', 'fill'])], hole: 'any', nOpts: 5 };
    case 8: return { n: 4, vary: rng.sample(['shape', 'color', 'count'], 2), hole: 'any', nOpts: 5 };
    case 9: return { n: 3, vary: ['shape', 'color', 'count', 'fill'], hole: 'any', nOpts: 6 };
    default: return { n: 4, vary: ['shape', 'color', 'count'], hole: 'any', nOpts: 6 };
  }
}

/**
 * Data model of a shifting grid. Fields: level, n (grid size), attrs ({ key: { vals, s } or { fixed } }),
 * hole ([r, c]), cells (n x n figures, the hole's figure included), options (figures), answer (index).
 */
export function cyclicGridModel(rng, level) {
  return retry('cyclic_grid', () => cyclicTry(rng, level));
}

function cyclicTry(rng, level) {
  const cfg = cgConfig(rng, level);
  const { n } = cfg;
  const attrs = {};
  const s0 = rng.pick([1, -1]);
  for (const k of CG_ATTRS) {
    if (cfg.vary.includes(k)) {
      const pool = k === 'count' ? (n === 3 ? [1, 2, 3] : [1, 2, 3, 4]) : k === 'fill' ? (n === 3 ? CG_FILLS : null) : CG_POOLS[k];
      if (!pool || pool.length < n) return null;
      let s = s0;
      if (!cfg.link && !cfg.same) s = rng.pick([1, -1]);
      attrs[k] = { vals: rng.sample(pool, n), s };
    } else {
      attrs[k] = { fixed: k === 'count' ? 1 : k === 'fill' ? 'solid' : k === 'color' ? rng.pick(CG_COLORS) : rng.pick(CG_SHAPES) };
    }
  }
  if (cfg.link && cfg.vary.length === 2) attrs[cfg.vary[1]].s = attrs[cfg.vary[0]].s;
  // Levels 5 and up with several attributes: at least two must move in different directions.
  if ((level === 5 || level >= 7) && cfg.vary.length >= 2 && new Set(cfg.vary.map((k) => attrs[k].s)).size < 2) return null;
  if (n === 4 && attrs.fill && attrs.fill.vals) return null;
  const cells = [];
  for (let r = 0; r < n; r++) {
    const row = [];
    for (let c = 0; c < n; c++) {
      const f = {};
      for (const k of CG_ATTRS) f[k] = cgValue(attrs[k], r, c, n);
      row.push(f);
    }
    cells.push(row);
  }
  let hole;
  if (cfg.hole === 'corner') hole = [n - 1, n - 1];
  else if (cfg.hole === 'lastRow') hole = [n - 1, rng.int(0, n - 1)];
  else hole = [rng.int(1, n - 1), rng.int(0, n - 1)];
  const [hr, hc] = hole;
  const ans = cells[hr][hc];
  const vary = cfg.vary;

  // Wrong values for each varying attribute: shifted the wrong way, the neighbor's value, or a value from outside.
  const alts = {};
  for (const k of vary) {
    const a = attrs[k];
    const list = [a.vals[mod(hc + a.s * hr, n)], a.vals[mod(hc - a.s * (hr - 1), n)], a.vals[mod(hc - a.s * hr + 1, n)], a.vals[mod(hc - a.s * hr - 1, n)]];
    const outside = (k === 'count' ? [1, 2, 3, 4] : CG_POOLS[k] || []).filter((v) => !a.vals.includes(v));
    alts[k] = [...new Set([...list, ...outside.slice(0, 1)])].filter((v) => v !== ans[k]);
  }
  const key = (f) => CG_ATTRS.map((k) => f[k]).join('|');
  let options;
  let answer;
  if (vary.length === 1 || cfg.link) {
    // One moving thing (or attributes moving together): wrong options are other figures of the row.
    const lead = vary[0];
    const wr = [];
    for (const v of alts[lead]) {
      const f = { ...ans, [lead]: v };
      for (const k of vary.slice(1)) {
        const j = attrs[lead].vals.indexOf(v);
        f[k] = j >= 0 ? attrs[k].vals[j] : rng.pick(alts[k]);
      }
      wr.push(f);
    }
    // Also: the right shape with the wrong partner.
    if (vary.length > 1) for (const v of alts[vary[1]]) wr.push({ ...ans, [vary[1]]: v });
    const wrongs = chooseWrongs(rng, [wr.slice(0, 2), wr.slice(2)], cfg.nOpts - 1, key, ans, null);
    if (wrongs.length < cfg.nOpts - 1) return null;
    ({ options, answer } = shuffleIn(rng, ans, wrongs));
  } else {
    // Several attributes: wrong options form a tree (change one attribute, then another), and the answer
    // must not be the majority value on every attribute.
    let ok = false;
    for (let tries = 0; tries < 60 && !ok; tries++) {
      const cands = [];
      const seen = new Set([key(ans)]);
      let guard = 0;
      while (cands.length < cfg.nOpts - 1 && guard++ < 200) {
        const base = cands.length && rng.chance(0.6) ? rng.pick(cands) : ans;
        const k = rng.pick(vary);
        const f = { ...base, [k]: rng.pick([...alts[k], ...(base[k] !== ans[k] ? [ans[k]] : [])]) };
        if (seen.has(key(f))) continue;
        seen.add(key(f));
        cands.push(f);
      }
      if (cands.length < cfg.nOpts - 1) continue;
      ({ options, answer } = shuffleIn(rng, ans, cands));
      ok = !majorityGivesAway(options, answer, vary);
    }
    if (!ok) return null;
  }
  return { level, n, attrs, vary, hole, cells, options, answer };
}

/** A figure: `count` copies of a shape, in a box of size `size` centered at (cx, cy). */
function cgFigure(f, cx, cy, size) {
  const pos = { 1: [[0, 0]], 2: [[-0.22, 0], [0.22, 0]], 3: [[0, -0.2], [-0.22, 0.17], [0.22, 0.17]], 4: [[-0.2, -0.2], [0.2, -0.2], [-0.2, 0.2], [0.2, 0.2]] }[f.count];
  const r = size * (f.count === 1 ? 0.3 : f.count === 2 ? 0.17 : 0.15);
  return pos.map(([dx, dy]) => shape(f.shape, cx + dx * size, cy + dy * size, r, { color: f.color, fill: f.fill, sw: 2 })).join('');
}

const FILL_SAY = { solid: 'filled', pale: 'light', outline: 'hollow' };
function cgSay(f, vary) {
  const fill = vary.includes('fill') ? `${FILL_SAY[f.fill]} ` : '';
  return `${f.count === 1 ? (vary.includes('count') ? '1' : 'a') : f.count} ${fill}${f.color} ${f.count === 1 ? f.shape : `${f.shape}s`}`;
}

/** Render a shifting grid model as a puzzle. */
export function renderCyclicGrid(m) {
  const { n } = m;
  const S = n === 3 ? 76 : 62;
  const parts = [];
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const x = 4 + c * S, y = 4 + r * S;
      if (r === m.hole[0] && c === m.hole[1]) parts.push(questionBox(x + 3, y + 3, S - 6, S - 6));
      else {
        parts.push(rect(x, y, S, S, { fill: CELL, stroke: LINE, sw: 1.5 }));
        parts.push(cgFigure(m.cells[r][c], x + S / 2, y + S / 2, S));
      }
    }
  }
  const stem = svg(8 + n * S, 8 + n * S, parts.join(''), `A ${n} by ${n} grid of pictures with one empty box`);
  const options = m.options.map((f, i) => ({ html: svg(104, 104, rect(2, 2, 100, 100, { rx: 10, fill: CELL, stroke: LINE, sw: 1.5 }) + cgFigure(f, 52, 52, 100)), label: `Answer ${LETTERS[i]}: ${cgSay(f, m.vary)}` }));
  const kid = m.level <= 3;
  const prompt = kid ? 'Each row is the row above, moved over by one. What goes in the empty box?' : 'Each row is the row above, shifted over. Which picture fills the empty box?';
  const dir = (s) => (s === 1 ? 'one place to the right' : 'one place to the left');
  const moving = m.vary.filter((k) => m.attrs[k].vals);
  const groups = new Map();
  for (const k of moving) {
    const s = m.attrs[k].s;
    if (!groups.has(s)) groups.set(s, []);
    groups.get(s).push(k);
  }
  let explanation;
  if (groups.size === 1) {
    explanation = `Each row is the row above moved ${dir(m.attrs[moving[0]].s)}, and the one that falls off the end comes back at the other side. So the empty box gets ${cgSay(m.options[m.answer], m.vary)}.`;
  } else {
    const parts2 = [...groups].map(([s, ks]) => `the ${listWords(ks.map((k) => CG_WORD[k]))} move ${dir(s)}`);
    explanation = `${cap(listWords(parts2))} in each row, wrapping around at the ends. So the empty box gets ${cgSay(m.options[m.answer], m.vary)}.`;
  }
  const hint = kid
    ? 'Look at the first two rows. Where did each picture go?'
    : moving.length > 1
      ? 'Follow one thing at a time (shape, then color, then the rest) from one row to the next. They may move different ways.'
      : 'Compare the first two rows. Which way did everything move?';
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: 'grid', meta: m };
}

// ---------------------------------------------------------------------------------------------
// 4. Complete the set (SET style cards)
// ---------------------------------------------------------------------------------------------

const SET_FEATS = ['count', 'shape', 'color', 'fill'];
const SET_VALUES = { count: [1, 2, 3], shape: ['circle', 'triangle', 'square'], color: ['red', 'blue', 'yellow'], fill: ['solid', 'pale', 'outline'] };
const SET_WORD = { count: 'number', shape: 'shape', color: 'color', fill: 'filling' };

/** True when three cards make a set: each feature is all the same or all different. */
export function isSet(a, b, c) {
  return SET_FEATS.every((k) => (a[k] === b[k] && b[k] === c[k]) || (a[k] !== b[k] && b[k] !== c[k] && a[k] !== c[k]));
}
/** The one card that makes a set with a and b. */
function thirdCard(a, b) {
  const out = {};
  for (const k of SET_FEATS) out[k] = a[k] === b[k] ? a[k] : SET_VALUES[k].find((v) => v !== a[k] && v !== b[k]);
  return out;
}
const cardKey = (c) => SET_FEATS.map((k) => c[k]).join('|');

function setConfig(rng, level) {
  switch (level) {
    case 1: return { feats: ['shape', 'color'], mode: 'complete', nOpts: 3 };
    case 2: return { feats: ['shape', 'color'], mode: 'complete', nOpts: 3 };
    case 3: return { feats: ['count', 'shape', 'color'], mode: 'complete', nOpts: 4 };
    case 4: return { feats: ['count', 'shape', 'color'], mode: 'complete', nOpts: 4 };
    case 5: return { feats: ['count', 'shape', 'color'], mode: 'complete', nOpts: 5 };
    case 6: return { feats: SET_FEATS, mode: 'complete', nOpts: 5 };
    case 7: return { feats: ['count', 'shape', 'color'], mode: 'lonely', nCards: 4 };
    case 8: return rng.chance(0.5) ? { feats: SET_FEATS, mode: 'complete', nOpts: 6 } : { feats: SET_FEATS, mode: 'lonely', nCards: 4 };
    case 9: return { feats: SET_FEATS, mode: 'lonely', nCards: rng.pick([4, 6]) };
    default: return rng.chance(0.3) ? { feats: SET_FEATS, mode: 'complete', nOpts: 6, hard: true } : { feats: SET_FEATS, mode: 'lonely', nCards: 6 };
  }
}

/**
 * Data model of a set puzzle. Fields: level, feats (features in play), mode ('complete' or 'lonely'),
 * given (the two cards shown, complete mode), options (cards), answer (index).
 */
export function setCardsModel(rng, level) {
  return retry('set_cards', () => setTry(rng, level));
}

function setTry(rng, level) {
  const cfg = setConfig(rng, level);
  const fixed = { count: 1, shape: rng.pick(SET_VALUES.shape), color: rng.pick(SET_VALUES.color), fill: 'solid' };
  const card = () => {
    const c = { ...fixed };
    for (const k of cfg.feats) c[k] = rng.pick(SET_VALUES[k]);
    return c;
  };
  if (cfg.mode === 'complete') {
    const a = card();
    const b = card();
    if (cardKey(a) === cardKey(b)) return null;
    // Young players: one feature the same and one different, so both cases of the rule are used.
    if (level <= 2 && cfg.feats.every((k) => a[k] !== b[k])) return null;
    if (cfg.hard && cfg.feats.filter((k) => a[k] !== b[k]).length < 3) return null;
    const ans = thirdCard(a, b);
    // Typical mistakes per feature: "all different" when it should be the same, or copying one of the two cards.
    const wrongVals = {};
    for (const k of cfg.feats) {
      wrongVals[k] = a[k] === b[k] ? SET_VALUES[k].filter((v) => v !== a[k]) : [a[k], b[k]];
    }
    let options, answer;
    let ok = false;
    for (let tries = 0; tries < 80 && !ok; tries++) {
      const cands = [];
      const seen = new Set([cardKey(ans), cardKey(a), cardKey(b)]);
      let guard = 0;
      while (cands.length < cfg.nOpts - 1 && guard++ < 300) {
        const base = cands.length && rng.chance(0.5) ? rng.pick(cands) : ans;
        const k = rng.pick(cfg.feats);
        const pool = base[k] === ans[k] ? wrongVals[k] : SET_VALUES[k].filter((v) => v !== base[k]);
        const c = { ...base, [k]: rng.pick(pool) };
        if (seen.has(cardKey(c))) continue;
        seen.add(cardKey(c));
        cands.push(c);
      }
      if (cands.length < cfg.nOpts - 1) continue;
      ({ options, answer } = shuffleIn(rng, ans, cands));
      ok = !majorityGivesAway(options, answer, cfg.feats);
    }
    if (!ok) return null;
    return { level, feats: cfg.feats, mode: 'complete', given: [a, b], options, answer };
  }
  // Lonely mode: every card but one is part of a set among the shown cards.
  const a = card(), b = card();
  if (cardKey(a) === cardKey(b)) return null;
  const cards = [a, b, thirdCard(a, b)];
  if (cfg.nCards === 6) {
    const d = card();
    const e = thirdCard(cards[2], d);
    cards.push(d, e);
  }
  const lonely = card();
  cards.push(lonely);
  const keys = cards.map(cardKey);
  if (new Set(keys).size !== keys.length) return null;
  const inSome = (i) => cards.some((x, j) => j !== i && cards.some((y, k) => k > j && k !== i && isSet(cards[i], x, y)));
  const flags = cards.map((_, i) => inSome(i));
  if (flags.filter((f) => !f).length !== 1 || flags.at(-1)) return null;
  // The lonely card should look like it belongs: it shares at least half its features with some other card.
  if (!cards.slice(0, -1).some((c) => cfg.feats.filter((k) => c[k] === lonely[k]).length >= cfg.feats.length / 2)) return null;
  const { options, answer } = shuffleIn(rng, lonely, cards.slice(0, -1));
  return { level, feats: cfg.feats, mode: 'lonely', given: [], options, answer };
}

/** A card: `count` shapes in a rounded box w by h at (x, y). */
function setCard(c, x, y, w, h) {
  const r = Math.min(w / 7.2, h / 4.4);
  const gap = r * 2.3;
  const out = [rect(x, y, w, h, { rx: 10, fill: CELL, stroke: LINE, sw: 2 })];
  for (let i = 0; i < c.count; i++) {
    const cx = x + w / 2 + (i - (c.count - 1) / 2) * gap;
    out.push(shape(c.shape, cx, y + h / 2, r, { color: c.color, fill: c.fill, sw: 2 }));
  }
  return out.join('');
}

function setSay(c, feats) {
  const parts = [];
  if (feats.includes('count') || c.count > 1) parts.push(String(c.count));
  else parts.push('1');
  if (feats.includes('fill')) parts.push(FILL_SAY[c.fill]);
  parts.push(c.color);
  parts.push(c.count === 1 ? c.shape : `${c.shape}s`);
  return parts.join(' ');
}

/** Render a set model as a puzzle. */
export function renderSetCards(m) {
  const CW = 100, CH = 66;
  const featWords = listWords(m.feats.map((k) => SET_WORD[k]));
  const options = m.options.map((c, i) => ({ html: svg(CW + 4, CH + 4, setCard(c, 2, 2, CW, CH)), label: `Answer ${LETTERS[i]}: ${setSay(c, m.feats)}` }));
  let stem, prompt, hint, explanation;
  const ans = m.options[m.answer];
  if (m.mode === 'complete') {
    const [a, b] = m.given;
    const parts = [setCard(a, 4, 4, CW, CH), setCard(b, 4 + CW + 14, 4, CW, CH), questionBox(4 + 2 * (CW + 14), 4, CW, CH)];
    stem = svg(12 + 3 * CW + 28, CH + 8, parts.join(''), `Two cards: ${setSay(a, m.feats)}; ${setSay(b, m.feats)}; then a question mark`);
    if (m.level <= 2) prompt = 'Make a set: colors all the same or all different, and shapes too. Which card fits?';
    else prompt = `Three cards make a set when each feature (${featWords}) is all the same or all different. Which card completes the set?`;
    hint = m.level <= 2 ? 'Are the two colors the same? Then the third is that color too. Different? Then pick the color not used yet.' : 'Take one feature at a time. Same on both cards? Keep it. Different? Use the third value.';
    const why = m.feats.map((k) => (a[k] === b[k] ? `Same ${SET_WORD[k]} on both cards, so the new card keeps it.` : `Different ${SET_WORD[k]}s, so the new card takes the ${SET_WORD[k]} not used yet.`));
    explanation = `${why.join(' ')} That is ${setSay(ans, m.feats)}.`;
  } else {
    stem = '';
    prompt = `Three cards make a set when each feature (${featWords}) is all the same or all different. Which card is not part of any set here?`;
    hint = 'Pick any two cards and work out the card that would complete their set. Is it shown? Mark every card you find in a set.';
    const others = m.options.filter((_, i) => i !== m.answer);
    const sets = [];
    for (let i = 0; i < others.length; i++) for (let j = i + 1; j < others.length; j++) for (let k = j + 1; k < others.length; k++) if (isSet(others[i], others[j], others[k])) sets.push([i, j, k]);
    const nm = (i) => LETTERS[m.options.indexOf(others[i])];
    explanation = `${cap(listWords(sets.map((s) => s.map(nm).join(', '))))} ${sets.length === 1 ? 'is a set' : 'are sets'}. The card ${setSay(ans, m.feats)} makes no set with any two other cards.`;
  }
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: 'grid', meta: m };
}

// ---------------------------------------------------------------------------------------------
// 5. Rule machines (rewrite rules on bead chains)
// ---------------------------------------------------------------------------------------------

const BEAD_COLORS = ['red', 'blue', 'yellow', 'green'];
const BEAD_LETTER = { red: 'R', blue: 'B', yellow: 'Y', green: 'G' };

/** One step where every bead with a rule changes at the same time (rules: { color: [colors] }). */
export function growStep(chain, rules) {
  return chain.flatMap((b) => rules[b] || [b]);
}

/**
 * Every chain up to maxLen the rules can make from `start`, replacing one bead at a time
 * (rules: [{ from, to: [colors] }], none shorter than one bead, so chains never shrink).
 */
export function derivable(start, rules, maxLen) {
  const seen = new Set([start.join(',')]);
  const queue = [start];
  while (queue.length) {
    const s = queue.shift();
    for (let i = 0; i < s.length; i++) {
      for (const r of rules) {
        if (s[i] !== r.from) continue;
        const t = [...s.slice(0, i), ...r.to, ...s.slice(i + 1)];
        if (t.length > maxLen) continue;
        const k = t.join(',');
        if (!seen.has(k)) {
          seen.add(k);
          queue.push(t);
        }
      }
    }
  }
  return seen;
}

function rwConfig(rng, level) {
  switch (level) {
    case 1: return { mode: 'grow', nRules: 1, steps: 1, start: [2, 3], nOpts: 3 };
    case 2: return { mode: 'grow', nRules: 1, steps: 1, start: [3, 4], nOpts: 3 };
    case 3: return { mode: 'grow', nRules: 2, steps: 1, start: [2, 3], nOpts: 4 };
    case 4: return { mode: 'grow', nRules: 2, steps: 2, start: [1, 2], nOpts: 4 };
    case 5: return { mode: 'grow', nRules: 2, steps: rng.pick([2, 3]), start: [1, 2], nOpts: 5 };
    case 6: return { mode: 'derive', ask: 'can', nRules: 2, colors: 2, maxLen: 5, nOpts: 4 };
    case 7: return { mode: 'derive', ask: 'cannot', nRules: 2, colors: 2, maxLen: 6, nOpts: 4 };
    case 8: return { mode: 'derive', ask: rng.pick(['can', 'cannot']), nRules: 3, colors: 3, maxLen: 6, nOpts: 4 };
    case 9: return { mode: 'derive', ask: 'cannot', nRules: 3, colors: 3, maxLen: 7, nOpts: 5 };
    default: return { mode: 'derive', ask: rng.pick(['can', 'cannot']), nRules: rng.pick([3, 4]), colors: 3, maxLen: 8, nOpts: 5 };
  }
}

/**
 * Data model of a rule machine. Grow mode fields: rules ({ color: [colors] }), start, steps, chains (after each step).
 * Derive mode fields: rules ([{ from, to }]), start, ask ('can' or 'cannot'), path (steps that make the
 * one option that can be made, in 'can' mode, or one that can, in 'cannot' mode). Both: level, mode,
 * options (chains), answer (index).
 */
export function rewriteModel(rng, level) {
  return retry('rewrite_rules', () => rewriteTry(rng, level));
}

function rewriteTry(rng, level) {
  const cfg = rwConfig(rng, level);
  const key = (c) => c.join(',');
  if (cfg.mode === 'grow') {
    const colors = rng.sample(BEAD_COLORS.slice(0, 3), cfg.nRules === 1 ? 2 : 2);
    const rules = {};
    const ruled = cfg.nRules === 1 ? [colors[0]] : colors;
    for (const c of ruled) {
      const len = rng.int(level <= 2 ? 2 : 1, level <= 3 ? 2 : 3);
      rules[c] = Array.from({ length: len }, () => rng.pick(colors));
      if (rules[c].length === 1 && rules[c][0] === c) return null;
    }
    if (cfg.nRules === 2 && key(rules[colors[0]]) === key(rules[colors[1]])) return null;
    const start = Array.from({ length: rng.int(...cfg.start) }, () => rng.pick(colors));
    if (!start.some((b) => rules[b])) return null;
    if (cfg.nRules === 1 && !start.some((b) => !rules[b])) return null;
    const chains = [start];
    for (let i = 0; i < cfg.steps; i++) chains.push(growStep(chains[i], rules));
    const ans = chains.at(-1);
    if (ans.length > 10 || ans.length < 3) return null;
    const prev = chains.at(-2);
    // Typical mistakes.
    const firstOnly = (() => { let done = false; return prev.flatMap((b) => (rules[b] && !done ? ((done = true), rules[b]) : [b])); })();
    const swapped = cfg.nRules === 2 ? growStep(prev, { [colors[0]]: rules[colors[1]], [colors[1]]: rules[colors[0]] }) : null;
    const reversed = growStep(prev, Object.fromEntries(Object.entries(rules).map(([k, v]) => [k, v.slice().reverse()])));
    const dropped = prev.flatMap((b) => rules[b] || []);
    const more = growStep(ans, rules);
    const tiers = [[firstOnly, reversed], [swapped, dropped], [cfg.steps > 1 ? prev : null, more.length <= 10 ? more : null], [growStep(prev.slice().reverse(), rules)]];
    const wrongs = chooseWrongs(rng, tiers.map((t) => t.filter((c) => c && c.length >= 1 && c.length <= 10)), cfg.nOpts - 1, key, ans, () => {
      const c = ans.slice();
      const i = rng.int(0, c.length - 1);
      c[i] = rng.pick(colors.filter((x) => x !== c[i]));
      return c;
    });
    if (wrongs.length < cfg.nOpts - 1) return null;
    const { options, answer } = shuffleIn(rng, ans, wrongs);
    return { level, mode: 'grow', colors, rules, start, steps: cfg.steps, chains, options, answer };
  }
  // Derive mode.
  const colors = rng.sample(BEAD_COLORS.slice(0, 3), cfg.colors);
  const rules = [];
  const seenR = new Set();
  for (let i = 0; i < cfg.nRules; i++) {
    const from = i < colors.length ? colors[i] : rng.pick(colors);
    const len = level >= 8 && i === cfg.nRules - 1 && rng.chance(0.4) ? 1 : rng.int(2, 3);
    const to = Array.from({ length: len }, () => rng.pick(colors));
    if (len === 1 && to[0] === from) return null;
    const k = `${from}>${to.join(',')}`;
    if (seenR.has(k)) return null;
    seenR.add(k);
    rules.push({ from, to });
  }
  const start = level >= 10 && rng.chance(0.4) ? [rng.pick(colors), rng.pick(colors)] : [rng.pick(colors)];
  const all = derivable(start, rules, cfg.maxLen);
  const minLen = Math.min(cfg.maxLen - 1, level <= 7 ? 3 : 4);
  // Every color must be reachable, and the chains shown must mix colors (a one-color chain is too easy to check).
  const reached = new Set([...all].flatMap((k) => k.split(',')));
  if (colors.some((c) => !reached.has(c))) return null;
  const can = [...all].map((k) => k.split(',')).filter((c) => c.length >= minLen && new Set(c).size >= 2);
  if (can.length < (cfg.ask === 'cannot' ? cfg.nOpts - 1 : 1) + 1) return null;
  // Chains the rules cannot make: small changes to chains they can make.
  const cannot = new Set();
  for (let t = 0; t < 120 && cannot.size < 12; t++) {
    const c = rng.pick(can).slice();
    const kind = rng.int(0, 2);
    if (kind === 0) {
      const i = rng.int(0, c.length - 1);
      c[i] = rng.pick(colors.filter((x) => x !== c[i]));
    } else if (kind === 1) {
      const i = rng.int(0, c.length - 2);
      [c[i], c[i + 1]] = [c[i + 1], c[i]];
    } else {
      c.splice(rng.int(0, c.length), 0, rng.pick(colors));
    }
    if (c.length > cfg.maxLen || c.length < minLen) continue;
    if (!all.has(key(c))) cannot.add(key(c));
  }
  // A chain that cannot be made must not be obvious: from level 8 it keeps the start bead in front.
  const usable = [...cannot].map((k) => k.split(',')).filter((c) => c[0] === start[0] || level <= 7);
  if (usable.length < (cfg.ask === 'can' ? cfg.nOpts - 1 : 1)) return null;
  let ans, wrongs;
  if (cfg.ask === 'can') {
    ans = rng.pick(can);
    wrongs = rng.sample(usable, cfg.nOpts - 1);
  } else {
    ans = rng.pick(usable);
    wrongs = rng.sample(can, cfg.nOpts - 1);
  }
  const keys = [ans, ...wrongs].map(key);
  if (new Set(keys).size !== keys.length) return null;
  const { options, answer } = shuffleIn(rng, ans, wrongs);
  const shown = cfg.ask === 'can' ? ans : wrongs[0];
  const path = derivePath(start, rules, shown, cfg.maxLen);
  return { level, mode: 'derive', ask: cfg.ask, colors, rules, start, maxLen: cfg.maxLen, path, options, answer };
}

/** Shortest list of chains from start to target (breadth first). */
function derivePath(start, rules, target, maxLen) {
  const tk = target.join(',');
  const prev = new Map([[start.join(','), null]]);
  const queue = [start];
  while (queue.length) {
    const s = queue.shift();
    const sk = s.join(',');
    if (sk === tk) break;
    for (let i = 0; i < s.length; i++) {
      for (const r of rules) {
        if (s[i] !== r.from) continue;
        const t = [...s.slice(0, i), ...r.to, ...s.slice(i + 1)];
        if (t.length > maxLen) continue;
        const k = t.join(',');
        if (!prev.has(k)) {
          prev.set(k, sk);
          queue.push(t);
        }
      }
    }
  }
  const path = [];
  for (let k = tk; k !== null; k = prev.get(k)) path.unshift(k.split(','));
  return path;
}

/** A chain of beads on a string, starting at (x, cy). Returns { markup, w }. */
function beadChain(chain, x, cy, r = 11) {
  const gap = r * 2.25;
  const w = chain.length * gap;
  const out = [line(x, cy, x + w - gap + 2 * r, cy, { color: SUB, sw: 2 })];
  chain.forEach((c, i) => out.push(`<circle cx="${r1(x + r + i * gap)}" cy="${r1(cy)}" r="${r}" ${paint(c, 'solid', 2)}/>`));
  return { markup: out.join(''), w: w - gap + 2 * r };
}

const chainWords = (c) => c.map((b) => BEAD_LETTER[b]).join('');

/** Render a rule machine model as a puzzle. */
export function renderRewrite(m) {
  const parts = [];
  let y = 18;
  let maxW = 0;
  const ruleList = m.mode === 'grow' ? Object.entries(m.rules).map(([from, to]) => ({ from, to })) : m.rules;
  for (const r of ruleList) {
    const a = beadChain([r.from], 8, y, 11);
    parts.push(a.markup);
    parts.push(arrow(36, y, 70, y, { color: SUB }));
    const b = beadChain(r.to, 80, y, 11);
    parts.push(b.markup);
    maxW = Math.max(maxW, 80 + b.w);
    y += 32;
  }
  parts.push(line(4, y - 8, Math.max(240, maxW + 10), y - 8, { color: LINE, sw: 1.5, dash: '4 4' }));
  y += 12;
  parts.push(text(8, y, 'Start:', { size: 15, anchor: 'start', color: SUB }));
  const s = beadChain(m.start, 62, y, 11);
  parts.push(s.markup);
  maxW = Math.max(maxW, 62 + s.w);
  const W = Math.max(250, maxW + 12);
  const say = (c) => c.join(' ');
  const rulesSay = ruleList.map((r) => `${r.from} becomes ${say(r.to)}`).join('; ');
  const stem = svg(W, y + 18, parts.join(''), `Rules: ${rulesSay}. Start: ${say(m.start)}`);
  const longest = Math.max(...m.options.map((c) => c.length));
  const ow = Math.max(110, longest * 22 + 12);
  const options = m.options.map((c, i) => {
    const b = beadChain(c, 6, 20, 10);
    return { html: svg(ow, 40, b.markup), label: `Answer ${LETTERS[i]}: ${say(c)}` };
  });
  const ans = m.options[m.answer];
  const key = `(${m.colors.map((c) => `${BEAD_LETTER[c]} is ${c}`).join(', ')})`;
  let prompt, hint, explanation;
  if (m.mode === 'grow') {
    const others = m.colors.filter((c) => !m.rules[c]);
    const steps = m.steps === 1 ? 'one step' : `${m.steps} steps`;
    if (m.level <= 3) prompt = `Each bead on the left turns into the beads on the right. What does the start chain become?`;
    else prompt = `In one step, every bead changes by its rule, all at the same time. What is the chain after ${steps}?`;
    hint = others.length ? `Go bead by bead. A ${others[0]} bead has no rule, so it stays as it is.` : 'Go bead by bead from the left and write down what each one turns into.';
    const path = m.chains.map(chainWords).join(' \u2192 ');
    explanation = `Change every bead by its rule${m.steps > 1 ? ', one step at a time' : ''}: ${path} ${key}.`;
  } else {
    const n = m.options.length;
    prompt = m.ask === 'can'
      ? 'Start with the start chain. Again and again, you may swap one bead for the beads its rule shows. Which chain can you make?'
      : 'Start with the start chain. Again and again, you may swap one bead for the beads its rule shows. Which chain can you not make?';
    hint = m.ask === 'can'
      ? 'Work backward: find beads in a chain that a rule could have made, and undo that rule. Can you get back to the start?'
      : 'For each chain, try to build it from the start. The rules never take beads away, so watch which beads can appear where.';
    const p = m.path.map(chainWords).join(' \u2192 ');
    explanation = m.ask === 'can'
      ? `${p} ${key}. None of the other ${n - 1} chains can be made by any order of the rules.`
      : `The other chains can be made, for example ${p} ${key}. No order of the rules makes ${chainWords(ans)}.`;
  }
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: longest > 6 ? 'list' : 'grid', meta: m };
}

// ---------------------------------------------------------------------------------------------
// 6. One change at a time (faces)
// ---------------------------------------------------------------------------------------------

const FACE_FEATS = ['color', 'eyes', 'mouth', 'hat'];
const FACE_VALUES = { color: ['blue', 'green', 'purple', 'red'], eyes: ['round', 'square', 'sleepy'], mouth: ['smile', 'frown', 'open'], hat: ['none', 'party', 'crown'] };
const FACE_SAY = {
  eyes: { round: 'round eyes', square: 'square eyes', sleepy: 'sleepy eyes' },
  mouth: { smile: 'a smile', frown: 'a frown', open: 'an open mouth' },
  hat: { none: 'no hat', party: 'a party hat', crown: 'a crown' },
};
const FACE_WORD = { color: 'color', eyes: 'eyes', mouth: 'mouth', hat: 'hat' };
const faceKey = (f) => FACE_FEATS.map((k) => f[k]).join('|');
/** Number of features in which two faces differ. */
export const faceDist = (a, b) => FACE_FEATS.filter((k) => a[k] !== b[k]).length;

function grayConfig(rng, level) {
  switch (level) {
    case 1: return { nF: 2, nV: 2, len: 3, mode: 'next', nOpts: 3 };
    case 2: return { nF: 3, nV: 2, len: 4, mode: 'next', nOpts: 3 };
    case 3: return { nF: 3, nV: 2, len: 4, mode: 'next', nOpts: 4 };
    case 4: return { nF: 3, nV: 2, len: 4, mode: rng.pick(['next', 'gap']), nOpts: 4 };
    case 5: return { nF: 3, nV: 3, len: 5, mode: rng.pick(['next', 'gap']), nOpts: 4, noRepeat: true };
    case 6: return { nF: 4, nV: 2, len: 5, mode: rng.pick(['next', 'gap']), nOpts: 5, noRepeat: true };
    case 7: return { nF: 4, nV: 3, len: 5, mode: rng.pick(['next', 'gap', 'remove']), nOpts: 5, noRepeat: true };
    case 8: return { nF: 4, nV: 3, len: 6, mode: rng.pick(['gap', 'remove']), nOpts: 5, noRepeat: true };
    case 9: return { nF: 4, nV: 3, len: 6, mode: rng.pick(['next', 'gap', 'remove']), nOpts: 6, noRepeat: true };
    default: return { nF: 4, nV: 3, len: 7, mode: rng.pick(['gap', 'remove']), nOpts: 6, noRepeat: true };
  }
}

/** True when a row of faces is a valid chain: each step changes exactly one feature (and, if asked, no face comes back). */
export function validChain(row, noRepeat) {
  if (!row.slice(1).every((f, i) => faceDist(row[i], f) === 1)) return false;
  return !noRepeat || new Set(row.map(faceKey)).size === row.length;
}

/**
 * Data model of a one-change puzzle. Fields: level, feats (features in play), vals (values per feature),
 * noRepeat (the prompt says no face comes back), mode ('next', 'gap' or 'remove'), row (faces shown, with null
 * at the gap in gap mode), t (gap position), options (faces), answer (index).
 */
export function grayModel(rng, level) {
  return retry('gray_steps', () => grayTry(rng, level));
}

function grayTry(rng, level) {
  const cfg = grayConfig(rng, level);
  const feats = rng.sample(FACE_FEATS, cfg.nF);
  const vals = {};
  const base = {};
  for (const k of FACE_FEATS) {
    const vs = k === 'hat' && cfg.nV === 2 ? rng.pick([['none', 'party'], ['none', 'crown'], ['party', 'crown']]) : rng.sample(FACE_VALUES[k], cfg.nV);
    vals[k] = feats.includes(k) ? vs : [vs[0]];
    base[k] = vals[k][0];
  }
  const randFace = () => Object.fromEntries(FACE_FEATS.map((k) => [k, rng.pick(vals[k])]));
  // A walk that changes one feature per step and never repeats a face.
  const walkLen = cfg.len + (cfg.mode === 'next' ? 1 : 0);
  const walk = [randFace()];
  const seen = new Set([faceKey(walk[0])]);
  while (walk.length < walkLen) {
    const last = walk.at(-1);
    const nexts = [];
    for (const k of feats) for (const v of vals[k]) if (v !== last[k]) nexts.push({ ...last, [k]: v });
    const fresh = nexts.filter((f) => !seen.has(faceKey(f)));
    if (!fresh.length) return null;
    const f = rng.pick(fresh);
    walk.push(f);
    seen.add(faceKey(f));
  }
  const allFaces = [];
  const rec = (i, f) => {
    if (i === FACE_FEATS.length) { allFaces.push({ ...f }); return; }
    for (const v of vals[FACE_FEATS[i]]) rec(i + 1, { ...f, [FACE_FEATS[i]]: v });
  };
  rec(0, {});
  const noRepeat = !!cfg.noRepeat;
  const nOpts = cfg.nOpts;

  if (cfg.mode === 'next') {
    const row = walk.slice(0, -1);
    const last = row.at(-1);
    const shownKeys = new Set(row.map(faceKey));
    // Without the no-repeat rule any face one change away is right, so wrong options then never change just one thing.
    const okNext = (f) => faceDist(last, f) === 1 && !(noRepeat && shownKeys.has(faceKey(f)));
    const ans = walk.at(-1);
    const two = allFaces.filter((f) => faceDist(last, f) === 2);
    const three = allFaces.filter((f) => faceDist(last, f) >= 3);
    const repeats = noRepeat ? row.slice(0, -1).filter((f) => faceDist(last, f) === 1) : [];
    const zero = level <= 4 ? [last] : [];
    const tiers = [two, repeats, three, zero].map((t) => t.filter((f) => !okNext(f)));
    const wrongs = chooseWrongs(rng, tiers, nOpts - 1, faceKey, ans, null);
    if (wrongs.length < nOpts - 1) return null;
    if (level >= 5 && noRepeat && !repeats.length) return null;
    const { options, answer } = shuffleIn(rng, ans, wrongs);
    if (options.filter(okNext).length !== 1) return null;
    return { level, feats, vals, noRepeat, mode: 'next', row, t: row.length, options, answer };
  }
  if (cfg.mode === 'gap') {
    const t = rng.int(1, cfg.len - 2);
    const row = walk.slice(0, cfg.len);
    const ans = row[t];
    const L = row[t - 1], R = row[t + 1];
    const others = new Set(row.filter((_, i) => i !== t).map(faceKey));
    const okGap = (f) => faceDist(L, f) === 1 && faceDist(f, R) === 1 && !(noRepeat && others.has(faceKey(f)));
    const oneSide = allFaces.filter((f) => (faceDist(L, f) === 1) !== (faceDist(f, R) === 1));
    const neither = allFaces.filter((f) => faceDist(L, f) === 2 && faceDist(f, R) === 2);
    const repeats = allFaces.filter((f) => faceDist(L, f) === 1 && faceDist(f, R) === 1 && others.has(faceKey(f)));
    const tiers = [oneSide, noRepeat ? repeats : [], neither].map((tt) => tt.filter((f) => !okGap(f)));
    const wrongs = chooseWrongs(rng, tiers, nOpts - 1, faceKey, ans, null);
    if (wrongs.length < nOpts - 1) return null;
    const { options, answer } = shuffleIn(rng, ans, wrongs);
    if (options.filter(okGap).length !== 1) return null;
    const shown = row.map((f, i) => (i === t ? null : f));
    return { level, feats, vals, noRepeat, mode: 'gap', row: shown, t, options, answer };
  }
  // Remove mode: one extra face was slipped into a valid chain; which one must go?
  const chain = walk.slice(0, Math.min(cfg.len, 6) - 1);
  const j = rng.int(0, chain.length);
  const chainKeys = new Set(chain.map(faceKey));
  const intruders = allFaces.filter((f) => !chainKeys.has(faceKey(f)) && (j === 0 || faceDist(chain[j - 1], f) >= 1) && (j === chain.length || faceDist(f, chain[j]) >= 1));
  // Tempting intruders: one change from one neighbor.
  const tempting = intruders.filter((f) => (j > 0 && faceDist(chain[j - 1], f) === 1) || (j < chain.length && faceDist(f, chain[j]) === 1));
  const pool = tempting.length && rng.chance(0.8) ? tempting : intruders;
  if (!pool.length) return null;
  const x = rng.pick(pool);
  const row = [...chain.slice(0, j), x, ...chain.slice(j)];
  if (validChain(row, noRepeat)) return null;
  const fixes = row.map((_, i) => validChain(row.filter((__, k) => k !== i), noRepeat));
  if (fixes.filter(Boolean).length !== 1 || !fixes[j]) return null;
  // The options are the faces in the row, in order (the intruder's place is random).
  const keys = row.map(faceKey);
  if (new Set(keys).size !== keys.length) return null;
  return { level, feats, vals, noRepeat, mode: 'remove', row, t: j, options: row, answer: j };
}

/** A face in a box of size s at (x, y). Features are drawn in the hole color with ink outlines, so both themes read well. */
function faceMarkup(f, x, y, s) {
  const k = s / 100;
  const P = (px, py) => `${r1(x + px * k)},${r1(y + py * k)}`;
  const X = (px) => r1(x + px * k), Y = (py) => r1(y + py * k);
  const sw = r1(Math.max(1.5, 2.2 * k));
  const hole = `fill="${HOLE}" stroke="${INK}" stroke-width="${sw}"`;
  const out = [`<circle cx="${X(50)}" cy="${Y(60)}" r="${r1(30 * k)}" ${paint(f.color, 'solid', 2.2 * k)}/>`];
  for (const ex of [38, 62]) {
    if (f.eyes === 'round') out.push(`<circle cx="${X(ex)}" cy="${Y(54)}" r="${r1(7 * k)}" ${hole}/><circle cx="${X(ex)}" cy="${Y(55)}" r="${r1(3 * k)}" fill="${INK}"/>`);
    else if (f.eyes === 'square') out.push(`<rect x="${X(ex - 6.5)}" y="${Y(47.5)}" width="${r1(13 * k)}" height="${r1(13 * k)}" ${hole}/><circle cx="${X(ex)}" cy="${Y(54.5)}" r="${r1(3 * k)}" fill="${INK}"/>`);
    else out.push(`<path d="M${P(ex - 7.5, 53)} A${r1(7.5 * k)} ${r1(7.5 * k)} 0 0 0 ${P(ex + 7.5, 53)} Z" ${hole}/>`);
  }
  if (f.mouth === 'smile') out.push(`<path d="M${P(39, 68)} A${r1(11 * k)} ${r1(11 * k)} 0 0 0 ${P(61, 68)} Z" ${hole}/>`);
  else if (f.mouth === 'frown') out.push(`<path d="M${P(40, 79)} A${r1(10 * k)} ${r1(10 * k)} 0 0 1 ${P(60, 79)} Z" ${hole}/>`);
  else out.push(`<circle cx="${X(50)}" cy="${Y(73)}" r="${r1(6 * k)}" ${hole}/>`);
  if (f.hat === 'party') out.push(`<polygon points="${P(50, 2)} ${P(35, 33)} ${P(65, 33)}" ${paint('orange', 'solid', 2.2 * k)}/><circle cx="${X(50)}" cy="${Y(3)}" r="${r1(4 * k)}" ${paint('yellow', 'solid', 1.5 * k)}/>`);
  else if (f.hat === 'crown') out.push(`<polygon points="${P(33, 33)} ${P(31, 10)} ${P(41, 21)} ${P(50, 6)} ${P(59, 21)} ${P(69, 10)} ${P(67, 33)}" ${paint('yellow', 'solid', 2.2 * k)}/>`);
  return out.join('');
}

function faceSay(f, feats) {
  const parts = [`${f.color} face`];
  for (const k of ['eyes', 'mouth', 'hat']) if (feats.includes(k) || k !== 'hat' || f.hat !== 'none') parts.push(FACE_SAY[k][f[k]]);
  return parts.join(', ');
}

/** Render a one-change model as a puzzle. */
export function renderGray(m) {
  const S = m.row.length >= 7 ? 46 : 54;
  const gap = 6;
  const parts = [];
  const n = m.mode === 'next' ? m.row.length + 1 : m.row.length;
  for (let i = 0; i < n; i++) {
    const x = 3 + i * (S + gap);
    const f = m.row[i];
    if (!f) parts.push(questionBox(x, 3, S, S));
    else {
      parts.push(rect(x, 3, S, S, { rx: 8, fill: CELL, stroke: LINE, sw: 1.2 }));
      parts.push(faceMarkup(f, x + 2, 5, S - 4));
    }
    if (m.mode === 'remove') parts.push(text(x + S / 2, S + 15, LETTERS[i], { size: 13, color: SUB }));
  }
  const W = 6 + n * S + (n - 1) * gap;
  const H = S + (m.mode === 'remove' ? 24 : 6);
  const say = m.row.map((f) => (f ? faceSay(f, m.feats) : 'question mark'));
  if (m.mode === 'next') say.push('question mark');
  const stem = svg(W, H, parts.join(''), `A row of faces: ${say.join('; ')}`);
  const options = m.options.map((f, i) => ({
    html: svg(104, 104, rect(2, 2, 100, 100, { rx: 10, fill: CELL, stroke: LINE, sw: 1.5 }) + faceMarkup(f, 4, 4, 96)),
    label: `Answer ${LETTERS[i]}: ${faceSay(f, m.feats)}`,
  }));
  const kid = m.level <= 3;
  const rule = m.noRepeat ? 'Each step changes exactly one thing, and no face comes back.' : 'Each step changes exactly one thing.';
  let prompt, hint;
  const things = listWords(m.feats.map((k) => FACE_WORD[k]));
  if (m.mode === 'next') {
    prompt = kid ? 'Each step changes just one thing. Which face can come next?' : `${rule} Which face can come next?`;
    hint = `Compare each option with the last face. Count how many things are different (${things}).`;
  } else if (m.mode === 'gap') {
    prompt = `${rule} Which face fits in the gap?`;
    hint = 'The missing face must be one change away from the face before it and one change away from the face after it.';
  } else {
    prompt = `${rule} One face does not belong. Which face must be taken out?`;
    hint = 'Find where the chain breaks: two faces in a row that differ in more than one thing.';
  }
  const ans = m.options[m.answer];
  let explanation;
  if (m.mode === 'next') {
    const last = m.row.at(-1);
    const k = FACE_FEATS.find((kk) => last[kk] !== ans[kk]);
    explanation = `Only this face changes exactly one thing from the last face: its ${FACE_WORD[k]}.${m.noRepeat ? ' Faces that change one thing but were already used do not count.' : ''} Every other option changes ${m.noRepeat ? 'more than one thing, or repeats a face' : 'more than one thing, or nothing'}.`;
  } else if (m.mode === 'gap') {
    const L = m.row[m.t - 1], R = m.row[m.t + 1];
    const k1 = FACE_FEATS.find((kk) => L[kk] !== ans[kk]);
    const k2 = FACE_FEATS.find((kk) => ans[kk] !== R[kk]);
    if (k1 === k2) explanation = `The faces on each side of the gap differ only in the ${FACE_WORD[k1]}, so the missing face has the ${FACE_WORD[k1]} that neither of them has.`;
    else explanation = `The faces on each side of the gap differ in the ${FACE_WORD[k1]} and the ${FACE_WORD[k2]}. This face changes the ${FACE_WORD[k1]} first, then the next face changes the ${FACE_WORD[k2]}.${m.noRepeat ? ' The other way round would repeat a face or is not an option.' : ''}`;
  } else {
    explanation = `Face ${LETTERS[m.answer]} breaks the chain. Take it out, and each step changes exactly one thing.`;
  }
  return { prompt, stem, options, answer: m.answer, hint, explanation, layout: 'grid', meta: m };
}

// ---------------------------------------------------------------------------------------------

export default withHiddenModels([
  {
    id: 'letter_series',
    name: 'Letter series',
    family: 'patterns',
    /**
     * Next (or missing) letter in a series. Levels: 1 A B C (letter tiles and an alphabet strip); 2 longer, can hide
     * a middle letter; 3 backward or skip one; 4 jumps of 2 or 3; 5 bigger jumps or alternating 1 and 2; 6 alternating
     * jumps or growing jumps, may go round from Z to A; 7 two series taking turns, growing or alternating jumps;
     * 8 a cycle of three jumps, two series with different steps, jumps growing by 2; 9 letters with numbers (place in
     * the alphabet, add, double) or fast-growing jumps; 10 letters with numbers (counted from Z, growing) on harder
     * letter rules, or two series with wrap. Every series is checked: no other letter rule gives a different answer.
     */
    generate: (rng, level) => renderLetterSeries(letterSeriesModel(rng, level)),
  },
  {
    id: 'number_analogies',
    name: 'Number analogies',
    family: 'grids',
    /**
     * Pairs made by one rule (3 -> 6, 5 -> 10, 7 -> ?). Levels: 1-2 dot pictures, add or take away 1 or 2; 3 add or
     * take away up to 9; 4 double, triple, halve, add up to 15; 5 times or divide up to 6, add up to 40; 6 two steps
     * (times 2 or 3 then add) or times itself; 7 two steps with bigger numbers, take away from a number; 8 two steps,
     * times itself plus a number, times the next number (3 example pairs); 9-10 harder two-step and square rules.
     * Each puzzle is checked: no rule as simple as the real one fits the pairs and gives a different answer.
     */
    generate: (rng, level) => renderNumberAnalogy(numberAnalogyModel(rng, level)),
  },
  {
    id: 'cyclic_grid',
    name: 'Shifting grid',
    family: 'grids',
    /**
     * Each row of a grid is the row above moved one place (wrapping round). Levels: 1-2 3x3, one moving picture,
     * gap in the last row; 3 gap anywhere; 4 two attributes moving the same way; 5 two moving opposite ways;
     * 6 4x4 grid; 7 3x3 with three attributes; 8 4x4 with two attributes; 9 4x4 with three; 10 4x4 with four.
     * Wrong options: the value shifted the wrong way, a neighbor's value, built as a tree so that the
     * attribute-wise majority never gives the answer away.
     */
    generate: (rng, level) => renderCyclicGrid(cyclicGridModel(rng, level)),
  },
  {
    id: 'set_cards',
    name: 'Complete the set',
    family: 'oddone',
    /**
     * SET style cards: three cards make a set when each feature is all the same or all different.
     * Levels: 1-2 shape and color, complete a set of three; 3-5 add the number of shapes; 6 add the filling;
     * 7 which of 4 cards is in no set (3 features); 8 either kind with 4 features; 9 no-set card among 4 or 6;
     * 10 no-set card among 6, or completing two very different cards. Options: 3 at 1-2, up to 6.
     */
    generate: (rng, level) => renderSetCards(setCardsModel(rng, level)),
  },
  {
    id: 'rewrite_rules',
    name: 'Rule machines',
    family: 'patterns',
    /**
     * Bead rules (red -> red blue). Levels: 1-2 one rule, one step; 3 two rules, one step; 4 two rules, two steps;
     * 5 two or three steps; 6 which chain can the rules make (one bead swapped at a time, 2 rules, 2 colors);
     * 7 which chain can they not make; 8 three rules, three colors; 9 five options, longer chains; 10 three or
     * four rules, sometimes a two-bead start. Every answer is checked by a search over all chains the rules make.
     */
    generate: (rng, level) => renderRewrite(rewriteModel(rng, level)),
  },
  {
    id: 'gray_steps',
    name: 'One change at a time',
    family: 'patterns',
    /**
     * Faces where each step changes exactly one thing (color, eyes, mouth, hat). Levels: 1 two features with two
     * values, which face comes next; 2-3 three features; 4 next or fill a gap; 5 three values each, and no face may
     * come back; 6 four features; 7-10 four features with three values, and also which face must be taken out
     * to mend the chain. Options: 3 at 1-2, up to 6.
     */
    generate: (rng, level) => renderGray(grayModel(rng, level)),
  },
]);

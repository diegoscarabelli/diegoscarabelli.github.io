// Logic, part 2: truth tellers and liars, code breaking, picking the item that meets every condition,
// ordering from comparisons, testing a rule, and following directions. Main inspiration: Bebras deduction
// tasks, Math Kangaroo ordering and liar items, and the OLSAT / CogAT "following directions" items.
// Every answer is proved by enumerating every possible world (or every option) before the puzzle is
// returned. Each puzzle carries `meta` (plain data) so the tests can solve it again with their own solver.
import { svg, shape, text, line, rect, esc, col, plural, wordOption, COLORS, INK, SUB, CELL, LINE, ACCENT } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const NUM_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'];
const ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth'];
const KIDS = ['Ana', 'Ben', 'Cora', 'Dev', 'Eli', 'Finn', 'Gia', 'Hugo', 'Ivy', 'Jay', 'Kim', 'Leo', 'Mia', 'Noor', 'Omar', 'Pia', 'Ravi', 'Sam', 'Tess', 'Uma', 'Zoe'];

/** Put the right option and the wrong ones in random order. items: [{ html, label, value, correct }]. */
function finish(rng, items) {
  const s = rng.shuffle(items);
  return { options: s.map((o) => ({ html: o.html, label: o.label })), answer: s.findIndex((o) => o.correct), values: s.map((o) => o.value) };
}

/** A numbered list of clues. Each clue is already-safe HTML. */
function clueList(items) {
  const lis = items.map((h) => `<li style="margin:0.25em 0">${h}</li>`).join('');
  return `<ol class="pz-clues" style="text-align:left;margin:0.2em auto 0;padding-left:1.6em;max-width:34em;line-height:1.45">${lis}</ol>`;
}
const stemBlock = (...parts) => `<div class="pz-logic">${parts.join('')}</div>`;
const an = (w) => (/^[aeiou]/.test(w) ? `an ${w}` : `a ${w}`);
const listWords = (xs) => (xs.length <= 1 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);

// ---------------------------------------------------------------------------------------------
// 7. Truth and lies
// ---------------------------------------------------------------------------------------------

const TRUTH = [
  { mode: 'cake', n: 3, lies: 1 },
  { mode: 'cake', n: 3, lies: 1 },
  { mode: 'cake', n: 4, lies: 1 },
  { mode: 'cake', n: 4, lies: 'truth1' },
  { mode: 'kk', n: 2, opts: 4, kinds: ['liar', 'truth', 'same', 'diff'] },
  { mode: 'kk', n: 3, opts: 4, kinds: ['liar', 'truth', 'same', 'diff'] },
  { mode: 'kk', n: 3, opts: 5, kinds: ['liar', 'same', 'diff', 'count', 'both', 'either'] },
  { mode: 'kk', n: 4, opts: 5, kinds: ['liar', 'truth', 'same', 'diff', 'count', 'either'] },
  { mode: 'kk', n: 4, opts: 6, kinds: ['liar', 'same', 'diff', 'count', 'atLeast', 'both', 'either'] },
  { mode: 'kk', n: 5, opts: 6, kinds: ['liar', 'same', 'diff', 'count', 'atLeast', 'both', 'either'] },
];

/** Is a knights-and-knaves statement true in a world? world[i] is true when person i tells the truth. */
export function kkTrue(st, world) {
  const liars = world.filter((t) => !t).length;
  switch (st.k) {
    case 'liar': return !world[st.a];
    case 'truth': return world[st.a];
    case 'same': return world[st.a] === world[st.s];
    case 'diff': return world[st.a] !== world[st.s];
    case 'count': return liars === st.m;
    case 'atLeast': return liars >= st.m;
    case 'both': return !world[st.a] && !world[st.b];
    case 'either': return !world[st.a] || !world[st.b];
    default: throw new Error(st.k);
  }
}

function kkWords(st, names) {
  switch (st.k) {
    case 'liar': return `${names[st.a]} is a liar.`;
    case 'truth': return `${names[st.a]} tells the truth.`;
    case 'same': return `${names[st.a]} and I are both truth tellers or both liars.`;
    case 'diff': return `Exactly one of ${names[st.a]} and me is a liar.`;
    case 'count': return st.m === 0 ? 'None of us is a liar.' : `Exactly ${NUM_WORDS[st.m]} of us ${st.m === 1 ? 'is a liar' : 'are liars'}.`;
    case 'atLeast': return `At least ${NUM_WORDS[st.m]} of us ${st.m === 1 ? 'is a liar' : 'are liars'}.`;
    case 'both': return `${names[st.a]} and ${names[st.b]} are both liars.`;
    case 'either': return `At least one of ${names[st.a]} and ${names[st.b]} is a liar.`;
    default: return '';
  }
}

/** Is a cake statement true when `c` ate the cake? */
export function cakeTrue(st, c) {
  if (st.k === 'notMe') return c !== st.s;
  if (st.k === 'did') return c === st.a;
  return c !== st.a; // 'didNot'
}
function cakeWords(st, names) {
  if (st.k === 'notMe') return 'I did not eat it.';
  if (st.k === 'did') return `${names[st.a]} ate it.`;
  return `${names[st.a]} did not eat it.`;
}

const say = (name, words) => `<b>${esc(name)}</b> says: “${esc(words)}”`;

/**
 * Truth and lies. Level knobs: levels 1 to 4 "who ate the cake" with 3 to 4 children and exactly one fibber (level 4:
 * exactly one truth teller); levels 5 to 10 truth tellers and liars, 2 to 5 people, statements about others, about
 * "both" or "at least one" and liar counts from level 7; options are whole worlds, near misses first.
 */
function generateTruth(rng, level) {
  const cfg = TRUTH[level - 1];
  const { n } = cfg;
  // Whether the child who ate the cake is also the one fibber (or the one truth teller): about half the time,
  // so "pick the fibber" is not a shortcut.
  const selfOdd = rng.chance(0.5);
  for (let attempt = 0; attempt < 2000; attempt++) {
    const names = rng.sample(KIDS, n);
    if (cfg.mode === 'cake') {
      const sts = [];
      for (let s = 0; s < n; s++) {
        const k = rng.pick(['notMe', 'did', 'didNot']);
        const a = rng.pick([...Array(n).keys()].filter((x) => x !== s));
        sts.push(k === 'notMe' ? { k, s } : { k, s, a });
      }
      const fits = [...Array(n).keys()].filter((c) => {
        const t = sts.filter((st) => cakeTrue(st, c)).length;
        return cfg.lies === 'truth1' ? t === 1 : n - t === cfg.lies;
      });
      if (fits.length !== 1) continue;
      const c = fits[0];
      const odd = cakeTrue(sts[c], c) === (cfg.lies === 'truth1');
      if (odd !== selfOdd && attempt < 1500) continue;
      const sorted = names.slice().sort();
      const items = sorted.map((nm) => ({ html: wordOption(nm), label: nm, value: nm, correct: nm === names[c] }));
      const liar = sts.filter((st) => !cakeTrue(st, c)).map((st) => names[st.s]);
      const truth = sts.filter((st) => cakeTrue(st, c)).map((st) => names[st.s]);
      const rule = cfg.lies === 'truth1' ? 'Only one of them tells the truth.' : 'Only one of them is fibbing.';
      return {
        prompt: `Someone ate the cake. ${rule} Who ate the cake?`,
        stem: stemBlock(clueList(sts.map((st) => say(names[st.s], cakeWords(st, names))))),
        options: items.map((o) => ({ html: o.html, label: o.label })),
        answer: items.findIndex((o) => o.correct),
        layout: 'row',
        hint: level <= 3 ? 'Pretend each child ate it, one at a time. Count how many would be fibbing.' : 'Try each child as the one who ate it, and count the true sentences.',
        explanation:
          cfg.lies === 'truth1'
            ? `If ${names[c]} ate it, only ${truth[0]} tells the truth. Any other child would make a different number of true sentences.`
            : `If ${names[c]} ate it, only ${liar[0]} is fibbing. Any other child would make a different number of fibs.`,
        meta: { kind: 'cake', names, sts, rule: cfg.lies, values: sorted },
      };
    }
    // Knights and knaves.
    const world = [...Array(n)].map(() => rng.chance(0.5));
    const sts = [];
    for (let s = 0; s < n; s++) {
      for (let t = 0; t < 30; t++) {
        const k = rng.pick(cfg.kinds);
        const others = [...Array(n).keys()].filter((x) => x !== s);
        let st;
        if (k === 'count' || k === 'atLeast') st = { k, s, m: rng.int(k === 'atLeast' ? 1 : 0, n) };
        else if (k === 'both' || k === 'either') {
          if (others.length < 2) continue;
          const [a, b] = rng.sample(others, 2).sort((x, y) => x - y);
          st = { k, s, a, b };
        } else st = { k, s, a: rng.pick(others) };
        // A speaker's statement is true exactly when the speaker tells the truth.
        if (kkTrue(st, world) === world[s]) { sts.push(st); break; }
      }
    }
    if (sts.length !== n) continue;
    const worlds = [];
    for (let m = 0; m < 1 << n; m++) worlds.push([...Array(n)].map((_, i) => !!(m & (1 << i))));
    const bad = (wd) => sts.filter((st) => kkTrue(st, wd) !== wd[st.s]).length;
    const fits = worlds.filter((wd) => bad(wd) === 0);
    if (fits.length !== 1) continue;
    const key = (wd) => wd.map((t) => (t ? 'T' : 'L')).join('');
    if (key(fits[0]) !== key(world)) continue;
    // Each statement is needed at levels 7 and up.
    if (level >= 7 && sts.some((_, i) => worlds.filter((wd) => sts.every((st, j) => j === i || kkTrue(st, wd) === wd[st.s])).length === 1)) continue;
    // All-truth and all-liar worlds are allowed but not too often (they are easy to spot).
    if (world.every((t) => t === world[0]) && rng.chance(0.6)) continue;
    const near = rng.shuffle(worlds.filter((wd) => key(wd) !== key(world))).sort((a, b) => bad(a) - bad(b));
    const chosen = [world, ...near.slice(0, cfg.opts - 1)];
    const desc = (wd) => {
      const tr = names.filter((_, i) => wd[i]), li = names.filter((_, i) => !wd[i]);
      if (!li.length) return 'Everyone tells the truth';
      if (!tr.length) return 'Everyone lies';
      return `${listWords(tr)} ${tr.length === 1 ? 'tells' : 'tell'} the truth; ${listWords(li)} ${li.length === 1 ? 'lies' : 'lie'}`;
    };
    const items = chosen.map((wd, i) => ({ html: wordOption(desc(wd)), label: desc(wd), value: key(wd), correct: i === 0 }));
    const { options, answer, values } = finish(rng, items);
    return {
      prompt: `On this island, each person either always tells the truth or always lies. Who tells the truth and who lies?`,
      stem: stemBlock(clueList(sts.map((st) => say(names[st.s], kkWords(st, names))))),
      options,
      answer,
      layout: 'list',
      hint: `Suppose ${names[0]} tells the truth and see what follows. If something clashes, ${names[0]} must be lying.`,
      explanation: `${desc(world)}. Then every true sentence comes from a truth teller and every false one from a liar. Every other choice leads to a clash.`,
      meta: { kind: 'kk', names, sts, values },
    };
  }
  throw new Error('truth and lies: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 8. Code breaker (Mastermind)
// ---------------------------------------------------------------------------------------------

const CODE = [
  { p: 2, c: 3, exact: true, rep: false, opts: 3 },
  { p: 2, c: 4, exact: true, rep: false, opts: 3 },
  { p: 3, c: 3, exact: true, rep: false, opts: 4 },
  { p: 3, c: 4, exact: false, rep: false, opts: 4 },
  { p: 3, c: 5, exact: false, rep: false, opts: 4 },
  { p: 3, c: 6, exact: false, rep: true, opts: 5 },
  { p: 4, c: 5, exact: false, rep: false, opts: 5 },
  { p: 4, c: 6, exact: false, rep: true, opts: 5 },
  { p: 4, c: 6, exact: false, rep: true, opts: 6 },
  { p: 4, c: 6, exact: false, rep: true, opts: 6, minRows: 3, maxRows: 5 },
];
// Every peg color has its own shape too, so the code can be read without telling colors apart.
const PEG_SHAPE = { red: 'circle', blue: 'square', yellow: 'triangle', green: 'diamond', purple: 'hexagon', orange: 'star' };

/** Pegs right in color and place, and pegs right in color only. */
export function feedback(guess, secret) {
  let exact = 0;
  const cg = [0, 0, 0, 0, 0, 0], cs = [0, 0, 0, 0, 0, 0];
  for (let i = 0; i < guess.length; i++) {
    if (guess[i] === secret[i]) exact++;
    cg[guess[i]]++;
    cs[secret[i]]++;
  }
  let common = 0;
  for (let k = 0; k < 6; k++) common += Math.min(cg[k], cs[k]);
  return [exact, common - exact];
}

function allCodes(p, c, rep) {
  const out = [];
  const rec = (pre) => {
    if (pre.length === p) return out.push(pre);
    for (let i = 0; i < c; i++) if (rep || !pre.includes(i)) rec([...pre, i]);
  };
  rec([]);
  return out;
}

function pegRow(code, colors, x0, y, r, gap) {
  return code.map((ci, i) => shape(PEG_SHAPE[colors[ci]], x0 + i * gap, y, r, { color: colors[ci], sw: 1.5 })).join('');
}

/**
 * Code breaker. Level knobs: 2 pegs and 3 to 4 colors with only "right spot" dots (levels 1 and 2), 3 pegs
 * (levels 3 to 6), 4 pegs and 5 to 6 colors (levels 7 to 10), repeats allowed from level 6 (not at 7). Guesses are
 * added until one code fits, then unneeded guesses are removed. Wrong codes fit all guesses but one when possible.
 */
function generateCode(rng, level) {
  const cfg = CODE[level - 1];
  const colors = rng.sample(COLORS, cfg.c);
  const codes = allCodes(cfg.p, cfg.c, cfg.rep);
  const fbOf = (g, s) => {
    const f = feedback(g, s);
    return cfg.exact ? [f[0], 0] : f;
  };
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  const maxRows = cfg.maxRows || (cfg.p >= 4 ? 6 : 5);
  for (let attempt = 0; attempt < 300; attempt++) {
    const secret = rng.pick(codes);
    let cands = codes;
    const rows = [];
    for (let t = 0; t < 12 && cands.length > 1; t++) {
      const g = rng.pick(codes);
      if (g.join() === secret.join() || rows.some((r) => r.g.join() === g.join())) continue;
      const f = fbOf(g, secret);
      const next = cands.filter((c) => same(fbOf(g, c), f));
      if (next.length === cands.length) continue;
      rows.push({ g, f });
      cands = next;
    }
    if (cands.length !== 1) continue;
    // Drop guesses that are not needed, so every line of feedback matters.
    for (let i = rows.length - 1; i >= 0; i--) {
      const rest = rows.filter((_, j) => j !== i);
      if (codes.filter((c) => rest.every((r) => same(fbOf(r.g, c), r.f))).length === 1) rows.splice(i, 1);
    }
    if (rows.length > maxRows || rows.length < (cfg.minRows || (level >= 4 ? 2 : 1))) continue;
    // Near misses: codes that fit every line but one.
    const misses = (c) => rows.filter((r) => !same(fbOf(r.g, c), r.f)).length;
    const wrong = rng.shuffle(codes.filter((c) => c.join() !== secret.join())).sort((a, b) => misses(a) - misses(b)).slice(0, cfg.opts - 1);
    const R = 13, gap = 34;
    const cw = cfg.p * gap + 10;
    const items = [secret, ...wrong].map((c, i) => {
      const words = c.map((ci) => colors[ci]).join(', ');
      return { html: svg(cw, 40, pegRow(c, colors, 22, 20, R, gap), `Code: ${words}`), label: `Code: ${words}`, value: c.join(','), correct: i === 0 };
    });
    const { options, answer, values } = finish(rng, items);
    const rowH = 46;
    const fx = 30 + cfg.p * gap + 26;
    let out = text(30 - R, 14, 'Guess', { size: 13, color: SUB, weight: 600, anchor: 'start' }) + text(fx - 6, 14, cfg.exact ? 'Right spot' : 'Clues', { size: 13, color: SUB, weight: 600, anchor: 'start' });
    rows.forEach((r, i) => {
      const y = 46 + i * rowH;
      out += rect(6, y - 20, fx + cfg.p * 22 + 10, 40, { fill: CELL, stroke: LINE, sw: 1.5, rx: 8 });
      out += pegRow(r.g, colors, 30, y, R, gap);
      const marks = [...Array(r.f[0]).fill('x'), ...Array(r.f[1]).fill('o')];
      for (let k = 0; k < cfg.p; k++) {
        const cx = fx + k * 22;
        const m = marks[k];
        if (m === 'x') out += `<circle cx="${cx}" cy="${y}" r="7.5" fill="${INK}"/>`;
        else if (m === 'o') out += `<circle cx="${cx}" cy="${y}" r="6.5" fill="${CELL}" stroke="${INK}" stroke-width="2.5"/>`;
        else out += `<circle cx="${cx}" cy="${y}" r="2.5" fill="${SUB}"/>`;
      }
    });
    const W = fx + cfg.p * 22 + 20;
    const stem = svg(Math.max(W, 220), 46 + rows.length * rowH - 16, out, `${plural(rows.length, 'guess', 'guesses')}, each with its clue dots`);
    const rule = cfg.exact
      ? 'Each black dot means one peg is the right color in the right spot.'
      : 'A black dot means one peg is the right color in the right spot. A white dot means one peg is a right color but in the wrong spot.';
    return {
      prompt: `${level <= 3 ? 'Find the secret code.' : 'Which is the secret code?'} ${rule}${cfg.rep ? ' A color may be used more than once.' : ' Each color is used at most once.'}`,
      stem,
      options,
      answer,
      layout: 'list',
      hint: level <= 3 ? 'Check each code against every guess: count the pegs that match in the same spot.' : 'Test each code against every guess. One wrong count is enough to rule a code out.',
      explanation: `The code ${secret.map((ci) => colors[ci]).join(', ')} gives exactly the dots shown for every guess. Each other code gets a different count for at least one guess.`,
      meta: { kind: 'code', p: cfg.p, c: cfg.c, rep: cfg.rep, exactOnly: cfg.exact, rows: rows.map((r) => ({ g: r.g.join(','), f: r.f })), values },
    };
  }
  throw new Error('code breaker: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 9. Pick the one (meets all conditions)
// ---------------------------------------------------------------------------------------------

const PICK = [
  { conds: 2, opts: 3, kinds: ['pos'] },
  { conds: 2, opts: 3, kinds: ['pos', 'neg'] },
  { conds: 2, opts: 4, kinds: ['pos', 'neg'] },
  { conds: 3, opts: 4, kinds: ['pos', 'neg'], needNeg: true },
  { conds: 3, opts: 4, kinds: ['pos', 'neg', 'more'], needNeg: true },
  { conds: 3, opts: 5, kinds: ['pos', 'neg', 'more', 'or'], needOr: true },
  { conds: 4, opts: 5, kinds: ['pos', 'neg', 'more', 'or'], needOr: true },
  { conds: 4, opts: 6, kinds: ['pos', 'neg', 'more', 'or'], needOr: true, needNeg: true },
  { conds: 5, opts: 6, kinds: ['pos', 'neg', 'more', 'or'], needOr: true, needNeg: true },
  { conds: 5, opts: 6, kinds: ['neg', 'more', 'or', 'xor'], needOr: true, needNeg: true },
];
const MONSTER_COLORS = ['red', 'blue', 'yellow', 'green', 'purple', 'orange'];

function randomMonster(rng) {
  return { color: rng.pick(MONSTER_COLORS), body: rng.pick(['round', 'square']), eyes: rng.int(1, 3), hat: rng.chance(0.5), legs: rng.pick([2, 4]), smile: rng.chance(0.5) };
}

/** Simple tests on one feature: [check, words]. */
function atom(m, which, positive) {
  switch (which) {
    case 'color': return { t: 'color', v: m.color, pos: positive };
    case 'body': return { t: 'body', v: m.body, pos: positive };
    case 'eyes': return { t: 'eyes', v: m.eyes, pos: positive };
    case 'hat': return { t: 'hat', v: m.hat, pos: positive };
    case 'legs': return { t: 'legs', v: m.legs, pos: positive };
    default: return { t: 'smile', v: m.smile, pos: positive };
  }
}

/** Does a monster meet a condition? */
export function meets(m, c) {
  switch (c.t) {
    case 'or': return meets(m, c.a) || meets(m, c.b);
    case 'xor': return meets(m, c.a) !== meets(m, c.b);
    case 'more': return m.eyes > c.v;
    default: return (m[c.t] === c.v) === c.pos;
  }
}

function atomWords(c) {
  switch (c.t) {
    case 'color': return c.pos ? `is ${c.v}` : `is not ${c.v}`;
    case 'body': return c.pos ? `is ${c.v}` : `is not ${c.v}`;
    case 'eyes': return c.pos ? `has ${plural(c.v, 'eye')}` : `does not have ${plural(c.v, 'eye')}`;
    case 'more': return `has more than ${plural(c.v, 'eye')}`;
    case 'hat': return (c.v === c.pos) ? 'wears a hat' : 'has no hat';
    case 'legs': return c.pos ? `has ${c.v} legs` : `does not have ${c.v} legs`;
    case 'smile': return (c.v === c.pos) ? 'is smiling' : 'is not smiling';
    case 'or': return `${atomWords(c.a)} or ${atomWords(c.b)}`;
    case 'xor': return `either ${atomWords(c.a)} or ${atomWords(c.b)}, but not both`;
    default: return '';
  }
}

function drawMonster(m, w = 120, h = 128) {
  const cx = w / 2, cy = 66;
  let out = '';
  const legX = m.legs === 2 ? [-16, 16] : [-27, -9, 9, 27];
  for (const dx of legX) out += line(cx + dx, cy + 30, cx + dx * 1.1, cy + 52, { color: INK, sw: 5 });
  out += m.body === 'round'
    ? `<circle cx="${cx}" cy="${cy}" r="38" fill="${col(m.color)}" stroke="${INK}" stroke-width="2.5"/>`
    : rect(cx - 36, cy - 36, 72, 72, { fill: col(m.color), sw: 2.5, rx: 10 });
  const ex = { 1: [0], 2: [-14, 14], 3: [-20, 0, 20] }[m.eyes];
  for (const dx of ex) {
    out += `<circle cx="${cx + dx}" cy="${cy - 10}" r="9" fill="${CELL}" stroke="${INK}" stroke-width="2"/>`;
    out += `<circle cx="${cx + dx}" cy="${cy - 9}" r="4" fill="${INK}"/>`;
  }
  out += m.smile
    ? `<path d="M${cx - 15} ${cy + 12} Q${cx} ${cy + 26} ${cx + 15} ${cy + 12}" fill="none" stroke="${INK}" stroke-width="3" stroke-linecap="round"/>`
    : `<path d="M${cx - 15} ${cy + 21} Q${cx} ${cy + 8} ${cx + 15} ${cy + 21}" fill="none" stroke="${INK}" stroke-width="3" stroke-linecap="round"/>`;
  if (m.hat) {
    out += rect(cx - 26, cy - 40, 52, 7, { fill: INK, stroke: INK, sw: 1, rx: 2 });
    out += rect(cx - 15, cy - 62, 30, 24, { fill: INK, stroke: INK, sw: 1, rx: 2 });
  }
  return svg(w, h, out, monsterWords(m));
}

const monsterWords = (m) => `${cap(m.color)} ${m.body} monster with ${plural(m.eyes, 'eye')}, ${m.legs} legs, ${m.hat ? 'a hat' : 'no hat'}, ${m.smile ? 'smiling' : 'not smiling'}`;
const monsterKey = (m) => `${m.color}|${m.body}|${m.eyes}|${m.hat}|${m.legs}|${m.smile}`;

function makeCondition(rng, kind, m, used) {
  const feats = ['color', 'body', 'eyes', 'hat', 'legs', 'smile'].filter((f) => !used.has(f));
  if (!feats.length) return null;
  if (kind === 'more') {
    if (used.has('eyes') || m.eyes === 1) return null;
    return { c: { t: 'more', v: rng.int(1, m.eyes - 1) }, f: ['eyes'] };
  }
  if (kind === 'or' || kind === 'xor') {
    if (feats.length < 2) return null;
    const [f1, f2] = rng.sample(feats, 2);
    // One side true for this monster, the other false (so the "or" really matters).
    const a = atom(m, f1, true);
    const other = randomMonster(rng);
    let b = atom(other, f2, true);
    if (meets(m, b)) b = { ...b, pos: !b.pos };
    if (kind === 'or' && rng.chance(0.5)) return { c: { t: 'or', a: b, b: a }, f: [f1, f2] };
    return { c: { t: kind, a, b }, f: [f1, f2] };
  }
  const f = rng.pick(feats);
  if (kind === 'neg') {
    // "is not red" where the monster is some other color; for yes/no features the negative wording.
    if (f === 'hat' || f === 'smile') return { c: { t: f, v: !m[f], pos: false }, f: [f] };
    const other = randomMonster(rng);
    if (other[f] === m[f]) return null;
    return { c: { t: f, v: other[f], pos: false }, f: [f] };
  }
  return { c: atom(m, f, true), f: [f] };
}

/**
 * Pick the one. Level knobs: 2 conditions and 3 to 4 monsters (levels 1 to 3, in the prompt); 3 to 5 conditions in a
 * list from level 4, with "not" (level 4), "more than" (5), "or" (6) and "either ... or, but not both" (10);
 * up to 6 monsters. Each wrong monster breaks exactly one condition, and the answer is not the majority look.
 */
function generatePick(rng, level) {
  const cfg = PICK[level - 1];
  for (let attempt = 0; attempt < 1000; attempt++) {
    const ans = randomMonster(rng);
    const used = new Set();
    const conds = [];
    const plan = [];
    if (cfg.needOr) plan.push(cfg.kinds.includes('xor') && rng.chance(0.6) ? 'xor' : 'or');
    if (cfg.needNeg) plan.push('neg');
    // Six features in all: an "or" uses two, so keep the plan within six.
    const cost = (k) => (k === 'or' || k === 'xor' ? 2 : 1);
    let need = plan.reduce((s, k) => s + cost(k), 0);
    while (plan.length < cfg.conds) {
      let k = rng.pick(cfg.kinds);
      if (need + cost(k) + (cfg.conds - plan.length - 1) > 6) k = rng.pick(cfg.kinds.filter((x) => cost(x) === 1));
      need += cost(k);
      plan.push(k);
    }
    for (const kind of rng.shuffle(plan)) {
      const made = makeCondition(rng, kind, ans, used);
      if (!made) break;
      made.f.forEach((f) => used.add(f));
      conds.push(made.c);
    }
    if (conds.length !== cfg.conds || !conds.every((c) => meets(ans, c))) continue;
    // Each wrong monster breaks exactly one condition, and every condition is broken by some monster.
    const wrong = [];
    const keys = new Set([monsterKey(ans)]);
    for (let i = 0; wrong.length < cfg.opts - 1 && i < 400; i++) {
      const target = wrong.length % conds.length;
      const m = randomMonster(rng);
      if (keys.has(monsterKey(m))) continue;
      const fails = conds.map((c) => !meets(m, c));
      if (fails.filter(Boolean).length !== 1 || !fails[target]) continue;
      keys.add(monsterKey(m));
      wrong.push(m);
    }
    if (wrong.length < cfg.opts - 1) continue;
    // The answer must not be the most common value on every feature (it could be guessed without reading).
    const all = [ans, ...wrong];
    const feats = ['color', 'body', 'eyes', 'hat', 'legs', 'smile'];
    const modal = feats.every((f) => {
      const counts = {};
      all.forEach((m) => (counts[m[f]] = (counts[m[f]] || 0) + 1));
      const top = Math.max(...Object.values(counts));
      return counts[ans[f]] === top && Object.values(counts).filter((v) => v === top).length === 1;
    });
    if (modal) continue;
    const items = all.map((m, i) => ({ html: drawMonster(m), label: monsterWords(m), value: monsterKey(m), correct: i === 0 }));
    const { options, answer, values } = finish(rng, items);
    const words = conds.map(atomWords);
    const inPrompt = level <= 3;
    return {
      prompt: inPrompt ? `Find the monster that ${words[0]} and ${words[1]}.` : 'Which monster matches every clue?',
      stem: inPrompt ? '' : stemBlock(clueList(words.map((w) => esc(`The monster ${w}.`)))),
      options,
      answer,
      layout: 'grid',
      hint: level <= 3 ? 'Check the first rule and cover the monsters that break it. Then check the second rule.' : 'Take the clues one at a time and cross out every monster that breaks a clue.',
      explanation: `It is the ${monsterWords(all[0]).charAt(0).toLowerCase()}${monsterWords(all[0]).slice(1)}. Every other monster breaks one clue.`,
      meta: { kind: 'pick', conds, monsters: values },
    };
  }
  throw new Error('pick the one: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 10. Who is tallest? (order from comparisons)
// ---------------------------------------------------------------------------------------------

const ORDER = [
  { n: 3, theme: 'tall', ask: ['top'], kinds: ['more'], opts: 3 },
  { n: 3, theme: ['tall', 'heavy', 'old'], ask: ['top', 'bottom'], kinds: ['more', 'less'], opts: 3 },
  { n: 4, theme: ['tall', 'heavy', 'old'], ask: ['top', 'bottom'], kinds: ['more', 'less'], opts: 4 },
  { n: 4, theme: ['tall', 'heavy', 'old'], ask: ['top', 'bottom', 'k'], kinds: ['more', 'less'], opts: 4 },
  { n: 5, theme: ['tall', 'heavy', 'old'], ask: ['top', 'bottom'], kinds: ['more', 'less'], opts: 5 },
  { n: 5, theme: ['tall', 'heavy', 'old'], ask: ['k'], kinds: ['more', 'less'], opts: 5 },
  { n: 6, theme: ['tall', 'heavy', 'old'], ask: ['k'], kinds: ['more', 'less'], opts: 6 },
  { n: 6, theme: 'race', ask: ['k'], kinds: ['ahead', 'just', 'gap', 'between'], opts: 6, minClues: 4 },
  { n: 7, theme: 'race', ask: ['k'], kinds: ['ahead', 'just', 'gap', 'between', 'notNext'], opts: 6, minClues: 5 },
  { n: 7, theme: 'race', ask: ['k'], kinds: ['ahead', 'gap', 'between', 'notNext'], opts: 6, minClues: 6 },
];
const THEMES = {
  tall: { more: 'taller than', less: 'shorter than', top: 'the tallest', bottom: 'the shortest', k: (k) => `the ${ORD[k]} tallest` },
  heavy: { more: 'heavier than', less: 'lighter than', top: 'the heaviest', bottom: 'the lightest', k: (k) => `the ${ORD[k]} heaviest` },
  old: { more: 'older than', less: 'younger than', top: 'the oldest', bottom: 'the youngest', k: (k) => `the ${ORD[k]} oldest` },
};

/** Does an order clue hold? pos[i] is the rank of person i (0 = tallest, or first in the race). */
export function orderHolds(cl, pos) {
  switch (cl.k) {
    case 'more':
    case 'ahead': return pos[cl.a] < pos[cl.b];
    case 'less': return pos[cl.a] > pos[cl.b];
    case 'just': return pos[cl.b] === pos[cl.a] + 1;
    case 'gap': return pos[cl.b] - pos[cl.a] === cl.d;
    case 'between': return (pos[cl.b] < pos[cl.a] && pos[cl.a] < pos[cl.c]) || (pos[cl.c] < pos[cl.a] && pos[cl.a] < pos[cl.b]);
    case 'notNext': return Math.abs(pos[cl.a] - pos[cl.b]) !== 1;
    case 'at': return pos[cl.a] === cl.p;
    default: throw new Error(cl.k);
  }
}

/** Distinct answers (person at rank `rank`) over every order that fits the clues; stops at 2. */
function orderAnswers(n, clues, rank) {
  const pos = new Array(n).fill(-1);
  const usedRank = new Array(n).fill(false);
  const found = new Set();
  const byMax = clues.map((cl) => Math.max(cl.a, cl.b ?? -1, cl.c ?? -1));
  const rec = (i) => {
    if (found.size >= 2) return;
    if (i === n) {
      found.add(pos.indexOf(rank));
      return;
    }
    for (let r = 0; r < n; r++) {
      if (usedRank[r]) continue;
      pos[i] = r;
      let ok = true;
      for (let k = 0; k < clues.length && ok; k++) if (byMax[k] === i && !orderHolds(clues[k], pos)) ok = false;
      if (ok) {
        usedRank[r] = true;
        rec(i + 1);
        usedRank[r] = false;
      }
    }
    pos[i] = -1;
  };
  rec(0);
  return found;
}

function orderCandidates(rng, kinds, pos, n) {
  const out = [];
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
    if (a === b) continue;
    for (const k of kinds) {
      if (k === 'more' || k === 'ahead') { if (pos[a] < pos[b]) out.push({ k, a, b }); }
      else if (k === 'less') { if (pos[a] > pos[b]) out.push({ k, a, b }); }
      else if (k === 'just') { if (pos[b] === pos[a] + 1) out.push({ k, a, b }); }
      else if (k === 'gap') { const d = pos[b] - pos[a]; if (d >= 2 && d <= 3) out.push({ k, a, b, d }); }
      else if (k === 'notNext') { if (a < b && Math.abs(pos[a] - pos[b]) > 1) out.push({ k, a, b }); }
      else if (k === 'between') {
        for (let c = b + 1; c < n; c++) if (c !== a && orderHolds({ k, a, b, c }, pos)) out.push({ k, a, b, c });
      }
    }
    if (kinds.includes('at') && b === 0) out.push({ k: 'at', a, p: pos[a] });
  }
  return rng.shuffle(out);
}

function orderWords(cl, names, th) {
  const A = names[cl.a], B = names[cl.b];
  switch (cl.k) {
    case 'more': return `${A} is ${th.more} ${B}.`;
    case 'less': return `${A} is ${th.less} ${B}.`;
    case 'ahead': return `${A} finished ahead of ${B}.`;
    case 'just': return `${A} finished just ahead of ${B}.`;
    case 'gap': return `${A} finished ${cl.d} places ahead of ${B}.`;
    case 'between': return `${A} finished somewhere between ${B} and ${names[cl.c]}.`;
    case 'notNext': return `${A} and ${B} did not finish next to each other.`;
    case 'at': return `${A} finished ${ORD[cl.p]}.`;
    default: return '';
  }
}

/**
 * Who is tallest? Level knobs: 3 to 7 people; levels 1 to 5 ask the tallest or shortest (heaviest, oldest), levels 4
 * to 7 a middle rank; levels 8 to 10 a race with "just ahead", "2 places ahead", "between" and "not next to" clues
 * and at least 4 to 6 clues. Clues are added until the answer is fixed, then every unneeded clue is removed.
 */
function generateOrder(rng, level) {
  const cfg = ORDER[level - 1];
  const { n } = cfg;
  for (let attempt = 0; attempt < 400; attempt++) {
    const theme = Array.isArray(cfg.theme) ? rng.pick(cfg.theme) : cfg.theme;
    const names = rng.sample(KIDS, n);
    const order = rng.shuffle([...Array(n).keys()]); // order[rank] = person
    const pos = [];
    order.forEach((p, r) => (pos[p] = r));
    const askKind = rng.pick(cfg.ask);
    const rank = askKind === 'top' ? 0 : askKind === 'bottom' ? n - 1 : rng.int(1, n - 2);
    const cands = orderCandidates(rng, cfg.kinds, pos, n).filter((cl) => !(cl.k === 'at' && (cl.p === rank || cl.a === order[rank])));
    const clues = [];
    for (const cl of cands) {
      clues.push(cl);
      if (orderAnswers(n, clues, rank).size === 1) break;
    }
    if (orderAnswers(n, clues, rank).size !== 1) continue;
    // Remove clues that are not needed (every clue counts).
    for (let i = clues.length - 1; i >= 0; i--) {
      const rest = clues.filter((_, j) => j !== i);
      if (orderAnswers(n, rest, rank).size === 1) clues.splice(i, 1);
    }
    // At levels 1 to 3 every child is named in a clue.
    if (level <= 3 && clues.length < n - 1) continue;
    if (clues.length > 8 || clues.length < (cfg.minClues || 0)) continue;
    // The answer is named in a clue (not found only because nobody mentions it).
    if (!clues.some((cl) => cl.a === order[rank] || cl.b === order[rank] || cl.c === order[rank])) continue;
    const right = order[rank];
    const sorted = names.slice().sort();
    const pickNames = sorted.length > cfg.opts ? [names[right], ...rng.shuffle(names.filter((_, i) => i !== right)).slice(0, cfg.opts - 1)].sort() : sorted;
    const optionsList = pickNames.map((nm) => ({ html: wordOption(nm), label: nm }));
    const th = theme === 'race' ? null : THEMES[theme];
    const askWords = theme === 'race' ? `finished ${ORD[rank]}` : rank === 0 ? `is ${th.top}` : rank === n - 1 ? `is ${th.bottom}` : `is ${th.k(rank)}`;
    const intro = theme === 'race' ? `${cap(NUM_WORDS[n])} friends ran a race. No two finished together.` : '';
    return {
      prompt: `${intro ? `${intro} ` : ''}Who ${askWords}?`,
      stem: stemBlock(clueList(clues.map((cl) => esc(orderWords(cl, names, th))))),
      options: optionsList,
      answer: pickNames.indexOf(names[right]),
      layout: 'row',
      hint: level <= 3 ? 'Line the children up. Put each one above or below the others as the clues say.' : 'Draw a line and place the names on it one clue at a time. Leave gaps where you are not sure yet.',
      explanation: `Putting the clues together, ${names[right]} ${askWords}. ${theme === 'race' ? 'No other runner can be in that place without breaking a clue.' : 'Any other choice breaks a clue.'}`,
      meta: { kind: 'order', n, names, clues, rank, values: pickNames },
    };
  }
  throw new Error('order clues: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 11. Test the rule
// ---------------------------------------------------------------------------------------------

const RULE = [
  { mode: 'break', opts: 3, neg: false },
  { mode: 'break', opts: 4, neg: false },
  { mode: 'break', opts: 4, neg: true },
  { mode: 'break', opts: 4, neg: true, notP: true },
  { mode: 'break', opts: 5, neg: true, notP: true },
  { mode: 'wason', cards: 4, opts: 4 },
  { mode: 'wason', cards: 4, opts: 5, neg: true },
  { mode: 'wason', cards: 4, opts: 5, neg: true, notP: true },
  { mode: 'wason', cards: 5, opts: 6, neg: true, notP: true },
  { mode: 'wason', cards: 6, opts: 6, neg: true, notP: true },
];
const RULE_SHAPES = ['circle', 'square', 'triangle', 'star', 'heart'];

/** A rule "if P then Q": P on shape (or its negation), Q on color (or its negation). */
const ruleP = (r, kind) => (kind === r.shape) !== r.notP;
const ruleQ = (r, color) => (color === r.color) !== r.notQ;

function ruleWords(r) {
  if (r.notQ) return r.notP ? `Only ${r.shape}s can be ${r.color}.` : `No ${r.shape} is ${r.color}.`;
  return r.notP ? `Every shape that is not a ${r.shape} is ${r.color}.` : `Every ${r.shape} is ${r.color}.`;
}

/**
 * Test the rule. Level knobs: levels 1 to 5 "which picture breaks the rule" (3 to 5 pictures; "no ... is" from
 * level 3, "every shape that is not" from level 4); levels 6 to 10 the card task: which cards must you turn (4 to 6
 * cards, negated parts from level 7). Wrong choices are the classic slips (turning the matching color, only one card).
 */
function generateRule(rng, level) {
  const cfg = RULE[level - 1];
  for (let attempt = 0; attempt < 400; attempt++) {
    const shapes = rng.sample(RULE_SHAPES, 3);
    const colors = rng.sample(COLORS, 3);
    const r = { shape: shapes[0], color: colors[0], notP: !!cfg.notP && rng.chance(0.5), notQ: !!cfg.neg && rng.chance(0.5) };
    if (cfg.mode === 'break') {
      // Every card: P and Q, not P and Q (the classic trap), not P and not Q; the answer is P and not Q.
      const cards = [];
      for (const s of shapes) for (const c of colors) cards.push({ s, c });
      const breaks = cards.filter((k) => ruleP(r, k.s) && !ruleQ(r, k.c));
      const ok = cards.filter((k) => !(ruleP(r, k.s) && !ruleQ(r, k.c)));
      if (!breaks.length) continue;
      const right = rng.pick(breaks);
      const trap = ok.filter((k) => !ruleP(r, k.s) && ruleQ(r, k.c));
      const sure = ok.filter((k) => ruleP(r, k.s) && ruleQ(r, k.c));
      const rest = ok.filter((k) => !trap.includes(k) && !sure.includes(k));
      if (!trap.length || !sure.length) continue;
      const wrong = [rng.pick(trap), rng.pick(sure), ...rng.shuffle([...trap, ...sure, ...rest])];
      const seen = new Set([`${right.s}${right.c}`]);
      const chosen = [];
      for (const k of wrong) if (!seen.has(`${k.s}${k.c}`) && chosen.length < cfg.opts - 1) { seen.add(`${k.s}${k.c}`); chosen.push(k); }
      if (chosen.length < cfg.opts - 1) continue;
      const items = [right, ...chosen].map((k, i) => ({
        html: svg(110, 100, shape(k.s, 55, 52, 32, { color: k.c }), cap(an(`${k.c} ${k.s}`))),
        label: cap(an(`${k.c} ${k.s}`)),
        value: `${k.c} ${k.s}`,
        correct: i === 0,
      }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: `The rule is: ${ruleWords(r)} Which picture breaks the rule?`,
        stem: '',
        options,
        answer,
        layout: options.length > 4 ? 'grid' : 'row',
        hint: r.notP ? `The rule only talks about shapes that are not ${r.shape}s. Look at those first.` : `The rule only talks about ${r.shape}s. Look at the ${r.shape}s first.`,
        explanation: `The ${right.c} ${right.s} is ${r.notP ? `not a ${r.shape}` : `a ${r.shape}`}, yet it is ${r.notQ ? '' : 'not '}${r.color}. ${r.notP ? `The rule says nothing about ${r.shape}s` : `The rule says nothing about shapes that are not ${r.shape}s`}, so they never break it.`,
        meta: { kind: 'break', rule: r, values },
      };
    }
    // Wason: each card has a shape on one side and a color on the other. Which cards must be turned over?
    const nS = Math.ceil(cfg.cards / 2), nC = cfg.cards - nS;
    const fronts = [...shapes.slice(0, nS).map((s) => ({ t: 'shape', v: s })), ...colors.slice(0, nC).map((c) => ({ t: 'color', v: c }))];
    // The rule's shape and color always show; shuffle the cards.
    const cards = rng.shuffle(fronts);
    const L = 'ABCDEF';
    const must = cards.map((k, i) => (k.t === 'shape' ? ruleP(r, k.v) : !ruleQ(r, k.v)) ? L[i] : null).filter(Boolean);
    const truthy = cards.map((k, i) => (k.t === 'shape' ? ruleP(r, k.v) : ruleQ(r, k.v)) ? L[i] : null).filter(Boolean);
    const pOnly = cards.map((k, i) => (k.t === 'shape' && ruleP(r, k.v) ? L[i] : null)).filter(Boolean);
    const all = cards.map((_, i) => L[i]);
    const sets = [must, truthy, pOnly, all, [...new Set([...must, ...truthy])].sort(), cards.map((k, i) => (k.t === 'color' ? L[i] : null)).filter(Boolean)];
    for (let t = 0; t < 20; t++) sets.push(rng.sample(all, rng.int(1, Math.min(3, all.length))).sort());
    const key = (s) => s.slice().sort().join('');
    const seen = new Set();
    const uniq = [];
    for (const s of sets) {
      const k = key(s);
      if (!s.length || seen.has(k)) continue;
      seen.add(k);
      uniq.push(s.slice().sort());
    }
    if (uniq.length < cfg.opts || key(uniq[0]) !== key(must)) continue;
    const setWords = (s) => (s.length === all.length ? `All ${NUM_WORDS[all.length]} cards` : s.length === 1 ? `Only card ${s[0]}` : `Cards ${listWords(s)}`);
    const items = uniq.slice(0, cfg.opts).map((s, i) => ({ html: wordOption(setWords(s)), label: setWords(s), value: key(s), correct: i === 0 }));
    const { options, answer, values } = finish(rng, items);
    const cw = 64, ch = 84, gap = 14;
    const total = cards.length * cw + (cards.length - 1) * gap;
    const SW = Math.max(340, total + 12);
    const x0 = (SW - total) / 2;
    let out = '';
    cards.forEach((k, i) => {
      const x = x0 + i * (cw + gap);
      if (k.t === 'shape') {
        out += rect(x, 6, cw, ch, { fill: CELL, stroke: INK, sw: 2.5, rx: 8 });
        out += shape(k.v, x + cw / 2, 6 + ch / 2, 20, { color: 'ink', sw: 1 });
      } else out += rect(x, 6, cw, ch, { fill: col(k.v), stroke: INK, sw: 2.5, rx: 8 });
      out += text(x + cw / 2, 6 + ch + 16, L[i], { size: 16 });
    });
    const desc = cards.map((k, i) => `card ${L[i]} shows ${k.t === 'shape' ? `a ${k.v}` : k.v}`).join(', ');
    const stem = svg(SW, ch + 32, out, `${cap(NUM_WORDS[cards.length])} cards: ${desc}`);
    const turned = must.map((l) => {
      const k = cards[L.indexOf(l)];
      return k.t === 'shape' ? `${l} (the ${k.v} might have the wrong color)` : `${l} (${k.v} might be on a ${r.notP ? `shape that is not a ${r.shape}` : r.shape})`;
    });
    return {
      prompt: `Each card has a shape on one side and a color on the other. The rule is: if a card has ${r.notP ? `a shape that is not a ${r.shape}` : `a ${r.shape}`} on one side, the other side is ${r.notQ ? 'not ' : ''}${r.color}. Which cards must you turn over to check the rule?`,
      stem,
      options,
      answer,
      layout: 'list',
      hint: 'A card only needs turning if its hidden side could break the rule. Ask for each card: what could be on the back?',
      explanation: `Turn ${listWords(turned)}. No other card can break the rule, whatever is on its back.`,
      meta: { kind: 'wason', rule: r, cards, values },
    };
  }
  throw new Error('test the rule: no puzzle found');
}

// ---------------------------------------------------------------------------------------------
// 12. Following directions
// ---------------------------------------------------------------------------------------------

const DIRS = [
  { w: 3, h: 1, items: 3, conds: 1, opts: 3, kinds: ['left', 'end', 'middle'] },
  { w: 4, h: 1, items: 3, conds: 2, opts: 3, kinds: ['left', 'right', 'end', 'nextTo'] },
  { w: 3, h: 3, items: 3, conds: 2, opts: 4, kinds: ['above', 'below', 'left', 'right'] },
  { w: 3, h: 3, items: 3, conds: 2, opts: 4, kinds: ['above', 'below', 'left', 'right', 'corner', 'center', 'nextTo'] },
  { w: 3, h: 3, items: 4, conds: 3, opts: 4, kinds: ['above', 'below', 'left', 'right', 'corner', 'center', 'nextTo'] },
  { w: 3, h: 3, items: 4, conds: 3, opts: 5, kinds: ['above', 'below', 'left', 'right', 'corner', 'nextTo', 'notNextTo', 'color'], colors: true },
  { w: 4, h: 4, items: 4, conds: 3, opts: 5, kinds: ['above', 'below', 'left', 'right', 'nextTo', 'notNextTo', 'color', 'between'], colors: true },
  { w: 4, h: 4, items: 5, conds: 4, opts: 5, kinds: ['above', 'below', 'left', 'right', 'notNextTo', 'color', 'between', 'under'], colors: true },
  { w: 4, h: 4, items: 5, conds: 4, opts: 6, kinds: ['above', 'below', 'left', 'right', 'notNextTo', 'color', 'between', 'under'], colors: true },
  { w: 4, h: 4, items: 6, conds: 5, opts: 6, kinds: ['above', 'left', 'notNextTo', 'color', 'between', 'under', 'sameRow'], colors: true },
];
const DIR_SHAPES = ['star', 'circle', 'square', 'heart', 'triangle', 'diamond'];
const FIXED_COLOR = { star: 'yellow', circle: 'blue', square: 'red', heart: 'purple', triangle: 'green', diamond: 'orange' };

/** Does a direction hold in a scene? scene: { w, h, items: [{ k, c, x, y }] }. */
export function dirHolds(d, scene) {
  const at = (k) => scene.items.find((it) => it.k === k);
  const A = at(d.a), B = d.b ? at(d.b) : null, C = d.c ? at(d.c) : null;
  const { w, h } = scene;
  switch (d.t) {
    case 'left': return A.y === B.y && A.x < B.x;
    case 'right': return A.y === B.y && A.x > B.x;
    case 'above': return A.x === B.x && A.y < B.y;
    case 'below': return A.x === B.x && A.y > B.y;
    case 'nextTo': return Math.abs(A.x - B.x) + Math.abs(A.y - B.y) === 1;
    case 'notNextTo': return Math.abs(A.x - B.x) + Math.abs(A.y - B.y) !== 1;
    case 'end': return h === 1 && (d.side === 'left' ? A.x === 0 : A.x === w - 1);
    case 'middle': return h === 1 && A.x === (w - 1) / 2;
    case 'corner': return (A.x === 0 || A.x === w - 1) && (A.y === 0 || A.y === h - 1);
    case 'center': return A.x === (w - 1) / 2 && A.y === (h - 1) / 2;
    case 'color': return A.c === d.color;
    case 'between': return A.y === B.y && A.y === C.y && ((B.x < A.x && A.x < C.x) || (C.x < A.x && A.x < B.x));
    case 'under': {
      const U = scene.items.find((it) => it.x === A.x && it.y === A.y + 1);
      return !!U && U.c === d.color;
    }
    case 'sameRow': return A.y === B.y;
    default: throw new Error(d.t);
  }
}

function dirWords(d, colors) {
  const n = (k) => `the ${k}`;
  switch (d.t) {
    case 'left': return `${cap(n(d.a))} is to the left of ${n(d.b)}.`;
    case 'right': return `${cap(n(d.a))} is to the right of ${n(d.b)}.`;
    case 'above': return `${cap(n(d.a))} is above ${n(d.b)}.`;
    case 'below': return `${cap(n(d.a))} is below ${n(d.b)}.`;
    case 'nextTo': return `${cap(n(d.a))} is next to ${n(d.b)}.`;
    case 'notNextTo': return `${cap(n(d.a))} is not next to ${n(d.b)}.`;
    case 'end': return `${cap(n(d.a))} is at the ${d.side} end.`;
    case 'middle': return `${cap(n(d.a))} is in the middle.`;
    case 'corner': return `${cap(n(d.a))} is in a corner.`;
    case 'center': return `${cap(n(d.a))} is in the center.`;
    case 'color': return `${cap(n(d.a))} is ${d.color}.`;
    case 'between': return `${cap(n(d.a))} is between ${n(d.b)} and ${n(d.c)}.`;
    case 'under': return `The shape right under ${n(d.a)} is ${d.color}.`;
    case 'sameRow': return `${cap(n(d.a))} is in the same row as ${n(d.b)}.`;
    default: return '';
  }
}

/** Every true direction of the allowed kinds for a scene. */
function dirCandidates(kinds, scene, palette) {
  const out = [];
  const ks = scene.items.map((it) => it.k);
  for (const t of kinds) for (const a of ks) {
    if (['end', 'middle', 'corner', 'center'].includes(t)) {
      if (t === 'end') for (const side of ['left', 'right']) out.push({ t, a, side });
      else out.push({ t, a });
    } else if (t === 'color') out.push({ t, a, color: scene.items.find((it) => it.k === a).c });
    else if (t === 'under') for (const color of palette) out.push({ t, a, color });
    else for (const b of ks) {
      if (b === a) continue;
      if (t === 'between') { for (const c of ks) if (c !== a && c !== b && b < c) out.push({ t, a, b, c }); }
      else if ((t === 'nextTo' || t === 'notNextTo' || t === 'sameRow') && b < a) continue;
      else out.push({ t, a, b });
    }
  }
  return out.filter((d) => dirHolds(d, scene));
}

function drawScene(scene, cs, label) {
  const { w, h } = scene;
  let out = '';
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out += rect(4 + x * cs, 4 + y * cs, cs, cs, { fill: CELL, stroke: LINE, sw: 1.5 });
  for (const it of scene.items) out += shape(it.k, 4 + it.x * cs + cs / 2, 4 + it.y * cs + cs / 2, cs * 0.33, { color: it.c, sw: 1.5 });
  return svg(w * cs + 8, h * cs + 8, out, label);
}

const sceneKey = (s) => s.items.map((it) => `${it.k}${it.c}${it.x}${it.y}`).sort().join('|');
const sceneWords = (s) => s.items.slice().sort((a, b) => a.y - b.y || a.x - b.x).map((it) => `${it.c} ${it.k} in row ${it.y + 1}, column ${it.x + 1}`).join('; ');

/**
 * Following directions. Level knobs: a row of 3 to 4 cells with 1 to 2 sentences (levels 1 and 2), a 3 by 3 grid
 * with 2 to 3 sentences (3 to 6), a 4 by 4 grid with 3 to 5 sentences (7 to 10); colors matter from level 6;
 * "not next to", "between" and "the shape right under" come later. Each wrong picture breaks one sentence or more.
 */
function generateDirections(rng, level) {
  const cfg = DIRS[level - 1];
  const { w, h } = cfg;
  const cells = [...Array(w * h).keys()];
  const palette = ['red', 'blue', 'yellow', 'green'];
  for (let attempt = 0; attempt < 600; attempt++) {
    const kinds = rng.sample(DIR_SHAPES, cfg.items);
    const spots = rng.sample(cells, cfg.items);
    const scene = { w, h, items: kinds.map((k, i) => ({ k, c: cfg.colors ? rng.pick(palette) : FIXED_COLOR[k], x: spots[i] % w, y: Math.floor(spots[i] / w) })) };
    const cand = rng.shuffle(dirCandidates(cfg.kinds, scene, palette));
    // Mutants: move one shape, swap two shapes, or recolor one shape.
    const mutants = [];
    const seen = new Set([sceneKey(scene)]);
    const addMut = (s) => {
      const k = sceneKey(s);
      if (!seen.has(k)) { seen.add(k); mutants.push(s); }
    };
    for (let t = 0; t < 120; t++) {
      const s = { w, h, items: scene.items.map((it) => ({ ...it })) };
      const r = rng.int(0, cfg.colors ? 2 : 1);
      if (r === 0) {
        const it = rng.pick(s.items);
        const free = cells.filter((c) => !s.items.some((o) => o.x === c % w && o.y === Math.floor(c / w)));
        if (!free.length) continue;
        const c = rng.pick(free);
        it.x = c % w;
        it.y = Math.floor(c / w);
      } else if (r === 1) {
        const [a, b] = rng.sample(s.items, 2);
        [a.x, b.x, a.y, b.y] = [b.x, a.x, b.y, a.y];
      } else {
        const it = rng.pick(s.items);
        it.c = rng.pick(palette.filter((c) => c !== it.c));
      }
      addMut(s);
    }
    // Choose directions one by one, each ruling out a mutant the others allow.
    const conds = [];
    const wrong = [];
    for (const d of cand) {
      if (conds.length === cfg.conds) break;
      if (conds.some((c) => c.t === d.t && c.a === d.a)) continue;
      const pool = mutants.filter((m) => !wrong.includes(m) && conds.every((c) => dirHolds(c, m)) && !dirHolds(d, m));
      if (!pool.length) continue;
      conds.push(d);
      wrong.push(rng.pick(pool));
    }
    if (conds.length !== cfg.conds) continue;
    // Each chosen wrong picture must break exactly one direction.
    if (wrong.some((m) => conds.filter((c) => !dirHolds(c, m)).length !== 1)) continue;
    // Wrong pictures form a tree (I-RAVEN): a root picture m1 one slip away, some pictures one more slip away
    // from m1 that keep at least one of m1's changes, and the rest one slip away from the answer. So the answer
    // is not the shape-by-shape majority, which could be picked without reading the sentences.
    const k = cfg.opts - 1;
    const breaks = (m) => conds.some((c) => !dirHolds(c, m));
    const root = rng.pick(wrong);
    const same = (a, b) => a.k === b.k && a.c === b.c && a.x === b.x && a.y === b.y;
    const moved = root.items.filter((it) => !scene.items.some((o) => same(o, it)));
    const kids = [];
    const kidKeys = new Set([...seen]);
    for (let t = 0; t < 80 && kids.length < Math.ceil((k - 1) / 2); t++) {
      const s = { w, h, items: root.items.map((it) => ({ ...it })) };
      const r = rng.int(0, cfg.colors ? 2 : 1);
      if (r === 0) {
        const it = rng.pick(s.items);
        const free = cells.filter((c) => !s.items.some((o) => o.x === c % w && o.y === Math.floor(c / w)));
        if (!free.length) continue;
        const c = rng.pick(free);
        it.x = c % w;
        it.y = Math.floor(c / w);
      } else if (r === 1) {
        const [a, b] = rng.sample(s.items, 2);
        [a.x, b.x, a.y, b.y] = [b.x, a.x, b.y, a.y];
      } else {
        const it = rng.pick(s.items);
        it.c = rng.pick(palette.filter((c) => c !== it.c));
      }
      const key = sceneKey(s);
      // A child keeps at least one shape where m1 put it.
      if (kidKeys.has(key) || !breaks(s) || !moved.some((it) => s.items.some((o) => same(o, it)))) continue;
      kidKeys.add(key);
      kids.push(s);
    }
    if (kids.length < Math.ceil((k - 1) / 2)) continue;
    const others = wrong.filter((m) => m !== root);
    const near = rng.shuffle(mutants.filter((m) => !wrong.includes(m))).map((m) => ({ m, f: conds.filter((c) => !dirHolds(c, m)).length })).filter((x) => x.f >= 1).sort((a, b) => a.f - b.f).map((x) => x.m);
    const pool = [...others, ...near].filter((m) => !kids.some((c) => sceneKey(c) === sceneKey(m)));
    wrong.length = 0;
    wrong.push(root, ...kids, ...pool.slice(0, k - 1 - kids.length));
    if (wrong.length < k) continue;
    const cs = h === 1 ? 44 : w === 3 ? 40 : 34;
    const items = [scene, ...wrong.slice(0, cfg.opts - 1)].map((s, i) => ({ html: drawScene(s, cs, sceneWords(s)), label: sceneWords(s), value: sceneKey(s), correct: i === 0 }));
    const { options, answer, values } = finish(rng, items);
    const words = conds.map((d) => dirWords(d));
    const short = conds.length <= 2;
    const join = words.length === 1 ? words[0] : `${words[0].slice(0, -1)}, and ${words[1].charAt(0).toLowerCase()}${words[1].slice(1)}`;
    return {
      prompt: short ? `Which picture shows this? ${join}` : 'Which picture matches every sentence?',
      stem: short ? '' : stemBlock(clueList(words.map(esc))),
      options,
      answer,
      layout: 'grid',
      hint: short ? 'Check the first part in every picture, then the second part.' : 'Take one sentence at a time and cross out each picture that breaks it.',
      explanation: `Only this picture fits ${short && words.length === 1 ? 'the sentence' : 'every sentence'}. Each other picture breaks at least one${words.length === 1 ? '' : ' of them'}.`,
      meta: { kind: 'dirs', w, h, conds, scenes: [scene, ...wrong.slice(0, cfg.opts - 1)].map((s) => sceneKey(s)), values },
    };
  }
  throw new Error('following directions: no puzzle found');
}

export default withHiddenModels([
  { id: 'truth_liars', name: 'Truth and lies', family: 'logic', generate: generateTruth },
  { id: 'code_breaker', name: 'Code breaker', family: 'logic', generate: generateCode },
  { id: 'meets_conditions', name: 'Pick the one', family: 'logic', generate: generatePick },
  { id: 'order_clues', name: 'Who is tallest?', family: 'logic', generate: generateOrder },
  { id: 'card_rule', name: 'Test the rule', family: 'logic', generate: generateRule },
  { id: 'following_directions', name: 'Following directions', family: 'logic', generate: generateDirections },
]);

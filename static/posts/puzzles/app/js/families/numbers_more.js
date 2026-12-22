// Numbers family, part 2: clocks, coins, letter sums, counting ways, digit puzzles, story sums,
// parts of a shape and number lines.
// Every generator keeps its model in `data` (hidden from the puzzle object) so the tests can solve
// each puzzle again on their own.

import { svg, shape, text, line, rect, numberOption, wordOption, col, plural, INK, SUB, CELL, LINE, ACCENT } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';
import { numberDistractors } from '../core/choices.js';

const FAMILY = 'numbers';
const PI = Math.PI;
const r1 = (n) => Math.round(n * 10) / 10;
const mod = (a, m) => ((a % m) + m) % m;
const pale = (c) => `var(--pz-${c}-pale)`;
const lineCol = (c) => `var(--pz-${c}-line)`;
const sum = (a) => a.reduce((x, y) => x + y, 0);
const gcd = (a, b) => (b ? gcd(b, a % b) : Math.abs(a));
const TIMES = '\u00d7';
const MINUS = '\u2212';

// ---------- Shared helpers ----------

/** Options count by level: 3 at the youngest levels, up to 6 at the top. */
const optionCount = (level, rng) => (level <= 1 ? 3 : level <= 3 ? rng.pick([3, 4]) : level <= 5 ? 4 : level <= 7 ? 5 : rng.pick([5, 6]));

/**
 * Build options from the answer, typical mistakes (tried first) and `more(d)` candidates at distance d.
 * `key` decides when two values are the same option; `ok` filters values; `render` gives the html.
 */
function choose(rng, answer, mistakes, n, { key = String, render, name = String, more = () => [], ok = () => true }) {
  const vals = [answer];
  const keys = new Set([key(answer)]);
  const add = (v) => {
    if (vals.length >= n || v === null || v === undefined || !ok(v)) return;
    const k = key(v);
    if (keys.has(k)) return;
    keys.add(k);
    vals.push(v);
  };
  rng.shuffle(mistakes.slice(0, n + 1)).forEach(add);
  mistakes.forEach(add);
  for (let d = 1; vals.length < n && d < 400; d++) {
    const c = more(d);
    (rng.chance(0.5) ? c : c.slice().reverse()).forEach(add);
  }
  if (vals.length < n) throw new Error('not enough options');
  const order = rng.shuffle(vals);
  return {
    options: order.map((v) => ({ html: render(v), label: name(v) })),
    answer: order.indexOf(answer),
    values: order,
  };
}

/**
 * Whole-number options (or numbers with a fixed format): typical mistakes first, then numbers near the
 * answer, split at random between smaller and bigger so the answer's size does not give it away.
 */
function numChoices(rng, answer, mistakes, n, { min = 0, max = Infinity, fmt = String, step = 1, int = true } = {}) {
  const ok = (v) => Number.isFinite(v) && (!int || Number.isInteger(v));
  const tempting = rng.shuffle(mistakes.slice(0, n + 1)).concat(mistakes);
  const order = rng.shuffle([answer, ...numberDistractors(rng, answer, tempting, n, { min, max, step, ok })]);
  return {
    options: order.map((v) => ({ html: numberOption(fmt(v)), label: fmt(v) })),
    answer: order.indexOf(answer),
    values: order,
  };
}

/** Picture options: items [{ html, name, value, correct }]. */
function pictureChoices(rng, items) {
  const order = rng.shuffle(items);
  return {
    options: order.map((it) => ({ html: it.html, label: it.name })),
    answer: order.findIndex((it) => it.correct),
    values: order.map((it) => it.value),
  };
}

/** Assemble a puzzle from a choice set. */
function puzzle(prompt, stem, ch, hint, explanation, layout, data) {
  return { prompt, stem, options: ch.options, answer: ch.answer, hint, explanation, layout, data: { ...data, values: ch.values } };
}

/** A rounded label box with text. */
function tag(cx, cy, s, { size = 18, w = null, fill = CELL } = {}) {
  const bw = w || Math.max(40, String(s).length * size * 0.62 + 18);
  return rect(cx - bw / 2, cy - size * 0.85, bw, size * 1.7, { fill, sw: 2, rx: 8 }) + text(cx, cy + 1, s, { size });
}

/** A digit card. */
function card(cx, cy, d, { w = 46, h = 60, color = 'blue' } = {}) {
  return rect(cx - w / 2, cy - h / 2, w, h, { fill: CELL, stroke: 'none', sw: 0, rx: 7 })
    + `<rect x="${r1(cx - w / 2)}" y="${r1(cy - h / 2)}" width="${w}" height="${h}" rx="7" fill="${col(color)}" fill-opacity="0.3" stroke="${INK}" stroke-width="2.5"/>` + text(cx, cy + 1, String(d), { size: h * 0.55 });
}

/** A row of digit cards centered in a stem. */
function cardRow(digits, color = 'blue') {
  const W = Math.max(200, digits.length * 62 + 30);
  return svg(W, 90, digits.map((d, i) => card(W / 2 + (i - (digits.length - 1) / 2) * 62, 45, d, { color })).join(''), `Cards: ${digits.join(', ')}`);
}

const OBJ = [['star', 'red'], ['heart', 'purple'], ['triangle', 'green'], ['circle', 'orange'], ['square', 'blue'], ['hexagon', 'yellow']];

// =====================================================================
// 1. Clocks and time
// =====================================================================

const DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const MONTH_LEN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

/** "3:05" for minutes after 12:00 (12-hour clock). */
export const fmtTime = (m) => {
  const x = mod(m, 720);
  return `${Math.floor(x / 60) || 12}:${String(x % 60).padStart(2, '0')}`;
};
const hourOf = (m) => Math.floor(mod(m, 720) / 60) || 12;
const ordinal = (k) => {
  const s = k % 100 >= 11 && k % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[k % 10] || 'th');
  return `${k}${s}`;
};

/** An analog clock face showing `m` minutes after 12:00. */
function clockFace(cx, cy, R, m, { numbers = true, mirror = false } = {}) {
  let g = `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r1(R)}" fill="${CELL}" stroke="${INK}" stroke-width="4"/>`;
  for (let i = 0; i < 60; i++) {
    const a = (i * 6 * PI) / 180, s = Math.sin(a), c = Math.cos(a);
    const big = i % 5 === 0, quarter = i % 15 === 0 && !numbers;
    const r0 = R * (quarter ? 0.76 : big ? 0.85 : 0.91);
    g += line(cx + r0 * s, cy - r0 * c, cx + R * 0.96 * s, cy - R * 0.96 * c, { sw: quarter ? 5 : big ? 3 : 1.2, color: big ? INK : SUB });
  }
  let nums = '';
  if (numbers) {
    for (let k = 1; k <= 12; k++) {
      const a = (k * 30 * PI) / 180;
      nums += text(cx + R * 0.68 * Math.sin(a), cy - R * 0.68 * Math.cos(a), String(k), { size: r1(R * 0.2) });
    }
  }
  const hand = (deg, len, sw) => {
    const a = (deg * PI) / 180;
    return line(cx, cy, cx + len * Math.sin(a), cy - len * Math.cos(a), { sw: r1(sw) });
  };
  const x = mod(m, 720);
  g += hand(x / 2, R * 0.46, R * 0.08) + hand((x % 60) * 6, R * 0.8, R * 0.04);
  // Numbers sit on top of the hands, with a paper-colored halo so both stay readable.
  if (nums) g += `<g stroke="${CELL}" stroke-width="${r1(R * 0.06)}" stroke-linejoin="round" style="paint-order:stroke">${nums}</g>`;
  g += `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r1(R * 0.06)}" fill="${INK}"/>`;
  return mirror ? `<g transform="matrix(-1 0 0 1 ${r1(2 * cx)} 0)">${g}</g>` : g;
}

const clockStem = (m, opts) => svg(220, 220, clockFace(110, 110, 102, m, opts), opts && opts.mirror ? 'A clock seen in a mirror' : 'A clock');

/** A calendar page: a red band with `head`, a big `main` and a small `foot`. */
function calendarCard(head, main, foot) {
  const w = 170, h = 140, x = 25, y = 10;
  let g = rect(x, y, w, h, { fill: CELL, sw: 3, rx: 10 });
  g += `<path d="M${x} ${y + 34} V${y + 10} Q${x} ${y} ${x + 10} ${y} H${x + w - 10} Q${x + w} ${y} ${x + w} ${y + 10} V${y + 34} Z" fill="${col('red')}" stroke="${INK}" stroke-width="3"/>`;
  g += text(x + w / 2, y + 18, head, { size: 18, color: CELL });
  g += text(x + w / 2, y + 74, main, { size: String(main).length > 4 ? 26 : 46 });
  if (foot) g += text(x + w / 2, y + 116, foot, { size: 18, color: SUB });
  return svg(220, 160, g, `A calendar page: ${head}, ${main}${foot ? `, ${foot}` : ''}`);
}

/** Options that are times on a 12-hour clock. */
function timeChoices(rng, ans, mistakes, n, step) {
  return choose(rng, mod(ans, 720), mistakes.map((m) => mod(m, 720)), n, {
    key: fmtTime,
    render: (v) => numberOption(fmtTime(v)),
    name: fmtTime,
    more: (d) => [mod(ans + d * step, 720), mod(ans - d * step, 720)],
  });
}

/** Options that are days of the week (indexes 0 to 6). */
function dayChoices(rng, ans, mistakes, n) {
  return choose(rng, ans, mistakes.map((d) => mod(d, 7)), n, {
    render: (v) => wordOption(DAYS[v]),
    name: (v) => DAYS[v],
    more: (d) => [mod(ans + d, 7), mod(ans - d, 7)],
  });
}

/** Plain words for a span of minutes. */
function durWords(N, level) {
  if (N === 60) return '1 hour';
  if (N === 30 && level <= 3) return 'half an hour';
  if (N > 60) return `1 hour and ${plural(N - 60, 'minute')}`;
  return plural(N, 'minute');
}

function clockRead(rng, level, n) {
  const h = rng.int(1, 12);
  const mins = level === 1 ? 0 : level === 2 ? rng.pick([0, 30, 30]) : level === 3 ? rng.pick([0, 15, 30, 45]) : rng.int(1, 11) * 5;
  const m = h * 60 + mins;
  const k = mins / 5 || 12;
  const swapped = (k % 12) * 60 + (h % 12) * 5;
  const mistakes = mins >= 30 ? [m + 60, swapped, m - 60] : [swapped, m + 60, m - 60];
  if (level >= 4) mistakes.unshift(h * 60 + k);
  const ch = timeChoices(rng, m, mistakes, n, level === 1 ? 60 : level <= 3 ? 15 : 5);
  const where = mins === 0 ? `at ${h}` : `between ${h} and ${(h % 12) + 1}`;
  const minuteWords = mins === 0 ? 'which means o\'clock' : `which means ${mins} minutes past the hour`;
  const hint = level === 1 ? 'The short hand shows the hour. When the long hand points straight up, it is something o\'clock.'
    : level <= 3 ? 'The short hand shows the hour it has just passed. The long hand shows the minutes.'
      : 'For the long hand, each number is 5 minutes. Count by fives from the 12.';
  return puzzle('What time does the clock show?', clockStem(m), ch, hint,
    `The short hand points ${where}, so the hour is ${h}. The long hand points to ${k}, ${minuteWords}. The time is ${fmtTime(m)}.`,
    'row', { mode: 'read', m: mod(m, 720) });
}

function clockLater(rng, level, n) {
  let m, N;
  if (level <= 3) {
    m = rng.int(1, 12) * 60 + rng.pick([0, 30]);
    N = rng.pick([60, 30]);
  } else if (level === 4) {
    m = rng.int(1, 12) * 60 + rng.pick([0, 15, 30, 45]);
    N = rng.pick([15, 30, 45]);
  } else if (level === 5) {
    m = rng.int(1, 12) * 60 + rng.int(4, 11) * 5;
    N = rng.int(4, 11) * 5;
  } else {
    m = rng.int(1, 12) * 60 + rng.int(1, 11) * 5;
    N = rng.int(13, 23) * 5;
  }
  const ans = m + N;
  const mistakes = [ans - 60, m - N, ans + 60, ans + 5, ans - 5, ans + 10];
  const ch = timeChoices(rng, ans, mistakes, n, level <= 3 ? 30 : 5);
  const crosses = Math.floor(ans / 60) !== Math.floor(m / 60);
  const toNext = 60 - (m % 60);
  const why = crosses && m % 60 !== 0 && N > toNext
    ? `From ${fmtTime(m)}, ${plural(toNext, 'minute')} takes you to ${fmtTime(m + toNext)}. ${N - toNext} more minutes makes ${fmtTime(ans)}.`
    : `${fmtTime(m)} and ${durWords(N, level)} more is ${fmtTime(ans)}.`;
  return puzzle(`The clock shows the time now. What time will it be in ${durWords(N, level)}?`, clockStem(m), ch,
    'Move the long hand forward. Each time it passes the 12, the hour goes up by 1.', why, 'row', { mode: 'later', m: mod(m, 720), N });
}

function clockElapsed(rng, level, n) {
  const m1 = rng.int(1, 12) * 60 + rng.int(0, 11) * 5;
  const d = level <= 6 ? rng.int(3, 19) * 5 : rng.int(5, 23) * 5;
  const m2 = m1 + d;
  const hhmm = (m) => hourOf(m) * 100 + (mod(m, 720) % 60);
  const decimalSlip = hhmm(m2) - hhmm(m1);
  const mistakes = [decimalSlip, d + 60, d - 60, d + 5, d - 5, d + 10];
  const ch = numChoices(rng, d, mistakes, n, { min: 5, step: 5 });
  const g = clockFace(85, 95, 75, m1) + clockFace(275, 95, 75, m2) + text(85, 192, 'Start', { size: 18, color: SUB }) + text(275, 192, 'End', { size: 18, color: SUB });
  const parts = d >= 60 ? ` That is 1 hour and ${plural(d - 60, 'minute')}.` : '';
  return puzzle('How many minutes pass from the first clock to the second? (Less than 2 hours pass.)', svg(360, 205, g, 'Two clocks'), ch,
    'Count on to the next o\'clock first, then add the minutes after it. An hour has 60 minutes, not 100.',
    `From ${fmtTime(m1)} to ${fmtTime(m2)} is ${plural(d, 'minute')}.${parts}`, 'row', { mode: 'elapsed', m1: mod(m1, 720), m2: mod(m2, 720) });
}

function clockMirror(rng, level, n) {
  let r;
  do {
    r = rng.int(1, 12) * 60 + (level <= 7 ? rng.pick([0, 30]) : level <= 9 ? rng.pick([0, 15, 30, 45]) : rng.int(0, 11) * 5);
  } while (mod(720 - r, 720) === mod(r, 720));
  const s = 720 - r;
  const mistakes = [s, s + 60, r + 60, r - 60, s - 60, r + 30];
  const ch = timeChoices(rng, r, mistakes, n, level <= 7 ? 30 : 15);
  return puzzle('This is a clock seen in a mirror. What time is it really?', clockStem(r, { mirror: true, numbers: level <= 7 }), ch,
    'In a mirror, the 3 and the 9 swap sides, but the 12 and the 6 stay where they are.',
    `Read as it is, the picture looks like ${fmtTime(s)}. Turned back the right way, the hands show ${fmtTime(r)}. (The two times always add up to 12:00.)`,
    'row', { mode: 'mirror', r: mod(r, 720) });
}

function weeksAndDays(k) {
  const q = Math.floor(k / 7), r = k % 7;
  return { q, r, words: r === 0 ? plural(q, 'week') : q === 0 ? plural(r, 'day') : `${plural(q, 'week')} and ${plural(r, 'day')}` };
}

function clockDays(rng, level, n) {
  const W = rng.int(0, 6);
  let N;
  do N = rng.int(8, 40); while (N % 7 === 0);
  const ans = mod(W + N, 7);
  const ch = dayChoices(rng, ans, [ans - 1, ans + 1, W, ans + 2], n);
  const wd = weeksAndDays(N);
  return puzzle(`Today is ${DAYS[W]}. What day of the week will it be in ${N} days?`, calendarCard('Today', DAYS[W]), ch,
    'Every 7 days it is the same day of the week again. Take away whole weeks first.',
    `${N} days is ${wd.words}. After whole weeks it is ${DAYS[W]} again, and ${plural(wd.r, 'more day')} brings you to ${DAYS[ans]}.`,
    'grid', { mode: 'days', W, N });
}

function clockMonth(rng, level, n) {
  const M = rng.int(0, 11), W = rng.int(0, 6);
  const D = rng.int(12, MONTH_LEN[M]);
  const ans = mod(W + D - 1, 7);
  const ch = dayChoices(rng, ans, [ans + 1, ans - 1, W, ans + 2], n);
  const wd = weeksAndDays(D - 1);
  return puzzle(`${MONTHS[M]} 1 is a ${DAYS[W]}. What day of the week is ${MONTHS[M]} ${D}?`, calendarCard(MONTHS[M], '1', DAYS[W]), ch,
    `${MONTHS[M]} ${D} is not ${D} days after ${MONTHS[M]} 1. Count the days in between carefully.`,
    `${MONTHS[M]} ${D} is ${D - 1} days after ${MONTHS[M]} 1. That is ${wd.words}, so it is a ${DAYS[ans]}.`,
    'grid', { mode: 'month', W, D });
}

function clockYear(rng, level, n) {
  const W = rng.int(0, 6), leap = rng.chance(0.5);
  const lens = MONTH_LEN.map((l, i) => (i === 1 && leap ? 29 : l));
  let doy, target;
  if (rng.chance(0.4)) {
    doy = rng.int(60, 200);
    target = `the ${ordinal(doy)} day of the year`;
  } else {
    const M = rng.int(2, 7), D = rng.int(1, lens[M]);
    doy = sum(lens.slice(0, M)) + D;
    target = `${MONTHS[M]} ${D}`;
  }
  const ans = mod(W + doy - 1, 7);
  const ch = dayChoices(rng, ans, [ans + (leap ? -1 : 1), ans + 1, ans - 1, ans + 2], n);
  const wd = weeksAndDays(doy - 1);
  const cap = target[0].toUpperCase() + target.slice(1);
  return puzzle(`January 1 is a ${DAYS[W]}, and this year ${leap ? 'is a leap year (February has 29 days)' : 'is not a leap year (February has 28 days)'}. What day of the week is ${target}?`,
    calendarCard('January', '1', DAYS[W]), ch,
    'Find which day of the year it is, then count whole weeks from January 1.',
    `${/day of the year/.test(target) ? `Day ${doy}` : `${cap} is day ${doy} of the year. It`} is ${doy - 1} days after January 1. That is ${wd.words}, so it is a ${DAYS[ans]}.`,
    'grid', { mode: 'year', W, doy, leap, target });
}

const foldAngle = (a) => {
  const x = mod(a, 360);
  return Math.min(x, 360 - x);
};
const fmtDeg = (v) => `${v}\u00b0`;

function clockAngle(rng, level, n) {
  let h, mm, ans;
  do {
    h = rng.int(1, 12);
    mm = level <= 9 ? rng.int(0, 5) * 10 : rng.int(1, 11) * 5;
    ans = foldAngle(30 * (h % 12) - 5.5 * mm);
  } while (ans === 0 || (level <= 9 && mm === 0 && rng.chance(0.7)));
  const noCreep = foldAngle(30 * (h % 12) - 6 * mm);
  const mistakes = [noCreep, 360 - ans, ans + mm / 2, ans + 15, ans - 15, ans + 30];
  const ch = numChoices(rng, ans, mistakes, n, { min: 1, max: 359, fmt: fmtDeg, step: 5, int: false });
  const hourPos = 30 * (h % 12) + mm / 2;
  return puzzle(`The clock shows ${fmtTime(h * 60 + mm)}. What is the smaller angle between its two hands?`, clockStem(h * 60 + mm), ch,
    'The hour hand moves too. It turns 30 degrees in an hour, so half a degree every minute.',
    `The minute hand is ${6 * mm} degrees past the 12. The hour hand is ${hourPos} degrees past the 12. The gap between them is ${fmtDeg(ans)}.`,
    'row', { mode: 'angle', h, mm });
}

function clockGain(rng, level, n) {
  const s = rng.int(1, 12) * 60 + (level <= 8 ? 0 : rng.int(0, 11) * 5);
  const G = level <= 8 ? rng.int(2, 4) : rng.int(2, 6);
  const T = level <= 8 ? rng.int(2, 5) : rng.int(3, 9);
  const right = s + 60 * T, ans = right + G * T;
  const mistakes = [right, right + G, right - G * T, ans + G, ans - 5, ans + 5];
  const ch = timeChoices(rng, ans, mistakes, n, 5);
  return puzzle(`This clock runs fast: it gains ${plural(G, 'minute')} every hour. It shows the right time now. What will it show ${plural(T, 'hour')} from now?`,
    clockStem(s), ch, 'First find the right time later on. Then add the minutes the clock gains in all those hours.',
    `${plural(T, 'hour')} from now the right time is ${fmtTime(right)}. The clock gains ${G} ${TIMES} ${T} = ${G * T} minutes, so it shows ${fmtTime(ans)}.`,
    'row', { mode: 'gain', s: mod(s, 720), G, T });
}

const CLOCK_MODES = {
  1: ['read'], 2: ['read'], 3: ['read', 'later'], 4: ['read', 'later'], 5: ['later', 'read'],
  6: ['elapsed', 'later'], 7: ['mirror', 'days', 'elapsed'], 8: ['month', 'mirror', 'gain'],
  9: ['angle', 'gain', 'month'], 10: ['angle', 'year', 'mirror'],
};
const CLOCK_GEN = { read: clockRead, later: clockLater, elapsed: clockElapsed, mirror: clockMirror, days: clockDays, month: clockMonth, year: clockYear, angle: clockAngle, gain: clockGain };

/**
 * Clocks and time. Levels 1-3 read o'clock, half past and quarter times; 4-6 read to 5 minutes,
 * time after N minutes and minutes between two clocks; 7-8 mirror clocks, days of the week after
 * N days, dates in a month and a clock that runs fast; 9-10 the angle between the hands and the day
 * of the week of a date later in the year.
 */
function genClocks(rng, level) {
  return CLOCK_GEN[rng.pick(CLOCK_MODES[level])](rng, level, optionCount(level, rng));
}

// =====================================================================
// 2. Coins and money
// =====================================================================

const COIN_R = { 1: 17, 2: 19, 3: 19, 4: 20, 5: 22, 6: 21, 7: 22, 8: 22, 9: 23, 10: 21, 20: 24, 50: 26 };

/** A plain coin with its value (no real currency design). */
function coin(cx, cy, v) {
  const r = COIN_R[v] || 22, c = v >= 10 ? 'yellow' : 'orange';
  // A tint of the coin color over the page keeps the ink-colored number readable in both themes.
  return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r}" fill="${CELL}"/><circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r}" fill="${col(c)}" fill-opacity="0.35" stroke="${lineCol(c)}" stroke-width="3"/>`
    + `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r - 5}" fill="none" stroke="${lineCol(c)}" stroke-width="1.2" stroke-dasharray="2 2"/>`
    + text(cx, cy + 1, String(v), { size: v >= 10 ? 17 : 20 });
}

/** Coins laid out in rows; returns markup and size. */
function coinRows(values, maxW = 360) {
  const slot = 58, per = Math.max(1, Math.min(values.length, Math.floor((maxW - 8) / slot)));
  const rows = Math.ceil(values.length / per);
  const W = per * slot + 8, H = rows * 58 + 6;
  let out = '';
  values.forEach((v, i) => {
    const row = Math.floor(i / per), inRow = Math.min(per, values.length - row * per);
    const x0 = (W - inRow * slot) / 2;
    out += coin(x0 + (i % per) * slot + slot / 2, 32 + row * 58, v);
  });
  return { out, W, H };
}
const coinPic = (values, maxW, label) => {
  const c = coinRows(values, maxW);
  return svg(c.W, c.H, c.out, label || `Coins: ${values.join(', ')}`);
};
const desc = (a) => a.slice().sort((x, y) => y - x);
const coinKey = (vals) => desc(vals).join(',');

function fewest(den, N) {
  const best = new Array(N + 1).fill(Infinity), from = new Array(N + 1).fill(0);
  best[0] = 0;
  for (let v = 1; v <= N; v++) for (const c of den) if (c <= v && best[v - c] + 1 < best[v]) { best[v] = best[v - c] + 1; from[v] = c; }
  const coins = [];
  for (let v = N; v > 0 && best[v] < Infinity; v -= from[v]) coins.push(from[v]);
  return { count: best[N], coins: desc(coins) };
}
function greedy(den, N) {
  const coins = [];
  for (const c of desc(den)) while (N >= c) { coins.push(c); N -= c; }
  return coins;
}
function waysCount(den, N) {
  const w = new Array(N + 1).fill(0);
  w[0] = 1;
  for (const c of den) for (let v = c; v <= N; v++) w[v] += w[v - c];
  return w[N];
}
/** Every way to pay N with coins from den (unlimited), biggest coins first. */
function listWays(den, N, limit = 50) {
  const out = [], d = desc(den);
  const rec = (i, left, acc) => {
    if (out.length >= limit) return;
    if (left === 0) { out.push(acc.slice()); return; }
    if (i >= d.length) return;
    for (let k = Math.floor(left / d[i]); k >= 0; k--) rec(i + 1, left - k * d[i], acc.concat(new Array(k).fill(d[i])));
  };
  rec(0, N, []);
  return out;
}
/** Sub-multisets of a purse: list of [value, count] pairs; calls f(total, counts). */
function purseSubsets(purse, f) {
  const kinds = [...new Set(purse)];
  const cnt = kinds.map((k) => purse.filter((v) => v === k).length);
  const take = new Array(kinds.length).fill(0);
  const rec = (i, tot) => {
    if (i === kinds.length) { f(tot, take.slice(), kinds); return; }
    for (let t = 0; t <= cnt[i]; t++) { take[i] = t; rec(i + 1, tot + t * kinds[i]); }
  };
  rec(0, 0);
  return { kinds, cnt };
}
const joinPlus = (a) => a.join(' + ');

function coinsCount(rng, level, n) {
  const den = level === 1 ? [1, 2] : level === 2 ? [1, 2, 5] : [1, 2, 5, 10];
  let coins;
  do coins = Array.from({ length: level === 1 ? rng.int(2, 5) : level === 2 ? rng.int(3, 5) : rng.int(4, 6) }, () => rng.pick(den));
  while (new Set(coins).size < 2 || (level === 1 && sum(coins) > 10));
  if (level <= 2) coins = desc(coins);
  const total = sum(coins);
  const ch = numChoices(rng, total, [coins.length, total - Math.max(...coins), total + 1, total - 1, total + Math.min(...coins)], n, { min: 1 });
  return puzzle('How much are these coins worth in all?', coinPic(coins), ch,
    'Do not count the coins: add up the numbers on them. Start with the biggest coin.',
    `${joinPlus(desc(coins))} = ${total}.`, 'row', { mode: 'count', coins });
}

/** Wrong coin groups near a correct one: change one coin, add one or drop one. */
function nearGroups(rng, good, den, target, k, avoid = () => false) {
  const out = [], keys = new Set([coinKey(good)]);
  for (let t = 0; out.length < k && t < 200; t++) {
    let g = good.slice();
    const r = rng.int(0, 2);
    if (r === 0) g[rng.int(0, g.length - 1)] = rng.pick(den);
    else if (r === 1 && g.length < 5) g.push(rng.pick(den.filter((c) => c <= 5)));
    else if (g.length > 2) g.splice(rng.int(0, g.length - 1), 1);
    const key = coinKey(g);
    if (sum(g) === target || keys.has(key) || avoid(g)) continue;
    keys.add(key);
    out.push(desc(g));
  }
  return out;
}

function coinsPick(rng, level, n) {
  const den = [1, 2, 5, 10];
  let good;
  do good = desc(Array.from({ length: rng.int(2, level <= 3 ? 3 : 4) }, () => rng.pick(den))); while (sum(good) > (level <= 3 ? 20 : 30));
  const T = sum(good);
  const wrong = nearGroups(rng, good, den, T, n - 1);
  if (wrong.length < n - 1) return coinsCount(rng, level, n);
  const items = [good, ...wrong].map((g, i) => ({ html: coinPic(g, 140), name: `coins ${g.join(', ')}`, value: g, correct: i === 0 }));
  const ch = pictureChoices(rng, items);
  return puzzle(`Which coins make exactly ${T}?`, '', ch, 'Add up the numbers on each set of coins.',
    `${joinPlus(good)} = ${T}. The other sets make ${wrong.map(sum).join(', ')}.`, 'grid', { mode: 'pick', target: T });
}

function coinsFewest(rng, level, n) {
  const den = level <= 4 ? [1, 2, 5, 10] : [1, 2, 5, 10, 20, 50];
  const N = level <= 4 ? rng.int(11, 40) : rng.int(30, 99);
  const f = fewest(den, N);
  const ch = numChoices(rng, f.count, [f.count + 1, f.count - 1, f.count + 2, f.count - 2], n, { min: 1 });
  return puzzle(`You have lots of these coins. What is the fewest coins you need to pay exactly ${N}?`, coinPic(den), ch,
    'Use the biggest coin that still fits, again and again.',
    `${joinPlus(f.coins)} = ${N}. That is ${plural(f.count, 'coin')}, and no smaller set of coins makes ${N}.`, 'row', { mode: 'fewest', den, N });
}

function coinsChange(rng, level, n) {
  const C = rng.pick([10, 20, 50]);
  const den = [1, 2, 5, 10, 20].filter((c) => c < C);
  const P = rng.int(2, C - 3), chg = C - P;
  /** A random set of coins that makes v: greedy, then maybe split one coin. */
  const makeSet = (v) => {
    let g = greedy(den, v);
    if (g.length < 4 && rng.chance(0.5)) {
      const i = g.findIndex((c) => c >= 2);
      if (i >= 0) g = g.slice(0, i).concat(greedy(den.filter((c) => c < g[i]), g[i]), g.slice(i + 1));
    }
    return desc(g);
  };
  const good = makeSet(chg);
  const cands = [makeSet(P), makeSet(chg + 1), makeSet(chg - 1), makeSet(chg + 2), makeSet(chg + 5), makeSet(chg - 2)].filter((g) => g.length && g.length <= 6 && sum(g) !== chg);
  const seen = new Set([coinKey(good)]), wrong = [];
  for (const g of cands) if (wrong.length < n - 1 && !seen.has(coinKey(g))) { seen.add(coinKey(g)); wrong.push(g); }
  if (wrong.length < n - 1) return coinsFewest(rng, level, n);
  const items = [good, ...wrong].map((g, i) => ({ html: coinPic(g, 140), name: `coins ${g.join(', ')}`, value: g, correct: i === 0 }));
  const ch = pictureChoices(rng, items);
  const g = `<rect x="30" y="20" width="70" height="60" rx="6" fill="${col('purple')}" stroke="${INK}" stroke-width="2.5"/>`
    + line(65, 20, 65, 80, { color: col('yellow'), sw: 6 }) + line(30, 50, 100, 50, { color: col('yellow'), sw: 6 })
    + tag(65, 104, `Price ${P}`, { size: 17 }) + text(170, 60, 'Pay', { size: 18, color: SUB }) + coin(235, 60, C);
  return puzzle(`A toy costs ${P}. You pay with one ${C} coin. Which coins are your change?`, svg(290, 130, g, `A toy that costs ${P} and a ${C} coin`), ch,
    `The change is what is left of ${C} after paying ${P}.`, `${C} ${MINUS} ${P} = ${chg}, and ${joinPlus(good)} = ${chg}.`, 'grid', { mode: 'change', C, P });
}

function coinsWays(rng, level, n) {
  const sets = level <= 6 ? [[1, 2, 5], [2, 5, 10], [1, 5, 10]] : [[1, 2, 5, 10], [2, 5, 10, 20], [1, 2, 5]];
  let den, N, w;
  do {
    den = rng.pick(sets);
    N = level <= 6 ? rng.int(6, den[0] === 1 && den[1] === 2 ? 11 : 30) : rng.int(10, den[0] === 2 ? 40 : 16);
    w = waysCount(den, N);
  } while (w < 3 || w > 24);
  const noSmall = waysCount(den.slice(1), N);
  const ch = numChoices(rng, w, [w - 1, w + 1, noSmall, w + 2, w - 2], n, { min: 1 });
  const ways = listWays(den, N);
  const shown = ways.length <= 6 ? ways.map(joinPlus).join('; ') : `${ways.slice(0, 3).map(joinPlus).join('; ')}; and so on`;
  return puzzle(`You have lots of ${den.slice(0, -1).join(', ')} and ${den[den.length - 1]} coins. In how many different ways can you pay exactly ${N}? (The order of the coins does not matter.)`,
    coinPic(den), ch, 'Make a list. Start with as many of the biggest coin as you can, then use one fewer each time.',
    `There are ${w} ways: ${shown}.`, 'row', { mode: 'ways', den, N });
}

function coinsLand(rng, level, n) {
  let a, b, N, f, g;
  do {
    a = rng.int(3, 5);
    b = rng.int(a + 1, a + 4);
    N = rng.int(b + 1, 3 * b);
    f = fewest([1, a, b], N);
    g = greedy([1, a, b], N);
  } while (g.length <= f.count);
  const ch = numChoices(rng, f.count, [g.length, f.count + 1, f.count - 1, g.length + 1], n, { min: 1 });
  return puzzle(`In Coinland the only coins are 1, ${a} and ${b}. What is the fewest coins that pay exactly ${N}?`, coinPic([1, a, b]), ch,
    'Taking the biggest coin first does not always give the fewest coins here. Try other ways.',
    `${joinPlus(f.coins)} = ${N} uses ${plural(f.count, 'coin')}. Taking the biggest coin first gives ${joinPlus(g)}, which uses ${g.length}.`,
    'row', { mode: 'coinland', den: [1, a, b], N });
}

function coinsAmounts(rng, level, n) {
  const den = level <= 8 ? [1, 2, 5, 10] : [1, 2, 5, 10, 20, 50];
  let purse, amounts, choices;
  do {
    purse = desc(Array.from({ length: level <= 8 ? rng.int(4, 5) : rng.int(5, 6) }, () => rng.pick(den)));
    const s = new Set();
    const info = purseSubsets(purse, (t) => { if (t > 0) s.add(t); });
    amounts = [...s].sort((x, y) => x - y);
    choices = info.cnt.reduce((p, c) => p * (c + 1), 1) - 1;
  } while (new Set(purse).size < 3);
  const A = amounts.length;
  const ch = numChoices(rng, A, [choices, 2 ** purse.length - 1, sum(purse), A + 1, A - 1], n, { min: 1 });
  return puzzle('Your purse holds these coins. How many different amounts can you pay exactly, using some of them?', coinPic(purse), ch,
    'Some groups of coins make the same amount. Count each amount only once.',
    `You can pay exactly these amounts: ${amounts.join(', ')}. That makes ${A}.`, 'row', { mode: 'amounts', purse });
}

function coinsLimited(rng, level, n) {
  let purse, N, ways;
  do {
    purse = desc(Array.from({ length: rng.int(6, 7) }, () => rng.pick([1, 2, 5, 10])));
    N = rng.int(5, Math.min(25, sum(purse) - 1));
    ways = [];
    purseSubsets(purse, (t, take, kinds) => { if (t === N) ways.push(kinds.flatMap((k, i) => new Array(take[i]).fill(k))); });
  } while (ways.length < 2 || ways.length > 9 || new Set(purse).size < 3);
  const W = ways.length;
  const unl = waysCount([...new Set(purse)], N);
  const ch = numChoices(rng, W, [unl, W + 1, W - 1, W + 2], n, { min: 1 });
  return puzzle(`Your purse holds these coins. In how many different ways can you pay exactly ${N}? (Coins of the same value count as the same.)`,
    coinPic(purse), ch, 'You can only use the coins in the purse. List the ways, biggest coins first.',
    `There are ${W} ways: ${ways.map((w) => joinPlus(desc(w))).join('; ')}.`, 'row', { mode: 'limited', purse, N });
}

function coinsFrob(rng, level, n) {
  let a, b;
  do { a = rng.int(3, 7); b = rng.int(a + 1, 11); } while (gcd(a, b) !== 1);
  const ans = a * b - a - b;
  const unpay = [];
  for (let v = 1; unpay.length < 2; v++) {
    let ok = false;
    for (let x = 0; x * a <= v; x++) if ((v - x * a) % b === 0) ok = true;
    if (!ok) unpay.push(v);
  }
  const ch = numChoices(rng, ans, [a * b, a * b - a, a * b - b, ans - 1, a + b], n, { min: 1 });
  return puzzle(`In Coinland the only coins are ${a} and ${b}. Some amounts cannot be paid exactly, such as ${unpay[0]} and ${unpay[1]}. What is the largest amount that cannot be paid?`,
    coinPic([a, b]), ch, `Once you can pay ${a} amounts in a row, you can pay every amount after them by adding ${a} coins.`,
    `${ans} cannot be made from ${a}s and ${b}s, but each of the ${a} amounts from ${ans + 1} to ${ans + a} can, so every larger amount can too.`,
    'row', { mode: 'frob', a, b });
}

const COIN_MODES = {
  1: ['count'], 2: ['count'], 3: ['count', 'pick'], 4: ['pick', 'fewest'], 5: ['change', 'fewest'],
  6: ['ways', 'change'], 7: ['coinland', 'ways'], 8: ['amounts', 'coinland'], 9: ['limited', 'amounts', 'coinland'], 10: ['frob', 'amounts', 'limited'],
};
const COIN_GEN = { count: coinsCount, pick: coinsPick, fewest: coinsFewest, change: coinsChange, ways: coinsWays, coinland: coinsLand, amounts: coinsAmounts, limited: coinsLimited, frob: coinsFrob };

/**
 * Coins and money (plain coins with numbers, no real currency). Levels 1-3 add up coins and pick
 * the coins that make an amount; 4-6 fewest coins, change and ways to pay; 7-10 coin systems where
 * the biggest coin first fails, amounts a purse can pay, ways with a limited purse and the largest
 * amount two coins cannot pay.
 */
function genCoins(rng, level) {
  return COIN_GEN[rng.pick(COIN_MODES[level])](rng, level, optionCount(level, rng));
}

// =====================================================================
// 3. Letter sums (cryptarithms, and picture sums at the youngest levels)
// =====================================================================

const LETTER_POOL = 'ABDEGHKMNPRSTW'.split('');

/**
 * Solve a column addition. rows: token arrays (most significant first); the last row is the sum.
 * A token is { d } (a shown digit) or { L } (letter index). Returns up to `limit` letter assignments.
 * Letters may equal shown digits; with `distinct`, different letters are different digits.
 */
export function solveLetters(rows, k, distinct = true, limit = 2) {
  const firstCol = new Array(k).fill(Infinity);
  rows.forEach((r) => r.forEach((t, i) => { if ('L' in t) firstCol[t.L] = Math.min(firstCol[t.L], r.length - 1 - i); }));
  const order = [...Array(k).keys()].sort((a, b) => firstCol[a] - firstCol[b]);
  const leading = new Set(rows.filter((r) => r.length > 1 && 'L' in r[0]).map((r) => r[0].L));
  const val = new Array(k).fill(-1), used = new Array(10).fill(false), sols = [];
  const value = (r, cols) => {
    let v = 0;
    for (let c = Math.min(cols, r.length) - 1; c >= 0; c--) { const t = r[r.length - 1 - c]; v = v * 10 + ('L' in t ? val[t.L] : t.d); }
    return v;
  };
  const last = rows.length - 1;
  const okUpTo = (cols) => {
    let s = 0;
    for (let i = 0; i < last; i++) s += value(rows[i], cols);
    return s % 10 ** cols === value(rows[last], cols);
  };
  const rec = (j) => {
    if (sols.length >= limit) return;
    if (j === k) {
      let s = 0;
      for (let i = 0; i < last; i++) s += value(rows[i], 99);
      if (s === value(rows[last], 99)) sols.push(val.slice());
      return;
    }
    const L = order[j];
    if (firstCol[L] > 0 && !okUpTo(firstCol[L])) return;
    for (let d = 0; d <= 9; d++) {
      if ((distinct && used[d]) || (d === 0 && leading.has(L))) continue;
      val[L] = d; used[d] = true;
      rec(j + 1);
      used[d] = false; val[L] = -1;
    }
  };
  rec(0);
  return sols;
}

/** Draw a column addition; tokens may be digits, letters or covers ({ cover: [kind, color] }). */
function columnSum(rows, names) {
  const len = Math.max(...rows.map((r) => r.length)) + 1;
  const cw = 40, W = len * cw + 40, top = 34, rowH = 48;
  const xOf = (c) => W - 24 - cw / 2 - c * cw;
  let out = '';
  rows.forEach((r, i) => {
    const y = top + i * rowH + (i === rows.length - 1 ? 14 : 0);
    r.forEach((t, j) => {
      const x = xOf(r.length - 1 - j);
      if ('L' in t) out += text(x, y, names[t.L], { size: 32, color: ACCENT });
      else if ('cover' in t) out += shape(t.cover[0], x, y, 17, { color: t.cover[1] });
      else out += text(x, y, String(t.d), { size: 32 });
    });
  });
  const lineY = top + (rows.length - 2) * rowH + 30;
  out += text(xOf(len - 1), top + (rows.length - 2) * rowH, '+', { size: 32 });
  out += line(xOf(len - 1) - 16, lineY, W - 14, lineY, { sw: 3 });
  const H = top + (rows.length - 1) * rowH + 40;
  return svg(W, H, out, 'A column addition');
}

const toRow = (num, map) => [...String(num)].map((ch) => (map.has(+ch) ? { L: map.get(+ch) } : { d: +ch }));
const rowWord = (row, names) => row.map((t) => ('L' in t ? names[t.L] : t.d)).join('');

function pictureSum(rng, level, n) {
  const [kind, color] = rng.pick(OBJ);
  const sub = level === 2 && rng.chance(0.5);
  const c = level === 1 ? rng.int(3, 6) : rng.int(6, 12);
  const a = rng.int(1, c - 1), b = c - a;
  // Tokens left to right: x + b = c, a + x = c, or c - x = b.
  const pos = sub ? 'sub' : rng.pick(['first', 'second']);
  const x = sub ? a : pos === 'first' ? a : b;
  const toks = sub ? [c, MINUS, null, '=', b] : pos === 'first' ? [null, '+', b, '=', c] : [a, '+', null, '=', c];
  const slot = [70, 36, 70, 36, 70], W = sum(slot) + 20;
  let out = '', cx = 10;
  toks.forEach((t, i) => {
    const mid = cx + slot[i] / 2;
    if (t === null) out += shape(kind, mid, 46, 26, { color });
    else if (typeof t === 'number') {
      out += text(mid, 46, String(t), { size: 40 });
      if (level === 1) for (let k = 0; k < t; k++) out += `<circle cx="${r1(mid - 20 + (k % 3) * 20)}" cy="${r1(88 + Math.floor(k / 3) * 18)}" r="6" fill="${col('blue')}"/>`;
    } else out += text(mid, 46, t, { size: 36, color: SUB });
    cx += slot[i];
  });
  const H = level === 1 ? 140 : 92;
  const what = `${color} ${kind}`;
  const mistakes = sub ? [c, c + b, x + 1, x - 1] : [c, x + 1, x - 1, c + (pos === 'first' ? b : a)];
  const ch = numChoices(rng, x, mistakes, n, { min: 0 });
  const eq = sub ? `${c} ${MINUS} ${x} = ${b}` : `${a} + ${b} = ${c}`;
  return puzzle(`What number is hiding under the ${what}?`, svg(W, H, out, 'A number sentence with a hidden number'), ch,
    sub ? `What do you take away from ${c} to leave ${b}?` : 'Count on from the number you know up to the total.',
    `${eq}, so the ${what} is ${x}.`, 'row', { mode: 'picture', toks, x });
}

function coveredDigit(rng, level, n) {
  const a = rng.int(12, 69), b = rng.int(3, 29), c = a + b;
  const nums = [a, b, c];
  const which = rng.int(0, 2), sd = String(nums[which]), pos = rng.int(0, sd.length - 1);
  const digit = +sd[pos];
  const [kind, color] = rng.pick(OBJ);
  const rows = nums.map((v, i) => [...String(v)].map((ch, j) => (i === which && j === pos ? { cover: [kind, color] } : { d: +ch })));
  const carry = (a % 10) + (b % 10) >= 10;
  const mistakes = [carry ? mod(digit + (pos === sd.length - 1 ? 0 : (which === 2 ? -1 : 1)), 10) : null, digit + 1, digit - 1, digit + 2, (digit + 5) % 10].filter((v) => v !== digit);
  const ch = numChoices(rng, digit, mistakes, n, { min: 0, max: 9 });
  return puzzle(`A ${color} ${kind} covers one digit. Which digit is under it?`, columnSum(rows, []), ch,
    'Look at the ones column first. If it adds up to 10 or more, 1 carries to the tens.',
    `The sum is ${a} + ${b} = ${c}, so the covered digit is ${digit}.`, 'row', { mode: 'covered', rows: rows.map((r) => r.map((t) => ('cover' in t ? null : t.d))), digit });
}

const LS = {
  4: { lens: [2, 2], k: 2 }, 5: { lens: [2, 2], k: 3 }, 6: { lens: [3, 2], k: 3 }, 7: { lens: [3, 3], k: 4 },
  8: { lens: [3, 3], k: 5 }, 9: { lens: [3, 3, 2], k: 5 }, 10: { lens: [4, 3], k: 6, word: true },
};

function letterSum(rng, level, n) {
  const cfg = LS[level];
  let k = cfg.k;
  for (let attempt = 0; attempt < 400; attempt++) {
    if (attempt && attempt % 80 === 0 && k > 2) k--;
    const nums = cfg.lens.map((L) => rng.int(10 ** (L - 1), 10 ** L - 1));
    const total = sum(nums);
    const all = [...nums, total].join('');
    const present = [...new Set([...all].map(Number))];
    if (present.length < k) continue;
    const chosen = rng.sample(present, k);
    if (!chosen.some((d) => all.split(String(d)).length > 2)) continue;
    const map = new Map(chosen.map((d, i) => [d, i]));
    const rows = [...nums, total].map((v) => toRow(v, map));
    const sols = solveLetters(rows, k, true, 2);
    if (sols.length !== 1) continue;
    const names = rng.sample(LETTER_POOL, k);
    const lastRow = rows[rows.length - 1];
    const relaxed = solveLetters(rows, k, false, 60);
    const hint = String(total).length > Math.max(...cfg.lens)
      ? 'The sum has more digits than the numbers you add, so its first digit must be a carried 1.'
      : 'Start with the ones column. If a column adds up to 10 or more, carry 1 to the next column.';
    const prompt0 = 'Each letter stands for a digit. The same letter is always the same digit, and different letters are different digits.';
    const eq = `${nums.join(' + ')} = ${total}`;
    if (cfg.word && lastRow.some((t) => 'L' in t)) {
      const word = rowWord(lastRow, names);
      const wrong = relaxed.map((v) => +lastRow.map((t) => ('L' in t ? v[t.L] : t.d)).join('')).filter((v) => v !== total);
      const swapped = +String(total).split('').reverse().join('');
      const ch = numChoices(rng, total, [...rng.shuffle(wrong).slice(0, 3), total + 10, total - 100, swapped], n, { min: 10 ** (String(total).length - 1), step: 9 });
      return puzzle(`${prompt0} What number is the bottom row?`, columnSum(rows, names), ch, hint,
        `The only way that works is ${eq}, so the bottom row, ${word}, is ${total}.`, 'row', { mode: 'letters', rows, k, ask: 'word' });
    }
    const q = rng.int(0, k - 1);
    const v = sols[0][q];
    const wrong = relaxed.map((s) => s[q]).filter((d) => d !== v);
    const others = sols[0].filter((d, i) => i !== q);
    const ch = numChoices(rng, v, [...new Set(wrong)].slice(0, 2).concat(others.slice(0, 2), [v + 1, v - 1]), n, { min: 0, max: 9 });
    return puzzle(`${prompt0} What digit is ${names[q]}?`, columnSum(rows, names), ch, hint,
      `The only way that works is ${eq}, so ${names[q]} is ${v}.`, 'row', { mode: 'letters', rows, k, ask: q });
  }
  throw new Error('letter sum: no unique puzzle');
}

/**
 * Letter sums. Levels 1-2: a shape hides one number in a picture sum (dots help at level 1);
 * level 3: a shape covers one digit of a column addition; levels 4-10: letters stand for digits in a
 * column addition (2 letters at level 4 up to 6 at level 10, 3 numbers at level 9, the value of a
 * whole word at level 10). Every letter sum has exactly one solution (brute force).
 */
function genLetterSums(rng, level) {
  const n = optionCount(level, rng);
  if (level <= 2) return pictureSum(rng, level, n);
  if (level === 3) return coveredDigit(rng, level, n);
  return letterSum(rng, level, n);
}

// =====================================================================
// 4. Counting ways
// =====================================================================

const NAMES = ['Ann', 'Ben', 'Cleo', 'Dev', 'Eli', 'Fay'];
const KID_COLORS = ['red', 'blue', 'green', 'orange', 'purple', 'yellow'];

function shirt(cx, cy, s, color) {
  const p = (x, y) => `${r1(cx + (x * s) / 100)} ${r1(cy + (y * s) / 100)}`;
  return `<path d="M${p(-20, -45)} Q${p(0, -30)} ${p(20, -45)} L${p(50, -22)} L${p(38, -2)} L${p(28, -10)} L${p(28, 45)} L${p(-28, 45)} L${p(-28, -10)} L${p(-38, -2)} L${p(-50, -22)} Z" fill="${col(color)}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
}
function pants(cx, cy, s, color) {
  const p = (x, y) => `${r1(cx + (x * s) / 100)} ${r1(cy + (y * s) / 100)}`;
  return `<path d="M${p(-30, -45)} L${p(30, -45)} L${p(36, 45)} L${p(8, 45)} L${p(0, -8)} L${p(-8, 45)} L${p(-36, 45)} Z" fill="${col(color)}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
}
function hat(cx, cy, s, color) {
  const p = (x, y) => `${r1(cx + (x * s) / 100)} ${r1(cy + (y * s) / 100)}`;
  return `<path d="M${p(-34, 15)} Q${p(-34, -35)} ${p(0, -35)} Q${p(34, -35)} ${p(34, 15)} L${p(55, 15)} L${p(55, 25)} L${p(-34, 25)} Z" fill="${col(color)}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
}

function kid(cx, cy, color, name) {
  return `<circle cx="${r1(cx)}" cy="${r1(cy - 22)}" r="13" fill="${pale('orange')}" stroke="${INK}" stroke-width="2"/>`
    + `<path d="M${r1(cx - 18)} ${r1(cy + 22)} Q${r1(cx - 18)} ${r1(cy - 6)} ${r1(cx)} ${r1(cy - 6)} Q${r1(cx + 18)} ${r1(cy - 6)} ${r1(cx + 18)} ${r1(cy + 22)} Z" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>`
    + (name ? text(cx, cy + 38, name, { size: 15 }) : '');
}

function waysOutfits(rng, level, n) {
  const counts = level === 1 ? [2, rng.int(2, 3)] : level === 2 ? [rng.int(3, 4), rng.int(2, 3)] : [rng.int(2, 3), rng.int(2, 3), 2];
  const ans = counts.reduce((p, c) => p * c, 1);
  const colors = rng.sample(KID_COLORS, 6);
  const rowsDraw = [shirt, pants, hat];
  let out = '';
  counts.forEach((c, r) => {
    for (let i = 0; i < c; i++) out += rowsDraw[r](60 + i * 80, 45 + r * 90, 62, colors[(i + r * 2) % 6]);
  });
  const W = Math.max(...counts) * 80 + 40, H = counts.length * 90;
  const mistakes = [sum(counts), ans + 1, ans - 1, counts.length === 3 ? counts[0] * counts[1] : ans + 2, ans + counts[0]];
  const ch = numChoices(rng, ans, mistakes, n, { min: 1 });
  const what = counts.length === 3 ? 'one shirt, one pair of pants and one hat' : 'one shirt and one pair of pants';
  const why = counts.length === 2
    ? `Each of the ${counts[0]} shirts goes with ${counts[1]} pants: ${new Array(counts[0]).fill(counts[1]).join(' + ')} = ${ans}.`
    : `Each shirt goes with ${counts[1]} pants (${counts[0] * counts[1]} pairs), and each pair goes with 2 hats: ${counts[0] * counts[1]} ${TIMES} 2 = ${ans}.`;
  return puzzle(`How many different outfits can you make with ${what}?`, svg(W, H, out, 'Shirts, pants and hats'), ch,
    'Pick one shirt. How many outfits can you make with it? Then do the same for each shirt.', why, 'row', { mode: 'outfits', counts });
}

function stairsCount(nSteps, moves, broken = 0) {
  const w = new Array(nSteps + 1).fill(0);
  w[0] = 1;
  for (let i = 1; i <= nSteps; i++) {
    if (i === broken) continue;
    for (const m of moves) if (i - m >= 0) w[i] += w[i - m];
  }
  return w;
}

function waysStairs(rng, level, n) {
  const moves = level === 7 ? [1, 2, 3] : [1, 2];
  const N = level <= 3 ? rng.int(3, 4) : level <= 5 ? rng.int(4, 6) : level === 7 ? rng.int(4, 6) : rng.int(7, 9);
  const broken = level === 10 ? rng.int(2, N - 1) : 0;
  const w = stairsCount(N, moves, broken);
  const ans = w[N];
  const plain = stairsCount(N, moves)[N];
  const mistakes = [broken ? plain : N, ans + 1, ans - 1, w[N - 1], stairsCount(N + 1, moves, broken)[N + 1], ans + 2];
  const ch = numChoices(rng, ans, mistakes, n, { min: 1 });
  const s = Math.min(36, 280 / N), H = N * s * 0.75 + 50, W = N * s + 60;
  let d = `M20 ${r1(H - 10)}`;
  for (let i = 0; i < N; i++) d += ` H${r1(20 + (i + 1) * s)} V${r1(H - 10 - (i + 1) * s * 0.75)}`;
  d += ` H${r1(W - 10)} V${r1(H - 10)} Z`;
  let out = `<path d="${d}" fill="${CELL}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
  for (let i = 1; i <= N; i++) {
    const x = 20 + i * s + s / 2, y = H - 10 - i * s * 0.75 + 12;
    if (i === broken) out += line(x - 8, y - 6, x + 8, y + 10, { color: col('red'), sw: 4 }) + line(x - 8, y + 10, x + 8, y - 6, { color: col('red'), sw: 4 });
    else if (i < N) out += text(x, y + 2, String(i), { size: 14, color: INK });
  }
  out += kid(16, H - 40, 'green').replace(/r="13"/, 'r="9"');
  out += shape('star', W - 22, H - 18 - N * s * 0.75, 12, { color: 'yellow' });
  const stem = svg(W + 10, H + 10, out, `A staircase with ${N} steps`);
  const moveWords = moves.length === 3 ? '1, 2 or 3 steps' : '1 step or 2 steps';
  const brokenWords = broken ? ` Step ${broken} is broken, so Kim must not stand on it.` : '';
  let why;
  if (ans <= 5) {
    const list = [];
    const rec = (at, acc) => { if (at === N) { list.push(acc.join('+')); return; } for (const m of moves) if (at + m <= N && at + m !== broken) rec(at + m, acc.concat(m)); };
    rec(0, []);
    why = `The ways are ${list.join(', ')}. That makes ${ans}.`;
  } else {
    why = `Count the ways to reach each step: ${w.slice(1).join(', ')}. Each number adds the ways to the ${moves.length === 3 ? '3 steps' : '2 steps'} below${broken ? ', and the broken step has 0' : ''}. The top has ${ans}.`;
  }
  return puzzle(`Kim climbs ${N} steps to the star. Each move goes up ${moveWords}.${brokenWords} In how many different ways can Kim reach the top?`, stem, ch,
    level <= 4 ? 'Write each way as a list of moves, like 1, 1, 2. Then try every order.' : 'The last move comes from one of the steps just below. Add up the ways to reach those steps.',
    why, 'row', { mode: 'stairs', N, moves, broken });
}

function waysHandshakes(rng, level, n) {
  const N = level <= 4 ? rng.int(4, 5) : rng.int(5, 8);
  const ans = (N * (N - 1)) / 2;
  const teams = level >= 5 && rng.chance(0.5);
  const ch = numChoices(rng, ans, [N * (N - 1), N, ans + 1, ans - 1, N - 1], n, { min: 1 });
  let out = '';
  const colors = KID_COLORS;
  for (let i = 0; i < N; i++) {
    const a = (2 * PI * i) / N - PI / 2;
    out += kid(160 + 110 * Math.cos(a), 115 + 72 * Math.sin(a), colors[i % 6]);
  }
  const seq = Array.from({ length: N - 1 }, (_, i) => N - 1 - i);
  return puzzle(teams ? `${N} teams play a contest. Each team plays every other team once. How many games are played?` : `${N} friends meet. Each friend shakes hands once with every other friend. How many handshakes are there?`,
    svg(320, 230, out, `${N} people`), ch,
    teams ? 'The first team plays all the others. The next team has one game fewer left to play.' : 'The first friend shakes hands with everyone else. The next friend has one handshake fewer left to do.',
    `${teams ? 'The first team plays' : 'The first friend makes'} ${N - 1}, the next ${N - 2} new ones, and so on: ${seq.join(' + ')} = ${ans}.`,
    'row', { mode: 'pairs', N });
}

const fact = (k) => (k <= 1 ? 1 : k * fact(k - 1));

function waysLineup(rng, level, n, kind) {
  const N = kind === 'plain' ? (level <= 5 ? 3 : 4) : kind === 'first' ? 4 : kind === 'together' ? rng.int(4, 5) : 5;
  const names = NAMES.slice(0, N);
  const [A, B] = rng.sample(names, 2);
  let ans, rule, why;
  if (kind === 'plain') {
    ans = fact(N);
    rule = '';
    why = `The first place has ${N} choices, the next ${N - 1}, and so on: ${Array.from({ length: N }, (_, i) => N - i).join(` ${TIMES} `)} = ${ans}.`;
  } else if (kind === 'first') {
    ans = fact(N - 1);
    rule = ` ${A} must stand first.`;
    why = `${A} is fixed in front. The other ${N - 1} can stand in ${Array.from({ length: N - 1 }, (_, i) => N - 1 - i).join(` ${TIMES} `)} = ${ans} orders.`;
  } else if (kind === 'together') {
    ans = 2 * fact(N - 1);
    rule = ` ${A} and ${B} must stand next to each other.`;
    why = `Glue ${A} and ${B} together as one block: ${N - 1} things make ${fact(N - 1)} orders, and the block can be ${A}${B} or ${B}${A}: 2 ${TIMES} ${fact(N - 1)} = ${ans}.`;
  } else {
    ans = fact(N) - 2 * fact(N - 1);
    rule = ` ${A} and ${B} must not stand next to each other.`;
    why = `All orders: ${fact(N)}. Orders with ${A} and ${B} together: 2 ${TIMES} ${fact(N - 1)} = ${2 * fact(N - 1)}. So ${fact(N)} ${MINUS} ${2 * fact(N - 1)} = ${ans}.`;
  }
  const mistakes = [fact(N), fact(N - 1), 2 * fact(N - 1), fact(N) - fact(N - 1), ans + 1, ans - 1, N * N];
  const ch = numChoices(rng, ans, mistakes, n, { min: 1, step: 2 });
  let out = '';
  names.forEach((nm, i) => { out += kid(40 + i * 64, 50, KID_COLORS[i], nm); });
  return puzzle(`${N} friends stand in a line for a photo.${rule} How many different orders are possible?`, svg(N * 64 + 20, 104, out, `${N} friends`), ch,
    kind === 'plain' ? 'Who can stand first? Once they are in place, who can stand second?' : 'Count the orders step by step: fill the places one at a time.',
    why, 'row', { mode: 'lineup', N, kind, A: names.indexOf(A), B: names.indexOf(B) });
}

/** Monotone lattice paths from (0,0) to (w,h) avoiding blocked points, optionally through `via`. */
function latticeCount(w, h, blocks, via) {
  const count = (x0, y0, x1, y1) => {
    const g = Array.from({ length: x1 + 1 }, () => new Array(y1 + 1).fill(0));
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
      if (blocks.some(([bx, by]) => bx === x && by === y)) continue;
      g[x][y] = x === x0 && y === y0 ? 1 : (x > x0 ? g[x - 1][y] : 0) + (y > y0 ? g[x][y - 1] : 0);
    }
    return g[x1][y1];
  };
  return via ? count(0, 0, via[0], via[1]) * count(via[0], via[1], w, h) : count(0, 0, w, h);
}

function waysGrid(rng, level, n) {
  const sizes = level <= 6 ? [[2, 2], [3, 2], [2, 3], [3, 3]] : level <= 8 ? [[3, 3], [4, 2], [3, 4], [4, 3]] : [[4, 4], [4, 3], [5, 3], [5, 4]];
  for (let t = 0; t < 200; t++) {
    const [w, h] = rng.pick(sizes);
    const nb = level <= 6 ? 0 : level <= 8 ? 1 : level === 9 ? 2 : 1;
    const inner = [];
    for (let x = 0; x <= w; x++) for (let y = 0; y <= h; y++) if (!(x === 0 && y === 0) && !(x === w && y === h)) inner.push([x, y]);
    const blocks = rng.sample(inner, nb);
    let via = null;
    if (level === 10) via = rng.pick(inner.filter(([x, y]) => !blocks.some(([bx, by]) => bx === x && by === y) && x > 0 && y > 0 && x < w && y < h));
    const ans = latticeCount(w, h, blocks, via);
    if (ans < 3) continue;
    const plain = latticeCount(w, h, [], null);
    const mistakes = [plain, latticeCount(w, h, blocks, null), ans + 1, ans - 1, w * h, w + h, ans + 2];
    const ch = numChoices(rng, ans, mistakes, n, { min: 1 });
    const s = Math.min(60, 260 / w, 200 / h), ox = 30, oy = 20, H = h * s + 50, W = w * s + 60;
    const P = (x, y) => [ox + x * s, oy + (h - y) * s];
    let out = '';
    for (let x = 0; x <= w; x++) out += line(...P(x, 0), ...P(x, h), { sw: 3, color: SUB });
    for (let y = 0; y <= h; y++) out += line(...P(0, y), ...P(w, y), { sw: 3, color: SUB });
    for (const [bx, by] of blocks) {
      const [x, y] = P(bx, by);
      out += `<circle cx="${r1(x)}" cy="${r1(y)}" r="11" fill="${CELL}" stroke="${col('red')}" stroke-width="3"/>` + line(x - 6, y - 6, x + 6, y + 6, { color: col('red'), sw: 3.5 }) + line(x - 6, y + 6, x + 6, y - 6, { color: col('red'), sw: 3.5 });
    }
    if (via) { const [x, y] = P(...via); out += `<circle cx="${r1(x)}" cy="${r1(y)}" r="11" fill="none" stroke="${col('blue')}" stroke-width="4"/>`; }
    const [sx, sy] = P(0, 0), [gx, gy] = P(w, h);
    out += `<circle cx="${sx}" cy="${sy}" r="10" fill="${col('green')}" stroke="${INK}" stroke-width="2"/>` + shape('star', gx, gy, 14, { color: 'red' });
    const rules = (blocks.length ? ` Paths cannot pass through a crossed-out point.` : '') + (via ? ' Every path must pass through the blue ring.' : '');
    return puzzle(`Moving only right or up along the lines, how many different paths go from the green dot to the red star?${rules}`, svg(W, H, out, `A grid ${w} squares wide and ${h} squares tall`), ch,
      'Write at each point how many ways reach it: add the number from the left and the number from below.',
      `Adding up the ways point by point gives ${ans} at the star.${blocks.length || via ? ` Without the rules there would be ${plain}.` : ''}`,
      'row', { mode: 'grid', w, h, blocks, via });
  }
  throw new Error('grid ways failed');
}

function waysCodes(rng, level, n, kind) {
  if (kind === 'increasing') {
    const m = rng.int(5, 8), len = rng.pick([3, 3, 4]);
    let ans = 0;
    const rec = (start, left) => { if (left === 0) { ans++; return; } for (let d = start; d <= m; d++) rec(d + 1, left - 1); };
    rec(1, len);
    const perm = fact(m) / fact(m - len);
    const ch = numChoices(rng, ans, [perm, ans + 1, ans - 1, m ** len > 999 ? ans * 2 : m ** len, ans + m], n, { min: 1 });
    return puzzle(`How many ${len}-digit numbers use only the digits 1 to ${m}, with each digit bigger than the one before it (like ${Array.from({ length: len }, (_, i) => i + 2).join('')})?`,
      cardRow(Array.from({ length: m }, (_, i) => i + 1)), ch,
      'Once you choose which digits to use, there is only one way to put them in order.',
      `Each number is just a choice of ${len} different digits from ${m}; listing the choices gives ${ans}.`, 'row', { mode: 'increasing', m, len });
  }
  const withZero = level >= 8 && rng.chance(0.6);
  const digits = desc(rng.sample(withZero ? [1, 2, 3, 4, 5, 6, 7, 8, 9] : [1, 2, 3, 4, 5, 6, 7, 8, 9], withZero ? 3 : rng.int(3, 4)).concat(withZero ? [0] : []));
  const len = 3;
  const rule = level >= 8 && rng.chance(0.5) ? 'even' : 'any';
  const list = [];
  const rec = (acc, used) => {
    if (acc.length === len) { list.push(acc.slice()); return; }
    digits.forEach((d, i) => { if (!used[i]) { used[i] = true; acc.push(d); rec(acc, used); acc.pop(); used[i] = false; } });
  };
  rec([], []);
  const ok = (a) => a[0] !== 0 && (rule === 'any' || a[len - 1] % 2 === 0);
  const ans = list.filter(ok).length;
  const noLead = list.filter((a) => rule === 'any' || a[len - 1] % 2 === 0).length;
  const ch = numChoices(rng, ans, [list.length, noLead, digits.length ** len, ans + 1, ans - 1, ans * 2], n, { min: 1 });
  const ruleWords = rule === 'even' ? ' even' : '';
  return puzzle(`How many different${ruleWords} 3-digit numbers can you make with these cards? Use each card at most once.`, cardRow(digits), ch,
    withZero ? 'A number cannot start with 0. Fill the places one at a time.' : 'Fill the places one at a time: how many cards can go first, then second, then third?',
    `Trying every order of 3 cards${withZero ? ', without a 0 in front' : ''}${rule === 'even' ? ' and with an even last digit' : ''} gives ${ans}.`,
    'row', { mode: 'codes', digits, len, rule });
}

const WAYS_MODES = {
  1: ['outfits'], 2: ['outfits'], 3: ['outfits', 'stairs'], 4: ['pairs', 'stairs'], 5: ['plain', 'pairs', 'stairs'],
  6: ['grid', 'plain', 'first'], 7: ['grid', 'stairs', 'codes'], 8: ['codes', 'together', 'grid'], 9: ['grid', 'stairs', 'increasing'], 10: ['grid', 'apart', 'stairs'],
};

/**
 * Counting ways. Levels 1-3 outfits from shirts, pants and hats; 3-5 staircases (1 or 2 steps at a
 * time), handshakes and line-ups; 6-8 grid paths (with closed points from level 7), cards making
 * numbers and line-ups with a rule; 9-10 bigger grids, numbers with rising digits, staircases with
 * a broken step and line-ups with two friends kept apart.
 */
function genCountingWays(rng, level) {
  const n = optionCount(level, rng);
  const mode = rng.pick(WAYS_MODES[level]);
  if (mode === 'outfits') return waysOutfits(rng, level, n);
  if (mode === 'stairs') return waysStairs(rng, level, n);
  if (mode === 'pairs') return waysHandshakes(rng, level, n);
  if (mode === 'grid') return waysGrid(rng, level, n);
  if (mode === 'codes' || mode === 'increasing') return waysCodes(rng, level, n, mode);
  return waysLineup(rng, level, n, mode);
}

// =====================================================================
// 5. Digit puzzles
// =====================================================================

const digitsOf = (v) => String(v).split('').map(Number);
const digitSum = (v) => sum(digitsOf(Math.abs(v)));
/** Every number made from the cards (each used once), using `len` of them. */
function cardNumbers(cards, len) {
  const out = [];
  const rec = (acc, used) => {
    if (acc.length === len) { out.push(acc.join('')); return; }
    cards.forEach((d, i) => { if (!used[i]) { used[i] = true; acc.push(d); rec(acc, used); acc.pop(); used[i] = false; } });
  };
  rec([], []);
  return [...new Set(out)];
}

/** Every `len`-digit string made from the card digits when a card may be used more than once. */
function repeatNumbers(cards, len) {
  let out = [''];
  for (let i = 0; i < len; i++) out = out.flatMap((s) => cards.map((d) => s + d));
  return out.filter((s) => s[0] !== '0');
}

/**
 * Options for "the biggest (or smallest) number you can make": the answer plus wrong values, split at
 * random between the side past the answer (`beyond`: numbers that break a rule, such as a card used
 * twice) and the other side (`inside`: numbers that keep the rules but are not the best), then numbers
 * near the answer. So the answer is not always the biggest or smallest option.
 */
function extremeChoices(rng, ans, beyond, inside, n, big) {
  const need = n - 1, a = Number(ans);
  const seen = new Set([a]);
  const side = (list, sign) => {
    const out = [];
    const add = (s) => {
      const v = Number(s);
      if (v >= 1 && !seen.has(v) && Math.sign(v - a) === sign && out.length < need) { seen.add(v); out.push(String(s)); }
    };
    list.forEach(add);
    for (let d = 1; out.length < need && d < 400; d++) add(String(a + sign * d));
    return out;
  };
  const past = side(beyond, big ? 1 : -1), other = side(inside, big ? -1 : 1);
  const k = rng.int(Math.max(0, need - other.length), Math.min(need, past.length));
  const order = rng.shuffle([String(ans), ...past.slice(0, k), ...other.slice(0, need - k)]);
  return { options: order.map((v) => ({ html: numberOption(v), label: v })), answer: order.indexOf(String(ans)), values: order };
}

function digitsCards(rng, level, n, kind) {
  let cards, len, big, ans, strs;
  if (kind === 'big2' || kind === 'small2') { cards = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 2); len = 2; big = kind === 'big2'; }
  else if (kind === 'pick2') { cards = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 3); len = 2; big = rng.chance(0.6); }
  else if (kind === 'big3') { cards = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 3); len = 3; big = rng.chance(0.5); }
  else { cards = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], rng.int(2, 3)).concat([0]); cards = rng.shuffle(cards); len = cards.length; big = false; }
  strs = cardNumbers(cards, len);
  const valid = strs.filter((s) => s[0] !== '0').map(Number).sort((a, b) => a - b);
  ans = big ? valid[valid.length - 1] : valid[0];
  const leadZero = strs.filter((s) => s[0] === '0').sort()[0];
  // Past the answer: a number starting with 0, a card used twice, or (when only some cards are used) all of them.
  const closest = (list) => list.sort((x, y) => Math.abs(Number(x) - ans) - Math.abs(Number(y) - ans));
  const beyond = [];
  if (leadZero) beyond.push(leadZero);
  const reuse = repeatNumbers(cards, len).filter((s) => !strs.includes(s) && (big ? Number(s) > ans : Number(s) < ans));
  const allCards = len < cards.length ? cardNumbers(cards, cards.length).filter((s) => s[0] !== '0' && (big ? Number(s) > ans : Number(s) < ans)) : [];
  beyond.push(...closest(reuse).slice(0, 3), ...closest(allCards).slice(0, 1), ...closest(reuse).slice(3));
  // On the other side: the next best numbers, the cards added up, the opposite extreme.
  const inside = (big ? valid.slice().reverse().slice(1) : valid.slice(1)).slice(0, 3).map(String);
  if (len === 2 && cards.length === 2) inside.push(String(sum(cards)));
  inside.push(String(big ? valid[0] : valid[valid.length - 1]));
  const ch = extremeChoices(rng, ans, beyond, inside, n, big);
  const what = len === cards.length ? 'all the cards' : `${len} of the cards`;
  const why = big ? `Put the biggest digits first: ${ans}.` : leadZero ? `A number cannot start with 0, so put the smallest other digit first, then 0: ${ans}.` : `Put the smallest digits first: ${ans}.`;
  return puzzle(`Use ${what} to make a number. What is the ${big ? 'biggest' : 'smallest'} number you can make?`, cardRow(cards), ch,
    big ? 'The first digit counts the most. Which card should go first?' : leadZero ? 'A number cannot start with 0.' : 'The first digit counts the most. Which card should go first?',
    why, 'row', { mode: 'cards', cards, len, big });
}

function digitsCount(rng, level, n, kind) {
  const N = kind === 'count' ? rng.int(20, 60) : rng.int(25, 70);
  const d = rng.int(1, 9);
  let numbers = 0, times = 0;
  for (let v = 1; v <= N; v++) { const c = digitsOf(v).filter((x) => x === d).length; times += c; if (c) numbers++; }
  const ans = kind === 'count' ? numbers : times;
  const other = kind === 'count' ? times : numbers;
  let ones = 0;
  for (let v = 1; v <= N; v++) if (v % 10 === d) ones++;
  const ch = numChoices(rng, ans, [other, ones, ans + 1, ans - 1, ans + 2], n, { min: 0 });
  const tiles = [1, 2, 3, '...', N];
  const g = tiles.map((t, i) => (t === '...' ? text(40 + i * 62, 40, '...', { size: 24, color: SUB }) : tag(40 + i * 62, 40, String(t), { size: 20, w: 52 }))).join('');
  const prompt = kind === 'count'
    ? `Think of all the numbers from 1 to ${N}. How many of them have the digit ${d} in them?`
    : `You write all the numbers from 1 to ${N}. How many times do you write the digit ${d}?`;
  const ddNote = d * 11 <= N ? ` (${d * 11} has two ${d}s${kind === 'count' ? ' but is one number' : ', so it counts twice'})` : '';
  return puzzle(prompt, svg(320, 80, g, `The numbers 1 to ${N}`), ch,
    'Look at the ones digits and the tens digits separately, then watch for numbers counted twice.',
    `${kind === 'count' ? `${ans} numbers have a ${d}` : `The digit ${d} is written ${plural(ans, 'time')}`}${ddNote}.`, 'row', { mode: kind, N, d });
}

function pageDigits(N) {
  let t = 0;
  for (let v = 1; v <= N; v++) t += String(v).length;
  return t;
}

function digitsPages(rng, level, n, back) {
  const N = back ? rng.int(100, 400) : rng.int(15, 120);
  const D = pageDigits(N);
  const book = rect(110, 15, 100, 120, { fill: CELL, stroke: INK, sw: 3, rx: 6 }) + rect(110, 15, 14, 120, { fill: col('green'), stroke: INK, sw: 3 })
    + text(167, 60, back ? '?' : `${N}`, { size: 30 }) + text(167, 95, 'pages', { size: 16, color: SUB });
  const stem = svg(320, 150, book, 'A book');
  if (!back) {
    const ch = numChoices(rng, D, [N, 2 * N, 2 * N - 9, D + 1, D - 1, 3 * N - 108], n, { min: 1 });
    const parts = N >= 100 ? `9 one-digit pages, 90 two-digit pages and ${N - 99} three-digit pages: 9 + 180 + ${3 * (N - 99)}` : `9 one-digit pages and ${N - 9} two-digit pages: 9 + ${2 * (N - 9)}`;
    return puzzle(`A book has ${N} pages, numbered 1 to ${N}. How many digits are printed to number all the pages?`, stem, ch,
      'Pages 1 to 9 use one digit each. Pages 10 to 99 use two digits each.', `There are ${parts} = ${D} digits.`, 'row', { mode: 'pages', N });
  }
  const ch = numChoices(rng, N, [Math.round(D / 3), Math.floor((D + 9) / 2), N + 1, N - 1, N + 10, N - 10], n, { min: 10 });
  return puzzle(`It takes ${D} digits to number all the pages of a book, starting from page 1. How many pages does the book have?`, stem, ch,
    'Pages 1 to 9 use 9 digits and pages 10 to 99 use 180. Share out what is left 3 at a time.',
    `9 + 180 = 189 digits reach page 99. The other ${D - 189} digits make ${(D - 189) / 3} three-digit pages, so the last page is ${N}.`, 'row', { mode: 'pagesBack', D });
}

function digitsBest(rng, level, n, kind) {
  const cards = rng.sample([1, 2, 3, 4, 5, 6, 7, 8, 9], 4);
  const perms = cardNumbers(cards, 4);
  const score = (s) => {
    const a = +s.slice(0, 2), b = +s.slice(2);
    return kind === 'sum' ? a + b : kind === 'diff' ? a - b : a * b;
  };
  const vals = [...new Set(perms.map(score))].sort((x, y) => y - x);
  const ans = vals[0];
  const sorted = desc(cards);
  const greedyVal = score(`${sorted[0]}${sorted[1]}${sorted[2]}${sorted[3]}`);
  // Past the answer: a card used twice (one card left out), the closest such results first.
  const reused = new Set();
  for (const s of repeatNumbers(cards, 4)) {
    const counts = cards.map((d) => s.split('').filter((x) => x === String(d)).length);
    if (counts.filter((c) => c === 2).length === 1 && counts.filter((c) => c === 0).length === 1) reused.add(score(s));
  }
  const beyond = [...reused].filter((v) => v > ans).sort((x, y) => x - y).slice(0, 4);
  const ch = numChoices(rng, ans, [greedyVal, ...vals.slice(1, 6), ...beyond], n, { min: 1 });
  const word = kind === 'sum' ? 'biggest sum' : kind === 'diff' ? 'biggest difference' : 'biggest product';
  const op = kind === 'sum' ? '+' : kind === 'diff' ? MINUS : TIMES;
  const best = perms.find((s) => score(s) === ans);
  const g = card(55, 45, '', { w: 44, h: 56, color: 'yellow' }) + card(103, 45, '', { w: 44, h: 56, color: 'yellow' }) + text(150, 45, op, { size: 32 })
    + card(197, 45, '', { w: 44, h: 56, color: 'yellow' }) + card(245, 45, '', { w: 44, h: 56, color: 'yellow' });
  const cardsSvg = cards.map((d, i) => card(70 + i * 60, 130, d)).join('');
  return puzzle(`Put the four cards in the boxes to make two 2-digit numbers. What is the ${word} you can get?`, svg(300, 170, g + cardsSvg, `Cards ${cards.join(', ')} and two pairs of boxes`), ch,
    kind === 'prod' ? 'Big digits should go in the tens places. Then try both ways of placing the small digits.' : 'The tens digits count ten times as much as the ones digits.',
    `The best is ${best.slice(0, 2)} ${op} ${best.slice(2)} = ${ans}.`, 'row', { mode: 'best', cards, kind });
}

function digitsSumCount(rng, level, n) {
  let A, B, S, ans;
  do {
    A = rng.int(10, 120);
    B = A + rng.int(30, 90);
    S = rng.int(5, 14);
    ans = 0;
    for (let v = A; v <= B; v++) if (digitSum(v) === S) ans++;
  } while (ans < 2);
  const cnt = (s) => { let c = 0; for (let v = A; v <= B; v++) if (digitSum(v) === s) c++; return c; };
  const ch = numChoices(rng, ans, [cnt(S + 1), cnt(S - 1), ans + 1, ans - 1], n, { min: 0 });
  const list = [];
  for (let v = A; v <= B; v++) if (digitSum(v) === S) list.push(v);
  return puzzle(`How many numbers from ${A} to ${B} have digits that add up to ${S}?`, svg(320, 70, tag(80, 35, String(A), { size: 22, w: 70 }) + text(160, 35, 'to', { size: 20, color: SUB }) + tag(240, 35, String(B), { size: 22, w: 70 }), `From ${A} to ${B}`), ch,
    'Go through the tens one at a time. For each tens digit, which ones digit makes the right total?',
    `They are ${list.join(', ')}: ${ans} numbers.`, 'row', { mode: 'digitSum', A, B, S });
}

const allDifferent = (v) => new Set(String(v)).size === String(v).length;

function digitsNextYear(rng, level, n) {
  let Y, ans;
  do {
    Y = rng.int(1960, 2150);
    ans = Y + 1;
    while (!allDifferent(ans)) ans++;
  } while (ans - Y < 3);
  let second = ans + 1;
  while (!allDifferent(second)) second++;
  let prev = Y;
  while (!allDifferent(prev) && prev > 1000) prev--;
  const ch = numChoices(rng, ans, [second, prev === Y ? null : prev, Y + 1, ans + 10, ans - 10], n, { min: 1000 });
  return puzzle(`It is the year ${Y}. What is the next year whose four digits are all different?`, calendarCard('Year', String(Y)), ch,
    'Keep the first digits if you can, and change the last digits as little as possible.',
    `Every year from ${Y + 1} to ${ans - 1} repeats a digit. ${ans} is the first with four different digits.`, 'row', { mode: 'nextYear', Y });
}

function digitsSmallest(rng, level, n) {
  const S = rng.int(16, 30);
  let best = Infinity;
  for (let mask = 1; mask < 1024; mask++) {
    const ds = [];
    for (let d = 0; d <= 9; d++) if (mask & (1 << d)) ds.push(d);
    if (sum(ds) !== S) continue;
    const nz = ds.filter((d) => d > 0);
    const lead = Math.min(...nz);
    const rest = ds.slice(); rest.splice(rest.indexOf(lead), 1);
    const v = +[lead, ...rest.sort((a, b) => a - b)].join('');
    best = Math.min(best, v);
  }
  // With repeats allowed, the smallest is the fewest digits, 9s at the end.
  const k = Math.ceil(S / 9), first = S - 9 * (k - 1);
  const rep = +(String(first) + '9'.repeat(k - 1));
  const rev = +String(best).split('').reverse().join('');
  let next = best + 1;
  while (!(allDifferent(next) && digitSum(next) === S)) next++;
  const ch = numChoices(rng, best, [rep, rev, next, best + 9], n, { min: 1 });
  return puzzle(`What is the smallest number whose digits are all different and add up to ${S}?`, '', ch,
    'Fewer digits make a smaller number, so use big digits. Then put the digits in order from smallest to biggest.',
    `With all digits different you need ${String(best).length} digits for ${S}. The smallest order is ${best}.`, 'row', { mode: 'smallest', S });
}

function digitsCount3(rng, level, n) {
  const S = rng.pick([rng.int(4, 11), rng.int(18, 25)]);
  let ans = 0, withZero = 0;
  for (let v = 0; v <= 999; v++) if (digitSum(v) === S) { withZero++; if (v >= 100) ans++; }
  const ch = numChoices(rng, ans, [withZero, ans + 1, ans - 1, ans + S], n, { min: 1 });
  const list = [];
  for (let v = 100; v <= 999; v++) if (digitSum(v) === S) list.push(v);
  return puzzle(`How many 3-digit numbers have digits that add up to ${S}?`, '', ch,
    'Fix the first digit, then count how many ways the last two digits make the rest.',
    ans <= 10 ? `They are ${list.join(', ')}: ${ans} numbers.` : `Going through each first digit and counting the pairs for the last two digits gives ${ans}.`, 'row', { mode: 'count3', S });
}

const DIGIT_MODES = {
  1: ['big2'], 2: ['pick2', 'small2'], 3: ['big3'], 4: ['zero', 'count'], 5: ['pages', 'write'],
  6: ['sum', 'write'], 7: ['digitSum', 'diff'], 8: ['nextYear', 'digitSum'], 9: ['pagesBack', 'prod'], 10: ['smallest', 'count3', 'prod'],
};

/**
 * Digit puzzles (Kangaroo style). Levels 1-4 the biggest or smallest number from digit cards (a 0
 * card at level 4); 4-6 counting digits from 1 to N and page numbers; 6-9 cards making the best sum,
 * difference or product, digit sums in a range, the next year with all different digits and pages
 * from a digit count; 10 the smallest number with different digits and a given digit sum, and
 * 3-digit numbers with a given digit sum.
 */
function genDigits(rng, level) {
  const n = optionCount(level, rng);
  const mode = rng.pick(DIGIT_MODES[level]);
  switch (mode) {
    case 'big2': case 'small2': case 'pick2': case 'big3': case 'zero': return digitsCards(rng, level, n, mode);
    case 'count': case 'write': return digitsCount(rng, level, n, mode);
    case 'pages': return digitsPages(rng, level, n, false);
    case 'pagesBack': return digitsPages(rng, level, n, true);
    case 'sum': case 'diff': case 'prod': return digitsBest(rng, level, n, mode);
    case 'digitSum': return digitsSumCount(rng, level, n);
    case 'nextYear': return digitsNextYear(rng, level, n);
    case 'smallest': return digitsSmallest(rng, level, n);
    default: return digitsCount3(rng, level, n);
  }
}

// =====================================================================
// 6. Story sums
// =====================================================================

function apple(cx, cy, r = 13) {
  return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r}" fill="${col('red')}" stroke="${INK}" stroke-width="2"/>`
    + line(cx, cy - r, cx + 2, cy - r - 6, { sw: 2.5 })
    + `<ellipse cx="${r1(cx + 7)}" cy="${r1(cy - r - 3)}" rx="6" ry="3" fill="${col('green')}" stroke="${INK}" stroke-width="1.2"/>`;
}
function basket(cx, cy, k) {
  let out = '';
  const per = Math.min(k, 4);
  for (let i = 0; i < k; i++) {
    const row = Math.floor(i / per), inRow = Math.min(per, k - row * per);
    out += apple(cx + (i % per - (inRow - 1) / 2) * 26, cy - 8 - row * 22);
  }
  out += `<path d="M${cx - 55} ${cy} L${cx + 55} ${cy} L${cx + 42} ${cy + 46} L${cx - 42} ${cy + 46} Z" fill="${pale('orange')}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
  out += line(cx - 50, cy + 15, cx + 50, cy + 15, { color: lineCol('orange'), sw: 2 }) + line(cx - 46, cy + 30, cx + 46, cy + 30, { color: lineCol('orange'), sw: 2 });
  return out;
}
function bird(cx, cy, color) {
  return `<ellipse cx="${r1(cx)}" cy="${r1(cy)}" rx="15" ry="11" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>`
    + `<circle cx="${r1(cx + 12)}" cy="${r1(cy - 9)}" r="7" fill="${col(color)}" stroke="${INK}" stroke-width="2"/>`
    + `<polygon points="${r1(cx + 18)},${r1(cy - 11)} ${r1(cx + 26)},${r1(cy - 8)} ${r1(cx + 18)},${r1(cy - 5)}" fill="${col('orange')}" stroke="${INK}" stroke-width="1"/>`
    + `<circle cx="${r1(cx + 13)}" cy="${r1(cy - 10)}" r="1.6" fill="${INK}"/>`;
}
function animal(cx, cy, kind) {
  const leg = (x, len = 14) => line(x, cy + 6, x, cy + 6 + len, { sw: 2.5 });
  if (kind === 'chicken') {
    return leg(cx - 4) + leg(cx + 4) + `<circle cx="${cx}" cy="${cy - 2}" r="14" fill="${col('yellow')}" stroke="${INK}" stroke-width="2"/>`
      + `<circle cx="${cx + 11}" cy="${cy - 14}" r="7" fill="${col('yellow')}" stroke="${INK}" stroke-width="2"/>`
      + `<polygon points="${cx + 17},${cy - 16} ${cx + 24},${cy - 13} ${cx + 17},${cy - 10}" fill="${col('orange')}"/>` + `<circle cx="${cx + 12}" cy="${cy - 15}" r="1.5" fill="${INK}"/>`;
  }
  if (kind === 'spider') {
    let out = '';
    for (let i = 0; i < 4; i++) {
      const y = cy - 6 + i * 5;
      out += `<polyline points="${cx - 8},${y} ${cx - 18},${y - 6} ${cx - 24},${y + 8}" fill="none" stroke="${INK}" stroke-width="2"/>`;
      out += `<polyline points="${cx + 8},${y} ${cx + 18},${y - 6} ${cx + 24},${y + 8}" fill="none" stroke="${INK}" stroke-width="2"/>`;
    }
    return out + `<circle cx="${cx}" cy="${cy}" r="11" fill="${col('purple')}" stroke="${INK}" stroke-width="2"/>`;
  }
  const c = kind === 'rabbit' ? 'blue' : 'orange';
  let out = leg(cx - 14) + leg(cx - 6) + leg(cx + 6) + leg(cx + 14);
  out += `<ellipse cx="${cx}" cy="${cy}" rx="21" ry="11" fill="${col(c)}" stroke="${INK}" stroke-width="2"/>`;
  if (kind === 'rabbit') out += `<ellipse cx="${cx + 19}" cy="${cy - 26}" rx="3.5" ry="10" fill="${col(c)}" stroke="${INK}" stroke-width="2"/><ellipse cx="${cx + 26}" cy="${cy - 25}" rx="3.5" ry="10" fill="${col(c)}" stroke="${INK}" stroke-width="2"/>`;
  out += `<circle cx="${cx + 21}" cy="${cy - 10}" r="9" fill="${col(c)}" stroke="${INK}" stroke-width="2"/><circle cx="${cx + 24}" cy="${cy - 12}" r="1.6" fill="${INK}"/>`;
  if (kind === 'dog') out += `<ellipse cx="${cx + 15}" cy="${cy - 10}" rx="3.5" ry="7" fill="${lineCol('orange')}"/>` + line(cx - 20, cy - 4, cx - 28, cy - 14, { sw: 2.5 });
  return out;
}
function cookie(cx, cy, r = 12) {
  return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r}" fill="${pale('orange')}" stroke="${lineCol('orange')}" stroke-width="2.5"/>`
    + `<circle cx="${r1(cx - 4)}" cy="${r1(cy - 3)}" r="2" fill="${INK}"/><circle cx="${r1(cx + 4)}" cy="${r1(cy + 2)}" r="2" fill="${INK}"/><circle cx="${r1(cx - 1)}" cy="${r1(cy + 5)}" r="1.6" fill="${INK}"/>`;
}
/** Animals in a row (wrapping); returns markup and height. */
function animalRow(list, W = 330) {
  const per = Math.floor(W / 74), rows = Math.ceil(list.length / per);
  let out = '';
  list.forEach((k, i) => { const row = Math.floor(i / per), inRow = Math.min(per, list.length - row * per); out += animal(W / 2 + (i % per - (inRow - 1) / 2) * 74 - 4, 40 + row * 64, k); });
  return { out, H: rows * 64 + 18 };
}

function storyBasic(rng, level, kind) {
  if (kind === 'baskets') {
    const ks = level === 1 ? [rng.int(1, 4), rng.int(1, 4)] : [rng.int(1, 4), rng.int(1, 4), rng.int(1, 4)];
    const ans = sum(ks);
    const out = ks.map((k, i) => basket(70 + i * 130, 80, k)).join('');
    return { prompt: 'How many apples are there in all?', stem: svg(ks.length * 130 + 10, 140, out, `${ks.length} baskets of apples`), ans,
      mistakes: [ks[0], ans + 1, ans - 1, ks.length, ans - ks[ks.length - 1]], hint: 'Count the apples in one basket, then keep counting in the next.',
      why: `${joinPlus(ks)} = ${ans}.`, model: { kind, parts: ks } };
  }
  if (kind === 'birds') {
    const N = rng.int(4, level === 1 ? 6 : 8), k = rng.int(1, N - 2);
    let out = line(10, 130, 320, 130, { color: lineCol('orange'), sw: 7 });
    const colors = ['blue', 'red', 'green', 'purple'];
    for (let i = 0; i < N - k; i++) out += bird(30 + i * 44, 112, colors[i % 4]);
    for (let i = 0; i < k; i++) out += bird(80 + i * 60, 40 + (i % 2) * 18, colors[(i + 1) % 4]) + line(60 + i * 60, 74, 72 + i * 60, 58, { color: SUB, sw: 2, dash: '4 4' });
    return { prompt: `There were ${N} birds on the branch. ${plural(k, 'bird')} flew away. How many birds are left on the branch?`, stem: svg(340, 150, out, 'Birds on a branch'), ans: N - k,
      mistakes: [N, N + k, k, N - k + 1, N - k - 1], hint: 'Start with all the birds, then take away the ones that flew.', why: `${N} ${MINUS} ${k} = ${N - k}.`, model: { kind, N, k } };
  }
  if (kind === 'more') {
    const a = rng.int(5, 10), b = rng.int(2, a - 1);
    const [n1, n2] = rng.sample(NAMES, 2);
    let out = text(30, 30, n1, { size: 16, anchor: 'start' }) + text(30, 85, n2, { size: 16, anchor: 'start' });
    for (let i = 0; i < a; i++) out += shape('star', 95 + i * 24, 30, 10, { color: 'yellow' });
    for (let i = 0; i < b; i++) out += shape('star', 95 + i * 24, 85, 10, { color: 'yellow' });
    return { prompt: `${n1} has ${a} stars. ${n2} has ${b} stars. How many more stars does ${n1} have than ${n2}?`, stem: svg(340, 110, out, 'Two rows of stars'), ans: a - b,
      mistakes: [a, b, a + b, a - b + 1, a - b - 1], hint: 'Match the stars in pairs. How many have no partner?', why: `${a} ${MINUS} ${b} = ${a - b}.`, model: { kind, a, b } };
  }
  if (kind === 'groups') {
    const g = rng.int(2, 4), k = rng.int(2, 5);
    let out = '';
    for (let i = 0; i < g; i++) {
      const cx = 50 + i * 80;
      out += `<ellipse cx="${cx}" cy="70" rx="36" ry="16" fill="${CELL}" stroke="${INK}" stroke-width="2"/>`;
      for (let j = 0; j < k; j++) out += cookie(cx - ((Math.min(k, 3) - 1) * 11) + (j % 3) * 22, 62 - Math.floor(j / 3) * 18, 10);
    }
    return { prompt: `There are ${g} plates with ${plural(k, 'cookie')} on each plate. How many cookies are there in all?`, stem: svg(g * 80 + 20, 100, out, `${g} plates of cookies`), ans: g * k,
      mistakes: [g + k, g * k + 1, g * k - 1, g * k + k, k], hint: 'Count the cookies on one plate, then add that many again for each plate.', why: `${new Array(g).fill(k).join(' + ')} = ${g * k}.`, model: { kind, g, k } };
  }
  // share
  const m = rng.int(2, 4), e = rng.int(2, 4), total = m * e;
  let out = '';
  for (let i = 0; i < total; i++) out += cookie(30 + (i % 8) * 36, 25 + Math.floor(i / 8) * 30);
  for (let i = 0; i < m; i++) out += kid(60 + i * 70, 120, KID_COLORS[i]);
  return { prompt: `${total} cookies are shared fairly by ${m} children. How many cookies does each child get?`, stem: svg(310, 160, out, `${total} cookies and ${m} children`), ans: e,
    mistakes: [total - m, m, e + 1, e - 1, total], hint: 'Give out the cookies one at a time to each child, round and round.', why: `${total} shared by ${m} is ${e} each, because ${m} ${TIMES} ${e} = ${total}.`, model: { kind: 'share', total, m } };
}

function storyLegs(rng, level) {
  const kinds = level <= 4 ? ['chicken', 'dog'] : ['chicken', 'dog', 'spider'];
  const counts = kinds.map(() => rng.int(1, level <= 4 ? 3 : 3));
  const legsOf = { chicken: 2, dog: 4, spider: 8 };
  const list = rng.shuffle(kinds.flatMap((k, i) => new Array(counts[i]).fill(k)));
  const ans = sum(kinds.map((k, i) => counts[i] * legsOf[k]));
  const heads = sum(counts);
  const row = animalRow(list);
  const parts = kinds.map((k, i) => `${plural(counts[i], k)} ${counts[i] === 1 ? 'has' : 'have'} ${counts[i] * legsOf[k]} legs`);
  return { prompt: kinds.length === 2 ? 'Chickens have 2 legs and dogs have 4. How many legs are there in all?' : 'Chickens have 2 legs, dogs have 4 and spiders have 8. How many legs are there in all?',
    stem: svg(330, row.H, row.out, 'Animals'), ans, mistakes: [heads, 4 * heads, 2 * heads, ans + 2, ans - 2],
    hint: 'Count the legs for each kind of animal, then add.', why: `${parts.join(', ')}. In all: ${ans}.`, model: { kind: 'legs', counts, legs: kinds.map((k) => legsOf[k]) } };
}

function storyTwoStep(rng) {
  const a = rng.int(8, 15), b = rng.int(2, a - 3), c = rng.int(2, 7);
  const [nm] = rng.sample(NAMES, 1);
  let out = '';
  for (let i = 0; i < a; i++) out += `<circle cx="${30 + (i % 8) * 36}" cy="${30 + Math.floor(i / 8) * 34}" r="12" fill="${col(KID_COLORS[i % 5])}" stroke="${INK}" stroke-width="2"/>`;
  const ans = a - b + c;
  return { prompt: `${nm} has ${a} marbles. ${nm} gives ${b} away, then finds ${c} more. How many marbles does ${nm} have now?`, stem: svg(310, 90, out, `${a} marbles`), ans,
    mistakes: [a + b + c, a - b - c, a - b, a + c, ans + 1], hint: 'Do one step at a time: first the marbles given away, then the ones found.', why: `${a} ${MINUS} ${b} = ${a - b}, and ${a - b} + ${c} = ${ans}.`, model: { kind: 'twoStep', a, b, c } };
}

function personPic(entries) {
  let out = '';
  entries.forEach(([label, age, color, big], i) => {
    const cx = 70 + i * 120, s = big ? 1.25 : 1;
    out += `<g transform="translate(${cx} ${big ? 70 : 82}) scale(${s})">${kid(0, 0, color)}</g>` + tag(cx, 140, age, { size: 18, w: 64 }) + text(cx, 172, label, { size: 15, color: SUB });
  });
  return svg(entries.length * 120 + 20, 190, out, 'People and their ages');
}

function storyAges(rng, level) {
  const a = rng.int(4, 9), b = rng.int(2, 6), c = rng.int(2, 6);
  const [nm] = rng.sample(['Mia', 'Leo', 'Ava', 'Sam'], 1);
  const ans = a + b + c;
  return { prompt: `${nm} is ${a} years old. ${nm}'s brother is ${b} years older. How old will the brother be in ${c} years?`,
    stem: personPic([[nm, String(a), 'green', false], ['Brother', '?', 'blue', true]]), ans, mistakes: [a + b, a + c, a - b + c, ans + 1, b + c],
    hint: 'First find the brother\'s age now. Then move forward in time.', why: `The brother is ${a} + ${b} = ${a + b} now, and in ${c} years he will be ${ans}.`, model: { kind: 'ages', a, b, c } };
}

function storyLeftover(rng) {
  let total, m;
  do { m = rng.int(3, 6); total = rng.int(m + 2, 5 * m); } while (total % m === 0);
  const ans = total % m, each = Math.floor(total / m);
  let out = '';
  for (let i = 0; i < total; i++) out += cookie(24 + (i % 10) * 30, 22 + Math.floor(i / 10) * 28, 11);
  return { prompt: `${total} cookies are shared by ${m} children. Each child gets the same number, as many as possible. How many cookies are left over?`,
    stem: svg(310, Math.ceil(total / 10) * 28 + 14, out, `${total} cookies`), ans, mistakes: [each, m - ans, ans + 1, ans - 1, m],
    hint: `Find the biggest number of cookies that ${m} children can share fairly.`, why: `${m} ${TIMES} ${each} = ${m * each}, and ${total} ${MINUS} ${m * each} = ${ans} left over.`, model: { kind: 'leftover', total, m } };
}

function storyChickRabbit(rng, level) {
  const pairs = level <= 7 ? [['chickens', 2, 'rabbits', 4]] : [['chickens', 2, 'rabbits', 4], ['spiders', 8, 'beetles', 6]];
  const [n1, l1, n2, l2] = rng.pick(pairs);
  const H = level <= 6 ? rng.int(5, 10) : rng.int(8, 20);
  const x = rng.int(1, H - 1), y = H - x, L = x * l1 + y * l2;
  const askSecond = rng.chance(0.5);
  const ans = askSecond ? y : x;
  const r = Math.min(12, 300 / (2.4 * H));
  let out = '';
  for (let i = 0; i < H; i++) out += `<circle cx="${r1(20 + (i + 0.5) * (290 / H))}" cy="38" r="${r1(r)}" fill="${pale('yellow')}" stroke="${INK}" stroke-width="2"/>`;
  for (let i = 0; i <= 8; i++) out += rect(12 + i * 36, 40, 20, 56, { fill: pale('orange'), stroke: INK, sw: 2, rx: 3 });
  out += rect(8, 56, 306, 10, { fill: pale('orange'), stroke: INK, sw: 2 });
  const bugs = n1 === 'spiders';
  return { prompt: `${bugs ? 'A box holds spiders (8 legs) and beetles (6 legs)' : 'A farm has chickens (2 legs) and rabbits (4 legs)'}. There are ${H} ${bugs ? 'bugs' : 'heads'} and ${L} legs. How many ${askSecond ? n2 : n1} are there?`,
    stem: svg(320, 104, out, `${H} heads behind a fence`), ans, mistakes: [askSecond ? x : y, Math.floor(L / l2), Math.floor(L / l1), ans + 1, ans - 1, H - 1],
    hint: `Pretend they are all ${n1}: ${H} ${TIMES} ${l1} = ${H * l1} legs. Each ${n2.slice(0, -1)} adds ${l2 - l1} more.`,
    why: `${plural(x, n1.slice(0, -1), n1)} ${x === 1 ? 'has' : 'have'} ${x * l1} legs and ${plural(y, n2.slice(0, -1), n2)} ${y === 1 ? 'has' : 'have'} ${y * l2} legs: ${x * l1} + ${y * l2} = ${L}, with ${H} in all.`, model: { kind: 'twoKinds', H, L, l1, l2, askSecond } };
}

function storyAgeTimes(rng, level) {
  const past = level >= 10 && rng.chance(0.5);
  let c, k, x, M;
  do {
    c = rng.int(3, 12); k = rng.int(2, 4); x = rng.int(2, 12);
    M = past ? k * (c - x) + x : k * (c + x) - x;
  } while (M < 22 || M > 50 || (past && c - x < 1) || M - c < 18);
  const [nm] = rng.sample(['Mia', 'Leo', 'Ava', 'Sam'], 1);
  const times = { 2: 'twice', 3: 'three times', 4: 'four times' }[k];
  const prompt = past ? `Mom is ${M} and ${nm} is ${c}. How many years ago was Mom exactly ${times} as old as ${nm}?`
    : `Mom is ${M} and ${nm} is ${c}. In how many years will Mom be exactly ${times} as old as ${nm}?`;
  const then = past ? [M - x, c - x] : [M + x, c + x];
  return { prompt, stem: personPic([['Mom', String(M), 'purple', true], [nm, String(c), 'green', false]]), ans: x,
    mistakes: [Math.abs(M - k * c), x + 1, x - 1, Math.round((M - c) / k), x + 2], hint: 'The age gap between them never changes. Try some years and check.',
    why: `${past ? `${x} years ago` : `In ${x} years`} Mom ${past ? 'was' : 'will be'} ${then[0]} and ${nm} ${past ? 'was' : 'will be'} ${then[1]}, and ${then[0]} = ${k} ${TIMES} ${then[1]}.`, model: { kind: 'ageTimes', M, c, k, past } };
}

function storyFence(rng, level) {
  const loop = level >= 8 && rng.chance(0.5);
  const s = rng.int(2, 6), gaps = rng.int(5, 15), L = s * gaps;
  const ans = loop ? gaps : gaps + 1;
  let out = '';
  const shown = 6;
  for (let i = 0; i < shown; i++) out += rect(20 + i * 52, 30, 10, 60, { fill: pale('orange'), stroke: INK, sw: 2, rx: 2 });
  out += line(25, 48, 285, 48, { sw: 3 }) + line(25, 72, 285, 72, { sw: 3 });
  out += text(50, 112, `${s} m`, { size: 16 }) + line(25, 100, 77, 100, { color: SUB, sw: 1.5 });
  out += text(305, 60, '...', { size: 24, color: SUB });
  return { prompt: loop ? `A fence goes all the way around a field. It is ${L} meters long, with a post every ${s} meters. How many posts are there?`
    : `A straight fence is ${L} meters long. There is a post at each end and a post every ${s} meters. How many posts are there?`,
    stem: svg(330, 125, out, 'Part of a fence with posts'), ans, mistakes: loop ? [gaps + 1, gaps - 1, gaps + 2, L] : [gaps, gaps + 2, gaps - 1, L],
    hint: loop ? 'Walk around the field: where the fence ends, it meets the first post again.' : 'Draw a short fence with 2 gaps. How many posts does it have?',
    why: loop ? `${L} ${String.fromCharCode(247)} ${s} = ${gaps} gaps, and on a closed loop there is one post per gap: ${ans}.` : `${L} ${String.fromCharCode(247)} ${s} = ${gaps} gaps, and a straight fence has one more post than gaps: ${ans}.`,
    model: { kind: 'fence', L, s, loop } };
}

function storyEqualize(rng) {
  let k, counts, avg;
  do {
    k = rng.int(3, 4); avg = rng.int(3, 6);
    counts = Array.from({ length: k }, () => avg + rng.int(-3, 3));
    counts[k - 1] = avg * k - sum(counts.slice(0, -1));
  } while (counts.some((c) => c < 1 || c > 10) || counts.every((c) => c === avg));
  const ans = sum(counts.map((c) => Math.max(0, c - avg)));
  let out = '';
  counts.forEach((c, i) => {
    const y = 20 + i * 44;
    out += line(10, y + 34, 300, y + 34, { sw: 3 });
    for (let j = 0; j < c; j++) out += rect(16 + j * 24, y + 2, 18, 32, { fill: col(KID_COLORS[(i + j) % 6]), stroke: INK, sw: 1.5, rx: 2 });
  });
  return { prompt: 'Move books between the shelves so that every shelf has the same number of books. What is the fewest books you need to move?',
    stem: svg(310, k * 44 + 20, out, `${k} shelves of books`), ans, mistakes: [2 * ans, Math.max(...counts) - Math.min(...counts), avg, ans + 1, ans - 1],
    hint: 'First find how many books each shelf should end up with.', why: `${sum(counts)} books on ${k} shelves makes ${avg} each. The full shelves have ${ans} too many, and each moved book fixes one: ${ans}.`,
    model: { kind: 'equalize', counts } };
}

function storyExtreme(rng, level) {
  const most = level <= 9 || rng.chance(0.5);
  let N, k, m, ans;
  do {
    k = rng.int(3, 5); m = rng.int(1, 4); N = rng.int(k * m + k * 3, k * m + 30);
    const base = (k * (k - 1)) / 2; // smallest extra over m for k different numbers
    if (N < k * m + base) continue;
    if (most) ans = N - (k - 1) * m - ((k - 1) * (k - 2)) / 2;
    else {
      // Smallest possible biggest tree: try values upward.
      ans = null;
      for (let top = m + k - 1; top <= N && ans === null; top++) {
        // max total with k different numbers all <= top and >= m: top + (top-1) + ... ; need >= N
        const maxT = k * top - (k * (k - 1)) / 2;
        if (maxT >= N) ans = top;
      }
    }
  } while (!ans || N < k * m + (k * (k - 1)) / 2);
  const mistakes = most ? [N - k * m, N - (k - 1) * m, ans + 1, ans - 1, Math.ceil(N / k)] : [Math.ceil(N / k), ans + 1, ans - 1, N - (k - 1) * m - ((k - 1) * (k - 2)) / 2];
  let out = '';
  for (let i = 0; i < k; i++) {
    const cx = 40 + i * 66;
    out += rect(cx - 6, 70, 12, 40, { fill: lineCol('orange'), stroke: INK, sw: 2 }) + `<circle cx="${cx}" cy="50" r="30" fill="${col('green')}" stroke="${INK}" stroke-width="2"/><circle cx="${cx}" cy="50" r="14" fill="${CELL}"/>` + text(cx, 50, '?', { size: 20 });
  }
  const small = Array.from({ length: k - 1 }, (_, i) => m + i);
  return { prompt: `${N} apples hang on ${k} trees. Every tree has a different number of apples, and each tree has at least ${plural(m, 'apple')}. What is the ${most ? 'most apples one tree can have' : 'fewest apples the fullest tree can have'}?`,
    stem: svg(k * 66 + 14, 120, out, `${k} trees`), ans, mistakes,
    hint: most ? 'To make one tree as full as possible, give the other trees as few apples as they are allowed.' : 'Make the numbers as close together as you can, but all different.',
    why: most ? `The other trees take at least ${joinPlus(small)} = ${sum(small)}, so one tree can have ${N} ${MINUS} ${sum(small)} = ${ans}.` : `With the fullest tree at ${ans - 1}, the most the trees can hold is ${k * (ans - 1) - (k * (k - 1)) / 2}, which is less than ${N}. At ${ans} it works.`,
    model: { kind: 'extreme', N, k, m, most } };
}

function storyVehicles(rng) {
  let cars, bikes, trikes, rule, V, Wh, sols;
  do {
    cars = rng.int(1, 8); trikes = rng.int(1, 8);
    rule = rng.pick(['same', 'double']);
    bikes = rule === 'same' ? cars : 2 * trikes;
    V = cars + bikes + trikes; Wh = 4 * cars + 2 * bikes + 3 * trikes;
    sols = 0;
    for (let c = 0; c <= V; c++) for (let t = 0; t <= V - c; t++) {
      const b = V - c - t;
      if (4 * c + 2 * b + 3 * t === Wh && (rule === 'same' ? b === c : b === 2 * t)) sols++;
    }
  } while (sols !== 1);
  const ruleWords = rule === 'same' ? 'There are as many bikes as cars.' : 'There are twice as many bikes as tricycles.';
  const g = [['car', 4], ['bike', 2], ['tricycle', 3]].map(([nm, w], i) => {
    const cx = 60 + i * 110;
    let s = '';
    for (let j = 0; j < w; j++) s += `<circle cx="${r1(cx - (w - 1) * 12 + j * 24)}" cy="62" r="10" fill="${CELL}" stroke="${INK}" stroke-width="3"/>`;
    return rect(cx - 36, 22, 72, 30, { fill: col(['red', 'blue', 'green'][i]), stroke: INK, sw: 2, rx: 8 }) + s + text(cx, 95, `${nm}: ${w}`, { size: 15 });
  }).join('');
  return { prompt: `A parking lot has cars (4 wheels), bikes (2 wheels) and tricycles (3 wheels): ${V} vehicles and ${Wh} wheels in all. ${ruleWords} How many tricycles are there?`,
    stem: svg(340, 110, g, 'A car, a bike and a tricycle'), ans: trikes, mistakes: [cars, bikes, trikes + 1, trikes - 1, Math.round(Wh / 3) - V],
    hint: rule === 'same' ? 'A car and a bike together have 6 wheels, 3 per vehicle, just like a tricycle.' : 'Try a number of tricycles, work out the bikes and cars, and check the wheels.',
    why: `${plural(cars, 'car')}, ${plural(bikes, 'bike')} and ${plural(trikes, 'tricycle')} make ${V} vehicles and ${4 * cars} + ${2 * bikes} + ${3 * trikes} = ${Wh} wheels.`,
    model: { kind: 'vehicles', V, Wh, rule } };
}

function storyRatioAges(rng) {
  let k1, k2, y, s;
  do { k1 = rng.int(3, 6); k2 = rng.int(2, k1 - 1); y = rng.int(2, 20); s = (y * (k2 - 1)) / (k1 - k2); } while (!Number.isInteger(s) || s < 3 || s > 15 || k1 * s > 60);
  const D = k1 * s;
  const tw = { 2: 'twice', 3: 'three times', 4: 'four times', 5: 'five times', 6: 'six times' };
  return { prompt: `Dad is ${tw[k1]} as old as his son. In ${y} years, Dad will be ${tw[k2]} as old as his son. How old is Dad now?`,
    stem: personPic([['Dad', '?', 'blue', true], ['Son', '?', 'orange', false]]), ans: D, mistakes: [s, D + y, D - k1, k2 * (s + y), D + k1],
    hint: 'Try a son\'s age, find Dad\'s, then jump forward and check.', why: `The son is ${s} and Dad is ${D}. In ${y} years they will be ${s + y} and ${D + y}, and ${D + y} = ${k2} ${TIMES} ${s + y}.`,
    model: { kind: 'ratioAges', k1, k2, y } };
}

const STORY_MODES = {
  1: ['baskets', 'birds'], 2: ['more', 'baskets', 'birds'], 3: ['groups', 'share'], 4: ['legs', 'twoStep'], 5: ['ages', 'leftover', 'legs'],
  6: ['twoKinds', 'ages', 'leftover'], 7: ['ageTimes', 'fence', 'twoKinds'], 8: ['fence', 'equalize', 'ageTimes'], 9: ['extreme', 'equalize', 'twoKinds'],
  10: ['vehicles', 'ratioAges', 'extreme', 'ageTimes'],
};

/**
 * Story sums: short picture stories with verified arithmetic and one answer. Levels 1-3 apples in
 * baskets, birds flying away, comparing, equal groups and fair shares; 4-6 legs of animals, two-step
 * stories, ages, leftovers and chickens and rabbits; 7-9 age multiples, fence posts, equalizing
 * shelves and the fullest tree; 10 three kinds of vehicles, age ratios and harder versions.
 */
function genStorySums(rng, level) {
  const n = optionCount(level, rng);
  const mode = rng.pick(STORY_MODES[level]);
  const s = mode === 'legs' ? storyLegs(rng, level) : mode === 'twoStep' ? storyTwoStep(rng) : mode === 'ages' ? storyAges(rng, level)
    : mode === 'leftover' ? storyLeftover(rng) : mode === 'twoKinds' ? storyChickRabbit(rng, level) : mode === 'ageTimes' ? storyAgeTimes(rng, level)
      : mode === 'fence' ? storyFence(rng, level) : mode === 'equalize' ? storyEqualize(rng) : mode === 'extreme' ? storyExtreme(rng, level)
        : mode === 'vehicles' ? storyVehicles(rng) : mode === 'ratioAges' ? storyRatioAges(rng) : storyBasic(rng, level, mode);
  const ch = numChoices(rng, s.ans, s.mistakes, n, { min: 1 });
  return puzzle(s.prompt, s.stem, ch, s.hint, s.why, 'row', { mode: s.model.kind, model: s.model });
}

// =====================================================================
// 7. Parts of a shape (fractions)
// =====================================================================

// A figure is { whole, shaded }: whole is { poly } or { circle: r }; shaded is a list of
// { poly: [[x, y], ...] } or { sector: [a0, a1] } (degrees, clockwise from the top) on the circle.

const polyArea = (pts) => Math.abs(sum(pts.map(([x, y], i) => { const [u, v] = pts[(i + 1) % pts.length]; return x * v - u * y; }))) / 2;
const pieceArea = (p, R) => (p.poly ? polyArea(p.poly) : (PI * R * R * (p.sector[1] - p.sector[0])) / 360);
export const shadedFraction = (fig) => {
  const R = fig.whole.circle || 0;
  const whole = fig.whole.poly ? polyArea(fig.whole.poly) : PI * R * R;
  return sum(fig.shaded.map((p) => pieceArea(p, R))) / whole;
};
const reduce = ([a, b]) => { const g = gcd(a, b) || 1; return [a / g, b / g]; };

const ptsAttr = (pts, ox, oy) => pts.map(([x, y]) => `${r1(ox + x)},${r1(oy + y)}`).join(' ');
const polyEl = (pts, fill, ox = 0, oy = 0, sw = 2.5) => `<polygon points="${ptsAttr(pts, ox, oy)}" fill="${fill}" stroke="${INK}" stroke-width="${sw}" stroke-linejoin="round"/>`;
function sectorPath(cx, cy, R, a0, a1, fill) {
  const P = (a) => [cx + R * Math.sin((a * PI) / 180), cy - R * Math.cos((a * PI) / 180)];
  const [x0, y0] = P(a0), [x1, y1] = P(a1);
  return `<path d="M${r1(cx)} ${r1(cy)} L${r1(x0)} ${r1(y0)} A${R} ${R} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${r1(x1)} ${r1(y1)} Z" fill="${fill}" stroke="${INK}" stroke-width="2.5" stroke-linejoin="round"/>`;
}

/** Equal or unequal parts of a simple shape, in a 100 x 100 box. Returns { pieces, circle? }. */
function partsOf(kind, weights) {
  const tot = sum(weights);
  if (kind === 'circle') {
    let a = 0;
    return { circle: 46, pieces: weights.map((w) => { const p = { sector: [a, a + (360 * w) / tot] }; a += (360 * w) / tot; return p; }) };
  }
  if (kind === 'triangle') {
    // Equal-width slices of the base from the top corner give pieces in proportion to the widths.
    let x = 6;
    return { whole: [[50, 6], [94, 90], [6, 90]], pieces: weights.map((w) => { const x1 = x + (88 * w) / tot; const p = { poly: [[50, 6], [x1, 90], [x, 90]] }; x = x1; return p; }) };
  }
  if (kind === 'grid') {
    // Equal cells in rows of 3 or 4 (used for 6, 8 and 12 parts).
    const n = weights.length, cols = n % 4 === 0 ? 4 : 3, rows = n / cols, c = Math.min(92 / cols, 92 / rows);
    const X = 50 - (cols * c) / 2, Y = 50 - (rows * c) / 2;
    return {
      whole: [[X, Y], [X + cols * c, Y], [X + cols * c, Y + rows * c], [X, Y + rows * c]],
      pieces: weights.map((_, i) => { const x = X + (i % cols) * c, y = Y + Math.floor(i / cols) * c; return { poly: [[x, y], [x + c, y], [x + c, y + c], [x, y + c]] }; }),
    };
  }
  const vertical = kind === 'bar' || kind === 'square';
  const [X, Y, W, H] = kind === 'bar' ? [4, 22, 92, 56] : kind === 'tall' ? [22, 4, 56, 92] : [8, 8, 84, 84];
  let t = 0;
  return {
    whole: [[X, Y], [X + W, Y], [X + W, Y + H], [X, Y + H]],
    pieces: weights.map((w) => {
      const a = t / tot, b = (t + w) / tot;
      t += w;
      return { poly: vertical ? [[X + W * a, Y], [X + W * b, Y], [X + W * b, Y + H], [X + W * a, Y + H]] : [[X, Y + H * a], [X + W, Y + H * a], [X + W, Y + H * b], [X, Y + H * b]] };
    }),
  };
}

/** Draw pieces (some shaded) in a 110 x 110 picture; returns { html, fig }. */
function partsPic(kind, weights, shadedIdx, color, label) {
  const p = partsOf(kind, weights);
  let out = '';
  p.pieces.forEach((pc, i) => {
    const fill = shadedIdx.includes(i) ? col(color) : CELL;
    out += pc.sector ? sectorPath(55, 55, p.circle, pc.sector[0], pc.sector[1], fill) : polyEl(pc.poly, fill, 5, 5);
  });
  const fig = { whole: p.circle ? { circle: p.circle } : { poly: p.whole }, shaded: shadedIdx.map((i) => p.pieces[i]) };
  return { html: svg(110, 110, out, label), fig };
}

/** A fraction drawn as numerator over denominator. */
function fracOption([a, b]) {
  return svg(64, 92, text(32, 24, String(a), { size: 30 }) + line(10, 46, 54, 46, { sw: 3 }) + text(32, 70, String(b), { size: 30 }), `${a} over ${b}`);
}
function fracChoices(rng, ans, mistakes, n, lowest = true) {
  const val = (f) => f[0] / f[1];
  return choose(rng, ans, mistakes, n, {
    key: (f) => reduce(f).join('/'),
    ok: (f) => f[0] > 0 && f[1] > 0 && Number.isInteger(f[0]) && Number.isInteger(f[1]) && val(f) <= 2 && f[1] <= 99 && (!lowest || gcd(f[0], f[1]) === 1),
    render: fracOption,
    name: (f) => `${f[0]} over ${f[1]}`,
    more: (d) => [[ans[0] + d, ans[1]], [ans[0] - d, ans[1]], [ans[0], ans[1] + d]],
  });
}

const FRAC_WORD = { 2: 'one half', 3: 'one third', 4: 'one quarter' };
const UNEQUAL = { 2: [[1, 2], [1, 3], [2, 3]], 3: [[1, 1, 2], [1, 2, 3], [1, 2, 2]], 4: [[1, 1, 1, 2], [1, 2, 1, 2], [1, 1, 2, 3]] };

function fracWhich(rng, level, n) {
  const t = level === 1 ? 2 : rng.pick([2, 3, 4]);
  const color = rng.pick(['red', 'blue', 'green', 'purple']);
  const kinds = ['bar', 'circle', 'square', 'tall', 'triangle'];
  const items = [];
  const good = partsPic(rng.pick(kinds), new Array(t).fill(1), [rng.int(0, t - 1)], color, `a shape in ${t} equal parts, 1 shaded`);
  items.push({ html: good.html, name: `a shape in ${t} equal parts, 1 shaded`, value: good.fig, correct: true });
  const cands = [];
  const ws = rng.pick(UNEQUAL[t]);
  const shuffled = rng.shuffle(ws);
  const si = shuffled.findIndex((w) => w * t !== sum(shuffled));
  cands.push(partsPic(rng.pick(kinds.filter((k) => k !== 'circle' || t === 2)), shuffled, [si], color, `a shape in ${t} unequal parts, 1 shaded`));
  for (const t2 of rng.shuffle([2, 3, 4, 5, 6].filter((x) => x !== t))) cands.push(partsPic(rng.pick(kinds), new Array(t2).fill(1), [rng.int(0, t2 - 1)], color, `a shape in ${t2} equal parts, 1 shaded`));
  if (t >= 3) cands.splice(1, 0, partsPic(rng.pick(kinds), new Array(t).fill(1), [0, 1], color, `a shape in ${t} equal parts, 2 shaded`));
  if (t === 2) cands.splice(1, 0, partsPic(rng.pick(kinds), [1, 1], [0, 1], color, 'a shape in 2 equal parts, both shaded'));
  const seen = new Set([good.html]);
  for (const c of cands) {
    if (items.length >= n) break;
    if (seen.has(c.html) || Math.abs(shadedFraction(c.fig) - 1 / t) < 1e-9) continue;
    seen.add(c.html);
    items.push({ html: c.html, name: c.html.match(/aria-label="([^"]*)"/)[1], value: c.fig, correct: false });
  }
  const ch = pictureChoices(rng, items);
  return puzzle(`Which picture shows ${FRAC_WORD[t]} shaded?`, '', ch,
    `${FRAC_WORD[t][0].toUpperCase() + FRAC_WORD[t].slice(1)} means the shape is cut into ${t} parts of the same size, and 1 of them is shaded.`,
    `Only one picture is cut into ${t} equal parts with 1 part shaded.${t === 2 ? '' : ' Unequal parts do not count.'}`, 'grid', { mode: 'which', target: [1, t] });
}

function fracRead(rng, level, n) {
  const color = rng.pick(['red', 'blue', 'green', 'purple', 'orange']);
  let d, s, html, fig;
  if (level === 3) {
    d = rng.int(2, 6); s = rng.int(1, d - 1);
    const kind = rng.pick(['bar', 'circle', 'square', 'triangle']);
    const p = partsPic(kind, new Array(d).fill(1), rng.sample([...Array(d).keys()], s), color, 'A shape cut into equal parts');
    ({ html, fig } = p);
    html = html.replace('viewBox="0 0 110 110" width="110" height="110"', 'viewBox="0 0 110 110" width="200" height="200"');
  } else {
    const a = rng.int(2, 4), b = rng.int(2, 5);
    d = a * b; s = rng.int(1, d - 1);
    const sh = new Set(rng.sample([...Array(d).keys()], s));
    const c = Math.min(50, 260 / b, 180 / a);
    let out = '';
    const shaded = [];
    for (let i = 0; i < d; i++) {
      const x = 10 + (i % b) * c, y = 10 + Math.floor(i / b) * c;
      const poly = [[x, y], [x + c, y], [x + c, y + c], [x, y + c]];
      out += polyEl(poly, sh.has(i) ? col(color) : CELL);
      if (sh.has(i)) shaded.push({ poly });
    }
    fig = { whole: { poly: [[10, 10], [10 + b * c, 10], [10 + b * c, 10 + a * c], [10, 10 + a * c]] }, shaded };
    html = svg(b * c + 20, a * c + 20, out, `A grid of ${d} squares`);
  }
  const ans = [s, d];
  const mistakes = [[d - s, d], [s, d - s], [s + 1, d], [s, d + 1], [1, d], [s - 1, d]];
  const ch = fracChoices(rng, ans, mistakes, n, false);
  return puzzle('What part of the shape is shaded?', html, ch, 'Count all the equal parts first. That number goes on the bottom.',
    `There are ${plural(d, 'equal part')}, and ${s} ${s === 1 ? 'is' : 'are'} shaded: ${s} over ${d}.`, 'row', { mode: 'read', fig });
}

function fracCompare(rng, level, n) {
  const pool = [[1, 2], [1, 3], [2, 3], [1, 4], [3, 4], [2, 5], [3, 5], [3, 8], [5, 8], [1, 6], [5, 6], [4, 5], [2, 6], [3, 6], [5, 12], [7, 12]];
  const most = rng.chance(0.6);
  for (let t = 0; t < 100; t++) {
    const picks = rng.sample(pool, n);
    const vals = picks.map(([a, b]) => a / b);
    if (new Set(vals.map((v) => v.toFixed(6))).size < n) continue;
    const best = most ? Math.max(...vals) : Math.min(...vals);
    const bi = vals.indexOf(best);
    // The counting slip: some wrong picture shows more shaded pieces than the right one.
    if (!picks.some((p, i) => i !== bi && (most ? p[0] > picks[bi][0] : p[0] < picks[bi][0]))) continue;
    const color = rng.pick(['blue', 'green', 'purple', 'red']);
    const items = picks.map(([a, b], i) => {
      const kind = b >= 6 ? rng.pick(['grid', 'circle']) : rng.pick(['bar', 'circle', 'square']);
      const p = partsPic(kind, new Array(b).fill(1), rng.sample([...Array(b).keys()], a), color, `${b} equal parts, ${a} shaded`);
      return { html: p.html, name: `${b} equal parts, ${a} shaded`, value: p.fig, correct: i === bi };
    });
    const ch = pictureChoices(rng, items);
    const [a, b] = picks[bi];
    return puzzle(`All the shapes are the same size. Which one has the ${most ? 'biggest' : 'smallest'} part shaded?`, '', ch,
      'More shaded pieces is not always more: small pieces count less. Compare the shaded part of each whole shape.',
      `That shape has ${a} of ${b} equal parts shaded (${a} over ${b}), ${most ? 'more' : 'less'} than any other.`, 'grid', { mode: 'compare', most });
  }
  return fracRead(rng, 4, n);
}

/** Grid cells with mixed pieces: whole cell, half (triangle), quarter (center triangle) or half rectangle. */
function fracPieces(rng, level, n) {
  const a = rng.int(2, 3), b = rng.int(3, 4), c = Math.min(60, 280 / b);
  const color = rng.pick(['blue', 'green', 'purple', 'orange']);
  const kinds = level === 6 ? ['none', 'full', 'half'] : ['none', 'full', 'half', 'quarter', 'strip'];
  let out = '', units = 0, fullCells = 0, pieces = 0;
  const shaded = [];
  for (let y = 0; y < a; y++) for (let x = 0; x < b; x++) {
    const X = 10 + x * c, Y = 10 + y * c;
    const k = rng.pick(kinds);
    const corners = [[X, Y], [X + c, Y], [X + c, Y + c], [X, Y + c]];
    const mid = [X + c / 2, Y + c / 2];
    let poly = null;
    if (k === 'full') { poly = corners; units += 4; fullCells++; }
    else if (k === 'half') { const r = rng.int(0, 3); poly = [corners[r], corners[(r + 1) % 4], corners[(r + 2) % 4]]; units += 2; }
    else if (k === 'quarter') { const r = rng.int(0, 3); poly = [corners[r], corners[(r + 1) % 4], mid]; units += 1; }
    else if (k === 'strip') { poly = rng.chance(0.5) ? [corners[0], [X + c / 2, Y], [X + c / 2, Y + c], corners[3]] : [corners[0], corners[1], [X + c, Y + c / 2], [X, Y + c / 2]]; units += 2; }
    out += rect(X, Y, c, c, { fill: CELL, stroke: SUB, sw: 1.5 });
    if (poly) { out += polyEl(poly, col(color), 0, 0, 2); shaded.push({ poly }); pieces++; }
  }
  out += rect(10, 10, b * c, a * c, { sw: 3 });
  const total = a * b * 4;
  if (units === 0 || units === total || units === fullCells * 4) return fracPieces(rng, level, n);
  const ans = reduce([units, total]);
  const mistakes = [reduce([pieces, a * b]), reduce([fullCells, a * b]), reduce([total - units, total]), reduce([units + 1, total]), reduce([units - 1, total]), reduce([units + 2, total])];
  const ch = fracChoices(rng, ans, mistakes, n);
  return puzzle('What fraction of the whole rectangle is shaded? (The answers are in lowest terms.)', svg(b * c + 20, a * c + 20, out, `A grid of ${a * b} squares with shaded pieces`), ch,
    'Cut every square into 4 equal triangles in your head. How many of those small triangles are shaded?',
    `Counting in quarter squares, ${units} of ${total} are shaded. ${units} over ${total} is ${ans[0]} over ${ans[1]}.`, 'row', { mode: 'pieces', fig: { whole: { poly: [[10, 10], [10 + b * c, 10], [10 + b * c, 10 + a * c], [10, 10 + a * c]] }, shaded } });
}

/** Triangles of a triangular lattice inside a big triangle or a hexagon. */
function fracTriangles(rng, level, n) {
  const hex = rng.chance(0.5);
  const t = hex ? rng.int(1, 2) : rng.int(2, 4);
  const u = hex ? 120 / t : 260 / t, hgt = (u * Math.sqrt(3)) / 2;
  const tris = [];
  if (!hex) {
    for (let row = 0; row < t; row++) {
      const y0 = 10 + row * hgt, y1 = y0 + hgt;
      for (let i = 0; i <= row; i++) {
        const x = 150 - (row * u) / 2 + i * u;
        tris.push([[x, y0], [x + u / 2, y1], [x - u / 2, y1]]);
        if (i < row) tris.push([[x, y0], [x + u, y0], [x + u / 2, y1]]);
      }
    }
  } else {
    const cx = 150, cy = 10 + 120 * Math.sqrt(3) / 2;
    for (let s = 0; s < 6; s++) {
      const a0 = (s * 60 * PI) / 180, a1 = ((s + 1) * 60 * PI) / 180;
      const A = [cx + 120 * Math.cos(a0), cy + 120 * Math.sin(a0)], B = [cx + 120 * Math.cos(a1), cy + 120 * Math.sin(a1)];
      const P = (i, j) => [cx + ((A[0] - cx) * i + (B[0] - cx) * j) / t, cy + ((A[1] - cy) * i + (B[1] - cy) * j) / t];
      for (let i = 0; i < t; i++) for (let j = 0; j < t - i; j++) {
        tris.push([P(i, j), P(i + 1, j), P(i, j + 1)]);
        if (i + j < t - 1) tris.push([P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]);
      }
    }
  }
  const total = tris.length;
  const s = rng.int(1, total - 1);
  const sh = new Set(rng.sample([...Array(total).keys()], s));
  const color = rng.pick(['blue', 'green', 'purple', 'red']);
  let out = tris.map((p, i) => polyEl(p, sh.has(i) ? col(color) : CELL, 0, 0, 2)).join('');
  const H = hex ? 120 * Math.sqrt(3) + 20 : t * hgt + 20;
  const whole = hex ? Array.from({ length: 6 }, (_, k) => [150 + 120 * Math.cos((k * PI) / 3), 10 + 120 * Math.sqrt(3) / 2 + 120 * Math.sin((k * PI) / 3)]) : [[150, 10], [150 + 130, 10 + t * hgt], [150 - 130, 10 + t * hgt]];
  const ans = reduce([s, total]);
  const mistakes = [reduce([total - s, total]), reduce([s, total - s]), reduce([s + 1, total]), reduce([s - 1, total]), reduce([s, total + 1])];
  const ch = fracChoices(rng, ans, mistakes, n);
  return puzzle(`What fraction of the ${hex ? 'hexagon' : 'big triangle'} is shaded? (The answers are in lowest terms.)`, svg(300, H, out, `A ${hex ? 'hexagon' : 'triangle'} made of small triangles`), ch,
    'All the small triangles are the same size. Count the shaded ones and all of them.',
    `${s} of the ${total} small triangles are shaded: ${s} over ${total} is ${ans[0]} over ${ans[1]}.`, 'row', { mode: 'triangles', fig: { whole: { poly: whole }, shaded: [...sh].map((i) => ({ poly: tris[i] })) } });
}

/** Squares inside squares, joining midpoints; shade some regions. */
function fracNested(rng, level, n) {
  const S = 16;
  const outer = [[0, 0], [S, 0], [S, S], [0, S]];
  const midSq = [[8, 0], [16, 8], [8, 16], [0, 8]];
  const inner = [[4, 4], [12, 4], [12, 12], [4, 12]];
  const regions = [];
  for (let i = 0; i < 4; i++) regions.push([outer[i], midSq[i], midSq[(i + 3) % 4]]);
  regions.push([midSq[0], inner[1], inner[0]], [midSq[1], inner[2], inner[1]], [midSq[2], inner[3], inner[2]], [midSq[3], inner[0], inner[3]]);
  const diag = rng.chance(0.5);
  if (diag) for (let i = 0; i < 4; i++) regions.push([inner[i], inner[(i + 1) % 4], [8, 8]]);
  else regions.push([[4, 4], [8, 4], [8, 8], [4, 8]], [[8, 4], [12, 4], [12, 8], [8, 8]], [[8, 8], [12, 8], [12, 12], [8, 12]], [[4, 8], [8, 8], [8, 12], [4, 12]]);
  const k = rng.int(3, 7);
  const sh = new Set(rng.sample([...Array(regions.length).keys()], k));
  const units = sum([...sh].map((i) => polyArea(regions[i]) / 16));
  const total = (S * S) / 16;
  const color = rng.pick(['blue', 'green', 'purple', 'orange']);
  const sc = 16;
  const out = regions.map((p, i) => polyEl(p.map(([x, y]) => [x * sc, y * sc]), sh.has(i) ? col(color) : CELL, 15, 10, 2)).join('');
  const ans = reduce([units, total]);
  const mistakes = [reduce([k, regions.length]), reduce([total - units, total]), reduce([units + 1, total]), reduce([units - 1, total]), reduce([units + 2, total])];
  const ch = fracChoices(rng, ans, mistakes, n);
  return puzzle('Each square joins the middles of the sides of the square around it. What fraction of the big square is shaded? (The answers are in lowest terms.)',
    svg(286, 276, out, 'Squares inside squares'), ch, 'The pieces are not all the same size. Joining middles makes a square half as big as the one around it.',
    `In sixteenths of the big square, the corner triangles are 2 each and the inner pieces are 1 each. The shaded pieces make ${units} sixteenths: ${ans[0]} over ${ans[1]}.`,
    'row', { mode: 'nested', fig: { whole: { poly: outer }, shaded: [...sh].map((i) => ({ poly: regions[i] })) } });
}

/** A polygon with corners on grid points inside an N x N square. */
function fracLattice(rng, level, n) {
  for (let t = 0; t < 300; t++) {
    const N = rng.int(4, 6), k = rng.pick([3, 4]);
    const pts = Array.from({ length: k }, () => [rng.int(0, N), rng.int(0, N)]);
    // Order around the center and require a convex polygon with k distinct corners.
    const cx = sum(pts.map((p) => p[0])) / k, cy = sum(pts.map((p) => p[1])) / k;
    pts.sort((p, q) => Math.atan2(p[1] - cy, p[0] - cx) - Math.atan2(q[1] - cy, q[0] - cx));
    let convex = new Set(pts.map((p) => p.join())).size === k;
    for (let i = 0; i < k && convex; i++) {
      const [a, b, c] = [pts[i], pts[(i + 1) % k], pts[(i + 2) % k]];
      if ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) <= 0) convex = false;
    }
    if (!convex) continue;
    const A2 = polyArea(pts) * 2;
    const allAxis = pts.every((p, i) => { const q = pts[(i + 1) % k]; return p[0] === q[0] || p[1] === q[1]; });
    if (allAxis || A2 < N * N / 3 || A2 > N * N * 1.2) continue;
    const ans = reduce([A2, 2 * N * N]);
    if (ans[1] > 72) continue;
    // Slips: count only squares fully inside, or count lattice points.
    const inside = (x, y) => pts.every((a, i) => { const b = pts[(i + 1) % k]; return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0; });
    let full = 0;
    for (let x = 0; x < N; x++) for (let y = 0; y < N; y++) if (inside(x, y) && inside(x + 1, y) && inside(x, y + 1) && inside(x + 1, y + 1)) full++;
    const mistakes = [reduce([full, N * N]), reduce([2 * N * N - A2, 2 * N * N]), reduce([A2 + 1, 2 * N * N]), reduce([A2 - 1, 2 * N * N]), reduce([A2 + 2, 2 * N * N]), reduce([full + 1, N * N])];
    const ch = fracChoices(rng, ans, mistakes, n);
    const c = 240 / N, ox = 20, oy = 15;
    let out = '';
    for (let i = 0; i <= N; i++) out += line(ox + i * c, oy, ox + i * c, oy + N * c, { color: LINE, sw: 1.5 }) + line(ox, oy + i * c, ox + N * c, oy + i * c, { color: LINE, sw: 1.5 });
    const color = rng.pick(['blue', 'green', 'purple', 'orange']);
    out += polyEl(pts.map(([x, y]) => [x * c, (N - y) * c]), col(color), ox, oy, 3) + rect(ox, oy, N * c, N * c, { sw: 3 });
    return puzzle('The corners of the shaded shape sit on grid points. What fraction of the big square is shaded? (The answers are in lowest terms.)',
      svg(280, 270, out, `A shaded shape on a ${N} by ${N} grid`), ch,
      'Draw a box around the shape. Its area minus the right triangles around the shape gives the shaded area.',
      `The shaded area is ${A2 / 2} small squares out of ${N * N}: ${ans[0]} over ${ans[1]}.`, 'row',
      { mode: 'lattice', fig: { whole: { poly: [[0, 0], [N, 0], [N, N], [0, N]] }, shaded: [{ poly: pts }] } });
  }
  return fracNested(rng, level, n);
}

const FRAC_MODES = { 1: ['which'], 2: ['which'], 3: ['read', 'which'], 4: ['read', 'compare'], 5: ['compare', 'read'], 6: ['pieces', 'compare'], 7: ['triangles', 'pieces'], 8: ['pieces', 'triangles', 'nested'], 9: ['nested', 'lattice'], 10: ['lattice', 'nested'] };
const FRAC_GEN = { which: fracWhich, read: fracRead, compare: fracCompare, pieces: fracPieces, triangles: fracTriangles, nested: fracNested, lattice: fracLattice };

/**
 * Parts of a shape. Levels 1-3 pick the picture showing one half, third or quarter (unequal parts
 * are the trap) and name the shaded part; 4-5 shaded squares of a grid and comparing shaded parts;
 * 6-8 half and quarter pieces of squares and triangles of a triangle or hexagon; 9-10 squares
 * inside squares and shapes on a grid, all in lowest terms.
 */
function genFractions(rng, level) {
  return FRAC_GEN[rng.pick(FRAC_MODES[level])](rng, level, optionCount(level, rng));
}

// =====================================================================
// 8. Number lines
// =====================================================================

/** Format an integer count of 1/scale as a decimal. */
const fmtDec = (v, scale) => {
  if (scale === 1) return String(v).replace('-', MINUS);
  const s = v < 0 ? MINUS : '', a = Math.abs(v), dp = String(scale).length - 1;
  const frac = String(a % scale).padStart(dp, '0').replace(/0+$/, '');
  return `${s}${Math.floor(a / scale)}${frac ? `.${frac}` : ''}`;
};

const NL = {
  1: { steps: [1], start: () => 0, ticks: 10, labels: 'ends5' },
  2: { steps: [1], start: () => 0, ticks: 20, labels: 'ends10' },
  3: { steps: [2, 5], start: () => 0, ticks: 10, labels: 'first2' },
  4: { steps: [5, 10], start: (r, st) => r.int(1, 8) * st, ticks: 10, labels: 'firstLast' },
  5: { steps: [10, 20, 25], start: (r, st) => r.int(1, 10) * st, ticks: 10, labels: 'two' },
  6: { steps: [25, 50, 4, 6], start: (r, st) => r.int(0, 10) * st, ticks: 10, labels: 'two' },
  7: { steps: [1, 2, 5], start: (r, st) => -r.int(3, 8) * st, ticks: 12, labels: 'two', neg: true },
  8: { steps: [5, 2, 25], scale: (st) => (st === 25 ? 100 : 10), start: (r, st) => r.int(0, 8) * st, ticks: 10, labels: 'two' },
  9: { steps: [3, 4, 6, 7, 8, 12, 15], start: (r, st) => r.int(1, 20) * st, ticks: 12, labels: 'apart' },
  10: { steps: [15, 5, 25, 3, 12], scale: (st) => (st === 3 || st === 12 ? 10 : 100), start: (r, st) => r.int(-6, 6) * st, ticks: 12, labels: 'apart' },
};

/**
 * Number lines: find the number at the arrow from labeled ticks. Level 1 counts by ones from 0;
 * 2-4 longer lines and steps of 2, 5 and 10; 5-6 bigger steps and only two labels; 7 negative
 * numbers; 8 decimal steps; 9-10 labels far apart, so the step must be worked out first (decimals
 * at level 10).
 */
function genNumberLine(rng, level) {
  const n = optionCount(level, rng);
  const cfg = NL[level];
  const st = rng.pick(cfg.steps), scale = cfg.scale ? cfg.scale(st) : 1, T = cfg.ticks;
  const v0 = cfg.start(rng, st);
  const val = (i) => v0 + i * st;
  let labels;
  if (cfg.labels === 'ends5') labels = [0, 5, 10];
  else if (cfg.labels === 'ends10') labels = [0, 10, 20];
  else if (cfg.labels === 'first2') labels = [0, 1];
  else if (cfg.labels === 'firstLast') labels = [0, T];
  else if (cfg.labels === 'two') { const a = rng.int(0, 3); labels = [a, a + rng.int(2, 4)]; }
  else { const a = rng.int(0, 3); labels = [a, a + rng.int(4, 7)]; }
  const free = [];
  for (let i = 0; i <= T; i++) if (!labels.includes(i) && (level > 1 || i > 0)) free.push(i);
  const q = rng.pick(free);
  const ans = val(q);
  const [p1, p2] = labels;
  const gap = val(p2) - val(p1), fence = gap % (p2 - p1 + 1) === 0 ? val(p1) + (q - p1) * (gap / (p2 - p1 + 1)) : null;
  const mistakes = [ans + st, ans - st, fence, val(p1) + (q - p1) * st * 2, ans + 2 * st, cfg.neg ? -ans : null].filter((v) => v !== null);
  const ch = numChoices(rng, ans, mistakes, n, { min: cfg.neg || level === 10 ? -Infinity : 0, fmt: (v) => fmtDec(v, scale), step: st });
  const W = 340, x0 = 20, dx = (W - 40) / T, y = 80;
  let out = line(x0 - 10, y, x0 + T * dx + 10, y, { sw: 3 });
  for (let i = 0; i <= T; i++) {
    const big = labels.includes(i);
    out += line(x0 + i * dx, y - (big ? 12 : 8), x0 + i * dx, y + (big ? 12 : 8), { sw: big ? 3 : 2 });
    if (big) out += text(x0 + i * dx, y + 30, fmtDec(val(i), scale), { size: T > 12 ? 15 : 17 });
  }
  out += `<polygon points="${r1(x0 + q * dx)},${y - 14} ${r1(x0 + q * dx - 9)},${y - 32} ${r1(x0 + q * dx + 9)},${y - 32}" fill="${col('red')}" stroke="${INK}" stroke-width="1.5"/>` + line(x0 + q * dx, y - 32, x0 + q * dx, y - 48, { color: col('red'), sw: 4 });
  const stepTxt = fmtDec(st, scale);
  const a = p1, b = p2;
  const steps = q - a;
  const why = level <= 2 ? `Count the steps from ${fmtDec(val(0), scale)}: the arrow points to ${fmtDec(ans, scale)}.` : `From ${fmtDec(val(a), scale)} to ${fmtDec(val(b), scale)} is ${plural(b - a, 'step')}, so each step is ${stepTxt}. The arrow is ${plural(Math.abs(steps), 'step')} ${steps >= 0 ? 'after' : 'before'} ${fmtDec(val(a), scale)}: ${fmtDec(ans, scale)}.`;
  return puzzle('Which number goes where the arrow points?', svg(W, 120, out, 'A number line with an arrow'), ch,
    level <= 2 ? 'Count the small steps from a number you know.' : 'First find how much one small step is worth: share the gap between two labels over the steps between them.',
    why, 'row', { mode: 'line', ticks: labels.map((i) => [i, val(i)]), q, scale });
}

// =====================================================================

export default withHiddenModels([
  { id: 'clocks', name: 'Clocks and time', family: FAMILY, generate: genClocks },
  { id: 'coins', name: 'Coins and money', family: FAMILY, generate: genCoins },
  { id: 'cryptarithm', name: 'Letter sums', family: FAMILY, generate: genLetterSums },
  { id: 'counting_ways', name: 'Counting ways', family: FAMILY, generate: genCountingWays },
  { id: 'digit_puzzles', name: 'Digit puzzles', family: FAMILY, generate: genDigits },
  { id: 'word_problems', name: 'Story sums', family: FAMILY, generate: genStorySums },
  { id: 'fractions_pictures', name: 'Parts of a shape', family: FAMILY, generate: genFractions },
  { id: 'number_lines', name: 'Number lines', family: FAMILY, generate: genNumberLine },
]);

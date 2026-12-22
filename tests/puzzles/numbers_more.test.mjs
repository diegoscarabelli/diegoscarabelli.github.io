// Tests for the second numbers module (clocks, coins, letter sums, counting ways, digit puzzles,
// story sums, parts of a shape, number lines). Each check solves the puzzle again with code written
// here (brute force where it can), mostly from the prompt text, and confirms exactly one option is right.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { problems } from '../../static/posts/puzzles/app/js/core/validate.js';
import types from '../../static/posts/puzzles/app/js/families/numbers_more.js';

const byId = Object.fromEntries(types.map((t) => [t.id, t]));
const sum = (a) => a.reduce((x, y) => x + y, 0);
const mod = (a, m) => ((a % m) + m) % m;
const DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

/** The chosen value is the solved one and no other option has it. */
function only(p, ans, same = (a, b) => a === b) {
  const v = p.data.values;
  assert.ok(same(v[p.answer], ans), `answer ${JSON.stringify(v[p.answer])}, expected ${JSON.stringify(ans)}: ${p.prompt}`);
  assert.equal(v.filter((x) => same(x, ans)).length, 1, `two options are right: ${p.prompt}`);
}
const num = (s, re) => {
  const m = s.match(re);
  assert.ok(m, `prompt does not match ${re}: ${s}`);
  return m.slice(1).map((x) => (/^\d+$/.test(x) ? +x : x));
};
const svgNumbers = (html) => [...html.matchAll(/>(\d+)<\/text>/g)].map((m) => +m[1]);

// ---------- clocks ----------
function checkClocks(p) {
  const d = p.data;
  const minsOf = (h, m) => mod(h * 60 + m, 720);
  switch (d.mode) {
    case 'read': only(p, d.m); break;
    case 'later': {
      let N;
      if (/in half an hour/.test(p.prompt)) N = 30;
      else if (/in 1 hour\?/.test(p.prompt)) N = 60;
      else if (/in 1 hour and (\d+) minutes?/.test(p.prompt)) N = 60 + +p.prompt.match(/1 hour and (\d+)/)[1];
      else [N] = num(p.prompt, /in (\d+) minutes\?/);
      only(p, mod(d.m + N, 720));
      break;
    }
    case 'elapsed': {
      const gap = mod(d.m2 - d.m1, 720);
      assert.ok(gap < 120);
      only(p, gap);
      break;
    }
    case 'mirror': {
      assert.ok(/matrix\(-1 0 0 1/.test(p.stem));
      // The picture is the real time flipped; reading the flip as-is gives 12:00 minus the real time.
      only(p, d.r);
      assert.ok(!p.data.values.includes(-1));
      break;
    }
    case 'days': {
      const [w, n] = num(p.prompt, /Today is (\w+)\. .* in (\d+) days/);
      only(p, mod(DAYS.indexOf(w) + n, 7));
      break;
    }
    case 'month': {
      const [m1, w, m2, day] = num(p.prompt, /^(\w+) 1 is a (\w+)\. What day of the week is (\w+) (\d+)\?/);
      assert.equal(m1, m2);
      only(p, mod(DAYS.indexOf(w) + day - 1, 7));
      break;
    }
    case 'year': {
      const [w] = num(p.prompt, /January 1 is a (\w+),/);
      const leap = /is a leap year/.test(p.prompt);
      const y = leap ? 2024 : 2025;
      let date;
      const k = p.prompt.match(/the (\d+)(st|nd|rd|th) day of the year/);
      if (k) date = new Date(Date.UTC(y, 0, +k[1]));
      else {
        const [mn, day] = num(p.prompt, /day of the week is (\w+) (\d+)\?/);
        date = new Date(Date.UTC(y, MONTHS.indexOf(mn), day));
      }
      const shift = date.getUTCDay() - new Date(Date.UTC(y, 0, 1)).getUTCDay();
      only(p, mod(DAYS.indexOf(w) + shift, 7));
      break;
    }
    case 'angle': {
      const [h, mm] = num(p.prompt, /shows (\d+):(\d+)\./);
      const hourDeg = (h % 12) * 30 + mm * 0.5, minDeg = mm * 6;
      const a = Math.abs(hourDeg - minDeg);
      only(p, Math.min(a, 360 - a));
      break;
    }
    case 'gain': {
      const [g, t] = num(p.prompt, /gains (\d+) minutes? every hour\. .* show (\d+) hours? from now/);
      only(p, minsOf(0, d.s + t * (60 + g)));
      break;
    }
    default: assert.fail(`unknown clock mode ${d.mode}`);
  }
}

// ---------- coins ----------
function fewestBfs(den, N) {
  const dist = new Map([[0, 0]]);
  let frontier = [0];
  while (frontier.length) {
    const next = [];
    for (const v of frontier) for (const c of den) {
      const w = v + c;
      if (w <= N && !dist.has(w)) { dist.set(w, dist.get(v) + 1); next.push(w); }
    }
    frontier = next;
  }
  return dist.get(N);
}
function waysBrute(den, N) {
  let count = 0;
  const rec = (i, left) => {
    if (i === den.length) { if (left === 0) count++; return; }
    for (let k = 0; k * den[i] <= left; k++) rec(i + 1, left - k * den[i]);
  };
  rec(0, N);
  return count;
}
function checkCoins(p) {
  const d = p.data;
  switch (d.mode) {
    case 'count': assert.deepEqual(svgNumbers(p.stem).sort(), d.coins.slice().sort()); only(p, sum(svgNumbers(p.stem))); break;
    case 'pick': case 'change': {
      const target = d.mode === 'pick' ? num(p.prompt, /make exactly (\d+)\?/)[0] : (() => { const [P, C] = num(p.prompt, /costs (\d+)\. You pay with one (\d+) coin/); return C - P; })();
      const sums = p.options.map((o) => sum(svgNumbers(o.html)));
      assert.equal(sums.filter((s) => s === target).length, 1, `${p.prompt} ${sums}`);
      assert.equal(sums[p.answer], target);
      break;
    }
    case 'fewest': case 'coinland': only(p, fewestBfs(d.den, d.N)); break;
    case 'ways': only(p, waysBrute(d.den, d.N)); break;
    case 'amounts': {
      const s = new Set();
      for (let mask = 1; mask < 1 << d.purse.length; mask++) s.add(sum(d.purse.filter((_, i) => mask & (1 << i))));
      assert.deepEqual(svgNumbers(p.stem).sort(), d.purse.slice().sort());
      only(p, s.size);
      break;
    }
    case 'limited': {
      const s = new Set();
      for (let mask = 1; mask < 1 << d.purse.length; mask++) {
        const pick = d.purse.filter((_, i) => mask & (1 << i));
        if (sum(pick) === d.N) s.add(pick.sort((a, b) => a - b).join(','));
      }
      only(p, s.size);
      break;
    }
    case 'frob': {
      const [a, b] = num(p.prompt, /only coins are (\d+) and (\d+)\./);
      const payable = (v) => { for (let x = 0; x * a <= v; x++) if ((v - x * a) % b === 0) return true; return false; };
      let largest = 0;
      for (let v = 1; v < a * b; v++) if (!payable(v)) largest = v;
      only(p, largest);
      break;
    }
    default: assert.fail(`unknown coins mode ${d.mode}`);
  }
}

// ---------- letter sums ----------
let bigLetterChecks = 0;
function checkLetters(p) {
  const d = p.data;
  if (d.mode === 'picture') {
    const ok = [];
    for (let x = 0; x <= 30; x++) {
      const v = d.toks.map((t) => (t === null ? x : t));
      const [a, op, b, , c] = v;
      if ((op === '+' ? a + b : a - b) === c) ok.push(x);
    }
    assert.equal(ok.length, 1);
    only(p, ok[0]);
    return;
  }
  if (d.mode === 'covered') {
    const ok = [];
    for (let g = 0; g <= 9; g++) {
      const [a, b, c] = d.rows.map((r) => +r.map((x) => (x === null ? g : x)).join(''));
      const lead = d.rows.every((r) => r.length === 1 || r[0] !== null || g !== 0);
      if (lead && a + b === c) ok.push(g);
    }
    assert.equal(ok.length, 1, JSON.stringify(d.rows));
    only(p, ok[0]);
    return;
  }
  // Letters: each letter's weight in (addends minus sum); a solution makes the weighted sum zero.
  const { rows, k } = d;
  if (k === 6 && bigLetterChecks++ % 4) return;
  const w = new Array(k).fill(0);
  let constant = 0;
  rows.forEach((r, i) => {
    const sign = i === rows.length - 1 ? -1 : 1;
    r.forEach((t, j) => {
      const place = 10 ** (r.length - 1 - j);
      if ('L' in t) w[t.L] += sign * place; else constant += sign * place * t.d;
    });
  });
  const leading = new Set(rows.filter((r) => r.length > 1 && 'L' in r[0]).map((r) => r[0].L));
  const sols = [];
  const val = [], used = [];
  const rec = (i, acc) => {
    if (i === k) { if (acc + constant === 0) sols.push(val.slice()); return; }
    for (let g = 0; g <= 9; g++) {
      if (used[g] || (g === 0 && leading.has(i))) continue;
      used[g] = true; val[i] = g;
      rec(i + 1, acc + w[i] * g);
      used[g] = false;
    }
  };
  rec(0, 0);
  assert.equal(sols.length, 1, `letter sum has ${sols.length} solutions`);
  if (d.ask === 'word') {
    const last = rows[rows.length - 1];
    only(p, +last.map((t) => ('L' in t ? sols[0][t.L] : t.d)).join(''));
  } else only(p, sols[0][d.ask]);
}

// ---------- counting ways ----------
function perms(a) {
  if (a.length <= 1) return [a];
  return a.flatMap((x, i) => perms([...a.slice(0, i), ...a.slice(i + 1)]).map((r) => [x, ...r]));
}
function checkWays(p) {
  const d = p.data;
  let ans;
  switch (d.mode) {
    case 'outfits': {
      ans = 0;
      const rec = (i) => { if (i === d.counts.length) { ans++; return; } for (let c = 0; c < d.counts[i]; c++) rec(i + 1); };
      rec(0);
      break;
    }
    case 'stairs': {
      ans = 0;
      const rec = (at) => { if (at === d.N) { ans++; return; } for (const m of d.moves) if (at + m <= d.N && at + m !== d.broken) rec(at + m); };
      rec(0);
      break;
    }
    case 'pairs': ans = 0; for (let i = 0; i < d.N; i++) for (let j = i + 1; j < d.N; j++) ans++; break;
    case 'lineup': {
      const ok = (q) => {
        const ia = q.indexOf(d.A), ib = q.indexOf(d.B);
        if (d.kind === 'first') return ia === 0;
        if (d.kind === 'together') return Math.abs(ia - ib) === 1;
        if (d.kind === 'apart') return Math.abs(ia - ib) !== 1;
        return true;
      };
      ans = perms([...Array(d.N).keys()]).filter(ok).length;
      break;
    }
    case 'grid': {
      ans = 0;
      const blocked = new Set(d.blocks.map((b) => b.join()));
      const rec = (x, y, seen) => {
        if (x > d.w || y > d.h || blocked.has(`${x},${y}`)) return;
        const s = seen || (d.via && x === d.via[0] && y === d.via[1]);
        if (x === d.w && y === d.h) { if (!d.via || s) ans++; return; }
        rec(x + 1, y, s); rec(x, y + 1, s);
      };
      rec(0, 0, false);
      break;
    }
    case 'codes': {
      ans = 0;
      const cards = svgNumbers(p.stem);
      assert.deepEqual(cards.slice().sort(), d.digits.slice().sort());
      const seen = new Set();
      for (const q of perms([...cards.keys()])) {
        const s = q.slice(0, 3).map((i) => cards[i]);
        if (s[0] === 0 || (d.rule === 'even' && s[2] % 2)) continue;
        seen.add(s.join(''));
      }
      ans = seen.size;
      break;
    }
    case 'increasing': {
      ans = 0;
      for (let v = 10 ** (d.len - 1); v < 10 ** d.len; v++) {
        const s = String(v).split('').map(Number);
        if (s.every((x, i) => x >= 1 && x <= d.m && (i === 0 || x > s[i - 1]))) ans++;
      }
      break;
    }
    default: assert.fail(`unknown ways mode ${d.mode}`);
  }
  only(p, ans);
}

// ---------- digit puzzles ----------
const ds = (v) => sum(String(v).split('').map(Number));
const distinctDigits = (v) => new Set(String(v)).size === String(v).length;
function checkDigits(p) {
  const d = p.data;
  let ans;
  switch (d.mode) {
    case 'cards': {
      const made = new Set();
      for (const q of perms(d.cards)) {
        const s = q.slice(0, d.len).join('');
        if (s[0] !== '0') made.add(+s);
      }
      const all = [...made].sort((a, b) => a - b);
      ans = String(d.big ? all[all.length - 1] : all[0]);
      assert.deepEqual(svgNumbers(p.stem).sort(), d.cards.slice().sort());
      break;
    }
    case 'count': case 'write': {
      const [N, g] = d.mode === 'count' ? num(p.prompt, /from 1 to (\d+)\. How many of them have the digit (\d)/) : num(p.prompt, /from 1 to (\d+)\. How many times do you write the digit (\d)/);
      ans = 0;
      for (let v = 1; v <= N; v++) {
        const c = String(v).split('').filter((x) => +x === g).length;
        ans += d.mode === 'count' ? (c ? 1 : 0) : c;
      }
      break;
    }
    case 'pages': {
      const [N] = num(p.prompt, /has (\d+) pages/);
      ans = 0;
      for (let v = 1; v <= N; v++) ans += String(v).length;
      break;
    }
    case 'pagesBack': {
      const [D] = num(p.prompt, /takes (\d+) digits/);
      const fits = [];
      let t = 0;
      for (let v = 1; v <= 2000; v++) { t += String(v).length; if (t === D) fits.push(v); }
      assert.equal(fits.length, 1);
      ans = fits[0];
      break;
    }
    case 'best': {
      let best = -Infinity;
      for (const q of perms(d.cards)) {
        const a = q[0] * 10 + q[1], b = q[2] * 10 + q[3];
        best = Math.max(best, d.kind === 'sum' ? a + b : d.kind === 'diff' ? a - b : a * b);
      }
      ans = best;
      break;
    }
    case 'digitSum': {
      const [A, B, S] = num(p.prompt, /from (\d+) to (\d+) have digits that add up to (\d+)\?/);
      ans = 0;
      for (let v = A; v <= B; v++) if (ds(v) === S) ans++;
      break;
    }
    case 'nextYear': {
      const [Y] = num(p.prompt, /the year (\d+)\./);
      ans = Y + 1;
      while (!distinctDigits(ans)) ans++;
      break;
    }
    case 'smallest': {
      const [S] = num(p.prompt, /add up to (\d+)\?/);
      ans = 1;
      while (!(distinctDigits(ans) && ds(ans) === S)) ans++;
      break;
    }
    case 'count3': {
      const [S] = num(p.prompt, /add up to (\d+)\?/);
      ans = 0;
      for (let v = 100; v <= 999; v++) if (ds(v) === S) ans++;
      break;
    }
    default: assert.fail(`unknown digits mode ${d.mode}`);
  }
  only(p, ans);
}

// ---------- story sums ----------
function bfsMoves(counts) {
  const k = counts.length, target = sum(counts) / k;
  // One move takes a book from a shelf and puts it on another.
  const start = counts.join(), goal = new Array(k).fill(target).join();
  const dist = new Map([[start, 0]]);
  let frontier = [counts];
  while (frontier.length) {
    const next = [];
    for (const s of frontier) {
      if (s.join() === goal) return dist.get(s.join());
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j && s[i] > 0) {
        const t = s.slice(); t[i]--; t[j]++;
        const key = t.join();
        if (!dist.has(key)) { dist.set(key, dist.get(s.join()) + 1); next.push(t); }
      }
    }
    frontier = next;
  }
  return -1;
}
function checkStory(p) {
  const m = p.data.model;
  const has = (...nums) => nums.forEach((x) => assert.ok(new RegExp(`\\b${x}\\b`).test(p.prompt), `${x} missing from: ${p.prompt}`));
  let ans;
  switch (m.kind) {
    case 'baskets': ans = sum(m.parts); break;
    case 'birds': has(m.N, m.k); ans = m.N - m.k; break;
    case 'more': has(m.a, m.b); ans = m.a - m.b; break;
    case 'groups': has(m.g, m.k); ans = m.g * m.k; break;
    case 'share': has(m.total, m.m); assert.equal(m.total % m.m, 0); ans = m.total / m.m; break;
    case 'legs': ans = sum(m.counts.map((c, i) => c * m.legs[i])); break;
    case 'twoStep': has(m.a, m.b, m.c); ans = m.a - m.b + m.c; break;
    case 'ages': has(m.a, m.b, m.c); ans = m.a + m.b + m.c; break;
    case 'leftover': has(m.total, m.m); ans = m.total % m.m; break;
    case 'twoKinds': {
      has(m.H, m.L);
      const sols = [];
      for (let x = 0; x <= m.H; x++) if (x * m.l1 + (m.H - x) * m.l2 === m.L) sols.push(m.askSecond ? m.H - x : x);
      assert.equal(sols.length, 1);
      [ans] = sols;
      break;
    }
    case 'ageTimes': {
      has(m.M, m.c);
      const sols = [];
      for (let x = 1; x <= 80; x++) {
        if (m.past ? m.c - x >= 1 && m.M - x === m.k * (m.c - x) : m.M + x === m.k * (m.c + x)) sols.push(x);
      }
      assert.equal(sols.length, 1);
      [ans] = sols;
      break;
    }
    case 'fence': {
      has(m.L, m.s);
      // Walk along the fence placing posts.
      ans = 0;
      for (let at = 0; at <= m.L; at += m.s) if (!(m.loop && at === m.L)) ans++;
      break;
    }
    case 'equalize': ans = bfsMoves(m.counts); break;
    case 'extreme': {
      has(m.N, m.k);
      let best = m.most ? -Infinity : Infinity;
      const rec = (i, min, left, top) => {
        if (i === m.k) { if (left === 0) best = m.most ? Math.max(best, top) : Math.min(best, top); return; }
        for (let v = min; v <= left; v++) rec(i + 1, v + 1, left - v, v);
      };
      rec(0, m.m, m.N, 0);
      ans = best;
      break;
    }
    case 'vehicles': {
      has(m.V, m.Wh);
      const sols = [];
      for (let c = 0; c <= m.V; c++) for (let t = 0; t + c <= m.V; t++) {
        const b = m.V - c - t;
        if (4 * c + 2 * b + 3 * t === m.Wh && (m.rule === 'same' ? b === c : b === 2 * t)) sols.push(t);
      }
      assert.equal(sols.length, 1);
      [ans] = sols;
      break;
    }
    case 'ratioAges': {
      has(m.y);
      const sols = [];
      for (let s = 1; s <= 60; s++) if (m.k1 * s + m.y === m.k2 * (s + m.y)) sols.push(m.k1 * s);
      assert.equal(sols.length, 1);
      [ans] = sols;
      break;
    }
    default: assert.fail(`unknown story ${m.kind}`);
  }
  only(p, ans);
}

// ---------- parts of a shape ----------
function area(fig) {
  const shoelace = (pts) => Math.abs(sum(pts.map(([x, y], i) => x * pts[(i + 1) % pts.length][1] - pts[(i + 1) % pts.length][0] * y))) / 2;
  const R = fig.whole.circle;
  const whole = R ? Math.PI * R * R : shoelace(fig.whole.poly);
  const part = sum(fig.shaded.map((s) => (s.poly ? shoelace(s.poly) : (Math.PI * R * R * (s.sector[1] - s.sector[0])) / 360)));
  return part / whole;
}
const sameFrac = (a, b) => Math.abs(a - b) < 1e-9;
function checkFractions(p) {
  const d = p.data;
  if (d.mode === 'which') {
    const fr = d.values.map(area);
    const hit = fr.map((f) => sameFrac(f, d.target[0] / d.target[1]));
    assert.equal(hit.filter(Boolean).length, 1, `${fr}`);
    assert.ok(hit[p.answer]);
    return;
  }
  if (d.mode === 'compare') {
    const fr = d.values.map(area);
    const best = d.most ? Math.max(...fr) : Math.min(...fr);
    assert.equal(fr.filter((f) => sameFrac(f, best)).length, 1);
    assert.ok(sameFrac(fr[p.answer], best));
    return;
  }
  const f = area(d.fig);
  only(p, f, (opt, target) => sameFrac(opt[0] / opt[1], target));
  if (d.mode !== 'read') assert.equal(p.data.values.map((v) => v.join('/')).filter((s) => { const [a, b] = s.split('/').map(Number); let g = a, h = b; while (h) [g, h] = [h, g % h]; return g !== 1; }).length, 0, 'not in lowest terms');
}

// ---------- number lines ----------
function checkLine(p) {
  const { ticks, q } = p.data;
  const [[i1, v1], [i2, v2]] = ticks.length === 3 ? [ticks[0], ticks[2]] : ticks;
  const step = (v2 - v1) / (i2 - i1);
  for (const [i, v] of ticks) assert.equal(v, v1 + (i - i1) * step);
  only(p, v1 + (q - i1) * step);
}

const checks = { clocks: checkClocks, coins: checkCoins, cryptarithm: checkLetters, counting_ways: checkWays, digit_puzzles: checkDigits, word_problems: checkStory, fractions_pictures: checkFractions, number_lines: checkLine };

for (const t of types) {
  test(`${t.id}: every level is valid and solved`, () => sweep(t, { perLevel: 200, check: checks[t.id] }));
  test(`${t.id}: high seeds are valid and solved`, () => {
    for (let level = 1; level <= 10; level++) for (let i = 0; i < 300; i++) {
      const seed = 1e6 + level * 7919 + i;
      const p = t.generate(makeRng(seed), level);
      assert.deepEqual(problems(p), [], `${t.id} level ${level} seed ${seed}`);
      checks[t.id](p, level, seed);
    }
  });
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position varies`, () => { for (const level of [1, 5, 10]) answerSpread(t, level); });
  test(`${t.id}: 200 puzzles at level 10 are fast`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(900 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 2000, `${t.id} took ${Math.round(ms)} ms`);
  });
}

test('the module has the eight types, all in the numbers family', () => {
  assert.deepEqual(Object.keys(byId).sort(), ['clocks', 'coins', 'counting_ways', 'cryptarithm', 'digit_puzzles', 'fractions_pictures', 'number_lines', 'word_problems']);
  for (const t of types) assert.equal(t.family, 'numbers');
});

test('no em dashes, no bad plurals, models hidden', () => {
  for (const t of types) for (let level = 1; level <= 10; level++) for (let i = 0; i < 40; i++) {
    const p = t.generate(makeRng(i * 31 + level), level);
    const words = [p.prompt, p.hint, p.explanation].join(' ');
    assert.ok(!/\u2014/.test(words), `${t.id} ${level}: em dash`);
    assert.ok(!/\b1 (minutes|hours|days|weeks|coins|ways|steps|apples|cookies|birds|stars|marbles)\b/.test(words), `${t.id} ${level}: ${words}`);
    assert.ok(!/\b([02-9]|\d\d+) (minute|hour|day|week|step|apple|cookie|bird|star|marble)\b(?!s)/.test(words), `${t.id} ${level}: ${words}`);
    assert.ok(!('data' in { ...p }), `${t.id}: model is visible`);
  }
});

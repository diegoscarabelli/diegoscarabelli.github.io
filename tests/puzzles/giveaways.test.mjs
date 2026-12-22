// Cross-type checks that the answer is not given away by the form of the options:
// (a) number options: the answer is not nearly always the biggest or smallest, and its rank among the
//     sorted options is spread out;
// (b) option labels: the answer's label does not have a shape of its own that the wrong options never have;
// (c) option markup: the answer is not nearly always the longest option.
import test from 'node:test';
import assert from 'node:assert/strict';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import { TYPES } from '../../static/posts/puzzles/app/js/registry.js';

const LEVELS = [1, 3, 5, 7, 10];
const PER_LEVEL = 200;

// Pictures whose words are the puzzle itself: in odd one out the odd picture's words differ because the
// picture differs, the same way it does on screen.
// Blob sizes in sum blobs start at 1 and are mostly 2 to 4, so with 6 options at level 10 the answer
// can hardly be the biggest one.
const INHERENT = new Set(['odd_one_out:label', 'sum_blobs:rank:L10']);

// Types still being fixed in their own modules. Their checks run as todo (reported, not failing) until
// the fix lands; then take the type out of this list.
const PENDING = new Map([
  ['count_paths', 'paths_more.js: answer rank among number options'],
  ['best_path', 'paths_more.js: answer rank among number options'],
  ['cheapest_network', 'paths_more.js: answer rank among number options'],
  ['flow_chart', 'computing_steps.js: answer rank among number options'],
  ['flood_fill', 'computing_steps.js: answer rank among number options'],
  ['binary_pictures', 'computing_steps.js: answer rank among number options'],
  ['water_jugs', 'computing_data.js: answer rank and label form'],
  ['search_tree', 'computing_data.js: answer rank among number options'],
  ['towers', 'computing_data.js: answer rank among number options'],
  ['sliding_cars', 'computing_data.js: answer rank and label form'],
  ['fillomino', 'pencil_regions.js: answer rank among number options'],
  ['shikaku', 'pencil_regions.js: answer rank among number options'],
  ['hive', 'pencil_regions.js: answer rank among number options'],
  ['map_coloring', 'pencil_regions.js: answer rank among number options'],
]);

/** The plain number shown by a number option, or null when the option is not a plain number. */
function numberOf(html) {
  const m = /^\s*<span class="pz-num">([^<]*)<\/span>\s*$/.exec(html);
  if (!m) return null;
  const t = m[1].replace(/−/g, '-').replace(/,/g, '').trim();
  return /^-?\d+(\.\d+)?$/.test(t) ? Number(t) : null;
}

/** A label's shape: numbers and single letters replaced, so only its wording pattern is left. */
const template = (label) =>
  String(label)
    .toLowerCase()
    .replace(/−/g, '-')
    .replace(/-?\d+([.,/]\d+)*/g, '#')
    .replace(/\b[a-z]\b/g, '@')
    .replace(/\s+/g, ' ')
    .trim();

/** Measure one type at one level. */
function measure(type, level) {
  const s = { level, numeric: 0, max: 0, min: 0, ranks: new Map(), labeled: 0, oddLabel: 0, longest: 0, total: 0 };
  for (let i = 0; i < PER_LEVEL; i++) {
    const p = type.generate(makeRng(level * 7919 + i * 31 + 5), level);
    s.total++;
    const { options, answer } = p;
    // (a) plain number options.
    const nums = options.map((o) => numberOf(o.html));
    if (nums.every((v) => v !== null) && new Set(nums).size === nums.length) {
      s.numeric++;
      const a = nums[answer];
      if (nums.every((v) => v <= a)) s.max++;
      if (nums.every((v) => v >= a)) s.min++;
      const rank = nums.filter((v) => v < a).length;
      const key = `${nums.length}:${rank}`;
      s.ranks.set(key, (s.ranks.get(key) || 0) + 1);
    }
    // (b) labels: the answer's shape is unique while all wrong options share one shape.
    if (options.every((o) => typeof o.label === 'string' && o.label)) {
      s.labeled++;
      const t = options.map((o) => template(o.label));
      const wrong = t.filter((_, k) => k !== answer);
      if (new Set(wrong).size === 1 && wrong[0] !== t[answer]) s.oddLabel++;
    }
    // (c) markup length.
    const len = options.map((o) => o.html.length);
    if (len.every((l, k) => k === answer || l < len[answer])) s.longest++;
  }
  return s;
}

/** Problems found for one type, as [check, message] pairs. */
function problemsOf(type) {
  const out = [];
  for (const level of LEVELS) {
    const s = measure(type, level);
    if (s.numeric >= 50) {
      if (s.max / s.numeric > 0.7) out.push(['max', `L${level}: answer is the biggest number in ${Math.round((100 * s.max) / s.numeric)}%`]);
      if (s.min / s.numeric > 0.7) out.push(['min', `L${level}: answer is the smallest number in ${Math.round((100 * s.min) / s.numeric)}%`]);
      // Rank spread, per option count with enough samples.
      const byCount = new Map();
      for (const [key, c] of s.ranks) {
        const [n] = key.split(':').map(Number);
        byCount.set(n, (byCount.get(n) || 0) + c);
      }
      for (const [n, total] of byCount) {
        if (n < 4 || total < 100) continue;
        for (let r = 0; r < n; r++) {
          const c = s.ranks.get(`${n}:${r}`) || 0;
          if (c / total < 0.02) out.push(['rank', `L${level}: with ${n} options the answer is number ${r + 1} in size order in only ${c} of ${total}`]);
        }
      }
    }
    if (s.labeled >= 50 && s.oddLabel / s.labeled > 0.5) out.push(['label', `L${level}: the answer's label has its own form in ${Math.round((100 * s.oddLabel) / s.labeled)}%`]);
    if (s.longest / s.total > 0.8) out.push(['length', `L${level}: the answer is the longest option in ${Math.round((100 * s.longest) / s.total)}%`]);
  }
  return out;
}

for (const type of TYPES) {
  test(`${type.id}: options do not give the answer away`, { todo: PENDING.get(type.id) }, () => {
    const found = problemsOf(type).filter(([check, msg]) => !INHERENT.has(`${type.id}:${check}`) && !INHERENT.has(`${type.id}:${check}:${msg.split(':')[0]}`));
    assert.deepEqual(found.map(([check, msg]) => `${check}: ${msg}`), [], `${type.id} gives the answer away`);
  });
}

test('numberDistractors: in range, distinct, and the answer takes every place', async () => {
  const { numberDistractors } = await import('../../static/posts/puzzles/app/js/core/choices.js');
  const rng = makeRng(11);
  const places = new Map();
  for (let i = 0; i < 1000; i++) {
    const wrong = numberDistractors(rng, 10, [3, 4, 30], 5, { min: 1, max: 40 });
    assert.equal(new Set([10, ...wrong]).size, 5);
    assert.ok(wrong.every((v) => Number.isInteger(v) && v >= 1 && v <= 40));
    const place = wrong.filter((v) => v < 10).length;
    places.set(place, (places.get(place) || 0) + 1);
  }
  for (let r = 0; r < 5; r++) assert.ok((places.get(r) || 0) > 120, `place ${r + 1}: ${places.get(r) || 0} of 1000`);
  assert.throws(() => numberDistractors(rng, 1, [], 5, { min: 0, max: 2 }));
});

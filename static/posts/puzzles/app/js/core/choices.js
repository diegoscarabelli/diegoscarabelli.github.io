// Wrong number options that do not give the answer away by their size.
//
// When wrong options are typical mistakes and near misses, they tend to sit on one side of the answer
// (most mistakes undercount, or only bigger numbers break a rule), so the answer is nearly always the
// biggest, the smallest or a middle option. Here the number of wrong options below the answer is chosen
// at random first, so the answer's place among the sorted options is about as likely to be any place.

/**
 * Pick `count - 1` wrong numbers for `answer`.
 * On each side, values from `tempting` (typical mistakes, best first) come first, then numbers at
 * `step`, `2 * step`, ... from the answer. Values outside [min, max] or failing `ok` are never used.
 * Throws when there are not enough values in range.
 */
export function numberDistractors(rng, answer, tempting, count, { min = -Infinity, max = Infinity, step = 1, ok = Number.isInteger } = {}) {
  const need = count - 1;
  const valid = (v) => typeof v === 'number' && ok(v) && v >= min && v <= max && v !== answer;
  const side = (sign) => {
    const out = [];
    const add = (v) => {
      if (valid(v) && !out.includes(v)) out.push(v);
    };
    tempting.filter((v) => Math.sign(v - answer) === sign).forEach(add);
    for (let d = 1; out.length < need && d <= 400; d++) add(answer + sign * d * step);
    return out;
  };
  const below = side(-1), above = side(1);
  const lo = Math.max(0, need - above.length), hi = Math.min(need, below.length);
  if (lo > hi) throw new Error(`not enough wrong numbers near ${answer}`);
  const k = rng.int(lo, hi);
  return [...below.slice(0, k), ...above.slice(0, need - k)];
}

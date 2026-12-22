// Two tiny demo puzzle types for developing the app before the real families land.
// Loaded only when the URL has ?demo=1.
import { svg, shape, numberOption, wordOption, text, COLORS, SHAPES, SHAPE_NAMES } from '../core/draw.js';

const countDots = {
  id: 'demo-count',
  name: 'Demo: counting',
  family: 'demo',
  generate(rng, level) {
    const n = rng.int(2, 3 + level);
    const kind = rng.pick(SHAPES);
    const color = rng.pick(COLORS);
    let body = '';
    for (let i = 0; i < n; i++) body += shape(kind, 30 + (i % 7) * 44, 30 + Math.floor(i / 7) * 44, 16, { color });
    const values = rng.shuffle([n, n + 1, n - 1, n + 2].filter((v) => v > 0)).slice(0, 4);
    if (!values.includes(n)) values[0] = n;
    const order = rng.shuffle(values);
    return {
      prompt: `How many ${SHAPE_NAMES[kind]}s are there?`,
      stem: svg(320, 30 + Math.ceil(n / 7) * 44, body, `${n} shapes`),
      options: order.map((v) => ({ html: numberOption(v), label: String(v) })),
      answer: order.indexOf(n),
      hint: 'Touch each one as you count.',
      explanation: `There are ${n}. Count them one by one.`,
      layout: 'row',
    };
  },
};

const pickShape = {
  id: 'demo-shape',
  name: 'Demo: find the shape',
  family: 'demo',
  generate(rng) {
    const kinds = rng.sample(SHAPES, 4);
    const colors = rng.sample(COLORS, 4);
    const target = kinds[0];
    const order = rng.shuffle([0, 1, 2, 3]);
    return {
      prompt: `Which one is a ${SHAPE_NAMES[target]}?`,
      stem: svg(320, 60, text(160, 30, `Find the ${SHAPE_NAMES[target]}`, { size: 22 }), `Find the ${SHAPE_NAMES[target]}`),
      options: order.map((i) => ({ html: svg(120, 120, shape(kinds[i], 60, 60, 40, { color: colors[i] }), SHAPE_NAMES[kinds[i]]) })),
      answer: order.indexOf(0),
      hint: 'Look at the corners.',
      explanation: `This is the ${SHAPE_NAMES[target]}.`,
    };
  },
};

const pickWord = {
  id: 'demo-word',
  name: 'Demo: words',
  family: 'demo',
  generate(rng) {
    const sets = [['cat', 'dog', 'cow', 'car'], ['red', 'blue', 'green', 'chair'], ['apple', 'pear', 'plum', 'spoon']];
    const set = rng.pick(sets);
    const order = rng.shuffle([0, 1, 2, 3]);
    return {
      prompt: 'Which word does not belong?',
      stem: '',
      options: order.map((i) => ({ html: wordOption(set[i]) })),
      answer: order.indexOf(3),
      hint: 'Three of them are alike.',
      explanation: `${set[3]} is not like the others.`,
      layout: 'list',
    };
  },
};

export default [countDots, pickShape, pickWord];

// Paths and robots: mazes, robot programs and shortest routes. Main inspiration: Bebras tasks on
// algorithms, paths and graphs, plus Beast Academy style mazes. Every answer is proved by a search
// (breadth-first search, a robot simulation or Dijkstra) before the puzzle is returned.
import { svg, shape, text, line, rect, arrow, col, esc, plural, INK, SUB, PAPER, CELL, LINE, ACCENT, wordOption, numberOption } from '../core/draw.js';
import { withHiddenModels } from '../core/hidden.js';

const LETTERS = 'ABCDEFGHIJKLMNOP';
const DX = [0, 1, 0, -1];
const DY = [-1, 0, 1, 0];
const DIR_WORDS = ['up', 'right', 'down', 'left'];
const r1 = (n) => Math.round(n * 10) / 10;

/** Put the right option and the wrong ones in random order. items: [{ html, label, value, correct }]. */
function finish(rng, items) {
  const s = rng.shuffle(items);
  return { options: s.map((o) => ({ html: o.html, label: o.label })), answer: s.findIndex((o) => o.correct), values: s.map((o) => o.value) };
}

/** Letter options in alphabetical order; the answer index follows the letter (letters sit in random places). */
function letterOptions(letters, right, what) {
  const sorted = letters.slice().sort();
  return {
    options: sorted.map((l) => ({ html: wordOption(l), label: `${what} ${l}` })),
    answer: sorted.indexOf(right),
    values: sorted,
  };
}

// ---------------------------------------------------------------------------------------------
// Mazes
// ---------------------------------------------------------------------------------------------

const MAZE_SIZE = [4, 4, 5, 5, 6, 7, 8, 9, 10, 12];
const MAZE_DOORS = [3, 3, 4, 4, 4, 4, 4, 5, 5, 6];

/** A perfect maze (a spanning tree of the grid) by depth-first carving. open[c] has bit d set when side d is open. */
function carveMaze(rng, n) {
  const open = new Array(n * n).fill(0);
  const seen = new Uint8Array(n * n);
  const stack = [rng.int(0, n * n - 1)];
  seen[stack[0]] = 1;
  while (stack.length) {
    const c = stack[stack.length - 1];
    const x = c % n, y = (c - x) / n;
    const nb = [];
    for (let d = 0; d < 4; d++) {
      const nx = x + DX[d], ny = y + DY[d];
      if (nx >= 0 && ny >= 0 && nx < n && ny < n && !seen[ny * n + nx]) nb.push(d);
    }
    if (!nb.length) {
      stack.pop();
      continue;
    }
    const d = rng.pick(nb);
    const nc = (y + DY[d]) * n + x + DX[d];
    open[c] |= 1 << d;
    open[nc] |= 1 << ((d + 2) % 4);
    seen[nc] = 1;
    stack.push(nc);
  }
  return open;
}

/** Breadth-first search over open passages. Returns distances (-1 when unreachable) and parents. */
function mazeBfs(open, n, s) {
  const dist = new Array(n * n).fill(-1);
  const parent = new Array(n * n).fill(-1);
  dist[s] = 0;
  const q = [s];
  for (let i = 0; i < q.length; i++) {
    const c = q[i];
    const x = c % n, y = (c - x) / n;
    for (let d = 0; d < 4; d++) {
      if (!(open[c] & (1 << d))) continue;
      const nc = (y + DY[d]) * n + x + DX[d];
      if (dist[nc] < 0) {
        dist[nc] = dist[c] + 1;
        parent[nc] = c;
        q.push(nc);
      }
    }
  }
  return { dist, parent };
}

function pathTo(parent, t) {
  const p = [];
  for (let c = t; c >= 0; c = parent[c]) p.push(c);
  return p.reverse();
}

const edgeKey = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);

function closePassage(open, n, a, b) {
  const ax = a % n, ay = (a - ax) / n, bx = b % n, by = (b - bx) / n;
  const d = DX.findIndex((dx, i) => ax + dx === bx && ay + DY[i] === by);
  open[a] &= ~(1 << d);
  open[b] &= ~(1 << ((d + 2) % 4));
}

/** Every outer side of the maze, with its place on the ring around the border (clockwise from top left). */
function borderSides(n) {
  const out = [];
  for (let x = 0; x < n; x++) out.push({ cell: x, side: 0, ring: x });
  for (let y = 0; y < n; y++) out.push({ cell: y * n + n - 1, side: 1, ring: n + y });
  for (let x = n - 1; x >= 0; x--) out.push({ cell: (n - 1) * n + x, side: 2, ring: 2 * n + (n - 1 - x) });
  for (let y = n - 1; y >= 0; y--) out.push({ cell: y * n, side: 3, ring: 3 * n + (n - 1 - y) });
  return out;
}

function drawMaze(open, n, start, doors, marker) {
  const cs = Math.min(54, Math.floor(288 / n));
  const m = 26;
  const size = n * cs + 2 * m;
  const isDoor = (c, side) => doors.some((d) => d.cell === c && d.side === side);
  let walls = '';
  const seg = (x1, y1, x2, y2) => (walls += `M${x1} ${y1}L${x2} ${y2}`);
  for (let c = 0; c < n * n; c++) {
    const x = c % n, y = (c - x) / n;
    const X = m + x * cs, Y = m + y * cs;
    if (y === 0 && !isDoor(c, 0)) seg(X, Y, X + cs, Y);
    if (x === 0 && !isDoor(c, 3)) seg(X, Y, X, Y + cs);
    if (!(open[c] & 2) && !isDoor(c, 1)) seg(X + cs, Y, X + cs, Y + cs);
    if (!(open[c] & 4) && !isDoor(c, 2)) seg(X, Y + cs, X + cs, Y + cs);
  }
  const sw = n >= 9 ? 3 : 4;
  let out = rect(m, m, n * cs, n * cs, { fill: CELL, stroke: 'none' });
  out += `<path d="${walls}" fill="none" stroke="${INK}" stroke-width="${sw}" stroke-linecap="round"/>`;
  for (const d of doors) {
    const x = d.cell % n, y = (d.cell - x) / n;
    const cx = m + x * cs + cs / 2 + DX[d.side] * (cs / 2 + m / 2);
    const cy = m + y * cs + cs / 2 + DY[d.side] * (cs / 2 + m / 2);
    out += text(cx, cy, d.letter, { size: 17, color: ACCENT });
  }
  const sx = start % n, sy = (start - sx) / n;
  const scx = m + sx * cs + cs / 2, scy = m + sy * cs + cs / 2;
  out += marker === 'star' ? shape('star', scx, scy, cs * 0.32, { color: 'yellow', sw: 1.5 }) : shape('circle', scx, scy, cs * 0.27, { color: 'red', sw: 1.5 });
  const what = marker === 'star' ? 'a star' : 'a red dot';
  return svg(size, size, out, `A maze with ${what} inside and doors ${doors.map((d) => d.letter).join(', ')} in the outer wall`);
}

function mazeDoorsPuzzle(rng, level) {
  const n = MAZE_SIZE[level - 1];
  const k = MAZE_DOORS[level - 1];
  const ringLen = 4 * n;
  for (let attempt = 0; attempt < 100; attempt++) {
    const open = carveMaze(rng, n);
    const inner = [];
    for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) inner.push(y * n + x);
    const start = rng.pick(inner);
    const { dist, parent } = mazeBfs(open, n, start);
    const sides = borderSides(n);
    // The way out is one of the farther doors, so the answer is never the obvious nearby one.
    const ranked = rng.shuffle(sides).sort((a, b) => dist[b.cell] - dist[a.cell]);
    const exit = rng.pick(ranked.slice(0, Math.max(1, Math.ceil(ranked.length * (level >= 4 ? 0.35 : 0.7)))));
    const exitPath = pathTo(parent, exit.cell);
    const exitEdges = new Set();
    for (let i = 0; i + 1 < exitPath.length; i++) exitEdges.add(edgeKey(exitPath[i], exitPath[i + 1]));
    const doors = [exit];
    const cuts = [];
    for (const c of rng.shuffle(sides)) {
      if (doors.length === k) break;
      if (doors.some((d) => Math.min(Math.abs(d.ring - c.ring), ringLen - Math.abs(d.ring - c.ring)) < 2)) continue;
      // Close one passage on the way to this door that the way to the real exit does not use.
      const p = pathTo(parent, c.cell);
      const cand = [];
      for (let i = 0; i + 1 < p.length; i++) if (!exitEdges.has(edgeKey(p[i], p[i + 1]))) cand.push([p[i], p[i + 1]]);
      if (!cand.length) continue;
      // From level 5 the wall sits near the wrong door, so a wrong way looks good for a long time.
      cuts.push(rng.pick(level >= 5 ? cand.slice(Math.floor(cand.length / 2)) : cand));
      doors.push(c);
    }
    if (doors.length < k) continue;
    for (const [a, b] of cuts) closePassage(open, n, a, b);
    if (level >= 8) {
      // Add loops inside each closed-off part, so the maze has more than one way around.
      const { dist: d1 } = mazeBfs(open, n, start);
      let added = 0;
      for (let t = 0; t < 200 && added < (level - 7) * 2; t++) {
        const c = rng.int(0, n * n - 1);
        const x = c % n;
        const d = rng.pick([1, 2]);
        const nc = d === 1 ? c + 1 : c + n;
        if ((d === 1 && x === n - 1) || nc >= n * n || open[c] & (1 << d)) continue;
        if ((d1[c] >= 0) !== (d1[nc] >= 0)) continue;
        if (d1[c] < 0) {
          // Both outside the start's part: only join them when they are in the same part.
          if (mazeBfs(open, n, c).dist[nc] < 0) continue;
        }
        open[c] |= 1 << d;
        open[nc] |= 1 << ((d + 2) % 4);
        added++;
      }
    }
    const { dist: dist2 } = mazeBfs(open, n, start);
    const reached = doors.filter((d) => dist2[d.cell] >= 0);
    if (reached.length !== 1 || reached[0] !== exit) continue;
    doors.sort((a, b) => a.ring - b.ring).forEach((d, i) => (d.letter = LETTERS[i]));
    const marker = level >= 3 && rng.chance(0.4) ? 'star' : 'dot';
    const letters = doors.map((d) => d.letter);
    const { options, answer, values } = letterOptions(letters, exit.letter, 'Door');
    const steps = dist2[exit.cell] + 1;
    const prompt =
      marker === 'star'
        ? level <= 3
          ? `Children come in at the doors. Which door leads to the star?`
          : `Someone enters the maze at one of the doors ${letters.join(', ')}. Which door leads to the star?`
        : level <= 3
          ? `Start at the red dot. Which door can you walk out of?`
          : `Start at the red dot. Which door can you reach without crossing a wall?`;
    return {
      prompt,
      stem: drawMaze(open, n, start, doors, marker),
      options,
      answer,
      layout: 'row',
      hint:
        level <= 3
          ? 'Trace the path with your finger. At a dead end, go back and try another way.'
          : 'Work backward from each door until a wall stops you, or follow every branch from the start.',
      explanation: `Door ${exit.letter} joins the ${marker === 'star' ? 'star' : 'red dot'} by a path of ${plural(steps, 'step')}. Walls cut off every way to the other doors.`,
      meta: { kind: 'maze', n, open: open.slice(), start, doors: doors.map((d) => ({ cell: d.cell, side: d.side, letter: d.letter })), values },
    };
  }
  throw new Error('maze: no puzzle found');
}

/**
 * True when every two line crossings are at least `gap` apart. Each band between two rows is drawn with the
 * same cubic curve shape for every line, so x(t) = xa + (xb - xa) * (3t^2 - 2t^3) and the y of a point depends
 * only on t: two lines cross where their x values match at the same t.
 */
function crossingsApart(lines, xs, ys, gap) {
  const pts = [];
  for (let b = 0; b + 1 < ys.length; b++) {
    for (let i = 0; i < lines.length; i++) {
      for (let j = i + 1; j < lines.length; j++) {
        const ai = xs(lines[i][b]), bi = xs(lines[i][b + 1]), aj = xs(lines[j][b]), bj = xs(lines[j][b + 1]);
        const den = bi - ai - (bj - aj);
        if (!den) continue;
        const sm = (aj - ai) / den;
        if (sm <= 0 || sm >= 1) continue;
        let lo = 0, hi = 1;
        for (let k = 0; k < 30; k++) {
          const t = (lo + hi) / 2;
          if (3 * t * t - 2 * t * t * t < sm) lo = t;
          else hi = t;
        }
        const t = lo, h = ys[b + 1] - ys[b];
        pts.push([ai + (bi - ai) * sm, ys[b] + h * (1.5 * t * (1 - t) + t * t * t)]);
      }
    }
  }
  for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) if (Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) < gap) return false;
  return true;
}

/** Tangled lines from balls at the top to houses at the bottom (levels 1 to 4). */
function tangledPuzzle(rng, level) {
  const n = level <= 2 ? 3 : 4;
  const rows = level === 1 ? 1 : level <= 3 ? 2 : 3;
  const ids = [...Array(n).keys()];
  const isId = (p) => p.every((v, i) => v === i);
  const W = 320, top = 30, H = 130 + rows * 70;
  const houseY = H - 22;
  const xs = (c) => 50 + (c * 220) / (n - 1);
  const ys = [top + 14];
  for (let r = 0; r < rows; r++) ys.push(top + 14 + ((r + 1) * (houseY - 30 - top - 14)) / (rows + 1));
  ys.push(houseY - 22);
  let perms, fin, ask;
  for (let attempt = 0; ; attempt++) {
    perms = [];
    for (let r = 0; r < rows; r++) {
      let p = rng.shuffle(ids);
      while (isId(p)) p = rng.shuffle(ids);
      perms.push(p);
    }
    fin = rng.shuffle(ids);
    ask = rng.int(0, n - 1);
    // The house straight below the ball is the classic wrong guess: never make it right.
    if (fin[ask] === ask) continue;
    // Each crossing must be on its own, so no point has three lines meeting (a child could not tell them apart).
    const lines = ids.map((i) => [i, ...perms.map((p) => p[i]), fin[i]]);
    if (attempt > 500 || crossingsApart(lines, xs, ys, 22)) break;
  }
  const ballColors = ['red', 'blue', 'green', 'purple'];
  let out = '';
  for (let i = 0; i < n; i++) {
    const cols = [i, ...perms.map((p) => p[i]), fin[i]];
    let d = `M${r1(xs(cols[0]))} ${r1(ys[0])}`;
    for (let s = 1; s < cols.length; s++) {
      const ya = ys[s - 1], yb = ys[s], h = yb - ya;
      d += `C${r1(xs(cols[s - 1]))} ${r1(ya + h / 2)} ${r1(xs(cols[s]))} ${r1(yb - h / 2)} ${r1(xs(cols[s]))} ${r1(yb)}`;
    }
    out += `<path d="${d}" fill="none" stroke="${INK}" stroke-width="3.5" stroke-linecap="round"/>`;
  }
  for (let i = 0; i < n; i++) out += shape('circle', xs(i), top, 13, { color: ballColors[i] });
  for (let c = 0; c < n; c++) {
    const cx = xs(c);
    out += `<polygon points="${r1(cx - 22)},${houseY - 8} ${r1(cx)},${houseY - 24} ${r1(cx + 22)},${houseY - 8}" fill="${col('orange')}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>`;
    out += rect(cx - 16, houseY - 8, 32, 26, { fill: CELL, sw: 2 });
    out += text(cx, houseY + 5, LETTERS[c], { size: 16 });
  }
  const color = ballColors[ask];
  const right = LETTERS[fin[ask]];
  const { options, answer, values } = letterOptions(LETTERS.slice(0, n).split(''), right, 'House');
  return {
    prompt: `Follow the line from the ${color} ball. Which house does it reach?`,
    stem: svg(W, H, out, `${n} balls joined to ${n} houses by tangled lines`),
    options,
    answer,
    layout: 'row',
    hint: `Put your finger on the ${color} ball and slide along its line. Where lines cross, keep going the same way.`,
    explanation: `The line from the ${color} ball winds down to house ${right}. House ${LETTERS[ask]}, straight below the ball, is a trap.`,
    meta: { kind: 'tangled', n, perms, fin, ask, values },
  };
}

/**
 * Mazes. Level knobs: maze size 4x4 (levels 1 and 2) up to 12x12 (level 10); 3 doors at levels 1 and 2,
 * 4 doors at 3 to 7, 5 at 8 and 9, 6 at 10. From level 4 the real exit is a far door; from level 5 the
 * wall that blocks a wrong door sits near that door; from level 8 the maze has loops. Levels 1 to 4 also
 * give tangled-lines puzzles (3 to 4 lines, 1 to 3 bands of crossings).
 */
function generateMazes(rng, level) {
  if (level <= 4 && rng.chance(level <= 2 ? 0.5 : 0.35)) return tangledPuzzle(rng, level);
  return mazeDoorsPuzzle(rng, level);
}

// ---------------------------------------------------------------------------------------------
// Robot programs
// ---------------------------------------------------------------------------------------------

const ROBOT = [
  { n: 4, mode: 'abs', k: 2, opts: 3 },
  { n: 4, mode: 'abs', k: 3, opts: 3 },
  { n: 5, mode: 'abs', k: 4, opts: 4 },
  { n: 5, mode: 'count', k: 2, opts: 4, max: 3 },
  { n: 6, mode: 'count', k: 3, opts: 4, max: 4 },
  { n: 6, mode: 'count', k: 4, opts: 5, max: 4 },
  { n: 5, mode: 'rel', k: 3, opts: 4, max: 2 },
  { n: 6, mode: 'rel', k: 4, opts: 5, max: 3 },
  { n: 6, mode: 'loop', k: 2, opts: 5, walls: 5 },
  { n: 7, mode: 'loop', k: 3, opts: 6, walls: 8 },
];

/** Plain words for a program. */
function progWords(prog) {
  return prog
    .map((c) => {
      if (c.t === 'go') return `${DIR_WORDS[c.d]} ${c.n}`;
      if (c.t === 'fwd') return `step ${c.n}`;
      if (c.t === 'left') return 'turn left';
      if (c.t === 'right') return 'turn right';
      return `repeat ${c.n} times (${progWords(c.body)})`;
    })
    .join(', ');
}

/** Turn a program into single moves. mods: loopOnce, loopExtra, ignoreCounts. */
function flatten(prog, mods = {}) {
  const out = [];
  for (const c of prog) {
    if (c.t === 'loop') {
      const times = mods.loopOnce ? 1 : c.n + (mods.loopExtra ? 1 : 0);
      for (let i = 0; i < times; i++) out.push(...flatten(c.body, mods));
    } else if (c.t === 'go' || c.t === 'fwd') {
      const times = mods.ignoreCounts ? 1 : c.n;
      for (let i = 0; i < times; i++) out.push({ t: c.t, d: c.d });
    } else out.push({ t: c.t });
  }
  return out;
}

/**
 * Run a program. world: { n, x, y, dir, walls: Set of 'cell:side' }. A move into a wall or off the grid is skipped.
 * mods: the flatten mods plus mirror (left and right arrows swapped), swapLR (turns swapped), absTurns (turns
 * point the robot to the left or right of the page), noWalls, dropLast (last step forgotten), extra (one step too many).
 */
function runProgram(prog, world, mods = {}) {
  let ops = flatten(prog, mods);
  if (mods.dropLast) {
    const i = ops.map((o) => o.t === 'go' || o.t === 'fwd').lastIndexOf(true);
    ops = ops.filter((_, j) => j !== i);
  }
  if (mods.extra) {
    const last = [...ops].reverse().find((o) => o.t === 'go' || o.t === 'fwd');
    if (last) ops.push({ ...last });
  }
  let { x, y, dir } = world;
  const { n, walls } = world;
  let bumps = 0, moves = 0;
  const cells = [[x, y]];
  for (const o of ops) {
    if (o.t === 'left') dir = mods.absTurns ? 3 : mods.swapLR ? (dir + 1) % 4 : (dir + 3) % 4;
    else if (o.t === 'right') dir = mods.absTurns ? 1 : mods.swapLR ? (dir + 3) % 4 : (dir + 1) % 4;
    else {
      let d = o.t === 'go' ? o.d : dir;
      if (o.t === 'go' && mods.mirror && d % 2 === 1) d = 4 - d;
      const nx = x + DX[d], ny = y + DY[d];
      const blocked = nx < 0 || ny < 0 || nx >= n || ny >= n || (!mods.noWalls && walls.has(`${y * n + x}:${d}`));
      if (blocked) bumps++;
      else {
        x = nx;
        y = ny;
        moves++;
        cells.push([x, y]);
      }
    }
  }
  return { x, y, dir, bumps, moves, cells };
}

const MISTAKES = {
  dropLast: 'if you forget the last step',
  extra: 'if you take one step too many',
  mirror: 'if you mix up the left and right arrows',
  dropFirst: 'if you skip the first command',
  ignoreCounts: 'if you move only one square for each arrow and ignore the numbers',
  swapLR: 'if you mix up turn left and turn right',
  absTurns: "if you turn toward the left or right of the page instead of the robot's own left or right",
  loopOnce: 'if you do the repeat only once',
  loopExtra: 'if you do the repeat one time too many',
  noWalls: 'if you walk through the walls',
};
const MODE_MISTAKES = {
  abs: ['dropLast', 'extra', 'mirror', 'dropFirst'],
  count: ['ignoreCounts', 'dropLast', 'extra', 'mirror', 'dropFirst'],
  rel: ['swapLR', 'absTurns', 'dropLast', 'extra', 'ignoreCounts'],
  loop: ['loopOnce', 'loopExtra', 'swapLR', 'noWalls', 'dropLast', 'extra'],
};

function randomProgram(rng, cfg, level) {
  const turn = () => ({ t: rng.pick(['left', 'right']) });
  if (cfg.mode === 'abs' || cfg.mode === 'count') {
    const prog = [];
    let prev = -1;
    for (let i = 0; i < cfg.k + (cfg.mode === 'count' && level === 4 ? rng.int(0, 1) : 0); i++) {
      // Never go straight back the way the robot came, and in count mode never repeat a direction.
      const dirs = [0, 1, 2, 3].filter((d) => prev < 0 || (d !== (prev + 2) % 4 && (cfg.mode === 'abs' || d !== prev)));
      const d = rng.pick(dirs);
      prog.push({ t: 'go', d, n: cfg.mode === 'abs' ? 1 : rng.int(1, cfg.max) });
      prev = d;
    }
    return prog;
  }
  if (cfg.mode === 'rel') {
    const prog = [];
    if (level >= 8 && rng.chance(0.5)) prog.push(turn());
    for (let i = 0; i < cfg.k; i++) {
      if (i > 0) {
        prog.push(turn());
        if (level >= 8 && rng.chance(0.25)) prog.push(turn());
      }
      prog.push({ t: 'fwd', n: rng.int(1, cfg.max) });
    }
    return prog;
  }
  // Loops: an optional lead-in, one repeat block, an optional tail.
  const prog = [];
  if (rng.chance(0.5)) prog.push({ t: 'fwd', n: rng.int(1, 2) });
  const bodyLen = level >= 10 ? rng.int(2, 4) : rng.int(2, 3);
  let body = [];
  for (let i = 0; i < bodyLen; i++) body.push(i % 2 === 0 ? { t: 'fwd', n: rng.int(1, 2) } : turn());
  if (rng.chance(0.5)) body = [body[body.length - 1], ...body.slice(0, -1)];
  if (!body.some((c) => c.t === 'fwd')) body.push({ t: 'fwd', n: 1 });
  if (!body.some((c) => c.t !== 'fwd')) body.push(turn());
  prog.push({ t: 'loop', n: rng.int(2, level >= 10 ? 4 : 3), body });
  if (rng.chance(0.5)) prog.push(turn(), { t: 'fwd', n: rng.int(1, 2) });
  return prog;
}

function randomWalls(rng, n, count) {
  const walls = new Set();
  const list = [];
  for (let t = 0; t < 200 && list.length < count; t++) {
    const c = rng.int(0, n * n - 1);
    const x = c % n;
    const d = rng.pick([1, 2]);
    if ((d === 1 && x === n - 1) || (d === 2 && c + n >= n * n)) continue;
    const nc = d === 1 ? c + 1 : c + n;
    if (walls.has(`${c}:${d}`)) continue;
    walls.add(`${c}:${d}`);
    walls.add(`${nc}:${(d + 2) % 4}`);
    list.push([c, d]);
  }
  return { walls, list };
}

// Drawing: the grid, the robot, and a program as a strip of command tiles.
const T = 40;

function tileBox(x, y, w) {
  return rect(x, y, w, T, { fill: PAPER, stroke: SUB, sw: 1.5, rx: 7 });
}

function arrowIn(cx, cy, d, color = INK) {
  return arrow(cx - DX[d] * 12, cy - DY[d] * 12, cx + DX[d] * 12, cy + DY[d] * 12, { color, sw: 3.5, head: 12 });
}

function turnIcon(cx, cy, left) {
  const s = left ? 1 : -1;
  const d = `M${cx + 7 * s} ${cy + 13}L${cx + 7 * s} ${cy + 1}Q${cx + 7 * s} ${cy - 8} ${cx - 2 * s} ${cy - 8}L${cx - 5 * s} ${cy - 8}`;
  return `<path d="${d}" fill="none" stroke="${ACCENT}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/><polygon points="${cx - 14 * s},${cy - 8} ${cx - 5 * s},${cy - 15} ${cx - 5 * s},${cy - 1}" fill="${ACCENT}"/>`;
}

/** A program token: width and a draw(x, y) function. */
function token(c) {
  if (c.t === 'go') {
    const w = c.counted ? T + 22 : T;
    return { w, draw: (x, y) => tileBox(x, y, w) + arrowIn(x + T / 2, y + T / 2, c.d) + (c.counted ? text(x + T + 6, y + T / 2, c.n, { size: 19 }) : '') };
  }
  if (c.t === 'fwd') {
    const w = T + 22;
    return { w, draw: (x, y) => tileBox(x, y, w) + arrowIn(x + T / 2, y + T / 2, 0, ACCENT) + text(x + T + 6, y + T / 2, c.n, { size: 19 }) };
  }
  if (c.t === 'left' || c.t === 'right') return { w: T, draw: (x, y) => tileBox(x, y, T) + turnIcon(x + T / 2, y + T / 2, c.t === 'left') };
  const inner = c.body.map(token);
  const lab = 34;
  const w = lab + inner.reduce((s, t) => s + t.w + 6, 0) + 4;
  return {
    w,
    tall: true,
    draw: (x, y) => {
      let out = rect(x, y - 5, w, T + 10, { fill: 'none', stroke: ACCENT, sw: 2.5, rx: 10 });
      out += text(x + lab / 2 + 1, y + T / 2, `${c.n}×`, { size: 18, color: ACCENT });
      let ix = x + lab;
      for (const t of inner) {
        out += t.draw(ix, y);
        ix += t.w + 6;
      }
      return out;
    },
  };
}

/** Lay out a program in rows no wider than maxW. Returns { svg content, w, h } with content at offset (ox, oy). */
function programStrip(prog, counted, ox, oy, maxW) {
  const toks = prog.map((c) => token(c.t === 'go' ? { ...c, counted } : c));
  let x = 0, y = 5, wMax = 0, out = '';
  for (const t of toks) {
    if (x > 0 && x + t.w > maxW) {
      x = 0;
      y += T + 16;
    }
    out += t.draw(ox + x, oy + y);
    x += t.w + 8;
    wMax = Math.max(wMax, x - 8);
  }
  return { content: out, w: wMax, h: y + T + 5 };
}

function robotIcon(cx, cy, cs, dir, relative) {
  if (!relative) {
    const s = cs * 0.62;
    return (
      rect(cx - s / 2, cy - s / 2, s, s, { fill: col('blue'), stroke: INK, sw: 2, rx: s * 0.22 }) +
      `<circle cx="${r1(cx - s * 0.18)}" cy="${r1(cy - s * 0.06)}" r="${r1(s * 0.1)}" fill="${PAPER}"/><circle cx="${r1(cx + s * 0.18)}" cy="${r1(cy - s * 0.06)}" r="${r1(s * 0.1)}" fill="${PAPER}"/>`
    );
  }
  const r = cs * 0.34;
  const pts = [0, 140, 220].map((a) => {
    const ang = ((dir * 90 - 90 + a) * Math.PI) / 180;
    return `${r1(cx + r * Math.cos(ang))},${r1(cy + r * Math.sin(ang))}`;
  });
  return `<polygon points="${pts.join(' ')}" fill="${col('blue')}" stroke="${INK}" stroke-width="2" stroke-linejoin="round"/>`;
}

function drawGrid(world, cs, ox, oy, extras) {
  const { n } = world;
  let out = '';
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) out += rect(ox + x * cs, oy + y * cs, cs, cs, { fill: CELL, stroke: LINE, sw: 1.5 });
  out += rect(ox, oy, n * cs, n * cs, { stroke: INK, sw: 3 });
  for (const [c, d] of world.wallList || []) {
    const x = c % n, y = (c - x) / n;
    const X = ox + x * cs, Y = oy + y * cs;
    out += d === 1 ? line(X + cs, Y, X + cs, Y + cs, { sw: 6, color: col('red') }) : line(X, Y + cs, X + cs, Y + cs, { sw: 6, color: col('red') });
  }
  return out + extras;
}

function robotPuzzle(rng, level) {
  const cfg = ROBOT[level - 1];
  const relative = cfg.mode === 'rel' || cfg.mode === 'loop';
  const reverse = level >= 5 && rng.chance(0.35);
  for (let attempt = 0; attempt < 400; attempt++) {
    const { n } = cfg;
    const { walls, list } = cfg.walls ? randomWalls(rng, n, cfg.walls) : { walls: new Set(), list: [] };
    const world = { n, x: rng.int(0, n - 1), y: rng.int(0, n - 1), dir: relative ? rng.int(0, 3) : 0, walls, wallList: list };
    const prog = randomProgram(rng, cfg, level);
    const res = runProgram(prog, world);
    if (res.x === world.x && res.y === world.y) continue;
    // Without walls the robot never needs to bump the edge; with walls, at least one bump makes them matter.
    if (!cfg.walls && res.bumps) continue;
    if (cfg.walls && !res.bumps && attempt < 300) continue;
    const built = reverse ? reverseRobot(rng, cfg, level, world, prog, res) : forwardRobot(rng, cfg, level, world, prog, res);
    if (built) return built;
  }
  throw new Error('robot: no puzzle found');
}

function robotPrompt(cfg, level) {
  if (cfg.mode === 'abs') return level <= 2 ? 'The robot follows the arrows, one square for each arrow. Where does it stop?' : 'The robot moves one square for each arrow. Which letter does it stop on?';
  if (cfg.mode === 'count') return 'The robot moves the way each arrow points, as many squares as the number says. Where does it stop?';
  if (cfg.mode === 'rel') return 'The triangle shows which way the robot faces. A straight arrow with a number means step forward that many squares; a curved arrow turns the robot on the spot. Where does it stop?';
  return 'The triangle shows which way the robot faces. Steps go forward, curved arrows turn on the spot, and the box repeats its commands. A red wall or the edge stops a step: the robot just stays put. Where does it stop?';
}

function forwardRobot(rng, cfg, level, world, prog, res) {
  const { n } = world;
  const key = (x, y) => y * n + x;
  const startKey = key(world.x, world.y), ansKey = key(res.x, res.y);
  const cands = new Map();
  for (const m of rng.shuffle(MODE_MISTAKES[cfg.mode])) {
    const p = m === 'dropFirst' ? prog.slice(1) : prog;
    const r = runProgram(p, world, { [m]: true });
    if (!cfg.walls && r.bumps) continue;
    const k = key(r.x, r.y);
    if (k === ansKey || k === startKey || cands.has(k)) continue;
    cands.set(k, m);
  }
  const picked = [...cands.entries()].slice(0, cfg.opts - 1);
  // Fill up with squares near the answer.
  for (let t = 0; t < 200 && picked.length < cfg.opts - 1; t++) {
    const x = res.x + rng.int(-2, 2), y = res.y + rng.int(-2, 2);
    if (x < 0 || y < 0 || x >= n || y >= n) continue;
    const k = key(x, y);
    if (k === ansKey || k === startKey || picked.some(([c]) => c === k)) continue;
    picked.push([k, null]);
  }
  if (picked.length < cfg.opts - 1) return null;
  const marks = [[ansKey, 'answer'], ...picked].sort((a, b) => a[0] - b[0]);
  const letterOf = new Map(marks.map(([k], i) => [k, LETTERS[i]]));
  const right = letterOf.get(ansKey);
  const cs = Math.min(50, Math.floor(300 / n));
  const ox = (340 - n * cs) / 2, oy = 6;
  let extras = '';
  for (const [k] of marks) {
    const x = k % n, y = (k - x) / n;
    extras += `<circle cx="${r1(ox + x * cs + cs / 2)}" cy="${r1(oy + y * cs + cs / 2)}" r="${r1(cs * 0.3)}" fill="${ACCENT}" fill-opacity="0.16"/>`;
    extras += text(ox + x * cs + cs / 2, oy + y * cs + cs / 2, letterOf.get(k), { size: Math.round(cs * 0.4), color: ACCENT });
  }
  extras += robotIcon(ox + world.x * cs + cs / 2, oy + world.y * cs + cs / 2, cs, world.dir, cfg.mode === 'rel' || cfg.mode === 'loop');
  const grid = drawGrid(world, cs, ox, oy, extras);
  const strip0 = programStrip(prog, cfg.mode === 'count', 0, 0, 328);
  const strip = programStrip(prog, cfg.mode === 'count', (340 - strip0.w) / 2, oy + n * cs + 14, 328);
  const H = oy + n * cs + 14 + strip.h + 6;
  const stem = svg(340, H, grid + strip.content, `A ${n} by ${n} grid with a robot, letters ${marks.map(([k]) => letterOf.get(k)).join(', ')}, and the program: ${progWords(prog)}`);
  const trapEntry = picked.find(([, m]) => m);
  const trap = trapEntry ? ` ${letterOf.get(trapEntry[0])} is where it stops ${MISTAKES[trapEntry[1]]}.` : '';
  const bumpText = res.bumps ? ` ${res.bumps === 1 ? 'Once' : `${res.bumps} times`} a wall or the edge stops a step, and the robot stays put.` : '';
  const story =
    cfg.mode === 'abs' || cfg.mode === 'count'
      ? `The robot moves ${progWords(prog)} and stops on ${right}.`
      : `The program is: ${progWords(prog)}. The robot ends facing ${DIR_WORDS[res.dir]} on ${right}.${bumpText}`;
  const { options, answer, values } = letterOptions([...letterOf.values()], right, 'Square');
  return {
    prompt: robotPrompt(cfg, level),
    stem,
    options,
    answer,
    layout: 'row',
    hint:
      cfg.mode === 'abs' || cfg.mode === 'count'
        ? 'Move your finger one square at a time and say each step out loud.'
        : cfg.mode === 'rel'
          ? "Turn the page in your head so you face the same way as the robot. Its left and right may not be yours."
          : 'Write down where the robot is and which way it faces after each pass through the repeat box.',
    explanation: `${story}${trap}`,
    meta: { kind: 'robot', n, start: { x: world.x, y: world.y, dir: world.dir }, walls: world.wallList, prog, marks: marks.map(([k]) => ({ cell: k, letter: letterOf.get(k) })), values },
  };
}

/** Program mutations used as wrong programs in the reverse puzzle. */
function mutations(prog) {
  const out = [];
  const clone = () => JSON.parse(JSON.stringify(prog));
  const visit = (list, path) => {
    list.forEach((c, i) => {
      const at = (p) => path.reduce((l, j) => l[j].body, p);
      if (c.t === 'go') {
        for (let d = 0; d < 4; d++) {
          if (d === c.d) continue;
          const p = clone();
          at(p)[i].d = d;
          out.push(p);
        }
      }
      if (c.t === 'go' || c.t === 'fwd' || c.t === 'loop') {
        for (const delta of [-1, 1]) {
          if (c.n + delta < (c.t === 'loop' ? 2 : 1)) continue;
          const p = clone();
          at(p)[i].n += delta;
          out.push(p);
        }
      }
      if (c.t === 'left' || c.t === 'right') {
        const p = clone();
        at(p)[i].t = c.t === 'left' ? 'right' : 'left';
        out.push(p);
      }
      if (i + 1 < list.length) {
        const p = clone();
        const l = at(p);
        [l[i], l[i + 1]] = [l[i + 1], l[i]];
        out.push(p);
      }
      if (c.t === 'loop') visit(c.body, [...path, i]);
    });
  };
  visit(prog, []);
  return out;
}

function reverseRobot(rng, cfg, level, world, prog, res) {
  const { n } = world;
  const right = progWords(prog);
  const seen = new Set([right]);
  const wrong = [];
  for (const p of rng.shuffle(mutations(prog))) {
    const w = progWords(p);
    if (seen.has(w)) continue;
    const r = runProgram(p, world);
    if (!cfg.walls && r.bumps) continue;
    if (r.x === res.x && r.y === res.y) continue;
    seen.add(w);
    wrong.push({ p, dist: Math.abs(r.x - res.x) + Math.abs(r.y - res.y) });
  }
  const need = Math.min(cfg.opts, 5) - 1;
  if (wrong.length < need) return null;
  // The most tempting wrong programs end close to the star.
  wrong.sort((a, b) => a.dist - b.dist);
  const chosen = wrong.slice(0, need).map((w) => w.p);
  const counted = cfg.mode === 'count';
  const optSvg = (p) => {
    const s = programStrip(p, counted, 4, 2, 330);
    return svg(s.w + 8, s.h + 4, s.content, `Program: ${progWords(p)}`);
  };
  const items = [prog, ...chosen].map((p, i) => ({ html: optSvg(p), label: `Program: ${progWords(p)}`, value: p, correct: i === 0 }));
  const { options, answer, values } = finish(rng, items);
  const cs = Math.min(50, Math.floor(300 / n));
  const ox = (340 - n * cs) / 2, oy = 6;
  const extras =
    shape('star', ox + res.x * cs + cs / 2, oy + res.y * cs + cs / 2, cs * 0.32, { color: 'yellow', sw: 1.5 }) +
    robotIcon(ox + world.x * cs + cs / 2, oy + world.y * cs + cs / 2, cs, world.dir, cfg.mode === 'rel' || cfg.mode === 'loop');
  const stem = svg(340, oy + n * cs + 6, drawGrid(world, cs, ox, oy, extras), `A ${n} by ${n} grid with a robot and a star`);
  const rules =
    cfg.mode === 'count'
      ? 'Each arrow moves the robot that many squares.'
      : cfg.mode === 'rel'
        ? 'The triangle shows which way the robot faces; straight arrows step forward, curved arrows turn it on the spot.'
        : 'The triangle shows which way the robot faces; the box repeats its commands; a red wall or the edge stops a step.';
  return {
    prompt: `Which program takes the robot to the star? ${rules}`,
    stem,
    options,
    answer,
    layout: 'list',
    hint: 'Try each program with your finger. Stop as soon as one goes the wrong way.',
    explanation: `The program "${right}" ends on the star. Each of the others stops on a different square.`,
    meta: { kind: 'robotReverse', n, start: { x: world.x, y: world.y, dir: world.dir }, walls: world.wallList, target: { x: res.x, y: res.y }, values },
  };
}

/**
 * Robot programs. Level knobs: 1 to 3 single arrows (2 to 4, grid 4x4 to 5x5); 4 to 6 arrows with repeat
 * counts (2 to 4 commands, up to 4 squares each); 7 and 8 relative commands (step, turn left, turn right)
 * with a facing triangle; 9 and 10 a repeat block plus walls that block moves (the robot skips a blocked
 * step). Options grow from 3 to 6 letters, each wrong letter coming from a typical mistake when possible.
 * From level 5 about a third of puzzles are reversed: which program reaches the star?
 */
function generateRobot(rng, level) {
  return robotPuzzle(rng, level);
}

// ---------------------------------------------------------------------------------------------
// Shortest route
// ---------------------------------------------------------------------------------------------

const GRID_ROUTE = [
  { n: 4, trees: 3, opts: 3 },
  { n: 5, trees: 5, opts: 3 },
  { n: 5, trees: 6, opts: 4, trap: true },
  { n: 6, trees: 9, opts: 4, trap: true },
  { n: 7, trees: 13, opts: 4, trap: true },
  { n: 7, trees: 14, opts: 5, trap: true },
];
const ROUTE = [
  null,
  { n: 4, wMin: 1, wMax: 4, opts: 3 },
  { n: 5, wMin: 1, wMax: 5, opts: 4 },
  { n: 5, wMin: 2, wMax: 9, opts: 4, trap: true },
  { n: 6, wMin: 2, wMax: 9, opts: 4, trap: true },
  { n: 7, wMin: 2, wMax: 12, opts: 5, trap: true },
  { n: 7, wMin: 2, wMax: 15, opts: 5, trap: true },
  { n: 8, wMin: 2, wMax: 19, opts: 5, trap: true },
  { n: 9, wMin: 2, wMax: 19, opts: 6, trap: true },
  { n: 10, wMin: 3, wMax: 25, opts: 6, trap: true },
];

function gridBfs(n, blocked, s) {
  const dist = new Array(n * n).fill(-1);
  dist[s] = 0;
  const q = [s];
  for (let i = 0; i < q.length; i++) {
    const c = q[i];
    const x = c % n, y = (c - x) / n;
    for (let d = 0; d < 4; d++) {
      const nx = x + DX[d], ny = y + DY[d];
      const nc = ny * n + nx;
      if (nx < 0 || ny < 0 || nx >= n || ny >= n || blocked.has(nc) || dist[nc] >= 0) continue;
      dist[nc] = dist[c] + 1;
      q.push(nc);
    }
  }
  return dist;
}

function gridRoutePuzzle(rng, level) {
  const cfg = GRID_ROUTE[level - 1];
  const { n } = cfg;
  for (let attempt = 0; attempt < 500; attempt++) {
    const s = rng.int(0, n * n - 1), t = rng.int(0, n * n - 1);
    const sx = s % n, sy = (s - sx) / n, tx = t % n, ty = (t - tx) / n;
    const manhattan = Math.abs(sx - tx) + Math.abs(sy - ty);
    if (manhattan < Math.min(3, n - 1) + (level >= 3 ? 1 : 0)) continue;
    const free = [...Array(n * n).keys()].filter((c) => c !== s && c !== t);
    const blocked = new Set(rng.sample(free, cfg.trees));
    const dist = gridBfs(n, blocked, s);
    const ans = dist[t];
    if (ans < 0 || (level <= 2 && ans > 7)) continue;
    if (cfg.trap && ans <= manhattan) continue;
    const vals = [manhattan, ans + 2, ans - 1, ans + 1, ans - 2, ans + 3].filter((v) => v > 0 && v !== ans);
    const wrong = [...new Set(vals)].slice(0, cfg.opts - 1);
    if (wrong.length < cfg.opts - 1) continue;
    const cs = Math.min(54, Math.floor(290 / n));
    const ox = (320 - n * cs) / 2, oy = 6;
    let out = '';
    for (let c = 0; c < n * n; c++) {
      const x = c % n, y = (c - x) / n;
      out += rect(ox + x * cs, oy + y * cs, cs, cs, { fill: CELL, stroke: LINE, sw: 1.5 });
      const cx = ox + x * cs + cs / 2, cy = oy + y * cs + cs / 2;
      if (blocked.has(c)) {
        out += rect(cx - cs * 0.05, cy + cs * 0.12, cs * 0.1, cs * 0.25, { fill: col('orange'), stroke: INK, sw: 1.5 });
        out += shape('triangle', cx, cy - cs * 0.06, cs * 0.3, { color: 'green', sw: 1.5 });
      }
    }
    out += rect(ox, oy, n * cs, n * cs, { stroke: INK, sw: 3 });
    out += shape('circle', ox + sx * cs + cs / 2, oy + sy * cs + cs / 2, cs * 0.28, { color: 'blue', sw: 1.5 });
    out += shape('star', ox + tx * cs + cs / 2, oy + ty * cs + cs / 2, cs * 0.32, { color: 'yellow', sw: 1.5 });
    const items = [ans, ...wrong].map((v, i) => ({ html: numberOption(v), label: plural(v, 'step'), value: v, correct: i === 0 }));
    const { options, answer, values } = finish(rng, items);
    const trapText = ans > manhattan ? ` Trees are in the way, so you must go around: counting squares in a straight line gives ${manhattan}, which is too few.` : '';
    return {
      prompt: level <= 3 ? 'How many steps from the blue dot to the star? Step up, down, left or right. Trees block the way.' : 'What is the fewest number of steps from the blue dot to the star? Steps go up, down, left or right, never through a tree.',
      stem: svg(320, oy + n * cs + 6, out, `A ${n} by ${n} grid with a blue dot, a star and ${plural(cfg.trees, 'tree')}`),
      options,
      answer,
      layout: 'row',
      hint: level <= 3 ? 'Count each square you step on. Try going around the trees on both sides.' : 'Mark how many steps each square is from the dot, ring by ring, until you reach the star.',
      explanation: `The shortest way takes ${plural(ans, 'step')}.${trapText}`,
      meta: { kind: 'gridRoute', n, blocked: [...blocked], s, t, values },
    };
  }
  throw new Error('grid route: no puzzle found');
}

// Graph helpers.
function segCross(a, b, c, d) {
  const o = (p, q, r) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
  return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
}
function distPointSeg(p, a, b) {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (vx * vx + vy * vy)));
  return Math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy);
}

/** A random planar road map: points spread out, short non-crossing roads, connected. */
function roadMap(rng, n) {
  const W = 340, H = 250, pad = 26;
  const minD = n <= 6 ? 78 : n <= 8 ? 70 : 64;
  let pts;
  for (let tries = 0; ; tries++) {
    pts = [];
    for (let k = 0; k < 400 && pts.length < n; k++) {
      const p = [rng.int(pad, W - pad), rng.int(pad, H - pad)];
      if (pts.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) >= minD)) pts.push(p);
    }
    if (pts.length === n) break;
  }
  const cand = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) cand.push([i, j, Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])]);
  cand.sort((a, b) => a[2] - b[2]);
  const planar = [];
  for (const [i, j, len] of cand) {
    if (len > 190) continue;
    if (planar.some(([a, b]) => a !== i && a !== j && b !== i && b !== j && segCross(pts[a], pts[b], pts[i], pts[j]))) continue;
    if (pts.some((p, k) => k !== i && k !== j && distPointSeg(p, pts[i], pts[j]) < 26)) continue;
    planar.push([i, j]);
  }
  // A random spanning tree of the planar roads, then a few extra roads to make loops.
  const root = [...Array(n).keys()];
  const find = (a) => (root[a] === a ? a : (root[a] = find(root[a])));
  const edges = [];
  const rest = [];
  for (const e of rng.shuffle(planar)) {
    const a = find(e[0]), b = find(e[1]);
    if (a !== b) {
      root[a] = b;
      edges.push(e);
    } else rest.push(e);
  }
  if (edges.length !== n - 1) return null;
  const extra = Math.min(rest.length, Math.round(n * 0.55) + 1);
  edges.push(...rest.slice(0, extra));
  return { pts, edges };
}

function dijkstra(n, edges, w, s) {
  const dist = new Array(n).fill(Infinity);
  const done = new Array(n).fill(false);
  dist[s] = 0;
  for (let it = 0; it < n; it++) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!done[i] && (u < 0 || dist[i] < dist[u])) u = i;
    if (u < 0 || dist[u] === Infinity) break;
    done[u] = true;
    edges.forEach(([a, b], k) => {
      const v = a === u ? b : b === u ? a : -1;
      if (v >= 0 && dist[u] + w[k] < dist[v]) dist[v] = dist[u] + w[k];
    });
  }
  return dist;
}

/** Every simple path from s to t with its length (small maps only). */
function allPaths(n, edges, w, s, t) {
  const adj = Array.from({ length: n }, () => []);
  edges.forEach(([a, b], k) => {
    adj[a].push([b, w[k]]);
    adj[b].push([a, w[k]]);
  });
  const out = [];
  const seen = new Array(n).fill(false);
  const path = [s];
  seen[s] = true;
  const go = (u, len) => {
    if (out.length > 20000) return;
    if (u === t) {
      out.push({ path: path.slice(), len });
      return;
    }
    for (const [v, wt] of adj[u]) {
      if (seen[v]) continue;
      seen[v] = true;
      path.push(v);
      go(v, len + wt);
      path.pop();
      seen[v] = false;
    }
  };
  go(s, 0);
  return out;
}

function hopBfs(n, edges, s) {
  const d = new Array(n).fill(-1);
  d[s] = 0;
  const q = [s];
  for (let i = 0; i < q.length; i++) for (const [a, b] of edges) {
    const u = q[i];
    const v = a === u ? b : b === u ? a : -1;
    if (v >= 0 && d[v] < 0) {
      d[v] = d[u] + 1;
      q.push(v);
    }
  }
  return d;
}

function drawRoadMap(pts, edges, w, names, s, t, via) {
  let out = '';
  edges.forEach(([a, b]) => (out += line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], { color: SUB, sw: 4 })));
  edges.forEach(([a, b], k) => {
    const mx = (pts[a][0] + pts[b][0]) / 2, my = (pts[a][1] + pts[b][1]) / 2;
    const lw = String(w[k]).length > 1 ? 26 : 20;
    out += rect(mx - lw / 2, my - 10, lw, 20, { fill: PAPER, stroke: LINE, sw: 1, rx: 5 });
    out += text(mx, my, w[k], { size: 14, weight: 700 });
  });
  pts.forEach((p, i) => {
    const fill = i === s ? col('green') : i === t ? col('red') : i === via ? col('yellow') : CELL;
    const mark = i === s || i === t || i === via;
    if (mark) out += `<circle cx="${p[0]}" cy="${p[1]}" r="15" fill="${PAPER}"/>`;
    out += `<circle cx="${p[0]}" cy="${p[1]}" r="15" fill="${fill}" ${mark ? 'fill-opacity="0.55"' : ''} stroke="${INK}" stroke-width="2.5"/>`;
    out += text(p[0], p[1], names[i], { size: 15 });
  });
  return svg(340, 250, out, `A map of ${plural(pts.length, 'town')} joined by ${plural(edges.length, 'road')}, each marked with its length`);
}

function graphRoutePuzzle(rng, level) {
  const cfg = ROUTE[level - 1];
  const { n } = cfg;
  for (let attempt = 0; attempt < 300; attempt++) {
    const map = roadMap(rng, n);
    if (!map) continue;
    const { pts, edges } = map;
    // Towns are lettered left to right, so the start and the goal letters are not always A and the last.
    const order = [...Array(n).keys()].sort((a, b) => pts[a][0] - pts[b][0] || pts[a][1] - pts[b][1]);
    const names = [];
    order.forEach((v, i) => (names[v] = LETTERS[i]));
    const pairs = [];
    let best = 0;
    for (let a = 0; a < n; a++) {
      const h = hopBfs(n, edges, a);
      for (let b = a + 1; b < n; b++) {
        if (h[b] > best) {
          best = h[b];
          pairs.length = 0;
        }
        if (h[b] >= Math.max(2, best - 1)) pairs.push([a, b, h[b]]);
      }
    }
    const goodPairs = pairs.filter((p) => p[2] >= Math.max(2, best - 1));
    if (!goodPairs.length) continue;
    let [s, t] = rng.pick(goodPairs);
    if (rng.chance(0.5)) [s, t] = [t, s];
    for (let wa = 0; wa < 40; wa++) {
      const w = edges.map(() => rng.int(cfg.wMin, cfg.wMax));
      const paths = allPaths(n, edges, w, s, t);
      if (paths.length < 2) break;
      paths.sort((a, b) => a.len - b.len || a.path.length - b.path.length);
      const bestLen = paths[0].len;
      if (paths[1].len === bestLen) continue;
      const minHops = Math.min(...paths.map((p) => p.path.length));
      const fewest = paths.filter((p) => p.path.length === minHops).sort((a, b) => a.len - b.len)[0];
      if (cfg.trap && fewest.len === bestLen) continue;
      const routeName = (p) => p.path.map((v) => names[v]).join(' → ');
      const sumText = (p) => p.path.slice(1).map((v, i) => w[edges.findIndex(([a, b]) => (a === p.path[i] && b === v) || (b === p.path[i] && a === v))]).join(' + ');
      const trapText = fewest.len !== bestLen ? ` The route ${routeName(fewest)} uses fewer roads but adds up to ${fewest.len}.` : '';
      const kind = level >= 9 && rng.chance(0.3) ? 'via' : level >= 4 && rng.chance(0.4) && paths.length >= cfg.opts ? 'route' : 'length';
      const base = { layout: 'row', meta: { kind: 'graph', n, edges, w, s, t } };
      const S = names[s], G = names[t];
      if (kind === 'route') {
        const wrong = [fewest, ...paths.slice(1)].filter((p, i, arr) => p.len !== bestLen && arr.findIndex((q) => q === p) === i).slice(0, cfg.opts - 1);
        if (wrong.length < cfg.opts - 1) continue;
        const items = [paths[0], ...wrong].map((p, i) => ({ html: wordOption(routeName(p)), label: `Route ${routeName(p).replace(/ → /g, ', ')}`, value: p.path, correct: i === 0 }));
        const { options, answer, values } = finish(rng, items);
        return {
          prompt: `Which is the shortest route from ${S} to ${G}? The numbers are the lengths of the roads.`,
          stem: drawRoadMap(pts, edges, w, names, s, t),
          options,
          answer,
          layout: 'list',
          hint: 'Add up the road lengths of each route. A route with more roads can still be shorter.',
          explanation: `${routeName(paths[0])} is ${sumText(paths[0])} = ${bestLen}, shorter than every other route.${trapText}`,
          meta: { ...base.meta, question: 'route', values },
        };
      }
      if (kind === 'via') {
        const ds = dijkstra(n, edges, w, s), dt = dijkstra(n, edges, w, t);
        const onBest = new Set(paths[0].path);
        const vias = [...Array(n).keys()].filter((v) => !onBest.has(v)).filter((v) => {
          const through = paths.filter((p) => p.path.includes(v));
          return through.length && through[0].len === ds[v] + dt[v] && through.filter((p) => p.len === through[0].len).length === 1;
        });
        if (vias.length) {
          const v = rng.pick(vias);
          const ans = ds[v] + dt[v];
          const through = paths.filter((p) => p.path.includes(v));
          const vals = [bestLen, through[1] && through[1].len, ans + 1, ans - 1, ans + 2, ans + 3].filter((x) => x > 0 && x !== ans);
          const wrong = [...new Set(vals)].slice(0, cfg.opts - 1);
          const items = [ans, ...wrong].map((x, i) => ({ html: numberOption(x), label: String(x), value: x, correct: i === 0 }));
          const { options, answer, values } = finish(rng, items);
          return {
            prompt: `A delivery truck must go from ${S} to ${G} and stop at ${names[v]} on the way. How long is its shortest route?`,
            stem: drawRoadMap(pts, edges, w, names, s, t, v),
            options,
            answer,
            layout: 'row',
            hint: `Find the shortest way from ${S} to ${names[v]}, then from ${names[v]} to ${G}.`,
            explanation: `${routeName(through[0])} is ${sumText(through[0])} = ${ans}. The shortest route without the stop is ${bestLen}, but it misses ${names[v]}.`,
            meta: { ...base.meta, question: 'via', via: v, values },
          };
        }
      }
      // Length question.
      const second = paths.find((p) => p.len > bestLen);
      const vals = [fewest.len, second && second.len, bestLen + 1, bestLen + 2, bestLen - 1, bestLen - 2, bestLen + 3].filter((x) => x && x > 0 && x !== bestLen);
      const wrong = [...new Set(vals)].slice(0, cfg.opts - 1);
      const items = [bestLen, ...wrong].map((x, i) => ({ html: numberOption(x), label: String(x), value: x, correct: i === 0 }));
      const { options, answer, values } = finish(rng, items);
      return {
        prompt: level <= 3 ? `How long is the shortest way from ${S} to ${G}? Add up the numbers on the roads.` : `How long is the shortest route from ${S} to ${G}? The numbers are the lengths of the roads.`,
        stem: drawRoadMap(pts, edges, w, names, s, t),
        options,
        answer,
        layout: 'row',
        hint: level <= 3 ? 'Add the numbers along each way, then pick the smallest total.' : 'Check routes with more roads too: several short roads can add up to less than one long road.',
        explanation: `${routeName(paths[0])} is ${sumText(paths[0])} = ${bestLen}, the shortest.${trapText}`,
        meta: { ...base.meta, question: 'length', values },
      };
    }
  }
  throw new Error('graph route: no puzzle found');
}

/**
 * Shortest route. Level knobs: level 1 is a 4x4 grid with trees (count the steps); levels 2 to 3 mix such
 * grids (5x5) with small road maps (4 to 5 towns, roads 1 to 5 long). From level 4 the fewest-roads route is
 * never the shortest (the trap), maps grow to 10 towns with roads up to 25 long, and some puzzles ask which
 * route is shortest (the shortest route is unique). Levels 4 to 6 still give some bigger grids with a detour
 * trap; levels 9 and 10 add a stop on the way.
 */
function generateRoute(rng, level) {
  const gridChance = [1, 0.5, 0.4, 0.25, 0.2, 0.2, 0, 0, 0, 0][level - 1];
  if (rng.chance(gridChance)) return gridRoutePuzzle(rng, level);
  return graphRoutePuzzle(rng, level);
}

export default withHiddenModels([
  { id: 'mazes', name: 'Mazes', family: 'paths', generate: generateMazes },
  { id: 'robot_programs', name: 'Robot programs', family: 'paths', generate: generateRobot },
  { id: 'shortest_route', name: 'Shortest route', family: 'paths', generate: generateRoute },
]);

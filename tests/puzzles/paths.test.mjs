// Tests for the paths family: each answer is checked by a solver written here, apart from the generator.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import paths from '../../static/posts/puzzles/app/js/families/paths.js';

const byId = Object.fromEntries(paths.map((t) => [t.id, t]));
const DX = [0, 1, 0, -1];
const DY = [-1, 0, 1, 0];

// Maze: breadth-first search over the open sides of each cell.
function mazeReach(open, n, s) {
  const seen = new Set([s]);
  const q = [s];
  while (q.length) {
    const c = q.shift();
    const x = c % n, y = Math.floor(c / n);
    for (let d = 0; d < 4; d++) {
      if (!(open[c] & (1 << d))) continue;
      const nx = x + DX[d], ny = y + DY[d];
      assert.ok(nx >= 0 && ny >= 0 && nx < n && ny < n, 'open side leads off the grid');
      const nc = ny * n + nx;
      assert.ok(open[nc] & (1 << ((d + 2) % 4)), 'passage open on one side only');
      if (!seen.has(nc)) {
        seen.add(nc);
        q.push(nc);
      }
    }
  }
  return seen;
}

function checkMaze(p) {
  const m = p.meta;
  if (m.kind === 'tangled') {
    const right = 'ABCD'[m.fin[m.ask]];
    assert.equal(m.values[p.answer], right);
    assert.notEqual(m.fin[m.ask], m.ask);
    return;
  }
  const reach = mazeReach(m.open, m.n, m.start);
  const reached = m.doors.filter((d) => reach.has(d.cell));
  assert.equal(reached.length, 1, 'exactly one door is reachable');
  assert.equal(m.values[p.answer], reached[0].letter);
}

// Robot: a plain step-by-step simulator.
function simulate(prog, n, start, wallList) {
  const walls = new Set();
  for (const [c, d] of wallList || []) {
    walls.add(`${c}:${d}`);
    walls.add(`${d === 1 ? c + 1 : c + n}:${(d + 2) % 4}`);
  }
  let { x, y, dir } = start;
  const step = (d) => {
    const nx = x + DX[d], ny = y + DY[d];
    if (nx < 0 || ny < 0 || nx >= n || ny >= n || walls.has(`${y * n + x}:${d}`)) return false;
    x = nx;
    y = ny;
    return true;
  };
  let bumps = 0;
  const exec = (list) => {
    for (const c of list) {
      if (c.t === 'go') for (let i = 0; i < c.n; i++) bumps += step(c.d) ? 0 : 1;
      else if (c.t === 'fwd') for (let i = 0; i < c.n; i++) bumps += step(dir) ? 0 : 1;
      else if (c.t === 'left') dir = (dir + 3) % 4;
      else if (c.t === 'right') dir = (dir + 1) % 4;
      else for (let i = 0; i < c.n; i++) exec(c.body);
    }
  };
  exec(prog);
  return { x, y, bumps };
}

function checkRobot(p, level) {
  const m = p.meta;
  if (m.kind === 'robot') {
    const r = simulate(m.prog, m.n, m.start, m.walls);
    if (level <= 8) assert.equal(r.bumps, 0, 'no bumps without walls');
    const end = r.y * m.n + r.x;
    const hits = m.marks.filter((k) => k.cell === end);
    assert.equal(hits.length, 1, 'exactly one letter on the end square');
    assert.equal(m.values[p.answer], hits[0].letter);
    assert.ok(end !== m.start.y * m.n + m.start.x, 'robot moves away from the start');
  } else {
    assert.equal(m.kind, 'robotReverse');
    const hits = m.values.map((prog, i) => {
      const r = simulate(prog, m.n, m.start, m.walls);
      return r.x === m.target.x && r.y === m.target.y ? i : -1;
    }).filter((i) => i >= 0);
    assert.deepEqual(hits, [p.answer], 'only the right program reaches the star');
  }
}

// Shortest route: Dijkstra for road maps, breadth-first search for grids.
function dijkstra(n, edges, w, s) {
  const dist = Array(n).fill(Infinity);
  dist[s] = 0;
  const done = new Set();
  while (done.size < n) {
    let u = -1;
    for (let i = 0; i < n; i++) if (!done.has(i) && (u < 0 || dist[i] < dist[u])) u = i;
    done.add(u);
    edges.forEach(([a, b], k) => {
      if (a === u && dist[u] + w[k] < dist[b]) dist[b] = dist[u] + w[k];
      if (b === u && dist[u] + w[k] < dist[a]) dist[a] = dist[u] + w[k];
    });
  }
  return dist;
}

function routeLength(path, edges, w) {
  let len = 0;
  for (let i = 0; i + 1 < path.length; i++) {
    const k = edges.findIndex(([a, b]) => (a === path[i] && b === path[i + 1]) || (b === path[i] && a === path[i + 1]));
    assert.ok(k >= 0, 'route uses a road that exists');
    len += w[k];
  }
  return len;
}

function checkRoute(p) {
  const m = p.meta;
  if (m.kind === 'gridRoute') {
    const blocked = new Set(m.blocked);
    const dist = new Map([[m.s, 0]]);
    const q = [m.s];
    while (q.length) {
      const c = q.shift();
      const x = c % m.n, y = Math.floor(c / m.n);
      for (let d = 0; d < 4; d++) {
        const nx = x + DX[d], ny = y + DY[d], nc = ny * m.n + nx;
        if (nx < 0 || ny < 0 || nx >= m.n || ny >= m.n || blocked.has(nc) || dist.has(nc)) continue;
        dist.set(nc, dist.get(c) + 1);
        q.push(nc);
      }
    }
    assert.equal(m.values[p.answer], dist.get(m.t));
    assert.equal(m.values.filter((v) => v === dist.get(m.t)).length, 1);
    return;
  }
  const ds = dijkstra(m.n, m.edges, m.w, m.s);
  if (m.question === 'length') {
    assert.equal(m.values[p.answer], ds[m.t]);
  } else if (m.question === 'via') {
    const dv = dijkstra(m.n, m.edges, m.w, m.via);
    assert.equal(m.values[p.answer], ds[m.via] + dv[m.t]);
  } else {
    const lens = m.values.map((path) => {
      assert.equal(path[0], m.s);
      assert.equal(path[path.length - 1], m.t);
      assert.equal(new Set(path).size, path.length, 'route visits each town once');
      return routeLength(path, m.edges, m.w);
    });
    assert.equal(lens[p.answer], ds[m.t], 'the right route has the shortest length');
    lens.forEach((l, i) => i !== p.answer && assert.ok(l > ds[m.t], 'every wrong route is longer'));
  }
  assert.equal(new Set(m.values.map(String)).size, m.values.length);
}

const checks = { mazes: checkMaze, robot_programs: checkRobot, shortest_route: checkRoute };

for (const type of paths) {
  test(`${type.id}: valid and solver-checked at every level`, () => sweep(type, { perLevel: 200, check: checks[type.id] }));
  test(`${type.id}: deterministic`, () => deterministic(type));
  test(`${type.id}: answer position spread`, () => {
    answerSpread(type, 2);
    answerSpread(type, 5);
    answerSpread(type, 10);
  });
  test(`${type.id}: 200 puzzles at level 10 in well under 2 s`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) type.generate(makeRng(900 + i), 10);
    const ms = performance.now() - t0;
    assert.ok(ms < 1500, `${type.id} took ${Math.round(ms)} ms`);
  });
}

test('every type covers its variants', () => {
  const kinds = new Set();
  for (let level = 1; level <= 10; level++) {
    for (let i = 0; i < 60; i++) {
      for (const t of paths) {
        const m = t.generate(makeRng(31 * level + i), level).meta;
        kinds.add(m.kind + (m.question ? `:${m.question}` : ''));
      }
    }
  }
  for (const k of ['maze', 'tangled', 'robot', 'robotReverse', 'gridRoute', 'graph:length', 'graph:route', 'graph:via']) assert.ok(kinds.has(k), `missing ${k}`);
  assert.equal(byId.mazes.family, 'paths');
});

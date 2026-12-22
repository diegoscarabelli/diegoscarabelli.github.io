// Tests for the "Shapes in space" family. Each check re-solves the puzzle from its model (meta) with
// solvers written here, separately from the generator, and proves exactly one option is right.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { sweep, deterministic, answerSpread } from './helpers.mjs';
import { makeRng } from '../../static/posts/puzzles/app/js/core/rng.js';
import shapes from '../../static/posts/puzzles/app/js/families/shapes.js';

const type = (id) => shapes.find((t) => t.id === id);

// ---- small independent geometry ----
const normalize = (cs) => {
  const mx = Math.min(...cs.map((c) => c[0])), my = Math.min(...cs.map((c) => c[1]));
  return cs.map(([x, y, ...r]) => [x - mx, y - my, ...r].join(',')).sort().join(';');
};
const turnCw = (cs) => cs.map(([x, y, ...r]) => [-y, x, ...r]);
const mirrorLR = (cs) => cs.map(([x, y, ...r]) => [-x, y, ...r]);
const mirrorTB = (cs) => cs.map(([x, y, ...r]) => [x, -y, ...r]);
const turnsOf = (cs) => { const out = []; let c = cs; for (let i = 0; i < 4; i++) { out.push(normalize(c)); c = turnCw(c); } return out; };
const isTurnOf = (a, b) => turnsOf(a).includes(normalize(b));
const isTurnOrFlipOf = (a, b) => isTurnOf(a, b) || isTurnOf(mirrorLR(a), b);
const count = (html, tag) => (html.match(new RegExp(`<${tag}[ >]`, 'g')) || []).length;

function exactlyAnswer(p, isRight, what) {
  const right = p.options.map((_, i) => isRight(i));
  assert.equal(right.filter(Boolean).length, 1, `${what}: ${right.filter(Boolean).length} options are right`);
  assert.ok(right[p.answer], `${what}: the marked answer is not the right one`);
}

// ---- cube folding, written separately: walk the net and roll a cube with explicit face names ----
// Cube state: which face is on the bottom, north, east, top, south, west.
const roll = (st, dir) => {
  const { D, N, E, U, S, W } = st;
  if (dir === 'E') return { D: E, E: U, U: W, W: D, N, S };
  if (dir === 'W') return { D: W, W: U, U: E, E: D, N, S };
  if (dir === 'N') return { D: N, N: U, U: S, S: D, E, W };
  return { D: S, S: U, U: N, N: D, E, W };
};
function rollNet(cells) {
  const st0 = { D: 'd', N: 'n', E: 'e', U: 'u', S: 's', W: 'w' };
  const got = new Map([[0, st0]]);
  const q = [0];
  while (q.length) {
    const i = q.shift();
    cells.forEach((c, j) => {
      if (got.has(j)) return;
      const dx = c[0] - cells[i][0], dy = c[1] - cells[i][1];
      const dir = dx === 1 && dy === 0 ? 'E' : dx === -1 && dy === 0 ? 'W' : dx === 0 && dy === 1 ? 'S' : dx === 0 && dy === -1 ? 'N' : null;
      if (dir) { got.set(j, roll(got.get(i), dir)); q.push(j); }
    });
  }
  return cells.map((_, i) => got.get(i));
}
function foldsToBox(cells) {
  const hasC = (x, y) => cells.some((c) => c[0] === x && c[1] === y);
  if (cells.some(([x, y]) => hasC(x + 1, y) && hasC(x, y + 1) && hasC(x + 1, y + 1))) return false;
  return new Set(rollNet(cells).map((s) => s.D)).size === 6;
}

// Vectors for the cube in body coordinates: face letter -> outward normal at the start (cube on cell 0).
const NORMAL = { d: [0, 0, -1], u: [0, 0, 1], n: [0, 1, 0], s: [0, -1, 0], e: [1, 0, 0], w: [-1, 0, 0] };
const LETTER = Object.fromEntries(Object.entries(NORMAL).map(([k, v]) => [v.join(), k]));
const PTR = { arrow: [0, -1], dot: [-1, -1], stripe: [0, -1] };
const turnP = ([x, y], k) => { let p = [x, y]; for (let i = 0; i < k; i++) p = [-p[1], p[0]]; return p; };
const neg = (v) => v.map((a) => -a);
const lin = (a, A, b, B) => [0, 1, 2].map((i) => a * A[i] + b * B[i]);
/**
 * For each net cell: the cube face it lands on and the world direction of its picture's right and
 * down axes, as cube-body vectors. When the cube stands on a cell, that cell's "right" is east and
 * "down" is south, expressed in the body frame of the cube at that moment.
 */
function netFrames(cells) {
  const states = rollNet(cells);
  return states.map((st) => {
    const east = NORMAL[st.E], south = NORMAL[st.S];
    return { face: st.D, A: east, B: south };
  });
}
/** All 24 turns of a cube as functions on vectors. */
const CUBE_TURNS = (() => {
  const mats = [];
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  for (const p of perms) for (const sx of [1, -1]) for (const sy of [1, -1]) for (const sz of [1, -1]) {
    const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    M[0][p[0]] = sx; M[1][p[1]] = sy; M[2][p[2]] = sz;
    const det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
    if (det === 1) mats.push(M);
  }
  return mats;
})();
const app = (M, v) => M.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
const SLOT_N = [[0, 0, 1], [0, -1, 0], [1, 0, 0]];
function viewDescriptor(slots, faces) {
  return slots.map(({ face, A, B }) => {
    const f = faces[face];
    if (!f.mark) return `${face}`;
    const p = turnP(PTR[f.mark], f.dir);
    return `${face}:${lin(p[0], A, p[1], B).join()}`;
  }).join('|');
}
function possibleViews(cells, faces) {
  const fr = netFrames(cells);
  const out = new Set();
  for (const M of CUBE_TURNS) {
    const slots = SLOT_N.map((n) => {
      const i = fr.findIndex((f) => app(M, NORMAL[f.face]).join() === n.join());
      return { face: i, A: app(M, fr[i].A), B: app(M, fr[i].B) };
    });
    out.add(viewDescriptor(slots, faces));
  }
  return out;
}

// ---- shadows: brute-force turn search ----
const SYMS = { circle: 0, square: 4, triangle: 3, pentagon: 5, hexagon: 6, star: 5, heart: 1 };
function shadowMatch(A, B, turns) {
  if (A.length !== B.length) return false;
  const cen = (P) => [P.reduce((s, p) => s + p.x, 0) / P.length, P.reduce((s, p) => s + p.y, 0) / P.length];
  const [ax, ay] = cen(A), [bx, by] = cen(B);
  const angles = turns ? Array.from({ length: 180 }, (_, i) => i * 2) : [0];
  for (const deg of angles) {
    const t = (deg * Math.PI) / 180;
    const used = new Set();
    const ok = A.every((a) => {
      const x = (a.x - ax) * Math.cos(t) - (a.y - ay) * Math.sin(t), y = (a.x - ax) * Math.sin(t) + (a.y - ay) * Math.cos(t);
      const j = B.findIndex((b, i) => {
        if (used.has(i) || b.k !== a.k || b.r !== a.r) return false;
        if (Math.hypot(b.x - bx - x, b.y - by - y) > 2.5) return false;
        const per = SYMS[a.k] ? 360 / SYMS[a.k] : 0;
        if (!per) return true;
        const d = ((((b.rot - a.rot - deg) % per) + per) % per);
        return Math.min(d, per - d) <= 5;
      });
      if (j < 0) return false;
      used.add(j);
      return true;
    });
    if (ok) return true;
  }
  return false;
}

// ---- two pieces: brute-force tiling ----
function tiles(target, P, Q, flips) {
  const T = new Set(target.map((c) => `${c[0]},${c[1]}`));
  const orientations = (cs) => { const o = turnsOf(cs.map((c) => c.slice(0, 2))); return flips ? [...o, ...turnsOf(mirrorLR(cs.map((c) => c.slice(0, 2))))] : o; };
  const qs = new Set(orientations(Q));
  for (const key of new Set(orientations(P))) {
    const cells = key.split(';').map((s) => s.split(',').map(Number));
    for (const [tx, ty] of target) {
      const placed = cells.map(([x, y]) => `${x + tx - cells[0][0]},${y + ty - cells[0][1]}`);
      if (!placed.every((c) => T.has(c))) continue;
      const rest = target.filter(([x, y]) => !placed.includes(`${x},${y}`));
      if (rest.length && qs.has(normalize(rest))) return true;
    }
  }
  return false;
}
const pieceSig = (p) => `${p.k === 'tridown' ? 'tri' : p.k}:${p.k === 'rect' || p.k === 'circle' ? [p.w, p.h].sort((a, b) => a - b).join('x') : `${p.w}x${p.h}`}`;

// ---- checks per type ----
const CHECKS = {
  turned_shapes(p) {
    const stem = p.meta.stem;
    exactlyAnswer(p, (i) => isTurnOf(stem, p.meta.options[i].cells), 'turned');
    p.options.forEach((o, i) => assert.equal(count(o.html, 'rect'), p.meta.options[i].cells.length));
  },
  mirror_images(p) {
    const { stem, axis, turn } = p.meta;
    let want = axis === 'v' ? mirrorLR(stem) : mirrorTB(stem);
    for (let i = 0; i < turn; i++) want = turnCw(want);
    exactlyAnswer(p, (i) => normalize(p.meta.options[i].cells) === normalize(want), 'mirror');
  },
  paper_folding(p) {
    const refl = { V: ([x, y]) => [5 - x, y], H: ([x, y]) => [x, 5 - y], D: ([x, y]) => [y, x], A: ([x, y]) => [5 - y, 5 - x] };
    let hs = p.meta.holes.map((h) => h.join());
    for (const f of [...p.meta.folds].reverse()) hs = [...new Set([...hs, ...hs.map((h) => refl[f.axis](h.split(',').map(Number)).join())])];
    const want = hs.sort().join(';');
    exactlyAnswer(p, (i) => p.meta.options[i].holes.map((h) => h.join()).sort().join(';') === want, 'paper');
    p.options.forEach((o, i) => assert.equal(count(o.html, 'circle'), p.meta.options[i].holes.length));
  },
  cube_nets(p) {
    if (p.meta.mode === 'net') {
      exactlyAnswer(p, (i) => foldsToBox(p.meta.options[i].cells), 'net');
      return;
    }
    const ok = possibleViews(p.meta.net, p.meta.faces);
    exactlyAnswer(p, (i) => ok.has(viewDescriptor(p.meta.options[i].view, p.meta.faces)), 'cube view');
  },
  shadows(p) {
    exactlyAnswer(p, (i) => shadowMatch(p.meta.object, p.meta.options[i].parts, p.meta.turns), 'shadow');
  },
  two_pieces(p) {
    const m = p.meta;
    if (m.mode === 'picture') {
      const want = m.target.map(pieceSig).sort().join('+');
      exactlyAnswer(p, (i) => m.options[i].pair.map(pieceSig).sort().join('+') === want, 'picture');
    } else if (m.mode === 'gap') {
      // The right piece fits the gap by turning; a wrong piece must not fit even flipped over.
      p.options.forEach((_, i) => {
        const cells = m.options[i].cells.map((c) => c.slice(0, 2));
        if (i === p.answer) assert.ok(isTurnOf(m.gap, cells), 'gap piece does not fit');
        else assert.ok(!isTurnOrFlipOf(m.gap, cells), 'a wrong piece fits the gap');
      });
    } else {
      p.options.forEach((_, i) => {
        const [a, b] = m.options[i].pair;
        if (i === p.answer) assert.ok(tiles(m.target, a, b, false), 'answer pair does not make the shape');
        else assert.ok(!tiles(m.target, a, b, true) && !tiles(m.target, b, a, true), 'a wrong pair makes the shape');
      });
    }
  },
};

const PER_LEVEL = { shadows: 60 };

for (const t of shapes) {
  test(`${t.id}: every level gives valid puzzles with exactly one right answer`, () => {
    sweep(t, { perLevel: PER_LEVEL[t.id] || 200, check: CHECKS[t.id] });
  });
  test(`${t.id}: deterministic`, () => deterministic(t));
  test(`${t.id}: answer position varies`, () => answerSpread(t));
  test(`${t.id}: fast enough (200 puzzles at level 10)`, () => {
    const t0 = performance.now();
    for (let i = 0; i < 200; i++) t.generate(makeRng(9000 + i), 10);
    assert.ok(performance.now() - t0 < 1000, `${t.id} took ${Math.round(performance.now() - t0)} ms`);
  });
  test(`${t.id}: options count grows with level`, () => {
    const n = (lv) => t.generate(makeRng(5), lv).options.length;
    assert.ok(n(1) <= n(10));
  });
}

test('cube_nets: exactly 11 of the 35 hexominoes fold into a box', () => {
  // Enumerate hexominoes here, independently of the generator.
  let shapesN = new Set(['0,0']);
  for (let n = 2; n <= 6; n++) {
    const next = new Set();
    for (const key of shapesN) {
      const cs = key.split(';').map((s) => s.split(',').map(Number));
      for (const [x, y] of cs) for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        if (cs.some((c) => c[0] === x + dx && c[1] === y + dy)) continue;
        const grown = [...cs, [x + dx, y + dy]];
        const keys = [...turnsOf(grown), ...turnsOf(mirrorLR(grown))].sort();
        next.add(keys[0]);
      }
    }
    shapesN = next;
  }
  assert.equal(shapesN.size, 35);
  const nets = [...shapesN].filter((k) => foldsToBox(k.split(';').map((s) => s.split(',').map(Number))));
  assert.equal(nets.length, 11);
});

test('cube_nets: a level 4 net shows all six colors once', () => {
  const p = type('cube_nets').generate(makeRng(3), 4);
  assert.equal(new Set(p.meta.faces.map((f) => f.color)).size, 6);
});

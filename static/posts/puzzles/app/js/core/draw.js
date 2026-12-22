// SVG drawing helpers shared by all puzzle generators.
// Colors are CSS variables defined in css/app.css, so every drawing follows the light or dark theme.

/** Named fill colors for puzzle pieces. Use these names, never raw hex, so dark mode works. */
export const COLORS = ['red', 'blue', 'yellow', 'green', 'purple', 'orange'];
/** Plain-word names for COLORS, for prompts and explanations. */
export const COLOR_NAMES = { red: 'red', blue: 'blue', yellow: 'yellow', green: 'green', purple: 'purple', orange: 'orange' };
/** CSS value for a named color. */
export const col = (name) => `var(--pz-${name})`;
/** Ink (outlines, lines, text) and other theme colors. */
export const INK = 'var(--pz-ink)';
export const SUB = 'var(--pz-sub)';
export const PAPER = 'var(--pz-paper)';
export const PAPER_LINE = 'var(--pz-paper-line)';
export const HOLE = 'var(--pz-hole)';
export const CELL = 'var(--pz-cell)';
export const LINE = 'var(--pz-line)';
export const ACCENT = 'var(--pz-accent)';

/** A count with its noun: plural(1, 'dot') is "1 dot", plural(3, 'dot') is "3 dots". */
export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** Escape text for use inside SVG or HTML. */
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const r1 = (n) => Math.round(n * 10) / 10;

/**
 * Wrap content in an <svg>. `label` describes the picture for screen readers; omit it for decoration.
 * The viewBox is fixed and the drawing scales to its container (CSS sets width).
 */
export function svg(w, h, content, label) {
  const a11y = label ? `role="img" aria-label="${esc(label)}"` : 'aria-hidden="true"';
  return `<svg viewBox="0 0 ${r1(w)} ${r1(h)}" width="${r1(w)}" height="${r1(h)}" ${a11y}>${content}</svg>`;
}

/**
 * Style attributes for a filled shape. fill:
 * 'solid' (the color), 'outline' (hollow, a stroke in the color's readable line shade),
 * 'pale' (the "light" fill: the color mixed toward white in both themes),
 * 'glass' (the color, see-through, for shapes that overlap; never named to the player).
 */
export function paint(color, fill = 'solid', sw = 2) {
  const c = col(color);
  if (fill === 'outline') return `fill="none" stroke="var(--pz-${color}-line)" stroke-width="${sw + 1.5}"`;
  if (fill === 'pale') return `fill="var(--pz-${color}-pale)" stroke="${INK}" stroke-width="${sw}"`;
  if (fill === 'glass') return `fill="${c}" fill-opacity="0.55" stroke="${INK}" stroke-width="${sw}"`;
  return `fill="${c}" stroke="${INK}" stroke-width="${sw}"`;
}

/** Points of a regular polygon with n corners, first corner at the top, turned by `rot` degrees. */
export function regPoints(n, cx, cy, r, rot = 0) {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = ((-90 + rot + (360 * i) / n) * Math.PI) / 180;
    pts.push(`${r1(cx + r * Math.cos(a))},${r1(cy + r * Math.sin(a))}`);
  }
  return pts.join(' ');
}

/** Points of a star with n tips. */
export function starPoints(n, cx, cy, r, inner = 0.45, rot = 0) {
  const pts = [];
  for (let i = 0; i < 2 * n; i++) {
    const rr = i % 2 ? r * inner : r;
    const a = ((-90 + rot + (180 * i) / n) * Math.PI) / 180;
    pts.push(`${r1(cx + rr * Math.cos(a))},${r1(cy + rr * Math.sin(a))}`);
  }
  return pts.join(' ');
}

/** Shape kinds every family can use. */
export const SHAPES = ['circle', 'square', 'triangle', 'star', 'heart', 'diamond', 'pentagon', 'hexagon'];
/** Plain-word names for SHAPES. */
export const SHAPE_NAMES = { circle: 'circle', square: 'square', triangle: 'triangle', star: 'star', heart: 'heart', diamond: 'diamond', pentagon: 'pentagon', hexagon: 'hexagon' };

/**
 * One shape centered at (cx, cy) with radius r.
 * opts: { color, fill: 'solid'|'outline'|'pale'|'glass', rot (degrees), sw (stroke width) }.
 */
export function shape(kind, cx, cy, r, opts = {}) {
  const { color = 'blue', fill = 'solid', rot = 0, sw = 2 } = opts;
  const p = paint(color, fill, sw);
  const tf = rot ? ` transform="rotate(${r1(rot)} ${r1(cx)} ${r1(cy)})"` : '';
  switch (kind) {
    case 'circle':
      return `<circle cx="${r1(cx)}" cy="${r1(cy)}" r="${r1(r)}" ${p}/>`;
    case 'square':
      return `<rect x="${r1(cx - r * 0.85)}" y="${r1(cy - r * 0.85)}" width="${r1(r * 1.7)}" height="${r1(r * 1.7)}" rx="${r1(r * 0.08)}" ${p}${tf}/>`;
    case 'triangle':
      return `<polygon points="${regPoints(3, cx, cy + r * 0.15, r * 1.1, rot)}" ${p}/>`;
    case 'diamond':
      return `<polygon points="${regPoints(4, cx, cy, r, rot)}" ${p}/>`;
    case 'pentagon':
      return `<polygon points="${regPoints(5, cx, cy, r, rot)}" ${p}/>`;
    case 'hexagon':
      return `<polygon points="${regPoints(6, cx, cy, r, rot + 30)}" ${p}/>`;
    case 'star':
      return `<polygon points="${starPoints(5, cx, cy, r * 1.1, 0.45, rot)}" ${p}/>`;
    case 'heart': {
      const s = r / 10;
      const d = `M${r1(cx)} ${r1(cy + 8 * s)} C${r1(cx - 14 * s)} ${r1(cy - 2 * s)} ${r1(cx - 8 * s)} ${r1(cy - 12 * s)} ${r1(cx)} ${r1(cy - 5 * s)} C${r1(cx + 8 * s)} ${r1(cy - 12 * s)} ${r1(cx + 14 * s)} ${r1(cy - 2 * s)} ${r1(cx)} ${r1(cy + 8 * s)}Z`;
      return `<path d="${d}" ${p}${tf}/>`;
    }
    default:
      throw new Error(`unknown shape ${kind}`);
  }
}

/** Text centered at (x, y). */
export function text(x, y, s, opts = {}) {
  const { size = 20, weight = 700, color = INK, anchor = 'middle' } = opts;
  return `<text x="${r1(x)}" y="${r1(y)}" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}" dominant-baseline="central" font-family="inherit">${esc(s)}</text>`;
}

/** A straight line. */
export function line(x1, y1, x2, y2, opts = {}) {
  const { color = INK, sw = 2, dash = '' } = opts;
  return `<line x1="${r1(x1)}" y1="${r1(y1)}" x2="${r1(x2)}" y2="${r1(y2)}" stroke="${color}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ''} stroke-linecap="round"/>`;
}

/** A rectangle; opts.fill is a CSS value (default none). */
export function rect(x, y, w, h, opts = {}) {
  const { fill = 'none', stroke = INK, sw = 2, rx = 0, dash = '' } = opts;
  return `<rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(h)}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`;
}

/** An arrow from (x1, y1) to (x2, y2) with a filled head. */
export function arrow(x1, y1, x2, y2, opts = {}) {
  const { color = INK, sw = 2.5, head = 9 } = opts;
  const a = Math.atan2(y2 - y1, x2 - x1);
  const bx = x2 - head * Math.cos(a), by = y2 - head * Math.sin(a);
  const l = `${r1(bx + (head / 2) * Math.sin(a))},${r1(by - (head / 2) * Math.cos(a))}`;
  const r = `${r1(bx - (head / 2) * Math.sin(a))},${r1(by + (head / 2) * Math.cos(a))}`;
  return line(x1, y1, bx, by, { color, sw }) + `<polygon points="${r1(x2)},${r1(y2)} ${l} ${r}" fill="${color}"/>`;
}

/** Cells of a polyomino ([[x, y], ...]) drawn as squares of size s at offset (ox, oy). */
export function cells(list, ox, oy, s, color = 'blue', sw = 2) {
  return list.map(([x, y]) => `<rect x="${r1(ox + x * s)}" y="${r1(oy + y * s)}" width="${r1(s)}" height="${r1(s)}" fill="${col(color)}" stroke="${INK}" stroke-width="${sw}"/>`).join('');
}

/** A big "?" box used for the missing piece in a stem. */
export function questionBox(x, y, w, h) {
  return rect(x, y, w, h, { stroke: SUB, sw: 2, rx: 8, dash: '6 5' }) + text(x + w / 2, y + h / 2, '?', { size: Math.min(w, h) * 0.5, color: SUB });
}

/** HTML for a number shown as an answer option. */
export const numberOption = (n) => `<span class="pz-num">${esc(n)}</span>`;
/** HTML for a short word shown as an answer option. */
export const wordOption = (s) => `<span class="pz-word">${esc(s)}</span>`;

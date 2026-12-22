// Saved settings and score in this browser only (localStorage). Every access is guarded:
// private browsing or blocked storage must never break the app.

const KEY = 'nsl-puzzles-v1';

// types: 'all' (every type, including types added later) or an array of type ids. Old saves had a single
// `type` string ('mix', 'family:<id>' or a type id); loadSettings turns it into the new shape, and the app expands
// 'family:<id>' entries and drops ids it does not know (see resolveTypes in js/app.js).
export const ALL_TYPES = 'all';
export const DEFAULT_SETTINGS = { types: ALL_TYPES, level: 3, mode: 'free' };
const ZERO_TOTALS = { right: 0, wrong: 0, skipped: 0, firstTry: 0, played: 0 };

function read() {
  try {
    const raw = window.localStorage.getItem(KEY);
    const data = raw ? JSON.parse(raw) : null;
    return data && typeof data === 'object' ? data : {};
  } catch {
    return {};
  }
}

function write(data) {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(data));
  } catch {
    /* storage full or blocked: keep playing without saving */
  }
}

/** The last settings, with bad or missing values replaced by defaults. */
export function loadSettings() {
  const s = read().settings || {};
  const level = Number.isInteger(s.level) && s.level >= 1 && s.level <= 10 ? s.level : DEFAULT_SETTINGS.level;
  const mode = s.mode === 'set' ? 'set' : 'free';
  return { types: savedTypes(s), level, mode };
}

/** The saved type selection: 'all' or a list of ids (unknown ids are dropped later by the app). */
function savedTypes(s) {
  if (Array.isArray(s.types)) {
    const ids = s.types.filter((x) => typeof x === 'string' && x);
    return ids.length ? ids : ALL_TYPES;
  }
  if (s.types === ALL_TYPES) return ALL_TYPES;
  // Older saves: one type, one family ('family:<id>') or the mix.
  if (typeof s.type === 'string' && s.type && s.type !== 'mix') return [s.type];
  return ALL_TYPES;
}

export function saveSettings(settings) {
  const data = read();
  const types = Array.isArray(settings.types) ? [...settings.types] : ALL_TYPES;
  data.settings = { types, level: settings.level, mode: settings.mode };
  write(data);
}

/** Saved totals over all sessions in this browser. */
export function loadTotals() {
  const t = read().totals || {};
  const out = { ...ZERO_TOTALS };
  for (const k of Object.keys(out)) if (Number.isInteger(t[k]) && t[k] >= 0) out[k] = t[k];
  return out;
}

/** Add one finished puzzle to the saved totals. result: 'right' | 'wrong' | 'skipped'. */
export function addResult(result, firstTry) {
  const data = read();
  const t = loadTotals();
  t[result] += 1;
  t.played += 1;
  if (result === 'right' && firstTry) t.firstTry += 1;
  data.totals = t;
  write(data);
}

export function resetTotals() {
  const data = read();
  data.totals = { ...ZERO_TOTALS };
  write(data);
}

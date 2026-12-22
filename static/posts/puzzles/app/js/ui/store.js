// Saved settings and score in this browser only (localStorage). Every access is guarded:
// private browsing or blocked storage must never break the app.

const KEY = 'nsl-puzzles-v1';

export const DEFAULT_SETTINGS = { type: 'mix', level: 3, mode: 'free' };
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
  const type = typeof s.type === 'string' && s.type ? s.type : DEFAULT_SETTINGS.type;
  return { type, level, mode };
}

export function saveSettings(settings) {
  const data = read();
  data.settings = { type: settings.type, level: settings.level, mode: settings.mode };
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

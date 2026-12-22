// Puzzles app shell: start screen, one puzzle at a time, check flow, and summary.
// No accounts and no server: settings and the score stay in this browser (see js/ui/store.js).
import { makeRng, randomSeed } from './core/rng.js';
import { problems } from './core/validate.js';
import { plural } from './core/draw.js';
import { initTheme } from './ui/theme.js';
import { icons, illustration } from './ui/icons.js';
import * as store from './ui/store.js';

const SET_SIZE = 10;
const LETTERS = 'ABCDEF';
const MIX = 'mix';
const FAMILY_PREFIX = 'family:';
const EMBEDDED = window.self !== window.top;

const root = document.getElementById('app');
const announcer = document.getElementById('announcer');
const pick = makeRng(randomSeed()); // only for choosing the next type; each puzzle has its own seed

let FAMILIES = [];
let TYPES = [];
let ageBand = (level) => `level ${level}`;

const state = {
  screen: 'start',
  settings: store.loadSettings(),
  session: null,
  current: null,
  lastTypeId: null,
};

// ---------- Helpers ----------

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const triesFor = (level) => (level <= 3 ? 3 : 2);
/** Tries for one puzzle: always fewer than its options, so a player can never reach the answer by elimination. */
const allowedTries = (level, nOptions) => Math.max(1, Math.min(triesFor(level), nOptions - 1));

function announce(msg) {
  announcer.textContent = '';
  window.setTimeout(() => (announcer.textContent = msg), 30);
}

/** Types a selection draws from: the mix, one family, or one type. */
function poolFor(sel) {
  if (sel.startsWith(FAMILY_PREFIX)) {
    const fam = FAMILIES.find((f) => f.id === sel.slice(FAMILY_PREFIX.length));
    return fam ? fam.types : [];
  }
  if (sel !== MIX) {
    const t = TYPES.find((x) => x.id === sel);
    return t ? [t] : [];
  }
  return TYPES;
}

function selectionLabel(sel) {
  if (sel.startsWith(FAMILY_PREFIX)) {
    const fam = FAMILIES.find((f) => f.id === sel.slice(FAMILY_PREFIX.length));
    return fam ? `All ${fam.name.charAt(0).toLowerCase()}${fam.name.slice(1)}` : 'Mix of all types';
  }
  if (sel !== MIX) {
    const t = TYPES.find((x) => x.id === sel);
    if (t) return t.name;
  }
  return 'Mix of all types';
}

/** Replace a saved selection that no longer exists (a type renamed or removed) with the mix. */
function validSelection(sel) {
  return sel !== MIX && poolFor(sel).length === 0 ? MIX : sel;
}

function saveSettings() {
  store.saveSettings(state.settings);
}

// ---------- Puzzle generation ----------

/**
 * Make one puzzle for the selection and level. Never throws: a type that fails is logged with its seed
 * (so it can be reproduced) and another type or seed is tried.
 */
function makePuzzle(sel, level) {
  const pool = poolFor(sel);
  if (!pool.length) return null;
  const failed = new Set();
  for (let attempt = 0; attempt < 12; attempt++) {
    let candidates = pool.filter((t) => !failed.has(t.id));
    if (!candidates.length) candidates = pool;
    if (candidates.length > 1) {
      const fresh = candidates.filter((t) => t.id !== state.lastTypeId);
      if (fresh.length) candidates = fresh;
    }
    const type = pick.pick(candidates);
    const seed = randomSeed();
    try {
      const puzzle = type.generate(makeRng(seed), level);
      const bad = problems(puzzle);
      if (bad.length) throw new Error(bad.join('; '));
      state.lastTypeId = type.id;
      return { type, seed, level, puzzle };
    } catch (err) {
      console.error(`[puzzles] ${type.id} failed at level ${level}, seed ${seed}:`, err);
      failed.add(type.id);
    }
  }
  return null;
}

// ---------- Session ----------

function newSession() {
  state.session = {
    mode: state.settings.mode,
    right: 0,
    wrong: 0,
    skipped: 0,
    firstTry: 0,
    results: [],
    levels: new Set(),
    selections: new Set(),
  };
}

const played = (s) => s.right + s.wrong + s.skipped;

/** Count a finished puzzle in the session and the saved totals. */
function record(result) {
  const s = state.session;
  const c = state.current;
  const firstTry = result === 'right' && c.wrong.size === 0;
  if (result === 'right') s.right += 1;
  else if (result === 'wrong') s.wrong += 1;
  else s.skipped += 1;
  if (firstTry) s.firstTry += 1;
  s.results.push(result);
  s.levels.add(c.level);
  s.selections.add(c.selection);
  store.addResult(result, firstTry);
  updateHeader();
}

const setFinished = () => state.session.mode === 'set' && state.session.results.length >= SET_SIZE;

// ---------- Rendering: start ----------

function typeSelectHtml(id, sel) {
  const opt = (value, label) => `<option value="${esc(value)}"${value === sel ? ' selected' : ''}>${esc(label)}</option>`;
  let html = `<div class="select-wrap"><select class="select" id="${id}" data-setting="type">`;
  html += opt(MIX, 'Mix of all types');
  for (const fam of FAMILIES) {
    if (!fam.types.length) continue;
    html += `<optgroup label="${esc(fam.name)}">`;
    if (fam.types.length > 1) html += opt(FAMILY_PREFIX + fam.id, selectionLabel(FAMILY_PREFIX + fam.id));
    for (const t of fam.types) html += opt(t.id, t.name);
    html += '</optgroup>';
  }
  return `${html}</select>${icons.chevron()}</div>`;
}

function rangeHtml(id, level, describedBy) {
  const fill = ((level - 1) / 9) * 100;
  return `<input class="range" type="range" id="${id}" min="1" max="10" step="1" value="${level}" data-setting="level" style="--fill:${fill}%" aria-valuetext="Level ${level}, ${esc(ageBand(level))}"${describedBy ? ` aria-describedby="${describedBy}"` : ''}>`;
}

const MODE_NOTES = {
  free: 'Keep going as long as you like. Change the type or level at any time.',
  set: 'Ten puzzles at one type and level. Exit to change them.',
};

function renderStart() {
  state.screen = 'start';
  const s = state.settings;
  const empty = TYPES.length === 0;
  root.classList.remove('wide');
  root.innerHTML = `
<section class="screen start" aria-labelledby="title">
  <a class="brand" href="https://www.nospoonlabs.com" target="_top">No Spoon Labs</a>
  <h1 class="title" id="title">Puzzles</h1>
  <p class="intro">Logic puzzles from age 4 to adult. Pick a type and a level, then play.</p>
  ${illustration}
  ${
    empty
      ? `<div class="empty" role="status"><h2>Puzzles are on their way</h2><p>There are no puzzle types here yet. Please come back soon.</p></div>`
      : `<div class="form">
    <div><label class="label" for="start-type">Puzzle type</label>${typeSelectHtml('start-type', s.type)}</div>
    <div>
      <div class="level-head"><label class="label" for="start-level">Level</label><span class="level-value" id="start-level-value">${s.level} · ${esc(ageBand(s.level))}</span></div>
      ${rangeHtml('start-level', s.level, 'start-level-value')}
      <div class="ticks" aria-hidden="true">${Array.from({ length: 10 }, (_, i) => `<span>${i + 1}</span>`).join('')}</div>
    </div>
    <fieldset class="mode-field" style="border:0;margin:0;padding:0">
      <legend class="label">Mode</legend>
      <div class="segmented">
        <label><input type="radio" name="mode" value="free" data-setting="mode"${s.mode === 'free' ? ' checked' : ''}><span>Free play</span></label>
        <label><input type="radio" name="mode" value="set" data-setting="mode"${s.mode === 'set' ? ' checked' : ''}><span>Set of 10</span></label>
      </div>
      <p class="note" id="mode-note">${MODE_NOTES[s.mode]}</p>
    </fieldset>
  </div>`
  }
  <div class="dock">
    <p class="privacy">${icons.lock(15)}<span>No account. Your score stays in this browser only.</span></p>
    <button class="btn btn-primary btn-block" type="button" data-action="start"${empty ? ' disabled' : ''}>Start</button>
  </div>
</section>`;
}

// ---------- Rendering: puzzle ----------

function tallyHtml() {
  const s = state.session;
  return `<ul class="tally" aria-label="Score this session">
  <li class="t-right" aria-label="${s.right} right">${icons.check(18)}<span aria-hidden="true">${s.right}</span></li>
  <li class="t-wrong" aria-label="${s.wrong} wrong">${icons.cross(18)}<span aria-hidden="true">${s.wrong}</span></li>
  <li class="t-skip" aria-label="${s.skipped} skipped">${icons.skip(18)}<span aria-hidden="true">${s.skipped}</span></li>
</ul>`;
}

function lockedHtml() {
  const s = state.session;
  const done = s.results.length;
  const n = state.current && !state.current.done ? done + 1 : Math.max(done, 1);
  const segs = Array.from({ length: SET_SIZE }, (_, i) => {
    const r = s.results[i];
    const now = i === done && state.current && !state.current.done;
    const cls = r ? `p-${r}` : now ? 'p-now' : '';
    return `<li class="${cls}"></li>`;
  }).join('');
  const st = state.settings;
  return `<div class="locked-head"><span>Puzzle ${Math.min(n, SET_SIZE)} of ${SET_SIZE}</span></div>
  <ol class="progress" aria-label="${done} of ${SET_SIZE} done: ${s.right} right, ${s.wrong} wrong, ${s.skipped} skipped">${segs}</ol>
  <div class="locked-line">${icons.lock(15)}<span>Set of 10 · Level ${st.level} · ${esc(selectionLabel(st.type))}. Exit to change.</span></div>`;
}

function settingsBarHtml() {
  const s = state.settings;
  return `<div class="settings-bar">
  <div><label class="visually-hidden" for="bar-type">Puzzle type</label>${typeSelectHtml('bar-type', s.type)}</div>
  <div>
    <div class="level-head"><label for="bar-level">Level</label><b id="bar-level-value">${s.level}</b></div>
    ${rangeHtml('bar-level', s.level)}
  </div>
</div>`;
}

function renderPuzzleScreen() {
  state.screen = 'puzzle';
  root.classList.add('wide');
  const isSet = state.session.mode === 'set';
  root.innerHTML = `
<section class="screen puzzle" aria-label="Puzzle">
  <div class="topbar">
    <button class="exit" type="button" data-action="exit">${icons.close()}Exit</button>
    <div id="tally">${tallyHtml()}</div>
  </div>
  ${isSet ? `<div class="locked" id="locked">${lockedHtml()}</div>` : settingsBarHtml()}
  <div id="question" class="question"></div>
</section>`;
}

function updateHeader() {
  const tally = document.getElementById('tally');
  if (tally) tally.innerHTML = tallyHtml();
  const locked = document.getElementById('locked');
  if (locked) locked.innerHTML = lockedHtml();
}

function layoutFor(p) {
  if (p.layout === 'grid' || p.layout === 'row' || p.layout === 'list') return p.layout;
  const first = p.options[0].html;
  if (first.trim().startsWith('<svg')) return 'grid';
  if (first.includes('pz-num')) return 'row';
  return 'list';
}

function renderQuestion() {
  const q = document.getElementById('question');
  const c = state.current;
  if (!c) {
    q.innerHTML = `<div class="empty" role="status"><h2>No puzzle this time</h2><p>Something went wrong making this puzzle. Try another type or level.</p></div>
    <div class="dock"><div class="actions"><button class="btn btn-primary" type="button" data-action="retry">Try again</button></div></div>`;
    return;
  }
  const p = c.puzzle;
  const layout = layoutFor(p);
  const many = p.options.length >= 5 ? ' many' : '';
  const opts = p.options
    .map(
      (o, i) => `<button type="button" class="option" data-option="${i}" aria-pressed="false" aria-label="${esc(o.label ? `${LETTERS[i]}: ${o.label}` : `Answer ${LETTERS[i]}`)}">
      <span class="letter" aria-hidden="true">${LETTERS[i]}</span><span class="art">${o.html}</span><span class="badge" hidden></span></button>`,
    )
    .join('');
  q.innerHTML = `
  <div class="qhead">
    <div class="qtype">${esc(c.type.name)}</div>
    <h2 class="prompt" id="prompt" tabindex="-1">${esc(p.prompt)}</h2>
  </div>
  <div class="puzzle-body${p.stem && layout === 'grid' ? ' side' : ''}">
    ${p.stem ? `<div class="stem">${p.stem}</div>` : ''}
    <div class="options ${layout}${many}" role="group" aria-labelledby="prompt">${opts}</div>
  </div>
  <div class="dock" id="dock"></div>`;
  renderDock();
}

/** Show each option's state: selected, wrong (dimmed, locked) or right. */
function updateOptions() {
  const c = state.current;
  document.querySelectorAll('.option').forEach((el) => {
    const i = Number(el.dataset.option);
    const isWrong = c.wrong.has(i);
    const isRight = c.done && i === c.puzzle.answer;
    el.classList.toggle('is-wrong', isWrong);
    el.classList.toggle('is-right', isRight);
    el.setAttribute('aria-pressed', String(c.selected === i && !isWrong && !isRight));
    el.disabled = c.done || isWrong;
    const badge = el.querySelector('.badge');
    badge.hidden = !(isWrong || isRight);
    badge.innerHTML = isRight ? icons.check(16) : isWrong ? icons.cross(16) : '';
    const base = el.getAttribute('aria-label').replace(/, (right answer|wrong)$/, '');
    el.setAttribute('aria-label', isRight ? `${base}, right answer` : isWrong ? `${base}, wrong` : base);
  });
}

function sheetHtml(kind, title, body, button, action) {
  const icon = kind === 'good' ? icons.check(20) : kind === 'bad' ? icons.cross(20) : icons.bulb(20);
  return `<div class="sheet ${kind}" role="region" aria-labelledby="sheet-title">
  <div class="sheet-head"><span class="sheet-icon">${icon}</span><h3 class="sheet-title" id="sheet-title">${esc(title)}</h3></div>
  ${body ? `<p>${esc(body)}</p>` : ''}
  <button class="btn btn-primary btn-block" type="button" data-action="${action}">${esc(button)}</button>
</div>`;
}

function renderDock() {
  const dock = document.getElementById('dock');
  const c = state.current;
  const p = c.puzzle;
  const nextLabel = state.session.mode === 'set' && state.session.results.length >= SET_SIZE ? 'See results' : 'Next puzzle';
  let html = '';
  switch (c.sheet) {
    case 'right':
      html = sheetHtml('good', 'Yes, that is it!', p.explanation, nextLabel, 'next');
      break;
    case 'reveal':
      html = sheetHtml('bad', `Good try! The answer is ${LETTERS[p.answer]}.`, p.explanation, nextLabel, 'next');
      break;
    case 'wrong':
      html = sheetHtml('bad', 'Not quite. Try again!', `Hint: ${p.hint} ${plural(c.triesLeft, 'try', 'tries')} left.`, 'Try again', 'close');
      break;
    case 'hint':
      html = sheetHtml('info', 'Hint', p.hint, 'Got it', 'close');
      break;
    default:
      html = `${c.note ? `<p class="inline-note" role="alert">Pick an answer first</p>` : ''}
      <div class="actions">
        <button class="btn btn-quiet" type="button" data-action="skip" aria-keyshortcuts="S">${icons.skip()}Skip</button>
        <button class="btn btn-outline" type="button" data-action="hint" aria-keyshortcuts="H">${icons.bulb()}Hint</button>
        <button class="btn btn-primary" type="button" data-action="check" aria-keyshortcuts="Enter">Check</button>
      </div>`;
  }
  dock.innerHTML = html;
  const sheet = dock.querySelector('.sheet');
  if (sheet) {
    const btn = sheet.querySelector('button');
    btn.focus({ preventScroll: true });
    if (EMBEDDED) sheet.scrollIntoView({ block: 'nearest' });
  }
}

/** Put the top of the app in view (in the blog post, scroll the page to the frame if needed). */
function scrollToTop() {
  if (!EMBEDDED) {
    window.scrollTo(0, 0);
    return;
  }
  try {
    const fe = window.frameElement;
    if (fe && fe.getBoundingClientRect().top < 0) fe.scrollIntoView({ block: 'start' });
  } catch {
    /* cross-origin parent */
  }
}

/** Show a fresh puzzle at the current settings. fromSettings keeps focus on the control the player is using. */
function newPuzzle({ fromSettings = false } = {}) {
  const { type: sel, level } = state.settings;
  const made = makePuzzle(sel, level);
  state.current = made
    ? { ...made, selection: sel, selected: null, wrong: new Set(), triesLeft: allowedTries(level, made.puzzle.options.length), done: false, sheet: null, note: false }
    : null;
  renderQuestion();
  updateHeader();
  if (!made) return;
  if (!fromSettings) {
    scrollToTop();
    const prompt = document.getElementById('prompt');
    if (prompt) prompt.focus({ preventScroll: true });
  }
  announce(`${made.type.name}. ${made.puzzle.prompt}`);
}

// ---------- Rendering: summary ----------

function renderSummary() {
  state.screen = 'summary';
  root.classList.remove('wide');
  const s = state.session;
  const total = store.loadTotals();
  const levels = [...s.levels].sort((a, b) => a - b);
  const levelText = levels.length <= 1 ? `level ${levels[0]}` : `levels ${levels[0]} to ${levels[levels.length - 1]}`;
  const sels = [...s.selections];
  const typeText = sels.length === 1 ? selectionLabel(sels[0]).toLowerCase() : 'several types';
  const isSet = s.mode === 'set';
  root.innerHTML = `
<section class="screen summary" aria-labelledby="sum-title">
  <h1 class="summary-title" id="sum-title" tabindex="-1">Nice work!</h1>
  <p class="intro">${plural(played(s), 'puzzle', 'puzzles')} this session, ${esc(levelText)}, ${esc(typeText)}.</p>
  ${illustration}
  <div class="counts">
    <div class="count c-right"><b>${s.right}</b><span>Right</span></div>
    <div class="count c-wrong"><b>${s.wrong}</b><span>Wrong</span></div>
    <div class="count c-skip"><b>${s.skipped}</b><span>Skipped</span></div>
  </div>
  ${s.right ? `<p class="first-try">${s.firstTry} of the ${s.right} ${s.right === 1 ? 'was' : 'were'} right on the first try.</p>` : ''}
  <p class="all-time" id="all-time">${total.played ? `In this browser so far: ${total.right} right out of ${plural(total.played, 'puzzle', 'puzzles')}.` : 'Your score in this browser is empty.'}</p>
  <div class="dock stack">
    <button class="btn btn-primary btn-block" type="button" data-action="${isSet ? 'another-set' : 'keep-playing'}">${isSet ? 'Play another set' : 'Keep playing'}</button>
    <button class="btn btn-outline btn-block" type="button" data-action="home">Back to start</button>
    <p class="privacy">${icons.lock(15)}<span>Saved in this browser only.</span><button class="link-btn" type="button" data-action="reset">Reset score</button></p>
  </div>
</section>`;
  scrollToTop();
  document.getElementById('sum-title').focus({ preventScroll: true });
}

// ---------- Actions ----------

function startPlay() {
  newSession();
  renderPuzzleScreen();
  newPuzzle();
}

function select(i) {
  const c = state.current;
  if (!c || c.done || c.sheet || c.wrong.has(i) || i >= c.puzzle.options.length) return;
  c.selected = i;
  if (c.note) {
    c.note = false;
    renderDock();
  }
  updateOptions();
}

function check() {
  const c = state.current;
  if (!c || c.sheet) return;
  if (c.done) return next();
  if (c.selected === null) {
    c.note = true;
    renderDock();
    return;
  }
  const i = c.selected;
  const el = document.querySelector(`.option[data-option="${i}"]`);
  if (i === c.puzzle.answer) {
    c.done = true;
    c.sheet = 'right';
    record('right');
    updateOptions();
    el && el.classList.add('anim-pop');
    announce('Right!');
  } else {
    c.wrong.add(i);
    c.selected = null;
    c.triesLeft -= 1;
    if (c.triesLeft <= 0) {
      c.done = true;
      c.sheet = 'reveal';
      record('wrong');
      announce(`Not this time. The answer is ${LETTERS[c.puzzle.answer]}.`);
    } else {
      c.sheet = 'wrong';
      announce('Not quite. Try again.');
    }
    updateOptions();
    el && el.classList.add('anim-shake');
  }
  renderDock();
}

function closeSheet() {
  const c = state.current;
  if (!c || !c.sheet || c.done) return;
  c.sheet = null;
  renderDock();
  const first = document.querySelector('.option:not([disabled])');
  if (first) first.focus({ preventScroll: true });
}

function hint() {
  const c = state.current;
  if (!c || c.done || c.sheet) return;
  c.sheet = 'hint';
  c.note = false;
  renderDock();
}

/**
 * Count an unfinished puzzle that is being left (skip, exit, settings change): after a wrong try it counts as
 * wrong; with no tries yet it is not counted. Returns true when it counted the puzzle.
 */
function settleWrong() {
  const c = state.current;
  if (!c || c.done || c.wrong.size === 0) return false;
  c.done = true;
  record('wrong');
  return true;
}

function skip() {
  const c = state.current;
  if (!c || c.done) return;
  if (!settleWrong()) record('skipped');
  next();
}

function next() {
  if (setFinished()) renderSummary();
  else newPuzzle();
}

function exit() {
  if (state.screen === 'puzzle') settleWrong();
  if (state.session && played(state.session) > 0) renderSummary();
  else renderStart();
}

const actions = {
  start: startPlay,
  exit,
  check,
  hint,
  skip,
  next,
  close: closeSheet,
  retry: () => newPuzzle(),
  home: renderStart,
  'keep-playing': () => {
    renderPuzzleScreen();
    newPuzzle();
  },
  'another-set': startPlay,
  reset: () => {
    store.resetTotals();
    const line = document.getElementById('all-time');
    if (line) line.textContent = 'Your score in this browser is reset.';
    announce('Score reset.');
  },
};

root.addEventListener('click', (e) => {
  const opt = e.target.closest('[data-option]');
  if (opt) return select(Number(opt.dataset.option));
  const btn = e.target.closest('[data-action]');
  if (btn && !btn.disabled && actions[btn.dataset.action]) actions[btn.dataset.action]();
});

/** Live label and fill while the slider moves. */
root.addEventListener('input', (e) => {
  const el = e.target;
  if (el.dataset.setting !== 'level') return;
  const level = Number(el.value);
  el.style.setProperty('--fill', `${((level - 1) / 9) * 100}%`);
  el.setAttribute('aria-valuetext', `Level ${level}, ${ageBand(level)}`);
  const startLabel = document.getElementById('start-level-value');
  if (startLabel) startLabel.textContent = `${level} · ${ageBand(level)}`;
  const barLabel = document.getElementById('bar-level-value');
  if (barLabel) barLabel.textContent = String(level);
});

/**
 * Settings are saved at once. In free play a change also replaces the current puzzle: a puzzle with a wrong try
 * already made counts as wrong, one with no tries yet is not counted.
 */
root.addEventListener('change', (e) => {
  const el = e.target;
  const key = el.dataset.setting;
  if (!key) return;
  if (key === 'level') state.settings.level = Number(el.value);
  else if (key === 'type') state.settings.type = el.value;
  else if (key === 'mode') {
    state.settings.mode = el.value === 'set' ? 'set' : 'free';
    const note = document.getElementById('mode-note');
    if (note) note.textContent = MODE_NOTES[state.settings.mode];
  }
  saveSettings();
  if (state.screen === 'puzzle' && state.session.mode === 'free' && key !== 'mode') {
    settleWrong();
    newPuzzle({ fromSettings: true });
  }
});

// Keyboard: 1-6 select, Enter check or next, H hint, S skip (not while a sheet is open), Escape close the sheet.
document.addEventListener('keydown', (e) => {
  if (state.screen !== 'puzzle' || !state.current || e.altKey || e.ctrlKey || e.metaKey) return;
  const t = e.target;
  if (t instanceof HTMLSelectElement || t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement) return;
  const c = state.current;
  const k = e.key;
  if (k >= '1' && k <= '6') {
    select(Number(k) - 1);
    const el = document.querySelector(`.option[data-option="${Number(k) - 1}"]`);
    if (el && !el.disabled) el.focus({ preventScroll: true });
    e.preventDefault();
  } else if (k === 'Enter') {
    // A focused button other than an option does its own job on Enter.
    if (t instanceof HTMLButtonElement && !t.dataset.option) return;
    e.preventDefault();
    if (t instanceof HTMLButtonElement && t.dataset.option && !c.sheet) select(Number(t.dataset.option));
    if (c.sheet === 'right' || c.sheet === 'reveal') next();
    else if (c.sheet) closeSheet();
    else check();
  } else if (k === 'Escape') {
    if (c.sheet && !c.done) {
      e.preventDefault();
      closeSheet();
    }
  } else if (k === 'h' || k === 'H') {
    hint();
  } else if ((k === 's' || k === 'S') && !c.sheet) {
    skip();
  }
});

// ---------- Embedding: tell the blog post how tall the app is ----------

function watchHeight() {
  if (!EMBEDDED) return;
  let last = 0;
  const post = () => {
    const h = Math.ceil(document.body.getBoundingClientRect().height);
    if (h === last) return;
    last = h;
    try {
      window.parent.postMessage({ type: 'nsl-puzzles-height', height: h }, '*');
    } catch {
      /* ignore */
    }
  };
  if (window.ResizeObserver) new ResizeObserver(post).observe(document.body);
  window.addEventListener('resize', post);
  window.addEventListener('load', post);
  post();
}

// ---------- Boot ----------

async function loadTypes() {
  try {
    const reg = await import('./registry.js');
    FAMILIES = reg.FAMILIES.map((f) => ({ ...f, types: Array.isArray(f.types) ? f.types : [] }));
    ageBand = reg.ageBand;
  } catch (err) {
    console.error('[puzzles] could not load the puzzle types:', err);
  }
  if (new URLSearchParams(window.location.search).has('demo')) {
    try {
      const demo = (await import('./dev/demo_types.js')).default;
      FAMILIES = [...FAMILIES, { id: 'demo', name: 'Demo', types: demo }];
    } catch (err) {
      console.error('[puzzles] could not load the demo types:', err);
    }
  }
  TYPES = FAMILIES.flatMap((f) => f.types);
}

async function boot() {
  initTheme();
  if (EMBEDDED) document.documentElement.classList.add('embedded');
  watchHeight();
  await loadTypes();
  state.settings.type = validSelection(state.settings.type);
  renderStart();
}

boot();

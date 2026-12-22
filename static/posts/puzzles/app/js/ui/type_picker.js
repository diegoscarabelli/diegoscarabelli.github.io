// Puzzle type picker: a button that names the current selection and opens a panel of checkboxes, one group per
// family. The panel is a bottom sheet on phones, a dropdown on wide screens, and part of the page flow when the app
// is embedded in the blog post (an iframe as tall as the app, so a fixed overlay could land off screen).
// Ticking applies at once; Done, Escape or a click outside closes; focus stays inside while open.
import { icons } from './icons.js';
import { visibleFamilies, summaryFor } from './selection.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const EMBEDDED = window.self !== window.top;
const PHONE = '(max-width: 639px)';
const FOCUSABLE = 'button:not([disabled]), input:not([disabled]):not([type="hidden"])';

/** Families the player opened in the panel (kept while the page is open). */
const expanded = new Set();
let open = null; // the open picker: { wrap, panel, backdrop, trigger, onClose, cleanup }

/** The trigger button. `id` must be unique on the page; `label` is the visible or hidden field label's id. */
export function pickerHtml(id, ids, families, labelId) {
  return `<div class="picker" data-picker="${esc(id)}">
  <button type="button" class="picker-trigger" id="${esc(id)}" aria-haspopup="dialog" aria-expanded="false" aria-controls="${esc(id)}-panel" aria-labelledby="${esc(labelId)} ${esc(id)}-summary">
    <span class="picker-summary" id="${esc(id)}-summary">${esc(summaryFor(ids, families))}</span>${icons.chevron()}
  </button>
</div>`;
}

export const isPickerOpen = () => open !== null;

/** Close the open picker, if any. `restoreFocus` puts focus back on its trigger. */
export function closePicker({ restoreFocus = true } = {}) {
  if (!open) return;
  const o = open;
  open = null;
  o.cleanup();
  o.panel.remove();
  o.backdrop.remove();
  o.trigger.setAttribute('aria-expanded', 'false');
  if (restoreFocus && o.trigger.isConnected) o.trigger.focus({ preventScroll: true });
  o.onClose();
}

function panelHtml(id, families, set) {
  const fams = visibleFamilies(families);
  const one = fams.length === 1;
  const groups = fams
    .map((f) => {
      const gid = `${id}-g-${f.id}`;
      const n = f.types.filter((t) => set.has(t.id)).length;
      // Open: families the player opened before, and partly picked ones (so the picked types show).
      const isOpen = one || expanded.has(f.id) || (n > 0 && n < f.types.length);
      const types = f.types
        .map(
          (t) => `<label class="pk-check pk-type"><input type="checkbox" data-type-check="${esc(t.id)}"${set.has(t.id) ? ' checked' : ''}><span>${esc(t.name)}</span></label>`,
        )
        .join('');
      return `<div class="pk-fam" data-fam="${esc(f.id)}">
  <div class="pk-fam-row">
    <label class="pk-check pk-fam-check"><input type="checkbox" data-fam-check="${esc(f.id)}"><span>${esc(f.name)}</span></label>
    <button type="button" class="pk-toggle" data-fam-toggle="${esc(f.id)}" aria-expanded="${isOpen}" aria-controls="${esc(gid)}">
      <span class="pk-count" aria-hidden="true"></span><span class="visually-hidden">${esc(f.name)} types</span>${icons.chevron(18)}
    </button>
  </div>
  <div class="pk-types" id="${esc(gid)}" role="group" aria-label="${esc(f.name)}"${isOpen ? '' : ' hidden'}>${types}</div>
</div>`;
    })
    .join('');
  return `<div class="pk-head">
    <h2 class="pk-title" id="${esc(id)}-title">Puzzle types</h2>
    <div class="pk-quick">
      <button type="button" class="pk-quick-btn" data-pk="all">All</button>
      <button type="button" class="pk-quick-btn" data-pk="none">None</button>
    </div>
  </div>
  <div class="pk-list">${groups}</div>
  <div class="pk-foot">
    <p class="pk-note" id="${esc(id)}-note" role="status"></p>
    <button type="button" class="btn btn-primary pk-done" data-pk="done">Done</button>
  </div>`;
}

/**
 * Open the panel under a trigger.
 * opts: { families, selected: array of ids, onChange(ids) on every non-empty change, onClose() after closing }.
 * When the player closes with nothing ticked, every type is picked (onChange gets them all).
 */
export function openPicker(trigger, { families, selected, onChange, onClose }) {
  closePicker({ restoreFocus: false });
  const wrap = trigger.closest('.picker');
  const id = trigger.id;
  const allIds = visibleFamilies(families).flatMap((f) => f.types.map((t) => t.id));
  const set = new Set(selected);

  const backdrop = document.createElement('div');
  backdrop.className = 'picker-backdrop';
  const panel = document.createElement('div');
  panel.className = 'picker-panel';
  panel.id = `${id}-panel`;
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-modal', 'true');
  panel.setAttribute('aria-labelledby', `${id}-title`);
  panel.innerHTML = panelHtml(id, families, set);
  const phone = !EMBEDDED && window.matchMedia(PHONE).matches;
  panel.classList.add(EMBEDDED ? 'is-inline' : phone ? 'is-sheet' : 'is-pop');
  backdrop.classList.add(EMBEDDED ? 'is-inline' : phone ? 'is-sheet' : 'is-pop');
  if (phone) document.body.append(backdrop, panel);
  else wrap.append(backdrop, panel);

  const summaryEl = document.getElementById(`${id}-summary`);
  const note = panel.querySelector('.pk-note');

  /** Sync family boxes (checked / mixed / unchecked), counts, the note and the trigger text with `set`. */
  const sync = () => {
    panel.querySelectorAll('.pk-fam').forEach((el) => {
      const fam = families.find((f) => f.id === el.dataset.fam);
      const n = fam.types.filter((t) => set.has(t.id)).length;
      const box = el.querySelector('[data-fam-check]');
      box.checked = n === fam.types.length;
      box.indeterminate = n > 0 && n < fam.types.length;
      el.querySelector('.pk-count').textContent = n > 0 && n < fam.types.length ? `${n} of ${fam.types.length}` : String(fam.types.length);
      el.querySelector('.pk-toggle .visually-hidden').textContent = `${fam.name}: ${n} of ${fam.types.length} types picked`;
    });
    panel.querySelectorAll('[data-type-check]').forEach((box) => (box.checked = set.has(box.dataset.typeCheck)));
    note.textContent = set.size ? '' : 'Pick at least one type. Done picks all.';
    if (summaryEl && set.size) summaryEl.textContent = summaryFor([...set], families);
  };
  const changed = () => {
    sync();
    if (set.size) onChange(allIds.filter((x) => set.has(x)));
  };

  panel.addEventListener('change', (e) => {
    const el = e.target;
    if (el.dataset.typeCheck) {
      if (el.checked) set.add(el.dataset.typeCheck);
      else set.delete(el.dataset.typeCheck);
    } else if (el.dataset.famCheck) {
      const fam = families.find((f) => f.id === el.dataset.famCheck);
      // A mixed family becomes fully picked; a full one becomes empty (the browser has already flipped `checked`).
      const all = fam.types.every((t) => set.has(t.id));
      fam.types.forEach((t) => (all ? set.delete(t.id) : set.add(t.id)));
    } else return;
    changed();
  });

  panel.addEventListener('click', (e) => {
    const toggle = e.target.closest('[data-fam-toggle]');
    if (toggle) {
      const fid = toggle.dataset.famToggle;
      const list = document.getElementById(toggle.getAttribute('aria-controls'));
      const show = list.hidden;
      list.hidden = !show;
      toggle.setAttribute('aria-expanded', String(show));
      if (show) expanded.add(fid);
      else expanded.delete(fid);
      if (show && panel.classList.contains('is-pop')) place();
      return;
    }
    const btn = e.target.closest('[data-pk]');
    if (!btn) return;
    if (btn.dataset.pk === 'all') {
      allIds.forEach((x) => set.add(x));
      changed();
    } else if (btn.dataset.pk === 'none') {
      set.clear();
      sync();
    } else if (btn.dataset.pk === 'done') finish();
  });

  /** Close; an empty selection becomes every type. */
  const finish = (opts) => {
    if (!set.size) {
      allIds.forEach((x) => set.add(x));
      changed();
    }
    closePicker(opts);
  };

  const onKey = (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      finish();
    } else if (e.key === 'Tab') {
      const items = [...panel.querySelectorAll(FOCUSABLE)].filter((el) => el.offsetParent !== null);
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && (document.activeElement === first || !panel.contains(document.activeElement))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (document.activeElement === last || !panel.contains(document.activeElement))) {
        e.preventDefault();
        first.focus();
      }
    }
  };
  // Focus that escapes the panel (a click elsewhere, a screen reader jump) comes back.
  const onFocusIn = (e) => {
    if (!panel.contains(e.target)) panel.querySelector(FOCUSABLE)?.focus({ preventScroll: true });
  };
  backdrop.addEventListener('click', () => finish());
  document.addEventListener('keydown', onKey, true);
  document.addEventListener('focusin', onFocusIn);

  /** Dropdown: open below the trigger, or above it when there is more room there; scroll inside past that. */
  const place = () => {
    if (!panel.classList.contains('is-pop')) return;
    const r = trigger.getBoundingClientRect();
    const below = window.innerHeight - r.bottom - 12;
    const above = r.top - 12;
    const up = below < 320 && above > below;
    panel.classList.toggle('is-up', up);
    panel.style.maxHeight = `${Math.max(220, Math.min(560, up ? above : below))}px`;
  };
  place();
  const onResize = () => place();
  window.addEventListener('resize', onResize);
  if (phone) document.documentElement.classList.add('picker-locked');

  trigger.setAttribute('aria-expanded', 'true');
  open = {
    wrap,
    panel,
    backdrop,
    trigger,
    onClose,
    cleanup: () => {
      document.removeEventListener('keydown', onKey, true);
      document.removeEventListener('focusin', onFocusIn);
      window.removeEventListener('resize', onResize);
      document.documentElement.classList.remove('picker-locked');
    },
  };
  sync();
  if (EMBEDDED) panel.scrollIntoView({ block: 'nearest' });
  panel.querySelector(FOCUSABLE).focus({ preventScroll: true });
}

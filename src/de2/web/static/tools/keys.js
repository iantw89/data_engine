// THE key map of the tools (docs/REDESIGN.md 12.5 and 12.7): one listener at document level and one declarative table
// from which the "?" sheet is drawn. Keys are routed by the image under the pointer and by the tool that is open,
// never by which element has the focus: a redraw, a zoom or a refill cannot lose them.
// * A tool that is open registers a LAYER: layer({scope, el, when, keys: [{keys: ['1', ...], label, run(e) -> false
//   when it did not apply, show}]}) -> {remove, touch}. el: the layer lives while el is on the page (and its keys apply
//   only to the dialog el is in, when a dialog is open). Scopes, first served first:
//     question (finish or discard an unsaved edit) > chooser > image (the verdict letters on the image under the
//     pointer - into the split session of its tracklet when one is open) > session (an open split session) > bar (a
//     pending edit) > prompt (the prompt's answers) > viewer (selection, folding) > page.
//   Within one scope the layer whose element holds the pointer wins, then the one holding the focus, then the one
//   used last. So while a split session is open its digits win over the prompt's: "4" there picks a paint, never
//   "Not sure".
// * Global keys: Z / Ctrl+Z undo the newest answer (answers.js), ? this sheet, K C L the crops' views (crop.js).
import { ctx, h, t, typing } from './kit.js';
import { actOnImage, openMenuAt, stepImage, targetImage } from './detection.js';
import { modal } from '../popup.js';
import { lensOn, roomAll, setLens, setRoomAll, setSkeleton, skeletonOn } from '../crop.js';

const SCOPES = ['question', 'chooser', 'image', 'session', 'bar', 'prompt', 'viewer', 'page', 'global'];
const layers = new Set();
let pointer = null; // the element under the pointer (looked up again at each key)
let lastXY = { x: -1, y: -1 };
document.addEventListener('pointermove', (e) => { lastXY = { x: e.clientX, y: e.clientY }; }, { passive: true, capture: true });

export function layer(spec) {
  const L = { ...spec, used: performance.now() };
  layers.add(L);
  return { remove: () => layers.delete(L), touch: () => { L.used = performance.now(); }, L };
}

// a layer whose element left the page does not apply (it may come back: a tool kept across redraws); forgotten after
// a minute away
function live(L) {
  if (L.el && !L.el.isConnected) {
    L.lost = L.lost || performance.now();
    if (performance.now() - L.lost > 60000) layers.delete(L);
    return false;
  }
  L.lost = 0;
  return !L.when || L.when();
}
const keyName = (e) => (e.key && e.key.length === 1 ? e.key.toUpperCase() : e.key);
function matches(b, e) {
  const k = keyName(e);
  return b.keys.some((x) => {
    const shift = x.startsWith('Shift+');
    const base = shift ? x.slice(6) : x;
    if (base.length === 1 && /[A-Z]/.test(base)) return k === base && Boolean(e.shiftKey) === shift;
    return k === base.toUpperCase() || e.key === base;
  });
}
function rank(L, target) {
  const el = L.el;
  if (!el) return 0;
  if (pointer && el.contains(pointer)) return 3;
  if (target && target !== document.body && el.contains(target)) return 2;
  return 1;
}

// the image keys: the catalogue's detection verdicts (F P M B U O), V (its menu), , and . (step along its tracklet)
// (over a split session's part button the letters paint that part: the session's own keys)
const overPart = () => Boolean(pointer && pointer.closest && pointer.closest('.part'));
function imageLayer() {
  const acts = (ctx.catalogue ? ctx.catalogue.actions.detection : []);
  return {
    scope: 'image', keys: [
      ...acts.map((a) => ({ keys: [a.key], label: a.label, run: () => { if (overPart()) return false; const x = targetImage(); if (!x) return false; actOnImage(x.det, a.id, x.cell, x.dialog); return true; } })),
      { keys: ['V'], label: 'help.keys.v', run: () => { const x = targetImage(); if (!x || !x.cell) return false; openMenuAt(x.cell); return true; } },
      { keys: [',', '.'], label: 'help.keys.step', run: (e) => { const x = targetImage(); if (!x || !x.cell) return false; stepImage(x.cell, e.key === ',' ? -1 : 1); return true; } },
      { keys: ['<', '>'], label: null, run: (e) => { const x = targetImage(); if (!x || !x.cell) return false; stepImage(x.cell, e.key === '<' ? -10 : 10); return true; } },
    ],
  };
}
const globals = [];
export function global(binding) { globals.push(binding); }

function candidates(scope, dialog, target) {
  const out = [...layers].filter((L) => L.scope === scope && live(L) && (!dialog || (L.el && dialog.contains(L.el))));
  return out.sort((a, b) => rank(b, target) - rank(a, target) || b.used - a.used);
}

document.addEventListener('keydown', (e) => {
  if (e.defaultPrevented) return;
  if (e.target.closest && e.target.closest('.v-menu')) return; // an open image menu takes its own letters
  const k = (e.key || '').toLowerCase();
  if ((e.ctrlKey || e.metaKey) && !e.altKey && k === 'z' && !typing(e.target)) {
    const g = globals.find((b) => b.keys.includes('Z'));
    if (g) { e.preventDefault(); g.run(e); }
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  pointer = lastXY.x >= 0 ? document.elementFromPoint(lastXY.x, lastXY.y) : null;
  const inInput = typing(e.target);
  const dialog = document.querySelector('dialog[open]:not(.crop-dialog)');
  for (const scope of SCOPES) {
    if (scope === 'image') {
      if (inInput || (dialog && !dialog.classList.contains('crop-dialog'))) continue;
      if (document.querySelector('dialog.help-sheet[open]')) continue;
      const L = imageLayer();
      for (const b of L.keys) if (matches(b, e) && b.run(e) !== false) { e.preventDefault(); e.stopImmediatePropagation(); return; }
      continue;
    }
    if (scope === 'global') {
      if (inInput || dialog) return;
      for (const b of globals) if (matches(b, e) && b.run(e) !== false) { e.preventDefault(); return; }
      return;
    }
    for (const L of candidates(scope, dialog, e.target)) {
      for (const b of L.keys) {
        if (!matches(b, e) || (inInput && !b.inInput)) continue;
        if (b.run(e) !== false) { e.preventDefault(); e.stopImmediatePropagation(); L.used = performance.now(); return; }
      }
    }
  }
}, true);

// ------------------------------------------------------------------ the "?" sheet, drawn from the table
const SCOPE_TITLE = { question: 'help.keys.s_question', chooser: 'help.keys.s_chooser', image: 'help.keys.image', session: 'help.keys.s_session',
  bar: 'help.keys.act', prompt: 'help.keys.s_prompt', viewer: 'help.keys.select', page: 'help.keys.s_page', global: 'help.keys.look' };
export function helpSheet() {
  const row = (keys, label) => [h('dt', {}, keys.map((x) => h('kbd', {}, x))), h('dd', {}, t(label))];
  const groups = new Map();
  const add = (scope, b) => {
    if (!b.label || b.show === false) return;
    if (!groups.has(scope)) groups.set(scope, new Map());
    const g = groups.get(scope);
    const key = b.label;
    if (!g.has(key)) g.set(key, new Set());
    for (const k of b.keys) g.get(key).add(k);
  };
  for (const b of imageLayer().keys) add('image', b);
  for (const L of [...layers].filter((x) => live(x))) for (const b of L.keys) add(L.scope, b);
  for (const b of globals) add('global', b);
  const box = h('dialog', { class: 'panel-dialog help-sheet', 'aria-label': t('help.keys.title') },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('help.keys.title')),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    h('p', { class: 'muted small-text' }, t('help.keys.how_routed')),
    SCOPES.filter((s) => groups.has(s)).map((s) => [h('h3', {}, t(SCOPE_TITLE[s])),
      h('dl', {}, [...groups.get(s).entries()].map(([label, keys]) => row([...keys], label)))]),
    h('p', { class: 'muted small-text' }, t('help.keys.image_how')));
  modal(box);
}
global({ keys: ['?'], label: 'help.keys.help', run: () => { helpSheet(); return true; } });
// the crops' views (crop.js keeps the state; the keys are here, with the others)
global({ keys: ['K'], label: 'help.keys.k', run: () => {
  setSkeleton(!skeletonOn());
  const box = document.querySelector('dialog.crop-dialog[open] .skeleton-toggle input');
  if (box) box.checked = skeletonOn();
  return true;
} });
global({ keys: ['C'], label: 'help.keys.c', run: () => { setRoomAll(!roomAll()); return true; } });
global({ keys: ['L'], label: 'help.keys.l', run: () => { setLens(!lensOn()); return true; } });

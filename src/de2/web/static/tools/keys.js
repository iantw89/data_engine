// THE key map of the tools (docs/REDESIGN.md 12.5 and 12.7): one listener at document level and one declarative table
// from which the "?" sheet is drawn. Keys are routed by the image under the pointer and by the tool that is open,
// never by which element has the focus: a redraw, a zoom or a refill cannot lose them.
// * A tool that is open registers a LAYER: layer({scope, el, when, keys: [{keys: ['1', ...], label, run(e) -> false
//   when it did not apply, show}]}) -> {remove, touch}. el: the layer lives while el is on the page (and its keys apply
//   only to the dialog el is in, when a dialog is open). Scopes, first served first:
//     question (finish or discard an unsaved edit) > chooser > image (the verdict letters on the image under the
//     pointer - into the split session of its tracklet when one is open; on an image for looking only, the chain
//     view's, they say why and act on nothing) > chain (a chain of answers shown in a preview: S / Shift+S step through
//     its links, G opens / closes the one in focus, Shift+G marks it wrong, Esc backs out one level and otherwise
//     leaves the key to the scopes below) > session (an open split session) > bar (a pending edit) > prompt (the
//     prompt's answers) > viewer (selection, folding) > page.
//   Within one scope the layer whose element holds the pointer wins, then the one holding the focus, then the one
//   used last. So while a split session is open its digits win over the prompt's: "4" there picks a paint, never
//   "Not sure".
// * Global keys: Z / Ctrl+Z undo the newest answer (answers.js), ? this sheet, K C L the crops' views (crop.js).
// * The decision itself (which binding takes a key, Enter / Space on a focused control, a binding that explains why it
//   is unavailable, what the sheet lists) is keyroute.js's, checked without a browser. Enter / Space on a control:
//   pressed by the browser only when the control was reached by keyboard (Tab); focus a click left behind never
//   captures them (kit.js keyboardFocused). A binding may say why it cannot act now: why(e) -> a sentence, shown in
//   place next to the binding's `at()` element (explain()).
import { ctx, h, keepView, keyboardFocused, noteTab, t, toast, typing } from './kit.js';
import { actOnImage, openMenuAt, stepImage, targetImage } from './detection.js';
import { modal } from '../popup.js';
import { lensOn, roomAll, setLens, setRoomAll, setSkeleton, skeletonOn } from '../crop.js';
import { SCOPES, route, sheet } from './keyroute.js';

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

// the image keys: the catalogue's detection verdicts (F P M B U O), V (its menu), , and . (step along its tracklet)
// (over a split session's part button the letters paint that part: the session's own keys)
const overPart = () => Boolean(pointer && pointer.closest && pointer.closest('.part'));
// an image for looking only (the chain view while its edit is pending, a card's "More images"): the verdict letters and
// V say why (its own sentence), act on nothing
const lookOnly = (x) => { if (!x.look) return false; toast(t(x.why || 'tools.chain.look_only')); return true; };
function imageLayer() {
  const acts = (ctx.catalogue ? ctx.catalogue.actions.detection : []);
  return {
    scope: 'image', keys: [
      ...acts.map((a) => ({ keys: [a.key], label: a.label, run: () => { if (overPart()) return false; const x = targetImage(); if (!x) return false; if (lookOnly(x)) return true; actOnImage(x.det, a.id, x.cell, x.dialog); return true; } })),
      { keys: ['V'], label: 'help.keys.v', run: () => { const x = targetImage(); if (!x || !x.cell) return false; if (lookOnly(x)) return true; openMenuAt(x.cell); return true; } },
      { keys: [',', '.'], label: 'help.keys.step', run: (e) => { const x = targetImage(); if (!x || !x.cell) return false; stepImage(x.cell, e.key === ',' ? -1 : 1); return true; } },
      { keys: ['<', '>'], label: null, run: (e) => { const x = targetImage(); if (!x || !x.cell) return false; stepImage(x.cell, e.key === '<' ? -10 : 10); return true; } },
    ],
  };
}
const globals = [];
export function global(binding) { globals.push(binding); }

// "Why not": a binding's action is unavailable (Done disabled, the preview still coming, a choice to make first, the
// preview refused): the sentence is said in place, next to the binding's element (at()), as one line that the next
// key or a few seconds take away; with no element on the page, as a toast.
let whyLine = null;
export function explain(why, at = null) {
  const text = typeof why === 'string' ? why : why.text;
  const anchor = (typeof why === 'object' && why.at) || at; // (a string has an .at method: never read it)
  if (whyLine) { whyLine.remove(); whyLine = null; }
  if (!anchor || !anchor.isConnected) { toast(text); return; }
  whyLine = h('p', { class: 'key-why', role: 'alert' }, '⚠ ', text);
  anchor.insertAdjacentElement(anchor.matches('button, a, kbd') ? 'afterend' : 'beforeend', whyLine);
  const line = whyLine;
  setTimeout(() => { if (line.isConnected) line.remove(); }, 6000);
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Tab') noteTab(); // (how the next focus is reached: by keyboard)
  if (e.defaultPrevented) return;
  if (e.target.closest && e.target.closest('.v-menu')) return; // an open image menu takes its own letters
  const k = (e.key || '').toLowerCase();
  if ((e.ctrlKey || e.metaKey) && !e.altKey && k === 'z' && !typing(e.target)) {
    const g = globals.find((b) => b.keys.includes('Z'));
    if (g) { e.preventDefault(); g.run(e); }
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (whyLine && e.key !== 'Shift') { whyLine.remove(); whyLine = null; }
  pointer = lastXY.x >= 0 ? document.elementFromPoint(lastXY.x, lastXY.y) : null;
  const target = e.target && e.target !== document.body && e.target !== document.documentElement ? e.target : null;
  const r = route(e, {
    layers: [...layers], image: imageLayer().keys, globals, pointer, target, live,
    dialog: document.querySelector('dialog[open]:not(.crop-dialog)'), helpOpen: Boolean(document.querySelector('dialog.help-sheet[open]')),
    inInput: typing(e.target), keyboardFocus: Boolean(target) && keyboardFocused(target),
  });
  if (r.kind === 'native' || r.kind === 'none') return;
  e.preventDefault();
  if (r.kind === 'swallow') return;
  if (r.scope !== 'global') e.stopImmediatePropagation();
  if (r.layer) r.layer.used = performance.now();
  if (r.kind === 'explain') explain(r.why, r.binding.at ? r.binding.at() : null);
}, true);

// ------------------------------------------------------------------ the "?" sheet, drawn from the table
const SCOPE_TITLE = { question: 'help.keys.s_question', chooser: 'help.keys.s_chooser', image: 'help.keys.image', chain: 'help.keys.s_chain', session: 'help.keys.s_session',
  bar: 'help.keys.act', prompt: 'help.keys.s_prompt', viewer: 'help.keys.select', page: 'help.keys.s_page', global: 'help.keys.look' };
// only the keys that work where the person is now (keyroute.sheet: live layers, bindings that apply, no shadowed key)
export function helpSheet() {
  const row = (keys, label) => [h('dt', {}, keys.map((x) => h('kbd', {}, x === ' ' ? t('help.keys.space_key') : x))), h('dd', {}, t(label))];
  const groups = sheet({ layers: [...layers], image: imageLayer().keys, globals, live });
  const box = h('dialog', { class: 'panel-dialog help-sheet', 'aria-label': t('help.keys.title') },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('help.keys.title')),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    h('p', { class: 'muted small-text' }, t('help.keys.how_routed')),
    groups.map((g) => [h('h3', {}, t(SCOPE_TITLE[g.scope])), h('dl', {}, g.rows.map((x) => row(x.keys, x.label)))]),
    h('p', { class: 'muted small-text' }, t('help.keys.image_how')));
  modal(box);
}
global({ keys: ['?'], label: 'help.keys.help', run: () => { helpSheet(); return true; } });
// the crops' views (crop.js keeps the state; the keys are here, with the others)
// (each keeps what the person is looking at where it is: kit.keepView, 12.7 rule 6)
global({ keys: ['K'], label: 'help.keys.k', run: () => keepView(() => {
  setSkeleton(!skeletonOn());
  const box = document.querySelector('dialog.crop-dialog[open] .skeleton-toggle input');
  if (box) box.checked = skeletonOn();
  return true;
}) });
global({ keys: ['C'], label: 'help.keys.c', run: () => keepView(() => { setRoomAll(!roomAll()); return true; }) });
global({ keys: ['L'], label: 'help.keys.l', run: () => keepView(() => { setLens(!lensOn()); return true; }) });

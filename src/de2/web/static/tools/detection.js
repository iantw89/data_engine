// The detection tool (docs/REDESIGN.md 12.1 / 12.5): every image of the tools, with the same verdicts everywhere.
// * imageCell(det, size, {row}) -> an image (crop.js's <de-crop>: caption, skeleton that fades under the pointer, room
//   view, magnifier, enlarge) with a corner menu (⚑) and the verdict badge;
// * the verdict letters act on the image under the pointer, the enlarged one, or the one with focus (keys.js routes
//   them here: actOnImage); V opens the corner menu; , and . step along the image's tracklet (Shift: 10);
// * where an image verdict goes - ONE path (docs/REDESIGN.md 12.7):
//   1. a split session is open on the image's tracklet: INTO the session (session.imageAction: a stretch painted or
//      "someone else" marked; nothing saved until the session's one confirm);
//   2. "Someone else" (O): someone.js (a pending edit on the image's tracklet in the viewer that holds it);
//   3. "Two people in one pose" / "Not a person" / "Unusable": the neighbours check (GET edit/neighbours, at most
//      NEIGH_WAIT_MS); when neighbouring images look the same, a split session opens on the tracklet in the viewer
//      that holds it, with that stretch painted (or, over the pre-selection cap, the one image and the stretch
//      offered); none, or a late answer: step 4;
//   4. the verdict is committed at once (one answer, the open prompt as its context).
// * the badge is drawn ONLY from the server's verdicts in force (GET edit/verdicts), asked again after every commit
//   and undo (kit.onChanged): the badge's x (= Fine), choosing Fine and Undo all end in the same server state.
import { commit, ctx, get, h, onChanged, t, timings } from './kit.js';
import { sessionFor } from './registry.js';
import { hideMenu, menu } from '../popup.js';
import { hint } from '../prefetch.js';

const ORDER = ['fine', 'not_object', 'mixed', 'bad_pose', 'unusable'];
const STEP_AHEAD = 3; // images further along a tracklet hinted after each step (stepImage)
const verdicts = new Map(); // det -> verdict in force (null = none), as the server said
const tracklets = new Map(); // det -> its tracklet now (null = none), from the same reads
const waiting = new Map(); // det -> [resolve]
let queue = new Set();
let timer = null;
export function verdictOf(det) { return verdicts.get(Number(det)) ?? null; }
export function trackletOf(det) { return tracklets.has(Number(det)) ? tracklets.get(Number(det)) : undefined; }

// ------------------------------------------------------------------ verdicts from the server (batched)
function flush() {
  timer = null;
  const ids = [...queue];
  queue = new Set();
  for (let i = 0; i < ids.length; i += 400) {
    const part = ids.slice(i, i + 400);
    get(`/edit/verdicts?dets=${part.join(',')}`, { quiet: true }).then((data) => {
      for (const d of part) {
        verdicts.set(d, data.verdicts[String(d)] ?? null);
        tracklets.set(d, data.tracklet[String(d)] ?? null);
        for (const fn of waiting.get(d) || []) fn();
        waiting.delete(d);
      }
      paintAll(part);
    }).catch(() => { for (const d of part) { for (const fn of waiting.get(d) || []) fn(); waiting.delete(d); } });
  }
}
function ask(dets) {
  return Promise.all(dets.map((d) => new Promise((resolve) => {
    d = Number(d);
    queue.add(d);
    if (!waiting.has(d)) waiting.set(d, []);
    waiting.get(d).push(resolve);
    if (!timer) timer = setTimeout(flush, 0);
  })));
}
// read the verdicts of these detections (default: every image on the page) again from the server
export function refreshVerdicts(dets = null) {
  const list = dets || [...new Set([...document.querySelectorAll('.img-cell[data-det]')].map((c) => Number(c.dataset.det)))];
  return list.length ? ask(list) : Promise.resolve();
}
onChanged(() => refreshVerdicts());
// the tracklet a detection is in now (from the verdict reads; asked when not known)
export async function trackletFor(det) {
  det = Number(det);
  if (!tracklets.has(det)) await ask([det]);
  return tracklets.has(det) ? tracklets.get(det) : null;
}

function paintAll(dets) {
  const want = new Set(dets.map(Number));
  for (const cell of document.querySelectorAll('.img-cell[data-det]')) if (want.has(Number(cell.dataset.det))) paint(cell);
  paintDialog();
}

function paint(cell) {
  const det = Number(cell.dataset.det);
  const v = verdicts.get(det);
  cell.querySelector(':scope > .v-badge')?.remove();
  for (const id of ORDER) cell.classList.remove(`v-${id}`);
  if (!v) return;
  cell.classList.add(`v-${v}`);
  cell.append(h('span', { class: `v-badge ${v}` }, t(`tools.badge.${v}`),
    cell.dataset.look ? null : h('button', { type: 'button', title: t('tools.take_back'), 'aria-label': t('tools.take_back'),
      onclick: (e) => { e.stopPropagation(); actOnImage(det, 'fine', cell); } }, '✕')));
}

// ------------------------------------------------------------------ the image cell
// opts.look: an image for LOOKING only (the chain view, while its edit is pending - docs/REDESIGN.md 12.7, one pending
// edit; a card's "More images", 12.10): skeleton, room view, magnifier, enlarge and stepping work; no verdict (no corner
// menu, no badge x, the verdict keys say why instead of acting: `look` true says the chain view's sentence, a string is
// the i18n key of the sentence), and it is never counted as what a viewer's edit saw (no data-row; restDets skips it)
export function imageCell(det, size = 'thumb', opts = {}) {
  const cell = h('span', { class: `img-cell${opts.ring ? ' ring' : ''}`, 'data-det': String(det), 'data-orig': String(det) });
  if (opts.row !== undefined && opts.row !== null && !opts.look) cell.dataset.row = String(opts.row);
  if (opts.look) cell.dataset.look = typeof opts.look === 'string' ? opts.look : '1';
  cell.append(h('de-crop', { recording: ctx.recording, det: String(det), size, ...(opts.nocaption ? { nocaption: '' } : {}),
    ...(opts.priority ? { priority: '' } : {}), // priority: loaded before the others near the window (crop.js loadNear)
    // opts.also: a second detection of the same camera and moment, highlighted too in the room view (two people at once)
    ...(opts.also !== undefined && opts.also !== null ? { also: String(opts.also) } : {}) }));
  const button = opts.look ? null : h('button', { type: 'button', class: 'v-btn', title: t('tools.verdict_menu'), 'aria-label': t('tools.verdict_menu'), 'aria-haspopup': 'menu',
    onclick: (e) => { e.stopPropagation(); openMenu(cell, button); } }, '⚑');
  if (button) cell.append(button);
  cell.addEventListener('click', (e) => e.stopPropagation()); // a click on an image enlarges it; it never selects
  if (verdicts.has(Number(det))) paint(cell); else ask([det]);
  return cell;
}

// ------------------------------------------------------------------ the one path of an image verdict
const TAKES_OUT = new Set(['not_object', 'mixed', 'unusable']); // verdicts that put the image outside every person
const NEIGH_WAIT_MS = 600;
export async function actOnImage(det, verdict, cell = null, fromDialog = false) {
  det = Number(det);
  if (fromDialog) document.querySelector('dialog.crop-dialog[open]')?.close(); // the answer goes where the tools are
  const tl = await trackletFor(det);
  const session = sessionFor(tl);
  if (session) { session.imageAction(det, verdict); return null; }
  if (verdict === 'someone_else') return (await import('./someone.js')).someoneElse(det, cell);
  const current = verdicts.get(det) ?? null;
  if ((current ?? 'fine') === verdict) return null; // nothing to change (the x on no badge, Fine on a fine image)
  if (TAKES_OUT.has(verdict) && tl !== null) {
    const started = performance.now();
    const nb = await Promise.race([get(`/edit/neighbours?det=${det}&verdict=${verdict}`, { quiet: true }).catch(() => null),
      new Promise((resolve) => setTimeout(() => resolve(null), NEIGH_WAIT_MS))]);
    timings.push({ what: 'neighbours', ms: Math.round(performance.now() - started) });
    if (nb && nb.n > 1 && nb.identity !== null && nb.identity !== undefined) {
      const m = await import('./someone.js');
      if (await m.openSessionFor(det, { verdict: { det, verdict, nb } }, cell)) return null;
    }
  }
  return commit({ level: 'detection', action: verdict, targets: [det] }, { toastErrors: true });
}

let open = null;
export function openMenuAt(cell) { openMenu(cell, cell.querySelector('.v-btn')); }
function openMenu(cell, opener) {
  if (open) { hideMenu(open); open.remove(); open = null; }
  const det = Number(cell.dataset.det);
  const current = verdicts.get(det) || 'fine';
  const items = (ctx.catalogue ? ctx.catalogue.actions.detection : []);
  const panel = h('div', { class: 'v-menu', role: 'menu', 'aria-label': t('tools.verdict_menu') }, h('h3', {}, t('tools.verdict_menu')));
  for (const a of items) {
    if (a.id === 'someone_else') panel.append(h('hr'));
    panel.append(h('button', { type: 'button', role: 'menuitem', class: a.id === current ? 'current' : null, 'data-key': a.key,
      onclick: () => { close(); actOnImage(det, a.id, cell); } },
    h('span', { class: 'n' }, a.key), h('span', {}, t(a.label)), a.hint ? h('small', {}, t(a.hint)) : null));
  }
  function close() { hideMenu(panel); panel.remove(); if (open === panel) open = null; }
  panel.addEventListener('keydown', (e) => { // inside the open menu (a popup): its own letters and arrows
    const b = panel.querySelector(`button[data-key="${(e.key || '').toUpperCase()}"]`);
    if (b && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); e.stopPropagation(); b.click(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const list = [...panel.querySelectorAll('button')];
      const at = list.indexOf(document.activeElement);
      list[(at + (e.key === 'ArrowDown' ? 1 : -1) + list.length) % list.length].focus();
    }
  });
  (cell.closest('dialog') || document.body).append(panel);
  const r = cell.getBoundingClientRect();
  const high = panel.offsetHeight || 300;
  panel.style.left = `${Math.max(8, Math.min(r.left, innerWidth - 300))}px`;
  if (r.bottom + 4 + high <= innerHeight) panel.style.top = `${r.bottom + 4}px`;
  else if (r.top - 4 - high >= 0) panel.style.top = `${r.top - 4 - high}px`;
  else panel.style.top = `${Math.max(8, innerHeight - high - 8)}px`;
  open = panel;
  menu(panel, opener);
  new MutationObserver((_, obs) => { if (panel.hidden) { obs.disconnect(); panel.remove(); if (open === panel) open = null; } })
    .observe(panel, { attributes: true, attributeFilter: ['hidden'] });
  (panel.querySelector('button.current') || panel.querySelector('button')).focus();
}

// ------------------------------------------------------------------ which image a key acts on
let pointer = { x: -1, y: -1 };
document.addEventListener('pointermove', (e) => { pointer = { x: e.clientX, y: e.clientY }; }, { passive: true, capture: true });
document.addEventListener('pointerover', (e) => {
  for (const c of document.querySelectorAll('.img-cell.hot')) c.classList.remove('hot');
  e.target.closest && e.target.closest('.img-cell')?.classList.add('hot');
}, { passive: true, capture: true });

function dialogDet() {
  const dialog = document.querySelector('dialog.crop-dialog[open]');
  if (!dialog) return null;
  const m = /[?&]det=(\d+)/.exec(dialog.querySelector('img')?.getAttribute('src') || '');
  return m ? Number(m[1]) : null;
}
function paintDialog() {
  const dialog = document.querySelector('dialog.crop-dialog[open]');
  if (!dialog) return;
  dialog.querySelector('.dialog-verdict')?.remove();
  const det = dialogDet();
  const v = det !== null ? verdicts.get(det) : null;
  dialog.querySelector('.dialog-look')?.remove();
  if (dialog.dataset.look) dialog.querySelector('.crop-dialog-bar')?.prepend(h('span', { class: 'dialog-look muted small-text' }, t(lookWhy(dialog.dataset.look))));
  if (det !== null && !verdicts.has(det)) { ask([det]); return; }
  if (v) dialog.querySelector('.crop-dialog-bar')?.prepend(h('span', { class: `v-badge dialog-verdict ${v}` }, t(`tools.badge.${v}`)));
}
new MutationObserver(() => paintDialog()).observe(document.documentElement, { subtree: true, attributes: true, attributeFilter: ['open'] });

// why an image is for looking only, as an i18n key (imageCell's opts.look)
export function lookWhy(look) { return look && look !== '1' ? look : 'tools.chain.look_only'; }

// the enlarged image, else the one under the pointer (looked up now: a redrawn page never leaves a stale hover), else
// the one with focus, else the image a prompt is about (.img-cell.asked). `look`: an image for looking only (imageCell),
// `why`: the i18n key saying so
export function targetImage() {
  const det = dialogDet();
  if (det !== null) {
    const dialog = document.querySelector('dialog.crop-dialog[open]');
    const look = Boolean(dialog && dialog.dataset.look);
    const cell = document.querySelector(`.img-cell[data-det="${det}"]${look ? '[data-look]' : ':not([data-look])'}`)
      || document.querySelector(`.img-cell[data-det="${det}"]`);
    return { det, cell, dialog: true, look, why: look ? lookWhy(dialog.dataset.look) : null };
  }
  if (pointer.x >= 0) {
    const under = document.elementFromPoint(pointer.x, pointer.y);
    const cell = under && under.closest && under.closest('.img-cell');
    if (cell) return { det: Number(cell.dataset.det), cell, look: Boolean(cell.dataset.look), why: cell.dataset.look ? lookWhy(cell.dataset.look) : null };
  }
  const a = document.activeElement && document.activeElement.closest && document.activeElement.closest('.img-cell');
  if (a) return { det: Number(a.dataset.det), cell: a, look: Boolean(a.dataset.look), why: a.dataset.look ? lookWhy(a.dataset.look) : null };
  const asked = document.querySelector('.img-cell.asked');
  if (asked) return { det: Number(asked.dataset.det), cell: asked };
  return null;
}

// , and . : the image steps along its own tracklet (GET edit/step)
export async function stepImage(cell, by) {
  const det = Number(cell.dataset.det);
  let info;
  try { info = await get(`/edit/step?det=${det}&by=${by}`, { quiet: true }); } catch (_) { return; }
  if (info.det === det) return;
  cell.dataset.det = String(info.det);
  cell.querySelector('de-crop').removeAttribute('also'); // (another moment: the second box is not there)
  cell.querySelector('de-crop').setAttribute('det', String(info.det));
  const off = (Number(cell.dataset.offset) || 0) + by;
  cell.dataset.offset = String(off);
  cell.querySelector('.step-chip')?.remove();
  if (info.det !== Number(cell.dataset.orig)) {
    const text = off > 0 ? `+${off}` : String(off);
    cell.append(h('span', { class: 'step-chip', title: t('tools.stepped', { n: text }) }, text));
  }
  if (verdicts.has(info.det)) paint(cell); else ask([info.det]);
  // the person usually keeps stepping the same way: the next STEP_AHEAD images that way, made ahead of time
  const clamp = (i) => Math.min(info.n - 1, Math.max(0, i));
  const a = clamp(info.i + Math.sign(by));
  const b = clamp(info.i + by * STEP_AHEAD);
  if (by && a !== info.i) {
    get(`/edit/strip?tracklet=${info.tracklet}&lo=${Math.min(a, b)}&hi=${Math.max(a, b)}&n=${STEP_AHEAD}`, { quiet: true })
      .then((s) => hint(ctx.recording, 'step', (by > 0 ? s.dets : [...s.dets].reverse()).map((d) => ({ det: d.det, role: cell.querySelector('de-crop').role }))))
      .catch(() => {});
  }
}

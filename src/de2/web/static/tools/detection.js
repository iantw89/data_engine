// The detection tool (docs/REDESIGN.md 12.1 / 12.5): every image of the tools, with the same verdicts everywhere.
// * imageCell(det, size, {row}) -> an image (crop.js's <de-crop>: caption, skeleton that fades under the pointer, room
//   view, magnifier, enlarge) with a corner menu (⚑) and the verdict badge;
// * verdict letters act at once on the image under the pointer, the enlarged one, or the one with focus - also inside
//   dialogs and the split view; only a text field keeps the keys. V opens the corner menu; , and . step along the
//   image's tracklet (Shift: 10);
// * a verdict is ONE edit (POST edit/commit, detection level) and shows its result with Undo;
// * the badge is drawn ONLY from the server's verdicts in force (GET edit/verdicts), asked again after every commit
//   and undo (kit.onChanged): the badge's x (= Fine), choosing Fine and Undo all end in the same server state, and
//   the page shows exactly that state;
// * "Someone else" (O) is not a verdict: it opens the tracklet tool on the image's tracklet wherever the image is
//   (someone.js, one mechanism for every page).
// * the neighbours check (docs/REDESIGN.md 13): "Two people in one pose", "Not a person" and "Unusable" first ask
//   whether the neighbouring images of the tracklet look the same (GET edit/neighbours, at most NEIGH_WAIT_MS); when
//   they do, the split view opens on the tracklet with that stretch marked and painted (one answer when confirmed);
//   when none does, or the answer is late, the verdict applies to the one image at once. A stretch longer than the
//   pre-selection cap is offered on the result line, never pre-selected.
// * inside a split view a verdict key paints the part the image lies in, and "Someone else" is a mark there.
import { commit, ctx, get, h, onChanged, results, t, timings, typing } from './kit.js';
import { hideMenu, menu } from '../popup.js';

const ORDER = ['fine', 'not_object', 'mixed', 'bad_pose', 'unusable'];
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
    }).catch(() => { for (const d of part) waiting.delete(d); });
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
    h('button', { type: 'button', title: t('tools.take_back'), 'aria-label': t('tools.take_back'),
      onclick: (e) => { e.stopPropagation(); setVerdict(det, 'fine'); } }, '✕')));
}

// ------------------------------------------------------------------ the image cell
export function imageCell(det, size = 'thumb', opts = {}) {
  const cell = h('span', { class: `img-cell${opts.ring ? ' ring' : ''}`, 'data-det': String(det), 'data-orig': String(det) });
  if (opts.row !== undefined && opts.row !== null) cell.dataset.row = String(opts.row);
  cell.append(h('de-crop', { recording: ctx.recording, det: String(det), size, ...(opts.nocaption ? { nocaption: '' } : {}) }));
  const button = h('button', { type: 'button', class: 'v-btn', title: t('tools.verdict_menu'), 'aria-label': t('tools.verdict_menu'), 'aria-haspopup': 'menu',
    onclick: (e) => { e.stopPropagation(); openMenu(cell, button); } }, '⚑');
  cell.append(button);
  cell.addEventListener('click', (e) => e.stopPropagation()); // a click on an image enlarges it; it never selects
  if (verdicts.has(Number(det))) paint(cell); else ask([det]);
  return cell;
}

// ------------------------------------------------------------------ applying a verdict
const TAKES_OUT = new Set(['not_object', 'mixed', 'unusable']); // verdicts that put the image outside every person
const NEIGH_WAIT_MS = 600;
export async function setVerdict(det, verdict, cell = null) {
  // inside a split view: the verdict paints the part, "someone else" is a mark (no other editor opens)
  const panel = cell && cell.closest ? cell.closest('.strip-panel') : null;
  if (panel && panel._paintAt && panel._paintAt(Number(det), verdict)) return null;
  if (verdict === 'someone_else') { const m = await import('./someone.js'); return m.someoneElse(Number(det), cell); }
  const current = verdicts.get(Number(det)) ?? null;
  if ((current ?? 'fine') === verdict) return null; // nothing to change (the x on no badge, Fine on a fine image)
  let nb = null;
  if (TAKES_OUT.has(verdict) && !(cell && cell.closest && cell.closest('dialog'))) {
    const started = performance.now();
    nb = await Promise.race([get(`/edit/neighbours?det=${det}&verdict=${verdict}`, { quiet: true }).catch(() => null),
      new Promise((resolve) => setTimeout(() => resolve(null), NEIGH_WAIT_MS))]);
    timings.push({ what: 'neighbours', ms: Math.round(performance.now() - started) });
    if (nb && nb.n > 1 && nb.preselect) {
      const m = await import('./someone.js');
      if (await m.openStretch(Number(det), verdict, nb, cell)) return null;
    }
  }
  const reply = await commit({ level: 'detection', action: verdict, targets: [Number(det)] }, { quietResult: Boolean(nb && nb.n > 1) });
  if (reply && nb && nb.n > 1 && !nb.preselect) offerStretch(reply, det, verdict, nb, cell);
  else if (reply && nb && nb.n > 1) results.show(reply);
  if (reply && TAKES_OUT.has(verdict)) (await import('./someone.js')).noteFlag(Number(det));
  return reply;
}
// a stretch longer than the pre-selection cap: the one image is marked; the result line offers the whole stretch
function offerStretch(reply, det, verdict, nb, cell) {
  const take = h('button', { type: 'button', class: 'button small', onclick: async () => {
    const m = await import('./someone.js');
    await m.openStretch(Number(det), verdict, { ...nb, preselect: true }, cell);
  } }, t('tools.sp.offer_stretch', { count: nb.n }));
  results.show(reply, h('span', { class: 'rb-extra' }, h('span', { class: 'rb-note' }, ` ${t('tools.sp.offer_why', { count: nb.n })} `), take));
}

let open = null;
function openMenu(cell, opener) {
  if (open) { hideMenu(open); open.remove(); open = null; }
  const det = Number(cell.dataset.det);
  const current = verdicts.get(det) || 'fine';
  const items = (ctx.catalogue ? ctx.catalogue.actions.detection : []);
  const panel = h('div', { class: 'v-menu', role: 'menu', 'aria-label': t('tools.verdict_menu') }, h('h3', {}, t('tools.verdict_menu')));
  for (const a of items) {
    if (a.id === 'someone_else') panel.append(h('hr'));
    panel.append(h('button', { type: 'button', role: 'menuitem', class: a.id === current ? 'current' : null, 'data-key': a.key,
      onclick: () => { close(); setVerdict(det, a.id, cell); } },
    h('span', { class: 'n' }, a.key), h('span', {}, t(a.label)), a.hint ? h('small', {}, t(a.hint)) : null));
  }
  function close() { hideMenu(panel); panel.remove(); if (open === panel) open = null; }
  panel.addEventListener('keydown', (e) => {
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
  if (det !== null && !verdicts.has(det)) { ask([det]); return; }
  if (v) dialog.querySelector('.crop-dialog-bar')?.prepend(h('span', { class: `v-badge dialog-verdict ${v}` }, t(`tools.badge.${v}`)));
}
new MutationObserver(() => paintDialog()).observe(document.documentElement, { subtree: true, attributes: true, attributeFilter: ['open'] });

// the enlarged image, else the one under the pointer (looked up now: a redrawn page never leaves a stale hover), else
// the one with focus, else the image a prompt is about (.img-cell.asked)
export function targetImage() {
  const det = dialogDet();
  if (det !== null) return { det, cell: null, dialog: true };
  if (pointer.x >= 0) {
    const under = document.elementFromPoint(pointer.x, pointer.y);
    const cell = under && under.closest && under.closest('.img-cell');
    if (cell) return { det: Number(cell.dataset.det), cell };
  }
  const a = document.activeElement && document.activeElement.closest && document.activeElement.closest('.img-cell');
  if (a) return { det: Number(a.dataset.det), cell: a };
  const asked = document.querySelector('.img-cell.asked');
  if (asked) return { det: Number(asked.dataset.det), cell: asked };
  return null;
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e.target)) return;
  if (document.querySelector('dialog.help-sheet[open]') || !ctx.catalogue) return;
  const k = (e.key || '').toUpperCase();
  const a = ctx.catalogue.actions.detection.find((x) => x.key === k);
  if (a) {
    const target = targetImage();
    if (!target) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (a.id === 'someone_else' && target.dialog) document.querySelector('dialog.crop-dialog[open]')?.close();
    setVerdict(target.det, a.id, target.cell);
    return;
  }
  if (k === 'V') {
    const target = targetImage();
    if (target && target.cell) { e.preventDefault(); e.stopImmediatePropagation(); openMenu(target.cell, target.cell.querySelector('.v-btn')); }
    return;
  }
  if (k === ',' || k === '.' || k === '<' || k === '>') {
    const target = targetImage();
    if (target && target.cell) {
      e.preventDefault();
      e.stopImmediatePropagation();
      step(target.cell, (k === ',' || k === '<' ? -1 : 1) * (e.shiftKey || k === '<' || k === '>' ? 10 : 1));
    }
  }
}, true);

// , and . : the image steps along its own tracklet (GET edit/step)
async function step(cell, by) {
  const det = Number(cell.dataset.det);
  let info;
  try { info = await get(`/edit/step?det=${det}&by=${by}`, { quiet: true }); } catch (_) { return; }
  if (info.det === det) return;
  cell.dataset.det = String(info.det);
  cell.querySelector('de-crop').setAttribute('det', String(info.det));
  const off = (Number(cell.dataset.offset) || 0) + by;
  cell.dataset.offset = String(off);
  cell.querySelector('.step-chip')?.remove();
  if (info.det !== Number(cell.dataset.orig)) {
    const text = off > 0 ? `+${off}` : String(off);
    cell.append(h('span', { class: 'step-chip', title: t('tools.stepped', { n: text }) }, text));
  }
  if (verdicts.has(info.det)) paint(cell); else ask([info.det]);
}


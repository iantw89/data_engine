// Shared parts of the edit-tools MOCK-UP (round 2), used by tools.html (Person) and work.html (Work).
// * a fetch guard: only an allow-list of read-only routes may be called (GET reads, and POST edit/preview, which
//   changes nothing); everything else is refused before it leaves the tab;
// * the image component with the detection tool: a corner menu for the mouse, and verdict LETTERS that act directly
//   on the image under the pointer, with focus, or enlarged (no menu step);
// * the ONE person chooser, the chain, the split view with parts, the "?" sheet, the banner and MOCK CONTROL;
// * generated stress data (real crops, repeated).
// What the server cannot give yet is simulated and marked `// FAKE:`.
import { h, recordingPath } from '../api.js';
import { loadCatalog, setLanguage, browserLanguage, language, t } from '../i18n.js';
import { clockText, setImageSize, imageSize, IMAGE_SIZES, caption, cropSource, requestHeight } from '../crop.js';
import { menu, hideMenu, modal } from '../popup.js';
import { T, N } from './text.js';

export { h, T, N, t, language, clockText, caption, modal };

// ------------------------------------------------------------------ the fetch guard (allow-list)
const READS = /^\/api\/r\/[^/]+\/(crop|room|dets|people|person\/\d+|person\/\d+\/candidates|work\/strip|work\/step|edit\/catalogue|edit\/person\/\d+|edit\/about|edit\/reasons|edit\/someone-else|edit\/split-suggest|prompt\/next)$/;
const PREVIEW = /^\/api\/r\/[^/]+\/edit\/preview$/;
export const blocked = [];
function allowed(method, url) {
  const u = new URL(url, location.href);
  if (u.origin !== location.origin) return false;
  if (method === 'GET' || method === 'HEAD') return u.pathname.startsWith('/static/') || u.pathname === '/api/me' || READS.test(u.pathname);
  return method === 'POST' && PREVIEW.test(u.pathname); // a preview changes nothing (de2/edits.py)
}
const realFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const method = String(init.method || (input instanceof Request ? input.method : 'GET')).toUpperCase();
  const url = input instanceof Request ? input.url : String(input);
  if (!allowed(method, url)) {
    blocked.push(`${method} ${url}`);
    console.warn('mock: blocked', method, url);
    return Promise.reject(new Error('mock: blocked'));
  }
  return realFetch(input, init);
};
export async function get(path) {
  const r = await window.fetch(path, { credentials: 'same-origin', headers: { Accept: 'application/json' } });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
// POST edit/preview: the server's real preview of an edit (nothing changes). Returns null when it cannot be had.
export async function serverPreview(body) {
  try {
    const r = await window.fetch(recordingPath(ctx.ds, '/edit/preview'), {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json', 'X-Requested-With': 'de2' },
      body: JSON.stringify(body),
    });
    const data = await r.json().catch(() => null);
    if (r.ok) return data;
    return data && data.values && data.values.preview ? data.values.preview : null;
  } catch (_) { return null; }
}

// ------------------------------------------------------------------ shared context
const params = new URLSearchParams(location.search);
export const ctx = {
  params,
  ds: params.get('ds') || '',
  hz: 10,
  seconds: 600,
  scenario: params.get('scenario') || 'live',
  stress: params.get('stress') || '',
  verdicts: new Map(),     // det -> verdict (this tab only)
  people: [],              // GET people (the chooser's pool)
  history: [],             // undo snapshots (the page supplies snapshot/restore)
  snapshot: null, restore: null,
  onResult: null,          // (text, anchorElement) the page shows a result line
  rebuild: null,           // the page builds itself again (language, scenario, stress)
};
export function path(rest) { return recordingPath(ctx.ds, rest); }

export async function startCommon() {
  try { await loadCatalog(); } catch (_) { /* crop.js strings show as keys */ }
  setLanguage(params.get('lang') || browserLanguage(), false);
}

// ------------------------------------------------------------------ small helpers
export function mmss(instant) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const total = Math.floor(instant / ctx.hz);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}
export const span = (a, b) => `${mmss(a)}–${mmss(b)}`;
export function kbd(k) { return h('kbd', { class: 'kbd', 'aria-hidden': 'true' }, k); }
export function fill(node, ...kids) { node.replaceChildren(...kids.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false)); }
export function sum(list, f) { return list.reduce((a, x) => a + f(x), 0); }
export function personName(p) {
  if (!p) return '';
  if (p.kind === 'new') return T('ch.new');
  if (p.kind === 'unknown') return T('ch.unknown');
  if (p.kind === 'stays') return T('ch.stays', { name: personName(p.person) });
  if (p.kind === 'not_person') return T('act.not_person');
  return p.label || T('name.person', { n: String(p.id) });
}
export function when(ts) {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? String(ts) : new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(d);
}
export function hash(x) { let v = 2166136261; for (const c of String(x)) { v ^= c.charCodeAt(0); v = Math.imul(v, 16777619); } return (v >>> 0) / 4294967296; }

// Thumbnails of a person.
// FAKE: the mock uses the server's representatives (clear detections spread over time and cameras).
// REAL RULE to implement: among the person's CLEAR detections, the medoids - the detections nearest the person's mean
// appearance vector - per camera, spread over time (the dense per-detection vectors already exist, so this costs
// almost nothing). Never an outlier: a thumbnail must look like the person the name stands for.
export function thumbsOf(p, k = 3) { return (p.thumbs || p.reps || []).map((d) => (typeof d === 'object' ? d.det : d)).slice(0, k); }

// ------------------------------------------------------------------ undo (snapshots of the page's fake state)
export function remember() { if (ctx.snapshot) ctx.history.push(ctx.snapshot()); }
export function undo() {
  const snap = ctx.history.pop();
  if (!snap || !ctx.restore) return;
  ctx.restore(snap);
  ctx.onResult && ctx.onResult(T('res.undone'), null, false);
}

// ------------------------------------------------------------------ images and the detection tool
export const VERDICTS = [
  // id, letter, label, hint
  ['fine', 'F', 'v.fine', 'v.fine_long'],
  ['not_object', 'P', 'v.not_object', null],
  ['mixed', 'M', 'v.mixed', null],
  ['bad_pose', 'B', 'v.bad_pose', 'v.bad_pose_long'],
  ['unusable', 'U', 'v.unusable', 'v.unusable_long'],
];
const SOMEONE_ELSE = ['someone_else', 'O', 'v.someone_else', 'v.someone_else_long'];
export let onSomeoneElse = null; // the page decides what "Someone else" opens
export function setSomeoneElse(fn) { onSomeoneElse = fn; }

export function cell(det, size = 'thumb', opts = {}) {
  const box = h('span', { class: `img-cell${opts.ring ? ' ring' : ''}`, 'data-det': String(det), 'data-orig': String(det) });
  if (opts.row !== undefined && opts.row !== null) box.dataset.row = String(opts.row);
  box.append(h('de-crop', { recording: ctx.ds, det: String(det), size, ...(opts.nocaption ? { nocaption: '' } : {}) }));
  const button = h('button', { type: 'button', class: 'v-btn', title: T('v.menu'), 'aria-label': T('v.menu'), 'aria-haspopup': 'menu',
    onclick: (e) => { e.stopPropagation(); openVerdicts(box, button); } }, '⚑');
  box.append(button);
  box.addEventListener('click', (e) => e.stopPropagation()); // a click on an image enlarges it; it never selects
  paintVerdict(box);
  return box;
}
// a plain image (inside a button: a chooser card, a chain node): no nested controls
export function thumb(det, cls = 'thumb-img') {
  const img = h('img', { class: cls, alt: t('crop.alt', { det }), loading: 'lazy', src: cropSource(ctx.ds, det, requestHeight('small')) });
  img.addEventListener('error', () => img.replaceWith(h('span', { class: 'crop-missing' }, t('crop.missing'))));
  return img;
}

function paintVerdict(box) {
  const det = Number(box.dataset.det);
  const v = ctx.verdicts.get(det);
  box.querySelector('.v-badge')?.remove();
  for (const [id] of VERDICTS) box.classList.remove(`v-${id}`);
  if (!v || v === 'fine') return;
  box.classList.add(`v-${v}`);
  box.append(h('span', { class: `v-badge ${v}` }, T(`v.badge.${v}`),
    h('button', { type: 'button', title: T('v.take_back'), 'aria-label': T('v.take_back'), onclick: (e) => { e.stopPropagation(); setVerdict(det, 'fine', box); } }, '✕')));
}
export function repaintVerdicts(det) { for (const box of document.querySelectorAll(`.img-cell[data-det="${det}"]`)) paintVerdict(box); paintDialogVerdict(); }

let vMenu = null;
function openVerdicts(box, opener) {
  if (vMenu) { hideMenu(vMenu); vMenu.remove(); vMenu = null; }
  const det = Number(box.dataset.det);
  const current = ctx.verdicts.get(det) || 'fine';
  const panel = h('div', { class: 'v-menu', role: 'menu', 'aria-label': T('v.menu') }, h('h3', {}, T('v.menu')));
  for (const item of [...VERDICTS, SOMEONE_ELSE]) {
    const [id, letter, label, hint] = item;
    if (id === 'someone_else') panel.append(h('hr'));
    panel.append(h('button', { type: 'button', role: 'menuitem', class: id === current ? 'current' : null, 'data-key': letter,
      onclick: () => { close(); act(id, det, box); } },
    h('span', { class: 'n' }, letter), h('span', {}, T(label)), hint ? h('small', {}, T(hint)) : null));
  }
  function close() { hideMenu(panel); panel.remove(); if (vMenu === panel) vMenu = null; }
  panel.addEventListener('keydown', (e) => {
    const b = panel.querySelector(`button[data-key="${e.key.toUpperCase()}"]`);
    if (b && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); e.stopPropagation(); b.click(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const list = [...panel.querySelectorAll('button')];
      const at = list.indexOf(document.activeElement);
      list[(at + (e.key === 'ArrowDown' ? 1 : -1) + list.length) % list.length].focus();
    }
  });
  (box.closest('dialog') || document.body).append(panel);
  const r = box.getBoundingClientRect();
  const high = panel.offsetHeight || 300;
  panel.style.left = `${Math.max(8, Math.min(r.left, innerWidth - 290))}px`;
  if (r.bottom + 4 + high <= innerHeight) panel.style.top = `${r.bottom + 4}px`;
  else if (r.top - 4 - high >= 0) panel.style.top = `${r.top - 4 - high}px`;
  else { panel.style.top = `${Math.max(8, innerHeight - high - 8)}px`; panel.style.left = `${r.right + 300 < innerWidth ? r.right + 8 : Math.max(8, r.left - 290)}px`; }
  vMenu = panel;
  menu(panel, opener);
  const watch = new MutationObserver(() => { if (panel.hidden) { watch.disconnect(); panel.remove(); if (vMenu === panel) vMenu = null; } });
  watch.observe(panel, { attributes: true, attributeFilter: ['hidden'] });
  (panel.querySelector('button.current') || panel.querySelector('button')).focus();
}

async function where(det) {
  const info = await caption(ctx.ds, det);
  return info ? { camera: info.camera, time: clockText(info.t, ctx.hz) } : { camera: '', time: '' };
}
export async function setVerdict(det, v, box = null) {
  const same = (ctx.verdicts.get(det) || 'fine') === v;
  if (!same) {
    remember();
    if (v === 'fine') ctx.verdicts.delete(det); else ctx.verdicts.set(det, v);
    repaintVerdicts(det);
  }
  const w = await where(det);
  const label = VERDICTS.find((x) => x[0] === v)[2];
  const text = v === 'fine' ? T('res.verdict_back', w) : T('res.verdict', { ...w, verdict: T(label) });
  ctx.onResult && ctx.onResult(text, box, !same);
}
function act(id, det, box) {
  if (id === 'someone_else') { onSomeoneElse && onSomeoneElse(det, box); return; }
  setVerdict(det, id, box);
}

// The image a key acts on: the enlarged one (crop.js's dialog), else the one under the pointer (looked up at the
// moment of the key from the last pointer position, so re-drawn pages and dialogs never leave a stale "hover"), else
// the one with focus.
let pointer = { x: -1, y: -1, at: 0 };
document.addEventListener('pointermove', (e) => { pointer = { x: e.clientX, y: e.clientY, at: performance.now() }; }, { passive: true, capture: true });
document.addEventListener('pointerover', (e) => {
  for (const c of document.querySelectorAll('.img-cell.hot')) c.classList.remove('hot');
  e.target.closest && e.target.closest('.img-cell')?.classList.add('hot');
}, { passive: true, capture: true });
function dialogDet() {
  const dialog = document.querySelector('dialog.crop-dialog[open]');
  if (!dialog) return null;
  const src = dialog.querySelector('img')?.getAttribute('src') || '';
  const m = /[?&]det=(\d+)/.exec(src);
  return m ? Number(m[1]) : null;
}
function paintDialogVerdict() {
  const dialog = document.querySelector('dialog.crop-dialog[open]');
  if (!dialog) return;
  dialog.querySelector('.dialog-verdict')?.remove();
  const det = dialogDet();
  const v = det !== null ? ctx.verdicts.get(det) : null;
  if (v && v !== 'fine') dialog.querySelector('.crop-dialog-bar')?.prepend(h('span', { class: `v-badge dialog-verdict ${v}` }, T(`v.badge.${v}`)));
}
export function targetImage() {
  const det = dialogDet();
  if (det !== null) return { det, box: null, dialog: true };
  if (pointer.x >= 0) {
    const under = document.elementFromPoint(pointer.x, pointer.y);
    const box = under && under.closest && under.closest('.img-cell');
    if (box) return { det: Number(box.dataset.det), box };
  }
  const a = document.activeElement && document.activeElement.closest && document.activeElement.closest('.img-cell');
  if (a) return { det: Number(a.dataset.det), box: a };
  // a prompt about one detection: the keys act on it without pointing at it
  const asked = document.querySelector('.img-cell.asked');
  if (asked) return { det: Number(asked.dataset.det), box: asked };
  return null;
}

// Only typing into a text field keeps the keys; a focused checkbox (the enlarged view's "Show the pose" takes focus
// when it opens) or button does not - that is why the owner's keys did nothing inside the enlarged view.
export function typing(target) {
  if (!target || !target.closest) return false;
  if (target.closest('textarea, select, [contenteditable="true"]')) return true;
  const input = target.closest('input');
  return Boolean(input) && !['checkbox', 'radio', 'button', 'submit', 'range'].includes(input.type);
}
// verdict letters, everywhere (also inside dialogs and the split view); the page's own keys run after this
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
  if (typing(e.target)) return;
  if (document.querySelector('dialog.help-sheet[open]')) return;
  const key = (e.key || '').toUpperCase();
  const item = [...VERDICTS, SOMEONE_ELSE].find((x) => x[1] === key);
  if (item) {
    const target = targetImage();
    if (!target) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (item[0] === 'someone_else' && target.dialog) document.querySelector('dialog.crop-dialog[open]')?.close();
    act(item[0], target.det, target.box);
    return;
  }
  if (key === 'V') {
    const target = targetImage();
    if (target && target.box) { e.preventDefault(); e.stopImmediatePropagation(); openVerdicts(target.box, target.box.querySelector('.v-btn')); }
    return;
  }
  if (key === ',' || key === '.' || key === '<' || key === '>') {
    const target = targetImage();
    if (target && target.box) {
      e.preventDefault();
      e.stopImmediatePropagation();
      stepImage(target.box, (key === ',' || key === '<' ? -1 : 1) * (e.shiftKey || key === '<' || key === '>' ? 10 : 1));
    }
  }
}, true);
// a verdict on the enlarged image shows in the dialog's bar
new MutationObserver(() => paintDialogVerdict()).observe(document.documentElement, { subtree: true, attributes: true, attributeFilter: ['open'] });

// , and . : the image steps along its own tracklet (GET work/step)
async function stepImage(box, by) {
  const det = Number(box.dataset.det);
  let info;
  try { info = await get(`${path('/work/step')}?det=${det}&by=${by}`); } catch (_) { return; }
  if (info.det === det) return;
  box.dataset.det = String(info.det);
  box.querySelector('de-crop').setAttribute('det', String(info.det));
  const off = (Number(box.dataset.offset) || 0) + by;
  box.dataset.offset = String(off);
  box.querySelector('.step-chip')?.remove();
  const text = off > 0 ? `+${off}` : String(off);
  if (info.det !== Number(box.dataset.orig)) box.append(h('span', { class: 'step-chip', title: T('v.stepped', { n: text }) }, text));
  paintVerdict(box);
}

// ------------------------------------------------------------------ the ONE person chooser
// chooser({title, about: {t0, t1, camera, exclude}, suggested: [person], pool: [person], extras: [choice],
//          onPick(choice), onCancel, picked}) -> element
// A choice is a person ({id, label, t0, t1, cameras, reps}), {kind: 'new'}, {kind: 'unknown'}, or an extra
// ({kind: 'stays', person} / {kind: 'part', k} in the split view).
// Order: the machine's suggestions as cards (3 thumbnails, name, when seen, one plain reason); "Show more" extends
// the ranked list; the search box (name or #number); quick filters; then the fixed choices.
// Keys: 1-8 pick the visible cards (while the search box is empty), 9 = a new person, 0 = I don't know yet;
// typing searches; Esc cancels.
const FIRST = 3;
const MORE = 6;
export function chooser(o) {
  const about = o.about || {};
  const exclude = new Set(o.about?.exclude || []);
  const seenIds = new Set();
  const ranked = [];
  for (const p of [...(o.suggested || []), ...(o.pool || [])]) {
    if (!p || exclude.has(p.id) || seenIds.has(p.id)) continue;
    seenIds.add(p.id);
    ranked.push(p);
  }
  const likely = ranked.filter((p) => p.likely);
  const others = ranked.filter((p) => !p.likely);
  let shown = FIRST;
  let othersShown = 0;
  const filters = { time: false, camera: false };
  const root = h('div', { class: `chooser${o.compact ? ' compact' : ''}`, role: 'group', 'aria-label': o.title });
  const input = h('input', { type: 'search', class: 'ch-search', placeholder: T('ch.search'), 'aria-label': T('ch.search') });
  const cards = h('div', { class: 'ch-cards' });
  const moreRow = h('div', { class: 'ch-more' });
  const chip = (key, label) => h('button', { type: 'button', class: 'chip', 'aria-pressed': 'false', onclick: (e) => {
    filters[key] = !filters[key]; e.currentTarget.setAttribute('aria-pressed', String(filters[key])); e.currentTarget.classList.toggle('on', filters[key]); draw(); } }, label);
  const overlapsTime = (p) => about.t0 === undefined || (p.t0 <= about.t1 + 50 && about.t0 - 50 <= p.t1);
  const inCamera = (p) => !about.camera || (p.cameras || []).includes(about.camera);
  function pass(p) { return (!filters.time || overlapsTime(p)) && (!filters.camera || inCamera(p)); }
  function reason(p) {
    // FAKE: one plain reason per candidate (the server will say why: 3D position, appearance, time)
    if (p.reason) return p.reason;
    if (about.camera && (p.cameras || []).includes(about.camera) && p.t1 < about.t0) return T('ch.why.before', { camera: about.camera, time: mmss(p.t1) });
    if (overlapsTime(p)) return T('ch.why.where', { time: mmss(Math.max(p.t0, about.t0 ?? p.t0)) });
    return T('ch.why.looks');
  }
  let visible = [];
  function card(p, k) {
    return h('button', { type: 'button', class: `ch-card${p.likely ? ' likely' : ''}${o.picked && o.picked.id === p.id ? ' picked' : ''}`, onclick: () => o.onPick(p) },
      k < 8 ? kbd(String(k + 1)) : h('span', { class: 'kbd-space' }),
      h('span', { class: 'ch-thumbs' }, thumbsOf(p, o.compact ? 2 : 3).map((d) => thumb(d))),
      h('span', { class: 'ch-who' }, h('strong', {}, personName(p)), h('small', {}, `${span(p.t0, p.t1)}`), h('small', { class: 'ch-why' }, reason(p))));
  }
  function row(p) { // the long tail: one line, one thumbnail
    return h('button', { type: 'button', class: 'ch-line', onclick: () => o.onPick(p) }, thumb(thumbsOf(p, 1)[0], 'thumb-img tiny'),
      h('strong', {}, personName(p)), h('small', {}, span(p.t0, p.t1)));
  }
  async function draw() {
    const q = input.value.trim().toLowerCase();
    if (q) {
      const num = q.replace(/^#/, '');
      let found = ranked.filter((p) => pass(p) && (String(p.id).startsWith(num) || (p.label || '').toLowerCase().includes(q)));
      if (!found.length && /^\d+$/.test(num) && !ctx.stress && o.searchServer) found = (await o.searchServer(num)).filter((p) => !exclude.has(p.id));
      visible = found.slice(0, 8);
      fill(cards, visible.length ? visible.map(card) : h('p', { class: 'muted' }, T('ch.none')));
      fill(moreRow, found.length > 8 ? h('span', { class: 'muted' }, T('ch.more_found', { count: found.length - 8 })) : null);
      return;
    }
    const pool = likely.length ? likely.filter(pass) : ranked.filter(pass);
    visible = pool.slice(0, shown);
    fill(cards, visible.map(card));
    const rest = pool.length - visible.length;
    const tail = likely.length ? others.filter(pass) : [];
    fill(moreRow,
      rest > 0 ? h('button', { type: 'button', class: 'linkish', onclick: () => { shown += MORE; draw(); } }, T('ch.show_more', { count: Math.min(MORE, rest), left: rest }), kbd('+')) : null,
      tail.length ? h('span', { class: 'muted' }, T('ch.others', { count: tail.length })) : null,
      tail.length && othersShown === 0 ? h('button', { type: 'button', class: 'linkish', onclick: () => { othersShown = 20; draw(); } }, T('ch.browse')) : null,
      othersShown ? h('div', { class: 'ch-lines' }, tail.slice(0, othersShown).map(row),
        tail.length > othersShown ? h('button', { type: 'button', class: 'linkish', onclick: () => { othersShown += 20; draw(); } }, T('ch.show_more_lines', { count: Math.min(20, tail.length - othersShown) })) : null) : null);
  }
  const fixed = h('div', { class: 'ch-fixed' },
    (o.extras || []).map((x) => h('button', { type: 'button', class: `button${o.picked && o.picked.kind === x.kind && o.picked.k === x.k ? ' primary' : ''}`, onclick: () => o.onPick(x) }, personName(x) || x.text)),
    o.noNew ? null : h('button', { type: 'button', class: 'button', onclick: () => o.onPick({ kind: 'new' }) }, kbd('9'), T('ch.new')),
    h('button', { type: 'button', class: 'button', onclick: () => o.onPick({ kind: 'unknown' }) }, kbd('0'), T('ch.unknown')),
    o.onCancel ? h('button', { type: 'button', class: 'linkish', onclick: o.onCancel }, T('pv.cancel'), kbd('Esc')) : null);
  root.append(
    h('div', { class: 'ch-head' }, h('strong', {}, o.title), input,
      h('span', { class: 'chips' }, chip('time', T('ch.f.time')), about.camera ? chip('camera', T('ch.f.camera', { camera: about.camera })) : null),
      likely.length ? h('span', { class: 'muted small-text' }, T('ch.counts', { likely: likely.length, total: ranked.length })) : null),
    cards, moreRow, fixed);
  let timer = null;
  input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(draw, 120); });
  root.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const inSearch = e.target === input;
    if (/^[0-9]$/.test(e.key) && (!inSearch || !input.value)) {
      e.preventDefault(); e.stopPropagation();
      if (e.key === '9') { if (!o.noNew) o.onPick({ kind: 'new' }); return; }
      if (e.key === '0') { o.onPick({ kind: 'unknown' }); return; }
      const p = visible[Number(e.key) - 1];
      if (p) o.onPick(p);
      return;
    }
    if ((e.key === '+' || e.key === '=') && !input.value) { e.preventDefault(); e.stopPropagation(); shown += MORE; draw(); return; }
    if (e.key === 'Escape' && o.onCancel) { e.preventDefault(); e.stopPropagation(); o.onCancel(); return; }
    if (e.key === 'ArrowDown' && inSearch) { e.preventDefault(); cards.querySelector('button')?.focus(); }
  });
  draw();
  root.focusFirst = () => input.focus({ preventScroll: true });
  return root;
}

// ------------------------------------------------------------------ the chain
// chain = {nodes: [{det, label, row}], links: [{kind: 'human' | 'machine', rel: 'same' | 'different', who, when,
//          strength}], closing: 'same' | 'different', need} - link i joins node i and node i+1; the closing link (the
// new answer) joins the last node back to the first.
// A chain with a machine link is NOT blocking: its weakest machine link is pre-selected ("gives way by itself"); the
// person may pick one of the people's answers instead. A chain of people's answers alone blocks until `need` links
// are picked; when one pick does not open it, the chain stays, updated, and asks again.
// Long chains are collapsed to their ends plus the links that may give way.
export function chainView(chain, onChange) {
  const st = chain.state || (chain.state = { picks: [], expanded: false, auto: null });
  const machine = chain.links.map((l, i) => [l, i]).filter(([l]) => l.kind === 'machine');
  if (machine.length && !st.picks.length && st.auto === null) {
    st.auto = machine.reduce((a, b) => ((b[0].strength ?? 1) < (a[0].strength ?? 1) ? b : a))[1];
  }
  const picks = st.picks.length ? st.picks : st.auto !== null ? [st.auto] : [];
  const need = machine.length ? 1 : chain.need || 1;
  const ready = picks.length >= need;
  const text = (l) => (l.kind === 'machine' ? T('d.machine') : l.rel === 'same' ? T('d.same', { who: l.who }) : T('d.different', { who: l.who }));
  const box = h('div', { class: `chain-box${ready ? ' open' : ''}`, role: 'group', 'aria-label': T('d.title') });
  // a long chain shows its ends, the link that gives way and the answers likeliest to be wrong (`suspect`)
  const mayGive = (l, i) => l.suspect || i === st.auto;
  const n = chain.links.length;
  const row = h('div', { class: 'chain' });
  const node = (k) => h('button', { type: 'button', class: `chain-node${k === 0 ? ' mine' : ''}`, onclick: () => chain.onNode && chain.onNode(chain.nodes[k]) },
    thumb(chain.nodes[k].det), h('span', { class: 'muted' }, chain.nodes[k].label));
  const link = (l, i) => {
    const picked = picks.includes(i);
    return h('button', { type: 'button', class: `chain-link ${l.kind} ${l.rel}${picked ? ' picked' : ''}${i === st.auto && picked ? ' auto' : ''}`, 'aria-pressed': String(picked),
      onclick: () => {
        if (l.kind === 'machine' && i !== st.auto) return;
        if (i === st.auto && !st.picks.length) return; // already the one that gives way
        const at = st.picks.indexOf(i);
        if (at >= 0) st.picks.splice(at, 1); else { if (machine.length) st.picks = [i]; else st.picks.push(i); }
        if (machine.length && !st.picks.length) st.auto = machine.reduce((a, b) => ((b[0].strength ?? 1) < (a[0].strength ?? 1) ? b : a))[1];
        onChange && onChange();
      } },
    h('span', {}, text(l)), h('span', { class: 'line' }), h('span', {}, l.kind === 'machine' ? (i === st.auto ? T('d.machine_gives') : T('d.machine_note')) : l.when || ''));
  };
  const collapse = n > 5 && !st.expanded;
  let hidden = 0;
  let hiddenKinds = { human: 0, machine: 0 };
  const flush = () => {
    if (!hidden) return;
    const count = hidden;
    row.append(h('button', { type: 'button', class: 'chain-elided', onclick: () => { st.expanded = true; onChange && onChange(); } },
      T('d.elided', { count }), h('small', {}, T('d.elided_kinds', { machine: hiddenKinds.machine, human: hiddenKinds.human }))));
    hidden = 0; hiddenKinds = { human: 0, machine: 0 };
  };
  row.append(node(0));
  chain.links.forEach((l, i) => {
    const keep = !collapse || i === 0 || i === n - 1 || mayGive(l, i) || picks.includes(i);
    if (!keep) { hidden += 1; hiddenKinds[l.kind] += 1; return; }
    flush();
    row.append(link(l, i), node(i + 1));
  });
  flush();
  row.append(h('span', { class: 'chain-link new' }, h('span', {}, chain.closing === 'same' ? T('d.new_same') : T('d.new_different')), h('span', { class: 'line' }), h('span', {}, T('d.you_now'))),
    h('span', { class: 'chain-node mine back', 'aria-hidden': 'true' }, thumb(chain.nodes[0].det), h('span', { class: 'muted' }, chain.nodes[0].label)));
  const head = machine.length ? T('d.title_machine') : T('d.title');
  let how;
  if (machine.length && !st.picks.length) how = T('d.how_machine');
  else if (ready) how = T('d.picked', { links: picks.map((i) => `“${text(chain.links[i])}”`).join(', ') });
  else if (picks.length) how = T('d.again', { count: need - picks.length });
  else how = T('d.how');
  fill(box, h('h4', {}, machine.length ? '⛓ ' : '⛔ ', head), h('p', {}, how), row,
    collapse || !st.expanded || n <= 5 ? null : h('button', { type: 'button', class: 'linkish', onclick: () => { st.expanded = false; onChange && onChange(); } }, T('d.collapse')));
  box.dataset.ready = ready ? '1' : '0';
  box.dataset.pickText = picks.map((i) => text(chain.links[i])).join(', ');
  return box;
}

// ------------------------------------------------------------------ the split view (a tracklet or a camera lane)
// splitView({rows (one camera, time order), person, mode: 'split' | 'look', zoomAt, preset, pool, suggested,
//            onCommit(plan), onCancel, onPreview(plan) -> Promise<element|null>})
// The strip runs across the lane: tracklet boundaries are ticks, time gaps thin breaks; 🔍 between two images zooms.
// Marks ("Starts here") cut the lane into PARTS; each part is painted with a LABEL (A, B, ...), and each label is
// answered with the person chooser. Parts that look alike get the same label (FAKE pre-fill); NOTHING is assumed
// about which part keeps the person - the pre-fill is only a suggestion. "No change - one person all the way"
// confirms the stretch that was looked at.
const STRIP_N = 12;
const LABEL_COLORS = ['#2f6fcb', '#c2410c', '#15803d', '#7e22ce', '#b45309', '#0e7490', '#be185d', '#4d7c0f'];
export function splitView(o) {
  const rows = o.rows;
  const person = o.person;
  const st = o.state || { marks: new Map(), window: null, stack: [], labels: null, parts: null, brush: 0, choosing: null, loaded: new Map() };
  o.state = st;
  const root = h('div', { class: `strip-panel${o.mode === 'look' ? ' look' : ''}` });
  const stripBox = h('div', {}, h('p', { class: 'muted' }, T('mock.loading')));
  const partsBox = h('div', { class: 'parts-box' });
  const pvBox = h('div', { class: 'pv-slot' });
  const total = sum(rows, (r) => r.n);
  const lane = rows.length > 1;
  const cam = rows[0].camera;
  const t0 = Math.min(...rows.map((r) => r.t0));
  const t1 = Math.max(...rows.map((r) => r.t1));
  const whole = () => rows.map((r, k) => ({ k, lo: r.lo, hi: r.hi }));
  if (!st.window) st.window = whole();

  async function fetchSegment(seg, n) {
    const r = rows[seg.k];
    const k = Math.max(2, n);
    const key = `${r.tl}:${seg.lo}:${seg.hi}:${k}`;
    let data = st.loaded.get(key);
    if (!data) {
      try { data = await get(`${path('/work/strip')}?tracklet=${r.tl}&lo=${seg.lo}&hi=${seg.hi}&n=${Math.min(60, k)}`); } catch (_) { data = null; }
      if (data) st.loaded.set(key, data);
    }
    if (!data) return [];
    let dets = data.dets.map((d) => ({ ...d, k: seg.k, row: r.id }));
    if (n === 1) dets = [dets[Math.floor(dets.length / 2)]];
    return dets;
  }
  // allocate STRIP_N images over the window's segments, proportional to their length (largest remainder)
  async function loadWindow() {
    const segs = st.window.filter((s) => s.hi >= s.lo);
    const lens = segs.map((s) => s.hi - s.lo + 1);
    const all = sum(lens, (x) => x);
    const budget = Math.min(STRIP_N, all);
    const share = lens.map((x) => (x / all) * budget);
    const give = share.map(Math.floor);
    let left = budget - sum(give, (x) => x);
    share.map((x, i) => [x - Math.floor(x), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { give[i] += 1; left -= 1; } });
    const parts = await Promise.all(segs.map((s, i) => (give[i] ? fetchSegment(s, Math.min(give[i], s.hi - s.lo + 1)) : Promise.resolve([]))));
    const skipped = segs.map((s, i) => (give[i] ? 0 : 1));
    let list = [];
    parts.forEach((dets, i) => { list.push(...dets.map((d) => ({ ...d, segSkippedBefore: 0 }))); if (skipped[i] && list.length) list[list.length - 1].skippedAfter = (list[list.length - 1].skippedAfter || 0) + 1; });
    // a mark inside the window is always shown, whatever the sampling picked
    for (const m of st.marks.values()) {
      if (list.some((d) => d.det === m.det)) continue;
      if (!segs.some((sg) => sg.k === m.k && m.i >= sg.lo && m.i <= sg.hi)) continue;
      list.push({ det: m.det, i: m.i, t: m.t, k: m.k, row: rows[m.k].id });
    }
    list = list.sort((a, b) => (a.k - b.k) || (a.i - b.i));
    st.dets = st.dets || new Map();
    for (const d of list) st.dets.set(d.det, d);
    return { list, segs, all };
  }
  async function drawStrip() {
    fill(stripBox, h('p', { class: 'muted' }, T('mock.loading')));
    const { list, all } = await loadWindow();
    const cells = [];
    list.forEach((d, idx) => {
      const li = h('li', { class: 'strip-cell' }, cell(d.det, 'thumb', { row: d.row }));
      if (o.mode !== 'look' && !(d.k === 0 && d.i === rows[0].lo)) {
        const badge = h('span', { class: 'badge warn' }, T('sp.marked'));
        const mark = h('button', { type: 'button', class: 'button small mark', title: T('sp.mark_title') }, T('sp.mark'));
        const paint = () => {
          const on = st.marks.has(d.det);
          li.classList.toggle('marked', on);
          mark.classList.toggle('primary', on);
          mark.setAttribute('aria-pressed', String(on));
          if (on) li.prepend(badge); else badge.remove();
        };
        mark.addEventListener('click', () => {
          if (st.marks.has(d.det)) st.marks.delete(d.det); else st.marks.set(d.det, { det: d.det, k: d.k, i: d.i, t: d.t });
          st.parts = null;
          paint(); drawParts();
        });
        li.append(mark);
        paint();
      }
      cells.push(li);
      const next = list[idx + 1];
      if (!next) return;
      if (next.k === d.k && next.i - d.i > 1) {
        cells.push(h('li', { class: 'strip-gap' }, h('button', { type: 'button', class: 'button small zoom', title: T('sp.zoom_title'),
          onclick: () => { st.stack.push(st.window); st.window = [{ k: d.k, lo: d.i, hi: next.i }]; drawStrip(); } }, '🔍', h('span', { class: 'small-text' }, T('sp.zoom', { count: next.i - d.i - 1 })))));
      } else if (next.k !== d.k) {
        const between = next.k - d.k - 1;
        const gap = next.t - d.t > 20;
        cells.push(h('li', { class: `strip-tick${gap ? ' gap' : ''}`, title: gap ? T('sp.gap', { s: Math.round((next.t - d.t) / ctx.hz) }) : T('sp.boundary') },
          h('button', { type: 'button', class: 'tick-btn', title: T('sp.zoom_title'), onclick: () => {
            st.stack.push(st.window);
            const w = [{ k: d.k, lo: d.i, hi: rows[d.k].hi }];
            for (let k = d.k + 1; k < next.k; k += 1) w.push({ k, lo: rows[k].lo, hi: rows[k].hi });
            w.push({ k: next.k, lo: rows[next.k].lo, hi: next.i });
            st.window = w;
            drawStrip();
          } }, between > 0 ? `+${between}` : '')));
      }
    });
    const first = list[0];
    const last = list[list.length - 1];
    fill(stripBox,
      h('div', { class: 'nav' },
        h('span', { class: 'muted' }, first && last ? T('sp.spread', { count: list.length, from: clockText(first.t, ctx.hz), to: clockText(last.t, ctx.hz), all }) : ''),
        st.stack.length ? h('button', { type: 'button', class: 'button small', onclick: () => { st.window = st.stack.pop(); drawStrip(); } }, T('sp.zoom_out')) : null,
        st.stack.length ? h('button', { type: 'button', class: 'button small', onclick: () => { st.window = whole(); st.stack = []; drawStrip(); } }, T('sp.whole')) : null),
      h('ol', { class: 'strip work-strip' }, cells));
    if (st.marks.size) drawParts(); // the parts' thumbnails come from the images just loaded
  }
  function zoomAround(det) {
    // open zoomed around a detection (a suggested change point)
    const k = rows.findIndex((r) => r.samples.includes(det) || r.atDet === det);
    const r = rows[k >= 0 ? k : 0];
    const i = r.atIndex ?? Math.floor((r.lo + r.hi) / 2);
    st.stack.push(st.window);
    st.window = [{ k: k >= 0 ? k : 0, lo: Math.max(r.lo, i - 24), hi: Math.min(r.hi, i + 24) }];
  }
  // parts between marks, across the lane
  function computeParts() {
    const marks = [...st.marks.values()].sort((a, b) => (a.k - b.k) || (a.i - b.i));
    const cuts = [{ k: 0, i: rows[0].lo, t: rows[0].t0 }, ...marks];
    const parts = cuts.map((c, j) => {
      const end = cuts[j + 1];
      let n = 0;
      for (let k = c.k; k <= (end ? end.k : rows.length - 1); k += 1) {
        const lo = k === c.k ? c.i : rows[k].lo;
        const hi = end && k === end.k ? end.i - 1 : rows[k].hi;
        if (hi >= lo) n += hi - lo + 1;
      }
      const ta = c.t;
      const tb = end ? end.t - 1 : t1;
      const thumbs = [...(st.dets || new Map()).values()].filter((d) => d.t >= ta && d.t <= tb).map((d) => d.det);
      return { j, from: c, to: end || null, n, t0: ta, t1: tb, thumbs: [thumbs[0], thumbs[Math.floor(thumbs.length / 2)], thumbs[thumbs.length - 1]].filter((x, i, a) => x !== undefined && a.indexOf(x) === i) };
    });
    // FAKE: parts that look alike get the same label; the real rule compares the parts' geometry and appearance
    if (!st.labels) {
      st.labels = [{ choice: { kind: 'stays', person }, suggested: true }, { choice: o.suggestFor ? o.suggestFor() : { kind: 'unknown' }, suggested: true }];
    }
    parts.forEach((p, j) => { p.label = st.partLabels && st.partLabels[j] !== undefined ? st.partLabels[j] : j % 2; });
    st.partLabels = parts.map((p) => p.label);
    return parts;
  }
  function labelChip(li, small = false) {
    const L = st.labels[li];
    const chipEl = h('span', { class: `label-chip${small ? ' small' : ''}` }, h('b', {}, String.fromCharCode(65 + li)));
    chipEl.style.setProperty('--lc', LABEL_COLORS[li % LABEL_COLORS.length]);
    if (!small) chipEl.append(` ${personName(L.choice)}`, L.suggested ? h('small', {}, ` · ${T('sp.suggested')}`) : null);
    return chipEl;
  }
  function drawParts() {
    if (o.mode === 'look') { fill(partsBox); fill(pvBox); return; }
    if (!st.marks.size) {
      fill(partsBox);
      fill(pvBox, h('div', { class: 'preview' }, h('p', { class: 'muted' }, T('sp.no_marks')),
        h('div', { class: 'pv-buttons' },
          h('button', { type: 'button', class: 'button', onclick: () => o.onCommit && o.onCommit({ none: true }) }, kbd('5'), T('sp.no_change')),
          h('button', { type: 'button', class: 'button', onclick: () => o.onCancel && o.onCancel() }, T('pv.cancel'), kbd('Esc')))));
      return;
    }
    const parts = computeParts();
    st.parts = parts;
    const palette = h('div', { class: 'palette', role: 'radiogroup', 'aria-label': T('sp.palette') },
      h('span', { class: 'muted' }, T('sp.paint')),
      st.labels.map((L, li) => h('span', { class: `pal${st.brush === li ? ' on' : ''}` },
        h('button', { type: 'button', class: 'pal-pick', role: 'radio', 'aria-checked': String(st.brush === li), title: T('sp.brush_title'), onclick: () => { st.brush = li; drawParts(); } }, kbd(String(li + 1)), labelChip(li)),
        h('button', { type: 'button', class: 'linkish', onclick: () => { st.choosing = li; drawParts(); } }, T('sp.change')))),
      st.labels.length < 6 ? h('button', { type: 'button', class: 'linkish', onclick: () => { st.labels.push({ choice: { kind: 'unknown' }, suggested: false }); st.brush = st.labels.length - 1; st.choosing = st.brush; drawParts(); } }, T('sp.add_label')) : null);
    const list = h('div', { class: 'parts' }, parts.map((p) => {
      const b = h('button', { type: 'button', class: 'part', title: T('sp.part_title'), onclick: () => { st.partLabels[p.j] = st.brush; drawParts(); } },
        labelChip(p.label, true),
        h('span', { class: 'part-thumbs' }, p.thumbs.slice(0, parts.length > 6 ? 1 : 3).map((d) => thumb(d))),
        h('span', { class: 'part-txt' }, h('strong', {}, T('sp.part', { k: p.j + 1 })), h('small', {}, `${span(p.t0, p.t1)} · ${N('dets', p.n)}`)));
      b.style.setProperty('--lc', LABEL_COLORS[p.label % LABEL_COLORS.length]);
      return b;
    }));
    const choosing = st.choosing !== null && st.choosing !== undefined ? chooser({
      title: T('sp.label_who', { label: String.fromCharCode(65 + st.choosing) }), compact: true,
      about: { t0, t1, camera: cam, exclude: [person.id] }, suggested: o.suggested, pool: o.pool,
      extras: [{ kind: 'stays', person }, ...st.labels.map((L, li) => (li !== st.choosing ? { kind: 'label', k: li, text: T('sp.same_as_label', { label: String.fromCharCode(65 + li) }) } : null)).filter(Boolean)],
      onPick: (c) => {
        if (c.kind === 'label') { st.partLabels = st.partLabels.map((x) => (x === st.choosing ? c.k : x)); st.labels[st.choosing] = { choice: { kind: 'unknown' }, suggested: false }; }
        else st.labels[st.choosing] = { choice: c, suggested: false };
        st.choosing = null; drawParts();
      },
      onCancel: () => { st.choosing = null; drawParts(); },
    }) : null;
    fill(partsBox, h('h4', {}, T('sp.parts_title', { count: parts.length })), palette, choosing, list, afterLanes(parts));
    if (choosing) choosing.focusFirst();
    drawPreview(parts);
  }
  // the lanes after the edit: one per label (person), so an A-B-A-B lane can be judged before it is committed
  function afterLanes(parts) {
    const used = [...new Set(parts.map((p) => p.label))];
    const width = Math.max(1, t1 - t0);
    return h('div', { class: 'after' }, h('span', { class: 'muted small-text' }, T('sp.after')),
      used.map((li) => {
        const bar = h('div', { class: 'after-bar' });
        for (const p of parts.filter((x) => x.label === li)) {
          const seg = h('span', { class: 'after-seg' });
          seg.style.left = `${(100 * (p.t0 - t0)) / width}%`;
          seg.style.width = `${Math.max(0.6, (100 * (p.t1 - p.t0)) / width)}%`;
          seg.style.background = LABEL_COLORS[li % LABEL_COLORS.length];
          bar.append(seg);
        }
        return h('div', { class: 'after-row' }, h('span', { class: 'after-name' }, labelChip(li, true), ` ${personName(st.labels[li].choice)} · ${cam}`), bar);
      }));
  }
  async function drawPreview(parts) {
    const byLabel = new Map();
    for (const p of parts) { if (!byLabel.has(p.label)) byLabel.set(p.label, []); byLabel.get(p.label).push(p.j + 1); }
    const lines = [...byLabel.entries()].map(([li, ks]) => T('sp.goes', { parts: ks.join(', '), count: ks.length, who: personName(st.labels[li].choice) }));
    const head = T('sp.preview', { camera: cam, from: mmss(t0), to: mmss(t1), marks: T('sp.marks', { count: st.marks.size }), parts: parts.length });
    const commit = h('button', { type: 'button', class: 'button primary pv-commit', onclick: () => o.onCommit && o.onCommit({ parts, labels: st.labels, marks: [...st.marks.values()] }) }, T('pv.commit'), kbd('Enter'));
    const box = h('div', { class: 'preview' }, h('p', { class: 'will' }, head), h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))));
    const server = o.onPreview ? await o.onPreview({ parts, marks: [...st.marks.values()] }) : null;
    if (server) box.append(server);
    box.append(h('div', { class: 'pv-buttons' }, commit,
      h('button', { type: 'button', class: 'button', onclick: () => { st.marks.clear(); st.parts = null; drawStrip(); drawParts(); } }, T('sp.clear_marks')),
      h('button', { type: 'button', class: 'button', onclick: () => o.onCancel && o.onCancel() }, T('pv.cancel'), kbd('Esc'))));
    fill(pvBox, box);
  }
  // keys inside the split view: digits choose the brush, 5 = no change when nothing is marked
  root.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || (e.target.closest && e.target.closest('input, .chooser'))) return;
    if (/^[1-6]$/.test(e.key) && st.parts && st.labels && Number(e.key) <= st.labels.length) { e.preventDefault(); e.stopPropagation(); st.brush = Number(e.key) - 1; drawParts(); }
    else if (e.key === '5' && !st.marks.size && o.mode !== 'look') { e.preventDefault(); e.stopPropagation(); o.onCommit && o.onCommit({ none: true }); }
  });
  if (o.preset) {
    // FAKE: a preset for the stress case and the A-B-A-B example (marks spread evenly over the lane)
    for (const m of o.preset.marks) st.marks.set(m.det, m);
    if (o.preset.partLabels) { st.partLabels = o.preset.partLabels; st.labels = o.preset.labels; }
    o.preset = null;
  }
  if (o.zoomAt !== undefined && o.zoomAt !== null && !st.zoomed) { zoomAround(o.zoomAt); st.zoomed = true; }
  const title = o.mode === 'look' ? T('sp.look', { camera: cam, from: mmss(t0), to: mmss(t1), dets: N('dets', total) })
    : T(lane ? 'sp.title_lane' : 'sp.title', { camera: cam, from: mmss(t0), to: mmss(t1), dets: N('dets', total), tracklets: N('tracklets', rows.length) });
  root.append(...[h('h4', {}, title), o.mode === 'look' ? null : h('p', { class: 'how' }, T('sp.how')),
    o.why ? h('p', { class: 'suggestion' }, o.why) : null, stripBox, partsBox, pvBox].filter(Boolean));
  drawStrip();
  drawParts();
  return root;
}

// ------------------------------------------------------------------ the "?" sheet
export function helpSheet(extra = []) {
  const row = (keys, text) => [h('dt', {}, keys.map((k) => h('kbd', {}, k))), h('dd', {}, T(text))];
  const box = h('dialog', { class: 'panel-dialog help-sheet', 'aria-label': T('help.title') },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, T('help.title')),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, T('help.close'))),
    h('h3', {}, T('help.image')),
    h('dl', {}, VERDICTS.map(([, letter, label]) => row([letter], label)), row(['O'], 'v.someone_else'), row(['V'], 'help.k.v')),
    h('p', { class: 'muted small-text' }, T('help.image_how')),
    h('h3', {}, T('help.select')),
    h('dl', {}, row(['↑', '↓'], 'help.k.updown'), row(['Space'], 'help.k.space'), row(['Shift', 'click'], 'help.k.shift'),
      row(['A'], 'help.k.all'), row(['W'], 'help.k.track'), row(['E'], 'help.k.camera'), row(['→', '←'], 'help.k.fold'), row(['Esc'], 'help.k.esc')),
    h('h3', {}, T('help.act')),
    h('dl', {}, row(['1', '2', '3'], 'help.k.digits'), row(['1', '…', '8'], 'help.k.chooser'), row(['9', '0'], 'help.k.chooser_fixed'),
      row(['Enter'], 'help.k.enter'), row(['Z'], 'help.k.undo'), row(['J', 'R'], 'help.k.identity'), ...extra.map(([k, txt]) => row(k, txt))),
    h('h3', {}, T('help.look')),
    h('dl', {}, row(['K'], 'help.k.k'), row(['C'], 'help.k.c'), row(['L'], 'help.k.l'), row([',', '.'], 'help.k.step'),
      row(['T'], 'help.k.t'), row(['I'], 'help.k.i'), row(['?'], 'help.k.help')));
  modal(box);
}

// ------------------------------------------------------------------ the banner (the mock's own) and MOCK CONTROL
export function banner({ scenarios = true, stress = true, extra = null } = {}) {
  const box = document.getElementById('banner');
  const lang = h('select', { 'aria-label': T('mock.language'), onchange: (e) => { setLanguage(e.target.value); ctx.rebuild && ctx.rebuild(); } },
    h('option', { value: 'en' }, 'English'), h('option', { value: 'es' }, 'Español'));
  lang.value = language();
  const size = h('select', { 'aria-label': T('mock.size'), onchange: (e) => setImageSize(e.target.value) },
    Object.keys(IMAGE_SIZES).map((k) => h('option', { value: k }, T(`size.${k}`))));
  size.value = imageSize();
  const scen = h('select', { 'aria-label': 'scenario', onchange: (e) => { ctx.scenario = e.target.value; ctx.onScenario && ctx.onScenario(); } },
    ['live', 'a', 'b', 'c', 'c2', 'd', 'd2', 'd3'].map((k) => h('option', { value: k }, T(`mock.sc.${k}`))));
  scen.value = ctx.scenario;
  const str = h('select', { 'aria-label': 'stress', onchange: (e) => { ctx.stress = e.target.value; ctx.rebuild && ctx.rebuild(true); } },
    ['', 'a', 'b', 'c', 'd', 'e', 'abab'].map((k) => h('option', { value: k }, T(`mock.st.${k || 'none'}`))));
  str.value = ctx.stress;
  fill(box,
    h('div', { class: 'group' }, h('strong', {}, '⚠ ', T('mock.banner')), h('span', { class: 'hide-narrow' }, T('mock.banner_more'))),
    h('div', { class: 'group' },
      h('label', { class: 'group' }, T('mock.language'), lang),
      h('label', { class: 'group' }, T('mock.size'), size),
      h('button', { type: 'button', class: 'button', onclick: () => helpSheet(ctx.helpExtra || []) }, T('mock.keys'), kbd('?')),
      scenarios || stress || extra ? h('div', { class: 'mock-control', title: 'Mock control: not part of the design' }, 'MOCK CONTROL', extra,
        scenarios ? h('label', {}, T('mock.scenario'), scen) : null, stress ? h('label', {}, T('mock.stress'), str) : null) : null));
}

// ------------------------------------------------------------------ generated stress data (real crops, repeated)
// FAKE: every generated tracklet shows real detections of the person (reused), and maps onto a real tracklet for its
// strip, so the images and the zooming strip work.
export function stressPerson(real) {
  const pool = real.rows.flatMap((r) => r.samples);
  const realRows = [...real.rows].sort((a, b) => b.n - a.n);
  const cams = ['golden-0', 'golden-1', 'golden-2', 'golden-3', 'golden-4', 'golden-5', 'golden-6'];
  const rows = [];
  const tracks = [[0, 900], [1000, 1900], [2000, 2900], [3100, 4000], [4200, 5100], [5200, 6100]];
  let id = 900000;
  let p = 0;
  for (let i = 0; i < 600; i += 1) {
    const k = i % 6;
    const [a, b] = tracks[k];
    const short = i % 4 !== 0; // 450 of 600 are under one second
    const n = short ? 2 + Math.floor(hash(i) * 7) : 20 + Math.floor(hash(`n${i}`) * 300);
    const start = a + Math.floor(hash(`t${i}`) * (b - a - n));
    const real0 = realRows.find((r) => r.n >= n) || realRows[0];
    const samples = [];
    for (let j = 0; j < Math.min(6, n); j += 1) samples.push(pool[(p += 1) % pool.length]);
    rows.push({ id: id += 1, tl: real0.tl, lo: 0, hi: Math.min(n, real0.n) - 1, camera: cams[Math.floor(hash(`c${i}`) * 7)], t0: start, t1: start + n - 1, n,
      track: k + 1, samples, status: 'in', score: hash(`s${i}`) });
  }
  return { id: real.id, label: real.label, rows, reps: real.reps, stress: true };
}
// FAKE: 400 people, 30 of them plausible (real crops of real people, repeated)
export function stressPeople(realPeople) {
  const out = [];
  for (let i = 0; i < 400; i += 1) {
    const src = realPeople[i % realPeople.length];
    out.push({ ...src, id: 5000 + i, label: null, likely: i < 30, t0: Math.floor(hash(`a${i}`) * 5000), t1: 0, reason: null });
    out[i].t1 = out[i].t0 + 200 + Math.floor(hash(`b${i}`) * 800);
  }
  return out;
}

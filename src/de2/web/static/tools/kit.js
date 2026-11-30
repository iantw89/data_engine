// The small shared parts of the edit tools (docs/REDESIGN.md 12.5): the recording's context, the edit API (preview ->
// commit -> undo through edit/*), the change bus (after a commit or an undo every component re-reads what it shows
// from the server: the server is the only source of truth), keeping the reader's place, words and numbers. No page
// knowledge here. Results are shown by the Recent answers panel (answers.js), never over the work; the follow-up of an
// answer ("Where do these go?") by the tool that made it (followup.js).
// * ctx.prompt: the prompt open on the page (Work sets it). Every commit made while it is open - from any tool, key or
//   popup - carries its id as the answer's context (for the log and undo); it marks nothing answered.
// * leave guards: a tool holding an unsaved edit registers one (guardLeave); a navigation inside the app asks first.
import { api, h, recordingPath, toast } from '../api.js';
import { language, t } from '../i18n.js';
import { cropSource, requestHeight } from '../crop.js';

export { h, t, toast };


export const ctx = { recording: '', hz: 10, admin: false, user: null, catalogue: null, seconds: 0, prompt: null };

export function setContext(values) { Object.assign(ctx, values); }
export function path(rest) { return recordingPath(ctx.recording, rest); }
export function get(rest, { quiet = false } = {}) { return api(path(rest), { quiet }); }
export function post(rest, body, { quiet = false } = {}) { return api(path(rest), { method: 'POST', body, quiet }); }

export async function loadCatalogue() {
  if (!ctx.catalogue) ctx.catalogue = await get('/edit/catalogue');
  return ctx.catalogue;
}
// the catalogue entry of an action (its key is shown on the button)
export function action(level, id) {
  return ((ctx.catalogue && ctx.catalogue.actions[level]) || []).find((a) => a.id === id) || { id, key: null, label: `edit.${level}.${id}` };
}

// ------------------------------------------------------------------ small helpers
export function fill(node, ...kids) {
  node.replaceChildren(...kids.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false));
  return node;
}
export function kbd(k) { return k ? h('kbd', { class: 'kbd', 'aria-hidden': 'true' }, k) : null; }
export function clock(instant) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const total = Math.floor(instant / ctx.hz);
  const s = total % 60;
  const m = Math.floor(total / 60) % 60;
  const hours = Math.floor(total / 3600);
  const pad = (x) => String(x).padStart(2, '0');
  return hours ? `${hours}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}
export function span(a, b) { return `${clock(a)}–${clock(b)}`; }
export function count(kind, n) { return t(`count.${kind}`, { count: n }); }
export function sum(list, f) { return list.reduce((a, x) => a + f(x), 0); }
// a person's name: its label where it has one, else "Person 12"
export function nameOf(p) {
  if (!p) return '';
  const id = p.identity ?? p.id;
  return p.label || t('identity.person', { n: String(id) });
}
// a server sentence {code, values} in the reader's language (ids are not numbers to format: no "1,234")
const ID_VALUES = ['identity', 'target', 'kept', 'other', 'new', 'id', 'answer', 'tracklet'];
export function say(sentence) {
  if (!sentence || !sentence.code) return '';
  const values = { ...(sentence.values || {}) };
  for (const k of ID_VALUES) if (typeof values[k] === 'number') values[k] = String(values[k]);
  if (typeof values.t === 'number' && values.time === undefined) values.time = clock(values.t);
  // names the server spelled in its own language (a dev session has none): "Person 12" in the reader's
  for (const k of ['identity_name', 'target_name']) {
    if (typeof values[k] === 'string') values[k] = values[k].replace(/\b(?:Person|Persona) (\d+)/, (_, n) => t('identity.person', { n }));
  }
  return t(sentence.code, values);
}
export function when(ts) {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? String(ts || '') : new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(d);
}
// only typing into a text field keeps the keys (a focused checkbox or button does not)
export function typing(target) {
  if (!target || !target.closest) return false;
  if (target.closest('textarea, select, [contenteditable="true"]')) return true;
  const input = target.closest('input');
  return Boolean(input) && !['checkbox', 'radio', 'button', 'submit', 'range'].includes(input.type);
}

// ------------------------------------------------------------------ keeping the reader's place
// A re-read after an edit redraws what changed; the reader must stay where they were: the same images at the same
// height in the window, the same control focused. keepPlace(fn) notes the element at the top of the window and the
// focused element by WHAT THEY SHOW (the nearest data-det / data-row / ... ancestor), runs fn (awaited), and puts
// both back if the redraw moved or replaced them. The change bus runs every listener inside it; a component that
// redraws outside the bus uses it too (notePlace / restorePlace around a synchronous redraw).
const PLACE_KEYS = ['data-det', 'data-row', 'data-identity', 'data-track', 'data-lane', 'data-k', 'data-slot'];
const FOCUSABLE = 'button, a[href], input, select, textarea, [tabindex]';
function placeKey(el) {
  for (let n = el; n && n.nodeType === 1 && n !== document.body; n = n.parentElement) {
    for (const k of PLACE_KEYS) {
      if (n.hasAttribute(k)) {
        const sel = `[${k}="${CSS.escape(n.getAttribute(k))}"]`;
        return { node: n, sel, nth: [...document.querySelectorAll(sel)].indexOf(n) };
      }
    }
  }
  return null;
}
function findKey(key) {
  const all = document.querySelectorAll(key.sel);
  return all[key.nth] || all[0] || null;
}
export function notePlace() {
  const place = { anchors: [], focus: null };
  const active = document.activeElement;
  if (active && active !== document.body && !active.closest('dialog[open], .recent')) {
    const key = placeKey(active);
    if (key) place.focus = { ...key, el: active, i: key.node === active ? -1 : [...key.node.querySelectorAll(FOCUSABLE)].indexOf(active) };
  }
  // several anchors down the window: one image may move or appear elsewhere after the redraw, most do not
  const seen = new Set();
  for (let y = 60; y < window.innerHeight - 40 && place.anchors.length < 8; y += 50) {
    for (const x of [window.innerWidth / 2, window.innerWidth / 4]) {
      const under = document.elementFromPoint(x, y);
      if (!under || under.closest('dialog, .recent')) continue;
      const key = placeKey(under);
      if (key && !seen.has(key.node)) { seen.add(key.node); place.anchors.push({ ...key, top: key.node.getBoundingClientRect().top }); }
    }
  }
  return place;
}
export function restorePlace(place) {
  const shifts = place.anchors.map((a) => { const el = findKey(a); return el ? el.getBoundingClientRect().top - a.top : null; })
    .filter((x) => x !== null).sort((a, b) => a - b);
  if (shifts.length) {
    const dy = shifts[Math.floor((shifts.length - 1) / 2)];
    if (Math.abs(dy) >= 1) window.scrollBy(0, dy);
  }
  const f = place.focus;
  if (f && !f.el.isConnected && (!document.activeElement || document.activeElement === document.body)) {
    const node = findKey(f);
    const target = node && (f.i < 0 ? node : node.querySelectorAll(FOCUSABLE)[f.i] || node);
    if (target && target.focus) target.focus({ preventScroll: true });
  }
}
export async function keepPlace(fn) {
  const place = notePlace();
  try { return await fn(); } finally { restorePlace(place); }
}

// ------------------------------------------------------------------ the change bus
const listeners = new Set();
export function onChanged(fn) { listeners.add(fn); return () => listeners.delete(fn); }
// after any commit or undo: every component re-reads from the server (awaited), the reader's place kept
export async function changed(info = {}) {
  await keepPlace(() => Promise.all([...listeners].map(async (fn) => { // independent re-reads: side by side
    try { await fn(info); } catch (err) { console.error(err); }
  })));
}
// what a commit or an undo tells besides the page's own listeners (answers.js listens: the Recent answers panel)
const answered = new Set();
export function onAnswer(fn) { answered.add(fn); return () => answered.delete(fn); }
function tellAnswer(info) { for (const fn of [...answered]) { try { fn(info); } catch (err) { console.error(err); } } }

// ------------------------------------------------------------------ leaving with an unsaved edit
const guards = new Set(); // () => i18n sentence of what would be lost, or null
export function guardLeave(fn) { guards.add(fn); return () => guards.delete(fn); }
export function unsaved() {
  for (const fn of [...guards]) { try { const s = fn(); if (s) return s; } catch (_) { /* a gone tool */ } }
  return null;
}
window.__de2Leave = () => { const s = unsaved(); return !s || window.confirm(t('tools.leave_unsaved', { what: s })); };
window.addEventListener('beforeunload', (e) => { if (unsaved()) { e.preventDefault(); e.returnValue = ''; } });

// ------------------------------------------------------------------ the edit API
export const timings = []; // {what, ms} as seen by the page (the report's round trips)
function timed(what, started) { timings.push({ what, ms: Math.round(performance.now() - started) }); if (timings.length > 200) timings.shift(); }
function withPrompt(body) { return ctx.prompt && body && !body.prompt ? { ...body, prompt: ctx.prompt.id } : body; }

// POST edit/preview: {preview} or {error: {code, values}} (never throws, never a toast: the page shows it in place)
export async function preview(body) {
  const started = performance.now();
  try {
    const data = await post('/edit/preview', withPrompt(body), { quiet: true });
    timed('preview', started);
    return { preview: data };
  } catch (err) {
    timed('preview', started);
    return { error: { code: err.code || 'error.internal', values: err.values || {} } };
  }
}

// POST edit/commit. Returns the reply, or {refused: preview} when the server wants an accept or a choice first
// (409 edit.needs_accept / needs_choice with the fresh preview), or {error: {code, values}} (stale page and every other
// refusal: the tool says it in place; `toastErrors` also toasts it).
export async function commit(body, { toastErrors = false } = {}) {
  const started = performance.now();
  let reply;
  try {
    reply = await post('/edit/commit', withPrompt(body), { quiet: true });
  } catch (err) {
    timed('commit', started);
    if (err.status === 409 && (err.code === 'edit.needs_accept' || err.code === 'edit.needs_choice') && err.values && err.values.preview) {
      return { refused: err.values.preview };
    }
    if (toastErrors) toast(t(err.code || 'error.internal', err.values || {}), 'error');
    return { error: { code: err.code || 'error.internal', values: err.values || {} } };
  }
  timed('commit', started);
  tellAnswer({ reply });
  await changed({ reply });
  return reply;
}
export function failed(reply) { return !reply || Boolean(reply.refused || reply.error); }

// POST edit/undo of one answer (the panel's rows and Z): the reply, or {error}
export async function undo(answerId) {
  const started = performance.now();
  let reply;
  try {
    reply = await post('/edit/undo', { answer: answerId }, { quiet: true });
  } catch (err) {
    timed('undo', started);
    return { error: { code: err.code || 'error.internal', values: err.values || {} } };
  }
  timed('undo', started);
  tellAnswer({ undo: reply });
  await changed({ undo: reply });
  return reply;
}

// a plain image (inside buttons and cards: no nested controls)
export function thumbImg(det, cls = '') {
  const img = h('img', { class: `thumb-img ${cls}`.trim(), alt: t('crop.alt', { det }), loading: 'lazy', decoding: 'async', src: cropSource(ctx.recording, det, requestHeight('small')) });
  img.addEventListener('error', () => img.replaceWith(h('span', { class: 'crop-missing small' }, t('crop.missing'))));
  return img;
}

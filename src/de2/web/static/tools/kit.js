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
import { cropSource, loadNear, poseOver, requestHeight } from '../crop.js';
import { forgetReads } from '../prefetch.js';
import { describe, failureBox, noteSaved, report, reportContext } from '../report.js';

export { h, t, toast, describe, failureBox, report };


// ctx.recording: the recording in view - set by the router (app.js) from the page's address for every page, null when
// the page has none (Recordings, Users, /help, the Guide, which reads nothing of one); no page sets it
export const ctx = { recording: null, hz: 10, admin: false, user: null, catalogue: null, seconds: 0, prompt: null };

export function setContext(values) { Object.assign(ctx, values); }
// what a browser-side error report names besides the route (report.js)
reportContext(() => ({ recording: ctx.recording, prompt: ctx.prompt ? ctx.prompt.id : '' }));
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
// A redraw never moves what the person is looking at (docs/REDESIGN.md 12.7, rule 6) - ONE mechanism here:
// * every scroller of the tools is marked data-scroll="<what it shows>" (a tracklet's strip: "session:12", "look:12";
//   the Recent panel: "recent", ...); while it scrolls, its place is noted: its offsets and the images in view by what
//   they show (data-slot, else data-det; whole images first - one cut by the edge may change size);
// * whenever such a scroller is taken out of the page and one with the same key comes back within PLACE_MS - a strip
//   drawn anew, the same element taken out and put back by a redraw (which loses its scroll offset), a "thinking..."
//   line in between - it is scrolled so that the first of those images still there is where it was (images arriving
//   late or changing size are placed again as they load and at a few moments up to 3 s, until the person scrolls it);
//   none left: its nearest surviving neighbour along the tracklet (a slot's key is "<tracklet>:<index>"), else the old
//   offsets. A MutationObserver sees every insertion, whatever redrew it, so no call site saves or restores anything;
// * a scroller whose content is taken away for a while - a "thinking..." line while its content is asked for again -
//   cannot be scrolled, and the browser puts it at its start: its place waits (up to PLACE_WAIT_MS) and is given back
//   when content it can scroll arrives, in the same element or in a new one with the same key;
// * fill(node, ...kids), THE redraw of a part of a page, notes the places of the scrollers in it just before (their
//   images may have arrived since the last scroll) and keeps the keyboard cursor on the same image or control: focused
//   again with preventScroll, keyboard focus staying keyboard focus and click focus click focus (rule 4: it never makes
//   a control capture Enter / Space);
// * keepView(fn) (below) does the same for a change of how every image is drawn (the aids K C L), and the window.
export function fill(node, ...kids) {
  for (const s of scrollersIn(node)) notePlaceOf(s);
  const focus = noteFocus(node);
  node.replaceChildren(...kids.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false));
  if (focus) restoreFocus(node, focus);
  return node;
}
const SCROLLER = '[data-scroll]';
const PLACE_MS = 5000;
const PLACE_WAIT_MS = 120000; // (a preview of a large change can take a minute)
const cannotScroll = (s) => s.scrollHeight <= s.clientHeight && s.scrollWidth <= s.clientWidth;
const places = new Map(); // data-scroll -> {note, gone: time it left the page | null, waiting: time it was emptied | null}
function scrollersIn(node) {
  if (!node || node.nodeType !== 1) return [];
  return [...(node.matches(SCROLLER) ? [node] : []), ...node.querySelectorAll(SCROLLER)];
}
function itemsIn(s) { // the outermost images of a scroller (a split slot holds an image cell: the slot is the item)
  const slots = s.querySelectorAll('[data-slot]');
  return [...(slots.length ? slots : s.querySelectorAll('.img-cell[data-det], img.thumb-img[data-det]'))];
}
const itemKey = (el) => (el.dataset.slot ? `s:${el.dataset.slot}` : `d:${el.dataset.orig || el.dataset.det}`);
function noteOf(s) {
  const r = s.getBoundingClientRect();
  const whole = [];
  const part = [];
  for (const it of itemsIn(s)) {
    const b = it.getBoundingClientRect();
    if (!(b.right > r.left && b.left < r.right && b.bottom > r.top && b.top < r.bottom)) continue;
    (b.left >= r.left - 1 && b.top >= r.top - 1 ? whole : part).push({ key: itemKey(it), dx: b.left - r.left, dy: b.top - r.top });
    if (whole.length >= 12) break;
  }
  return { key: s.dataset.scroll, left: s.scrollLeft, top: s.scrollTop, anchors: [...whole, ...part] };
}
// a strip's place, to come back to later than PLACE_MS (session.js: zooming out) - and putting it back
export function scrollNote(s) { return noteOf(s); }
export function placeAt(s, note) { if (s && note) keepPlaceOf(s, note); }
function notePlaceOf(s) {
  if (!s.isConnected || !s.dataset.scroll) return;
  if (!s.scrollLeft && !s.scrollTop) {
    const p = places.get(s.dataset.scroll);
    if (p && cannotScroll(s)) { if (p.waiting === null) p.waiting = performance.now(); return; } // emptied for now: its place waits
    places.delete(s.dataset.scroll); // at its start: nothing to keep
    return;
  }
  places.set(s.dataset.scroll, { note: noteOf(s), gone: null, waiting: null });
}
let noting = null;
document.addEventListener('scroll', (e) => { // (scroll does not bubble: seen while capturing)
  const s = e.target;
  if (!s || s.nodeType !== 1 || !s.dataset.scroll || s.dataset.placing) return;
  if (!noting) noting = new Set();
  noting.add(s);
  if (noting.size === 1) requestAnimationFrame(() => { const list = noting; noting = null; for (const x of list) notePlaceOf(x); });
}, true);
function placeScroller(s, note) {
  s.dataset.placing = '1'; // our own scrolling is not the person's
  s.scrollLeft = note.left;
  s.scrollTop = note.top;
  const r = s.getBoundingClientRect();
  const items = new Map(itemsIn(s).map((it) => [itemKey(it), it]));
  const put = (it, a) => {
    const b = it.getBoundingClientRect();
    s.scrollLeft += (b.left - r.left) - a.dx;
    s.scrollTop += (b.top - r.top) - a.dy;
  };
  const found = note.anchors.find((a) => items.has(a.key)); // the first image that was in view and is still there
  if (found) put(items.get(found.key), found);
  else { // none is left (the strip shows another stretch): its nearest surviving neighbour along the tracklet
    const a = note.anchors[0];
    const m = a && /^s:(.*):(\d+)$/.exec(a.key);
    let best = null;
    if (m) {
      for (const [k, it] of items) {
        const n = /^s:(.*):(\d+)$/.exec(k);
        if (n && n[1] === m[1] && (!best || Math.abs(n[2] - m[2]) < best.d)) best = { it, d: Math.abs(n[2] - m[2]) };
      }
    }
    if (best) put(best.it, a);
  }
  requestAnimationFrame(() => { delete s.dataset.placing; });
}
function keepPlaceOf(s, note) { // placed now, and again while its images arrive, until the person moves it
  placeScroller(s, note);
  let mine = true;
  const stop = () => { mine = false; };
  const again = () => { if (mine && s.isConnected) placeScroller(s, note); };
  for (const ev of ['wheel', 'pointerdown', 'keydown', 'touchstart']) s.addEventListener(ev, stop, { once: true, passive: true });
  s.addEventListener('load', again, true);
  for (const ms of [100, 400, 1000, 2000]) setTimeout(again, ms); // (sizes that change without a load event)
  setTimeout(() => { mine = false; s.removeEventListener('load', again, true); if (s.isConnected) notePlaceOf(s); }, 3000);
}
new MutationObserver((records) => {
  const now = performance.now();
  for (const rec of records) {
    for (const n of rec.removedNodes) {
      for (const s of scrollersIn(n)) { const p = places.get(s.dataset.scroll); if (p) p.gone = now; } // (moved back already: still)
    }
  }
  for (const rec of records) {
    for (const n of rec.addedNodes) {
      for (const s of scrollersIn(n)) {
        const p = places.get(s.dataset.scroll);
        if (!p || !s.isConnected) continue;
        if (p.gone === null) continue;
        if (now - p.gone > PLACE_MS && p.waiting === null) { places.delete(s.dataset.scroll); continue; }
        p.gone = null;
        if (cannotScroll(s)) { if (p.waiting === null) p.waiting = now; } else if (p.waiting === null || now - p.waiting <= PLACE_WAIT_MS) { p.waiting = null; keepPlaceOf(s, p.note); } else places.delete(s.dataset.scroll);
      }
    }
  }
  // a scroller whose content changed: emptied, its place waits; scrollable again, it gets its place back
  const touched = new Set();
  for (const rec of records) {
    const s = rec.target.nodeType === 1 ? rec.target.closest(SCROLLER) : null;
    if (s && s.isConnected) touched.add(s);
  }
  for (const s of touched) {
    const p = places.get(s.dataset.scroll);
    if (!p) continue;
    if (cannotScroll(s)) { if (p.waiting === null) p.waiting = now; continue; }
    if (p.waiting === null) continue;
    const since = p.waiting;
    p.waiting = null;
    if (now - since <= PLACE_WAIT_MS) keepPlaceOf(s, p.note); else places.delete(s.dataset.scroll);
  }
}).observe(document.documentElement, { childList: true, subtree: true });
function noteFocus(node) {
  const a = document.activeElement;
  if (!a || a === document.body || !node || !node.contains(a)) return null;
  const item = a.closest('[data-slot], [data-det], [data-row], [data-identity], [data-link]');
  if (!item || !node.contains(item)) return null;
  const attr = ['data-slot', 'data-det', 'data-row', 'data-identity', 'data-link'].find((k) => item.hasAttribute(k));
  const focusables = [...item.querySelectorAll('button, a[href], input, select, textarea, [tabindex]')];
  return { el: a, sel: `[${attr}="${CSS.escape(item.getAttribute(attr))}"]`, i: item === a ? -1 : focusables.indexOf(a), keyboard: keyboardFocused(a) };
}
function restoreFocus(node, f) {
  if (f.el.isConnected || (document.activeElement && document.activeElement !== document.body)) return;
  const item = node.querySelector(f.sel);
  const target = item && (f.i < 0 ? item : item.querySelectorAll('button, a[href], input, select, textarea, [tabindex]')[f.i] || null);
  if (!target || !target.focus) return;
  if (f.keyboard) focusByKeyboard(target, { preventScroll: true }); else target.focus({ preventScroll: true });
}
// a person who changed clothes (looks.look_thumbs): one row per look, in time order, each with when it was worn
// ("until 21:50", "from 26:27", between for a middle one) and its images made by `cell(det)`; null for one look.
// A change a person confirmed (`said` "yes": the "Did <name> change clothes?" answer) is marked ✓ on the look it
// begins; `extra(look, j)`: more on a row (the question's "Someone else" button)
export function looksRows(looks, cell, per = 3, extra = null) {
  if (!looks || looks.length < 2) return null;
  const last = looks.length - 1;
  return h('div', { class: 'looks', role: 'group', 'aria-label': t('looks.aria', { count: looks.length }) },
    looks.map((lk, j) => h('div', { class: 'look' },
      h('span', { class: 'look-when' }, h('strong', {}, t('looks.n', { n: j + 1 })), ' ',
        j === 0 ? t('looks.until', { t: clock(lk.t1) }) : j === last ? t('looks.from', { t: clock(lk.t0) })
          : t('looks.between', { from: clock(lk.t0), to: clock(lk.t1) }),
        lk.said === 'yes' ? h('span', { class: 'look-said', title: t('looks.said_yes') }, ' ✓') : null),
      h('span', { class: 'look-thumbs' }, (lk.thumbs || []).slice(0, per).map((d) => cell(d))),
      extra ? extra(lk, j) : null)));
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

// HOW the focused element got its focus (the key map's Enter / Space rule, keys.js): by keyboard when the person moved
// it there with Tab / Shift+Tab, or a tool moved it on an arrow key (focusByKeyboard); every other focus - a click, a
// redraw putting it back, a tool focusing its first control - is not keyboard focus and does not capture Enter / Space.
// keepPlace carries it over when a redraw replaces the focused element.
const byKeyboard = new WeakSet();
let tabbedAt = -1e9;
export function noteTab() { tabbedAt = performance.now(); } // (keys.js's one keydown listener tells it)
document.addEventListener('focusin', (e) => {
  if (performance.now() - tabbedAt < 400) byKeyboard.add(e.target); else byKeyboard.delete(e.target);
}, true);
export function keyboardFocused(el) { return Boolean(el) && byKeyboard.has(el); }
export function focusByKeyboard(el, opts = {}) {
  if (!el || !el.focus) return;
  el.focus(opts);
  byKeyboard.add(el);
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
    if (key) place.focus = { ...key, el: active, keyboard: keyboardFocused(active), i: key.node === active ? -1 : [...key.node.querySelectorAll(FOCUSABLE)].indexOf(active) };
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
    if (target && target.focus) {
      if (f.keyboard) focusByKeyboard(target, { preventScroll: true });
      else target.focus({ preventScroll: true });
    }
  }
}
export async function keepPlace(fn) {
  const place = notePlace();
  try { return await fn(); } finally { restorePlace(place); }
}
// keepView(fn): a change of how EVERY image is drawn (the aids K C L: the room view changes the images' sizes) keeps the
// window and every scroller of the page on what they showed (12.7 rule 6) - now, and again while the redrawn images
// arrive, until the person scrolls themselves
export function keepView(fn) {
  // what the person looks at: the image under the pointer when there is one (detection.js marks it .hot), else the
  // window's place (notePlace)
  const hot = document.querySelector('.img-cell.hot');
  const hotTop = hot ? hot.getBoundingClientRect().top : null;
  const place = notePlace();
  const notes = scrollersIn(document.body).filter((s) => s.scrollLeft || s.scrollTop).map((s) => [s, noteOf(s)]);
  const out = fn();
  for (const [s, note] of notes) keepPlaceOf(s, note);
  const again = () => {
    if (hot && hot.isConnected) { const dy = hot.getBoundingClientRect().top - hotTop; if (Math.abs(dy) >= 1) window.scrollBy(0, dy); } else restorePlace(place);
  };
  again();
  let mine = true;
  const stop = () => { mine = false; };
  for (const ev of ['wheel', 'pointerdown', 'touchstart']) window.addEventListener(ev, stop, { once: true, passive: true, capture: true });
  for (const ms of [150, 500, 1200, 2500]) setTimeout(() => { if (mine) again(); }, ms);
  return out;
}

// ------------------------------------------------------------------ the change bus
const listeners = new Set();
const afters = new Set();
export function onChanged(fn) { listeners.add(fn); return () => listeners.delete(fn); }
// the State moved: every copy a component keeps of something computed from it is checked again. Two phases:
// onChanged(fn) - the page's parts re-read what they show (side by side); afterChanged(fn) - then what floats over
// them and is about them (an edit bar's pending edit, a list's selection): its targets checked against the fresh read,
// its preview asked again, the person's choices kept (docs/REDESIGN.md 12.7, "the State moved under a pending edit").
// The info: {reply} after this page's answer, {undo} after its undo, {elsewhere: true} after a change made elsewhere.
export function afterChanged(fn) { afters.add(fn); return () => afters.delete(fn); }
// stateVersion(): moves with every change this page learns of. A copy of something computed from the State (above
// all a preview) is valid for the version it was read at, and asked again at a newer one.
let version = 0;
export function stateVersion() { return version; }
// after any commit or undo here, or a change seen elsewhere: every component re-reads from the server (awaited), the
// reader's place kept. A listener that fails is the PAGE's failure, after the answer or undo itself succeeded:
// reported, and said at the top of the page (saved, the page could not show what changed: reload) - never silently.
export async function changed(info = {}) {
  version += 1;
  forgetReads(); // a read made ahead of time is older than this answer (prefetch.js)
  const run = (fns) => Promise.all([...fns].map(async (fn) => { // independent re-reads: side by side
    try { await fn(info); } catch (err) { console.error(err); pageFailed(err, { saved: info.reply ? true : null }); }
  }));
  await keepPlace(async () => { await run(listeners); await run(afters); });
}

// ------------------------------------------------------------------ changes made elsewhere
// The State also moves without this page: another person's answer, another tab, a machine job. While a recording's
// page is in view, the State's version (GET epoch) is asked every WATCH_MS and when the page comes back into view;
// when it moved and this page did not move it, changed({elsewhere: true}): every part re-reads, as after an answer
// here. While this page's own answer or undo is on its way the watcher waits; after it, the version is read again.
const WATCH_MS = 5000;
const watch = { recording: '', seen: null, own: 0, asking: false };
async function readVersion() {
  const recording = ctx.recording;
  if (!recording || !location.pathname.startsWith('/r/')) return null;
  let got = null;
  try { got = await api(path('/epoch'), { quiet: true }); } catch (_) { return null; }
  return got && ctx.recording === recording ? { recording, version: got.version } : null;
}
async function lookElsewhere() {
  if (document.hidden || watch.own || watch.asking) return;
  watch.asking = true;
  let got = null;
  try { got = await readVersion(); } finally { watch.asking = false; }
  if (!got || watch.own) return;
  const before = watch.recording === got.recording ? watch.seen : null;
  watch.recording = got.recording;
  watch.seen = got.version;
  if (before !== null && before !== got.version) await changed({ elsewhere: true });
}
async function ownChange(fn) {
  watch.own += 1;
  try { return await fn(); } finally {
    const got = await readVersion();
    if (got) { watch.recording = got.recording; watch.seen = got.version; }
    watch.own -= 1;
  }
}
if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  setInterval(lookElsewhere, WATCH_MS);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) lookElsewhere(); });
}
// a browser-side failure after a request went through: reported, and one line at the top of the page with Reload
export function pageFailed(err, { saved = null } = {}) {
  report(err, 'change-bus');
  if (document.querySelector('.page-failure')) return;
  const main = document.getElementById('main');
  if (!main) return;
  const box = failureBox(err, { saved, code: saved === true ? 'error.page_after_save' : null });
  box.classList.add('page-failure');
  main.prepend(box);
}
// what a commit or an undo tells besides the page's own listeners (answers.js listens: the Recent answers panel)
const answered = new Set();
export function onAnswer(fn) { answered.add(fn); return () => answered.delete(fn); }
function tellAnswer(info) { for (const fn of [...answered]) { try { fn(info); } catch (err) { console.error(err); report(err, 'answer-listener'); } } }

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
// a failed request as the tools show it in place ({code, values, kind}); a failure of the page's own code is reported.
// `saving`: for a commit the generic failures say whether the answer was saved (a refusal with its own code never is;
// a crash on the server: not saved, the commit is one transaction; the server not reached: not known; the page's
// own code failed before the request: not saved)
const SAVE_CODES = { 'error.internal': 'error.internal_not_saved', 'error.network': 'error.network_unknown', 'error.page': 'error.page_not_saved' };
function failure(err, where, saving = false) {
  const d = describe(err);
  if (d.kind === 'page') report(err, where);
  return { code: saving && SAVE_CODES[d.code] ? SAVE_CODES[d.code] : d.code, values: d.values, kind: d.kind };
}

// POST edit/preview: {preview} or {error: {code, values}} (never throws, never a toast: the page shows it in place)
export async function preview(body) {
  const started = performance.now();
  try {
    const data = await post('/edit/preview', withPrompt(body), { quiet: true });
    timed('preview', started);
    return { preview: data };
  } catch (err) {
    timed('preview', started);
    return { error: failure(err, 'preview') };
  }
}

// POST edit/commit. Returns the reply, or {refused: preview} when the server wants an accept or a choice first
// (409 edit.needs_accept / needs_choice with the fresh preview), or {error: {code, values}} (stale page and every other
// refusal: the tool says it in place; `toastErrors` also toasts it).
export function commit(body, opts = {}) { return ownChange(() => commitNow(body, opts)); }
async function commitNow(body, { toastErrors = false } = {}) {
  const started = performance.now();
  let reply;
  try {
    reply = await post('/edit/commit', withPrompt(body), { quiet: true });
  } catch (err) {
    timed('commit', started);
    if (err.status === 409 && (err.code === 'edit.needs_accept' || err.code === 'edit.needs_choice') && err.values && err.values.preview) {
      return { refused: err.values.preview };
    }
    const error = failure(err, 'commit', true);
    if (toastErrors) toast(t(error.code, error.values), 'error');
    return { error };
  }
  timed('commit', started);
  noteSaved();
  tellAnswer({ reply });
  await changed({ reply });
  return reply;
}
export function failed(reply) { return !reply || Boolean(reply.refused || reply.error); }

// POST edit/undo of one answer (the panel's rows and Z): the reply, or {error}
export function undo(answerId) { return ownChange(() => undoNow(answerId)); }
async function undoNow(answerId) {
  const started = performance.now();
  let reply;
  try {
    reply = await post('/edit/undo', { answer: answerId }, { quiet: true });
  } catch (err) {
    timed('undo', started);
    return { error: failure(err, 'undo') };
  }
  timed('undo', started);
  tellAnswer({ undo: reply });
  await changed({ undo: reply });
  return reply;
}

// a plain image (inside buttons and cards: no nested controls); {pose: true} draws the detection's skeleton over it
// (crop.js poseOver: on with K, fading under the pointer, as on every <de-crop>)
export function thumbImg(det, cls = '', { pose = false } = {}) { // (loaded near the window, a few at a time: crop.js loadNear)
  const img = h('img', { class: `thumb-img ${cls}`.trim(), alt: t('crop.alt', { det }), decoding: 'async', 'data-det': String(det) });
  loadNear(img, cropSource(ctx.recording, det, requestHeight('small')));
  img.addEventListener('error', () => { if (!img.aborting && img.getAttribute('src')) img.replaceWith(h('span', { class: 'crop-missing small' }, t('crop.missing'))); });
  if (!pose) return img;
  const box = h('span', { class: 'thumb-pose' }, img);
  poseOver(box, img, ctx.recording, det);
  return box;
}

// The small shared parts of the edit tools (docs/REDESIGN.md 12.5): the recording's context, the edit API (preview ->
// commit -> undo through edit/*), the change bus (after a commit or an undo every component re-reads what it shows
// from the server: the server is the only source of truth), the result bar with Undo (Z) and the "Where do these go?"
// card, keys, words and numbers. No page knowledge here.
import { api, h, recordingPath, toast } from '../api.js';
import { language, t } from '../i18n.js';
import { cropSource, requestHeight } from '../crop.js';
import { modal } from '../popup.js';
import { chooser } from './chooser.js'; // a cycle (chooser.js uses kit's helpers at call time only)

export { h, t, toast };

export const ctx = { recording: '', hz: 10, admin: false, user: null, catalogue: null, seconds: 0 };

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
// redraws outside the bus (a viewer re-reading itself, or redrawing late when its folded-away reads arrive) uses it
// too (notePlace / restorePlace around a synchronous redraw). Nothing found again (another prompt): left as is.
const PLACE_KEYS = ['data-det', 'data-row', 'data-identity', 'data-track', 'data-lane', 'data-k'];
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
  if (active && active !== document.body && !active.closest('dialog[open], .result-bar')) {
    const key = placeKey(active);
    if (key) place.focus = { ...key, el: active, i: key.node === active ? -1 : [...key.node.querySelectorAll(FOCUSABLE)].indexOf(active) };
  }
  // several anchors down the window: one image may move or appear elsewhere after the redraw, most do not
  const seen = new Set();
  place.anchors = [];
  for (let y = 60; y < window.innerHeight - 40 && place.anchors.length < 8; y += 50) {
    for (const x of [window.innerWidth / 2, window.innerWidth / 4]) {
      const under = document.elementFromPoint(x, y);
      if (!under || under.closest('dialog, .result-bar')) continue;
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
  await keepPlace(async () => {
    for (const fn of [...listeners]) {
      try { await fn(info); } catch (err) { console.error(err); }
    }
  });
}

// ------------------------------------------------------------------ the edit API
export const timings = []; // {what, ms} as seen by the page (the report's round trips)
function timed(what, started) { timings.push({ what, ms: Math.round(performance.now() - started) }); if (timings.length > 200) timings.shift(); }

// POST edit/preview: {preview} or {error: {code, values}} (never throws, never a toast: the page shows it in place)
export async function preview(body) {
  const started = performance.now();
  try {
    const data = await post('/edit/preview', body, { quiet: true });
    timed('preview', started);
    return { preview: data };
  } catch (err) {
    timed('preview', started);
    return { error: { code: err.code || 'error.internal', values: err.values || {} } };
  }
}

// POST edit/commit. Returns the reply, or {refused: preview} when the server wants an accept or a choice first
// (409 edit.needs_accept / needs_choice with the fresh preview), or null after an error (toast shown; with
// `errorReply` the error comes back as {error: {code, values}} for the caller to show in place, no toast).
export async function commit(body, { quietResult = false, errorReply = false } = {}) {
  const started = performance.now();
  let reply;
  try {
    reply = await post('/edit/commit', body, { quiet: true });
  } catch (err) {
    timed('commit', started);
    if (err.status === 409 && (err.code === 'edit.needs_accept' || err.code === 'edit.needs_choice') && err.values && err.values.preview) {
      return { refused: err.values.preview };
    }
    if (errorReply) return { error: { code: err.code || 'error.internal', values: err.values || {} } };
    toast(t(err.code || 'error.internal', err.values || {}), 'error');
    return null;
  }
  timed('commit', started);
  if (reply.answer) pushAnswer(reply.answer);
  if (!quietResult) results.show(reply);
  await changed({ reply });
  return reply;
}

// ------------------------------------------------------------------ undo (Z): this tab's answers, newest last
const answers = [];
function pushAnswer(id) { answers.push(id); if (answers.length > 100) answers.shift(); }
export async function undo(answerId = null) {
  const id = answerId ?? answers[answers.length - 1];
  if (!id) { toast(t('tools.nothing_to_undo')); return null; }
  const started = performance.now();
  let reply;
  try {
    reply = await post('/edit/undo', { answer: id }, { quiet: true });
  } catch (err) {
    timed('undo', started);
    results.blocked(err);
    return null;
  }
  timed('undo', started);
  const at = answers.lastIndexOf(id);
  if (at >= 0) answers.splice(at, 1);
  results.show({ result: reply.result, undone: true, answer: null });
  await changed({ undo: reply });
  return reply;
}

// ------------------------------------------------------------------ the result bar and the "Where do these go?" card
// One fixed bar at the bottom of the window: the plain result of the last answer (with what fell off, in its notes)
// and Undo (Z); the tracklets the person acted on and left without a destination ("I don't know yet": follow_up)
// each with the machine's suggestion pre-selected, "thinking…" while it is computed - never tracklets the person did
// not touch (those are said in the result and come back as prompts). The same on
// every page: "Change" opens the person chooser, "Do it" commits an ordinary `belongs` of the group's tracklets (cause =
// the answer) whose seen detections are exactly the images the card shows (one per tracklet, and the chosen person's
// two); a refusal is said in the card, in words, and the button goes.
const GROUP_SEEN = 1; // images of each tracklet of a group the card shows (and the request names as seen)
const CHOICE_SEEN = 2; // images of the chosen person the card shows
export const results = {
  el: null, reply: null, groups: [], pending: false, timer: null, extra: null,
  chooserFor: (g, onPick, onCancel) => chooser({ title: t('tools.where_group'), compact: true,
    about: { tracklets: (g.tracklets || []).map((x) => x.id), t0: g.t0, t1: g.t1, exclude: [g.group] }, onPick, onCancel }),
  groupRequest: (g, choice, answer) => {
    const other = choice.kind === 'new' ? { identity: null, tracklets: null, seen: [], new: true }
      : { identity: choice.identity, tracklets: null, seen: (choice.thumbs || []).slice(0, CHOICE_SEEN) };
    return { level: 'tracklet', action: 'belongs', targets: g.tracklets.map((x) => x.id),
      seen: Object.fromEntries(g.tracklets.map((x) => [x.id, (x.thumbs || []).slice(0, GROUP_SEEN)])), identity: g.group, rest: [],
      other, cause: answer };
  },
  ensure() {
    if (this.el && this.el.isConnected) return this.el;
    this.el = h('section', { class: 'result-bar', role: 'status', 'aria-live': 'polite', hidden: true });
    document.body.append(this.el);
    // the pages keep their answer bar above this fixed line (tools.css reads --result-h); a tall "Where do these go?"
  // card is answered first and may cover it, rather than lifting the bar into the middle of the page
    const el = this.el;
    if (window.ResizeObserver) new ResizeObserver(() => document.documentElement.style.setProperty('--result-h', `${Math.min(Math.ceil(el.offsetHeight), 72) + 16}px`)).observe(el);
    return this.el;
  },
  show(reply, extra = null) {
    this.reply = reply;
    this.extra = extra;
    clearTimeout(this.timer);
    this.groups = (reply.follow_up || []).map((g) => ({ ...g, choice: null, open: false }));
    this.pending = Boolean(reply.follow_up_pending);
    this.paint();
    if (this.pending && reply.answer) this.poll(reply.answer);
  },
  blocked(err) {
    const box = this.ensure();
    box.hidden = false;
    const why = err && err.values && err.values.why ? t(`tools.undo_why.${err.values.why}`) : '';
    fill(box, h('div', { class: 'rb-line error-line' }, h('span', {}, '⚠ ', t(err.code || 'error.internal', err.values || {}), why ? ` ${why}` : ''),
      h('button', { type: 'button', class: 'toast-close', 'aria-label': t('toast.dismiss'), onclick: () => { box.hidden = true; } }, '×')));
  },
  async poll(answer) {
    let data;
    try { data = await get(`/edit/follow-up?answer=${answer}`, { quiet: true }); } catch (_) { return; }
    if (!this.reply || this.reply.answer !== answer) return;
    if (data.pending) { this.timer = setTimeout(() => this.poll(answer), 700); return; }
    this.pending = false;
    this.groups = (data.groups || []).map((g) => ({ ...g, choice: null, open: false }));
    this.paint();
    if (this.groups.some((g) => g.auto)) await changed({ followUp: answer }); // the machine attached some: re-read
  },
  hide() { if (this.el) this.el.hidden = true; this.reply = null; },
  paint() {
    const box = this.ensure();
    const r = this.reply;
    if (!r) { box.hidden = true; return; }
    box.hidden = false;
    const text = say(r.result) || t('tools.done');
    const line = h('div', { class: 'rb-line' },
      h('span', { class: 'rb-text' }, '✓ ', text, ...(r.notes || []).map((n) => h('span', { class: n.code.startsWith('edit.note.falloff') ? 'rb-falloff' : 'muted' }, ` ${say(n)}`))),
      r.answer ? h('button', { type: 'button', class: 'button small', onclick: () => undo(r.answer) }, t('edit.undo'), kbd('Z')) : null,
      this.extra,
      h('button', { type: 'button', class: 'toast-close', 'aria-label': t('toast.dismiss'), onclick: () => this.hide() }, '×'));
    const open = this.groups.filter((g) => !g.auto && !g.done);
    let card = null;
    if (this.pending || this.groups.length) {
      card = h('div', { class: 'rb-groups' },
        h('h3', {}, t('tools.where_go', { count: Math.max(1, this.groups.length) })),
        this.pending && !this.groups.length ? h('p', { class: 'muted' }, t('tools.thinking')) : null,
        this.groups.map((g) => this.groupLine(g)),
        open.length ? h('p', { class: 'muted small-text' }, t('tools.unanswered_stay')) : null);
    }
    fill(box, line, card);
  },
  groupLine(g) {
    const thumbs = (g.tracklets || []).flatMap((x) => (x.thumbs || []).slice(0, GROUP_SEEN));
    const cams = [...new Set((g.tracklets || []).map((x) => x.camera))];
    const head = h('div', { class: 'rb-group-head' },
      h('span', { class: 'rb-thumbs' }, thumbs.map((d) => thumbImg(d))),
      h('span', {}, h('strong', {}, count('tracklets', (g.tracklets || []).length)), ' ', h('span', { class: 'muted' }, `${cams.join(', ')} · ${span(g.t0, g.t1)}`)));
    if (g.auto) return h('div', { class: 'rb-group done' }, head, h('span', {}, '→ ', nameOf(g.suggestion), ' ', h('small', { class: 'muted' }, t('tools.machine_attached'))));
    if (g.done) return h('div', { class: 'rb-group done' }, head, h('span', {}, g.done));
    if (g.pending) return h('div', { class: 'rb-group' }, head, h('span', { class: 'muted' }, t('tools.thinking')));
    const choice = g.choice || (g.suggestion ? { ...g.suggestion, suggested: true } : null);
    const body = h('div', { class: 'rb-group-choice' },
      choice ? h('span', {}, '→ ', h('span', { class: 'rb-thumbs' }, (choice.thumbs || []).slice(0, CHOICE_SEEN).map((d) => thumbImg(d, 'tiny'))), ' ', h('strong', {}, choice.kind === 'new' ? t('tools.ch.new') : nameOf(choice)),
        choice.suggested ? h('small', { class: 'muted' }, ` · ${t('tools.suggested')} · ${say(g.why)}`) : null) : h('span', { class: 'muted' }, say(g.why) || t('tools.no_suggestion')),
      g.refused ? h('span', { class: 'error-line', role: 'alert' }, '⚠ ', g.refused) : null,
      choice && !g.refused && !g.busy ? h('button', { type: 'button', class: 'button small primary', onclick: () => this.place(g, choice) }, t('tools.do_it')) : null,
      h('button', { type: 'button', class: 'linkish', onclick: () => { g.open = !g.open; this.paint(); } }, g.open ? t('tools.cancel') : t('tools.change')),
      h('button', { type: 'button', class: 'linkish', onclick: () => { g.done = t('tools.left_unassigned'); this.paint(); } }, t('tools.leave_unassigned')));
    const chooser = g.open && this.chooserFor ? this.chooserFor(g, (c) => {
      g.open = false;
      if (c.kind === 'unknown') { g.done = t('tools.left_unassigned'); this.paint(); return; }
      g.choice = c;
      g.refused = null;
      this.paint();
    }, () => { g.open = false; this.paint(); }) : null;
    return h('div', { class: 'rb-group' }, head, body, chooser);
  },
  async place(g, choice) {
    const body = this.groupRequest(g, choice, this.reply.answer);
    g.busy = true;
    this.paint();
    const reply = await commit(body, { quietResult: true, errorReply: true });
    g.busy = false;
    if (reply && reply.answer) g.done = say(reply.result);
    else if (reply && reply.refused) g.refused = refusal(reply.refused);
    else if (reply && reply.error) g.refused = t(reply.error.code, reply.error.values);
    else g.done = say(reply && reply.result) || t('tools.done'); // applied, nothing changed (noop)
    this.paint();
  },
};

// why the server did not apply a card's answer, in words: what stands against it (an earlier answer, a chain of
// answers, what the cameras measured); the full choice is made in the person tool, not in the card
function refusal(pv) {
  const items = (pv.against || []).map((a) => (a.kind === 'geometry' && a.sentence ? say(a.sentence)
    : a.kind === 'statement' ? t('tools.refused.statement', { author: a.author || '', when: when(a.ts) })
      : a.kind === 'chain' ? t('tools.refused.chain') : '')).filter(Boolean);
  return [t(pv.needs_choice ? 'edit.needs_choice' : 'edit.needs_accept'), ...new Set(items), t('tools.refused.open')].join(' ');
}
// a plain image (inside buttons and cards: no nested controls)
export function thumbImg(det, cls = '') {
  const img = h('img', { class: `thumb-img ${cls}`.trim(), alt: t('crop.alt', { det }), loading: 'lazy', decoding: 'async', src: cropSource(ctx.recording, det, requestHeight('small')) });
  img.addEventListener('error', () => img.replaceWith(h('span', { class: 'crop-missing small' }, t('crop.missing'))));
  return img;
}

// ------------------------------------------------------------------ the "?" sheet
export function helpSheet(extra = []) {
  const row = (keys, text) => [h('dt', {}, keys.map((k) => h('kbd', {}, k))), h('dd', {}, t(text))];
  const verdicts = (ctx.catalogue ? ctx.catalogue.actions.detection : []).map((a) => row([a.key], a.label));
  const box = h('dialog', { class: 'panel-dialog help-sheet', 'aria-label': t('help.keys.title') },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('help.keys.title')),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    h('h3', {}, t('help.keys.image')),
    h('dl', {}, verdicts, row(['V'], 'help.keys.v'), row([',', '.'], 'help.keys.step')),
    h('p', { class: 'muted small-text' }, t('help.keys.image_how')),
    h('h3', {}, t('help.keys.select')),
    h('dl', {}, row(['↑', '↓'], 'help.keys.updown'), row(['Space'], 'help.keys.space'), row(['Shift', 'click'], 'help.keys.shift'),
      row(['A'], 'help.keys.all'), row(['W'], 'help.keys.track'), row(['E'], 'help.keys.camera'), row(['→', '←'], 'help.keys.fold'), row(['Esc'], 'help.keys.esc')),
    h('h3', {}, t('help.keys.act')),
    h('dl', {}, row(['1', '2', '3'], 'help.keys.digits'), row(['1', '…', '8'], 'help.keys.chooser'), row(['9', '0'], 'help.keys.chooser_fixed'),
      row(['Enter'], 'help.keys.enter'), row(['Z'], 'help.keys.undo'), row(['J', 'R'], 'help.keys.identity'), ...extra.map(([k, x]) => row(k, x))),
    h('h3', {}, t('help.keys.look')),
    h('dl', {}, row(['K'], 'help.keys.k'), row(['C'], 'help.keys.c'), row(['L'], 'help.keys.l'), row(['T'], 'help.keys.t'), row(['I'], 'help.keys.i'), row(['?'], 'help.keys.help')));
  modal(box);
}

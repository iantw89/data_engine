// The tracklet tool's viewer (docs/REDESIGN.md 12.5): an identity as its TRACKS (time-contiguous stretches, containers,
// never an edit unit) -> CAMERA LANES -> tracklets.
// * every track and lane folds; a folded lane is ONE filmstrip sampled across all its tracklets in time order (ticks
//   where a tracklet ends, a thin break where the camera lost the person), with a bar of its stored tracklets and a
//   count; selection survives folding and a folded part says how many of its tracklets are selected;
// * what is unfolded on first paint keeps to about 60 images; an unfolded lane shows its tracklets in chunks that load
//   as they scroll into view; very short tracklets (under one second) are coalesced in one row;
// * "Look at these first": the tracklets that agree least with the rest of the person (GET edit/agreement);
// * per tracklet: "Over time" (T) and "More" (I: earlier answers, the machine's reasons, ids for an admin);
// * a time filter the host may set (V.setFilter: off | an instant | a span, the Person page's slider and 3D row): only
//   the tracklets whose time meets it are listed, a chip says so ("Tracklets at 1:39 · 6 of 81 · Show all ✕"), a
//   selected tracklet outside it stays listed and marked, and a review of "Look at these first" turns it off, saying so;
// * what the person will probably open next is hinted to the server after every draw (V.likely, prefetch.js): the
//   "Look at these first" tracklets' rows and their strips (the split tool's and "Over time"'s first view), then the
//   filmstrips of the folded tracks, then the first rows of the folded lanes - so they show at once when opened.
// createViewer(data, opts) -> V; data = GET edit/person/{id}; V.setData(data) re-renders after a re-read, keeping what
// is open and selected where those tracklets still exist. No page knowledge: opts.onSelection(V) is told.
import { clock, count, ctx, fill, get, h, kbd, nameOf, notePlace, restorePlace, say, span, sum, t, thumbImg, when } from './kit.js';
import { imageCell, trackletOf } from './detection.js';
import { layer } from './keys.js';
import { createReviewNav } from './reviewnav.js';
import { hint } from '../prefetch.js';

const LANE_K = 6;   // images in a folded lane's filmstrip
const BUDGET = 60;  // images on first paint
const CHUNK = 8;    // tracklet rows added at a time in an unfolded lane
const SHORT = 10;   // detections: under one second at 10 Hz
const WINDOW = 2;   // screens above and below the window whose rows keep their images
const STRIP_SLOTS = 12; // session.js SLOTS: the images of a tracklet's strip on first view
const STRIPS_AHEAD = 3; // "Look at these first" tracklets whose strips are made ahead of time
const REVEAL_AHEAD = 4; // "Look at these first" tracklets whose reveal (row, rows near it, track) is hinted, from the one in focus
const NEAR_ROWS = 5;    // rows on each side of a revealed row that are on the screen with it (reveal centres the row)

export function trackClass(k) { return `sw-${((k ?? 0) % 6 + 6) % 6}`; }

export function rowsOf(data) {
  const rows = [];
  for (const tr of data.tracks || []) {
    for (const c of tr.cameras) {
      for (const x of c.tracklets) {
        rows.push({ id: x.id, camera: c.camera, t0: x.t0, t1: x.t1, n: x.n, track: tr.k, one: x.one_person,
          samples: x.samples.map((s) => s.det), sampleT: x.samples.map((s) => s.t) });
      }
    }
  }
  for (const x of data.untimed || []) {
    rows.push({ id: x.id, camera: x.camera, t0: -1, t1: -1, n: x.n, track: 0, one: x.one_person,
      samples: x.samples.map((s) => s.det), sampleT: x.samples.map((s) => s.t) });
  }
  return rows;
}

// an identity's rows as TRACKS (time-contiguous stretches) -> camera lanes, in time order
export function tracksOf(rows) {
  const m = new Map();
  for (const r of rows) {
    const k = r.track ?? 0;
    if (!m.has(k)) m.set(k, { k, t0: r.t0, t1: r.t1, rows: [], cams: new Map() });
    const tr = m.get(k);
    if (r.t0 >= 0) { tr.t0 = tr.t0 < 0 ? r.t0 : Math.min(tr.t0, r.t0); tr.t1 = Math.max(tr.t1, r.t1); }
    tr.rows.push(r);
    if (!tr.cams.has(r.camera)) tr.cams.set(r.camera, []);
    tr.cams.get(r.camera).push(r);
  }
  for (const tr of m.values()) for (const list of tr.cams.values()) list.sort((a, b) => a.t0 - b.t0 || a.id - b.id);
  return [...m.values()].sort((a, b) => (a.k || 1e9) - (b.k || 1e9));
}

// k detections spread over the rows' samples in time order
function pick(rows, k) {
  const pool = [];
  for (const r of rows) r.samples.forEach((d, j) => pool.push({ det: d, row: r.id, t: r.sampleT[j] }));
  pool.sort((a, b) => a.t - b.t);
  if (pool.length <= k) return pool;
  return Array.from({ length: k }, (_, i) => pool[Math.floor(((i + 0.5) * pool.length) / k)]);
}

// the tracks open on first paint: in time order while about BUDGET images allow (a folded track costs 2)
function firstOpen(list, reserved = 12) {
  const open = new Set();
  let used = 2 * list.length + reserved;
  for (const tr of list) {
    const cost = tr.cams.size * (LANE_K + 1) - 2;
    if (used + cost > BUDGET && open.size) break;
    open.add(tr.k);
    used += cost;
  }
  return open;
}

// the images a viewer of `data` shows on first paint (its open tracks' lane filmstrips), for hinting them before it
// is drawn (Work's next question: prefetch.js)
export function firstImages(data, reserved = 12) {
  const list = tracksOf(rowsOf(data));
  const open = firstOpen(list, reserved);
  const out = [];
  for (const tr of list) if (open.has(tr.k)) for (const lane of tr.cams.values()) out.push(...pick(lane, LANE_K).map((p) => ({ det: p.det, role: 'small' })));
  return out;
}

export function createViewer(data, opts = {}) {
  const V = {
    data, person: data.person, rows: rowsOf(data), sel: new Set(), anchor: null, focus: null,
    open: new Set(), openCam: new Set(), shown: new Map(), shortOpen: new Set(), more: new Set(), look: null,
    flagged: [], flaggedAll: false, el: h('section', { class: 'tl-tool', 'aria-label': t('tools.tl.title') }),
    topSlot: h('div', { class: 'tl-top' }), // the follow-up of this viewer's last answers (editbar.js puts it here)
    expanded: new Set(), // rows a person unfolded while a pre-selection folds the others to one line
    runsOpen: new Set(), // rows of a run (consecutive one-line rows shown as one line) that a person listed
    // what an open prompt asks about (Work sets it from the server's prompt after every commit): highlighted, never a
    // one-line row; not the selection, so a commit's clearing of the selection never takes it away
    subject: new Set(),
    // the time filter (docs/REDESIGN.md 12.5.3; only a host that owns a time slider sets it - the Person page):
    // null (off) | {mode: 'instant', t} | {mode: 'span', t0, t1, why?, action?: {label, run}}; always said in a chip
    // while on. filterNote: why it was turned off ('review'), said until the filter changes again
    filter: null, filterNote: null, outside: new Set(),
  };
  const byId = (id) => V.rows.find((r) => r.id === id);
  V.byId = byId;
  V.review = createReviewNav(V); // the floating bar that steps through "Look at these first" (tools/reviewnav.js)

  function tracks() { return tracksOf(V.rows); }
  V.tracks = tracks;

  // what is open on first paint: tracks in time order while about BUDGET images allow (firstOpen)
  function initialFolding() {
    V.open.clear();
    for (const k of firstOpen(tracks(), opts.reserved ?? 12)) V.open.add(k);
  }
  if (opts.openTracks) for (const k of opts.openTracks) V.open.add(k); else initialFolding();

  // ---------------------------------------------------------------- data
  V.setData = (next) => {
    if (next.person.id !== V.person.id) V.review.reset(); // another person: the review of this one ends
    V.data = next;
    V.person = next.person;
    // a tracklet that is unchanged keeps the images it showed: an image just given a verdict stays where it was,
    // with its badge (the server's sampling skips flagged images)
    const before = new Map(V.rows.map((r) => [r.id, r]));
    V.rows = rowsOf(next).map((r) => {
      const old = before.get(r.id);
      return old && old.n === r.n && old.t0 === r.t0 && old.t1 === r.t1 ? { ...r, samples: old.samples, sampleT: old.sampleT } : r;
    });
    const ids = new Set(V.rows.map((r) => r.id));
    V.sel = new Set([...V.sel].filter((x) => ids.has(x)));
    const ks = new Set(V.rows.map((r) => r.track));
    V.open = new Set([...V.open].filter((k) => ks.has(k)));
    V.flagged = V.flagged.filter((f) => ids.has(f.tracklet));
    render();
    loadAgreement();
  };
  async function loadAgreement() {
    if (opts.lookFirst === false) return;
    const id = V.person.id;
    let got;
    try { got = await get(`/edit/agreement?identity=${id}`, { quiet: true }); } catch (_) { return; }
    if (V.person.id !== id) return;
    if (got.pending && V.el.isConnected) setTimeout(loadAgreement, 5000); // the server is still loading what it needs
    const ids = new Set(V.rows.map((r) => r.id));
    V.flagged = got.look_first.filter((f) => ids.has(f.tracklet));
    render();
    V.hintStrips(V.flagged.slice(0, STRIPS_AHEAD).map((f) => f.tracklet), 'flagged');
  }
  // the strips the split tool and "Over time" open with, for tracklets likely to be opened next (the first "Look at
  // these first" ones; the Person page's "may change person" questions): their ids come from GET edit/strip, as
  // session.js asks for them, one at a time, after the page has drawn
  V.hintStrips = async (ids, scope) => {
    const id = V.person.id;
    const out = [];
    for (const tl of ids) {
      const r = byId(tl);
      if (!r || V.person.id !== id) continue;
      try {
        const got = await get(`/edit/strip?tracklet=${r.id}&lo=0&hi=${r.n - 1}&n=${Math.max(1, Math.min(STRIP_SLOTS, r.n))}`, { quiet: true });
        out.push(...got.dets.map((d) => ({ det: d.det, role: 'thumb' })));
      } catch (_) { /* a hint only */ }
    }
    if (V.person.id === id && V.el.isConnected) hint(ctx.recording, `strips:${id}:${scope}`, out);
  };
  // the images reveal(id) puts on the screen, by the rules that draw them (reveal / open1 open the track and the lane
  // and show the lane up to the tracklet; trackSection draws every lane of an open track, laneBlock a folded one as its
  // filmstrip, laneRows an unfolded one's rows; reveal scrolls the row to the middle and windowRows gives images only to
  // rows near the window): the tracklet's own row first, then the NEAR_ROWS rows on each side of it, then the track's
  // folded lanes. Rows of other unfolded lanes are screens away from the row and are left out: every reveal leaves its
  // lane unfolded up to its row, and those rows (hundreds in a long lane) would fill the hint before the next tracklet.
  // One function for every way of stepping through tracklets ("Look at these first", the review bar), so the hints
  // cannot drift from what opens
  const rowImages = (r) => r.samples.slice(0, r.n < SHORT ? 3 : 6).map((det) => ({ det, role: r.n < SHORT ? 'small' : 'thumb' }));
  // [first, then, last]: the row and the rows right next to it (on the screen at once), the other rows near it, the
  // track's folded lanes - so several upcoming tracklets can be hinted what is seen first before what is seen last
  function revealImages(id) {
    const r = byId(id);
    const tr = r && tracks().find((x) => x.k === r.track);
    if (!tr) return [[], [], []];
    const first = [];
    const then = [];
    const last = [];
    const near = (list, at) => list.map((x, i) => [Math.abs(i - at), i, x]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((q) => q[2]);  // nearest first
    const lanes = [...tr.cams.entries()].sort((a, b) => (b[0] === r.camera) - (a[0] === r.camera) || (a[0] < b[0] ? -1 : 1));
    for (const [camera, list] of lanes) {
      const key = `${tr.k}/${camera}`;
      if (camera !== r.camera) {
        if (!V.openCam.has(key)) last.push(...pick(list, LANE_K).map((p) => ({ det: p.det, role: 'small' })));
        continue;
      }
      const rows = list.filter((x) => (x.n >= SHORT) === (r.n >= SHORT)); // the long rows, or the open short ones
      near(rows, rows.indexOf(r)).slice(0, 2 * NEAR_ROWS + 1).forEach((x, i) => (i <= 2 ? first : then).push(...rowImages(x)));
    }
    return [first, then, last];
  }
  V.revealImages = revealImages;
  // the "Look at these first" tracklets in the order they will probably be opened: from the one in focus (the review
  // bar steps forward through them), else from the top of the list
  const upcoming = () => {
    const ids = V.flagged.map((f) => f.tracklet).filter((id) => byId(id));
    const at = ids.indexOf(V.focus);
    return at < 0 ? ids : [...ids.slice(at), ...ids.slice(0, at)];
  };
  // what the person will probably open next, most likely first (hinted after every draw: prefetch.js; one hint holds
  // at most prefetch.PER_HINT images, so the order decides what is made)
  V.likely = () => {
    const out = [];
    const all = tracks();
    const next = upcoming();
    // the next REVEAL_AHEAD "Look at these first" tracklets whole, as opening each draws it; the rest by their own row
    const parts = next.slice(0, REVEAL_AHEAD).map(revealImages);
    for (let k = 0; k < 3; k += 1) for (const p of parts) out.push(...p[k]);
    for (const id of next.slice(REVEAL_AHEAD)) out.push(...rowImages(byId(id)));
    for (const tr of all) {
      if (V.open.has(tr.k)) continue;
      for (const list of tr.cams.values()) out.push(...pick(list, LANE_K).map((p) => ({ det: p.det, role: 'small' })));
    }
    for (const tr of all) {
      if (!V.open.has(tr.k)) continue;
      for (const [camera, list] of tr.cams) {
        if (V.openCam.has(`${tr.k}/${camera}`)) continue;
        for (const r of list.filter((x) => x.n >= SHORT).slice(0, CHUNK)) out.push(...r.samples.slice(0, 6).map((det) => ({ det, role: 'thumb' })));
      }
    }
    return out;
  };
  V.loadAgreement = loadAgreement;
  const flaggedSet = () => new Set(V.flagged.map((f) => f.tracklet));

  // ---------------------------------------------------------------- the time filter
  // A row is in the filter when its time meets the instant / span. A selected row outside it stays listed and marked
  // ("selected, outside this moment"): a selection is never dropped silently. Rows without time are outside any filter.
  const inFilter = (r) => {
    const f = V.filter;
    if (!f) return true;
    if (r.t0 < 0) return false;
    const [a, b] = f.mode === 'instant' ? [f.t, f.t] : [f.t0, f.t1];
    return r.t0 <= b && r.t1 >= a;
  };
  V.inFilter = inFilter;
  V.setFilter = (f) => { V.filter = f; V.filterNote = null; render(); };
  // off, saying why (a review of the suspects); nothing to say when it was already off
  V.filterOff = (note) => { if (!V.filter) return; V.filter = null; V.filterNote = note || null; render(); };
  function filterChip() {
    const f = V.filter;
    if (!f) return V.filterNote ? h('div', { class: 'filter-chip note', role: 'status' }, t(`filter.${V.filterNote}`)) : null;
    const n = V.rows.filter(inFilter).length;
    const where = f.mode === 'instant' ? { time: clock(f.t) } : { from: clock(f.t0), to: clock(f.t1) };
    const text = n ? t(f.mode === 'instant' ? 'filter.at' : 'filter.in', { ...where, shown: n, total: V.rows.length })
      : t(f.mode === 'instant' ? 'filter.none_at' : 'filter.none_span', where);
    return h('div', { class: 'filter-chip', role: 'group', 'aria-label': t('filter.label') },
      f.why ? h('span', { class: 'filter-why' }, say(f.why)) : null,
      h('span', { class: 'filter-text', 'aria-live': 'polite' }, text,
        V.outside.size ? ` · ${t(f.mode === 'instant' ? 'filter.outside_count' : 'filter.outside_count_span', { count: V.outside.size })}` : ''),
      f.action ? h('button', { type: 'button', class: 'button small', onclick: () => f.action.run() }, f.action.label) : null,
      h('button', { type: 'button', class: 'linkish filter-off', onclick: () => V.setFilter(null) }, t('filter.show_all'), ' ✕'));
  }
  const outsideTag = (r) => (V.outside.has(r.id)
    ? h('span', { class: 'filter-out-tag' }, t(V.filter && V.filter.mode === 'span' ? 'filter.outside_span' : 'filter.outside')) : null);

  // ---------------------------------------------------------------- rendering
  function render() {
    const fl = flaggedSet();
    const list = h('div', { class: 'tl-list' });
    // focus: what the page points at is shown whole and everything else one line - a pre-selection (purity, look-alikes)
    // or, where the page asks it (a split prompt: V.focusOnSubject), the prompt's subject
    V.focusMode = Boolean((V.marks && [...V.marks.values()].some((m) => m === 'pre')) || (V.focusOnSubject && V.subject.size));
    const rows = V.filter ? V.rows.filter((r) => inFilter(r) || V.sel.has(r.id)) : V.rows;
    V.outside = new Set(V.filter ? rows.filter((r) => !inFilter(r)).map((r) => r.id) : []);
    for (const tr of V.filter ? tracksOf(rows) : tracks()) list.append(trackSection(tr, fl));
    const head = opts.compact ? null : h('div', { class: 'tl-toolbar' },
      h('h2', {}, t('tools.tl.title'), ' ', h('span', { class: 'muted' }, `(${V.rows.length})`)),
      h('span', { class: 'muted small-text' }, t('tools.tl.hint')),
      V.filterOffer ? V.filterOffer() : null, // "Only the tracklets at <the slider's time>" (the host's; null while on)
      h('span', { class: 'fold-all' },
        h('button', { type: 'button', class: 'linkish', onclick: () => { for (const tr of tracks()) V.open.add(tr.k); render(); } }, t('tools.tl.open_all')), ' · ',
        h('button', { type: 'button', class: 'linkish', onclick: () => { V.open.clear(); V.openCam.clear(); render(); } }, t('tools.tl.fold_all'))));
    const place = V.el.isConnected ? notePlace() : null; // a redraw keeps the reader's place (kit.keepPlace)
    const nav = V.review.view();
    fill(V.el, head, filterChip(), V.topSlot, V.flagged.length ? lookFirst() : null, nav ? h('div', { class: 'review-anchor' }, nav) : null, list);
    paintSelection();
    opts.onRender && opts.onRender(V);
    if (place) restorePlace(place);
    hint(ctx.recording, `viewer:${V.person.id}`, V.likely());
    requestAnimationFrame(() => V.windowRows && V.windowRows());
  }
  V.render = render;

  function lookFirst() {
    const items = V.flagged.map((f) => ({ f, r: byId(f.tracklet) })).filter((x) => x.r);
    const shown = V.flaggedAll ? items : items.slice(0, 4);
    return h('div', { class: 'look-first' },
      h('strong', {}, '⚑ ', t('tools.tl.look_first', { count: items.length })),
      h('div', { class: 'lf-items' }, shown.map(({ f, r }) => h('button', { type: 'button', class: 'lf-item', onclick: () => { V.review.start(r.id); reveal(r.id, true); } },
        r.samples.length ? thumbImg(r.samples[Math.floor(r.samples.length / 2)], '', { pose: true }) : null,
        h('span', {}, h('strong', {}, r.camera), h('small', {}, `${span(r.t0, r.t1)} · ${count('dets', r.n)}`),
          h('small', { class: 'ch-why' }, f.reasons.map((x) => say({ ...x, values: { ...x.values, name: nameOf(V.person) } })).join(' ')))))),
      items.length > 4 ? h('button', { type: 'button', class: 'linkish', onclick: () => { V.flaggedAll = !V.flaggedAll; render(); } },
        V.flaggedAll ? t('tools.less') : t('tools.tl.show_all_flagged', { count: items.length })) : null);
  }

  // open the track and lane of a tracklet, select it, focus it
  function open1(r) {
    V.open.add(r.track);
    const key = `${r.track}/${r.camera}`;
    V.openCam.add(key);
    const lane = V.rows.filter((x) => x.track === r.track && x.camera === r.camera && x.n >= SHORT).sort((a, b) => a.t0 - b.t0);
    const at = lane.indexOf(r);
    if (at >= (V.shown.get(key) || CHUNK)) V.shown.set(key, at + 1);
    if (r.n < SHORT) V.shortOpen.add(key);
  }
  // unfold the rows of many tracklets with ONE redraw (a suggested selection: dozens of rows on a 3,000-tracklet
  // person; one reveal each redrew the whole viewer every time); no focus, no scroll, no selection change
  V.revealMany = (ids, redraw = true) => {
    let any = false;
    for (const id of ids) { const r = byId(id); if (r) { open1(r); any = true; } }
    if (any && redraw) render();
  };
  // `scroll: false`: the caller places the page itself (a split session: editbar.openSession)
  function reveal(id, select = false, { scroll = true } = {}) {
    const r = byId(id);
    if (!r) return;
    V.open.add(r.track);
    const key = `${r.track}/${r.camera}`;
    V.openCam.add(key);
    const lane = V.rows.filter((x) => x.track === r.track && x.camera === r.camera && x.n >= SHORT).sort((a, b) => a.t0 - b.t0);
    const at = lane.indexOf(r);
    if (at >= (V.shown.get(key) || CHUNK)) V.shown.set(key, at + 1);
    if (r.n < SHORT) V.shortOpen.add(key);
    V.expanded.add(id);
    if (select) { V.sel = new Set([id]); V.anchor = id; }
    V.focus = id;
    render();
    changed();
    const node = V.el.querySelector(`.trk-row[data-row="${id}"]`);
    if (scroll) node?.scrollIntoView({ block: 'center' });
    node?.focus({ preventScroll: true });
  }
  V.reveal = reveal;
  // the least scroll that shows `below` (something under the row, e.g. its split panel) while keeping the row's top in
  // view: the row - and what is above it, when it fits - stays the reader's context
  V.showUnder = (id, below) => {
    const row = V.el.querySelector(`.trk-row[data-row="${id}"]`);
    if (!row) return;
    const sticky = [...document.querySelectorAll('.answer-bar')].map((b) => b.getBoundingClientRect().top).filter((y) => y > 0 && y < innerHeight);
    const floor = Math.min(innerHeight, ...sticky) - 8; // the sticky answer bar covers the bottom of the window
    const top = row.getBoundingClientRect().top;
    // what `below` needs is its head (a split panel: its title and images); it is still near empty and grows downward
    // while its images load, so a fixed depth under its top is aimed at, not its bottom of the moment
    const b = (below || row).getBoundingClientRect();
    const bottom = below ? b.top + Math.max(320, innerHeight * 0.5) : b.bottom;
    let dy = bottom > floor ? bottom - floor : 0;
    if (top - dy < 8) dy = top - 8; // never past the row's top (and up to it when it is above the window)
    if (dy) window.scrollBy(0, dy);
  };
  // the track timeline's click: open this track, fold the others (add = keep them)
  V.openOnly = (k, add = false) => {
    if (!add) { V.open.clear(); V.openCam.clear(); }
    V.open.add(k);
    render();
    V.el.querySelector(`.track-sec[data-track="${k}"]`)?.scrollIntoView({ block: 'start', behavior: 'smooth' });
  };

  const selCount = (ids) => ids.filter((x) => V.sel.has(x)).length;
  const selBadge = (ids) => h('span', { class: 'sel-badge hidden', 'data-ids': ids.join(',') });

  function trackSection(tr, fl) {
    const ids = tr.rows.map((r) => r.id);
    const open = V.open.has(tr.k);
    const sec = h('div', { class: `track-sec${open ? ' open' : ''}`, 'data-track': String(tr.k) });
    const line = V.focusMode && !open; // a pre-selection is shown elsewhere: this track is one line
    const head = h('div', { class: `track-head${line ? ' oneline' : ''}`, tabindex: '-1', 'data-track': String(tr.k), 'data-ids': ids.join(','),
      onclick: () => selectMany(ids) },
    h('button', { type: 'button', class: 'fold-btn', 'aria-expanded': String(open), title: open ? t('tools.tl.fold') : t('tools.tl.unfold'),
      onclick: (e) => { e.stopPropagation(); if (open) V.open.delete(tr.k); else V.open.add(tr.k); render(); } }, open ? '▾' : '▸'),
    h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': t('tools.tl.select_track') }),
    h('span', { class: `sw ${trackClass(tr.k)}` }),
    h('strong', {}, tr.k ? t('tools.tl.track', { k: tr.k }) : t('tools.tl.no_time')),
    h('span', { class: 'muted' }, `${tr.k ? `${span(tr.t0, tr.t1)} · ` : ''}${count('cameras', tr.cams.size)} · ${count('tracklets', tr.rows.length)} · ${count('dets', sum(tr.rows, (r) => r.n))}`),
    open || line ? null : h('span', { class: 'head-thumbs' }, pick(tr.rows, 2).map((d) => thumbImg(d.det, 'tiny'))),
    selBadge(ids));
    sec.append(head);
    if (open) for (const [camera, list] of [...tr.cams.entries()].sort()) sec.append(...laneBlock(tr, camera, list, fl));
    return sec;
  }
  function laneBlock(tr, camera, list, fl) {
    const key = `${tr.k}/${camera}`;
    const open = V.openCam.has(key);
    const ids = list.map((r) => r.id);
    const flags = list.filter((r) => fl.has(r.id)).length;
    // while a pre-selection is shown, a lane without a pre-selected row is one line until it is unfolded
    const line = !open && V.focusMode && !list.some((r) => (V.marks && V.marks.get(r.id)) || V.subject.has(r.id));
    if (line) {
      return [h('div', { class: 'lane-row oneline', 'data-lane': key, 'data-ids': ids.join(','), tabindex: '-1',
        onclick: () => selectMany(ids) },
      h('button', { type: 'button', class: 'fold-btn', 'aria-expanded': 'false', title: t('tools.tl.unfold_lane'),
        onclick: (e) => { e.stopPropagation(); V.openCam.add(key); render(); } }, '▸'),
      h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': t('tools.tl.select_lane', { camera }) }),
      h('span', { class: 'cam' }, camera), h('span', {}, span(list[0].t0, list[list.length - 1].t1)),
      h('span', { class: 'muted' }, `${count('tracklets', list.length)} · ${count('dets', sum(list, (r) => r.n))}`), selBadge(ids))];
    }
    const lane = h('div', { class: `lane-row${open ? ' open' : ''}`, 'data-lane': key, 'data-ids': ids.join(','), tabindex: '-1',
      onclick: () => selectMany(ids) },
    h('button', { type: 'button', class: 'fold-btn', 'aria-expanded': String(open), title: open ? t('tools.tl.fold') : t('tools.tl.unfold_lane'),
      onclick: (e) => { e.stopPropagation(); if (open) V.openCam.delete(key); else V.openCam.add(key); render(); } }, open ? '▾' : '▸'),
    h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': t('tools.tl.select_lane', { camera }) }),
    h('div', { class: 'tl-meta' }, h('span', { class: 'cam' }, camera), h('span', {}, span(list[0].t0, list[list.length - 1].t1)),
      h('span', { class: 'muted' }, `${count('tracklets', list.length)} · ${count('dets', sum(list, (r) => r.n))}`),
      flags ? h('span', { class: 'flag-chip' }, '⚑ ', t('tools.tl.flags', { count: flags })) : null, selBadge(ids)),
    open ? laneBar(tr, list) : h('div', { class: 'lane-strip' }, filmstrip(list), laneBar(tr, list)));
    const out = [lane];
    if (open) out.push(...laneRows(key, list, fl));
    return out;
  }
  function filmstrip(list) {
    const picks = pick(list, LANE_K);
    const strip = h('div', { class: 'filmstrip' });
    const index = new Map(list.map((r, i) => [r.id, i]));
    picks.forEach((p, i) => {
      if (i) {
        const a = index.get(picks[i - 1].row);
        const b = index.get(p.row);
        if (b > a) {
          let gap = false;
          for (let j = a; j < b; j += 1) if (list[j + 1].t0 - list[j].t1 > 2 * ctx.hz) gap = true;
          strip.append(h('span', { class: `fs-tick${gap ? ' gap' : ''}`, title: gap ? t('tools.tl.tick_gap') : t('tools.tl.tick') }, b - a > 1 ? `${b - a}` : ''));
        }
      }
      strip.append(imageCell(p.det, 'small', { row: p.row }));
    });
    return strip;
  }
  function laneBar(tr, list) {
    const bar = h('div', { class: 'lane-bar', 'aria-hidden': 'true' });
    const w = Math.max(1, tr.t1 - tr.t0);
    list.forEach((r, i) => {
      if (r.t0 < 0) return;
      const seg = h('span', { class: `lb-seg${i % 2 ? ' odd' : ''}`, 'data-row': String(r.id) });
      seg.style.left = `${(100 * (r.t0 - tr.t0)) / w}%`;
      seg.style.width = `${Math.max(0.3, (100 * (r.t1 - r.t0 + 1)) / w)}%`;
      bar.append(seg);
    });
    return bar;
  }
  // an unfolded lane: its tracklets in time order, CHUNK more each time the end scrolls into view
  function laneRows(key, list, fl) {
    const longs = list.filter((r) => r.n >= SHORT);
    const shorts = list.filter((r) => r.n < SHORT);
    const out = [];
    const limit = V.shown.get(key) || CHUNK;
    // beside what is in focus, a run of two or more one-line rows is ONE line ("26 tracklets ▸"): the rows between the
    // top of the lane and the subject never stand between the question and what it asks about
    const shownLongs = longs.slice(0, limit);
    for (let i = 0; i < shownLongs.length;) {
      let j = i;
      while (j < shownLongs.length && oneLine(shownLongs[j]) && !V.runsOpen.has(shownLongs[j].id)) j += 1;
      if (j - i >= 2) { out.push(runRow(shownLongs.slice(i, j))); i = j; continue; }
      const r = shownLongs[i];
      out.push(trackletRow(r, fl));
      if (V.look && V.look.row === r.id) out.push(V.look.el);
      i += 1;
    }
    if (longs.length > limit) {
      const more = h('div', { class: 'more-rows' }, h('button', { type: 'button', class: 'linkish', onclick: () => { V.shown.set(key, limit + CHUNK * 3); render(); } },
        t('tools.tl.more_rows', { count: Math.min(CHUNK * 3, longs.length - limit), left: longs.length - limit })));
      observeOnce(more, () => { V.shown.set(key, limit + CHUNK); render(); });
      out.push(more);
    }
    if (shorts.length) {
      const sids = shorts.map((r) => r.id);
      const open = V.shortOpen.has(key);
      out.push(h('div', { class: 'tl-short', 'data-ids': sids.join(','), onclick: () => selectMany(sids) },
        h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': t('tools.tl.short', { count: shorts.length }) }),
        h('span', {}, t('tools.tl.short', { count: shorts.length }), ` · ${count('dets', sum(shorts, (r) => r.n))}`),
        h('span', { class: 'crops' }, pick(shorts, 3).map((d) => thumbImg(d.det, 'tiny'))),
        selBadge(sids),
        h('button', { type: 'button', class: 'linkish', onclick: (e) => { e.stopPropagation(); if (open) V.shortOpen.delete(key); else V.shortOpen.add(key); render(); } },
          open ? t('tools.tl.hide') : t('tools.tl.show'))));
      if (open) {
        const lim = V.shown.get(`${key}/short`) || CHUNK;
        for (const r of shorts.slice(0, lim)) out.push(trackletRow(r, fl, true));
        if (shorts.length > lim) {
          const more = h('div', { class: 'more-rows' }, h('button', { type: 'button', class: 'linkish', onclick: () => { V.shown.set(`${key}/short`, lim + CHUNK * 4); render(); } },
            t('tools.tl.more_rows', { count: Math.min(CHUNK * 4, shorts.length - lim), left: shorts.length - lim })));
          observeOnce(more, () => { V.shown.set(`${key}/short`, lim + CHUNK); render(); });
          out.push(more);
        }
      }
    }
    return out;
  }
  function observeOnce(node, fn) {
    if (!window.IntersectionObserver) return;
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); if (node.isConnected) fn(); }
    }, { rootMargin: '200px' });
    setTimeout(() => { if (node.isConnected) io.observe(node); }, 50);
  }
  // beside what is in focus a row is one line unless a person unfolded it; selected, subject and suggested rows are
  // always shown whole. `foldable`: unfolded by the person only - it folds back the way it opened (▾, or ←)
  const foldableRow = (r) => V.focusMode && !(V.marks && V.marks.get(r.id)) && !V.sel.has(r.id) && !V.subject.has(r.id);
  const oneLine = (r) => foldableRow(r) && !V.expanded.has(r.id);
  // a run of one-line rows as one line: ▸ lists them (one line each, each unfoldable); click selects them all
  function runRow(list) {
    const ids = list.map((r) => r.id);
    const node = h('div', { class: 'trk-row oneline run', tabindex: '-1', 'data-ids': ids.join(','),
      onclick: () => selectMany(ids) },
    h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': t('tools.tl.run', { count: list.length }) }),
    h('button', { type: 'button', class: 'fold-btn', 'aria-expanded': 'false', title: t('tools.tl.unfold'),
      onclick: (e) => { e.stopPropagation(); for (const id of ids) V.runsOpen.add(id); render(); } }, '▸'),
    h('span', {}, t('tools.tl.run', { count: list.length })), h('span', {}, span(list[0].t0, list[list.length - 1].t1)),
    h('span', { class: 'muted' }, count('dets', sum(list, (r) => r.n))), selBadge(ids));
    return node;
  }
  function trackletRow(r, fl, small = false) {
    const mark = V.marks && V.marks.get(r.id); // a suggested selection's row (suggest.js): pre-ticked / listed
    const foldable = foldableRow(r);
    if (foldable && !V.expanded.has(r.id)) { // one line beside what is in focus
      const node = h('div', { class: 'trk-row oneline', role: 'checkbox', tabindex: V.focus === r.id ? '0' : '-1', 'data-row': String(r.id),
        'aria-checked': 'false', 'aria-label': `${r.camera} ${span(r.t0, r.t1)}, ${count('dets', r.n)}` },
      h('input', { type: 'checkbox', tabindex: '-1', 'aria-hidden': 'true' }),
      h('button', { type: 'button', class: 'fold-btn', 'aria-expanded': 'false', title: t('tools.tl.unfold'),
        onclick: (e) => { e.stopPropagation(); V.expanded.add(r.id); render(); } }, '▸'),
      h('span', {}, span(r.t0, r.t1)), h('span', { class: 'muted' }, `${r.camera} · ${count('dets', r.n)}`), outsideTag(r));
      node.addEventListener('click', (e) => clickRow(r.id, e));
      return node;
    }
    const node = h('div', { class: `trk-row${small ? ' small' : ''}${mark ? ` sug-${mark}` : ''}${V.outside.has(r.id) ? ' filter-out' : ''}`, role: 'checkbox', tabindex: V.focus === r.id ? '0' : '-1', 'data-row': String(r.id),
      'aria-checked': 'false', 'aria-label': `${r.camera} ${span(r.t0, r.t1)}, ${count('dets', r.n)}` },
    h('input', { type: 'checkbox', tabindex: '-1', 'aria-hidden': 'true' }),
    h('div', { class: 'tl-meta' },
      foldable ? h('button', { type: 'button', class: 'fold-btn', 'aria-expanded': 'true', title: t('tools.tl.fold'),
        onclick: (e) => { e.stopPropagation(); foldRow(r.id); } }, '▾') : null,
      h('span', {}, span(r.t0, r.t1)), h('span', { class: 'muted' }, count('dets', r.n)),
      fl.has(r.id) ? h('span', { class: 'flag-chip' }, '⚑ ', t('tools.tl.flag_short')) : null,
      r.one ? h('span', { class: 'tl-badge' }, '✓ ', t('tools.tl.one_person')) : null,
      h('span', { class: 'subject-tag' }, '? ', t('tools.tl.subject')),
      mark ? h('span', { class: `sug-tag ${mark}` }, t(`tools.sug.tag.${mark}`)) : null,
      outsideTag(r),
      h('span', { class: 'row-tools' },
        h('button', { type: 'button', class: 'linkish', onclick: (e) => { e.stopPropagation(); toggleLook(r.id); } }, t('tools.tl.over_time'), kbd('T')),
        h('button', { type: 'button', class: 'linkish', onclick: (e) => { e.stopPropagation(); toggleMore(r.id); } }, V.more.has(r.id) ? t('tools.less') : t('tools.more'), kbd('I')))),
    h('div', { class: 'tl-crops' }, r.samples.slice(0, small ? 3 : 6).map((d) => imageCell(d, small ? 'small' : 'thumb', { row: r.id }))),
    V.more.has(r.id) ? rowMore(r) : null);
    node._crops = () => r.samples.slice(0, small ? 3 : 6).map((d) => imageCell(d, small ? 'small' : 'thumb', { row: r.id }));
    node.addEventListener('click', (e) => clickRow(r.id, e));
    node.addEventListener('focusin', () => { V.focus = r.id; });
    return node;
  }
  // folded away: earlier answers about it, why the machine put it here, ids (admin)
  function rowMore(r) {
    const box = h('div', { class: 'fold-more' }, h('p', { class: 'muted' }, t('app.loading')));
    Promise.all([get(`/edit/reasons?tracklet=${r.id}`, { quiet: true }).catch(() => null), get(`/edit/about?tracklets=${r.id}&limit=5`, { quiet: true }).catch(() => null)]).then(([reasons, about]) => {
      const st = about ? about.statements : [];
      fill(box,
        h('h4', {}, t('tools.tl.earlier')),
        st.length ? h('ul', {}, st.map((s) => h('li', {}, h('strong', {}, s.author), ` · ${when(s.ts)} · ${say(s.said)}`))) : h('p', { class: 'muted' }, t('tools.none')),
        h('h4', {}, t('tools.tl.reasons')),
        reasons && reasons.machine.length ? h('ul', {}, reasons.machine.slice(0, 6).map((m) => h('li', {}, say(m.sentence)))) : h('p', { class: 'muted' }, t('tools.none')),
        reasons && reasons.people ? h('p', {}, say(reasons.people)) : null,
        ctx.admin ? h('p', { class: 'muted small-text' }, t('tools.tl.ids', { tracklet: String(r.id), identity: String(V.person.id) })) : null);
    });
    return box;
  }
  // a row the person unfolded beside a pre-selection, back to one line (▾ or ←): with what it had open (More, Over time)
  function foldRow(id, draw = true) {
    V.expanded.delete(id);
    V.more.delete(id);
    if (V.look && V.look.row === id) V.look = null;
    if (draw) { render(); focusRow(id); }
  }
  function toggleMore(id) { if (V.more.has(id)) V.more.delete(id); else V.more.add(id); V.expanded.add(id); render(); focusRow(id); }
  V.toggleMore = toggleMore;
  function toggleLook(id) {
    if (V.look && V.look.row === id) { V.look = null; render(); focusRow(id); return; }
    const r = byId(id);
    if (!r || !opts.lookFor) return;
    V.look = { row: id, el: opts.lookFor(r, () => toggleLook(id)) };
    render();
  }
  V.toggleLook = toggleLook;

  // ---------------------------------------------------------------- selection
  function visibleOrder() {
    return [...V.el.querySelectorAll('.trk-row, .lane-row:not(.open), .tl-short')]
      .flatMap((n) => (n.dataset.ids ? n.dataset.ids.split(',').map(Number) : [Number(n.dataset.row)]));
  }
  function clickRow(id, e) {
    if (e.shiftKey && V.anchor !== null) {
      const order = visibleOrder();
      const a = order.indexOf(V.anchor);
      const b = order.indexOf(id);
      if (a >= 0 && b >= 0) for (const x of order.slice(Math.min(a, b), Math.max(a, b) + 1)) V.sel.add(x);
    } else if (V.sel.has(id)) V.sel.delete(id); else V.sel.add(id);
    V.anchor = id;
    V.focus = id;
    changed();
  }
  V.clickRow = clickRow;
  // a group (track, lane, run, the short tracklets; W / E) joins the selection, or leaves it when all of it is selected:
  // the tool is always multi-select, the same as a row's click - nothing else selected is ever dropped
  function selectMany(ids) {
    const all = ids.length > 0 && ids.every((x) => V.sel.has(x));
    for (const x of ids) if (all) V.sel.delete(x); else V.sel.add(x);
    V.anchor = ids[ids.length - 1] ?? null;
    changed();
  }
  V.selectMany = selectMany;
  V.selectAll = () => { const ids = V.rows.map((r) => r.id); V.sel = ids.every((x) => V.sel.has(x)) ? new Set() : new Set(ids); changed(); };
  V.clear = () => { V.sel.clear(); changed(); };
  function changed() { paintSelection(); opts.onSelection && opts.onSelection(V); }
  V.selected = () => V.rows.filter((r) => V.sel.has(r.id));
  // exactly one whole track selected (its number), else null
  V.wholeTrack = () => {
    if (!V.sel.size) return null;
    for (const tr of tracks()) {
      const ids = tr.rows.map((r) => r.id);
      if (tr.k && ids.length === V.sel.size && ids.every((x) => V.sel.has(x))) return tr;
    }
    return null;
  };
  function paintSelection() {
    for (const node of V.el.querySelectorAll('.trk-row')) {
      const on = V.sel.has(Number(node.dataset.row));
      node.classList.toggle('on', on);
      node.classList.toggle('subject', V.subject.has(Number(node.dataset.row)));
      node.setAttribute('aria-checked', String(on));
      const box = node.querySelector(':scope > input');
      if (box) box.checked = on;
      node.tabIndex = Number(node.dataset.row) === V.focus ? 0 : -1;
    }
    for (const node of V.el.querySelectorAll('.lane-row, .track-head, .tl-short')) {
      const ids = node.dataset.ids.split(',').map(Number);
      const n = selCount(ids);
      node.classList.toggle('on', n === ids.length && n > 0);
      node.classList.toggle('some', n > 0 && n < ids.length);
      const box = node.querySelector(':scope > input');
      if (box) { box.checked = n === ids.length && n > 0; box.indeterminate = n > 0 && n < ids.length; }
    }
    for (const b of V.el.querySelectorAll('.sel-badge')) {
      const n = selCount(b.dataset.ids.split(',').map(Number));
      b.textContent = n ? t('tools.tl.n_selected', { count: n }) : '';
      b.classList.toggle('hidden', !n);
    }
    for (const s of V.el.querySelectorAll('.lb-seg')) s.classList.toggle('on', V.sel.has(Number(s.dataset.row)));
  }
  V.paintSelection = paintSelection;
  function focusRow(id) {
    const node = V.el.querySelector(`.trk-row[data-row="${id}"]`);
    if (!node) return;
    V.focus = id;
    paintSelection();
    node.focus();
    node.scrollIntoView({ block: 'nearest' });
  }
  V.focusRow = focusRow;
  // where the edit bar goes: right under the last selected thing on screen (a row, a folded lane or track). `mine`: the
  // rows the person selected themself (editbar: the selection the pending edit started from) - the bar stays under the
  // last of those, so rows a suggestion ticks elsewhere in the list (look-alikes, 13.2) never carry it out of view
  V.dockAnchor = (mine = null) => {
    const own = mine && [...mine].some((x) => V.sel.has(x)) ? new Set([...mine].filter((x) => V.sel.has(x))) : V.sel;
    const nodes = [...V.el.querySelectorAll('.trk-row, .lane-row, .track-head, .tl-short')].filter((n) => {
      if (n.classList.contains('trk-row')) return own.has(Number(n.dataset.row));
      if (n.classList.contains('lane-row') && n.classList.contains('open')) return false;
      if (n.classList.contains('track-head') && n.closest('.track-sec').classList.contains('open')) return false;
      return n.dataset.ids.split(',').some((x) => own.has(Number(x)));
    });
    let a = nodes[nodes.length - 1] || null;
    while (a && a.nextElementSibling && a.nextElementSibling.classList.contains('strip-panel')) a = a.nextElementSibling;
    return a;
  };
  // the rest of the person that is on screen: images of its tracklets other than `exclude` (what "not this person"
  // is measured against; never an image the person did not see)
  V.restDets = (exclude) => {
    const skip = new Set(exclude.map(Number));
    const mine = new Set(V.rows.map((r) => r.id));
    const extra = opts.extraRest ? opts.extraRest() : [];
    const shown = [...V.el.querySelectorAll('.img-cell[data-det]:not([data-look])')].map((c) => Number(c.dataset.det)); // (look: the chain view's)
    return [...new Set([...shown, ...extra])].filter((d) => {
      const tl = trackletOf(d);
      return tl !== undefined && tl !== null && mine.has(tl) && !skip.has(tl);
    }).slice(0, 80);
  };

  // Windowed rows: a tracklet row far from the window (more than WINDOW screens away) keeps its place and size but
  // drops its images; they come back as it nears the window. The DOM then holds the images of a few screens only,
  // however long a lane is unfolded.
  let ticking = false;
  function windowRows() {
    ticking = false;
    if (!V.el.isConnected) { window.removeEventListener('scroll', onScroll); return; }
    const far = WINDOW * innerHeight;
    for (const node of V.el.querySelectorAll('.trk-row')) {
      const box = node.querySelector(':scope > .tl-crops');
      if (!box || !node._crops) continue;
      const r = node.getBoundingClientRect();
      const away = r.bottom < -far || r.top > innerHeight + far;
      if (away && !box.dataset.parked) {
        box.style.height = `${box.offsetHeight}px`;
        box.replaceChildren();
        box.dataset.parked = '1';
      } else if (!away && box.dataset.parked) {
        box.replaceChildren(...node._crops());
        box.style.height = '';
        delete box.dataset.parked;
      }
    }
  }
  function onScroll() { if (!ticking) { ticking = true; requestAnimationFrame(windowRows); } }
  window.addEventListener('scroll', onScroll, { passive: true });
  V.windowRows = windowRows;

  // ---------------------------------------------------------------- keys (keys.js, scope viewer): the same on every
  // page. The item they act on: the track, lane or tracklet under the pointer, else the cursor (moved by ↑ ↓).
  const ITEMS = '.track-head, .lane-row, .trk-row';
  const items = () => [...V.el.querySelectorAll(ITEMS)];
  function current() {
    const under = document.querySelector(`${ITEMS}:hover`);
    if (under && V.el.contains(under)) return under;
    return V.cursor ? V.el.querySelector(V.cursor) : null;
  }
  function cursorTo(node) {
    if (!node) return;
    for (const n of items()) n.tabIndex = -1;
    node.tabIndex = 0;
    node.focus({ preventScroll: true });
    node.scrollIntoView({ block: 'nearest' });
    V.cursor = node.dataset.row ? `.trk-row[data-row="${node.dataset.row}"]` : node.dataset.lane ? `.lane-row[data-lane="${CSS.escape(node.dataset.lane)}"]` : `.track-head[data-track="${node.dataset.track}"]`;
    if (node.dataset.row) V.focus = Number(node.dataset.row);
  }
  const rowAt = () => { const c = current(); return c && c.dataset.row ? byId(Number(c.dataset.row)) : (V.focus !== null ? byId(V.focus) : null); };
  function move(by, e) {
    const list = items();
    if (!list.length) return true;
    const at = list.indexOf(V.cursor ? V.el.querySelector(V.cursor) : null);
    const next = list[Math.max(0, Math.min(list.length - 1, at < 0 ? 0 : at + by))];
    cursorTo(next);
    if (e.shiftKey && next.dataset.row) { V.sel.add(Number(next.dataset.row)); changed(); cursorTo(V.el.querySelector(V.cursor)); }
    return true;
  }
  function fold(open) {
    const c = current();
    if (!c) return false;
    if (c.classList.contains('track-head')) { const k = Number(c.dataset.track); if (open) V.open.add(k); else V.open.delete(k); }
    else if (c.classList.contains('lane-row')) { const k = c.dataset.lane; if (open) V.openCam.add(k); else V.openCam.delete(k); }
    else { const id = Number(c.dataset.row); if (open) V.expanded.add(id); else { foldRow(id, false); } }
    const sel = V.cursor;
    render();
    if (sel) cursorTo(V.el.querySelector(sel));
    return true;
  }
  layer({ scope: 'viewer', el: V.el, keys: [
    { keys: ['ArrowDown'], label: 'help.keys.updown', run: (e) => (e.target.closest && e.target.closest('.ts-controls') ? false : move(1, e)) },
    { keys: ['ArrowUp'], label: 'help.keys.updown', run: (e) => (e.target.closest && e.target.closest('.ts-controls') ? false : move(-1, e)) },
    { keys: ['ArrowRight'], label: 'help.keys.fold', run: () => fold(true) },
    { keys: ['ArrowLeft'], label: 'help.keys.fold', run: () => fold(false) },
    { keys: [' '], label: 'help.keys.space', run: () => {
      const c = current();
      if (!c) return false;
      if (c.classList.contains('trk-row')) clickRow(Number(c.dataset.row), { shiftKey: false });
      else selectMany(c.dataset.ids.split(',').map(Number));
      return true;
    } },
    { keys: ['A'], label: 'help.keys.all', run: () => { V.selectAll(); return true; } },
    { keys: ['W'], label: 'help.keys.track', run: () => { const r = rowAt(); if (!r) return false; selectMany(V.rows.filter((x) => x.track === r.track).map((x) => x.id)); return true; } },
    { keys: ['E'], label: 'help.keys.camera', run: () => { const r = rowAt(); if (!r) return false; selectMany(V.rows.filter((x) => x.track === r.track && x.camera === r.camera).map((x) => x.id)); return true; } },
    { keys: ['T'], label: 'help.keys.t', run: () => { const r = rowAt(); if (!r) return false; toggleLook(r.id); return true; } },
    { keys: ['I'], label: 'help.keys.i', run: () => { const r = rowAt(); if (!r) return false; toggleMore(r.id); return true; } },
  ] });

  render();
  loadAgreement();
  return V;
}


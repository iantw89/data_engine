// People: two lists with the same identity cards (docs/REDESIGN.md 12.5).
// * PEOPLE - the sizeable identities as lanes over time (GET people; thumbnails nearest each person's mean appearance),
//   the counts of what is left for each from done.py loaded after the page (GET done), multi-select -> "These are the same person" (identity
//   same_as requests as one answer, with preview). Open questions (GET prompt/open: the prompts Work serves, one
//   source) mark the lanes involved ("1 open question", a button opening that prompt in Work); the sort "open
//   questions first" lists only those people, the most questions first.
// * UNASSIGNED - everything below the size threshold (GET edit/unassigned: thousands on a long recording, most tiny):
//   ordered by size, by time or by camera, filtered to a time range or a camera, single-detection fragments hidden by
//   default (with their count); each fragment a small card (identity.js fragmentCard): "More images" expands it in
//   place with more images of that person, for looking (docs/REDESIGN.md 12.10); its name opens the Person page in a
//   new tab, so the selection, the scroll and the expanded cards here stay. Multi-select -> "These belong to…" (the
//   person chooser) or "Not a person" (tracklet not_person over the selection), with preview; what a person saw of a
//   card is its own images plus, while expanded, its more images ("Not a person" needs an image of every tracklet).
//   Expanded cards stay expanded through the windowing, a commit (the list read again) and a change of the selection.
//   The list is windowed: pages are fetched as the end scrolls into view and pages far from the window are replaced
//   by spacers of their height.
// The edit bar of both lists is one bar at the bottom; after a commit both lists are read again (kit.onChanged).
import { api, recordingPath } from '../api.js';
import {
  afterChanged, clock, commit, count, ctx, fill, get, guardLeave, h, kbd, loadCatalogue, looksRows, nameOf, onChanged, preview, say, setContext, sum, t, timings,
} from '../tools/kit.js';
import { layer } from '../tools/keys.js';
import { showRecent } from '../tools/answers.js';
import { followUp } from '../tools/followup.js';
import { imageCell } from '../tools/detection.js';
import { recall } from '../prefetch.js';
import { personUrl, prepare } from '../tools/linkhints.js';
import { keptChooser, choiceName } from '../tools/chooser.js';
import { againstView, asked, previewButtons } from '../tools/preview.js';
import { cardImages, fragmentCard } from '../tools/identity.js';
import { compareImages, groupFrame, personChoice, suggestionBlock } from '../tools/groups.js';
import { host, viewerWithBar } from '../tools/someone.js';

const PAGE = 50;
const FRAG_PAGE = 40; // entries (a group counts once) per request
const STRIP_MAX = 24; // a collapsed group shows one image of each of its first 24 members; more: "Show every box"
const PENDING_MS = 2500; // suggestions still being computed are asked again after this long
const MAX_ANSWER = 200; // requests (statements) in one answer: edits.MAX_REQUESTS (docs/REDESIGN.md 12.11)
let detach = null;

export function progressText(progress) {
  if (!progress) return '';
  return t('progress.text', { share: `${(progress.share * 100).toFixed(1)}%`, count: progress.people, min: progress.min_clear });
}

export async function render(main, context) {
  if (detach) detach();
  await loadCatalogue();
  const params = new URLSearchParams(location.search);
  const view = { tab: params.get('view') === 'unassigned' ? 'unassigned' : 'people', sort: 'size', shown: PAGE, selected: new Map(),
    frag: { sort: 'suggested', camera: '', from: '', to: '', singles: false }, fragSel: new Map(), pending: null,
    looks: { open: new Set(), data: new Map() }, // the Unassigned cards expanded ("More images") and what they loaded
    entries: new Map(), entryOf: new Map(), // the loaded entries by key {e, page}; identity -> its entry's key
    open: new Set(), current: null, after: null, ask: null }; // groups shown box by box; the current entry; the one after it
  const root = h('div', { class: 'tools people-page' }, h('p', { class: 'muted' }, t('app.loading')));
  main.append(root);
  let data = null;
  let done = null;
  let open = null; // {by_identity: {id: count}} from GET prompt/open
  const bar = h('div', { class: 'dock people-dock', hidden: true });
  const listBox = h('div', {});
  // the lanes unfolded into the person's viewer ("Closer"), by identity: kept when the lanes are drawn again (a change
  // anywhere, a sort) and read again in place, so that what the person is doing in one is never thrown away
  const closers = new Map();

  // ---------------------------------------------------------------- the people (lanes)
  // while the recording's questions are still being prepared, ask again a little later (markers fill in then)
  let openRetry = null;
  async function loadOpen() {
    try { open = await get('/prompt/open', { quiet: true }); } catch (_) { open = { by_identity: {}, ready: true }; }
    if (open.ready === false && !openRetry) {
      openRetry = setTimeout(async () => {
        openRetry = null;
        if (!root.isConnected) return;
        open = null;
        if (view.sort === 'open') { await loadPeople(); if (view.tab === 'people') drawPeople(); }
        markOpen();
      }, 5000);
    }
    return open;
  }
  async function loadPeople() {
    if (view.sort === 'open') {
      const by = (await loadOpen()).by_identity || {};
      const ids = Object.keys(by).sort((a, b) => by[b] - by[a] || Number(a) - Number(b)).slice(0, view.shown);
      data = ids.length ? await api(recordingPath(context.recording, `/people?${new URLSearchParams({ ids: ids.join(','), limit: '200' })}`))
        : { ...(data || {}), people: [], total: 0 };
      if (!data.timeline) data = await api(recordingPath(context.recording, '/people?limit=1')).then((d) => ({ ...d, people: [], total: 0 }));
      setContext({ hz: data.timeline.hz || 10, seconds: data.timeline.seconds });
      return;
    }
    const lanes = [];
    let page = null;
    do {
      const q = new URLSearchParams({ sort: view.sort, offset: String(lanes.length), limit: String(Math.min(200, view.shown - lanes.length)) });
      page = await api(recordingPath(context.recording, `/people?${q}`));
      lanes.push(...page.people);
    } while (lanes.length < view.shown && lanes.length < page.total);
    data = { ...page, people: lanes };
    setContext({ hz: data.timeline.hz || 10, seconds: data.timeline.seconds });
  }
  function statusOf(p) {
    if (!done) return h('span', { class: 'lane-status muted small-text', 'data-id': String(p.id) }, t('left.checking'));
    const lane = done.lanes[String(p.id)];
    if (!lane) return h('span', { class: 'lane-status' });
    const o = lane.open;
    const parts = [];
    if (o.undecided) parts.push(t('left.open.undecided', { count: o.undecided }));
    if (o.who) parts.push(t('left.open.who', { count: o.who }));
    if (o.inside) parts.push(t('left.open.inside', { count: o.inside }));
    if (o.gaps) parts.push(t('left.open.gaps', { count: o.gaps }));
    // counts of what is listed as left, never a verdict on the person (an empty list is not "done")
    return h('span', { class: 'lane-status' }, parts.length ? h('span', { class: 'muted small-text' }, parts.join(' · ')) : null);
  }
  // "N open questions" on a lane: opens the person's first open prompt in Work
  function openMark(p) {
    const n = open && open.by_identity ? open.by_identity[String(p.id)] || 0 : 0;
    if (!n) return h('span', { class: 'lane-open-q', 'data-id': String(p.id) });
    return h('span', { class: 'lane-open-q', 'data-id': String(p.id) }, h('button', { type: 'button', class: 'linkish open-q', onclick: async () => {
      let got;
      try { got = await get(`/prompt/open?identity=${p.id}`, { quiet: true }); } catch (_) { return; }
      const first = (got.prompts || [])[0];
      // a person run: Work goes through this person's open questions, then back to the person's page
      if (first) location.assign(`/r/${encodeURIComponent(context.recording)}/suggested?person=${p.id}&prompt=${encodeURIComponent(first.id)}`);
    } }, t('people.open_q', { count: n })));
  }
  async function markOpen() {
    if (!open) await loadOpen();
    if (!root.isConnected || !data) return;
    for (const node of root.querySelectorAll('.lane-open-q[data-id]')) {
      const p = data.people.find((x) => String(x.id) === node.dataset.id);
      if (p) node.replaceWith(openMark(p));
    }
  }
  async function loadDone() {
    try { done = await api(recordingPath(context.recording, '/done'), { quiet: true }); } catch (_) { return; }
    if (!root.isConnected) return;
    for (const node of root.querySelectorAll('.lane-status[data-id]')) {
      const p = data.people.find((x) => String(x.id) === node.dataset.id);
      if (p) node.replaceWith(statusOf(p));
    }
  }
  function lane(p, spanAll) {
    const bars = h('div', { class: 'lane-bars' });
    for (const tr of p.tracks) {
      const b = h('span', { class: `bar track-${tr.k % 6}`, title: t('tools.id.track_title', { k: tr.k, from: clock(tr.t0), to: clock(tr.t1), tracklets: count('tracklets', tr.n_tracklets) }) });
      b.style.left = `${(100 * tr.t0) / spanAll}%`;
      b.style.width = `${Math.max(0.15, (100 * (tr.t1 - tr.t0 + 1)) / spanAll)}%`;
      bars.append(b);
    }
    const check = h('input', { type: 'checkbox', checked: view.selected.has(p.id), 'aria-label': t('people.select', { name: nameOf(p) }),
      onchange: (e) => { if (e.target.checked) view.selected.set(p.id, p); else view.selected.delete(p.id); view.pending = null; view.left = 0; drawBar(); } });
    // the lane unfolds in place into the person's viewer (its edit bar too): by its button, or by "Someone else" on
    // one of its thumbnails (someone.js)
    let V = null;
    const slot = () => li.querySelector(':scope > .lane-open');
    const toggle = h('button', { type: 'button', class: 'linkish', 'aria-expanded': 'false', onclick: async () => {
      if (slot()) { slot().remove(); V = null; closers.delete(p.id); toggle.textContent = t('tools.work.closer'); toggle.setAttribute('aria-expanded', 'false'); return; }
      await unfold();
    } }, t('tools.work.closer'));
    let rest = null; // the pointer resting on "Closer" prepares the person it opens (tools/linkhints.js)
    toggle.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse' && !slot()) rest = setTimeout(() => prepare(context.recording, p.id), 300); });
    toggle.addEventListener('pointerleave', () => clearTimeout(rest));
    async function unfold() {
      if (slot() && V) return V;
      toggle.textContent = t('tools.work.closer_hide');
      toggle.setAttribute('aria-expanded', 'true');
      const box = slot() || li.appendChild(h('div', { class: 'lane-open frag-open' }, h('p', { class: 'muted' }, t('app.loading'))));
      let got;
      try { got = await (recall(personUrl(context.recording, p.id)) || get(`/edit/person/${p.id}?per=6`, { quiet: true })); } catch (_) { fill(box, h('p', { class: 'error' }, t('person.gone'))); return null; }
      V = viewerWithBar(got);
      fill(box, V.el);
      closers.set(p.id, { V, box });
      return V;
    }
    const li = h('li', { class: `lane${view.selected.has(p.id) ? ' on' : ''}` }, check,
      looksRows(p.looks, (d) => imageCell(d, 'small'), 2) || (p.reps.length ? h('div', { class: 'lane-thumbs' }, p.reps.map((d) => imageCell(d, 'small'))) : h('span', { class: 'crop-missing' }, '–')),
      h('div', { class: 'lane-name' }, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people/${p.id}` }, nameOf(p)),
        h('span', { class: 'muted small-text' }, t('people.lane_facts', { count: p.n, cameras: count('cameras', p.cameras.length) })), statusOf(p), openMark(p), toggle),
      bars);
    const kept = closers.get(p.id);
    if (kept) { V = kept.V; li.append(kept.box); toggle.textContent = t('tools.work.closer_hide'); toggle.setAttribute('aria-expanded', 'true'); }
    host(li, { identity: p.id, viewer: () => (slot() ? V : null), unfold });
    return li;
  }
  function axisRow(spanAll) {
    const seconds = spanAll / ctx.hz;
    const step = [60, 120, 300, 600, 900, 1800, 3600].find((s) => seconds / s <= 8) || 3600;
    const row = h('div', { class: 'axis' });
    for (let s = 0; s <= seconds; s += step) { const x = h('span', { class: 'tick' }, clock(s * ctx.hz)); x.style.left = `${(100 * s * ctx.hz) / spanAll}%`; row.append(x); }
    return h('div', { class: 'tl-row' }, h('span', { class: 'tl-label' }), row);
  }
  function drawPeople() {
    for (const id of [...closers.keys()]) if (!data.people.some((x) => x.id === id)) closers.delete(id); // gone, or no longer listed
    const spanAll = Math.max(1, data.timeline.instants);
    const sort = h('select', { 'aria-label': t('people.sort') }, ['size', 'time', 'id', 'open'].map((s) => h('option', { value: s, selected: s === view.sort }, t(`people.sort.${s}`))));
    sort.addEventListener('change', async () => { view.sort = sort.value; await loadPeople(); drawPeople(); });
    fill(listBox,
      h('div', { class: 'controls' }, h('label', { class: 'field inline' }, h('span', {}, t('people.sort')), sort),
        h('span', { class: 'muted small-text' }, t('tools.people.select_how'))),
      h('div', { class: 'lanes-head' }, axisRow(spanAll)),
      data.people.length ? h('ul', { class: 'lanes' }, data.people.map((p) => lane(p, spanAll))) : h('p', {}, t(view.sort !== 'open' ? 'people.none' : open && open.ready === false ? 'people.open_wait' : 'people.none_open')),
      view.sort !== 'open' && data.total > data.people.length ? h('button', { type: 'button', class: 'button', onclick: async () => { view.shown += PAGE; await loadPeople(); drawPeople(); } },
        t('people.more', { count: data.total - data.people.length })) : null);
  }

  // ---------------------------------------------------------------- the unassigned people (windowed): entries = suggested
  // groups (groups.js groupFrame) and lone boxes (identity.js fragmentCard + the suggestion line), docs/REDESIGN.md 12.11
  const frag = { pages: [], total: 0, entries: 0, groups: 0, tracked: true, hidden: 0, cameras: [], loading: false, box: h('div', { class: 'frag-pages' }), sentinel: h('div', { class: 'frag-sentinel' }), measured: {} };
  function fragQuery(offset) {
    const f = view.frag;
    const q = new URLSearchParams({ sort: f.sort, offset: String(offset), limit: String(FRAG_PAGE) });
    if (f.camera) q.set('camera', f.camera);
    const t0 = parseClock(f.from);
    const t1 = parseClock(f.to);
    if (t0 !== null && t1 !== null) { q.set('t0', String(t0)); q.set('t1', String(t1)); }
    if (f.singles) q.set('singles', 'true');
    return q;
  }
  function parseClock(text) {
    const m = /^\s*(\d+)(?::(\d{1,2}))?\s*$/.exec(text || '');
    if (!m) return null;
    return (m[2] === undefined ? Number(m[1]) * 60 : Number(m[1]) * 60 + Number(m[2])) * ctx.hz;
  }
  const loadedEntries = () => frag.pages.reduce((a, p) => a + p.items.length, 0);
  async function loadFragPage({ follow = true } = {}) {
    if (frag.loading) return false;
    const offset = loadedEntries();
    if (frag.pages.length && offset >= frag.entries) return false;
    frag.loading = true;
    const startedAt = performance.now();
    let got;
    try { got = await get(`/edit/unassigned?${fragQuery(offset)}`, { quiet: true }); } catch (_) { frag.loading = false; return false; }
    timings.push({ what: 'unassigned page', ms: Math.round(performance.now() - startedAt) });
    frag.loading = false;
    // the order is a function of the State's epoch, the vector set and this person's "not sure" answers: a page read
    // under another one would overlap or skip entries, so the list is read again from the start
    const orderKey = JSON.stringify(got.order_key || null);
    if (frag.pages.length && frag.orderKey !== undefined && orderKey !== frag.orderKey) { frag.orderKey = undefined; resetFrag(); return false; }
    if (!frag.pages.length) frag.orderKey = orderKey;
    frag.total = got.total;
    frag.entries = got.n_entries ?? got.people.length;
    frag.groups = got.groups || 0;
    frag.tracked = got.tracked !== false;
    frag.hidden = got.singles_hidden;
    frag.cameras = got.cameras;
    // a server that predates the entries: every person alone
    const entries = got.entries || got.people.map((f) => ({ key: `s${f.identity}`, kind: 'single', members: [f.identity], suggestion: null }));
    const frags = new Map(got.people.map((f) => [f.identity, f]));
    const page = { items: entries, frags, el: null, spacer: null };
    for (const e of entries) { view.entries.set(e.key, { e, page }); for (const m of e.members) view.entryOf.set(m, e.key); }
    frag.pages.push(page);
    drawFragHead();
    page.el = h('div', { class: 'frag-page' }, entries.map((e) => entrySlot(e, page)));
    frag.box.append(page.el);
    recycle();
    askPending();
    // keep loading while the end is in view
    if (follow) requestAnimationFrame(() => { if (frag.sentinel.getBoundingClientRect().top < innerHeight + 400) loadFragPage(); });
    return true;
  }
  function card(f, entry = null) {
    const c = fragmentCard(f, { selectable: true, selected: view.fragSel.has(f.identity), looks: view.looks,
      // more images of a chosen card may complete what "Not a person" needs: the pending edit is drawn again
      onLooks: (x) => { if (view.fragSel.has(x.identity) && view.pending && view.pending.action === 'not_person') { view.pending.server = undefined; drawBar(); } },
      onToggle: (x, on) => tick(x, on) });
    // a lone box's suggestion (the group's is on its frame)
    if (entry && entry.kind === 'single' && entry.suggestion && (entry.suggestion.person || entry.suggestion.disagree)) {
      c.append(suggestionBlock(entry.suggestion, { single: true, onAccept: () => startEntry(entry, 'accept'), onOther: () => startEntry(entry, 'other'),
        onApart: () => startEntry(entry, 'apart'), onUnsure: () => notSure(entry), wasUnsure: (entry.rank || 0) >= 10, stale: entry.stale,
        onReload: () => reloadFrag() }), compareImages(entry.suggestion));
    }
    return c;
  }
  // ---------------------------------------------------------------- entries: one slot each (redrawn through fill)
  function entrySlot(e, page) {
    const slot = h('div', { class: `entry-slot${e.kind === 'group' ? ' entry-group' : ''}`, 'data-entry': e.key });
    drawEntry(slot, e, page);
    return slot;
  }
  function drawEntry(slot, e, page) {
    const current = view.current === e.key;
    if (e.kind === 'group') {
      fill(slot, groupFrame(e, { frags: page.frags, selected: view.fragSel, open: view.open.has(e.key), current, recording: context.recording, stale: e.stale,
        stripMax: STRIP_MAX, cardFor: (f) => card(f), onTick: (f, on) => tick(f, on),
        onTickAll: (on) => { for (const id of e.members) { const f = page.frags.get(id); if (!f) continue; if (on) view.fragSel.set(id, f); else view.fragSel.delete(id); } selectionChanged([e.key]); },
        // what the person sees of the members changes (their seen images): a pending edit about them is previewed again
        onExpand: () => { if (view.open.has(e.key)) view.open.delete(e.key); else view.open.add(e.key); view.current = e.key; redrawEntries([e.key]);
          if (view.pending && e.members.some((id) => view.fragSel.has(id))) { view.pending.server = undefined; drawBar(); } },
        onAccept: () => startEntry(e, 'accept'), onOther: () => startEntry(e, 'other'), onApart: () => startEntry(e, 'apart'), onNotPerson: () => startEntry(e, 'not_person'),
        onUnsure: () => notSure(e), wasUnsure: (e.rank || 0) >= 10, onReload: () => reloadFrag() }));
    } else {
      const f = page.frags.get(e.members[0]);
      fill(slot, f ? card(f, e) : null);
      slot.firstChild?.classList.toggle('current', current);
    }
  }
  function redrawEntries(keys) {
    for (const k of new Set(keys)) {
      const got = view.entries.get(k);
      const slot = got && got.page.el ? got.page.el.querySelector(`.entry-slot[data-entry="${CSS.escape(k)}"]`) : null;
      if (slot) drawEntry(slot, got.e, got.page);
    }
  }
  // a tick on a box (in a group's strip, its expanded boxes, or alone): the selection changes; a pending edit FOLLOWS the
  // selection (12.7: its preview is asked again), it is not dropped
  function tick(f, on) {
    view.left = 0;
    if (on) view.fragSel.set(f.identity, f); else view.fragSel.delete(f.identity);
    selectionChanged([view.entryOf.get(f.identity)]);
  }
  function selectionChanged(keys) {
    if (view.pending) { view.pending.server = undefined; if (!view.fragSel.size) view.pending = null; }
    for (const c of root.querySelectorAll('.frag-card[data-identity]')) {
      const on = view.fragSel.has(Number(c.dataset.identity));
      c.classList.toggle('on', on);
      const box = c.querySelector(':scope > .frag-head input[type=checkbox]');
      if (box) box.checked = on;
    }
    redrawEntries(keys.filter(Boolean).filter((k) => view.entries.get(k)?.e.kind === 'group'));
    drawBar();
  }
  // the group actions (and a lone box's suggestion): on the entry's ticked members, or all of them when none is ticked.
  // A selection elsewhere is replaced (said in the bar); when a pending edit already holds a destination for another
  // selection, the bar asks first: keep it (Enter) or discard it (D) - 12.7 rule 2
  function entryTargets(e) {
    const frags = view.entries.get(e.key)?.page.frags || new Map();
    const mine = e.members.filter((id) => view.fragSel.has(id));
    return (mine.length ? mine : e.members).map((id) => frags.get(id)).filter(Boolean);
  }
  function startEntry(e, what, { confirmed = false } = {}) {
    const targets = entryTargets(e);
    const outside = [...view.fragSel.keys()].filter((id) => !e.members.includes(id));
    const p = view.pending;
    if (!confirmed && p && (p.choice || p.action === 'not_person') && outside.length) {
      view.ask = { text: t('groups.ask_discard', { what: pendingText(p), count: targets.length }), go: () => startEntry(e, what, { confirmed: true }) };
      drawBar();
      return;
    }
    view.ask = null;
    const before = [...view.fragSel.keys()].map((id) => view.entryOf.get(id));
    view.fragSel.clear();
    for (const f of targets) view.fragSel.set(f.identity, f);
    const s = e.suggestion;
    const choice = s && s.person ? personChoice(s) : null;
    if (what === 'accept' && choice) view.pending = { action: 'belongs', memo: {}, choice, entry: e.key, replaced: outside.length };
    else if (what === 'apart' && choice) view.pending = { action: 'apart', memo: {}, choice, entry: e.key, replaced: outside.length };
    else if (what === 'not_person') view.pending = { action: 'not_person', memo: {}, entry: e.key, replaced: outside.length };
    else view.pending = { action: 'belongs', memo: {}, choice: null, entry: e.key, replaced: outside.length, suggested: choice ? [{ ...choice, why: (s.reasons || [])[0] }] : null };
    view.current = e.key;
    view.after = nextKey(e.key);
    selectionChanged([...before, e.key, view.current]);
  }
  // "Not sure" on a suggestion (Q): the existing not-sure answer (identity not_sure with the suggested person: the
  // same.pair row a compare's Not sure / Skip writes; nothing is stated) - the entry sinks below the rest for this
  // person, the way a skipped prompt is not served again; it stays in the list, marked
  async function notSure(e) {
    const s = e.suggestion;
    if (!s || !s.person) return;
    const frags = view.entries.get(e.key)?.page.frags || new Map();
    const sel = e.members.map((id) => frags.get(id)).filter(Boolean);
    const seen = sel.flatMap((f) => fragSeen(f));
    if (!seen.length) return;
    view.after = nextKey(e.key);
    const other = { identity: s.person.identity, tracklets: null, seen: (s.person.compare || []).map((c) => c.det).slice(0, 3) };
    // (one answer holds at most MAX_ANSWER requests: a collapsed group shows only STRIP_MAX anyway)
    await commit({ requests: sel.filter((f) => fragSeen(f).length).slice(0, MAX_ANSWER).map((f) => ({ level: 'identity', action: 'not_sure',
      targets: [f.identity], seen: fragSeen(f), other })) }, { toastErrors: true });
  }
  // the suggested person's comparison images of the entry a pending edit came from: all loaded?
  function compareLoaded(key) {
    const imgs = [...frag.box.querySelectorAll(`.entry-slot[data-entry="${CSS.escape(key)}"] .grp-compare img.crop-img`)];
    return imgs.every((i) => i.complete && i.naturalWidth > 0);
  }
  function pendingText(p) {
    const n = view.fragSel.size;
    if (p.action === 'not_person') return t('groups.pending_not_person', { count: n });
    if (p.action === 'apart') return t('groups.pending_apart', { count: n, name: choiceName(p.choice) });
    return t('tools.frag.unsaved', { count: n, name: choiceName(p.choice) });
  }
  // ---------------------------------------------------------------- the current entry (N / Shift+N, Y, X)
  function entryEls() { return [...frag.box.querySelectorAll('.entry-slot[data-entry]')]; }
  function nextKey(key, step = 1) {
    const els = entryEls();
    const i = els.findIndex((x) => x.dataset.entry === key);
    const j = i < 0 ? (step > 0 ? 0 : els.length - 1) : i + step;
    return els[j] ? els[j].dataset.entry : null;
  }
  function setCurrent(key, { scroll = false } = {}) {
    const old = view.current;
    view.current = key;
    redrawEntries([old, key].filter(Boolean));
    if (scroll && key) frag.box.querySelector(`.entry-slot[data-entry="${CSS.escape(key)}"]`)?.scrollIntoView({ block: 'start', behavior: 'instant' });
  }
  function entryHere() {
    // the entry under the pointer, else the current one (keys route by the pointer, never by focus: 12.7 rule 4)
    const hovered = [...frag.box.querySelectorAll('.entry-slot:hover')].pop();
    const key = hovered ? hovered.dataset.entry : view.current;
    return key ? view.entries.get(key)?.e || null : null;
  }
  // ---------------------------------------------------------------- suggestions still being computed: asked again
  let pendingTimer = null;
  function askPending() {
    if (pendingTimer) return;
    const keys = [...view.entries.values()].filter((x) => x.page.el && x.e.suggestion && x.e.suggestion.pending).map((x) => x.e.key).slice(0, 60);
    if (!keys.length) return;
    pendingTimer = setTimeout(async () => {
      pendingTimer = null;
      if (!root.isConnected || view.tab !== 'unassigned') return;
      let got;
      try { got = await get(`/edit/unassigned-refresh?keys=${encodeURIComponent(keys.join(','))}`, { quiet: true }); } catch (_) { return; }
      const changedKeys = [];
      for (const [k, x] of Object.entries(got.entries || {})) {
        const held = view.entries.get(k);
        if (!held) continue;
        const same = x.members && x.members.length === held.e.members.length && x.members.every((m) => held.e.members.includes(m));
        if (x.gone || !same) { held.e.stale = true; held.e.suggestion = { ...(held.e.suggestion || {}), pending: false }; } else held.e.suggestion = x.suggestion;
        changedKeys.push(k);
      }
      redrawEntries(changedKeys);
      if (view.pending && changedKeys.includes(view.pending.entry) && view.pending.choice && view.pending.choice.suggested) {
        // the suggestion the pending edit came from changed while it waited: its preview is asked again (nothing saved)
        view.pending.server = undefined; drawBar();
      }
      askPending();
    }, PENDING_MS);
  }
  // pages more than two windows away become spacers of their height (and come back when they near the window)
  function recycle() {
    for (const p of frag.pages) {
      const node = p.el || p.spacer;
      if (!node || !node.isConnected) continue;
      const r = node.getBoundingClientRect();
      const far = r.bottom < -2 * innerHeight || r.top > 3 * innerHeight;
      if (far && p.el) {
        p.spacer = h('div', { class: 'frag-spacer' });
        p.spacer.style.height = `${r.height}px`;
        p.el.replaceWith(p.spacer);
        p.el = null;
      } else if (!far && !p.el && p.spacer) {
        p.el = h('div', { class: 'frag-page' }, p.items.map((e) => entrySlot(e, p)));
        p.spacer.replaceWith(p.el);
        p.spacer = null;
      }
    }
  }
  let ticking = false;
  function onScroll() {
    if (view.tab !== 'unassigned' || ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      recycle();
      if (frag.sentinel.getBoundingClientRect().top < innerHeight + 600) loadFragPage();
    });
  }
  const fragHead = h('div', { class: 'frag-head-bar' });
  function drawFragHead() {
    const f = view.frag;
    const sort = h('select', { 'aria-label': t('people.sort') }, ['suggested', 'size', 'time', 'camera'].map((s) => h('option', { value: s, selected: s === f.sort }, t(`tools.frag.sort.${s}`))));
    sort.addEventListener('change', () => { f.sort = sort.value; resetFrag(); });
    const cam = h('select', { 'aria-label': t('tools.frag.camera') }, h('option', { value: '' }, t('tools.frag.any_camera')),
      frag.cameras.map((c) => h('option', { value: c, selected: c === f.camera }, c)));
    cam.addEventListener('change', () => { f.camera = cam.value; resetFrag(); });
    const from = h('input', { type: 'text', class: 'narrow', value: f.from, placeholder: '0:00', 'aria-label': t('tools.frag.from') });
    const to = h('input', { type: 'text', class: 'narrow', value: f.to, placeholder: clock(Math.round(ctx.seconds * ctx.hz)), 'aria-label': t('tools.frag.to') });
    const apply = () => { f.from = from.value; f.to = to.value; resetFrag(); };
    for (const x of [from, to]) x.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); apply(); } });
    const singles = h('input', { type: 'checkbox', checked: f.singles, onchange: (e) => { f.singles = e.target.checked; resetFrag(); } });
    fill(fragHead,
      h('div', { class: 'controls' },
        h('label', { class: 'field inline' }, h('span', {}, t('people.sort')), sort),
        h('label', { class: 'field inline' }, h('span', {}, t('tools.frag.camera')), cam),
        h('label', { class: 'field inline' }, h('span', {}, t('tools.frag.from')), from),
        h('label', { class: 'field inline' }, h('span', {}, t('tools.frag.to')), to),
        h('button', { type: 'button', class: 'button small', onclick: apply }, t('tools.frag.apply')),
        h('label', { class: 'inline-check' }, singles, ' ', t('tools.frag.singles', { count: frag.hidden }))),
      h('p', { class: 'muted small-text' }, t('tools.frag.total', { count: frag.total }), ' ',
        frag.tracked ? t('groups.total', { count: frag.groups }) : t('groups.untracked'), ' ', t('tools.frag.how')),
      h('p', { class: 'muted small-text' }, t('groups.keys')));
  }
  function forgetEntries() {
    frag.orderKey = undefined;
    frag.pages = [];
    frag.total = 0;
    frag.entries = 0;
    view.entries.clear();
    view.entryOf.clear();
  }
  function resetFrag() {
    view.looks.data.clear(); // what the expanded cards show is read again (they stay expanded)
    forgetEntries();
    frag.box.replaceChildren();
    loadFragPage();
  }
  // after a commit or an undo (the change bus, inside kit.keepPlace): the list is read again as far as it was loaded,
  // the page keeping its height meanwhile, so that keepPlace puts the boxes looked at - or their nearest surviving
  // neighbours - back where they were (12.7 rule 6); the selection's boxes that are still unassigned stay chosen
  async function reloadFrag() {
    const had = loadedEntries();
    const keepH = frag.box.offsetHeight;
    frag.box.style.minHeight = `${keepH}px`;
    view.looks.data.clear();
    forgetEntries();
    frag.box.replaceChildren();
    let guard = 0;
    while (guard++ < 40 && (await loadFragPage({ follow: false })) && loadedEntries() < had) { /* the next page */ }
    frag.box.style.minHeight = '';
    if (view.current && !view.entries.has(view.current)) view.current = view.after && view.entries.has(view.after) ? view.after : null;
    redrawEntries([view.current].filter(Boolean));
    requestAnimationFrame(() => { if (frag.sentinel.getBoundingClientRect().top < innerHeight + 400) loadFragPage(); });
  }
  function drawUnassigned() {
    fill(listBox, fragHead, frag.box, frag.sentinel);
    if (!frag.pages.length) { drawFragHead(); loadFragPage(); }
  }

  // ---------------------------------------------------------------- the edit bar of the lists
  function drawBar() {
    const people = view.tab === 'people';
    const sel = people ? [...view.selected.values()] : [...view.fragSel.values()];
    bar.hidden = !sel.length;
    if (!sel.length) { fill(bar); return; }
    const p = view.pending;
    const dets = sum(sel, (x) => x.n);
    const acts = people
      ? [h('button', { type: 'button', class: 'button', 'aria-pressed': String(Boolean(p)), disabled: sel.length < 2, onclick: () => { view.pending = { action: 'same', memo: {} }; drawBar(); } }, kbd('1'), t('people.same'))]
      : [h('button', { type: 'button', class: 'button', 'aria-pressed': String(Boolean(p && p.action === 'belongs')), onclick: () => { view.pending = { action: 'belongs', memo: {}, choice: null }; drawBar(); } }, kbd('1'), t('tools.frag.belong')),
        h('button', { type: 'button', class: 'button', 'aria-pressed': String(Boolean(p && p.action === 'not_person')), onclick: () => { view.pending = { action: 'not_person', memo: {} }; drawBar(); } }, kbd('2'), t('edit.tracklet.not_person'))];
    // an unsaved edit with a destination, and a new one asked for on another selection: keep it (Enter) / discard (D)
    const ask = view.ask ? h('div', { class: 'ask-line warn' }, h('span', {}, view.ask.text), ' ',
      h('button', { type: 'button', class: 'button small primary', onclick: () => { view.ask = null; drawBar(); } }, t('tools.bar.keep'), kbd('Enter')),
      h('button', { type: 'button', class: 'button small', onclick: () => { const go = view.ask.go; view.ask = null; go(); } }, t('tools.bar.discard'), kbd('D'))) : null;
    fill(bar, h('div', { class: 'dock-top' },
      h('span', { class: 'sel-text' }, people ? t('tools.people.selected', { count: sel.length }) : t('tools.frag.selected', { count: sel.length, dets: count('dets', dets) })),
      h('button', { type: 'button', class: 'linkish clear-sel', 'aria-label': t('tools.sel.clear'), onclick: clearSel }, '✕', kbd('Esc')),
      h('div', { class: 'acts' }, acts)),
    ask,
    view.left ? h('p', { class: 'warn small-text', role: 'status' }, t('tools.sel.left', { count: view.left })) : null,
    !people && p && p.replaced ? h('p', { class: 'muted small-text' }, t('groups.replaced', { count: p.replaced })) : null,
    p ? pendingBody(p, sel, people) : null);
  }
  function clearSel() {
    const keys = [...view.fragSel.keys()].map((id) => view.entryOf.get(id));
    view.selected.clear(); view.fragSel.clear(); view.pending = null; view.ask = null; view.left = 0;
    for (const c of root.querySelectorAll('.frag-card.on, .lane.on')) c.classList.remove('on');
    for (const c of root.querySelectorAll('.frag-card input[type=checkbox], .lane > input[type=checkbox]')) c.checked = false;
    redrawEntries(keys.filter(Boolean).filter((k) => view.entries.get(k)?.e.kind === 'group'));
    drawBar();
  }
  // what the person saw of a box, per tracklet: a member of a COLLAPSED group, its image in the group's strip; any other
  // box, its own images and, while it is expanded, its more images
  function seenOf(f) {
    const out = new Map();
    const add = (tl, det) => { if (det === null || det === undefined) return; if (!out.has(tl)) out.set(tl, []); if (!out.get(tl).includes(det)) out.get(tl).push(det); };
    const held = view.entries.get(view.entryOf.get(f.identity));
    if (held && held.e.kind === 'group' && !view.open.has(held.e.key)) {
      const shown = (held.e.strip || []).filter((x) => held.page.frags.has(x.identity)).slice(0, STRIP_MAX);
      for (const x of shown) if (x.identity === f.identity) add(x.tracklet, x.det);
      return out;
    }
    for (const x of cardImages(f)) add(x.tracklet, x.det);
    const more = view.looks.open.has(f.identity) ? view.looks.data.get(f.identity) : null;
    for (const x of (more && more.images) || []) add(x.tracklet, x.det);
    return out;
  }
  const inCollapsedGroup = (f) => { const held = view.entries.get(view.entryOf.get(f.identity)); return Boolean(held && held.e.kind === 'group' && !view.open.has(held.e.key)); };
  const fragSeen = (f) => [...seenOf(f).values()].flat();
  const allSeen = (f) => seenOf(f).size >= f.n_tracklets; // an image of every tracklet was on the screen
  function requestFor(p, sel, people) {
    if (people) {
      const [first, ...rest] = sel;
      return { requests: rest.map((x) => ({ level: 'identity', action: 'same_as', targets: [first.id], seen: first.reps.slice(0, 3),
        other: { identity: x.id, tracklets: null, seen: x.reps.slice(0, 3) } })) };
    }
    if (p.action === 'not_person') {
      const per = sel.flatMap((f) => [...seenOf(f).entries()]);
      return { level: 'tracklet', action: 'not_person', targets: per.map(([id]) => id), seen: Object.fromEntries(per) };
    }
    const c = p.choice;
    if (!c || c.kind === 'unknown') return null;
    // "These are <name>" / "Not <name>" on the chosen boxes: one statement PER chosen person (each box is its own
    // judgement: a later answer about one of them gives way for that one only), all in ONE answer, one undo
    // (docs/REDESIGN.md 12.11)
    if (p.action === 'apart') {
      return { requests: sel.map((f) => ({ level: 'identity', action: 'apart', targets: [f.identity], seen: fragSeen(f),
        other: { identity: c.identity, tracklets: null, seen: (c.thumbs || []).slice(0, 3) } })) };
    }
    if (c.kind === 'new') {
      if (sel.length < 2) return null;
      const [first, ...rest] = sel;
      return { requests: rest.map((f) => ({ level: 'identity', action: 'same_as', targets: [f.identity], seen: fragSeen(f),
        other: { identity: first.identity, tracklets: null, seen: fragSeen(first) } })) };
    }
    return { requests: sel.map((f) => ({ level: 'identity', action: 'same_as', targets: [f.identity], seen: fragSeen(f),
      other: { identity: c.identity, tracklets: null, seen: (c.thumbs || []).slice(0, 3) } })) };
  }
  function pendingBody(p, sel, people) {
    const wrap = h('div', { class: 'pending' });
    if (!people && p.action === 'not_person' && sel.some((f) => !allSeen(f))) {
      wrap.append(h('p', { class: 'warn' }, t(sel.some((f) => !allSeen(f) && inCollapsedGroup(f)) ? 'groups.open_first' : 'tools.frag.open_first')));
      return wrap;
    }
    // one statement per chosen box (per person after the first on the people list), one answer: at most MAX_ANSWER
    if (p.action !== 'not_person' && (people ? sel.length - 1 : sel.length) > MAX_ANSWER) {
      wrap.append(h('p', { class: 'warn' }, t('groups.too_many', { count: sel.length, max: people ? MAX_ANSWER + 1 : MAX_ANSWER })));
      return wrap;
    }
    // a member of a collapsed group beyond its strip was not on the screen: nothing may be said about it unseen
    if (!people && sel.some((f) => !fragSeen(f).length)) {
      wrap.append(h('p', { class: 'warn' }, t('groups.unseen_members', { count: sel.filter((f) => !fragSeen(f).length).length })));
      return wrap;
    }
    if (!people && p.action === 'apart') wrap.append(h('div', { class: 'group-line' }, h('strong', {}, '≠ ', choiceName(p.choice)), ' ',
      h('span', { class: 'muted small-text' }, t('groups.apart_line', { count: sel.length, name: choiceName(p.choice) }))));
    if (!people && p.action === 'belongs' && (!p.choice || p.open)) {
      const t0 = Math.min(...sel.map((f) => f.t0).filter((x) => x >= 0));
      const t1 = Math.max(...sel.map((f) => f.t1));
      // the same chooser across redraws of the bar while it is open for this selection (chooser.js keptChooser)
      const ch = keptChooser(p, sel.map((f) => f.identity).join(','), { title: t('tools.frag.belong_who', { count: sel.length }), noUnknown: true, noNew: sel.length < 2, suggested: p.suggested || undefined,
        about: { tracklets: sel.flatMap((f) => f.tracklets.map((x) => x.id)).slice(0, 300), t0, t1, exclude: sel.map((f) => f.identity) },
        picked: p.choice, onPick: (c) => { p.choice = c; p.open = false; p.server = undefined; drawBar(); }, onCancel: () => { view.pending = null; drawBar(); } });
      wrap.append(ch);
      return wrap;
    }
    if (!people && p.action === 'belongs') wrap.append(h('div', { class: 'group-line' }, h('strong', {}, '→ ', choiceName(p.choice)), ' ',
      h('button', { type: 'button', class: 'linkish', onclick: () => { p.open = true; drawBar(); } }, t('tools.change'))));
    // Y is faster than the images: when the person to compare with has not loaded yet, the preview says so plainly
    // (nothing is blocked: the person may know already; the line goes when they arrive)
    if (!people && p.entry && p.choice && p.choice.suggested && !compareLoaded(p.entry)) {
      const note = h('p', { class: 'warn small-text compare-wait' }, t('groups.compare_not_loaded', { name: choiceName(p.choice) }));
      wrap.append(note);
      const check = () => { if (!note.isConnected) return; if (compareLoaded(p.entry)) note.remove(); else setTimeout(check, 300); };
      setTimeout(check, 300);
    }
    const slot = h('div', { class: 'pv-slot' }, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
    wrap.append(slot);
    const body = requestFor(p, sel, people);
    (async () => {
      if (!body) return;
      if (p.server === undefined) {
        p.server = null;
        const startedAt = performance.now();
        p.server = await preview(asked({ ...body, accept: false, give_way: [...(p.memo.picks || [])] }, p.memo));
        p.ms = Math.round(performance.now() - startedAt);
      }
      if (view.pending !== p || !p.server) return;
      const got = p.server;
      const box = h('div', { class: 'pv', 'aria-live': 'polite' });
      if (got.error) { box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values))); fill(slot, box); return; }
      const v = againstView(got.preview, p.memo, { takeOut: true, onChange: () => { p.server = undefined; drawBar(); } });
      box.append(h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ ready: v.ready, commitText: v.commitText, pickText: v.pickText, takeOut: v.takeOut,
        onCommit: async () => {
          p.saving = true; // (the change bus runs before the reply comes back: this bar's own answer is not re-asked)
          const reply = await commit(asked({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay }, p.memo));
          p.saving = false;
          if (reply.refused) { p.server = { preview: reply.refused }; drawBar(); return; }
          if (reply.error) { p.server = { error: reply.error }; drawBar(); return; }
          clearSel();
          const card = followUp(reply); // "Where do these go?" in the flow of the page, above the list
          if (card) listBox.before(card.el);
        },
        onCancel: () => { view.pending = null; drawBar(); } }));
      fill(slot, box);
    })();
    return wrap;
  }

  // ---------------------------------------------------------------- the page
  function tabs() {
    const tab = (name, label) => h('button', { type: 'button', role: 'tab', class: `tab-btn${view.tab === name ? ' on' : ''}`, 'aria-selected': String(view.tab === name),
      onclick: () => { view.tab = name; view.pending = null; history.replaceState(null, '', name === 'unassigned' ? '?view=unassigned' : location.pathname); paint(); } }, label);
    return h('div', { class: 'list-tabs', role: 'tablist' },
      tab('people', t('tools.people.tab_people', { count: data.total })),
      tab('unassigned', t('tools.people.tab_unassigned', { count: data.hidden })));
  }
  function paint() {
    const pr = data.progress;
    fill(root, h('h1', {}, t('nav.people')),
      h('p', {}, progressText(pr)),
      h('p', { class: 'muted' }, t('people.totals', { count: data.detections, length: clock(data.timeline.instants) })),
      tabs(), listBox, bar);
    if (view.tab === 'people') drawPeople(); else drawUnassigned();
    drawBar();
  }

  const started = performance.now();
  await loadPeople();
  paint();
  window.__de2 = { timings, firstPaintMs: Math.round(performance.now() - started), frag };
  loadDone();
  markOpen();
  const off = onChanged(async () => {
    await loadPeople();
    if (view.tab === 'people') { drawPeople(); await Promise.all([...closers.values()].map((c) => c.V.reread())); } // (kept ones, read again)
    else await reloadFrag();
    loadDone();
    open = null;
    markOpen();
  });
  // then the bar follows the State (kit.js afterChanged: an answer anywhere on the page, an undo, another person, a
  // machine job): the chosen people and boxes are looked up again in the fresh read - an identity keeps its id when
  // the larger part of it stays (state.py) - those no longer there leave the selection, said in the bar; a pending
  // edit's preview is asked again, its destination and picks kept. Its own answer being saved: left alone.
  const offAfter = afterChanged(async () => {
    if (!root.isConnected || (view.pending && view.pending.saving)) return;
    if (!view.selected.size && !view.fragSel.size) return;
    let left = 0;
    if (view.selected.size) {
      const fresh = new Map(data.people.map((x) => [x.id, x]));
      const missing = [...view.selected.keys()].filter((id) => !fresh.has(id)); // (also those beyond the lanes shown)
      if (missing.length) {
        let got = null;
        try { got = await api(recordingPath(context.recording, `/people?${new URLSearchParams({ ids: missing.join(','), limit: '200' })}`)); } catch (_) { got = null; }
        for (const x of (got && got.people) || []) fresh.set(x.id, x);
      }
      for (const id of [...view.selected.keys()]) { if (fresh.has(id)) view.selected.set(id, fresh.get(id)); else { view.selected.delete(id); left += 1; } }
    }
    for (const id of [...view.fragSel.keys()]) {
      const held = view.entries.get(view.entryOf.get(id));
      const f = held && held.page.frags.get(id);
      if (f) view.fragSel.set(id, f); else { view.fragSel.delete(id); left += 1; }
    }
    view.left = (view.left || 0) + left;
    const p = view.pending;
    if (p) {
      p.server = undefined;
      const people = view.tab === 'people';
      if (people ? view.selected.size < 2 : !view.fragSel.size) view.pending = null;
    }
    drawBar();
  });
  // the lists' bar keys (keys.js, scope bar: one key map for every page)
  layer({ scope: 'bar', el: root, when: () => Boolean(view.pending || view.selected.size || view.fragSel.size), keys: [
    { keys: ['Escape'], label: 'help.keys.esc', run: () => { if (view.pending) { view.pending = null; drawBar(); } else clearSel(); return true; } },
    // Enter does the bar's pending edit; a disabled one says why (the text the disabled button itself shows)
    { keys: ['Enter'], label: 'help.keys.enter', on: () => Boolean(bar.querySelector('.pv-commit')), at: () => bar.querySelector('.pv-commit'),
      why: () => { const go = bar.querySelector('.pv-commit'); return go && go.disabled ? go.textContent.trim() || t('keys.why.loading') : null; },
      run: () => { bar.querySelector('.pv-commit').click(); return true; } },
    { keys: ['1', '2'], label: 'help.keys.list_acts', run: (e) => { const b = bar.querySelectorAll('.acts .button')[Number(e.key) - 1]; if (!b || b.disabled) return false; b.click(); return true; } },
  ] });
  // an unsaved edit and a new one asked for (12.7 rule 2): Enter keeps it, D discards it (keys.js scope question)
  layer({ scope: 'question', el: root, when: () => Boolean(view.ask), keys: [
    { keys: ['Enter', 'Escape'], label: 'tools.bar.keep', run: () => { view.ask = null; drawBar(); return true; } },
    { keys: ['D'], label: 'tools.bar.discard', run: () => { const go = view.ask.go; view.ask = null; go(); return true; } },
  ] });
  // the Unassigned list's groups and suggestions (scope page; the entry under the pointer, else the current one):
  // Y = "These are <the suggested person>" (Y is a prompt's "yes / same" elsewhere), X = "Not <the suggested person>"
  // (X is "not the same" everywhere), N / Shift+N = next / previous entry (N is "skip" in a prompt)
  const noSuggestion = () => { const e = entryHere(); return !e ? t('groups.key_no_entry') : !(e.suggestion && e.suggestion.person) ? t('groups.key_no_suggestion') : null; };
  layer({ scope: 'page', el: root, when: () => view.tab === 'unassigned', keys: [
    { keys: ['Y'], label: 'groups.key_accept', why: noSuggestion, at: () => frag.box.querySelector('.entry-slot:hover .grp-accept, .grp-frame.current .grp-accept, .frag-card.current .grp-accept'),
      run: () => { startEntry(entryHere(), 'accept'); return true; } },
    { keys: ['X'], label: 'groups.key_apart', why: noSuggestion, at: () => frag.box.querySelector('.entry-slot:hover .grp-apart, .grp-frame.current .grp-apart, .frag-card.current .grp-apart'),
      run: () => { startEntry(entryHere(), 'apart'); return true; } },
    { keys: ['Q'], label: 'groups.key_unsure', why: noSuggestion, run: () => { notSure(entryHere()); return true; } },
    { keys: ['N'], label: 'groups.key_next', run: () => { const k = nextKey(view.current, 1); if (!k) return false; setCurrent(k, { scroll: true }); return true; } },
    { keys: ['Shift+N'], label: 'groups.key_previous', run: () => { const k = nextKey(view.current, -1); if (!k) return false; setCurrent(k, { scroll: true }); return true; } },
  ] });
  // leaving with a chosen destination for the selection asks first (kit.js guardLeave, 12.7: "leave and lose it?" when
  // the pending edit holds content); a bare selection is not asked about - the cards' names open in a new tab anyway
  const unguard = guardLeave(() => (root.isConnected && view.pending && view.pending.action === 'belongs' && view.pending.choice
    ? t('tools.frag.unsaved', { count: view.fragSel.size, name: choiceName(view.pending.choice) }) : null));
  window.addEventListener('scroll', onScroll, { passive: true });
  showRecent();
  detach = () => { window.removeEventListener('scroll', onScroll); off(); offAfter(); unguard(); detach = null; };
}

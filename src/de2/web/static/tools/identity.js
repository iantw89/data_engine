// The identity tool (docs/REDESIGN.md 12.5): the person's header - name, facts, "Same person as…" (J), "Rename" (R),
// a few views that look most like the person (GET edit/thumbs) and the TRACKS on the recording's timeline (a click
// opens that track and folds the others, Shift adds), with a row per camera under them, a time slider and the floor
// view (tools/sight.js, GET edit/sight). The GAPS between tracks are clickable too: the gap panel ("What might be
// missing?") lists the fragments seen in the chosen gap, ranked by how well they fit (GET edit/gap), as cards
// (fragmentCard: "More images" to look closer, the name opens that person's page in a new tab); "This is <person>" joins
// (identity same_as, with preview), "Not the same" records it (apart). The panel moves between the person's gaps
// (previous / next, Shift+N / N; the rules in tools/gaps.js): it opens at the longest gap, moves in time order, and the
// next gap that way is read ahead (prefetch.js remember / recall, its card images hinted).
// The 3D row (sight.js, GET edit/quality; docs/REDESIGN.md 12.5.3): a click on a stretch that is not green moves the
// slider to it and filters the tracklet list to it (the viewer's time filter, rules in qrow.js; a toggle beside the
// slider makes the filter follow the slider); "a camera doesn't match" selects that tracklet; too few cameras offers
// "What might be missing here?": the gap panel on that stretch, which then also lists other people's tracklets
// measured at the person's place ("Take it from <holder>", the edit bar's belongs, previewed).
// identityTool(V, {onMerged}) -> {el, startSame, startRename, openGap, refresh()}; fragmentCard(f, opts) is shared
// with the People page's Unassigned list (its "More images" expansion; its name opens the Person page in a new tab).
import { afterChanged, clock, commit, count, ctx, fill, get, h, kbd, looksRows, nameOf, preview, say, span, t, thumbImg } from './kit.js';
import { imageCell } from './detection.js';
import { keptChooser } from './chooser.js';
import { againstView, asked, enterBinding, previewButtons } from './preview.js';
import { trackClass } from './viewer.js';
import { layer } from './keys.js';
import { sightTool } from './sight.js';
import { around, defaultGap, gapList, latest, reselect, step } from './gaps.js';
import { nextFilter } from './qrow.js';
import { cancel as cancelHint, hint, recall, remember, remembered } from '../prefetch.js';

export function identityTool(V, o = {}) {
  const T = { reps: [], looks: [], pending: null, renaming: false, el: h('section', { class: 'id-tool', 'aria-label': nameOf(V.person) }) };
  const person = () => V.person;
  // the time filter of the tracklet list (viewer.js; the rules: qrow.js nextFilter). Turning it on is offered where
  // it acts: in the tracklet list's header (V.filterOffer), far below the slider, so it says that the time is the slider's
  // ("Only the tracklets at the slider's time (5:14)", kept current as the slider moves). While the filter is on, the chip in the same place says it and ends it.
  const filterBtn = h('button', { type: 'button', class: 'button small filter-toggle',
    onclick: () => applyFilter({ type: 'toggle', t: S.time ?? 0 }) });
  const offerLabel = () => fill(filterBtn, t('filter.toggle', { time: clock(S.time ?? 0) }));
  // the 3D row, camera rows, slider and floor view: kept across repaints (their canvases, slider and drawing stay)
  const S = sightTool({ person: () => person().id, onTime: followTime, onShown: offerLabel, onStretch: openStretch,
    onQuality: qualityChanged });
  T.sight = S;
  V.filterOffer = () => { if (V.filter) return null; offerLabel(); return filterBtn; };
  function applyFilter(ev) { V.setFilter(nextFilter(V.filter, ev)); }
  // the slider moved by the person: a filter that is on follows it (an instant; a span becomes the instant), redrawn
  // once the slider rests a moment (the list can be thousands of rows)
  let follow = 0;
  function followTime() {
    if (!V.filter) return;
    clearTimeout(follow);
    follow = setTimeout(() => { if (V.filter) applyFilter({ type: 'slider', t: S.time }); }, 120);
  }
  // a stretch of the 3D row clicked (or listed under "What is left"): the slider to its start, the list filtered to it
  // with a line saying what is there; "a camera doesn't match" also selects that camera's tracklet (the edit bar is
  // ready for it); too few cameras offers "What might be missing here?" (the gap panel on that stretch)
  function openStretch(s) {
    clearTimeout(follow);
    S.setTime(s.t0);
    const why = s.kind === 'mismatch' ? { code: 'filter.why.mismatch', values: { camera: s.camera, tracklet: String(s.tracklet) } }
      : { code: `filter.why.${s.kind === 'one' ? 'single' : s.kind}`, values: {} }; // (.one is a plural form's key)
    const action = s.kind === 'two' || s.kind === 'one' ? { label: t('filter.missing'), run: () => openStretchGap(s) } : null;
    applyFilter({ type: 'stretch', t0: s.t0, t1: s.t1, why, action });
    if (s.kind === 'mismatch' && V.byId(s.tracklet)) V.reveal(s.tracklet, true);
  }
  T.openStretch = openStretch;
  // a new 3D row: the strips of the tracklets that do not match made ahead (the split tool opens on them), and the
  // host told (the Person page's "What is left" lists those stretches)
  function qualityChanged() {
    const q = S.q;
    if (q && !S.qstate) V.hintStrips([...new Set(q.stretches.filter((x) => x.kind === 'mismatch').map((x) => x.tracklet))].slice(0, 4), 'quality');
    if (o.onQuality) o.onQuality(S);
  }

  async function loadReps() {
    try {
      const data = await get(`/edit/thumbs?identities=${person().id}&k=5`, { quiet: true });
      const b = data.people[String(person().id)] || {};
      T.reps = b.thumbs || [];
      T.looks = b.looks || [];
    } catch (_) { T.reps = (person().reps || []).map((d) => d.det); T.looks = []; }
    paint();
  }
  function facts() {
    const p = person();
    return h('div', { class: 'facts-line' }, h('span', {}, t('tools.id.seen', { from: clock(p.t0), to: clock(p.t1) })), h('span', {}, count('cameras', p.cameras.length)),
      h('span', {}, count('tracklets', p.tracklets)), h('span', {}, count('dets', p.n)));
  }
  function paint() {
    const p = person();
    const actions = T.renaming ? renameRow() : h('div', { class: 'id-actions' },
      h('button', { type: 'button', class: 'button', onclick: startSame }, t('edit.identity.same_as'), kbd('J')),
      h('button', { type: 'button', class: 'button', onclick: startRename }, t('edit.identity.rename'), kbd('R')),
      h('button', { type: 'button', class: 'button', onclick: () => openGap(null) }, t('tools.id.missing')),
      h('button', { type: 'button', class: 'button', 'aria-expanded': String(A.open), onclick: () => (A.open ? closeAlike() : openAlike()) }, t('tools.alike.open')));
    fill(T.el,
      h('div', { class: 'id-top' },
        h('div', { class: 'id-name' },
          h('h1', {}, nameOf(p), p.label ? h('span', { class: 'muted id-number' }, ` (${t('identity.person', { n: String(p.id) })})`) : null),
          facts(), actions),
        looksRows(T.looks, (d) => imageCell(d, 'small')) || h('div', { class: 'id-reps' }, T.reps.slice(0, 5).map((d) => imageCell(d, 'small')))),
      // the timeline across the whole width (the track row, the camera rows, the slider), the floor view under it
      timeline(), S.floor,
      h('div', { class: 'id-panel' }, panel()),
      A.open ? A.el : null,
      G.open ? G.el : null);
  }
  // after a commit or an undo (or a change made elsewhere): everything read again (the timeline follows the viewer's
  // new data); the gap panel follows the gap it was on (gaps.js reselect) and asks for its suggestions again
  // (the panel open on a 3D-row stretch stays on that stretch and reads it again)
  T.refresh = () => {
    loadReps(); S.refresh();
    if (A.open) loadAlike();
    if (!G.open) return;
    if (G.cur && G.cur.kind) { loadGap(); return; }
    const L = gaps(); select(L, G.cur ? reselect(L, G.cur) : defaultGap(L, total()));
  };
  // the State moved (kit.afterChanged: an answer anywhere on the page, an undo, another person, a machine job): a
  // pending "same person as" is previewed again, the person chosen and the picks kept; being saved, it is left alone
  const offAfter = afterChanged(() => {
    if (!T.el.isConnected) { offAfter(); return; }
    const p = T.pending;
    if (!p || !p.target || p.saving || p.server === undefined) return;
    p.server = undefined;
    paint();
  });

  // ---------------------------------------------------------------- the timeline: tracks and gaps
  const total = () => Math.max(1, Math.round(ctx.seconds * ctx.hz));
  const gaps = () => gapList(V.tracks().filter((tr) => tr.k), total(), ctx.hz);
  function timeline() {
    const total = Math.max(1, ctx.seconds * ctx.hz);
    const axis = h('div', { class: 'tl-axis', 'aria-hidden': 'true' });
    const step = [30, 60, 120, 300, 600, 900, 1800].find((s) => ctx.seconds / s <= 10) || 3600;
    for (let s = 0; s <= ctx.seconds; s += step) { const x = h('span', {}, clock(s * ctx.hz)); x.style.left = `${(100 * s) / ctx.seconds}%`; axis.append(x); }
    const bars = h('div', { class: 'tl-bars' });
    for (const g of gaps()) {
      const b = h('button', { type: 'button', class: `tl-gap${G.open && G.cur && G.cur.t0 === g.t0 && G.cur.t1 === g.t1 ? ' on' : ''}`, title: t('tools.id.gap_title', { from: clock(g.t0), to: clock(g.t1) }),
        'aria-label': t('tools.id.gap_title', { from: clock(g.t0), to: clock(g.t1) }), onclick: () => openGap(g) });
      b.style.left = `${(100 * g.t0) / total}%`;
      b.style.width = `${(100 * (g.t1 - g.t0)) / total}%`;
      bars.append(b);
    }
    for (const tr of V.tracks()) {
      if (!tr.k) continue;
      const bar = h('button', { type: 'button', class: `tl-bar ${trackClass(tr.k)}${V.open.has(tr.k) ? ' open' : ''}`, 'data-track': String(tr.k),
        title: t('tools.id.track_title', { k: tr.k, from: clock(tr.t0), to: clock(tr.t1), tracklets: count('tracklets', tr.rows.length) }),
        onclick: (e) => { V.openOnly(tr.k, e.shiftKey || e.ctrlKey || e.metaKey); paint(); } }, String(tr.k));
      bar.style.left = `${(100 * Math.max(0, tr.t0)) / total}%`;
      bar.style.width = `${(100 * Math.max(1, tr.t1 - tr.t0 + 1)) / total}%`;
      bars.append(bar);
    }
    // the track row, then the camera rows and the slider, in one stack the slider's line spans
    const stack = h('div', { class: 'tl-stack' }, h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }, t('tools.id.tracks_hint')), bars));
    S.place(stack);
    return h('div', { class: 'tl-time' }, h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }), axis), stack, S.legend);
  }

  // ---------------------------------------------------------------- Same person as… / Rename
  function startSame() { V.clear(); T.renaming = false; T.pending = { target: null, memo: {}, server: undefined }; paint(); T.el.querySelector('.id-panel .ch-search')?.focus(); }
  function startRename() { T.pending = null; T.renaming = true; paint(); T.el.querySelector('#rename-input')?.focus(); }
  T.startSame = startSame;
  T.startRename = startRename;
  T.cancel = () => { if (T.pending || T.renaming) { T.pending = null; T.renaming = false; paint(); return true; } if (A.open) { closeAlike(); return true; } if (G.open) { closeGap(); return true; } return false; };
  function renameRow() {
    const input = h('input', { id: 'rename-input', type: 'text', value: person().label || '', maxlength: '60', 'aria-label': t('tools.id.name') });
    const save = async () => {
      const label = input.value.trim() || null;
      T.renaming = false;
      if (label !== (person().label || null)) await commit({ level: 'identity', action: 'rename', targets: [person().id], label });
      paint();
    };
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); save(); }
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); T.renaming = false; paint(); }
    });
    return h('div', { class: 'rename-row' }, h('label', { for: 'rename-input' }, t('tools.id.name')), input,
      h('button', { type: 'button', class: 'button primary', onclick: save }, t('tools.name_save'), kbd('Enter')),
      h('button', { type: 'button', class: 'button', onclick: () => { T.renaming = false; paint(); } }, t('tools.cancel'), kbd('Esc')));
  }
  function sameRequest(p) {
    return { level: 'identity', action: 'same_as', targets: [person().id], seen: T.reps.slice(0, 5),
      other: { identity: p.target.identity, tracklets: null, seen: (p.target.thumbs || []).slice(0, 3) } };
  }
  function panel() {
    const p = T.pending;
    if (!p) return null;
    const P = person();
    if (!p.target) {
      // the same chooser across repaints (the thumbnails arriving repaint the header): kept by chooser.js
      return keptChooser(p, 'same', { title: t('tools.id.pick_same', { name: nameOf(P) }), noNew: true, noUnknown: true,
        about: { tracklets: V.rows.map((r) => r.id).slice(0, 200), t0: P.t0, t1: P.t1, exclude: [P.id] },
        onPick: (c) => { p.target = c; p.server = undefined; paint(); }, onCancel: () => { T.pending = null; paint(); } });
    }
    const box = h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, h('span', { class: 'ch-thumbs' }, (p.target.thumbs || []).slice(0, 3).map((d) => thumbImg(d, 'tiny'))), ' ',
      t('tools.id.same_line', { name: nameOf(P), target: nameOf(p.target) })), h('p', { class: 'muted' }, t('tools.thinking')));
    (async () => {
      const body = sameRequest(p);
      if (p.server === undefined) { p.server = null; p.server = await preview(asked({ ...body, accept: false, give_way: [...(p.memo.picks || [])] }, p.memo)); }
      if (T.pending !== p) return;
      const got = p.server;
      const out = h('div', { class: 'pv', 'aria-live': 'polite' });
      if (got.error) { out.append(h('p', { class: 'error' }, t(got.error.code, got.error.values))); box.replaceWith(out); return; }
      const v = againstView(got.preview, p.memo, { takeOut: true, onChange: () => { p.server = undefined; paint(); } });
      out.append(h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ view: v,
        onCommit: async () => {
          p.saving = true; // (the change bus runs before the reply comes back: this answer is not previewed again)
          const reply = await commit(asked({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay }, p.memo));
          p.saving = false;
          if (reply.refused) { p.server = { preview: reply.refused }; paint(); return; }
          if (reply.error) { p.server = { error: reply.error }; paint(); return; }
          T.pending = null;
          o.onMerged && o.onMerged(reply, p.target);
        },
        onCancel: () => { T.pending = null; paint(); } }));
      out.querySelector('.pv-buttons').append(h('button', { type: 'button', class: 'button', onclick: () => { p.target = null; p.server = undefined; paint(); } }, t('tools.id.other_person')));
      box.replaceWith(out);
      out.querySelector('.pv-commit:not([disabled])')?.focus({ preventScroll: true });
    })();
    return box;
  }

  // ---------------------------------------------------------------- the gap panel: what might be missing?
  // G: the panel's state. cur = the chosen gap {t0, t1} (null: the person has no gap); data = its suggestions (null while
  // the first read of this gap runs); sel / pv = ticked cards and their pending "These are" preview, which belong to one
  // gap: choosing another gap drops them, as closing the panel does; dir = the way the person last moved (the gap read
  // ahead is the next one that way). One element for the panel, kept while it is open (its key layer lives with it).
  const G = { open: false, cur: null, data: null, loading: false, error: false, sel: new Map(), looks: { open: new Set(), data: new Map() },
    pv: null, bar: null, dir: 1, el: h('section', { class: 'gap-panel' }) };
  const loads = latest();
  // a 3D-row stretch (g.kind 'two' | 'one': the person is seen, by too few cameras) also asks for other people's
  // tracklets measured at the person's place (held=1)
  const gapRest = (g) => `/edit/gap?identity=${person().id}&t0=${g.t0}&t1=${g.t1}${g.kind ? '&held=1' : ''}`;
  const readKey = (g) => `gap:${ctx.recording}:${gapRest(g)}`;
  const at = (L) => (G.cur && !G.cur.kind ? L.findIndex((x) => x.t0 === G.cur.t0 && x.t1 === G.cur.t1) : -1);
  // the gap previous / next lead to (from a stretch: the nearest gap that way, gaps.js around)
  const nextGap = (L, dir) => (G.cur && G.cur.kind ? around(L, G.cur, dir) : step(L, at(L), dir));
  // the panel on a 3D-row stretch: what is seen then, other people's tracklets included; the time filter is unchanged
  function openStretchGap(s) {
    const same = Boolean(G.cur && G.cur.kind && G.cur.t0 === s.t0 && G.cur.t1 === s.t1);
    G.open = true;
    G.cur = { t0: s.t0, t1: s.t1, kind: s.kind };
    if (!same) { G.data = null; G.sel = new Map(); G.pv = null; }
    G.el.setAttribute('aria-label', t('tools.gap.stretch_title', { kind: t(`quality.kind.${s.kind === 'two' ? 2 : 5}`), from: clock(s.t0), to: clock(s.t1) }));
    loadGap();
    paint();
    G.el.scrollIntoView({ block: 'nearest' });
  }
  const length = (g) => { const s = Math.round((g.t1 - g.t0) / ctx.hz); return s < 90 ? t('tools.gap.secs', { s }) : t('tools.gap.mins', { m: Math.round(s / 60) }); };
  // g: a gap from the timeline or from "What is left" (its bounds are matched to the list: the gap overlapping it most);
  // null: the panel's starting gap (gaps.js defaultGap)
  function openGap(g) {
    const L = gaps();
    G.open = true;
    select(L, g ? reselect(L, g) : defaultGap(L, total()), { scroll: true });
  }
  T.openGap = openGap;
  function select(L, i, opts = {}) {
    const g = i >= 0 ? L[i] : null;
    const same = Boolean(G.cur && g && G.cur.t0 === g.t0 && G.cur.t1 === g.t1);
    G.cur = g ? { t0: g.t0, t1: g.t1 } : null;
    if (!same) { G.data = null; G.sel = new Map(); G.pv = null; }
    G.el.setAttribute('aria-label', G.cur ? t('tools.gap.title', { from: clock(G.cur.t0), to: clock(G.cur.t1) }) : t('tools.id.missing'));
    loadGap();
    paint();
    if (opts.scroll) G.el.scrollIntoView({ block: 'nearest' });
  }
  function moveGap(dir) {
    const L = gaps();
    const j = nextGap(L, dir);
    if (j < 0) return false;
    G.dir = dir;
    select(L, j);
    return true;
  }
  function closeGap() {
    G.open = false;
    G.cur = null;
    G.data = null;
    loads.take(); // an answer still on its way is for a panel that is gone
    cancelHint(ctx.recording, `gap:${person().id}`);
    paint();
  }
  async function loadGap() {
    const token = loads.take();
    const g = G.cur;
    G.error = false;
    G.loading = Boolean(g);
    drawGap();
    if (!g) return;
    let data;
    try { data = await (recall(readKey(g)) || get(gapRest(g), { quiet: true })); } catch (_) {
      if (!loads.current(token)) return;
      G.loading = false;
      G.error = true;
      drawGap();
      return;
    }
    if (!loads.current(token)) return; // a late answer for a gap no longer chosen (or an older read of it): dropped
    G.loading = false;
    G.data = data;
    drawGap();
    prepareNext();
  }
  // the gap the person will most likely open next (the next one the way they last moved): its suggestions read ahead,
  // handed to loadGap once within 15 s and never across a change (prefetch.js), and its card images made
  function prepareNext() {
    const L = gaps();
    const j = nextGap(L, G.dir);
    if (j < 0) return;
    const key = readKey(L[j]);
    if (remembered(key)) return;
    const read = get(gapRest(L[j]), { quiet: true });
    remember(key, read);
    const id = person().id;
    read.then((d) => {
      if (G.open && person().id === id) hint(ctx.recording, `gap:${id}`, d.candidates.flatMap((f) => cardImages(f).map((x) => ({ det: x.det, role: 'small' }))));
    }).catch(() => {});
  }
  // the candidates can be chosen several at a time (a tick, or a click on the card): "These are <name>" / "None of these
  // is <name>" then says it of every chosen one - one statement per candidate, all in ONE answer, one undo (as the
  // People page's chosen boxes, docs/REDESIGN.md 12.11); each card's own buttons still answer for that card alone
  function drawGap() {
    if (!G.open) return;
    const P = person();
    const L = gaps();
    const i = at(L);
    const stretch = Boolean(G.cur && G.cur.kind);
    const title = !G.cur ? t('tools.gap.no_gaps')
      : stretch ? t('tools.gap.stretch', { kind: t(`quality.kind.${G.cur.kind === 'two' ? 2 : 5}`), from: clock(G.cur.t0), to: clock(G.cur.t1), length: length(G.cur) })
        : t('tools.gap.of', { i: i + 1, n: L.length, from: clock(G.cur.t0), to: clock(G.cur.t1), length: length(G.cur) });
    const head = h('div', { class: 'gap-head' },
      h('button', { type: 'button', class: 'button small gap-prev', disabled: nextGap(L, -1) < 0, 'aria-label': t('tools.gap.key_previous'), onclick: () => moveGap(-1) }, '◀', kbd('Shift+N')),
      h('h3', {}, title),
      h('button', { type: 'button', class: 'button small gap-next', disabled: nextGap(L, 1) < 0, 'aria-label': t('tools.gap.key_next'), onclick: () => moveGap(1) }, kbd('N'), '▶'),
      h('button', { type: 'button', class: 'linkish', onclick: () => closeGap() }, t('crop.close')));
    const order = G.cur && L.length > 1 ? h('p', { class: 'muted small-text gap-order' }, t(stretch ? 'tools.gap.order_stretch' : 'tools.gap.order')) : null;
    if (!G.cur) { fill(G.el, head, h('p', { class: 'muted' }, t('tools.gap.none_left'))); return; }
    if (G.error) { fill(G.el, head, order, h('p', { class: 'error' }, t('error.internal'))); return; }
    const data = G.data;
    if (!data) { fill(G.el, head, order, h('p', { class: 'muted', role: 'status' }, t(stretch ? 'tools.gap.loading_held' : 'tools.gap.loading', { from: clock(G.cur.t0), to: clock(G.cur.t1) }))); return; }
    for (const id of [...G.sel.keys()]) if (!data.candidates.some((x) => x.identity === id)) G.sel.delete(id);
    G.bar = h('div', { class: 'gap-bar' });
    fill(G.el, head, order,
      h('p', { class: 'muted small-text' }, t('tools.gap.how', { name: nameOf(P), count: data.total }),
        G.loading ? h('span', { role: 'status' }, ' · ', t('tools.gap.updating')) : null),
      G.bar,
      data.candidates.length ? h('div', { class: 'frag-list' }, data.candidates.map((f) => fragmentCard(f, {
        reasons: true, selectable: true, selected: G.sel.has(f.identity), looks: G.looks,
        onToggle: (x, on) => { if (on) G.sel.set(x.identity, x); else G.sel.delete(x.identity); G.pv = null; gapMarks(); drawGapBar(); },
        actions: (card) => [
          h('button', { type: 'button', class: 'button small primary', onclick: (e) => { e.stopPropagation(); joinFragment(f, card); } }, t('tools.gap.is', { name: nameOf(P) })),
          h('button', { type: 'button', class: 'button small', onclick: (e) => { e.stopPropagation(); notSame(f, card); } }, t('tools.gap.not_same')),
        ],
      }))) : h('p', { class: 'muted' }, t('tools.gap.none')),
      data.held ? heldList(data.held) : null);
    drawGapBar();
  }
  // other people's tracklets measured at this person's place (a 3D-row stretch only): each with the holder as the card
  // shows them elsewhere - "Take it from <holder>: this is <name>" says both, through the edit bar's preview
  function heldList(list) {
    const P = person();
    if (!list.length) return h('p', { class: 'muted held-none' }, t('tools.gap.held_none', { name: nameOf(P) }));
    return h('div', { class: 'held-list' }, h('h4', {}, t('tools.gap.held_title', { name: nameOf(P) })), list.map((x) => {
      const holder = nameOf({ identity: x.identity, label: x.label });
      const card = h('div', { class: 'frag-card held-card', 'data-tracklet': String(x.tracklet) });
      card.append(
        h('div', { class: 'frag-head' }, h('strong', {}, `${x.camera} · ${span(x.t0, x.t1)}`),
          h('span', { class: 'muted small-text' }, `${count('dets', x.n)} · ${t('tools.gap.held_by', { holder })}`)),
        h('div', { class: 'frag-crops' }, x.images.map((d) => imageCell(d, 'small'))),
        x.card.length ? h('div', { class: 'held-holder' }, h('span', { class: 'muted small-text' }, t('tools.gap.holder_card', { holder })),
          x.card.map((d) => imageCell(d, 'small'))) : null,
        h('p', { class: 'frag-why' }, x.reasons.map((r) => say(r)).join(' · ')),
        h('div', { class: 'frag-actions' }, h('button', { type: 'button', class: 'button small primary', onclick: () => takeHeld(x, card) },
          t('tools.gap.take', { holder, name: nameOf(P) }))));
      return card;
    }));
  }
  // the edit bar's "belongs" (edits.py): not the holder as their card shows them, and this person - previewed first
  function takeHeld(x, card) {
    const slot = card.querySelector('.frag-pv') || card.appendChild(h('div', { class: 'frag-pv' }));
    const cur = G.cur;
    const body = { level: 'tracklet', action: 'belongs', targets: [x.tracklet], seen: { [x.tracklet]: x.images }, identity: x.identity,
      card: x.card, rest: x.card, other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } };
    previewInto(slot, body, (reply) => {
      if (G.cur !== cur || !G.data) return;
      G.data.held = (G.data.held || []).filter((y) => y.tracklet !== x.tracklet);
      drawGap();
      o.onMerged && o.onMerged(reply, null);
    });
  }
  function gapMarks() {
    for (const c of G.el.querySelectorAll('.frag-card[data-identity]')) {
      const on = G.sel.has(Number(c.dataset.identity));
      c.classList.toggle('on', on);
      const box = c.querySelector(':scope > .frag-head input[type=checkbox]');
      if (box) box.checked = on;
    }
  }
  const gapCard = (id) => G.el.querySelector(`.frag-card[data-identity="${id}"]`);
  // one request per chosen candidate, with what was on screen of it
  function gapRequests(action) {
    return { requests: [...G.sel.keys()].map((id) => ({ level: 'identity', action, targets: [id], seen: (gapCard(id) ? fragSeen(gapCard(id)) : []).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } })) };
  }
  // an answer given in the panel: its candidates leave the list at once (the change bus then reads the gap again)
  function gapAnswered(cur, ids, reply) {
    if (G.cur !== cur || !G.data) return;
    G.data.candidates = G.data.candidates.filter((x) => !ids.has(x.identity));
    for (const id of ids) G.sel.delete(id);
    G.pv = null;
    drawGap();
    if (reply) o.onMerged && o.onMerged(reply, null);
  }
  function drawGapBar() {
    const bar = G.bar;
    if (!bar) return;
    const sel = [...G.sel.values()];
    if (!sel.length) { fill(bar); bar.hidden = true; return; }
    bar.hidden = false;
    const P = person();
    fill(bar, h('div', { class: 'dock-top' },
      h('span', { class: 'sel-text' }, t('tools.frag.selected', { count: sel.length, dets: count('dets', sel.reduce((a, x) => a + x.n, 0)) })),
      h('button', { type: 'button', class: 'linkish clear-sel', 'aria-label': t('tools.sel.clear'), onclick: () => { G.sel.clear(); G.pv = null; gapMarks(); drawGapBar(); } }, '✕'),
      h('div', { class: 'acts' },
        h('button', { type: 'button', class: 'button small primary', 'aria-pressed': String(Boolean(G.pv)), onclick: () => { G.pv = { memo: {} }; drawGapBar(); } }, t('tools.gap.are', { name: nameOf(P) })),
        h('button', { type: 'button', class: 'button small', onclick: () => gapApart() }, t('tools.gap.not_any', { name: nameOf(P) })))),
    G.pv ? gapPreview() : null);
  }
  function gapPreview() {
    const p = G.pv;
    const cur = G.cur;
    const slot = h('div', { class: 'frag-pv' }, h('p', { class: 'muted' }, t('tools.thinking')));
    const body = gapRequests('same_as');
    const ids = new Set(G.sel.keys());
    (async () => {
      const got = await preview(asked({ ...body, accept: false, give_way: [...(p.memo.picks || [])] }, p.memo));
      if (G.pv !== p) return;
      if (got.error) { fill(slot, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, p.memo, { takeOut: true, onChange: () => { G.pv = { memo: p.memo }; drawGapBar(); } });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ view: v,
        onCommit: async () => {
          const reply = await commit(asked({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay }, p.memo));
          if (reply.refused || reply.error) { fill(slot, h('p', { class: 'error' }, reply.error ? t(reply.error.code, reply.error.values) : say(reply.refused.sentence))); return; }
          if (reply.answer) gapAnswered(cur, ids, reply);
        },
        onCancel: () => { G.pv = null; drawGapBar(); } })));
    })();
    return slot;
  }
  async function gapApart() {
    const ids = new Set(G.sel.keys());
    const cur = G.cur;
    const reply = await commit({ ...gapRequests('apart'), accept: false });
    if (reply.answer) gapAnswered(cur, ids, null);
  }
  // what the person saw of a card: its own images and, when expanded, its "More images" (they show this very person)
  function fragSeen(card) { return [...card.querySelectorAll('.frag-crops .img-cell[data-det], .frag-more:not([hidden]) .img-cell[data-det]')].map((c) => Number(c.dataset.det)); }
  async function joinFragment(f, card) {
    const slot = card.querySelector('.frag-pv') || card.appendChild(h('div', { class: 'frag-pv' }));
    const cur = G.cur;
    const body = { level: 'identity', action: 'same_as', targets: [f.identity], seen: fragSeen(card).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } };
    previewInto(slot, body, (reply) => gapAnswered(cur, new Set([f.identity]), reply));
  }
  // one edit previewed in a card's slot (what it changes, what it opposes, the choices: preview.js), then committed
  function previewInto(slot, body, done) {
    const memo = {};
    async function draw(give) {
      fill(slot, h('p', { class: 'muted' }, t('tools.thinking')));
      const got = await preview(asked({ ...body, accept: false, give_way: give || [] }, memo));
      if (got.error) { fill(slot, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, memo, { takeOut: true, onChange: () => draw([...memo.picks]) });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ view: v,
        onCommit: async () => {
          const reply = await commit(asked({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay }, memo));
          if (reply.answer) done(reply);
        },
        onCancel: () => fill(slot) })));
    }
    draw();
  }
  async function notSame(f, card) {
    const cur = G.cur;
    const body = { level: 'identity', action: 'apart', targets: [f.identity], seen: fragSeen(card).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } };
    const reply = await commit({ ...body, accept: false });
    if (reply.answer) gapAnswered(cur, new Set([f.identity]), null);
  }
  // previous / next gap while the panel is open (its element carries the layer: the keys live only with it). The same
  // pair as the People page's next / previous box; at an end the key says why
  const gapEnd = (dir) => { const L = gaps(); return !G.cur ? t('tools.gap.no_gaps') : nextGap(L, dir) < 0 ? t(dir > 0 ? 'tools.gap.at_last' : 'tools.gap.at_first') : null; };
  layer({ scope: 'page', el: G.el, keys: [
    { keys: ['N'], label: 'tools.gap.key_next', why: () => gapEnd(1), at: () => G.el.querySelector('.gap-next'), run: () => moveGap(1) },
    { keys: ['Shift+N'], label: 'tools.gap.key_previous', why: () => gapEnd(-1), at: () => G.el.querySelector('.gap-prev'), run: () => moveGap(-1) },
  ] });

  // ---------------------------------------------------------------- look-alike pieces (de2.lookalikes)
  // "Add look-alike pieces": the small unassigned pieces whose full, unoccluded views look like what labelers confirmed
  // of this person (GET edit/person/{id}/lookalikes), as cards (all chosen; a tick or a click leaves one out). The
  // button adds the chosen ones as ONE answer (identity lookalikes): Undo in Recent answers takes them all back. When to
  // use it, in the panel's own words: after this person's tracklets have been checked, not on a person that may still
  // be two people (a piece goes to the look the person HAS).
  const A = { open: false, data: null, error: false, out: new Set(), saving: false, looks: { open: new Set(), data: new Map() },
    el: h('section', { class: 'gap-panel alike-panel', 'aria-label': t('tools.alike.title') }) };
  const alikeLoads = latest();
  function openAlike() { A.open = true; A.data = null; A.error = false; A.out = new Set(); loadAlike(); paint(); A.el.scrollIntoView({ block: 'nearest' }); }
  function closeAlike() { A.open = false; A.data = null; alikeLoads.take(); paint(); }
  async function loadAlike() {
    const id = person().id;
    const ticket = alikeLoads.take();
    let data = null;
    try { data = await get(`/edit/person/${id}/lookalikes`, { quiet: true }); A.error = false; } catch (_) { A.error = true; }
    if (!alikeLoads.current(ticket) || person().id !== id || !A.open) return;
    A.data = data;
    if (data) { // a listed piece starts chosen; one the person left out stays out while it is listed (also after an add)
      const now = new Set(data.fragments.map((f) => f.identity));
      for (const f of [...A.out]) if (!now.has(f)) A.out.delete(f);
    }
    drawAlike();
  }
  function drawAlike() {
    if (!A.open) return;
    const P = person();
    const head = h('div', { class: 'gap-head' }, h('h3', {}, t('tools.alike.title')),
      h('button', { type: 'button', class: 'linkish', onclick: () => closeAlike() }, t('crop.close')));
    const about = h('div', { class: 'alike-about small-text' },
      h('p', {}, t('tools.alike.what', { name: nameOf(P) })),
      h('p', {}, t('tools.alike.when')),
      h('p', { class: 'muted' }, t('tools.alike.undo')));
    if (A.error) { fill(A.el, head, about, h('p', { class: 'error' }, t('error.internal'))); return; }
    const data = A.data;
    if (!data) { fill(A.el, head, about, h('p', { class: 'muted', role: 'status' }, t('tools.alike.loading'))); return; }
    if (!data.ready) { fill(A.el, head, about, h('p', { class: 'muted' }, t(`tools.alike.not_ready.${data.reason}`, { name: nameOf(P) }))); return; }
    if (!data.fragments.length) { fill(A.el, head, about, h('p', { class: 'muted' }, t('tools.alike.none', { name: nameOf(P) }))); return; }
    const chosen = data.fragments.filter((f) => !A.out.has(f.identity));
    const n = chosen.reduce((a, f) => a + f.n, 0);
    const add = h('button', { type: 'button', class: 'button primary', disabled: !chosen.length || A.saving, onclick: () => addAlike() },
      t('tools.alike.add', { count: chosen.length, dets: n, name: nameOf(P) }));
    fill(A.el, head, about,
      h('p', { class: 'muted small-text' }, t('tools.alike.found', { count: data.fragments.length, name: nameOf(P) })),
      h('div', { class: 'gap-bar' }, add),
      h('div', { class: 'frag-list' }, data.fragments.map((f) => fragmentCard(f, {
        selectable: true, selected: !A.out.has(f.identity), looks: A.looks,
        onToggle: (x, on) => { if (on) A.out.delete(x.identity); else A.out.add(x.identity); drawAlike(); },
      }))));
  }
  async function addAlike() {
    const fragments = A.data.fragments.filter((f) => !A.out.has(f.identity)).map((f) => f.identity);
    if (!fragments.length) return;
    A.saving = true;
    drawAlike();
    await commit({ level: 'identity', action: 'lookalikes', targets: [person().id], fragments }, { toastErrors: true });
    A.saving = false;
    drawAlike(); // after an add the page reads the person again, and this list with it (T.refresh)
  }

  layer({ scope: 'page', el: T.el, keys: [
    { keys: ['J'], label: 'edit.identity.same_as', run: () => { startSame(); return true; } },
    { keys: ['R'], label: 'edit.identity.rename', run: () => { startRename(); return true; } },
    { keys: ['Escape'], label: 'help.keys.esc', run: () => T.cancel() },
    // Enter does the panel's pending edit as the preview's buttons say (preview.enterBinding: never a warning's override)
    enterBinding(() => T.el.querySelector('.id-panel')),
  ] });
  paint();
  loadReps();
  S.refresh();
  return T;
}

// A fragment (a small identity) as a card (docs/REDESIGN.md 12.10): a few images (LOOK_FRAGMENT_IMAGES, one per
// tracklet first, the rest spread over time and cameras), its time and size, the reasons it is listed. Its name links to the full Person page in a NEW tab (the list, its selection, scroll and
// expanded cards stay as they are: a pending multi-selection is never lost by looking closer). "More images" expands
// the card in place with more images of that person (GET edit/more-images: one per tracklet, the rest spread over time
// and cameras, at most LOOK_MORE_IMAGES, the number not shown said) for LOOKING - skeleton, room view, magnifier,
// enlarge and , . through the one key map; no verdict there (an edit of one person's tracklets is the Person page's;
// "someone else" on one of the card's own images opens that person's viewer in a dialog: the card is no host).
// opts: {selectable, selected, onToggle, actions(card), reasons, looks: {open: Set, data: Map} - which cards are
// expanded and what they loaded, kept by the page across redraws and commits; onLooks(f): its images arrived}.
// the collapsed card's images (looks._images: one per tracklet, the rest spread over time and cameras), each with its
// tracklet; a server that predates them sends one per listed tracklet
export function cardImages(f) {
  return f.images || f.tracklets.filter((x) => x.det !== null).map((x) => ({ det: x.det, tracklet: x.id }));
}
export function fragmentCard(f, opts = {}) {
  const looks = opts.looks || { open: new Set(), data: new Map() };
  const card = h('div', { class: `frag-card${opts.selected ? ' on' : ''}`, 'data-identity': String(f.identity) });
  const more = h('button', { type: 'button', class: 'linkish frag-more-btn', 'aria-expanded': 'false', onclick: (e) => { e.stopPropagation(); toggle(); } });
  const slot = h('div', { class: 'frag-more', hidden: true, onclick: (e) => e.stopPropagation() });
  function label() {
    const on = looks.open.has(f.identity);
    more.textContent = on ? t('tools.frag.fewer') : t('tools.frag.more');
    more.setAttribute('aria-expanded', String(on));
    slot.hidden = !on;
  }
  function draw() {
    const data = looks.data.get(f.identity);
    if (!data) { fill(slot, h('p', { class: 'muted small-text' }, t('app.loading'))); return; }
    if (data.error) { fill(slot, h('p', { class: 'error small-text' }, t(data.error))); return; }
    const tl = data.tracklets_shown < data.n_tracklets ? t('tools.frag.more_tracklets_line', { shown: data.tracklets_shown, count: data.n_tracklets }) : null;
    fill(slot,
      h('p', { class: 'muted small-text' }, t('tools.frag.more_line', { shown: data.images.length, count: data.n }), tl ? ` · ${tl}` : '',
        data.more || tl ? h('span', {}, ' · ', t('tools.frag.more_rest')) : null),
      h('div', { class: 'frag-more-crops' }, data.images.map((x) => imageCell(x.det, 'small', { look: 'tools.frag.look_only' }))));
  }
  async function load() {
    try { looks.data.set(f.identity, await get(`/edit/more-images?identity=${f.identity}`, { quiet: true })); } catch (_) { looks.data.set(f.identity, { error: 'person.gone' }); }
    if (looks.open.has(f.identity) && card.isConnected) draw();
    if (opts.onLooks) opts.onLooks(f);
  }
  function toggle() {
    if (looks.open.has(f.identity)) looks.open.delete(f.identity); else looks.open.add(f.identity);
    label();
    if (!looks.open.has(f.identity)) return;
    draw();
    if (!looks.data.has(f.identity)) load();
  }
  const check = opts.selectable ? h('input', { type: 'checkbox', checked: Boolean(opts.selected), 'aria-label': t('tools.frag.select', { name: nameOf(f) }),
    onclick: (e) => e.stopPropagation(), onchange: (e) => opts.onToggle && opts.onToggle(f, e.target.checked) }) : null;
  const name = h('a', { class: 'frag-name', href: `/r/${encodeURIComponent(ctx.recording)}/people/${f.identity}`, target: '_blank', rel: 'noopener',
    title: t('tools.frag.open_page'), onclick: (e) => e.stopPropagation() }, nameOf(f), ' ↗');
  card.append(...[
    h('div', { class: 'frag-head' }, check,
      h('strong', {}, name),
      h('span', { class: 'muted small-text' }, `${span(f.t0, f.t1)} · ${count('dets', f.n)} · ${f.cameras.join(', ')}`),
      f.n_tracklets > 1 ? h('span', { class: 'muted small-text' }, count('tracklets', f.n_tracklets)) : null,
      more),
    h('div', { class: 'frag-crops' }, cardImages(f).map((x) => imageCell(x.det, 'small', { row: x.tracklet })),
      f.all_shown ? null : h('span', { class: 'muted small-text' }, t('tools.frag.more_tracklets', { count: f.n_tracklets - new Set(cardImages(f).map((x) => x.tracklet)).size }))),
    slot,
    opts.reasons && f.reasons ? h('p', { class: 'frag-why' }, f.reasons.map((r) => say(r)).join(' · ')) : null,
    opts.actions ? h('div', { class: 'frag-actions' }, opts.actions(card)) : null].filter(Boolean));
  label();
  if (looks.open.has(f.identity)) { draw(); if (!looks.data.has(f.identity)) load(); }
  if (opts.selectable) card.addEventListener('click', () => { check.checked = !check.checked; opts.onToggle && opts.onToggle(f, check.checked); });
  return card;
}

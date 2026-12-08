// The identity tool (docs/REDESIGN.md 12.5): the person's header - name, facts, "Same person as…" (J), "Rename" (R),
// a few views that look most like the person (GET edit/thumbs) and the TRACKS on the recording's timeline (a click
// opens that track and folds the others, Shift adds), with a row per camera under them, a time slider and the floor
// view (tools/sight.js, GET edit/sight). The GAPS between tracks are clickable too: "What might be
// missing here?" lists the fragments seen then, ranked by how well they fit (GET edit/gap), as cards (fragmentCard:
// "More images" to look closer, the name opens that person's page in a new tab); "This is <person>" joins (identity
// same_as, with preview), "Not the same" records it (apart).
// identityTool(V, {onMerged}) -> {el, startSame, startRename, openGap, refresh()}; fragmentCard(f, opts) is shared
// with the People page's Unassigned list (its "More images" expansion; its name opens the Person page in a new tab).
import { afterChanged, clock, commit, count, ctx, fill, get, h, kbd, looksRows, nameOf, preview, say, span, t, thumbImg } from './kit.js';
import { imageCell } from './detection.js';
import { chooser } from './chooser.js';
import { againstView, previewButtons } from './preview.js';
import { trackClass } from './viewer.js';
import { layer } from './keys.js';
import { sightTool } from './sight.js';

export function identityTool(V, o = {}) {
  const T = { reps: [], looks: [], pending: null, renaming: false, gap: null, el: h('section', { class: 'id-tool', 'aria-label': nameOf(V.person) }) };
  const person = () => V.person;
  // the camera rows, slider and floor view: kept across repaints (their canvases, slider and drawing stay)
  const S = sightTool({ person: () => person().id });
  T.sight = S;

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
      h('button', { type: 'button', class: 'button', onclick: () => openGap(largestGap()) }, t('tools.id.missing')));
    fill(T.el,
      h('div', { class: 'id-top' },
        h('div', { class: 'id-name' },
          h('h1', {}, nameOf(p), p.label ? h('span', { class: 'muted id-number' }, ` (${t('identity.person', { n: String(p.id) })})`) : null),
          facts(), actions),
        looksRows(T.looks, (d) => imageCell(d, 'small')) || h('div', { class: 'id-reps' }, T.reps.slice(0, 5).map((d) => imageCell(d, 'small')))),
      // the timeline across the whole width (the track row, the camera rows, the slider), the floor view under it
      timeline(), S.floor,
      h('div', { class: 'id-panel' }, panel()),
      T.gap ? T.gap.el : null);
  }
  // after a commit or an undo: everything read again (the timeline follows the viewer's new data)
  T.refresh = () => { loadReps(); S.refresh(); if (T.gap) loadGap(T.gap); };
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
  function gaps() {
    const list = V.tracks().filter((tr) => tr.k).sort((a, b) => a.t0 - b.t0);
    const out = [];
    const total = Math.max(1, Math.round(ctx.seconds * ctx.hz));
    let at = 0;
    for (const tr of list) {
      if (tr.t0 - at > ctx.hz) out.push({ t0: at, t1: tr.t0 });
      at = Math.max(at, tr.t1);
    }
    if (total - at > ctx.hz) out.push({ t0: at, t1: total });
    return out;
  }
  function largestGap() {
    const g = gaps();
    const inner = g.filter((x) => x.t0 > 0 && x.t1 < Math.round(ctx.seconds * ctx.hz));
    const pool = inner.length ? inner : g;
    return pool.sort((a, b) => (b.t1 - b.t0) - (a.t1 - a.t0))[0] || null;
  }
  function timeline() {
    const total = Math.max(1, ctx.seconds * ctx.hz);
    const axis = h('div', { class: 'tl-axis', 'aria-hidden': 'true' });
    const step = [30, 60, 120, 300, 600, 900, 1800].find((s) => ctx.seconds / s <= 10) || 3600;
    for (let s = 0; s <= ctx.seconds; s += step) { const x = h('span', {}, clock(s * ctx.hz)); x.style.left = `${(100 * s) / ctx.seconds}%`; axis.append(x); }
    const bars = h('div', { class: 'tl-bars' });
    for (const g of gaps()) {
      const b = h('button', { type: 'button', class: `tl-gap${T.gap && T.gap.t0 === g.t0 ? ' on' : ''}`, title: t('tools.id.gap_title', { from: clock(g.t0), to: clock(g.t1) }),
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
  T.cancel = () => { if (T.pending || T.renaming) { T.pending = null; T.renaming = false; paint(); return true; } if (T.gap) { T.gap = null; paint(); return true; } return false; };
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
      // kept across repaints (the thumbnails arriving repaint the header): the search text and focus stay
      if (p.chooserEl) return p.chooserEl;
      p.chooserEl = chooser({ title: t('tools.id.pick_same', { name: nameOf(P) }), noNew: true, noUnknown: true,
        about: { tracklets: V.rows.map((r) => r.id).slice(0, 200), t0: P.t0, t1: P.t1, exclude: [P.id] },
        onPick: (c) => { p.target = c; p.server = undefined; p.chooserEl = null; paint(); }, onCancel: () => { T.pending = null; paint(); } });
      return p.chooserEl;
    }
    const box = h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, h('span', { class: 'ch-thumbs' }, (p.target.thumbs || []).slice(0, 3).map((d) => thumbImg(d, 'tiny'))), ' ',
      t('tools.id.same_line', { name: nameOf(P), target: nameOf(p.target) })), h('p', { class: 'muted' }, t('tools.thinking')));
    (async () => {
      const body = sameRequest(p);
      if (p.server === undefined) { p.server = null; p.server = await preview({ ...body, accept: false, give_way: [...(p.memo.picks || [])] }); }
      if (T.pending !== p) return;
      const got = p.server;
      const out = h('div', { class: 'pv', 'aria-live': 'polite' });
      if (got.error) { out.append(h('p', { class: 'error' }, t(got.error.code, got.error.values))); box.replaceWith(out); return; }
      const v = againstView(got.preview, p.memo, { onChange: () => { p.server = undefined; paint(); } });
      out.append(h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ ready: v.ready, commitText: v.commitText, pickText: v.pickText,
        onCommit: async () => {
          p.saving = true; // (the change bus runs before the reply comes back: this answer is not previewed again)
          const reply = await commit({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay });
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

  // ---------------------------------------------------------------- a gap: what might be missing here?
  function openGap(g) {
    if (!g) return;
    T.gap = { t0: g.t0, t1: g.t1, el: h('section', { class: 'gap-panel', 'aria-label': t('tools.gap.title', { from: clock(g.t0), to: clock(g.t1) }) }, h('p', { class: 'muted' }, t('tools.thinking'))) };
    paint();
    loadGap(T.gap);
    T.gap.el.scrollIntoView({ block: 'nearest' });
  }
  T.openGap = openGap;
  async function loadGap(gap) {
    let data;
    try { data = await get(`/edit/gap?identity=${person().id}&t0=${gap.t0}&t1=${gap.t1}`, { quiet: true }); } catch (_) { fill(gap.el, h('p', { class: 'error' }, t('error.internal'))); return; }
    if (T.gap !== gap) return;
    gap.data = data;
    drawGap(gap);
  }
  // the candidates can be chosen several at a time (a tick, or a click on the card): "These are <name>" / "None of these
  // is <name>" then says it of every chosen one - one statement per candidate, all in ONE answer, one undo (as the
  // People page's chosen boxes, docs/REDESIGN.md 12.11); each card's own buttons still answer for that card alone
  function drawGap(gap) {
    const P = person();
    const data = gap.data;
    gap.sel = gap.sel || new Map();
    gap.looks = gap.looks || { open: new Set(), data: new Map() };
    for (const id of [...gap.sel.keys()]) if (!data.candidates.some((x) => x.identity === id)) gap.sel.delete(id);
    gap.bar = h('div', { class: 'gap-bar' });
    fill(gap.el,
      h('div', { class: 'gap-head' }, h('h3', {}, t('tools.gap.title', { from: clock(gap.t0), to: clock(gap.t1) })),
        h('span', { class: 'muted small-text' }, t('tools.gap.how', { name: nameOf(P), count: data.total })),
        h('button', { type: 'button', class: 'linkish', onclick: () => { T.gap = null; paint(); } }, t('crop.close'))),
      gap.bar,
      data.candidates.length ? h('div', { class: 'frag-list' }, data.candidates.map((f) => fragmentCard(f, {
        reasons: true, selectable: true, selected: gap.sel.has(f.identity), looks: gap.looks,
        onToggle: (x, on) => { if (on) gap.sel.set(x.identity, x); else gap.sel.delete(x.identity); gap.pv = null; gapMarks(gap); drawGapBar(gap); },
        actions: (card) => [
          h('button', { type: 'button', class: 'button small primary', onclick: (e) => { e.stopPropagation(); joinFragment(f, card); } }, t('tools.gap.is', { name: nameOf(P) })),
          h('button', { type: 'button', class: 'button small', onclick: (e) => { e.stopPropagation(); notSame(f, card); } }, t('tools.gap.not_same')),
        ],
      }))) : h('p', { class: 'muted' }, t('tools.gap.none')));
    drawGapBar(gap);
  }
  function gapMarks(gap) {
    for (const c of gap.el.querySelectorAll('.frag-card[data-identity]')) {
      const on = gap.sel.has(Number(c.dataset.identity));
      c.classList.toggle('on', on);
      const box = c.querySelector(':scope > .frag-head input[type=checkbox]');
      if (box) box.checked = on;
    }
  }
  const gapCard = (gap, id) => gap.el.querySelector(`.frag-card[data-identity="${id}"]`);
  // one request per chosen candidate, with what was on screen of it
  function gapRequests(gap, action) {
    return { requests: [...gap.sel.keys()].map((id) => ({ level: 'identity', action, targets: [id], seen: (gapCard(gap, id) ? fragSeen(gapCard(gap, id)) : []).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } })) };
  }
  function gapAnswered(gap, ids, reply) {
    if (T.gap !== gap || !gap.data) return;
    gap.data.candidates = gap.data.candidates.filter((x) => !ids.has(x.identity));
    for (const id of ids) gap.sel.delete(id);
    gap.pv = null;
    drawGap(gap);
    if (reply) o.onMerged && o.onMerged(reply, null);
  }
  function drawGapBar(gap) {
    const bar = gap.bar;
    if (!bar) return;
    const sel = [...gap.sel.values()];
    if (!sel.length) { fill(bar); bar.hidden = true; return; }
    bar.hidden = false;
    const P = person();
    fill(bar, h('div', { class: 'dock-top' },
      h('span', { class: 'sel-text' }, t('tools.frag.selected', { count: sel.length, dets: count('dets', sel.reduce((a, x) => a + x.n, 0)) })),
      h('button', { type: 'button', class: 'linkish clear-sel', 'aria-label': t('tools.sel.clear'), onclick: () => { gap.sel.clear(); gap.pv = null; gapMarks(gap); drawGapBar(gap); } }, '✕'),
      h('div', { class: 'acts' },
        h('button', { type: 'button', class: 'button small primary', 'aria-pressed': String(Boolean(gap.pv)), onclick: () => { gap.pv = { memo: {} }; drawGapBar(gap); } }, t('tools.gap.are', { name: nameOf(P) })),
        h('button', { type: 'button', class: 'button small', onclick: () => gapApart(gap) }, t('tools.gap.not_any', { name: nameOf(P) })))),
    gap.pv ? gapPreview(gap) : null);
  }
  function gapPreview(gap) {
    const p = gap.pv;
    const slot = h('div', { class: 'frag-pv' }, h('p', { class: 'muted' }, t('tools.thinking')));
    const body = gapRequests(gap, 'same_as');
    const ids = new Set(gap.sel.keys());
    (async () => {
      const got = await preview({ ...body, accept: false, give_way: [...(p.memo.picks || [])] });
      if (gap.pv !== p) return;
      if (got.error) { fill(slot, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, p.memo, { onChange: () => { gap.pv = { memo: p.memo }; drawGapBar(gap); } });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ ready: v.ready, commitText: v.commitText, pickText: v.pickText,
        onCommit: async () => {
          const reply = await commit({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay });
          if (reply.refused || reply.error) { fill(slot, h('p', { class: 'error' }, reply.error ? t(reply.error.code, reply.error.values) : say(reply.refused.sentence))); return; }
          if (reply.answer) gapAnswered(gap, ids, reply);
        },
        onCancel: () => { gap.pv = null; drawGapBar(gap); } })));
    })();
    return slot;
  }
  async function gapApart(gap) {
    const ids = new Set(gap.sel.keys());
    const reply = await commit({ ...gapRequests(gap, 'apart'), accept: false });
    if (reply.answer) gapAnswered(gap, ids, null);
  }
  // what the person saw of a card: its own images and, when expanded, its "More images" (they show this very person)
  function fragSeen(card) { return [...card.querySelectorAll('.frag-crops .img-cell[data-det], .frag-more:not([hidden]) .img-cell[data-det]')].map((c) => Number(c.dataset.det)); }
  async function joinFragment(f, card) {
    const slot = card.querySelector('.frag-pv') || card.appendChild(h('div', { class: 'frag-pv' }));
    const body = { level: 'identity', action: 'same_as', targets: [f.identity], seen: fragSeen(card).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } };
    const memo = {};
    async function draw(give) {
      fill(slot, h('p', { class: 'muted' }, t('tools.thinking')));
      const got = await preview({ ...body, accept: false, give_way: give || [] });
      if (got.error) { fill(slot, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, memo, { onChange: () => draw([...memo.picks]) });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ ready: v.ready, commitText: v.commitText, pickText: v.pickText,
        onCommit: async () => {
          const reply = await commit({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay });
          if (reply.answer && T.gap && T.gap.data) { T.gap.data.candidates = T.gap.data.candidates.filter((x) => x.identity !== f.identity); T.gap.sel?.delete(f.identity); o.onMerged && o.onMerged(reply, null); }
        },
        onCancel: () => fill(slot) })));
    }
    draw();
  }
  async function notSame(f, card) {
    const body = { level: 'identity', action: 'apart', targets: [f.identity], seen: fragSeen(card).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } };
    const reply = await commit({ ...body, accept: false });
    if (reply.answer && T.gap) { gapAnswered(T.gap, new Set([f.identity]), null); }
  }

  layer({ scope: 'page', el: T.el, keys: [
    { keys: ['J'], label: 'edit.identity.same_as', run: () => { startSame(); return true; } },
    { keys: ['R'], label: 'edit.identity.rename', run: () => { startRename(); return true; } },
    { keys: ['Escape'], label: 'help.keys.esc', run: () => T.cancel() },
    // Enter does the panel's pending edit; a disabled one says why (the text the disabled button itself shows)
    { keys: ['Enter'], label: 'help.keys.enter', on: () => Boolean(T.el.querySelector('.id-panel .pv-commit')), at: () => T.el.querySelector('.id-panel .pv-commit'),
      why: () => { const go = T.el.querySelector('.id-panel .pv-commit'); return go && go.disabled ? go.textContent.trim() || t('keys.why.loading') : null; },
      run: () => { T.el.querySelector('.id-panel .pv-commit').click(); return true; } },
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

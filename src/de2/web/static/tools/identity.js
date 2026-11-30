// The identity tool (docs/REDESIGN.md 12.5): the person's header - name, facts, "Same person as…" (J), "Rename" (R),
// a few views that look most like the person (GET edit/thumbs) and the TRACKS on the recording's timeline (a click
// opens that track and folds the others, Shift adds). The GAPS between tracks are clickable too: "What might be
// missing here?" lists the fragments seen then, ranked by how well they fit (GET edit/gap), as cards that open in place
// into the same viewer; "This is <person>" joins (identity same_as, with preview), "Not the same" records it (apart).
// identityTool(V, {onMerged}) -> {el, startSame, startRename, openGap, refresh()}; fragmentCard(f, opts) is shared
// with the People page's Unassigned list.
import { clock, commit, count, ctx, fill, get, h, kbd, nameOf, preview, say, span, t, thumbImg } from './kit.js';
import { imageCell } from './detection.js';
import { chooser } from './chooser.js';
import { againstView, previewButtons } from './preview.js';
import { trackClass } from './viewer.js';
import { host, viewerWithBar } from './someone.js';
import { layer } from './keys.js';

export function identityTool(V, o = {}) {
  const T = { reps: [], pending: null, renaming: false, gap: null, el: h('section', { class: 'id-tool', 'aria-label': nameOf(V.person) }) };
  const person = () => V.person;

  async function loadReps() {
    try {
      const data = await get(`/edit/thumbs?identities=${person().id}&k=5`, { quiet: true });
      T.reps = (data.people[String(person().id)] || {}).thumbs || [];
    } catch (_) { T.reps = (person().reps || []).map((d) => d.det); }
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
          facts(), actions, timeline()),
        h('div', { class: 'id-reps' }, T.reps.slice(0, 5).map((d) => imageCell(d, 'small')))),
      h('div', { class: 'id-panel' }, panel()),
      T.gap ? T.gap.el : null);
  }
  // after a commit or an undo: everything read again (the timeline follows the viewer's new data)
  T.refresh = () => { loadReps(); if (T.gap) loadGap(T.gap); };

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
    return h('div', { class: 'tl-time' }, h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }), axis),
      h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }, t('tools.id.tracks_hint')), bars));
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
      out.append(h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ ready: v.ready, commitText: v.commitText,
        onCommit: async () => {
          const reply = await commit({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay });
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
  function drawGap(gap) {
    const P = person();
    const data = gap.data;
    fill(gap.el,
      h('div', { class: 'gap-head' }, h('h3', {}, t('tools.gap.title', { from: clock(gap.t0), to: clock(gap.t1) })),
        h('span', { class: 'muted small-text' }, t('tools.gap.how', { name: nameOf(P), count: data.total })),
        h('button', { type: 'button', class: 'linkish', onclick: () => { T.gap = null; paint(); } }, t('crop.close'))),
      data.candidates.length ? h('div', { class: 'frag-list' }, data.candidates.map((f) => fragmentCard(f, {
        reasons: true,
        actions: (card) => [
          h('button', { type: 'button', class: 'button small primary', onclick: () => joinFragment(f, card) }, t('tools.gap.is', { name: nameOf(P) })),
          h('button', { type: 'button', class: 'button small', onclick: () => notSame(f, card) }, t('tools.gap.not_same')),
        ],
      }))) : h('p', { class: 'muted' }, t('tools.gap.none')));
  }
  function fragSeen(card) { return [...card.querySelectorAll('.img-cell[data-det]:not([data-look])')].map((c) => Number(c.dataset.det)); }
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
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, previewButtons({ ready: v.ready, commitText: v.commitText,
        onCommit: async () => {
          const reply = await commit({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay });
          if (reply.answer && T.gap && T.gap.data) { T.gap.data.candidates = T.gap.data.candidates.filter((x) => x.identity !== f.identity); o.onMerged && o.onMerged(reply, null); }
        },
        onCancel: () => fill(slot) })));
    }
    draw();
  }
  async function notSame(f, card) {
    const body = { level: 'identity', action: 'apart', targets: [f.identity], seen: fragSeen(card).slice(0, 8),
      other: { identity: person().id, tracklets: null, seen: T.reps.slice(0, 3) } };
    const reply = await commit({ ...body, accept: false });
    if (reply.answer && T.gap) { T.gap.data.candidates = T.gap.data.candidates.filter((x) => x.identity !== f.identity); drawGap(T.gap); }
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
  return T;
}

// A fragment (a small identity) as a card: one image per tracklet, its time and size, the reasons it is listed; "Open"
// unfolds it in place into the viewer (GET edit/person/{id}). opts: {selectable, selected, onToggle, actions(card),
// reasons}.
export function fragmentCard(f, opts = {}) {
  const card = h('div', { class: `frag-card${opts.selected ? ' on' : ''}`, 'data-identity': String(f.identity) });
  let V = null;
  const slot = () => card.querySelector('.frag-open');
  // unfolded in place into the viewer with its edit bar; also how "Someone else" on one of its images opens it
  async function unfold() {
    if (slot() && V) return V;
    open.textContent = t('tools.frag.close');
    const box = slot() || card.appendChild(h('div', { class: 'frag-open', onclick: (e) => e.stopPropagation() }, h('p', { class: 'muted' }, t('app.loading'))));
    let data;
    try { data = await get(`/edit/person/${f.identity}?per=6`, { quiet: true }); } catch (_) { fill(box, h('p', { class: 'error' }, t('person.gone'))); return null; }
    V = viewerWithBar(data, { onCommitted: opts.onCommitted });
    fill(box, V.el);
    return V;
  }
  const open = h('button', { type: 'button', class: 'linkish', onclick: async (e) => {
    e.stopPropagation();
    if (slot()) { slot().remove(); V = null; open.textContent = t('tools.frag.open'); return; }
    await unfold();
  } }, t('tools.frag.open'));
  host(card, { identity: f.identity, viewer: () => (slot() ? V : null), unfold });
  const check = opts.selectable ? h('input', { type: 'checkbox', checked: Boolean(opts.selected), 'aria-label': t('tools.frag.select', { name: nameOf(f) }),
    onclick: (e) => e.stopPropagation(), onchange: (e) => opts.onToggle && opts.onToggle(f, e.target.checked) }) : null;
  card.append(...[
    h('div', { class: 'frag-head' }, check,
      h('strong', {}, nameOf(f)),
      h('span', { class: 'muted small-text' }, `${span(f.t0, f.t1)} · ${count('dets', f.n)} · ${f.cameras.join(', ')}`),
      f.n_tracklets > 1 ? h('span', { class: 'muted small-text' }, count('tracklets', f.n_tracklets)) : null,
      open),
    h('div', { class: 'frag-crops' }, f.tracklets.map((x) => (x.det !== null ? imageCell(x.det, 'small', { row: x.id }) : null)),
      f.all_shown ? null : h('span', { class: 'muted small-text' }, t('tools.frag.more_tracklets', { count: f.n_tracklets - f.tracklets.length }))),
    opts.reasons && f.reasons ? h('p', { class: 'frag-why' }, f.reasons.map((r) => say(r)).join(' · ')) : null,
    opts.actions ? h('div', { class: 'frag-actions' }, opts.actions(card)) : null].filter(Boolean));
  if (opts.selectable) card.addEventListener('click', () => { check.checked = !check.checked; opts.onToggle && opts.onToggle(f, check.checked); });
  return card;
}

// The tracklet tool of the mock-up (round 2): a person as TRACKS -> CAMERA LANES -> tracklets.
// * every track and every camera lane folds with a small arrow; a folded lane is ONE filmstrip sampled across all the
//   camera's tracklets (ticks at tracklet boundaries, thin breaks at gaps) with a count; selection survives folding and
//   a folded part says how many of its tracklets are selected;
// * what is unfolded on first paint follows a budget of about 60 images; long lists come in chunks; very short
//   tracklets (under one second) are coalesced; "Look at these first" lists the tracklets that agree least;
// * the dock under the selection: Not this person (1, then "Where does it go?"), Not a person (2), Split... (3), and in
//   a prompt Not sure (4); the preview line before anything is committed; the result line with Undo.
import {
  h, T, N, t, ctx, path, get, serverPreview, mmss, span, kbd, fill, sum, personName, when, hash, cell, thumb, thumbsOf,
  chooser, chainView, splitView, remember, undo,
} from './core.js';

const LANE_K = 6;        // images in a folded lane's filmstrip
const BUDGET = 60;       // images on first paint (whole page)
const CHUNK = 8;         // tracklet rows shown at once in an unfolded lane
const SHORT = 10;        // detections: under one second at 10 Hz
const FLAG = 0.12;       // FAKE agreement score below which a tracklet is flagged

export function trackClass(k) { return `sw-${((k ?? 0) % 6 + 6) % 6}`; }

export function createViewer(person, opts = {}) {
  const V = {
    person, opts,
    sel: new Set(), anchor: null, focus: null,
    open: new Set(), openCam: new Set(), shown: new Map(), shortOpen: new Set(),
    pending: null, result: null, more: new Set(), look: null, flaggedAll: false,
    el: h('section', { class: 'tl-tool', 'aria-label': T('tl.title') }),
  };
  const rowsIn = () => person.rows.filter((r) => r.status === 'in');
  const byId = (id) => person.rows.find((r) => r.id === id);
  V.rowsIn = rowsIn;
  V.byId = byId;

  function tracks() {
    const m = new Map();
    for (const r of rowsIn()) {
      const k = r.track ?? 0;
      if (!m.has(k)) m.set(k, { k, t0: r.t0, t1: r.t1, rows: [], cams: new Map() });
      const tr = m.get(k);
      tr.t0 = Math.min(tr.t0, r.t0); tr.t1 = Math.max(tr.t1, r.t1); tr.rows.push(r);
      if (!tr.cams.has(r.camera)) tr.cams.set(r.camera, []);
      tr.cams.get(r.camera).push(r);
    }
    for (const tr of m.values()) for (const list of tr.cams.values()) list.sort((a, b) => a.t0 - b.t0);
    return [...m.values()].sort((a, b) => a.k - b.k);
  }
  V.tracks = tracks;

  // what is open on first paint: tracks in order while about BUDGET images allow (a folded track costs 2)
  function initialFolding(budget = BUDGET - (opts.reserved || 12)) {
    const list = tracks();
    let used = 2 * list.length;
    V.open.clear();
    for (const tr of list) {
      const cost = tr.cams.size * LANE_K - 2;
      if (used + cost > budget && V.open.size) break;
      V.open.add(tr.k);
      used += cost;
    }
  }
  if (opts.openTracks) for (const k of opts.openTracks) V.open.add(k); else initialFolding();

  // ---------------------------------------------------------------- rendering
  // FAKE: at most ~8 % of a person's tracklets are flagged, the lowest scores first
  function score(r) { return r.score ?? hash(`agree${r.id}`); }
  let flagCut = null;
  function isFlagged(r) {
    if (flagCut === null) {
      const longs = rowsIn().filter((x) => x.n >= SHORT).map(score).sort((a, b) => a - b);
      const k = Math.max(1, Math.ceil(longs.length * 0.08));
      flagCut = Math.min(FLAG, longs[k - 1] ?? 0);
    }
    return r.n >= SHORT && score(r) <= flagCut;
  }
  function flagged() {
    // FAKE: how little a tracklet agrees with the rest of its person (real: the attach / appearance agreement)
    const all = rowsIn();
    const list = all.filter((r) => isFlagged(r)).sort((a, b) => score(a) - score(b));
    return list;
  }
  function render() {
    const y = scrollY;
    const all = rowsIn();
    const list = h('div', { class: 'tl-list', id: opts.listId || 'tl-list' });
    const fl = opts.lookFirst === false ? [] : flagged();
    for (const tr of tracks()) list.append(trackSection(tr));
    for (const r of person.rows.filter((x) => x.status === 'gone' && x.goneNote && !x.noteShown)) { /* shown in place by trackSection */ }
    const head = opts.compact ? null : h('div', { class: 'tl-toolbar' },
      h('h2', {}, T('tl.title'), ' ', h('span', { class: 'muted' }, `(${all.length})`)),
      h('span', { class: 'muted small-text' }, T('tl.hint')),
      h('span', { class: 'fold-all' },
        h('button', { type: 'button', class: 'linkish', onclick: () => { for (const tr of tracks()) V.open.add(tr.k); render(); } }, T('tl.open_all')), ' · ',
        h('button', { type: 'button', class: 'linkish', onclick: () => { V.open.clear(); V.openCam.clear(); render(); } }, T('tl.fold_all'))));
    fill(V.el, head, fl.length ? lookFirst(fl) : null, list);
    updateSelection();
    renderDock();
    if (!opts.noScrollRestore) scrollTo(0, y);
  }
  V.render = render;

  function lookFirst(fl) {
    const shown = V.flaggedAll ? fl : fl.slice(0, 4);
    return h('div', { class: 'look-first' },
      h('strong', {}, '⚑ ', T('tl.look_first', { count: fl.length })),
      h('div', { class: 'lf-items' }, shown.map((r) => h('button', { type: 'button', class: 'lf-item', onclick: () => reveal(r.id, true) },
        thumb(r.samples[Math.floor(r.samples.length / 2)]), h('span', {}, h('strong', {}, r.camera), h('small', {}, `${span(r.t0, r.t1)} · ${N('dets', r.n)}`),
          h('small', { class: 'ch-why' }, T('tl.flag_why', { name: personName(person) })))))),
      fl.length > 4 ? h('button', { type: 'button', class: 'linkish', onclick: () => { V.flaggedAll = !V.flaggedAll; render(); } }, V.flaggedAll ? T('tl.less') : T('tl.show_all_flagged', { count: fl.length })) : null);
  }
  // open the track and lane of a tracklet, select it, focus it
  function reveal(id, select = false) {
    const r = byId(id);
    if (!r) return;
    V.open.add(r.track);
    V.openCam.add(`${r.track}/${r.camera}`);
    const lane = rowsIn().filter((x) => x.track === r.track && x.camera === r.camera);
    const at = lane.indexOf(r);
    const key = `${r.track}/${r.camera}`;
    if (at >= (V.shown.get(key) || CHUNK)) V.shown.set(key, at + 1);
    if (r.n < SHORT) V.shortOpen.add(key);
    if (select) { V.sel = new Set([id]); V.anchor = id; }
    V.focus = id;
    render();
    const node = V.el.querySelector(`.tl-row[data-row="${id}"]`);
    node?.scrollIntoView({ block: 'center' });
    node?.focus({ preventScroll: true });
  }
  V.reveal = reveal;

  function selCount(ids) { return ids.filter((x) => V.sel.has(x)).length; }
  function selBadge(ids) {
    const n = selCount(ids);
    return h('span', { class: `sel-badge${n ? '' : ' hidden'}`, 'data-ids': ids.join(',') }, n ? T('tl.n_selected', { count: n }) : '');
  }
  function trackSection(tr) {
    const ids = tr.rows.map((r) => r.id);
    const open = V.open.has(tr.k);
    const sec = h('div', { class: `track-sec${open ? ' open' : ''}`, 'data-track': String(tr.k) });
    const box = h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': T('tl.select_track') });
    const head = h('div', { class: 'track-head', 'data-track': String(tr.k), 'data-ids': ids.join(','), onclick: (e) => selectMany(ids, e.shiftKey || e.ctrlKey || e.metaKey) },
      h('button', { type: 'button', class: 'fold', 'aria-expanded': String(open), title: open ? T('tl.fold') : T('tl.unfold'),
        onclick: (e) => { e.stopPropagation(); if (open) V.open.delete(tr.k); else V.open.add(tr.k); render(); } }, open ? '▾' : '▸'),
      box, h('span', { class: `sw ${trackClass(tr.k)}` }), h('strong', {}, T('id.track', { k: tr.k })),
      h('span', { class: 'muted' }, `${span(tr.t0, tr.t1)} · ${N('cameras', tr.cams.size)} · ${N('tracklets', tr.rows.length)} · ${N('dets', sum(tr.rows, (r) => r.n))}`),
      open ? null : h('span', { class: 'head-thumbs' }, pick(tr.rows, 2).map((d) => thumb(d, 'thumb-img tiny'))),
      selBadge(ids));
    sec.append(head);
    if (open) for (const [camera, list] of [...tr.cams.entries()].sort()) sec.append(...laneBlock(tr, camera, list));
    // what left this track in this tab (a short line in place)
    const gone = person.rows.filter((r) => r.status === 'gone' && r.track === tr.k && r.goneNote);
    const notes = [...new Set(gone.map((r) => r.goneNote))];
    for (const note of notes) sec.append(h('div', { class: 'result-gone' }, note));
    if (V.result && V.result.track === tr.k) sec.append(resultLine());
    return sec;
  }
  function pick(rows, k) {
    const pool = rows.flatMap((r) => r.samples);
    if (pool.length <= k) return pool;
    return Array.from({ length: k }, (_, i) => pool[Math.floor(((i + 0.5) * pool.length) / k)]);
  }
  // one camera of one track: the LANE (folded: one filmstrip; unfolded: its tracklets)
  function laneBlock(tr, camera, list) {
    const key = `${tr.k}/${camera}`;
    const open = V.openCam.has(key);
    const ids = list.map((r) => r.id);
    const box = h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': T('tl.select_lane', { camera }) });
    const flags = list.filter(isFlagged).length;
    const lane = h('div', { class: `lane-row${open ? ' open' : ''}`, 'data-lane': key, 'data-ids': ids.join(','), tabindex: '-1',
      onclick: (e) => selectMany(ids, e.shiftKey || e.ctrlKey || e.metaKey) },
    h('button', { type: 'button', class: 'fold', 'aria-expanded': String(open), title: open ? T('tl.fold') : T('tl.unfold_lane'),
      onclick: (e) => { e.stopPropagation(); if (open) V.openCam.delete(key); else V.openCam.add(key); render(); } }, open ? '▾' : '▸'),
    box,
    h('div', { class: 'tl-meta' }, h('span', { class: 'cam' }, camera), h('span', {}, span(list[0].t0, list[list.length - 1].t1)),
      h('span', { class: 'muted' }, `${N('tracklets', list.length)} · ${N('dets', sum(list, (r) => r.n))}`),
      flags ? h('span', { class: 'flag-chip' }, '⚑ ', T('tl.flags', { count: flags })) : null, selBadge(ids)),
    open ? laneBar(tr, list) : h('div', { class: 'lane-strip' }, filmstrip(list), laneBar(tr, list)));
    const out = [lane];
    if (open) out.push(...laneRows(key, list));
    if (V.look && V.look.key === key) out.push(V.look.el);
    return out;
  }
  // the filmstrip: LANE_K images sampled across all the lane's tracklets in time order; a tick where a tracklet ends
  // (a number when several end between two images), a thin break where the camera lost the person for a while
  function filmstrip(list) {
    const pool = [];
    for (const r of list) r.samples.forEach((d, j) => pool.push({ det: d, row: r.id, t: r.sampleT ? r.sampleT[j] : r.t0 + ((r.t1 - r.t0) * (j + 0.5)) / r.samples.length }));
    const k = Math.min(LANE_K, pool.length);
    const picks = Array.from({ length: k }, (_, i) => pool[Math.floor(((i + 0.5) * pool.length) / k)]);
    const strip = h('div', { class: 'filmstrip' });
    picks.forEach((p, i) => {
      if (i) {
        const prev = picks[i - 1];
        const a = list.findIndex((r) => r.id === prev.row);
        const b = list.findIndex((r) => r.id === p.row);
        if (b > a) {
          let gap = false;
          for (let j = a; j < b; j += 1) if (list[j + 1].t0 - list[j].t1 > 20) gap = true;
          strip.append(h('span', { class: `fs-tick${gap ? ' gap' : ''}`, title: gap ? T('tl.tick_gap') : T('tl.tick') }, b - a > 1 ? `${b - a}` : ''));
        }
      }
      strip.append(cell(p.det, 'small', { row: p.row }));
    });
    return strip;
  }
  // a thin bar over the track's time: the stored tracklets as segments (alternating shade = boundaries), gaps empty
  function laneBar(tr, list) {
    const bar = h('div', { class: 'lane-bar', 'aria-hidden': 'true' });
    const w = Math.max(1, tr.t1 - tr.t0);
    list.forEach((r, i) => {
      const seg = h('span', { class: `lb-seg ${i % 2 ? 'odd' : ''}${V.sel.has(r.id) ? ' on' : ''}`, 'data-row': String(r.id) });
      seg.style.left = `${(100 * (r.t0 - tr.t0)) / w}%`;
      seg.style.width = `${Math.max(0.3, (100 * (r.t1 - r.t0 + 1)) / w)}%`;
      bar.append(seg);
    });
    return bar;
  }
  // an unfolded lane: its tracklets in time order, in chunks; very short ones coalesced into one row
  function laneRows(key, list) {
    const longs = list.filter((r) => r.n >= SHORT);
    const shorts = list.filter((r) => r.n < SHORT);
    const out = [];
    const limit = V.shown.get(key) || CHUNK;
    const flaggedFirst = [...longs].sort((a, b) => a.t0 - b.t0);
    for (const r of flaggedFirst.slice(0, limit)) {
      out.push(trackletRow(r));
      if (V.look && V.look.row === r.id) out.push(V.look.el);
    }
    if (longs.length > limit) {
      out.push(h('div', { class: 'more-rows' }, h('button', { type: 'button', class: 'linkish', onclick: () => { V.shown.set(key, limit + CHUNK * 3); render(); } },
        T('tl.more_rows', { count: Math.min(CHUNK * 3, longs.length - limit), left: longs.length - limit }))));
    }
    if (shorts.length) {
      const sids = shorts.map((r) => r.id);
      const open = V.shortOpen.has(key);
      const fold = h('div', { class: 'tl-short', 'data-ids': sids.join(','), onclick: (e) => selectMany(sids, true || e) },
        h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': T('tl.short', { count: shorts.length }) }),
        h('span', {}, T('tl.short', { count: shorts.length }), ` · ${N('dets', sum(shorts, (r) => r.n))}`),
        h('span', { class: 'crops' }, pick(shorts, 3).map((d) => thumb(d, 'thumb-img tiny'))),
        selBadge(sids),
        h('button', { type: 'button', class: 'linkish', onclick: (e) => { e.stopPropagation(); if (open) V.shortOpen.delete(key); else V.shortOpen.add(key); render(); } },
          open ? T('tl.hide') : T('tl.show')));
      out.push(fold);
      if (open) {
        const lim = V.shown.get(`${key}/short`) || CHUNK;
        for (const r of shorts.slice(0, lim)) out.push(trackletRow(r, true));
        if (shorts.length > lim) out.push(h('div', { class: 'more-rows' }, h('button', { type: 'button', class: 'linkish', onclick: () => { V.shown.set(`${key}/short`, lim + CHUNK * 4); render(); } },
          T('tl.more_rows', { count: Math.min(CHUNK * 4, shorts.length - lim), left: shorts.length - lim }))));
      }
    }
    return out;
  }
  function trackletRow(r, small = false) {
    const flaggedRow = isFlagged(r);
    const node = h('div', { class: `tl-row${small ? ' small' : ''}`, role: 'checkbox', tabindex: V.focus === r.id ? '0' : '-1', 'data-row': String(r.id), 'aria-checked': 'false',
      'aria-label': `${r.camera} ${span(r.t0, r.t1)}, ${N('dets', r.n)}` },
    h('input', { type: 'checkbox', tabindex: '-1', 'aria-hidden': 'true' }),
    h('div', { class: 'tl-meta' }, h('span', {}, span(r.t0, r.t1)), h('span', { class: 'muted' }, N('dets', r.n)),
      flaggedRow ? h('span', { class: 'flag-chip' }, '⚑ ', T('tl.flag_short')) : null,
      r.one ? h('span', { class: 'tl-badge' }, '✓ ', T('tl.one_person')) : null,
      h('span', { class: 'row-tools' },
        h('button', { type: 'button', class: 'linkish', title: 'T', onclick: (e) => { e.stopPropagation(); toggleLook(r); } }, T('tl.over_time')),
        h('button', { type: 'button', class: 'linkish', title: 'I', onclick: (e) => { e.stopPropagation(); toggleMore(r.id); } }, V.more.has(r.id) ? T('tl.less') : T('tl.more')))),
    h('div', { class: 'tl-crops' }, r.samples.slice(0, small ? 3 : 6).map((d) => cell(d, small ? 'small' : 'thumb', { row: r.id }))),
    V.more.has(r.id) ? rowMore(r) : null);
    node.addEventListener('click', (e) => clickRow(r.id, e));
    node.addEventListener('focusin', () => { V.focus = r.id; });
    return node;
  }
  function rowMore(r) {
    const box = h('div', { class: 'fold-more' }, h('p', { class: 'muted' }, T('mock.loading')));
    if (!person.stress && r.id === r.tl) {
      Promise.all([get(`${path('/edit/reasons')}?tracklet=${r.tl}`).catch(() => null), get(`${path('/edit/about')}?tracklets=${r.tl}`).catch(() => null)]).then(([reasons, about]) => {
        const st = about ? about.statements : [];
        fill(box,
          h('h4', {}, T('tl.earlier')),
          st.length ? h('ul', {}, st.slice(0, 5).map((s) => h('li', {}, h('strong', {}, s.author), ` · ${when(s.ts)} · `, s.said ? t(s.said.code, s.said.values) : s.kind))) : h('p', { class: 'muted' }, T('tl.none')),
          h('h4', {}, T('tl.reasons')),
          reasons && reasons.machine.length ? h('ul', {}, reasons.machine.slice(0, 5).map((m) => h('li', {}, t(m.sentence.code, m.sentence.values)))) : h('p', { class: 'muted' }, T('tl.none')),
          reasons && reasons.people ? h('p', {}, t(reasons.people.code, reasons.people.values)) : null,
          h('h4', {}, T('id.ids')), h('p', { class: 'muted' }, `tracklet ${r.tl}`));
      });
    } else {
      // FAKE: generated tracklets have no statements or reasons on the server
      setTimeout(() => fill(box, h('h4', {}, T('tl.reasons')), h('p', {}, T('tl.reason_fake', { camera: 'golden-3', time: mmss(r.t0 + 4), dist: '0.14' })),
        h('h4', {}, T('id.ids')), h('p', { class: 'muted' }, `tracklet ${r.id} (generated)`)), 0);
    }
    return box;
  }
  function toggleMore(id) { if (V.more.has(id)) V.more.delete(id); else V.more.add(id); render(); focusRow(id); }
  function toggleLook(r) {
    if (V.look && V.look.row === r.id) { V.look = null; render(); focusRow(r.id); return; }
    const el = splitView({ rows: [r], person, mode: 'look' });
    el.append(h('button', { type: 'button', class: 'button small', onclick: () => toggleLook(r) }, T('sp.close'), kbd('T')));
    V.look = { row: r.id, el };
    render();
  }
  V.toggleLook = (id) => { const r = byId(id); if (r) toggleLook(r); };
  V.toggleMore = toggleMore;

  // ---------------------------------------------------------------- selection
  function visibleOrder() {
    return [...V.el.querySelectorAll('.tl-row, .lane-row:not(.open), .tl-short')].flatMap((n) => (n.dataset.ids ? n.dataset.ids.split(',').map(Number) : [Number(n.dataset.row)]));
  }
  function clickRow(id, e) {
    if (e.shiftKey && V.anchor !== null) {
      const order = visibleOrder();
      const a = order.indexOf(V.anchor);
      const b = order.indexOf(id);
      if (a >= 0 && b >= 0) for (const x of order.slice(Math.min(a, b), Math.max(a, b) + 1)) V.sel.add(x);
    } else if (V.sel.has(id)) V.sel.delete(id); else V.sel.add(id);
    V.anchor = id; V.focus = id;
    changed();
  }
  function selectMany(ids, add) {
    const all = ids.length > 0 && ids.every((x) => V.sel.has(x));
    if (add) { for (const x of ids) if (all) V.sel.delete(x); else V.sel.add(x); }
    else V.sel = all && V.sel.size === ids.length ? new Set() : new Set(ids);
    V.anchor = ids[ids.length - 1] ?? null;
    changed();
  }
  V.selectMany = selectMany;
  V.selectAll = () => { const ids = rowsIn().map((r) => r.id); V.sel = ids.every((x) => V.sel.has(x)) ? new Set() : new Set(ids); changed(); };
  function changed() {
    if (V.pending && V.pending.split && ![...V.pending.split.rows].every((r) => V.sel.has(r.id))) V.pending.split = null;
    if (V.pending && V.pending.chain) V.pending.chain = null;
    if (!V.sel.size) V.pending = null;
    if (V.pending) V.pending.server = undefined;
    updateSelection();
    renderDock();
    opts.onSelection && opts.onSelection(V);
  }
  V.changed = changed;
  function updateSelection() {
    for (const node of V.el.querySelectorAll('.tl-row')) {
      const on = V.sel.has(Number(node.dataset.row));
      node.classList.toggle('on', on);
      node.setAttribute('aria-checked', String(on));
      node.querySelector('input').checked = on;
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
      b.textContent = n ? T('tl.n_selected', { count: n }) : '';
      b.classList.toggle('hidden', !n);
    }
    for (const s of V.el.querySelectorAll('.lb-seg')) s.classList.toggle('on', V.sel.has(Number(s.dataset.row)));
    opts.onSelectionPaint && opts.onSelectionPaint(V);
  }
  V.updateSelection = updateSelection;
  function focusRow(id) {
    const node = V.el.querySelector(`.tl-row[data-row="${id}"]`);
    if (!node) return;
    V.focus = id;
    updateSelection();
    node.focus();
    node.scrollIntoView({ block: 'nearest' });
  }
  V.focusRow = focusRow;
  V.clear = () => { V.sel.clear(); V.pending = null; updateSelection(); renderDock(); };

  // ---------------------------------------------------------------- the dock
  const ACTIONS = () => [['not_this', 'act.not_this'], ['not_person', 'act.not_person'], ['split', 'act.split'], ...(opts.prompt ? [['not_sure', 'act.not_sure']] : [])];
  V.actions = ACTIONS;
  let dock = null;
  function selRows() { return person.rows.filter((r) => V.sel.has(r.id) && r.status === 'in'); }
  V.selRows = selRows;
  function renderDock() {
    dock?.remove();
    dock = null;
    const rows = selRows();
    if (!rows.length || opts.actions === false) return;
    const p = V.pending;
    const summary = T('sel.summary', { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', sum(rows, (r) => r.n)) });
    dock = h('div', { class: 'dock', role: 'region', 'aria-label': summary },
      h('div', { class: 'dock-top' },
        h('span', { class: 'sel-text' }, summary),
        h('button', { type: 'button', class: 'linkish clear-sel', title: T('sel.clear'), 'aria-label': T('sel.clear'), onclick: V.clear }, '✕', kbd('Esc')),
        h('div', { class: 'acts', role: 'toolbar' }, ACTIONS().map(([a, label], k) => h('button', { type: 'button', class: 'button', 'aria-pressed': String(p ? p.action === a : false),
          onclick: () => choose(a) }, kbd(String(k + 1)), T(label))))));
    if (p) dock.append(pendingBody(p, rows));
    // right under the last selected thing on screen (a row, a folded lane, a folded track)
    const nodes = [...V.el.querySelectorAll('.tl-row, .lane-row, .track-head, .tl-short')].filter((n) => {
      if (n.classList.contains('tl-row')) return V.sel.has(Number(n.dataset.row));
      if (n.classList.contains('lane-row') && n.classList.contains('open')) return false;
      if (n.classList.contains('track-head') && n.closest('.track-sec').classList.contains('open')) return false;
      return n.dataset.ids.split(',').some((x) => V.sel.has(Number(x)));
    });
    let anchor = nodes[nodes.length - 1];
    if (anchor && anchor.nextElementSibling && anchor.nextElementSibling.classList.contains('strip-panel')) anchor = anchor.nextElementSibling;
    if (anchor) anchor.after(dock); else V.el.append(dock);
    dock.classList.toggle('tall', Boolean(p && (p.action === 'split' || p.action === 'not_this')));
  }
  V.renderDock = renderDock;

  function choose(action) {
    if (!V.sel.size) return;
    V.pending = { action, target: null, groups: null, split: null, chain: null, server: undefined };
    renderDock();
    const f = dock && (dock.querySelector('.ch-search') || dock.querySelector('.pv-commit:not([disabled])') || dock.querySelector('.which button') || dock.querySelector('.strip-panel .button'));
    f?.focus({ preventScroll: true });
    dock?.scrollIntoView({ block: 'nearest' });
  }
  V.choose = choose;
  function cancel() { V.pending = null; renderDock(); if (V.focus !== null) focusRow(V.focus); }
  V.cancel = cancel;

  // groups that leave together (FAKE: by track; the server groups by the links among them)
  function groupsOf(rows) {
    const m = new Map();
    for (const r of rows) { if (!m.has(r.track)) m.set(r.track, []); m.get(r.track).push(r); }
    return [...m.entries()].map(([k, list]) => ({ k, rows: list, t0: Math.min(...list.map((r) => r.t0)), t1: Math.max(...list.map((r) => r.t1)), camera: list[0].camera, target: null }));
  }

  function pendingBody(p, rows) {
    const wrap = h('div', { class: 'pending' });
    if (p.action === 'split') { wrap.append(splitBody(p, rows)); return wrap; }
    const pv = h('div', { class: 'pv-slot' });
    wrap.append(pv);
    if (p.action === 'not_this') {
      if (!p.groups) p.groups = groupsOf(rows);
      if (p.groups.length === 1) {
        const g = p.groups[0];
        // once answered, the chooser folds to one line (the answer, and "change")
        if (g.target && !g.open) wrap.append(h('div', { class: 'groups' }, groupLine(p, g, 0)));
        else wrap.append(opts.chooserFor(g, `${T('ch.where')}`, (c) => { g.target = c; g.open = false; p.server = undefined; renderDock(); dock?.querySelector('.pv-commit')?.focus(); }, cancel, g.target));
      } else {
        wrap.append(h('div', { class: 'groups' }, h('p', { class: 'muted small-text' }, T('grp.several', { count: p.groups.length })),
          p.groups.map((g, gi) => groupLine(p, g, gi))));
      }
    }
    fillPreview(pv, p, rows);
    return wrap;
  }
  // several groups: one compact line each - the top suggestion pre-chosen, "change" opens the chooser in place
  function groupLine(p, g, gi) {
    const sugg = opts.suggestFor(g);
    if (!g.target && sugg) g.target = sugg;
    const line = h('div', { class: `group-line${g.open ? ' open' : ''}` },
      h('span', { class: `sw ${trackClass(g.k)}` }), h('strong', {}, T('id.track', { k: g.k })),
      h('span', { class: 'muted' }, `${N('tracklets', g.rows.length)} · ${span(g.t0, g.t1)}`),
      h('span', { class: 'arrow' }, '→'),
      g.target && g.target.thumbs ? h('span', { class: 'ch-thumbs' }, thumbsOf(g.target, 2).map((d) => thumb(d, 'thumb-img tiny'))) : null,
      h('strong', {}, personName(g.target) || T('ch.unknown')),
      g.target === sugg && sugg ? h('small', { class: 'muted' }, ` · ${T('pv.suggested')}`) : null,
      h('button', { type: 'button', class: 'linkish', onclick: () => { g.open = !g.open; renderDock(); } }, g.open ? T('pv.cancel') : T('grp.change')));
    if (!g.open) return line;
    return h('div', {}, line, opts.chooserFor(g, T('grp.where_k', { k: g.k }), (c) => { g.target = c; g.open = false; p.server = undefined; renderDock(); }, () => { g.open = false; renderDock(); }, g.target));
  }

  async function fillPreview(pv, p, rows) {
    const dets = sum(rows, (r) => r.n);
    const name = personName(person);
    const v = { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', dets), name };
    let what;
    let ready = true;
    const groups = p.groups || [];
    if (p.action === 'not_this') {
      if (groups.length === 1) {
        const g = groups[0].target;
        if (!g) { what = T('pv.not_this_open', v); ready = false; }
        else if (g.kind === 'new') what = T('pv.belongs_new', v);
        else if (g.kind === 'unknown') what = T('pv.not_this_unknown', v);
        else what = T('pv.belongs', { ...v, target: personName(g) });
      } else what = T('pv.not_this_groups', { ...v, groups: groups.length, assigned: groups.filter((g) => g.target && g.target.kind !== 'unknown').length });
    } else if (p.action === 'not_person') what = T('pv.not_person', v);
    else if (p.action === 'not_sure') what = T('pv.not_sure', v);
    const tracksN = new Set(rows.map((r) => r.track)).size;
    const camsN = new Set(rows.map((r) => r.camera)).size;
    const scale = rows.length > 12 ? h('p', { class: 'muted small-text' }, T('pv.scale', { tracks: N('tracks', tracksN), cameras: N('cameras', camsN) })) : null;
    const against = ready ? await againstBlock(p, rows) : null;
    if (against && against.dataset && against.dataset.sentence) what = against.dataset.sentence; // the server's own words
    const blocked = against && against.dataset && against.dataset.ready === '0';
    const commitText = against && against.dataset && against.dataset.commit ? against.dataset.commit : T('pv.commit');
    const commit = h('button', { type: 'button', class: `button pv-commit${against && against.dataset && against.dataset.alt === 'split' ? '' : ' primary'}`, disabled: !ready || blocked,
      onclick: () => commitPending(p, rows) }, !ready ? T('pv.choose_first') : blocked ? T('d.commit_blocked') : commitText, ready && !blocked ? kbd('Enter') : null);
    fill(pv, h('div', { class: 'preview', 'aria-live': 'polite' },
      h('p', { class: 'will' }, what, against && against.dataset && against.dataset.sentence ? h('span', { class: 'live-tag' }, T('pv.live')) : null), scale, against,
      h('div', { class: 'pv-buttons' },
        against && against.dataset && against.dataset.alt === 'split' ? h('button', { type: 'button', class: 'button primary', onclick: () => splitFirst(rows) }, T('c2.split'), kbd('3')) : null,
        commit, p.action !== 'not_this' ? h('button', { type: 'button', class: 'button', onclick: cancel }, T('pv.cancel'), kbd('Esc')) : null)));
  }
  function splitFirst(rows) {
    const longest = [...rows].sort((a, b) => b.n - a.n)[0];
    V.sel = new Set([longest.id]);
    V.pending = { action: 'split', split: null };
    updateSelection(); renderDock();
  }

  // what stands against it: the server's own preview (scenario "live"), or a simulated case of the 12.2 table
  async function againstBlock(p, rows) {
    if (p.action === 'not_sure') return null;
    const sc = ctx.stress === 'd' ? 'many' : ctx.stress === 'c' ? (['d', 'd2', 'd3'].includes(ctx.scenario) ? ctx.scenario : 'd') : ctx.scenario;
    if (sc === 'live') return liveAgainst(p, rows);
    return opts.fakeAgainst(sc, p, rows, () => renderDock());
  }
  async function liveAgainst(p, rows) {
    if (person.stress || rows.some((r) => r.id !== r.tl)) return h('p', { class: 'muted small-text' }, T('pv.live_unavailable'));
    if (p.server === undefined) {
      p.server = null;
      const body = opts.requestFor(p, rows);
      p.server = body ? await serverPreview(body) : null;
    }
    return opts.renderServer(p.server, p, rows, () => renderDock());
  }

  // split: one lane (or tracklet) -> the split view; a selection over several cameras asks which first
  function splitBody(p, rows) {
    const cams = [...new Set(rows.map((r) => `${r.track}/${r.camera}`))];
    if (!p.split && cams.length > 1) return whichFirst(p, rows);
    if (!p.split) p.split = { rows: rows.filter((r) => `${r.track}/${r.camera}` === cams[0]).sort((a, b) => a.t0 - b.t0) };
    return opts.splitFor(p.split, () => cancel(), (plan) => commitSplit(p, plan));
  }
  function whichFirst(p, rows) {
    const lanes = new Map();
    for (const r of rows) { const k = `${r.track}/${r.camera}`; if (!lanes.has(k)) lanes.set(k, []); lanes.get(k).push(r); }
    // FAKE for generated data; real data asks GET edit/split-suggest (the likeliest to change person first)
    const ranked = [...lanes.values()].sort((a, b) => sum(b, (r) => r.n) - sum(a, (r) => r.n));
    const box = h('div', { class: 'preview' }, h('p', {}, T('pv.split_which')),
      h('div', { class: 'which' }, ranked.slice(0, 6).map((list, k) => h('div', { class: `which-item${k === 0 ? ' sugg' : ''}` },
        h('div', { class: 'crops' }, pick(list, 3).map((d) => thumb(d, 'thumb-img tiny'))),
        h('div', { class: 'txt' }, h('strong', {}, list[0].camera), ` · ${T('id.track', { k: list[0].track })} · ${span(list[0].t0, list[list.length - 1].t1)} · ${N('tracklets', list.length)}`,
          k === 0 ? h('small', {}, T('pv.split_likely')) : null),
        h('button', { type: 'button', class: `button${k === 0 ? ' primary' : ''}`, onclick: () => { p.split = { rows: list.sort((a, b) => a.t0 - b.t0) }; renderDock(); } }, T('pv.this_one'), kbd(String(k + 1)))))),
      ranked.length > 6 ? h('p', { class: 'muted small-text' }, T('pv.which_more', { count: ranked.length - 6 })) : null);
    return box;
  }

  // ---------------------------------------------------------------- commit (this tab only)
  function commitPending(p, rows) {
    remember();
    const name = personName(person);
    const v = { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', sum(rows, (r) => r.n)), name };
    let text = '';
    if (p.action === 'not_this') {
      for (const g of p.groups) {
        const to = g.target || { kind: 'unknown' };
        for (const r of g.rows) { r.status = 'gone'; r.goneNote = `${T('id.track', { k: g.k })}: ${N('tracklets', g.rows.length)} → ${personName(to)}`; }
      }
      text = p.groups.length === 1 ? (p.groups[0].target.kind === 'unknown' ? T('res.not_this', v) : p.groups[0].target.kind === 'new' ? T('res.group_new', v) : T('res.belongs', { ...v, target: personName(p.groups[0].target) }))
        : T('res.groups', { ...v, groups: p.groups.length });
    } else if (p.action === 'not_person') {
      for (const r of rows) { r.status = 'gone'; r.goneNote = `${N('tracklets', rows.filter((x) => x.track === r.track).length)} → ${T('act.not_person')}`; }
      text = T('res.not_person', v);
    } else if (p.action === 'not_sure') text = T('res.not_sure');
    const extra = p.extraResult || '';
    finish([text, extra].filter(Boolean).join(' '), rows[0]);
  }
  function commitSplit(p, plan) {
    remember();
    const rows = p.split.rows;
    if (plan.none) {
      for (const r of rows) r.one = true;
      finish(T('res.one_person', { count: rows.length, tracklets: N('tracklets', rows.length) }), rows[0]);
      return;
    }
    // FAKE: the lane is cut at the marks; each part goes where its label says (a part that "stays" stays)
    const made = [];
    const marks = plan.marks;
    for (const [k, r] of rows.entries()) {
      const cuts = marks.filter((m) => m.k === k).map((m) => m.i).sort((a, b) => a - b);
      const bounds = [r.lo, ...cuts, r.hi + 1];
      for (let j = 0; j < bounds.length - 1; j += 1) {
        const lo = bounds[j];
        const hi = bounds[j + 1] - 1;
        if (hi < lo) continue;
        const frac0 = (lo - r.lo) / (r.hi - r.lo + 1);
        const frac1 = (hi + 1 - r.lo) / (r.hi - r.lo + 1);
        const t0 = Math.round(r.t0 + frac0 * (r.t1 - r.t0));
        const t1 = Math.round(r.t0 + frac1 * (r.t1 - r.t0));
        const before = (a, b) => a.k < b.k || (a.k === b.k && a.i <= b.i);
        const at = { k, i: lo };
        const part = plan.parts.find((x) => before(x.from, at) && (!x.to || !before(x.to, at))) || plan.parts[0];
        const choice = plan.labels[part.label].choice;
        const piece = { ...r, id: cuts.length ? 2e9 + Math.floor(Math.random() * 1e8) : r.id, lo, hi, t0, t1, n: hi - lo + 1,
          samples: r.samples.filter((_, si) => { const ts = r.t0 + ((r.t1 - r.t0) * (si + 0.5)) / r.samples.length; return ts >= t0 && ts <= t1; }) };
        if (!piece.samples.length) piece.samples = part.thumbs.slice(0, 2);
        if (choice.kind === 'stays') piece.status = 'in';
        else { piece.status = 'gone'; piece.goneNote = `${r.camera} ${T('sp.part', { k: part.j + 1 })} (${span(part.t0, part.t1)}) → ${personName(choice)}`; }
        made.push([r, piece]);
      }
    }
    for (const r of rows) {
      const at = person.rows.indexOf(r);
      person.rows.splice(at, 1, ...made.filter(([x]) => x === r).map(([, piece]) => piece));
    }
    finish(T('res.split', { camera: rows[0].camera, parts: plan.parts.length, marks: plan.marks.length }), rows[0]);
  }
  function finish(text, row) {
    V.result = { text, track: row ? row.track : null };
    V.pending = null;
    V.sel.clear();
    opts.onCommitted && opts.onCommitted(V);
    render();
  }
  V.finish = finish;
  function resultLine() {
    return h('div', { class: 'result', role: 'status' }, h('span', {}, '✓ ', V.result.text),
      h('button', { type: 'button', class: 'button', onclick: undo }, T('res.undo'), kbd('Z')));
  }

  render();
  return V;
}

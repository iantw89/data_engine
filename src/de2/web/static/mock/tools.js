// MOCK-UP (round 2) of the Person page composed of the three tools of docs/REDESIGN.md 12.5:
// /static/mock/tools.html?ds=<recording>&identity=<id>[&lang=es][&scenario=...][&stress=a|b|c|d|e|abab]
// Real data: GET edit/person/{id}, people, person/{id}/candidates, edit/about, edit/reasons, work/strip, work/step,
// crops; POST edit/preview (scenario "live": the server's own preview; it changes nothing). Every commit changes only
// this tab's fake state; Undo restores a snapshot.
import {
  h, T, N, ctx, path, get, serverPreview, startCommon, banner, mmss, span, kbd, fill, sum, personName, cell, thumb,
  chooser, remember, undo, setSomeoneElse, stressPerson, blocked,
} from './core.js';
import { createViewer, trackClass } from './viewer.js';
import { editHooks, rowsFromTracks } from './edit.js';

const identity = Number(ctx.params.get('identity'));
const S = { real: null, person: null, data: null, V: null, idPending: null, idResult: null, renaming: false, timing: {} };
window.__mock = S; // for the measurements (render time) in the report

// ------------------------------------------------------------------ status line (verdict results, anywhere)
function statusLine(text, box, undoable) {
  let line = document.getElementById('status-line');
  if (!line) { line = h('div', { id: 'status-line', class: 'status-line', role: 'status' }); document.body.append(line); }
  fill(line, h('span', {}, '✓ ', text), undoable ? h('button', { type: 'button', class: 'button', onclick: undo }, T('res.undo'), kbd('Z')) : null,
    h('button', { type: 'button', class: 'toast-close', 'aria-label': T('sel.clear'), onclick: () => line.remove() }, '×'));
}

// ------------------------------------------------------------------ the identity tool (header)
function identityTool() {
  const p = S.person;
  const V = S.V;
  const rows = p.rows.filter((r) => r.status === 'in');
  const t0 = Math.min(...rows.map((r) => r.t0));
  const t1 = Math.max(...rows.map((r) => r.t1));
  const cams = [...new Set(rows.map((r) => r.camera))];
  const actions = S.renaming ? renameRow() : h('div', { class: 'id-actions' },
    h('button', { type: 'button', class: 'button', onclick: startSame }, T('id.same_as'), kbd('J')),
    h('button', { type: 'button', class: 'button', onclick: startRename }, T('id.rename'), kbd('R')));
  const box = h('section', { class: 'id-tool', 'aria-label': personName(p) },
    h('div', { class: 'id-top' },
      h('div', { class: 'id-name' },
        h('h1', {}, personName(p), p.merged && p.merged.length ? h('span', { class: 'merged' }, '+ ', p.merged.map(personName).join(', ')) : null),
        h('div', { class: 'facts-line' }, h('span', {}, T('id.seen', { from: mmss(t0), to: mmss(t1) })), h('span', {}, N('cameras', cams.length)),
          h('span', {}, N('tracklets', rows.length)), h('span', {}, N('dets', sum(rows, (r) => r.n)))),
        actions, timeline()),
      h('div', { class: 'id-reps' }, (p.reps || []).slice(0, 5).map((d) => cell(d, 'small')))),
    h('div', { id: 'id-panel' }),
    S.idResult ? h('div', { class: 'result', role: 'status' }, h('span', {}, '✓ ', S.idResult), h('button', { type: 'button', class: 'button', onclick: undo }, T('res.undo'), kbd('Z'))) : null);
  return box;
}
// the tracks on the recording's time; a click opens that track and folds the others (Shift adds)
function timeline() {
  const V = S.V;
  const total = ctx.seconds * ctx.hz || 1;
  const axis = h('div', { class: 'tl-axis', 'aria-hidden': 'true' });
  const step = [30, 60, 120, 300, 600].find((s) => ctx.seconds / s <= 10) || 600;
  for (let s = 0; s <= ctx.seconds; s += step) { const x = h('span', {}, mmss(s * ctx.hz)); x.style.left = `${(100 * s) / ctx.seconds}%`; axis.append(x); }
  const bars = h('div', { class: 'tl-bars' });
  for (const tr of V.tracks()) {
    const bar = h('button', { type: 'button', class: `tl-bar ${trackClass(tr.k)}${V.open.has(tr.k) ? ' open' : ''}`, 'data-track': String(tr.k),
      title: T('id.track_title', { k: tr.k, from: mmss(tr.t0), to: mmss(tr.t1), tracklets: N('tracklets', tr.rows.length) }),
      onclick: (e) => {
        if (!(e.shiftKey || e.ctrlKey || e.metaKey)) { V.open.clear(); V.openCam.clear(); }
        V.open.add(tr.k);
        build();
        document.querySelector(`.track-sec[data-track="${tr.k}"]`)?.scrollIntoView({ block: 'start', behavior: 'smooth' });
      } }, String(tr.k));
    bar.style.left = `${(100 * Math.max(0, tr.t0)) / total}%`;
    bar.style.width = `${(100 * Math.max(1, tr.t1 - tr.t0 + 1)) / total}%`;
    bars.append(bar);
  }
  return h('div', { class: 'tl-time' }, h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }), axis),
    h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }, T('id.tracks_hint')), bars));
}

function startRename() { S.renaming = true; build(); document.getElementById('rename-input')?.focus(); }
function renameRow() {
  const input = h('input', { id: 'rename-input', type: 'text', value: S.person.label || '', maxlength: '60', 'aria-label': T('id.rename_label') });
  const save = () => {
    const label = input.value.trim() || null;
    S.renaming = false;
    if (label !== S.person.label) { remember(); S.person.label = label; S.idResult = T('res.rename', { label: label || personName({ id: S.person.id }) }); }
    build();
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); save(); }
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); S.renaming = false; build(); }
  });
  return h('div', { class: 'rename-row' }, h('label', { for: 'rename-input' }, T('id.rename_label')), input,
    h('button', { type: 'button', class: 'button primary', onclick: save }, T('id.rename_save'), kbd('Enter')),
    h('button', { type: 'button', class: 'button', onclick: () => { S.renaming = false; build(); } }, T('pv.cancel'), kbd('Esc')));
}

// "Same person as..." - the same chooser; then the preview (the server's, in scenario "live"); then Do it
function startSame() { S.V.clear(); S.idPending = { target: null, server: undefined }; drawIdPanel(); document.querySelector('#id-panel .ch-search')?.focus(); }
async function drawIdPanel() {
  const panel = document.getElementById('id-panel');
  if (!panel) return;
  const p = S.idPending;
  if (!p) { fill(panel); return; }
  const P = S.person;
  const about = { t0: Math.min(...P.rows.map((r) => r.t0)), t1: Math.max(...P.rows.map((r) => r.t1)), exclude: [P.id] };
  const ch = chooser({ title: T('id.pick_same', { name: personName(P) }), about, noNew: true, suggested: S.hooks.suggested(about).filter((x) => x.id !== P.id), pool: S.hooks.peoplePool(),
    picked: p.target, searchServer: S.hooks.searchServer,
    onPick: (c) => { if (c.kind === 'unknown') { S.idPending = null; drawIdPanel(); return; } p.target = c; p.server = undefined; drawIdPanel(); },
    onCancel: () => { S.idPending = null; drawIdPanel(); } });
  if (!p.target) { fill(panel, ch); return; }
  const what = T('pv.same_as', { name: personName(P), target: personName(p.target) });
  const pv = h('div', { class: 'preview' }, h('p', { class: 'will' }, what), h('p', { class: 'muted' }, T('mock.loading')));
  fill(panel, pv);
  let against;
  if (ctx.scenario === 'live' && !P.stress) {
    if (p.server === undefined) p.server = await serverPreview({ level: 'identity', action: 'same_as', targets: [P.id], seen: (P.reps || []).slice(0, 8),
      other: { identity: p.target.id, tracklets: null, seen: (p.target.thumbs || p.target.reps || []).map((d) => (typeof d === 'object' ? d.det : d)) } });
    against = S.hooks.renderServer(p.server, { action: 'same_as' }, P.rows.slice(0, 1), drawIdPanel);
  } else against = S.hooks.fakeAgainst(ctx.scenario === 'live' ? 'a' : ctx.scenario, { action: 'same_as', target: p.target }, P.rows.filter((r) => r.status === 'in').slice(0, 1), drawIdPanel);
  const blockedNow = against && against.dataset && against.dataset.ready === '0';
  const commit = h('button', { type: 'button', class: 'button primary pv-commit', disabled: blockedNow, onclick: () => {
    remember();
    P.merged = [...(P.merged || []), p.target];
    S.idResult = T('res.same_as', { name: personName(P), target: personName(p.target) });
    S.idPending = null;
    build();
  } }, (against && against.dataset && against.dataset.commit) || T('pv.commit'), kbd('Enter'));
  fill(panel, h('div', { class: 'preview' },
    h('p', { class: 'will' }, h('span', { class: 'ch-thumbs' }, (p.target.thumbs || p.target.reps || []).slice(0, 3).map((d) => thumb(typeof d === 'object' ? d.det : d, 'thumb-img tiny'))), ' ', what),
    against,
    h('div', { class: 'pv-buttons' }, commit,
      h('button', { type: 'button', class: 'button', onclick: () => { p.target = null; drawIdPanel(); } }, T('pv.change_person')),
      h('button', { type: 'button', class: 'button', onclick: () => { S.idPending = null; drawIdPanel(); } }, T('pv.cancel'), kbd('Esc')))));
  commit.focus({ preventScroll: true });
}

// ------------------------------------------------------------------ building
function snapshot() {
  return { rows: S.person.rows.map((r) => ({ ...r, samples: [...r.samples] })), label: S.person.label, merged: [...(S.person.merged || [])], verdicts: new Map(ctx.verdicts),
    result: S.V.result, idResult: S.idResult };
}
function restore(s) {
  S.person.rows = s.rows; S.person.label = s.label; S.person.merged = s.merged; ctx.verdicts = s.verdicts;
  S.V.person = S.person; S.V.result = s.result ? { ...s.result, text: T('res.undone') } : null; S.idResult = null;
  S.V.sel.clear(); S.V.pending = null;
  build();
}

function build(fresh = false) {
  banner();
  const main = document.getElementById('main');
  const t0 = performance.now();
  if (fresh || !S.V) makeViewer();
  const y = scrollY;
  fill(main, identityTool(), S.V.el);
  S.V.render();
  drawIdPanel();
  scrollTo(0, y);
  S.timing.build_ms = Math.round(performance.now() - t0);
  S.timing.crops = document.querySelectorAll('de-crop').length + document.querySelectorAll('img.thumb-img').length;
}
function makeViewer() {
  S.person = ctx.stress === 'a' || ctx.stress === 'd' ? stressPerson(S.real) : { ...S.real, rows: S.real.rows.map((r) => ({ ...r })) };
  S.hooks = editHooks(S.person, S.data);
  S.V = createViewer(S.person, { ...S.hooks, reserved: 12, onCommitted: () => {} });
  ctx.history = [];
}

async function stressSetup() {
  const V = S.V;
  if (ctx.stress === 'b') {
    // the chooser over 400 people: one tracklet, "Not this person" -> "Where does it go?"
    const r = V.rowsIn().sort((a, b) => b.n - a.n)[0];
    V.open = new Set([r.track]);
    V.reveal(r.id, true);
    V.choose('not_this');
  } else if (ctx.stress === 'c') {
    const r = V.rowsIn().sort((a, b) => b.n - a.n)[1];
    V.open = new Set([r.track]);
    V.reveal(r.id, true);
    V.choose('not_person');
  } else if (ctx.stress === 'd') {
    // 120 tracklets selected (two tracks' longer tracklets), Not a person; 7 earlier answers stand against it
    const ids = V.rowsIn().filter((r) => r.n >= 10).slice(0, 120).map((r) => r.id);
    V.sel = new Set(ids);
    V.choose('not_person');
  } else if (ctx.stress === 'e' || ctx.stress === 'abab') {
    // a split with 11 parts (or the A-B-A-B case): marks spread evenly over the longest tracklet
    const r = V.rowsIn().sort((a, b) => b.n - a.n)[0];
    const parts = ctx.stress === 'e' ? 11 : 4;
    let strip;
    try { strip = await get(`${path('/work/strip')}?tracklet=${r.tl}&lo=${r.lo}&hi=${r.hi}&n=${parts + 1}`); } catch (_) { return; }
    const marks = strip.dets.slice(1, parts).map((d) => ({ det: d.det, k: 0, i: d.i, t: d.t }));
    // FAKE: parts that look alike: A, B alternating, with a third person once in the long case
    const partLabels = Array.from({ length: marks.length + 1 }, (_, j) => (ctx.stress === 'e' && j === 7 ? 2 : j % 2));
    const sugg = S.hooks.suggested({ t0: r.t0, t1: r.t1 });
    const labels = [{ choice: { kind: 'stays', person: S.person }, suggested: true }, { choice: sugg[0] || { kind: 'unknown' }, suggested: true }];
    if (ctx.stress === 'e') labels.push({ choice: sugg[1] || { kind: 'new' }, suggested: true });
    V.open = new Set([r.track]);
    V.reveal(r.id, true);
    V.pending = { action: 'split', split: { rows: [r], preset: { marks, partLabels, labels } } };
    V.renderDock();
  }
}

// ------------------------------------------------------------------ keys of the page (the verdict letters live in core.js)
function items() { return [...S.V.el.querySelectorAll('.track-head, .lane-row, .tl-row')]; }
function focusItem(node) {
  if (!node) return;
  for (const n of items()) n.tabIndex = -1;
  node.tabIndex = 0;
  node.focus();
  node.scrollIntoView({ block: 'nearest' });
  if (node.dataset.row) S.V.focus = Number(node.dataset.row);
}
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
    return;
  }
  if (e.target.closest && e.target.closest('input, textarea, select')) return;
  if (document.querySelector('dialog[open]')) return;
  if (e.target.closest && e.target.closest('.chooser')) return; // the chooser handles its own keys
  const V = S.V;
  const key = e.key;
  const lower = key.length === 1 ? key.toLowerCase() : key;
  const onButton = e.target.closest && e.target.closest('button');
  const current = e.target.closest && e.target.closest('.track-head, .lane-row, .tl-row');
  if (key === '?') { e.preventDefault(); document.querySelector('#banner .button')?.click(); return; }
  if (key === 'Escape') {
    if (S.idPending) { e.preventDefault(); S.idPending = null; drawIdPanel(); return; }
    if (V.pending) { e.preventDefault(); V.cancel(); return; }
    if (V.look) { e.preventDefault(); V.look = null; V.render(); return; }
    if (V.sel.size) { e.preventDefault(); V.clear(); }
    return;
  }
  if (/^[1-4]$/.test(key)) {
    const which = document.querySelector('.dock .which');
    if (which) { const b = [...which.querySelectorAll('.which-item > button')][Number(key) - 1]; if (b) { e.preventDefault(); b.click(); } return; }
    if (document.querySelector('.dock .strip-panel')) return; // the split view's digits choose the brush
    const acts = V.actions();
    if (V.sel.size && Number(key) <= acts.length) { e.preventDefault(); V.choose(acts[Number(key) - 1][0]); }
    return;
  }
  if (key === 'Enter') {
    if (onButton) return;
    const commit = document.querySelector('#id-panel .pv-commit:not([disabled])') || document.querySelector('.dock .pv-commit:not([disabled])');
    if (commit) { e.preventDefault(); commit.click(); }
    return;
  }
  if (key === 'ArrowDown' || key === 'ArrowUp') {
    const list = items();
    if (!list.length) return;
    e.preventDefault();
    const at = list.indexOf(current);
    const next = list[Math.max(0, Math.min(list.length - 1, at < 0 ? 0 : at + (key === 'ArrowDown' ? 1 : -1)))];
    focusItem(next);
    if (e.shiftKey && next.dataset.row) { V.sel.add(Number(next.dataset.row)); V.changed(); focusItem(next); }
    return;
  }
  if ((key === 'ArrowRight' || key === 'ArrowLeft') && current && !current.classList.contains('tl-row')) {
    e.preventDefault();
    const open = key === 'ArrowRight';
    if (current.classList.contains('track-head')) { const k = Number(current.dataset.track); if (open) V.open.add(k); else V.open.delete(k); }
    else { const k = current.dataset.lane; if (open) V.openCam.add(k); else V.openCam.delete(k); }
    V.render();
    focusItem(V.el.querySelector(current.classList.contains('track-head') ? `.track-head[data-track="${current.dataset.track}"]` : `.lane-row[data-lane="${current.dataset.lane}"]`));
    return;
  }
  if (key === ' ' && current) {
    e.preventDefault();
    if (current.classList.contains('tl-row')) current.click(); else V.selectMany(current.dataset.ids.split(',').map(Number), true);
    return;
  }
  const row = V.focus !== null ? V.byId(V.focus) : null;
  switch (lower) {
    case 'a': e.preventDefault(); V.selectAll(); break;
    case 'w': if (row) { e.preventDefault(); V.selectMany(V.rowsIn().filter((x) => x.track === row.track).map((x) => x.id), e.shiftKey); } break;
    case 'e': if (row) { e.preventDefault(); V.selectMany(V.rowsIn().filter((x) => x.track === row.track && x.camera === row.camera).map((x) => x.id), e.shiftKey); } break;
    case 'z': e.preventDefault(); undo(); break;
    case 't': if (row) { e.preventDefault(); V.toggleLook(row.id); } break;
    case 'i': if (row) { e.preventDefault(); V.toggleMore(row.id); } break;
    case 'j': e.preventDefault(); startSame(); break;
    case 'r': e.preventDefault(); startRename(); break;
    default: break;
  }
});

// ------------------------------------------------------------------ start
async function start() {
  await startCommon();
  ctx.onResult = statusLine;
  ctx.snapshot = snapshot;
  ctx.restore = restore;
  ctx.rebuild = (fresh) => { build(fresh); if (fresh) stressSetup(); };
  ctx.onScenario = () => { if (S.V.pending) { S.V.pending.server = undefined; S.V.pending.chain = null; S.V.renderDock(); } drawIdPanel(); };
  ctx.helpExtra = [];
  // "Someone else" on an image: its tracklet, with Not this person chosen
  setSomeoneElse((det, box) => {
    const id = box && box.dataset.row ? Number(box.dataset.row) : null;
    const r = id !== null ? S.V.byId(id) : null;
    if (!r) return;
    S.V.reveal(r.id, true);
    S.V.choose('not_this');
  });
  banner();
  const main = document.getElementById('main');
  if (!ctx.ds || !Number.isFinite(identity)) { fill(main, h('p', { class: 'error' }, T('mock.params'))); return; }
  fill(main, h('p', { class: 'muted' }, T('mock.loading')));
  try {
    const [tracks, people, cands, about] = await Promise.all([
      get(`${path(`/edit/person/${identity}`)}?per=6`),
      get(`${path('/people')}?limit=200&sort=size`).catch(() => ({ people: [], timeline: {} })),
      get(`${path(`/person/${identity}/candidates`)}?limit=8`).catch(() => ({ suggested: [], people: [] })),
      get(`${path('/edit/about')}?identity=${identity}&limit=5`).catch(() => ({ statements: [] })),
    ]);
    ctx.hz = tracks.hz || 10;
    ctx.seconds = (people.timeline && people.timeline.seconds) || Math.ceil((tracks.person.t1 + 10) / ctx.hz);
    S.real = { id: tracks.person.id, label: tracks.person.label, rows: rowsFromTracks(tracks.tracks), reps: tracks.person.reps.map((d) => d.det) };
    S.data = {
      people: (people.people || []).filter((x) => x.id !== identity).map((x) => ({ ...x, thumbs: x.reps })),
      cands: { suggested: (cands.suggested || []).map((x) => ({ ...x, reps: x.thumbs })), people: (cands.people || []).map((x) => ({ ...x, reps: x.thumbs })) },
      statements: about.statements || [],
    };
  } catch (err) {
    fill(main, h('p', { class: 'error' }, T('mock.load_error')), h('p', { class: 'muted' }, String(err.message || err)));
    return;
  }
  build(true);
  await stressSetup();
  window.__mockBlocked = blocked;
}
start();

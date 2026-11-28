// Person: the identity tool + the tracklet viewer + the edit bar (docs/REDESIGN.md 12.5), composed of the shared tools
// in ../tools/ (no page keeps its own idea of state: after every commit or undo the person is read again from the
// server - GET edit/person/{id} - and every part re-renders from it). "What is left for this person" (GET done) is
// loaded after the page. Keys: the one scheme of the tools (the "?" sheet).
import { api, recordingPath } from '../api.js';
import {
  ctx, fill, get, h, helpSheet, loadCatalogue, nameOf, onChanged, results, setContext, t, timings, toast, typing, undo,
} from '../tools/kit.js';
import { setSomeoneElse } from '../tools/detection.js';
import { chooser } from '../tools/chooser.js';
import { createViewer } from '../tools/viewer.js';
import { createEditBar } from '../tools/editbar.js';
import { identityTool } from '../tools/identity.js';
import { splitView } from '../tools/split.js';

let detach = null; // the previous Person page's listeners

export async function render(main, context) {
  if (detach) detach();
  const id = Number(context.params[1]);
  const started = performance.now();
  setContext({ recording: context.recording, admin: context.dev || (context.user && context.user.role === 'admin'), user: context.user });
  const root = h('div', { class: 'tools person-page' }, h('p', { class: 'muted' }, t('app.loading')));
  main.append(root);
  let data;
  let people;
  try {
    [data, people] = await Promise.all([
      api(recordingPath(context.recording, `/edit/person/${id}?per=6`), { quiet: true }),
      get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null),
      loadCatalogue(),
    ]);
  } catch (err) {
    fill(root, h('h1', {}, t('identity.person', { n: String(id) })), h('p', {}, t('person.gone')),
      h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))));
    return;
  }
  setContext({ hz: data.hz || 10, seconds: (people && people.timeline && people.timeline.seconds) || Math.ceil((data.person.t1 + 10) / (data.hz || 10)) });
  document.title = `${nameOf(data.person)} - ${context.recording}`;

  let bar = null;
  const V = createViewer(data, {
    onSelection: () => {
      if (!bar) return;
      // a new selection: a split view belongs to what it was opened on; other pending edits are previewed again
      if (bar.pending) { if (!V.sel.size || bar.pending.action === 'split') bar.pending = null; else bar.pending.server = undefined; }
      bar.render();
    },
    onRender: () => { if (bar) bar.render(); },
    lookFor: (r, close) => {
      const el = splitView({ rows: [r], mode: 'look', identity: V.person });
      el.append(h('button', { type: 'button', class: 'button small', onclick: close }, t('crop.close'), h('kbd', { class: 'kbd' }, 'T')));
      return el;
    },
    extraRest: () => T.reps,
  });
  bar = createEditBar(V, { onCommitted: () => {} });
  const T = identityTool(V, {
    onMerged: async (reply, target) => {
      // the person may now live on under the other number (the larger keeps its number)
      try { await api(recordingPath(context.recording, `/edit/person/${id}?per=1`), { quiet: true }); } catch (_) {
        const other = target && target.identity;
        if (other) context.navigate(`/r/${encodeURIComponent(context.recording)}/people/${other}`, { replace: true });
      }
    },
  });

  // What is left for this person (de2.done): loaded after the page, never blocking it.
  const leftBox = h('section', { class: 'left-box' }, h('h2', {}, t('done.left.title')), h('p', { class: 'muted' }, t('done.checking')));
  async function loadLeft() {
    let left;
    try { left = (await api(recordingPath(context.recording, `/done?identity=${V.person.id}`), { quiet: true })).identity; } catch (_) {
      fill(leftBox, h('h2', {}, t('done.left.title')), h('p', { class: 'muted' }, t('done.unavailable')));
      return;
    }
    const c = left.checks;
    const item = (ok, title, kids) => h('li', { class: `check ${ok ? 'ok' : 'open'}` }, h('strong', {}, ok ? '✓ ' : '• ', title), kids && kids.length ? h('ul', { class: 'plain' }, kids) : null);
    // a tracklet that may change person: opened here, in the split view
    const qlink = (q) => h('li', {}, h('button', { type: 'button', class: 'linkish', onclick: () => {
      if (!V.byId(q.tracklet)) return;
      V.reveal(q.tracklet, true);
      bar.pending = { action: 'split', memo: {} };
      bar.render();
    } }, t('done.question.cut')));
    fill(leftBox,
      h('h2', {}, t('done.left.title'), ' ', h('span', { class: `badge status-${left.status}` }, t(`done.status.${left.status}`))),
      h('ul', { class: 'plain checks' },
        item(c.complete.ok, t('done.check.complete'), [
          ...c.complete.likeliest.map((x) => h('li', {}, t('done.likely', { name: t('identity.person', { n: String(x.identity) }), count: x.n_clear }), ' ',
            h('a', { href: `/r/${encodeURIComponent(context.recording)}/people/${x.identity}` }, t('tools.open')))),
          ...c.complete.questions.map(qlink)]),
        item(c.pure.ok, t('done.check.pure'), [...c.pure.questions.map(qlink),
          ...c.pure.suspicions.slice(0, 5).map((x) => h('li', {}, h('button', { type: 'button', class: 'linkish', onclick: () => V.reveal(x.tracklets[0], true) }, t('done.suspicion')))),
          c.pure.suspicions.length > 5 ? h('li', { class: 'muted' }, t('tools.more_items', { count: c.pure.suspicions.length - 5 })) : null].filter(Boolean)),
        item(c.covered.ok, t('done.check.covered'), c.covered.gaps.map((g) => h('li', {},
          h('button', { type: 'button', class: 'button small', onclick: () => T.openGap({ t0: Math.round(g.from_s * ctx.hz), t1: Math.round(g.to_s * ctx.hz) }) },
            t('tools.gap.show', { from: fmt(g.from_s), to: fmt(g.to_s) }))))),
        item(c.whole.ok, t('done.check.whole'), c.whole.ok || c.whole.first_s === null ? [] : [h('li', { class: 'muted' },
          t('done.seen', { from: fmt(c.whole.first_s), to: fmt(c.whole.last_s), length: fmt(c.whole.recording_s) }))])));
  }
  const fmt = (s) => { const x = Math.floor(s); return `${Math.floor(x / 60)}:${String(x % 60).padStart(2, '0')}`; };

  fill(root,
    h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))),
    T.el, leftBox, V.el);

  // the "Where do these go?" card of the result bar: the same chooser, a belongs request per group
  results.chooserFor = (g, onPick, onCancel) => chooser({ title: t('tools.where_group'), compact: true,
    about: { tracklets: (g.tracklets || []).map((x) => x.id), t0: g.t0, t1: g.t1, exclude: [g.group] }, onPick, onCancel });
  results.groupRequest = (g, choice, answer) => {
    if (choice.kind === 'new') return null;
    return { level: 'tracklet', action: 'belongs', targets: g.tracklets.map((x) => x.id),
      seen: Object.fromEntries(g.tracklets.map((x) => [x.id, (x.thumbs || []).slice(0, 2)])), identity: g.group, rest: [],
      other: { identity: choice.identity, tracklets: null, seen: (choice.thumbs || []).slice(0, 3) }, cause: answer };
  };

  // after every commit or undo: the person read again; every part re-renders from the server's answer
  const off = onChanged(async () => {
    let next;
    try { next = await api(recordingPath(context.recording, `/edit/person/${V.person.id}?per=6`), { quiet: true }); } catch (_) {
      fill(root, h('h1', {}, nameOf(V.person)), h('p', {}, t('tools.person_gone')),
        h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))));
      return;
    }
    V.setData(next);
    T.refresh();
    loadLeft();
  });

  // "Someone else" on an image: its tracklet with "Not this person" chosen, Split first on a long tracklet
  setSomeoneElse(async (det) => {
    let info;
    try { info = await get(`/edit/someone-else?det=${det}`, { quiet: true }); } catch (_) { return; }
    if (!V.byId(info.tracklet)) { toast(t('tools.not_here')); return; }
    V.reveal(info.tracklet, true);
    if (info.split_first) {
      bar.pending = { action: 'split', memo: {}, zoomAt: info.at ?? det, why: info.reasons && info.reasons.length ? info.reasons.map((r) => t(r.code, r.values)).join(' ') : null };
      bar.render();
    } else bar.choose('not_this');
  });

  // ---------------------------------------------------------------- keys
  function items() { return [...V.el.querySelectorAll('.track-head, .lane-row, .trk-row')]; }
  function focusItem(node) {
    if (!node) return;
    for (const n of items()) n.tabIndex = -1;
    node.tabIndex = 0;
    node.focus();
    node.scrollIntoView({ block: 'nearest' });
    if (node.dataset.row) V.focus = Number(node.dataset.row);
  }
  function onKey(e) {
    if (!root.isConnected) { detach && detach(); return; }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key || '').toLowerCase() === 'z') { if (!typing(e.target)) { e.preventDefault(); undo(); } return; }
    if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e.target)) return;
    if (document.querySelector('dialog[open]')) return;
    if (e.target.closest && e.target.closest('.chooser')) return; // the chooser has its own keys
    const key = e.key;
    const lower = key.length === 1 ? key.toLowerCase() : key;
    const current = e.target.closest && e.target.closest('.track-head, .lane-row, .trk-row');
    if (key === '?') { e.preventDefault(); helpSheet(); return; }
    if (key === 'Escape') {
      if (T.cancel()) { e.preventDefault(); return; }
      if (bar.pending) { e.preventDefault(); bar.cancel(); return; }
      if (V.look) { e.preventDefault(); V.look = null; V.render(); return; }
      if (V.sel.size) { e.preventDefault(); V.clear(); }
      return;
    }
    if (/^[1-4]$/.test(key)) {
      if (e.target.closest && e.target.closest('.strip-panel')) return; // the split view's digits choose the brush
      if (document.querySelector('.dock .strip-panel')) return;
      const a = ['not_this', 'not_person', 'split'][Number(key) - 1];
      if (V.sel.size && a) { e.preventDefault(); bar.choose(a); }
      return;
    }
    if (key === 'Enter') {
      if (e.target.closest && e.target.closest('button, a')) return;
      const go = document.querySelector('.id-panel .pv-commit:not([disabled])') || document.querySelector('.dock .pv-commit:not([disabled])');
      if (go) { e.preventDefault(); go.click(); }
      return;
    }
    if (key === 'ArrowDown' || key === 'ArrowUp') {
      if (e.target.closest && e.target.closest('.ts-controls')) return;
      const list = items();
      if (!list.length) return;
      e.preventDefault();
      const at = list.indexOf(current);
      const next = list[Math.max(0, Math.min(list.length - 1, at < 0 ? 0 : at + (key === 'ArrowDown' ? 1 : -1)))];
      focusItem(next);
      if (e.shiftKey && next.dataset.row) { V.sel.add(Number(next.dataset.row)); V.paintSelection(); bar.render(); focusItem(next); }
      return;
    }
    if ((key === 'ArrowRight' || key === 'ArrowLeft') && current && !current.classList.contains('trk-row')) {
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
      if (current.classList.contains('trk-row')) V.clickRow(Number(current.dataset.row), { shiftKey: false });
      else V.selectMany(current.dataset.ids.split(',').map(Number), true);
      return;
    }
    const row = V.focus !== null ? V.byId(V.focus) : null;
    switch (lower) {
      case 'a': e.preventDefault(); V.selectAll(); break;
      case 'w': if (row) { e.preventDefault(); V.selectMany(V.rows.filter((x) => x.track === row.track).map((x) => x.id), e.shiftKey); } break;
      case 'e': if (row) { e.preventDefault(); V.selectMany(V.rows.filter((x) => x.track === row.track && x.camera === row.camera).map((x) => x.id), e.shiftKey); } break;
      case 'z': e.preventDefault(); undo(); break;
      case 't': if (row) { e.preventDefault(); V.toggleLook(row.id); } break;
      case 'i': if (row) { e.preventDefault(); V.toggleMore(row.id); } break;
      case 'j': e.preventDefault(); T.startSame(); break;
      case 'r': e.preventDefault(); T.startRename(); break;
      default: break;
    }
  }
  document.addEventListener('keydown', onKey);
  detach = () => { document.removeEventListener('keydown', onKey); off(); setSomeoneElse(null); results.hide(); detach = null; };
  loadLeft();
  window.__de2 = { V, T, bar, timings, firstPaintMs: Math.round(performance.now() - started) };
  requestAnimationFrame(() => { window.__de2.paintedMs = Math.round(performance.now() - started); window.__de2.crops = document.querySelectorAll('de-crop').length + document.querySelectorAll('img.thumb-img').length; });
}

// The edit bar of the tracklet tool (docs/REDESIGN.md 12.5): under the selection, the selection's size, the actions
// (the catalogue's keys: 1 Not this person, 2 Not a person, 3 Split…, in a prompt 4 Not sure), then the pending edit:
// "Where does it go?" (the person chooser), the split view, the track split, the preview line and what stands
// against it (preview.js), accept / give way, and after the commit the result with Undo (kit.results).
// createEditBar(V, {identity, prompt, onCommitted, resultNote}) -> bar; bar.render() after a selection change (the viewer calls
// it through its onSelection), bar.choose(action), bar.cancel(), bar.pending.
import { action, commit, count, get, h, kbd, preview, results, say, sum, t, toast } from './kit.js';
import { chooser, choiceName } from './chooser.js';
import { againstView, previewButtons } from './preview.js';
import { splitView, trackSplitView } from './split.js';

export function createEditBar(V, o = {}) {
  const bar = { pending: null, el: null };
  const identity = () => V.person;
  const actions = () => ['not_this', 'not_person', 'split', ...(o.prompt ? ['not_sure'] : [])].map((id) => action('tracklet', id));

  function render() {
    bar.el?.remove();
    bar.el = null;
    const rows = V.selected();
    if (!rows.length) { bar.pending = null; return; }
    const p = bar.pending;
    const whole = V.wholeTrack();
    const splitBlocked = rows.length > 1 && !whole && !oneLane(rows);
    const summary = t('tools.sel.summary', { count: rows.length, tracklets: count('tracklets', rows.length), dets: count('dets', sum(rows, (r) => r.n)) });
    bar.el = h('div', { class: 'dock', role: 'region', 'aria-label': summary },
      h('div', { class: 'dock-top' },
        h('span', { class: 'sel-text' }, summary),
        h('button', { type: 'button', class: 'linkish clear-sel', title: t('tools.sel.clear'), 'aria-label': t('tools.sel.clear'), onclick: () => V.clear() }, '✕', kbd('Esc')),
        h('div', { class: 'acts', role: 'toolbar' }, actions().map((a) => {
          const disabled = a.id === 'split' && splitBlocked;
          const label = a.id === 'split' && whole && rows.length > 1 ? t('tools.act.split_track') : t(a.label);
          return h('button', { type: 'button', class: 'button', 'aria-pressed': String(Boolean(p && p.action === a.id)), disabled,
            title: disabled ? t('tools.act.split_one') : null, onclick: () => choose(a.id) }, kbd(a.key), label);
        })),
        splitBlocked ? h('span', { class: 'muted small-text' }, t('tools.act.split_one')) : null));
    if (p) bar.el.append(body(p, rows));
    const anchor = V.dockAnchor();
    if (anchor) anchor.after(bar.el); else V.el.append(bar.el);
    bar.el.classList.toggle('tall', Boolean(p && ['split', 'not_this'].includes(p.action)));
  }
  bar.render = render;
  const oneLane = (rows) => rows.every((r) => r.track === rows[0].track && r.camera === rows[0].camera);

  function choose(id) {
    const rows = V.selected();
    if (!rows.length) return;
    if (id === 'split' && rows.length > 1 && !V.wholeTrack() && !oneLane(rows)) { toast(t('tools.act.split_one')); return; }
    bar.pending = { action: id, choice: null, memo: {}, server: undefined };
    if (!results.groups.some((g) => !g.done && !g.auto)) results.hide(); // the last result makes room
    render();
    const f = bar.el && (bar.el.querySelector('.ch-search') || bar.el.querySelector('.ts-slider') || bar.el.querySelector('.pv-commit:not([disabled])'));
    f?.focus({ preventScroll: true });
    bar.el?.scrollIntoView({ block: 'nearest' });
  }
  bar.choose = choose;
  function cancel() { bar.pending = null; render(); if (V.focus !== null) V.focusRow(V.focus); }
  bar.cancel = cancel;

  function body(p, rows) {
    const wrap = h('div', { class: 'pending' });
    if (p.action === 'split') { wrap.append(splitBody(p, rows)); return wrap; }
    const pv = h('div', { class: 'pv-slot' });
    if (p.action === 'not_this') {
      if (!p.choice || p.open) {
        const t0 = Math.min(...rows.map((r) => r.t0).filter((x) => x >= 0));
        const t1 = Math.max(...rows.map((r) => r.t1));
        const ch = p.chooserEl || chooser({ title: rows.length > 1 ? t('tools.where_many') : t('tools.where_one'),
          about: { tracklets: rows.map((r) => r.id), t0, t1, camera: rows[0].camera, exclude: [identity().id] },
          picked: p.choice, onPick: (c) => { p.choice = c; p.open = false; p.server = undefined; p.chooserEl = null; render(); bar.el?.querySelector('.pv-commit:not([disabled])')?.focus(); },
          onCancel: cancel });
        const fresh = !p.chooserEl;
        p.chooserEl = ch; // kept across re-renders: the search text and focus stay
        wrap.append(ch);
        if (fresh) setTimeout(() => ch.focusFirst(), 0);
      } else {
        wrap.append(h('div', { class: 'groups' }, h('div', { class: 'group-line' },
          h('strong', {}, '→ ', choiceName(p.choice)),
          h('button', { type: 'button', class: 'linkish', onclick: () => { p.open = true; render(); } }, t('tools.change')))));
      }
    }
    wrap.append(pv);
    fillPreview(pv, p, rows);
    return wrap;
  }

  // ---------------------------------------------------------------- requests (what the page saw)
  function seenOf(rows) {
    const out = {};
    for (const r of rows) {
      const shown = [...V.el.querySelectorAll(`.img-cell[data-row="${r.id}"]`)].map((c) => Number(c.dataset.det));
      out[r.id] = [...new Set(shown.length ? shown : r.samples.slice(0, 1))];
    }
    return out;
  }
  function request(p, rows) {
    const targets = rows.map((r) => r.id);
    const base = { level: 'tracklet', targets, seen: seenOf(rows) };
    if (o.prompt) base.prompt = o.prompt.id;
    if (p.action === 'not_person') return { ...base, action: 'not_person' };
    if (p.action === 'not_sure') return { ...base, action: 'not_sure', identity: identity().id };
    if (p.action === 'not_this') {
      const rest = V.restDets(targets);
      const c = p.choice;
      if (!c) return null;
      const side = { ...base, identity: identity().id, rest };
      if (c.kind === 'unknown') return { ...side, action: 'not_this' };
      if (c.kind === 'new') return { ...side, action: 'belongs', other: { identity: null, tracklets: null, seen: [], new: true } };
      return { ...side, action: 'belongs', other: { identity: c.identity, tracklets: null, seen: (c.thumbs || []).slice(0, 3) } };
    }
    return null;
  }

  async function fillPreview(slot, p, rows) {
    const body = request(p, rows);
    if (!body) {
      slot.replaceChildren(h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, t('tools.pv.choose_where', { count: rows.length, tracklets: count('tracklets', rows.length) })),
        previewButtons({ ready: false, chooseFirst: t('tools.pv.choose_first'), onCommit: () => {}, onCancel: cancel })));
      return;
    }
    if (p.server === undefined) {
      slot.replaceChildren(h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
      p.server = null;
      p.server = await preview({ ...body, accept: false });
      if (bar.pending !== p) return;
    }
    const got = p.server;
    if (!got) return;
    const box = h('div', { class: 'pv', 'aria-live': 'polite' });
    if (got.error) {
      box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values)), previewButtons({ ready: false, onCommit: () => {}, onCancel: cancel }));
      slot.replaceChildren(box);
      return;
    }
    const pv = got.preview;
    const v = againstView(pv, p.memo, {
      onChange: () => { p.server = undefined; refresh(p, rows, slot); },
      onNode: (tl) => tl && splitFirst({ tracklet: tl.tracklet, between: [] }),
    });
    const scale = rows.length > 12 ? h('p', { class: 'muted small-text' }, t('tools.pv.scale', { tracks: count('tracks', new Set(rows.map((r) => r.track)).size), cameras: count('cameras', new Set(rows.map((r) => r.camera)).size) })) : null;
    box.append(...[h('p', { class: 'pv-will' }, say(pv.sentence)), scale, v.el].filter(Boolean), previewButtons({
      ready: v.ready, commitText: v.commitText, splitFirst: v.splitFirst,
      onCommit: () => doCommit(p, body, pv, v), onCancel: cancel, onSplitFirst: splitFirst,
    }));
    slot.replaceChildren(box);
  }
  // a pick in a chain: preview again with what gives way
  async function refresh(p, rows, slot) {
    const body = request(p, rows);
    if (!body) return;
    p.server = await preview({ ...body, accept: false, give_way: [...(p.memo.picks || [])] });
    if (bar.pending === p) fillPreview(slot, p, rows);
  }
  async function doCommit(p, body, pv, v) {
    const reply = await commit({ ...body, accept: pv.accept.length ? pv.accept : false, give_way: v.giveWay },
      { quietResult: true });
    if (!reply) return;
    if (reply.refused) { p.server = { preview: reply.refused }; render(); return; }
    bar.pending = null;
    V.clear();
    const firstSeen = Object.values(body.seen || {})[0];
    const named = p.choice && p.choice.kind === 'new' ? nameField(firstSeen && firstSeen[0]) : null;
    const note = o.resultNote ? o.resultNote(p.choice, reply) : null; // what the host adds (a prompt: "that is the reference")
    results.show(reply, named || note ? h('span', { class: 'rb-extra' }, note ? h('span', { class: 'rb-note' }, ` ${note}`) : null, named) : null);
    o.onCommitted && o.onCommitted(reply);
  }
  // "A new person": the person may name the new identity right away (a rename: its own small answer)
  function nameField(seenDet) {
    if (seenDet === undefined || seenDet === null) return null;
    const input = h('input', { type: 'text', maxlength: '60', class: 'rb-name', placeholder: t('tools.name_new'), 'aria-label': t('tools.name_new') });
    const save = async () => {
      const label = input.value.trim();
      if (!label) return;
      let info;
      try { info = await get(`/edit/someone-else?det=${seenDet}`, { quiet: true }); } catch (_) { return; }
      if (info.identity === null || info.identity === undefined) return;
      await commit({ level: 'identity', action: 'rename', targets: [info.identity], label });
    };
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); save(); } });
    return h('span', { class: 'rb-name-box' }, input, h('button', { type: 'button', class: 'button small', onclick: save }, t('tools.name_save')));
  }
  // "Both may be right - split it first": the tracklet those answers saw, in the split view, near where they differ
  function splitFirst(offer) {
    const r = V.byId(offer.tracklet);
    if (!r) return;
    V.sel = new Set([r.id]);
    bar.pending = { action: 'split', choice: null, memo: {}, zoomAt: (offer.between || [])[1] ?? (offer.between || [])[0] ?? null };
    V.paintSelection();
    render();
  }
  bar.splitFirst = splitFirst;

  // ---------------------------------------------------------------- split: one tracklet, one lane, or a whole track
  function splitBody(p, rows) {
    const whole = V.wholeTrack();
    const done = (reply) => { bar.pending = null; V.clear(); o.onCommitted && o.onCommitted(reply); };
    if (whole && rows.length > 1) {
      if (!p.view) p.view = trackSplitView({ track: whole, identity: identity(), rest: (ids) => V.restDets(ids), onDone: done, onCancel: cancel });
      setTimeout(() => p.view.focusFirst && p.view.focusFirst(), 0);
      return p.view;
    }
    const lane = rows.slice().sort((a, b) => a.t0 - b.t0);
    if (!p.view) {
      p.view = splitView({ rows: lane, identity: identity(), rest: (ids) => V.restDets(ids), zoomAt: p.zoomAt, why: p.why,
        onDone: done, onCancel: cancel });
    }
    return p.view;
  }
  return bar;
}


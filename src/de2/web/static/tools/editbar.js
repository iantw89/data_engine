// The edit bar of the tracklet tool (docs/REDESIGN.md 12.5 / 12.7): under the selection, the selection's size, the
// actions (the catalogue's keys: 1 Not this person, 2 Not a person, 3 Split…, in a prompt 4 Not sure), then THE ONE
// pending edit of this viewer: "Where does it go?" (the person chooser), the split session (session.js), the track
// split, the preview line and what stands against it (preview.js). After the commit the answer's follow-up ("Where do
// these go?", followup.js) stays in the viewer, at its top; the result itself is in the Recent answers panel.
// Rule 2 (one in-progress intention, one holder): outside the stored State this bar holds exactly one pending edit. A
// new intention never silently replaces it: on the same tracklet it joins it (a mark in its split session, the same
// "not this person"); on another target the person is asked, inline, to keep it or discard it (Enter keep · D discard).
// createEditBar(V, {prompt, onCommitted, resultNote, note}) -> bar (note() -> an element shown at the bar's top or null): bar.render(), bar.choose(action), bar.cancel(),
// bar.openSession(tracklet, opts), bar.someoneElse(info, det), bar.pending, bar.selectionChanged(previous),
// bar.unsaved(), bar.discard(), bar.ask(act).
import { action, afterChanged, commit, count, fill, get, guardLeave, h, kbd, nameOf, preview, say, stateVersion, sum, t, thumbImg, timings, toast } from './kit.js';
import { trackletOf } from './detection.js';
import { suggestRows } from './suggest.js';
import { keptChooser, choiceName } from './chooser.js';
import { againstView, asked, enterOf, previewButtons } from './preview.js';
import { openSession } from './session.js';
import { trackSplitView } from './tracksplit.js';
import { followUp } from './followup.js';
import { layer } from './keys.js';

export function createEditBar(V, o = {}) {
  const bar = { pending: null, el: null, question: null, sel: new Set() };
  const identity = () => V.person;
  const actions = () => ['not_this', 'not_person', 'split', ...(o.prompt ? ['not_sure'] : [])].map((id) => action('tracklet', id));
  const oneLane = (rows) => rows.every((r) => r.track === rows[0].track && r.camera === rows[0].camera);

  // ---------------------------------------------------------------- the one pending edit
  const dirty = (p) => Boolean(p && ((p.session && p.session.dirty()) || (p.action === 'not_this' && p.choice)));
  const what = (p) => (p.action === 'split' && p.session ? t('tools.bar.what_split', { camera: p.session.row.camera })
    : t(`tools.bar.what_${p.action}`, { count: (p.targets || []).length }));
  const sameTargets = (a, b) => a && b && (a.targets || []).length === (b.targets || []).length && (a.targets || []).every((x) => (b.targets || []).includes(x));
  function drop(p) { if (p && p.session) p.session.close(); if (bar.pending === p) bar.pending = null; }
  // start `next` unless a pending edit with content on another target is in the way (then the person is asked)
  function start(next) {
    const p = bar.pending;
    if (p && p !== next && dirty(p) && !(sameTargets(p, next) && next.action !== 'split' && p.action !== 'split')) {
      bar.question = { p, next };
      render();
      bar.el?.scrollIntoView({ block: 'nearest' });
      return false;
    }
    if (p && p !== next) drop(p);
    bar.question = null;
    if (next.select) { V.sel = new Set(next.select); bar.sel = new Set(V.sel); V.paintSelection(); }
    next.mine = new Set(V.sel); // what the person selected themself: the bar stays under it (V.dockAnchor)
    bar.pending = next.action === 'none' || next.action === 'select' ? null : next;
    if (next.action === 'select') bar.pending = null;
    render();
    return true;
  }
  function keep() { const q = bar.question; bar.question = null; if (q && q.revert) { V.sel = new Set(q.revert); bar.sel = new Set(V.sel); V.paintSelection(); } render(); }
  function discard() {
    const q = bar.question;
    if (!q) return;
    bar.question = null;
    drop(q.p);
    if (q.next.action === 'act') { render(); q.next.run(); return; } // the host's act, now that nothing is held
    start(q.next);
  }
  // what an unsaved pending edit would lose (a sentence) or null; discard() lets it go without asking (a host that
  // removes this viewer from the page, after asking with unsaved())
  bar.unsaved = () => (dirty(bar.pending) ? what(bar.pending) : null);
  bar.discard = () => { bar.question = null; drop(bar.pending); };
  // an act of the host that replaces what this viewer is about (Work: Skip, Not sure, Next question, a prompt an undo
  // brings back): while the pending edit holds content the person is asked first, with the same question as for a new
  // intention ("You have <it>. Discarding it starts: <the act>." Keep · Discard); the act runs only after Discard.
  // act = {text: what the act starts (a sentence), run}. -> true when asked (the caller does nothing more now)
  bar.ask = (act) => {
    if (!dirty(bar.pending)) return false;
    bar.question = { p: bar.pending, next: { action: 'act', text: act.text, run: act.run } };
    render();
    bar.el?.scrollIntoView({ block: 'nearest' });
    return true;
  };
  guardLeave(() => (V.el.isConnected ? bar.unsaved() : null));

  function render() {
    // what the bar keeps across renders (an open chooser, a split session) and had the keys gets them back below
    const keys = bar.el && bar.el.contains(document.activeElement) ? document.activeElement : null;
    bar.el?.remove();
    bar.el = null;
    const rows = V.selected();
    const p = bar.pending;
    if (!rows.length && !p && !bar.question) return;
    // WHILE THE ANSWER IS BEING SAVED the bar is not about the selection any more: the page re-reads the person before
    // the save's reply is handled here, and what was moved has then left the selection. The bar keeps what it said
    // (the selection's size, the sentence being saved) and says it is being saved; nothing is derived from the
    // selection, nothing is asked of the server, no action can be started - until the save ends (done, or refused)
    const saving = busy(p);
    // a pending edit on the selection with nothing selected is not a state of the bar (selectionChanged and the change
    // bus drop it): between a re-read and that, nothing is drawn or asked for it
    if (p && !saving && !rows.length && !p.session && !p.view && !bar.question) return;
    const whole = V.wholeTrack();
    const splitBlocked = rows.length > 1 && !whole;
    const summary = saving && bar.summary ? bar.summary
      : t('tools.sel.summary', { count: rows.length, tracklets: count('tracklets', rows.length), dets: count('dets', sum(rows, (r) => r.n)) });
    if (!saving) bar.summary = summary;
    bar.el = h('div', { class: 'dock', 'data-scroll': 'dock', role: 'region', 'aria-label': summary },
      bar.question ? questionBox(bar.question) : null,
      h('div', { class: 'dock-top' },
        h('span', { class: 'sel-text' }, summary),
        h('button', { type: 'button', class: 'linkish clear-sel', title: t('tools.sel.clear'), 'aria-label': t('tools.sel.clear'), disabled: saving, onclick: () => cancel() }, '✕', kbd('Esc')),
        h('div', { class: 'acts', role: 'toolbar' }, actions().map((a) => {
          const disabled = saving || (a.id === 'split' && splitBlocked);
          const label = a.id === 'split' && whole && rows.length > 1 ? t('tools.act.split_track') : t(a.label);
          return h('button', { type: 'button', class: 'button', 'aria-pressed': String(Boolean(p && p.action === a.id)), disabled,
            title: disabled && !saving ? t('tools.act.split_one') : null, onclick: () => choose(a.id) }, kbd(a.key), label);
        })),
        splitBlocked && !saving ? h('span', { class: 'muted small-text' }, t('tools.act.split_one')) : null));
    const note = o.note ? o.note() : null; // the host's line about this selection (Work: what is still open)
    if (note) bar.el.prepend(note);
    if (p && p.suggest && !saving) { const line = p.suggest.line(); if (line) bar.el.append(line); }
    // (a split session and a track split say that they are saving themselves, in their own view)
    if (p) bar.el.append(saving && !p.session && !p.view ? savingBox(p) : body(p, rows));
    const anchor = V.dockAnchor(p && p.mine);
    if (anchor) anchor.after(bar.el); else V.el.append(bar.el);
    if (keys && bar.el.contains(keys) && (!document.activeElement || document.activeElement === document.body)) keys.focus({ preventScroll: true });
    bar.el.classList.toggle('tall', Boolean(p && ['split', 'split_track', 'not_this'].includes(p.action)));
  }
  bar.render = render;
  const busy = (p) => Boolean(p && (p.busy || (p.session && p.session.busy) || (p.view && p.view.busy)));
  function savingBox(p) {
    return h('div', { class: 'pending' }, h('div', { class: 'pv', role: 'status' },
      p.saying ? h('p', { class: 'pv-will' }, say(p.saying)) : null, h('p', { class: 'muted' }, t('keys.why.saving'))));
  }
  function questionBox(q) {
    return h('div', { class: 'bar-question warn-box', role: 'alertdialog', 'aria-label': t('tools.bar.question') },
      h('p', {}, '⚠ ', t('tools.bar.unsaved', { what: what(q.p) }), ' ', h('span', { class: 'muted' }, t('tools.bar.instead', { what: q.next.action === 'act' ? q.next.text : q.next.action === 'none' ? t('tools.bar.nothing') : q.next.action === 'select' ? t('tools.bar.other_selection') : what(q.next) }))),
      h('div', { class: 'pv-buttons' },
        h('button', { type: 'button', class: 'button primary', onclick: keep }, t('tools.bar.keep'), kbd('Enter')),
        h('button', { type: 'button', class: 'button', onclick: discard }, t('tools.bar.discard'), kbd('D'))));
  }

  // the viewer's selection changed (it tells the bar): a pending edit on the selection follows it (it joins); a split
  // session holds its one tracklet: another selection while it has content is asked first
  bar.selectionChanged = () => {
    const p = bar.pending;
    const now = new Set(V.sel);
    if (p && p.action === 'split') {
      const mine = p.targets[0];
      if (now.size === 1 && now.has(mine)) { bar.sel = now; render(); return; }
      if (dirty(p)) {
        bar.question = { p, next: { action: 'select', select: [...now] }, revert: [...bar.sel] };
        V.sel = new Set(bar.sel);
        V.paintSelection();
        render();
        return;
      }
      drop(p);
    } else if (p && p.action === 'split_track') drop(p);
    else if (p) { // (the same selection told again - a reveal from the chain view - keeps the preview as it is)
      if (!now.size) drop(p);
      else if (!sameTargets(p, { targets: [...now] })) { p.targets = [...now]; p.server = undefined; }
      if (p && now.size) { // what the person selected themself: what they kept of it and what this click added
        const mine = new Set([...(p.mine || [])].filter((x) => now.has(x)));
        for (const x of now) if (!bar.sel.has(x)) mine.add(x);
        p.mine = mine.size ? mine : now;
      }
    }
    bar.sel = now;
    render();
  };

  function choose(id) {
    const rows = V.selected();
    if (!rows.length || busy(bar.pending)) return;
    const targets = rows.map((r) => r.id);
    if (id === 'split') {
      const whole = V.wholeTrack();
      if (rows.length === 1) { bar.openSession(rows[0].id, {}); return; }
      if (whole) { start({ action: 'split_track', targets, memo: {} }); return; }
      toast(t('tools.act.split_one'));
      return;
    }
    if (V.marks && V.marks.size) V.marks.clear(); // a new pending edit: the last suggestion's marks go
    const next = { action: id, targets, choice: null, memo: {}, server: undefined };
    if (!start(next)) return;
    if (id === 'not_this' && rows.length === 1 && o.lookalikes !== false) lookFor(next, rows[0].id);
    const f = bar.el && (bar.el.querySelector('.ch-search') || bar.el.querySelector('.pv-commit:not([disabled])'));
    f?.focus({ preventScroll: true });
    bar.el?.scrollIntoView({ block: 'nearest' });
  }
  bar.choose = choose;

  // the split session on one tracklet of this viewer (every entry path): opts = session.js's {zoomAt, why, mark, verdict}
  bar.openSession = (tracklet, opts = {}) => {
    const r = V.byId(tracklet);
    if (!r) return false;
    const p = bar.pending;
    if (p && p.session && p.session.tracklet === tracklet) { // the same tracklet: it joins the open session
      if (opts.verdict) p.session.imageAction(opts.verdict.det, opts.verdict.verdict);
      else if (opts.mark !== undefined && opts.mark !== null) p.session.imageAction(opts.mark, 'someone_else');
      return true;
    }
    const next = { action: 'split', targets: [tracklet], memo: {}, open: opts };
    if (!start({ ...next, select: [tracklet] })) return true; // asked first; the question says what happens
    V.reveal(tracklet, false, { scroll: false });
    // the panel in view, the row's top never scrolled away - once the bar holding the panel is placed under the row
    requestAnimationFrame(() => requestAnimationFrame(() => V.showUnder(tracklet, bar.el?.querySelector('.strip-panel') || bar.el)));
    return true;
  };
  // "Someone else" on an image of this viewer (someone.js): on a long tracklet the split session with a mark there,
  // else "Not this person" on its tracklet
  bar.someoneElse = (info, det) => {
    const p = bar.pending;
    if (info.split_first) {
      return bar.openSession(info.tracklet, { mark: det, zoomAt: info.at ?? det,
        why: info.reasons && info.reasons.length ? info.reasons.map((r) => t(r.code, r.values)).join(' ') : null });
    }
    if (p && p.action === 'not_this' && p.targets.includes(info.tracklet)) { bar.el?.scrollIntoView({ block: 'nearest' }); return true; }
    const next = { action: 'not_this', targets: [info.tracklet], choice: null, memo: {}, server: undefined, select: [info.tracklet] };
    if (!start(next)) return true;
    V.reveal(info.tracklet, false);
    lookFor(next, info.tracklet);
    bar.el?.scrollIntoView({ block: 'nearest' });
    return true;
  };
  // Esc / ✕: the pending edit goes (asked first when it holds content), else the selection
  function cancel() {
    const p = bar.pending;
    if (busy(p)) return true; // being saved: nothing to cancel any more
    if (bar.question) { keep(); return true; }
    if (p && dirty(p)) { bar.question = { p, next: { action: 'none' } }; render(); return true; }
    if (p) { drop(p); if (V.marks && V.marks.size) { V.marks.clear(); V.render(); } V.clear(); render(); return true; }
    if (V.sel.size) { V.clear(); return true; }
    return false;
  }
  bar.cancel = cancel;

  // the look-alikes of the one tracklet: asked after the selection shows; applied only if nothing changed meanwhile
  async function lookFor(p, tracklet, given = null) {
    const started = performance.now();
    let data = given;
    if (!data) {
      for (let tries = 0; ; tries++) { // the appearance vectors may still be loading: ask again a few times, never block
        try { data = await get(`/edit/lookalikes?tracklet=${tracklet}`, { quiet: true }); } catch (_) { return; }
        if (!data.pending || tries >= 5 || bar.pending !== p) break;
        await new Promise((resolve) => setTimeout(resolve, 2000));
      }
      timings.push({ what: 'lookalikes', ms: Math.round(performance.now() - started) });
    }
    if (bar.pending !== p || !V.sel.has(tracklet)) return;
    // (the rows the suggestion ticks join the selection, not what the person selected themself: bar.sel follows, p.mine not)
    p.suggest = suggestRows(V, data, { onChange: () => { if (bar.pending === p) { bar.sel = new Set(V.sel); p.targets = V.selected().map((r) => r.id); p.server = undefined; render(); } } });
    p.suggest.apply();
    bar.sel = new Set(V.sel);
    p.targets = V.selected().map((r) => r.id);
    p.server = undefined;
    render();
  }
  bar.lookFor = lookFor;

  // "Not this person" is said against the person AS SHOWN HERE: their card images, in the pending edit (fetched once
  // per person; never an image of a selected tracklet) - the rest of the person on the screen only says where the
  // person is (edits._person_side, docs/REDESIGN.md 15.1). The preview waits for them (p.card undefined: loading).
  const cardOf = (p) => (p.card || []).filter((d) => !p.targets.includes(trackletOf(d)));
  function loadCard(p) {
    const me = identity();
    if (!me || p.cardFor === me.id) return;
    p.cardFor = me.id;
    p.card = undefined;
    get(`/edit/thumbs?identities=${me.id}&k=6`, { quiet: true }).then((r) => {
      const b = r && r.people && r.people[String(me.id)];
      p.card = ((b && b.thumbs) || []).slice(0, 6);
    }).catch(() => { p.card = []; }).finally(() => { if (bar.pending === p) { p.server = undefined; render(); } });
  }
  // the line is always there, in a slot of one image's height (tools.css .card-line), so the images arriving never push
  // the chooser under it down: while they come it says so, and a person with none to show says that
  function cardLine(p) {
    loadCard(p);
    const card = cardOf(p).slice(0, 4);
    return h('p', { class: 'card-line', title: t('tools.bar.card_hint') }, h('span', { class: 'muted small-text' }, t('tools.bar.card', { name: nameOf(identity()) })), ' ',
      card.length ? h('span', { class: 'part-thumbs' }, card.map((d) => thumbImg(d)))
        : h('span', { class: 'muted small-text' }, p.card === undefined ? t('tools.bar.card_coming') : t('tools.bar.card_none')));
  }
  function body(p, rows) {
    const wrap = h('div', { class: 'pending' });
    if (p.action === 'split') { wrap.append(sessionOf(p)); return wrap; }
    if (p.action === 'split_track') { wrap.append(trackOf(p)); return wrap; }
    const pv = h('div', { class: 'pv-slot' });
    if (p.action === 'not_this') {
      wrap.append(cardLine(p));
      if (!p.choice || p.open) {
        const t0 = Math.min(...rows.map((r) => r.t0).filter((x) => x >= 0));
        const t1 = Math.max(...rows.map((r) => r.t1));
        // the same chooser across re-renders while it is open (chooser.js keptChooser)
        wrap.append(keptChooser(p, 'where', { title: rows.length > 1 ? t('tools.where_many') : t('tools.where_one'),
          about: { tracklets: rows.map((r) => r.id), t0, t1, camera: rows[0] && rows[0].camera, exclude: [identity().id] },
          picked: p.choice, onPick: (c) => { p.choice = c; p.open = false; p.server = undefined; render(); bar.el?.querySelector('.pv-commit:not([disabled])')?.focus(); },
          onCancel: cancel }));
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

  // ---------------------------------------------------------------- the split session, the track split
  function sessionOf(p) {
    if (p.session && !p.session.closed) return p.session.root;
    const r = V.byId(p.targets[0]);
    p.session = openSession({ row: r, identity: identity(), rest: (ids) => V.restDets(ids), ...(p.open || {}),
      onDone: (reply) => done(p, reply), onCancel: () => cancel(),
      onStale: async (S) => { // reload the person; the marks are kept when the tracklet is still what it was
        const keepState = { marks: S.marks, paint: S.paint, labels: S.labels };
        if (V.reread) await V.reread();
        const again = V.byId(r.id);
        drop(p);
        if (!again) { toast(t('tools.sp.gone')); render(); return; }
        bar.openSession(r.id, again.n === r.n ? { restore: keepState } : {});
      } });
    if (p.open && p.open.restore && V.byId(p.targets[0]).n === r.n) Object.assign(p.session, p.open.restore) && p.session.redraw();
    return p.session.root;
  }
  const trackKey = (tr) => (tr ? tr.rows.map((r) => `${r.id}:${r.n}:${r.t0}:${r.t1}`).join(',') : null);
  function trackOf(p) {
    if (!p.view) p.trackKey = trackKey(V.wholeTrack());
    if (!p.view) p.view = trackSplitView({ track: V.wholeTrack(), identity: identity(), rest: (ids) => V.restDets(ids), onDone: (reply) => done(p, reply), onCancel: () => cancel() });
    setTimeout(() => p.view.focusFirst && p.view.focusFirst(), 0);
    return p.view;
  }
  // after any commit of this bar: nothing pending, the selection cleared, the follow-up at the viewer's top
  function done(p, reply) {
    drop(p);
    bar.question = null;
    if (V.marks) V.marks.clear();
    V.clear();
    const card = followUp(reply);
    if (card) { V.topSlot.prepend(card.el); bar.followups = [...(bar.followups || []).filter((x) => x.el.isConnected), card]; }
    render();
    o.onCommitted && o.onCommitted(reply);
  }
  bar.openFollowUps = () => (bar.followups || []).filter((x) => x.el.isConnected && x.open());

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
    if (p.action === 'not_person') return { ...base, action: 'not_person' };
    if (p.action === 'not_sure') return { ...base, action: 'not_sure', identity: identity().id };
    if (p.action === 'not_this') {
      // the rest the person sees as the person is read ONCE per selection: the groups of "what happens to the others"
      // are formed from it, and a re-preview after a choice must name the same groups (docs/REDESIGN.md 15.2)
      const key = targets.join(',');
      if (p.restKey !== key || !(p.rest || []).length) { p.rest = V.restDets(targets); p.restKey = key; } // (read again while none was on the screen yet)
      const rest = p.rest;
      const c = p.choice;
      if (!c) return null;
      const side = { ...base, identity: identity().id, rest, card: cardOf(p).slice(0, 4), others: p.memo.others || {}, others_seen: p.memo.othersSeen || [] };
      if (c.kind === 'unknown') return { ...side, action: 'not_this' };
      if (c.kind === 'new') return { ...side, action: 'belongs', other: { identity: null, tracklets: null, seen: [], new: true } };
      return { ...side, action: 'belongs', other: { identity: c.identity, tracklets: null, seen: (c.thumbs || []).slice(0, 3) } };
    }
    return null;
  }
  // a preview is a copy of what the State would become: valid for ONE request at ONE State version (kit.stateVersion);
  // a newer State or another request asks again (the person's choices - destination, picks, ticks - are in p, kept)
  const keyOf = (body) => `${JSON.stringify(body)}@${stateVersion()}`;
  const current = (key) => typeof key === 'string' && key.endsWith(`@${stateVersion()}`);
  async function fillPreview(slot, p, rows) {
    // a row ticked inside a group of the others is the person's own statement about the image they saw: while no
    // image of it is on the screen any more (folded, scrolled out of the list), it is not stated - said, as the group
    // flow says "N chosen boxes are not on the screen" (docs/REDESIGN.md 15.2)
    const unseen = [...(p.memo.othersTicked || [])].filter((id) => rows.some((r) => r.id === id)
      && !V.el.querySelector(`.img-cell[data-row="${id}"]`));
    if (unseen.length) {
      p.commitNow = null;
      p.why = t('edit.others.ticked_unseen', { count: unseen.length });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'key-why', role: 'alert' }, '⚠ ', p.why, ' ',
        h('button', { type: 'button', class: 'button small', onclick: () => { for (const id of unseen) V.reveal(id, false); render(); } }, t('edit.others.show_ticked'))),
        previewButtons({ ready: false, chooseFirst: p.why, onCommit: () => {}, onCancel: cancel })));
      return;
    }
    if (p.server && !current(p.serverKey)) { p.server = undefined; p.restKey = null; } // the State moved: the rest the person sees, read again
    if (p.action === 'not_this' && p.card === undefined) { // the person's card images are still coming (loadCard)
      p.why = t('keys.why.loading');
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
      return;
    }
    const body = request(p, rows);
    p.commitNow = null; // (set again once THIS request's preview is shown)
    if (!body) {
      p.why = t('tools.pv.choose_first');
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, t('tools.pv.choose_where', { count: rows.length, tracklets: count('tracklets', rows.length) })),
        previewButtons({ ready: false, chooseFirst: t('tools.pv.choose_first'), onCommit: () => {}, onCancel: cancel })));
      return;
    }
    if (p.server === undefined || p.server === null) {
      p.why = t('keys.why.loading');
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
      const key = keyOf(body);
      if (p.server === undefined || p.fetchKey !== key) {
        p.server = null;
        p.fetchKey = key;
        p.fetching = preview(asked({ ...body, accept: false }, p.memo)).then((got) => { if (p.fetchKey === key) { p.server = got; p.serverKey = key; } return got; });
      }
      await p.fetching;
      if (bar.pending !== p || !slot.isConnected || p.fetchKey !== key) return;
    }
    const got = p.server;
    if (!got) return;
    const box = h('div', { class: 'pv', 'aria-live': 'polite' });
    if (got.error) {
      // the preview could not be had (the server failed or was not reached, or it refused the request): said in
      // place, with a way on that keeps the pending edit - ask again, or, when the person changed what happens to the
      // others, ask again with the suggested choices (their own choices may be what the server could not do)
      p.why = t(got.error.code, got.error.values);
      const again = () => { p.server = undefined; render(); };
      const chose = Object.keys(p.memo.others || {}).length > 0;
      box.append(h('p', { class: 'error', role: 'alert' }, p.why),
        h('div', { class: 'pv-buttons' },
          h('button', { type: 'button', class: 'button', onclick: again }, t('tools.pv.again')),
          chose ? h('button', { type: 'button', class: 'button', onclick: () => { p.memo.others = {}; again(); } }, t('tools.pv.again_defaults')) : null,
          h('button', { type: 'button', class: 'button', onclick: cancel }, t('tools.cancel'), kbd('Esc'))));
      fill(slot, box);
      return;
    }
    const pv = got.preview;
    const v = againstView(pv, p.memo, {
      takeOut: true,
      onChange: (how) => { if (how && how.local) { fillPreview(slot, p, rows); return; } p.server = undefined; refresh(p, rows, slot); },
      onNode: (tl) => tl && bar.openSession(tl.tracklet, {}),
      // a row ticked inside a group of the others: that tracklet joins the selection (the edit follows it)
      onTick: (tl) => { if (!V.byId(tl)) return; V.selectMany([tl]); V.reveal(tl, false); },
    });
    const scale = rows.length > 12 ? h('p', { class: 'muted small-text' }, t('tools.pv.scale', { tracks: count('tracks', new Set(rows.map((r) => r.track)).size), cameras: count('cameras', new Set(rows.map((r) => r.camera)).size) })) : null;
    const enter = enterOf(v, () => doCommit(p, body, pv, v)); // the one rule for Enter (never a warning's override)
    p.commitNow = enter.run;
    p.why = enter.why;
    box.append(...[h('p', { class: 'pv-will' }, say(pv.sentence)), scale, v.el].filter(Boolean), previewButtons({
      view: v, splitFirst: v.splitFirst,
      onCommit: () => doCommit(p, body, pv, v), onCancel: cancel,
      onSplitFirst: (offer) => bar.openSession(offer.tracklet, { zoomAt: (offer.between || [])[1] ?? (offer.between || [])[0] ?? null }),
    }));
    fill(slot, box);
  }
  async function refresh(p, rows, slot) {
    const body = request(p, rows);
    if (!body) return;
    const key = keyOf(body);
    const got = await preview(asked({ ...body, accept: false, give_way: [...(p.memo.picks || [])] }, p.memo));
    if (key !== keyOf(body)) return; // the State moved meanwhile: the bar asks again (afterChanged)
    p.server = got;
    p.serverKey = key;
    if (bar.pending === p) fillPreview(slot, p, rows);
  }
  async function doCommit(p, body, pv, v) {
    if (p.busy) return;
    p.busy = true;
    p.saying = pv.sentence;
    render(); // "being saved" from the click on (see render)
    const reply = await commit(asked({ ...body, accept: pv.accept.length ? pv.accept : false, give_way: v.giveWay,
      ...(v.others ? { others: v.others, others_exact: true, others_seen: v.othersSeen || [] } : {}) }, p.memo));
    p.busy = false;
    if (reply.refused) { p.server = { preview: reply.refused }; p.serverKey = keyOf(body); render(); return; }
    if (reply.error) { p.server = { error: reply.error }; p.serverKey = keyOf(body); render(); return; }
    const left = p.suggest ? p.suggest.remaining(new Set(body.targets || [])) : [];
    const leftData = p.suggest ? p.suggest.data : null;
    done(p, reply);
    // look-alikes left unticked are not moved: offered at the top of the viewer, the person decides
    if (left.length) {
      const again = h('p', { class: 'sug-line' }, '💡 ', h('button', { type: 'button', class: 'button small', onclick: () => { again.remove(); lookAgain(left, leftData); } },
        t('tools.sug.remaining', { count: left.length })));
      V.topSlot.append(again);
    }
    if (p.choice && p.choice.kind === 'new') { const named = nameField(Object.values(body.seen || {})[0]?.[0]); if (named) V.topSlot.append(named); }
  }
  // "Look at the remaining N": the same selection on the look-alikes still in the person (as they are now)
  function lookAgain(ids, data) {
    const still = ids.filter((x) => V.byId(x));
    if (!still.length) { toast(t('tools.sug.none_left')); return; }
    const byId = new Map([...data.pre, ...data.more].map((r) => [r.tracklet, r]));
    const rows = still.map((x) => byId.get(x)).filter(Boolean);
    const pre = rows.slice(0, data.caps.tracklets);
    const next = { action: 'not_this', targets: [pre[0].tracklet], choice: null, memo: {}, server: undefined, select: [pre[0].tracklet] };
    if (!start(next)) return;
    V.reveal(pre[0].tracklet, false);
    lookFor(next, pre[0].tracklet, { ...data, pre: pre.slice(1), more: rows.slice(pre.length), listed: [] });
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
      const got = await commit({ level: 'identity', action: 'rename', targets: [info.identity], label });
      if (got && got.answer) box.remove();
    };
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); save(); } });
    const box = h('p', { class: 'rb-name-box' }, input, h('button', { type: 'button', class: 'button small', onclick: save }, t('tools.name_save')));
    return box;
  }

  // ---------------------------------------------------------------- the State moved (kit.afterChanged)
  // after the page has re-read (its own answer elsewhere on the page, an undo, another person, a machine job): the
  // pending edit follows the State. Its targets that are gone leave the selection (the viewer's re-read dropped them);
  // its preview is asked again for what is selected now; a split session whose tracklet changed says so (its marks
  // were made on images that may no longer be its own) and offers to reload. Being saved: left alone (the bar's own
  // commit clears it).
  const off = afterChanged(() => {
    if (!V.el.isConnected) { off(); return; }
    const p = bar.pending;
    if (!p || p.busy || (p.session && p.session.busy) || (p.view && p.view.busy)) return;
    if (p.action === 'split') {
      const r = V.byId(p.targets[0]);
      if (p.session && !p.session.closed && (!r || r.n !== p.session.row.n || r.t0 !== p.session.row.t0 || r.t1 !== p.session.row.t1)) p.session.stale();
      else if (p.session && !p.session.closed) p.session.redraw(); // the same tracklet: its preview asked again
      return;
    }
    if (p.action === 'split_track') { // the track the view was built on, changed: the view goes (only an instant was chosen)
      if (trackKey(V.wholeTrack()) !== p.trackKey) { drop(p); render(); } else if (p.view && p.view.refresh) p.view.refresh();
      return;
    }
    const now = V.selected().map((r) => r.id);
    if (!now.length) { drop(p); render(); return; }
    if (!sameTargets(p, { targets: now })) p.targets = now;
    if (!current(p.serverKey) && !current(p.fetchKey)) render();
  });

  // ---------------------------------------------------------------- keys (keys.js): question > bar
  layer({ scope: 'question', el: V.el, when: () => Boolean(bar.question), keys: [
    { keys: ['Enter', 'Escape'], label: 'tools.bar.keep', run: () => { keep(); return true; } },
    { keys: ['D'], label: 'tools.bar.discard', run: () => { discard(); return true; } },
  ] });
  layer({ scope: 'bar', el: V.el, when: () => V.sel.size > 0 || Boolean(bar.pending), keys: [
    { keys: ['1'], label: 'edit.tracklet.not_this', on: () => V.sel.size > 0, run: () => { choose('not_this'); return true; } },
    { keys: ['2'], label: 'edit.tracklet.not_person', on: () => V.sel.size > 0, run: () => { choose('not_person'); return true; } },
    { keys: ['3'], label: 'edit.tracklet.split', on: () => V.sel.size > 0, run: () => { choose('split'); return true; } },
    { keys: ['4'], label: 'edit.tracklet.not_sure', on: () => Boolean(o.prompt) && V.sel.size > 0, run: () => { choose('not_sure'); return true; } },
    // Enter does the pending edit; while it cannot (where to first, the preview still coming or refused, a link to pick,
    // being saved) it says why next to the bar's buttons (p.why: the state the preview shows)
    // (a split session has its own Enter; a whole-track split's view holds its own commitNow / why: tracksplit.js)
    { keys: ['Enter'], label: 'help.keys.enter', on: () => Boolean(bar.pending && bar.pending.action !== 'split'),
      at: () => (bar.el && (bar.el.querySelector('.pv-buttons') || bar.el)) || null,
      why: () => { const p = bar.pending.action === 'split_track' ? bar.pending.view || {} : bar.pending; return p.busy ? t('keys.why.saving') : p.commitNow ? null : p.why || t('keys.why.loading'); },
      run: () => { (bar.pending.action === 'split_track' ? bar.pending.view : bar.pending).commitNow(); return true; } },
    { keys: ['Escape'], label: 'help.keys.esc', run: () => cancel() },
  ] });
  return bar;
}

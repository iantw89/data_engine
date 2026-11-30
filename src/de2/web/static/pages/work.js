// Work: the prompts (docs/REDESIGN.md 12.4 / 12.7). A prompt is ONE sentence + the same tool as the Person page,
// focused on the objects in question + its own "nothing (more) wrong here" answer + Not sure / Skip.
// RULE 1: a prompt ends when its question is SETTLED in the stored state, never because something was committed.
// After ANY commit or undo made while a prompt is open (from any tool, key or popup of the page: kit.commit carries the
// prompt as the answer's context) the page asks the server about THAT prompt (GET prompt/status): settled -> the next
// prompt (after the follow-up of the last answer, "Where do these go?", when one is still open); not settled -> the
// same prompt stays, refreshed in place from the state (its open part only; scroll, selection, folds and an open
// split session kept). An undo that re-opens a prompt brings it back.
// Kinds: compare (Same / Not the same / Not sure per card; "None of the others is <name>"), change (the split session
// on the tracklet, zoomed at the suggested place; "One person all the way"), person ("Yes, a person" / "Not a
// person"), purity (the person view with the suspect tracklets pre-selected; "They are all <name>" / Not this person),
// one detection (?det=<id>, for testing). A prompt by id: ?prompt=<id> (GET prompt/show).
import { warmCrops } from '../crop.js';
import {
  clock, commit, count, ctx, fill, get, h, kbd, keepPlace, loadCatalogue, nameOf, onChanged, post, preview, say, setContext, span, t, timings, toast,
} from '../tools/kit.js';
import { actOnImage, imageCell } from '../tools/detection.js';
import { trackClass } from '../tools/viewer.js';
import { host, viewerWithBar } from '../tools/someone.js';
import { againstView, previewButtons } from '../tools/preview.js';
import { helpSheet, layer } from '../tools/keys.js';
import { noteRecent, showRecent } from '../tools/answers.js';
import { sessionFor } from '../tools/registry.js';
import { modal } from '../popup.js';

const GUIDE_KEY = 'de2.work.guide.v2';
let detach = null;

export async function render(main, context) {
  if (detach) detach();
  setContext({ recording: context.recording, admin: context.dev || (context.user && context.user.role === 'admin'), user: context.user, prompt: null });
  const root = h('div', { class: 'tools work-page' }, h('p', { class: 'muted' }, t('app.loading')));
  main.append(root);
  const params = new URLSearchParams(location.search);
  const W = { prompt: null, upcoming: null, progress: null, view: null, settled: null, timer: null, wanted: params.get('prompt'), det: params.get('det'), seq: 0 };
  const head = h('div', { class: 'work-top' });
  const banner = h('div', { class: 'work-banner', 'aria-live': 'polite' });
  const body = h('div', { class: 'prompt' });
  try {
    const [people] = await Promise.all([get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null), loadCatalogue()]);
    setContext({ hz: (people && people.timeline && people.timeline.hz) || 10, seconds: (people && people.timeline && people.timeline.seconds) || 600 });
  } catch (_) { /* the prompt still loads */ }
  fill(root, head, banner, body);
  showRecent();

  const personData = (id) => get(`/edit/person/${id}?per=6`, { quiet: true });

  // ---------------------------------------------------------------- loading prompts
  async function load(reply = null) {
    clearTimeout(W.timer);
    let data = reply;
    try {
      if (!data && W.det) data = { ready: true, prompt: { kind: 'detection', id: `detection:${W.det}`, det: Number(W.det) }, progress: null };
      else if (!data && W.wanted) {
        const got = await get(`/prompt/show?id=${encodeURIComponent(W.wanted)}`, { quiet: true });
        data = { ready: true, prompt: got.prompt, progress: null };
      } else if (!data) data = await get('/prompt/next', { quiet: true });
    } catch (err) {
      W.wanted = null;
      data = await get('/prompt/next', { quiet: true }).catch(() => ({ ready: false, status: {} }));
    }
    if (W.wanted || W.det) try { history.replaceState(null, '', location.pathname); } catch (_) { /* ignore */ }
    W.wanted = null;
    W.det = null;
    if (!data.ready) {
      drawHead(data.status);
      fill(body, h('p', { class: 'muted getting-ready' }, t('tools.work.getting_ready', { stage: t(`tools.work.stage.${(data.status && data.status.stage) || 'waiting'}`) }),
        data.status && data.status.total ? ` (${data.status.done}/${data.status.total})` : ''));
      W.timer = setTimeout(() => load(), 2000);
      return;
    }
    show(data.prompt, data);
  }
  async function show(p, data = {}) {
    W.seq += 1;
    W.prompt = p || null;
    ctx.prompt = p && p.kind !== 'detection' ? { id: p.id, kind: p.kind } : null;
    W.view = null;
    W.settled = null;
    fill(banner);
    W.upcoming = data.upcoming || null;
    if (data.progress) W.progress = data.progress;
    drawHead();
    const started = performance.now();
    window.scrollTo(0, 0);
    await draw();
    timings.push({ what: `prompt ${p ? p.kind : 'none'}`, ms: Math.round(performance.now() - started) });
    preload(W.upcoming);
  }
  // the next prompt's images, so that it appears at once
  function preload(p) {
    if (!p || !p.targets) return;
    const dets = [...(p.targets.seen || []).map((d) => d.det), ...(p.targets.candidates || []).flatMap((c) => c.seen.map((d) => d.det))];
    warmCrops(ctx.recording, dets.slice(0, 60), 'small');
  }
  function drawHead() {
    const pr = W.progress;
    fill(head,
      h('span', { class: 'muted small-text' }, pr ? t('tools.work.progress', { people: pr.people ?? 0, share: `${((pr.settled_share ?? 0) * 100).toFixed(1)}%` }) : ''),
      h('span', { class: 'work-buttons' },
        h('button', { type: 'button', class: 'linkish', onclick: guide }, t('tools.work.how')),
        h('button', { type: 'button', class: 'linkish', onclick: () => helpSheet() }, t('help.keys.title'), kbd('?'))));
  }
  async function draw() {
    const p = W.prompt;
    if (!p) {
      const pr = W.progress;
      fill(body, h('h1', { class: 'question-text' }, t('tools.work.nothing_left')),
        pr ? h('p', {}, t('tools.work.progress', { people: pr.people ?? 0, share: `${((pr.settled_share ?? 0) * 100).toFixed(1)}%` })) : null,
        h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('tools.work.to_people'))));
      return;
    }
    fill(body, h('p', { class: 'muted' }, t('app.loading')));
    const seq = W.seq;
    try {
      const make = { compare: comparePrompt, change: changePrompt, person: personPrompt, purity: purityPrompt, detection: detectionPrompt }[p.kind];
      const view = await make(p);
      if (seq !== W.seq) return;
      W.view = view;
    } catch (err) {
      if (seq !== W.seq) return;
      fill(body, h('p', { class: 'error' }, t(err.code || 'error.internal', err.values || {})), bottom());
    }
  }

  // ---------------------------------------------------------------- rule 1: is the prompt settled?
  let checking = null;
  async function check(reply = null) {
    const p = W.prompt;
    if (!p || p.kind === 'detection' || W.settled) return;
    const seq = W.seq;
    const people = p.kind === 'compare' ? [p.targets.identity, ...p.targets.candidates.map((c) => c.identity)].join(',') : '';
    let got;
    try { got = await get(`/prompt/status?id=${encodeURIComponent(p.id)}${people ? `&people=${people}` : ''}`, { quiet: true }); } catch (_) { return; }
    if (seq !== W.seq) return;
    if (got.settled) { settled(got.why, reply); return; }
    W.prompt = got.prompt;
    ctx.prompt = { id: got.prompt.id, kind: got.prompt.kind };
    if (W.view && W.view.refresh) await keepPlace(() => W.view.refresh(got.prompt));
  }
  // settled: the next prompt, unless the follow-up of the last answer ("Where do these go?") is still open on the page
  function settled(why, reply = null) {
    W.settled = { why };
    // the answer just given has a follow-up (its card is put under the edit right after this check), or an earlier one
    // is still open
    const coming = Boolean(reply && (reply.follow_up_pending || (reply.follow_up || []).length));
    const open = coming || (W.view && W.view.viewers ? W.view.viewers() : []).some((V) => V.bar && V.bar.openFollowUps().length);
    if (!open) { load(); return; }
    fill(banner, h('div', { class: 'settled-line' }, h('span', {}, '✓ ', t('tools.work.settled'), ' ', why ? h('span', { class: 'muted' }, t(why)) : null),
      h('button', { type: 'button', class: 'button primary', onclick: () => load() }, t('tools.work.next'), kbd('Enter'))));
    banner.scrollIntoView({ block: 'nearest' });
  }
  const off = onChanged(async (info) => {
    if (!root.isConnected) return;
    if (info && info.undo) {
      const again = info.undo.prompt;
      if (again && (!W.prompt || again !== W.prompt.id)) { // the undone answer's prompt: back, if its question is open again
        let got = null;
        try { got = await get(`/prompt/status?id=${encodeURIComponent(again)}`, { quiet: true }); } catch (_) { got = null; }
        if (got && !got.settled && got.prompt) { await show(got.prompt); return; }
      }
      if (W.settled) { W.settled = null; fill(banner); }
    }
    if (checking) await checking;
    checking = check(info && info.reply);
    await checking;
    checking = null;
  });

  // ---------------------------------------------------------------- shared parts
  async function notSure() {
    const reply = await post('/prompt/unsure', { prompt: W.prompt.id }, { quiet: true }).catch((err) => { toast(t(err.code || 'error.internal', err.values || {}), 'error'); return null; });
    if (!reply) return;
    noteRecent({ code: 'tools.work.noted_unsure', values: { sentence: say(W.prompt.sentence) } });
    await load(reply);
  }
  async function skip() {
    if (W.prompt.kind === 'detection') { await load(); return; }
    const reply = await post('/prompt/skip', { prompt: W.prompt.id }, { quiet: true }).catch(() => null);
    noteRecent({ code: 'tools.work.noted_skip', values: { sentence: say(W.prompt.sentence) } });
    await load(reply);
  }
  function bottom(extra = [], { unsure = true } = {}) {
    return h('div', { class: 'answer-bar' }, ...extra,
      unsure ? h('button', { type: 'button', class: 'button', onclick: () => notSure() }, kbd('4'), t('edit.tracklet.not_sure')) : null,
      h('button', { type: 'button', class: 'button', onclick: skip }, kbd('N'), t('tools.work.skip')));
  }
  function sentence(p) { return h('h1', { class: 'question-text', tabindex: '-1' }, say(p.sentence)); }
  // a person's tracks as one bar on the recording's time; `mark`: an instant to point at
  function mini(data, mark = null) {
    const bar = h('div', { class: 'tl-bars mini' });
    const total = Math.max(1, ctx.seconds * ctx.hz);
    for (const tr of data.tracks || []) {
      const b = h('span', { class: `tl-bar ${trackClass(tr.k)}`, title: span(tr.t0, tr.t1) });
      b.style.left = `${(100 * tr.t0) / total}%`;
      b.style.width = `${(100 * Math.max(1, tr.t1 - tr.t0)) / total}%`;
      bar.append(b);
    }
    if (mark !== null && mark !== undefined) { const m = h('span', { class: 'mini-mark', title: clock(mark) }); m.style.left = `${(100 * mark) / total}%`; bar.append(m); }
    return bar;
  }
  // a prompt's viewer: the Person page's viewer + edit bar; this page decides what a commit means (rule 1)
  function promptViewer(data, opts = {}) {
    const V = viewerWithBar(data, { prompt: true, onCommitted: () => {}, ...opts });
    host(V.el, { identity: () => V.person.id, viewer: () => V });
    return V;
  }
  async function reread(V) { try { V.setData(await personData(V.person.id)); } catch (_) { /* gone: the status check redraws */ } }

  // ---------------------------------------------------------------- (a) compare
  async function comparePrompt(first) {
    let p = first;
    const st = { answers: new Map(), open: new Map(), focus: 0, memo: {}, pv: null, body: null };
    const view = { viewers: () => [...st.open.values()].filter(Boolean) };
    const doneBtn = h('button', { type: 'button', class: 'button big primary', onclick: () => doCompare() }, t('tools.work.done'), kbd('Enter'));
    const restBtn = h('button', { type: 'button', class: 'button', onclick: () => restNot() }, kbd('⇧X'), '');
    async function openViewer(id) {
      if (st.open.get(id)) return st.open.get(id);
      const V = promptViewer(await personData(id));
      st.open.set(id, V);
      return V;
    }
    async function paint() {
      const refId = p.targets.identity;
      const cands = p.targets.candidates;
      const ids = [refId, ...cands.map((c) => c.identity)];
      const briefs = await get(`/edit/thumbs?identities=${ids.join(',')}&k=5`, { quiet: true });
      for (const [id, V] of [...st.open]) if (V && !ids.includes(id)) st.open.delete(id);
      const ref = briefs.people[String(refId)] || { thumbs: [], label: null, n: 0, t0: 0, t1: 0, cameras: [] };
      const refName = nameOf({ identity: refId, label: ref.label });
      restBtn.lastChild.textContent = t('tools.work.rest_not', { name: refName });
      const foldable = (card, id, slotClass) => {
        const V = st.open.get(id);
        if (V) card.append(h('div', { class: slotClass }, V.el));
        host(card, { identity: id, viewer: () => st.open.get(id) || null, unfold: async () => { const v = await openViewer(id); await paint(); return v; } });
        return card;
      };
      const closer = (id) => h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(st.open.has(id)),
        onclick: async () => { if (st.open.has(id)) st.open.delete(id); else await openViewer(id); paint(); } }, st.open.has(id) ? t('tools.work.closer_hide') : t('tools.work.closer'));
      const refCard = foldable(h('div', { class: 'ref-card', 'data-identity': String(refId) },
        h('div', {}, h('strong', {}, refName), h('div', { class: 'muted small-text' }, `${span(ref.t0, ref.t1)} · ${count('cameras', (ref.cameras || []).length)} · ${count('dets', ref.n)}`), closer(refId)),
        h('div', { class: 'ch-thumbs' }, (ref.thumbs || []).slice(0, 5).map((d) => imageCell(d, 'small')))), refId, 'cand-view ref-view');
      const list = h('div', { class: 'cand-list' });
      cands.forEach((c, k) => {
        const a = st.answers.get(c.identity);
        const b = briefs.people[String(c.identity)] || {};
        const btn = (v, label, key) => h('button', { type: 'button', class: `button${a === v ? ' primary' : ''}`, 'aria-pressed': String(a === v),
          onclick: () => { mark(c.identity, v); st.focus = k; paint(); } }, label, kbd(key));
        const card = h('div', { class: `cand${a === 'yes' ? ' state-in' : a === 'no' ? ' state-out' : ''}${st.focus === k ? ' focus' : ''}`, 'data-k': String(k), 'data-identity': String(c.identity) },
          h('div', { class: 'cand-head' },
            h('span', { class: 'candidate-n' }, String(k + 1)),
            h('span', { class: 'ch-thumbs' }, c.seen.map((d) => d.det).slice(0, 4).map((d) => imageCell(d, 'small'))),
            h('span', { class: 'ch-who' }, h('strong', {}, nameOf({ identity: c.identity, label: b.label })),
              h('small', {}, b.t0 !== undefined ? `${span(b.t0, b.t1)} · ${count('dets', b.n)}` : ''),
              c.kind === 'tracklet' ? h('small', { class: 'muted' }, t('tools.work.one_tracklet')) : null),
            h('span', { class: 'cand-acts' }, btn('yes', t('tools.work.same'), 'Y'), btn('no', t('tools.work.not_same'), 'X'), btn('unsure', t('edit.tracklet.not_sure'), 'Q'),
              closer(c.identity))));
        list.append(foldable(card, c.identity, 'cand-view'));
      });
      const stake = p.reason ? Math.min(ref.n || Infinity, ...cands.map((c) => (briefs.people[String(c.identity)] || {}).n ?? Infinity)) : 0;
      const why = p.reason ? h('p', { class: 'suspect-why' }, '⚠ ', t(`tools.work.suspect.${p.reason}`), ' ',
        h('span', { class: 'muted' }, t('tools.work.suspect_stake', { dets: count('dets', Number.isFinite(stake) ? stake : 0) }))) : null;
      const pvSlot = h('div', { class: 'pv-slot' });
      fill(body, sentence(p), why, refCard, list, pvSlot, bottom([doneBtn, restBtn]));
      drawPreview(pvSlot);
    }
    function mark(id, v) { st.answers.set(id, st.answers.get(id) === v ? undefined : v); st.pv = null; }
    function restNot() { for (const c of p.targets.candidates) if (!st.answers.get(c.identity)) st.answers.set(c.identity, 'no'); st.pv = null; paint(); }
    function requests() {
      const out = [];
      for (const c of p.targets.candidates) {
        const a = st.answers.get(c.identity);
        if (!a) continue;
        const action = a === 'yes' ? 'same_as' : a === 'no' ? 'apart' : 'not_sure';
        out.push({ level: 'identity', action, targets: [c.identity], seen: c.seen.map((d) => d.det),
          other: { identity: p.targets.identity, tracklets: null, seen: p.targets.seen.map((d) => d.det) } });
      }
      return out;
    }
    async function drawPreview(slot) {
      const reqs = requests();
      doneBtn.disabled = true;
      st.body = null;
      if (!reqs.length) { fill(slot, h('p', { class: 'muted small-text' }, t('tools.work.mark_first', { count: p.targets.candidates.length }))); return; }
      const body2 = { requests: reqs };
      if (!st.pv) st.pv = await preview({ ...body2, accept: false, give_way: [...(st.memo.picks || [])] });
      const got = st.pv;
      if (!slot.isConnected) return;
      if (got.error) { fill(slot, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, st.memo, { onChange: () => { st.pv = null; drawPreview(slot); } });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el));
      doneBtn.disabled = !v.ready;
      st.body = { ...body2, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay };
      if (v.commitText) doneBtn.firstChild.textContent = v.commitText;
    }
    async function doCompare() {
      if (!st.body || st.busy) return;
      st.busy = true;
      const reply = await commit(st.body);
      st.busy = false;
      if (reply.refused) { st.pv = { preview: reply.refused }; paint(); return; }
      if (reply.error) { st.pv = { error: reply.error }; paint(); }
      // committed: the status check (onChanged) settles the prompt or refreshes it with what is left undecided
    }
    view.refresh = async (q) => {
      // the same question, formed again from the state: marks kept per card (a person may come back under another
      // number: `was` is its card's place before), open viewers read again
      const before = p.targets.candidates;
      const moved = new Map();
      for (const c of q.targets.candidates) {
        const old = c.was ? before[c.was - 1] : before.find((x) => x.identity === c.identity);
        if (old && st.answers.has(old.identity)) moved.set(c.identity, st.answers.get(old.identity));
      }
      st.answers = moved;
      st.pv = null;
      p = q;
      st.focus = Math.min(st.focus, Math.max(0, q.targets.candidates.length - 1));
      await Promise.all([...st.open.values()].filter(Boolean).map((V) => reread(V)));
      await paint();
    };
    view.keys = [
      { keys: ['1', '2', '3', '4', '5', '6', '7', '8'], label: 'tools.work.k_card', run: (e) => {
        const k = Number(e.key);
        if (k > p.targets.candidates.length) return e.key === '4' ? false : true;
        st.focus = k - 1;
        paint();
        return true;
      } },
      { keys: ['Y', 'X', 'Q'], label: 'tools.work.k_compare', run: (e) => {
        const v = { Y: 'yes', X: 'no', Q: 'unsure' }[e.key.toUpperCase()];
        const c = p.targets.candidates[st.focus];
        if (!c) return false;
        mark(c.identity, v);
        if (st.focus < p.targets.candidates.length - 1) st.focus += 1;
        paint();
        return true;
      } },
      { keys: ['Shift+X'], label: 'tools.work.k_rest', run: () => { restNot(); return true; } },
      { keys: ['Enter'], label: 'tools.work.k_done', run: (e) => { if (e.target.closest && e.target.closest('button, a')) return false; if (doneBtn.disabled) return false; doCompare(); return true; } },
    ];
    await paint();
    return view;
  }

  // ---------------------------------------------------------------- (b) change: the split session in the viewer
  async function changePrompt(p) {
    const tl = p.targets.tracklets[0];
    const data = await personData(p.targets.identity);
    const V = promptViewer(data, { openTracks: [] });
    const row = V.byId(tl);
    if (!row) throw Object.assign(new Error('stale'), { code: 'edit.stale' });
    V.open.add(row.track);
    V.reveal(tl, false);
    const at = () => (W.prompt.focus && W.prompt.focus.at ? W.prompt.focus.at : null);
    const why = () => (W.prompt.focus && W.prompt.focus.reasons && W.prompt.focus.reasons.length ? W.prompt.focus.reasons.map((r) => say(r)).join(' ') : null);
    const openIt = () => V.bar.openSession(tl, { zoomAt: at() ? at().det : null, why: why() });
    const ctxBox = h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, t('tools.work.context_change', { name: nameOf(data.person) })), mini(data, at() ? at().t : null));
    const yes = h('button', { type: 'button', class: 'button big', onclick: () => onePerson() }, kbd('Y'), t('tools.sp.no_change'));
    fill(body, sentence(p), ctxBox, V.el, bottom([yes]));
    openIt();
    function onePerson() {
      const S = sessionFor(tl);
      if (S && S.onePerson()) return true;
      if (S) { toast(t('tools.work.y_session')); return true; }
      const r = V.byId(tl); // no split open (it was discarded): the statement itself
      if (!r) return false;
      commit({ level: 'tracklet', action: 'one_person', targets: [tl], seen: { [tl]: r.samples.slice(0, 6) } }, { toastErrors: true });
      return true;
    }
    return {
      viewers: () => [V],
      refresh: async () => { await reread(V); if (!V.bar.pending && V.byId(tl)) openIt(); },
      keys: [{ keys: ['Y'], label: 'tools.work.k_one_person', run: () => onePerson() }],
    };
  }

  // ---------------------------------------------------------------- (c) person
  async function personPrompt(p) {
    const tl = p.targets.tracklets[0];
    const data = await personData(p.targets.identity);
    const V = promptViewer(data, { openTracks: data.tracks.map((x) => x.k) });
    const seen = () => W.prompt.targets.seen.map((d) => d.det);
    const strip = h('div', { class: 'crops person-crops' });
    const drawStrip = () => fill(strip, seen().map((d) => imageCell(d, 'thumb', { row: tl })));
    drawStrip();
    // "yes, a person": the images shown are fine (a statement the state keeps: it settles the prompt)
    const yes = () => commit({ level: 'detection', action: 'fine', targets: seen() }, { toastErrors: true });
    const no = () => {
      const shown = [...new Set([...seen(), ...[...V.el.querySelectorAll(`.img-cell[data-row="${tl}"]`)].map((c) => Number(c.dataset.det))])];
      return commit({ level: 'tracklet', action: 'not_person', targets: [tl], seen: { [tl]: shown } }, { toastErrors: true });
    };
    const more = h('details', { class: 'work-more' }, h('summary', {}, t('tools.work.whole_tracklet')), V.el);
    const wrap = h('div', { class: 'person-prompt' }, strip, more);
    host(wrap, { identity: data.person.id, viewer: () => (more.open ? V : null), unfold: async () => { more.open = true; return V; } });
    fill(body, sentence(p), h('p', { class: 'muted small-text' }, t('tools.work.person_how')), wrap,
      bottom([h('button', { type: 'button', class: 'button big primary', onclick: yes }, kbd('Y'), t('tools.work.is_person')),
        h('button', { type: 'button', class: 'button big', onclick: no }, kbd('2'), t('edit.tracklet.not_person'))]));
    return {
      viewers: () => [V],
      refresh: async () => { drawStrip(); await reread(V); },
      keys: [{ keys: ['Y'], label: 'tools.work.is_person', run: () => { yes(); return true; } },
        { keys: ['2'], label: 'edit.tracklet.not_person', run: () => { if (V.sel.size) return false; no(); return true; } }],
    };
  }

  // ---------------------------------------------------------------- (d) purity: some tracklets may be someone else
  async function purityPrompt(p) {
    const data = await personData(p.targets.identity);
    const V = promptViewer(data, { openTracks: [] });
    const name = nameOf(data.person);
    const how = h('p', { class: 'muted small-text' });
    const pv = h('div', { class: 'pv-slot' });
    // the suspects pre-selected and unfolded, the rest one line each; with `data` (a refresh) ONE redraw of the viewer
    function select(q, data = null) {
      const sus = q.targets.tracklets.filter((x) => V.byId(x));
      V.marks = new Map(sus.map((x) => [x, 'pre']));
      V.revealMany(sus, !data);
      V.sel = new Set(sus);
      if (data) V.setData(data); else V.paintSelection();
      V.bar.selectionChanged();
      fill(how, t('tools.work.purity_how', { name, count: count('tracklets', sus.length) }));
      return sus;
    }
    let sus = select(p);
    if (!sus.length) throw Object.assign(new Error('stale'), { code: 'edit.stale' });
    const allThem = async () => {
      const ids = [...V.sel].filter((x) => sus.includes(x));
      if (!ids.length) return;
      const seen = Object.fromEntries(ids.map((x) => [x, [...V.el.querySelectorAll(`.img-cell[data-row="${x}"]`)].map((c) => Number(c.dataset.det)).slice(0, 6)]));
      for (const x of ids) if (!seen[x].length) seen[x] = V.byId(x).samples.slice(0, 1);
      const req = { level: 'tracklet', action: 'all_this', targets: ids, seen, identity: data.person.id, rest: V.restDets(ids) };
      const got = await preview({ ...req, accept: false });
      if (got.error) { fill(pv, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, {}, { onChange: () => {} });
      const similar = W.prompt.targets.similar;
      const unlike = similar !== null && similar !== undefined && !(got.preview.against || []).some((x) => x.kind === 'looks_different')
        ? h('div', { class: 'against geometry' }, h('p', { class: 'warn' }, '⚠ ', t('tools.pv.looks_different', { similar }))) : null;
      fill(pv, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), unlike, v.el,
        previewButtons({ ready: v.ready, onCommit: async () => {
          const reply = await commit({ ...req, accept: got.preview.accept.length ? got.preview.accept : true });
          if (reply.error) fill(pv, h('p', { class: 'error' }, t(reply.error.code, reply.error.values)));
          else fill(pv);
        }, onCancel: () => fill(pv) })));
    };
    fill(body, sentence(p), how, pv,
      bottom([h('button', { type: 'button', class: 'button big', onclick: () => V.bar.choose('not_this') }, kbd('1'), t('edit.tracklet.not_this')),
        h('button', { type: 'button', class: 'button big primary', onclick: allThem }, kbd('Y'), t('tools.work.all_them', { name }))]),
      V.el);
    return {
      viewers: () => [V],
      refresh: async (q) => {
        let data;
        try { data = await personData(V.person.id); } catch (_) { return; }
        if (!V.bar.pending) sus = select(q, data); else { V.setData(data); sus = q.targets.tracklets; }
      },
      keys: [{ keys: ['Y'], label: 'tools.work.k_all_them', run: () => { allThem(); return true; } }],
    };
  }

  // ---------------------------------------------------------------- (e) one detection
  async function detectionPrompt(p) {
    const det = p.det;
    const step = await get(`/edit/step?det=${det}&by=0`, { quiet: true });
    const [strip, info] = await Promise.all([
      get(`/edit/strip?tracklet=${step.tracklet}&lo=${Math.max(0, step.i - 4)}&hi=${Math.min(step.n - 1, step.i + 4)}&n=9`, { quiet: true }),
      get(`/edit/someone-else?det=${det}`, { quiet: true }),
    ]);
    const data = info.identity !== null ? await personData(info.identity) : null;
    const big = imageCell(det, 'main', { row: step.tracklet });
    big.classList.add('asked', 'big');
    const neighbours = h('ol', { class: 'strip work-strip ring-strip' }, strip.dets.map((d) => h('li', { class: 'strip-cell' }, imageCell(d.det, 'small', { row: step.tracklet, ring: d.det === det }))));
    const verdictBtn = (id) => {
      const a = ctx.catalogue.actions.detection.find((x) => x.id === id);
      return h('button', { type: 'button', class: 'button big', onclick: () => actOnImage(det, id, big) }, kbd(a.key), t(a.label));
    };
    fill(body,
      h('h1', { class: 'question-text' }, t('tools.work.det_q')),
      h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, t('tools.work.det_where', { camera: info.camera, time: clock(step.t), name: data ? nameOf(data.person) : '–' })), data ? mini(data, step.t) : null),
      h('div', { class: 'det-layout' }, big, h('div', { class: 'det-side' }, h('p', { class: 'muted small-text' }, t('tools.work.neighbours')), neighbours,
        h('p', { class: 'muted small-text' }, t('tools.work.keys_hint')))),
      bottom(['fine', 'bad_pose', 'not_object', 'mixed', 'unusable'].map(verdictBtn), { unsure: false }));
    return { viewers: () => [], keys: [] };
  }

  // ---------------------------------------------------------------- the guide (first visit, and on demand)
  function guide() {
    const box = h('dialog', { class: 'panel-dialog guide', 'aria-label': t('tools.work.guide_title') },
      h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('tools.work.guide_title')), h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
      h('ol', { class: 'guide-steps' }, ['prompt', 'act', 'preview', 'undo', 'look', 'keys'].map((k) => h('li', {}, t(`tools.work.guide.${k}`)))),
      h('div', { class: 'actions' }, h('button', { type: 'button', class: 'button primary', onclick: () => box.close() }, t('tools.work.guide_ok'))));
    modal(box);
  }
  try { if (!localStorage.getItem(GUIDE_KEY)) { localStorage.setItem(GUIDE_KEY, '1'); setTimeout(guide, 300); } } catch (_) { /* storage blocked */ }

  // ---------------------------------------------------------------- the prompt's keys (keys.js, scope prompt)
  const keys = layer({ scope: 'prompt', el: root, when: () => Boolean(W.prompt) || Boolean(W.settled), keys: [
    { keys: ['Enter'], label: 'tools.work.next', run: (e) => { if (!W.settled || (e.target.closest && e.target.closest('button, a'))) return false; load(); return true; } },
    { keys: ['1', '2', '3', '4', '5', '6', '7', '8', 'Y', 'X', 'Q', 'Shift+X'], label: null, show: false, run: (e) => {
      if (W.settled) return false;
      for (const b of (W.view && W.view.keys) || []) {
        if (b.keys.some((k) => (k.startsWith('Shift+') ? e.shiftKey && e.key.toUpperCase() === k.slice(6) : !e.shiftKey && e.key.toUpperCase() === k))) {
          if (b.run(e) !== false) return true;
        }
      }
      if ((e.key === '4' || (e.key.toUpperCase() === 'Q' && W.prompt && W.prompt.kind !== 'compare')) && W.prompt && W.prompt.kind !== 'detection') { notSure(); return true; }
      return false;
    } },
    { keys: ['N'], label: 'tools.work.k_skip', run: () => { if (!W.prompt) return false; skip(); return true; } },
    { keys: ['4'], label: 'tools.work.k_unsure', run: () => false },
  ] });
  // the sheet lists the current prompt's own keys too
  const shown = layer({ scope: 'prompt', el: root, when: () => Boolean(W.view && W.view.keys && W.view.keys.length), keys: [] });
  Object.defineProperty(shown.L, 'keys', { get: () => ((W.view && W.view.keys) || []).map((b) => ({ ...b, run: () => false })) });

  detach = () => { off(); keys.remove(); shown.remove(); clearTimeout(W.timer); ctx.prompt = null; detach = null; };
  window.__de2 = { W, timings };
  await load();
}

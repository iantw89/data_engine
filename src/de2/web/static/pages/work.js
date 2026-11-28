// Work: the prompts (docs/REDESIGN.md 12.4). A prompt is ONE sentence + the same tool as the Person page, focused on
// the objects in question + Not sure / Skip; after an answer the result line with Undo (Z) and the next prompt
// (GET prompt/next: leverage order, the sticky reference and the skip / not-sure memory are the server's).
// Kinds: compare ("Which of these N are the same person as <name>?"), change ("Does this tracklet change person?"),
// person ("Is this a person?") and one detection (the layout exists; reachable as ?det=<id> for testing). A prompt by
// id: ?prompt=<id> (GET prompt/show). Every answer goes through edit/* with `prompt` = the prompt's id; Not sure and
// Skip through prompt/unsure and prompt/skip.
import { warmCrops } from '../crop.js';
import {
  clock, commit, count, ctx, fill, get, h, helpSheet, kbd, loadCatalogue, nameOf, onChanged, post, preview, results, say,
  setContext, span, t, timings, toast, typing, undo,
} from '../tools/kit.js';
import { imageCell, setSomeoneElse, setVerdict } from '../tools/detection.js';
import { createViewer, trackClass } from '../tools/viewer.js';
import { createEditBar } from '../tools/editbar.js';
import { againstView, previewButtons } from '../tools/preview.js';
import { splitView } from '../tools/split.js';
import { modal } from '../popup.js';

const GUIDE_KEY = 'de2.work.guide.v2';
let detach = null;

export async function render(main, context) {
  if (detach) detach();
  setContext({ recording: context.recording, admin: context.dev || (context.user && context.user.role === 'admin'), user: context.user });
  const root = h('div', { class: 'tools work-page' }, h('p', { class: 'muted' }, t('app.loading')));
  main.append(root);
  const params = new URLSearchParams(location.search);
  const W = { prompt: null, upcoming: null, progress: null, status: null, state: null, keys: null, persons: new Map(), timer: null, wanted: params.get('prompt'), det: params.get('det') };
  const head = h('div', { class: 'work-top' });
  const body = h('div', { class: 'prompt' });
  let started = performance.now();
  try {
    const [people] = await Promise.all([get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null), loadCatalogue()]);
    setContext({ hz: (people && people.timeline && people.timeline.hz) || 10, seconds: (people && people.timeline && people.timeline.seconds) || 600 });
  } catch (_) { /* the prompt still loads */ }
  fill(root, head, body);

  async function personData(id) {
    if (W.persons.has(id)) return W.persons.get(id);
    const p = get(`/edit/person/${id}?per=6`, { quiet: true });
    W.persons.set(id, p);
    p.catch(() => W.persons.delete(id));
    return p;
  }
  onChanged(() => { W.persons.clear(); });

  // ---------------------------------------------------------------- loading prompts
  async function load(reply = null, { keep = false } = {}) {
    clearTimeout(W.timer);
    const was = keep && W.prompt ? { id: W.prompt.id, state: W.state } : null;
    W.state = null;
    W.keys = null;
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
    if (W.wanted || W.det) try { history.replaceState(null, '', location.pathname); } catch (_) { /* ignore */ }  // answered once: the URL no longer names it
    W.wanted = null;
    W.det = null;
    if (!data.ready) {
      drawHead(null, data.status);
      fill(body, h('p', { class: 'muted getting-ready' }, t('tools.work.getting_ready', { stage: t(`tools.work.stage.${(data.status && data.status.stage) || 'waiting'}`) }),
        data.status && data.status.total ? ` (${data.status.done}/${data.status.total})` : ''));
      W.timer = setTimeout(() => load(), 2000);
      return;
    }
    W.prompt = data.prompt;
    if (was && was.state && W.prompt && W.prompt.id === was.id) {  // the same prompt after an edit made in it: keep the marks
      W.state = was.state;
      W.state.pv = null;
      for (const k of W.state.open.keys()) W.state.open.set(k, null);  // its viewers are drawn again from the new state
    }
    W.upcoming = data.upcoming || null;
    if (data.progress) W.progress = data.progress;
    drawHead(W.prompt, null);
    started = performance.now();
    await draw();
    timings.push({ what: `prompt ${W.prompt ? W.prompt.kind : 'none'}`, ms: Math.round(performance.now() - started) });
    preload(W.upcoming);
  }
  // the next prompt's images, so that it appears at once
  function preload(p) {
    if (!p || !p.targets) return;
    const dets = [...(p.targets.seen || []).map((d) => d.det), ...(p.targets.candidates || []).flatMap((c) => c.seen.map((d) => d.det))];
    warmCrops(ctx.recording, dets.slice(0, 60), 'small');
  }
  function drawHead(p, status) {
    const pr = W.progress;
    fill(head,
      h('span', { class: 'muted small-text' }, pr ? t('tools.work.progress', { people: pr.people ?? 0, share: `${((pr.settled_share ?? 0) * 100).toFixed(1)}%` }) : status ? '' : ''),
      h('span', { class: 'work-buttons' },
        h('button', { type: 'button', class: 'linkish', onclick: guide }, t('tools.work.how')),
        h('button', { type: 'button', class: 'linkish', onclick: () => helpSheet(EXTRA) }, t('help.keys.title'), kbd('?'))));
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
    try {
      if (p.kind === 'compare') await comparePrompt(p);
      else if (p.kind === 'change') await changePrompt(p);
      else if (p.kind === 'person') await personPrompt(p);
      else if (p.kind === 'detection') await detectionPrompt(p);
    } catch (err) {
      fill(body, h('p', { class: 'error' }, t(err.code || 'error.internal', err.values || {})), bottom());
    }
  }

  // ---------------------------------------------------------------- shared parts
  async function answered(reply) {
    if (!reply || reply.refused) return;
    await load();
  }
  async function notSure(candidates = null) {
    const reply = await post('/prompt/unsure', { prompt: W.prompt.id, ...(candidates ? { candidates } : {}) }, { quiet: true }).catch((err) => { toast(t(err.code || 'error.internal', err.values || {}), 'error'); return null; });
    if (!reply) return;
    results.show({ result: { code: 'edit.result.not_sure', values: {} }, answer: null });
    await load(reply);
  }
  async function skip() {
    if (W.prompt.kind === 'detection') { await load({ ...(await get('/prompt/next', { quiet: true })) }); return; }
    const reply = await post('/prompt/skip', { prompt: W.prompt.id }, { quiet: true }).catch(() => null);
    results.show({ result: { code: 'tools.work.skipped', values: {} }, answer: null });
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
  // the same viewer as the Person page, with its edit bar (Select its tracklet / Someone else work here too)
  function personViewer(data, opts = {}) {
    let bar = null;
    const V = createViewer(data, {
      compact: true, lookFirst: false, reserved: 0, openTracks: opts.openTracks,
      onSelection: () => { if (!bar) return; if (bar.pending) { if (!V.sel.size || bar.pending.action === 'split') bar.pending = null; else bar.pending.server = undefined; } bar.render(); },
      onRender: () => { if (bar) bar.render(); },
      lookFor: (r, close) => { const el = splitView({ rows: [r], mode: 'look', identity: V.person }); el.append(h('button', { type: 'button', class: 'button small', onclick: close }, t('crop.close'))); return el; },
    });
    // an edit made in a prompt's viewer changes what the prompt shows: ask again (the same prompt keeps its marks)
    bar = createEditBar(V, { prompt: opts.prompt, onCommitted: opts.onCommitted || ((reply) => { if (reply && !reply.refused) load(null, { keep: true }); }) });
    V.bar = bar;
    return V;
  }
  let viewers = [];
  setSomeoneElse(async (det) => {
    let info;
    try { info = await get(`/edit/someone-else?det=${det}`, { quiet: true }); } catch (_) { return; }
    const V = viewers.find((x) => x.el.isConnected && x.byId(info.tracklet));
    if (!V) { toast(t('tools.not_here')); return; }
    V.reveal(info.tracklet, true);
    if (info.split_first) {
      V.bar.pending = { action: 'split', memo: {}, zoomAt: info.at ?? det, why: (info.reasons || []).map((r) => t(r.code, r.values)).join(' ') || null };
      V.bar.render();
    } else V.bar.choose('not_this');
  });

  // ---------------------------------------------------------------- (a) compare
  async function comparePrompt(p) {
    const refId = p.targets.identity;
    const cands = p.targets.candidates;
    const st = W.state || (W.state = { answers: new Map(), open: new Map(), focus: 0, memo: {}, pv: null });
    const [ref, briefs] = await Promise.all([personData(refId), get(`/edit/thumbs?identities=${[refId, ...cands.map((c) => c.identity)].join(',')}&k=5`, { quiet: true })]);
    const refBrief = briefs.people[String(refId)] || { thumbs: [] };
    const refName = nameOf(ref.person);
    const refCard = h('div', { class: 'ref-card' },
      h('div', {}, h('strong', {}, refName), h('div', { class: 'muted small-text' }, `${span(ref.person.t0, ref.person.t1)} · ${count('cameras', ref.person.cameras.length)} · ${count('dets', ref.person.n)}`)),
      h('div', { class: 'ch-thumbs' }, (refBrief.thumbs || []).slice(0, 5).map((d) => imageCell(d, 'small'))),
      mini(ref));
    const list = h('div', { class: 'cand-list' });
    const pvSlot = h('div', { class: 'pv-slot' });
    const doneBtn = h('button', { type: 'button', class: 'button big primary', onclick: () => doCompare() }, t('tools.work.done'), kbd('Enter'));
    cands.forEach((c, k) => {
      const a = st.answers.get(c.n);
      const b = briefs.people[String(c.identity)] || {};
      const btn = (v, label, key) => h('button', { type: 'button', class: `button${a === v ? ' primary' : ''}`, 'aria-pressed': String(a === v),
        onclick: () => { st.answers.set(c.n, a === v ? undefined : v); st.focus = k; st.pv = null; draw(); } }, label, kbd(key));
      const card = h('div', { class: `cand${a === 'yes' ? ' state-in' : a === 'no' ? ' state-out' : ''}${st.focus === k ? ' focus' : ''}`, 'data-k': String(k) },
        h('div', { class: 'cand-head' },
          h('span', { class: 'candidate-n' }, String(k + 1)),
          h('span', { class: 'ch-thumbs' }, c.seen.slice(0, 4).map((d) => imageCell(d.det, 'small'))),
          h('span', { class: 'ch-who' }, h('strong', {}, nameOf({ identity: c.identity, label: b.label })),
            h('small', {}, b.t0 !== undefined ? `${span(b.t0, b.t1)} · ${count('dets', b.n)}` : ''),
            c.kind === 'tracklet' ? h('small', { class: 'muted' }, t('tools.work.one_tracklet')) : null),
          h('span', { class: 'cand-acts' }, btn('yes', t('tools.work.same'), 'Y'), btn('no', t('tools.work.not_same'), 'X'), btn('unsure', t('edit.tracklet.not_sure'), 'Q'),
            h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(st.open.has(c.n)), onclick: () => { if (st.open.has(c.n)) st.open.delete(c.n); else st.open.set(c.n, null); draw(); } },
              st.open.has(c.n) ? t('tools.work.closer_hide') : t('tools.work.closer')))));
      if (st.open.has(c.n)) {
        const slot = h('div', { class: 'cand-view' }, h('p', { class: 'muted' }, t('app.loading')));
        card.append(slot);
        personData(c.identity).then((data) => {
          let V = st.open.get(c.n);
          if (!V) { V = personViewer(data); st.open.set(c.n, V); viewers.push(V); }  // an edit here does not answer the prompt
          fill(slot, V.el);
        }).catch(() => fill(slot, h('p', { class: 'error' }, t('person.gone'))));
      }
      list.append(card);
    });
    fill(body, sentence(p), refCard, list, pvSlot, bottom([doneBtn]));
    drawComparePreview(pvSlot, doneBtn);
    W.keys = (e) => {
      const k = Number(e.key);
      if (k >= 1 && k <= cands.length && !(e.target.closest && e.target.closest('.cand-view'))) { st.focus = k - 1; draw(); return true; }
      const v = { y: 'yes', x: 'no', q: 'unsure' }[(e.key || '').toLowerCase()];
      if (v) { const c = cands[st.focus]; st.answers.set(c.n, st.answers.get(c.n) === v ? undefined : v); if (st.focus < cands.length - 1) st.focus += 1; st.pv = null; draw(); return true; }
      if (e.key === 'Enter' && !doneBtn.disabled) { doneBtn.click(); return true; }
      return false;
    };
    function requests() {
      const out = [];
      for (const c of cands) {
        const a = st.answers.get(c.n);
        if (!a) continue;
        const action = a === 'yes' ? 'same_as' : a === 'no' ? 'apart' : 'not_sure';
        out.push({ level: 'identity', action, targets: [c.identity], seen: c.seen.map((d) => d.det),
          other: { identity: refId, tracklets: null, seen: p.targets.seen.map((d) => d.det) } });
      }
      return out;
    }
    async function drawComparePreview(slot, btn) {
      const reqs = requests();
      if (!reqs.length) { btn.disabled = true; fill(slot, h('p', { class: 'muted small-text' }, t('tools.work.mark_first', { count: cands.length }))); return; }
      btn.disabled = true;
      const body2 = { requests: reqs, prompt: p.id };
      if (!st.pv) st.pv = await preview({ ...body2, accept: false, give_way: [...(st.memo.picks || [])] });
      if (W.prompt !== p) return;
      const got = st.pv;
      if (got.error) { fill(slot, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, st.memo, { onChange: () => { st.pv = null; drawComparePreview(slot, btn); } });
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el));
      btn.disabled = !v.ready;
      st.commitBody = { ...body2, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay };
      if (v.commitText) btn.firstChild.textContent = v.commitText;
    }
    async function doCompare() {
      if (!st.commitBody) return;
      const reply = await commit(st.commitBody);
      if (reply && reply.refused) { st.pv = { preview: reply.refused }; draw(); return; }
      await answered(reply);
    }
  }

  // ---------------------------------------------------------------- (b) change
  async function changePrompt(p) {
    const tl = p.targets.tracklets[0];
    const data = await personData(p.targets.identity);
    const V = personViewer(data, { prompt: p, openTracks: [] });
    viewers.push(V);
    const row = V.byId(tl);
    if (!row) throw Object.assign(new Error('stale'), { code: 'edit.stale' });
    const at = p.focus && p.focus.at ? p.focus.at : null;
    const ctxBox = h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, t('tools.work.context', { name: nameOf(data.person) })), mini(data, at ? at.t : null));
    const trackEl = V.el.querySelector(`.track-sec[data-track="${row.track}"]`);
    if (trackEl) ctxBox.append(trackEl);
    const view = splitView({ rows: [row], identity: data.person, prompt: p.id, rest: (ids) => V.restDets(ids), zoomAt: at ? at.det : null,
      why: p.focus && p.focus.reasons && p.focus.reasons.length ? p.focus.reasons.map((r) => say(r)).join(' ') : null,
      onDone: (reply) => answered(reply), onCancel: () => skip() });
    fill(body, sentence(p), ctxBox, view, bottom());
  }

  // ---------------------------------------------------------------- (c) person
  async function personPrompt(p) {
    const tl = p.targets.tracklets[0];
    const data = await personData(p.targets.identity);
    const V = personViewer(data, { prompt: p, openTracks: data.tracks.map((x) => x.k) });
    viewers.push(V);
    const seen = p.targets.seen.map((d) => d.det);
    const strip = h('div', { class: 'crops person-crops' }, seen.map((d) => imageCell(d, 'thumb', { row: tl })));
    const yes = async () => {
      // "yes, a person": the images are fine (a verdict that changes nothing but answers the prompt)
      const reply = await commit({ level: 'detection', action: 'fine', targets: seen, prompt: p.id });
      await answered(reply);
    };
    const no = async () => {
      const shown = [...new Set([...seen, ...[...V.el.querySelectorAll(`.img-cell[data-row="${tl}"]`)].map((c) => Number(c.dataset.det))])];
      const reply = await commit({ level: 'tracklet', action: 'not_person', targets: [tl], seen: { [tl]: shown }, prompt: p.id });
      await answered(reply);
    };
    fill(body, sentence(p),
      h('p', { class: 'muted small-text' }, t('tools.work.person_how')),
      strip,
      h('details', { class: 'work-more' }, h('summary', {}, t('tools.work.whole_tracklet')), V.el),
      bottom([h('button', { type: 'button', class: 'button big primary', onclick: yes }, kbd('Y'), t('tools.work.is_person')),
        h('button', { type: 'button', class: 'button big', onclick: no }, kbd('2'), t('edit.tracklet.not_person'))]));
    W.keys = (e) => {
      const k = (e.key || '').toLowerCase();
      if (k === 'y') { yes(); return true; }
      if (k === '2') { no(); return true; }
      return false;
    };
  }

  // ---------------------------------------------------------------- (d) one detection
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
      return h('button', { type: 'button', class: 'button big', onclick: async () => { const r = await setVerdict(det, id); if (r || id === 'fine') await load(); } }, kbd(a.key), t(a.label));
    };
    fill(body,
      h('h1', { class: 'question-text' }, t('tools.work.det_q')),
      h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, t('tools.work.det_where', { camera: info.camera, time: clock(step.t), name: data ? nameOf(data.person) : '–' })), data ? mini(data, step.t) : null),
      h('div', { class: 'det-layout' }, big, h('div', { class: 'det-side' }, h('p', { class: 'muted small-text' }, t('tools.work.neighbours')), neighbours,
        h('p', { class: 'muted small-text' }, t('tools.work.keys_hint')))),
      bottom(['fine', 'bad_pose', 'not_object', 'mixed', 'unusable'].map(verdictBtn), { unsure: false }));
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

  // ---------------------------------------------------------------- keys
  const EXTRA = [[['Y', 'X', 'Q'], 'tools.work.k_compare'], [['N'], 'tools.work.k_skip'], [['4'], 'tools.work.k_unsure']];
  function onKey(e) {
    if (!root.isConnected) { detach && detach(); return; }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key || '').toLowerCase() === 'z') { if (!typing(e.target)) { e.preventDefault(); undo(); } return; }
    if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e.target)) return;
    if (document.querySelector('dialog[open]')) return;
    if (e.target.closest && e.target.closest('.chooser, .dock, .strip-panel')) return; // those tools have their own keys
    if (e.key === '?') { e.preventDefault(); helpSheet(EXTRA); return; }
    if (W.keys && W.keys(e)) { e.preventDefault(); return; }
    const k = (e.key || '').toLowerCase();
    if (k === 'z') { e.preventDefault(); undo(); return; }
    if (!W.prompt) return;
    if (k === 'n') { e.preventDefault(); skip(); }
    else if (e.key === '4' && W.prompt.kind !== 'detection') { e.preventDefault(); notSure(); }
  }
  document.addEventListener('keydown', onKey);
  // after an undo the prompt it answered may come back: ask the server what is next
  const off = onChanged((info) => { if (info && info.undo) load(); });
  detach = () => { document.removeEventListener('keydown', onKey); off(); clearTimeout(W.timer); setSomeoneElse(null); results.hide(); viewers = []; detach = null; };
  window.__de2 = { W, timings };
  await load();
}


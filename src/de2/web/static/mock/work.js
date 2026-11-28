// MOCK-UP of the Work page (round 2): a prompt = ONE sentence + the same tool focused on the objects in question +
// Not sure / Skip + the result line with Undo, then the next prompt. Same components and keys as the Person page.
// /static/mock/work.html?ds=<recording>&identity=<id>[&prompt=1|2|3|4][&lang=es]
// Prompts: (1) compare - "Which of these are the same person as ...?"; (2) change - "Does this tracklet change
// person?"; (3) one detection - "Is this pose right?"; (4) the server's real next prompt (GET prompt/next).
import {
  h, T, N, t, ctx, path, get, startCommon, banner, mmss, span, kbd, fill, sum, personName, cell, thumb, thumbsOf,
  remember, undo, splitView, setSomeoneElse, setVerdict, blocked,
} from './core.js';
import { createViewer, trackClass } from './viewer.js';
import { editHooks, rowsFromTracks } from './edit.js';

const identity = Number(ctx.params.get('identity'));
const W = { k: Number(ctx.params.get('prompt')) || 1, last: null, data: null, real: null, cache: new Map(), state: null, live: null };
window.__mock = W;

function snapshot() { return { k: W.k, state: W.state, verdicts: new Map(ctx.verdicts) }; }
function restore(s) { W.k = s.k; ctx.verdicts = s.verdicts; W.state = null; W.last = { text: T('res.undone'), undo: false }; draw(); }

async function personTracks(id) {
  if (W.cache.has(id)) return W.cache.get(id);
  const d = await get(`${path(`/edit/person/${id}`)}?per=6`);
  const p = { id: d.person.id, label: d.person.label, rows: rowsFromTracks(d.tracks), reps: d.person.reps.map((x) => x.det), t0: d.person.t0, t1: d.person.t1, n: d.person.n, cameras: d.person.cameras };
  W.cache.set(id, p);
  return p;
}

// one answer done: the result line, then the next prompt
function answered(text) {
  remember();
  W.last = { text, undo: true };
  W.k = W.k % 4 + 1;
  W.state = null;
  draw();
}
function bottom(extra = [], notSure = true) {
  return h('div', { class: 'answer-buttons prompt-bar' }, ...extra,
    notSure ? h('button', { type: 'button', class: 'button', onclick: () => answered(T('res.not_sure')) }, T('act.not_sure'), kbd('4')) : null,
    h('button', { type: 'button', class: 'button', onclick: () => answered(T('w.skipped')) }, T('w.skip'), kbd('N')));
}
function mini(person, mark = null) {
  // a person's tracks as one bar on the recording's time (orientation); `mark`: an instant to point at
  const bar = h('div', { class: 'tl-bars mini' });
  const total = ctx.seconds * ctx.hz || 1;
  const tracks = new Map();
  for (const r of person.rows) { const tr = tracks.get(r.track) || { k: r.track, t0: r.t0, t1: r.t1 }; tr.t0 = Math.min(tr.t0, r.t0); tr.t1 = Math.max(tr.t1, r.t1); tracks.set(r.track, tr); }
  for (const tr of tracks.values()) {
    const b = h('span', { class: `tl-bar ${trackClass(tr.k)}` });
    b.style.left = `${(100 * tr.t0) / total}%`; b.style.width = `${(100 * Math.max(1, tr.t1 - tr.t0)) / total}%`;
    bar.append(b);
  }
  if (mark !== null) { const m = h('span', { class: 'mini-mark', title: mmss(mark) }); m.style.left = `${(100 * mark) / total}%`; bar.append(m); }
  return bar;
}

// ------------------------------------------------------------------ (1) compare
async function comparePrompt(body) {
  const ref = await personTracks(identity);
  // FAKE: the prompt is built from GET person/{id}/candidates (the scratch recording's prompt/next has no compare
  // prompt now); the real prompt carries the same targets: {identity, seen, candidates: [{identity, seen}]}
  const cands = (W.data.cands.suggested.length ? W.data.cands.suggested : W.data.cands.people).slice(0, 4);
  const st = W.state || (W.state = { answers: new Map(), open: new Set(), focus: 0 });
  const refName = personName(ref);
  const sentence = t('prompt.compare', { count: cands.length, identity_name: refName });
  const refCard = h('div', { class: 'ref-card' },
    h('div', {}, h('strong', {}, refName), h('div', { class: 'muted small-text' }, `${span(ref.t0, ref.t1)} · ${N('cameras', ref.cameras.length)} · ${N('dets', ref.n)}`)),
    h('div', { class: 'ch-thumbs' }, thumbsOf(ref, 5).map((d) => cell(d, 'small'))),
    mini(ref));
  const list = h('div', { class: 'cand-list' });
  cands.forEach((c, k) => {
    const a = st.answers.get(c.id);
    const btn = (v, label, key) => h('button', { type: 'button', class: `button${a === v ? ' primary' : ''}`, 'aria-pressed': String(a === v),
      onclick: () => { st.answers.set(c.id, a === v ? undefined : v); st.focus = k; draw(); } }, label, kbd(key));
    const card = h('div', { class: `cand${a === 'yes' ? ' state-in' : a === 'no' ? ' state-out' : ''}${st.focus === k ? ' focus' : ''}`, tabindex: '-1', 'data-k': String(k) },
      h('div', { class: 'cand-head' },
        h('span', { class: 'candidate-n' }, String(k + 1)),
        h('span', { class: 'ch-thumbs' }, thumbsOf(c, 3).map((d) => cell(d, 'small'))),
        h('span', { class: 'ch-who' }, h('strong', {}, personName(c)), h('small', {}, span(c.t0, c.t1)),
          // FAKE: one plain reason (the server will say it)
          h('small', { class: 'ch-why' }, k === 0 ? T('ch.why.where', { time: mmss(c.t0) }) : T('ch.why.looks'))),
        h('span', { class: 'cand-acts' }, btn('yes', T('w.same'), 'Y'), btn('no', T('w.not_same'), 'X'), btn('unsure', T('act.not_sure'), 'Q'),
          h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(st.open.has(c.id)), onclick: () => { if (st.open.has(c.id)) st.open.delete(c.id); else st.open.add(c.id); draw(); } },
            st.open.has(c.id) ? T('w.closer_hide') : T('w.closer')))),
      st.open.has(c.id) ? h('div', { class: 'cand-view', id: `cv-${c.id}` }, h('p', { class: 'muted' }, T('mock.loading'))) : null);
    list.append(card);
  });
  const done = h('button', { type: 'button', class: 'button big primary', disabled: ![...st.answers.values()].some(Boolean), onclick: () => {
    const yes = cands.filter((c) => st.answers.get(c.id) === 'yes').length;
    const no = cands.filter((c) => st.answers.get(c.id) === 'no').length;
    answered(T('w.compare_done', { yes, no, name: refName }));
  } }, T('w.done'), kbd('Enter'));
  fill(body, h('h1', { class: 'question-text' }, sentence), refCard, list, bottom([done]));
  // "look closer": the SAME track / camera-lane viewer, in place, read-only
  for (const c of cands.filter((x) => st.open.has(x.id))) {
    personTracks(c.id).then((p) => {
      const V = createViewer(p, { actions: false, lookFirst: false, compact: true, listId: `list-${c.id}`, noScrollRestore: true, openTracks: [p.rows[0]?.track] });
      fill(document.getElementById(`cv-${c.id}`), V.el);
    }).catch(() => {});
  }
  W.keys = (e) => {
    const k = Number(e.key);
    if (k >= 1 && k <= cands.length) { st.focus = k - 1; draw(); return true; }
    const map = { y: 'yes', x: 'no', q: 'unsure' };
    const v = map[e.key.toLowerCase()];
    if (v) { const c = cands[st.focus]; st.answers.set(c.id, st.answers.get(c.id) === v ? undefined : v); if (st.focus < cands.length - 1) st.focus += 1; draw(); return true; }
    if (e.key === 'Enter') { done.click(); return true; }
    return false;
  };
}

// ------------------------------------------------------------------ (2) change
async function changePrompt(body) {
  const p = await personTracks(identity);
  const st = W.state || (W.state = { split: null });
  if (!st.split) {
    // real: GET edit/split-suggest ranks the person's long tracklets; FAKE when it names no place: the middle
    const longs = p.rows.filter((r) => r.n > 100).sort((a, b) => b.n - a.n).slice(0, 8);
    let item = null;
    try {
      const d = await get(`${path('/edit/split-suggest')}?tracklets=${longs.map((r) => r.tl).join(',')}`);
      item = d.items.find((x) => x.at !== null) || null;
    } catch (_) { /* fall back */ }
    const r = item ? p.rows.find((x) => x.tl === item.tracklet) : longs[0];
    const at = item ? item.at : r.samples[Math.floor(r.samples.length / 2)];
    const atT = item ? item.at_t : Math.round((r.t0 + r.t1) / 2);
    let index = null;
    try { index = (await get(`${path('/work/step')}?det=${at}&by=0`)).i; } catch (_) { index = Math.floor(r.n / 2); }
    r.atDet = at; r.atIndex = index;
    st.split = { rows: [r], zoomAt: at, why: item && item.reasons.length ? item.reasons.map((x) => t(x.code, x.values)).join(' ') : T('w.change_fake_why', { time: mmss(atT) }) };
    st.atT = atT;
    st.real = Boolean(item);
  }
  const r = st.split.rows[0];
  const sentence = t('prompt.change', { camera: r.camera, time: mmss(st.atT) });
  const hooks = editHooks(p, W.data);
  // its track, folded, above (context)
  const V = createViewer(p, { actions: false, lookFirst: false, compact: true, listId: 'ctx-list', noScrollRestore: true, openTracks: [] });
  const ctxBox = h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, T('w.context', { name: personName(p) })), mini(p, st.atT));
  const trackEl = V.el.querySelector(`.track-sec[data-track="${r.track}"]`);
  if (trackEl) ctxBox.append(trackEl);
  const view = hooks.splitFor(st.split, () => answered(T('w.skipped')), (plan) => answered(plan.none ? T('res.one_person', { count: 1, tracklets: N('tracklets', 1) }) : T('res.split', { camera: r.camera, parts: plan.parts.length, marks: plan.marks.length })));
  fill(body, h('h1', { class: 'question-text' }, sentence), st.real ? null : h('p', { class: 'muted small-text' }, T('w.change_fake')), ctxBox, view, bottom());
  W.keys = null;
}

// ------------------------------------------------------------------ (3) one detection
async function detectionPrompt(body) {
  const p = await personTracks(identity);
  const st = W.state || (W.state = {});
  if (!st.det) {
    // FAKE: the detection asked about (real prompts of this kind will come from the questions engine)
    const r = p.rows.filter((x) => x.n > 40).sort((a, b) => b.n - a.n)[1] || p.rows[0];
    st.row = r;
    st.det = r.samples[2] ?? r.samples[0];
    const step = await get(`${path('/work/step')}?det=${st.det}&by=0`);
    const strip = await get(`${path('/work/strip')}?tracklet=${step.tracklet}&lo=${Math.max(0, step.i - 4)}&hi=${Math.min(step.n - 1, step.i + 4)}&n=9`);
    st.strip = strip.dets;
    st.t = step.t;
  }
  const r = st.row;
  const big = cell(st.det, 'main', { row: r.id });
  big.classList.add('asked', 'big');
  const neighbours = h('ol', { class: 'strip work-strip ring-strip' }, st.strip.map((d) => h('li', { class: 'strip-cell' }, cell(d.det, 'small', { row: r.id, ring: d.det === st.det }))));
  const v = ctx.verdicts.get(st.det);
  const btn = (id, letter, label) => h('button', { type: 'button', class: `button big${v === id ? ' primary' : ''}`, onclick: () => setVerdict(st.det, id, big) }, kbd(letter), T(label));
  fill(body,
    h('h1', { class: 'question-text' }, T('w.pose_q')),
    h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, T('w.det_where', { camera: r.camera, time: mmss(st.t), name: personName(p) })), mini(p, st.t)),
    h('div', { class: 'det-layout' }, big, h('div', { class: 'det-side' }, h('p', { class: 'muted small-text' }, T('w.neighbours')), neighbours,
      h('p', { class: 'muted small-text' }, T('w.keys_hint')))),
    bottom([btn('fine', 'F', 'w.pose_fine'), btn('bad_pose', 'B', 'v.bad_pose'), btn('not_object', 'P', 'v.not_object'), btn('mixed', 'M', 'v.mixed'), btn('unusable', 'U', 'v.unusable')]));
  W.keys = null;
  W.afterVerdict = (det) => { if (det === st.det) answered(T('res.verdict', { camera: r.camera, time: mmss(st.t), verdict: T(({ fine: 'w.pose_fine', bad_pose: 'v.bad_pose', not_object: 'v.not_object', mixed: 'v.mixed', unusable: 'v.unusable' })[ctx.verdicts.get(det) || 'fine']) })); };
}

// ------------------------------------------------------------------ (4) the server's real next prompt
async function livePrompt(body) {
  if (!W.live) { try { W.live = await get(path('/prompt/next')); } catch (_) { W.live = { ready: false }; } }
  const pr = W.live.prompt;
  if (!pr) { fill(body, h('p', { class: 'muted' }, T('w.no_live')), bottom()); return; }
  const sentence = t(pr.sentence.code, pr.sentence.values);
  const p = await personTracks(pr.targets.identity);
  const ids = pr.targets.tracklets || [];
  const hooks = editHooks(p, { ...W.data, cands: { suggested: [], people: [] } });
  const r0 = p.rows.find((r) => ids.includes(r.tl));
  const V = createViewer(p, { ...hooks, prompt: true, lookFirst: false, compact: true, listId: 'live-list', openTracks: r0 ? [r0.track] : [],
    onCommitted: (v) => answered(v.result.text) });
  if (r0) V.openCam.add(`${r0.track}/${r0.camera}`);
  V.sel = new Set(p.rows.filter((r) => ids.includes(r.tl)).map((r) => r.id));
  V.render();
  fill(body, h('h1', { class: 'question-text' }, sentence), h('p', { class: 'muted small-text' }, T('w.live_note', { kind: pr.kind })), V.el, bottom([], false));
  W.keys = (e) => {
    const acts = V.actions();
    if (/^[1-4]$/.test(e.key) && V.sel.size) { V.choose(acts[Number(e.key) - 1][0]); return true; }
    if (e.key === 'Enter') { const c = document.querySelector('.dock .pv-commit:not([disabled])'); if (c) { c.click(); return true; } }
    return false;
  };
}

// ------------------------------------------------------------------ the page
const PROMPTS = { 1: comparePrompt, 2: changePrompt, 3: detectionPrompt, 4: livePrompt };
async function draw() {
  const switcher = h('div', { class: 'prompt-switch' }, [1, 2, 3, 4].map((k) => h('button', { type: 'button', class: `chip${W.k === k ? ' on' : ''}`,
    onclick: () => { W.k = k; W.state = null; draw(); } }, T(`w.p${k}`))));
  banner({ scenarios: true, stress: false, extra: switcher });
  const main = document.getElementById('main');
  const body = h('div', { class: 'prompt' }, h('p', { class: 'muted' }, T('mock.loading')));
  fill(main, h('div', { class: 'work-top' }, h('span', { class: 'muted' }, T('w.progress', { k: W.k, n: 4 }))),
    W.last ? h('div', { class: 'result', role: 'status' }, h('span', {}, '✓ ', W.last.text), W.last.undo ? h('button', { type: 'button', class: 'button', onclick: undo }, T('res.undo'), kbd('Z')) : null) : null,
    body);
  try { await PROMPTS[W.k](body); } catch (err) { fill(body, h('p', { class: 'error' }, String(err.message || err))); }
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); } return; }
  if (e.target.closest && e.target.closest('input, textarea, select, .chooser')) return;
  if (document.querySelector('dialog[open]')) return;
  if (e.key === '?') { e.preventDefault(); document.querySelector('#banner .button')?.click(); return; }
  if (W.keys && W.keys(e)) { e.preventDefault(); return; }
  if (e.target.closest && e.target.closest('.strip-panel')) return;
  const k = e.key.toLowerCase();
  if (k === 'z') { e.preventDefault(); undo(); }
  else if (k === 'n') { e.preventDefault(); answered(T('w.skipped')); }
  else if (e.key === '4') { e.preventDefault(); answered(T('res.not_sure')); }
});

async function start() {
  await startCommon();
  ctx.snapshot = snapshot;
  ctx.restore = restore;
  ctx.rebuild = () => draw();
  ctx.onScenario = () => draw();
  ctx.helpExtra = [[['Y', 'X', 'Q'], 'help.k.compare'], [['N'], 'help.k.skip'], [['4'], 'help.k.not_sure']];
  // a verdict given with a key on the asked detection answers prompt (3)
  ctx.onResult = (text, box) => { if (W.k === 3 && box && box.classList.contains('asked') && W.afterVerdict) W.afterVerdict(Number(box.dataset.det)); };
  setSomeoneElse(() => {});
  const main = document.getElementById('main');
  if (!ctx.ds || !Number.isFinite(identity)) { banner(); fill(main, h('p', { class: 'error' }, T('mock.params'))); return; }
  const [people, cands] = await Promise.all([
    get(`${path('/people')}?limit=200&sort=size`).catch(() => ({ people: [], timeline: {} })),
    get(`${path(`/person/${identity}/candidates`)}?limit=8`).catch(() => ({ suggested: [], people: [] })),
  ]);
  ctx.seconds = (people.timeline && people.timeline.seconds) || 611;
  W.data = {
    people: (people.people || []).map((x) => ({ ...x, thumbs: x.reps })),
    cands: { suggested: (cands.suggested || []).map((x) => ({ ...x, reps: x.thumbs })), people: (cands.people || []).map((x) => ({ ...x, reps: x.thumbs })) },
    statements: [],
  };
  draw();
  window.__mockBlocked = blocked;
}
start();

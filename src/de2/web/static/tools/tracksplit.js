// A whole track cut at one moment in every camera at once (docs/REDESIGN.md 12.1): pick an instant by scrubbing the
// track's cameras side by side (GET edit/track-instant); from there on it is someone else (split_track, ONE answer).
// trackSplitView({track, identity, rest, onDone, onCancel}) -> element. (A single tracklet's split is session.js.)
// Who it is from the moment on starts unanswered, as every part of a split session does (only what a person asserted
// is a human statement; docs/REDESIGN.md 12.7 rule 3): until the person says it (a person, a new one, or "I don't know
// yet"), no preview is asked, the confirm button says why it is off, and Enter (editbar.js, root.why / root.commitNow)
// says the same instead of confirming.
import { clock, commit, count, ctx, fill, get, h, preview, say, t, thumbImg } from './kit.js';
import { imageCell } from './detection.js';
import { keptChooser, choiceName } from './chooser.js';
import { againstView, asked, mainTakeOut, previewButtons } from './preview.js';
// ------------------------------------------------------------------ a whole track cut at one moment
export function trackSplitView(o) {
  const tr = o.track;
  const rows = tr.rows.filter((r) => r.t0 >= 0);
  const cams = [...new Set(rows.map((r) => r.camera))].sort();
  const st = { t: Math.round((tr.t0 + tr.t1) / 2), lanes: [], cuts: [], choice: null, choosing: false, memo: {}, timer: null };
  const root = h('div', { class: 'strip-panel track-split' });
  const lanesBox = h('div', { class: 'ts-lanes' });
  const nowBox = h('div', { class: 'ts-now' });
  const whoBox = h('div', { class: 'ts-who' });
  const pvBox = h('div', { class: 'pv-slot' });
  const width = Math.max(1, tr.t1 - tr.t0);
  const slider = h('input', { type: 'range', min: String(tr.t0 + 1), max: String(tr.t1), step: '1', value: String(st.t), class: 'ts-slider', 'aria-label': t('tools.ts.slider') });
  const label = h('strong', { class: 'ts-time' }, clock(st.t));
  // one thumbnail per tracklet, in time order: the person sees every tracklet the answer names
  const firstSample = (r) => r.samples[Math.floor(r.samples.length / 2)] ?? r.samples[0];
  function drawLanes() {
    fill(lanesBox, cams.map((c) => {
      const list = rows.filter((r) => r.camera === c).sort((a, b) => a.t0 - b.t0);
      const bar = h('div', { class: 'ts-bar' });
      for (const r of list) {
        const seg = h('span', { class: `ts-seg${r.t0 >= st.t ? ' after' : r.t1 < st.t ? ' before' : ' spans'}` });
        seg.style.left = `${(100 * (r.t0 - tr.t0)) / width}%`;
        seg.style.width = `${Math.max(0.4, (100 * (r.t1 - r.t0 + 1)) / width)}%`;
        bar.append(seg);
      }
      const cursor = h('span', { class: 'ts-cursor' });
      cursor.style.left = `${(100 * (st.t - tr.t0)) / width}%`;
      bar.append(cursor);
      const before = list.filter((r) => r.t0 < st.t);
      const after = list.filter((r) => r.t0 >= st.t || r.t1 >= st.t);
      return h('div', { class: 'ts-lane' },
        h('span', { class: 'cam' }, c, h('small', { class: 'muted' }, ` ${count('tracklets', list.length)}`)),
        bar,
        h('div', { class: 'ts-thumbs', 'data-scroll': `track-lane:${c}` },
          h('span', { class: 'ts-side before' }, before.map((r) => thumbImg(firstSample(r), 'tiny'))),
          h('span', { class: 'ts-mark', 'aria-hidden': 'true' }, '|'),
          h('span', { class: 'ts-side after' }, after.filter((r) => r.t0 >= st.t).map((r) => thumbImg(firstSample(r), 'tiny')))));
    }));
  }
  async function loadNow() {
    const q = new URLSearchParams({ tracklets: rows.map((r) => r.id).join(','), t: String(st.t) });
    let data;
    try { data = await get(`/edit/track-instant?${q}`, { quiet: true }); } catch (_) { return; }
    if (data.t !== st.t) return;
    st.lanes = data.lanes;
    st.cuts = data.cuts;
    fill(nowBox, h('p', { class: 'muted small-text' }, t('tools.ts.now', { time: clock(st.t) })),
      h('div', { class: 'ts-now-cells' }, data.lanes.map((l) => h('figure', {},
        h('div', { class: 'ts-pair' }, l.before !== null && !l.starts ? imageCell(l.before, 'small', { row: l.tracklet }) : null,
          h('span', { class: 'ts-cut', 'aria-hidden': 'true' }, '✂'), imageCell(l.det, 'thumb', { row: l.tracklet })),
        h('figcaption', { class: 'muted small-text' }, `${l.camera} ${clock(l.t)}${l.starts ? ` · ${t('tools.ts.starts')}` : ''}`)))));
    schedulePreview();
  }
  function moved() {
    st.t = Number(slider.value);
    label.textContent = clock(st.t);
    drawLanes();
    clearTimeout(st.timer);
    st.timer = setTimeout(loadNow, 180);
  }
  slider.addEventListener('input', moved);
  const nudge = (by) => { slider.value = String(Math.min(tr.t1, Math.max(tr.t0 + 1, st.t + by))); moved(); };
  function drawWho() {
    if (st.choosing) {
      const ch = keptChooser(st, 'who', { title: t('tools.ts.who'), compact: true, about: { tracklets: rows.filter((r) => r.t1 >= st.t).map((r) => r.id), t0: st.t, t1: tr.t1, exclude: [o.identity.id] },
        picked: st.choice || undefined, onPick: (c) => { st.choice = c; st.choosing = false; drawWho(); schedulePreview(); }, onCancel: () => { st.choosing = false; drawWho(); } });
      fill(whoBox, ch);
      return;
    }
    fill(whoBox, h('p', {}, t('tools.ts.from_here'), ' ', st.choice ? h('strong', {}, choiceName(st.choice)) : h('em', { class: 'unanswered' }, t('tools.sp.not_said')), ' ',
      h('button', { type: 'button', class: 'linkish', onclick: () => { st.choosing = true; drawWho(); } }, st.choice ? t('tools.change') : t('tools.sp.who'))));
  }
  function request() {
    const seen = {};
    for (const r of rows) seen[r.id] = [firstSample(r)].filter((x) => x !== undefined);
    for (const l of st.lanes) {
      if (!seen[l.tracklet]) continue;
      seen[l.tracklet].push(l.det); // the images on both sides of the cut were on the screen
      if (l.before !== null && !l.starts) seen[l.tracklet].push(l.before);
    }
    const body = { level: 'tracklet', action: 'split_track', targets: rows.map((r) => r.id), seen, identity: o.identity.id,
      // the rest is read once (the groups of "what happens to the others" are formed from it: docs/REDESIGN.md 15.2)
      at_t: st.t, at: st.cuts, rest: st.rest || (st.rest = o.rest ? o.rest(rows.map((r) => r.id)) : []),
      others: (st.memo && st.memo.others) || {}, others_seen: (st.memo && st.memo.othersSeen) || [] };
    if (st.choice.kind === 'new') body.other = { identity: null, seen: [], new: true };
    else if (st.choice.kind === 'person') body.other = { identity: st.choice.identity, seen: (st.choice.thumbs || []).slice(0, 3) };
    return body;
  }
  // what Enter would confirm is gone the moment anything changes; it says why until the new preview is drawn
  function schedulePreview() {
    root.commitNow = null;
    root.why = st.choice ? t('keys.why.loading') : t('tools.ts.who_first');
    clearTimeout(st.pvTimer);
    st.pvTimer = setTimeout(drawPreview, 120);
  }
  async function drawPreview() {
    root.commitNow = null;
    if (!st.choice) { // nothing is previewed (or sent) while who it is from the moment on is not said
      root.why = t('tools.ts.who_first');
      fill(pvBox, h('div', { class: 'pv' }, h('p', { class: 'key-why', role: 'status' }, '⚠ ', root.why),
        previewButtons({ ready: false, chooseFirst: root.why, onCommit: () => {}, onCancel: o.onCancel })));
      return;
    }
    root.why = t('keys.why.loading');
    const body = request();
    fill(pvBox, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
    const got = await preview(asked(body, st.memo));
    if (JSON.stringify(body) !== JSON.stringify(request())) return;
    const box = h('div', { class: 'pv', 'aria-live': 'polite' });
    if (got.error) {
      root.why = t(got.error.code, got.error.values);
      box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values)), previewButtons({ ready: false, onCommit: () => {}, onCancel: o.onCancel }));
      fill(pvBox, box);
      return;
    }
    box.append(h('p', { class: 'pv-will' }, say(got.preview.sentence)));
    const v = againstView(got.preview, st.memo, { takeOut: true, onChange: drawPreview });
    const onCommit = async () => {
        if (root.busy) return;
        root.busy = true; // (being saved: the edit bar leaves it alone while the change bus runs)
        const reply = await commit(asked({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay,
          ...(v.others ? { others: v.others, others_exact: true, others_seen: v.othersSeen || [] } : {}) }, st.memo));
        root.busy = false;
        if (reply && reply.refused) { drawPreview(); return; }
        if (reply && reply.error) { root.commitNow = null; root.why = t(reply.error.code, reply.error.values); fill(pvBox, h('div', { class: 'pv' }, h('p', { class: 'error' }, t(reply.error.code, reply.error.values)))); return; }
        if (reply) o.onDone && o.onDone(reply);
      };
    root.why = v.ready ? null : v.pickText || t('tools.pv.pick_first');
    const main = mainTakeOut(v.takeOut); // Enter takes the suspect tracklet out first when that is the clear choice
    root.commitNow = main ? () => v.takeOut.choose(main) : v.ready ? onCommit : null;
    box.append(v.el, previewButtons({ ready: v.ready, commitText: v.commitText, pickText: v.pickText, takeOut: v.takeOut, onCancel: o.onCancel, onCommit }));
    fill(pvBox, box);
  }
  root.append(
    h('h4', {}, t('tools.ts.title', { k: tr.k, from: clock(tr.t0), to: clock(tr.t1), cameras: count('cameras', cams.length) })),
    h('p', { class: 'how' }, t('tools.ts.how')),
    h('div', { class: 'ts-controls' },
      h('button', { type: 'button', class: 'button small', onclick: () => nudge(-ctx.hz) }, '◀◀ 1 s'),
      h('button', { type: 'button', class: 'button small', onclick: () => nudge(-1) }, '◀'),
      slider,
      h('button', { type: 'button', class: 'button small', onclick: () => nudge(1) }, '▶'),
      h('button', { type: 'button', class: 'button small', onclick: () => nudge(ctx.hz) }, '1 s ▶▶'),
      label),
    lanesBox, nowBox, whoBox, pvBox);
  drawLanes();
  drawWho();
  loadNow();
  root.focusFirst = () => slider.focus({ preventScroll: true });
  root.refresh = () => drawPreview(); // the State moved, the track unchanged (editbar.js): its preview asked again
  return root;
}

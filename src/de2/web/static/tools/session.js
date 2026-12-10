// The split session (docs/REDESIGN.md 12.7, rule 3): ONE session per tracklet, ONE implementation, opened inline in
// the edit bar of the viewer that holds the tracklet from every entry path (Split…, a change prompt, "both may be
// right - split it first", the done box, "someone else" on a long tracklet, an image verdict whose neighbours look the
// same). Nothing is saved until its one confirm, which is ONE answer with one undo (cuts + who each part is + range
// verdicts), carrying the open prompt as its context like every other commit.
// openSession({row, identity, rest, zoomAt, why, mark, verdict, onDone, onCancel, onStale}) -> S (S.root: element)
// * The session always has PARTS: one whole part (A) to begin with, whose person is not said. Marks (✂ Starts here) cut
//   it into parts; each part is painted - a person label (A, B, …) or a verdict paint. NO label is pre-chosen: each
//   starts unanswered, the server's suggestion for it (stays / another person / nobody known, with why: GET
//   edit/split-parts) is shown beside it as a choice the person clicks, and with a cut Enter is refused until every
//   part's person is said (choose() is the one place a label gets a choice). With no cut, an unanswered A says nothing:
//   only its verdict stretches are sent, and "one person all the way" (5) is the answer about the tracklet. A verdict paint for the whole part ("Not a person", "Two people in one pose", "Unusable", and,
//   from the image keys, "Bad pose" / "Fine"). A verdict paint does NOT cut: the stretch stays in the part of the
//   tracklet it lies in (positionally) and the "after" bars show that person's lane with a hatched gap.
// * Any image verdict on an image of this tracklet (key, menu, the enlarged image, the badge's x) comes here
//   (imageAction): on a person part it paints a stretch around the image - the image alone at once, then the
//   neighbours check's stretch (GET edit/neighbours: as far as they look the same) when it arrives; over
//   NEIGH_PRESELECT_MAX images it is offered ("Paint all N"), not pre-selected; on a painted stretch the same verdict
//   or Fine takes it back, another one repaints it (Fine on an image with a verdict in force paints it fine). "Someone else" (O) is a mark: from that image on it is someone else (on
//   the first image: that image alone). The tracklet's first image carries a fixed label "tracklet starts here".
// * The strip is ONE row that scrolls sideways (SLOTS images spread over what it shows, at least SLOTS slots): zooming
//   in or out never changes its height, so the page does not jump; keys are keys.js's (document level), so a refill
//   never loses them. A fold (🔍 N between) never hides fewer than config.STRIP_FOLD_MIN images: the server (GET
//   edit/strip) returns a smaller gap whole, so a short stretch is simply all its images. The marks and the place a
//   prompt points at (S.hint) are always among the images (`keep`).
// * The place a prompt points at (zoomAt) is shown: its image has a ring and says "Asked about here", and the strip
//   opens with it in the middle. It is a pointer for the eye only: no mark, no paint, nothing sent.
// lookStrip(row) -> element: the same strip, read only ("Over time", T).
import { clock, commit, count, ctx, fill, get, guardLeave, h, kbd, nameOf, placeAt, preview, say, scrollNote, span, t, thumbImg } from './kit.js';
import { imageCell, verdictOf } from './detection.js';
import { closeChooser, keptChooser, choiceName } from './chooser.js';
import { againstView, asked, enterOf, previewButtons } from './preview.js';
import { layer } from './keys.js';
import { sessions } from './registry.js';

const SLOTS = 12;
const COLORS = ['#2f6fcb', '#c2410c', '#15803d', '#7e22ce', '#b45309', '#0e7490', '#be185d', '#4d7c0f'];
const VERDICT_OF = { '!P': 'not_object', '!M': 'mixed', '!U': 'unusable', '!B': 'bad_pose', '!F': 'fine' };
const PAINT_OF = { not_object: '!P', mixed: '!M', unusable: '!U', bad_pose: '!B', fine: '!F' };
const BRUSHES = [['!P', 'P'], ['!M', 'M'], ['!U', 'U']];
const NEIGHBOURS = new Set(['not_object', 'mixed', 'unusable']);
const LETTER = (i) => String.fromCharCode(65 + i);
const isVerdict = (p) => typeof p === 'string';
const outPaint = (p) => p === '!P' || p === '!M' || p === '!U';

// ------------------------------------------------------------------ the strip (fixed slots), shared with lookStrip
function makeStrip(row, S, opts) {
  const box = h('div', { class: 'ss-strip-box' });
  async function fetchRange(lo, hi, k, keep = []) {
    const key = `${lo}:${hi}:${k}:${keep.join(',')}`;
    if (S.loaded.has(key)) return S.loaded.get(key);
    let data = null;
    try { data = await get(`/edit/strip?tracklet=${row.id}&lo=${lo}&hi=${hi}&n=${Math.max(1, Math.min(60, k))}&folds=1${keep.length ? `&keep=${keep.join(',')}` : ''}`, { quiet: true }); } catch (_) { data = null; }
    const list = data ? data.dets : [];
    if (data) S.loaded.set(key, list);
    for (const d of list) { S.dets.set(d.i, d); S.byDet.set(d.det, d.i); }
    return list;
  }
  S.detAt = async (i) => {
    if (S.dets.has(i)) return S.dets.get(i).det;
    const got = await fetchRange(i, i, 1);
    return got.length ? got[0].det : null;
  };
  // zooming out goes back to where the person was in the wider strip (its place noted when they zoomed in), else to
  // the stretch they were zoomed on (owner, 2026-12-03)
  const around = (from) => ({ left: 0, top: 0, anchors: [{ key: `s:${row.id}:${from.lo}`, dx: (box.clientWidth || 600) / 3, dy: 0 }] });
  async function draw(place = null) {
    const w = S.window;
    const len = w.hi - w.lo + 1;
    const hint = S.hint ?? null;
    const keep = [...new Set([...(opts.marks ? S.marks.map((m) => m.i) : []), ...(hint !== null ? [hint] : [])])]
      .filter((i) => i >= w.lo && i <= w.hi).sort((a, b) => a - b);
    const list = await fetchRange(w.lo, w.hi, Math.min(SLOTS, len), keep);
    const slots = [];
    list.forEach((d, k) => {
      const next = list[k + 1];
      const j = opts.marks ? S.partOf(d.i) : -1;
      const p = j >= 0 ? S.paint[j] : null;
      const marked = opts.marks && S.marks.some((m) => m.i === d.i);
      const li = h('li', { class: `ss-slot${isVerdict(p) ? (outPaint(p) ? ' painted-out' : ' painted') : ''}${marked ? ' marked' : ''}${d.i === hint ? ' hinted' : ''}`, 'data-slot': `${row.id}:${d.i}` });
      if (j >= 0) li.style.setProperty('--lc', S.colorOf(p));
      li.append(imageCell(d.det, 'thumb', opts.look ? { look: true } : { row: row.id, ring: d.i === hint }));
      if (d.i === hint) li.append(h('span', { class: 'ss-hint', title: t('tools.sp.hint_title') }, t('tools.sp.hint')));
      const foot = h('div', { class: 'ss-foot' });
      if (opts.marks) {
        if (d.i === 0) foot.append(h('span', { class: 'ss-start', title: t('tools.sp.starts_title') }, t('tools.sp.starts')));
        else {
          foot.append(h('button', { type: 'button', class: `button small mark${marked ? ' primary' : ''}`, 'aria-pressed': String(marked), title: t('tools.sp.mark_title'),
            onclick: () => S.toggleMark(d.i, d.det) }, marked ? t(S.markLabel(d.i)) : t('tools.sp.mark')));
        }
      } else foot.append(h('span', { class: 'muted small-text' }, clock(d.t)));
      if (next && next.i - d.i > 1) {
        foot.append(h('button', { type: 'button', class: 'button small zoom', title: t('tools.sp.zoom_title'),
          onclick: () => { const ol = box.querySelector('.ss-strip'); S.stack.push({ ...S.window, note: ol ? scrollNote(ol) : null }); S.window = { lo: d.i, hi: next.i }; draw(); } }, '🔍', h('span', { class: 'small-text' }, ` ${t('tools.sp.zoom', { count: next.i - d.i - 1 })}`)));
      }
      li.append(foot);
      slots.push(li);
    });
    for (let k = list.length; k < SLOTS; k += 1) slots.push(h('li', { class: 'ss-slot empty', 'aria-hidden': 'true' }));
    const first = list[0];
    const last = list[list.length - 1];
    const zoomed = S.stack.length > 0;
    fill(box,
      h('div', { class: 'nav' },
        h('span', { class: 'muted' }, first && last ? t('tools.sp.spread', { count: list.length, from: clock(first.t), to: clock(last.t), all: row.n }) : ''),
        h('button', { type: 'button', class: 'button small', disabled: !zoomed, onclick: () => { if (S.stack.length) { const from = S.window; const back = S.stack.pop(); S.window = { lo: back.lo, hi: back.hi }; draw(back.note || around(from)); } } }, t('tools.sp.zoom_out')),
        h('button', { type: 'button', class: 'button small', disabled: !zoomed, onclick: () => { const from = S.window; S.window = { lo: 0, hi: row.n - 1 }; S.stack = []; draw(around(from)); } }, t('tools.sp.whole'))),
      h('ol', { class: 'ss-strip', 'data-scroll': `${opts.marks ? 'session' : 'look'}:${row.id}:${w.lo}-${w.hi}` }, slots));
    // (the key names the window: a redraw keeps the strip where it was, a zoom does not carry one window's place to another)
    // once, when the session opens at the place a prompt points at: that image in the middle (kit's one mechanism)
    if (!place && S.centerHint && hint !== null && list.some((d) => d.i === hint)) {
      S.centerHint = false;
      place = { left: 0, top: 0, anchors: [{ key: `s:${row.id}:${hint}`, dx: Math.max(0, (box.clientWidth || 600) / 2 - 70), dy: 0 }] };
    }
    if (place) placeAt(box.querySelector('.ss-strip'), place);
  }
  return { box, draw };
}

// look: the chain view's strip (images for looking only, never counted as what an edit saw: detection.js `look`)
export function lookStrip(row, { look = false } = {}) {
  const S = { window: { lo: 0, hi: row.n - 1 }, stack: [], loaded: new Map(), dets: new Map(), byDet: new Map(), marks: [] };
  const strip = makeStrip(row, S, { marks: false, look });
  const root = h('div', { class: 'strip-panel look' }, h('h4', {}, t('tools.sp.look', { camera: row.camera, from: clock(row.t0), to: clock(row.t1), dets: count('dets', row.n) })), strip.box);
  strip.draw();
  return root;
}

// ------------------------------------------------------------------ the session
export function openSession(o) {
  const row = o.row;
  const n = row.n;
  const me = o.identity || null;
  const S = { tracklet: row.id, row, marks: [], paint: [0], brush: 0, window: { lo: 0, hi: n - 1 }, stack: [], loaded: new Map(),
    dets: new Map(), byDet: new Map(), offer: null, memo: {}, choosing: null, problem: null, closed: false, pvTimer: null,
    labels: [{ choice: null }], touched: false, meThumbs: [], partsAsked: { key: '', data: null } };
  const root = h('div', { class: 'strip-panel session', 'data-tracklet': String(row.id) });
  S.root = root;
  const strip = makeStrip(row, S, { marks: true });
  const offerBox = h('div', { class: 'ss-offer' });
  const partsBox = h('div', { class: 'parts-box' });
  const pvBox = h('div', { class: 'pv-slot' });

  // ---------------------------------------------------------------- parts
  const bounds = () => [0, ...S.marks.map((m) => m.i), n];
  S.parts = () => { const b = bounds(); return S.paint.map((p, j) => ({ j, lo: b[j], hi: b[j + 1] - 1, paint: p })); };
  S.partOf = (i) => { const b = bounds(); for (let j = 0; j < b.length - 1; j += 1) if (i >= b[j] && i < b[j + 1]) return j; return -1; };
  S.colorOf = (p) => (isVerdict(p) ? '#6b7280' : COLORS[p % COLORS.length]);
  S.dirty = () => S.touched;
  S.markLabel = (i) => {
    const j = S.partOf(i);
    if (j <= 0) return 'tools.sp.marked';
    if (isVerdict(S.paint[j])) return 'tools.sp.mark_stretch';
    if (isVerdict(S.paint[j - 1])) return 'tools.sp.mark_back';
    return 'tools.sp.marked';
  };
  function addMark(i, det) {
    if (i <= 0 || i >= n || S.marks.some((m) => m.i === i)) return false;
    const j = S.partOf(i);
    S.marks.push({ i, det, t: (S.dets.get(i) || {}).t });
    S.marks.sort((a, b) => a.i - b.i);
    S.paint.splice(j + 1, 0, S.paint[j]); // both halves keep the part's paint
    return true;
  }
  function removeMark(i) {
    const k = S.marks.findIndex((m) => m.i === i);
    if (k < 0) return;
    S.marks.splice(k, 1);
    S.paint.splice(k + 1, 1); // the merged part keeps the earlier part's paint
  }
  function tidy() { // a mark between two parts with the same paint says nothing: it goes
    for (let k = S.marks.length - 1; k >= 0; k -= 1) if (S.paint[k] === S.paint[k + 1]) removeMark(S.marks[k].i);
  }
  const personNear = (j) => (!isVerdict(S.paint[j - 1]) && j > 0 ? S.paint[j - 1] : !isVerdict(S.paint[j + 1]) && j + 1 < S.paint.length ? S.paint[j + 1] : 0);
  // paint [lo, hi] (inside one part) with `p`: marks where the stretch starts and where the part comes back
  async function paintRange(lo, hi, p) {
    const j0 = S.partOf(lo);
    const part = S.parts()[j0];
    hi = Math.min(hi, part.hi);
    if (lo > part.lo) addMark(lo, await S.detAt(lo));
    if (hi + 1 <= part.hi) addMark(hi + 1, await S.detAt(hi + 1));
    S.paint[S.partOf(lo)] = p;
  }
  function unpaint(j) {
    S.paint[j] = personNear(j);
    tidy();
  }
  // a new person label for a part a "starts here" mark made, unanswered (the server's suggestion for it is shown beside
  // it as a choice the person clicks: suggestions())
  async function newLabel(i) {
    S.labels.push({ choice: null });
    const L = S.labels.length - 1;
    // from i on the person is someone else (B): the person parts of the same person up to the next person change
    // take the new label; a verdict stretch among them stays painted (it lies in B's part, positionally)
    const j0 = S.partOf(i);
    let old = null;
    for (let j = j0; j < S.paint.length; j += 1) {
      const p = S.paint[j];
      if (isVerdict(p)) continue;
      if (old === null) old = p;
      if (p !== old) break;
      S.paint[j] = L;
    }
  }
  // THE one place a label gets a choice: the person's click (the chooser's pick, or the suggestion's button). No label
  // is ever pre-chosen: only what a person asserted is a human statement, and nothing assumes which part keeps the
  // person (docs/REDESIGN.md 12.7 rule 3).
  function choose(li, c) {
    S.labels[li] = { choice: c };
    S.touched = true;
    if (S.choosing === li) { closeChooser(S); S.choosing = null; } // (its suggestion clicked while its chooser was open)
    redraw();
  }
  // The server's suggestion for each label (GET edit/split-parts, looks.part_suggestions: stays / another person /
  // nobody known, with why), asked again whenever the cuts change; shown, never applied. The server's parts follow the
  // cuts in time order, as the session's person segments do; a label gets a suggestion when all its segments got the
  // same one.
  async function askParts() {
    const cuts = personCuts().map((m) => m.det);
    const key = cuts.join(',');
    if (S.partsAsked.key === key) return;
    S.partsAsked = { key, data: null };
    if (!cuts.length || cuts.some((x) => x === null || x === undefined)) return;
    const q = new URLSearchParams({ tracklet: String(row.id), at: key });
    if (me) q.set('identity', String(me.id));
    let data = null;
    try { data = await get(`/edit/split-parts?${q}`, { quiet: true }); } catch (_) { return; }
    if (S.partsAsked.key !== key || S.closed) return; // the cuts changed meanwhile: a newer answer is asked
    S.partsAsked = { key, data };
    drawParts();
  }
  function suggestionFor(li) {
    const data = S.partsAsked.data;
    if (!data || S.partsAsked.key !== personCuts().map((m) => m.det).join(',')) return null;
    const segs = segments();
    if (data.parts.length !== segs.length) return null;
    const mine = segs.map((sg, k) => (sg.label === li ? data.parts[k].label : null)).filter((x) => x !== null);
    if (!mine.length || mine.some((x) => x !== mine[0])) return null;
    const lab = data.labels.find((x) => x.label === mine[0]);
    const s = lab && lab.suggestion;
    if (!s) return null;
    const c = s.kind === 'stays' ? (me ? { kind: 'stays', person: me } : null)
      : s.kind === 'person' && s.brief ? { kind: 'person', ...s.brief } : s.kind === 'unknown' ? { kind: 'unknown' } : null;
    return c ? { choice: c, why: lab.why } : null;
  }
  // the person segments (consecutive parts of one label, verdict stretches skipped): what the answer's cuts make
  function segments() {
    const segs = [];
    for (const p of S.parts()) {
      if (isVerdict(p.paint)) continue;
      const last = segs[segs.length - 1];
      if (last && last.label === p.paint) last.hi = p.hi; else segs.push({ label: p.paint, lo: p.lo, hi: p.hi });
    }
    return segs;
  }
  // the marks where the person changes (the cuts the answer makes)
  function personCuts() {
    const out = [];
    let last = null;
    S.parts().forEach((p) => {
      if (isVerdict(p.paint)) return;
      if (last !== null && p.paint !== last) out.push(S.marks.find((m) => m.i === p.lo) || { i: p.lo, det: (S.dets.get(p.lo) || {}).det });
      last = p.paint;
    });
    return out;
  }
  S.toggleMark = async (i, det) => {
    S.touched = true;
    if (S.marks.some((m) => m.i === i)) { removeMark(i); redraw(); return; }
    addMark(i, det);
    redraw();
    await newLabel(i);
    redraw();
  };

  // ---------------------------------------------------------------- an image verdict / someone else, from anywhere
  async function indexOf(det) {
    if (S.byDet.has(det)) return S.byDet.get(det);
    let info;
    try { info = await get(`/edit/step?det=${det}&by=0`, { quiet: true }); } catch (_) { return null; }
    if (info.tracklet !== row.id) return null;
    S.byDet.set(det, info.i);
    S.dets.set(info.i, { det, i: info.i, t: info.t });
    return info.i;
  }
  // one at a time, in the order given (a key pressed while the neighbours check of the last one is out waits for it)
  let queue = Promise.resolve();
  S.imageAction = (det, verdict) => { queue = queue.then(() => imageAction(det, verdict)).catch((err) => console.error(err)); return queue; };
  async function imageAction(det, verdict) {
    const i = await indexOf(Number(det));
    if (i === null || S.closed) return;
    S.touched = true;
    S.offer = null;
    if (verdict === 'someone_else') {
      const at = i > 0 ? i : 1;
      if (at >= n) return;
      if (!S.marks.some((m) => m.i === at)) { addMark(at, await S.detAt(at)); redraw(); await newLabel(at); }
      redraw();
      return;
    }
    const v = PAINT_OF[verdict];
    const j = S.partOf(i);
    const cur = S.paint[j];
    if (verdict === 'fine') { // "fine" takes a painted stretch back; on an image with a verdict in force it clears that
      if (isVerdict(cur)) unpaint(j);
      else if (verdictOf(det)) await paintRange(i, i, v);
      redraw();
      return;
    }
    if (isVerdict(cur)) {
      if (cur === v) unpaint(j); else S.paint[j] = v;
      redraw();
      return;
    }
    const was = cur; // the person label of the part the image is in
    await paintRange(i, i, v); // the image alone at once; the stretch like it when the check answers
    redraw();
    if (!NEIGHBOURS.has(verdict)) return;
    let nb = null;
    try { nb = await get(`/edit/neighbours?det=${det}&verdict=${verdict}`, { quiet: true }); } catch (_) { return; }
    const k = S.partOf(i);
    const all = S.parts();
    const now = all[k];
    if (!nb || nb.n <= 1 || S.paint[k] !== v || now.lo !== i || now.hi !== i || S.closed) return; // changed meanwhile
    // only inside the person part the image was in
    const pLo = k > 0 && S.paint[k - 1] === was ? all[k - 1].lo : now.lo;
    const pHi = k + 1 < all.length && S.paint[k + 1] === was ? all[k + 1].hi : now.hi;
    const lo = Math.max(nb.lo, pLo);
    const hi = Math.min(nb.hi, pHi);
    for (const m of nb.marks || []) { S.dets.set(m.i, { det: m.det, i: m.i, t: m.t }); S.byDet.set(m.det, m.i); }
    // the stretch painted; the strip moves only when the stretch is outside what it shows (the images under the
    // pointer stay where they are while the person goes on)
    if (nb.preselect) { unpaint(k); await paintRange(lo, hi, v); if (lo < S.window.lo || hi > S.window.hi) zoomTo(lo, hi); }
    else S.offer = { lo, hi, n: hi - lo + 1, v, verdict, i };
    redraw();
  }
  function zoomTo(lo, hi) {
    const pad = Math.max(4, Math.round((hi - lo + 1) * 0.3));
    S.stack = [{ lo: 0, hi: n - 1 }];
    S.window = { lo: Math.max(0, lo - pad), hi: Math.min(n - 1, hi + 1 + pad) };
  }

  // ---------------------------------------------------------------- drawing
  function chip(p, small = false) {
    const el = h('span', { class: `label-chip${small ? ' small' : ''}` }, h('b', {}, isVerdict(p) ? '✕' : LETTER(p)));
    el.style.setProperty('--lc', S.colorOf(p));
    if (!small) {
      if (isVerdict(p)) el.append(` ${t(`edit.detection.${VERDICT_OF[p]}`)}`);
      else {
        const c = S.labels[p].choice;
        el.append(...[c ? ` ${choiceName(c)}` : h('em', { class: 'unanswered' }, ` ${t('tools.sp.not_said')}`),
          c && c.kind === 'stays' && S.meThumbs.length ? h('span', { class: 'part-thumbs', title: t('tools.sp.stays_as_shown') }, S.meThumbs.map((d) => thumbImg(d))) : null].filter(Boolean));
      }
    }
    return el;
  }
  function drawOffer() {
    if (!S.offer) { fill(offerBox); return; }
    const x = S.offer;
    fill(offerBox, h('p', { class: 'sug-line' }, '💡 ', t('tools.sp.offer_why', { count: x.n }), ' ',
      h('button', { type: 'button', class: 'button small', onclick: async () => {
        const k = S.partOf(x.i);
        if (k >= 0 && S.paint[k] === x.v) unpaint(k);
        S.offer = null;
        await paintRange(x.lo, x.hi, x.v);
        zoomTo(x.lo, x.hi);
        redraw();
      } }, t('tools.sp.offer_stretch', { count: x.n }))));
  }
  function drawParts() {
    const parts = S.parts();
    const used = new Set(S.paint);
    const palette = h('div', { class: 'palette', role: 'radiogroup', 'aria-label': t('tools.sp.palette') },
      h('span', { class: 'muted' }, t('tools.sp.paint')),
      S.labels.map((L, li) => h('span', { class: `pal${S.brush === li ? ' on' : ''}` },
        h('button', { type: 'button', class: 'pal-pick', role: 'radio', 'aria-checked': String(S.brush === li), title: t('tools.sp.brush_title'),
          onclick: () => { S.brush = li; drawParts(); } }, kbd(String(li + 1)), chip(li)),
        h('button', { type: 'button', class: 'linkish', onclick: () => { S.choosing = li; drawParts(); } }, t('tools.sp.who')),
        suggestionButton(li))),
      S.labels.length < 6 ? h('button', { type: 'button', class: 'linkish', onclick: () => {
        S.labels.push({ choice: null });
        S.brush = S.labels.length - 1;
        S.choosing = S.brush;
        S.touched = true;
        drawParts();
      } }, t('tools.sp.add_label')) : null,
      h('span', { class: 'pal-sep muted' }, t('tools.sp.or_not_person')),
      BRUSHES.map(([key, letter]) => h('span', { class: `pal${S.brush === key ? ' on' : ''}` },
        h('button', { type: 'button', class: 'pal-pick', role: 'radio', 'aria-checked': String(S.brush === key), onclick: () => { S.brush = key; drawParts(); } },
          kbd(`⇧${letter}`), chip(key)))));
    const list = h('div', { class: 'parts' }, parts.map((p) => {
      const thumbs = [...S.dets.values()].filter((d) => d.i >= p.lo && d.i <= p.hi).slice(0, parts.length > 6 ? 1 : 3);
      const b = h('button', { type: 'button', class: 'part', 'data-part': String(p.j), title: t('tools.sp.part_title'),
        onclick: () => { S.paint[p.j] = S.brush; S.touched = true; redraw(); } },
      chip(p.paint, true),
      h('span', { class: 'part-thumbs' }, thumbs.map((d) => thumbImg(d.det))),
      h('span', { class: 'part-txt' }, h('strong', {}, t('tools.sp.part', { k: p.j + 1 })), h('small', {}, count('dets', p.hi - p.lo + 1))));
      b.style.setProperty('--lc', S.colorOf(p.paint));
      return b;
    }));
    // the same chooser across redraws (a mark's suggestion, the card images, a neighbours check arriving) while it is
    // open for this label; a label added meanwhile (its "same as C" choice) makes a new one
    const choosing = S.choosing !== null ? keptChooser(S, `${S.choosing}/${S.labels.length}`, {
      title: t('tools.sp.label_who', { label: LETTER(S.choosing) }), compact: true,
      about: { tracklets: [row.id], t0: row.t0, t1: row.t1, camera: row.camera, exclude: me ? [me.id] : [] },
      extras: [me ? { kind: 'stays', person: me, text: t('tools.ch.stays', { name: nameOf(me) }) } : null,
        ...S.labels.map((L, li) => (li !== S.choosing ? { kind: 'label', k: li, text: t('tools.sp.same_as_label', { label: LETTER(li) }) } : null))].filter(Boolean),
      onPick: (c) => {
        const at = S.choosing;
        S.choosing = null;
        if (c.kind === 'label') { S.paint = S.paint.map((x) => (x === at ? c.k : x)); S.touched = true; redraw(); } else choose(at, c);
      },
      onCancel: () => { S.choosing = null; drawParts(); },
    }) : null;
    fill(partsBox, h('h4', {}, t('tools.sp.parts_title', { count: parts.length })), palette, choosing, list, afterBars(parts, used));
  }
  // the server's suggestion for a label, as a one-click choice with its why (only while the label is used by a person
  // segment of a session with a cut, and not already chosen as that)
  function suggestionButton(li) {
    if (!personCuts().length || !S.paint.includes(li)) return null;
    const s = suggestionFor(li);
    const c = S.labels[li].choice;
    if (!s || (c && choiceName(c) === choiceName(s.choice))) return null;
    return h('span', { class: 'sp-suggest' }, h('button', { type: 'button', class: 'button small', title: t('tools.sp.take_title'),
      onclick: () => choose(li, s.choice) }, t('tools.sp.take', { who: choiceName(s.choice) })),
    s.why ? h('small', { class: 'muted' }, ` ${say(s.why)}`) : null);
  }
  function afterBars(parts) {
    const people = [...new Set(S.paint.filter((p) => !isVerdict(p)))];
    const width = Math.max(1, n - 1);
    const pos = (i) => (100 * i) / width;
    const lanes = people.map((p) => {
      const bar = h('div', { class: 'after-bar' });
      parts.forEach((part) => {
        const q = part.paint;
        // a verdict stretch stays in the lane of the person whose part it lies in (positionally): a gap there
        const around = isVerdict(q) ? [part.j - 1, part.j + 1].map((x) => S.paint[x]).find((x) => x !== undefined && !isVerdict(x)) : null;
        if (q !== p && !(isVerdict(q) && around === p)) return;
        const seg = h('span', { class: `after-seg${isVerdict(q) ? (outPaint(q) ? ' after-gap' : ' after-marked') : ''}`,
          title: isVerdict(q) ? t(`edit.detection.${VERDICT_OF[q]}`) : '' });
        seg.style.left = `${pos(part.lo)}%`;
        seg.style.width = `${Math.max(0.6, pos(part.hi + 1) - pos(part.lo))}%`;
        if (!isVerdict(q)) seg.style.background = S.colorOf(p);
        bar.append(seg);
      });
      return h('div', { class: 'after-row' }, h('span', { class: 'after-name' }, chip(p, true), ' ', S.labels[p].choice ? choiceName(S.labels[p].choice) : t('tools.sp.not_said'), ` · ${row.camera}`), bar);
    });
    const only = people.length ? [] : [h('div', { class: 'after-row' }, h('span', { class: 'after-name' }, t('tools.sp.all_flagged')),
      h('div', { class: 'after-bar' }, h('span', { class: 'after-seg after-gap', style: 'left:0;width:100%' })))];
    return h('div', { class: 'after' }, h('span', { class: 'muted small-text' }, t('tools.sp.after')), lanes, only,
      S.paint.some(isVerdict) ? h('p', { class: 'muted small-text' }, t('tools.sp.no_cut')) : null);
  }

  // ---------------------------------------------------------------- the answer
  const shownIn = (lo, hi, skipVerdicts = true) => [...S.dets.values()].filter((d) => d.i >= lo && d.i <= hi
    && (!skipVerdicts || !isVerdict(S.paint[S.partOf(d.i)]))).map((d) => d.det);
  function paintsOf(label) {
    const c = S.labels[label].choice;
    // "stays": this person as the session showed them (their card images next to the label): the one thing the part is
    // compared with, as a part going to another person is compared with that person as shown (owner, 2026-12-03)
    if (c.kind === 'stays') return S.meThumbs.length ? { kind: 'stays', seen: S.meThumbs } : { kind: 'stays' };
    if (c.kind === 'person') return { kind: 'person', identity: c.identity, seen: (c.thumbs || []).slice(0, 3) };
    return { kind: c.kind === 'new' ? 'new' : 'unknown' };
  }
  // the requests of the session (null: nothing said yet): the person segments as a painted split (cuts only where the
  // person changes; nothing about which part keeps the person is assumed), every verdict part as a range verdict
  // A single person segment (no cut) says nothing about who it is unless the person chose someone for it themself (the
  // whole tracklet to another person): unanswered or "stays", only its verdict stretches are sent.
  async function requests() {
    const parts = S.parts();
    const segs = segments();
    const reqs = [];
    const only = segs.length === 1 ? S.labels[segs[0].label].choice : null;
    if (segs.length > 1 || (only && only.kind !== 'stays')) {
      const at = [];
      for (const sg of segs.slice(1)) at.push(await S.detAt(sg.lo));
      const paints = {};
      const out = [];
      for (const sg of segs) {
        const key = LETTER(sg.label);
        paints[key] = paintsOf(sg.label);
        const first = await S.detAt(sg.lo);
        out.push({ paint: key, seen: [...new Set([first, ...shownIn(sg.lo, sg.hi)])].filter((x) => x !== null) });
      }
      const seen = [...new Set([...shownIn(0, n - 1, false), ...out.flatMap((x) => x.seen)])];
      reqs.push({ level: 'tracklet', action: 'split', targets: [row.id], seen: { [row.id]: seen }, at,
        identity: me ? me.id : null, rest: o.rest ? o.rest([row.id]) : [], parts: out, paints });
    }
    for (const p of parts) {
      if (!isVerdict(p.paint)) continue;
      reqs.push({ level: 'detection', action: VERDICT_OF[p.paint], targets: [await S.detAt(p.lo)], range: { tracklet: row.id, lo: p.lo, hi: p.hi } });
    }
    if (!reqs.length) return null;
    return reqs.length === 1 ? reqs[0] : { requests: reqs };
  }
  // with a cut, every part's person must be said by the person (a click on its suggestion, or "who?")
  const unanswered = () => personCuts().length > 0 && segments().some((sg) => !S.labels[sg.label].choice);
  // what Enter would confirm is gone the moment anything changes: until the new preview is drawn it says why instead
  // (a cut just added leaves a part unanswered; Enter must not confirm the preview of before it)
  function schedulePreview() {
    S.ready = false;
    S.commitNow = null;
    S.why = unanswered() ? t('keys.why.unanswered') : t('keys.why.loading');
    clearTimeout(S.pvTimer);
    S.pvTimer = setTimeout(drawPreview, 150);
  }
  let pvCall = 0;
  async function drawPreview() {
    const call = ++pvCall;
    S.ready = false; // (Enter never confirms the previous preview's request while the new one is coming)
    S.commitNow = null;
    S.why = t('keys.why.loading');
    const body = unanswered() ? null : await requests(); // (no request is built while a part's person is not said)
    if (call !== pvCall || S.closed) return;
    const lines = [];
    const byPaint = new Map();
    S.parts().forEach((p) => { if (!byPaint.has(p.paint)) byPaint.set(p.paint, []); byPaint.get(p.paint).push(p.j + 1); });
    for (const [key, ks] of byPaint) lines.push(t('tools.sp.goes', { parts: ks.join(', '), count: ks.length, who: isVerdict(key) ? t(`edit.detection.${VERDICT_OF[key]}`) : S.labels[key].choice ? choiceName(S.labels[key].choice) : t('tools.sp.not_said') }));
    const problem = S.problem ? h('div', { class: 'warn-box', role: 'alert' }, h('p', {}, '⚠ ', t(S.problem.code, S.problem.values || {})),
      S.problem.code === 'edit.stale' ? h('p', {}, t('tools.sp.stale_how'), ' ', h('button', { type: 'button', class: 'button small', onclick: () => o.onStale && o.onStale(S) }, t('tools.sp.reload'))) : null) : null;
    if (!body && !unanswered()) {
      S.why = `${t('tools.sp.no_marks')} ${t('tools.sp.no_change')} (5)`;
      fill(pvBox, h('div', { class: 'pv' }, problem, h('p', { class: 'muted' }, t('tools.sp.no_marks')),
        h('div', { class: 'pv-buttons' },
          h('button', { type: 'button', class: 'button primary', onclick: onePerson }, kbd('5'), t('tools.sp.no_change')),
          h('button', { type: 'button', class: 'button', onclick: () => o.onCancel && o.onCancel(S) }, t('tools.cancel'), kbd('Esc')))));
      return;
    }
    const head = h('p', { class: 'pv-will' }, personCuts().length ? t('tools.sp.preview', { camera: row.camera, marks: count('places', personCuts().length), parts: personCuts().length + 1 })
      : t('tools.sp.preview_flag', { camera: row.camera }));
    if (unanswered()) { // nothing is previewed (or sent) while a part's person is not said
      S.why = t('keys.why.unanswered');
      fill(pvBox, h('div', { class: 'pv' }, problem, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))),
        h('p', { class: 'key-why', role: 'status' }, '⚠ ', S.why),
        previewButtons({ ready: false, chooseFirst: S.why, onCommit: () => {}, onCancel: () => o.onCancel && o.onCancel(S) })));
      return;
    }
    fill(pvBox, h('div', { class: 'pv' }, problem, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))), h('p', { class: 'muted' }, t('tools.thinking'))));
    const got = await preview(asked({ ...body, accept: false, others: (S.memo && S.memo.others) || {}, others_seen: (S.memo && S.memo.othersSeen) || [] }, S.memo));
    if (call !== pvCall || S.closed) return;
    const box = h('div', { class: 'pv', 'aria-live': 'polite' }, problem, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))));
    if (got.error) {
      S.why = t(got.error.code, got.error.values);
      box.append(h('p', { class: 'error' }, S.why),
        previewButtons({ ready: false, onCommit: () => {}, onCancel: () => o.onCancel && o.onCancel(S) }));
      fill(pvBox, box);
      return;
    }
    box.querySelector('.pv-will').append(' ', h('span', { class: 'pv-server' }, say(got.preview.sentence)));
    const v = againstView(got.preview, S.memo, { takeOut: true, onChange: drawPreview });
    S.ready = v.ready && !unanswered();
    // the one rule for Enter (never a warning's override); a part whose person is not said yet first
    const enter = enterOf({ ...v, ready: S.ready, pickText: !v.ready ? v.pickText : t('keys.why.unanswered') }, () => doCommit(body, got.preview, v));
    S.commitNow = enter.run;
    S.why = enter.why;
    box.append(v.el, previewButtons({ view: v, ready: S.ready, onCommit: () => doCommit(body, got.preview, v), onCancel: () => o.onCancel && o.onCancel(S) }));
    box.querySelector('.pv-buttons').append(h('button', { type: 'button', class: 'button', onclick: () => { S.marks = []; S.paint = [0]; S.offer = null; S.touched = true; redraw(); } }, t('tools.sp.clear_marks')));
    fill(pvBox, box);
  }
  async function doCommit(body, pv, v) {
    if (S.busy) return;
    S.busy = true;
    const reply = await commit(asked({ ...body, accept: pv.accept.length ? pv.accept : false, give_way: v.giveWay,
      ...(v.others ? { others: v.others, others_exact: true, others_seen: v.othersSeen || [] } : {}) }, S.memo));
    S.busy = false;
    if (reply && reply.refused) { drawPreview(); return; }
    if (reply && reply.error) { S.problem = reply.error; drawPreview(); return; }
    close();
    o.onDone && o.onDone(reply, S);
  }
  async function onePerson() {
    if (S.busy) return;
    S.busy = true;
    const seen = shownIn(0, n - 1, false);
    const reply = await commit({ level: 'tracklet', action: 'one_person', targets: [row.id], seen: { [row.id]: seen.length ? seen : row.samples.slice(0, 3) } });
    S.busy = false;
    if (reply && reply.error) { S.problem = reply.error; drawPreview(); return; }
    if (reply && reply.refused) return;
    close();
    o.onDone && o.onDone(reply, S);
  }
  S.onePerson = () => { if (!S.marks.length && !S.paint.some(isVerdict)) { onePerson(); return true; } return false; };

  function redraw() {
    if (S.closed) return;
    strip.draw();
    drawOffer();
    drawParts();
    schedulePreview();
    askParts();
  }
  S.redraw = redraw;
  // the State moved and this tracklet is no longer what the session was opened on (editbar.js, afterChanged): said, with
  // Reload (onStale keeps the marks when the tracklet is unchanged) - never a commit on images that may have moved
  S.stale = () => { if (S.closed || (S.problem && S.problem.code === 'edit.stale')) return; S.problem = { code: 'edit.stale', values: {} }; drawPreview(); };
  if (me) {  // the person's card images: shown with the "stays" label and sent as what it was compared with
    get(`/edit/thumbs?identities=${me.id}&k=4`, { quiet: true }).then((r) => {
      const b = r && r.people && r.people[String(me.id)];
      S.meThumbs = ((b && b.thumbs) || []).filter((d) => !S.byDet.has(d)).slice(0, 3);
      if (S.meThumbs.length) redraw();
    }).catch(() => {});
  }
  function close() {
    S.closed = true;
    sessions.delete(row.id);
    keys.remove();
    unguard();
  }
  S.close = close;

  // ---------------------------------------------------------------- keys (scope session: they win over the prompt's)
  const keys = layer({ scope: 'session', el: root, keys: [
    { keys: ['1', '2', '3', '4', '5', '6', '7', '8', '9'], label: 'help.keys.brush', run: (e) => {
      const k = Number(e.key);
      if (k === 5 && S.onePerson()) return true;
      if (k <= S.labels.length) { S.brush = k - 1; drawParts(); }
      return true; // the session's digits never fall through to the prompt (no "4 = not sure" by accident)
    } },
    ...BRUSHES.map(([key, letter]) => ({ keys: [`Shift+${letter}`], label: 'help.keys.brush_verdict', run: () => { S.brush = key; drawParts(); return true; } })),
    { keys: ['P', 'M', 'U'], label: 'help.keys.paint_part', run: (e) => {
      const over = document.querySelector('.part:hover');
      if (!over || !root.contains(over)) return false;
      const j = Number(over.dataset.part);
      const v = PAINT_OF[{ P: 'not_object', M: 'mixed', U: 'unusable' }[e.key.toUpperCase()]];
      S.paint[j] = S.paint[j] === v ? personNear(j) : v;
      S.touched = true;
      redraw();
      return true;
    } },
    // Enter confirms; while it cannot, it says why where the preview is (S.why: the state the preview shows)
    { keys: ['Enter'], label: 'help.keys.enter', at: () => pvBox.querySelector('.pv-buttons') || pvBox,
      why: () => (S.commitNow && !S.busy ? null : S.busy ? t('keys.why.saving') : S.why || t('keys.why.loading')),
      run: () => { S.commitNow(); return true; } },
    { keys: ['Escape'], label: 'help.keys.esc', run: () => { o.onCancel && o.onCancel(S); return true; } },
  ] });
  // a session no longer on the page holds nothing to lose (as registry.sessionFor and keys.js treat it)
  const unguard = guardLeave(() => (S.dirty() && !S.closed && root.isConnected ? t('tools.sp.unsaved', { camera: row.camera }) : null));

  // ---------------------------------------------------------------- opening
  const title = t('tools.sp.title', { camera: row.camera, from: clock(row.t0), to: clock(row.t1), dets: count('dets', n) });
  root.append(...[h('h4', {}, title), h('p', { class: 'how' }, t('tools.sp.how')), o.why ? h('p', { class: 'suggestion' }, o.why) : null,
    strip.box, offerBox, partsBox, pvBox].filter(Boolean)); // (append(null) writes "null")
  sessions.set(row.id, S);
  S.start = async () => {
    await Promise.all([S.detAt(0), S.detAt(n - 1)]);
    if (o.verdict) { // an image verdict whose neighbours look the same: that stretch painted (or offered)
      const { det, verdict, nb } = o.verdict;
      for (const m of nb.marks || []) { S.dets.set(m.i, { det: m.det, i: m.i, t: m.t }); S.byDet.set(m.det, m.i); }
      S.byDet.set(det, nb.i);
      S.touched = true;
      const v = PAINT_OF[verdict];
      if (nb.preselect) await paintRange(nb.lo, nb.hi, v);
      else { await paintRange(nb.i, nb.i, v); S.offer = { lo: nb.lo, hi: nb.hi, n: nb.n, v, verdict, i: nb.i }; }
      zoomTo(nb.preselect ? nb.lo : nb.i, nb.preselect ? nb.hi : nb.i);
    } else if (o.mark !== undefined && o.mark !== null) {
      const i = await indexOf(Number(o.mark));
      if (i !== null) {
        S.touched = true;
        const at = i > 0 ? i : 1;
        zoomTo(Math.max(0, i - 12), Math.min(n - 1, i + 12));
        if (at < n) { addMark(at, await S.detAt(at)); await newLabel(at); }
      }
    } else if (o.zoomAt !== undefined && o.zoomAt !== null) {
      const i = await indexOf(Number(o.zoomAt));
      if (i !== null) { S.stack = [{ lo: 0, hi: n - 1 }]; S.window = { lo: Math.max(0, i - 24), hi: Math.min(n - 1, i + 24) }; S.hint = i; S.centerHint = true; }
    }
    redraw();
  };
  S.start();
  root.focusFirst = () => root.querySelector('.ss-strip button')?.focus({ preventScroll: true });
  return S;
}

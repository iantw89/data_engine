// MOCK-UP part C (temporary): the neighbours check. After ONE image gets a detection verdict ("Two people in one
// pose", "Not a person", "Unusable"), a strip of that tracklet's images opens around it - the split view's strip
// (STRIP_N images over a window, a zoom between two images), at the detection level - with a suggested RANGE
// pre-selected, a reason line, the count, "Only this image" / "The whole tracklet", the REAL preview line and one
// confirm (= one answer). Nothing is saved (guard.js). Data: data/<recording>.c.json from the read-only measurement
// (scratchpad/measure/neigh_cases.py): real detections, boxes, joints and the owner's real hand marks.
// FAKE: the seed verdict itself (the mock starts as if it had just been given) and the range rule running in the
// page (the server would compute it); everything else is real.
import { clock, count, fill, h, kbd, preview, say, t, toast } from '../tools/kit.js';
import { imageCell } from '../tools/detection.js';

const STRIP_N = 12;
const CAP = 500; // config.EDIT_MAX_TARGETS: the most images one answer may name

export function neighboursPage(main, c, link, keys) {
  const n = c.dets.length;
  const seed = c.seed_i;
  const owner = new Set(c.owner_marked || []);
  const sug = c.suggest;
  const st = {
    mode: sug ? (c.whole ? 'whole' : 'range') : 'only',
    lo: sug ? sug.lo : seed, hi: sug ? sug.hi : seed,
    out: new Set(), add: new Set(), // unticked inside the range, added outside it
    win: null, stack: [], end: 'hi', drag: null, pv: null, timer: null,
  };
  const pad = Math.max(6, Math.round((st.hi - st.lo + 1) * 0.25));
  st.win = c.whole ? { lo: 0, hi: n - 1 } : { lo: Math.max(0, st.lo - pad), hi: Math.min(n - 1, st.hi + pad) };
  const verdictLabel = t(`mock.c_verdict.${c.verdict}`);
  const stripBox = h('div', { class: 'strip-panel c-strip' });
  const infoBox = h('div', { class: 'c-info' });
  const pvBox = h('div', { class: 'pv-slot' });

  function selected() {
    if (st.mode === 'only') return [seed];
    const lo = st.mode === 'whole' ? 0 : st.lo;
    const hi = st.mode === 'whole' ? n - 1 : st.hi;
    const out = [];
    for (let i = lo; i <= hi; i += 1) if (!st.out.has(i)) out.push(i);
    for (const i of st.add) if (i < lo || i > hi) out.push(i);
    if (!out.includes(seed)) out.push(seed);
    return out.sort((a, b) => a - b);
  }
  const isSel = (i) => selected().includes(i);
  // STRIP_N images over the window, always the seed and the range ends inside it
  function visible() {
    const { lo, hi } = st.win;
    const len = hi - lo + 1;
    const set = new Set();
    if (len <= STRIP_N) for (let i = lo; i <= hi; i += 1) set.add(i);
    else for (let k = 0; k < STRIP_N; k += 1) set.add(lo + Math.round((k * (len - 1)) / (STRIP_N - 1)));
    for (const i of [seed, st.lo, st.hi]) if (i >= lo && i <= hi) set.add(i);
    return [...set].sort((a, b) => a - b);
  }
  function setEnd(which, i) {
    st.mode = 'range';
    if (which === 'lo') st.lo = Math.min(i, st.hi); else st.hi = Math.max(i, st.lo);
    if (seed < st.lo) st.lo = seed;
    if (seed > st.hi) st.hi = seed;
    st.end = which;
    changed();
  }
  function changed() { st.pv = null; draw(); }

  function drawStrip() {
    const vis = visible();
    const sel = new Set(selected());
    const cells = [];
    vis.forEach((i, k) => {
      const d = c.dets[i];
      const isLo = st.mode !== 'only' && i === (st.mode === 'whole' ? 0 : st.lo);
      const isHi = st.mode !== 'only' && i === (st.mode === 'whole' ? n - 1 : st.hi);
      const box = h('input', { type: 'checkbox', checked: sel.has(i), disabled: i === seed, 'aria-label': t('mock.c_tick', { time: clock(d.t) }),
        onchange: (e) => {
          const inRange = st.mode !== 'only' && i >= st.lo && i <= st.hi;
          if (st.mode === 'only') { st.mode = 'range'; st.lo = seed; st.hi = seed; }
          if (e.target.checked) { st.out.delete(i); if (!(i >= st.lo && i <= st.hi)) st.add.add(i); } else if (inRange || st.mode === 'whole') st.out.add(i); else st.add.delete(i);
          changed();
        } });
      const li = h('li', { class: `strip-cell c-cell${sel.has(i) ? ' c-in' : ''}${i === seed ? ' c-seed' : ''}${owner.has(d.det) ? ' c-owner' : ''}`, 'data-i': String(i) },
        h('div', { class: 'c-handles' },
          isLo ? h('button', { type: 'button', class: 'button small c-handle', title: t('mock.c_drag'), onpointerdown: () => { st.drag = 'lo'; }, onclick: () => { st.end = 'lo'; draw(); } }, '⟨ ', t('mock.c_start')) : null,
          isHi ? h('button', { type: 'button', class: 'button small c-handle', title: t('mock.c_drag'), onpointerdown: () => { st.drag = 'hi'; }, onclick: () => { st.end = 'hi'; draw(); } }, t('mock.c_end'), ' ⟩') : null),
        imageCell(d.det, 'thumb', { row: c.tracklet, ring: i === seed }),
        h('label', { class: 'small-text c-tickline' }, box, ' ', clock(d.t), i === seed ? h('strong', {}, ` · ${t('mock.c_this')}`) : null),
        owner.has(d.det) ? h('span', { class: 'badge warn small-text' }, t('mock.c_owner_mark')) : null);
      // shift-click on an image moves the nearer end of the range to it
      li.addEventListener('click', (e) => { if (!e.shiftKey) return; e.preventDefault(); e.stopPropagation(); setEnd(Math.abs(i - st.lo) <= Math.abs(i - st.hi) ? 'lo' : 'hi', i); }, true);
      li.addEventListener('pointerup', () => { if (st.drag) { const w = st.drag; st.drag = null; setEnd(w, i); } });
      cells.push(li);
      const next = vis[k + 1];
      if (next !== undefined && next - i > 1) {
        const inside = [];
        for (let j = i + 1; j < next; j += 1) if (sel.has(j)) inside.push(j);
        cells.push(h('li', { class: `strip-gap${inside.length ? ' c-gap-in' : ''}` }, h('button', { type: 'button', class: 'button small zoom', title: t('tools.sp.zoom_title'),
          onclick: () => { st.stack.push(st.win); st.win = { lo: i, hi: next }; draw(); } }, '🔍', h('span', { class: 'small-text' }, t('tools.sp.zoom', { count: next - i - 1 })),
          inside.length ? h('span', { class: 'small-text c-gap-count' }, t('mock.c_gap_sel', { count: inside.length })) : null)));
      }
    });
    const first = c.dets[st.win.lo];
    const last = c.dets[st.win.hi];
    fill(stripBox,
      h('div', { class: 'nav' },
        h('span', { class: 'muted' }, t('tools.sp.spread', { count: vis.length, from: clock(first.t), to: clock(last.t), all: st.win.hi - st.win.lo + 1 })),
        st.stack.length ? h('button', { type: 'button', class: 'button small', onclick: () => { st.win = st.stack.pop(); draw(); } }, t('tools.sp.zoom_out')) : null,
        h('button', { type: 'button', class: 'button small', onclick: () => { st.stack.push(st.win); st.win = { lo: 0, hi: n - 1 }; draw(); } }, t('tools.sp.whole'))),
      h('ol', { class: 'strip work-strip' }, cells));
  }

  function drawInfo() {
    const sel = selected();
    const reason = c.suggest ? t(c.reason, c.values) : t('mock.c_reason_none');
    const lo = c.dets[sel[0]];
    const hi = c.dets[sel[sel.length - 1]];
    const ownerLine = owner.size ? (() => {
      const marked = c.dets.filter((d) => owner.has(d.det));
      const inside = marked.filter((d) => sel.includes(d.i)).length;
      return h('p', { class: 'mock-note' }, t('mock.c_owner_vs', { marked: owner.size, from: clock(marked[0].t), to: clock(marked[marked.length - 1].t),
        inside, count: sel.length, extra: sel.length - inside }));
    })() : null;
    fill(infoBox,
      h('p', { class: c.suggest ? '' : 'muted' }, c.suggest ? '💡 ' : '', reason),
      c.real_person ? h('p', { class: 'warn' }, t('mock.c_real_person')) : null,
      ownerLine,
      h('p', { class: 'la-count' }, t('mock.c_count', { count: sel.length, from: clock(lo.t), to: clock(hi.t) })),
      h('div', { class: 'acts c-acts', role: 'toolbar' },
        h('button', { type: 'button', class: `button${st.mode === 'only' ? ' primary' : ''}`, 'aria-pressed': String(st.mode === 'only'), onclick: () => { st.mode = 'only'; changed(); } }, kbd('1'), t('mock.c_only')),
        c.suggest && !c.whole ? h('button', { type: 'button', class: `button${st.mode === 'range' ? ' primary' : ''}`, 'aria-pressed': String(st.mode === 'range'),
          onclick: () => { st.mode = 'range'; st.lo = c.suggest.lo; st.hi = c.suggest.hi; st.out.clear(); st.add.clear(); changed(); } }, kbd('2'), t('mock.c_suggested', { count: c.suggest.hi - c.suggest.lo + 1 })) : null,
        h('button', { type: 'button', class: `button${st.mode === 'whole' ? ' primary' : ''}`, 'aria-pressed': String(st.mode === 'whole'), onclick: () => { st.mode = 'whole'; st.out.clear(); changed(); } }, kbd('3'), t('mock.c_whole', { count: n }))),
      h('p', { class: 'muted small-text' }, t('mock.c_how')));
  }

  // the REAL preview line: detection verdicts on the selection (one answer), or the tracklet-level "Not a person"
  async function drawPreview() {
    const sel = selected();
    const dets = sel.map((i) => c.dets[i].det);
    const tracklet = st.mode === 'whole' && c.verdict === 'not_object';
    const shown = visible().map((i) => c.dets[i].det);
    // FAKE (limit): one answer names at most CAP images; the plan proposes the tracklet-level action instead
    const body = tracklet ? { level: 'tracklet', action: 'not_person', targets: [c.tracklet], seen: { [c.tracklet]: shown } }
      : { level: 'detection', action: c.verdict, targets: dets.slice(0, CAP) };
    if (!st.pv) {
      fill(pvBox, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
      st.pv = await preview({ ...body, accept: false });
    }
    const got = st.pv;
    const box = h('div', { class: 'pv' });
    if (got.error) box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values)));
    else box.append(...[h('p', { class: 'pv-will' }, say(got.preview.sentence)), tracklet ? h('p', { class: 'muted small-text' }, t('mock.c_as_tracklet')) : null,
      !tracklet && dets.length > CAP ? h('p', { class: 'warn small-text' }, t('mock.c_cap', { count: dets.length, cap: CAP })) : null].filter(Boolean));
    box.append(h('div', { class: 'actions' },
      h('button', { type: 'button', class: 'button primary pv-commit', onclick: async () => {
        const { commit } = await import('../tools/kit.js');
        await commit({ ...body, accept: true });
      } }, t('mock.c_confirm', { count: tracklet ? n : Math.min(dets.length, CAP) }), kbd('Enter')),
      h('button', { type: 'button', class: 'button', onclick: () => { st.mode = 'only'; changed(); } }, t('mock.c_cancel'), kbd('Esc'))));
    fill(pvBox, box);
  }

  function draw() {
    drawStrip();
    drawInfo();
    clearTimeout(st.timer);
    st.timer = setTimeout(drawPreview, 150);
  }

  fill(main, h('div', { class: 'tools person-page c-page' },
    h('p', {}, h('a', { href: link('') }, '← ', t('mock.back'))),
    h('h1', {}, t(`mock.c_case.${c.case}`)),
    h('p', {}, t('mock.c_context', { verdict: verdictLabel, camera: c.camera, time: clock(c.dets[seed].t), name: c.identity !== null ? t('identity.person', { n: String(c.identity) }) : t('mock.c_nobody') })),
    h('p', { class: 'muted small-text' }, t('mock.c_seed_sim')),
    h('section', { class: 'c-dock' }, h('div', { class: 'dock-top' }, h('strong', {}, t('mock.c_title', { verdict: verdictLabel }))), infoBox, stripBox, pvBox)));
  draw();
  keys((e) => {
    const k = e.key;
    if (k === '1') { st.mode = 'only'; changed(); return true; }
    if (k === '2' && c.suggest && !c.whole) { st.mode = 'range'; st.lo = c.suggest.lo; st.hi = c.suggest.hi; changed(); return true; }
    if (k === '3') { st.mode = 'whole'; changed(); return true; }
    // [ ] move the start / end outward by one image, { } inward (Shift)
    if (k === '[') { setEnd('lo', Math.max(0, st.lo - 1)); return true; }
    if (k === '{') { setEnd('lo', Math.min(seed, st.lo + 1)); return true; }
    if (k === ']') { setEnd('hi', Math.min(n - 1, st.hi + 1)); return true; }
    if (k === '}') { setEnd('hi', Math.max(seed, st.hi - 1)); return true; }
    if (k === 'Enter') { pvBox.querySelector('.pv-commit')?.click(); return true; }
    if (k === 'Escape') { st.mode = 'only'; changed(); return true; }
    return false;
  });
  return { st };
}

export function noData(main) { toast(t('mock.c_nodata')); fill(main, h('p', {}, t('mock.c_nodata'))); }

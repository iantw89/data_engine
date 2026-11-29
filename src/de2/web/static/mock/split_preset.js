// MOCK-UP (temporary): FAKE fork of tools/split.js's splitView (read 2026-11-29), for the decided part C:
// * opens with the SUGGESTED STRETCH already marked (two "Starts here" marks) and painted with the verdict
//   (o.preset = {marks: [{det, i, t}], paint: '!M'|'!P'|'!U', window: {lo, hi}, dets: [all dets of the tracklet]});
// * a part painted "not a person" / "two people" / "unusable" does NOT cut: the "after" bars show one lane with a gap;
// * the verdict keys (P M U) paint the part under the pointer instead of acting on the image (no other editor opens);
// * a verdict stretch is ONE range statement (here previewed as detection verdicts on the stretch, the first 500 when
//   longer: the server has no range verdict yet).
// Everything else - the strip, zoom, marks, the parts and their machine suggestion (GET edit/split-parts), the person
// chooser, the preview - is the real component's code.
// Split (docs/REDESIGN.md 12.1 / 12.5): one tracklet (or one camera lane: the tracklet under the first mark) that
// changes person, and a whole track cut at one moment in every camera at once.
// splitView({rows, identity, rest, zoomAt, why, mode: 'split' | 'look', onDone, onCancel}) -> element
// * a coarse strip over the lane (GET edit/strip): tracklet boundaries are ticks, gaps thin breaks; 🔍 between two
//   images looks closer; "✂ Starts here" marks the first image of each different person (several);
// * the PARTS between the marks are painted: people A, B, C… (each answered with the person chooser; the machine's
//   suggestion is pre-filled per label, parts that look alike share a label: GET edit/split-parts, from appearance and
//   3D) and three paints for a whole part that is not a person: "Not a person", "Two people in one pose", "Unusable";
//   NOTHING is assumed about which part keeps the person: the human paints;
// * "After" bars show the resulting lanes per person; the whole split (cuts + assignments + part verdicts) is ONE answer
//   (POST edit/preview, then edit/commit; `split` with parts and paints);
// * no mark: "No change - one person all the way" (one_person).
// trackSplitView({track, identity, rest, onDone, onCancel}) -> element: pick an instant by scrubbing the track's
// cameras side by side (GET edit/track-instant); from there on it is someone else (split_track, one answer).
import { clock, commit, count, ctx, fill, get, h, kbd, nameOf, preview, say, span, sum, t, thumbImg } from '../tools/kit.js';
import { imageCell } from '../tools/detection.js';
import { chooser, choiceName } from '../tools/chooser.js';
import { againstView, previewButtons } from '../tools/preview.js';

const STRIP_N = 12;
const COLORS = ['#2f6fcb', '#c2410c', '#15803d', '#7e22ce', '#b45309', '#0e7490', '#be185d', '#4d7c0f'];
const VERDICT_PAINTS = [['!P', 'not_object', 'P'], ['!M', 'mixed', 'M'], ['!U', 'unusable', 'U']];
const LETTER = (i) => String.fromCharCode(65 + i);

export function splitPreset(o) {
  const rows = o.rows;
  const look = o.mode === 'look';
  const st = { marks: new Map(), window: rows.map((r, k) => ({ k, lo: 0, hi: r.n - 1 })), stack: [], loaded: new Map(), dets: new Map(),
    parts: null, labels: [], paint: [], brush: 0, choosing: null, memo: {}, pvTimer: null };
  const root = h('div', { class: `strip-panel${look ? ' look' : ''}` });
  const stripBox = h('div', {}, h('p', { class: 'muted' }, t('app.loading')));
  const partsBox = h('div', { class: 'parts-box' });
  const pvBox = h('div', { class: 'pv-slot' });
  const t0 = Math.min(...rows.map((r) => r.t0));
  const t1 = Math.max(...rows.map((r) => r.t1));
  const cam = rows[0].camera;
  // FAKE: the preset (the server would return it with the verdict: the suggested stretch)
  const pre = o.preset || null;
  if (pre) {
    for (const m of pre.marks) st.marks.set(m.det, { det: m.det, k: 0, i: m.i, t: m.t });
    if (pre.window) { st.stack.push(st.window); st.window = [{ k: 0, lo: pre.window.lo, hi: pre.window.hi }]; }
  }

  async function fetchSegment(seg, n) {
    const r = rows[seg.k];
    const key = `${r.id}:${seg.lo}:${seg.hi}:${n}`;
    let data = st.loaded.get(key);
    if (!data) {
      try { data = await get(`/edit/strip?tracklet=${r.id}&lo=${seg.lo}&hi=${seg.hi}&n=${Math.max(1, Math.min(60, n))}`, { quiet: true }); } catch (_) { data = null; }
      if (data) st.loaded.set(key, data);
    }
    return data ? data.dets.map((d) => ({ ...d, k: seg.k, row: r.id })) : [];
  }
  // STRIP_N images over the window's segments, in proportion to their length
  async function loadWindow() {
    const segs = st.window.filter((s) => s.hi >= s.lo);
    const lens = segs.map((s) => s.hi - s.lo + 1);
    const all = sum(lens, (x) => x);
    const budget = Math.min(STRIP_N, all);
    const share = lens.map((x) => (x / all) * budget);
    const give = share.map(Math.floor);
    let left = budget - sum(give, (x) => x);
    share.map((x, i) => [x - Math.floor(x), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { give[i] += 1; left -= 1; } });
    const got = await Promise.all(segs.map((s, i) => (give[i] ? fetchSegment(s, give[i]) : Promise.resolve([]))));
    let list = got.flat();
    for (const m of st.marks.values()) { // a mark inside the window is always shown
      if (!list.some((d) => d.det === m.det) && segs.some((sg) => sg.k === m.k && m.i >= sg.lo && m.i <= sg.hi)) list.push({ det: m.det, i: m.i, t: m.t, k: m.k, row: rows[m.k].id });
    }
    list = list.sort((a, b) => (a.k - b.k) || (a.i - b.i));
    for (const d of list) st.dets.set(d.det, d);
    return { list, all };
  }
  const markedK = () => (st.marks.size ? [...st.marks.values()][0].k : null);
  async function drawStrip() {
    const { list, all } = await loadWindow();
    const cells = [];
    list.forEach((d, idx) => {
      const li = h('li', { class: 'strip-cell' }, imageCell(d.det, 'thumb', { row: d.row }));
      if (!look && d.i > 0) {
        const other = markedK() !== null && markedK() !== d.k;
        const mark = h('button', { type: 'button', class: 'button small mark', title: other ? t('tools.sp.one_tracklet') : t('tools.sp.mark_title'), disabled: other },
          t('tools.sp.mark'));
        const paintMark = () => {
          const on = st.marks.has(d.det);
          li.classList.toggle('marked', on);
          mark.classList.toggle('primary', on);
          mark.setAttribute('aria-pressed', String(on));
          li.querySelector('.badge')?.remove();
          if (on) li.prepend(h('span', { class: 'badge warn' }, t('tools.sp.marked')));
        };
        mark.addEventListener('click', () => {
          if (st.marks.has(d.det)) st.marks.delete(d.det); else st.marks.set(d.det, { det: d.det, k: d.k, i: d.i, t: d.t });
          st.parts = null;
          drawStrip();
          loadParts();
        });
        li.append(mark);
        paintMark();
      }
      cells.push(li);
      const next = list[idx + 1];
      if (!next) return;
      if (next.k === d.k && next.i - d.i > 1) {
        cells.push(h('li', { class: 'strip-gap' }, h('button', { type: 'button', class: 'button small zoom', title: t('tools.sp.zoom_title'),
          onclick: () => { st.stack.push(st.window); st.window = [{ k: d.k, lo: d.i, hi: next.i }]; drawStrip(); } }, '🔍', h('span', { class: 'small-text' }, t('tools.sp.zoom', { count: next.i - d.i - 1 })))));
      } else if (next.k !== d.k) {
        const gap = next.t - d.t > 2 * ctx.hz;
        cells.push(h('li', { class: `strip-tick${gap ? ' gap' : ''}`, title: gap ? t('tools.sp.gap', { s: Math.round((next.t - d.t) / ctx.hz) }) : t('tools.sp.boundary') },
          h('button', { type: 'button', class: 'tick-btn', title: t('tools.sp.zoom_title'), onclick: () => {
            st.stack.push(st.window);
            const w = [{ k: d.k, lo: d.i, hi: rows[d.k].n - 1 }];
            for (let k = d.k + 1; k < next.k; k += 1) w.push({ k, lo: 0, hi: rows[k].n - 1 });
            w.push({ k: next.k, lo: 0, hi: next.i });
            st.window = w;
            drawStrip();
          } }, next.k - d.k > 1 ? `+${next.k - d.k - 1}` : '')));
      }
    });
    const first = list[0];
    const last = list[list.length - 1];
    fill(stripBox,
      h('div', { class: 'nav' },
        h('span', { class: 'muted' }, first && last ? t('tools.sp.spread', { count: list.length, from: clock(first.t), to: clock(last.t), all }) : ''),
        st.stack.length ? h('button', { type: 'button', class: 'button small', onclick: () => { st.window = st.stack.pop(); drawStrip(); } }, t('tools.sp.zoom_out')) : null,
        st.stack.length ? h('button', { type: 'button', class: 'button small', onclick: () => { st.window = rows.map((r, k) => ({ k, lo: 0, hi: r.n - 1 })); st.stack = []; drawStrip(); } }, t('tools.sp.whole')) : null),
      h('ol', { class: 'strip work-strip' }, cells));
  }
  function zoomAround(det) {
    // open zoomed around a suggested change point (a detection of one of the rows)
    get(`/edit/step?det=${det}&by=0`, { quiet: true }).then((info) => {
      const k = rows.findIndex((r) => r.id === info.tracklet);
      if (k < 0) return;
      st.stack.push(st.window);
      st.window = [{ k, lo: Math.max(0, info.i - 24), hi: Math.min(rows[k].n - 1, info.i + 24) }];
      drawStrip();
    }).catch(() => {});
  }

  // ---------------------------------------------------------------- the parts and their paints
  async function loadParts() {
    if (look) return;
    if (!st.marks.size) { st.parts = null; drawParts(); return; }
    const k = markedK();
    const marks = [...st.marks.values()].sort((a, b) => a.i - b.i);
    const q = new URLSearchParams({ tracklet: String(rows[k].id), at: marks.map((m) => m.det).join(',') });
    if (o.identity) q.set('identity', String(o.identity.id));
    fill(partsBox, h('p', { class: 'muted' }, t('tools.thinking')));
    let data;
    try { data = await get(`/edit/split-parts?${q}`, { quiet: true }); } catch (_) { return; }
    if (marks.map((m) => m.det).join(',') !== [...st.marks.values()].sort((a, b) => a.i - b.i).map((m) => m.det).join(',')) return; // marks changed meanwhile
    st.parts = data.parts.map((p, j) => ({ ...p, lo: j ? marks[j - 1].i : 0, hi: j < marks.length ? marks[j].i - 1 : rows[k].n - 1 }));
    // the machine's suggestion per label (only a suggestion: the person paints)
    st.labels = data.labels.map((L) => ({ choice: suggestionChoice(L.suggestion), suggested: true, why: L.why }));
    st.paint = st.parts.map((p) => p.label);
    st.brush = 0;
    if (pre && pre.paint && !st.presetDone) { // FAKE: the stretch between the two marks is painted with the verdict
      const j = st.parts.findIndex((p) => p.lo === pre.marks[0].i);
      if (j >= 0) { st.paint[j] = pre.paint; st.brush = pre.paint; }
      // the parts on both sides of the stretch are the same person (one label): the tracklet stays one
      const stays = st.labels.findIndex((L) => L.choice && L.choice.kind === 'stays');
      const keep = stays >= 0 ? stays : st.paint.find((x) => !isVerdict(x));
      st.paint = st.paint.map((x) => (isVerdict(x) ? x : keep ?? x));
      st.presetDone = true;
    }
    drawParts();
  }
  function suggestionChoice(s) {
    if (!s) return { kind: 'unknown' };
    if (s.kind === 'stays') return { kind: 'stays', person: o.identity };
    if (s.kind === 'person' && s.brief) return { kind: 'person', ...s.brief };
    return { kind: 'unknown' };
  }
  const isVerdict = (p) => typeof p === 'string';
  const colorOf = (p) => (isVerdict(p) ? '#6b7280' : COLORS[p % COLORS.length]);
  function chip(p, small = false) {
    const el = h('span', { class: `label-chip${small ? ' small' : ''}` }, h('b', {}, isVerdict(p) ? '✕' : LETTER(p)));
    el.style.setProperty('--lc', colorOf(p));
    if (!small) {
      if (isVerdict(p)) el.append(` ${t(`edit.detection.${VERDICT_PAINTS.find((v) => v[0] === p)[1]}`)}`);
      else el.append(...[` ${choiceName(st.labels[p].choice)}`, st.labels[p].suggested ? h('small', {}, ` · ${t('tools.suggested')}`) : null].filter(Boolean));
    }
    return el;
  }
  function drawParts() {
    if (look) return;
    if (!st.marks.size || !st.parts) {
      fill(partsBox);
      fill(pvBox, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.sp.no_marks')),
        h('div', { class: 'pv-buttons' },
          h('button', { type: 'button', class: 'button', onclick: onePerson }, kbd('5'), t('tools.sp.no_change')),
          h('button', { type: 'button', class: 'button', onclick: () => o.onCancel && o.onCancel() }, t('tools.cancel'), kbd('Esc')))));
      return;
    }
    const palette = h('div', { class: 'palette', role: 'radiogroup', 'aria-label': t('tools.sp.palette') },
      h('span', { class: 'muted' }, t('tools.sp.paint')),
      st.labels.map((L, li) => h('span', { class: `pal${st.brush === li ? ' on' : ''}` },
        h('button', { type: 'button', class: 'pal-pick', role: 'radio', 'aria-checked': String(st.brush === li), title: t('tools.sp.brush_title'),
          onclick: () => { st.brush = li; drawParts(); } }, kbd(String(li + 1)), chip(li)),
        h('button', { type: 'button', class: 'linkish', onclick: () => { st.choosing = li; drawParts(); } }, t('tools.sp.who')))),
      st.labels.length < 6 ? h('button', { type: 'button', class: 'linkish', onclick: () => {
        st.labels.push({ choice: { kind: 'unknown' }, suggested: false });
        st.brush = st.labels.length - 1;
        st.choosing = st.brush;
        drawParts();
      } }, t('tools.sp.add_label')) : null,
      h('span', { class: 'pal-sep muted' }, t('tools.sp.or_not_person')),
      VERDICT_PAINTS.map(([key, , letter]) => h('span', { class: `pal${st.brush === key ? ' on' : ''}` },
        h('button', { type: 'button', class: 'pal-pick', role: 'radio', 'aria-checked': String(st.brush === key), onclick: () => { st.brush = key; drawParts(); } },
          kbd(`⇧${letter}`), chip(key)))));
    const list = h('div', { class: 'parts' }, st.parts.map((p, j) => {
      const b = h('button', { type: 'button', class: 'part', title: t('tools.sp.part_title'), onclick: () => { st.paint[j] = st.brush; drawParts(); } },
        chip(st.paint[j], true),
        h('span', { class: 'part-thumbs' }, p.thumbs.slice(0, st.parts.length > 6 ? 1 : 3).map((d) => thumbImg(d))),
        h('span', { class: 'part-txt' }, h('strong', {}, t('tools.sp.part', { k: j + 1 })), h('small', {}, `${span(p.t0, p.t1)} · ${count('dets', p.n)}`)));
      b.style.setProperty('--lc', colorOf(st.paint[j]));
      return b;
    }));
    const choosing = st.choosing !== null ? chooser({
      title: t('tools.sp.label_who', { label: LETTER(st.choosing) }), compact: true,
      about: { tracklets: [rows[markedK()].id], t0, t1, camera: cam, exclude: o.identity ? [o.identity.id] : [] },
      extras: [o.identity ? { kind: 'stays', person: o.identity, text: t('tools.ch.stays', { name: nameOf(o.identity) }) } : null,
        ...st.labels.map((L, li) => (li !== st.choosing ? { kind: 'label', k: li, text: t('tools.sp.same_as_label', { label: LETTER(li) }) } : null))].filter(Boolean),
      onPick: (c) => {
        const at = st.choosing;
        st.choosing = null;
        if (c.kind === 'label') { st.paint = st.paint.map((x) => (x === at ? c.k : x)); }
        else st.labels[at] = { choice: c, suggested: false };
        drawParts();
      },
      onCancel: () => { st.choosing = null; drawParts(); },
    }) : null;
    fill(partsBox, h('h4', {}, t('tools.sp.parts_title', { count: st.parts.length })), palette, choosing, list, afterBars());
    if (choosing) choosing.focusFirst();
    schedulePreview();
  }
  function afterBars() {
    // FAKE (decided design): a part painted with a verdict does NOT cut - it is a gap (flagged images) in the lane of
    // the person it lies in; only person paints make lanes of their own
    const people = [...new Set(st.paint.filter((p) => !isVerdict(p)))];
    const width = Math.max(1, t1 - t0);
    const rowsOut = people.map((p) => {
      const bar = h('div', { class: 'after-bar' });
      st.parts.forEach((part, j) => {
        const q = st.paint[j];
        const near = isVerdict(q) && [st.paint[j - 1], st.paint[j + 1]].includes(p);
        if (q !== p && !near) return;
        const seg = h('span', { class: `after-seg${isVerdict(q) ? ' after-gap' : ''}`, title: isVerdict(q) ? t(`edit.detection.${VERDICT_PAINTS.find((v) => v[0] === q)[1]}`) : '' });
        seg.style.left = `${(100 * (part.t0 - t0)) / width}%`;
        seg.style.width = `${Math.max(0.6, (100 * (part.t1 - part.t0)) / width)}%`;
        if (!isVerdict(q)) seg.style.background = colorOf(p);
        bar.append(seg);
      });
      return h('div', { class: 'after-row' }, h('span', { class: 'after-name' }, chip(p, true), ' ', choiceName(st.labels[p].choice), ` · ${cam}`), bar);
    });
    const flagged = st.paint.filter(isVerdict).length;
    return h('div', { class: 'after' }, h('span', { class: 'muted small-text' }, t('tools.sp.after')), rowsOut,
      flagged ? h('p', { class: 'muted small-text' }, t('mock.c_no_cut')) : null);
  }
  // ---------------------------------------------------------------- the request
  function shownIn(k) { return [...st.dets.values()].filter((d) => d.k === k).map((d) => d.det); }
  function request() {
    const k = markedK();
    const r = rows[k];
    const shown = shownIn(k);
    const paints = {};
    for (const [key, verdict] of VERDICT_PAINTS) if (st.paint.includes(key)) paints[key] = { kind: verdict };
    st.labels.forEach((L, li) => {
      if (!st.paint.includes(li)) return;
      const c = L.choice;
      if (c.kind === 'stays') paints[LETTER(li)] = { kind: 'stays' };
      else if (c.kind === 'person') paints[LETTER(li)] = { kind: 'person', identity: c.identity, seen: (c.thumbs || []).slice(0, 3) };
      else paints[LETTER(li)] = { kind: c.kind === 'new' ? 'new' : 'unknown' };
    });
    const parts = st.parts.map((p, j) => {
      const inPart = [...st.dets.values()].filter((d) => d.k === k && d.i >= p.lo && d.i <= p.hi).map((d) => d.det);
      return { paint: isVerdict(st.paint[j]) ? st.paint[j] : LETTER(st.paint[j]), seen: [...new Set([...p.thumbs, ...inPart])] };
    });
    const marks = [...st.marks.values()].sort((a, b) => a.i - b.i).map((m) => m.det);
    const seen = [...new Set([...shown, ...parts.flatMap((p) => p.seen)])];
    return { level: 'tracklet', action: 'split', targets: [r.id], seen: { [r.id]: seen }, at: marks,
      identity: o.identity ? o.identity.id : null, rest: o.rest ? o.rest([r.id]) : [], parts, paints, ...(o.prompt ? { prompt: o.prompt } : {}) };
  }
  // FAKE: one person + verdict parts = a range verdict (no cut). Previewed as detection verdicts on the stretch.
  function rangeRequest() {
    const people = new Set(st.paint.filter((p) => !isVerdict(p)));
    const verdicts = [...new Set(st.paint.filter(isVerdict))];
    if (!pre || people.size > 1 || !verdicts.length) return null;
    let n = 0;
    const requests = verdicts.map((key) => {
      const dets = [];
      st.parts.forEach((p, j) => { if (st.paint[j] === key) for (let i = p.lo; i <= p.hi; i += 1) dets.push(pre.dets[i]); });
      n += dets.length;
      return { level: 'detection', action: VERDICT_PAINTS.find((v) => v[0] === key)[1], targets: dets.slice(0, 500) };
    });
    return { body: requests.length === 1 ? requests[0] : { requests }, n };
  }
  function unanswered() { return st.labels.some((L, li) => st.paint.includes(li) && !L.choice); }
  function schedulePreview() { clearTimeout(st.pvTimer); st.pvTimer = setTimeout(drawPreview, 150); }
  async function drawPreview() {
    if (!st.parts) return;
    const range = rangeRequest();
    const body = range ? range.body : request();
    const lines = [];
    const byPaint = new Map();
    st.parts.forEach((p, j) => { const key = st.paint[j]; if (!byPaint.has(key)) byPaint.set(key, []); byPaint.get(key).push(j + 1); });
    for (const [key, ks] of byPaint) lines.push(t('tools.sp.goes', { parts: ks.join(', '), count: ks.length, who: isVerdict(key) ? t(`edit.detection.${VERDICT_PAINTS.find((v) => v[0] === key)[1]}`) : choiceName(st.labels[key].choice) }));
    const head = h('p', { class: 'pv-will' }, range ? t('mock.c_range_head', { camera: cam, count: range.n }) : t('tools.sp.preview', { camera: cam, marks: count('places', st.marks.size), parts: st.parts.length }));
    fill(pvBox, h('div', { class: 'pv' }, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))), h('p', { class: 'muted' }, t('tools.thinking'))));
    const got = await preview({ ...body, accept: false });
    const again = rangeRequest();
    if (JSON.stringify(body) !== JSON.stringify(again ? again.body : request())) return; // changed meanwhile
    const box = h('div', { class: 'pv', 'aria-live': 'polite' }, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))));
    if (got.error) {
      box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values)));
      box.append(previewButtons({ ready: false, onCommit: () => {}, onCancel: () => o.onCancel && o.onCancel() }));
      fill(pvBox, box);
      return;
    }
    box.querySelector('.pv-will').append(' ', h('span', { class: 'pv-server' }, say(got.preview.sentence)));
    if (range) box.append(...[h('p', { class: 'muted small-text' }, t('mock.c_range_one', { count: range.n })),
      range.n > 500 ? h('p', { class: 'warn small-text' }, t('mock.c_range_cap', { count: range.n })) : null].filter(Boolean));
    const v = againstView(got.preview, st.memo, { onChange: drawPreview });
    box.append(v.el, previewButtons({
      ready: v.ready && !unanswered(), commitText: v.commitText,
      onCommit: () => doCommit(body, got.preview, v),
      onCancel: () => o.onCancel && o.onCancel(),
    }));
    box.querySelector('.pv-buttons').append(h('button', { type: 'button', class: 'button', onclick: () => { st.marks.clear(); st.parts = null; drawStrip(); drawParts(); } }, t('tools.sp.clear_marks')));
    fill(pvBox, box);
  }
  async function doCommit(body, pv, v) {
    const reply = await commit({ ...body, accept: pv.accept.length ? pv.accept : false, give_way: v.giveWay });
    if (reply && reply.refused) { drawPreview(); return; }
    if (reply) o.onDone && o.onDone(reply);
  }
  async function onePerson() {
    const body = { level: 'tracklet', action: 'one_person', targets: rows.map((r) => r.id),
      seen: Object.fromEntries(rows.map((r, k) => [r.id, shownIn(k).length ? shownIn(k) : r.samples.slice(0, 3)])), ...(o.prompt ? { prompt: o.prompt } : {}) };
    const reply = await commit(body);
    if (reply && !reply.refused) o.onDone && o.onDone(reply);
  }
  root.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || (e.target.closest && e.target.closest('input, .chooser'))) return;
    if (/^[1-6]$/.test(e.key) && st.parts && Number(e.key) <= st.labels.length) { e.preventDefault(); e.stopPropagation(); st.brush = Number(e.key) - 1; drawParts(); return; }
    if (e.key === '5' && !st.marks.size && !look) { e.preventDefault(); e.stopPropagation(); onePerson(); return; }
    if (e.shiftKey && st.parts) {
      const v = VERDICT_PAINTS.find((x) => x[2] === (e.key || '').toUpperCase());
      if (v) { e.preventDefault(); e.stopImmediatePropagation(); st.brush = v[0]; drawParts(); }
    }
  }, true);
  // FAKE (decided design): inside the split view a verdict key paints the part under the pointer
  let pointer = null;
  root.addEventListener('pointermove', (e) => { pointer = e.target; }, { passive: true });
  root.addEventListener('pointerleave', () => { pointer = null; });
  const keyPaint = (e) => {
    if (!root.isConnected) { window.removeEventListener('keydown', keyPaint, true); return; }
    if (!pointer || !root.contains(pointer) || !st.parts || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
    const v = VERDICT_PAINTS.find((x) => x[2] === (e.key || '').toUpperCase());
    if (!v) return;
    let j = -1;
    const partBtn = pointer.closest && pointer.closest('.part');
    if (partBtn) j = [...root.querySelectorAll('.part')].indexOf(partBtn);
    const cell = pointer.closest && pointer.closest('.img-cell');
    if (j < 0 && cell) { const d = st.dets.get(Number(cell.dataset.det)); if (d) j = st.parts.findIndex((p) => d.i >= p.lo && d.i <= p.hi); }
    if (j < 0) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    st.paint[j] = st.paint[j] === v[0] ? (st.paint.find((x) => !isVerdict(x)) ?? 0) : v[0];
    drawParts();
  };
  window.addEventListener('keydown', keyPaint, true);
  const total = sum(rows, (r) => r.n);
  const title = look ? t('tools.sp.look', { camera: cam, from: clock(t0), to: clock(t1), dets: count('dets', total) })
    : rows.length > 1 ? t('tools.sp.title_lane', { camera: cam, from: clock(t0), to: clock(t1), tracklets: count('tracklets', rows.length), dets: count('dets', total) })
      : t('tools.sp.title', { camera: cam, from: clock(t0), to: clock(t1), dets: count('dets', total) });
  root.append(...[h('h4', {}, title), look ? null : h('p', { class: 'how' }, t('tools.sp.how')), o.why ? h('p', { class: 'suggestion' }, o.why) : null,
    stripBox, partsBox, pvBox].filter(Boolean));
  drawStrip();
  drawParts();
  if (!pre && o.zoomAt !== undefined && o.zoomAt !== null) zoomAround(o.zoomAt);
  if (pre) loadParts();
  root.focusFirst = () => root.querySelector('button')?.focus({ preventScroll: true });
  return root;
}


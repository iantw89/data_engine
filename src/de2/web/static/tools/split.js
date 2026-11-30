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
// * a part painted "Not a person" / "Two people in one pose" / "Unusable" FLAGS that stretch and does NOT cut the
//   tracklet (docs/REDESIGN.md 13): a mark that only bounds a verdict stretch inside one person's lane is no cut; the
//   stretch is sent as a range verdict (ONE statement however long) in the same answer; the "after" bars show the
//   lane with a gap. Only a change of person paint cuts.
// * the neighbours check (o.preset, from GET edit/neighbours after a detection verdict): opens with the suggested
//   stretch already marked and painted with the verdict; the person moves the marks and confirms.
// * inside the view the verdict keys paint the part under the pointer, and "Someone else" (O) on an image is a mark
//   (detection.js asks the panel first): nothing opens another editor.
// trackSplitView({track, identity, rest, onDone, onCancel}) -> element: pick an instant by scrubbing the track's
// cameras side by side (GET edit/track-instant); from there on it is someone else (split_track, one answer).
import { clock, commit, count, ctx, fill, get, h, kbd, nameOf, preview, say, span, sum, t, thumbImg } from './kit.js';
import { imageCell } from './detection.js';
import { chooser, choiceName } from './chooser.js';
import { againstView, previewButtons } from './preview.js';

const STRIP_N = 12;
const COLORS = ['#2f6fcb', '#c2410c', '#15803d', '#7e22ce', '#b45309', '#0e7490', '#be185d', '#4d7c0f'];
const VERDICT_PAINTS = [['!P', 'not_object', 'P'], ['!M', 'mixed', 'M'], ['!U', 'unusable', 'U']];
const LETTER = (i) => String.fromCharCode(65 + i);

export function splitView(o) {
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
  const pre = o.preset || null; // {lo, hi, marks: [{det, i, t}], paint: '!M' | '!P' | '!U', n}
  if (pre) {
    for (const m of pre.marks) st.marks.set(m.det, { det: m.det, k: 0, i: m.i, t: m.t });
    const pad = Math.max(4, Math.round((pre.hi - pre.lo + 1) * 0.3));
    st.stack.push(st.window);
    st.window = [{ k: 0, lo: Math.max(0, pre.lo - pad), hi: Math.min(rows[0].n - 1, pre.hi + 1 + pad) }];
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
  // the part an image of the strip lies in (index into st.parts), or -1
  function partOf(det) {
    const d = st.dets.get(Number(det));
    if (!d || !st.parts) return -1;
    return st.parts.findIndex((p) => d.i >= p.lo && d.i <= p.hi);
  }
  const markedK = () => (st.marks.size ? [...st.marks.values()][0].k : null);
  async function drawStrip() {
    const { list, all } = await loadWindow();
    const cells = [];
    list.forEach((d, idx) => {
      const j = partOf(d.det);
      const flagged = j >= 0 && isVerdict(st.paint[j]);
      const li = h('li', { class: `strip-cell${flagged ? ' painted-out' : ''}` }, imageCell(d.det, 'thumb', { row: d.row }));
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
          if (on) li.prepend(h('span', { class: 'badge warn' }, t(markLabel(d))));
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

  // what a mark is: a different person starts here, or a flagged stretch starts / ends (the person comes back)
  function markLabel(d) {
    if (!st.parts) return 'tools.sp.marked';
    const j = st.parts.findIndex((p) => p.lo === d.i);
    if (j < 0) return 'tools.sp.marked';
    if (isVerdict(st.paint[j])) return 'tools.sp.mark_stretch';
    if (j > 0 && isVerdict(st.paint[j - 1])) return 'tools.sp.mark_back';
    return 'tools.sp.marked';
  }
  // ---------------------------------------------------------------- the parts and their paints
  async function loadParts() {
    if (look) return;
    if (!st.marks.size && pre && !st.presetDone) { // the whole tracklet looks like the flagged image: one painted part
      const r = rows[0];
      st.parts = [{ k: 0, first: null, t0: r.t0, t1: r.t1, n: r.n, label: 0, thumbs: r.samples.slice(0, 3), lo: 0, hi: r.n - 1 }];
      st.labels = [{ choice: suggestionChoice({ kind: 'stays' }), suggested: true }];
      st.paint = [pre.paint];
      st.brush = pre.paint;
      st.presetDone = true;
      drawParts();
      return;
    }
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
    if (pre && !st.presetDone) { // the suggested stretch painted with the verdict; both sides stay the person
      const j = st.parts.findIndex((p) => p.lo === pre.lo);
      const stays = st.labels.findIndex((L) => L.choice && L.choice.kind === 'stays');
      const keep = stays >= 0 ? stays : 0;
      st.paint = st.paint.map(() => keep);
      if (j >= 0) { st.paint[j] = pre.paint; st.brush = pre.paint; }
      st.presetDone = true;
    }
    drawParts();
    drawStrip();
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
    // a part painted with a verdict does not cut: it is a gap (flagged images) in the lane of the person around it;
    // only person paints make lanes
    const people = [...new Set(st.paint.filter((p) => !isVerdict(p)))];
    const width = Math.max(1, t1 - t0);
    const lanes = people.map((p) => {
      const bar = h('div', { class: 'after-bar' });
      st.parts.forEach((part, j) => {
        const q = st.paint[j];
        const inside = isVerdict(q) && [st.paint[j - 1], st.paint[j + 1]].includes(p);
        if (q !== p && !inside) return;
        const seg = h('span', { class: `after-seg${isVerdict(q) ? ' after-gap' : ''}`,
          title: isVerdict(q) ? t(`edit.detection.${VERDICT_PAINTS.find((v) => v[0] === q)[1]}`) : '' });
        seg.style.left = `${(100 * (part.t0 - t0)) / width}%`;
        seg.style.width = `${Math.max(0.6, (100 * (part.t1 - part.t0)) / width)}%`;
        if (!isVerdict(q)) seg.style.background = colorOf(p);
        bar.append(seg);
      });
      return h('div', { class: 'after-row' }, h('span', { class: 'after-name' }, chip(p, true), ' ', choiceName(st.labels[p].choice), ` · ${cam}`), bar);
    });
    const only = people.length ? [] : [h('div', { class: 'after-row' }, h('span', { class: 'after-name' }, t('tools.sp.all_flagged')),
      h('div', { class: 'after-bar' }, h('span', { class: 'after-seg after-gap', style: 'left:0;width:100%' })))];
    return h('div', { class: 'after' }, h('span', { class: 'muted small-text' }, t('tools.sp.after')), lanes, only,
      st.paint.some(isVerdict) ? h('p', { class: 'muted small-text' }, t('tools.sp.no_cut')) : null);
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
  // the answer as requests: person paints split (cuts only where the person changes), verdict stretches as ranges
  function answerBody() {
    if (!st.parts || !st.paint.some(isVerdict)) return request();
    const k = markedK() ?? 0;
    const r = rows[k];
    const reqs = [];
    // the person segments, verdict parts dropped: consecutive parts of one label are one segment
    const segs = [];
    st.parts.forEach((p, j) => {
      const q = st.paint[j];
      if (isVerdict(q)) return;
      const last = segs[segs.length - 1];
      if (last && last.label === q) { last.hi = p.hi; last.parts.push(j); } else segs.push({ label: q, lo: p.lo, hi: p.hi, parts: [j] });
    });
    if (segs.length > 1) {
      // cuts where the person changes: at the first image after the previous segment's last part
      const cuts = segs.slice(1).map((sg) => st.parts[sg.parts[0]]);
      const shown = shownIn(k);
      const at = cuts.map((p) => { const m = [...st.marks.values()].find((x) => x.i === p.lo); return m ? m.det : null; }).filter((x) => x !== null);
      const paints = {};
      const parts = segs.map((sg) => {
        const L = st.labels[sg.label];
        const c = L.choice;
        const key = LETTER(sg.label);
        if (c.kind === 'stays') paints[key] = { kind: 'stays' };
        else if (c.kind === 'person') paints[key] = { kind: 'person', identity: c.identity, seen: (c.thumbs || []).slice(0, 3) };
        else paints[key] = { kind: c.kind === 'new' ? 'new' : 'unknown' };
        const inSeg = [...st.dets.values()].filter((d) => d.k === k && d.i >= sg.lo && d.i <= sg.hi && partOf(d.det) >= 0 && !isVerdict(st.paint[partOf(d.det)])).map((d) => d.det);
        return { paint: key, seen: [...new Set([...st.parts[sg.parts[0]].thumbs, ...inSeg])] };
      });
      reqs.push({ level: 'tracklet', action: 'split', targets: [r.id], seen: { [r.id]: [...new Set([...shown, ...parts.flatMap((x) => x.seen)])] }, at,
        identity: o.identity ? o.identity.id : null, rest: o.rest ? o.rest([r.id]) : [], parts, paints });
    }
    st.parts.forEach((p, j) => {
      const q = st.paint[j];
      if (!isVerdict(q)) return;
      const first = p.first ?? [...st.dets.values()].find((d) => d.k === k && d.i === p.lo)?.det ?? null;
      reqs.push({ level: 'detection', action: VERDICT_PAINTS.find((v) => v[0] === q)[1], targets: [first ?? (pre ? pre.first : null)].filter((x) => x !== null),
        range: { tracklet: r.id, lo: p.lo, hi: p.hi } });
    });
    const body = reqs.length === 1 ? reqs[0] : { requests: reqs };
    if (o.prompt) body.prompt = o.prompt;
    return body;
  }
  function unanswered() { return st.labels.some((L, li) => st.paint.includes(li) && !L.choice); }
  function schedulePreview() { clearTimeout(st.pvTimer); st.pvTimer = setTimeout(drawPreview, 150); }
  async function drawPreview() {
    if (!st.parts) return;
    const body = answerBody();
    const lines = [];
    const byPaint = new Map();
    st.parts.forEach((p, j) => { const key = st.paint[j]; if (!byPaint.has(key)) byPaint.set(key, []); byPaint.get(key).push(j + 1); });
    for (const [key, ks] of byPaint) lines.push(t('tools.sp.goes', { parts: ks.join(', '), count: ks.length, who: isVerdict(key) ? t(`edit.detection.${VERDICT_PAINTS.find((v) => v[0] === key)[1]}`) : choiceName(st.labels[key].choice) }));
    const cutsN = new Set(st.paint.filter((x) => !isVerdict(x))).size > 1 ? null : 0;
    const head = h('p', { class: 'pv-will' }, cutsN === 0 ? t('tools.sp.preview_flag', { camera: cam })
      : t('tools.sp.preview', { camera: cam, marks: count('places', st.marks.size), parts: st.parts.length }));
    fill(pvBox, h('div', { class: 'pv' }, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))), h('p', { class: 'muted' }, t('tools.thinking'))));
    const got = await preview({ ...body, accept: false });
    if (JSON.stringify(body) !== JSON.stringify(answerBody())) return; // changed meanwhile
    const box = h('div', { class: 'pv', 'aria-live': 'polite' }, head, h('ul', { class: 'goes' }, lines.map((x) => h('li', {}, x))));
    if (got.error) {
      box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values)));
      box.append(previewButtons({ ready: false, onCommit: () => {}, onCancel: () => o.onCancel && o.onCancel() }));
      fill(pvBox, box);
      return;
    }
    box.querySelector('.pv-will').append(' ', h('span', { class: 'pv-server' }, say(got.preview.sentence)));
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
  // asked by detection.js: a verdict key over an image of this view paints the part it lies in; "Someone else" on it
  // is a mark there (a different person starts here). True when handled.
  root._paintAt = (det, action) => {
    if (look) return false;
    if (action === 'someone_else') {
      const d = st.dets.get(Number(det));
      if (!d || d.i === 0) return false;
      if (!st.marks.has(d.det)) st.marks.set(d.det, { det: d.det, k: d.k, i: d.i, t: d.t });
      st.parts = null;
      drawStrip();
      loadParts();
      return true;
    }
    const v = VERDICT_PAINTS.find((x) => x[1] === action);
    const j = partOf(det);
    if (!v || j < 0) return false;
    st.paint[j] = st.paint[j] === v[0] ? (st.paint.find((x) => !isVerdict(x)) ?? 0) : v[0];
    drawParts();
    drawStrip();
    return true;
  };
  // a verdict key with the pointer over a part's button paints that part
  let over = null;
  root.addEventListener('pointerover', (e) => { over = e.target.closest ? e.target.closest('.part') : null; });
  root.addEventListener('pointerleave', () => { over = null; });
  const onPartKey = (e) => {
    if (!root.isConnected) { document.removeEventListener('keydown', onPartKey, true); return; }
    if (!over || !root.contains(over) || !st.parts || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
    const v = VERDICT_PAINTS.find((x) => x[2] === (e.key || '').toUpperCase());
    if (!v) return;
    const j = [...root.querySelectorAll('.part')].indexOf(over);
    if (j < 0) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    st.paint[j] = st.paint[j] === v[0] ? (st.paint.find((x) => !isVerdict(x)) ?? 0) : v[0];
    drawParts();
    drawStrip();
  };
  document.addEventListener('keydown', onPartKey, true);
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

// ------------------------------------------------------------------ a whole track cut at one moment
export function trackSplitView(o) {
  const tr = o.track;
  const rows = tr.rows.filter((r) => r.t0 >= 0);
  const cams = [...new Set(rows.map((r) => r.camera))].sort();
  const st = { t: Math.round((tr.t0 + tr.t1) / 2), lanes: [], cuts: [], choice: { kind: 'unknown' }, choosing: false, memo: {}, timer: null };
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
        h('div', { class: 'ts-thumbs' },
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
      const ch = chooser({ title: t('tools.ts.who'), compact: true, about: { tracklets: rows.filter((r) => r.t1 >= st.t).map((r) => r.id), t0: st.t, t1: tr.t1, exclude: [o.identity.id] },
        picked: st.choice, onPick: (c) => { st.choice = c; st.choosing = false; drawWho(); schedulePreview(); }, onCancel: () => { st.choosing = false; drawWho(); } });
      fill(whoBox, ch);
      ch.focusFirst();
      return;
    }
    fill(whoBox, h('p', {}, t('tools.ts.from_here'), ' ', h('strong', {}, choiceName(st.choice)), ' ',
      h('button', { type: 'button', class: 'linkish', onclick: () => { st.choosing = true; drawWho(); } }, t('tools.change'))));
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
      at_t: st.t, at: st.cuts, rest: o.rest ? o.rest(rows.map((r) => r.id)) : [] };
    if (st.choice.kind === 'new') body.other = { identity: null, seen: [], new: true };
    else if (st.choice.kind === 'person') body.other = { identity: st.choice.identity, seen: (st.choice.thumbs || []).slice(0, 3) };
    return body;
  }
  function schedulePreview() { clearTimeout(st.pvTimer); st.pvTimer = setTimeout(drawPreview, 120); }
  async function drawPreview() {
    const body = request();
    fill(pvBox, h('div', { class: 'pv' }, h('p', { class: 'muted' }, t('tools.thinking'))));
    const got = await preview(body);
    if (JSON.stringify(body) !== JSON.stringify(request())) return;
    const box = h('div', { class: 'pv', 'aria-live': 'polite' });
    if (got.error) {
      box.append(h('p', { class: 'error' }, t(got.error.code, got.error.values)), previewButtons({ ready: false, onCommit: () => {}, onCancel: o.onCancel }));
      fill(pvBox, box);
      return;
    }
    box.append(h('p', { class: 'pv-will' }, say(got.preview.sentence)));
    const v = againstView(got.preview, st.memo, { onChange: drawPreview });
    box.append(v.el, previewButtons({ ready: v.ready, commitText: v.commitText, onCancel: o.onCancel,
      onCommit: async () => {
        const reply = await commit({ ...body, accept: got.preview.accept.length ? got.preview.accept : false, give_way: v.giveWay });
        if (reply && reply.refused) { drawPreview(); return; }
        if (reply) o.onDone && o.onDone(reply);
      } }));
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
  return root;
}

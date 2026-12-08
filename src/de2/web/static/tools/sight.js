// The person's camera rows and floor view (docs/REDESIGN.md 12.5.2), under the identity tool's track row.
// * One row per camera, on the track row's time scale: at every instant the person has a member detection, the camera
//   saw them (seen), they were measured outside its view (outside its frame, behind it, or beyond the wall its view
//   stops at), they were measured inside its view and it did not see them (in view, not seen), or there is no 3D
//   position then (nothing is assumed). Drawn on a canvas (a big person has thousands of runs).
// * A time slider (a range input: drag, or arrows / Page keys when focused) and a line across the track and camera
//   rows; pressing or dragging on the camera rows moves it too.
// * The floor view below: the floor of the site where its cameras saw people, a mark per camera (its view of the floor
//   while its row or mark is under the pointer), the person's measured position at the slider's time and a line from
//   every camera that saw them then. Only measured positions are drawn; within SIGHT_NEAREST_S of one the nearest is
//   drawn hollow and said as such.
// * The 3D row (docs/REDESIGN.md 12.5.3, GET edit/quality, de2.quality) above the camera rows: per instant, the cameras
//   agree / only 2 cameras (a third has the place in view and no detection) / one camera doesn't match / the cameras
//   don't meet (no 3D) / one camera only (no 3D). It shows how well the cameras agree, never whether the person is
//   right. A camera row also shows "seen, doesn't match" (that camera's tracklet does not match the others: it needs
//   looking at) and, faint, "seen, not used here" (a brief mismatch of a tracklet that otherwise matches). Two
//   legends: the 3D row's kinds right under the 3D row (shown with it), the camera states under the camera rows. The
//   Tracks row, the 3D row with its legend and the camera rows are three groups with space between them. While the server works it out the row says so ("Working out the 3D row… k of n moments", read again
//   every QUALITY_POLL_MS); an old row is drawn faded meanwhile, never as if current. A click on a stretch that is not
//   green is the host's (o.onStretch); elsewhere it moves the slider.
// The server computes everything (GET edit/sight, de2.sight); this page only draws it. It is read after the page and
// again after every commit or undo (refresh: `have` = the key of what is shown, so an unchanged person costs nothing);
// a reply that is no longer the newest call is dropped. The slider's time is the page's: kept across refreshes.
// sightTool({person: () => identity, onTime(t) (the person moved the slider), onShown(t) (the time now shown, however
// it got there), onStretch(stretch), onQuality(S)}) -> {lanes (persistent: rows + slider), legend (the camera rows'), cursor (the line), floor
// (the floor view), refresh(), place(stack), setTime(t) (moves the slider; not the person's move), time, q (the last
// ready 3D reply), qstate (null | {computing, done, total} | {unavailable} | {error})}.
import { clock, ctx, fill, get, h, t } from './kit.js';
import { runAt, stretchAt } from './qrow.js';

const SVG = 'http://www.w3.org/2000/svg';
const STATES = ['unknown', 'seen', 'out', 'missed']; // the server's codes 0..3 (de2.sight)
const QUALITY_POLL_MS = 1500;
function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined && v !== false) el.setAttribute(k, v);
  for (const k of kids.flat()) if (k) el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return el;
}
function bytes(b64) { const bin = atob(b64); const out = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i); return out.buffer; }

// the server's reply made ready for drawing: instants expanded from their spans, positions in metres
export function decode(data) {
  const inst = data.instants;
  const n = inst.spans.reduce((a, [a0, a1]) => a + a1 - a0 + 1, 0);
  const tt = new Int32Array(n);
  let k = 0;
  for (const [a0, a1] of inst.spans) for (let x = a0; x <= a1; x += 1) tt[k++] = x;
  const Mask = inst.mask_bytes === 1 ? Uint8Array : inst.mask_bytes === 2 ? Uint16Array : Uint32Array;
  const mask = new Mask(bytes(inst.mask));
  const x = new Int16Array(bytes(inst.x));
  const y = new Int16Array(bytes(inst.y));
  const measured = [];
  for (let i = 0; i < n; i += 1) if (x[i] !== inst.none) measured.push(i);
  return { ...data, tt, mask, x, y, measured: Int32Array.from(measured) };
}

// the first index of sorted `arr` (or of arr[idx[...]]) whose value is >= v
function lowerBound(n, at, v) { let lo = 0; let hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (at(m) < v) lo = m + 1; else hi = m; } return lo; }

// What is known at instant `at`: whether it is one of the person's instants, the cameras that saw them, and the measured
// position there or the nearest one within `near` instants ({x, y, dt} metres / instants; dt 0 = measured there).
export function at(D, instant, near) {
  const i = lowerBound(D.tt.length, (m) => D.tt[m], instant);
  const here = i < D.tt.length && D.tt[i] === instant;
  const mask = here ? D.mask[i] : 0;
  let pos = null;
  if (D.measured.length) {
    const j = lowerBound(D.measured.length, (m) => D.tt[D.measured[m]], instant);
    for (const c of [j - 1, j]) {
      if (c < 0 || c >= D.measured.length) continue;
      const r = D.measured[c];
      const dt = Math.abs(D.tt[r] - instant);
      if (dt <= near && (!pos || dt < pos.dt)) pos = { x: D.x[r] / 100, y: D.y[r] / 100, dt };
    }
  }
  return { here, mask, pos };
}

// the state of camera c at an instant, from its runs ([t0, t1, code], sorted): a STATES name, or null (no member
// detection of the person then)
export function stateAt(cam, instant) {
  const r = cam.runs;
  const i = lowerBound(r.length, (m) => r[m][1], instant);
  return i < r.length && r[i][0] <= instant ? STATES[r[i][2]] : null;
}

export function sightTool(o) {
  const S = { data: null, time: null, call: 0, hover: null, key: null, q: null, qstate: { computing: true, done: 0, total: 0 }, qcall: 0, qtimer: 0 };
  const total = () => Math.max(1, Math.round(ctx.seconds * ctx.hz));
  const status = h('p', { class: 'muted small-text sight-status' }, t('sight.loading'));
  const rows = h('div', { class: 'sight-rows' });
  const slider = h('input', { type: 'range', class: 'sight-slider', min: '0', max: String(total()), step: '1', value: '0', 'aria-label': t('sight.slider') });
  const readout = h('span', { class: 'tlane-label sight-time' }, t('sight.slider'));
  const sw = (cls, text) => h('span', {}, h('i', { class: `sight-sw ${cls}`, 'aria-hidden': 'true' }), text);
  // two legends, each under the rows it explains: the camera states (with the two the 3D row adds) under the camera
  // rows, the 3D row's kinds under the 3D row
  const legend = h('div', { class: 'sight-legend small-text' },
    ['seen', 'out', 'missed', 'unknown'].map((k) => sw(`sight-${k}`, t(`sight.legend.${k}`))),
    sw('q-cam-4', t('quality.cam.4')), sw('q-cam-5', t('quality.cam.5')));
  const qLegend = h('div', { class: 'sight-legend q-legend small-text', hidden: true },
    [1, 2, 3, 4, 5].map((k) => sw(`q-kind-${k}`, t(`quality.kind.${k}`))));
  // the 3D row: its lane (label, canvas) and the line saying it is being worked out
  const qCanvas = h('canvas', { class: 'sight-row q-row', role: 'img', 'aria-label': t('quality.row_title') });
  const qLane = h('div', { class: 'tlane sight-lane q-lane', hidden: true },
    h('span', { class: 'tlane-label', title: t('quality.row_title') }, t('quality.row')), qCanvas);
  const qNote = h('p', { class: 'muted small-text q-note', role: 'status', hidden: true });
  S.lanes = h('div', { class: 'sight-lanes' }, status, h('div', { class: 'q-group' }, qLane, qNote, qLegend), rows,
    h('div', { class: 'tlane sight-slide' }, readout, slider));
  S.legend = legend;
  S.cursor = h('div', { class: 'sight-cursor', 'aria-hidden': 'true', hidden: true });
  const svg = s('svg', { class: 'sight-floor-svg', role: 'img', 'aria-label': t('sight.floor_title') });
  const caption = h('p', { class: 'small-text sight-caption', 'aria-live': 'polite' });
  S.floor = h('figure', { class: 'sight-floor', hidden: true }, svg, caption, h('figcaption', { class: 'muted small-text' }, t('sight.floor_how')));

  // ---------------------------------------------------------------- reading
  S.refresh = () => { readQuality(); return readSight(); };
  // the 3D row: computed in the background by the server; read again until it is ready (and after every change)
  async function readQuality() {
    const call = ++S.qcall;
    clearTimeout(S.qtimer);
    const person = o.person();
    const have = S.q && S.q.identity === person ? `&have=${S.q.key}` : '';
    let r;
    try { r = await get(`/edit/quality?identity=${person}${have}`, { quiet: true }); } catch (_) {
      if (call !== S.qcall) return;
      S.qstate = { error: true };
      showQuality();
      return;
    }
    if (call !== S.qcall || o.person() !== person) return; // a newer read, or another person
    if (r.same) { if (S.qstate) { S.qstate = null; showQuality(); } return; }
    if (r.state === 'computing') {
      S.qstate = { computing: true, done: r.done, total: r.total };
      showQuality();
      S.qtimer = setTimeout(() => { if (S.lanes.isConnected && o.person() === person) readQuality(); }, QUALITY_POLL_MS);
      return;
    }
    if (r.state === 'unavailable') { S.q = null; S.qstate = { unavailable: r.reason }; showQuality(); return; }
    S.q = { ...r, identity: person };
    S.qstate = null;
    showQuality();
  }
  function showQuality() {
    const st = S.qstate;
    qLane.hidden = !S.q && !(st && st.computing);
    qLegend.hidden = qLane.hidden;
    qLane.classList.toggle('stale', Boolean(st)); // an old row while a new one is worked out: faded, never as current
    qNote.hidden = !st || Boolean(st.unavailable);
    if (st && st.computing) fill(qNote, st.total ? t('quality.computing', { done: st.done, total: st.total }) : t('quality.computing_start'));
    else if (st && st.error) fill(qNote, t('quality.error'));
    paintQuality();
    paintRows();
    if (o.onQuality) o.onQuality(S);
  }
  async function readSight() {
    const call = ++S.call;
    const person = o.person();
    let reply;
    try {
      reply = await get(`/edit/sight?identity=${person}${S.key && S.data && S.data.identity === person ? `&have=${S.key}` : ''}`, { quiet: true });
    } catch (_) {
      if (call !== S.call) return;
      fill(status, t('sight.error'));
      status.hidden = false;
      return;
    }
    if (call !== S.call || o.person() !== person) return; // a newer read, or another person: this reply is stale
    if (reply.same) return;
    if (!reply.available) {
      S.data = null; S.key = null;
      fill(status, t(reply.reason || 'sight.error'));
      status.hidden = false;
      fill(rows); S.floor.hidden = true; S.cursor.hidden = true;
      return;
    }
    S.data = decode(reply);
    S.key = reply.key;
    status.hidden = true;
    if (S.time === null || S.time < S.data.t0 || S.time > S.data.t1) S.time = S.data.measured.length ? S.data.tt[S.data.measured[0]] : S.data.t0;
    drawRows();
    drawFloor();
    show();
  };

  // ---------------------------------------------------------------- the camera rows
  function colours() {
    const cs = getComputedStyle(S.lanes);
    const v = (name, dflt) => cs.getPropertyValue(name).trim() || dflt;
    return { ...Object.fromEntries(STATES.map((k) => [k, v(`--sight-${k}`, '#999')])),
      q: [null, 1, 2, 3, 4, 5].map((k) => (k ? v(`--q-kind-${k}`, '#999') : null)), cam4: v('--q-cam-4', '#e8860c'), cam5: v('--q-cam-5', '#f3c48a') };
  }
  // the canvas sized to its box (device pixels): [context, width, height]
  function sized(canvas) {
    const w = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
    const hgt = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== hgt) canvas.height = hgt;
    const g = canvas.getContext('2d');
    g.clearRect(0, 0, w, hgt);
    return [g, w, hgt];
  }
  // the 3D row: green / pale yellow / magenta full height, red hatched (no 3D: the cameras don't meet), thin grey (one
  // camera only)
  function paintQuality() {
    if (!S.q || qLane.hidden) return;
    const col = colours();
    const T = total();
    const [g, w, hgt] = sized(qCanvas);
    for (const [a, b, k] of S.q.kinds) {
      const x0 = (a / T) * w;
      const x1 = Math.max(x0 + 1, ((b + 1) / T) * w);
      g.fillStyle = col.q[k];
      if (k === 5) { g.fillRect(x0, hgt * 0.4, x1 - x0, hgt * 0.2); continue; }
      g.fillRect(x0, 0, x1 - x0, hgt);
      if (k === 4) { // hatched: white diagonals over the red
        g.save();
        g.beginPath(); g.rect(x0, 0, x1 - x0, hgt); g.clip();
        g.strokeStyle = 'rgba(255,255,255,0.7)';
        g.lineWidth = Math.max(1, devicePixelRatio);
        for (let x = x0 - hgt; x < x1; x += 4 * devicePixelRatio) { g.beginPath(); g.moveTo(x, hgt); g.lineTo(x + hgt, 0); g.stroke(); }
        g.restore();
      }
    }
  }
  qCanvas.addEventListener('pointermove', (e) => {
    const instant = timeAt(e, qCanvas);
    const run = S.q && runAt(S.q.kinds, instant);
    const s = stretchAt(S.q, instant);
    qCanvas.title = !run ? t('quality.tip_none', { time: clock(instant) })
      : s ? t('quality.tip_click', { kind: t(`quality.kind.${run[2]}`), from: clock(s.t0), to: clock(s.t1) })
        : t('quality.tip', { time: clock(instant), kind: t(`quality.kind.${run[2]}`) });
    qCanvas.style.cursor = s ? 'pointer' : '';
  });
  // a stretch that is not green is the host's (slider, filter, what to do there); anywhere else the slider moves
  qCanvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const s = stretchAt(S.q, timeAt(e, qCanvas));
    if (s && o.onStretch) { e.preventDefault(); o.onStretch(s); return; }
    setTime(timeAt(e, qCanvas));
  });
  // the 3D row's state of camera row `name` at an instant: [t0, t1, 4 | 5, tracklet] or null
  function camQuality(name, instant) {
    const qc = S.q && S.q.cameras.find((c) => c.camera === name);
    return qc ? runAt(qc.runs, instant) : null;
  }
  function drawRows() {
    const D = S.data;
    fill(rows, D.cameras.map((cam, c) => {
      const canvas = h('canvas', { class: 'sight-row', 'data-camera': String(c), role: 'img',
        'aria-label': t('sight.row_label', { camera: cam.camera }) });
      const lane = h('div', { class: 'tlane sight-lane', 'data-camera': String(c) },
        h('span', { class: 'tlane-label', title: cam.calibrated ? cam.camera : t('sight.uncalibrated', { camera: cam.camera }) }, cam.camera), canvas);
      lane.addEventListener('pointerenter', () => { S.hover = c; drawFloor(); });
      lane.addEventListener('pointerleave', () => { if (S.hover === c) { S.hover = null; drawFloor(); } });
      canvas.addEventListener('pointermove', (e) => { canvas.title = tip(cam, timeAt(e, canvas)); });
      grab(canvas);
      return lane;
    }));
    paintRows();
  }
  function paintRows() {
    if (!S.data) return;
    const col = colours();
    const T = total();
    for (const canvas of rows.querySelectorAll('canvas')) {
      const cam = S.data.cameras[Number(canvas.dataset.camera)];
      const [g, w, hgt] = sized(canvas);
      for (const [a, b, code] of cam.runs) {
        const x0 = (a / T) * w;
        const x1 = Math.max(x0 + 1, ((b + 1) / T) * w);
        g.fillStyle = col[STATES[code]];
        g.fillRect(x0, code === 0 ? hgt * 0.35 : 0, x1 - x0, code === 0 ? hgt * 0.3 : hgt);
      }
      // the 3D row's camera states over them: "seen, doesn't match" full height, "not used here" faint, lower half
      const qc = S.q && !S.qstate && S.q.cameras.find((c) => c.camera === cam.camera);
      for (const [a, b, code] of qc ? qc.runs : []) {
        const x0 = (a / T) * w;
        const x1 = Math.max(x0 + 1, ((b + 1) / T) * w);
        g.fillStyle = code === 4 ? col.cam4 : col.cam5;
        g.fillRect(x0, code === 4 ? 0 : hgt * 0.5, x1 - x0, code === 4 ? hgt : hgt * 0.5);
      }
    }
  }
  function tip(cam, instant) {
    const q = !S.qstate && camQuality(cam.camera, instant);
    if (q) return t('quality.cam_tip', { camera: cam.camera, time: clock(instant), state: t(`quality.cam.${q[2]}`), tracklet: String(q[3]) });
    const st = stateAt(cam, instant);
    return st ? t('sight.row_tip', { camera: cam.camera, time: clock(instant), state: t(`sight.legend.${st}`) }) : t('sight.row_tip_none', { camera: cam.camera, time: clock(instant) });
  }

  // ---------------------------------------------------------------- the slider and the line
  function timeAt(e, el) {
    const r = el.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (e.clientX - r.left) / Math.max(1, r.width))) * total());
  }
  function grab(el) {
    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      el.setPointerCapture(e.pointerId);
      setTime(timeAt(e, el));
      const move = (ev) => setTime(timeAt(ev, el));
      const up = () => { el.removeEventListener('pointermove', move); el.removeEventListener('pointerup', up); el.removeEventListener('pointercancel', up); };
      el.addEventListener('pointermove', move);
      el.addEventListener('pointerup', up);
      el.addEventListener('pointercancel', up);
    });
  }
  let frame = 0;
  // the person's move (slider, arrows, a press on the rows): the host is told (o.onTime: the time filter follows it)
  function setTime(v, theirs = true) {
    S.time = Math.max(0, Math.min(total(), Math.round(v)));
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; show(); });
    if (theirs && o.onTime) o.onTime(S.time);
  }
  // the page moving the slider (a stretch clicked): not the person's move
  S.setTime = (v) => setTime(v, false);
  slider.addEventListener('input', () => setTime(Number(slider.value)));
  slider.addEventListener('keydown', (e) => {
    // a second at a time with Shift, ten with Page keys (the arrows step one instant natively)
    const step = e.key === 'PageUp' || e.key === 'PageDown' ? 10 * ctx.hz : e.shiftKey ? ctx.hz : 0;
    if (!step || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown'].includes(e.key)) return;
    e.preventDefault();
    setTime(S.time + (['ArrowLeft', 'ArrowDown', 'PageDown'].includes(e.key) ? -step : step));
  });
  function show() {
    if (!S.data || S.time === null) return;
    slider.max = String(total());
    if (Number(slider.value) !== S.time) slider.value = String(S.time);
    slider.setAttribute('aria-valuetext', clock(S.time));
    readout.textContent = clock(S.time);
    S.cursor.hidden = false;
    S.cursor.style.setProperty('--at', String(S.time / total()));
    drawMoment();
    if (o.onShown) o.onShown(S.time);
  }
  // the rows, the slider and the line go into the timeline's stack of lanes (identity.js, at every repaint: the same
  // elements, so the canvases and the slider keep what they show); the line spans the stack's time column
  S.place = (stack) => { stack.append(S.lanes, S.cursor); };
  new ResizeObserver(() => paintRows()).observe(rows);
  new ResizeObserver(() => paintQuality()).observe(qCanvas);

  // ---------------------------------------------------------------- the floor view
  let view = null; // {minX, maxY, w, h} of the drawn floor, metres
  const layer = { static: s('g'), regions: s('g', { class: 'sight-regions' }), lines: s('g', { class: 'sight-lines' }), cams: s('g'), dot: s('g') };
  svg.append(layer.static, layer.regions, layer.lines, layer.cams, layer.dot);
  function drawFloor() {
    const D = S.data;
    if (!D) return;
    const f = D.floor;
    const cams = D.cameras.filter((c) => c.calibrated);
    const xs = [f.x0, f.x0 + f.w * f.cell, ...cams.map((c) => c.x)];
    const ys = [f.y0, f.y0 + f.h * f.cell, ...cams.map((c) => c.y)];
    const pad = 0.8;
    view = { minX: Math.min(...xs) - pad, maxY: Math.max(...ys) + pad };
    view.w = Math.max(...xs) + pad - view.minX;
    view.h = view.maxY - (Math.min(...ys) - pad);
    svg.setAttribute('viewBox', `0 0 ${view.w.toFixed(2)} ${view.h.toFixed(2)}`);
    // world y up = north up: svg y = maxY - y
    const X = (x) => (x - view.minX).toFixed(3);
    const Y = (y) => (view.maxY - y).toFixed(3);
    if (layer.static.dataset.floor !== `${f.x0},${f.y0},${f.w},${f.h},${f.shade.length}`) {
      layer.static.dataset.floor = `${f.x0},${f.y0},${f.w},${f.h},${f.shade.length}`;
      const shade = new Uint8Array(bytes(f.shade));
      const c = document.createElement('canvas');
      c.width = Math.max(1, f.w); c.height = Math.max(1, f.h);
      const img = c.getContext('2d').createImageData(c.width, c.height);
      for (let r = 0; r < f.h; r += 1) {
        for (let q = 0; q < f.w; q += 1) {
          const v = shade[r * f.w + q];
          const o = ((f.h - 1 - r) * f.w + q) * 4; // row 0 is the southmost: drawn at the bottom
          img.data[o] = 120; img.data[o + 1] = 128; img.data[o + 2] = 140; img.data[o + 3] = v ? 60 + Math.round(v * 0.55) : 0;
        }
      }
      c.getContext('2d').putImageData(img, 0, 0);
      fill(layer.static, s('image', { href: c.toDataURL(), x: X(f.x0), y: Y(f.y0 + f.h * f.cell), width: (f.w * f.cell).toFixed(3),
        height: (f.h * f.cell).toFixed(3), preserveAspectRatio: 'none' }));
    }
    fill(layer.regions, ...cams.filter((c) => S.hover !== null && D.cameras[S.hover] === c && c.region.length > 2)
      .map((c) => s('polygon', { class: 'sight-region', points: c.region.map(([x, y]) => `${X(x)},${Y(y)}`).join(' ') })));
    fill(layer.cams, ...D.cameras.map((c, i) => {
      if (!c.calibrated) return null;
      const a = ((c.axis ?? 0) * Math.PI) / 180;
      const sz = Math.max(view.w, view.h) / 40;
      const tip = [c.x + 1.6 * sz * Math.cos(a), c.y + 1.6 * sz * Math.sin(a)];
      const l = [c.x + sz * Math.cos(a + 2.4), c.y + sz * Math.sin(a + 2.4)];
      const r = [c.x + sz * Math.cos(a - 2.4), c.y + sz * Math.sin(a - 2.4)];
      const g = s('g', { class: `sight-cam${S.hover === i ? ' on' : ''}`, 'data-camera': String(i) },
        s('title', {}, c.camera),
        s('polygon', { points: [tip, l, r].map(([x, y]) => `${X(x)},${Y(y)}`).join(' ') }),
        s('text', { x: X(c.x), y: (Number(Y(c.y)) + 2.6 * sz).toFixed(3), 'font-size': (1.6 * sz).toFixed(3), 'text-anchor': 'middle' }, c.camera.replace(/^.*?(\d+)$/, '$1')));
      g.addEventListener('pointerenter', () => { S.hover = i; drawFloor(); });
      g.addEventListener('pointerleave', () => { if (S.hover === i) { S.hover = null; drawFloor(); } });
      return g;
    }));
    S.floor.hidden = false;
    drawMoment();
  }
  function drawMoment() {
    const D = S.data;
    if (!D || !view || S.time === null) return;
    const X = (x) => (x - view.minX).toFixed(3);
    const Y = (y) => (view.maxY - y).toFixed(3);
    const now = at(D, S.time, Math.round((D.nearest_s || 1) * ctx.hz));
    const sz = Math.max(view.w, view.h) / 40;
    const seen = D.cameras.map((c, i) => (now.mask >> i) & 1).map((b, i) => (b ? i : -1)).filter((i) => i >= 0);
    fill(layer.lines, ...(now.pos ? seen.filter((i) => D.cameras[i].calibrated).map((i) => s('line', { x1: X(D.cameras[i].x), y1: Y(D.cameras[i].y),
      x2: X(now.pos.x), y2: Y(now.pos.y), 'stroke-width': (sz / 8).toFixed(3) })) : []));
    for (const g of layer.cams.querySelectorAll('.sight-cam')) g.classList.toggle('sees', seen.includes(Number(g.dataset.camera)));
    fill(layer.dot, now.pos ? s('circle', { class: `sight-dot${now.pos.dt ? ' near' : ''}`, cx: X(now.pos.x), cy: Y(now.pos.y), r: (0.7 * sz).toFixed(3),
      'stroke-width': (sz / 4).toFixed(3) }) : null);
    const names = seen.map((i) => D.cameras[i].camera).join(', ');
    fill(caption, h('strong', {}, clock(S.time)), ' · ',
      !now.here ? t('sight.not_here') : t('sight.seen_by', { cameras: names }), ' · ',
      !now.pos ? t('sight.no_position', { s: String(D.nearest_s) }) : now.pos.dt ? t('sight.nearest', { s: (now.pos.dt / ctx.hz).toFixed(1) }) : t('sight.measured'));
  }

  return S;
}

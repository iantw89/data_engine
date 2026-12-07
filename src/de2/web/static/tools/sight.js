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
// The server computes everything (GET edit/sight, de2.sight); this page only draws it. It is read after the page and
// again after every commit or undo (refresh: `have` = the key of what is shown, so an unchanged person costs nothing);
// a reply that is no longer the newest call is dropped. The slider's time is the page's: kept across refreshes.
// sightTool({person: () => identity}) -> {lanes (persistent: rows + slider), legend, cursor (the line), floor (the
// floor view), refresh(), place(stack)}.
import { clock, ctx, fill, get, h, t } from './kit.js';

const SVG = 'http://www.w3.org/2000/svg';
const STATES = ['unknown', 'seen', 'out', 'missed']; // the server's codes 0..3 (de2.sight)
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
  const S = { data: null, time: null, call: 0, hover: null, key: null };
  const total = () => Math.max(1, Math.round(ctx.seconds * ctx.hz));
  const status = h('p', { class: 'muted small-text sight-status' }, t('sight.loading'));
  const rows = h('div', { class: 'sight-rows' });
  const slider = h('input', { type: 'range', class: 'sight-slider', min: '0', max: String(total()), step: '1', value: '0', 'aria-label': t('sight.slider') });
  const readout = h('span', { class: 'tlane-label sight-time' }, t('sight.slider'));
  const legend = h('div', { class: 'sight-legend small-text' },
    ['seen', 'out', 'missed', 'unknown'].map((k) => h('span', {}, h('i', { class: `sight-sw sight-${k}`, 'aria-hidden': 'true' }), t(`sight.legend.${k}`))));
  S.lanes = h('div', { class: 'sight-lanes' }, status, rows, h('div', { class: 'tlane sight-slide' }, readout, slider));
  S.legend = legend;
  S.cursor = h('div', { class: 'sight-cursor', 'aria-hidden': 'true', hidden: true });
  const svg = s('svg', { class: 'sight-floor-svg', role: 'img', 'aria-label': t('sight.floor_title') });
  const caption = h('p', { class: 'small-text sight-caption', 'aria-live': 'polite' });
  S.floor = h('figure', { class: 'sight-floor', hidden: true }, svg, caption, h('figcaption', { class: 'muted small-text' }, t('sight.floor_how')));

  // ---------------------------------------------------------------- reading
  S.refresh = async () => {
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
    return Object.fromEntries(STATES.map((k) => [k, cs.getPropertyValue(`--sight-${k}`).trim() || '#999']));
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
      const w = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
      const hgt = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== hgt) canvas.height = hgt;
      const g = canvas.getContext('2d');
      g.clearRect(0, 0, w, hgt);
      for (const [a, b, code] of cam.runs) {
        const x0 = (a / T) * w;
        const x1 = Math.max(x0 + 1, ((b + 1) / T) * w);
        g.fillStyle = col[STATES[code]];
        g.fillRect(x0, code === 0 ? hgt * 0.35 : 0, x1 - x0, code === 0 ? hgt * 0.3 : hgt);
      }
    }
  }
  function tip(cam, instant) {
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
  function setTime(v) {
    S.time = Math.max(0, Math.min(total(), Math.round(v)));
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; show(); });
  }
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
  }
  // the rows, the slider and the line go into the timeline's stack of lanes (identity.js, at every repaint: the same
  // elements, so the canvases and the slider keep what they show); the line spans the stack's time column
  S.place = (stack) => { stack.append(S.lanes, S.cursor); };
  new ResizeObserver(() => paintRows()).observe(rows);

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

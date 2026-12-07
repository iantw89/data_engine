// <de-crop recording="..." det="123" [size="main|thumb|small"] [nocaption]>
// A detection's image, everywhere in the application:
// * size: ONE image-size setting for the whole application (small / medium / large / extra large, in the header;
//   remembered per browser) sets the height of every image through CSS variables (--img-main for Work tiles and Person
//   rows, --img-thumb for People lanes and strips, --img-small for lists); the crop is requested at that height times
//   devicePixelRatio (GET .../crop?h=, rounded up to the server's sizes), so it is sharp, never an upscaled thumbnail;
// * a caption on the image: camera and time within the recording (m:ss.s), fetched in batches with the pose
//   (GET .../dets?ids=) and following the `det` attribute (stepping along a tracklet moves it);
// * poses: the skeleton is drawn over the image (SVG, from the detection's keypoints), on by default and switched by
//   key K (remembered); as in the old application it fades out while the pointer is over the person (the joints'
//   box plus a margin) and comes back when the pointer leaves; on touch, press and hold the image to hide it;
// * room view: ▣ on the image (or key C for every image on the page) switches between the crop and the whole camera
//   frame with this detection's box highlighted and the frame's other detections drawn faintly (GET .../room);
// * magnifier: key L turns on a lens that follows the pointer at the video's own resolution, without the skeleton;
// * click (or Enter / Space) enlarges it in a dialog with the same switches;
// * resting the pointer on an image (HOVER_MS) hints its enlarged image (and the magnifier's, when on) to the server,
//   and turning the room view on hints every image's room view (prefetch.js): they are made before they are asked for.
// An image that cannot be had shows a short text instead (the server answers 404, never a fake image).
import { t } from './i18n.js';
import { recordingPath } from './api.js';
import { modal } from './popup.js';
import { hint } from './prefetch.js';

const LENS_SIZE = 240;
const LENS_CROP_H = 1024; // the magnifier's crop (its zoom is this over the shown height)
const ROOM_W = 2048;
const PAD = 0.25; // images.PAD
const SIZES = [64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048]; // images.SIZES
// image heights in CSS pixels per setting: [main, thumb, small]. The owner found the first three steps of the mock-up
// all too small (2026-11-27): the old "large" is the new "small", and it scales up from there; default medium.
export const IMAGE_SIZES = { small: [260, 195, 130], medium: [340, 255, 170], large: [440, 330, 220], xlarge: [560, 420, 280] };
const ROLES = { main: 0, thumb: 1, small: 2 };
const SIZE_KEY = 'de2.image.size';
const POSE_KEY = 'de2.poses';
const OVER_MARGIN = 14; // px around the joints' box that count as "over the person" (old runner.js)
const HOLD_MS = 450; // a touch held this long hides the skeleton and does not enlarge
const HOVER_MS = 250; // the pointer resting this long on an image hints its enlarged image (prefetch.js)
const COLOR = '#5ae65a'; // data_engine.render COLORS_BGR green
const HALO = '#141414';
const BONES = [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12],
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]; // data_engine.render.SKELETON

function stored(key, fallback) {
  try { const v = localStorage.getItem(key); return v === null ? fallback : v; } catch (_) { return fallback; }
}
function store(key, value) {
  try { localStorage.setItem(key, value); } catch (_) { /* storage blocked */ }
}

const state = {
  room: false, lens: false,
  skeleton: stored(POSE_KEY, '1') !== '0',
  size: stored(SIZE_KEY, 'medium') in IMAGE_SIZES ? stored(SIZE_KEY, 'medium') : 'medium',
};
const listeners = new Set();

function applySize() {
  const [main, thumb, small] = IMAGE_SIZES[state.size];
  const root = document.documentElement.style;
  root.setProperty('--img-main', `${main}px`);
  root.setProperty('--img-thumb', `${thumb}px`);
  root.setProperty('--img-small', `${small}px`);
}
function applySkeleton() { document.documentElement.classList.toggle('poses-off', !state.skeleton); }
applySize();
applySkeleton();
// a window moved to a screen of another pixel density (or zoomed): every image is requested again at its new size
(function watchDensity() {
  const query = matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
  query.addEventListener('change', () => {
    for (const crop of document.querySelectorAll('de-crop')) crop.paint();
    watchDensity();
  }, { once: true });
}());

function snap(px) { return SIZES.find((s) => s >= px) || SIZES[SIZES.length - 1]; }

export function roleHeight(role) { return IMAGE_SIZES[state.size][ROLES[role] ?? 0]; }

// The height a crop of this role is requested at: shown height x devicePixelRatio, on the server's sizes.
export function requestHeight(role) { return snap(Math.ceil(roleHeight(role) * (window.devicePixelRatio || 1))); }

// The width the room view of an image of this role is requested at (as <de-crop> asks for it).
export function roomWidth(role) { return snap(Math.ceil(roleHeight(role) * (4 / 3) * (window.devicePixelRatio || 1))); }

// The images enlarging this one would show (enlarge() below), and the magnifier's while it is on: hinted when the
// pointer rests on it.
function hoverHint(crop) {
  const det = crop.det;
  const room = crop.inRoom;
  const dpr = window.devicePixelRatio || 1;
  const items = room ? [{ det, kind: 'room', size: ROOM_W }]
    : [{ det, kind: 'crop', size: snap(Math.min(2048, innerHeight * 0.82 * dpr)) }, ...(state.lens ? [{ det, kind: 'crop', size: LENS_CROP_H }] : [])];
  hint(crop.recording, 'pointer', items);
}

// also: in the room view, a second detection of the same camera and moment highlighted too (GET .../room?also=: two
// people one camera shows at once, docs/REDESIGN.md 14); ignored for a crop
export function cropSource(recording, det, size, room = false, also = null) {
  const query = new URLSearchParams(room ? { det: String(det), w: String(snap(size)) } : { det: String(det), h: String(snap(size)) });
  if (room && also !== null && also !== undefined && also !== '') query.set('also', String(also));
  return `${recordingPath(recording, room ? '/room' : '/crop')}?${query}`;
}

// Render many crops on the server in one sequential decode (POST .../crops), so that the <de-crop> requests that
// follow are cache hits: use it before showing a strip, and to preload the next question. Never throws.
export async function warmCrops(recording, dets, role = 'main') {
  const list = [...new Set(dets.map(Number))].slice(0, 200);
  if (!list.length) return;
  try {
    await fetch(recordingPath(recording, '/crops'), {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' },
      body: JSON.stringify({ dets: list, h: requestHeight(role), pad: PAD }),
    });
  } catch (_) { /* the images load one by one instead */ }
}

export function roomAll() { return state.room; }
export function lensOn() { return state.lens; }
export function skeletonOn() { return state.skeleton; }
export function imageSize() { return state.size; }
export function onViewChange(fn) { listeners.add(fn); return () => listeners.delete(fn); }

function changed(repaint = true) {
  if (repaint) {
    for (const crop of document.querySelectorAll('de-crop')) crop.mode = null;
    for (const crop of document.querySelectorAll('de-crop')) crop.paint();
  }
  for (const fn of listeners) fn(state);
  if (!state.lens) hideLens();
}

export function setRoomAll(value) {
  state.room = Boolean(value);
  changed();
  // every image of the page now asks for its room view as it comes near the window: those further down, in page order
  const crops = [...document.querySelectorAll('de-crop')].filter((c) => c.recording && !c.mode);
  if (crops.length) hint(crops[0].recording, 'room', state.room ? crops.map((c) => ({ det: c.det, role: c.role })) : []);
}
export function setLens(value) { state.lens = Boolean(value); changed(false); }
// the skeleton is an overlay: switching it needs no new image
export function setSkeleton(value) {
  state.skeleton = Boolean(value);
  store(POSE_KEY, state.skeleton ? '1' : '0');
  applySkeleton();
  changed(false);
}
export function setImageSize(value) {
  if (!(value in IMAGE_SIZES)) return;
  state.size = value;
  store(SIZE_KEY, value);
  applySize();
  for (const crop of document.querySelectorAll('de-crop')) crop.paint();
  for (const fn of listeners) fn(state);
}

// ------------------------------------------------------------------ captions and poses, fetched in batches
const infos = new Map(); // `${recording}/${det}` -> {camera, t, frame, pose} | null | {promise, resolve}
const queued = new Map(); // recording -> Set(det)
let timer = null;

export function clockText(instant, hz = 10) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const seconds = instant / hz;
  const m = Math.floor(seconds / 60);
  const s = (seconds % 60).toFixed(1).padStart(4, '0');
  return `${m}:${s}`;
}

function flush() {
  timer = null;
  for (const [recording, set] of queued) {
    const ids = [...set];
    queued.delete(recording);
    for (let i = 0; i < ids.length; i += 200) {
      const part = ids.slice(i, i + 200);
      fetch(`${recordingPath(recording, '/dets')}?ids=${part.join(',')}`, { credentials: 'same-origin' })
        .then((r) => (r.ok ? r.json() : { dets: {} }))
        .catch(() => ({ dets: {} }))
        .then((data) => {
          for (const det of part) {
            const key = `${recording}/${det}`;
            const waiting = infos.get(key);
            const value = data.dets[String(det)] || null;
            infos.set(key, value);
            if (waiting && waiting.resolve) waiting.resolve(value);
          }
        });
    }
  }
}

// {camera, t, frame, pose} of a detection (null when unknown)
export function caption(recording, det) {
  const key = `${recording}/${det}`;
  const held = infos.get(key);
  if (held && held.promise) return held.promise;
  if (held !== undefined) return Promise.resolve(held);
  let resolve;
  const promise = new Promise((r) => { resolve = r; });
  infos.set(key, { promise, resolve });
  if (!queued.has(recording)) queued.set(recording, new Set());
  queued.get(recording).add(det);
  if (!timer) timer = setTimeout(flush, 0);
  return promise;
}

export function captionText(info) {
  return info ? `${info.camera} · ${clockText(info.t)}` : '';
}

// ------------------------------------------------------------------ the skeleton overlay
const SVG_NS = 'http://www.w3.org/2000/svg';
function svgEl(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

// The picture as drawn inside the <img> (object-fit: contain may letterbox it), relative to `layer`.
function pictureRect(img, layer) {
  const r = img.getBoundingClientRect();
  const base = layer.getBoundingClientRect();
  const w = img.clientWidth;
  const h = img.clientHeight;
  const nw = img.naturalWidth;
  const nh = img.naturalHeight;
  const s = nw && nh && w && h ? Math.min(w / nw, h / nh) : 1;
  const width = nw && nh ? nw * s : w;
  const height = nw && nh ? nh * s : h;
  return { left: r.left - base.left + img.clientLeft + (w - width) / 2, top: r.top - base.top + img.clientTop + (h - height) / 2, width, height };
}

// Joints in fractions of the shown picture: of the crop window (crop view) or of the frame (room view).
function joints(pose, room) {
  const [x0, y0, x1, y1] = room ? [0, 0, pose.size[0], pose.size[1]] : pose.win;
  return pose.kp.map((p) => (p ? [(p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)] : null));
}

// An SVG layer kept exactly over the picture of `img` inside `layer` (position: relative). draw(pose, room) draws
// the skeleton the way data_engine.render.draw_skeleton does (dark halo under a thin coloured line, dots at the
// joints); the pointer over the person (joints' box + margin) or a held touch hides it.
function skeletonLayer(layer, img) {
  const svg = svgEl('svg', { class: 'skel', 'aria-hidden': 'true', preserveAspectRatio: 'none' });
  layer.append(svg);
  let pose = null;
  let room = false;
  let held = 0;
  function draw() {
    svg.replaceChildren();
    if (!pose || !img.naturalWidth || !img.isConnected) return;
    const r = pictureRect(img, layer);
    Object.assign(svg.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
    svg.setAttribute('viewBox', `0 0 ${r.width} ${r.height}`);
    const side = Math.max(r.width, r.height);
    const thick = Math.max(1, Math.round(side / 520));
    const radius = Math.max(2, Math.round(side / 230));
    const P = joints(pose, room).map((p) => (p ? [p[0] * r.width, p[1] * r.height] : null));
    for (const [stroke, width] of [[HALO, thick + 2], [COLOR, thick]]) {
      for (const [a, b] of BONES) {
        if (P[a] && P[b]) svg.append(svgEl('line', { x1: P[a][0], y1: P[a][1], x2: P[b][0], y2: P[b][1], stroke, 'stroke-width': width }));
      }
    }
    for (const p of P) {
      if (!p) continue;
      svg.append(svgEl('circle', { cx: p[0], cy: p[1], r: radius + 1, fill: HALO }));
      svg.append(svgEl('circle', { cx: p[0], cy: p[1], r: radius, fill: COLOR }));
    }
  }
  function over(clientX, clientY) {
    if (!pose) return false;
    const base = layer.getBoundingClientRect();
    const r = pictureRect(img, layer);
    const x = clientX - base.left - r.left;
    const y = clientY - base.top - r.top;
    if (x < 0 || y < 0 || x > r.width || y > r.height) return false;
    const P = joints(pose, room).filter(Boolean);
    if (!P.length) return false;
    const xs = P.map((p) => p[0] * r.width);
    const ys = P.map((p) => p[1] * r.height);
    return x >= Math.min(...xs) - OVER_MARGIN && x <= Math.max(...xs) + OVER_MARGIN
      && y >= Math.min(...ys) - OVER_MARGIN && y <= Math.max(...ys) + OVER_MARGIN;
  }
  const hide = (value) => svg.classList.toggle('hidden', value);
  layer.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') hide(over(e.clientX, e.clientY)); });
  layer.addEventListener('pointerleave', () => { if (!held) hide(false); });
  // touch and pen: press and hold to see the person without the skeleton
  layer.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse') return;
    held = e.timeStamp;
    hide(true);
  });
  const release = (e) => {
    if (!held) return;
    if (e.timeStamp - held >= HOLD_MS) layer.dataset.held = '1'; // the click that follows must not enlarge
    held = 0;
    hide(false);
  };
  layer.addEventListener('pointerup', release);
  layer.addEventListener('pointercancel', release);
  layer.addEventListener('contextmenu', (e) => { if (held) e.preventDefault(); });
  layer.addEventListener('click', (e) => {
    if (layer.dataset.held) { delete layer.dataset.held; e.preventDefault(); e.stopPropagation(); }
  }, true);
  if (window.ResizeObserver) new ResizeObserver(draw).observe(img);
  img.addEventListener('load', draw);
  return {
    set(value, inRoom) { pose = value; room = inRoom; draw(); },
  };
}

// The same skeleton over a plain crop <img> (kit.thumbImg with {pose: true}): `layer` wraps the image
// (position: relative); the pose comes with the caption batch; K and the pointer work as on <de-crop>.
export function poseOver(layer, img, recording, det) {
  const skeleton = skeletonLayer(layer, img);
  caption(recording, det).then((info) => { if (info && info.pose) skeleton.set(info.pose, false); });
}

// ------------------------------------------------------------------ magnifier (the image without the skeleton)
let lens = null;
function hideLens() { if (lens) { lens.remove(); lens = null; } }

function attachLens(image, hiSource) {
  let hi = null;
  image.addEventListener('mousemove', (event) => {
    if (!state.lens || !image.complete || !image.naturalWidth) { hideLens(); return; }
    const url = hiSource();
    if (!hi || hi.dataset.url !== url) {
      hi = new Image();
      hi.dataset.url = url;
      hi.src = url;
    }
    const r = image.getBoundingClientRect();
    const x = event.clientX - r.left;
    const y = event.clientY - r.top;
    if (x < 0 || y < 0 || x > r.width || y > r.height) { hideLens(); return; }
    const zoom = Math.max(2, (hi.naturalWidth || r.width * 3) / r.width);
    const layer = image.closest('dialog') || document.body; // a modal dialog is drawn above the page
    if (!lens || lens.parentNode !== layer) {
      hideLens();
      lens = document.createElement('div');
      lens.className = 'lens';
      lens.setAttribute('aria-hidden', 'true');
      layer.append(lens);
    }
    lens.style.backgroundImage = `url("${url}")`;
    lens.style.backgroundSize = `${r.width * zoom}px ${r.height * zoom}px`;
    lens.style.backgroundPosition = `${-(x * zoom - LENS_SIZE / 2)}px ${-(y * zoom - LENS_SIZE / 2)}px`;
    const left = event.clientX + 24 + LENS_SIZE > innerWidth ? event.clientX - 24 - LENS_SIZE : event.clientX + 24;
    lens.style.left = `${left}px`;
    lens.style.top = `${Math.min(Math.max(8, event.clientY - LENS_SIZE / 2), innerHeight - LENS_SIZE - 8)}px`;
  });
  image.addEventListener('mouseleave', hideLens);
}

// ------------------------------------------------------------------ the enlarged view
let dialog = null;
let dialogSkeleton = null;

function viewer() {
  if (dialog) return dialog;
  dialog = document.createElement('dialog');
  dialog.className = 'crop-dialog';
  dialog.innerHTML = '<div class="crop-dialog-bar"><span class="crop-dialog-caption"></span>'
    + '<label class="crop-toggle skeleton-toggle"><input type="checkbox"> <span></span></label>'
    + '<label class="crop-toggle room-toggle"><input type="checkbox"> <span></span></label>'
    + '<button type="button" class="button crop-close"></button></div><div class="crop-dialog-stage"><img alt=""></div>';
  dialog.querySelector('.crop-close').addEventListener('click', () => dialog.close());
  dialog.querySelector('.skeleton-toggle input').addEventListener('change', (e) => setSkeleton(e.target.checked));
  dialog.addEventListener('close', hideLens);
  dialogSkeleton = skeletonLayer(dialog.querySelector('.crop-dialog-stage'), dialog.querySelector('img'));
  attachLens(dialog.querySelector('img'), () => dialog.dataset.hi || '');
  return dialog;
}

function enlarge(crop) {
  const box = viewer();
  const image = box.querySelector('img');
  const room = box.querySelector('.room-toggle input');
  box.querySelector('.skeleton-toggle span').textContent = t('crop.skeleton');
  box.querySelector('.room-toggle span').textContent = t('crop.room');
  box.querySelector('.crop-close').textContent = t('crop.close');
  box.querySelector('.skeleton-toggle input').checked = state.skeleton;
  room.checked = crop.inRoom;
  // an image for looking only (the chain view's, a card's "More images": tools/detection.js `look`) stays one when
  // enlarged, with its own sentence
  if (crop.closest('[data-look]')) box.dataset.look = crop.closest('[data-look]').dataset.look; else delete box.dataset.look;
  const det = crop.det;
  const dpr = window.devicePixelRatio || 1;
  const show = () => {
    dialogSkeleton.set(null, room.checked);
    image.src = room.checked ? cropSource(crop.recording, det, ROOM_W, true, crop.also)
      : cropSource(crop.recording, det, Math.min(2048, innerHeight * 0.82 * dpr));
    box.dataset.hi = room.checked ? cropSource(crop.recording, det, ROOM_W, true, crop.also) : cropSource(crop.recording, det, 2048);
    image.alt = t('crop.alt', { det });
    caption(crop.recording, det).then((info) => { if (info && info.pose) dialogSkeleton.set(info.pose, room.checked); });
  };
  room.onchange = show;
  caption(crop.recording, det).then((info) => { box.querySelector('.crop-dialog-caption').textContent = captionText(info); });
  show();
  modal(box, { remove: false });
}

// ------------------------------------------------------------------ loading: near the viewport, a few at a time
// Crops are decoded on the server, which has few threads for it: a page never asks for an image that is not near the
// window (LOAD_MARGIN), never has more than LOAD_MAX crops on the way, and an image that leaves the window before its
// turn waits again (one still on its way is cancelled: its src is taken away) - so scrolling fast past a list queues
// nothing, and the person's edits (previews, commits) are not stuck behind a burst of images. ONE loader for every
// image of the tools (de-crop, kit.thumbImg); the enlarged image and the magnifier load at once (one at a time).
const LOAD_MAX = 4;
const LOAD_MARGIN = '300px 0px';
const waiting = new Set(); // images near the window, in the order they came near
const flying = new Set(); // images on their way
const loader = new IntersectionObserver((entries) => {
  for (const e of entries) {
    const img = e.target;
    img.near = e.isIntersecting;
    if (e.isIntersecting) { if (!flying.has(img) && !img.loaded) waiting.add(img); continue; }
    waiting.delete(img);
    if (flying.has(img)) { flying.delete(img); img.aborting = true; img.removeAttribute('src'); }
  }
  pump();
}, { rootMargin: LOAD_MARGIN });
function pump() {
  for (const img of [...flying]) if (!img.isConnected) flying.delete(img); // taken off the page meanwhile
  // images marked first (what a decision is judged by: a suggested person's comparison images) go before the rest
  for (const img of [...waiting].sort((a, b) => Number(Boolean(b.first)) - Number(Boolean(a.first)))) {
    if (flying.size >= LOAD_MAX) break;
    waiting.delete(img);
    if (!img.isConnected || !img.near) continue;
    flying.add(img);
    img.aborting = false;
    img.src = img.dataset.src;
  }
}
function landed(img) {
  if (img.aborting) return;
  img.loaded = true;
  flying.delete(img);
  loader.unobserve(img);
  pump();
}
export function loadNear(img, src, { first = false } = {}) {
  img.dataset.src = src;
  img.first = first;
  img.addEventListener('load', () => landed(img));
  img.addEventListener('error', () => landed(img));
  loader.observe(img);
}
export function loadingState() { return { flying: flying.size, waiting: waiting.size, max: LOAD_MAX }; } // (tests)

class Crop extends HTMLElement {
  static get observedAttributes() { return ['recording', 'det', 'size', 'also']; }

  constructor() {
    super();
    this.mode = null; // null: follow the page (key C); 'room' or 'crop': this image's own choice
  }

  get recording() { return this.getAttribute('recording') || ''; }
  get det() { return Number(this.getAttribute('det')); }
  get role() { const r = this.getAttribute('size'); return r in ROLES ? r : 'main'; }
  get also() { return this.getAttribute('also'); }
  get inRoom() { return this.mode ? this.mode === 'room' : state.room; }

  connectedCallback() { this.paint(); }
  attributeChangedCallback() { if (this.isConnected) this.paint(); }

  paint() {
    const room = this.inRoom;
    const det = this.det;
    const height = roleHeight(this.role);
    const dpr = window.devicePixelRatio || 1;
    const frame = document.createElement('div');
    frame.className = `crop-frame${room ? ' room' : ''}`;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'crop-button';
    button.setAttribute('aria-label', t('crop.enlarge', { det }));
    const image = document.createElement('img');
    image.className = 'crop-img';
    image.decoding = 'async';
    image.draggable = false;
    image.style.aspectRatio = room ? '4 / 3' : '3 / 5'; // keeps its place while it loads
    image.addEventListener('load', () => { image.style.aspectRatio = ''; });
    image.alt = t('crop.alt', { det });
    loadNear(image, room ? cropSource(this.recording, det, Math.ceil(height * (4 / 3) * dpr), true, this.also)
      : cropSource(this.recording, det, Math.ceil(height * dpr)), { first: this.hasAttribute('priority') });
    image.addEventListener('error', () => {
      if (image.aborting || !image.getAttribute('src')) return; // cancelled on its way (it left the window)
      const missing = document.createElement('span');
      missing.className = 'crop-missing';
      missing.textContent = t('crop.missing');
      image.replaceWith(missing);
      button.disabled = true;
    });
    attachLens(image, () => (room ? cropSource(this.recording, det, ROOM_W, true, this.also) : cropSource(this.recording, det, LENS_CROP_H)));
    button.append(image);
    button.addEventListener('click', () => enlarge(this));
    let rest = null;
    button.addEventListener('pointerenter', (event) => {
      if (event.pointerType !== 'mouse') return;
      clearTimeout(rest);
      rest = setTimeout(() => { if (this.det === det) hoverHint(this); }, HOVER_MS);
    });
    button.addEventListener('pointerleave', () => clearTimeout(rest));
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'crop-room';
    toggle.textContent = '▣';
    toggle.title = t(room ? 'crop.show_crop' : 'crop.room');
    toggle.setAttribute('aria-label', toggle.title);
    toggle.setAttribute('aria-pressed', String(room));
    toggle.addEventListener('click', (event) => {
      event.stopPropagation();
      this.mode = this.inRoom ? 'crop' : 'room';
      this.paint();
    });
    frame.append(button, toggle);
    const skeleton = skeletonLayer(frame, image);
    const text = this.hasAttribute('nocaption') ? null : document.createElement('span');
    if (text) { text.className = 'crop-caption'; frame.append(text); }
    caption(this.recording, det).then((info) => {
      if (this.det !== det) return;
      if (text) { text.textContent = captionText(info); frame.title = captionText(info); }
      if (info && info.pose) skeleton.set(info.pose, room);
    });
    this.replaceChildren(frame);
  }
}

if (!customElements.get('de-crop')) customElements.define('de-crop', Crop);
// K, C and L are in the tools' one key map (tools/keys.js), which calls setSkeleton / setRoomAll / setLens.

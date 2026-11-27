// <de-crop recording="..." det="123" w="192" [skeleton] [toggle] [nocaption]>
// A detection's image, everywhere in the application:
// * a caption on the image: camera and time within the recording (m:ss.s), fetched in batches (GET .../dets?ids=)
//   and following the `det` attribute (stepping along a tracklet moves it);
// * room view: ▣ on the image (or key C for every image on the page) switches between the crop and the whole camera
//   frame with this detection's box highlighted and the frame's other detections drawn faintly (GET .../room);
// * poses: key K (or setSkeleton) draws the keypoints on every image, dialogs included;
// * magnifier: key L turns on a lens that follows the pointer at the video's own resolution;
// * click (or Enter / Space) enlarges it in a dialog with the same switches; Escape closes it.
// An image that cannot be had shows a short text instead (the server answers 404, never a fake image).
import { t } from './i18n.js';
import { recordingPath } from './api.js';

const LARGE = 1024;
const LENS_SIZE = 240;
const state = { room: false, lens: false, skeleton: false };
const listeners = new Set();

export function cropSource(recording, det, width, skeleton, room = false) {
  const query = new URLSearchParams({ det: String(det), w: String(width), skeleton: skeleton ? '1' : '0' });
  return `${recordingPath(recording, room ? '/room' : '/crop')}?${query}`;
}

// Render many crops on the server in one sequential decode (POST .../crops), so that the <de-crop> requests that
// follow are cache hits: use it before showing a strip, and to preload the next question. Never throws.
export async function warmCrops(recording, dets, width, skeleton = false) {
  const list = [...new Set(dets.map(Number))].slice(0, 200);
  if (!list.length) return;
  try {
    await fetch(recordingPath(recording, '/crops'), {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' },
      body: JSON.stringify({ dets: list, w: width, skeleton: Boolean(skeleton), pad: 0.25 }),
    });
  } catch (_) { /* the images load one by one instead */ }
}

export function roomAll() { return state.room; }
export function lensOn() { return state.lens; }
export function onViewChange(fn) { listeners.add(fn); return () => listeners.delete(fn); }

function changed() {
  for (const crop of document.querySelectorAll('de-crop')) crop.mode = null;
  for (const crop of document.querySelectorAll('de-crop')) crop.paint();
  for (const fn of listeners) fn(state);
  if (!state.lens) hideLens();
}

export function setRoomAll(value) { state.room = Boolean(value); changed(); }
export function setLens(value) { state.lens = Boolean(value); changed(); }
export function skeletonOn() { return state.skeleton; }
export function setSkeleton(value) { state.skeleton = Boolean(value); changed(); }

// ------------------------------------------------------------------ captions, fetched in batches
const captions = new Map(); // `${recording}/${det}` -> {camera, t, frame} | Promise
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
            const waiting = captions.get(key);
            const value = data.dets[String(det)] || null;
            captions.set(key, value);
            if (waiting && waiting.resolve) waiting.resolve(value);
          }
        });
    }
  }
}

export function caption(recording, det) {
  const key = `${recording}/${det}`;
  const held = captions.get(key);
  if (held && held.promise) return held.promise;
  if (held !== undefined) return Promise.resolve(held);
  let resolve;
  const promise = new Promise((r) => { resolve = r; });
  captions.set(key, { promise, resolve });
  if (!queued.has(recording)) queued.set(recording, new Set());
  queued.get(recording).add(det);
  if (!timer) timer = setTimeout(flush, 0);
  return promise;
}

export function captionText(info) {
  return info ? `${info.camera} · ${clockText(info.t)}` : '';
}

// ------------------------------------------------------------------ magnifier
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

function viewer() {
  if (dialog) return dialog;
  dialog = document.createElement('dialog');
  dialog.className = 'crop-dialog';
  dialog.innerHTML = '<div class="crop-dialog-bar"><span class="crop-dialog-caption"></span>'
    + '<label class="crop-toggle skeleton-toggle"><input type="checkbox"> <span></span></label>'
    + '<label class="crop-toggle room-toggle"><input type="checkbox"> <span></span></label>'
    + '<button type="button" class="button crop-close"></button></div><img alt="">';
  dialog.querySelector('.crop-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
  document.body.append(dialog);
  attachLens(dialog.querySelector('img'), () => dialog.dataset.hi || '');
  return dialog;
}

function enlarge(crop) {
  const box = viewer();
  const image = box.querySelector('img');
  const skeleton = box.querySelector('.skeleton-toggle input');
  const room = box.querySelector('.room-toggle input');
  box.querySelector('.skeleton-toggle').hidden = false;
  box.querySelector('.skeleton-toggle span').textContent = t('crop.skeleton');
  box.querySelector('.room-toggle span').textContent = t('crop.room');
  box.querySelector('.crop-close').textContent = t('crop.close');
  skeleton.checked = crop.hasAttribute('skeleton') || state.skeleton;
  room.checked = crop.inRoom;
  const show = () => {
    image.src = cropSource(crop.recording, crop.det, room.checked ? 2048 : LARGE, skeleton.checked, room.checked);
    box.dataset.hi = cropSource(crop.recording, crop.det, 2048, skeleton.checked, room.checked);
    image.alt = t('crop.alt', { det: crop.det });
  };
  skeleton.onchange = show;
  room.onchange = show;
  caption(crop.recording, crop.det).then((info) => { box.querySelector('.crop-dialog-caption').textContent = captionText(info); });
  show();
  const opener = document.activeElement;
  box.onclose = () => { hideLens(); if (opener && opener.focus) opener.focus(); };
  box.showModal();
}

class Crop extends HTMLElement {
  static get observedAttributes() { return ['recording', 'det', 'w', 'skeleton']; }

  constructor() {
    super();
    this.mode = null; // null: follow the page (key C); 'room' or 'crop': this image's own choice
  }

  get recording() { return this.getAttribute('recording') || ''; }
  get det() { return Number(this.getAttribute('det')); }
  get inRoom() { return this.mode ? this.mode === 'room' : state.room; }

  connectedCallback() { this.paint(); }
  attributeChangedCallback() { if (this.isConnected) this.paint(); }

  paint() {
    const width = Number(this.getAttribute('w') || 192);
    const room = this.inRoom;
    const shownWidth = room ? Math.min(640, Math.max(2 * width, 320)) : width;
    const skeleton = this.hasAttribute('skeleton') || state.skeleton;
    const frame = document.createElement('div');
    frame.className = `crop-frame${room ? ' room' : ''}`;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'crop-button';
    button.setAttribute('aria-label', t('crop.enlarge', { det: this.det }));
    const image = document.createElement('img');
    image.loading = 'lazy';
    image.decoding = 'async';
    image.width = shownWidth;
    // keeps its place while it loads (page rules may size loaded images by height)
    Object.assign(image.style, { aspectRatio: room ? '4 / 3' : '1 / 2', width: `${Math.min(shownWidth, 120)}px` });
    image.addEventListener('load', () => { image.style.aspectRatio = ''; image.style.width = ''; });
    image.alt = t('crop.alt', { det: this.det });
    image.src = cropSource(this.recording, this.det, room ? Math.min(2048, shownWidth * 2) : width, skeleton, room);
    image.addEventListener('error', () => {
      const missing = document.createElement('span');
      missing.className = 'crop-missing';
      missing.style.width = `${width}px`;
      missing.textContent = t('crop.missing');
      image.replaceWith(missing);
      button.disabled = true;
    });
    attachLens(image, () => cropSource(this.recording, this.det, room ? 2048 : LARGE, skeleton, room));
    button.append(image);
    button.addEventListener('click', () => enlarge(this));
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
    if (!this.hasAttribute('nocaption')) {
      const text = document.createElement('span');
      text.className = 'crop-caption';
      const det = this.det;
      caption(this.recording, det).then((info) => {
        if (this.det === det) { text.textContent = captionText(info); frame.title = captionText(info); }
      });
      frame.append(text);
    }
    this.replaceChildren(frame);
  }
}

if (!customElements.get('de-crop')) customElements.define('de-crop', Crop);

document.addEventListener('keydown', (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const target = event.target;
  if (target.closest && target.closest('input, textarea, select')) return;
  const key = (event.key || '').toLowerCase();
  if (key === 'c') { event.preventDefault(); setRoomAll(!state.room); }
  else if (key === 'l') { event.preventDefault(); setLens(!state.lens); }
  else if (key === 'k') { event.preventDefault(); setSkeleton(!state.skeleton); }
});

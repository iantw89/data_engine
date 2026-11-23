// Small helpers shared by the dashboard and the task runner. No framework: elements are built with h().

export function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key === 'style' && typeof value === 'object') { for (const [k, v] of Object.entries(value)) k.startsWith('--') ? node.style.setProperty(k, v) : (node.style[k] = v); }
    else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, '');
    else node.setAttribute(key, value);
  }
  const add = (child) => {
    if (Array.isArray(child)) child.forEach(add);
    else if (child === null || child === undefined || child === false) return;
    else node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  };
  children.forEach(add);
  return node;
}

// replaceChildren that flattens arrays and drops null/false (plain replaceChildren stringifies them).
export function setChildren(node, ...kids) {
  const flat = kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== false);
  node.replaceChildren(...flat);
}

export function svg(tag, attrs, ...children) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  children.flat().forEach((c) => c !== null && c !== undefined && node.append(c instanceof Node ? c : document.createTextNode(String(c))));
  return node;
}

export class ApiError extends Error {
  constructor(status, detail) { super(detail); this.status = status; }
}

export async function api(path, options = {}) {
  // the header says the call comes from the application's own pages (web/access.py)
  const init = { method: options.method || 'GET', headers: { 'X-Requested-With': 'data-engine' } };
  if (options.body !== undefined) {
    init.body = JSON.stringify(options.body);
    init.headers['Content-Type'] = 'application/json';
  }
  const response = await fetch(path, init);
  let data = null;
  try { data = await response.json(); } catch (_) { /* empty body */ }
  if (response.status === 401 && !path.startsWith('/api/login')) {  // the session ended: sign in again, then come back
    location.assign(`/login?next=${encodeURIComponent(location.pathname)}`);
    throw new ApiError(401, 'signed out');
  }
  if (!response.ok) {
    let detail = data && data.detail ? data.detail : response.statusText;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join('; ');
    throw new ApiError(response.status, detail);
  }
  return data;
}

// Panel images come without skeletons by default: panelFigure draws them from panelOverlayUrl so it can
// hide them on hover. Pass skeletons: true for an image with the skeletons burned in.
export function panelUrl(datasetId, panel, { w = 720, full = false, skeletons = false } = {}) {
  return `/api/datasets/${encodeURIComponent(datasetId)}/panel?spec=${encodeURIComponent(JSON.stringify(panel))}&full=${full ? 1 : 0}&w=${w}&skeletons=${skeletons ? 1 : 0}`;
}

// Skeleton geometry for a panel image: joints as fractions of the image plus the stroke style.
export function panelOverlayUrl(datasetId, panel, { w = 720, full = false } = {}) {
  return `/api/datasets/${encodeURIComponent(datasetId)}/panel_overlay?spec=${encodeURIComponent(JSON.stringify(panel))}&full=${full ? 1 : 0}&w=${w}`;
}

// The frames around a panel along its person's single-camera tracklet: steps of 0.1 s, both directions.
export function panelTimelineUrl(datasetId, panel, { seconds = 10 } = {}) {
  return `/api/datasets/${encodeURIComponent(datasetId)}/panel_timeline?spec=${encodeURIComponent(JSON.stringify(panel))}&seconds=${seconds}&step=0.1`;
}

// ---- formatting
export function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined || !isFinite(seconds)) return '-';
  seconds = Math.round(seconds);
  if (seconds < 60) return `${seconds}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, '0')}s`;
  return `${Math.floor(seconds / 3600)}h ${String(Math.floor((seconds % 3600) / 60)).padStart(2, '0')}m`;
}

export function fmtTime(epoch) {
  if (!epoch) return '-';
  const d = new Date(epoch * 1000);
  const sameDay = new Date().toDateString() === d.toDateString();
  const t = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
  return sameDay ? t : `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} ${t}`;
}

export function fmtAgo(epoch) {
  if (!epoch) return '-';
  const s = Date.now() / 1000 - epoch;
  if (s < 5) return 'just now';
  return `${fmtDuration(s)} ago`;
}

export function fmtNumber(value, key = '') {
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (typeof value === 'string') return value;
  if (value === null || value === undefined) return '-';
  if (typeof value === 'number') {
    if (Number.isInteger(value)) return value.toLocaleString();
    if (value >= 0 && value <= 1 && /cover|frac|ratio|rate|share|percent|recall|precision/i.test(key)) return `${(value * 100).toFixed(1)}%`;
    return Math.abs(value) >= 100 ? value.toFixed(0) : Math.abs(value) >= 10 ? value.toFixed(1) : value.toFixed(3).replace(/0+$/, '').replace(/\.$/, '');
  }
  return JSON.stringify(value);
}

export function prettyKey(key) { return String(key).replace(/_/g, ' '); }

// ---- who is signed in, toasts
let signedIn = null;
export function setMe(user) { signedIn = user; }
export function me() { return signedIn; }
// The name recorded with an answer is the signed-in user's; the server takes it from the session, not from here.
export function reviewer() { return signedIn ? signedIn.name : ''; }

export function toast(message, kind = 'info', ms = 2600) {
  const box = document.getElementById('toasts');
  const node = h('div', { class: `toast ${kind}` }, message);
  box.append(node);
  setTimeout(() => node.remove(), kind === 'error' ? Math.max(ms, 6000) : ms);
  while (box.children.length > 4) box.firstChild.remove();
}

export function setCrumbs(parts) {
  const nav = document.getElementById('crumbs');
  setChildren(nav, parts.flatMap((p, i) => [
    i ? h('span', { class: 'sep', 'aria-hidden': 'true' }, '/') : null,
    p.href ? h('a', { href: p.href }, p.text) : h('span', { class: 'here', 'aria-current': 'page' }, p.text),
  ]));
}

export const PHASE_LABELS = {
  new: 'New', machine_pending: 'Machine work pending', running: 'Running', blocked: 'Blocked',
  answers_pending: 'Answers waiting for next round', waiting_for_human: 'Waiting for humans',
  ready_to_publish: 'Ready to publish', published: 'Published', error: 'Error',
};
export const PHASE_ACTOR = {
  new: 'operator', machine_pending: 'machine', running: 'machine', blocked: 'operator',
  answers_pending: 'machine', waiting_for_human: 'human', ready_to_publish: 'operator', published: 'none', error: 'operator',
};

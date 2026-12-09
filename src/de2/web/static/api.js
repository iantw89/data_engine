// api(path, {method, body}): JSON in, JSON out. An error response {code, values} becomes a translated toast
// and a thrown ApiError (so a page can stop what it was doing). 401 sends the person to the sign-in page.
import { t } from './i18n.js';
import { requestEnded, requestStarted } from './activity.js';

export class ApiError extends Error {
  constructor(status, code, values = {}) {
    super(code);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.values = values;
  }
}

// Viewing as someone (auth.py): every API answer names whom this browser's session views ("-": nobody). The page knows
// whom it was drawn for (app.js expectViewing); another value means another tab started, replaced or ended the mode,
// or it ended by itself: 'de2-view-changed' is dispatched once and the page says it is out of date (app.js).
let drawnFor;
let told = false;
export function expectViewing(id) { drawnFor = id === null || id === undefined ? '-' : String(id); told = false; }
function checkViewing(response) {
  const now = response.headers.get('X-De2-Viewing');
  if (now === null || drawnFor === undefined || now === drawnFor || told) return;
  told = true;
  window.dispatchEvent(new CustomEvent('de2-view-changed', { detail: { now } }));
}

export async function api(path, { method = 'GET', body, quiet = false } = {}) {
  const headers = { Accept: 'application/json' };
  if (method !== 'GET') headers['X-Requested-With'] = 'de2';
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  let response;
  let data;
  const watched = requestStarted(path); // a slow request shows what the server is working on (activity.js)
  try {
    try {
      response = await fetch(path, {
        method, headers, credentials: 'same-origin', body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (_) {
      if (!quiet) toast(t('error.network'), 'error');
      throw new ApiError(0, 'error.network');
    }
    checkViewing(response);
    data = await response.json().catch(() => ({}));
  } finally {
    requestEnded(watched, method !== 'GET' && response && response.ok ? data : null); // (an answer's reply: activity.js)
  }
  if (response.ok) return data;
  const error = new ApiError(response.status, data.code || 'error.internal', data.values || {});
  if (response.status === 401) {
    location.assign(`/login?next=${encodeURIComponent(location.pathname)}`);
  } else if (error.code === 'view_as.read_only') {
    // the admin's own sentence, in the admin's language, even from a quiet call: nothing was saved
    toast(t(error.code, error.values), 'error');
  } else if (!quiet) {
    toast(t(error.code, error.values), 'error');
  }
  throw error;
}

export function toast(message, kind = 'info') {
  let box = document.getElementById('toasts');
  if (!box) {
    box = document.createElement('div');
    box.id = 'toasts';
    box.setAttribute('role', 'status');
    box.setAttribute('aria-live', 'polite');
    document.body.append(box);
  }
  const item = document.createElement('div');
  item.className = `toast ${kind}`;
  const text = document.createElement('span');
  text.textContent = message;
  const close = document.createElement('button');
  close.type = 'button';
  close.className = 'toast-close';
  close.textContent = '×';
  close.setAttribute('aria-label', t('toast.dismiss'));
  close.addEventListener('click', () => item.remove());
  item.append(text, close);
  box.append(item);
  setTimeout(() => item.remove(), kind === 'error' ? 9000 : 5000);
}

// Small DOM helper: h('p', {class: 'muted'}, 'text', child, ...)
export function h(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes || {})) {
    if (value === false || value === null || value === undefined) continue;
    if (name.startsWith('on') && typeof value === 'function') element.addEventListener(name.slice(2), value);
    else element.setAttribute(name, value === true ? '' : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return element;
}

export function recordingPath(recording, rest = '') {
  return `/api/r/${encodeURIComponent(recording)}${rest}`;
}

// Failures told truthfully, and browser-side ones made diagnosable (docs/REDESIGN.md 9, "Errors").
// * describe(err) -> {code, values, kind}: kind 'server' (the server answered with a refusal or a crash: its code),
//   'network' (the server could not be reached), 'page' (this page's own code failed: never "the server").
// * failureBox(err, {saved}) -> what a person reads in place: the sentence of that kind, whether their answer was saved
//   (saved: true | false | 'unknown' | null when no answer was involved), and a Reload button.
// * report(err, where): a browser-side error is sent to POST /api/client-error (the server appends it to
//   <data root>/_logs/errors.log marked CLIENT): message, stack, page route, recording, prompt. No credentials, no
//   cookies, nothing typed into a field. Rate-limited here (a few per minute, a cap per page load, no repeats).
// * window "error" / "unhandledrejection": reported, and a line at the top of the page says the page had a problem,
//   whether the last answer was saved (an answer saved in the last seconds: yes) and offers Reload.
import { ApiError, h } from './api.js';
import { t } from './i18n.js';

let context = () => ({});
export function reportContext(fn) { context = fn; }

let savedAt = -1e9; // when the last answer was saved (kit.commit)
export function noteSaved() { savedAt = performance.now(); }
const savedRecently = () => performance.now() - savedAt < 15000;

export function describe(err) {
  if (err instanceof ApiError || (err && err.name === 'ApiError')) {
    if (err.status === 0 || err.code === 'error.network') return { code: 'error.network', values: {}, kind: 'network' };
    return { code: err.code || 'error.internal', values: err.values || {}, kind: 'server' };
  }
  return { code: 'error.page', values: {}, kind: 'page' };
}

// ------------------------------------------------------------------ reporting
const MAX_PER_LOAD = 20;
const MAX_PER_MINUTE = 5;
let sent = 0;
const recent = []; // send times
const seen = new Map(); // message + where -> last send time
const clip = (s, n) => String(s ?? '').slice(0, n);

export function report(err, where = 'caught', extra = {}) {
  try {
    if (err instanceof ApiError || (err && err.name === 'ApiError')) return; // the server's own (logged there when it crashed)
    const now = performance.now();
    while (recent.length && now - recent[0] > 60000) recent.shift();
    const message = clip(err && err.message ? err.message : err, 1000);
    const key = `${where}|${message}`;
    if (sent >= MAX_PER_LOAD || recent.length >= MAX_PER_MINUTE || (seen.has(key) && now - seen.get(key) < 60000)) return;
    seen.set(key, now);
    recent.push(now);
    sent += 1;
    const c = context() || {};
    const body = {
      where: clip(where, 80), message, stack: clip(err && err.stack, 6000), route: clip(location.pathname, 300),
      recording: clip(c.recording, 200), prompt: clip(c.prompt, 400), saved: savedRecently(), ...extra,
    };
    fetch('/api/client-error', {
      method: 'POST', credentials: 'same-origin', keepalive: true,
      headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' }, body: JSON.stringify(body),
    }).catch(() => { /* reporting must never fail the page */ });
  } catch (_) { /* never */ }
}

// ------------------------------------------------------------------ what a person reads
const SAVED = { true: 'error.saved', false: 'error.not_saved', unknown: 'error.saved_unknown' };
export function failureBox(err, { saved = null, code = null } = {}) {
  const d = describe(err);
  const sentence = code || (d.kind === 'page' && saved === true ? 'error.page_after_save' : d.code);
  const savedLine = saved === null || saved === undefined || sentence === 'error.page_after_save' ? null : t(SAVED[String(saved)]);
  return h('div', { class: 'failure', role: 'alert' },
    h('p', { class: 'error' }, t(sentence, d.values)),
    savedLine ? h('p', {}, savedLine) : null,
    h('button', { type: 'button', class: 'button primary', onclick: () => location.reload() }, t('error.reload')));
}

// an error nobody caught: reported, and said once at the top of the page
function pageProblem(err, where) {
  report(err, where);
  if (document.querySelector('.page-failure')) return;
  const main = document.getElementById('main');
  if (!main) return;
  const box = failureBox(err, { saved: savedRecently() ? true : null, code: savedRecently() ? 'error.page_after_save' : 'error.page' });
  box.classList.add('page-failure');
  main.prepend(box);
}
window.addEventListener('error', (e) => {
  if (!e.error && !e.message) return; // a resource that failed to load (an image): not the page's code
  pageProblem(e.error || new Error(e.message), 'window.error');
});
window.addEventListener('unhandledrejection', (e) => {
  const r = e.reason;
  if (r instanceof ApiError || (r && r.name === 'ApiError')) return; // a refused request nobody waited for: api() toasted it
  pageProblem(r instanceof Error ? r : new Error(String(r)), 'unhandledrejection');
});

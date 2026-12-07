// Hints of the images a page will probably show next (POST .../prefetch, de2/web/prefetch.py): the server makes them
// in the background, while no image request is waiting, so that when the person opens them they are cache hits
// instead of a 1-2 s video seek each. A hint never delays anything: it is sent after the page has drawn, answered at
// once, and an image already made costs the server one lookup.
//
// hint(recording, scope, entries): entries most likely first, each {det, role} (an image shown as <de-crop size=role>:
// main / thumb / small; while the room view is on for the page (key C) it is hinted as the room image the page will
// then ask for) or {det, kind: 'room'|'crop', size} (an exact size: the magnifier, the enlarged image). A scope is one
// area of one page (e.g. 'viewer', 'next'); a new hint replaces the scope's earlier one, an empty list cancels it.
// Hints are coalesced (HINT_MS) and an unchanged list is not sent again; leaving the page cancels its hints (their
// images are no longer likely).
//
// remember(url, promise) / recall(url): a read made ahead of time (a person's data while the pointer rests on a link
// to their page) handed to the page that then asks for it - once, within REMEMBER_MS, and never across an edit
// (forgetReads, called by kit.changed after every commit or undo), so a page never shows a state older than its own
// last answer.
import { recordingPath } from './api.js';
import { requestHeight, roomAll, roomWidth } from './crop.js';

const HINT_MS = 150;
const REMEMBER_MS = 15000;
const MAX_ITEMS = 400; // prefetch.PER_HINT
const sent = new Map(); // `${recording}\n${scope}` -> the body last sent
const pending = new Map(); // same key -> {timer, body}

export function itemsOf(entries) {
  const room = roomAll();
  const out = [];
  const seen = new Set();
  for (const e of entries) {
    if (!e || e.det === null || e.det === undefined || !Number.isFinite(Number(e.det))) continue;
    let item;
    if (e.size) item = { det: Number(e.det), kind: e.kind === 'room' ? 'room' : 'crop', size: Math.round(e.size) };
    else item = room ? { det: Number(e.det), kind: 'room', size: roomWidth(e.role || 'main') }
      : { det: Number(e.det), kind: 'crop', size: requestHeight(e.role || 'main') };
    const key = `${item.kind}:${item.det}:${item.size}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
    if (out.length >= MAX_ITEMS) break;
  }
  return out;
}

export function hint(recording, scope, entries) {
  if (!recording) return;
  const key = `${recording}\n${scope}`;
  const body = JSON.stringify({ scope, items: itemsOf(entries || []) });
  const was = pending.get(key);
  if (was) clearTimeout(was.timer);
  if (!was && sent.get(key) === body) return;
  pending.set(key, { body, timer: setTimeout(() => send(recording, key, body), HINT_MS) });
}

export function cancel(recording, scope) { hint(recording, scope, []); }

// a new page: what the last one hinted is no longer likely - except a link's ('link...': the page it led to)
window.addEventListener('de2-routed', () => {
  for (const key of new Set([...sent.keys(), ...pending.keys()])) {
    const [recording, scope] = key.split('\n');
    if (!scope.startsWith('link') && (pending.has(key) || !sent.get(key).includes('"items":[]'))) cancel(recording, scope);
  }
});

const reads = new Map(); // url -> {promise, at}
export function remember(url, promise) {
  promise.catch(() => reads.delete(url));
  reads.set(url, { promise, at: Date.now() });
}
export function recall(url) {
  const got = reads.get(url);
  reads.delete(url);
  return got && Date.now() - got.at < REMEMBER_MS ? got.promise : null;
}
export function remembered(url) { const got = reads.get(url); return Boolean(got && Date.now() - got.at < REMEMBER_MS); }
export function forgetReads() { reads.clear(); }

async function send(recording, key, body) {
  pending.delete(key);
  if (sent.get(key) === body) return;
  sent.set(key, body);
  try {
    await fetch(recordingPath(recording, '/prefetch'), {
      method: 'POST', credentials: 'same-origin', keepalive: body.length < 60000,
      headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' }, body,
    });
  } catch (_) { sent.delete(key); /* a hint is never needed: the images load when shown */ }
}

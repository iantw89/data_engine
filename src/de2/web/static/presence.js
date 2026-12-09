// The page's activity signal (web README "Time spent"; server web/timespent.py): how an admin knows how long a person
// worked, including reading, looking at images and thinking with the page in use, which no answer records.
// * Sent only on the person's own input (a key, a click, the wheel, a scroll, the pointer moving, a slider or field
//   changing; never a script's event), only while the tab is visible, and at most once per EVERY_MS per tab: the first
//   input after a quiet window is sent at once; input later in the window is sent once at the window's end, saying how
//   long ago the last input was (ago_ms). An open tab nobody uses sends nothing; polling, prefetch and redraws never
//   send.
// * Carries only the recording in the page's address (none on the recordings list, Users, and the Guide or Help outside
//   a recording) and the page kind. Nothing of what is on the page, no keys, no pointer positions.
// * A refusal (signed out, offline, the server down) is dropped silently: it never shows and never retries.
const EVERY_MS = 30000; // config.ACTIVITY_COALESCE_S is below it; config.ACTIVITY_IDLE_S (5 min) far above it
const INPUTS = ['keydown', 'pointerdown', 'pointermove', 'wheel', 'scroll', 'input', 'change'];

// the recording and page kind of an address; null for an address that is no page of the application
export function where(pathname) {
  const fixed = { '/': 'recordings', '/help': 'help', '/guide': 'guide', '/users': 'users' }[pathname];
  if (fixed) return { recording: null, page: fixed };
  const m = pathname.match(/^\/r\/([^/]+)\/(people|suggested|work|log|admin|publish|help|guide)(\/\d+)?\/?$/);
  if (!m) return null;
  let page = m[2];
  if (page === 'people' && m[3]) page = 'person';
  else if (m[3]) return null;
  if (page === 'work') page = 'suggested';
  if (page === 'publish') page = 'admin';
  return { recording: decodeURIComponent(m[1]), page };
}

let lastSent = -Infinity; // performance.now() of the last signal
let lastInput = 0;
let timer = null;

function send(agoMs = 0) {
  if (document.visibilityState !== 'visible') return;
  const here = where(location.pathname);
  if (!here) return;
  lastSent = performance.now();
  try {
    fetch('/api/presence', {
      method: 'POST', credentials: 'same-origin', keepalive: true,
      headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' },
      body: JSON.stringify({ ...here, ago_ms: Math.max(0, Math.round(agoMs)) }),
    }).catch(() => { /* never shown, never retried */ });
  } catch (_) { /* never */ }
}

function onInput(event) {
  if (!event.isTrusted || document.visibilityState !== 'visible') return;
  const now = performance.now();
  lastInput = now;
  if (now - lastSent >= EVERY_MS) { send(); return; }
  if (timer) return;
  timer = setTimeout(() => {
    timer = null;
    if (lastInput > lastSent) send(performance.now() - lastInput);
  }, EVERY_MS - (now - lastSent));
}

for (const type of INPUTS) window.addEventListener(type, onInput, { capture: true, passive: true });

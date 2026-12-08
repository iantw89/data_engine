// What the server is doing while this page waits on it, or works on this page's own change (de2/activity.py; owner,
// 2026-12-07: "a more useful status than 'Loading...', and maybe progress ... to show that things are proceeding and
// the work isn't stuck").
// One strip at the bottom, in one of two states, read from GET /api/r/{dataset}/activity (without the recording's
// lock, so it answers even when every other request waits):
// - Waiting: a request of this page to a recording has been out for SLOW_MS. Every task the server is on, with its
//   progress, how many requests wait, and plainly when nothing has moved for STILL_S seconds.
// - Still working on your change: none of the page's requests is out, but the work of an answer this page made (its
//   follow-up and re-check: edits.FollowUps, on the board under that answer from before the reply) has been going
//   for SLOW_MS. Only that work, never other background work. Its stage is left out while the follow-up card that
//   shows it (tools/followup.js, .fu-stage) is in view.
// The strip is one episode: its counter runs from when the episode began, and it goes only after GRACE_MS with
// nothing of either kind, so the gaps between requests (the change bus's re-reads, a poll queued behind the State's
// lock again) do not make it flicker.
import { t } from './i18n.js';

const SLOW_MS = 1500; // a request out this long, or an answer's work going this long, brings up the strip
const GRACE_MS = 2000; // nothing slow for this long and it goes: longer than the follow-up poll's 700 ms gap
const POLL_MS = 1000;
const STILL_S = 60;
const ANSWER_PATH = /\/edit\/(commit|undo)$/; // the writes that make an answer (their reply names it)
const outstanding = new Map(); // id -> {dataset, path, started}
const own = new Map(); // answer id -> {dataset, since}: answers this page made whose work may still run
let nextId = 1;
let timer = null;
let ticking = false;
let episode = null; // the strip is up: {started, lastBusy, mode, data, mine}
let strip = null;

function datasetOf(path) {
  const m = /^\/api\/r\/([^/]+)\//.exec(path);
  return m && !path.endsWith('/activity') ? decodeURIComponent(m[1]) : null;
}

function wake(ms) {
  if (!timer && !ticking) timer = setTimeout(tick, ms);
}

export function requestStarted(path) {
  const dataset = datasetOf(path);
  if (!dataset) return 0;
  const id = nextId++;
  outstanding.set(id, { dataset, path: path.split('?')[0], started: Date.now() });
  wake(SLOW_MS);
  return id;
}

// reply: the body of a successful write, else null. An answer's reply makes its work this page's own.
export function requestEnded(id, reply = null) {
  if (!id) return;
  const r = outstanding.get(id);
  outstanding.delete(id);
  if (episode) episode.lastBusy = Date.now(); // the grace period counts from the last request back
  if (r && reply && Number.isInteger(reply.answer) && ANSWER_PATH.test(r.path)) {
    own.set(reply.answer, { dataset: r.dataset, since: Date.now() });
    wake(POLL_MS);
  }
}

function slow(now) {
  return [...outstanding.values()].filter((r) => now - r.started >= SLOW_MS);
}

async function tick() {
  timer = null;
  ticking = true;
  try {
    await step();
  } finally {
    ticking = false;
    if (outstanding.size || own.size || episode) timer = setTimeout(tick, POLL_MS);
  }
}

async function step() {
  const before = slow(Date.now());
  const dataset = before.length ? before[0].dataset : own.size ? own.values().next().value.dataset : null;
  let data = null;
  const asked = Date.now();
  if (dataset) {
    try {
      const response = await fetch(`/api/r/${encodeURIComponent(dataset)}/activity`, { credentials: 'same-origin', headers: { Accept: 'application/json' } });
      if (response.ok) data = await response.json();
    } catch (_) { /* the strip still says how long the page has waited */ }
  }
  let mine = []; // the work of this page's answers, on the board
  if (data && Array.isArray(data.tasks)) {
    // an answer of this page with nothing on the board (asked after its reply came) has no work left
    const onBoard = new Set(data.tasks.map((x) => x.answer).filter((a) => a !== null && a !== undefined));
    for (const [a, o] of own) if (o.dataset === dataset && o.since <= asked && !onBoard.has(a)) own.delete(a);
    mine = data.tasks.filter((x) => own.has(x.answer));
  }
  const now = Date.now();
  // requests may have come back meanwhile; once the strip is up, every request out keeps it (the next re-read of a
  // series is not slow yet, but the page is still waiting)
  const waiting = episode ? [...outstanding.values()] : slow(now);
  const working = mine.some((x) => x.seconds * 1000 >= SLOW_MS) || (episode && mine.length);
  if (waiting.length || working) {
    if (!episode) {
      episode = { started: waiting.length ? Math.min(...waiting.map((r) => r.started))
        : now - 1000 * Math.max(...mine.map((x) => x.seconds)) };
    }
    // while the page's own change is being worked on, that is what the strip says, also when requests wait behind
    // it (a poll queued behind the State's lock): the title does not flip with each request
    Object.assign(episode, { lastBusy: now, mode: mine.length ? 'working' : 'waiting', data, mine, waiting: waiting.length });
    show(now);
  } else if (episode && now - episode.lastBusy >= GRACE_MS) {
    episode = null;
    hide();
  } else if (episode) {
    show(now); // within the grace period: as it was, the counter still running
  }
}

function line(task) {
  const values = { ...task.values };
  if (values.rule) values.rule = t(`activity.rule.${values.rule}`);
  let text = t(task.code, values);
  if (task.total) text += ` · ${Math.min(task.done, task.total)}/${task.total}`;
  text += ` · ${Math.round(task.seconds)} s`;
  return text;
}

function stageInView(answer) { // the follow-up card of this answer shows its stage, on screen
  const el = document.querySelector(`.follow-up[data-answer="${answer}"] .fu-stage`);
  if (!el) return false;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.bottom > 0 && r.top < window.innerHeight;
}

function show(now) {
  if (!strip) {
    strip = document.createElement('div');
    strip.id = 'activity';
    strip.setAttribute('role', 'status');
    strip.setAttribute('aria-live', 'polite');
    document.body.append(strip);
  }
  const { mode, data, mine, waiting } = episode;
  const seconds = Math.round((now - episode.started) / 1000);
  const rows = [];
  const add = (text, cls) => { const p = document.createElement('p'); p.textContent = text; if (cls) p.className = cls; rows.push(p); };
  const title = document.createElement('strong');
  title.textContent = t(mode === 'waiting' ? 'activity.waiting' : 'activity.working', { seconds });
  rows.push(title);
  if (mode === 'waiting') {
    if (data && data.open === false) add(t('activity.opening'));
    const tasks = (data && data.tasks) || [];
    for (const task of tasks) add(line(task));
    const req = data && data.requests;
    if (req && req.n > 1) add(t('activity.requests', { count: req.n, seconds: Math.round(req.oldest) }), 'muted');
    const still = tasks.length ? Math.min(...tasks.map((x) => x.still)) : 0;
    if (tasks.length && still >= STILL_S) add(t('activity.still', { seconds: Math.round(still) }), 'stuck');
    else if (data && data.open !== false && !tasks.length && seconds >= STILL_S) add(t('activity.still', { seconds }), 'stuck');
    else if (data && data.open !== false && !tasks.length) add(t('activity.idle'), 'muted');
  } else {
    for (const task of mine) if (!stageInView(task.answer)) add(line(task));
    if (waiting) { // the page waits too: what else the server is on, and how many requests wait
      for (const task of (data.tasks || []).filter((x) => !mine.includes(x))) add(line(task));
      const req = data.requests;
      if (req && req.n) add(t('activity.requests', { count: req.n, seconds: Math.round(req.oldest) }), 'muted');
    }
    const still = mine.length ? Math.min(...mine.map((x) => x.still)) : 0;
    if (mine.length && still >= STILL_S) add(t('activity.still', { seconds: Math.round(still) }), 'stuck');
  }
  strip.replaceChildren(...rows);
  strip.hidden = false;
}

function hide() {
  if (strip) strip.hidden = true;
}

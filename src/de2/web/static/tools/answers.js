// "Recent answers" (docs/REDESIGN.md 12.7, rule 5: results never cover the work): a narrow panel on the right of every
// page of a recording - the last few answers of this person on this recording, newest first, one plain sentence each
// (the result sentence the commit returned; for an answer given in another tab, what its statements said), with Undo
// beside each. Z undoes the newest one still in force, only while the panel is on the page. Before an older answer is undone the panel asks the server
// what Undo would do (GET edit/undo-preview, State.undo_preview): a row says when Undo is not possible and why, or
// what else it brings back, instead of hiding its button. The panel folds to a slim strip (on narrow screens it starts
// folded); skip / not sure are noted there too (no Undo: they state nothing).
// It never shows the follow-up of an answer ("Where do these go?"): that stays with the edit it belongs to
// (followup.js, in the tool that made it).
import { changed, ctx, fill, get, h, kbd, onAnswer, say, t, toast, undo, when } from './kit.js';
import { global } from './keys.js';

const MAX = 8;
const P = { el: null, list: [], key: '', previews: new Map(), loading: null, timer: null };
const storeKey = () => `de2.recent.${ctx.recording}.${(ctx.user && ctx.user.name) || 'local'}`;
function save() { try { sessionStorage.setItem(storeKey(), JSON.stringify(P.list.slice(0, MAX))); } catch (_) { /* storage blocked */ } }
function restore() { try { return JSON.parse(sessionStorage.getItem(storeKey()) || '[]'); } catch (_) { return []; } }
function folded() {
  try { const v = localStorage.getItem('de2.recent.folded'); if (v !== null) return v === '1'; } catch (_) { /* blocked */ }
  return window.innerWidth < 1100;
}
function setFolded(v) { try { localStorage.setItem('de2.recent.folded', v ? '1' : '0'); } catch (_) { /* blocked */ } paint(); }

// the panel of this recording (each page calls it after setContext); the list is read from the server once per recording
export async function showRecent() {
  if (!ctx.recording) return;
  if (P.key !== storeKey()) {
    P.key = storeKey();
    P.list = restore();
    P.previews.clear();
    P.loading = get('/edit/recent?limit=8', { quiet: true }).then((data) => {
      const local = new Map(P.list.filter((x) => x.answer).map((x) => [x.answer, x]));
      const notes = P.list.filter((x) => !x.answer);
      const rows = (data.answers || []).map((a) => {
        const mine = local.get(a.answer);
        return { answer: a.answer, ts: a.ts, in_force: a.in_force, sentence: mine ? mine.sentence : null, said: a.said, notes: mine ? mine.notes : [] };
      });
      P.list = [...rows, ...notes].sort((a, b) => String(b.ts).localeCompare(String(a.ts))).slice(0, MAX);
      save();
      paint();
      askPreviews();
    }).catch(() => paint());
  }
  ensure();
  paint();
}
export function hideRecent() { if (P.el) { P.el.remove(); P.el = null; } document.body.classList.remove('has-recent', 'recent-folded'); }
window.addEventListener('de2-routed', hideRecent); // a page of a recording shows it again (showRecent); the others do not

function ensure() {
  if (P.el && P.el.isConnected) return P.el;
  P.el = h('aside', { class: 'recent', 'data-scroll': 'recent', 'aria-label': t('tools.recent.title'), 'aria-live': 'polite' });
  document.body.append(P.el);
  return P.el;
}

// a note that is not an answer (skip, not sure): said in the panel, nothing to undo
export function noteRecent(sentence) {
  P.list.unshift({ answer: null, ts: new Date().toISOString(), sentence, in_force: false, notes: [] });
  P.list = P.list.slice(0, MAX);
  save();
  paint();
}

// The machine's same-time pass after an answer or undo (docs/REDESIGN.md 14) runs in the answer's follow-up job: the
// reply does not wait for it (same_time_pending). Its line ("Then the machine separated ...") is added to that answer's
// row here when it arrives (GET edit/follow-up), and the page re-reads what it shows if the machine changed something.
// The machine's re-check after an answer (de2 grouping/recheck.py) runs after that, in the same job
// (recheck_pending): its lines ("Then the machine's re-check joined ...") are added the same way when it ends.
async function sameTimeLine(id, row, shown = 0) { // shown: the job's notes the row has already
  for (let k = 0; k < 240; k += 1) {
    let d;
    try { d = await get(`/edit/follow-up?answer=${id}`, { quiet: true }); } catch (_) { return; }
    const s = d && d.same_time;
    if (!s || !s.pending) {
      const fresh = ((s && s.notes) || []).slice(shown);
      if (fresh.length) {
        shown += fresh.length;
        row.notes = [...(row.notes || []), ...fresh];
        save();
        paint();
        await changed({ sameTime: true });
      }
      if (!d.recheck_pending) return;
    }
    await new Promise((resolve) => setTimeout(resolve, k < 5 ? 700 : 2000));
  }
}

onAnswer(({ reply, undo: done }) => {
  if (reply && reply.answer) {
    P.list = P.list.filter((x) => x.answer !== reply.answer);
    P.list.unshift({ answer: reply.answer, ts: new Date().toISOString(), in_force: true, sentence: reply.result, notes: reply.notes || [] });
    P.list = P.list.slice(0, MAX);
    if (reply.same_time_pending || reply.recheck_pending) sameTimeLine(reply.answer, P.list[0], reply.same_time_shown || 0);
  }
  if (done) {
    const row = P.list.find((x) => x.answer === done.undid);
    if (row) { row.in_force = false; row.undone = done.result; row.problem = null; }
    if (row && done.same_time_pending) sameTimeLine(done.answer, row);
  }
  save();
  paint();
  askPreviews();
});

// what Undo would do for each answer still in force (one request, after the panel changed)
function askPreviews() {
  clearTimeout(P.timer);
  P.timer = setTimeout(async () => {
    const ids = P.list.filter((x) => x.answer && x.in_force).map((x) => x.answer);
    if (!ids.length) return;
    let data;
    try { data = await get(`/edit/undo-preview?answers=${ids.join(',')}`, { quiet: true }); } catch (_) { return; }
    for (const p of data.previews || []) P.previews.set(p.answer, p);
    paint();
  }, 250);
}

async function undoRow(row) {
  const pv = P.previews.get(row.answer);
  if (pv && !pv.possible) { row.problem = pv.why; paint(); return; }
  const reply = await undo(row.answer);
  if (reply && reply.error) {
    const why = reply.error.values && reply.error.values.why ? { code: `tools.undo_why.${reply.error.values.why}`, values: {} } : reply.error;
    row.problem = why;
    paint();
  }
}
// Z (and Ctrl+Z, routed as Z: keyroute.js): the newest answer still in force - ONLY where this panel is on the page,
// for the recording in view (ctx.recording, set by the router from the address), so the answer Z undoes is one the
// person can see listed. Anywhere else (Recordings, Help, Users, Admin, the Guide) it says where answers are undone,
// undoes nothing, and is not listed in the "?" sheet (its label is null there).
const panelShown = () => Boolean(ctx.recording && P.el && P.el.isConnected && P.key === storeKey());
global({ keys: ['Z'], get label() { return panelShown() ? 'help.keys.undo' : null; },
  why: () => (panelShown() ? null : t('tools.recent.undo_where')), run: () => {
  const row = P.list.find((x) => x.answer && x.in_force);
  if (!row) { toast(t('tools.nothing_to_undo')); return true; }
  undoRow(row);
  return true;
} });

function line(row, newest) {
  const pv = row.answer && row.in_force ? P.previews.get(row.answer) : null;
  const text = row.sentence ? say(row.sentence) : (row.said || []).map((s) => say(s)).join(' · ') || t('tools.done');
  const blocked = pv && !pv.possible ? pv.why : null;
  const extra = pv && pv.possible && (pv.restored || pv.machine_undone) && pv.sentence ? say(pv.sentence) : null; // consequences beyond itself
  return h('li', { class: `rc-row${row.in_force ? '' : ' undone'}`, 'data-answer': row.answer ? String(row.answer) : null },
    h('p', { class: 'rc-text' }, row.answer ? (row.in_force ? '✓ ' : '↶ ') : '· ', text,
      ...(row.notes || []).map((n) => h('span', { class: n.code.startsWith('edit.note.falloff') ? 'rc-falloff' : 'muted' }, ` ${say(n)}`))),
    h('p', { class: 'rc-meta muted small-text' }, when(row.ts),
      row.undone ? h('span', {}, ` · ${say(row.undone)}`) : null),
    row.answer && row.in_force ? h('div', { class: 'rc-acts' },
      h('button', { type: 'button', class: 'button small', disabled: Boolean(blocked), onclick: () => undoRow(row) }, t('edit.undo'), newest ? kbd('Z') : null),
      blocked ? h('span', { class: 'rc-why warn small-text' }, t('tools.recent.cannot'), ' ', say(blocked)) : null,
      extra ? h('span', { class: 'rc-why muted small-text' }, extra) : null) : null,
    row.problem ? h('p', { class: 'rc-why warn small-text', role: 'alert' }, '⚠ ', say(row.problem)) : null);
}

function paint() {
  const box = ensure();
  const isFolded = folded();
  document.body.classList.add('has-recent');
  document.body.classList.toggle('recent-folded', isFolded);
  const live = P.list.filter((x) => x.answer && x.in_force);
  const newest = live[0] || null;
  if (isFolded) {
    fill(box, h('button', { type: 'button', class: 'rc-strip', title: t('tools.recent.open'), 'aria-expanded': 'false', onclick: () => setFolded(false) },
      h('span', { class: 'rc-strip-text' }, t('tools.recent.short', { count: live.length }))),
    newest ? h('button', { type: 'button', class: 'rc-strip-undo', title: t('tools.recent.undo_newest'), onclick: () => undoRow(newest) }, '↶', kbd('Z')) : null);
    return;
  }
  fill(box,
    h('div', { class: 'rc-head' }, h('h2', {}, t('tools.recent.title')),
      h('button', { type: 'button', class: 'linkish', 'aria-expanded': 'true', onclick: () => setFolded(true) }, t('tools.recent.fold'))),
    P.list.length ? h('ol', { class: 'rc-list' }, P.list.map((row) => line(row, row === newest)))
      : h('p', { class: 'muted small-text' }, t('tools.recent.none')));
}

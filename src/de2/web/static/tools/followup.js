// "Where do these go?" - the follow-up of ONE answer, shown IN the flow of the page, under the edit it belongs to (the
// tool that committed it puts it there: the edit bar, the split session, the People page's bar), never over the work.
// The tracklets the person acted on and left without a destination ("I don't know yet": reply.follow_up) each with
// the machine's suggestion pre-selected, "thinking…" while it is computed (GET edit/follow-up); "Change" opens the
// person chooser, "Do it" commits an ordinary `belongs` of the group's tracklets (cause = the answer) whose seen
// detections are the images the card shows; "Leave unassigned" closes the line. A refusal is said in the card.
// followUp(reply) -> {el, open(): an unanswered group is left or the suggestion is still coming, answer} | null.
import { commit, count, fill, get, h, nameOf, onChanged, say, span, t, thumbImg, when } from './kit.js';
import { closeChooser, keptChooser } from './chooser.js';

const GROUP_SEEN = 1; // images of each tracklet of a group the card shows (and the request names as seen)
const CHOICE_SEEN = 2; // images of the chosen person the card shows

export function followUp(reply) {
  if (!reply || !reply.answer || (!reply.follow_up_pending && !(reply.follow_up || []).length)) return null;
  const F = { answer: reply.answer, groups: (reply.follow_up || []).map((g) => ({ ...g, choice: null, open: false })),
    pending: Boolean(reply.follow_up_pending), el: h('section', { class: 'follow-up', 'aria-live': 'polite', 'data-answer': String(reply.answer) }), gone: false };
  F.open = () => !F.gone && (F.pending || F.groups.some((g) => !g.auto && !g.done));
  const off = onChanged((info) => { if (info && info.undo && info.undo.undid === F.answer) { F.gone = true; F.el.remove(); off(); } });
  async function poll() {
    let data;
    try { data = await get(`/edit/follow-up?answer=${F.answer}`, { quiet: true }); } catch (_) { F.pending = false; paint(); return; }
    if (F.gone) return;
    F.stage = data.stage || null;
    if (data.pending) { paint(); setTimeout(poll, 700); return; }
    if (F.pending) {
      F.pending = false;
      F.groups = (data.groups || []).map((g) => ({ ...g, choice: null, open: false }));
    } else { // the re-check after the answer placed a group nobody has answered yet (de2 edits.FollowUps._recheck)
      for (const fresh of data.groups || []) {
        const g = F.groups.find((x) => x.group === fresh.group);
        if (g && fresh.auto && !g.auto && !g.done && !g.busy && !g.choice && !g.open) Object.assign(g, fresh);
      }
    }
    paint();
    if (data.recheck_pending && F.open()) setTimeout(poll, 1500);
  }
  function stageLine() { // what the follow-up job is on, and for how long (instead of a bare "thinking...")
    const s = F.stage;
    if (!s) return t('tools.thinking');
    const values = { ...s.values };
    if (values.rule) values.rule = t(`activity.rule.${values.rule}`);
    return `${t(s.code, values)}${s.total ? ` · ${Math.min(s.done, s.total)}/${s.total}` : ''} · ${Math.round(s.seconds)} s`;
  }
  function paint() {
    if (F.gone) return;
    const left = F.groups.filter((g) => !g.auto && !g.done);
    fill(F.el,
      h('h3', {}, t('tools.where_go', { count: Math.max(1, F.groups.length) }), ' ',
        h('span', { class: 'muted small-text' }, t('tools.fu.of', { sentence: say(reply.result) }))),
      F.pending && !F.groups.length ? h('p', { class: 'muted fu-stage' }, stageLine()) : null, // (activity.js: in view, the strip leaves the stage to it)
      F.groups.map((g) => groupLine(g)),
      left.length ? h('p', { class: 'muted small-text' }, t('tools.unanswered_stay')) : null);
    if (!F.open()) setTimeout(() => { if (!F.open() && F.el.isConnected) F.el.classList.add('closed'); }, 0);
  }
  function groupLine(g) {
    const thumbs = (g.tracklets || []).flatMap((x) => (x.thumbs || []).slice(0, GROUP_SEEN));
    const cams = [...new Set((g.tracklets || []).map((x) => x.camera))];
    const head = h('div', { class: 'fu-group-head' },
      h('span', { class: 'fu-thumbs' }, thumbs.map((d) => thumbImg(d))),
      h('span', {}, h('strong', {}, count('tracklets', (g.tracklets || []).length)), ' ', h('span', { class: 'muted' }, `${cams.join(', ')} · ${span(g.t0, g.t1)}`)));
    if (g.auto) return h('div', { class: 'fu-group done' }, head, h('span', {}, '→ ', nameOf(g.suggestion), ' ', h('small', { class: 'muted' }, t('tools.machine_attached'))));
    if (g.done) return h('div', { class: 'fu-group done' }, head, h('span', {}, g.done));
    if (g.pending) return h('div', { class: 'fu-group' }, head, h('span', { class: 'muted' }, stageLine()));
    const choice = g.choice || (g.suggestion ? { ...g.suggestion, suggested: true } : null);
    const body = h('div', { class: 'fu-group-choice' },
      choice ? h('span', {}, '→ ', h('span', { class: 'fu-thumbs' }, (choice.thumbs || []).slice(0, CHOICE_SEEN).map((d) => thumbImg(d, 'tiny'))), ' ', h('strong', {}, choice.kind === 'new' ? t('tools.ch.new') : nameOf(choice)),
        choice.suggested ? h('small', { class: 'muted' }, ` · ${t('tools.suggested')} · ${say(g.why)}`) : null) : h('span', { class: 'muted' }, say(g.why) || t('tools.no_suggestion')),
      g.refused ? h('span', { class: 'error-line', role: 'alert' }, '⚠ ', g.refused) : null,
      choice && !g.refused && !g.busy ? h('button', { type: 'button', class: 'button small primary', onclick: () => place(g, choice) }, t('tools.do_it')) : null,
      h('button', { type: 'button', class: 'linkish', onclick: () => { if (g.open) closeChooser(g); g.open = !g.open; paint(); } }, g.open ? t('tools.cancel') : t('tools.change')),
      h('button', { type: 'button', class: 'linkish', onclick: () => { closeChooser(g); g.done = t('tools.left_unassigned'); paint(); } }, t('tools.leave_unassigned')));
    const ch = g.open ? keptChooser(g, 'where', { title: t('tools.where_group'), compact: true,
      about: { tracklets: (g.tracklets || []).map((x) => x.id), t0: g.t0, t1: g.t1, exclude: [g.group] },
      onPick: (c) => {
        g.open = false;
        if (c.kind === 'unknown') { g.done = t('tools.left_unassigned'); paint(); return; }
        g.choice = c;
        g.refused = null;
        paint();
      },
      onCancel: () => { g.open = false; paint(); } }) : null;
    return h('div', { class: 'fu-group' }, head, body, ch);
  }
  async function place(g, choice) {
    const other = choice.kind === 'new' ? { identity: null, tracklets: null, seen: [], new: true }
      : { identity: choice.identity, tracklets: null, seen: (choice.thumbs || []).slice(0, CHOICE_SEEN) };
    const body = { level: 'tracklet', action: 'belongs', targets: g.tracklets.map((x) => x.id),
      seen: Object.fromEntries(g.tracklets.map((x) => [x.id, (x.thumbs || []).slice(0, GROUP_SEEN)])), identity: g.group, rest: [],
      other, cause: F.answer };
    g.busy = true;
    paint();
    const got = await commit(body);
    g.busy = false;
    if (got && got.answer) g.done = say(got.result);
    else if (got && got.refused) g.refused = refusal(got.refused);
    else if (got && got.error) g.refused = t(got.error.code, got.error.values);
    else g.done = say(got && got.result) || t('tools.done'); // applied, nothing changed (noop)
    paint();
  }
  paint();
  if (F.pending) poll();
  return F;
}

// why the server did not apply a card's answer, in words: what stands against it (an earlier answer, a chain of
// answers, what the cameras measured); the full choice is made in the person tool, not in the card
function refusal(pv) {
  const items = (pv.against || []).map((a) => (a.kind === 'geometry' && a.sentence ? say(a.sentence)
    : a.kind === 'statement' ? t('tools.refused.statement', { author: a.author || '', when: when(a.ts) })
      : a.kind === 'chain' ? t('tools.refused.chain') : '')).filter(Boolean);
  return [t(pv.needs_choice ? 'edit.needs_choice' : 'edit.needs_accept'), ...new Set(items), t('tools.refused.open')].join(' ');
}

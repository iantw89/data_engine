// Person: the identity tool + the tracklet viewer + the edit bar (docs/REDESIGN.md 12.5), composed of the shared tools
// in ../tools/ (no page keeps its own idea of state: after every commit or undo the person is read again from the
// server - GET edit/person/{id} - and every part re-renders from it). "What is left for this person" (GET done) is
// loaded after the page, with what was set aside ("not sure", skipped: GET prompt/aside, tools/aside.js) under the check
// each item keeps open. Keys: the one key map of the tools (keys.js; the "?" sheet is drawn from it) - this page adds
// none of its own.
import { api, recordingPath } from '../api.js';
import { count, ctx, fill, get, h, loadCatalogue, nameOf, onChanged, say, setContext, t, timings } from '../tools/kit.js';
import { host, viewerWithBar } from '../tools/someone.js';
import { identityTool } from '../tools/identity.js';
import { showRecent } from '../tools/answers.js';
import { asideEntries } from '../tools/aside.js';
import { recall } from '../prefetch.js';
import { personUrl } from '../tools/linkhints.js';

let detach = null; // the previous Person page's listeners

export async function render(main, context) {
  if (detach) detach();
  const id = Number(context.params[1]);
  const started = performance.now();
  setContext({ recording: context.recording, admin: context.dev || (context.user && context.user.role === 'admin'), user: context.user, prompt: null });
  const root = h('div', { class: 'tools person-page' }, h('p', { class: 'muted' }, t('app.loading')));
  main.append(root);
  let data;
  let people;
  try {
    [data, people] = await Promise.all([
      // read ahead of time while the pointer rested on the link that led here (tools/linkhints.js), else now
      recall(personUrl(context.recording, id)) || api(recordingPath(context.recording, `/edit/person/${id}?per=6`), { quiet: true }),
      get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null),
      loadCatalogue(),
    ]);
  } catch (err) {
    fill(root, h('h1', {}, t('identity.person', { n: String(id) })), h('p', {}, t('person.gone')),
      h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))));
    return;
  }
  setContext({ hz: data.hz || 10, seconds: (people && people.timeline && people.timeline.seconds) || Math.ceil((data.person.t1 + 10) / (data.hz || 10)) });
  showRecent();
  document.title = `${nameOf(data.person)} - ${context.recording}`;

  // the same viewer + edit bar as every host (someone.js); this page re-reads the person itself after any change
  const V = viewerWithBar(data, { compact: false, lookFirst: true, reserved: 12, onCommitted: () => {}, extraRest: () => T.reps });
  const bar = V.bar;
  const T = identityTool(V, {
    onMerged: async (reply, target) => {
      // the person may now live on under the other number (the larger keeps its number)
      try { await api(recordingPath(context.recording, `/edit/person/${id}?per=1`), { quiet: true }); } catch (_) {
        const other = target && target.identity;
        if (other) context.navigate(`/r/${encodeURIComponent(context.recording)}/people/${other}`, { replace: true });
      }
    },
  });

  // What is left for this person (de2.done): loaded after the page, never blocking it.
  const leftBox = h('section', { class: 'left-box' }, h('h2', {}, t('done.left.title')), h('p', { class: 'muted' }, t('done.checking')));
  let leftCall = 0;
  let leftRetry = null;
  async function loadLeft(tries = 0) {
    const call = ++leftCall;
    clearTimeout(leftRetry);
    const person = V.person.id;
    const [doneReply, openReply, asideReply] = await Promise.all([
      api(recordingPath(context.recording, `/done?identity=${person}`), { quiet: true }).catch(() => null),
      api(recordingPath(context.recording, `/prompt/open?identity=${person}`), { quiet: true }).catch(() => null),
      api(recordingPath(context.recording, `/prompt/aside?identity=${person}`), { quiet: true }).catch(() => null),
    ]);
    if (call !== leftCall || !root.isConnected) return;
    const left = doneReply && doneReply.identity;
    if (!left) {
      fill(leftBox, h('h2', {}, t('done.left.title')), h('p', { class: 'muted' }, t('done.unavailable')));
      return;
    }
    const asks = (openReply && openReply.prompts) || [];
    const later = left.pending || (openReply && openReply.ready === false);
    if (later && tries < 60) leftRetry = setTimeout(() => { if (call === leftCall && root.isConnected) loadLeft(tries + 1); }, tries < 5 ? 2000 : 5000);
    // a person run starting at this question (Work then goes through the person's other open questions, and back here)
    const askItem = (q) => h('li', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/work?person=${person}&prompt=${encodeURIComponent(q.id)}` }, say(q.sentence)),
      q.reason && q.kind === 'compare' ? h('span', { class: 'muted small-text' }, ' ', t(`tools.work.suspect.${q.reason}`)) : null);
    // "is this one person?" from ONE source, in the unit of the decision (docs/REDESIGN.md 14, R7): the open prompts
    // about two people one camera shows at once - the comparison after a machine separation, the measured pair an
    // answer holds (or three people at once) - are the Pure item's entries; the other open prompts stay above
    const pureAsks = asks.filter((q) => q.reason === 'same_time');
    const otherAsks = asks.filter((q) => q.reason !== 'same_time');
    const c = left.checks;
    const item = (ok, title, kids) => h('li', { class: `check ${ok ? 'ok' : 'open'}` }, h('strong', {}, ok ? '✓ ' : '• ', title), kids && kids.length ? h('ul', { class: 'plain' }, kids) : null);
    // a tracklet that may change person: its split session here (the one entry path of the edit bar)
    const qlink = (q) => h('li', {}, h('button', { type: 'button', class: 'linkish', onclick: () => bar.openSession(q.tracklet, {}) }, t('done.question.cut')));
    // set aside ("not sure", skipped), each under the check it keeps open; a manager may say a pair nobody can tell
    const manager = Boolean(context.dev || (context.user && ['admin', 'manager'].includes(context.user.role)));
    const aside = asideEntries(asideReply, { person, recording: context.recording, manager, onChanged: () => loadLeft() });
    const asideHead = (list) => (list.length ? [h('li', { class: 'aside-head muted small-text' }, t('aside.title'))] : []);
    // the split sessions those questions open: their strips made ahead of time (prefetch.js)
    V.hintStrips([...c.complete.questions, ...c.pure.questions].map((q) => q.tracklet).slice(0, 4), 'left');
    fill(leftBox,
      h('h2', {}, t('done.left.title'), ' ', h('span', { class: `badge status-${left.status}` }, t(`done.status.${left.status}`))),
      later ? h('p', { class: 'muted small-text left-pending' }, t('done.pending')) : null,
      h('ul', { class: 'plain checks' },
        otherAsks.length ? item(false, t('done.check.asked', { count: otherAsks.length }), otherAsks.slice(0, 8).map(askItem)) : null,
        aside.asked.length ? item(false, t('aside.check_asked'), aside.asked) : null,
        item(c.complete.ok, t('done.check.complete'), [
          ...c.complete.likeliest.map((x) => h('li', {}, t('done.likely', { name: t('identity.person', { n: String(x.identity) }), count: x.n_clear }), ' ',
            x.left_unsure ? h('span', { class: 'aside-tag' }, t('aside.tag')) : null, ' ',
            h('a', { href: `/r/${encodeURIComponent(context.recording)}/people/${x.identity}` }, t('tools.open')))),
          ...c.complete.questions.map(qlink), ...asideHead(aside.complete), ...aside.complete, ...aside.cantTell]),
        item(c.pure.ok && !pureAsks.length && !aside.pure.length, t('done.check.pure'), [...c.pure.questions.map(qlink), ...pureAsks.map(askItem),
          // measured overlaps no open prompt is about yet (the rule is separating them, or they wait on the answer asked)
          c.pure.suspicions.length && !pureAsks.length ? h('li', { class: 'muted' }, t('done.pure_measured', { count: c.pure.suspicions.length })) : null,
          ...asideHead(aside.pure), ...aside.pure].filter(Boolean)),
        aside.notes.length ? item(false, t('aside.check_notes'), aside.notes) : null,
        item(c.covered.ok, t('done.check.covered'), c.covered.gaps.map((g) => h('li', {},
          h('button', { type: 'button', class: 'button small', onclick: () => T.openGap({ t0: Math.round(g.from_s * ctx.hz), t1: Math.round(g.to_s * ctx.hz) }) },
            t('tools.gap.show', { from: fmt(g.from_s), to: fmt(g.to_s) }))))),
        item(c.whole.ok, t('done.check.whole'), c.whole.ok || c.whole.first_s === null ? [] : [h('li', { class: 'muted' },
          t('done.seen', { from: fmt(c.whole.first_s), to: fmt(c.whole.last_s), length: fmt(c.whole.recording_s) }))])));
  }
  const fmt = (s) => { const x = Math.floor(s); return `${Math.floor(x / 60)}:${String(x % 60).padStart(2, '0')}`; };

  fill(root,
    h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))),
    T.el, leftBox, V.el);

  // after every commit or undo: the person read again; every part re-renders from the server's answer
  const off = onChanged(async () => {
    let next;
    try { next = await api(recordingPath(context.recording, `/edit/person/${V.person.id}?per=6`), { quiet: true }); } catch (_) {
      fill(root, h('h1', {}, nameOf(V.person)), h('p', {}, t('tools.person_gone')),
        h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))));
      return;
    }
    V.setData(next);
    T.refresh();
    loadLeft();
  });

  // "Someone else" on any image of this person opens the tracklet tool here (someone.js: one mechanism for every page)
  host(root, { identity: () => V.person.id, viewer: () => V });
  detach = () => { off(); clearTimeout(leftRetry); detach = null; };
  loadLeft();
  window.__de2 = { V, T, bar, timings, firstPaintMs: Math.round(performance.now() - started) };
  requestAnimationFrame(() => { window.__de2.paintedMs = Math.round(performance.now() - started); window.__de2.crops = document.querySelectorAll('de-crop').length + document.querySelectorAll('img.thumb-img').length; });
}

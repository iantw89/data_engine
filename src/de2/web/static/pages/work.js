// Suggested ("Suggested" / "Sugerencias" on screen, /r/<recording>/suggested; the module keeps its name): the prompts
// (docs/REDESIGN.md 12.4 / 12.7). A prompt is ONE sentence + the same tool as the Person page,
// focused on the objects in question + its own "nothing (more) wrong here" answer + Not sure / Skip.
// RULE 1: a prompt ends when its question is SETTLED in the stored state, never because something was committed.
// After ANY commit or undo made while a prompt is open (from any tool, key or popup of the page: kit.commit carries the
// prompt as the answer's context) the page asks the server about THAT prompt (GET prompt/status): settled -> the next
// prompt (after the follow-up of the last answer, "Where do these go?", when one is still open); not settled -> the
// same prompt stays, refreshed in place from the state (its open part only; scroll, selection, folds and an open
// split session kept). An undo that re-opens a prompt brings it back.
// Kinds: compare (Same / Not the same / Not sure per card; "None of the others is <name>"), change (the split session
// on the tracklet, zoomed at the suggested place; "One person all the way"), person ("Yes, a person" / "Not a
// person"), purity (the person view with the suspect tracklets pre-selected; "They are all <name>" / Not this person),
// looks ("Did <name> change clothes?": each look's images and time; Y Yes / X No for all of them; a look that is
// someone else: its tracklets selected and Not this person opened),
// one detection (?det=<id>, for testing). A prompt by id: ?prompt=<id> (GET prompt/show).
// Set-aside questions (de2/aside.py): a prompt that came back says why (`returned`), and one this user said "not sure"
// to or skipped before says when (`set_aside`). A REVIEW RUN (?aside=1, of one person with &person=N) goes through what this
// user set aside, as GET prompt/aside lists it (back first, then the most at stake): each is shown with review=1 and
// its status asked with `since` = the server's time it was shown, so only what is set aside DURING the review closes
// it ("Still not sure" / Skip move on); it ends, said in a line, when nothing of it is left.
// The NEXT prompt (`upcoming`, sent with every prompt) is prepared while the person answers this one: its images, at
// the sizes it will show them, and its person's first view are hinted to the server (prefetch.js), so it appears at once.
import { hint } from '../prefetch.js';
import {
  clock, commit, count, ctx, describe, failureBox, fill, get, guardLeave, h, kbd, keepPlace, loadCatalogue, looksRows, nameOf, onChanged, post, preview, report, say, setContext, span, t, timings, toast, when,
} from '../tools/kit.js';
import { actOnImage, imageCell } from '../tools/detection.js';
import { firstImages, trackClass } from '../tools/viewer.js';
import { host, viewerWithBar } from '../tools/someone.js';
import { againstView, asked, enterBinding, enterOf, previewButtons, takeOutButtons } from '../tools/preview.js';
import { helpSheet, layer } from '../tools/keys.js';
import { noteRecent, showRecent } from '../tools/answers.js';
import { sessionFor } from '../tools/registry.js';
import { modal } from '../popup.js';
import { asideLink } from '../tools/aside.js';

const GUIDE_KEY = 'de2.work.guide.v2';
let detach = null;

// a prompt's subject: the server's `subject` (questions: every open prompt carries one); a server from before it
// existed (not restarted yet) sends none - then the prompt's targets, as before
function subjectOf(p) {
  if (!p) return { identity: null, tracklets: [], candidates: [], at: null };
  if (p.subject) return p.subject;
  const tg = p.targets || {};
  return { identity: tg.identity ?? null, tracklets: tg.tracklets || [], candidates: (tg.candidates || []).map((c) => c.identity),
    at: p.focus && p.focus.at ? p.focus.at.det : null };
}

export async function render(main, context) {
  if (detach) detach();
  const root = h('div', { class: 'tools work-page' }, h('p', { class: 'muted' }, t('app.loading')));
  main.append(root);
  const params = new URLSearchParams(location.search);
  const W = { prompt: null, upcoming: null, progress: null, view: null, settled: null, timer: null, wanted: params.get('prompt'), det: params.get('det'), seq: 0 };
  // a person run ("N open questions" on People / a Person page: /suggested?person=ID): this person's open questions one after
  // another, then back to the person's page. It lives in the address: any other way into Work (its tab, a link without
  // ?person) is the usual queue. `left`: the person's open questions as last counted; `aside`: skipped / not sure in this
  // run (the server sets them aside for this user, so the run moves past them). Ends, said in a line, when the person's
  // number no longer exists (an answer changed it): person numbers are not followed through edits.
  const runId = /^\d+$/.test(params.get('person') || '') ? Number(params.get('person')) : null;
  // a review run of what this user set aside (?aside=1; &person=N: only that person's): see the top of this file
  const A = params.get('aside') === '1' ? { person: runId, name: runId === null ? null : t('identity.person', { n: String(runId) }), since: null, key: null, done: new Set(), left: null } : null;
  const R = runId === null || A ? null : { id: runId, name: t('identity.person', { n: String(runId) }), left: null, aside: 0 };
  const runPath = () => (A ? `${location.pathname}?aside=1${A.person !== null ? `&person=${A.person}` : ''}` : R ? `${location.pathname}?person=${R.id}` : location.pathname);
  const head = h('div', { class: 'work-top' });
  const banner = h('div', { class: 'work-banner', 'aria-live': 'polite' });
  const body = h('div', { class: 'prompt' });
  try {
    const [people] = await Promise.all([get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null), loadCatalogue()]);
    setContext({ hz: (people && people.timeline && people.timeline.hz) || 10, seconds: (people && people.timeline && people.timeline.seconds) || 600 });
  } catch (_) { /* the prompt still loads */ }
  fill(root, head, banner, body);
  showRecent();

  const personData = (id) => get(`/edit/person/${id}?per=6`, { quiet: true });

  // ---------------------------------------------------------------- loading prompts
  // `after`: {saved: true} when this load follows an answer that was saved (a failure to show the next prompt then says
  // so: the answer is safe, only the page failed)
  async function load(reply = null, after = {}) {
    clearTimeout(W.timer);
    // in a person run a reply's next prompt (skip / not sure answer with the queue's next) is not this person's
    if (R && reply) { if (reply.progress) W.progress = reply.progress; reply = null; }
    let data = reply;
    try {
      if (!data && W.det) data = { ready: true, prompt: { kind: 'detection', id: `detection:${W.det}`, det: Number(W.det) }, progress: null };
      else if (A) {
        data = await asideNext(W.wanted);
        if (!data) return; // nothing of it left (said, and back where the review started)
      } else if (!data && W.wanted) {
        const got = await get(`/prompt/show?id=${encodeURIComponent(W.wanted)}`, { quiet: true });
        data = { ready: true, prompt: got.prompt, progress: null };
        if (R) await runCount();
      } else if (!data && R) {
        data = await runNext();
        if (!data) return; // the run ended (back to the person's page, or the usual queue with a line saying why)
      } else if (!data) data = await get('/prompt/next', { quiet: true });
    } catch (err) {
      const asked = Boolean(W.wanted);
      W.wanted = null;
      // in a person run: a question asked for by id that is gone gives way to the person's next; the person's list
      // failing is said (never the queue's next under the run's line)
      if (R && asked) { await load(null, after); return; }
      if (R || A) { drawHead(); fill(body, failureBox(err, { saved: after.saved || W.justSaved ? true : null })); return; }
      // (a prompt asked for by id may be gone: the next one instead; when that fails too, it is said - never an
      // endless "getting ready")
      try { data = await get('/prompt/next', { quiet: true }); } catch (err2) {
        drawHead();
        fill(body, failureBox(err2, { saved: after.saved || W.justSaved ? true : null }));
        return;
      }
    }
    if (A || R || W.wanted || W.det) try { history.replaceState(null, '', runPath()); } catch (_) { /* ignore */ }
    W.wanted = null;
    W.det = null;
    if (!data.ready) {
      drawHead(data.status);
      fill(body, h('p', { class: 'muted getting-ready' }, t('tools.work.getting_ready', { stage: t(`tools.work.stage.${(data.status && data.status.stage) || 'waiting'}`) }),
        data.status && data.status.total ? ` (${data.status.done}/${data.status.total})` : ''));
      W.timer = setTimeout(() => load(), 2000);
      return;
    }
    await show(data.prompt, data, after);
  }
  // ---------------------------------------------------------------- a review run of what was set aside
  // the next item of the review as a load's data (`wanted`: the prompt id the run was opened at), or null when it ended
  async function asideNext(wanted = null) {
    const got = await get(`/prompt/aside${A.person !== null ? `?identity=${A.person}` : ''}`, { quiet: true });
    if (A.person !== null && got.items.length) {
      const k = got.items[0].identities.indexOf(A.person);
      if (k >= 0 && got.items[0].names) A.name = got.items[0].names[k];
    }
    const mine = (got.items || []).filter((x) => x.mine && x.open && !A.done.has(x.key));
    A.left = mine.length;
    const item = (wanted && mine.find((x) => x.open === wanted)) || mine[0];
    if (!item) { asideEnd(); return null; }
    A.key = item.key;
    let shown;
    try { shown = await get(`/prompt/show?id=${encodeURIComponent(item.open)}&review=1`, { quiet: true }); } catch (_) {
      A.done.add(item.key); // it no longer fits (an answer changed it meanwhile): the next
      return asideNext();
    }
    A.since = shown.now;
    return { ready: true, prompt: shown.prompt, progress: null };
  }
  function asideEnd() {
    toast(t('aside.review_done'));
    const back = A.person !== null ? `/r/${encodeURIComponent(context.recording)}/people/${A.person}` : `/r/${encodeURIComponent(context.recording)}/suggested`;
    context.navigate(back, { replace: A.person === null });
  }
  // the item shown is done with in this review (answered, still not sure, skipped): the next
  function asideMoveOn() { if (A && A.key) A.done.add(A.key); }

  // ---------------------------------------------------------------- a person run
  // the person's open questions now (null while the questions are still being prepared); the name with its label
  async function runList() {
    const [got, brief] = await Promise.all([get(`/prompt/open?identity=${R.id}`, { quiet: true }),
      get(`/edit/thumbs?identities=${R.id}&k=1`, { quiet: true }).catch(() => null)]);
    const b = brief && brief.people && brief.people[String(R.id)];
    if (b) R.name = nameOf({ identity: R.id, label: b.label });
    if (got.ready === false) return null;
    R.left = (got.prompts || []).length;
    return got.prompts || [];
  }
  async function runCount() { try { await runList(); } catch (_) { /* the count shows later */ } }
  // the person's next open question as a load's data, or null when the run ended
  async function runNext() {
    const list = await runList();
    if (list === null) return { ready: false, status: null };
    if (list.length) {
      const got = await get(`/prompt/show?id=${encodeURIComponent(list[0].id)}`, { quiet: true });
      return { ready: true, prompt: got.prompt, progress: null };
    }
    await runEnd();
    return null;
  }
  // nothing left about the person: back to the person's page, saying so; when the person's number is gone (an answer
  // changed it) the run ends here, said, and Work goes on with the usual queue
  async function runEnd() {
    const { id, name, aside } = R;
    let exists = true;
    try { await personData(id); } catch (_) { exists = false; }
    if (exists && aside) { // what was set aside in this run: offered for a second look before going back
      W.prompt = null;
      drawHead();
      fill(body, h('div', { class: 'run-end' }, h('h1', { class: 'question-text' }, t('tools.work.run_done_aside', { name, count: aside })),
        h('p', { class: 'run-end-acts' },
          h('a', { class: 'button primary', href: `/r/${encodeURIComponent(context.recording)}/suggested?person=${id}&aside=1` }, t('aside.look_again_n', { count: aside })),
          ' ', h('a', { class: 'button', href: `/r/${encodeURIComponent(context.recording)}/people/${id}` }, t('tools.work.run_back', { name })))));
      return;
    }
    if (exists) {
      toast(t('tools.work.run_done', { name }));
      context.navigate(`/r/${encodeURIComponent(context.recording)}/people/${id}`);
      return;
    }
    context.navigate(`/r/${encodeURIComponent(context.recording)}/suggested`, { replace: true });
    toast(t('tools.work.run_gone', { name }));
  }
  function runLine() {
    if (A) {
      return h('span', { class: 'run-line' }, h('strong', {}, A.person !== null ? t('aside.review_line_person', { name: A.name, count: A.left ?? 0 }) : t('aside.review_line', { count: A.left ?? 0 })),
        ' · ', h('a', { href: A.person !== null ? `/r/${encodeURIComponent(context.recording)}/people/${A.person}` : `/r/${encodeURIComponent(context.recording)}/suggested` },
          A.person !== null ? t('tools.work.run_back', { name: A.name }) : t('aside.review_stop')));
    }
    if (!R) return null;
    return h('span', { class: 'run-line' }, h('strong', {}, R.left === null ? t('tools.work.run_line_n', { name: R.name }) : t('tools.work.run_line', { name: R.name, count: R.left })),
      ' · ', h('a', { href: `/r/${encodeURIComponent(context.recording)}/people/${R.id}` }, t('tools.work.run_back', { name: R.name })));
  }

  async function show(p, data = {}, after = {}) {
    W.seq += 1;
    W.prompt = p || null;
    ctx.prompt = p && p.kind !== 'detection' ? { id: p.id, kind: p.kind } : null;
    W.view = null;
    W.settled = null;
    W.open = null;
    fill(banner);
    W.upcoming = data.upcoming || null;
    if (data.progress) W.progress = data.progress;
    drawHead();
    const started = performance.now();
    window.scrollTo(0, 0);
    await draw(after);
    timings.push({ what: `prompt ${p ? p.kind : 'none'}`, ms: Math.round(performance.now() - started) });
    preload(W.upcoming);
  }
  // the next prompt's images, made on the server while this one is answered, at the sizes that prompt shows them: a
  // detection's big image and its neighbours (detectionPrompt), the seen images (a change prompt's strip: thumb; a
  // compare card's: small), and the first view of the person it is about (the viewer's filmstrips)
  async function preload(p) {
    if (!p) return;
    const out = [];
    try {
      if (p.kind === 'detection') {
        out.push({ det: p.det, role: 'main' });
        const step = await get(`/edit/step?det=${p.det}&by=0`, { quiet: true });
        const strip = await get(`/edit/strip?tracklet=${step.tracklet}&lo=${Math.max(0, step.i - 4)}&hi=${Math.min(step.n - 1, step.i + 4)}&n=9`, { quiet: true });
        out.push(...strip.dets.map((d) => ({ det: d.det, role: 'small' })));
      } else if (p.targets) {
        out.push(...(p.targets.seen || []).map((d) => ({ det: d.det, role: p.kind === 'change' ? 'thumb' : 'small' })));
        out.push(...(p.targets.candidates || []).flatMap((c) => c.seen.slice(0, 4).map((d) => ({ det: d.det, role: 'small' }))));
        hint(ctx.recording, 'next', out); // what is known now, before the person is read
        const id = subjectOf(p).identity;
        if (p.kind === 'compare') { // the cards' summary images (comparePrompt: GET edit/thumbs, the server's cache)
          const ids = [p.targets.identity, ...p.targets.candidates.map((c) => c.identity)];
          const briefs = await get(`/edit/thumbs?identities=${ids.join(',')}&k=5`, { quiet: true });
          for (const b of Object.values(briefs.people || {})) {
            out.push(...(b.looks && b.looks.length > 1 ? b.looks.flatMap((lk) => (lk.thumbs || []).slice(0, 2)) : (b.thumbs || []).slice(0, 5)).map((det) => ({ det, role: 'small' })));
          }
        } else if (id !== null && id !== undefined) {
          out.push(...firstImages(await personData(id)));
          get(`/edit/agreement?identity=${id}`, { quiet: true }).catch(() => {}); // its "Look at these first" (server cache)
        }
      }
    } catch (_) { /* a hint only: what was gathered is still sent */ }
    if (W.upcoming === p) hint(ctx.recording, 'next', out);
  }
  function drawHead() {
    const pr = W.progress;
    fill(head, runLine(),
      h('span', { class: 'muted small-text' }, pr ? t('tools.work.progress', { people: pr.people ?? 0 }) : ''),
      A ? null : asideLink(pr && pr.aside_mine, context.recording),
      h('span', { class: 'work-buttons' },
        h('button', { type: 'button', class: 'linkish', onclick: guide }, t('tools.work.how')),
        h('button', { type: 'button', class: 'linkish', onclick: () => helpSheet() }, t('help.keys.title'), kbd('?'))));
  }
  async function draw(after = {}) {
    const p = W.prompt;
    if (!p) {
      const pr = W.progress;
      fill(body, h('h1', { class: 'question-text' }, t('tools.work.nothing_left')),
        pr ? h('p', {}, t('tools.work.progress', { people: pr.people ?? 0 })) : null,
        h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('tools.work.to_people'))));
      return;
    }
    fill(body, h('p', { class: 'muted' }, t('app.loading')));
    const seq = W.seq;
    try {
      const make = { compare: comparePrompt, change: changePrompt, person: personPrompt, purity: purityPrompt, looks: looksPrompt, detection: detectionPrompt }[p.kind];
      const view = await make(p);
      if (seq !== W.seq) return;
      W.view = view;
    } catch (err) {
      if (seq !== W.seq) return;
      // truthful: a refusal says the server's sentence, an unreachable server says so, this page's own failure says the
      // PAGE failed (reported to the server's error log) - and whether the answer just given was saved
      report(err, `work.draw ${p.kind}`);
      fill(body, failureBox(err, { saved: after.saved || W.justSaved ? true : null }), bottom());
    }
  }

  // ---------------------------------------------------------------- rule 1: is the prompt settled?
  // RULE (12.7, B): an open prompt always shows what it asks. Its subject (the tracklet holding the suspected point, the
  // suspects still open, the candidates still undecided) is the server's - `prompt.subject`, formed from the state after
  // every commit - never the selection or a split session, which a commit clears. After a commit that leaves the prompt
  // open the page re-presents it: the subject highlighted and in view, the sentence as the server says it now, one line
  // with what was just saved and what is still open (`prompt.remains`), and the answer bar saying what it is about.
  let checking = null;
  async function check(info = null) {
    const p = W.prompt;
    if (!p || p.kind === 'detection' || W.settled) return;
    const reply = info && info.reply;
    const seq = W.seq;
    // the people the page shows: a compare's cards, a purity prompt's person (it stays about that person)
    const people = p.kind === 'compare' ? [p.targets.identity, ...p.targets.candidates.map((c) => c.identity)].join(',')
      : p.kind === 'purity' || p.kind === 'looks' ? String(subjectOf(p).identity) : '';
    let got;
    const since = A && A.since ? `&since=${encodeURIComponent(A.since)}` : '';
    try { got = await get(`/prompt/status?id=${encodeURIComponent(p.id)}${people ? `&people=${people}` : ''}${since}`, { quiet: true }); } catch (_) { return; }
    if (seq !== W.seq) return;
    if (got.settled) { settled(got.why, reply); return; }
    W.prompt = got.prompt;
    ctx.prompt = { id: got.prompt.id, kind: got.prompt.kind };
    if (W.view && W.view.refresh) await keepPlace(() => W.view.refresh(got.prompt));
    if (seq !== W.seq) return;
    const done = reply && reply.result ? say(reply.result) : info && info.undo && info.undo.result ? say(info.undo.result) : '';
    W.open = { done, what: say(got.prompt.remains || got.prompt.sentence) };
    // in the answer bar (sticky at the bottom, right above the buttons it explains) and, while the subject is
    // selected, at the top of its edit bar too (openLine)
    fill(body.querySelector('.answer-open') || banner, openLine());
    if (W.view && W.view.subject) W.view.subject();
    redrawQuestion();
  }
  function openLine() {
    if (!W.open) return null;
    return h('div', { class: 'open-line', role: 'status' }, W.open.done ? h('span', {}, t('tools.work.just_done', { done: W.open.done })) : null,
      h('span', { class: 'still' }, t('tools.work.still_open', { what: W.open.what })));
  }
  // the question sentence and the answer bar's "about" line, as the server says them now
  function redrawQuestion() {
    const q = body.querySelector('.question-text');
    if (q && W.prompt) q.textContent = say(W.prompt.sentence);
    drawAbout();
  }
  function drawAbout() {
    const el = body.querySelector('.answer-about');
    const p = W.prompt;
    if (!el || !p) return;
    const s = subjectOf(p);
    const v = (p.remains && p.remains.values) || (p.sentence && p.sentence.values) || {};
    const text = { change: () => t('tools.work.about.change', { camera: v.camera, time: v.time }),
      person: () => t('tools.work.about.person'),
      purity: () => t('tools.work.about.purity', { count: s.tracklets.length }),
      looks: () => t('tools.work.about.looks', { count: (W.prompt.targets.looks || []).length }),
      // (Not sure and Skip are about the whole question; with card marks held they ask about the marks first: the gate)
      compare: () => {
        const marked = W.view && W.view.marked ? W.view.marked() : 0;
        return marked ? t('tools.work.about.compare_marked', { count: marked }) : t('tools.work.about.compare', { count: s.candidates.length });
      } }[p.kind];
    el.textContent = text ? text() : '';
  }
  // after an edit bar's commit (its pending edit dropped, the selection cleared): the prompt's subject shown again
  function afterBar(V) {
    if (!W.view || !W.view.viewers || !W.view.viewers().includes(V)) return;
    if (W.settled) { // settled while its follow-up stays open: no subject any more; the viewer shows the state now
      V.subject = new Set();
      if (V.marks) V.marks.clear();
      if (V.reread) V.reread();
      return;
    }
    if (W.view.subject) W.view.subject();
  }
  // settled: the next prompt, unless the follow-up of the last answer ("Where do these go?") is still open on the page
  function settled(why, reply = null) {
    W.settled = { why };
    asideMoveOn();
    // the answer just given has a follow-up (its card is put under the edit right after this check), or an earlier one
    // is still open
    const coming = Boolean(reply && (reply.follow_up_pending || (reply.follow_up || []).length));
    // (settled by a change made elsewhere while this page holds an unsaved edit: never moved on under it, the person
    // goes on with Next question, which asks about it first)
    const open = coming || viewers().some((V) => V.bar && V.bar.openFollowUps().length) || Boolean(heldBy());
    if (!open) { load(null, { saved: Boolean(reply) }); return; }
    fill(banner, h('div', { class: 'settled-line' }, h('span', {}, '✓ ', t('tools.work.settled'), ' ', why ? h('span', { class: 'muted' }, t(why)) : null),
      h('button', { type: 'button', class: 'button primary', onclick: () => nextQuestion() }, t('tools.work.next'), kbd('Enter'))));
    banner.scrollIntoView({ block: 'nearest' });
  }
  const off = onChanged(async (info) => {
    if (!root.isConnected) return;
    W.justSaved = Boolean(info && info.reply); // a redraw failing from here on: the answer itself was saved
    if (info && info.undo) {
      const again = info.undo.prompt;
      if (again && (!W.prompt || again !== W.prompt.id)) { // the undone answer's prompt: back, if its question is open again
        const back = async () => {
          let got = null;
          try { got = await get(`/prompt/status?id=${encodeURIComponent(again)}`, { quiet: true }); } catch (_) { got = null; }
          if (!got || got.settled || !got.prompt) return false;
          await show(got.prompt);
          return true;
        };
        // (while this page holds an unsaved edit, asked first: kept, the prompt shown stays and the undone one comes
        // back in the queue; discarded, it is shown if its question is still open then)
        if (heldBy()) replacing('tools.bar.act_back', back);
        else if (await back()) return;
      }
      if (W.settled) { W.settled = null; fill(banner); }
    }
    if (checking) await checking;
    checking = check(info);
    await checking;
    checking = null;
  });

  // ---------------------------------------------------------------- ONE gate: an act that replaces the prompt shown
  // Skip, Not sure / Still not sure, Next question and a prompt an undo brings back replace what the page shows - from
  // a button, a key or the settled line alike. While the prompt holds an unsaved edit, its holder asks first, with the
  // one unsaved-edit question ("You have <it>. Discarding it starts: <the act>." Keep it · Discard it); the act runs only
  // after Discard, through this gate again (another holder may hold one too). Nothing is posted before.
  // A holder is anything with unsaved() (a sentence of what would be lost, or null) and ask({text, run}) (-> true when
  // asked): a viewer's edit bar (a touched split session, a "not this person" with a destination chosen), and the view
  // itself when it keeps answers of its own until Done (a compare's card marks: comparePrompt's view.unsaved/ask).
  // -> true when the act ran now.
  const viewers = () => (W.view && W.view.viewers ? W.view.viewers() : []);
  const holders = () => [...(W.view && W.view.unsaved ? [W.view] : []), ...viewers().map((V) => V.bar).filter(Boolean)];
  const heldBy = () => holders().find((x) => x.unsaved());
  async function replacing(text, act) {
    const H = heldBy();
    if (H && H.ask({ text: t(text), run: () => replacing(text, act) })) return false;
    await act();
    return true;
  }
  const notSure = () => replacing(A ? 'tools.bar.act_still_unsure' : 'tools.bar.act_unsure', postUnsure);
  const skip = () => replacing('tools.bar.act_skip', postSkip);
  const nextQuestion = () => replacing('tools.bar.act_next', () => load(null, { saved: true }));

  // ---------------------------------------------------------------- shared parts
  async function postUnsure() {
    W.justSaved = false;
    const reply = await post('/prompt/unsure', { prompt: W.prompt.id }, { quiet: true }).catch((err) => { toast(t(describe(err).code, err.values || {}), 'error'); return null; });
    if (!reply) return;
    if (R) R.aside += 1;
    asideMoveOn();
    noteRecent({ code: 'tools.work.noted_unsure', values: { sentence: say(W.prompt.sentence) } });
    await load(A ? null : reply);
  }
  async function postSkip() {
    W.justSaved = false;
    if (W.prompt.kind === 'detection') { await load(); return; }
    // a skip the server did not record is said as such and noted nowhere (the same as "not sure")
    const reply = await post('/prompt/skip', { prompt: W.prompt.id }, { quiet: true }).catch((err) => {
      if (describe(err).code !== 'view_as.read_only') toast(t(describe(err).code, err.values || {}), 'error'); // that one is always said by the shell
      return null;
    });
    if (!reply) return;
    if (R) R.aside += 1;
    asideMoveOn();
    noteRecent({ code: 'tools.work.noted_skip', values: { sentence: say(W.prompt.sentence) } });
    await load(A ? null : reply);
  }
  function bottom(extra = [], { unsure = true } = {}) {
    const p = W.prompt;
    const about = p ? h('span', { class: 'answer-about' }) : null;
    setTimeout(drawAbout, 0); // once the bar is on the page
    return h('div', { class: 'answer-bar' }, h('div', { class: 'answer-open', 'aria-live': 'polite' }), about, ...extra,
      unsure ? h('button', { type: 'button', class: 'button', onclick: () => notSure() }, kbd('4'), A ? t('aside.still_not_sure') : t('edit.tracklet.not_sure')) : null,
      h('button', { type: 'button', class: 'button', onclick: () => skip() }, kbd('N'), t('tools.work.skip')));
  }
  // the question, and why it is asked again: it came back (`returned`), or this user set it aside before (`said`)
  function sentence(p) {
    const before = p.set_aside || (p.said || []).find((x) => x.state === 'unsure' || x.state === 'skipped');
    const again = p.returned ? h('p', { class: 'asked-again back' }, '↺ ', say(p.returned), before ? ` ${t(`aside.said.${before.state}`, { when: when(before.ts) })}` : '')
      : before ? h('p', { class: 'asked-again' }, t(`aside.said.${before.state}`, { when: when(before.ts) })) : null;
    return h('div', { class: 'question-wrap' }, h('h1', { class: 'question-text', tabindex: '-1' }, say(p.sentence)), again);
  }
  // a person's tracks as one bar on the recording's time; `mark`: an instant to point at
  function mini(data, mark = null) {
    const bar = h('div', { class: 'tl-bars mini' });
    const total = Math.max(1, ctx.seconds * ctx.hz);
    for (const tr of data.tracks || []) {
      const b = h('span', { class: `tl-bar ${trackClass(tr.k)}`, title: span(tr.t0, tr.t1) });
      b.style.left = `${(100 * tr.t0) / total}%`;
      b.style.width = `${(100 * Math.max(1, tr.t1 - tr.t0)) / total}%`;
      bar.append(b);
    }
    if (mark !== null && mark !== undefined) { const m = h('span', { class: 'mini-mark', title: clock(mark) }); m.style.left = `${(100 * mark) / total}%`; bar.append(m); }
    return bar;
  }
  // a prompt's viewer: the Person page's viewer + edit bar; this page decides what a commit means (rule 1)
  function promptViewer(data, opts = {}) {
    const V = viewerWithBar(data, { prompt: true, onCommitted: () => afterBar(V), note: () => (W.settled ? null : openLine()), ...opts });
    host(V.el, { identity: () => V.person.id, viewer: () => V });
    return V;
  }
  async function reread(V) { try { V.setData(await personData(V.person.id)); } catch (_) { /* gone: the status check redraws */ } }

  // ---------------------------------------------------------------- (a) compare
  async function comparePrompt(first) {
    let p = first;
    const st = { answers: new Map(), open: new Map(), focus: 0, memo: {}, pv: null, body: null, question: null, qkeys: null,
      qbox: h('div', { class: 'bar-question warn-box', role: 'alertdialog', 'aria-label': t('tools.bar.question') }) };
    const view = { viewers: () => [...st.open.values()].filter(Boolean) };
    const doneKbd = kbd('Enter');
    const doneBtn = h('button', { type: 'button', class: 'button big primary', onclick: () => doCompare() }, t('tools.work.done'), doneKbd);
    const restBtn = h('button', { type: 'button', class: 'button', onclick: () => restNot() }, kbd('⇧X'), '');
    async function openViewer(id) {
      if (st.open.get(id)) return st.open.get(id);
      const V = promptViewer(await personData(id));
      st.open.set(id, V);
      return V;
    }
    async function paint() {
      const refId = p.targets.identity;
      const cands = p.targets.candidates;
      const ids = [refId, ...cands.map((c) => c.identity)];
      const briefs = await get(`/edit/thumbs?identities=${ids.join(',')}&k=5`, { quiet: true });
      for (const [id, V] of [...st.open]) if (V && !ids.includes(id)) st.open.delete(id);
      const ref = briefs.people[String(refId)] || { thumbs: [], label: null, n: 0, t0: 0, t1: 0, cameras: [] };
      const refName = nameOf({ identity: refId, label: ref.label });
      restBtn.lastChild.textContent = t('tools.work.rest_not', { name: refName });
      const foldable = (card, id, slotClass) => {
        const V = st.open.get(id);
        if (V) card.append(h('div', { class: slotClass }, V.el));
        host(card, { identity: id, viewer: () => st.open.get(id) || null, unfold: async () => { const v = await openViewer(id); await paint(); return v; } });
        return card;
      };
      const closer = (id) => h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(st.open.has(id)),
        onclick: async () => { if (st.open.has(id)) st.open.delete(id); else await openViewer(id); paint(); } }, st.open.has(id) ? t('tools.work.closer_hide') : t('tools.work.closer'));
      const refCard = foldable(h('div', { class: 'ref-card', 'data-identity': String(refId) },
        h('div', {}, h('strong', {}, refName), h('div', { class: 'muted small-text' }, `${span(ref.t0, ref.t1)} · ${count('cameras', (ref.cameras || []).length)} · ${count('dets', ref.n)}`), closer(refId)),
        looksRows(ref.looks, (d) => imageCell(d, 'small'), 2) || h('div', { class: 'ch-thumbs' }, (ref.thumbs || []).slice(0, 5).map((d) => imageCell(d, 'small')))), refId, 'cand-view ref-view');
      const list = h('div', { class: 'cand-list' });
      cands.forEach((c, k) => {
        const a = st.answers.get(c.identity);
        const b = briefs.people[String(c.identity)] || {};
        const btn = (v, label, key) => h('button', { type: 'button', class: `button${a === v ? ' primary' : ''}`, 'aria-pressed': String(a === v),
          onclick: () => { mark(c.identity, v); st.focus = k; paint(); } }, label, kbd(key));
        const card = h('div', { class: `cand${a === 'yes' ? ' state-in' : a === 'no' ? ' state-out' : ''}${st.focus === k ? ' focus' : ''}`, 'data-k': String(k), 'data-identity': String(c.identity) },
          h('div', { class: 'cand-head' },
            h('span', { class: 'candidate-n' }, String(k + 1)),
            h('span', { class: 'ch-thumbs' }, c.seen.map((d) => d.det).slice(0, 4).map((d) => imageCell(d, 'small'))),
            h('span', { class: 'ch-who' }, h('strong', {}, nameOf({ identity: c.identity, label: b.label })),
              h('small', {}, b.t0 !== undefined ? `${span(b.t0, b.t1)} · ${count('dets', b.n)}` : ''),
              c.kind === 'tracklet' ? h('small', { class: 'muted' }, t('tools.work.one_tracklet')) : null),
            h('span', { class: 'cand-acts' }, btn('yes', t('tools.work.same'), 'Y'), btn('no', t('tools.work.not_same'), 'X'), btn('unsure', t('edit.tracklet.not_sure'), 'Q'),
              closer(c.identity))),
          c.kind === 'tracklet' ? null : looksRows(b.looks, (d) => imageCell(d, 'small'), 2));
        list.append(foldable(card, c.identity, 'cand-view'));
      });
      const stake = p.reason ? Math.min(ref.n || Infinity, ...cands.map((c) => (briefs.people[String(c.identity)] || {}).n ?? Infinity)) : 0;
      const why = p.reason ? h('p', { class: 'suspect-why' }, '⚠ ', t(`tools.work.suspect.${p.reason}`), ' ',
        h('span', { class: 'muted' }, t('tools.work.suspect_stake', { dets: count('dets', Number.isFinite(stake) ? stake : 0) }))) : null;
      const pvSlot = h('div', { class: 'pv-slot' });
      const answerBar = bottom([doneBtn, restBtn]);
      fill(body, sentence(p), why, refCard, list, pvSlot, answerBar);
      if (st.question) asking(answerBar);
      drawPreview(pvSlot);
    }
    // ---- the card marks are an unsaved edit until Done (a holder of the page's gate, `replacing`): an act that replaces
    // the prompt (Skip, Not sure, Next question, an undo's prompt) asks first with the one unsaved-edit question, by
    // click and by key (Enter / Esc keep · D discard), and leaving the page asks (kit guardLeave). While Done's commit
    // runs the marks are being saved, not held (the commit's own settle moves on); a commit that went through clears them.
    const marked = () => [...st.answers.values()].filter(Boolean).length;
    view.marked = marked;
    view.unsaved = () => (marked() && !st.busy ? t('tools.work.marks_held', { count: marked() }) : null);
    view.ask = (act) => {
      if (!view.unsaved()) return false;
      st.question = act;
      fill(st.qbox, h('p', {}, '⚠ ', t('tools.bar.unsaved', { what: view.unsaved() }), ' ', h('span', { class: 'muted' }, t('tools.bar.instead', { what: act.text }))),
        h('div', { class: 'pv-buttons' },
          h('button', { type: 'button', class: 'button primary', onclick: () => keepMarks() }, t('tools.bar.keep'), kbd('Enter')),
          h('button', { type: 'button', class: 'button', onclick: () => discardMarks() }, t('tools.bar.discard'), kbd('D'))));
      asking(body.querySelector('.answer-bar'));
      st.qkeys?.remove();
      st.qkeys = layer({ scope: 'question', el: st.qbox, when: () => Boolean(st.question), keys: [
        { keys: ['Enter', 'Escape'], label: 'tools.bar.keep', run: () => { keepMarks(); return true; } },
        { keys: ['D'], label: 'tools.bar.discard', run: () => { discardMarks(); return true; } },
      ] });
      return true;
    };
    // the question lives IN the sticky answer bar, as an edit bar's lives in its sticky dock: in view at any scroll
    // position, never under the bar; while it is open it is all the bar shows (the bar's own buttons and their Enter /
    // 4 / N hints would read as answers to it: Enter is the question's, scope question)
    function asking(bar) { if (!bar) return; bar.prepend(st.qbox); bar.classList.add('asking'); }
    function closeQuestion() {
      const q = st.question;
      st.question = null; st.qkeys?.remove(); st.qkeys = null;
      st.qbox.parentElement?.classList.remove('asking');
      st.qbox.remove();
      return q;
    }
    function keepMarks() { closeQuestion(); }
    async function discardMarks() {
      const q = closeQuestion();
      if (!q) return;
      st.answers = new Map();
      st.pv = null;
      await q.run(); // the act, through the gate again, now that the marks are gone
      if (W.view === view && !W.settled) await paint(); // still this prompt (another holder asked, or the act failed)
    }
    const unguard = guardLeave(() => {
      if (W.view && W.view !== view) { unguard(); return null; } // another prompt shown: this guard is done
      return W.view === view && root.isConnected ? view.unsaved() : null;
    });
    // (a mark while the unsaved-marks question is open answers it: Keep, the marks go on being edited)
    function mark(id, v) { if (st.question) keepMarks(); st.answers.set(id, st.answers.get(id) === v ? undefined : v); st.pv = null; }
    function restNot() { if (st.question) keepMarks(); for (const c of p.targets.candidates) if (!st.answers.get(c.identity)) st.answers.set(c.identity, 'no'); st.pv = null; paint(); }
    function requests() {
      const out = [];
      for (const c of p.targets.candidates) {
        const a = st.answers.get(c.identity);
        if (!a) continue;
        const action = a === 'yes' ? 'same_as' : a === 'no' ? 'apart' : 'not_sure';
        out.push({ level: 'identity', action, targets: [c.identity], seen: c.seen.map((d) => d.det),
          other: { identity: p.targets.identity, tracklets: null, seen: p.targets.seen.map((d) => d.det) } });
      }
      return out;
    }
    // Done's state, said where Done is: while it is disabled, `st.why` is the sentence the slot above it shows (nothing
    // marked yet, the preview still coming, a link to pick first, the preview refused, the answer being saved); Enter
    // says the same sentence in place (view.keys: why)
    function off(why) { doneBtn.disabled = true; st.why = why; doneBtn.title = why; }
    async function drawPreview(slot) {
      const reqs = requests();
      st.body = null;
      // the button names what the CURRENT preview will do: back to "Done" until this preview says otherwise (a warning's
      // "Same person anyway" must not outlive the marks that raised it)
      doneBtn.firstChild.textContent = t('tools.work.done');
      st.enter = null;
      doneBtn.classList.add('primary');
      doneKbd.hidden = false;
      if (!reqs.length) {
        off(t('tools.work.mark_first', { count: p.targets.candidates.length }));
        fill(slot, h('p', { class: 'muted small-text' }, st.why));
        return;
      }
      const body2 = { requests: reqs };
      if (!st.pv) {
        off(t('keys.why.loading'));
        fill(slot, h('p', { class: 'muted small-text' }, t('tools.thinking')));
        const call = (st.pvCall = (st.pvCall || 0) + 1);
        const got0 = await preview(asked({ ...body2, accept: false }, st.memo));
        if (call !== st.pvCall) return; // the marks changed meanwhile: a newer preview is drawn
        st.pv = got0;
      }
      const got = st.pv;
      if (!slot.isConnected) return;
      if (got.error) { off(t(got.error.code, got.error.values)); fill(slot, h('p', { class: 'error' }, st.why)); return; }
      const v = againstView(got.preview, st.memo, { takeOut: true, onChange: () => { st.pv = null; drawPreview(slot); } });
      // the take-out offers (14.5) sit with the preview; the Done button stays the commit ("Same person anyway")
      fill(slot, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el, v.takeOut ? takeOutButtons(v.takeOut) : null));
      // the one rule for Enter (preview.enterOf): the clear take-out, else never Done while it overrides a warning
      // ("Same person anyway": secondary, no Enter hint, clicked on purpose)
      st.enter = enterOf(v, doCompare);
      doneBtn.classList.toggle('primary', !v.warned);
      doneKbd.hidden = Boolean(v.warned);
      if (v.ready) { doneBtn.disabled = false; st.why = null; doneBtn.title = ''; } else off(v.pickText || t('tools.pv.pick_first'));
      st.body = asked({ ...body2, accept: got.preview.accept.length ? got.preview.accept : false }, st.memo);
      if (v.commitText) doneBtn.firstChild.textContent = v.commitText;
    }
    async function doCompare() {
      if (!st.body || st.busy) return;
      off(t('keys.why.saving'));
      st.busy = true;
      const reply = await commit(st.body);
      st.busy = false;
      if (reply.refused) { st.pvCall = (st.pvCall || 0) + 1; st.pv = { preview: reply.refused }; paint(); return; }
      if (reply.error) { st.pvCall = (st.pvCall || 0) + 1; st.pv = { error: reply.error }; paint(); return; }
      // committed: the status check (onChanged) settles the prompt or refreshes it with what is left undecided; the
      // marks are saved now, none is held any more
      st.answers = new Map();
      st.pv = null;
      if (st.question) closeQuestion();
      if (W.view === view && !W.settled) await paint();
    }
    view.refresh = async (q) => {
      // the same question, formed again from the state: marks kept per card (a person may come back under another
      // number: `was` is its card's place before), open viewers read again
      const before = p.targets.candidates;
      const moved = new Map();
      for (const c of q.targets.candidates) {
        const old = c.was ? before[c.was - 1] : before.find((x) => x.identity === c.identity);
        if (old && st.answers.has(old.identity)) moved.set(c.identity, st.answers.get(old.identity));
      }
      st.answers = moved;
      st.pv = null;
      p = q;
      st.focus = Math.min(st.focus, Math.max(0, q.targets.candidates.length - 1));
      await Promise.all([...st.open.values()].filter(Boolean).map((V) => reread(V)));
      await paint();
    };
    // (a function: the digits are the cards there are)
    view.keys = () => [
      { keys: ['1', '2', '3', '4', '5', '6', '7', '8'].slice(0, p.targets.candidates.length), label: 'tools.work.k_card', run: (e) => {
        st.focus = Number(e.key) - 1;
        paint();
        return true;
      } },
      { keys: ['Y', 'X', 'Q'], label: 'tools.work.k_compare', run: (e) => {
        const v = { Y: 'yes', X: 'no', Q: 'unsure' }[e.key.toUpperCase()];
        const c = p.targets.candidates[st.focus];
        if (!c) return false;
        mark(c.identity, v);
        if (st.focus < p.targets.candidates.length - 1) st.focus += 1;
        paint();
        return true;
      } },
      { keys: ['Shift+X'], label: 'tools.work.k_rest', run: () => { restNot(); return true; } },
      { keys: ['Enter'], label: 'tools.work.k_done', at: () => doneBtn,
        why: () => (doneBtn.disabled ? st.why || t('keys.why.loading') : st.enter && !st.enter.run ? st.enter.why : null),
        run: () => { if (st.enter) st.enter.run(); else doCompare(); return true; } },
    ];
    await paint();
    return view;
  }

  // ---------------------------------------------------------------- (b) change: the split session in the viewer
  async function changePrompt(p) {
    // the subject is the server's: the tracklet that holds the suspected point NOW (after a cut that did not answer the
    // question, the part that still holds it - a new id)
    const tl = () => subjectOf(W.prompt).tracklets[0];
    const data = await personData(subjectOf(p).identity);
    if (!data.tracks || !rowsHold(data, tl())) throw Object.assign(new Error('stale'), { code: 'edit.stale' });
    const V = promptViewer(data, { openTracks: [] });
    V.focusOnSubject = true; // the subject whole, the rest of the person one line (runs of rows one line each)
    V.open.add(V.byId(tl()).track);
    const at = () => (W.prompt.focus && W.prompt.focus.at ? W.prompt.focus.at : null);
    const why = () => (W.prompt.focus && W.prompt.focus.reasons && W.prompt.focus.reasons.length ? W.prompt.focus.reasons.map((r) => say(r)).join(' ') : null);
    const openIt = () => V.bar.openSession(tl(), { zoomAt: at() ? at().det : null, why: why() });
    const ctxBox = h('div', { class: 'context' });
    const drawContext = () => fill(ctxBox, h('span', { class: 'muted small-text' }, t('tools.work.context_change', { name: nameOf(V.person) })), mini(V.data, at() ? at().t : null));
    drawContext();
    const yes = h('button', { type: 'button', class: 'button big', onclick: () => onePerson() }, kbd('Y'), t('tools.sp.no_change'));
    fill(body, sentence(p), ctxBox, V.el, bottom([yes]));
    // the subject shown: highlighted, and its split session open on it - unless a session there is open or being
    // committed (its commit's end calls this again, afterBar)
    function subject() {
      if (!V.byId(tl())) return;
      V.subject = new Set([tl()]);
      V.paintSelection();
      const pend = V.bar.pending;
      if (pend && pend.session && !pend.session.closed && (pend.session.busy || pend.session.tracklet === tl())) return;
      openIt();
    }
    subject();
    function onePerson() {
      const S = sessionFor(tl());
      if (S && S.onePerson()) return true;
      if (S) { toast(t('tools.work.y_session')); return true; }
      const r = V.byId(tl()); // no split open (it was discarded): the statement itself
      if (!r) return false;
      commit({ level: 'tracklet', action: 'one_person', targets: [tl()], seen: { [tl()]: r.samples.slice(0, 6) } }, { toastErrors: true });
      return true;
    }
    return {
      viewers: () => [V],
      // the person read again (the subject's id may be new); the highlight and the session follow in subject()
      refresh: async () => {
        if (subjectOf(W.prompt).identity !== V.person.id) { await draw(); return; } // the tracklet is in another person now
        await reread(V);
        drawContext();
      },
      subject,
      keys: [{ keys: ['Y'], label: 'tools.work.k_one_person', run: () => onePerson() }],
    };
  }
  function rowsHold(data, id) { return [...(data.tracks || []).flatMap((tr) => tr.cameras.flatMap((c) => c.tracklets)), ...(data.untimed || [])].some((x) => x.id === id); }

  // ---------------------------------------------------------------- (c) person
  async function personPrompt(p) {
    const tl = p.targets.tracklets[0];
    const data = await personData(p.targets.identity);
    const V = promptViewer(data, { openTracks: data.tracks.map((x) => x.k) });
    V.subject = new Set([tl]);
    const seen = () => W.prompt.targets.seen.map((d) => d.det);
    const strip = h('div', { class: 'crops person-crops' });
    const drawStrip = () => fill(strip, seen().map((d) => imageCell(d, 'thumb', { row: tl })));
    drawStrip();
    // "yes, a person": the images shown are fine (a statement the state keeps: it settles the prompt)
    const yes = () => commit({ level: 'detection', action: 'fine', targets: seen() }, { toastErrors: true });
    const no = () => {
      const shown = [...new Set([...seen(), ...[...V.el.querySelectorAll(`.img-cell[data-row="${tl}"]`)].map((c) => Number(c.dataset.det))])];
      return commit({ level: 'tracklet', action: 'not_person', targets: [tl], seen: { [tl]: shown } }, { toastErrors: true });
    };
    const more = h('details', { class: 'work-more' }, h('summary', {}, t('tools.work.whole_tracklet')), V.el);
    const wrap = h('div', { class: 'person-prompt' }, strip, more);
    host(wrap, { identity: data.person.id, viewer: () => (more.open ? V : null), unfold: async () => { more.open = true; return V; } });
    fill(body, sentence(p), h('p', { class: 'muted small-text' }, t('tools.work.person_how')), wrap,
      bottom([h('button', { type: 'button', class: 'button big primary', onclick: yes }, kbd('Y'), t('tools.work.is_person')),
        h('button', { type: 'button', class: 'button big', onclick: no }, kbd('2'), t('edit.tracklet.not_person'))]));
    return {
      viewers: () => [V],
      refresh: async () => { drawStrip(); await reread(V); },
      keys: [{ keys: ['Y'], label: 'tools.work.is_person', run: () => { yes(); return true; } },
        { keys: ['2'], label: 'edit.tracklet.not_person', on: () => !V.sel.size, run: () => { no(); return true; } }],
    };
  }

  // ---------------------------------------------------------------- (d) purity: some tracklets may be someone else
  // "They are all <name>" covers exactly the suspects that are SELECTED (owner, 2026-11-30): one statement, side a = the
  // selected suspects (their images on screen), side b = the rest of the person as the page shows it (the "rest" strip:
  // images of its other tracklets, so the person sees what they vouch the suspects are like - the other rows are one
  // line each, without images); the suspects left unselected are on neither side (`left_open`: the server leaves their
  // images out of b too) and stay open: the prompt goes on with them. The button says how many it covers.
  async function purityPrompt(p) {
    const data = await personData(p.targets.identity);
    const restBox = h('div', { class: 'purity-rest' });
    const restShown = () => [...restBox.querySelectorAll('.img-cell[data-det]')].map((c) => Number(c.dataset.det));
    // a same-time prompt is about ONE measured pair: "Not this person" pre-ticks no look-alikes (13.2) - that is the unit
    const V = promptViewer(data, { openTracks: [], extraRest: restShown, onSelection: () => drawAllBtn(),
      ...(p.reason === 'same_time' ? { lookalikes: false } : {}) });
    const name = nameOf(data.person);
    const how = h('p', { class: 'muted small-text' });
    const pv = h('div', { class: 'pv-slot' });
    const allBtn = h('button', { type: 'button', class: 'button big primary', onclick: () => allThem() });
    const chosen = () => [...V.sel].filter((x) => sus.includes(x));
    function drawAllBtn() {
      if (measured()) { fill(allBtn, kbd('Y'), t('tools.work.same')); return; }
      const n = chosen().length;
      fill(allBtn, kbd('Y'), n && n < sus.length ? t('tools.work.these_are', { count: n, name: nameOf(V.person) }) : t('tools.work.all_them', { name: nameOf(V.person) }));
    }
    // the rest of the person: an image of each of its largest other tracklets. A same-time prompt (reason
    // same_time, docs/REDESIGN.md 14) is about ONE measured pair: its "rest" is the other tracklet of the pair, shown at
    // the measured moment beside the selected one's image there (each one's room view, C, highlights both boxes) - so
    // "Not this person" says exactly "these two are two people" and "They are all" exactly "one person anyway".
    const measured = () => (W.prompt && W.prompt.reason === 'same_time' && W.prompt.targets.rest) ? W.prompt.targets : null;
    function drawRest() {
      const m = measured();
      if (m) {
        const [da, db] = m.measure.dets;
        const other = m.rest.tracklets[0];
        fill(restBox, [h('p', { class: 'muted small-text' }, t('tools.work.same_time_rest', { camera: m.measure.camera, time: m.measure.time })),
          h('div', { class: 'crops' }, imageCell(da, 'small', { row: sus[0], also: db }), imageCell(db, 'small', { row: other, also: da })),
          m.measure.open > 1 ? h('p', { class: 'muted small-text' }, t('tools.work.same_time_more', { count: m.measure.open - 1 })) : null]);
        return;
      }
      const rows = V.rows.filter((r) => !sus.includes(r.id) && r.samples && r.samples.length).sort((a, b) => b.n - a.n).slice(0, 6);
      fill(restBox, rows.length ? [h('p', { class: 'muted small-text' }, t('tools.work.purity_rest', { name: nameOf(V.person) })),
        h('div', { class: 'crops' }, rows.map((r) => imageCell(r.samples[Math.floor(r.samples.length / 2)], 'small', { row: r.id })))] : null);
    }
    const howText = (n) => (measured() ? t('tools.work.same_time_how', { camera: measured().measure.camera, instants: measured().measure.instants })
      : t('tools.work.purity_how', { name: nameOf(V.person), count: count('tracklets', n) }));
    // the suspects pre-selected and unfolded, the rest one line each; with `data` (a refresh) ONE redraw of the viewer
    function select(q, data = null) {
      const sus = subjectOf(q).tracklets.filter((x) => V.byId(x));
      V.subject = new Set(sus);
      V.marks = new Map(sus.map((x) => [x, 'pre']));
      V.revealMany(sus, !data);
      V.sel = new Set(sus);
      if (data) V.setData(data); else V.paintSelection();
      V.bar.selectionChanged();
      fill(how, howText(sus.length));
      return sus;
    }
    let sus = [];
    sus = select(p);
    drawRest();
    drawAllBtn();
    if (!sus.length) throw Object.assign(new Error('stale'), { code: 'edit.stale' });
    const allThem = async () => {
      const ids = chosen();
      if (!ids.length) { fill(pv, h('p', { class: 'key-why', role: 'alert' }, '⚠ ', t('keys.why.select_suspects'))); return; }
      const leftOpen = sus.filter((x) => !ids.includes(x));
      const seen = Object.fromEntries(ids.map((x) => [x, [...V.el.querySelectorAll(`.img-cell[data-row="${x}"]`)].map((c) => Number(c.dataset.det)).slice(0, 6)]));
      for (const x of ids) if (!seen[x].length) seen[x] = V.byId(x).samples.slice(0, 1);
      const req = { level: 'tracklet', action: 'all_this', targets: ids, seen, identity: data.person.id, rest: V.restDets(sus), left_open: leftOpen };
      const got = await preview({ ...req, accept: false });
      if (got.error) { fill(pv, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, {}, { onChange: () => {} });
      const similar = W.prompt.targets.similar;
      const unlike = similar !== null && similar !== undefined && !(got.preview.against || []).some((x) => x.kind === 'looks_different')
        ? h('div', { class: 'against geometry' }, h('p', { class: 'warn' }, '⚠ ', t('tools.pv.looks_different', { similar }))) : null;
      fill(pv, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), unlike, v.el,
        previewButtons({ view: v, onCommit: async () => {
          const reply = await commit({ ...req, accept: got.preview.accept.length ? got.preview.accept : false });
          if (reply.error) fill(pv, h('p', { class: 'error' }, t(reply.error.code, reply.error.values)));
          else fill(pv);
        }, onCancel: () => fill(pv) })));
    };
    // a same-time prompt shows a PAIR, so its answers are the comparison's (docs/REDESIGN.md 14.4): X "Not the same" =
    // a not_belong between exactly the two tracklets shown (it moves nothing: the preview says how the person divides
    // by the cameras' measurement, and shows the earlier answer(s) that held them, one of which the person marks wrong);
    // Y "Same" = "they are all" across the measurement (the geometry item, accepted)
    const notSame = async () => {
      const m = measured();
      if (!m) return;
      const [da, db] = m.measure.dets;
      const req = { level: 'tracklet', action: 'not_this', targets: [sus[0]], seen: { [sus[0]]: [da] }, identity: data.person.id, rest: [db], compare: true };
      const memo = {}; // the chain view's picks (which earlier answer is wrong) survive each new preview
      const show = async () => {
        const got = await preview(asked({ ...req, accept: false, others: memo.others || {} }, memo));
        if (got.error) { fill(pv, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
        const v = againstView(got.preview, memo, { onChange: () => show() });
        fill(pv, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el,
          previewButtons({ view: v, onCommit: async () => {
            const reply = await commit(asked({ ...req, accept: got.preview.accept.length ? got.preview.accept : false,
              ...(v.others ? { others: v.others, others_exact: true } : {}) }, memo));
            if (reply.error) fill(pv, h('p', { class: 'error' }, t(reply.error.code, reply.error.values)));
            else fill(pv);
          }, onCancel: () => fill(pv) })));
      };
      await show();
    };
    const sameTime = Boolean(measured());
    const notBtn = sameTime ? h('button', { type: 'button', class: 'button big', onclick: () => notSame() }, kbd('X'), t('tools.work.not_same'))
      : h('button', { type: 'button', class: 'button big', onclick: () => V.bar.choose('not_this') }, kbd('1'), t('edit.tracklet.not_this'));
    if (sameTime) fill(allBtn, kbd('Y'), t('tools.work.same'));
    fill(body, sentence(p), how, restBox, pv, bottom([notBtn, allBtn]), V.el);
    return {
      viewers: () => [V],
      refresh: async (q) => {
        if (subjectOf(q).identity !== V.person.id) { await draw(); return; } // the suspects' person has another id now
        let data;
        try { data = await personData(V.person.id); } catch (_) { return; }
        V.subject = new Set(subjectOf(q).tracklets);
        if (!V.bar.pending) sus = select(q, data); else { V.setData(data); sus = subjectOf(q).tracklets; }
        drawRest();
        drawAllBtn();
      },
      // the suspects still open highlighted, pre-selected and in view again once nothing is pending (after the edit
      // bar's commit cleared its selection and marks)
      subject: () => {
        sus = subjectOf(W.prompt).tracklets;
        V.subject = new Set(sus);
        if (!V.bar.pending) {
          select(W.prompt);
          // the suspects left in view; their edit bar, under them, carries the line of what is still open
          V.el.querySelector(`.trk-row[data-row="${sus[0]}"]`)?.scrollIntoView({ block: 'center' });
        } else V.paintSelection();
        fill(how, howText(sus.length));
        drawRest();
        drawAllBtn();
      },
      keys: [...(sameTime ? [{ keys: ['X'], label: 'tools.work.not_same', at: () => notBtn, run: () => { notSame(); return true; } }] : []),
        { keys: ['Y'], label: sameTime ? 'tools.work.same' : 'tools.work.k_all_them', at: () => allBtn,
        why: () => (chosen().length ? null : t('keys.why.select_suspects')), run: () => { allThem(); return true; } },
      // its preview's "Do it" (a disabled one says why: the text the button shows)
      enterBinding(() => pv)],
    };
  }

  // ---------------------------------------------------------------- (f) looks: did this person change clothes?
  // questions kind looks: the person's looks in time order, each with when it was worn and its images (the look's
  // core: what makes the look). Y "Yes, these are their outfits" / X "No, one outfit" answer for every change shown
  // (edit action looks, with each look's images as seen - a yes also holds the looks together as one person); a
  // look that is someone else (any but the largest): its tracklets selected in the viewer below and "Not this person"
  // opened at once (owner, 2026-12-13), which ends the question when the look leaves.
  async function looksPrompt(p) {
    const data = await personData(p.targets.identity);
    const V = promptViewer(data, { openTracks: [] });
    const how = h('p', { class: 'muted small-text' });
    const rows = h('div', { class: 'look-question' });
    const pv = h('div', { class: 'pv-slot' });
    const yesBtn = h('button', { type: 'button', class: 'button big primary', onclick: () => answer('yes') }, kbd('Y'), t('tools.work.looks_yes'));
    const noBtn = h('button', { type: 'button', class: 'button big', onclick: () => answer('no') }, kbd('X'), t('tools.work.looks_no'));
    const cur = () => W.prompt && W.prompt.kind === 'looks' ? W.prompt : p;
    // the answer about each change (before look j+1): 'yes' new clothes, 'no' the same clothes (other light, another
    // angle), null not answered; a mark previews the answer at once (Enter does it), Y / X answer every change alike
    let marks = [];
    let marksOf = null;
    function drawRows() {
      const q = cur();
      const lk = q.targets.looks;
      if (marksOf !== q.id) { marks = lk.slice(1).map(() => null); marksOf = q.id; }
      fill(how, t('tools.work.looks_how', { name: nameOf(V.person), count: lk.length }));
      const mark = (j, said) => h('button', { type: 'button', class: 'button', 'aria-pressed': String(marks[j - 1] === said),
        onclick: () => { marks[j - 1] = marks[j - 1] === said ? null : said; drawRows(); if (marks.some((m) => m)) answer(marks.slice()); else fill(pv); } },
      t(said === 'yes' ? 'tools.work.look_changed' : 'tools.work.look_same', { n: j }));
      fill(rows, looksRows(lk.map((x) => ({ ...x, thumbs: x.seen })), (d) => imageCell(d, 'small'), 4,
        (x, j) => h('span', { class: 'look-acts acts' },
          j > 0 ? h('span', { class: 'look-change', role: 'group', 'aria-label': t('tools.work.look_change_aria', { n: j, m: j + 1 }) }, mark(j, 'yes'), mark(j, 'no')) : null,
          x.main ? null : h('button', { type: 'button', class: 'button', onclick: () => someoneElse(j) }, t('tools.work.look_someone_else')))));
    }
    function someoneElse(j) {
      const tls = (cur().targets.looks[j].tracklets || []).filter((x) => V.byId(x));
      if (!tls.length) return;
      V.subject = new Set(tls);
      V.revealMany(tls, true);
      V.sel = new Set(tls);
      V.paintSelection();
      V.bar.selectionChanged();
      V.bar.choose('not_this');
      V.el.querySelector(`.trk-row[data-row="${tls[0]}"]`)?.scrollIntoView({ block: 'center' });
    }
    async function answer(said) {
      const q = cur();
      if (typeof said === 'string') { marks = q.targets.bounds.map(() => said); drawRows(); }
      const req = { level: 'identity', action: 'looks', targets: [q.targets.identity], identity: q.targets.identity,
        looks: { said, looks: q.targets.looks.map((x) => x.seen), bounds: q.targets.bounds } };
      const got = await preview({ ...req, accept: false });
      if (got.error) { fill(pv, h('p', { class: 'error' }, t(got.error.code, got.error.values))); return; }
      const v = againstView(got.preview, {}, { onChange: () => {} });
      fill(pv, h('div', { class: 'pv' }, h('p', { class: 'pv-will' }, say(got.preview.sentence)), v.el,
        previewButtons({ view: v, onCommit: async () => {
          const reply = await commit({ ...req, accept: got.preview.accept.length ? got.preview.accept : false });
          if (reply.error) fill(pv, h('p', { class: 'error' }, t(reply.error.code, reply.error.values)));
          else fill(pv);
        }, onCancel: () => fill(pv) })));
    }
    drawRows();
    fill(body, sentence(p), how, rows, pv, bottom([noBtn, yesBtn]), V.el);
    return {
      viewers: () => [V],
      refresh: async (q) => {
        if (subjectOf(q).identity !== V.person.id) { await draw(); return; } // the person has another id now
        try { V.setData(await personData(V.person.id)); } catch (_) { return; }
        drawRows();
      },
      subject: () => drawRows(),
      keys: [{ keys: ['X'], label: 'tools.work.looks_no', at: () => noBtn, run: () => { answer('no'); return true; } },
        { keys: ['Y'], label: 'tools.work.looks_yes', at: () => yesBtn, run: () => { answer('yes'); return true; } },
        enterBinding(() => pv)],
    };
  }

  // ---------------------------------------------------------------- (e) one detection
  async function detectionPrompt(p) {
    const det = p.det;
    const step = await get(`/edit/step?det=${det}&by=0`, { quiet: true });
    const [strip, info] = await Promise.all([
      get(`/edit/strip?tracklet=${step.tracklet}&lo=${Math.max(0, step.i - 4)}&hi=${Math.min(step.n - 1, step.i + 4)}&n=9`, { quiet: true }),
      get(`/edit/someone-else?det=${det}`, { quiet: true }),
    ]);
    const data = info.identity !== null ? await personData(info.identity) : null;
    const big = imageCell(det, 'main', { row: step.tracklet });
    big.classList.add('asked', 'big');
    const neighbours = h('ol', { class: 'strip work-strip ring-strip', 'data-scroll': `ring:${step.tracklet}` }, strip.dets.map((d) => h('li', { class: 'strip-cell' }, imageCell(d.det, 'small', { row: step.tracklet, ring: d.det === det }))));
    const verdictBtn = (id) => {
      const a = ctx.catalogue.actions.detection.find((x) => x.id === id);
      return h('button', { type: 'button', class: 'button big', onclick: () => actOnImage(det, id, big) }, kbd(a.key), t(a.label));
    };
    fill(body,
      h('h1', { class: 'question-text' }, t('tools.work.det_q')),
      h('div', { class: 'context' }, h('span', { class: 'muted small-text' }, t('tools.work.det_where', { camera: info.camera, time: clock(step.t), name: data ? nameOf(data.person) : '–' })), data ? mini(data, step.t) : null),
      h('div', { class: 'det-layout' }, big, h('div', { class: 'det-side' }, h('p', { class: 'muted small-text' }, t('tools.work.neighbours')), neighbours,
        h('p', { class: 'muted small-text' }, t('tools.work.keys_hint')))),
      bottom(['fine', 'bad_pose', 'not_object', 'mixed', 'unusable'].map(verdictBtn), { unsure: false }));
    return { viewers: () => [], keys: [] };
  }

  // ---------------------------------------------------------------- the guide (first visit, and on demand)
  function guide() {
    const box = h('dialog', { class: 'panel-dialog guide', 'aria-label': t('tools.work.guide_title') },
      h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('tools.work.guide_title')), h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
      h('ol', { class: 'guide-steps' }, ['prompt', 'act', 'preview', 'undo', 'look', 'keys'].map((k) => h('li', {}, t(`tools.work.guide.${k}`)))),
      h('div', { class: 'actions' }, h('button', { type: 'button', class: 'button primary', onclick: () => box.close() }, t('tools.work.guide_ok'))));
    modal(box);
  }
  try { if (!localStorage.getItem(GUIDE_KEY)) { localStorage.setItem(GUIDE_KEY, '1'); setTimeout(guide, 300); } } catch (_) { /* storage blocked */ }

  // ---------------------------------------------------------------- the prompt's keys (keys.js, scope prompt)
  // ONE layer whose keys are what works now (keys.js routes them and draws the "?" sheet from them): settled -> Enter is
  // "Next question"; otherwise the open view's own keys (each view's `keys`, a list or a function of what it shows,
  // Enter = its primary answer, explaining itself when unavailable), then Not sure (4; Q outside a compare) and Skip (N).
  const promptKeys = () => {
    if (W.settled) return [{ keys: ['Enter'], label: 'tools.work.next', run: () => { nextQuestion(); return true; } }];
    if (!W.prompt) return [];
    const own = W.view ? (typeof W.view.keys === 'function' ? W.view.keys() : W.view.keys || []) : [];
    const whole = W.prompt.kind !== 'detection'
      ? [{ keys: W.prompt.kind === 'compare' ? ['4'] : ['4', 'Q'], label: 'tools.work.k_unsure', run: () => { notSure(); return true; } }] : [];
    return [...own, ...whole, { keys: ['N'], label: 'tools.work.k_skip', run: () => { skip(); return true; } }];
  };
  const keys = layer({ scope: 'prompt', el: root, when: () => Boolean(W.prompt) || Boolean(W.settled), keys: promptKeys });

  detach = () => { off(); keys.remove(); clearTimeout(W.timer); ctx.prompt = null; detach = null; };
  window.__de2 = { W, timings };
  await load();
}

// Work: the question runner, one layout for all four question shapes (docs/REDESIGN.md section 8).
// API (api_work.py):
//   GET  /api/r/{dataset}/work/next      -> {ready, status, question, upcoming, progress}
//   POST /api/r/{dataset}/work/answer    {question, answer} -> {answer, summary, notes, auto, ...next}
//   POST /api/r/{dataset}/work/skip      {question}         -> {...next}
//   POST /api/r/{dataset}/work/undo      {answer}           -> {summary, ...next}
//   POST /api/r/{dataset}/work/split     {question, starts}  -> like answer (a crop flagged "someone else")
//   GET  /api/r/{dataset}/work/step?det=&by=               -> {det, t, first, last}
//   GET  /api/r/{dataset}/tracklet/{id}/strip?around=&n=   (api_state) the split strip
//   GET  /api/r/{dataset}/work/set-aside (admin), POST work/set-aside/reopen {id} (admin)
// Answers: same {choices: {"1": "in"|"out"|"unsure"}, flags: {det: flag}}; cut {starts: [det]} | {all_one: true};
// object {person: "yes"|"no"|"unsure", one_camera}; conflict {choice} | {choice: "switch", starts: [det]};
// any {unsure: true}. Room view (C) and the magnifier (L) are crop.js's, on every image.
import { api, ApiError, h, recordingPath, toast } from '../api.js';
import { t } from '../i18n.js';
import { showProgress } from '../app.js';
import { lensOn, onViewChange, roomAll, setLens, setRoomAll, warmCrops } from '../crop.js';
import { clock, fill, personName, summaryText } from './person.js';

const COACH_KEY = 'de2.work.coach.done';
const STEP = 5; // detections per "a little earlier / later"
const FLAG_NAMES = ['someone_else', 'not_object', 'mixed', 'bad_pose'];
const STRIP_N = 30;
const OVERVIEW_N = 14; // the whole tracklet, spread: click one to look closer there
const TILE_W = 160;
const REF_W = 176;

let keyHandler = null;

function key(letter) {
  return h('kbd', { class: 'key', 'aria-hidden': 'true' }, letter);
}

function name(person) {
  return person ? personName(person) : t('work.unknown_person');
}

function pct(x) {
  return `${(100 * (x || 0)).toFixed(1)}%`;
}

export async function render(main, context) {
  const admin = context.user.role === 'admin';
  const root = h('div', { class: 'work' });
  main.append(root);
  const top = h('div', { class: 'work-top' });
  const sentence = h('h1', { class: 'question-text', id: 'question-text' });
  const howto = h('p', { class: 'muted question-how' });
  const body = h('div', { class: 'question-body' });
  const will = h('p', { class: 'will', 'aria-live': 'polite' });
  const buttons = h('div', { class: 'answer-buttons' });
  const result = h('div', { class: 'work-result', 'aria-live': 'polite' });
  const details = h('details', { class: 'work-details' });
  const question = h('section', { class: 'question', 'aria-labelledby': 'question-text' },
    result, sentence, howto, body, will, buttons, details);
  root.append(top, question);

  const view = { skeleton: false, q: null, choices: {}, flags: {}, starts: new Set(), oneCamera: false, busy: false,
    lastAnswer: null, poll: null, progress: null };

  // ------------------------------------------------------------------ the top line
  function progressLine(p) {
    if (!p) return null;
    const left = p.left || {};
    return h('p', { class: 'work-progress' },
      h('span', {}, t('work.progress.people', { count: p.people })),
      h('span', {}, t('work.progress.settled', { share: pct(p.settled_share) })),
      p.conflicts ? h('span', { class: 'badge warn' }, t('progress.conflicts', { count: p.conflicts })) : null,
      h('span', { class: 'muted' }, t('work.progress.left', { same: left.same || 0, cut: left.cut || 0, object: left.object || 0 })));
  }

  function paintTop(p) {
    fill(top, progressLine(p),
      h('div', { class: 'actions' },
        h('label', { class: 'crop-toggle' }, h('input', { type: 'checkbox', checked: view.skeleton, onchange: (e) => { view.skeleton = e.target.checked; paint(); } }),
          ' ', t('work.show_poses'), ' ', key('K')),
        h('button', { type: 'button', class: `button${roomAll() ? ' primary' : ''}`, 'aria-pressed': String(roomAll()), onclick: () => setRoomAll(!roomAll()) },
          t('work.room_all'), ' ', key('C')),
        h('button', { type: 'button', class: `button${lensOn() ? ' primary' : ''}`, 'aria-pressed': String(lensOn()), onclick: () => setLens(!lensOn()) },
          t('work.lens'), ' ', key('L')),
        h('button', { type: 'button', class: 'button', onclick: () => coach(0) }, t('work.help')),
        admin ? h('button', { type: 'button', class: 'button', onclick: setAside }, t('work.set_aside')) : null));
  }

  // ------------------------------------------------------------------ a crop tile with its tools
  // Flags: "someone else" opens the split strip of the crop's tracklet at once (splitOverlay); the other three are
  // marked on the tile (with × to take them back), listed in the line above the buttons, and sent with the answer.
  function tile(det, { width = TILE_W, side = null, onpick = null, picked = false, label = null } = {}) {
    let shown = det;
    const image = h('de-crop', { recording: context.recording, det: String(det), w: String(width), toggle: true, skeleton: view.skeleton });
    const badge = h('span', { class: 'badge warn tile-flag' });
    function showFlag() {
      const f = view.flags[shown];
      badge.hidden = !f;
      fill(badge, f ? [t(`work.flag.${f}`), ' ', h('button', { type: 'button', class: 'flag-undo', 'aria-label': t('work.flag_remove'), title: t('work.flag_remove'),
        onclick: () => { delete view.flags[shown]; showFlag(); describe(); } }, '×')] : null);
    }
    // a conflict is answered by its own choices: there an image can only open the split strip
    const names = view.q && view.q.shape === 'conflict' ? ['someone_else'] : FLAG_NAMES;
    const menu = h('div', { class: 'tile-menu', hidden: true }, names.map((f) => h('button', {
      type: 'button', class: 'button small', onclick: () => {
        menu.hidden = true;
        if (f === 'someone_else') {
          splitOverlay({ focus: shown, mode: 'flag' });
          return;
        }
        if (view.flags[shown] === f) delete view.flags[shown]; else view.flags[shown] = f;
        showFlag();
        describe();
        toast(view.flags[shown] ? t('work.flag_set', { what: t(`work.flag.${f}`) }) : t('work.flag_cleared'));
      } }, t(`work.flag.${f}`), f === 'someone_else' ? h('span', { class: 'muted small-text' }, ` – ${t('work.flag.someone_else_how')}`) : null)));
    async function step(by) {
      let r;
      try { r = await api(recordingPath(context.recording, `/work/step?det=${shown}&by=${by}`), { quiet: true }); } catch (_) { return; }
      shown = r.det;
      image.setAttribute('det', String(shown)); // its caption follows (crop.js)
      cell.dataset.det = String(shown);
      cell.classList.toggle('moved', shown !== det);
      showFlag();
    }
    const tools = h('div', { class: 'tile-tools' },
      h('button', { type: 'button', class: 'button small', 'aria-label': t('work.earlier'), title: t('work.earlier'), onclick: () => step(-STEP) }, '◀'),
      h('button', { type: 'button', class: 'button small', 'aria-label': t('work.later'), title: t('work.later'), onclick: () => step(STEP) }, '▶'),
      h('button', { type: 'button', class: 'button small', 'aria-label': t('work.flag_image'), title: t('work.flag_image'), 'aria-expanded': 'false',
        onclick: (e) => { menu.hidden = !menu.hidden; e.currentTarget.setAttribute('aria-expanded', String(!menu.hidden)); } }, '⚑'),
      onpick ? h('button', { type: 'button', class: `button small${picked ? ' primary' : ''}`, 'aria-pressed': String(picked), onclick: () => onpick(shown) },
        label) : null);
    const cell = h('div', { class: `tile${picked ? ' picked' : ''}`, 'data-det': String(det), 'data-side': side || '' }, image, badge, tools, menu);
    showFlag();
    return cell;
  }

  // ------------------------------------------------------------------ the split strip (on this screen, at once)
  // mode 'flag': a crop flagged "someone else" -> POST work/split; 'switch': a conflict's "both are right" ->
  // the conflict answer {choice: 'switch', starts}; 'look': only to look at a tracklet over time.
  function splitOverlay({ focus = null, tracklets = null, mode = 'flag' }) {
    const starts = new Set();
    const list = tracklets || [{ det: focus }];
    const sendButton = h('button', { type: 'button', class: 'button big primary', disabled: true }, t('work.split.send', { count: 0 }), ' ', key('Enter'));
    const sections = list.map((item) => {
      const section = h('section', { class: 'split-section' }, h('p', { class: 'muted' }, t('app.loading')));
      async function show(around) {
        let tl = item.tracklet;
        if (tl === undefined || tl === null) {
          const step = await api(recordingPath(context.recording, `/work/step?det=${around}&by=0`), { quiet: true }).catch(() => null);
          if (!step) { fill(section, h('p', { class: 'error' }, t('work.split.unavailable'))); return; }
          tl = step.tracklet;
        }
        let data;
        try {
          const query = new URLSearchParams({ n: String(STRIP_N), around: String(around) });
          data = await api(recordingPath(context.recording, `/tracklet/${tl}/strip?${query}`), { quiet: true });
        } catch (_) {
          fill(section, h('p', { class: 'error' }, t('work.split.unavailable')));
          return;
        }
        item.tracklet = data.tracklet.id;
        if (!item.overview && data.total > STRIP_N) {
          item.overview = await api(recordingPath(context.recording, `/tracklet/${item.tracklet}/strip?n=${OVERVIEW_N}`), { quiet: true }).catch(() => null);
        }
        const dets = data.dets;
        await Promise.all([warmCrops(context.recording, dets.map((d) => d.det), 112),
          item.overview ? warmCrops(context.recording, item.overview.dets.map((d) => d.det), 64) : null]);
        const lo = dets.length ? dets[0].i : 0;
        const hi = dets.length ? dets[dets.length - 1].i : 0;
        const overview = item.overview ? h('div', {}, h('p', { class: 'muted small-text' }, t('work.split.overview')),
          h('ol', { class: 'strip overview' }, item.overview.dets.map((d) => h('li', { class: `strip-cell${d.i >= lo && d.i <= hi ? ' shown' : ''}` },
            h('de-crop', { recording: context.recording, det: String(d.det), w: '64' }),
            h('button', { type: 'button', class: 'button small', onclick: () => show(d.det) }, t('strip.closer')))))) : null;
        const head = h('h3', {}, t('work.split.tracklet', { camera: data.tracklet.camera, count: data.total }),
          item.person ? h('span', { class: 'muted' }, ` · ${name(item.person)}`) : null);
        const nav = h('div', { class: 'actions' },
          data.first > 0 ? h('button', { type: 'button', class: 'button small', onclick: () => show(dets[0].det) }, t('strip.earlier')) : null,
          data.first + dets.length < data.total ? h('button', { type: 'button', class: 'button small', onclick: () => show(dets[dets.length - 1].det) }, t('strip.later')) : null);
        const cells = dets.map((d) => {
          const first = d.i === 0;
          const on = starts.has(d.det);
          return h('li', { class: `strip-cell${on ? ' marked' : ''}${d.det === around ? ' focus' : ''}` },
            on ? h('span', { class: 'badge warn' }, t('work.starts_here')) : null,
            h('de-crop', { recording: context.recording, det: String(d.det), w: '112', toggle: true }),
            mode === 'look' || first ? null : h('button', { type: 'button', class: `button small${on ? ' primary' : ''}`, 'aria-pressed': String(on), onclick: () => {
              if (starts.has(d.det)) starts.delete(d.det); else starts.add(d.det);
              update();
              show(around);
            } }, t('work.mark_start')));
        });
        fill(section, head, overview, nav, h('ol', { class: 'strip work-strip' }, cells));
      }
      show(item.det);
      return section;
    });
    function update() {
      sendButton.disabled = !starts.size;
      fill(sendButton, t('work.split.send', { count: starts.size }), ' ', key('Enter'));
    }
    let sent = false;
    sendButton.addEventListener('click', async () => {
      if (!starts.size) return;
      sent = true;
      box.close();
      if (mode === 'switch') await send({ choice: 'switch', starts: [...starts] });
      else await splitNow([...starts]);
    });
    const how = { flag: 'work.split.how_flag', switch: 'work.split.how_switch', look: 'work.split.how_look' }[mode];
    const box = h('dialog', { class: 'panel-dialog split-dialog', 'aria-label': t('work.split.title') },
      h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t(mode === 'look' ? 'work.split.look_title' : 'work.split.title')),
        h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t(mode === 'look' ? 'crop.close' : 'work.split.cancel'))),
      h('p', {}, t(how)), sections,
      mode === 'look' ? null : h('div', { class: 'answer-buttons' }, sendButton));
    box.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.target.closest('button')) { e.preventDefault(); sendButton.click(); } });
    box.addEventListener('close', () => {
      box.remove();
      if (!sent && mode === 'flag') toast(t('work.split.cancelled'));
    });
    document.body.append(box);
    box.showModal();
  }

  async function splitNow(starts) {
    const reply = await post('split', { question: view.q ? view.q.id : null, starts });
    if (!reply) return;
    view.lastAnswer = reply.answer;
    showResult(reply);
    show(reply);
    showProgress(context.recording);
  }

  // ------------------------------------------------------------------ shapes
  function candidateState(n) { return view.choices[String(n)] || 'unsure'; }

  function setChoice(n, value) {
    const c = view.q.candidates.find((x) => x.n === n);
    if (!c) return;
    view.choices[String(n)] = candidateState(n) === value ? 'unsure' : value;
    paint();
  }

  function paintSame(q) {
    const ref = q.reference;
    fill(sentence, t('work.q.same', { name: name(ref.person) }));
    fill(howto, t('work.how.same'));
    const refBox = h('div', { class: 'reference' },
      h('h2', {}, name(ref.person)),
      h('p', { class: 'muted small-text' }, ref.person ? t('work.seen', { from: clock(ref.person.t0), to: clock(ref.person.t1) }) : ''),
      h('div', { class: 'crops' }, ref.crops.map((c) => tile(c.det, { width: REF_W, side: 'ref' }))));
    const cands = h('ol', { class: 'candidate-tiles' }, q.candidates.map((c) => {
      const state = candidateState(c.n);
      return h('li', { class: `candidate-tile state-${state}`, 'data-n': String(c.n) },
        h('div', { class: 'candidate-head' }, h('span', { class: 'candidate-n' }, String(c.n)),
          h('span', { class: 'muted small-text' }, c.kind === 'tracklet' ? t('work.one_camera_part', { camera: c.camera }) : t('work.seen', { from: clock(c.person?.t0), to: clock(c.person?.t1) }))),
        h('div', { class: 'crops' }, c.crops.map((x) => tile(x.det, { side: String(c.n) }))),
        h('div', { class: 'actions' },
          h('button', { type: 'button', class: `button choice${state === 'in' ? ' primary' : ''}`, 'aria-pressed': String(state === 'in'), onclick: () => setChoice(c.n, 'in') },
            t('work.in'), ' ', key(String(c.n))),
          h('button', { type: 'button', class: `button choice${state === 'out' ? ' danger' : ''}`, 'aria-pressed': String(state === 'out'), onclick: () => setChoice(c.n, 'out') },
            t('work.out'), ' ', key(`⇧${c.n}`))));
    }));
    fill(body, h('div', { class: 'same-layout' }, refBox, cands));
    fill(buttons,
      h('button', { type: 'button', class: 'button big primary', onclick: submit }, t('work.send'), ' ', key('Enter')),
      h('button', { type: 'button', class: 'button big', onclick: () => send({ unsure: true }) }, t('work.unsure'), ' ', key('U')),
      h('button', { type: 'button', class: 'button big', onclick: skip }, t('work.skip'), ' ', key('S')),
      undoButton());
  }

  function paintCut(q) {
    fill(sentence, t('work.q.cut'));
    fill(howto, t('work.how.cut'), ' ', t('work.where', { camera: q.camera, count: q.count }));
    const strip = h('ol', { class: 'strip work-strip' }, q.strip.map((c, i) => h('li', { class: `strip-cell${view.starts.has(c.det) ? ' marked' : ''}` },
      view.starts.has(c.det) ? h('span', { class: 'badge warn' }, t('work.starts_here')) : null,
      tile(c.det, { width: 128, onpick: i === 0 ? null : (shown) => {
        if (view.starts.has(shown)) view.starts.delete(shown); else view.starts.add(shown);
        paint();
      }, picked: view.starts.has(c.det), label: t('work.mark_start') }),
      h('span', { class: 'muted small-text' }, clock(c.t)))));
    fill(body, strip);
    fill(buttons,
      h('button', { type: 'button', class: 'button big primary', disabled: !view.starts.size, onclick: submit }, t('work.send_cuts', { count: view.starts.size }), ' ', key('Enter')),
      h('button', { type: 'button', class: 'button big', onclick: () => send({ all_one: true, flags: view.flags }) }, t('work.all_one'), ' ', key('A')),
      h('button', { type: 'button', class: 'button big', onclick: () => send({ unsure: true }) }, t('work.unsure'), ' ', key('U')),
      h('button', { type: 'button', class: 'button big', onclick: skip }, t('work.skip'), ' ', key('S')),
      undoButton());
  }

  function paintObject(q) {
    fill(sentence, t('work.q.object'));
    fill(howto, t('work.how.object'), ' ', t('work.where', { camera: q.camera, count: q.count }));
    fill(body, h('div', { class: 'crops' }, q.crops.map((c) => tile(c.det, { width: REF_W }))),
      h('label', { class: 'crop-toggle' }, h('input', { type: 'checkbox', checked: view.oneCamera, onchange: (e) => { view.oneCamera = e.target.checked; describe(); } }),
        ' ', t('work.one_camera_only')));
    fill(buttons,
      h('button', { type: 'button', class: 'button big primary', onclick: () => send({ person: 'yes', one_camera: view.oneCamera, flags: view.flags }), onmouseenter: () => describe('yes'), onfocus: () => describe('yes') }, t('work.yes_person'), ' ', key('Y')),
      h('button', { type: 'button', class: 'button big danger', onclick: () => send({ person: 'no', flags: view.flags }), onmouseenter: () => describe('no'), onfocus: () => describe('no') }, t('work.no_person'), ' ', key('N')),
      h('button', { type: 'button', class: 'button big', onclick: () => send({ unsure: true }) }, t('work.unsure'), ' ', key('U')),
      h('button', { type: 'button', class: 'button big', onclick: skip }, t('work.skip'), ' ', key('S')),
      undoButton());
  }

  function statement(item, cropsA, cropsB) {
    return h('div', { class: 'statement-card' },
      h('p', {}, h('strong', {}, t(`work.said.${item.kind}`)), ' ', h('span', { class: 'muted' },
        t(item.imported ? 'log.by_imported' : 'log.by', { name: item.author, when: new Date(item.ts).toLocaleString() }))),
      cropsB ? h('div', { class: 'pair' }, h('div', { class: 'crops' }, cropsA.map((c) => tile(c.det, { width: 128 }))),
        h('span', { class: 'pair-sep', 'aria-hidden': 'true' }, item.kind === 'same' ? '=' : '≠'),
        h('div', { class: 'crops' }, cropsB.map((c) => tile(c.det, { width: 128 }))))
        : h('div', { class: 'crops' }, (item.dets || []).slice(0, 6).map((d) => tile(d, { width: 96 }))));
  }

  const CONFLICT_KEYS = { switch: '1', earlier_wrong: '2', mine_wrong: '3', same_anyway: '4' };

  function paintConflict(q) {
    fill(sentence, t('work.q.conflict'));
    fill(howto, t(`conflict.explain.${q.kind}`));
    const looks = h('div', { class: 'conflict-tracklets' }, h('h2', {}, t('work.tracklets_involved')),
      h('p', { class: 'muted' }, t('work.tracklets_how')),
      h('ul', { class: 'plain tracklet-list' }, (q.tracklets || []).map((tl) => h('li', {},
        h('de-crop', { recording: context.recording, det: String(tl.det), w: '72' }),
        h('span', {}, t('work.split.tracklet', { camera: tl.camera, count: tl.n }), tl.person ? ` · ${name(tl.person)}` : ''),
        h('button', { type: 'button', class: 'button small', onclick: () => splitOverlay({ tracklets: [{ ...tl }], mode: 'look' }) }, t('work.look_over_time'))))));
    fill(body, h('div', { class: 'conflict-layout' },
      h('div', {}, h('h2', {}, t('work.new_answer')), statement(q.statement, q.a, q.b.length ? q.b : null)),
      h('div', {}, h('h2', {}, q.earlier.length ? t('conflict.earlier', { count: q.earlier.length }) : t('work.the_cameras')),
        q.earlier.length ? q.earlier.map((e) => statement(e, null, null)) : h('p', {}, t(`conflict.explain.${q.kind}`)))), looks);
    const choose = (c) => (c === 'switch' ? splitOverlay({ tracklets: (q.tracklets || []).map((x) => ({ ...x })), mode: 'switch' }) : send({ choice: c }));
    fill(buttons, q.choices.filter((c) => c !== 'unsure').map((c) => h('button', {
      type: 'button', class: `button big${c === 'switch' ? ' primary' : ''}`, onclick: () => choose(c), onmouseenter: () => describe(c), onfocus: () => describe(c) },
    t(`work.conflict.${c}`, { count: q.earlier.length }), ' ', key(CONFLICT_KEYS[c]))),
    h('button', { type: 'button', class: 'button big', onclick: () => send({ choice: 'unsure' }) }, t('work.unsure'), ' ', key('U')),
    h('button', { type: 'button', class: 'button big', onclick: skip }, t('work.skip'), ' ', key('S')),
    undoButton());
  }

  function undoButton() {
    return view.lastAnswer ? h('button', { type: 'button', class: 'button big', onclick: undoLast }, t('work.undo_last'), ' ', key('⌫')) : null;
  }

  // ------------------------------------------------------------------ "what will this do"
  function describe(hover) {
    const q = view.q;
    if (!q) { fill(will); return; }
    const parts = [];
    if (q.shape === 'same') {
      const states = q.candidates.map((c) => candidateState(c.n));
      const ins = states.filter((s) => s === 'in').length;
      const outs = states.filter((s) => s === 'out').length;
      const unsure = states.length - ins - outs;
      if (ins) parts.push(t('work.will.join', { count: ins, name: name(q.reference.person) }));
      if (outs) parts.push(t('work.will.out', { count: outs }));
      if (unsure) parts.push(t('work.will.unsure', { count: unsure }));
    } else if (q.shape === 'cut') {
      parts.push(view.starts.size ? t('work.will.cut', { count: view.starts.size + 1 }) : t('work.will.cut_none'));
    } else if (q.shape === 'object') {
      if (hover === 'no') parts.push(t('work.will.not_person'));
      else if (hover === 'yes') parts.push(t(view.oneCamera ? 'work.will.person_one_camera' : 'work.will.person'));
      else parts.push(t('work.will.choose'));
    } else if (q.shape === 'conflict') {
      parts.push(hover ? t(`work.will.conflict.${hover}`, { count: q.earlier.length }) : t('work.will.choose'));
    }
    for (const f of ['not_object', 'mixed', 'bad_pose']) {
      const n = Object.values(view.flags).filter((x) => x === f).length;
      if (n) parts.push(t(`work.will.flag.${f}`, { count: n }));
    }
    fill(will, h('span', { class: 'will-label' }, t('work.will.label')), ' ', parts.join(' '));
  }

  // ------------------------------------------------------------------ details strip (power user)
  function paintDetails(q) {
    const rows = [];
    const link = (p) => (p ? h('a', { href: `/r/${encodeURIComponent(context.recording)}/people/${p.id}` }, name(p)) : null);
    if (q.shape === 'same') {
      rows.push(h('li', {}, t('work.details.reference'), ' ', link(q.reference.person)));
      for (const c of q.candidates) {
        const d = q.details?.candidates?.find((x) => x.n === c.n);
        rows.push(h('li', {}, `${c.n}: `, link(c.person), d ? h('span', { class: 'muted' },
          ` · p ${d.p} · ${t('work.details.clear', { count: d.n_clear })}${d.tracklet !== null && d.tracklet !== undefined ? ` · ${t('work.details.tracklet', { id: String(d.tracklet) })}` : ''} · ${JSON.stringify(d.why || {})}`) : null));
      }
    } else if (q.shape === 'conflict') {
      rows.push(h('li', {}, t('work.details.statement', { id: String(q.statement.id) })));
      for (const p of q.people || []) rows.push(h('li', {}, link(p)));
    } else {
      if (q.person) rows.push(h('li', {}, link(q.person)));
      if (q.details?.tracklet !== undefined) rows.push(h('li', {}, t('work.details.tracklet', { id: String(q.details.tracklet) })));
    }
    if (q.details) {
      rows.push(h('li', { class: 'muted' }, t('work.details.leverage', {
        leverage: q.details.leverage === null ? '∞' : String(q.details.leverage), settles: String(q.details.settles), seconds: String(q.details.seconds) })));
    }
    rows.push(h('li', { class: 'muted small-text' }, h('code', {}, q.id)));
    const open = details.open;
    fill(details, h('summary', {}, t('work.details')), h('ul', { class: 'plain' }, rows));
    details.open = open;
  }

  // ------------------------------------------------------------------ painting
  function paint() {
    const q = view.q;
    if (!q) return;
    ({ same: paintSame, cut: paintCut, object: paintObject, conflict: paintConflict })[q.shape](q);
    paintDetails(q);
    describe();
  }

  function preload(q) {
    if (!q) return;
    const dets = [];
    if (q.shape === 'same') { dets.push(...q.reference.crops, ...q.candidates.flatMap((c) => c.crops)); }
    else if (q.shape === 'cut') dets.push(...q.strip);
    else if (q.shape === 'object') dets.push(...q.crops);
    else dets.push(...q.a, ...q.b);
    // one sequential decode on the server; the images of the next question are then cache hits
    if (q.shape === 'same') {
      warmCrops(context.recording, q.reference.crops.map((c) => c.det), REF_W, view.skeleton);
      warmCrops(context.recording, q.candidates.flatMap((c) => c.crops).map((c) => c.det), TILE_W, view.skeleton);
    } else {
      warmCrops(context.recording, dets.map((c) => c.det), q.shape === 'object' ? REF_W : 128, view.skeleton);
    }
  }

  function show(reply) {
    clearTimeout(view.poll);
    view.progress = reply.progress;
    paintTop(reply.progress);
    if (!reply.ready) {
      view.q = null;
      const s = reply.status || {};
      fill(sentence, t('work.getting_ready'));
      fill(howto, t(`work.stage.${s.stage || 'waiting'}`, { done: s.done || 0, total: s.total || 0 }));
      fill(body); fill(buttons); fill(will); fill(details);
      view.poll = setTimeout(load, 2000);
      return;
    }
    view.q = reply.question;
    view.choices = {};
    view.flags = {};
    view.starts = new Set();
    view.oneCamera = false;
    if (!view.q) {
      const p = reply.progress || {};
      fill(sentence, t('work.nothing_left'));
      fill(howto, t('work.nothing_left_how'));
      fill(body, h('ul', { class: 'plain' },
        h('li', {}, t('work.progress.people', { count: p.people || 0 })),
        h('li', {}, t('work.progress.settled', { share: pct(p.settled_share) })),
        h('li', {}, t('progress.conflicts', { count: p.conflicts || 0 }))));
      fill(buttons, undoButton());
      fill(will); fill(details);
      return;
    }
    paint();
    preload(reply.upcoming);
    sentence.focus?.();
  }

  function showResult(reply) {
    const lines = [h('strong', {}, summaryText(reply.summary))];
    for (const note of reply.notes || []) lines.push(' ', h('span', {}, summaryText(note)));
    const undoNow = reply.answer ? h('button', { type: 'button', class: 'button small', onclick: undoLast }, t('edit.undo')) : null;
    fill(result, h('div', { class: 'result-line' }, lines, ' ', undoNow));
  }

  let wanted = new URLSearchParams(location.search).get('question'); // a link from the Person page
  async function load() {
    let reply;
    const query = wanted ? `?question=${encodeURIComponent(wanted)}` : '';
    try { reply = await api(recordingPath(context.recording, `/work/next${query}`)); } catch (_) { return; }
    if (wanted && reply.ready) {
      wanted = null;
      history.replaceState(null, '', location.pathname);
    }
    if (!root.isConnected) return;
    show(reply);
  }

  async function post(route, payload) {
    if (view.busy) return null;
    view.busy = true;
    root.classList.add('busy');
    try {
      return await api(recordingPath(context.recording, `/work/${route}`), { method: 'POST', body: payload, quiet: true });
    } catch (error) {
      if (error instanceof ApiError && error.code === 'work.stale') {
        toast(t('work.stale_reload'));
        await load();
      } else if (error instanceof ApiError) {
        toast(t(error.code, error.values), 'error');
      }
      return null;
    } finally {
      view.busy = false;
      root.classList.remove('busy');
    }
  }

  async function send(answer) {
    const q = view.q;
    if (!q) return;
    const reply = await post('answer', { question: q.id, answer });
    if (!reply) return;
    view.lastAnswer = reply.answer;
    showResult(reply);
    show(reply);
    showProgress(context.recording);
  }

  function submit() {
    const q = view.q;
    if (!q) return;
    if (q.shape === 'same') {
      const choices = {};
      for (const c of q.candidates) choices[String(c.n)] = candidateState(c.n);
      send({ choices, flags: view.flags });
    } else if (q.shape === 'cut') {
      if (view.starts.size) send({ starts: [...view.starts], flags: view.flags });
    }
  }

  async function skip() {
    if (!view.q) return;
    const reply = await post('skip', { question: view.q.id });
    if (!reply) return;
    fill(result, h('p', { class: 'muted' }, t('work.skipped')));
    show(reply);
  }

  async function undoLast() {
    if (!view.lastAnswer) return;
    const reply = await post('undo', { answer: view.lastAnswer });
    if (!reply) return;
    view.lastAnswer = null;
    fill(result, h('p', {}, summaryText(reply.summary)));
    show(reply);
    showProgress(context.recording);
  }

  // ------------------------------------------------------------------ set aside (admin)
  async function setAside() {
    let data;
    try { data = await api(recordingPath(context.recording, '/work/set-aside')); } catch (_) { return; }
    const list = h('ul', { class: 'log' }, data.items.length ? data.items.map((item) => h('li', { class: 'log-row' },
      h('div', { class: 'log-head' }, h('strong', {}, t(`work.shape.${item.shape}`)), h('span', { class: 'badge' }, t(`work.state.${item.state}`)),
        h('span', { class: 'muted' }, t('log.by', { name: item.by, when: new Date(item.ts).toLocaleString() }))),
      h('div', { class: 'crops small' }, item.dets.map((d) => h('de-crop', { recording: context.recording, det: String(d), w: '64' }))),
      h('button', { type: 'button', class: 'button small', onclick: async (e) => {
        try { await api(recordingPath(context.recording, '/work/set-aside/reopen'), { method: 'POST', body: { id: item.id } }); } catch (_) { return; }
        e.target.closest('li').remove();
        toast(t('work.reopened'));
      } }, t('work.reopen')))) : h('li', { class: 'muted' }, t('work.set_aside_empty')));
    const box = h('dialog', { class: 'panel-dialog', 'aria-label': t('work.set_aside') },
      h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('work.set_aside')),
        h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
      h('p', { class: 'muted' }, t('work.set_aside_how')), list);
    box.addEventListener('close', () => { box.remove(); load(); });
    document.body.append(box);
    box.showModal();
  }

  // ------------------------------------------------------------------ coach (first visit; Help re-opens)
  const COACH = ['question', 'images', 'answer', 'undo'];
  function coach(step) {
    const target = { question: sentence, images: body, answer: buttons, undo: buttons }[COACH[step]];
    document.querySelectorAll('.coach-mark').forEach((x) => x.classList.remove('coach-mark'));
    target?.classList.add('coach-mark');
    const close = () => {
      box.close();
      try { localStorage.setItem(COACH_KEY, '1'); } catch (_) { /* storage blocked */ }
    };
    const box = h('dialog', { class: 'panel-dialog coach', 'aria-label': t('work.coach.title') },
      h('p', { class: 'muted small-text' }, t('work.coach.step', { n: step + 1, total: COACH.length })),
      h('h2', {}, t(`work.coach.${COACH[step]}.title`)),
      h('p', {}, t(`work.coach.${COACH[step]}.text`)),
      h('div', { class: 'actions' },
        step > 0 ? h('button', { type: 'button', class: 'button', onclick: () => { box.close(); coach(step - 1); } }, t('work.coach.back')) : null,
        step < COACH.length - 1
          ? h('button', { type: 'button', class: 'button primary', onclick: () => { box.close(); coach(step + 1); } }, t('work.coach.next'))
          : h('button', { type: 'button', class: 'button primary', onclick: close }, t('work.coach.done')),
        h('button', { type: 'button', class: 'button', onclick: close }, t('work.coach.dismiss'))));
    box.addEventListener('close', () => { box.remove(); target?.classList.remove('coach-mark'); });
    document.body.append(box);
    box.showModal();
  }

  // ------------------------------------------------------------------ keys
  function onKey(event) {
    if (!root.isConnected) { document.removeEventListener('keydown', onKey); return; }
    if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector('dialog[open]')) return;
    if (event.target.closest && event.target.closest('input, textarea, select')) return;
    const q = view.q;
    const digit = /^Digit([1-9])$/.exec(event.code || '');
    const letter = (event.key || '').toUpperCase();
    let run = null;
    if (letter === 'K') run = () => { view.skeleton = !view.skeleton; paintTop(view.progress); paint(); };
    else if (event.key === 'Backspace') run = undoLast;
    else if (q && letter === 'S') run = skip;
    else if (q && letter === 'U') run = () => send(q.shape === 'conflict' ? { choice: 'unsure' } : { unsure: true });
    else if (q && event.key === 'Enter' && !(event.target.closest && event.target.closest('button'))) run = submit;
    else if (q && q.shape === 'same' && digit) run = () => setChoice(Number(digit[1]), event.shiftKey ? 'out' : 'in');
    else if (q && q.shape === 'cut' && letter === 'A') run = () => send({ all_one: true, flags: view.flags });
    else if (q && q.shape === 'object' && letter === 'Y') run = () => send({ person: 'yes', one_camera: view.oneCamera, flags: view.flags });
    else if (q && q.shape === 'object' && letter === 'N') run = () => send({ person: 'no', flags: view.flags });
    else if (q && q.shape === 'conflict' && digit) {
      const choice = Object.entries(CONFLICT_KEYS).find(([, k]) => k === digit[1]);
      if (choice && q.choices.includes(choice[0])) {
        run = () => (choice[0] === 'switch' ? splitOverlay({ tracklets: (q.tracklets || []).map((x) => ({ ...x })), mode: 'switch' }) : send({ choice: choice[0] }));
      }
    }
    if (run) { event.preventDefault(); run(); }
  }
  const stopView = onViewChange(() => { if (root.isConnected) paintTop(view.progress); else stopView(); });
  if (keyHandler) document.removeEventListener('keydown', keyHandler);
  keyHandler = onKey;
  document.addEventListener('keydown', onKey);

  paintTop(null);
  fill(sentence, t('app.loading'));
  await load();
  let seen = false;
  try { seen = localStorage.getItem(COACH_KEY) === '1'; } catch (_) { seen = true; }
  if (!seen) coach(0);
}

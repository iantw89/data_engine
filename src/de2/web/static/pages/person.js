// Person: one identity, its tracks and tracklets with crops, and direct edits (docs/REDESIGN.md section 9).
// API (api_state.py):
//   GET  /api/r/{dataset}/person/{id}?offset=&limit=&per=   GET .../person/{id}/candidates?q=
//   GET  /api/r/{dataset}/tracklet/{id}/strip?around=&n=
//   POST /api/r/{dataset}/say-same | say-different | cut | reject | retract | retry | rename
//        -> {outcome: {evidence_id, status, changes, conflict}, summary: {code, values}, conflict_with: [entry],
//            retried: [entry]}   (a retract re-tries the conflicts that named what it withdrew)
// This module also exports the helpers the People and Log pages share: names, times, running an edit (toast with
// Undo, the conflict panel), the split strip, the rename dialog and a log row.
import { api, h, recordingPath, toast } from '../api.js';
import { language, t } from '../i18n.js';
import { showProgress } from '../app.js';
import { warmCrops } from '../crop.js';
import { hideMenu, modal, toggleMenu } from '../popup.js';

// ------------------------------------------------------------------ shared helpers
export function personName(p) {
  if (p.label) return p.label;
  return t(p.cls === 'person' || !p.cls ? 'identity.person' : 'identity.other', { n: String(p.id) });
}

export function clock(instant, hz = 10) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const total = Math.floor(instant / hz);
  const s = total % 60;
  const m = Math.floor(total / 60) % 60;
  const hours = Math.floor(total / 3600);
  const pad = (x) => String(x).padStart(2, '0');
  return hours ? `${hours}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

export function when(ts) {
  const date = new Date(ts);
  if (Number.isNaN(date.getTime())) return ts;
  return new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(date);
}

const ID_VALUES = ['kept', 'other', 'new', 'target', 'id'];

export function summaryText(summary) {
  if (!summary) return '';
  const values = { ...(summary.values || {}) };
  for (const name of ID_VALUES) if (typeof values[name] === 'number') values[name] = String(values[name]); // ids: no 1,234
  return t(summary.code, values);
}

// replaceChildren without the null / false placeholders of optional parts
export function fill(element, ...children) {
  element.replaceChildren(...children.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false));
}

// size: 'main' (Work tiles, Person rows), 'thumb' (People lanes, strips) or 'small' (lists); crop.js sets the heights
export function crop(recording, det, size = 'main', extra = {}) {
  return h('de-crop', { recording, det: String(det), size, ...extra });
}

function key(letter) {
  return h('kbd', { class: 'key', 'aria-hidden': 'true' }, letter);
}

// A plain-language button with an icon and its hotkey.
export function action(icon, label, letter, onclick, attributes = {}) {
  return h('button', { type: 'button', class: 'button action', 'aria-keyshortcuts': letter || false, onclick, ...attributes },
    h('span', { class: 'icon', 'aria-hidden': 'true' }, icon), h('span', {}, label), letter ? key(letter) : null);
}

// A panel dialog (popup.js modal: Escape, backdrop, focus). Set box.dirty = () => bool when it holds unsent input.
export function dialog(title, ...children) {
  const box = h('dialog', { class: 'panel-dialog', 'aria-label': title },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, title),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    ...children);
  return modal(box, { dirty: () => Boolean(box.dirty && box.dirty()) });
}

function post(recording, route, body) {
  return api(recordingPath(recording, `/${route}`), { method: 'POST', body });
}

// Toast with the summary and an Undo button (retract).
export function undoToast(context, answer, after) {
  const box = document.getElementById('toasts');
  const item = h('div', { class: 'toast' }, h('span', {}, summaryText(answer.summary)));
  if (answer.outcome.status === 'applied') {
    item.append(h('button', { type: 'button', class: 'button small', onclick: async () => {
      item.remove();
      await undo(context, answer.outcome.evidence_id, after);
    } }, t('edit.undo')));
  }
  item.append(h('button', { type: 'button', class: 'toast-close', 'aria-label': t('toast.dismiss'), onclick: () => item.remove() }, '×'));
  box.append(item);
  setTimeout(() => item.remove(), 12000);
}

export async function undo(context, evidence, after) {
  let answer;
  try {
    answer = await post(context.recording, 'retract', { evidence });
  } catch (_) { return null; }
  toast(summaryText(answer.summary));
  for (const item of answer.retried || []) toast(t('edit.retried', { text: summaryText(item.summary) }));
  showProgress(context.recording);
  if (after) await after(answer);
  return answer;
}

// The reply to a retry looks like any edit's: toast with Undo, or the conflict panel again.
async function settle(context, answer, route, body, after) {
  if (answer.outcome.status === 'conflict') {
    conflictPanel(context, route, body, answer, after);
    return;
  }
  undoToast(context, answer, after);
  showProgress(context.recording);
  if (after) await after(answer);
}

// Run one edit: POST, then the toast (with Undo) or, on a conflict, the conflict panel; `after(answer)` refreshes.
export async function runEdit(context, route, body, after) {
  let answer;
  try {
    answer = await post(context.recording, route, body);
  } catch (_) { return null; }
  if (answer.outcome.status === 'conflict') {
    conflictPanel(context, route, body, answer, after);
    return answer;
  }
  undoToast(context, answer, after);
  showProgress(context.recording);
  if (after) await after(answer);
  return answer;
}

// What a statement said (its effect is in its summary).
export function said(item) {
  if (item.kind === 'reject') return t(`said.reject.${item.reason || 'not_object'}`);
  if (item.kind === 'same' && !item.human) return t('said.machine');
  return t(`said.${item.kind}`);
}

function statementCard(context, item) {
  return h('li', { class: 'statement' },
    h('p', {}, h('strong', {}, said(item)), ' ', h('span', { class: 'muted' }, summaryText(item.summary))),
    h('p', { class: 'muted' }, t(item.imported ? 'log.by_imported' : 'log.by', { name: item.author, when: when(item.ts) })),
    h('div', { class: 'crops small' }, item.dets.slice(0, 6).map((d) => crop(context.recording, d, 'small'))));
}

export function conflictPanel(context, route, body, answer, after) {
  const conflict = answer.outcome.conflict;
  showProgress(context.recording); // one more open conflict
  const earlier = answer.conflict_with || [];
  const choices = [];
  let box = null;
  choices.push(h('button', { type: 'button', class: 'button', onclick: () => {
    box.close();
    toast(t('conflict.kept_earlier'));
  } }, t('conflict.mine_wrong')));
  if (earlier.length) {
    choices.push(h('button', { type: 'button', class: 'button', onclick: async () => {
      box.close();
      const mine = answer.outcome.evidence_id;
      let again = null;
      for (const item of earlier) {
        let reply;
        try { reply = await post(context.recording, 'retract', { evidence: item.id }); } catch (_) { return; }
        again = (reply.retried || []).find((x) => x.id === mine) || again;
      }
      let result;
      if (again && again.status !== 'conflict') {
        // withdrawing the earlier answer already applied the new one (State.retract re-tries the conflicts it names)
        result = { outcome: { evidence_id: mine, status: again.status, changes: {} }, summary: again.summary };
      } else {
        try { result = await post(context.recording, 'retry', { evidence: mine }); } catch (_) { return; }
      }
      await settle(context, result, route, body, after);
    } }, t('conflict.earlier_wrong', { count: earlier.length })));
  }
  if (route === 'say-same' && (conflict.kind === 'seen_apart' || conflict.kind === 'two_poses')) {
    choices.push(h('button', { type: 'button', class: 'button', onclick: async () => {
      box.close();
      let result;
      try { result = await post(context.recording, 'retry', { evidence: answer.outcome.evidence_id, force: true }); } catch (_) { return; }
      await settle(context, result, route, body, after);
    } }, t('conflict.same_anyway')));
  }
  if (conflict.kind === 'same_tracklet' && conflict.detail && conflict.detail.tracklet !== undefined) {
    choices.push(h('button', { type: 'button', class: 'button', onclick: () => {
      box.close();
      openStrip(context, conflict.detail.tracklet, null, after);
    } }, t('conflict.show_change')));
  }
  box = dialog(t('conflict.title'),
    h('p', { class: 'error' }, summaryText(answer.summary)),
    h('p', {}, t(`conflict.explain.${conflict.kind}`)),
    earlier.length ? h('div', {}, h('h3', {}, t('conflict.earlier', { count: earlier.length })),
      h('ul', { class: 'statements' }, earlier.map((item) => statementCard(context, item)))) : null,
    h('p', { class: 'muted' }, t('conflict.recorded')),
    h('div', { class: 'actions' }, choices));
  return box;
}

// The split strip: a tracklet's detections in time order; click the first image of the different person.
export async function openStrip(context, tracklet, around, after) {
  const n = 30;
  const body = h('div', {}, h('p', { class: 'muted' }, t('app.loading')));
  const box = dialog(t('strip.title'), body);
  async function show(center) {
    let data;
    const query = new URLSearchParams({ n: String(n) });
    if (center !== null && center !== undefined) query.set('around', String(center));
    try {
      data = await api(recordingPath(context.recording, `/tracklet/${tracklet}/strip?${query}`));
    } catch (_) { box.close(); return; }
    const dets = data.dets;
    await warmCrops(context.recording, dets.map((d) => d.det), 'thumb'); // one sequential decode, then cache hits
    const nav = [];
    if (data.dense && data.first > 0) {
      nav.push(h('button', { type: 'button', class: 'button', onclick: () => show(dets[0].det) }, t('strip.earlier')));
    }
    if (data.dense && data.first + dets.length < data.total) {
      nav.push(h('button', { type: 'button', class: 'button', onclick: () => show(dets[dets.length - 1].det) }, t('strip.later')));
    }
    fill(body, 
      h('p', {}, t(data.dense ? 'strip.how' : 'strip.how_sparse')),
      h('p', { class: 'muted' }, t('strip.where', { camera: data.tracklet.camera, from: clock(dets[0]?.t), to: clock(dets[dets.length - 1]?.t), count: data.total })),
      h('div', { class: 'actions' }, nav),
      h('ol', { class: 'strip' }, dets.map((item, i) => h('li', { class: 'strip-cell' },
        crop(context.recording, item.det, 'thumb'),
        h('span', { class: 'muted small-text' }, clock(item.t)),
        i > 0 || data.first > 0
          ? h('button', { type: 'button', class: 'button small', onclick: async () => {
            box.close();
            await runEdit(context, 'cut', { at: item.det }, after);
          } }, t('strip.starts_here'))
          : null,
        data.dense ? null : h('button', { type: 'button', class: 'button small', onclick: () => show(item.det) }, t('strip.closer'))))));
  }
  await show(around);
}

export function renameDialog(context, person, after) {
  const input = h('input', { type: 'text', maxlength: '60', value: person.label || '', placeholder: t('identity.person', { n: String(person.id) }) });
  let box = null;
  async function save(label) {
    let answer;
    try {
      answer = await post(context.recording, 'rename', { identity: person.id, label });
    } catch (_) { return; }
    box.close();
    const item = h('div', { class: 'toast' }, h('span', {}, summaryText(answer.summary)),
      h('button', { type: 'button', class: 'button small', onclick: async () => {
        item.remove();
        try { await post(context.recording, 'rename', { identity: person.id, label: answer.previous }); } catch (_) { return; }
        if (after) await after(null);
      } }, t('edit.undo')));
    document.getElementById('toasts').append(item);
    setTimeout(() => item.remove(), 12000);
    if (after) await after(null);
  }
  const form = h('form', { class: 'field' }, h('label', { class: 'field' }, h('span', {}, t('rename.label')), input),
    h('div', { class: 'actions' },
      h('button', { type: 'submit', class: 'button primary' }, t('rename.save')),
      person.label ? h('button', { type: 'button', class: 'button', onclick: () => save(null) }, t('rename.clear')) : null));
  form.addEventListener('submit', (event) => { event.preventDefault(); save(input.value); });
  box = dialog(t('rename.title', { name: personName(person) }), form);
  box.dirty = () => input.value !== (person.label || '');
  input.focus();
  input.select();
}

// One evidence row (Log page and the Person page's statements), with Undo after a confirmation.
export function logRow(context, item, after) {
  const status = h('span', { class: `badge status-${item.status}` }, t(`status.${item.status}`));
  const who = item.imported ? t('log.by_imported', { name: item.author, when: when(item.ts) })
    : t('log.by', { name: item.author, when: when(item.ts) });
  const row = h('li', { class: 'log-row' },
    h('div', { class: 'log-head' }, h('strong', {}, said(item)), status,
      item.imported ? h('span', { class: 'badge' }, t('log.imported')) : null,
      !item.human ? h('span', { class: 'badge' }, t('log.machine')) : null,
      h('span', { class: 'muted' }, `#${item.id}`)),
    h('p', { class: 'log-summary' }, summaryText(item.summary)),
    h('p', { class: 'muted' }, who),
    item.dets.length ? h('div', { class: 'crops small' }, item.dets.map((d) => crop(context.recording, d, 'small'))) : null);
  if (item.undo) {
    row.append(h('div', { class: 'actions' }, h('button', { type: 'button', class: 'button', onclick: () => {
      let box = null;
      box = dialog(t('undo.title'),
        h('p', {}, t('undo.what')),
        h('p', {}, h('strong', {}, summaryText(item.summary))),
        h('div', { class: 'crops small' }, item.dets.map((d) => crop(context.recording, d, 'small'))),
        h('p', { class: 'muted' }, t('undo.how')),
        h('div', { class: 'actions' },
          h('button', { type: 'button', class: 'button primary', onclick: async () => {
            box.close();
            await undo(context, item.id, after);
          } }, t('edit.undo')),
          h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('undo.cancel'))));
    } }, t('edit.undo'))));
  }
  return row;
}

// Plain words for the machine rules that hold people together (never the raw rule name).
const RULES = { 'machine:import:assoc': 'person.held.assoc', 'machine:import:link': 'person.held.link', 'machine:attach': 'person.held.attach' };
export function ruleKey(source) {
  return RULES[source] || 'person.held.machine';
}

// ------------------------------------------------------------------ the page
const FLAG_KEYS = [[1, 'flag.not_object'], [2, 'flag.mixed'], [4, 'flag.bad_pose']];
let keyHandler = null;

function timeline(data) {
  const span = Math.max(1, data.timeline.instants);
  const cameras = data.person.cameras;
  const left = (x) => `${(100 * x) / span}%`;
  const width = (a, b) => `${Math.max(0.15, (100 * (b - a + 1)) / span)}%`;
  const rows = [];
  const tracksRow = h('div', { class: 'lane-bars' });
  for (const tr of data.tracks) {
    const bar = h('span', { class: `bar track-${tr.k % 6}`, title: t('person.track', { k: tr.k, from: clock(tr.t0), to: clock(tr.t1) }) });
    bar.style.left = left(tr.t0);
    bar.style.width = width(tr.t0, tr.t1);
    tracksRow.append(bar);
  }
  rows.push(h('div', { class: 'tl-row' }, h('span', { class: 'tl-label' }, t('person.tracks')), tracksRow));
  for (const camera of cameras) {
    const area = h('div', { class: 'lane-bars thin' });
    for (const [, cam, t0, t1, k] of data.bars) {
      if (cam !== camera) continue;
      const bar = h('span', { class: `bar track-${(k || 0) % 6}` });
      bar.style.left = left(t0);
      bar.style.width = width(t0, t1);
      area.append(bar);
    }
    rows.push(h('div', { class: 'tl-row' }, h('span', { class: 'tl-label' }, camera), area));
  }
  return h('div', { class: 'timeline', role: 'img', 'aria-label': t('person.timeline_label', { count: data.tracks.length }) },
    axis(span), rows);
}

export function axis(span, hz = 10) {
  const seconds = span / hz;
  const steps = [60, 120, 300, 600, 900, 1800, 3600];
  const step = steps.find((s) => seconds / s <= 8) || 3600;
  const row = h('div', { class: 'axis' });
  for (let s = 0; s <= seconds; s += step) {
    const tick = h('span', { class: 'tick' }, clock(s * hz, hz));
    tick.style.left = `${(100 * s * hz) / span}%`;
    row.append(tick);
  }
  return h('div', { class: 'tl-row' }, h('span', { class: 'tl-label' }), row);
}

export async function render(main, context) {
  const id = Number(context.params[1]);
  const root = h('div', { class: 'person-page' });
  main.append(root);
  let data = null;
  let loaded = 40;

  async function load() {
    try {
      return await api(recordingPath(context.recording, `/person/${id}?offset=0&limit=${Math.min(200, loaded)}`), { quiet: true });
    } catch (error) {
      if (error.status === 404) return null;
      throw error;
    }
  }

  async function after(answer) {
    const merged = answer?.outcome?.changes?.merged || [];
    const into = merged.find(([, absorbed]) => absorbed === id);
    if (into) {
      context.navigate(`/r/${encodeURIComponent(context.recording)}/people/${into[0]}`, { replace: true });
      return;
    }
    const y = window.scrollY;
    data = await load();
    paint();
    paintLeft();
    window.scrollTo(0, y);
    loadLeft();
  }

  function otherReps(tracklet) {
    const own = new Set(tracklet.samples.map((s) => s.det));
    const others = data.person.reps.filter((d) => !own.has(d));
    if (others.length) return others;
    return data.tracklets.filter((x) => x.id !== tracklet.id).flatMap((x) => x.samples.slice(0, 2).map((s) => s.det)).slice(0, 8);
  }

  const ops = {
    // "Not this person": the same action and words as the Work page's "this tracklet is in the wrong person"
    // (POST work/move-out: detach it, then the machine may attach it elsewhere; held by people's answers only, it says so)
    async notThis(tracklet) {
      if (!otherReps(tracklet).length) return;
      let reply;
      try {
        reply = await api(recordingPath(context.recording, '/work/move-out'), { method: 'POST', body: { tracklet: tracklet.id } });
      } catch (_) { return; }
      const text = [summaryText(reply.summary), ...(reply.notes || []).map(summaryText)].join(' ');
      const item = h('div', { class: 'toast' }, h('span', {}, text));
      if (reply.answer) {
        item.append(h('button', { type: 'button', class: 'button small', onclick: async () => {
          item.remove();
          try { await api(recordingPath(context.recording, '/work/undo'), { method: 'POST', body: { answer: reply.answer } }); } catch (_) { return; }
          await after(null);
        } }, t('edit.undo')));
      }
      document.getElementById('toasts').append(item);
      setTimeout(() => item.remove(), 12000);
      if ((reply.held || []).length) dialog(t('work.held_by', { count: reply.held.length }), h('ul', { class: 'statements' }, reply.held.map((e) => statementCard(context, e))));
      showProgress(context.recording);
      await after(null);
    },
    notObjectTracklet(tracklet) { runEdit(context, 'reject', { tracklet: tracklet.id, reason: 'not_object' }, after); },
    split(tracklet, det) { openStrip(context, tracklet.id, det, after); },
    rejectDet(det, reason) { runEdit(context, 'reject', { dets: [det], reason }, after); },
    join(query = '') { joinDialog(context, data.person, after, query); },
    rename() { renameDialog(context, data.person, after); },
  };

  function cropCell(tracklet, sample) {
    const flags = FLAG_KEYS.filter(([bit]) => sample.flags & bit).map(([, k]) => h('span', { class: 'badge warn' }, t(k)));
    const then = (run) => () => { hideMenu(menu); run(); };
    const menu = h('div', { class: 'crop-menu', hidden: true },
      action('✂', t('edit.split'), 'S', then(() => ops.split(tracklet, sample.det))),
      action('🦴', t('edit.bad_pose'), 'B', then(() => ops.rejectDet(sample.det, 'bad_pose'))),
      action('👥', t('edit.mixed'), 'M', then(() => ops.rejectDet(sample.det, 'mixed'))),
      action('🚫', t('edit.not_object_det'), 'P', then(() => ops.rejectDet(sample.det, 'not_object'))));
    const more = h('button', { type: 'button', class: 'button small more', 'aria-expanded': 'false',
      'aria-label': t('edit.image_actions'), onclick: () => toggleMenu(menu, more) }, '⋯');
    return h('div', { class: 'crop-cell', 'data-det': String(sample.det) },
      crop(context.recording, sample.det, 'main'),
      h('div', { class: 'crop-foot' }, h('span', { class: 'muted small-text' }, clock(sample.t)), more), flags, menu);
  }

  function trackletBox(tracklet) {
    const lone = otherReps(tracklet).length === 0;
    return h('section', { class: 'tracklet', tabindex: '0', 'data-tracklet': String(tracklet.id),
      'aria-label': t('person.tracklet_label', { camera: tracklet.camera, from: clock(tracklet.t0), to: clock(tracklet.t1) }) },
    h('div', { class: 'tracklet-head' },
      h('span', {}, t('person.tracklet', { from: clock(tracklet.t0), to: clock(tracklet.t1), count: tracklet.n })),
      tracklet.origin && tracklet.origin.startsWith('cut:') ? h('span', { class: 'badge' }, t('person.was_split')) : null,
      h('span', { class: 'actions' },
        action('✋', t('edit.not_this'), 'N', () => ops.notThis(tracklet), { disabled: lone }),
        action('🚫', t('edit.not_object'), 'X', () => ops.notObjectTracklet(tracklet)))),
    h('div', { class: 'crops' }, tracklet.samples.map((s) => cropCell(tracklet, s))));
  }

  // What is left for this person (de2.done): loaded after the page, never blocking it.
  const leftBox = h('section', { class: 'left-box' }, h('h2', {}, t('done.left.title')), h('p', { class: 'muted' }, t('done.checking')));
  let left = null;
  function work(question) {
    return `/r/${encodeURIComponent(context.recording)}/work?question=${encodeURIComponent(question)}`;
  }
  function markTime(fromS, toS) {
    const row = root.querySelector('.timeline .lane-bars');
    if (!row) return;
    row.querySelector('.time-mark')?.remove();
    const span = Math.max(1, data.timeline.instants) / data.timeline.hz;
    const mark = h('span', { class: 'time-mark', title: `${clock(fromS * 10)}–${clock(toS * 10)}` });
    mark.style.left = `${(100 * fromS) / span}%`;
    mark.style.width = `${Math.max(0.4, (100 * (toS - fromS)) / span)}%`;
    row.append(mark);
    row.closest('.timeline').scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
  function paintLeft() {
    if (!left) return;
    const c = left.checks;
    const item = (ok, title, body) => h('li', { class: `check ${ok ? 'ok' : 'open'}` },
      h('strong', {}, ok ? '✓ ' : '• ', title), body && body.length ? h('ul', { class: 'plain' }, body) : null);
    const questionLink = (q) => {
      const target = q.shape === 'conflict' ? `conflict:${q.evidence}` : `tracklet:${q.tracklet}`;
      return h('li', {}, h('a', { href: work(target) }, t(q.shape === 'conflict' ? `done.question.${q.kind || 'conflict'}` : 'done.question.cut')));
    };
    fill(leftBox,
      h('h2', {}, t('done.left.title'), ' ', h('span', { class: `badge status-${left.status}` }, t(`done.status.${left.status}`))),
      h('ul', { class: 'plain checks' },
        item(c.complete.ok, t('done.check.complete'), [
          ...c.complete.likeliest.map((x) => h('li', {}, t('done.likely', { name: t('identity.person', { n: String(x.identity) }), count: x.n_clear }), ' ',
            h('button', { type: 'button', class: 'button small', onclick: () => ops.join(String(x.identity)) }, t('edit.same_as')))),
          ...c.complete.questions.map(questionLink)]),
        item(c.pure.ok, t('done.check.pure'), [
          ...c.pure.questions.map(questionLink),
          ...c.pure.suspicions.map((x) => h('li', {}, h('a', { href: work(`tracklet:${x.tracklets[0]}`) }, t('done.suspicion'))))]),
        item(c.covered.ok, t('done.check.covered'), c.covered.gaps.map((g) => h('li', {},
          h('button', { type: 'button', class: 'button small', onclick: () => markTime(g.from_s, g.to_s) },
            t('done.gap', { from: clock(g.from_s * 10), to: clock(g.to_s * 10) }))))),
        item(c.whole.ok, t('done.check.whole'), c.whole.ok || c.whole.first_s === null ? [] : [h('li', { class: 'muted' },
          t('done.seen', { from: clock(c.whole.first_s * 10), to: clock(c.whole.last_s * 10), length: clock(c.whole.recording_s * 10) }))])));
  }
  async function loadLeft() {
    try {
      left = (await api(recordingPath(context.recording, `/done?identity=${id}`), { quiet: true })).identity;
    } catch (_) {
      fill(leftBox, h('h2', {}, t('done.left.title')), h('p', { class: 'muted' }, t('done.unavailable')));
      return;
    }
    if (root.isConnected) paintLeft();
  }

  function paint() {
    if (!data) {
      fill(root, h('h1', {}, t('identity.person', { n: String(id) })), h('p', {}, t('person.gone')),
        h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))));
      return;
    }
    const p = data.person;
    document.title = `${personName(p)} - ${context.recording}`;
    const groups = [];
    let current = null;
    for (const tl of data.tracklets) {
      if (!current || current.k !== tl.track) {
        current = { k: tl.track, cams: new Map() };
        groups.push(current);
      }
      if (!current.cams.has(tl.camera)) current.cams.set(tl.camera, []);
      current.cams.get(tl.camera).push(tl);
    }
    const trackOf = new Map(data.tracks.map((tr) => [tr.k, tr]));
    const held = data.held.map((x) => h('li', {}, x.source === 'human'
      ? t('person.held_human', { count: x.edges, statements: x.statements })
      : t(ruleKey(x.source), { count: x.edges })));
    const remaining = data.total_tracklets - data.tracklets.length;
    fill(root, 
      h('p', {}, h('a', { href: `/r/${encodeURIComponent(context.recording)}/people` }, t('person.back'))),
      h('div', { class: 'person-head' },
        h('h1', {}, personName(p), p.label ? h('span', { class: 'muted' }, ` (${t('identity.person', { n: String(p.id) })})`) : null),
        h('div', { class: 'actions' },
          action('🔗', t('edit.same_as'), 'J', () => ops.join()), // not ops.join itself: it would get the click event as its query
          action('✎', t('edit.rename'), 'R', ops.rename))),
      h('p', { class: 'facts' },
        h('span', {}, t('people.detections', { count: p.n })),
        h('span', {}, t('people.clear', { count: p.n_clear })),
        h('span', {}, t('person.seen', { from: clock(p.t0), to: clock(p.t1) })),
        h('span', {}, t('people.tracks', { count: data.tracks.length })),
        h('span', {}, p.cameras.join(', '))),
      timeline(data),
      leftBox,
      held.length ? h('div', {}, h('h2', {}, t('person.held')), h('ul', { class: 'plain' }, held)) : null,
      h('p', { class: 'muted' }, t('person.keys')),
      groups.map((g) => {
        const tr = trackOf.get(g.k);
        return h('section', { class: 'track' },
          h('h2', {}, g.k ? t('person.track', { k: g.k, from: clock(tr?.t0), to: clock(tr?.t1) }) : t('person.no_time')),
          [...g.cams.entries()].map(([camera, list]) => h('div', { class: 'camera-row' },
            h('h3', {}, camera), list.map(trackletBox))));
      }),
      remaining > 0 && loaded < 200 ? h('button', { type: 'button', class: 'button', onclick: async () => {
        loaded += 40;
        await after(null);
      } }, t('person.more', { count: remaining })) : null,
      remaining > 0 && loaded >= 200 ? h('p', { class: 'muted' }, t('person.capped', { count: remaining })) : null,
      h('h2', {}, t('person.statements', { count: data.total_statements })),
      h('ul', { class: 'log' }, data.statements.map((item) => logRow(context, item, after))));
  }

  function onKey(event) {
    if (!root.isConnected) { document.removeEventListener('keydown', onKey); return; }
    if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector('dialog[open]')) return;
    const target = event.target;
    if (target.closest && target.closest('input, textarea, select')) return;
    const letter = event.key.toUpperCase();
    const box = target.closest && target.closest('.tracklet');
    const tracklet = box && data.tracklets.find((x) => x.id === Number(box.dataset.tracklet));
    const cell = target.closest && target.closest('.crop-cell');
    const det = cell ? Number(cell.dataset.det) : null;
    const run = {
      J: ops.join, R: ops.rename,
      N: tracklet && (() => ops.notThis(tracklet)), X: tracklet && (() => ops.notObjectTracklet(tracklet)),
      S: tracklet && det !== null && (() => ops.split(tracklet, det)),
      B: det !== null && (() => ops.rejectDet(det, 'bad_pose')),
      M: det !== null && (() => ops.rejectDet(det, 'mixed')),
      P: det !== null && (() => ops.rejectDet(det, 'not_object')),
    }[letter];
    if (run) { event.preventDefault(); run(); }
  }
  if (keyHandler) document.removeEventListener('keydown', keyHandler);
  keyHandler = onKey;
  document.addEventListener('keydown', onKey);

  data = await load();
  paint();
  loadLeft();
}

function joinDialog(context, person, after, query = '') {
  const input = h('input', { type: 'search', placeholder: t('join.search'), 'aria-label': t('join.search'), value: query });
  const list = h('div', {}, h('p', { class: 'muted' }, t('app.loading')));
  let box = null;
  let timer = null;
  function option(c, suggested) {
    return h('li', { class: 'candidate' },
      h('div', { class: 'crops small' }, c.thumbs.map((d) => crop(context.recording, d, 'small'))),
      h('div', {}, h('strong', {}, personName(c)), suggested && c.p !== null && c.p !== undefined
        ? h('span', { class: 'badge' }, t('join.probability', { p: Math.round(c.p * 100) })) : null,
      h('p', { class: 'muted' }, t('join.facts', { count: c.n, from: clock(c.t0), to: clock(c.t1) }))),
      h('button', { type: 'button', class: 'button primary', disabled: !c.thumbs.length || !person.reps.length, onclick: async () => {
        box.close();
        await runEdit(context, 'say-same', { a: person.reps.slice(0, 1), b: c.thumbs.slice(0, 1) }, after);
      } }, t('join.same')));
  }
  async function search() {
    const query = new URLSearchParams({ limit: '20' });
    if (input.value.trim()) query.set('q', input.value.trim());
    let data;
    try {
      data = await api(recordingPath(context.recording, `/person/${person.id}/candidates?${query}`));
    } catch (_) { return; }
    fill(list, 
      data.suggested.length ? h('h3', {}, t('join.suggested')) : null,
      data.suggested.length ? h('ul', { class: 'candidates' }, data.suggested.map((c) => option(c, true))) : null,
      h('h3', {}, t(input.value.trim() ? 'join.found' : 'join.largest')),
      data.people.length ? h('ul', { class: 'candidates' }, data.people.map((c) => option(c, false)))
        : h('p', { class: 'muted' }, t('join.none')));
  }
  input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(search, 250); });
  box = dialog(t('join.title', { name: personName(person) }), h('p', {}, t('join.how')), input, list);
  input.focus();
  search();
}

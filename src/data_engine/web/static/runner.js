// Task runner: one task at a time, keyboard first, images load progressively.
import { h, setChildren, api, ApiError, panelUrl, panelOverlayUrl, panelTimelineUrl, toast, setCrumbs, reviewer, fmtDuration, me } from './util.js';
import { t as tr, tOr as trOr, language } from './i18n.js';
import './i18n_runner.js';  // the words of the task screens, English and Spanish
import { inconsistencySection } from './inconsistencies.js';  // the section under the task: suspected inconsistencies

// A count picks the form of a sentence: the key with ".1" for one, the key itself for any other number ({n}).
const trn = (key, n, values) => tr(n === 1 ? `${key}.1` : key, { n, ...(values || {}) });
// Text that came with a task (title, question, captions, option labels): said in the reader's language when the
// task carries a key for it next to its English text (field + "_key": [key, values]) and the words exist. An
// English reader gets the task's own text, as always; a task made before keys existed has none and shows it too.
const filled = (values) => Object.fromEntries(Object.entries(values || {}).map(([name, v]) => [name, Array.isArray(v) ? trOr(v[0], v[2] ?? '', filled(v[1])) : v]));
function said(holder, field) {
  if (!holder) return undefined;
  const key = holder[`${field}_key`];
  if (language() === 'en' || !Array.isArray(key)) return holder[field];
  return trOr(key[0], holder[field], filled(key[1]));
}

const PREF = {
  get(key, fallback) { try { const v = localStorage.getItem(`de.${key}`); return v === null ? fallback : JSON.parse(v); } catch (_) { return fallback; } },
  set(key, value) { try { localStorage.setItem(`de.${key}`, JSON.stringify(value)); } catch (_) { /* ignore */ } },
};

const CLUSTER = 'cluster';  // task type and ui kind of the "build a person" screens

// Image sizes: a moderate first request, then a sharper one; sized by how many images share the screen.
function plan(task) {
  const p = task.payload;
  switch (task.ui) {
    case 'strip': { const n = (p.panels || []).length; return n <= 4 ? { lo: 480, hi: 900 } : n <= 8 ? { lo: 360, hi: 640 } : { lo: 300, hi: 520 }; }
    case 'decision': { const n = (p.panels || []).length; return n <= 1 ? { lo: 640, hi: 1100 } : n <= 2 ? { lo: 560, hi: 900 } : { lo: 420, hi: 700 }; }
    case 'reference_candidates': { const n = (p.candidates || []).length; return n <= 2 ? { lo: 520, hi: 880 } : { lo: 400, hi: 660 }; }
    case 'frame_picker': return { lo: 620, hi: 1000, thumb: 220 };
    case 'cluster': return { lo: 260, hi: 520 };
    default: return { lo: 480, hi: 800 };
  }
}

function allPanels(task) {
  const p = task.payload, out = [];
  (p.panels || []).forEach((x) => out.push(x));
  if (p.reference) (p.reference.panels || []).forEach((x) => out.push(x));
  (p.candidates || []).forEach((c) => (c.panels || []).forEach((x) => out.push(x)));
  return out;
}

export async function renderRunner(root, id) {
  const q = encodeURIComponent(id);
  const params = new URLSearchParams(location.search);
  const ctx = {
    id, q, type: params.get('type') || '', context: false, lens: PREF.get('lens', true),
    current: null, view: null, history: [], answered: 0, skipped: 0, remaining: null, byType: {},
    prefetch: null, busy: false, figures: new Set(), taxonomy: {}, readOnly: false, cluster: null,
    shift: 0,  // time slider: every image this many steps of 0.1 s earlier (-) or later (+)
  };
  // a worker's way back is their home page: the dataset's dashboard is the admin's
  const worker = !!me() && me().role !== 'admin';
  const backHref = worker ? '/' : `/d/${q}`;
  setCrumbs(worker ? [{ text: tr('menu.myWork'), href: '/' }, { text: tr('runner.crumb.tasks') }] : [{ text: 'Datasets', href: '/' }, { text: id, href: `/d/${q}` }, { text: 'Review tasks' }]);

  try {
    const tax = await api('/api/taxonomy');
    ctx.taxonomy = Object.fromEntries(tax.task_types.map((t) => [t.name, t]));
    ctx.answerModel = tax.answer_model || 1;  // what this server understands; older servers drop image flags
  } catch (_) { /* titles fall back to ids */ }

  // ---------------------------------------------------------------- frame
  const typeSelect = h('select', { id: 'type-filter', 'aria-label': tr('runner.filterAria'), onchange: () => { ctx.type = typeSelect.value; syncUrl(); ctx.prefetch = null; loadNext(null); } });
  const chips = h('div', { class: 'chips', 'aria-live': 'polite' });
  const stage = h('div', { class: 'task-stage' });
  const keybar = h('div', { class: 'keybar', 'aria-label': tr('runner.keysAria') });
  // Time slider: all images move together, each along the raw tracklet of its person.
  const SHIFT_MAX = 100;
  const shiftInput = h('input', { type: 'range', min: -SHIFT_MAX, max: SHIFT_MAX, step: 1, value: 0, id: 'time-shift',
    'aria-label': tr('runner.shift.aria'), oninput: () => setShift(Number(shiftInput.value)), onchange: () => shiftInput.blur() });
  const shiftValue = h('button', { type: 'button', class: 'btn small shift-value', title: tr('runner.shift.back'), onclick: () => setShift(0) }, '0.0 s');
  const shiftBox = h('div', { class: 'time-shift', title: tr('runner.shift.title') },
    h('label', { for: 'time-shift' }, tr('runner.shift.label')), shiftInput, shiftValue);
  let shiftTimer = null, shiftFrame = 0;
  function setShift(k) {
    if (shiftBox.hidden) return;
    k = Math.max(-SHIFT_MAX, Math.min(SHIFT_MAX, Math.round(k)));
    ctx.shift = k; shiftInput.value = k;
    shiftValue.textContent = `${k > 0 ? '+' : k < 0 ? '−' : ''}${(Math.abs(k) / 10).toFixed(1)} s`;
    shiftBox.classList.toggle('active', k !== 0);
    // While the slider moves only the quick image is fetched; the sharp one follows when it rests.
    cancelAnimationFrame(shiftFrame); clearTimeout(shiftTimer);
    shiftFrame = requestAnimationFrame(() => ctx.figures.forEach((fig) => fig.setShift(k, true)));
    shiftTimer = setTimeout(() => ctx.figures.forEach((fig) => fig.setShift(k, false)), 250);
  }
  const bar = h('div', { class: 'runner-bar' },
    h('label', { class: 'type-filter' }, h('span', {}, tr('runner.taskType')), typeSelect), chips, h('div', { class: 'grow' }), shiftBox,
    h('button', { type: 'button', class: 'btn small', id: 'btn-context', 'aria-pressed': 'false', title: tr('runner.room.title'), onclick: toggleContext }, tr('runner.room')),
    h('button', { type: 'button', class: 'btn small', id: 'btn-lens', 'aria-pressed': String(ctx.lens), title: tr('runner.lens.title'), onclick: toggleLens }, tr('runner.lens')),
    h('button', { type: 'button', class: 'btn small', onclick: () => toggleHelp(), 'aria-label': tr('runner.keys.aria'), title: tr('runner.keys.title') }, tr('runner.keys')));
  // Suspected inconsistencies (tasks/inconsistency.py): a section under the task, and its count among the chips.
  const incSection = inconsistencySection(id);
  incSection.onCount((n) => { if (n !== ctx.inconsistencies) { ctx.inconsistencies = n; renderChips(); } });
  root.replaceChildren(h('div', { class: 'runner' }, bar, stage, keybar, incSection.node));
  document.body.classList.add('runner-page');
  // Buttons must not keep focus: Enter submits the task, it must not re-click the last option.
  root.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setTimeout(() => b.blur(), 0); });

  function syncUrl() {
    const u = new URL(location.href);
    if (ctx.type) u.searchParams.set('type', ctx.type); else u.searchParams.delete('type');
    u.searchParams.delete('task');
    history.replaceState(null, '', u);
  }

  function renderChips() {
    const total = ctx.remaining;
    const build = ctx.cluster && ctx.cluster.available ? h('button', {
      type: 'button', class: `chip link build ${ctx.type === CLUSTER ? 'active' : ''}`,
      title: tr('runner.chip.buildTitle', { n: ctx.cluster.tracks }),
      onclick: () => { ctx.type = ctx.type === CLUSTER ? '' : CLUSTER; typeSelect.value = ctx.type; syncUrl(); ctx.prefetch = null; loadNext(null); },
    }, tr('btn.build')) : null;
    setChildren(chips,
      h('span', { class: 'chip ok', title: tr('runner.chip.answeredTitle') }, tr('runner.chip.answered', { n: ctx.answered })),
      ctx.skipped ? h('span', { class: 'chip', title: tr('runner.chip.skippedTitle') }, tr('runner.chip.skipped', { n: ctx.skipped })) : null,
      h('span', { class: 'chip hot', title: tr('runner.chip.remainingTitle') }, tr('runner.chip.remaining', { n: total === null ? '-' : total })),
      // Build people: screens made on demand from the tracks of the last solve (not a list of tasks), first.
      build,
      Object.entries(ctx.byType).filter(([t, n]) => n && t !== CLUSTER).map(([t, n]) => h('button', {
        type: 'button', class: `chip link ${ctx.type === t ? 'active' : ''}`, title: tr('runner.chip.only', { title: titleOf(t) }),
        onclick: () => { ctx.type = ctx.type === t ? '' : t; typeSelect.value = ctx.type; syncUrl(); ctx.prefetch = null; loadNext(null); },
      }, `${titleOf(t)} ${n}`)),
      ctx.inconsistencies ? h('button', { type: 'button', class: 'chip link warn', title: tr('inc.chipTitle'), onclick: () => incSection.open() },
        tr('inc.chip', { n: ctx.inconsistencies })) : null);
    const known = Object.keys(ctx.byType).filter((t) => ctx.byType[t] && t !== CLUSTER);
    if (ctx.cluster && ctx.cluster.available) known.unshift(CLUSTER);
    if (ctx.type && !known.includes(ctx.type)) known.push(ctx.type);
    setChildren(typeSelect,h('option', { value: '' }, tr('runner.allTypes')), known.map((t) => h('option', { value: t }, t === CLUSTER ? titleOf(t) : `${titleOf(t)} (${ctx.byType[t] || 0})`)));
    typeSelect.value = ctx.type;
  }
  const titleOf = (t) => { const title = ctx.taxonomy[t] ? ctx.taxonomy[t].title : t; return language() === 'en' ? title : trOr(`type.${t}.title`, title); };
  // The question of a task: the task's own where it carries a key; the task type's, translated, where the task
  // only repeats the type's question; else the text as it came.
  const questionOf = (task) => {
    const p = task.payload, general = (ctx.taxonomy[task.type] || {}).question || '';
    if (language() === 'en') return p.question || general;
    if (Array.isArray(p.question_key)) return said(p, 'question');
    return !p.question || p.question === general ? trOr(`type.${task.type}.question`, general) : p.question;
  };

  // ---------------------------------------------------------------- data flow
  function takeCounts(result) {
    if (!result) return;
    if (result.remaining !== undefined) ctx.remaining = result.remaining_by_type && !ctx.type ? Object.entries(result.remaining_by_type).reduce((a, [t, n]) => a + (t === CLUSTER ? 0 : n), 0) : result.remaining;
    if (result.remaining_by_type) ctx.byType = result.remaining_by_type;
    if (result.cluster !== undefined) ctx.cluster = result.cluster;
    incSection.refresh();  // an answer can make or remove a suspicion
    renderChips();
  }

  async function fetchNext(after) {
    const qs = new URLSearchParams();
    if (ctx.type) qs.set('type', ctx.type);
    if (after !== null && after !== undefined) qs.set('after', after);
    // Build people: the server makes the next screen from everything answered so far.
    if (ctx.type === CLUSTER) return api(`/api/datasets/${q}/cluster/next`);
    return api(`/api/datasets/${q}/tasks/next?${qs}`);
  }

  async function loadNext(after, { usePrefetch = false } = {}) {
    let result = null;
    if (usePrefetch && ctx.prefetch && ctx.prefetch.after === after && ctx.prefetch.result.task) {
      result = ctx.prefetch.result;
      fetchNext(after).then(takeCounts).catch(() => {});
    } else {
      stage.classList.add('busy');
      try { result = await fetchNext(after); } catch (e) { stage.classList.remove('busy'); return toast(e.message, 'error'); }
      takeCounts(result);
    }
    ctx.prefetch = null;
    stage.classList.remove('busy');
    if (!result.task) return showEmpty();
    show(result.task);
  }

  async function loadTask(taskId, restoreAnswer) {
    try {
      const task = await api(`/api/datasets/${q}/tasks/${taskId}`);
      show(task, restoreAnswer);
    } catch (e) { toast(e.message, 'error'); }
  }

  async function lookAgain() {
    try {
      const result = await api(`/api/datasets/${q}/cluster/again`, { method: 'POST', body: { user: reviewer() } });
      takeCounts(result);
      if (result.task) show(result.task); else showEmpty();
    } catch (e) { toast(e.message, 'error'); }
  }

  function showEmpty() {
    ctx.current = null; ctx.view = null; ctx.figures.clear(); shiftBox.hidden = true;
    keybar.replaceChildren(h('span', {}, tr('runner.empty.keys')));
    stage.replaceChildren(h('div', { class: 'panel empty' },
      h('h2', {}, ctx.type === CLUSTER ? (ctx.cluster && ctx.cluster.available ? tr('runner.empty.peopleDone') : tr('runner.empty.peopleNone')) : ctx.type ? tr('runner.empty.type', { title: titleOf(ctx.type) }) : tr('runner.empty.none')),
      ctx.type === CLUSTER ? h('p', { class: 'muted' }, ctx.cluster && ctx.cluster.available
        ? tr('runner.empty.peopleDoneText')
        : tr('runner.empty.peopleNoneText')) : null,
      // What was left undecided can be gone through again without a round: what was ruled in or out stays.
      ctx.type === CLUSTER && ctx.cluster && ctx.cluster.available && ctx.cluster.undecided > 0 ? h('p', {},
        h('button', { class: 'btn primary', type: 'button', onclick: lookAgain }, tr('runner.empty.again', { n: ctx.cluster.undecided })),
        h('span', { class: 'muted' }, trn('runner.empty.left', ctx.cluster.undecided, { pass: ctx.cluster.pass > 1 ? tr('runner.empty.afterPass', { n: ctx.cluster.pass }) : '' }))) : null,
      h('p', { class: 'muted' }, tr(worker ? 'runner.empty.sessionWorker' : 'runner.empty.session', { n: ctx.answered })),
      h('p', {}, h('a', { class: 'btn primary', href: backHref }, worker ? tr('runner.back.work') : tr('runner.back.dashboard')),
        ctx.type ? h('button', { class: 'btn', type: 'button', onclick: () => { ctx.type = ''; syncUrl(); loadNext(null); } }, tr('runner.showAll')) : null)));
  }

  function preloadNext(task) {
    if (task.ui === CLUSTER) return;  // the next screen depends on this answer: it is made after it
    fetchNext(task.id).then((result) => {
      if (ctx.current && ctx.current.id === task.id) {
        ctx.prefetch = { after: task.id, result };
        if (result.task) {
          const sizes = plan(result.task);
          allPanels(result.task).slice(0, 24).forEach((panel) => { new Image().src = panelUrl(ctx.id, panel, { w: result.task.ui === 'frame_picker' ? sizes.lo : sizes.lo }); });
        }
      }
    }).catch(() => {});
  }

  // ---------------------------------------------------------------- show a task
  function show(task, restoreAnswer) {
    ctx.current = task; ctx.figures.clear(); closeLightbox();
    // The slider follows raw tracklets: offered where an image shows a detection (not for frame pickers).
    shiftBox.hidden = false; setShift(0);
    shiftBox.hidden = task.ui === 'frame_picker' || !allPanels(task).some((p) => (p.highlight || []).length);
    const builder = BUILDERS[task.ui] || buildUnknown;
    const view = builder(ctx, task, plan(task));
    ctx.view = view;
    ctx.readOnly = !['open', 'answered'].includes(task.status);
    const notes = h('textarea', { id: 'notes', rows: 1, placeholder: tr('runner.notes.placeholder'), 'aria-label': tr('runner.notes'), maxlength: 2000 });
    view.notes = notes;
    const submitBtn = h('button', { type: 'button', class: 'btn primary big', id: 'btn-submit', onclick: submit, disabled: ctx.readOnly, title: tr('runner.submit.title') }, tr('runner.submit'), ' ', h('kbd', {}, 'Enter'));
    const skipBtn = h('button', { type: 'button', class: 'btn', id: 'btn-skip', onclick: skip, disabled: task.status !== 'open', title: tr('runner.skip.title') }, tr('runner.skip'), ' ', h('kbd', {}, 'S'));
    const backBtn = h('button', { type: 'button', class: 'btn', id: 'btn-back', onclick: undo, disabled: !ctx.history.length, title: tr('runner.back.title') }, tr('runner.back'), ' ', h('kbd', {}, 'Bksp'));
    const message = h('div', { class: 'msg-line', id: 'msg-line', role: 'status' });
    view.message = message;
    const t = task.payload;
    const shownTitle = said(t, 'title') || titleOf(task.type);
    const statusText = trOr(`runner.status.${task.status}`, task.status);
    // an evidence line: its label and, where the value is a sentence, the value, by key where the task carries one
    const evidenceLabel = (k) => { const key = (t.evidence_keys || {})[k]; return language() !== 'en' && key ? trOr(key, k.replace(/_/g, ' ')) : k.replace(/_/g, ' '); };
    const evidenceValue = (k, v) => {
      const key = (t.evidence_values || {})[k];
      if (language() !== 'en' && Array.isArray(key)) return trOr(key[0], String(v), filled(key[1]));
      return typeof v === 'number' ? (Number.isInteger(v) ? v : +v.toFixed(3)) : String(v);
    };
    const info = h('header', { class: 'task-info' },
      h('div', { class: 'task-title-row' },
        h('h1', {}, shownTitle),
        h('span', { class: 'chip' }, `#${task.id}`), h('span', { class: 'chip' }, titleOf(task.type)),
        task.status !== 'open' ? h('span', { class: `chip st-${task.status}` }, statusText) : null,
        t.time_seconds !== null && t.time_seconds !== undefined ? h('span', { class: 'chip', title: tr('runner.time.title') }, `t=${fmtDuration(t.time_seconds)}`) : null,
        h('span', { class: 'chip', title: tr('runner.prio.title') }, tr('runner.prio', { n: Number(task.priority).toFixed(1) }))),
      h('p', { class: 'question' }, questionOf(task)),
      t.why ? h('p', { class: 'why' }, h('strong', {}, tr('runner.why')), said(t, 'why')) : null,
      t.evidence && Object.keys(t.evidence).length ? h('dl', { class: 'evidence' }, Object.entries(t.evidence).map(([k, v]) => h('div', {}, h('dt', {}, evidenceLabel(k)), h('dd', {}, evidenceValue(k, v))))) : null,
      task.status !== 'open' ? h('p', { class: 'warn-text' }, ctx.readOnly ? tr('runner.readonly', { status: statusText }) : tr('runner.answeredBy', { who: task.answered_by || tr('runner.someone') })) : null);
    stage.replaceChildren(h('article', { class: `task ui-${task.ui}`, dataset: { taskId: task.id, ui: task.ui } },
      info, view.el,
      h('footer', { class: 'actions' }, view.outcome || null, message, notes, h('div', { class: 'action-buttons' }, backBtn, skipBtn, submitBtn))));
    setChildren(keybar, [...(view.hints || []), ['Enter', tr('runner.hint.submit')], ['S', tr('runner.hint.skip')], ['Bksp', tr('runner.hint.undo')], ['C', tr('runner.hint.room')], ...(shiftBox.hidden ? [] : [[', .', tr('runner.hint.shift')]]), ['/', tr('runner.hint.notes')], ['?', tr('runner.hint.help')]]
      .map(([k, l]) => h('span', { class: 'hint' }, h('kbd', {}, k), ' ', l)));
    const answer = restoreAnswer || (task.status === 'answered' ? task.answer : null);
    if (answer && view.restore) { view.restore(answer); if (answer.notes) notes.value = answer.notes; }
    else if (!answer && task.status === 'open' && view.prefill && task.known_flags) view.prefill(task.known_flags);
    window.scrollTo(0, 0);
    document.title = `#${task.id} ${shownTitle || ''} - Data Engine`;
    if (task.status === 'open' || task.status === 'answered') preloadNext(task);
  }

  function showMessage(text, kind = 'error') {
    const m = ctx.view && ctx.view.message;
    if (!m) return toast(text, kind);
    m.textContent = text; m.className = `msg-line ${kind}`;
    m.classList.remove('shake'); void m.offsetWidth; m.classList.add('shake');
  }

  // ---------------------------------------------------------------- actions
  async function submit() {
    if (!ctx.current || ctx.busy || ctx.readOnly) return;
    const problem = ctx.view.check ? ctx.view.check() : null;
    if (problem) return showMessage(problem);
    const answer = ctx.view.answer();
    answer.notes = ctx.view.notes.value.trim();
    const task = ctx.current;
    ctx.busy = true;
    try {
      await api(`/api/datasets/${q}/tasks/${task.id}/answer`, { method: 'POST', body: { answer, user: reviewer() } });
      ctx.answered++; ctx.history.push({ id: task.id, kind: 'answered' });
      toast(tr('runner.toast.saved', { id: task.id }), 'ok', 1200);
      ctx.busy = false;
      await loadNext(task.id, { usePrefetch: true });
    } catch (e) {
      ctx.busy = false;
      if (e instanceof ApiError && e.status === 409) { toast(e.message, 'error'); await loadNext(task.id); }
      else showMessage(e.message || String(e));
    }
  }

  async function skip() {
    if (!ctx.current || ctx.busy || ctx.current.status !== 'open') return;
    const task = ctx.current;
    ctx.busy = true;
    try {
      await api(`/api/datasets/${q}/tasks/${task.id}/skip`, { method: 'POST' });
      ctx.skipped++; ctx.history.push({ id: task.id, kind: 'skipped' });
      toast(tr('runner.toast.skipped', { id: task.id }), 'info', 1000);
      ctx.busy = false;
      await loadNext(task.id, { usePrefetch: true });
    } catch (e) { ctx.busy = false; toast(e.message, 'error'); }
  }

  async function undo() {
    if (ctx.busy) return;
    const last = ctx.history[ctx.history.length - 1];
    if (!last) return toast(tr('runner.toast.nothingToUndo'), 'info');
    ctx.busy = true;
    try {
      const before = await api(`/api/datasets/${q}/tasks/${last.id}`);
      await api(`/api/datasets/${q}/tasks/${last.id}/reopen`, { method: 'POST', body: { user: reviewer() } });
      ctx.history.pop();
      if (last.kind === 'answered') ctx.answered = Math.max(0, ctx.answered - 1); else ctx.skipped = Math.max(0, ctx.skipped - 1);
      ctx.busy = false;
      const reopened = await api(`/api/datasets/${q}/tasks/${last.id}`);
      show(reopened, before.answer);
      toast(tr('runner.toast.reopened', { id: last.id }), 'info', 1200);
      fetchNext(null).then(takeCounts).catch(() => {});
    } catch (e) { ctx.busy = false; toast(e.message, 'error'); }
  }

  function toggleContext() {
    ctx.context = !ctx.context;
    document.getElementById('btn-context').setAttribute('aria-pressed', String(ctx.context));
    document.getElementById('btn-context').classList.toggle('active', ctx.context);
    ctx.figures.forEach((fig) => fig.setFull(ctx.context));
  }
  function toggleLens() {
    ctx.lens = !ctx.lens; PREF.set('lens', ctx.lens);
    document.getElementById('btn-lens').setAttribute('aria-pressed', String(ctx.lens));
    document.getElementById('btn-lens').classList.toggle('active', ctx.lens);
    hideLens();
  }
  document.getElementById('btn-lens').classList.toggle('active', ctx.lens);

  // ---------------------------------------------------------------- help
  let helpNode = null;
  function toggleHelp(force) {
    if (helpNode) { helpNode.remove(); helpNode = null; if (!force) return; }
    if (force === false) return;
    const rows = [...(ctx.view && ctx.view.help ? ctx.view.help : []), ['Enter', tr('runner.help.submit')], ['S', tr('runner.help.skip')], ['Backspace / Z', tr('runner.help.undo')],
      ['C', tr('runner.help.room')], ['L', tr('runner.help.lens')],
      [', / .', tr('runner.help.shift')], ['/', tr('runner.help.notes')], ['?', tr('runner.help.help')]];
    helpNode = h('div', { class: 'overlay', role: 'dialog', 'aria-label': tr('runner.keys.title'), onclick: () => toggleHelp() },
      h('div', { class: 'help-card', onclick: (e) => e.stopPropagation() }, h('h2', {}, tr('runner.help.title')),
        h('table', {}, rows.map(([k, d]) => h('tr', {}, h('th', {}, h('kbd', {}, k)), h('td', {}, d)))),
        h('p', { class: 'muted' }, tr('runner.help.unsure')),
        h('button', { class: 'btn', type: 'button', onclick: () => toggleHelp() }, tr('runner.close'))));
    document.body.append(helpNode);
  }

  // ---------------------------------------------------------------- keyboard
  document.addEventListener('keydown', (e) => {
    if (document.querySelector('.inc-dialog')) return;  // an item of the inconsistency section is open: the keys are its own
    if (e.ctrlKey || e.metaKey || e.altKey) { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); submit(); } return; }
    const tag = (e.target.tagName || '').toLowerCase();
    const typing = tag === 'input' || tag === 'textarea' || tag === 'select';
    if (e.key === 'Escape') {
      if (lightbox) return closeLightbox();  // the topmost thing only: what was open under the enlarged image stays
      if (closeFlagMenu) closeFlagMenu();
      if (helpNode) return toggleHelp();
      if (typing) e.target.blur();
      return;
    }
    if (typing || lightbox) return;
    if (helpNode && e.key !== '?') return;
    if (ctx.view && ctx.view.onKey && ctx.view.onKey(e)) { e.preventDefault(); return; }
    const key = e.key.toLowerCase();
    if (e.key === 'Enter') { if (tag === 'a') return; e.preventDefault(); submit(); }
    else if (key === 's') { e.preventDefault(); skip(); }
    else if (e.key === 'Backspace' || key === 'z') { e.preventDefault(); undo(); }
    else if (key === 'c') { e.preventDefault(); toggleContext(); }
    else if (key === 'l') { e.preventDefault(); toggleLens(); }
    else if (e.key === ',' || e.key === '.') { e.preventDefault(); setShift(ctx.shift + (e.key === '.' ? 1 : -1)); }
    else if (e.key === '<' || e.key === '>') { e.preventDefault(); setShift(ctx.shift + (e.key === '>' ? 10 : -10)); }
    else if (e.key === ';') { e.preventDefault(); setShift(0); }
    else if (key === '/') { e.preventDefault(); if (ctx.view) ctx.view.notes.focus(); }
    else if (e.key === '?') { e.preventDefault(); toggleHelp(); }
  });

  // ---------------------------------------------------------------- go
  try {
    const first = await fetchNext(null);
    takeCounts(first);
    const wanted = params.get('task');
    if (wanted) await loadTask(Number(wanted));
    else if (first.task) { show(first.task); }
    else showEmpty();
  } catch (e) { stage.replaceChildren(h('div', { class: 'panel error-box', role: 'alert' }, tr('runner.loadError', { message: e.message }))); }
}

// ====================================================================== images
let lightbox = null, lensNode = null;

function hideLens() { if (lensNode) { lensNode.remove(); lensNode = null; } }

function closeLightbox() { if (lightbox) { lightbox.remove(); lightbox = null; } }

// The lightbox has no magnifier, so in both crop and room view the skeleton hides while the cursor is over it.
function openLightbox(ctx, panel, full) {
  closeLightbox();
  let showFull = full;
  const img = h('img', { alt: tr('runner.lightbox.alt') });
  const layer = skeletonLayer(img);
  const stage = h('div', { class: 'lightbox-stage' }, img, layer.svg);
  const set = () => {
    const opts = { w: showFull ? 2400 : 1800, full: showFull };
    layer.load(panelOverlayUrl(ctx.id, panel, opts));
    img.onload = () => layer.ready();
    img.src = panelUrl(ctx.id, panel, opts);
    toggle.textContent = showFull ? tr('runner.lightbox.crop') : tr('runner.lightbox.room');
  };
  const toggle = h('button', { type: 'button', class: 'btn small', onclick: (e) => { e.stopPropagation(); showFull = !showFull; set(); } });
  stage.addEventListener('mousemove', (e) => layer.setHidden(layer.over(e.clientX, e.clientY)));
  stage.addEventListener('mouseleave', () => layer.setHidden(false));
  lightbox = h('div', { class: 'overlay lightbox', role: 'dialog', 'aria-label': tr('runner.lightbox.aria'), onclick: closeLightbox },
    h('div', { class: 'lightbox-bar' }, h('span', {}, tr('runner.lightbox.caption', { camera: panel.camera, frame: panel.frame, label: panel.label || '' })), toggle,
      h('button', { type: 'button', class: 'btn small', onclick: closeLightbox }, tr('runner.close'))), stage);
  set();
  document.body.append(lightbox);
}

// ---- skeleton overlay: panel images are skeleton-free and the skeletons are SVG, so hovering can hide them.
const SVG_NS = 'http://www.w3.org/2000/svg';
function svgEl(tag, attrs) { const n = document.createElementNS(SVG_NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); return n; }

// Same look as render.draw_skeleton: dark halo under a thin coloured line, dots at joints, dashed for projections.
function drawSkeletons(svg, overlay) {
  svg.replaceChildren();
  const [W, H] = overlay.size || [1, 1];
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const t = overlay.thickness || 1, r = overlay.radius || 2, color = overlay.color || '#5ae65a', halo = '#141414';
  for (const sk of overlay.skeletons || []) {
    const P = sk.joints.map((j) => (j ? [j[0] * W, j[1] * H] : null));
    const dash = sk.dashed ? { 'stroke-dasharray': '9 6' } : {};
    for (const [stroke, width] of [[halo, t + 2], [color, t]]) {
      for (const [a, b] of overlay.bones || []) {
        if (P[a] && P[b]) svg.append(svgEl('line', { x1: P[a][0], y1: P[a][1], x2: P[b][0], y2: P[b][1], stroke, 'stroke-width': width, ...dash }));
      }
    }
    for (const p of P) {
      if (!p) continue;
      if (sk.dashed) {
        svg.append(svgEl('circle', { cx: p[0], cy: p[1], r: r + 1, fill: 'none', stroke: halo, 'stroke-width': 1 }));
        svg.append(svgEl('circle', { cx: p[0], cy: p[1], r, fill: 'none', stroke: color, 'stroke-width': 1 }));
      } else {
        svg.append(svgEl('circle', { cx: p[0], cy: p[1], r: r + 1, fill: halo }));
        svg.append(svgEl('circle', { cx: p[0], cy: p[1], r, fill: color }));
      }
    }
  }
}

// Joint bounding boxes ([x0, y0, x1, y1] fractions); "over the skeleton" means inside one (plus a margin).
function skeletonBoxes(overlay) {
  return (overlay.skeletons || []).map((sk) => {
    const js = sk.joints.filter(Boolean);
    if (!js.length) return null;
    const xs = js.map((j) => j[0]), ys = js.map((j) => j[1]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  }).filter(Boolean);
}

// The picture as drawn inside ``img``: images use object-fit: contain, so when CSS gives the element another
// aspect than the picture (width: 100% with a max-height, min-height on a wide crop) the picture is
// letterboxed and centred in it. Offsets are from the element's border box; sizes in CSS pixels.
function pictureRect(img) {
  const w = img.clientWidth, h = img.clientHeight, nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh || !w || !h) return { x: 0, y: 0, width: w, height: h };
  const s = Math.min(w / nw, h / nh), width = nw * s, height = nh * s;
  return { x: img.clientLeft + (w - width) / 2, y: img.clientTop + (h - height) / 2, width, height };
}

// The picture's rectangle in client coordinates (pictureRect moved to the element's place on screen).
function pictureClientRect(img) {
  const r = img.getBoundingClientRect(), p = pictureRect(img);
  return { left: r.left + p.x, top: r.top + p.y, width: p.width, height: p.height };
}

// An SVG skeleton layer kept exactly over the picture in ``img`` (same offset parent). load() fetches the geometry,
// ready() reveals it once the image is shown, over() says whether a client point is on a skeleton (box + margin).
function skeletonLayer(img) {
  const svg = svgEl('svg', { class: 'skel pending', 'aria-hidden': 'true', preserveAspectRatio: 'none' });
  const layer = { svg, overlay: { skeletons: [] }, boxes: [], hidden: false, token: 0 };
  layer.place = () => {
    const p = pictureRect(img);
    svg.style.left = `${img.offsetLeft + p.x}px`; svg.style.top = `${img.offsetTop + p.y}px`;
    svg.style.width = `${p.width}px`; svg.style.height = `${p.height}px`;
  };
  if (window.ResizeObserver) new ResizeObserver(layer.place).observe(img);
  layer.load = (url) => {
    const t = ++layer.token;
    svg.classList.add('pending'); svg.replaceChildren(); layer.overlay = { skeletons: [] }; layer.boxes = []; layer.setHidden(false);
    fetch(url).then((r) => (r.ok ? r.json() : null)).then((data) => {
      if (t !== layer.token || !data) return;
      layer.overlay = data; layer.boxes = skeletonBoxes(data); drawSkeletons(svg, data);
    }).catch(() => { /* no overlay: the image alone is still useful */ });
    return t;
  };
  layer.ready = () => { layer.place(); svg.classList.remove('pending'); };
  layer.setHidden = (value) => { layer.hidden = value; svg.classList.toggle('hidden', value); };
  layer.over = (clientX, clientY, pad = 14) => {
    const r = pictureClientRect(img);
    const x = clientX - r.left, y = clientY - r.top;
    if (x < 0 || y < 0 || x > r.width || y > r.height) return false;
    return layer.boxes.some(([x0, y0, x1, y1]) => x >= x0 * r.width - pad && x <= x1 * r.width + pad && y >= y0 * r.height - pad && y <= y1 * r.height + pad);
  };
  return layer;
}

export function panelFigure(ctx, panel, o = {}) {
  const lo = o.lo || 480, hi = o.hi || 800;
  let full = ctx.context, token = 0;
  // ``shown`` is the panel as displayed: ``panel`` itself, or the same view moved in time by the slider.
  let shown = panel, shift = 0, timeline = null, sharp = true;
  const shiftTag = h('span', { class: 'shift-tag', hidden: true });
  const img = h('img', { alt: tr('runner.fig.alt', { camera: panel.camera, frame: panel.frame, label: panel.label ? ', ' + panel.label : '' }), draggable: 'false', class: 'loading' });
  const layer = skeletonLayer(img), svg = layer.svg;
  const roomBtn = h('button', { type: 'button', class: 'fig-btn', title: tr('runner.fig.room'), 'aria-label': tr('runner.fig.room'), 'aria-pressed': String(full),
    onclick: (e) => { e.stopPropagation(); fig.setFull(!full); } }, '▣');
  const zoomBtn = h('button', { type: 'button', class: 'fig-btn zoom', title: tr('runner.fig.enlarge'), 'aria-label': tr('runner.fig.enlargeAria'), onclick: (e) => { e.stopPropagation(); openLightbox(ctx, shown, full); } }, '⤢');
  const fig = h('figure', { class: `pfig ${o.cls || ''}` }, img, svg, shiftTag, o.noButtons ? null : [roomBtn, zoomBtn]);

  // ``quick``: only the first, smaller image (the slider is moving). ``soft``: keep the image on screen until
  // the new one has arrived, so that stepping through time does not flicker.
  function load({ quick = false, soft = false } = {}) {
    const t = ++token;
    const scale = full ? 1.5 : 1;
    const loW = Math.round((o.lo || lo) * scale);
    const loUrl = panelUrl(ctx.id, shown, { w: loW, full });
    const hiUrl = hi > lo && !quick ? panelUrl(ctx.id, shown, { w: Math.round(hi * scale), full }) : null;
    sharp = !quick;
    if (!soft) img.classList.add('loading');
    img.classList.remove('failed'); img.dataset.res = 'lo';
    layer.load(panelOverlayUrl(ctx.id, shown, { w: loW, full }));
    const pre = new Image();
    pre.onload = () => { if (t === token) { img.dataset.res = 'hi'; img.src = hiUrl; } };
    img.onload = () => {
      img.classList.remove('loading'); layer.place();
      if (t === token) layer.ready();
      if (img.dataset.res === 'lo' && t === token && hiUrl) pre.src = hiUrl;
    };
    img.onerror = () => { img.classList.remove('loading'); img.classList.add('failed'); };
    img.src = loUrl;
  }
  fig.setFull = (value) => { if (value === full) return; full = value; roomBtn.setAttribute('aria-pressed', String(full)); fig.classList.toggle('room', full); load(); };
  if (full) fig.classList.add('room');
  // Time slider: this image ``k`` steps (0.1 s) earlier or later, following the raw tracklet of the
  // panel's detection. Where the raw tracklet has no detection the frame is shown at the spot it is tracked
  // nearest in time, without a skeleton, and marked "not tracked".
  fig.setShift = async (k, quick = false) => {
    shift = k;
    let next = panel, text = '', tracked = true;
    if (k) {
      if (!timeline) timeline = fetch(panelTimelineUrl(ctx.id, panel)).then((r) => (r.ok ? r.json() : { steps: [] })).catch(() => ({ steps: [] }));
      const data = await timeline;
      if (shift !== k) return;  // the slider has moved on
      const steps = data.steps || [];
      if (!steps.length) return;  // nothing to follow (an older server, or no detections): the image stays
      const step = steps.reduce((best, s) => (Math.abs(s.k - k) < Math.abs(best.k - k) ? s : best));  // the recording ends somewhere
      if (step.k) {
        next = { ...panel, frame: step.frame, box: step.box || panel.box, highlight: step.key ? [step.key] : [] };
        tracked = !!step.key || !(panel.highlight || []).length;
        text = `${step.k > 0 ? '+' : '−'}${(Math.abs(step.k) * (data.step_seconds || 0.1)).toFixed(1)} s${tracked ? '' : tr('runner.fig.notTracked')}`;
      }
    }
    shiftTag.textContent = text; shiftTag.hidden = !text;
    fig.classList.toggle('shifted', next !== panel); fig.classList.toggle('untracked', !tracked);
    const same = next === shown || (next.frame === shown.frame && JSON.stringify(next) === JSON.stringify(shown));
    if (same && (quick || sharp)) return;
    shown = next; hideLens();
    load({ quick, soft: true });
  };

  fig.addEventListener('mousemove', (e) => {
    const r = pictureClientRect(img);  // the magnifier follows the picture, not its letterboxed element
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const inside = x >= 0 && y >= 0 && x <= r.width && y <= r.height && !e.target.closest('.fig-btn');
    // Room view: hide the skeleton only while the cursor is over it. Crops keep it; their magnifier is bare.
    if (full) layer.setHidden(inside && layer.over(e.clientX, e.clientY));
    if (o.noLens) return;
    if (!ctx.lens || !inside || !img.complete || img.classList.contains('loading') || img.classList.contains('failed')) return hideLens();
    const Z = 2.6, size = 230;
    if (!lensNode) { lensNode = h('div', { class: 'lens', 'aria-hidden': 'true' }); document.body.append(lensNode); }
    const zoomUrl = panelUrl(ctx.id, shown, { w: 1800, full });
    if (lensNode.dataset.src !== zoomUrl) { lensNode.dataset.src = zoomUrl; lensNode.style.backgroundImage = `url("${zoomUrl}")`; }
    const ox = -(x * Z - size / 2), oy = -(y * Z - size / 2);
    lensNode.style.backgroundSize = `${r.width * Z}px ${r.height * Z}px`;
    lensNode.style.backgroundPosition = `${ox}px ${oy}px`;
    // Room view: the magnifier mirrors the image (skeleton shown unless the cursor is over it).
    let lensSvg = lensNode.firstChild;
    const overlay = layer.overlay;
    if (full && !layer.hidden && overlay.skeletons && overlay.skeletons.length) {
      if (!lensSvg || lensSvg._overlay !== overlay) {
        lensSvg = svgEl('svg', { class: 'skel', preserveAspectRatio: 'none' }); lensSvg._overlay = overlay;
        drawSkeletons(lensSvg, overlay); lensNode.replaceChildren(lensSvg);
      }
      Object.assign(lensSvg.style, { left: `${ox}px`, top: `${oy}px`, width: `${r.width * Z}px`, height: `${r.height * Z}px` });
    } else if (lensSvg) lensNode.replaceChildren();
    const left = e.clientX + 28 + size > innerWidth ? e.clientX - 28 - size : e.clientX + 28;
    const top = Math.min(Math.max(8, e.clientY - size / 2), innerHeight - size - 8);
    lensNode.style.left = `${left}px`; lensNode.style.top = `${top}px`;
  });
  fig.addEventListener('mouseleave', () => { layer.setHidden(false); if (!o.noLens) hideLens(); });
  if (o.clickZoom !== false) fig.addEventListener('click', () => openLightbox(ctx, shown, full));
  ctx.figures.add(fig);
  load();
  if (ctx.shift) fig.setShift(ctx.shift);  // a figure built while the slider is away from the moment
  return fig;
}

const panelRow = (ctx, panels, o) => h('div', { class: 'panel-row' }, (panels || []).map((p) => panelFigure(ctx, p, o)));
const kbd = (k) => h('kbd', {}, k);

// ====================================================================== UI builders
const BUILDERS = {
  strip: buildStrip, reference_candidates: buildReference, decision: buildDecision, frame_picker: buildPicker, cvat: buildCvat,
  cluster: buildCluster,
};

// ---------------------------------------------------------------- strip
// A time-ordered strip of crops of one single-camera tracklet. The answer marks every crop at which a
// different person starts (several are possible), and for a change after the first, optionally who it is: an
// earlier person again, or nobody seen before. Single crops can be taken out: unclear, not a person, two
// people in one pose. (validate.strip_segments mirrors segments() below.)
const STRIP_MARKS = { unclear: ['X', tr('runner.mark.unclear'), tr('runner.mark.unclear.cap')], not_person: ['N', tr('runner.mark.notPerson'), tr('runner.mark.notPerson.cap')],
  mixed: ['M', tr('runner.mark.mixed'), tr('runner.mark.mixed.cap')] };
const PERSON_COLORS = ['', 'var(--diff)', '#e0b34a', '#6fb3ff', '#c58bff', '#5fd3c4', '#ff9d6f', '#9be06f'];

function buildStrip(ctx, task, sizes) {
  const panels = task.payload.panels || [];
  const n = panels.length;
  const s = { switches: new Set(), who: {}, marks: {}, unsureAll: false, mode: 'switch', cursor: Math.min(1, n - 1) };
  function segments() {
    const bounds = [0, ...[...s.switches].sort((a, b) => a - b), n];
    const out = [];
    let following = 2;
    for (let k = 0; k + 1 < bounds.length; k++) {
      const start = bounds[k];
      const earlier = [...new Set(out.map((g) => g.person))];
      const options = k >= 2 ? earlier.filter((person) => person !== out[k - 1].person) : [];
      const said = s.who[start];
      let person, how;
      if (k === 0) { person = 1; how = 'first'; }
      else if (typeof said === 'number' && options.includes(said)) { person = said; how = 'back'; }
      else { person = following++; how = said === 'new' && k >= 2 ? 'new' : 'switch'; }
      out.push({ start, stop: bounds[k + 1], person, said: how, options });
    }
    return out;
  }
  const cards = panels.map((panel, i) => {
    const badge = h('span', { class: 'num-badge' }, i + 1);
    const state = h('span', { class: 'crop-state' });
    const who = h('div', { class: 'crop-who', style: { display: 'flex', gap: '4px', justifyContent: 'center', flexWrap: 'wrap', padding: '0 2px 3px' }, onclick: (e) => e.stopPropagation() });
    const card = h('div', { class: 'crop', role: 'button', tabindex: '0', 'aria-label': tr('runner.strip.crop', { n: i + 1 }),
      onclick: (e) => { if (e.target.closest('.fig-btn')) return; clickCrop(i, e.shiftKey); },
      onkeydown: (e) => { if (e.key === ' ') { e.preventDefault(); clickCrop(i, e.shiftKey); } } },
      panelFigure(ctx, { ...panel, label: panel.label || '' }, { lo: sizes.lo, hi: sizes.hi, clickZoom: false }), badge, state, who);
    card._state = state; card._who = who;
    return card;
  });
  const status = h('div', { class: 'strip-status', 'aria-live': 'polite' });
  const modes = [['switch', tr('runner.strip.mode.switch'), 'B'], ...Object.entries(STRIP_MARKS).map(([kind, [key, , label]]) => [kind, label.toLowerCase(), key])];
  const modeBtns = modes.map(([mode, label, key]) => h('button', { type: 'button', class: 'btn small', 'aria-pressed': 'false', dataset: { mode },
    onclick: () => { s.mode = mode; refresh(); } }, label, ' ', kbd(key)));
  const modeRow = h('div', { class: 'seg', role: 'group', 'aria-label': tr('runner.strip.modeAria') }, h('span', { class: 'muted small', style: { alignSelf: 'center', marginRight: '6px' } }, tr('runner.strip.clickMarks')), modeBtns);
  const resetBtn = h('button', { type: 'button', class: 'btn', onclick: () => { s.switches.clear(); s.who = {}; s.unsureAll = false; refresh(); } }, tr('runner.strip.allSame'), ' ', kbd('0'));
  const unsureBtn = h('button', { type: 'button', class: 'btn', 'aria-pressed': 'false', onclick: () => toggleUnsure() }, tr('runner.strip.unsure'), ' ', kbd('U'));

  function toggleUnsure() { s.unsureAll = !s.unsureAll; if (s.unsureAll) { s.switches.clear(); s.who = {}; } refresh(); }
  function toggleSwitch(i) {
    if (i === 0) { toast(tr('runner.strip.firstIsReference'), 'info'); return; }
    if (s.switches.has(i)) { s.switches.delete(i); delete s.who[i]; } else s.switches.add(i);
    s.unsureAll = false;
  }
  function toggleMark(i, kind) { if (s.marks[i] === kind) delete s.marks[i]; else s.marks[i] = kind; }
  function clickCrop(i, shift) {
    s.cursor = i;
    if (shift) toggleMark(i, 'unclear'); else if (s.mode === 'switch') toggleSwitch(i); else toggleMark(i, s.mode);
    refresh();
  }
  // Who the person is that starts at a change after the first: cycles not said -> an earlier person -> new.
  function cycleWho(i) {
    const seg = segments().find((g) => i >= g.start && i < g.stop);
    if (!seg || !seg.options.length) { toast(tr('runner.strip.onlyLater'), 'info', 1800); return; }
    const choices = [undefined, ...seg.options, 'new'];
    const next = choices[(choices.indexOf(s.who[seg.start]) + 1) % choices.length];
    if (next === undefined) delete s.who[seg.start]; else s.who[seg.start] = next;
  }
  const personText = (g) => tr(g.said === 'back' ? 'runner.strip.personAgain' : g.said === 'new' ? 'runner.strip.personNew' : 'runner.strip.person', { n: g.person });
  function refresh() {
    const segs = segments();
    cards.forEach((card, i) => {
      const seg = segs.find((g) => i >= g.start && i < g.stop);
      const mark = s.marks[i], starts = seg.start === i && seg.said !== 'first';
      const color = PERSON_COLORS[(seg.person - 1) % PERSON_COLORS.length];
      card.classList.toggle('unclear', !!mark); card.classList.toggle('cursor', s.cursor === i);
      card.style.borderColor = mark || s.cursor === i ? '' : color;
      card.style.boxShadow = starts ? `0 0 0 3px ${color || 'var(--line2)'}` : '';
      card._state.style.color = mark ? '' : color;
      card._state.textContent = mark ? STRIP_MARKS[mark][1] : !s.switches.size ? (i === 0 ? tr('runner.strip.reference') : tr('runner.strip.same')) : starts ? tr('runner.strip.startsHere', { who: personText(seg) }) : personText(seg);
      card.setAttribute('aria-pressed', String(s.switches.has(i)));
      const choices = starts && seg.options.length ? [...seg.options.map((person) => [person, tr('runner.strip.personAgain', { n: person })]), ['new', tr('runner.strip.notSeenBefore')], [undefined, tr('runner.strip.notSaid')]] : [];
      setChildren(card._who, choices.map(([value, label]) => h('button', { type: 'button', class: `btn small ${s.who[i] === value ? 'active' : ''}`, 'aria-pressed': String(s.who[i] === value),
        onclick: (e) => { e.stopPropagation(); if (value === undefined) delete s.who[i]; else s.who[i] = value; refresh(); } }, label)));
    });
    modeBtns.forEach((b) => { const on = b.dataset.mode === s.mode; b.setAttribute('aria-pressed', String(on)); b.classList.toggle('active', on); });
    unsureBtn.setAttribute('aria-pressed', String(s.unsureAll)); unsureBtn.classList.toggle('active', s.unsureAll);
    const counts = {};
    Object.values(s.marks).forEach((kind) => { counts[kind] = (counts[kind] || 0) + 1; });
    const marked = Object.entries(counts).map(([kind, c]) => `${c} ${STRIP_MARKS[kind][1]}`).join(', ');
    const people = new Set(segs.map((g) => g.person)).size;
    const unsaid = segs.some((g) => g.options.length && g.said === 'switch');
    status.className = `strip-status ${s.unsureAll ? 'unsure' : s.switches.size ? 'break' : 'same'}`;
    status.textContent = (s.unsureAll ? tr('runner.strip.answer.unsure')
      : !s.switches.size ? tr('runner.strip.answer.same')
        : trn('runner.strip.answer.changes', s.switches.size, { people, orFewer: unsaid ? tr('runner.strip.orFewer') : '',
          list: segs.map((g) => (g.stop - g.start > 1 ? tr('runner.strip.crops', { a: g.start + 1, b: g.stop, who: personText(g) }) : tr('runner.strip.cropOne', { a: g.start + 1, who: personText(g) }))).join('; ') })
          + (unsaid ? tr('runner.strip.sayWho') : ''))
      + (marked ? tr('runner.takenOut', { list: marked }) : '');
  }
  const el = h('section', { class: 'strip-ui' },
    h('div', { class: 'strip-grid', style: { '--min': n <= 4 ? '260px' : n <= 8 ? '190px' : '140px' } }, cards),
    h('div', { class: 'strip-controls' }, status, resetBtn, unsureBtn),
    h('div', { class: 'strip-controls' }, modeRow));
  refresh();
  const indices = (kind) => Object.keys(s.marks).filter((i) => s.marks[i] === kind).map(Number).sort((a, b) => a - b);
  return {
    el,
    hints: [['2-9', tr('runner.strip.hint.digits')], ['0', tr('runner.strip.hint.allSame')], ['U', tr('runner.hint.unsure')], ['←→', tr('runner.strip.hint.move')], ['B', tr('runner.strip.hint.change')], ['W', tr('runner.strip.hint.who')], ['X N M', tr('runner.strip.hint.marks')], ['Shift+click', tr('runner.mark.unclear')]],
    help: [['2 ... 9', tr('runner.strip.help.digits')], ['← → / B', tr('runner.strip.help.move')],
      ['W', tr('runner.strip.help.who')],
      ['X / N / M', tr('runner.strip.help.marks')], ['0', tr('runner.strip.help.reset')], ['U', tr('runner.strip.help.unsure')], ['Shift+click', tr('runner.strip.help.shiftClick')]],
    onKey(e) {
      if (/^[0-9]$/.test(e.key) && !e.shiftKey) {
        if (e.key === '0') { s.switches.clear(); s.who = {}; s.unsureAll = false; refresh(); return true; }
        const i = Number(e.key) - 1;
        if (i < n) { toggleSwitch(i); s.cursor = i; refresh(); }
        return true;
      }
      const k = e.key.toLowerCase();
      if (e.key === 'ArrowRight') { s.cursor = Math.min(n - 1, s.cursor + 1); refresh(); return true; }
      if (e.key === 'ArrowLeft') { s.cursor = Math.max(0, s.cursor - 1); refresh(); return true; }
      if (k === 'b') { toggleSwitch(s.cursor); refresh(); return true; }
      if (k === 'w') { cycleWho(s.cursor); refresh(); return true; }
      const kind = { x: 'unclear', n: 'not_person', m: 'mixed' }[k];
      if (kind) { toggleMark(s.cursor, kind); refresh(); return true; }
      if (k === 'u') { toggleUnsure(); return true; }
      return false;
    },
    check() {
      // A server from before several changes and the new marks existed would refuse them or lose them.
      const needs = s.switches.size > 1 || Object.values(s.marks).some((kind) => kind !== 'unclear');
      if (needs && (ctx.answerModel || 1) < 5) return tr('runner.oldServer');
      return null;
    },
    answer() {
      const switches = [...s.switches].sort((a, b) => a - b);
      const who = {};
      segments().forEach((g) => { if (g.said === 'back') who[g.start] = g.person; else if (g.said === 'new') who[g.start] = 'new'; });
      return { verdict: switches.length ? 'break' : s.unsureAll ? 'unclear' : 'continuous', switches, first_different: switches.length ? switches[0] : null, who,
        unclear: indices('unclear'), not_person: indices('not_person'), mixed: indices('mixed') };
    },
    restore(a) {
      const switches = a.verdict !== 'break' ? [] : a.switches || (a.first_different !== null && a.first_different !== undefined ? [a.first_different] : []);
      s.switches = new Set(switches); s.who = {};
      for (const [i, value] of Object.entries(a.who || {})) s.who[Number(i)] = value;
      s.unsureAll = a.verdict === 'unclear'; s.marks = {};
      for (const kind of Object.keys(STRIP_MARKS)) (a[kind] || []).forEach((i) => { s.marks[i] = kind; });
      refresh();
    },
  };
}

// ---------------------------------------------------------------- groups of images: reference + candidates
// Any image can be flagged. Four flags take the image out of its group - the answer then applies to the
// images that remain - and 'bad pose' leaves it in and reports the keypoints (taxonomy.IMAGE_FLAGS).
// 'Unsure' records nothing about the image: too little is visible to tell whether it belongs.
const IMAGE_FLAGS = [
  ['other_person', 'X', tr('runner.flag.other.cap'), tr('runner.flag.other.hint')],
  ['mixed', 'M', tr('runner.mark.mixed.cap'), tr('runner.flag.mixed.hint')],
  ['not_person', 'N', tr('runner.mark.notPerson.cap'), tr('runner.flag.notPerson.hint')],
  ['unsure', 'Q', tr('runner.unsure.cap'), tr('runner.flag.unsure.hint')],
];
const FLAG_KEYS = { x: 'other_person', m: 'mixed', n: 'not_person', q: 'unsure' };
const FLAG_TEXT = { other_person: tr('runner.flag.other'), mixed: tr('runner.mark.mixed'), not_person: tr('runner.mark.notPerson'), unsure: tr('runner.hint.unsure') };
let closeFlagMenu = null;
// A click that closes the enlarged image is not a click on the page under it.
document.addEventListener('click', (e) => { if (closeFlagMenu && !(e.target.closest && e.target.closest('.lightbox'))) closeFlagMenu(); });

function buildReference(ctx, task, sizes) {
  const p = task.payload;
  // A cross-camera match created before the engine merged them can offer one track twice (two components of one
  // identity): shown once, with the images of both. The answer still covers every entry (see answer()).
  const repeats = {};  // id of the entry that is shown -> ids of its repeats
  const candidates = (p.candidates || []).reduce((shown, c) => {
    const first = task.type === 'cross_view_match' && Number.isInteger(c.track) && c.track >= 0 ? shown.find((o) => o.track === c.track) : null;
    if (!first) return shown.concat([{ ...c }]);
    const have = new Set((first.panels || []).map((q) => q.highlight && q.highlight[0]));
    first.panels = (first.panels || []).concat((c.panels || []).filter((q) => !have.has(q.highlight && q.highlight[0])));
    (repeats[String(first.id)] = repeats[String(first.id)] || []).push(String(c.id));
    return shown;
  }, []);
  const ref = p.reference || null;
  const refId = ref ? String(ref.id || 'A') : 'A';
  // What is asked: 'match' (is each candidate the reference's person), 'person' (is the reference a real
  // person), 'duplicate' (two poses: one person or two). Older payloads do not say; the task type does.
  const mode = p.mode || (task.type === 'detection_triage' || !candidates.length ? 'person' : task.type === 'pose_ownership' ? 'duplicate' : 'match');
  // A swap check always takes several: both candidates can show the reference's person (two tracks on one person).
  const isSwap = task.type === 'swap_check' || candidates.some((c) => c.continuation);
  // A cross-camera match takes several too (2026-11-25), also when it was built before and says it does not.
  const multiple = isSwap || task.type === 'cross_view_match' || (p.multiple !== undefined ? !!p.multiple : task.type === 'reidentify');
  // each pair with the key of its reason, where the task carries one (a list beside the pairs: cannot_both_keys)
  const cannotBoth = (p.cannot_both || []).map((pair, i) => ({ ...pair, why_key: (p.cannot_both_keys || [])[i] }));
  const texts = p.texts || {};
  const keyOf = (panel) => (panel.highlight && panel.highlight[0]) || null;
  const groups = {};
  if (ref) groups[refId] = (ref.panels || []).map(keyOf).filter(Boolean);
  candidates.forEach((c) => { groups[String(c.id)] = (c.panels || []).map(keyOf).filter(Boolean); });
  // Images shown for comparison (a swap check's "other person before") are a track too: they can be flagged.
  const CONTEXT = 'context';
  const contextKeys = (p.context_panels || []).map(keyOf).filter(Boolean);
  if (contextKeys.length) groups[CONTEXT] = contextKeys;
  const ids = candidates.map((c) => String(c.id));
  const s = { images: {}, values: Object.fromEntries(ids.map((id) => [id, null])), verdict: null, better: null, otherBefore: null };
  // A candidate the engine pre-selects (payload.preselect: an evidence class whose answer has always been this
  // one). The answer is set on the screen and said so; the reviewer confirms with Enter or changes it.
  const offered = Object.fromEntries(Object.entries((p.preselect || {}).candidates || {}).filter(([id]) => ids.includes(String(id))).map(([id, v]) => [String(id), v]));
  const preselect = Object.keys(offered).length ? p.preselect : null;
  if (preselect && task.status === 'open') Object.assign(s.values, offered);
  const preKept = () => !!preselect && Object.entries(offered).every(([id, v]) => alive(id) && s.values[id] === v);
  const flagOf = (key) => (s.images[key] || {}).exclude || null;
  const kept = (gid) => (groups[gid] || []).filter((key) => !flagOf(key));
  // No image of the group is left to judge and at least one was left out as unsure: that group counts as "unsure".
  const unsureOnly = (gid) => !kept(gid).length && (groups[gid] || []).some((key) => flagOf(key) === 'unsure');
  // Swap check: the track that should continue the reference (stay), the other track (other), and the other
  // track just before the moment - asked about only when the reference is both candidates.
  const stay = isSwap ? candidates.find((c) => c.continuation) || null : null;
  const other = isSwap ? candidates.find((c) => !c.continuation) || null : null;
  const beforeKeys = ((p.other_before || {}).keys || (p.context_panels || []).map(keyOf).filter(Boolean));
  const otherBefore = isSwap && other && beforeKeys.length ? { track: (p.other_before || {}).track ?? other.track } : null;
  const bothSame = () => isSwap && ids.filter((id) => kept(id).length && kept(refId).length && s.values[id] === 'same').length > 1;
  // The follow-up about the other track before the moment needs an image of it left to judge.
  const beforeAlive = () => beforeKeys.some((key) => !flagOf(key));
  const refAlive = () => !ref || kept(refId).length > 0;
  const alive = (id) => refAlive() && kept(id).length > 0;
  const conflict = () => cannotBoth.find((pair) => pair.ids.every((id) => alive(String(id)) && s.values[String(id)] === 'same')) || null;

  // ---- images and their flags
  const tiles = [];
  const carried = {};  // flags pre-set from the person's answers to other tasks that show the same image
  const isCarried = (key) => { const c = carried[key], f = s.images[key] || {}; return !!c && (f.exclude || null) === c.exclude && !!f.bad_pose === c.bad_pose; };
  let menu = null, hovered = null;
  const closeMenu = () => { if (menu) { menu.remove(); menu = null; } };
  closeFlagMenu = closeMenu;
  const entry = (key) => (s.images[key] = s.images[key] || { exclude: null, bad_pose: false });
  function setFlag(key, flag) {
    const e = entry(key);
    e.exclude = e.exclude === flag ? null : flag;
    if (e.exclude === 'mixed' || e.exclude === 'not_person') e.bad_pose = false;
    refresh();
  }
  function toggleBad(key) {
    const e = entry(key);
    if (e.exclude === 'mixed' || e.exclude === 'not_person') return;
    e.bad_pose = !e.bad_pose;
    refresh();
  }
  function openMenu(key, gid, wrap) {
    const again = menu && menu.dataset.key === key;
    closeMenu();
    if (again) return;
    const cur = s.images[key] || {};
    const alone = (groups[gid] || []).length < 2;
    const item = (label, hint, on, act, k) => h('button', { type: 'button', class: `flag-item ${on ? 'on' : ''}`, role: 'menuitemcheckbox', 'aria-checked': String(!!on),
      onclick: (e) => { e.stopPropagation(); act(); closeMenu(); } }, h('span', { class: 'flag-label' }, label), h('span', { class: 'flag-hint' }, hint), h('kbd', {}, k));
    menu = h('div', { class: 'flag-menu', role: 'menu', dataset: { key }, onclick: (e) => e.stopPropagation() },
      h('div', { class: 'flag-head' }, tr('runner.flag.head')),
      IMAGE_FLAGS.filter(([flag]) => !(flag === 'other_person' && alone)).map(([flag, k, label, hint]) => item(label, hint, cur.exclude === flag, () => setFlag(key, flag), k)),
      h('div', { class: 'flag-head' }, tr('runner.flag.keep')),
      item(tr('runner.flag.badPose.cap'), tr('runner.flag.badPose.hint'), !!cur.bad_pose, () => toggleBad(key), 'P'));
    wrap.append(menu);
  }
  function tile(panel, gid) {
    const key = keyOf(panel);
    const fig = panelFigure(ctx, panel, { lo: sizes.lo, hi: sizes.hi });
    if (!key) return fig;
    const state = h('div', { class: 'img-state' });
    const flagBtn = h('button', { type: 'button', class: 'flag-btn', title: tr('runner.flag.imageTitle'), 'aria-label': tr('runner.flag.imageAria'), 'aria-haspopup': 'menu',
      onclick: (e) => { e.stopPropagation(); openMenu(key, gid, wrap); } }, '⚑');
    const wrap = h('div', { class: 'img-tile', dataset: { key } }, fig, flagBtn, state);
    wrap.addEventListener('mouseenter', () => { hovered = { key, gid }; });
    wrap.addEventListener('mouseleave', () => { if (hovered && hovered.key === key) hovered = null; });
    tiles.push({ key, gid, wrap, state });
    return wrap;
  }
  const images = (panels, gid) => h('div', { class: 'panel-row' }, (panels || []).map((panel) => tile(panel, gid)));

  // ---- answers
  const LABEL = mode === 'duplicate' ? { same: tr('runner.ref.onePerson'), different: tr('runner.ref.twoPeople'), unsure: tr('runner.unsure.cap') }
    : { same: tr('runner.ref.same'), different: tr('runner.ref.different'), unsure: tr('runner.unsure.cap') };
  const CYCLE = [null, 'same', 'different', 'unsure'];
  const cardEls = candidates.map((c, idx) => {
    const id = String(c.id);
    const buttons = ['same', 'different', 'unsure'].map((v) => h('button', { type: 'button', class: `choice ${v}`, 'aria-pressed': 'false', dataset: { value: v },
      onclick: () => { s.values[id] = s.values[id] === v ? null : v; refresh(); } }, LABEL[v]));
    const note = h('span', { class: 'muted small' });
    const preNote = preselect && id in offered ? h('div', { class: 'preselect-note', role: 'note' }) : null;
    const card = h('div', { class: 'cand', dataset: { cand: id } },
      preNote,
      h('div', { class: 'cand-head' }, h('span', { class: 'num-badge' }, idx + 1), h('strong', {}, `${id}`), h('span', { class: 'muted cap' }, said(c, 'caption') || ''),
        c.track !== null && c.track !== undefined ? h('span', { class: 'chip small' }, tr('runner.track', { n: c.track })) : null),
      images(c.panels, id),
      h('div', { class: 'cand-controls' }, h('div', { class: 'seg', role: 'group', 'aria-label': tr('runner.ref.isSameAria', { id, ref: refId }) }, buttons), note));
    card._buttons = buttons; card._note = note; card._pre = preNote;
    return card;
  });
  const verdictBtns = mode !== 'person' ? [] : [['person', tr('runner.ref.realPerson'), 'same'], ['not_person', tr('runner.mark.notPerson.cap'), 'different'], ['unsure', tr('runner.unsure.cap'), 'unsure']].map(([v, label, cls]) =>
    h('button', { type: 'button', class: `choice ${cls}`, 'aria-pressed': 'false', dataset: { value: v }, onclick: () => { s.verdict = s.verdict === v ? null : v; refresh(); } }, label));
  // Better, in order: the box holds the whole person and no one else; then, if both do, the better keypoints.
  const betterHint = tr('runner.ref.betterHint');
  // The letter of a pose's label chooses it, while the row is shown. A label whose letter this view already uses
  // (X M N Q P flag an image, U is unsure; the runner has S Z C L) is not offered: those keys keep their meaning.
  const betterKey = (label) => { const k = String(label).toLowerCase(); return k.length === 1 && /[a-z]/.test(k) && !'xmnqpuszcl'.includes(k) ? k : null; };
  const betterKeys = {};
  const betterBtns = mode !== 'duplicate' || !ids.length ? [] : [[refId, tr('runner.ref.isBetter', { id: refId })], [ids[0], tr('runner.ref.isBetter', { id: ids[0] })], ['equal', tr('runner.ref.noDifference')]].map(([v, label]) => {
    const k = v === 'equal' ? null : betterKey(v);
    if (k && !(k in betterKeys)) betterKeys[k] = v;
    return h('button', { type: 'button', class: 'choice better', 'aria-pressed': 'false', title: k ? tr('runner.ref.betterKey', { hint: betterHint, key: k.toUpperCase() }) : betterHint, dataset: { value: v }, onclick: () => { s.better = v; refresh(); } },
      label, betterKeys[k] === v ? [' ', h('kbd', {}, k.toUpperCase())] : null);
  });
  const betterKeyList = Object.keys(betterKeys).map((k) => k.toUpperCase()).join(' / ');
  const betterRow = betterBtns.length ? h('div', { class: 'better-row' }, h('span', {}, tr('runner.ref.whichBetter')),
    h('div', { class: 'seg', role: 'group', 'aria-label': tr('runner.ref.whichBetterAria') }, betterBtns),
    h('div', { class: 'better-hint muted' }, betterHint)) : null;
  const beforeBtns = !otherBefore ? [] : [['same', tr('runner.ref.samePerson'), 'same'], ['different', tr('runner.flag.other.cap'), 'different'], ['unsure', tr('runner.unsure.cap'), 'unsure']].map(([v, label, cls]) =>
    h('button', { type: 'button', class: `choice ${cls}`, 'aria-pressed': 'false', dataset: { value: v }, onclick: () => { s.otherBefore = s.otherBefore === v ? null : v; refresh(); } }, label));
  const beforeRow = beforeBtns.length ? h('div', { class: 'better-row' }, h('span', {}, tr('runner.swap.beforeQuestion', { ref: refId, b: otherBefore.track })),
    h('div', { class: 'seg', role: 'group', 'aria-label': tr('runner.swap.beforeAria', { b: otherBefore.track }) }, beforeBtns)) : null;
  const status = h('div', { class: 'cand-status', 'aria-live': 'polite' });

  // Swap check: what the two answers do together. Returns [text, what is still missing].
  function swapOutcome(live) {
    const a = stay ? stay.track : '?', b = other ? other.track : '?';
    const vStay = stay && live.includes(String(stay.id)) ? s.values[String(stay.id)] : null;
    const vOther = other && live.includes(String(other.id)) ? s.values[String(other.id)] : null;
    if (vStay === 'same' && vOther === 'same') {
      const w = { ref: refId, a, b };
      const head = tr('runner.swap.both', w);
      if (!otherBefore) return [`${head}${tr('runner.swap.both.joined', w)}`, null];
      if (!beforeAlive()) return [`${head}${tr('runner.swap.both.noImage', w)}`, null];
      if (!s.otherBefore) return [null, tr('runner.swap.both.ask', w)];
      if (s.otherBefore === 'same') return [`${head}${tr('runner.swap.both.same', w)}`, null];
      if (s.otherBefore === 'different') return [`${head}${tr('runner.swap.both.different', w)}`, null];
      return [`${head}${tr('runner.swap.both.unsure', w)}`, null];
    }
    const w = { ref: refId, a, b };
    if (vStay === 'same') return [tr('runner.swap.none', w), null];
    if (vOther === 'same') return [vStay === 'different' ? tr('runner.swap.swap', w) : tr('runner.swap.continues', w), null];
    if (vStay === 'different') return [vOther === 'different' || !other ? tr('runner.swap.neither', w) : tr('runner.swap.cutOnly', w), null];
    return [tr('runner.ref.staysOpenDifferent'), null];
  }

  const fill = (text, who, n) => String(text || '').replace('{ref}', refId).replace('{ids}', who || '').replace('{n}', n === undefined ? '' : n);
  // What this answer will do, in words; `warn` is what still has to be answered before it can be sent.
  function summary() {
    const told = [];
    let warn = null;
    for (const t of tiles) if (flagOf(t.key) === 'other_person' && !kept(t.gid).length) warn = tr('runner.ref.otherNeedsOne', { id: t.gid });
    if (!warn && !refAlive()) told.push(unsureOnly(refId) ? tr('runner.ref.noRefUnsure', { ref: refId }) : tr('runner.ref.noRef', { ref: refId }));
    else if (!warn && mode === 'person') {
      if (s.verdict === 'person') told.push(said(texts, 'person') || tr('runner.ref.isPerson'));
      else if (s.verdict === 'not_person') told.push(said(texts, 'not_person') || tr('runner.ref.isNotPerson'));
      else if (s.verdict === 'unsure') told.push(tr('runner.ref.personUnsure'));
      else warn = tr('runner.ref.personAsk');
    } else if (!warn) {
      const live = ids.filter((id) => kept(id).length);
      const undecided = live.filter((id) => !s.values[id]);
      const sames = live.filter((id) => s.values[id] === 'same');
      const clash = conflict();
      // Contradicting the tracks is allowed - a track can be wrong - and said, not refused.
      if (clash) told.push(tr('runner.ref.clash', { ids: clash.ids.join(tr('runner.and')), ref: refId, why: (said(clash, 'why') || '').replace(/: two people$/, '') }));
      if (!multiple && sames.length > 1) warn = tr('runner.ref.onlyOne', { ref: refId, ids: sames.join(', ') });
      else if (undecided.length) warn = trn('runner.ref.needAnswer', undecided.length, { ids: undecided.join(', ') });
      else if (!live.length) told.push(ids.some(unsureOnly) ? tr('runner.ref.noCandUnsure') : tr('runner.ref.noCand'));
      else if (isSwap) {
        const [text, missing] = swapOutcome(live);
        if (missing) warn = missing; else told.push(text);
      } else if (mode === 'duplicate') {
        const v = s.values[live[0]];
        if (v === 'same') told.push(`${said(texts, 'same') || tr('runner.ref.dupSame')}${s.better && s.better !== 'equal' ? tr('runner.ref.poseUsed', { id: s.better }) : ''}`);
        else told.push(v === 'different' ? (said(texts, 'different') || tr('runner.ref.dupDifferent')) : tr('runner.ref.dupUnsure'));
      } else if (sames.length) {
        const special = sames.map((id) => said(candidates.find((c) => String(c.id) === id), 'if_same')).filter(Boolean);
        told.push((preKept() ? tr('runner.ref.preKept') : '') + (clash ? tr('runner.ref.recordedSame', { ref: refId, ids: sames.join(tr('runner.and')) }) : special.length ? special.join(' ') : fill(said(texts, 'same') || tr('runner.ref.isIds'), sames.join(tr('runner.and')))));
      } else if (live.every((id) => s.values[id] === 'different') && ids.some(unsureOnly)) {
        told.push(tr('runner.ref.unsureKeepsOpen'));
      } else if (live.every((id) => s.values[id] === 'different')) {
        told.push(p.more_candidates ? fill(said(texts, 'none_more') || tr('runner.ref.noneOfThese'), '', p.more_candidates) : fill(said(texts, 'none_closed') || tr('runner.ref.noneOfThese')));
      } else told.push(tr('runner.ref.staysOpenDifferent'));
    }
    const counts = {};
    let bad = 0;
    Object.values(s.images).forEach((f) => { if (f.exclude) counts[f.exclude] = (counts[f.exclude] || 0) + 1; if (f.bad_pose) bad++; });
    const out = Object.entries(counts).map(([flag, n]) => `${n} ${FLAG_TEXT[flag]}`);
    if (out.length) told.push(tr('runner.takenOut', { list: out.join(', ') }).trim());
    if (bad) told.push(trn('runner.badPoses', bad).trim());
    const again = Object.keys(carried).filter(isCarried).length;
    if (again) told.push(trn('runner.ref.carried', again));
    return { warn, text: told.join(' ') };
  }

  function refresh() {
    tiles.forEach((t) => {
      const f = s.images[t.key] || {};
      t.wrap.classList.toggle('out', !!f.exclude);
      t.wrap.classList.toggle('bad', !!f.bad_pose);
      t.wrap.classList.toggle('flagged', !!(f.exclude || f.bad_pose));
      t.state.textContent = [f.exclude ? FLAG_TEXT[f.exclude] : null, f.bad_pose ? tr('runner.flag.badPose') : null].filter(Boolean).join(' + ')
        + (isCarried(t.key) ? tr('runner.ref.saidIn', { id: carried[t.key].task }) : '');
      t.wrap.classList.toggle('carried', isCarried(t.key));
    });
    candidates.forEach((c, i) => {
      const id = String(c.id), card = cardEls[i], live = alive(id), v = live ? s.values[id] : null;
      card.className = `cand ${v ? 'v-' + v : live ? 'undecided' : 'void'}`;
      card._buttons.forEach((b) => { const on = b.dataset.value === v; b.setAttribute('aria-pressed', String(on)); b.classList.toggle('on', on); b.disabled = !live; });
      card._note.textContent = live ? '' : kept(id).length ? tr('runner.ref.nothingLeftOfRef', { ref: refId }) : unsureOnly(id) ? tr('runner.ref.allUnsure') : tr('runner.ref.noImageLeft');
      if (card._pre) {
        const keptHere = live && v === offered[id];
        card._pre.classList.toggle('changed', !keptHere);
        setChildren(card._pre, h('strong', {}, keptHere ? tr('runner.pre.kept', { answer: LABEL[offered[id]].toLowerCase() }) : tr('runner.pre.changed', { answer: LABEL[offered[id]].toLowerCase() })),
          tr('runner.pre.why', { why: said(preselect, 'why') || tr('runner.pre.whyDefault') }),
          keptHere ? h('span', {}, tr('runner.pre.check'), kbd('Enter'), tr('runner.pre.confirm')) : null);
      }
    });
    verdictBtns.forEach((b) => { const on = b.dataset.value === s.verdict; b.setAttribute('aria-pressed', String(on)); b.classList.toggle('on', on); b.disabled = !refAlive(); });
    if (betterRow) {
      betterRow.hidden = !(ids.length && alive(ids[0]) && s.values[ids[0]] === 'same');
      betterBtns.forEach((b) => { const on = b.dataset.value === (s.better || 'equal'); b.setAttribute('aria-pressed', String(on)); b.classList.toggle('on', on); });
    }
    if (beforeRow) {
      beforeRow.hidden = !(bothSame() && beforeAlive());
      beforeBtns.forEach((b) => { const on = b.dataset.value === s.otherBefore; b.setAttribute('aria-pressed', String(on)); b.classList.toggle('on', on); });
    }
    if (refCard) refCard.classList.toggle('bad', !refAlive());
    const { warn, text } = summary();
    status.className = `cand-status ${warn ? 'warn' : 'ok'}`;
    status.textContent = warn || text;
  }

  const refCard = ref ? h('div', { class: 'ref-card' },
    h('div', { class: 'cand-head' }, h('span', { class: 'ref-badge' }, refId), h('strong', {}, tr('runner.reference')), h('span', { class: 'muted cap' }, said(ref, 'caption') || '')),
    verdictBtns.length ? h('div', { class: 'cand-controls verdict' }, h('div', { class: 'seg', role: 'group', 'aria-label': tr('runner.ref.realPersonAria') }, verdictBtns)) : null,
    images(ref.panels, refId),
    (p.context_panels || []).length ? h('div', { class: 'context-block' }, h('div', { class: 'muted small' }, (beforeRow ? tr('runner.ref.contextAsked', { ref: refId }) : tr('runner.ref.context')) + (contextKeys.length ? tr('runner.ref.contextFlag') : '')), contextKeys.length ? images(p.context_panels, CONTEXT) : panelRow(ctx, p.context_panels, { lo: sizes.lo, hi: sizes.hi }), beforeRow) : null) : null;
  if (betterRow && cardEls.length) cardEls[0].append(betterRow);  // right under the answer it belongs to
  const el = h('section', { class: `ref-ui ${ref ? '' : 'no-ref'} ${ids.length ? '' : 'no-cand'}`, style: { '--cols': Math.min(candidates.length, 3) } },
    refCard, ids.length ? h('div', { class: 'cand-grid' }, cardEls) : null);
  refresh();

  const cycle = (i) => { const id = ids[i]; if (!alive(id)) return; s.values[id] = CYCLE[(CYCLE.indexOf(s.values[id]) + 1) % CYCLE.length] || 'same'; refresh(); };
  const only = (i) => { // Shift+digit: this one is the person, every other undecided candidate is not
    const id = ids[i];
    if (!alive(id)) return;
    s.values[id] = 'same';
    for (const other of ids) if (other !== id && alive(other) && (!s.values[other] || (!multiple && s.values[other] === 'same'))) s.values[other] = 'different';
    refresh();
  };
  const flagHelp = [[tr('runner.flag.helpKeys'), tr('runner.flag.helpImage')], ['P', tr('runner.flag.helpImageBad')]];
  return {
    el,
    outcome: status,  // what the answer will do: shown in the footer, where it stays visible
    hints: mode === 'person' ? [['1', tr('runner.ref.hint.person')], ['2', tr('runner.mark.notPerson')], ['U', tr('runner.hint.unsure')], ['X M N Q P', tr('runner.flag.hintImage')]]
      : [['1-9', multiple ? tr('runner.ref.hint.cycleSeveral') : tr('runner.ref.hint.cycle')], ['Shift+1-9', tr('runner.ref.hint.only')], ['U', tr('runner.ref.hint.unsureRest')], ['X M N Q P', tr('runner.flag.hintImage')],
        ...(betterKeyList ? [[betterKeyList, tr('runner.ref.hint.better')]] : [])],
    help: mode === 'person' ? [['1', tr('runner.ref.help.person')], ['2', tr('runner.mark.notPerson.cap')], ['U', tr('runner.unsure.cap')], ...flagHelp]
      : [['1 ... 6', tr('runner.ref.help.cycle', { same: LABEL.same.toLowerCase(), different: LABEL.different.toLowerCase() })], ['Shift + 1 ... 6', tr('runner.ref.help.only')], ['U', tr('runner.ref.help.unsureRest')], ...(betterKeyList ? [[betterKeyList, tr('runner.ref.help.better')]] : []), ...flagHelp],
    onKey(e) {
      const k = e.key.toLowerCase();
      if (hovered && 'xmnqp'.includes(k) && k.length === 1) {
        if (k === 'p') toggleBad(hovered.key);
        else {
          const flag = FLAG_KEYS[k];
          if (!(flag === 'other_person' && (groups[hovered.gid] || []).length < 2)) setFlag(hovered.key, flag);
        }
        closeMenu();
        return true;
      }
      if (betterRow && !betterRow.hidden && k in betterKeys && !e.repeat) { s.better = betterKeys[k]; refresh(); return true; }
      const m = /^Digit([1-9])$/.exec(e.code);
      if (m && mode === 'person') { const v = { 1: 'person', 2: 'not_person' }[m[1]]; if (v && refAlive()) { s.verdict = v; refresh(); } return true; }
      if (m) { const i = Number(m[1]) - 1; if (i < ids.length) { e.shiftKey ? only(i) : cycle(i); } return true; }
      if (k === 'u') {
        if (mode === 'person') { if (refAlive()) s.verdict = 'unsure'; } else for (const id of ids) if (alive(id) && !s.values[id]) s.values[id] = 'unsure';
        refresh();
        return true;
      }
      return false;
    },
    check() {
      if ((ctx.answerModel || 1) < (conflict() ? 6 : 4)) return tr('runner.oldServer');
      return summary().warn;
    },
    answer() {
      const flagged = {};
      for (const [key, f] of Object.entries(s.images)) if (f.exclude || f.bad_pose) flagged[key] = { exclude: f.exclude || null, bad_pose: !!f.bad_pose };
      const out = { images: flagged, candidates: Object.fromEntries(ids.map((id) => [id, alive(id) ? s.values[id] : null])) };
      // A repeat of a shown track gets the answer of that track (an image of it taken out leaves it nothing to judge).
      for (const [id, again] of Object.entries(repeats)) for (const r of again) {
        const own = ((p.candidates || []).find((c) => String(c.id) === r).panels || []).map(keyOf).filter(Boolean);
        out.candidates[r] = alive(id) && own.some((key) => !flagOf(key)) ? s.values[id] : null;
      }
      if (mode === 'person') out.verdict = refAlive() ? s.verdict : null;
      if (mode === 'duplicate') out.better = ids.length && s.values[ids[0]] === 'same' ? (s.better || 'equal') : null;
      if (otherBefore) out.other_before = bothSame() && beforeAlive() ? s.otherBefore : null;
      // The screen showed a pre-selected answer: said with the answer, so that the server can record whether
      // it was kept (a confirmed pre-selection is not an unprompted answer).
      if (preselect) out.preselected = true;
      return out;
    },
    prefill(flags) {
      for (const [key, f] of Object.entries(flags || {})) {
        if (!tiles.some((t) => t.key === key)) continue;
        carried[key] = { exclude: f.exclude || null, bad_pose: !!f.bad_pose, task: f.task };
        s.images[key] = { exclude: carried[key].exclude, bad_pose: carried[key].bad_pose };
      }
      refresh();
    },
    restore(a) {
      for (const [id, v] of Object.entries(a.candidates || {})) if (id in s.values) s.values[id] = v;
      if ('reference_ok' in a || 'none_of_these' in a || 'problems' in a) {
        // an answer given before image flags existed
        if (a.reference_ok === false) {
          const flag = (a.problems || {})[refId] === 'mixed_pose' ? 'mixed' : 'not_person';
          if (mode === 'person') s.verdict = 'not_person'; else (groups[refId] || []).forEach((key) => { entry(key).exclude = flag; });
        } else if (a.none_of_these) {
          if (mode === 'person') s.verdict = 'person'; else ids.forEach((id) => { if (!s.values[id]) s.values[id] = 'different'; });
        }
      } else {
        for (const [key, f] of Object.entries(a.images || {})) if (tiles.some((t) => t.key === key)) s.images[key] = { exclude: f.exclude || null, bad_pose: !!f.bad_pose };
        if (a.verdict) s.verdict = a.verdict;
        if (a.better) s.better = a.better;
        if (a.other_before) s.otherBefore = a.other_before;
      }
      refresh();
    },
  };
}

// ---------------------------------------------------------------- build a person
// The person so far (A) and the tracks that look most like it. A track is ruled in (the same person), ruled out
// (clearly someone else) or left: what is left stays open. Hovering a track shows more of its crops; any crop
// can be flagged like an image of the groups screen. Submitting with nothing ruled in finishes this person.
function buildCluster(ctx, task, sizes) {
  const p = task.payload;
  const ref = p.reference || { id: 'A', panels: [] };
  const refId = String(ref.id || 'A');
  const candidates = p.candidates || [];
  const ids = candidates.map((c) => String(c.id));
  const cannotBoth = p.cannot_both || [];
  const keyOf = (panel) => (panel.highlight && panel.highlight[0]) || null;
  const judged = { [refId]: (ref.panels || []).map(keyOf).filter(Boolean) };  // the crops a verdict is about
  candidates.forEach((c) => { judged[String(c.id)] = (c.panels || []).map(keyOf).filter(Boolean); });
  const s = { values: Object.fromEntries(ids.map((id) => [id, null])), images: {} };
  const flagOf = (key) => (s.images[key] || {}).exclude || null;
  const kept = (gid) => (judged[gid] || []).filter((key) => !flagOf(key));
  const nameOf = (gid) => (gid === refId ? tr('runner.cl.personSoFar') : tr('runner.track', { n: gid }));

  // ---- images and their flags
  const tiles = [];
  let hovered = null, menu = null, focus = null, pop = null, popTimer = null;
  // pinned: an image of the popup was enlarged. The popup then stays, also with the pointer elsewhere, until the
  // pointer comes onto another image, a click lands outside it, or Escape.
  let pinned = false;
  const closeMenu = () => { if (menu) { menu.remove(); menu = null; } };
  const closePop = () => { clearTimeout(popTimer); pinned = false; if (pop) { pop.node.hidden = true; pop.card.classList.remove('popped'); pop = null; } };
  closeFlagMenu = () => { closeMenu(); closePop(); };  // Escape, and a click anywhere else
  const entry = (key) => (s.images[key] = s.images[key] || { exclude: null, bad_pose: false });
  // "Someone else" says the crop is not the person its track's always-shown crops show: one of those has to stay.
  const canBeOther = (key, gid) => (judged[gid] || []).some((k) => k !== key && !flagOf(k));
  function setFlag(key, flag) {
    const e = entry(key);
    e.exclude = e.exclude === flag ? null : flag;
    if (e.exclude === 'mixed' || e.exclude === 'not_person') e.bad_pose = false;
    refresh();
  }
  function toggleBad(key) {
    const e = entry(key);
    if (e.exclude === 'mixed' || e.exclude === 'not_person') return;
    e.bad_pose = !e.bad_pose;
    refresh();
  }
  function openMenu(key, gid, wrap) {
    const again = menu && menu.dataset.key === key;
    closeMenu();
    if (again) return;
    const cur = s.images[key] || {};
    const item = (label, hint, on, act, k) => h('button', { type: 'button', class: `flag-item ${on ? 'on' : ''}`, role: 'menuitemcheckbox', 'aria-checked': String(!!on),
      onclick: (e) => { e.stopPropagation(); act(); closeMenu(); } }, h('span', { class: 'flag-label' }, label), h('span', { class: 'flag-hint' }, hint), h('kbd', {}, k));
    menu = h('div', { class: 'flag-menu', role: 'menu', dataset: { key }, onclick: (e) => e.stopPropagation() },
      h('div', { class: 'flag-head' }, tr('runner.cl.flagHead', { of: nameOf(gid) })),
      IMAGE_FLAGS.filter(([flag]) => !(flag === 'other_person' && !canBeOther(key, gid))).map(([flag, k, label, hint]) => item(label, hint, cur.exclude === flag, () => setFlag(key, flag), k)),
      h('div', { class: 'flag-head' }, tr('runner.flag.keep')),
      item(tr('runner.flag.badPose.cap'), tr('runner.flag.badPose.hint'), !!cur.bad_pose, () => toggleBad(key), 'P'));
    wrap.append(menu);
  }
  function image(panel, gid, options) {
    const key = keyOf(panel);
    const fig = panelFigure(ctx, panel, { lo: sizes.lo, hi: sizes.hi, ...options });
    if (!key) return fig;
    const state = h('div', { class: 'img-state' });
    const flagBtn = h('button', { type: 'button', class: 'flag-btn', title: tr('runner.cl.flagTitle'), 'aria-label': tr('runner.cl.flagAria'), 'aria-haspopup': 'menu',
      onclick: (e) => { e.stopPropagation(); openMenu(key, gid, wrap); } }, '⚑');
    const wrap = h('div', { class: 'img-tile', dataset: { key } }, fig, flagBtn, state);
    wrap.addEventListener('mouseenter', () => { hovered = { key, gid }; if (pinned && pop && !pop.card.contains(wrap)) closePop(); });
    wrap.addEventListener('mouseleave', () => { if (hovered && hovered.key === key) hovered = null; });
    tiles.push({ key, gid, wrap, state });
    return wrap;
  }

  // ---- the tracks
  const VALUE_TEXT = { in: tr('runner.cl.in'), out: tr('runner.cl.out') };
  const cycle = (id) => { s.values[id] = s.values[id] === null ? 'in' : s.values[id] === 'in' ? 'out' : null; focus = id; refresh(); };
  const toggle = (id, value) => { s.values[id] = s.values[id] === value ? null : value; focus = id; refresh(); };
  const cards = {};
  // More crops of a track, in a popover under or over its tile, as large as the room on that side allows, in one
  // row or two: under the tile (the person so far stays in view) unless the crops get clearly larger over it.
  // Built when first opened; lives inside the tile, so the pointer can move into
  // it, and a click in it does not rule the track in or out. A crop left unflagged here says nothing: only a flag
  // is recorded (the verdict on the track is about the crops that are always on screen).
  function buildPop(id) {
    const card = cards[id], c = candidates.find((x) => String(x.id) === id);
    const more = c.more || [], onTile = (c.panels || []).filter(keyOf);
    if (!card._pop) {
      // The tile's own crops come first, marked: the whole track is in one strip, and the one crop that differs
      // from all the others can be flagged here whichever it is. Their flags are the tile's (one state per crop).
      const strip = (panel, own) => { const wrap = image(panel, id, { lo: 280, hi: 640 }); if (own) { wrap.classList.add('on-tile'); wrap.append(h('span', { class: 'on-tile-tag' }, tr('runner.cl.onTile'))); } return wrap; };
      card._pop = h('div', { class: 'cl-pop', hidden: true, role: 'dialog', 'aria-label': tr('runner.cl.popAria', { n: c.track }), onclick: (e) => e.stopPropagation() },
        h('div', { class: 'cl-pop-head' }, h('strong', {}, tr('runner.cl.popTitle', { n: c.track })),
          h('span', { class: 'muted' }, more.length ? tr('runner.cl.popText', { tile: onTile.length, more: more.length }) : tr('runner.cl.popNone'))),
        more.length ? h('div', { class: 'panel-row' }, onTile.map((panel) => strip(panel, true)), more.map((panel) => strip(panel, false))) : null);
      card._popCount = more.length ? onTile.length + more.length : 0;
      card._pop.setAttribute('title', '');  // not the tile's tooltip
      // An image of the popup is enlarged (its button, or a click on it): the popup stays when that is closed.
      card._pop.addEventListener('click', () => setTimeout(() => { if (lightbox && pop && pop.card === card) pinned = true; }, 0), true);
      card._pop.hidden = true;
      card.append(card._pop);
      refresh();
    }
    return card._pop;
  }
  function openPop(id) {
    const card = cards[id];
    if (!card || (pop && pop.card === card)) return;
    closePop();
    const r = card.getBoundingClientRect(), node = buildPop(id), count = card._popCount;
    const GAP = 6, HEAD = 62, ASPECT = 0.6;  // HEAD: the popup's head (up to two lines) and padding; ASPECT: a crop's width for its height
    const screen = document.documentElement.clientWidth;  // without the scroll bar
    const wide = screen - 24 - 18;
    const fit = (room) => {  // the largest crops that fit into ``room`` pixels of height
      let found = null;
      for (const rows of (count > 3 ? [1, 2] : [1])) {
        const cols = Math.ceil(count / rows);
        const height = Math.min((room - HEAD - (rows - 1) * GAP) / rows, (wide - (cols - 1) * GAP) / cols / ASPECT, 520);
        if (!found || height > found.height + 12) found = { cols, height };
      }
      return found;
    };
    const under = fit(innerHeight - r.bottom - 10), over = fit(r.top - 10);
    const up = !!over && over.height > under.height * 1.15;
    const best = up ? over : under;
    if (best && count) {
      const height = Math.max(120, Math.floor(best.height));
      const width = Math.floor(Math.min(height * ASPECT, (wide - (best.cols - 1) * GAP) / best.cols));
      node.style.setProperty('--cl-h', `${height}px`);
      node.style.setProperty('--cl-cols', `repeat(${best.cols}, ${width}px)`);
    }
    node.hidden = false;
    node.classList.toggle('up', up);
    node.style.left = '-2px';
    const size = node.getBoundingClientRect();
    // moved left just as far as it takes to stay on screen
    node.style.left = `${Math.max(8 - r.left, Math.min(-2, screen - 12 - r.left - size.width))}px`;
    card.classList.add('popped');
    pop = { card, node };
  }
  const cardEls = candidates.map((c, idx) => {
    const id = String(c.id);
    const state = h('span', { class: 'ctile-state' });
    const card = h('div', { class: 'ctile', dataset: { cand: id }, title: tr('runner.cl.tileTitle'), onclick: () => cycle(id) },
      h('div', { class: 'ctile-head' }, h('span', { class: 'num-badge' }, idx + 1), h('span', { class: 'chip small' }, tr('runner.track', { n: c.track })),
        h('span', { class: 'muted cap' }, said(c, 'caption') || ''), typeof c.score === 'number' ? h('span', { class: 'chip small', title: tr('runner.cl.scoreTitle') }, c.score.toFixed(2)) : null,
        c.flagged_before ? h('span', { class: 'chip small flagged-before', title: trn('runner.cl.flaggedBeforeTitle', c.flagged_before) }, tr('runner.cl.flaggedBefore', { n: c.flagged_before })) : null,
        // tracked while the person on top is tracked, never measured apart from them: perhaps the same person seen by other cameras
        c.same_time ? h('span', { class: 'chip small', title: said(c, 'note') || '' }, tr('runner.cl.sameTime')) : null, state),
      h('div', { class: 'ctile-images' }, (c.panels || []).map((panel) => image(panel, id, { clickZoom: false }))));
    card._state = state;
    // The popover follows a pointer that moves onto the tile and rests - not a tile that appears under a resting
    // pointer (the next screen after Enter), and not a pointer that is on its way to a click.
    let waiting = false;
    card.addEventListener('mouseenter', () => { focus = id; if (pop && pop.card === card) pinned = false; });  // back on it: as before
    card.addEventListener('mousemove', () => {
      if (waiting || (pop && pop.card === card)) return;
      waiting = true; clearTimeout(popTimer);
      popTimer = setTimeout(() => { waiting = false; openPop(id); }, 450);
    });
    card.addEventListener('mouseleave', () => {
      waiting = false; clearTimeout(popTimer);
      if (!pop || pop.card !== card) return;
      if (lightbox) pinned = true;  // the pointer left for the enlarged image, not for another track
      if (!pinned) closePop();
    });
    card.addEventListener('click', () => { waiting = false; clearTimeout(popTimer); });
    cards[id] = card;
    return card;
  });
  const status = h('div', { class: 'cand-status', 'aria-live': 'polite' });

  function summary() {
    let warn = null;
    for (const t of tiles) if (flagOf(t.key) === 'other_person' && !kept(t.gid).length) warn = tr('runner.cl.otherNeedsOne', { of: nameOf(t.gid) });
    const told = [];
    const live = ids.filter((id) => kept(id).length && kept(refId).length);
    const ins = live.filter((id) => s.values[id] === 'in'), outs = live.filter((id) => s.values[id] === 'out');
    const open = ids.length - ins.length - outs.length;
    if (!kept(refId).length) told.push(tr('runner.cl.noRef'));
    else {
      told.push(ins.length ? trn('runner.cl.join', ins.length) : tr('runner.cl.nothingIn'));
      if (outs.length) told.push(trn('runner.cl.apart', outs.length));
      if (open) told.push(ins.length || outs.length ? tr('runner.cl.restOpen') : trn('runner.cl.allOpen', open));
    }
    let text = told.join('; ') + '.';
    const clash = cannotBoth.find((pair) => pair.ids.every((id) => ins.includes(String(id))));
    if (clash) text += tr('runner.cl.clash', { ids: clash.ids.join(tr('runner.and')) });
    const counts = {};
    let bad = 0;
    Object.values(s.images).forEach((f) => { if (f.exclude) counts[f.exclude] = (counts[f.exclude] || 0) + 1; if (f.bad_pose) bad++; });
    const out = Object.entries(counts).map(([flag, n]) => `${n} ${FLAG_TEXT[flag]}`);
    if (out.length) text += tr('runner.cl.takenOut', { list: out.join(', ') });
    if (bad) text += trn('runner.badPoses', bad);
    return { warn, text };
  }

  function refresh() {
    tiles.forEach((t) => {
      const f = s.images[t.key] || {};
      t.wrap.classList.toggle('out', !!f.exclude);
      t.wrap.classList.toggle('bad', !!f.bad_pose);
      t.wrap.classList.toggle('flagged', !!(f.exclude || f.bad_pose));
      t.state.textContent = [f.exclude ? FLAG_TEXT[f.exclude] : null, f.bad_pose ? tr('runner.flag.badPose') : null].filter(Boolean).join(' + ');
    });
    candidates.forEach((c) => {
      const id = String(c.id), card = cards[id], live = kept(id).length > 0 && kept(refId).length > 0, v = live ? s.values[id] : null;
      card.classList.toggle('v-in', v === 'in'); card.classList.toggle('v-out', v === 'out'); card.classList.toggle('void', !live);
      // flags on crops of its popover are counted on the tile: the popover is closed most of the time
      const flags = tiles.filter((x) => x.gid === id && card._pop && card._pop.contains(x.wrap) && !judged[id].includes(x.key) && (flagOf(x.key) || (s.images[x.key] || {}).bad_pose)).length;
      card._state.textContent = (live ? (VALUE_TEXT[v] || '') : tr('runner.cl.noCropLeft')) + (flags ? ` ⚑${flags}` : '');
    });
    const { warn, text } = summary();
    status.className = `cand-status ${warn ? 'warn' : 'ok'}`;
    status.textContent = warn || text;
  }

  const anchor = h('div', { class: 'cl-anchor' },
    h('div', { class: 'cand-head' }, h('span', { class: 'ref-badge' }, refId), h('strong', {}, tr('runner.cl.personSoFar.cap')), h('span', { class: 'muted cap' }, said(ref, 'caption') || '')),
    h('div', { class: 'panel-row' }, (ref.panels || []).map((panel) => image(panel, refId))));
  const el = h('section', { class: 'cluster-ui' }, anchor, h('div', { class: 'cl-grid' }, cardEls));
  refresh();

  // The popups are made ahead, hidden, one track after the other, once the screen's own images are there: a crop
  // is a video frame the server has to decode, so a popup made on the first hover fills in slowly. A popup that is
  // hovered before its turn is made at once (openPop).
  const arrived = (node) => [...node.querySelectorAll('.pfig img')].every((img) => !img.classList.contains('loading'));
  const until = async (node, limit) => { for (let waited = 0; waited < limit && !arrived(node); waited += 150) await new Promise((done) => setTimeout(done, 150)); };
  (async () => {
    await new Promise((done) => setTimeout(done, 300));  // the screen is on the page by then
    await until(el, 8000);
    for (const id of ids) {
      if (!el.isConnected) return;  // another task is shown
      await until(buildPop(id), 6000);
    }
  })();

  const flagHelp = [[tr('runner.flag.helpKeys'), tr('runner.cl.help.flag')], ['P', tr('runner.cl.help.flagBad')]];
  return {
    el,
    outcome: status,
    hints: [['1-9', tr('runner.cl.hint.in')], ['Shift+1-9', tr('runner.cl.hint.out')], [tr('runner.cl.hint.clickKey'), tr('runner.cl.hint.click')], [tr('runner.cl.hint.hoverKey'), tr('runner.cl.hint.hover')], ['X M N Q P', tr('runner.cl.hint.flag')]],
    help: [['1 ... 9', tr('runner.cl.help.in')], ['Shift + 1 ... 9', tr('runner.cl.help.out')], [tr('runner.cl.help.clickKey'), tr('runner.cl.help.click')],
      [tr('runner.cl.help.hoverKey'), tr('runner.cl.help.hover')], ['Enter', tr('runner.cl.help.enter')], ...flagHelp],
    onKey(e) {
      const k = e.key.toLowerCase();
      if (hovered && 'xmnqp'.includes(k) && k.length === 1) {
        if (k === 'p') toggleBad(hovered.key);
        else if (!(FLAG_KEYS[k] === 'other_person' && !canBeOther(hovered.key, hovered.gid) && flagOf(hovered.key) !== 'other_person')) setFlag(hovered.key, FLAG_KEYS[k]);
        closeMenu();
        return true;
      }
      const m = /^Digit([1-9])$/.exec(e.code);
      if (m) { const i = Number(m[1]) - 1; if (i < ids.length) toggle(ids[i], e.shiftKey ? 'out' : 'in'); return true; }
      if (k === 'v') { if (pop) closePop(); else if (focus) openPop(focus); return true; }
      return false;
    },
    check: () => summary().warn,
    answer() {
      const flagged = {};
      for (const [key, f] of Object.entries(s.images)) if (f.exclude || f.bad_pose) flagged[key] = { exclude: f.exclude || null, bad_pose: !!f.bad_pose };
      return { images: flagged, candidates: Object.fromEntries(ids.map((id) => [id, s.values[id] || 'unsure'])) };
    },
    restore(a) {
      for (const [id, v] of Object.entries(a.candidates || {})) if (id in s.values) s.values[id] = v === 'in' || v === 'out' ? v : null;
      // a flag on a crop of a popup: the popup is built so that the flag has its tile
      const shown = new Set(tiles.map((t) => t.key));
      for (const c of candidates) if ((c.more || []).some((panel) => (a.images || {})[keyOf(panel)]) && !cards[String(c.id)]._pop) { openPop(String(c.id)); closePop(); }
      tiles.forEach((t) => shown.add(t.key));
      for (const [key, f] of Object.entries(a.images || {})) if (shown.has(key)) s.images[key] = { exclude: f.exclude || null, bad_pose: !!f.bad_pose };
      refresh();
    },
  };
}

// ---------------------------------------------------------------- decision
function buildDecision(ctx, task, sizes) {
  const p = task.payload;
  const options = p.options || [];
  const s = { choice: null };
  const hotkeyOf = (o, i) => String(o.hotkey || i + 1).toLowerCase();
  // An option's words: the task's own key where it carries one, else words for this task type and value, else as sent.
  const optionText = (o, field) => {
    if (language() === 'en') return o[field];
    return Array.isArray(o[`${field}_key`]) ? said(o, field) : trOr(`option.${task.type}.${o.value}.${field}`, o[field]);
  };
  const buttons = options.map((o, i) => h('button', { type: 'button', class: 'option', 'aria-pressed': 'false', dataset: { value: o.value }, onclick: () => pick(o.value) },
    kbd(hotkeyOf(o, i)), h('span', { class: 'opt-label' }, optionText(o, 'label')), o.hint ? h('span', { class: 'opt-hint' }, optionText(o, 'hint')) : null));
  const unsure = h('button', { type: 'button', class: 'option unsure', 'aria-pressed': 'false', dataset: { value: 'unsure' }, onclick: () => pick('unsure') },
    kbd('u'), h('span', { class: 'opt-label' }, tr('runner.unsure.cap')), h('span', { class: 'opt-hint' }, tr('runner.dec.unsureHint')));
  function pick(v) { s.choice = s.choice === v ? null : v; refresh(); }
  function refresh() { [...buttons, unsure].forEach((b) => { const on = b.dataset.value === s.choice; b.setAttribute('aria-pressed', String(on)); b.classList.toggle('on', on); }); }
  const panels = p.panels || [];
  const grid = (list) => h('div', { class: `decision-panels n${Math.min(list.length, 4)}` }, list.map((x) => panelFigure(ctx, x, { lo: sizes.lo, hi: sizes.hi })));
  // Groups of images with a caption each (two answers that contradict each other: what was said about which
  // images), side by side and small enough that all of them and the options are on screen together.
  const figures = (p.panel_groups || []).length
    ? h('div', { class: 'panel-groups' }, p.panel_groups.map((g) => {
      const n = Math.max((g.panels || []).length, 1);
      return h('div', { class: 'panel-group', style: { flex: `${n} 1 ${n * 170}px` } }, h('div', { class: 'panel-group-caption' }, said(g, 'caption')), grid(g.panels || []));
    }))
    : grid(panels);
  const el = h('section', { class: 'decision-ui' },
    figures,
    h('div', { class: 'options', role: 'group', 'aria-label': tr('runner.dec.optionsAria') }, buttons, unsure));
  return {
    el,
    hints: [...options.map((o, i) => [hotkeyOf(o, i), optionText(o, 'label')]).slice(0, 5), ['U', tr('runner.hint.unsure')]],
    help: [...options.map((o, i) => [hotkeyOf(o, i), optionText(o, 'label') + (o.hint ? ` - ${optionText(o, 'hint')}` : '')]), ['U', tr('runner.unsure.cap')]],
    onKey(e) {
      const k = e.key.toLowerCase();
      const i = options.findIndex((o, j) => hotkeyOf(o, j) === k);
      if (i >= 0) { pick(options[i].value); return true; }
      if (k === 'u') { pick('unsure'); return true; }
      return false;
    },
    check: () => (s.choice ? null : tr('runner.dec.pick')),
    answer: () => ({ choice: s.choice }),
    restore(a) { s.choice = a.choice; refresh(); },
  };
}

// ---------------------------------------------------------------- frame picker
function buildPicker(ctx, task, sizes) {
  const p = task.payload;
  const candidates = p.candidates || [];
  const s = { cursor: Math.floor(candidates.length / 2), choice: null };
  const viewer = h('div', { class: 'picker-viewer' });
  const title = h('div', { class: 'picker-title' });
  const thumbs = candidates.map((c, i) => {
    const t = h('button', { type: 'button', class: 'thumb', 'aria-label': tr('runner.pick.candidateAria', { n: i + 1, caption: said(c, 'caption') || c.id }), onclick: () => { s.cursor = i; refresh(); } },
      panelFigure(ctx, { ...(c.panels[0] || {}) , label: '' }, { lo: sizes.thumb, hi: 0, noButtons: true, noLens: true, clickZoom: false, cls: 'thumb-fig' }),
      h('span', { class: 'thumb-cap' }, h('span', { class: 'num-badge small' }, i + 1), ' ', said(c, 'caption') || c.id));
    return t;
  });
  const pickBtn = h('button', { type: 'button', class: 'btn primary', onclick: () => pickCurrent() }, tr('runner.pick.same'), ' ', kbd('Space'));
  const noneBtn = h('button', { type: 'button', class: 'btn', 'aria-pressed': 'false', onclick: () => setChoice('none') }, tr('runner.pick.none'), ' ', kbd('N'));
  const unsureBtn = h('button', { type: 'button', class: 'btn', 'aria-pressed': 'false', onclick: () => setChoice('unsure') }, tr('runner.unsure.cap'), ' ', kbd('U'));
  const prevBtn = h('button', { type: 'button', class: 'btn', 'aria-label': tr('runner.pick.previous'), onclick: () => move(-1) }, '←');
  const nextBtn = h('button', { type: 'button', class: 'btn', 'aria-label': tr('runner.pick.next'), onclick: () => move(1) }, '→');
  const status = h('div', { class: 'cand-status', 'aria-live': 'polite' });
  const viewerFigs = new Map();

  function figsFor(i) {
    if (!viewerFigs.has(i)) viewerFigs.set(i, h('div', { class: 'panel-row' }, (candidates[i].panels || []).map((x) => panelFigure(ctx, x, { lo: sizes.lo, hi: sizes.hi }))));
    return viewerFigs.get(i);
  }
  function move(d) { if (!candidates.length) return; s.cursor = Math.max(0, Math.min(candidates.length - 1, s.cursor + d)); refresh(); }
  function setChoice(v) { s.choice = s.choice === v ? null : v; refresh(); }
  function pickCurrent() { if (candidates.length) setChoice(String(candidates[s.cursor].id)); }
  function refresh() {
    const c = candidates[s.cursor];
    if (c) {
      setChildren(title, h('strong', {}, tr('runner.pick.candidate', { n: s.cursor + 1, of: candidates.length })), ' ', h('span', { class: 'muted' }, said(c, 'caption') || c.id),
        s.choice === String(c.id) ? h('span', { class: 'chip ok' }, tr('runner.pick.picked')) : null);
      viewer.replaceChildren(figsFor(s.cursor));
      [s.cursor - 1, s.cursor + 1].forEach((j) => { if (candidates[j]) (candidates[j].panels || []).forEach((x) => { new Image().src = panelUrl(ctx.id, x, { w: sizes.lo }); }); });
    }
    thumbs.forEach((t, i) => { t.classList.toggle('cursor', i === s.cursor); t.classList.toggle('picked', s.choice === String(candidates[i].id)); t.setAttribute('aria-pressed', String(s.choice === String(candidates[i].id))); });
    noneBtn.setAttribute('aria-pressed', String(s.choice === 'none')); noneBtn.classList.toggle('active', s.choice === 'none');
    unsureBtn.setAttribute('aria-pressed', String(s.choice === 'unsure')); unsureBtn.classList.toggle('active', s.choice === 'unsure');
    pickBtn.classList.toggle('active', c && s.choice === String(c.id));
    prevBtn.disabled = s.cursor <= 0; nextBtn.disabled = s.cursor >= candidates.length - 1;
    const named = s.choice && !['none', 'unsure'].includes(s.choice) ? candidates.findIndex((x) => String(x.id) === s.choice) + 1 : 0;
    status.className = `cand-status ${s.choice ? 'ok' : 'warn'}`;
    status.textContent = !s.choice ? tr('runner.pick.flip')
      : named ? tr('runner.pick.pickedText', { n: named, caption: said(candidates[named - 1], 'caption') || s.choice }) : s.choice === 'none' ? tr('runner.pick.noneText') : tr('runner.pick.unsureText');
  }
  const ref = p.reference || { panels: [] };
  const el = h('section', { class: 'picker-ui' },
    h('div', { class: 'picker-main' },
      h('div', { class: 'picker-ref' }, h('div', { class: 'cand-head' }, h('span', { class: 'ref-badge' }, 'REF'), h('strong', {}, tr('runner.reference')), h('span', { class: 'muted cap' }, said(ref, 'caption') || '')),
        panelRow(ctx, ref.panels, { lo: sizes.lo, hi: sizes.hi })),
      h('div', { class: 'picker-cand' }, h('div', { class: 'picker-head' }, title, h('div', { class: 'picker-nav' }, prevBtn, nextBtn)), viewer)),
    h('div', { class: 'picker-actions' }, pickBtn, noneBtn, unsureBtn), status,
    h('div', { class: 'thumbs', role: 'group', 'aria-label': tr('runner.pick.allAria') }, thumbs));
  refresh();
  return {
    el,
    hints: [['← →', tr('runner.pick.hint.flip')], ['Space', tr('runner.pick.hint.pick')], ['1-9', tr('runner.pick.hint.jump')], ['N', tr('runner.pick.hint.none')], ['U', tr('runner.hint.unsure')]],
    help: [['← →', tr('runner.pick.help.flip')], ['Home / End', tr('runner.pick.help.ends')], ['Space', tr('runner.pick.help.pick')], ['1 ... 9', tr('runner.pick.help.jump')], ['N', tr('runner.pick.help.none')], ['U', tr('runner.unsure.cap')]],
    onKey(e) {
      const m = /^Digit([1-9])$/.exec(e.code);
      if (m) { const i = Number(m[1]) - 1; if (i < candidates.length) { s.cursor = i; s.choice = String(candidates[i].id); refresh(); } return true; }
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { move(1); return true; }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { move(-1); return true; }
      if (e.key === 'Home') { s.cursor = 0; refresh(); return true; }
      if (e.key === 'End') { s.cursor = candidates.length - 1; refresh(); return true; }
      if (e.key === ' ') { pickCurrent(); return true; }
      const k = e.key.toLowerCase();
      if (k === 'n') { setChoice('none'); return true; }
      if (k === 'u') { setChoice('unsure'); return true; }
      return false;
    },
    check: () => (s.choice ? null : tr('runner.pick.check')),
    answer: () => ({ choice: s.choice }),
    restore(a) { s.choice = a.choice === null || a.choice === undefined ? null : String(a.choice); const i = candidates.findIndex((c) => String(c.id) === s.choice); if (i >= 0) s.cursor = i; refresh(); },
  };
}

// ---------------------------------------------------------------- CVAT
function buildCvat(ctx, task) {
  const p = task.payload;
  const link = h('a', { class: 'btn primary big', href: p.cvat_url, target: '_blank', rel: 'noopener noreferrer' }, tr('runner.cvat.open'));
  const el = h('section', { class: 'cvat-ui panel' },
    h('p', { class: 'instructions' }, said(p, 'instructions') || tr('runner.cvat.instructions')),
    h('p', {}, link), h('p', { class: 'muted' }, p.cvat_url));
  return {
    el, hints: [['Enter', tr('runner.cvat.hint')]], help: [['Enter', tr('runner.cvat.help')]],
    answer: () => ({ done: true }),
  };
}

function buildUnknown(ctx, task) {
  return {
    el: h('section', { class: 'panel' }, h('p', { class: 'warn-text' }, tr('runner.unknown.text', { ui: task.ui })),
      h('pre', {}, JSON.stringify(task.payload, null, 2))),
    answer: () => ({}), check: () => tr('runner.unknown.check'),
  };
}

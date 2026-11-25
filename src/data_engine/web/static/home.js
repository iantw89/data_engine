// The home page of a labeler or a validator ("My work"), and the admin's page of users and assignments.
//
// A worker sees their recordings and nothing of the engine: for the one in hand, what to do now (one sentence, one
// button), a few numbers, the people as built so far, the open tasks, and "I have finished this step" - which moves
// the recording on by itself, so nobody has to be asked. Recordings that wait for the computer or the final check
// are listed below, to look at.
import { h, setChildren, api, toast, setCrumbs, fmtNumber } from './util.js';
import { t, tOr } from './i18n.js';
import { peopleChart, pct } from './people.js';

// "felix_20251223173052_20251223183103" -> "felix, 23.12.2025 17:30": the id is the admin's; a worker gets a name.
export function recordingName(id) {
  const m = /^(.*?)_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})\d{2}_/.exec(id);
  return m ? `${m[1]}, ${m[4]}.${m[3]}.${m[2]} ${m[5]}:${m[6]}` : id;
}

function now(work) {
  // -> {headline, text, main: [label, href] | null, others: [[label, href]], finish: bool}
  const q = encodeURIComponent(work.dataset_id);
  const link = (type) => `/d/${q}/tasks${type ? `?type=${encodeURIComponent(type)}` : ''}`;
  const people = work.types.find((x) => x.type === 'cluster');
  const toBuild = people ? people.open : 0;
  const questions = work.types.filter((x) => x.type !== 'cluster').reduce((n, x) => n + x.open, 0);
  const questionLabel = questions === 1 ? t('btn.questions1') : t('btn.questions', { n: fmtNumber(questions) });
  const mine = work.in_hand || (work.as !== 'labeler' && work.stage === 'check');
  if (!mine) {
    if (work.stage === 'engine') return { headline: t('now.engine'), text: t('now.engineText') };
    if (work.stage === 'check') return { headline: t('now.check'), text: t('now.checkText') };
    return { headline: t('now.handover'), text: t('now.handoverText') };
  }
  const check = work.stage === 'check';
  if (toBuild) {
    return { headline: t('now.build'), text: toBuild === 1 ? t('now.buildText1') : t('now.buildText', { n: fmtNumber(toBuild) }),
      main: [t('btn.build'), link('cluster')], others: questions ? [[questionLabel, link('')]] : [] };
  }
  if (questions) {
    return { headline: questions === 1 ? t('now.questions1') : t('now.questions', { n: fmtNumber(questions) }), text: t('now.questionsText'),
      main: [questionLabel, link('')], others: people && work.undecided ? [[t('btn.again', { n: fmtNumber(work.undecided) }), link('cluster')]] : [] };
  }
  if (check) return { headline: t('now.checkMine'), text: t('now.checkMineText'), finish: true, finishLabel: t('btn.finishCheck') };
  if (work.stage === 'people') {
    return { headline: t('now.finishPeople'), text: t('now.finishPeopleText') + (work.undecided ? ` ${t('now.undecided', { n: fmtNumber(work.undecided) })}` : ''),
      others: work.undecided ? [[t('btn.again', { n: fmtNumber(work.undecided) }), link('cluster')]] : [], finish: true };
  }
  return { headline: t('now.finishQuestions'), text: t('now.finishQuestionsText'), finish: true };
}

function tiles(work) {
  const build = work.people || {}, cover = build.coverage || {}, pieces = build.pieces || {}, lanes = build.lanes || [];
  const questions = work.types.filter((x) => x.type !== 'cluster').reduce((n, x) => n + x.open, 0);
  const tile = (value, label) => h('div', { class: 'tile' }, h('div', { class: 'tile-value' }, value), h('div', { class: 'tile-label' }, label));
  const found = [];
  if (build.lanes) {
    found.push(tile(pct((build.done || {}).done_share || 0), t('tile.done')));
    found.push(tile(pct((build.done || {}).settled_in_span_share || 0), t('tile.inSpan')));
    found.push(tile(pct((build.done || {}).estimated_share || 0), t('tile.estimated')));
    found.push(tile(`${(build.done || {}).done || 0} / ${(build.done || {}).people || 0}`, t('tile.people')));
    found.push(tile(fmtNumber((pieces.with_clear_views || 0) + (pieces.without_clear_views || 0)), t('tile.pieces')));
  }
  if (work.types.some((x) => x.type !== 'cluster')) found.push(tile(fmtNumber(questions), questions === 1 ? t('tile.question') : t('tile.questions')));
  return h('div', { class: 'tiles stat-tiles' }, found);
}

function taskTable(work) {
  const q = encodeURIComponent(work.dataset_id);
  const link = (type) => `/d/${q}/tasks?type=${encodeURIComponent(type)}`;
  const rows = work.types.filter((x) => x.open || x.type === 'cluster').map((x) => {
    const title = tOr(`type.${x.type}.title`, x.title);
    if (x.type !== 'cluster') {
      return h('tr', {}, h('td', {}, h('strong', {}, title), h('div', { class: 'muted small' }, x.question)), h('td', { class: 'num hot' }, x.open),
        h('td', { class: 'task-go' }, h('a', { class: 'btn small primary', href: link(x.type) }, t('btn.start'))));
    }
    const text = x.open ? t('tasks.buildFirst') : work.undecided ? t('tasks.buildAgain', { n: fmtNumber(work.undecided) }) : t('tasks.buildDone');
    const count = x.open || (work.undecided ? t('tasks.undecided', { n: fmtNumber(work.undecided) }) : t('tasks.done'));
    return h('tr', {}, h('td', {}, h('strong', {}, title), h('div', { class: 'muted small' }, text)), h('td', { class: `num ${x.open ? 'hot' : 'muted'}` }, count),
      h('td', { class: 'task-go' }, x.open || work.undecided ? h('a', { class: `btn small ${x.open ? 'primary' : ''}`, href: link('cluster') }, x.open ? t('btn.build') : t('btn.goAgain')) : null));
  });
  // suspected inconsistencies (tasks/inconsistency.py): not a queue of questions, a list to look through
  if (work.inconsistencies) {
    rows.push(h('tr', {}, h('td', {}, h('strong', {}, t('inc.title')), h('div', { class: 'muted small' }, t('inc.homeText'))),
      h('td', { class: 'num hot' }, work.inconsistencies),
      h('td', { class: 'task-go' }, h('a', { class: 'btn small', href: `/d/${q}/inconsistencies` }, t('inc.open')))));
  }
  return rows.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'task-list' },
    h('thead', {}, h('tr', {}, [t('tasks.task'), t('tasks.open'), ''].map((x) => h('th', { scope: 'col' }, x)))), h('tbody', {}, rows)))
    : h('p', { class: 'muted' }, t('tasks.nothing'));
}

function card(work, refresh) {
  const state = now(work);
  async function finish() {
    if (!confirm(t('finish.confirm'))) return;
    try { await api(`/api/datasets/${encodeURIComponent(work.dataset_id)}/done`, { method: 'POST' }); } catch (e) { toast(e.message, 'error'); }
    await refresh();
  }
  const working = !!(state.main || state.finish);
  return h('article', { class: 'work-card' },
    h('div', { class: `banner now-card ${working ? 'phase-waiting_for_human' : 'phase-answers_pending'}` },
      h('div', { class: 'banner-main' },
        h('div', { class: 'work-name' }, recordingName(work.dataset_id), ' ', h('span', { class: 'pill' }, t(`stage.${work.stage}`))),
        h('div', { class: 'now-headline' }, state.headline),
        h('p', { class: 'banner-detail' }, state.text)),
      h('div', { class: 'banner-buttons' },
        state.main ? h('a', { class: 'btn primary big', href: state.main[1] }, state.main[0]) : null,
        (state.others || []).map(([label, href]) => h('a', { class: 'btn', href }, label)),
        state.finish ? h('button', { class: `btn ${state.main ? '' : 'primary big'}`, type: 'button', onclick: finish }, state.finishLabel || t('btn.finish')) : null)),
    tiles(work),
    h('h2', {}, t('section.people'), ' ', h('span', { class: 'count' }, t('section.peopleSub')),
      ' ', h('a', { class: 'btn small', href: `/d/${encodeURIComponent(work.dataset_id)}/people` }, t('board.link'))),
    work.people && work.people.lanes ? peopleChart({ ...work.people, undecided: work.undecided }, (track) => `/d/${encodeURIComponent(work.dataset_id)}/people/${track}`)
      : h('p', { class: 'muted' }, t('people.none')),
    working ? [h('h2', {}, t('section.tasks')), taskTable(work)] : null);
}

export async function renderHome(root, me) {
  setCrumbs([{ text: t('home.title') }]);
  const page = h('div', { class: 'page dashboard' });
  root.replaceChildren(page);
  let seen = null;
  async function refresh() {
    let data;
    try { data = await api('/api/work'); } catch (e) { page.replaceChildren(h('div', { class: 'panel error-box', role: 'alert' }, e.message)); return; }
    const signature = JSON.stringify(data.datasets);
    if (signature === seen) return;
    seen = signature;
    const mine = data.datasets.filter((x) => x.in_hand || (x.as !== 'labeler' && x.stage === 'check'));
    const others = data.datasets.filter((x) => !mine.includes(x));
    setChildren(page,
      h('h1', {}, t('home.title')),
      !data.datasets.length ? h('div', { class: 'panel pad' }, h('h2', {}, t('home.none')), h('p', { class: 'muted' }, t('home.noneText'))) : null,
      mine.map((work) => card(work, refresh)),
      others.length ? h('h2', { class: 'work-others' }, t('home.others')) : null,
      others.map((work) => card(work, refresh)));
  }
  await refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 8000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
}

// ------------------------------------------------------------------ admin: users and who works on what
const STAGES = ['setup', 'people', 'engine', 'questions', 'check', 'handover', 'published'];

export async function renderUsers(root) {
  setCrumbs([{ text: 'Datasets', href: '/' }, { text: 'Users and assignments' }]);
  const page = h('div', { class: 'page dashboard' });
  root.replaceChildren(page);
  async function refresh() {
    const [book, datasets] = await Promise.all([api('/api/users'), api('/api/datasets')]);
    const byId = Object.fromEntries(book.users.map((u) => [u.id, u]));
    const assignment = Object.fromEntries(book.assignments.map((a) => [a.dataset_id, a]));
    const change = async (path, body) => { try { await api(path, { method: 'POST', body }); } catch (e) { toast(e.message, 'error'); } await refresh(); };
    const select = (value, options, onchange) => h('select', { onchange: (e) => onchange(e.target.value) },
      options.map(([v, label]) => h('option', { value: v, selected: String(v) === String(value) }, label)));
    const people = (roles) => [['', '-'], ...book.users.filter((u) => u.active && roles.includes(u.role)).map((u) => [u.name, `${u.display} (${u.role})`])];
    const form = { name: h('input', { type: 'text', placeholder: 'name', maxlength: 40, autocomplete: 'off' }), display: h('input', { type: 'text', placeholder: 'shown as', maxlength: 60, autocomplete: 'off' }),
      role: select('labeler', [['labeler', 'labeler'], ['validator', 'validator'], ['admin', 'admin']], () => {}),
      language: select('en', [['en', 'English'], ['es', 'Español']], () => {}),
      password: h('input', { type: 'password', placeholder: 'password (10+ characters)', autocomplete: 'new-password' }) };
    setChildren(page,
      h('h1', {}, 'Users and assignments'),
      h('p', { class: 'muted' }, 'Accounts are made here or with ', h('code', {}, 'data-engine user add NAME --role ROLE'), '; there is no sign-up. A labeler has one dataset in hand at a time; a dataset has one labeler and one validator.'),
      h('h2', {}, 'Datasets'),
      h('div', { class: 'table-wrap' }, h('table', {},
        h('thead', {}, h('tr', {}, ['Dataset', 'Stage', 'Labeler', 'Validator', 'Last change'].map((x) => h('th', { scope: 'col' }, x)))),
        h('tbody', {}, datasets.map((d) => {
          const a = assignment[d.id] || { stage: 'setup', labeler: null, validator: null, history: [] };
          const last = a.history && a.history.length ? a.history[a.history.length - 1] : null;
          const path = `/api/datasets/${encodeURIComponent(d.id)}/assignment`;
          return h('tr', {},
            h('td', {}, h('a', { href: `/d/${encodeURIComponent(d.id)}` }, d.id)),
            h('td', {}, select(a.stage, STAGES.map((s) => [s, s]), (stage) => change(path, { stage }))),
            h('td', {}, select(a.labeler !== null && byId[a.labeler] ? byId[a.labeler].name : '', people(['labeler', 'validator', 'admin']), (name) => change(path, { labeler: name || null }))),
            h('td', {}, select(a.validator !== null && byId[a.validator] ? byId[a.validator].name : '', people(['validator', 'admin']), (name) => change(path, { validator: name || null }))),
            h('td', { class: 'small muted' }, last ? `${last.by}: ${last.what}` : '-'));
        })))),
      h('p', { class: 'muted small' }, 'Stages: setup (only the admin sees it) - people (the labeler builds people; other questions are held) - engine (waits for a round; started by the server unless auto_rounds is off) - questions (the labeler answers what the round raised) - check (the validator) - handover (back with the admin) - published.'),
      h('h2', {}, 'Users'),
      h('div', { class: 'table-wrap' }, h('table', {},
        h('thead', {}, h('tr', {}, ['Name', 'Shown as', 'Role', 'Language', 'Active', ''].map((x) => h('th', { scope: 'col' }, x)))),
        h('tbody', {}, book.users.map((u) => h('tr', { class: u.active ? '' : 'dim' },
          h('td', {}, h('strong', {}, u.name)), h('td', {}, u.display),
          h('td', {}, select(u.role, [['labeler', 'labeler'], ['validator', 'validator'], ['admin', 'admin']], (role) => change(`/api/users/${encodeURIComponent(u.name)}`, { role }))),
          h('td', {}, select(u.language, [['en', 'English'], ['es', 'Español']], (language) => change(`/api/users/${encodeURIComponent(u.name)}`, { language }))),
          h('td', {}, u.active ? 'yes' : 'no'),
          h('td', { class: 'task-go' },
            h('button', { class: 'btn small', type: 'button', onclick: () => change(`/api/users/${encodeURIComponent(u.name)}`, { active: !u.active }) }, u.active ? 'Disable' : 'Enable'), ' ',
            h('button', { class: 'btn small', type: 'button', onclick: () => { const password = prompt(`New password for ${u.name} (10 characters or more). They will have to sign in again.`); if (password) change(`/api/users/${encodeURIComponent(u.name)}`, { password }); } }, 'New password'))))))),
      h('h3', {}, 'Add a user'),
      h('form', { class: 'user-form', onsubmit: (e) => { e.preventDefault(); change('/api/users', { name: form.name.value, display: form.display.value, role: form.role.value, language: form.language.value, password: form.password.value }); } },
        form.name, form.display, form.role, form.language, form.password, h('button', { class: 'btn primary', type: 'submit' }, 'Add')));
  }
  try { await refresh(); } catch (e) { page.replaceChildren(h('div', { class: 'panel error-box', role: 'alert' }, e.message)); }
}

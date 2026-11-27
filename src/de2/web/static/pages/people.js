// People: one lane per identity over time, the ones seen most first (docs/REDESIGN.md section 9).
// API: GET /api/r/{dataset}/people?min_clear=&sort=size|time|id&offset=&limit=&q=
//      -> {timeline: {instants, hz, seconds}, progress, min_clear, total, hidden, people: [{id, cls, label, n, n_clear,
//          t0, t1, cameras, reps: [det], tracks: [{k, t0, t1, n_tracklets}]}]}
// Each lane's status (done / settled within its time / open, and what is open) comes from GET .../done, loaded after the
// page (it can take seconds the first time): a placeholder until then.
// A lane links to /r/{dataset}/people/{id}. Select mode: pick two or more and say they are the same person (say-same
// with each one's thumbnail detection).
import { api, h, recordingPath } from '../api.js';
import { t } from '../i18n.js';
import { action, axis, clock, crop, fill, personName, renameDialog, runEdit } from './person.js';

const PAGE = 50;
// Thumbnail size (crop width; person crops are about twice as tall): remembered per browser.
const SIZES = { small: 48, medium: 76, large: 104 };
const SIZE_KEY = 'de2.people.thumbs';
function storedSize() {
  try { const v = localStorage.getItem(SIZE_KEY); if (v in SIZES) return v; } catch (_) { /* storage blocked */ }
  return 'medium';
}

export function progressText(progress) {
  if (!progress) return '';
  return t('progress.text', { share: `${(progress.share * 100).toFixed(1)}%`, count: progress.people, min: progress.min_clear });
}

export async function render(main, context) {
  const view = { size: storedSize(), min_clear: null, sort: 'size', q: '', shown: PAGE, selecting: false, selected: new Map() };
  const root = h('div', { class: 'people-page' });
  main.append(root);
  let data = null;
  let done = null; // {summary, lanes: {id: {status, estimate, open: {undecided, who, inside, gaps}, whole}}}
  let doneFailed = false;

  function statusOf(p) {
    if (!done) return h('span', { class: 'lane-status muted small-text', 'data-id': String(p.id) }, doneFailed ? '' : t('done.checking'));
    const lane = done.lanes[String(p.id)] || done.lanes[p.id];
    if (!lane) return h('span', { class: 'lane-status' });
    const o = lane.open;
    const parts = [];
    if (o.undecided) parts.push(t('done.open.undecided', { count: o.undecided }));
    if (o.who) parts.push(t('done.open.who', { count: o.who }));
    if (o.inside) parts.push(t('done.open.inside', { count: o.inside }));
    if (o.gaps) parts.push(t('done.open.gaps', { count: o.gaps }));
    return h('span', { class: `lane-status status-${lane.status}` }, h('span', { class: 'badge' }, t(`done.status.${lane.status}`)),
      parts.length ? h('span', { class: 'muted small-text' }, ` ${parts.join(' · ')}`) : null);
  }

  async function loadDone() {
    try {
      done = await api(recordingPath(context.recording, '/done'), { quiet: true });
    } catch (_) { doneFailed = true; }
    if (!root.isConnected) return;
    for (const node of root.querySelectorAll('.lane-status[data-id]')) {
      const p = data.people.find((x) => String(x.id) === node.dataset.id);
      if (p) node.replaceWith(statusOf(p));
    }
  }

  async function load() {
    const lanes = [];
    let page = null;
    do {
      const query = new URLSearchParams({ sort: view.sort, offset: String(lanes.length),
        limit: String(Math.min(200, view.shown - lanes.length)) });
      if (view.min_clear !== null) query.set('min_clear', String(view.min_clear));
      if (view.q) query.set('q', view.q);
      page = await api(recordingPath(context.recording, `/people?${query}`));
      lanes.push(...page.people);
    } while (lanes.length < view.shown && lanes.length < page.total);
    data = { ...page, people: lanes };
    if (view.min_clear === null) view.min_clear = data.min_clear;
  }

  async function refresh() {
    const y = window.scrollY;
    await load();
    paint();
    window.scrollTo(0, y);
  }

  function lane(p, span) {
    const href = `/r/${encodeURIComponent(context.recording)}/people/${p.id}`;
    const bars = h('div', { class: 'lane-bars' });
    for (const tr of p.tracks) {
      const bar = h('span', { class: `bar track-${tr.k % 6}`, title: t('person.track', { k: tr.k, from: clock(tr.t0), to: clock(tr.t1) }) });
      bar.style.left = `${(100 * tr.t0) / span}%`;
      bar.style.width = `${Math.max(0.15, (100 * (tr.t1 - tr.t0 + 1)) / span)}%`;
      bars.append(bar);
    }
    const check = view.selecting ? h('input', { type: 'checkbox', checked: view.selected.has(p.id),
      'aria-label': t('people.select', { name: personName(p) }) }) : null;
    if (check) {
      check.addEventListener('change', () => {
        if (check.checked) view.selected.set(p.id, p);
        else view.selected.delete(p.id);
        joinBar();
      });
    }
    return h('li', { class: 'lane' },
      check,
      p.reps.length ? h('div', { class: `lane-thumbs size-${view.size}` }, p.reps.map((d) => crop(context.recording, d, SIZES[view.size])))
        : h('span', { class: 'crop-missing' }, '–'),
      h('div', { class: 'lane-name' },
        h('a', { href }, personName(p)),
        h('button', { type: 'button', class: 'button small', 'aria-label': t('edit.rename_named', { name: personName(p) }),
          onclick: () => renameDialog(context, p, refresh) }, '✎'),
        h('span', { class: 'muted small-text' }, t('people.lane_facts', { count: p.n, cameras: p.cameras.length })),
        statusOf(p)),
      bars);
  }

  const bar = h('div', { class: 'join-bar', hidden: true });
  function joinBar() {
    bar.hidden = !view.selecting;
    const picked = [...view.selected.values()];
    fill(bar, 
      h('span', {}, t('people.selected', { count: picked.length })),
      h('button', { type: 'button', class: 'button primary', disabled: picked.length < 2, onclick: async () => {
        const [first, ...rest] = picked;
        await runEdit(context, 'say-same', { a: first.reps.slice(0, 1), b: rest.map((p) => p.reps[0]) }, async () => {
          view.selected.clear();
          view.selecting = false;
          await refresh();
        });
      } }, t('people.same')),
      h('button', { type: 'button', class: 'button', onclick: () => { view.selecting = false; view.selected.clear(); paint(); } }, t('undo.cancel')));
  }

  function controls() {
    const min = h('input', { type: 'number', min: '0', step: '10', value: String(view.min_clear), class: 'narrow' });
    min.addEventListener('change', async () => { view.min_clear = Math.max(0, Number(min.value) || 0); view.shown = PAGE; await refresh(); });
    const sort = h('select', {}, ['size', 'time', 'id'].map((s) => h('option', { value: s, selected: s === view.sort }, t(`people.sort.${s}`))));
    sort.addEventListener('change', async () => { view.sort = sort.value; await refresh(); });
    const search = h('input', { type: 'search', value: view.q, placeholder: t('people.search') });
    let timer = null;
    search.addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(async () => { view.q = search.value.trim(); await refresh(); document.querySelector('.people-page input[type=search]')?.focus(); }, 300);
    });
    const size = h('select', {}, Object.keys(SIZES).map((k) => h('option', { value: k, selected: k === view.size }, t(`people.size.${k}`))));
    size.addEventListener('change', () => {
      view.size = size.value;
      try { localStorage.setItem(SIZE_KEY, view.size); } catch (_) { /* storage blocked */ }
      paint();
    });
    return h('div', { class: 'controls' },
      h('label', { class: 'field inline' }, h('span', {}, t('people.size')), size),
      h('label', { class: 'field inline' }, h('span', {}, t('people.min_clear')), min),
      h('label', { class: 'field inline' }, h('span', {}, t('people.sort')), sort),
      h('label', { class: 'field inline' }, h('span', {}, t('people.search')), search),
      action('🔗', t(view.selecting ? 'people.selecting' : 'people.select_mode'), null, () => {
        view.selecting = !view.selecting;
        view.selected.clear();
        paint();
      }, { 'aria-pressed': String(view.selecting) }));
  }

  function paint() {
    const span = Math.max(1, data.timeline.instants);
    const pr = data.progress;
    fill(root, 
      h('h1', {}, t('nav.people')),
      h('p', {}, progressText(pr), ' ', pr.conflicts ? h('strong', {}, t('progress.conflicts', { count: pr.conflicts })) : null),
      h('p', { class: 'muted' }, t('people.totals', { count: data.detections, length: clock(data.timeline.instants, data.timeline.hz) }),
        ' ', t('people.hidden', { count: data.hidden, min: data.min_clear })),
      controls(),
      view.selecting ? h('p', {}, t('people.select_how')) : null,
      h('div', { class: 'lanes-head' }, axis(span, data.timeline.hz)),
      data.people.length ? h('ul', { class: 'lanes' }, data.people.map((p) => lane(p, span))) : h('p', {}, t('people.none')),
      data.total > data.people.length
        ? h('button', { type: 'button', class: 'button', onclick: async () => { view.shown += PAGE; await refresh(); } },
          t('people.more', { count: data.total - data.people.length }))
        : null,
      bar);
    joinBar();
  }

  // Thumbnails load lazily, one request each: they are frames far apart in time, so a batched decode (POST /crops,
  // used for strips) would only queue their seeks one after the other.
  await load();
  paint();
  loadDone(); // after the page, never blocking it
}

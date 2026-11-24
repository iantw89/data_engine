// For everybody who may see a recording (labeler, validator, admin):
//
//   /d/<id>/people           the completeness board - the people as built so far (the lane chart, a click opens a
//                            person), what is left over, what was left undecided, what was set aside for the check
//   /d/<id>/people/<track>   one person - every track joined into it, in time order, with crops. Whoever may work on
//                            the recording can mark a track or a crop as "not this person" (tasks/review.py: a later
//                            answer of its own, never an edit of somebody's earlier one). What is left alone says
//                            nothing.
import { h, setChildren, api, toast, setCrumbs, fmtNumber, panelUrl, me } from './util.js';
import { t, tOr } from './i18n.js';
import { peopleChart, pct, clock } from './people.js';
import { recordingName } from './home.js';

function crumbs(id, parts) {
  const user = me();
  const q = encodeURIComponent(id);
  const start = user && user.role !== 'admin' ? [{ text: t('home.title'), href: '/' }]
    : [{ text: 'Datasets', href: '/' }, { text: id, href: `/d/${q}` }];
  setCrumbs([...start, ...parts]);
}

const when = (seconds) => (seconds ? new Date(seconds * 1000).toLocaleString() : '-');

// ------------------------------------------------------------------ the board
export async function renderPeople(root, id) {
  const q = encodeURIComponent(id);
  crumbs(id, [{ text: t('board.title') }]);
  const page = h('div', { class: 'page dashboard' });
  root.replaceChildren(page);
  let seen = null;
  async function refresh() {
    let data;
    try { data = await api(`/api/datasets/${q}/people`); } catch (e) { setChildren(page, h('div', { class: 'panel error-box', role: 'alert' }, e.message)); return; }
    const signature = JSON.stringify(data);
    if (signature === seen) return;
    seen = signature;
    const build = data.people || {}, cover = build.coverage || {}, pieces = build.pieces || {}, lanes = build.lanes || [];
    const questions = Object.values(data.open || {}).reduce((a, b) => a + b, 0);
    const tile = (value, label) => h('div', { class: 'tile' }, h('div', { class: 'tile-value' }, value), h('div', { class: 'tile-label' }, label));
    const mine = new Set(data.set_aside_mine || []);
    async function reopen(task) {
      try { await api(`/api/datasets/${q}/tasks/${task.id}/reopen`, { method: 'POST' }); location.assign(`/d/${q}/tasks?task=${task.id}`); } catch (e) { toast(e.message, 'error'); }
    }
    setChildren(page,
      h('h1', {}, t('board.title'), ' ', h('span', { class: 'count' }, `${recordingName(id)} - ${t(`stage.${data.stage}`)}`)),
      h('div', { class: 'tiles stat-tiles' },
        build.lanes ? [tile(pct((cover.built || 0) / (cover.head || 1)), t('tile.done')),
          tile(`${lanes.filter((x) => x.built).length} / ${lanes.length}`, t('tile.people')),
          tile(fmtNumber((pieces.with_clear_views || 0) + (pieces.without_clear_views || 0)), t('tile.pieces')),
          tile(fmtNumber(build.undecided || 0), t('board.undecided'))] : null,
        tile(fmtNumber(questions), questions === 1 ? t('tile.question') : t('tile.questions')),
        tile(fmtNumber((data.set_aside || []).length), t('board.aside')),
        data.inconsistencies ? h('a', { class: 'tile tile-link', href: `/d/${q}/inconsistencies` },
          h('div', { class: 'tile-value' }, fmtNumber(data.inconsistencies)), h('div', { class: 'tile-label' }, t('inc.title'))) : null,
        tile(fmtNumber(data.answers_waiting), t('tile.waiting'))),
      h('h2', {}, t('section.people'), ' ', h('span', { class: 'count' }, t('board.open'))),
      build.lanes ? peopleChart(build, (track) => `/d/${q}/people/${track}`) : h('p', { class: 'muted' }, t('people.none')),
      h('h2', {}, t('board.asideTitle'), ' ', h('span', { class: 'count' }, t('board.asideSub'))),
      (data.set_aside || []).length ? h('div', { class: 'table-wrap' }, h('table', { class: 'task-list' },
        h('thead', {}, h('tr', {}, [t('tasks.task'), t('board.by'), t('board.when'), ''].map((x) => h('th', { scope: 'col' }, x)))),
        h('tbody', {}, data.set_aside.map((task) => h('tr', {},
          h('td', {}, h('strong', {}, tOr(`type.${task.type}.title`, task.title)), ` #${task.id}`),
          h('td', {}, task.by || '-'), h('td', { class: 'small muted' }, when(task.time)),
          h('td', { class: 'task-go' }, mine.has(task.id) ? h('button', { class: 'btn small', type: 'button', onclick: () => reopen(task) }, t('board.answer')) : null))))))
        : h('p', { class: 'muted' }, t('board.asideNone')));
  }
  await refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 8000);
}

// ------------------------------------------------------------------ one person
function enlarge(id, panel) {
  const box = h('div', { class: 'overlay lightbox', role: 'dialog', onclick: () => box.remove() },
    h('img', { alt: '', src: panelUrl(id, panel, { w: 1600, skeletons: true }) }));
  document.addEventListener('keydown', function close(e) { if (e.key === 'Escape') { box.remove(); document.removeEventListener('keydown', close); } });
  document.body.append(box);
}

export async function renderPerson(root, id, track) {
  const q = encodeURIComponent(id);
  const page = h('div', { class: 'page dashboard person-page' });
  root.replaceChildren(page);
  const marked = { tracks: new Set(), crops: new Set() };

  function draw(person) {
    crumbs(id, [{ text: t('board.title'), href: `/d/${q}/people` }, { text: t('chart.track', { n: person.track }) }]);
    const can = person.can_mark;
    const several = person.tracks.length > 1;
    const bar = h('div', { class: 'review-bar' });
    function paint() {
      for (const node of page.querySelectorAll('[data-track]')) node.classList.toggle('taken-out', marked.tracks.has(Number(node.dataset.track)));
      for (const node of page.querySelectorAll('[data-crop]')) node.classList.toggle('out', marked.crops.has(node.dataset.crop));
      const n = marked.tracks.size, m = marked.crops.size;
      setChildren(bar, can ? [
        h('span', { class: 'muted' }, n || m ? t('review.marked', { tracks: n, crops: m }) : t('review.hint')),
        h('button', { class: 'btn primary', type: 'button', disabled: !(n || m), onclick: submit }, t('review.record'))] : h('span', { class: 'muted' }, t('review.readOnly')));
    }
    async function submit() {
      const shown = Object.fromEntries(person.tracks.map((item) => [item.track, item.keys]));
      const stay = person.tracks.map((item) => item.track).find((x) => !marked.tracks.has(x));
      try {
        const result = await api(`/api/datasets/${q}/people/${person.track}/review`, { method: 'POST',
          body: { tracks: [...marked.tracks], crops: [...marked.crops], shown, stay } });
        marked.tracks.clear(); marked.crops.clear();
        toast(t('review.recorded'), 'ok');
        if (result.person) { history.replaceState(null, '', `/d/${q}/people/${result.person.track}`); draw({ ...person, ...result.person }); } else await load();
      } catch (e) { toast(e.message, 'error'); }
    }
    async function undo(mark) {
      try { await api(`/api/datasets/${q}/people/review/${mark.task}/undo`, { method: 'POST' }); await load(); } catch (e) { toast(e.message, 'error'); }
    }
    const rows = person.tracks.map((item) => h('section', { class: 'review-track', dataset: { track: item.track } },
      h('div', { class: 'review-track-head' },
        h('strong', {}, t('chart.track', { n: item.track })), h('span', { class: 'muted' }, ` ${clock(item.first_s)} - ${clock(item.last_s)}`),
        h('span', { class: 'muted small' }, ` ${t('review.views', { n: fmtNumber(item.clear_views) })}`),
        can && several ? h('button', { class: 'btn small review-out', type: 'button',
          onclick: () => { marked.tracks.has(item.track) ? marked.tracks.delete(item.track) : marked.tracks.add(item.track); paint(); } }, t('review.trackOut')) : null),
      h('div', { class: 'review-crops' }, item.panels.map((panel, i) => h('figure', { class: 'review-crop img-tile', dataset: { crop: item.keys[i] } },
        h('img', { alt: '', loading: 'lazy', src: panelUrl(id, panel, { w: 360, skeletons: true }), onclick: () => enlarge(id, panel) }),
        can ? h('button', { class: 'btn small review-crop-out', type: 'button', title: t('review.cropOut'),
          onclick: () => { marked.crops.has(item.keys[i]) ? marked.crops.delete(item.keys[i]) : marked.crops.add(item.keys[i]); paint(); } }, '✕') : null)))));
    const marks = (person.marks || []).filter((mark) => mark.removed.length || mark.crops);
    setChildren(page,
      h('h1', {}, t('review.title', { n: person.track }), ' ', h('span', { class: 'count' },
        `${t('review.summary', { tracks: person.tracks.length, views: fmtNumber(person.clear_views) })}${person.built ? ` - ${t('review.built')}` : ''}`)),
      h('p', { class: 'muted' }, can ? t('review.how') : t('review.howRead')),
      rows,
      marks.length ? [h('h2', {}, t('review.pending')), h('ul', { class: 'review-marks' }, marks.map((mark) => h('li', {},
        `${mark.by}: ${mark.removed.length ? t('review.pendingTracks', { list: mark.removed.join(', ') }) : ''}${mark.removed.length && mark.crops ? '; ' : ''}${mark.crops ? t('review.pendingCrops', { n: mark.crops }) : ''} `,
        can && (person.admin || mark.by === person.me) ? h('button', { class: 'btn small', type: 'button', onclick: () => undo(mark) }, t('review.undo')) : null)))] : null,
      bar);
    paint();
  }
  async function load() {
    try { draw(await api(`/api/datasets/${q}/people/${encodeURIComponent(track)}`)); } catch (e) {
      crumbs(id, [{ text: t('board.title'), href: `/d/${q}/people` }]);
      setChildren(page, h('div', { class: 'panel error-box', role: 'alert' }, e.message), h('p', {}, h('a', { href: `/d/${q}/people` }, t('board.title'))));
    }
  }
  await load();
}

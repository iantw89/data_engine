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
        build.lanes ? [tile(pct((build.done || {}).done_share || 0), t('tile.done')),
          tile(pct((build.done || {}).settled_in_span_share || 0), t('tile.inSpan')),
          tile(pct((build.done || {}).estimated_share || 0), t('tile.estimated')),
          tile(`${(build.done || {}).done || 0} / ${(build.done || {}).people || 0}`, t('tile.people')),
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
        if (result.continuity && result.continuity.length) {  // the marked crops' track may change person: asked now
          toast(h('span', {}, t('review.continuity', { n: result.continuity.length }), ' ',
            h('a', { href: `/d/${q}/tasks?task=${result.continuity[0]}` }, t('review.continuityOpen'))), 'ok', 12000);
        } else toast(t('review.recorded'), 'ok');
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
    // Is this person done? The four checks of tasks/done.py, each with its estimate and what is still open.
    const doneBox = () => {
      const d = person.done, about = person.done_summary || {};
      if (!d) return null;
      const c = d.checks, pc = (v) => `${(100 * v).toFixed(0)}%`;
      const named = (items) => { const n = {}; items.forEach((x) => { n[x.kind] = (n[x.kind] || 0) + 1; });
        return Object.entries(n).map(([kind, count]) => `${count > 1 ? `${count} x ` : ''}${t(`done.kind.${kind}`)}`).join(', '); };
      const list = (items, key) => items.length ? h('li', {}, t(key, { list: named(items) })) : null;
      const row = (name, what, details) => h('div', { class: `done-row ${c[name].ok ? 'ok' : 'open'}` },
        h('div', { class: 'done-head' }, h('strong', {}, `${c[name].ok ? '✓' : '○'} ${t(`done.${name}`)}`),
          h('span', { class: 'muted' }, ` ${t('done.estimate', { pct: pc(c[name].estimate) })} - ${what}`)),
        c[name].ok ? null : h('ul', { class: 'small' }, details.filter(Boolean).length ? details : h('li', {}, t('done.nothing'))));
      // its timeline over the whole recording: settled, open and gap stretches; before and after it nothing is checked
      const w = c.whole, R = w.recording_s || 1, at = (s) => `${(100 * s / R).toFixed(3)}%`;
      const why = (r) => r.why.map((k) => t(`done.kind.${k}`)).join(', ');
      const strip = h('div', { class: 'done-strip', role: 'img', 'aria-label': t('done.timeline') },
        w.first_s > 0 ? h('span', { class: 'dr unseen', style: { left: '0%', width: at(w.first_s) }, title: t('done.unseen', { from: clock(0), to: clock(w.first_s) }) }) : null,
        d.ranges.map((r) => h('span', { class: `dr ${r.state}`, style: { left: at(r.from_s), width: at(r.to_s - r.from_s) },
          title: `${clock(r.from_s)} - ${clock(r.to_s)}: ${t(`done.range.${r.state}`)}${r.why.length ? ` (${why(r)})` : ''}` })),
        w.last_s < R ? h('span', { class: 'dr unseen', style: { left: at(w.last_s), width: at(R - w.last_s) }, title: t('done.unseen', { from: clock(w.last_s), to: clock(R) }) }) : null);
      const settledText = d.settled.length ? d.settled.map((r) => `${clock(r.from_s)} - ${clock(r.to_s)}`).join(', ') : t('done.settledNone');
      const pill = d.status === 'done' ? ['phase-published', t('done.yes')] : d.status === 'settled_in_span' ? ['in-span', t('done.inSpan')] : ['phase-waiting_for_human', t('done.no')];
      return h('section', { class: 'panel done-box' },
        h('h2', {}, `${t('done.title')} `, h('span', { class: `pill ${pill[0]}` }, pill[1])),
        h('p', { class: 'muted' }, t('done.overall', { pct: pc(d.estimate) })),
        strip,
        h('div', { class: 'done-legend small muted' },
          ['settled', 'open', 'gap', 'unseen'].map((k) => h('span', {}, h('i', { class: `dr ${k}` }), t(`done.range.${k}`)))),
        h('p', { class: 'small' }, h('strong', {}, `${t('done.settledIn')} `), settledText),
        w.ok ? null : h('p', { class: 'small done-warn' }, t('done.notWhole', { from: clock(w.first_s), to: clock(w.last_s), all: clock(R) })),
        row('complete', t('done.completeWhat'), [
          c.complete.undecided ? h('li', {}, t('done.undecided', { n: c.complete.undecided, min: Math.round(100 * (about.min_chance || 0.05)), views: fmtNumber(c.complete.expected_missing_clear_views) }),
            h('ul', {}, c.complete.likeliest.map((x) => h('li', {}, h('a', { href: `/d/${q}/people/${x.track}` },
              t('done.candidate', { track: x.track, chance: Math.round(100 * x.chance), views: fmtNumber(x.clear_views), unsure: x.left_unsure ? t('done.leftUnsure') : '' })))))) : null,
          list(c.complete.questions, 'done.questions')]),
        row('pure', t('done.pureWhat'), [list(c.pure.questions, 'done.questions'), list(c.pure.suspicions, 'done.suspicions')]),
        row('covered', t('done.coveredWhat', { s: about.gap_s || 30 }), c.covered.gaps.map((g) => h('li', {}, t('done.gap', { from: clock(g.from_s), to: clock(g.to_s), s: g.seconds })))),
        row('solved', t('done.solvedWhat'), [h('li', {}, t('done.identities', { n: c.solved.identities, pct: pc(c.solved.estimate) }))]),
        row('whole', t('done.wholeWhat', { s: about.gap_s || 30 }), [h('li', {}, t('done.seen', { from: clock(w.first_s), to: clock(w.last_s), all: clock(R) }))]),
        about.calibration ? h('p', { class: 'muted small' }, t('done.calibration', { source: about.calibration.source })) : null);
    };
    setChildren(page,
      h('h1', {}, t('review.title', { n: person.track }), ' ', h('span', { class: 'count' },
        `${t('review.summary', { tracks: person.tracks.length, views: fmtNumber(person.clear_views) })}${person.built ? ` - ${t('review.built')}` : ''}`)),
      doneBox(),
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

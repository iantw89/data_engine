// The people as built so far (tasks/cluster.overview): one lane per group of tracks that is tracked for five minutes
// or more, with the stretches it is tracked in; the tracklets that are left; and how much of the clear views lies in
// people that are finished. It includes the Build people answers no round has applied yet, so it moves with every
// screen. Shown to everybody - the admin's dashboard and a worker's home page - in the reader's language.
import { h, fmtDuration, fmtNumber } from './util.js';
import { t } from './i18n.js';

export const pct = (v) => (v === null || v === undefined ? '-' : `${(100 * v).toFixed(1)}%`);
// mm:ss of a number of seconds
export const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

// ``href(track)``: where a click on a lane leads (the person's page); without it the lanes are not links.
export function peopleChart(build, href) {
  const cover = build.coverage || {}, pieces = build.pieces || {}, lanes = build.lanes || [];
  const total = cover.head || 1, T = build.duration_s || 1;
  const share = (n) => (n || 0) / total;
  const place = ([a, b]) => ({ left: `${100 * a / T}%`, width: `${Math.max(0.15, 100 * (b - a) / T)}%` });
  const ticks = [];
  for (let s = 0; s <= T; s += 600) ticks.push(s);
  const axis = h('div', { class: 'pl-lane axis' }, h('div', { class: 'pl-label' }), h('div', { class: 'pl-bar' },
    ticks.map((s) => h('span', { class: 'pl-tick', style: { left: `${100 * s / T}%` } }, t('chart.min', { n: s / 60 })))));
  // a lane is green when the person is done (tasks/done.py); otherwise it says how complete it is estimated to be
  const lane = (item, n) => h('div', { class: `pl-lane ${item.done ? 'built' : ''}`,
    title: `${t('chart.track', { n: item.track })}${item.tracks > 1 ? ` +${item.tracks - 1}` : ''}: ${fmtDuration(item.tracked_s)}`
      + (item.estimate !== undefined ? ` - ${t('chart.laneEstimate', { pct: pct(item.estimate) })}` : '') + (item.built ? ` - ${t('chart.screened')}` : '') },
    h(href ? 'a' : 'div', { class: 'pl-label', href: href ? href(item.track) : null }, h('span', { class: 'pl-n' }, n + 1), t('chart.track', { n: item.track }), item.tracks > 1 ? h('span', { class: 'muted' }, ` +${item.tracks - 1}`) : null,
      item.done ? h('span', { class: 'pl-done' }, ' ✓')
        : item.status === 'settled_in_span' ? h('span', { class: 'pl-span', title: t('chart.inSpanLane') }, ' ✓*') : item.estimate !== undefined ? h('span', { class: 'muted small' }, ` ${Math.round(100 * item.estimate)}%`) : null),
    h('div', { class: 'pl-bar' }, item.segments.map((seg) => h('span', { class: 'pl-seg', style: place(seg), title: `${clock(seg[0])} - ${clock(seg[1])}` }))));
  const loose = (pieces.with_clear_views || 0) + (pieces.without_clear_views || 0);
  const rest = h('div', { class: 'pl-lane pieces' },
    h('div', { class: 'pl-label' }, t('chart.piecesRow', { n: fmtNumber(pieces.with_clear_views || 0) })),
    h('div', { class: 'pl-bar' }, (pieces.segments || []).map((seg) => h('span', { class: 'pl-seg', style: place(seg) }))));
  // done: the share of the clear views in people that pass all four checks; the estimate: how complete they all are
  const done = build.done || {};
  const doneShare = done.done_share || 0, estimated = done.estimated_share || 0, inSpan = done.settled_in_span_share || 0;
  const head = done.available
    ? [h('div', {}, h('strong', {}, t('chart.isDone', { pct: pct(doneShare) })), h('span', { class: 'muted' }, t('chart.isDoneText', { est: pct(estimated) }))),
      h('div', { class: 'head-bar', role: 'img', 'aria-label': t('chart.isDone', { pct: pct(doneShare) }) },
        h('span', { class: 'settled', style: { width: `${100 * doneShare}%` } }),
        h('span', { class: 'in-span', style: { width: `${100 * inSpan}%` } }),
        h('span', { class: 'open-head', style: { width: `${100 * Math.max(0, estimated - doneShare - inSpan)}%` } }),
        h('span', { class: 'open-other', style: { width: `${100 * Math.max(0, 1 - estimated)}%` } })),
      h('div', { class: 'head-legend' },
        h('span', {}, h('i', { style: { background: 'var(--same)' } }), t('chart.donePeople', { pct: pct(doneShare), n: done.done || 0, m: done.people || 0 })),
        h('span', {}, h('i', { style: { background: 'var(--cyan)' } }), t('chart.inSpan', { pct: pct(inSpan), n: done.settled_in_span || 0 })),
        h('span', {}, h('i', { style: { background: 'var(--amber)' } }), t('chart.notYet', { pct: pct(Math.max(0, estimated - doneShare - inSpan)) })),
        h('span', {}, h('i', { style: { background: 'var(--dim)' } }), t('chart.toDo', { pct: pct(Math.max(0, 1 - estimated)) })))]
    : [];
  return h('div', { class: 'panel people-chart' },
    head,
    h('div', { class: 'pl-lanes', role: 'img' }, axis, lanes.map(lane), rest),
    h('p', { class: 'muted small', style: { margin: '8px 0 0' } },
      t('chart.rows', { min: Math.round((build.min_seconds || 300) / 60) }),
      h('strong', {}, t('chart.left', { n: fmtNumber(loose) })),
      t('chart.leftDetail', { a: fmtNumber(pieces.with_clear_views || 0), pa: pct(share(pieces.head)), b: fmtNumber(pieces.without_clear_views || 0), pb: pct(share(pieces.head_without_clear_views)) }),
      build.undecided ? t('chart.undecided', { n: fmtNumber(build.undecided) }) : ''));
}

// The suggested selection (docs/REDESIGN.md 13): ONE human flag, generalised by the machine as a pre-selection the
// person confirms inside the tool already open. One behaviour for every suggestion: the pre-ticked set (marked
// "suggested" in the list), the listed set (shown unticked), the reason in one plain line, the caps said in words,
// "Untick all", and - when the strict set is larger than the cap - the rest grouped by camera lane with counts, each
// lane unfoldable, and an explicit "Tick all N" the person must choose. Nothing happens to what stays unticked; the
// preview line counts exactly what is selected.
// suggestRows(V, data, {onChange}) -> S; data = GET edit/lookalikes (pre, more, listed, strict_total, strict_dets, caps,
// no_vectors). S.apply() ticks and marks the rows; S.line() is the edit bar's line; S.remaining() the strict rows still
// unticked (after a move: "Look at the remaining N").
import { count, h, t } from './kit.js';

export function suggestRows(V, data, o = {}) {
  const S = { data, open: new Set() };
  const strict = [...data.pre, ...data.more];
  const known = (r) => V.byId(r.tracklet);
  S.apply = () => {
    V.marks = V.marks || new Map();
    for (const r of data.pre) if (known(r)) V.marks.set(r.tracklet, 'pre');
    for (const r of data.listed) if (known(r)) V.marks.set(r.tracklet, 'listed');
    for (const r of data.pre) if (known(r)) V.sel.add(r.tracklet);
    V.revealMany([...data.pre, ...data.listed.slice(0, 12)].filter(known).map((r) => r.tracklet));
    V.paintSelection();
  };
  const ticked = () => strict.filter((r) => V.sel.has(r.tracklet));
  S.remaining = (moved = V.sel) => strict.filter((r) => !moved.has(r.tracklet)).map((r) => r.tracklet);
  const changed = () => { V.paintSelection(); o.onChange && o.onChange(); };
  function untickAll() { for (const r of strict) V.sel.delete(r.tracklet); changed(); }
  function tickAll() { for (const r of strict) if (known(r)) { V.sel.add(r.tracklet); V.marks.set(r.tracklet, V.marks.get(r.tracklet) || 'pre'); } changed(); }
  function showLane(cam) {
    if (S.open.has(cam)) S.open.delete(cam);
    else {
      S.open.add(cam);
      const lane = data.more.filter((r) => r.camera === cam && known(r));
      for (const r of lane) V.marks.set(r.tracklet, 'listed');
      V.revealMany(lane.map((r) => r.tracklet));
    }
    changed();
  }
  S.line = () => {
    if (data.no_vectors) return h('p', { class: 'sug-line muted' }, t('tools.sug.no_vectors'));
    if (!strict.length && !data.listed.length) return null;
    if (!strict.length) return h('p', { class: 'sug-line muted' }, t('tools.sug.none_strict', { count: data.listed.length }));
    const on = ticked();
    const dets = on.reduce((a, r) => a + r.n, 0);
    const head = data.more.length
      ? t('tools.sug.capped', { ticked: on.length, total: strict.length, cap: count('tracklets', data.caps.tracklets), cap_dets: count('dets', data.caps.dets) })
      : t('tools.sug.added', { count: on.length, dets: count('dets', dets) });
    const box = h('div', { class: 'sug-line' },
      h('p', {}, '💡 ', h('strong', {}, head), ' ', h('span', { class: 'muted small-text' }, t('tools.sug.reason'))),
      h('div', { class: 'sug-acts' },
        h('button', { type: 'button', class: 'button small', disabled: !on.length, onclick: untickAll }, t('tools.sug.untick')),
        data.more.length ? h('button', { type: 'button', class: 'button small', onclick: tickAll },
          t('tools.sug.tick_all', { count: strict.length, dets: count('dets', data.strict_dets) })) : null));
    if (data.more.length) {
      // the strict ones beyond the cap: per camera lane, summarised; unfold a lane to see (and tick) its rows
      const lanes = new Map();
      for (const r of data.more) { if (!lanes.has(r.camera)) lanes.set(r.camera, []); lanes.get(r.camera).push(r); }
      box.append(h('p', { class: 'small-text' }, t('tools.sug.more_how', { count: data.more.length })),
        h('ul', { class: 'sug-lanes' }, [...lanes.entries()].sort((a, b) => b[1].length - a[1].length).map(([cam, list]) => h('li', {},
          h('span', {}, t('tools.sug.lane', { camera: cam, tracklets: count('tracklets', list.length), dets: count('dets', list.reduce((a, r) => a + r.n, 0)) })), ' ',
          h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(S.open.has(cam)), onclick: () => showLane(cam) },
            S.open.has(cam) ? t('tools.less') : t('tools.sug.show'))))));
    }
    if (data.listed.length) box.append(h('p', { class: 'small-text muted' }, t('tools.sug.listed', { count: data.listed.length })));
    if (data.half) box.append(h('p', { class: 'small-text warn' }, t('tools.sug.half')));
    return box;
  };
  return S;
}

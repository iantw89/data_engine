// The preview line and what stands against an edit (docs/REDESIGN.md 12.2), drawn from the server's preview
// (POST edit/preview, or the fresh preview a refused commit carries). One function for every tool:
// againstView(pv, memo, {onChange, onSplitFirst, onNode}) -> {el, ready, accept, giveWay, commitText, splitFirst}
// * nothing: "Nothing stands against it";
// * machine links: said plainly (they give way by themselves);
// * ONE earlier answer: a warning near the selection with who, when and the images it saw; "Proceed: my new answer
//   replaces it". When the two answers saw different detections of one tracklet: "Both may be right - split it first"
//   is the main button;
// * several earlier answers: summarised with a count per author before they are listed;
// * a chain of people's answers: it blocks until a link is picked (and the page asks again when one pick is not
//   enough: the next preview shows the chain that is left); long chains are collapsed to their ends and the picks;
// * measured geometry: a warning with an instant and camera where both are visible; accept = same anyway.
// * looks_different (two groups that look unlike are joined): a warning with the similarity and images, never blocking.
// `memo` keeps the person's picks across re-renders of the same pending edit.
import { clock, h, kbd, say, t, thumbImg, when } from './kit.js';
import { imageCell } from './detection.js';
import { chainLayout } from './chainlayout.js';

export function againstView(pv, memo, { onChange, onSplitFirst, onNode } = {}) {
  memo.picks = memo.picks || new Set();
  const box = h('div', { class: 'server-pv' });
  const out = { el: box, ready: !pv.blocked, accept: [...(pv.accept || [])], giveWay: [...memo.picks], commitText: null, splitFirst: null };
  if (pv.machine && pv.machine.sentence) box.append(h('p', { class: 'pv-machine' }, '⛓ ', say(pv.machine.sentence)));
  const items = pv.against || [];
  const statements = items.filter((x) => x.kind === 'statement');
  if (statements.length === 1) {
    const item = statements[0];
    const split = item.differing_views && item.offer_split ? item.offer_split : null;
    out.commitText = t('tools.pv.proceed');
    if (split) out.splitFirst = split;
    box.append(h('div', { class: 'warn-box', role: 'note' },
      h('h4', {}, '⚠ ', split ? t('tools.pv.both_right') : t('tools.pv.earlier_title')),
      h('p', {}, t('tools.pv.earlier_said', { who: item.author, when: when(item.ts), said: say(item.said) })),
      split ? h('div', { class: 'seen-pair' },
        h('figure', {}, h('div', { class: 'crops' }, (item.seen || []).slice(0, 3).map((d) => imageCell(d.det, 'small'))), h('figcaption', {}, t('tools.pv.it_saw'))),
        h('figure', {}, h('div', { class: 'crops' }, (split.between || []).slice(0, 1).map((d) => imageCell(d, 'small'))), h('figcaption', {}, t('tools.pv.you_see', { time: clock(split.t ? split.t[0] : -1) }))))
        : h('div', { class: 'crops' }, (item.seen || []).slice(0, 6).map((d) => imageCell(d.det, 'small'))),
      item.other_author ? h('p', { class: 'muted small-text' }, t('tools.pv.other_author', { who: item.author })) : null,
      h('p', { class: 'muted small-text' }, t('tools.pv.comes_back'))));
  } else if (statements.length > 1) {
    const authors = {};
    for (const x of statements) authors[x.author] = (authors[x.author] || 0) + 1;
    out.commitText = t('tools.pv.proceed_many', { count: statements.length });
    const differing = statements.find((x) => x.differing_views && x.offer_split);
    if (differing) out.splitFirst = differing.offer_split;
    box.append(h('div', { class: 'warn-box', role: 'note' },
      h('h4', {}, '⚠ ', t('tools.pv.many_title', { count: statements.length })),
      h('p', {}, Object.entries(authors).map(([a, n]) => `${a}: ${n}`).join(' · '), ' · ', t('tools.pv.comes_back'),
        differing ? h('span', {}, ' ', t('tools.pv.many_differing')) : null),
      h('button', { type: 'button', class: 'linkish', onclick: () => { memo.showMany = !memo.showMany; onChange && onChange(); } },
        memo.showMany ? t('tools.less') : t('tools.pv.show_many', { count: statements.length })),
      memo.showMany ? h('ul', { class: 'many-list' }, statements.map((x) => h('li', {},
        h('span', { class: 'crops' }, (x.seen || []).slice(0, 2).map((d) => imageCell(d.det, 'small'))),
        h('span', {}, h('strong', {}, x.author), ` · ${when(x.ts)} · ${say(x.said)}`)))) : null));
  }
  for (const item of items) {
    if (item.kind === 'chain') {
      const v = chainView(item, memo, onChange, onNode);
      if (!v.ready) out.ready = false;
      box.append(v.el);
    } else if (item.kind === 'geometry') {
      out.commitText = out.commitText || t('tools.pv.same_anyway');
      box.append(h('div', { class: 'warn-box', role: 'note' },
        h('h4', {}, '⚠ ', say(item.sentence)),
        item.t !== null && item.t !== undefined && item.camera ? h('p', {}, t('tools.pv.geometry_where', { camera: item.camera, time: clock(item.t) })) : null,
        h('div', { class: 'crops' }, (item.dets || []).slice(0, 4).map((d) => imageCell(d.det, 'small')))));
    } else if (item.kind === 'looks_different') {
      // joining two groups that look unlike (the grouping's appearance check): a warning like the geometry one,
      // never a blocker; images of both sides when the server sends them
      out.commitText = out.commitText || t('tools.pv.same_anyway');
      const sides = [item.seen_a || [], item.seen_b || []];
      box.append(h('div', { class: 'warn-box', role: 'note' },
        h('h4', {}, '⚠ ', item.sentence ? say(item.sentence) : t('tools.pv.looks_different', { similar: item.similar ?? '–' })),
        sides[0].length || sides[1].length ? h('div', { class: 'seen-pair' },
          sides.map((list) => h('figure', {}, h('div', { class: 'crops' }, list.slice(0, 3).map((d) => imageCell(d.det ?? d, 'small')))))) : null));
    } else if (item.kind === 'other_author' && !statements.length) {
      box.append(h('p', { class: 'muted small-text' }, t('tools.pv.other_author', { who: item.author })));
    } else if (item.kind === 'flipped') {
      box.append(h('p', { class: 'warn' }, t('tools.pv.flipped', { count: item.times })));
    }
  }
  if (!items.some((x) => x.kind !== 'other_author')) box.append(h('p', { class: 'pv-ok' }, '✓ ', t('tools.pv.nothing_against')));
  // what would fall off with the moved tracklets is said before the commit, where it is seen (the person may cancel)
  for (const n of pv.notes || []) box.append(h('p', { class: n.code.startsWith('edit.note.falloff') ? 'warn' : 'muted small-text' }, say(n)));
  // a pick may already have opened a chain: the server's preview then no longer blocks
  out.giveWay = [...memo.picks];
  return out;
}

// a chain of earlier answers that only together contradict the new one: click the answer that is wrong. A chain held
// together through MACHINE links never blocks: the machine's weakest links (the minimum cut, `cut`) give way by
// themselves, pre-selected; the person may name one of the people's answers of the chain instead (give_way).
function chainView(item, memo, onChange, onNode) {
  const links = item.links || [];
  const n = links.length;
  const picks = memo.picks;
  const machine = Boolean(item.machine);
  const picked = links.filter((l) => !l.new && !l.machine && picks.has(l.evidence));
  const ready = machine || picked.length > 0;
  const collapse = n > 6 && !memo.expanded;
  const row = h('div', { class: 'chain' });
  // a node always says which tracklet it is: its image, camera and time; a part this very answer cuts off says so (it
  // exists only once the answer is given); the first tracklet drawn again at the end, where the chain closes, says so
  const node = (k, again) => {
    const tl = item.tracklets[k];
    const det = tl && tl.dets && tl.dets[0] ? tl.dets[0].det : null;
    const known = tl && (tl.camera || det !== null);
    return h('button', { type: 'button', class: `chain-node${k === 0 ? ' mine' : ''}${again ? ' again' : ''}`, title: t('tools.pv.chain_node'),
      onclick: () => onNode && onNode(tl) },
    det !== null ? thumbImg(det) : null,
    h('span', { class: 'muted' }, known ? `${tl.camera || ''} ${clock(tl.t0)}` : t('tools.pv.chain_unknown')),
    tl && tl.cut_from !== null && tl.cut_from !== undefined ? h('span', { class: 'muted' }, t('tools.pv.chain_cut_now')) : null,
    again ? h('span', { class: 'chain-again' }, t('tools.pv.chain_again')) : null);
  };
  const link = (l) => {
    if (l.new) {
      return h('span', { class: 'chain-link new' }, h('span', {}, l.relation === 'same' ? t('tools.pv.chain_new_same') : t('tools.pv.chain_new_different')),
        h('span', { class: 'line' }), h('span', {}, t('tools.pv.chain_yours')));
    }
    if (l.machine) {
      const gives = l.cut && !picked.length; // the default: the machine's cut, unless the person named an answer
      const also = l.also || []; // the other rules' links between the same two tracklets: one connector, said in words
      return h('span', { class: `chain-link machine${gives ? ' picked auto' : ''}` }, h('span', {}, t('tools.pv.chain_machine')),
        h('span', { class: 'line' }), h('span', {}, gives ? t('tools.pv.chain_machine_gives') : t('tools.pv.chain_machine_stays')),
        also.length ? h('span', { class: 'chain-also' }, t('tools.pv.chain_also', { count: also.length, rules: [...new Set(also.map((x) => x.rule))].join(', ') })) : null);
    }
    const on = picks.has(l.evidence);
    return h('button', { type: 'button', class: `chain-link ${l.relation}${on ? ' picked' : ''}`, 'aria-pressed': String(on),
      onclick: () => {
        if (on) picks.delete(l.evidence);
        else { if (machine) picks.clear(); picks.add(l.evidence); }
        onChange && onChange();
      } },
    h('span', {}, l.relation === 'same' ? t('tools.pv.chain_same', { who: l.author }) : t('tools.pv.chain_different', { who: l.author })),
    h('span', { class: 'line' }), h('span', {}, l.ts ? when(l.ts) : ''));
  };
  const keep = (i) => !collapse || i === 0 || i >= n - 2 || picks.has(links[i].evidence) || links[i].cut;
  for (const x of chainLayout(links, (item.tracklets || []).length, keep)) {
    if (x.node !== undefined) row.append(node(x.node, x.again));
    else if (x.link !== undefined) row.append(link(links[x.link]));
    else row.append(h('button', { type: 'button', class: 'chain-elided', onclick: () => { memo.expanded = true; onChange && onChange(); } }, t('tools.pv.chain_elided', { count: x.elided })));
  }
  fitChain(row);
  let how;
  if (machine) how = picked.length ? t('tools.pv.chain_instead', { count: picked.length }) : t('tools.pv.chain_how_machine');
  else how = ready ? t('tools.pv.chain_picked', { count: picked.length }) : t('tools.pv.chain_how');
  const el = h('div', { class: `chain-box${ready ? ' open' : ''}`, role: 'group', 'aria-label': t('tools.pv.chain_title') },
    h('h4', {}, machine ? '⛓ ' : '⛔ ', machine ? t('tools.pv.chain_title_machine') : t('tools.pv.chain_title')),
    h('p', {}, how), row);
  return { el, ready };
}

// a chain is one row while it fits its box; when it does not (a long expanded chain, a narrow column) it is drawn as a
// column (.stacked) - never wrapped, which put a link at the end of a line and the tracklet it joins on the next one
function fitChain(row) {
  const fit = () => {
    if (!row.isConnected) return;
    row.classList.remove('stacked');
    if (row.scrollWidth > row.clientWidth + 1) row.classList.add('stacked');
  };
  requestAnimationFrame(fit);
  setTimeout(fit, 0); // also where no frame is drawn (a background tab): reading scrollWidth lays the row out
  row.addEventListener('load', fit, true); // images change the width as they arrive
  if (window.ResizeObserver) {
    let w = -1;
    const ro = new ResizeObserver(() => {
      if (!row.isConnected) { ro.disconnect(); return; }
      if (row.clientWidth !== w) { w = row.clientWidth; fit(); }
    });
    ro.observe(row);
  }
}

// the buttons under a preview: [Split it first] Commit [Cancel]
export function previewButtons({ ready, commitText, splitFirst, onCommit, onCancel, onSplitFirst, chooseFirst }) {
  const commit = h('button', { type: 'button', class: `button pv-commit${splitFirst ? '' : ' primary'}`, disabled: !ready || Boolean(chooseFirst),
    onclick: onCommit }, chooseFirst || (!ready ? t('tools.pv.pick_first') : commitText || t('tools.do_it')), ready && !chooseFirst ? kbd('Enter') : null);
  return h('div', { class: 'pv-buttons' },
    splitFirst ? h('button', { type: 'button', class: 'button primary', onclick: () => onSplitFirst(splitFirst) }, t('tools.pv.split_first')) : null,
    commit,
    onCancel ? h('button', { type: 'button', class: 'button', onclick: onCancel }, t('tools.cancel'), kbd('Esc')) : null);
}


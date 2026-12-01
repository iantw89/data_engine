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
//   enough: the next preview shows the chain that is left); a chain held through machine links never blocks - the
//   chain view itself (each link judgeable, each tracklet inspectable) is chainview.js;
// * measured geometry: a warning with an instant and camera where both are visible; accept = same anyway.
// * looks_different (two groups that look unlike are joined): a warning with the similarity and images, never blocking.
// * an earlier answer recorded several times (statements EQUIVALENT to each other, 12.9) is ONE answer: "given 2
//   times", each author and time listed; they give way together.
// * several chains: numbered in the order to answer them (chainview.js `place`); the button names the one to answer.
// `memo` keeps the person's picks (and each chain view's open links, strips, focus) across re-renders of the same
// pending edit.
import { clock, h, kbd, say, t, when } from './kit.js';
import { imageCell } from './detection.js';
import { chainView } from './chainview.js';

export function againstView(pv, memo, { onChange, onSplitFirst, onNode } = {}) {
  memo.picks = memo.picks || new Set();
  const box = h('div', { class: 'server-pv' });
  const out = { el: box, ready: !pv.blocked, accept: [...(pv.accept || [])], giveWay: [...memo.picks], commitText: null, splitFirst: null, pickText: null };
  const repeated = (item) => { // "given 2 times: Nov 25 6:55 PM · Nov 25 7:31 PM" (with each author when they differ)
    const eq = item.equivalent || [];
    if (eq.length < 2) return null;
    const many = new Set(eq.map((x) => x.author)).size > 1;
    const list = eq.map((x) => (many ? `${x.author} ${when(x.ts)}` : when(x.ts))).join(' · ');
    return h('p', { class: 'small-text' }, t('tools.pv.earlier_repeated', { count: eq.length, list }));
  };
  const othersOf = (item) => [...new Set((item.equivalent || []).filter((x) => x.other_author).map((x) => x.author))].join(', ') || item.author;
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
      repeated(item),
      split ? h('div', { class: 'seen-pair' },
        h('figure', {}, h('div', { class: 'crops' }, (item.seen || []).slice(0, 3).map((d) => imageCell(d.det, 'small'))), h('figcaption', {}, t('tools.pv.it_saw'))),
        h('figure', {}, h('div', { class: 'crops' }, (split.between || []).slice(0, 1).map((d) => imageCell(d, 'small'))), h('figcaption', {}, t('tools.pv.you_see', { time: clock(split.t ? split.t[0] : -1) }))))
        : h('div', { class: 'crops' }, (item.seen || []).slice(0, 6).map((d) => imageCell(d.det, 'small'))),
      item.other_author ? h('p', { class: 'muted small-text' }, t('tools.pv.other_author', { who: othersOf(item) })) : null,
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
        h('span', {}, h('strong', {}, x.author), ` · ${when(x.ts)} · ${say(x.said)}`), repeated(x)))) : null));
  }
  memo.chains = memo.chains || [];
  let chainNo = 0;
  const chains = items.filter((x) => x.kind === 'chain');
  for (const item of items) {
    if (item.kind === 'chain') {
      const cm = memo.chains[chainNo] || (memo.chains[chainNo] = {}); // each chain its own view state, the picks shared
      const place = { k: chainNo + 1, n: chains.length, earlier: chains.slice(0, chainNo), later: chainNo < chains.length - 1 };
      chainNo += 1;
      cm.picks = memo.picks;
      const v = chainView(item, cm, { onChange, onNode, place });
      if (!v.ready) {
        out.ready = false;
        if (!out.pickText) out.pickText = chains.length > 1 ? t('tools.pv.pick_first_n', { k: place.k, n: place.n }) : t('tools.pv.pick_first');
      }
      box.append(v.el);
    } else if (item.kind === 'geometry') {
      out.commitText = out.commitText || t('tools.pv.same_anyway');
      box.append(h('div', { class: 'warn-box', role: 'note' },
        h('h4', {}, '⚠ ', say(item.sentence)),
        item.t !== null && item.t !== undefined && item.camera ? h('p', {}, t('tools.pv.geometry_where', { camera: item.camera, time: clock(item.t) })) : null,
        // two images of one camera at one moment (two people at once): each one's room view highlights the other too
        h('div', { class: 'crops' }, (item.dets || []).slice(0, 4).map((d, k, all) => imageCell(d.det, 'small',
          all.length === 2 && all[0].camera === all[1].camera ? { also: all[1 - k].det } : {})))));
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

// the buttons under a preview: [Split it first] Commit [Cancel]
// (pickText: which choice is still missing - againstView's, naming the conflict when there are several)
export function previewButtons({ ready, commitText, splitFirst, onCommit, onCancel, onSplitFirst, chooseFirst, pickText }) {
  const commit = h('button', { type: 'button', class: `button pv-commit${splitFirst ? '' : ' primary'}`, disabled: !ready || Boolean(chooseFirst),
    onclick: onCommit }, chooseFirst || (!ready ? pickText || t('tools.pv.pick_first') : commitText || t('tools.do_it')), ready && !chooseFirst ? kbd('Enter') : null);
  return h('div', { class: 'pv-buttons' },
    splitFirst ? h('button', { type: 'button', class: 'button primary', onclick: () => onSplitFirst(splitFirst) }, t('tools.pv.split_first')) : null,
    commit,
    onCancel ? h('button', { type: 'button', class: 'button', onclick: onCancel }, t('tools.cancel'), kbd('Esc')) : null);
}


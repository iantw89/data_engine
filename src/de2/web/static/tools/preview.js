// The preview line and what stands against an edit (docs/REDESIGN.md 12.2), drawn from the server's preview
// (POST edit/preview, or the fresh preview a refused commit carries). One function for every tool:
// againstView(pv, memo, {onChange, onSplitFirst, takeOut}) -> {el, ready, accept, commitText, splitFirst, takeOut}
// * nothing: "Nothing stands against it";
// * machine links: said plainly (they give way by themselves);
// * ONE earlier answer: a warning near the selection with who, when and the images it saw; "Proceed: my new answer
//   replaces it". When the two answers saw different detections of one tracklet: "Both may be right - split it first"
//   is the main button;
// * several earlier answers: summarised with a count per author before they are listed;
// * a chain of people's answers: it blocks until a link is picked (and the page asks again when one pick is not
//   enough: the next preview shows the chain that is left); a chain held through machine links never blocks - the
//   chain view itself (each link judgeable, each tracklet inspectable) is chainview.js;
// * measured geometry: a warning with an instant and camera where both are visible; accept = same anyway. A join's
//   same-time warning (docs/REDESIGN.md 14.5) names each pair of tracklets that causes it (camera, time, the person each
//   is in, the two images at one shared instant) and offers taking the suspect tracklet(s) out first: with
//   {takeOut: true} (the caller sends its body through `asked`) out.takeOut = {offers, clear, choose}; choosing stores
//   the offer in memo.takeOut and asks again (onChange): the next preview is of ONE answer, "Not this person" for those
//   tracklets (left unassigned) and then the join, and says both. "Same person anyway" stays, as a secondary button
//   that is never on Enter (enterOf below; out.warned marks every warning: geometry, same-time, looks_different).
// * looks_different (two groups that look unlike are joined): a warning with the similarity and images, never blocking.
// * an earlier answer recorded several times (statements EQUIVALENT to each other, 12.9) is ONE answer: "given 2
//   times", each author and time listed; they give way together.
// * several chains: numbered in the order to answer them (chainview.js `place`); the button names the one to answer.
// `memo` keeps the person's picks (and each chain view's open links, strips, focus) across re-renders of the same
// pending edit.
import { clock, get, h, kbd, say, t, when } from './kit.js';
import { imageCell } from './detection.js';
import { chainView } from './chainview.js';

// THE request a page sends for a pending edit, preview and commit alike: `body` with what the person chose in the
// preview (kept in `memo`) put in. Every caller of againstView sends both through it, and none adds these itself:
// * the links marked wrong in a chain (memo.picks) as give_way: the server's next preview is of the edit WITH them, so
//   it stops blocking when they are enough - a page that left them out of its preview stayed blocked after the pick;
// * the take-out chosen under a same-time warning, put first (ONE answer: a batch, the top-level fields kept at the
//   top). It belongs to the request it was offered for: the first request sent after the choice binds it; a different
//   request (other marks, another target) drops it - it is never put before an edit it was not offered for.
const TOP = ['accept', 'give_way', 'cause', 'prompt', 'version', 'others', 'others_exact', 'others_seen', 'compare'];
export function asked(body, memo) {
  if (!body || !memo) return body;
  body = { ...body, give_way: [...(memo.picks || [])] };
  const take = memo.takeOut;
  if (!take) return body;
  const top = {};
  const one = {};
  for (const [k, v] of Object.entries(body)) (TOP.includes(k) ? top : one)[k] = v;
  const reqs = body.requests || [one];
  const key = JSON.stringify(reqs);
  if (take.key === undefined) take.key = key;
  else if (take.key !== key) { memo.takeOut = null; return body; }
  return { ...top, requests: [...take.requests, ...reqs] };
}

export function againstView(pv, memo, { onChange, onSplitFirst, onTick, takeOut = false } = {}) {
  memo.picks = memo.picks || new Set();
  const box = h('div', { class: 'server-pv' });
  const out = { el: box, ready: !pv.blocked, accept: [...(pv.accept || [])], commitText: null, splitFirst: null, pickText: null, takeOut: null, warned: false };
  if (memo.takeOut) { // the person chose to take the tracklet(s) out first: this preview is of both, said in order
    box.append(h('div', { class: 'pv-takeout-chosen', role: 'note' },
      memo.takeOut.sentences.map((x) => h('p', {}, say(x))),
      h('p', {}, t('tools.pv.take_out_chosen')),
      (pv.parts || []).length ? h('ol', { class: 'small-text' }, pv.parts.map((x) => h('li', {}, say(x)))) : null,
      h('button', { type: 'button', class: 'linkish', onclick: () => { memo.takeOut = null; onChange && onChange(); } }, t('tools.pv.take_out_cancel'))));
  }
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
  // ONE box per earlier answer: a statement of an answer that is also a link of a chain is drawn inside that chain's
  // box ("the same answer also said"), never as a second box about the same cause
  const answersOf = (c) => new Set((c.links || []).filter((l) => !l.new && !l.machine && l.answer !== null && l.answer !== undefined).map((l) => l.answer));
  const chainList = items.filter((x) => x.kind === 'chain' && !x.group);
  const absorbed = new Map();
  for (const x of items) {
    if (x.kind !== 'statement' || x.group || x.answer === null || x.answer === undefined) continue;
    const c = chainList.find((y) => answersOf(y).has(x.answer));
    if (c) absorbed.set(x, c);
  }
  const alsoOf = (c) => [...absorbed].filter(([, y]) => y === c).map(([x]) => x);
  const statements = items.filter((x) => x.kind === 'statement' && !x.group && !absorbed.has(x));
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
        : h('div', { class: 'crops' }, (item.seen || []).slice(0, 6).map((d) => {
          const cell = imageCell(d.det, 'small');  // outlined: what clashes (in what this edit changes)
          if (d.here) { cell.classList.add('here'); cell.title = t('tools.pv.also_here'); }
          return cell;
        })),
      (item.seen || []).some((d) => d.here) ? h('p', { class: 'muted small-text' }, t('tools.pv.also_here')) : null,
      item.elsewhere ? h('p', { class: 'muted small-text' }, t('tools.pv.elsewhere', { count: item.elsewhere })) : null,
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
  // "What happens to the others" (docs/REDESIGN.md 15): one block per group; an earlier answer a group's choice
  // crosses is drawn under that group (its `group`), not in the list above
  const others = othersView(pv.others, items, memo, { onChange, onTick, chainOf: (item) => {
    const cm = memo.chains[chainNo] || (memo.chains[chainNo] = {});
    chainNo += 1;
    cm.picks = memo.picks;
    const v = chainView(item, cm, { onChange, place: { k: chainNo, n: chains.length, earlier: [], later: false } });
    if (!v.ready) { out.ready = false; out.pickText = out.pickText || t('tools.pv.pick_first'); }
    return v.el;
  } });
  out.others = others.choices;
  out.othersSeen = others.choices ? (memo.othersSeen || []) : null;
  if (others.commitText) out.commitText = others.commitText;
  for (const item of items) {
    if (item.group) continue; // drawn under its group
    if (item.kind === 'chain') {
      const cm = memo.chains[chainNo] || (memo.chains[chainNo] = {}); // each chain its own view state, the picks shared
      const place = { k: chainNo + 1, n: chains.length, earlier: chains.slice(0, chainNo), later: chainNo < chains.length - 1,
        also: alsoOf(item) };
      chainNo += 1;
      cm.picks = memo.picks;
      const v = chainView(item, cm, { onChange, place });
      if (!v.ready) {
        out.ready = false;
        if (!out.pickText) out.pickText = chains.length > 1 ? t('tools.pv.pick_first_n', { k: place.k, n: place.n }) : t('tools.pv.pick_first');
      }
      box.append(v.el);
    } else if (item.kind === 'geometry' && (item.pairs || []).length) {
      // a join's same-time conflict (14.5): which tracklets cause it, and taking the suspect out first
      out.warned = true;
      out.commitText = out.commitText || t('tools.pv.same_anyway');
      const offers = (item.take_out && item.take_out.offers) || [];
      const clear = Boolean(item.take_out && item.take_out.clear);
      if (takeOut && offers.length) out.takeOut = { offers, clear, choose: (o) => { // a further take-out on the preview that already takes some out adds to it (same pending edit)
        const was = memo.takeOut;
        memo.takeOut = was ? { ...was, requests: [...was.requests, ...o.requests], sentences: [...was.sentences, o.sentence] }
          : { requests: o.requests, sentences: [o.sentence] };
        onChange && onChange();
      } };
      const pairs = item.pairs.slice(0, 3);
      box.append(h('div', { class: 'warn-box', role: 'note' },
        h('h4', {}, '⚠ ', say(item.sentence)),
        pairs.map((q) => h('figure', { class: 'pv-pair' },
          h('div', { class: 'crops' }, [q.a, q.b].map((x, k, both) => (x.image ? imageCell(x.image.det, 'small', { also: both[1 - k].det }) : null))),
          h('figcaption', { class: 'small-text' }, t('tools.pv.take_out_pair', { camera: q.camera, time: clock(q.t),
            a_name: q.a.name || '–', a_from: clock(q.a.t0 ?? -1), a_to: clock(q.a.t1 ?? -1),
            b_name: q.b.name || '–', b_from: clock(q.b.t0 ?? -1), b_to: clock(q.b.t1 ?? -1) })))),
        item.pairs.length > pairs.length ? h('p', { class: 'muted small-text' }, t('tools.pv.take_out_more', { count: item.pairs.length - pairs.length })) : null,
        offers.map((o) => h('div', { class: 'pv-takeout' },
          h('p', {}, say(o.sentence)),
          (o.card || []).length ? h('figure', {}, h('div', { class: 'crops' }, o.card.map((d) => imageCell(d.det, 'small'))),
            h('figcaption', { class: 'muted small-text' }, t('tools.pv.take_out_card', { name: (o.sentence.values || {}).identity_name || '' }))) : null)),
        offers.length && !clear ? h('p', {}, t('tools.pv.take_out_unclear')) : null,
        offers.length ? h('p', { class: 'muted small-text' }, t('tools.pv.take_out_what')) : null,
        h('p', { class: 'muted small-text' }, t('tools.pv.anyway_hint'))));
    } else if (item.kind === 'geometry') {
      out.warned = true;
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
      out.warned = true;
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
  if (others.el) box.append(others.el);
  // what would fall off with the moved tracklets is said before the commit, where it is seen (the person may cancel);
  // with the section shown its summary says it (in the unit of the decision), so the fall-off notes are not repeated
  for (const n of pv.notes || []) {
    if (others.el && n.code.startsWith('edit.note.falloff')) continue;
    box.append(h('p', { class: n.code.startsWith('edit.note.falloff') ? 'warn' : 'muted small-text' }, say(n)));
  }
  return out;
}

// "What happens to the others" (docs/REDESIGN.md 15). oth = preview.others: {groups, summary, large, follow}. Each
// group: why (plain words), how many (tracklets, detections, cameras, time), a few images FOR LOOKING (K C L, enlarge
// through the one key map; never counted as seen), the three-way choice with the default marked, and - only when
// the person opens it - the rows inside, each with its image: ticking a row selects that tracklet in the viewer, so it
// becomes part of what the person moves, as their own statement (onTick; seen = the row's image, as the look-alike
// pre-ticks). memo.others holds the person's changes (sent with every preview); `choices` is every group shown with
// its choice (sent with the commit as others + others_exact: a commit on groups the page never showed is stale).
const CHOICES = ['follow', 'stay', 'unassoc'];
function othersView(oth, items, memo, { onChange, onTick, chainOf }) {
  if (!oth || !(oth.groups || []).length) return { el: null, choices: null, commitText: null };
  memo.others = memo.others || {};
  memo.othersOpen = memo.othersOpen || new Set();
  const name = (oth.groups[0].sentence.values || {}).identity_name || '';
  const sec = h('section', { class: 'others', 'aria-label': t('edit.others.title') },
    h('h4', {}, t('edit.others.title')),
    h('p', { class: 'muted small-text' }, t('edit.others.intro', { identity_name: name })));
  const choices = {};
  const keys = new Set(oth.groups.map((g) => g.key));
  const lost = Object.keys(memo.others).filter((k) => !keys.has(k));
  if (lost.length) { // a choice whose group is not there any more is never applied silently: said
    for (const k of lost) delete memo.others[k];
    sec.append(h('p', { class: 'warn', role: 'alert' }, '⚠ ', t('edit.others.lost', { count: lost.length })));
  }
  // groups that change nothing (they stay, by default, all of them with the person) are one folded line: what moves
  // is what the person must see (a large default is never folded: it moves something)
  // (never a "linked" group that carries detections: measured, it is the moved person about half the time - owner's
  // decision 2026-12-01: shown, with its images, so the person looks at it)
  const quiet = (g) => g.choice === 'stay' && g.default === 'stay' && !((g.outcome || {}).alone || {}).tracklets && !g.conflict
    && !(g.reason === 'linked' && g.dets > 0);
  const loud = oth.groups.filter((g) => !quiet(g));
  const calm = oth.groups.filter(quiet);
  for (const g of calm) choices[g.key] = g.choice;
  let calmBox = null;
  if (calm.length) {
    const n = calm.reduce((s, g) => s + g.tracklets, 0);
    calmBox = h('div', { class: 'oth-calm' }, h('button', { type: 'button', class: 'linkish', onclick: () => { memo.othersCalm = !memo.othersCalm; onChange && onChange({ local: true }); } },
      t(memo.othersCalm ? 'edit.others.calm_open' : 'edit.others.calm', { tracklets: n, groups: calm.length, name })));
  }
  // "Stay" for a group nothing holds to the person but what moved is the person's own statement against the person's
  // summary images, shown next to it (fetched once; sent with every preview and the commit as others_seen)
  const needs = oth.groups.find((g) => g.stay_person);
  if (needs && memo.othersSeenFor !== needs.identity) {
    memo.othersSeenFor = needs.identity;
    get(`/edit/thumbs?identities=${needs.identity}&k=4`, { quiet: true }).then((r) => {
      const b = r && r.people && r.people[String(needs.identity)];
      memo.othersSeen = ((b && b.thumbs) || []).slice(0, 4);
      if (memo.othersSeen.length && onChange) onChange();
    }).catch(() => {});
  }
  for (const g of [...loud, ...(memo.othersCalm ? calm : [])]) {
    choices[g.key] = g.choice;
    const box = h('div', { class: `oth-group${g.large ? ' large' : ''}${g.choice !== g.default ? ' changed' : ''}`, 'data-group': g.key });
    box.append(h('p', { class: 'oth-why' }, say(g.sentence)),
      h('p', { class: 'muted small-text' }, t('edit.others.count', { tracklets: g.tracklets, dets: g.dets, cameras: g.cameras ?? '–', from: clock(g.t0 ?? -1), to: clock(g.t1 ?? -1) })));
    if (g.large) box.append(h('p', { class: 'warn' }, '⚠ ', t('edit.others.large', { dets: g.dets })));
    box.append(h('div', { class: 'crops oth-samples' }, (g.samples || []).map((d) => imageCell(d.det, 'small', { look: 'edit.others.title' }))));
    const bar = h('div', { class: 'oth-choice', role: 'radiogroup' });
    // a piece nothing but what moved held to the person (hanging on it, or a part of the rest it cut off: one kind to
    // the person, owner 2026-12-07): "Still <name>" is the person's own statement, "On its own" its own person
    const piece = g.reason === 'only_through';
    for (const c of CHOICES) {
      const ok = (g.options || []).includes(c);
      const label = c === 'stay' ? t(piece ? 'edit.others.choice.still' : 'edit.others.choice.stay', { name })
        : c === 'unassoc' && piece ? t('edit.others.choice.alone') : t(`edit.others.choice.${c}`);
      const why = (g.measured_apart || []).includes(c) ? t('edit.others.cant.measured')
        : c === 'follow' && g.said_apart ? t('edit.others.cant.said', { name })
        : c === 'stay' && g.still_why ? t(`edit.others.still_why.${g.still_why}`, { name }) : t(`edit.others.cant.${c}`);
      bar.append(h('button', { type: 'button', role: 'radio', 'aria-checked': String(g.choice === c), disabled: !ok,
        class: `button small${g.choice === c ? ' primary' : ''}`, title: ok ? '' : why,
        onclick: () => { if (g.choice === c) return; memo.others[g.key] = c; onChange && onChange(); } },
      label, c === g.default ? h('span', { class: 'muted small-text' }, ` (${t('edit.others.default')})`) : null));
    }
    if (g.stay_said || (piece && !g.still_why)) { // what Stay / Still compares the images with: the person as shown
      bar.append(h('span', { class: 'oth-person', title: t('edit.others.stay_as_shown', { name }) },
        (memo.othersSeen || []).slice(0, 3).map((d) => imageCell(d, 'small'))));
    }
    box.append(bar);
    // an option a measurement rules out says so in place, not only in the disabled button's tooltip (12.7 rule 4)
    if ((g.measured_apart || []).length) box.append(h('p', { class: 'muted small-text' }, t('edit.others.cant.measured')));
    if (g.said_apart) box.append(h('p', { class: 'muted small-text' }, t('edit.others.cant.said', { name })));
    if (piece) { // why "Still" is (not) possible, and what "On its own" makes of it, said in place (12.7 rule 4)
      box.append(h('p', { class: 'muted small-text' }, g.still_why ? t(`edit.others.still_why.${g.still_why}`, { name })
        : t(g.choice === 'stay' ? 'edit.others.stay_said' : 'edit.others.still_hint', { name }), ' ', t('edit.others.alone_hint')));
    } else if (g.stay_said && g.choice === 'stay') box.append(h('p', { class: 'muted small-text' }, t('edit.others.stay_said', { name })));
    const alone = (g.outcome || {}).alone;
    if (g.choice === 'follow' && alone && alone.tracklets) box.append(h('p', { class: 'muted small-text' }, t('edit.others.alone', { tracklets: alone.tracklets })));
    if ((g.held_by || []).length) {
      const s = g.held_by[0];
      box.append(h('p', { class: 'small-text' }, t('edit.others.held_by', { who: s.author, when: when(s.ts) })));
    }
    for (const item of items.filter((x) => x.group === g.key)) { // the conflict resolver, under the group it is about
      if (item.kind === 'chain') box.append(chainOf(item));
      else if (item.kind === 'statement') {
        box.append(h('div', { class: 'warn-box', role: 'note' },
          h('h4', {}, '⚠ ', t('tools.pv.earlier_title')),
          h('p', {}, t('tools.pv.earlier_said', { who: item.author, when: when(item.ts), said: say(item.said) })),
          item.choice ? h('p', {}, h('strong', {}, t(`tools.pv.chain_choice.${item.choice}`))) : null,
          h('div', { class: 'crops' }, (item.seen || []).slice(0, 6).map((d) => imageCell(d.det, 'small', { look: true }))),
          h('p', { class: 'muted small-text' }, t('tools.pv.comes_back'))));
      }
    }
    const open = memo.othersOpen.has(g.key);
    box.append(h('button', { type: 'button', class: 'linkish', onclick: () => { if (open) memo.othersOpen.delete(g.key); else memo.othersOpen.add(g.key); onChange && onChange({ local: true }); } },
      open ? t('edit.others.hide_rows') : t('edit.others.show_rows', { count: g.tracklets })));
    if (open) {
      box.append(h('p', { class: 'muted small-text' }, t('edit.others.tick_hint')));
      memo.othersTicked = memo.othersTicked || new Set();
      box.append(h('ul', { class: 'oth-rows', 'data-scroll': `others:${g.key}` }, (g.rows || []).map((r) => h('li', {},
        onTick ? h('input', { type: 'checkbox', checked: memo.othersTicked.has(r.tracklet), 'aria-label': `${r.camera} ${clock(r.t0 ?? -1)}`,
          onchange: (e) => { if (e.target.checked) memo.othersTicked.add(r.tracklet); else memo.othersTicked.delete(r.tracklet); onTick(r.tracklet, e.target.checked); } }) : null,
        // a ticked row's image is what the person saw of a tracklet they move (data-row); the others are for looking
        r.image ? imageCell(r.image.det, 'small', memo.othersTicked.has(r.tracklet) ? { row: r.tracklet } : { look: 'edit.others.title' }) : null,
        h('span', { class: 'small-text' }, ` ${r.camera} · ${clock(r.t0 ?? -1)}–${clock(r.t1 ?? -1)} · ${r.n}`)))));
      if (g.more_rows) box.append(h('p', { class: 'muted small-text' }, t('edit.others.more_rows', { count: g.more_rows })));
    }
    sec.append(box);
  }
  if (calmBox) sec.append(calmBox);
  for (const n of oth.summary || []) sec.append(h('p', { class: 'oth-summary' }, say(n)));
  return { el: sec, choices, commitText: oth.follow ? t('edit.others.do_it', { follow: oth.follow }) : null };
}

// the take-out a page's Enter does instead of the commit: the one clear offer (else null)
export function mainTakeOut(takeOut) { return takeOut && takeOut.clear && takeOut.offers.length === 1 ? takeOut.offers[0] : null; }

// WHAT ENTER DOES under a preview: one rule for every page and every way in (docs/REDESIGN.md 14.5, owner 2026-12-08:
// "I accept removing the 'Enter' as default"). The override of a warning (a same-time conflict, any other measured
// geometry, "they look different": `warned`, all accepted by the one accept 'geometry') is never on Enter and never the
// main button: it stays a button the person clicks. So: the clear take-out when one is offered; else, while a choice is
// missing, its sentence; else, under a warning, a sentence naming the button to click; else the commit.
// enterOf(view, commit) -> {run: function | null, why: sentence | null} (pages whose Enter is their own: commitNow / why).
export function enterOf(v, commit) {
  const main = mainTakeOut(v.takeOut);
  if (main) return { run: () => v.takeOut.choose(main), why: null };
  if (!v.ready) return { run: null, why: v.pickText || t('tools.pv.pick_first') };
  if (v.warned) return { run: null, why: t('tools.pv.enter_warned', { button: v.commitText || t('tools.pv.same_anyway') }) };
  return { run: commit, why: null };
}
// the Enter binding of a page that presses its preview's buttons (`box()`: the element holding them): the .pv-commit
// previewButtons marks, else the sentence previewButtons left on .pv-buttons (data-enter-why) - never the override
export function enterBinding(box, label = 'help.keys.enter') {
  const go = () => box()?.querySelector('.pv-commit') || null;
  const held = () => box()?.querySelector('.pv-buttons[data-enter-why]') || null;
  return { keys: ['Enter'], label, on: () => Boolean(go() || held()), at: () => go() || held(),
    why: () => { const b = go(); if (b) return b.disabled ? b.textContent.trim() || t('keys.why.loading') : null; return held().dataset.enterWhy; },
    run: () => { go().click(); return true; } };
}
// one button per take-out offer: the clear one is the main button (primary, .pv-commit: Enter); with two offers (not
// clear which tracklet is wrong) each names its person and neither is the main one (Enter then says enterOf's why)
function takeOutList(takeOut) {
  const main = mainTakeOut(takeOut);
  const label = (o) => (takeOut.offers.length > 1 ? t('tools.pv.take_out_btn_of', { name: (o.sentence.values || {}).identity_name || '' })
    : o.tracklets.length > 1 ? t('tools.pv.take_out_btn_many', { count: o.tracklets.length }) : t('tools.pv.take_out_btn'));
  return takeOut.offers.map((o) => h('button', { type: 'button', class: `button pv-takeout-btn${o === main ? ' primary pv-commit' : ''}`,
    onclick: () => takeOut.choose(o) }, label(o), o === main ? kbd('Enter') : null));
}
// the same buttons on their own (a page whose commit is its own button: the Work compare's Done)
export function takeOutButtons(takeOut) { return h('div', { class: 'pv-buttons' }, takeOutList(takeOut)); }

// the buttons under a preview: [Split it first | Take it out and join] Commit [Cancel]. `view`: againstView's result
// (ready, commitText, pickText, takeOut, warned come from it; a caller may override ready / commitText / pickText).
// Enter (enterOf): the commit is .pv-commit, primary and shows the Enter hint only when Enter does it. Under a warning
// it is `.pv-anyway`: secondary, no hint, clicked on purpose; .pv-buttons then carries Enter's sentence (data-enter-why).
export function previewButtons({ view = {}, onCommit, onCancel, onSplitFirst, chooseFirst, splitFirst, ...given }) {
  const o = { ready: view.ready, commitText: view.commitText, pickText: view.pickText, takeOut: view.takeOut, warned: view.warned, ...given };
  const { ready, commitText, pickText, takeOut, warned } = o;
  const main = mainTakeOut(takeOut);
  const enter = chooseFirst ? { run: null, why: chooseFirst } : enterOf(o, onCommit);
  const anyway = Boolean(warned) && !main; // the commit overrides a warning: never Enter's target
  const isMain = !splitFirst && !takeOut && !warned;
  const commit = h('button', { type: 'button', class: `button ${warned ? 'pv-anyway' : 'pv-commit'}${isMain ? ' primary' : ''}`,
    disabled: !ready || Boolean(chooseFirst), onclick: onCommit },
  chooseFirst || (!ready ? pickText || t('tools.pv.pick_first') : commitText || t('tools.do_it')), enter.run === onCommit && enter.run ? kbd('Enter') : null);
  const box = h('div', { class: 'pv-buttons' },
    splitFirst ? h('button', { type: 'button', class: 'button primary', onclick: () => onSplitFirst(splitFirst) }, t('tools.pv.split_first')) : null,
    takeOut ? takeOutList(takeOut) : null,
    commit,
    onCancel ? h('button', { type: 'button', class: 'button', onclick: onCancel }, t('tools.cancel'), kbd('Esc')) : null);
  if (anyway) box.dataset.enterWhy = enter.why; // no .pv-commit here: Enter says this (a missing pick, or the button to click)
  return box;
}

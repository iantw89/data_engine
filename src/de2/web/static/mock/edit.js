// The hooks the tracklet tool needs, shared by the Person page and the Work page of the mock-up: the person chooser
// wired to real candidates, the server's real preview (POST edit/preview, which changes nothing) rendered, the
// simulated cases of the 12.2 table (MOCK CONTROL), and the split view wired to the person chooser.
import {
  h, T, N, t, ctx, path, get, serverPreview, mmss, span, fill, personName, when, cell, thumb, chooser, chainView, splitView,
  stressPeople, hash,
} from './core.js';

export function editHooks(person, data) {
  // data: {cands: {suggested, people}, people: [...]}
  const peoplePool = () => (ctx.stress === 'b' ? (data.stressPool ||= stressPeople(data.people.length ? data.people : [person])) : data.people);
  function suggested(about) {
    if (ctx.stress === 'b') return peoplePool().filter((p) => p.likely);
    // real: the machine's suggestions for this person (GET person/{id}/candidates), then people seen at that time
    const s = (data.cands.suggested || []).map((p) => ({ ...p, likely: true }));
    // FAKE: people seen at the same time stand in for the server's per-group suggestions (edit/follow-up)
    const near = data.people.filter((p) => about && p.t0 <= about.t1 && about.t0 <= p.t1 && p.id !== person.id).slice(0, 4).map((p) => ({ ...p, likely: true }));
    const out = [];
    for (const p of [...s, ...near]) if (!out.some((x) => x.id === p.id)) out.push(p);
    return out;
  }
  async function searchServer(num) {
    try {
      const d = await get(`${path(`/person/${person.id}/candidates`)}?limit=8&q=${encodeURIComponent(num)}`);
      return [...d.suggested, ...d.people].map((p) => ({ ...p, reps: p.thumbs }));
    } catch (_) { return []; }
  }
  function chooserFor(g, title, onPick, onCancel, picked) {
    const about = { t0: g.t0, t1: g.t1, camera: g.camera, exclude: [person.id] };
    return chooser({ title, about, suggested: suggested(about), pool: peoplePool(), onPick, onCancel, picked, searchServer });
  }
  function suggestFor(g) { return suggested({ t0: g.t0, t1: g.t1 })[0] || null; }

  // ---------------------------------------------------------------- the server's real preview
  function seenOf(rows) { return Object.fromEntries(rows.map((r) => [String(r.tl), r.samples])); }
  // the rest of the person that was on screen: images of its OTHER tracklets (never of the targets themselves)
  const rest = (rows) => person.rows.filter((r) => r.status === 'in' && !rows.includes(r)).sort((a, b) => b.n - a.n).slice(0, 8).map((r) => r.samples[0]).filter((d) => d !== undefined);
  function belongsReq(rows, target) {
    const base = { level: 'tracklet', targets: rows.map((r) => r.tl), seen: seenOf(rows), identity: person.id, rest: rest(rows) };
    if (!target || target.kind === 'unknown') return { ...base, action: 'not_this' };
    if (target.kind === 'new') return { ...base, action: 'belongs', other: { identity: null, tracklets: null, seen: [], new: true } };
    return { ...base, action: 'belongs', other: { identity: target.id, tracklets: null, seen: (target.thumbs || target.reps || []).map((d) => (typeof d === 'object' ? d.det : d)) } };
  }
  function requestFor(p, rows) {
    if (p.action === 'not_person') return { level: 'tracklet', action: 'not_person', targets: rows.map((r) => r.tl), seen: seenOf(rows) };
    if (p.action === 'not_this') {
      const groups = p.groups || [{ rows, target: null }];
      if (groups.length === 1) return belongsReq(groups[0].rows, groups[0].target);
      return { requests: groups.map((g) => belongsReq(g.rows, g.target)) };
    }
    return null;
  }
  const say = (x) => (x && x.code ? t(x.code, x.values || {}) : '');
  function renderServer(pv, p, rows, rerender) {
    const box = h('div', { class: 'server-pv' });
    if (!pv) { box.append(h('p', { class: 'muted small-text' }, T('pv.live_unavailable'))); return box; }
    box.dataset.sentence = say(pv.sentence); // the page shows the server's sentence as the preview line
    if (pv.machine && pv.machine.sentence) box.append(h('p', { class: 'pv-machine' }, '⛓ ', say(pv.machine.sentence)));
    let ready = !pv.blocked;
    let commit = null;
    let alt = null;
    const statements = (pv.against || []).filter((x) => x.kind === 'statement');
    if (statements.length) {
      commit = statements.length > 1 ? T('many.proceed', { count: statements.length }) : T('c.proceed');
      if (statements.some((x) => x.offer_split)) alt = 'split';
      const one = (item) => h('div', { class: 'stmt' }, h('p', {}, h('strong', {}, item.author), ` · ${when(item.ts)} · `, say(item.said) || say(item.statement)),
        h('div', { class: 'crops' }, (item.seen || []).slice(0, 6).map((d) => cell(d.det, 'small'))));
      if (statements.length === 1) {
        const item = statements[0];
        box.append(h('div', { class: 'warn-box' }, h('h4', {}, '⚠ ', item.differing_views ? T('c2.title') : T('c.title')), one(item)));
      } else {
        // several earlier answers: summarised first (who, how many), listed on demand
        const authors = {};
        for (const x of statements) authors[x.author] = (authors[x.author] || 0) + 1;
        const open = p.showMany;
        box.append(h('div', { class: 'warn-box' }, h('h4', {}, '⚠ ', T('many.title', { count: statements.length })),
          h('p', {}, Object.entries(authors).map(([a, n]) => `${a}: ${n}`).join(' · '), ' · ', T('many.back'),
            statements.some((x) => x.differing_views) ? h('span', {}, ' ', T('many.differing')) : null),
          h('button', { type: 'button', class: 'linkish', onclick: () => { p.showMany = !open; rerender(); } }, open ? T('tl.less') : T('many.show', { count: statements.length })),
          open ? statements.map(one) : null));
      }
    }
    for (const item of pv.against || []) {
      if (item.kind === 'statement') {
        continue;
      } else if (item.kind === 'chain') {
        const chain = item.view || (item.view = {
          nodes: item.tracklets.map((x) => ({ det: x.dets[0] ? x.dets[0].det : rows[0].samples[0], label: `${x.camera} ${mmss(x.t0)}` })),
          links: item.links.slice(0, -1).map((l) => ({ kind: l.machine ? 'machine' : 'human', rel: l.relation === 'different' ? 'different' : 'same', who: l.author, when: l.ts ? when(l.ts) : '', suspect: l.may_give_way })),
          closing: (item.links[item.links.length - 1] || {}).relation === 'same' ? 'same' : 'different', need: 1,
        });
        const v = chainView(chain, rerender);
        ready = ready || v.dataset.ready === '1';
        if (v.dataset.ready !== '1') ready = false;
        box.append(v);
      } else if (item.kind === 'geometry') {
        commit = T('c.proceed');
        box.append(h('div', { class: 'warn-box' }, h('h4', {}, '⚠ ', say(item.sentence)), h('div', { class: 'crops' }, (item.dets || []).slice(0, 4).map((d) => cell(d.det, 'small')))));
      } else if (item.kind === 'flipped') {
        box.append(h('p', { class: 'warn' }, T('pv.flipped')));
      }
    }
    if (!(pv.against || []).length) box.append(h('p', { class: 'pv-ok' }, '✓ ', T('pv.nothing_against')));
    for (const n of pv.notes || []) box.append(h('p', { class: 'muted small-text' }, say(n)));
    box.dataset.ready = ready ? '1' : '0';
    if (commit) box.dataset.commit = commit;
    if (alt) box.dataset.alt = alt;
    return box;
  }

  // ---------------------------------------------------------------- the simulated cases (MOCK CONTROL)
  function earlier() {
    // FAKE: an earlier answer (its author and time are those of a real statement about this person, when there is one)
    const s = data.statements && data.statements[0];
    return { who: s ? s.author : 'ian', when: when(s ? s.ts : Date.now() - 86400000) };
  }
  function fakeAgainst(sc, p, rows, rerender) {
    const first = rows[0];
    const e = earlier();
    if (sc === 'a') return h('p', { class: 'pv-ok' }, '✓ ', T('pv.nothing_against'));
    if (sc === 'b') {
      // FAKE: the machine links the edit cuts
      return h('p', { class: 'pv-machine' }, '⛓ ', T('pv.machine', { links: T('pv.links', { count: rows.length > 1 ? 3 : 2 }), t1: mmss(first.t0 + 8), t2: mmss(Math.max(first.t0 + 20, first.t1 - 15)) }));
    }
    if (sc === 'c') {
      const seen = [...first.samples.slice(0, 2), ...(person.reps || []).slice(0, 3)].slice(0, 5);
      const box = h('div', { class: 'warn-box', role: 'note' }, h('h4', {}, '⚠ ', T('c.title')), h('p', {}, T('c.said', { ...e, name: personName(person) })),
        h('div', { class: 'crops' }, seen.map((d) => cell(typeof d === 'object' ? d.det : d, 'small'))));
      box.dataset.commit = T('c.proceed');
      return box;
    }
    if (sc === 'c2') {
      const long = [...rows].sort((a, b) => b.n - a.n)[0];
      const box = h('div', { class: 'warn-box', role: 'note' }, h('h4', {}, '⚠ ', T('c2.title')),
        h('p', {}, T('c2.said', { ...e, name: personName(person), early: mmss(long.t0 + 3), late: mmss(long.t1 - 3) })),
        h('div', { class: 'seen-pair' },
          h('figure', {}, cell(long.samples[0], 'small', { row: long.id }), h('figcaption', {}, T('c2.earlier'))),
          h('figure', {}, cell(long.samples[long.samples.length - 1], 'small', { row: long.id }), h('figcaption', {}, T('c2.now')))));
      box.dataset.commit = T('c.proceed');
      box.dataset.alt = 'split';
      return box;
    }
    if (sc === 'many') return manyAnswers(p, rows, rerender);
    // chains: d = with a machine link (not blocking), d2 = people's answers only (blocks), d3 = two must give way
    if (!p.chain) p.chain = makeChain(sc, rows);
    const v = chainView(p.chain, rerender);
    if (v.dataset.ready === '1' && v.dataset.pickText) p.extraResult = T('res.chain', { link: v.dataset.pickText });
    return v;
  }
  function makeChain(sc, rows) {
    // FAKE: the whole chain - nodes are real tracklets of this person, the links are made up
    const others = person.rows.filter((r) => r.status === 'in' && !rows.includes(r)).sort((a, b) => b.n - a.n);
    const e = earlier();
    const node = (r) => ({ det: r.samples[Math.floor(r.samples.length / 2)], label: `${r.camera} ${mmss(r.t0)}`, row: r.id });
    const nodes = [{ ...node(rows[0]), label: T('d.selection') }];
    const links = [];
    const long = ctx.stress === 'c';
    const count = long ? 9 : 3;
    for (let i = 0; i < count; i += 1) {
      const r = others[i % Math.max(1, others.length)] || rows[0];
      nodes.push(node(r));
      let kind = 'human';
      if (sc === 'd' && i === 1) kind = 'machine';
      if (long && (i === 2 || i === 5)) kind = 'machine';
      const who = i % 3 === 2 ? 'ana' : e.who;
      links.push({ kind, rel: 'same', who, when: when(Date.now() - (i + 1) * 5400000), strength: kind === 'machine' ? 0.2 + 0.1 * i : 1,
        // FAKE: which answers are likeliest wrong (few images seen, oldest); a long chain shows these and its ends
        suspect: kind === 'human' && (!long || i === 0 || i === 4 || i === count - 1) });
    }
    if (long && sc !== 'd') for (const l of links) if (l.kind === 'machine') l.kind = 'human', l.suspect = false; // a chain of answers alone
    return { nodes, links, closing: 'different', need: sc === 'd3' ? 2 : 1, onNode: null };
  }
  // stress (d): many earlier answers stand against a big edit - summarised first, listed on demand
  function manyAnswers(p, rows, rerender) {
    const e = earlier();
    // FAKE: 7 earlier answers, 5 of the reader's and 2 of another labeler
    const items = Array.from({ length: 7 }, (_, i) => ({ who: i < 5 ? e.who : 'ana', when: when(Date.now() - (i + 2) * 7200000), row: rows[(i * 13) % rows.length] }));
    const open = p.showMany;
    const box = h('div', { class: 'warn-box', role: 'note' }, h('h4', {}, '⚠ ', T('many.title', { count: items.length })),
      h('p', {}, T('many.who', { mine: 5, other: 2, other_name: 'ana' })),
      h('button', { type: 'button', class: 'linkish', onclick: () => { p.showMany = !open; rerender(); } }, open ? T('tl.less') : T('many.show', { count: items.length })),
      open ? h('ul', { class: 'many-list' }, items.map((x) => h('li', {}, h('span', { class: 'crops' }, x.row.samples.slice(0, 2).map((d) => cell(d, 'small', { row: x.row.id }))),
        h('span', {}, h('strong', {}, x.who), ` · ${x.when} · `, T('many.said', { camera: x.row.camera, time: mmss(x.row.t0), name: personName(person) }))))) : null);
    box.dataset.commit = T('many.proceed', { count: items.length });
    return box;
  }

  // ---------------------------------------------------------------- the split view, wired
  function splitFor(split, onCancel, onCommit) {
    const about = { t0: Math.min(...split.rows.map((r) => r.t0)), t1: Math.max(...split.rows.map((r) => r.t1)), camera: split.rows[0].camera, exclude: [person.id] };
    const sugg = suggested(about);
    const view = splitView({
      rows: split.rows, person, mode: 'split', state: split.view, preset: split.preset, zoomAt: split.zoomAt, why: split.why,
      suggested: sugg, pool: peoplePool(),
      // FAKE: the machine's suggestion for the parts that are not this person (real rule: geometry + appearance)
      suggestFor: () => (sugg[0] ? sugg[0] : { kind: 'unknown' }),
      onCancel, onCommit,
      onPreview: async ({ marks }) => {
        if (ctx.scenario !== 'live' || person.stress || split.rows.length !== 1 || split.rows[0].id !== split.rows[0].tl) return null;
        const r = split.rows[0];
        const pv = await serverPreview({ level: 'tracklet', action: 'split', targets: [r.tl], seen: { [r.tl]: r.samples }, at: marks.map((m) => m.det) });
        return pv ? renderServer(pv, { action: 'split' }, split.rows, () => {}) : null;
      },
    });
    split.view = split.view || view.state;
    return view;
  }

  return { chooserFor, suggestFor, requestFor, renderServer, fakeAgainst, splitFor, suggested, peoplePool, searchServer };
}

// person rows from GET edit/person/{id}: tracks -> cameras -> tracklets
export function rowsFromTracks(tracks) {
  const rows = [];
  for (const tr of tracks) {
    for (const c of tr.cameras) {
      for (const x of c.tracklets) {
        rows.push({ id: x.id, tl: x.id, lo: 0, hi: x.n - 1, camera: c.camera, t0: x.t0, t1: x.t1, n: x.n, track: tr.k,
          samples: x.samples.map((s) => s.det), sampleT: x.samples.map((s) => s.t), status: 'in', one: x.one_person });
      }
    }
  }
  return rows;
}
export { hash };

// Suggested groups of unassigned people and their suggested person (docs/REDESIGN.md 12.11), for the People page's
// Unassigned list. A GROUP is several unassigned people that the camera's single-camera tracker followed as one object
// (server: de2.groups); it is drawn as one frame around its boxes:
// * the header says why they are grouped and what the group holds (camera, time, unassigned people, tracklets,
//   detections);
// * COLLAPSED (the default) one image per member in time order - a strip, each image with its own tick - and beside it
//   the suggested person's image to compare with (the image of that person's track right before / after, or the 3D
//   match), all with K C L and enlarge; EXPANDED ("Show every box") the members' ordinary boxes (identity.js
//   fragmentCard: four images, More images);
// * the suggestion line: the person, how strong, the reasons in plain words - or why there is none (nothing measured,
//   or the signals name different people: both are said) - and "checking 3D..." while that part is computed;
// * the actions: "These are <name>" (Y), "Another person..." , "Not <name>" (X), "Not a person". They act on the
//   group's ticked members, or on all of them when none is ticked; each one is the page's ordinary pending edit (the
//   bar at the bottom: preview, then Enter), so it is ONE answer with ONE undo.
// A lone box with a suggestion gets the same suggestion line (suggestionBlock) under its images.
// Nothing here keeps state: the page passes what is selected / expanded / current and redraws.
import { clock, count, h, kbd, nameOf, say, span, t } from './kit.js';
import { imageCell } from './detection.js';

// a reason {code, values} with the people named as the reader reads them (names from the suggestion's `names`)
function reasonText(r, names) {
  const v = { ...(r.values || {}) };
  const nm = (id) => (names && names[String(id)]) || t('identity.person', { n: String(id) });
  for (const [k, out] of [['identity', 'name'], ['a', 'a_name'], ['b', 'b_name']]) if (v[k] !== undefined && v[k] !== null) v[out] = nm(v[k]);
  return say({ code: r.code, values: v });
}

export function personChoice(s) {
  // the chooser's choice shape (chooser.js onPick): {kind: 'person', identity, label, thumbs, ...}; the comparison
  // images are what the person saw of them
  const p = s.person;
  return { kind: 'person', identity: p.identity, label: p.label, thumbs: (p.compare || []).map((c) => c.det).concat(p.thumbs || []).slice(0, 3),
    t0: p.t0, t1: p.t1, cameras: p.cameras, suggested: true };
}

// the suggestion line (a group's or a lone box's): {el}; o: {onAccept, onOther, onApart, onNotPerson, stale}
export function suggestionBlock(s, o = {}) {
  const box = h('div', { class: `grp-sugg${s && s.person ? ` band-${s.band || 'weak'}` : ''}`, 'aria-live': 'polite' });
  if (!s) return box;
  const names = s.names || {};
  const reasons = (s.reasons || []).map((r) => reasonText(r, names)).filter(Boolean);
  const pending = s.pending ? h('span', { class: 'muted small-text grp-pending' }, ' · ', t('groups.pending')) : null;
  if (s.person) {
    const who = nameOf(s.person);
    box.append(
      h('div', { class: 'grp-sugg-line' },
        h('span', { class: 'grp-sugg-who' }, t('groups.suggested'), ' ', h('strong', {}, who)),
        h('span', { class: `badge grp-band band-${s.band || 'weak'}` }, t(`groups.band.${s.band || 'weak'}`)), pending),
      reasons.length ? h('p', { class: 'grp-reasons small-text' }, reasons.join(' · ')) : null,
      o.actions === false ? null : h('div', { class: 'grp-acts' },
        h('button', { type: 'button', class: 'button small primary grp-accept', onclick: (e) => { e.stopPropagation(); o.onAccept && o.onAccept(); } },
          kbd('Y'), o.single ? t('groups.accept_one', { name: who }) : t('groups.accept', { name: who })),
        h('button', { type: 'button', class: 'button small grp-other', onclick: (e) => { e.stopPropagation(); o.onOther && o.onOther(); } }, t('groups.other')),
        h('button', { type: 'button', class: 'button small grp-apart', onclick: (e) => { e.stopPropagation(); o.onApart && o.onApart(); } },
          kbd('X'), t('groups.apart', { name: who })),
        o.onUnsure ? h('button', { type: 'button', class: 'button small grp-unsure', onclick: (e) => { e.stopPropagation(); o.onUnsure(); } },
          kbd('Q'), t('groups.unsure')) : null,
        o.onNotPerson ? h('button', { type: 'button', class: 'button small grp-notperson', onclick: (e) => { e.stopPropagation(); o.onNotPerson(); } }, t('edit.tracklet.not_person')) : null));
  } else {
    box.append(h('div', { class: 'grp-sugg-line' },
      h('span', { class: 'muted' }, s.disagree ? t('groups.none_disagree') : t('groups.none')), pending),
    reasons.length ? h('p', { class: 'grp-reasons small-text muted' }, reasons.join(' · ')) : null,
    o.actions === false || !o.group ? null : h('div', { class: 'grp-acts' },
      h('button', { type: 'button', class: 'button small grp-other', onclick: (e) => { e.stopPropagation(); o.onOther && o.onOther(); } }, t('groups.choose')),
      o.onNotPerson ? h('button', { type: 'button', class: 'button small grp-notperson', onclick: (e) => { e.stopPropagation(); o.onNotPerson(); } }, t('edit.tracklet.not_person')) : null));
  }
  if (o.wasUnsure && s.person) box.append(h('p', { class: 'muted small-text' }, t('groups.was_unsure')));
  if (o.stale) box.append(h('p', { class: 'warn small-text' }, t('groups.changed'), ' ',
    h('button', { type: 'button', class: 'linkish', onclick: (e) => { e.stopPropagation(); o.onReload && o.onReload(); } }, t('groups.read_again'))));
  return box;
}

// the suggested person's images to compare with (for looking: another person's images)
export function compareImages(s) {
  if (!s || !s.person || !(s.person.compare || []).length) return null;
  const why = { before: 'groups.cmp.before', after: 'groups.cmp.after', '3d': 'groups.cmp.3d', looks: 'groups.cmp.looks' };
  return h('div', { class: 'grp-compare' },
    h('span', { class: 'small-text muted grp-compare-title' }, nameOf(s.person)),
    // loaded FIRST (crop.js loadNear's priority): they are what the person judges by
    h('div', { class: 'grp-compare-crops' }, s.person.compare.map((c) => h('figure', { class: 'grp-fig' },
      imageCell(c.det, 'small', { look: 'groups.look_only', priority: true }), h('figcaption', { class: 'small-text muted' }, t(why[c.why] || 'groups.cmp.looks'))))));
}

// a group as one frame. o: {selected: Set(identity), open: bool, current: bool, frags: Map(identity -> fragment),
// cardFor(f), onTick(f, on), onTickAll(on), onExpand(), onAccept(), onOther(), onApart(), onNotPerson(), stale, onReload,
// stripMax}
export function groupFrame(e, o) {
  const frags = e.members.map((id) => o.frags.get(id)).filter(Boolean);
  const sel = frags.filter((f) => o.selected.has(f.identity));
  const all = h('input', { type: 'checkbox', checked: sel.length === frags.length && frags.length > 0, 'aria-label': t('groups.select_all', { count: frags.length }),
    onclick: (ev) => ev.stopPropagation(), onchange: (ev) => o.onTickAll(ev.target.checked) });
  all.indeterminate = sel.length > 0 && sel.length < frags.length;
  const head = h('div', { class: 'grp-head' },
    h('label', { class: 'grp-all' }, all, ' ', t('groups.select_all', { count: frags.length })),
    h('strong', {}, t('groups.head', { camera: e.cameras.join(', ') })),
    h('span', { class: 'muted small-text' }, [span(e.t0, e.t1), t('groups.people', { count: frags.length }), count('tracklets', e.n_tracklets), count('dets', e.n)].join(' · ')),
    h('button', { type: 'button', class: 'linkish grp-expand', 'aria-expanded': String(Boolean(o.open)), onclick: (ev) => { ev.stopPropagation(); o.onExpand(); } },
      o.open ? t('groups.collapse') : t('groups.expand')));
  const why = h('p', { class: 'grp-why small-text muted' }, t('groups.why_grouped', { gap: e.header && e.header.values ? e.header.values.gap : 2 }));
  let body;
  if (o.open) {
    body = h('div', { class: 'frag-list grp-members' }, frags.map((f) => o.cardFor(f)));
  } else {
    const max = o.stripMax || 12;
    const strip = (e.strip || []).filter((x) => o.frags.has(x.identity));
    const shown = strip.slice(0, max);
    body = h('div', { class: 'grp-row' },
      h('div', { class: 'grp-strip' }, shown.map((x) => {
        const f = o.frags.get(x.identity);
        const on = o.selected.has(x.identity);
        const tick = h('input', { type: 'checkbox', checked: on, 'aria-label': t('tools.frag.select', { name: nameOf(f) }),
          onclick: (ev) => ev.stopPropagation(), onchange: (ev) => o.onTick(f, ev.target.checked) });
        return h('figure', { class: `grp-member${on ? ' on' : ''}`, 'data-identity': String(x.identity) },
          imageCell(x.det, 'small', { row: x.tracklet, nocaption: true }),
          h('figcaption', {}, tick, ' ', h('a', { href: `/r/${encodeURIComponent(o.recording)}/people/${x.identity}`, target: '_blank', rel: 'noopener',
            onclick: (ev) => ev.stopPropagation(), title: t('tools.frag.open_page') }, nameOf(f)), h('br'), `${clock(x.t)} · ${count('dets', f.n)}`));
      }), strip.length > max ? h('button', { type: 'button', class: 'linkish grp-more', onclick: (ev) => { ev.stopPropagation(); o.onExpand(); } },
        t('groups.more_members', { count: strip.length - max })) : null),
      compareImages(e.suggestion));
  }
  // a crowded scene: the skeleton is what says which of the bodies in a small crop is meant, so it stays drawn there
  // even when the person switched skeletons off (K); it still fades under the pointer (style.css .grp-crowded)
  const crowded = Boolean(e.suggestion && e.suggestion.crowded);
  const frame = h('section', { class: `grp-frame${o.current ? ' current' : ''}${sel.length ? ' on' : ''}${crowded ? ' grp-crowded' : ''}`, 'data-group': e.key,
    'aria-label': t('groups.head', { camera: e.cameras.join(', ') }) },
  head, why, body,
  suggestionBlock(e.suggestion, { group: true, onAccept: o.onAccept, onOther: o.onOther, onApart: o.onApart, onNotPerson: o.onNotPerson,
    onUnsure: o.onUnsure, wasUnsure: o.wasUnsure, stale: o.stale, onReload: o.onReload }));
  return frame;
}

// what a collapsed group shows of each member (the strip): {identity: [det]} - what the person saw of it
export function stripSeen(e) {
  const out = new Map();
  for (const x of e.strip || []) { if (!out.has(x.identity)) out.set(x.identity, []); out.get(x.identity).push(x); }
  return out;
}

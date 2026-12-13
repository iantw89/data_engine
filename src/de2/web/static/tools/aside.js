// Set-aside questions (de2/aside.py, docs/REDESIGN.md 12.4.1): what a person answered "not sure" or skipped, listed
// where it blocks something - the Person page's "Left to do", under the check it keeps open - with the way back:
// "Look again" opens it in Work's review run (/suggested?person=N&aside=1&prompt=<id>), where only what is set aside during
// the review closes it. One list per person from ONE source (GET prompt/aside?identity=), split by what each item is:
// * same (a pair of people): under Complete; a manager may mark a pair two or more people were not sure about
//   "Nobody can tell" (POST prompt/cant-tell), and take it back (POST prompt/reopen);
// * purity / looks / change: under Pure; person (is this a person?): its own line;
// * note (a "not sure" in the edit bar with no prompt open): the user's own, "Show" reveals its tracklets in the
//   viewer, "Remove note" dismisses it (POST prompt/dismiss).
// Each item says whose it is and when, whether it came back (a person's answer changed what was judged) and whether
// others were not sure too. A labeller sees others' items as one folded line; a manager sees them.
import { h, nameOf, post, say, t, thumbImg, toast, when } from './kit.js';
import { viewerHolding } from './registry.js';

const CHECK_OF = { same: 'complete', purity: 'pure', looks: 'pure', change: 'pure', person: 'asked', note: 'notes' };

// {complete: [li], pure: [li], asked: [li], notes: [li], cantTell: [li]} for one person's page
export function asideEntries(got, { person, recording, manager, onChanged }) {
  const out = { complete: [], pure: [], asked: [], notes: [], cantTell: [] };
  if (!got) return out;
  const others = { complete: [], pure: [], asked: [], notes: [] };
  for (const it of got.items || []) {
    const where = CHECK_OF[it.kind] || 'asked';
    if (it.mine) out[where].push(entry(it, { person, recording, manager, onChanged }));
    else others[where].push(it);
  }
  for (const [where, list] of Object.entries(others)) {
    if (!list.length) continue;
    if (manager) out[where].push(...list.map((it) => entry(it, { person, recording, manager, onChanged })));
    else out[where].push(h('li', { class: 'muted small-text' }, t('aside.others', { count: list.length })));
  }
  for (const c of got.cant_tell || []) out.cantTell.push(cantTellEntry(c, { person, manager, onChanged }));
  return out;
}

function thumbs(dets) {
  return h('span', { class: 'aside-thumbs' }, (dets || []).slice(0, 3).map((d) => thumbImg(d, '', { pose: true })));
}

function otherName(it, person) {
  const k = it.identities.findIndex((i) => i !== person);
  return k >= 0 ? (it.names && it.names[k]) || nameOf({ identity: it.identities[k] }) : '';
}

function whoLine(it) {
  const mine = it.mine ? t(`aside.mine.${it.mine.state}`, { when: when(it.mine.ts) }) : null;
  const theirs = (it.others || []).map((o) => t(`aside.theirs.${o.state}`, { who: o.by, when: when(o.ts) }));
  return [mine, ...theirs].filter(Boolean).join(' · ');
}

function entry(it, { person, recording, manager, onChanged }) {
  const what = it.kind === 'same' ? t('aside.what.same', { name: otherName(it, person) })
    : it.kind === 'note' ? t('aside.what.note', { count: (it.tracklets || []).length })
      : it.sentence ? say(it.sentence) : t(`aside.what.${it.kind}`);
  const look = it.open ? h('a', { class: 'button small primary', href: `/r/${encodeURIComponent(recording)}/suggested?person=${person}&aside=1&prompt=${encodeURIComponent(it.open)}` }, t('aside.look_again')) : null;
  const show = it.kind === 'note' ? h('button', { type: 'button', class: 'button small', onclick: () => reveal(it.tracklets || []) }, t('aside.show')) : null;
  const drop = it.kind === 'note' ? h('button', { type: 'button', class: 'linkish', onclick: () => act('/prompt/dismiss', { key: it.key }, onChanged) }, t('aside.remove_note')) : null;
  const cant = manager && it.kind === 'same' && it.hard && it.a && it.b
    ? h('button', { type: 'button', class: 'button small', title: t('aside.cant_tell_hint'), onclick: () => act('/prompt/cant-tell', { a: it.a, b: it.b }, onChanged) }, t('aside.cant_tell')) : null;
  return h('li', { class: `aside-item${it.returned ? ' back' : ''}`, 'data-key': it.key },
    thumbs(it.seen),
    h('span', { class: 'aside-text' }, h('span', {}, what),
      h('small', { class: 'muted' }, whoLine(it)),
      it.returned ? h('small', { class: 'aside-back' }, say(it.returned)) : null,
      it.hard ? h('small', { class: 'aside-hard' }, t('aside.hard')) : null),
    h('span', { class: 'aside-acts' }, look, show, cant, drop));
}

function cantTellEntry(c, { person, manager, onChanged }) {
  const k = c.identities.findIndex((i) => i !== person);
  const name = k >= 0 ? (c.names && c.names[k]) || nameOf({ identity: c.identities[k] }) : '';
  return h('li', { class: 'aside-item cant' }, thumbs(c.seen),
    h('span', { class: 'aside-text' }, h('span', {}, t('aside.cant_told', { name })),
      h('small', { class: 'muted' }, t('aside.cant_by', { who: c.by, when: when(c.ts) }))),
    manager ? h('span', { class: 'aside-acts' }, h('button', { type: 'button', class: 'linkish', onclick: () => act('/prompt/reopen', { a: c.a, b: c.b }, onChanged) }, t('aside.reopen'))) : null);
}

async function act(path, body, onChanged) {
  try { await post(path, body); } catch (_) { return; } // (the request's own toast says why)
  if (onChanged) onChanged();
}

// a note's tracklets shown in the viewer that lists them (the person's)
function reveal(tracklets) {
  for (const tl of tracklets) {
    const V = viewerHolding(tl);
    if (V) { V.reveal(tl, true); return; }
  }
  toast(t('aside.not_here'));
}

// one line for Work's head: "Set aside by you: N" (a review run of all of them)
export function asideLink(n, recording) {
  if (!n) return null;
  return h('a', { class: 'aside-link', href: `/r/${encodeURIComponent(recording)}/suggested?aside=1` }, t('aside.mine_count', { count: n }));
}


// "Someone else" on an image (docs/REDESIGN.md 12.1 / 12.5): ONE mechanism for every page.
// "Someone else" is a membership statement about the image's TRACKLET, so it opens the tracklet tool on that tracklet
// wherever the image is shown - it never depends on what the page happens to have open:
//   1. the server says which tracklet and person the image is in now (GET edit/someone-else);
//   2. the tool is found or made for that person: (a) a viewer of that person already open on the page, (b) a folded
//      HOST of that person - the card or lane the image sits in (a compare card, a gap or Unassigned card, a People
//      lane...) - unfolded in place, (c) where the page has no host (the Log, a result line, a dialog): the person's
//      viewer in a dialog;
//   3. the tracklet is revealed and selected, with "Not this person" chosen and its preview line - or Split first on
//      a long tracklet (where it likeliest changes person).
// An image in no tracklet (untracked) has no person to leave: that is said plainly, with the detection verdicts.
// Pages only declare their hosts (host(el, {identity, viewer, unfold})); they keep no handler of their own.
// viewerWithBar(data, opts) is the viewer + edit bar every host shows (the Person page's tool, compact or not).
import { ctx, fill, get, h, keepPlace, t, toast } from './kit.js';
import { createViewer } from './viewer.js';
import { createEditBar } from './editbar.js';
import { splitView } from './split.js';
import { modal } from '../popup.js';

const hosts = new Set(); // {el, identity(), viewer(), unfold()}
const flagListeners = new Set();

// a host of one person's tracklets: identity (a number or a function), viewer() -> the open viewer or null,
// unfold() -> (async) the viewer after unfolding the host in place. Forgotten once the element leaves the page.
export function host(el, spec) {
  const entry = { el, identity: typeof spec.identity === 'function' ? spec.identity : () => spec.identity,
    viewer: spec.viewer || (() => null), unfold: spec.unfold || (async () => null) };
  hosts.add(entry);
  return entry;
}
export function forgetHost(entry) { hosts.delete(entry); }

// pages that care which images were flagged on what they show (a compare card's later "Same" must not count them)
export function onFlag(fn) { flagListeners.add(fn); return () => flagListeners.delete(fn); }
export function noteFlag(det, info = null) { for (const fn of [...flagListeners]) { try { fn(Number(det), info); } catch (err) { console.error(err); } } }

// the viewer + edit bar of one person (GET edit/person/{id}); after a commit it reads itself again unless the host
// says what to do (opts.onCommitted)
export function viewerWithBar(data, opts = {}) {
  let bar = null;
  const V = createViewer(data, {
    compact: opts.compact ?? true, lookFirst: opts.lookFirst ?? false, reserved: opts.reserved ?? 0, openTracks: opts.openTracks,
    extraRest: opts.extraRest,
    onSelection: () => { if (!bar) return; if (bar.pending) { if (!V.sel.size || bar.pending.action === 'split') bar.pending = null; else bar.pending.server = undefined; } bar.render(); },
    onRender: () => { if (bar) bar.render(); },
    lookFor: (r, close) => { const el = splitView({ rows: [r], mode: 'look', identity: V.person }); el.append(h('button', { type: 'button', class: 'button small', onclick: close }, t('crop.close'))); return el; },
  });
  const reread = () => keepPlace(async () => { try { V.setData(await get(`/edit/person/${V.person.id}?per=6`, { quiet: true })); } catch (_) { /* the person is gone: its host is redrawn by its page */ } });
  bar = createEditBar(V, { prompt: opts.prompt, resultNote: opts.resultNote,
    onCommitted: (reply) => { if (!reply || reply.refused) return; if (opts.onCommitted) opts.onCommitted(reply, V); else reread(); } });
  V.bar = bar;
  V.reread = reread;
  return V;
}

function live() {
  for (const x of [...hosts]) if (!x.el.isConnected) hosts.delete(x);
  return [...hosts];
}

// the tracklet tool on the image's tracklet, wherever the image is
export async function someoneElse(det, cell = null) {
  det = Number(det);
  let info;
  try { info = await get(`/edit/someone-else?det=${det}`, { quiet: true }); } catch (err) {
    if (err && err.code === 'edit.no_tracklet') { untracked(det); return null; }
    toast(t((err && err.code) || 'error.internal', (err && err.values) || {}), 'error');
    return null;
  }
  noteFlag(det, info);
  if (info.identity === null || info.identity === undefined) { untracked(det, info); return null; }
  const V = await toolFor(info, det, cell);
  if (!V) return null;
  act(V, info, det);
  return { V, info };
}

// the viewer that shows a tracklet of a person: (a) a host around the image, (b) an open viewer of the person, (c) any
// host of the person unfolded, (d) the person's viewer in a dialog
async function toolFor(info, det, cell) {
  const source = cell && cell.isConnected ? cell : document.querySelector(`.img-cell[data-det="${det}"]`);
  const mine = live().filter((x) => x.identity() === info.identity);
  const holds = (x) => { const V = x.viewer(); return V && V.byId(info.tracklet) ? V : null; };
  // (a) a host around the image, (b) an open viewer of the person, (c) any host of the person (unfolded)
  const around = source ? mine.filter((x) => x.el.contains(source)).sort((a, b) => (a.el.contains(b.el) ? 1 : -1)) : [];
  const ordered = [...around, ...mine.filter((x) => holds(x)), ...mine];
  let V = null;
  for (const x of ordered) {
    V = holds(x) || await x.unfold();
    if (V && V.byId(info.tracklet)) break;
    V = null;
  }
  if (!V) V = await inDialog(info);
  return V;
}

// C, the neighbours check: the split view on the image's tracklet with the suggested stretch marked and painted with
// the verdict (info = GET edit/neighbours), wherever the image is. False when no tool can show it (no person).
export async function openStretch(det, verdict, info, cell = null) {
  if (info.identity === null || info.identity === undefined) return false;
  const V = await toolFor({ identity: info.identity, tracklet: info.tracklet }, Number(det), cell);
  if (!V) return false;
  V.bar.openStretch(info, verdict);
  return true;
}

function act(V, info, det) {
  V.reveal(info.tracklet, true);
  if (info.split_first) {
    V.bar.pending = { action: 'split', memo: {}, zoomAt: info.at ?? det,
      why: info.reasons && info.reasons.length ? info.reasons.map((r) => t(r.code, r.values)).join(' ') : null };
    V.bar.render();
  } else V.bar.choose('not_this');
  (V.bar.el || V.el).scrollIntoView({ block: 'nearest' });
}

// (c) no host of the person on the page: its viewer in a dialog, focused on the tracklet; closed after the commit
async function inDialog(info) {
  let data;
  try { data = await get(`/edit/person/${info.identity}?per=6`, { quiet: true }); } catch (err) {
    toast(t((err && err.code) || 'error.internal', (err && err.values) || {}), 'error');
    return null;
  }
  const box = h('dialog', { class: 'panel-dialog se-dialog', 'aria-label': t('tools.se.title') });
  const V = viewerWithBar(data, { onCommitted: () => box.close() });
  fill(box, h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('tools.se.title_of', { name: data.person.label || t('identity.person', { n: String(info.identity) }) })),
    h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))), V.el);
  modal(box);
  box.addEventListener('close', () => box.remove(), { once: true });
  return V;
}

// an image in no tracklet (or a tracklet in no person): nobody to leave - the detection verdicts instead
async function untracked(det, info = null) {
  const { imageCell, setVerdict } = await import('./detection.js');
  const box = h('dialog', { class: 'panel-dialog se-dialog', 'aria-label': t('tools.se.untracked_title') });
  const acts = ((ctx.catalogue && ctx.catalogue.actions.detection) || []).filter((a) => a.id !== 'someone_else');
  fill(box,
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('tools.se.untracked_title')), h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    h('p', {}, t(info ? 'tools.se.no_person' : 'tools.se.untracked')),
    h('div', { class: 'crops' }, imageCell(det, 'thumb')),
    h('div', { class: 'actions' }, acts.map((a) => h('button', { type: 'button', class: 'button', onclick: async () => { box.close(); await setVerdict(det, a.id); } },
      h('kbd', { class: 'kbd' }, a.key), t(a.label)))));
  modal(box);
  box.addEventListener('close', () => box.remove(), { once: true });
}

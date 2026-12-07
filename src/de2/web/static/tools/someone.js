// "Someone else" on an image (docs/REDESIGN.md 12.1 / 12.7): ONE mechanism for every page, and the host viewer of an
// image for the other tools that act on its tracklet (a split session opened by the neighbours check).
// "Someone else" is a membership statement about the image's TRACKLET, so it starts a pending edit on that tracklet in
// the viewer that holds it, wherever the image is shown:
//   1. the server says which tracklet and person the image is in now (GET edit/someone-else);
//   2. the viewer is found or made for that person: (a) a host around the image (a compare card, a lane, the prompt's
//      viewer...), (b) a viewer of that person already open on the page, (c) any host of that person, unfolded in
//      place, (d) only on a page with no host of that person at all (the Log): the person's viewer in a dialog;
//   3. its edit bar takes it (editbar.someoneElse): a split session with a mark at the image on a long tracklet, else
//      "Not this person" on the tracklet - joining a pending edit on the same tracklet, asking first when another one
//      holds content. Nothing is remembered once the edit is committed or discarded.
// An image in no tracklet (untracked) has no person to leave: that is said plainly, with the detection verdicts.
// Pages only declare their hosts (host(el, {identity, viewer, unfold})); they keep no handler of their own.
// viewerWithBar(data, opts) is the viewer + edit bar every host shows (the Person page's tool, compact or not).
import { ctx, fill, get, h, keepPlace, onChanged, t, toast } from './kit.js';
import { createViewer } from './viewer.js';
import { createEditBar } from './editbar.js';
import { lookStrip } from './session.js';
import { hosts } from './registry.js';
import { modal } from '../popup.js';

// a host of one person's tracklets: identity (a number or a function), viewer() -> the open viewer or null,
// unfold() -> (async) the viewer after unfolding the host in place. Forgotten once the element leaves the page.
export function host(el, spec) {
  const entry = { el, identity: typeof spec.identity === 'function' ? spec.identity : () => spec.identity,
    viewer: spec.viewer || (() => null), unfold: spec.unfold || (async () => null) };
  hosts.add(entry);
  return entry;
}
export function forgetHost(entry) { hosts.delete(entry); }

// the viewer + edit bar of one person (GET edit/person/{id}); after a commit it reads itself again unless the host
// says what to do (opts.onCommitted)
export function viewerWithBar(data, opts = {}) {
  let bar = null;
  const V = createViewer(data, {
    compact: opts.compact ?? true, lookFirst: opts.lookFirst ?? false, reserved: opts.reserved ?? 0, openTracks: opts.openTracks,
    extraRest: opts.extraRest,
    onSelection: () => { if (bar) bar.selectionChanged(); if (opts.onSelection) opts.onSelection(V); },
    onRender: () => { if (bar) bar.render(); },
    lookFor: (r, close) => { const el = lookStrip(r); el.append(h('button', { type: 'button', class: 'button small', onclick: close }, t('crop.close'), h('kbd', { class: 'kbd' }, 'T'))); return el; },
  });
  const reread = () => keepPlace(async () => { try { V.setData(await get(`/edit/person/${V.person.id}?per=6`, { quiet: true })); } catch (_) { /* the person is gone: its host is redrawn by its page */ } });
  bar = createEditBar(V, { prompt: opts.prompt, resultNote: opts.resultNote, note: opts.note, lookalikes: opts.lookalikes,
    onCommitted: (reply) => { if (!reply || reply.refused || reply.error) return; if (opts.onCommitted) opts.onCommitted(reply, V); else reread(); } });
  V.bar = bar;
  V.reread = reread;
  return V;
}

function live() {
  for (const x of [...hosts]) if (!x.el.isConnected) hosts.delete(x);
  return [...hosts];
}

// "Someone else" on an image: its tracklet's pending edit in the viewer that holds it
export async function someoneElse(det, cell = null) {
  det = Number(det);
  let info;
  try { info = await get(`/edit/someone-else?det=${det}`, { quiet: true }); } catch (err) {
    if (err && err.code === 'edit.no_tracklet') { untracked(det); return null; }
    toast(t((err && err.code) || 'error.internal', (err && err.values) || {}), 'error');
    return null;
  }
  if (info.identity === null || info.identity === undefined) { untracked(det, info); return null; }
  const V = await toolFor(info, det, cell);
  if (!V) return null;
  V.bar.someoneElse(info, det);
  return { V, info };
}

// the split session on an image's tracklet in the viewer that holds it (the neighbours check: opts.verdict). False
// when no viewer can show it (the image is in no person).
export async function openSessionFor(det, opts, cell = null) {
  const nb = opts.verdict && opts.verdict.nb;
  if (!nb || nb.identity === null || nb.identity === undefined) return false;
  const V = await toolFor({ identity: nb.identity, tracklet: nb.tracklet }, Number(det), cell);
  if (!V) return false;
  return V.bar.openSession(nb.tracklet, opts);
}

// the viewer that shows a tracklet of a person: (a) a host around the image, (b) an open viewer of the person, (c) any
// host of the person unfolded, (d) the person's viewer in a dialog (a page with no host of that person)
export async function toolFor(info, det, cell) {
  const source = cell && cell.isConnected ? cell : document.querySelector(`.img-cell[data-det="${det}"]`);
  const mine = live().filter((x) => x.identity() === info.identity);
  const holds = (x) => { const V = x.viewer(); return V && V.byId(info.tracklet) ? V : null; };
  const around = source ? mine.filter((x) => x.el.contains(source)).sort((a, b) => (a.el.contains(b.el) ? 1 : -1)) : [];
  const ordered = [...around, ...mine.filter((x) => holds(x)), ...mine];
  for (const x of ordered) {
    const V = holds(x) || await x.unfold();
    if (V && V.byId(info.tracklet)) return V;
  }
  if (mine.length) { toast(t('edit.stale')); return null; } // the page shows that person as it was: it is redrawn
  return inDialog(info);
}

// (d) no host of the person on the page (the Log, an untracked card): its viewer in a dialog, closed after the commit
async function inDialog(info) {
  let data;
  try { data = await get(`/edit/person/${info.identity}?per=6`, { quiet: true }); } catch (err) {
    toast(t((err && err.code) || 'error.internal', (err && err.values) || {}), 'error');
    return null;
  }
  const box = h('dialog', { class: 'panel-dialog se-dialog', 'aria-label': t('tools.se.title') });
  const V = viewerWithBar(data, { onCommitted: () => box.close() });
  // closing the dialog (its button, Escape, the backdrop) asks first when its pending edit holds content, and then
  // lets that edit go: nothing of it outlives the dialog (no leave guard left behind)
  const unsaved = () => Boolean(V.bar.unsaved());
  fill(box, h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('tools.se.title_of', { name: data.person.label || t('identity.person', { n: String(info.identity) }) })),
    h('button', { type: 'button', class: 'button', onclick: () => { if (!unsaved() || window.confirm(t('popup.discard'))) box.close(); } }, t('crop.close'))), V.el);
  // the State moved while it is open (an answer elsewhere on the page, another person): the person read again - the
  // dialog's page does not host it, so nothing else would
  const off = onChanged(() => (box.open ? V.reread() : null));
  box.addEventListener('close', () => { off(); V.bar.discard(); }, { once: true });
  modal(box, { dirty: unsaved });
  return V;
}

// an image in no tracklet (or a tracklet in no person): nobody to leave - the detection verdicts instead
async function untracked(det, info = null) {
  const { imageCell, actOnImage } = await import('./detection.js');
  const box = h('dialog', { class: 'panel-dialog se-dialog', 'aria-label': t('tools.se.untracked_title') });
  const acts = ((ctx.catalogue && ctx.catalogue.actions.detection) || []).filter((a) => a.id !== 'someone_else');
  fill(box,
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, t('tools.se.untracked_title')), h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    h('p', {}, t(info ? 'tools.se.no_person' : 'tools.se.untracked')),
    h('div', { class: 'crops' }, imageCell(det, 'thumb')),
    h('div', { class: 'actions' }, acts.map((a) => h('button', { type: 'button', class: 'button', onclick: async () => { box.close(); await actOnImage(det, a.id); } },
      h('kbd', { class: 'kbd' }, a.key), t(a.label)))));
  modal(box);
  box.addEventListener('close', () => box.remove(), { once: true });
}

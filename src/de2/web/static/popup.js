// Every popup of the application opens and closes here, the same way (menus, flag menus, dialogs, the enlarged
// image, the coach):
// * menu(panel, opener): a panel anchored to its opener (shown with `hidden`). It closes on a click or tap anywhere
//   outside it and its opener, on Escape (focus back to the opener), on scroll or resize, when another popup opens
//   (unless it is inside this one), and on a route change. toggleMenu(panel, opener) opens or closes it.
// * modal(dialog, {opener, dirty, remove}): a <dialog> shown with showModal() (the page behind is inert, so focus stays
//   in it). It closes on Escape, on its close buttons and on a click on the backdrop; when dirty() says it holds
//   input not yet sent, it asks first. Focus goes back to the opener. A menu open inside it closes first.
// * closeAll(): the router calls it on every route change.
import { t } from './i18n.js';

const menus = []; // open menus, innermost last: {panel, opener}
const modals = []; // open dialogs, top last: {dialog, opener, dirty}
let swallow = false; // the pointer press that closed a menu: its click must not also close the dialog under it

function closeMenu(entry, { focus = false } = {}) {
  const at = menus.indexOf(entry);
  if (at < 0) return;
  for (const inner of menus.splice(at)) {
    inner.panel.hidden = true;
    inner.opener?.setAttribute('aria-expanded', 'false');
  }
  if (focus && entry.opener?.isConnected) entry.opener.focus();
}

function menuOf(panel) { return menus.find((m) => m.panel === panel); }

export function menu(panel, opener) {
  if (menuOf(panel)) return;
  // another popup opens: close every menu this one is not inside
  for (const other of [...menus].reverse()) if (!other.panel.contains(opener)) closeMenu(other);
  panel.hidden = false;
  opener?.setAttribute('aria-expanded', 'true');
  menus.push({ panel, opener });
}

export function toggleMenu(panel, opener) {
  const open = menuOf(panel);
  if (open) closeMenu(open); else menu(panel, opener);
}

export function hideMenu(panel) {
  const open = menuOf(panel);
  if (open) closeMenu(open);
}

function ask(entry) {
  return !entry.dirty || !entry.dirty() || window.confirm(t('popup.discard'));
}

export function modal(dialog, { opener = document.activeElement, dirty = null, remove = true } = {}) {
  for (const m of [...menus]) closeMenu(m);
  if (!dialog.isConnected) document.body.append(dialog);
  const entry = { dialog, opener, dirty };
  if (!dialog.dataset.popup) {
    dialog.dataset.popup = '1';
    dialog.addEventListener('cancel', (event) => { // Escape
      const inner = menus[menus.length - 1];
      if (inner && dialog.contains(inner.panel)) { event.preventDefault(); closeMenu(inner, { focus: true }); return; }
      const current = modals.find((m) => m.dialog === dialog);
      if (current && !ask(current)) event.preventDefault();
    });
    dialog.addEventListener('click', (event) => {
      if (event.target !== dialog || swallow) return; // a click on the dialog element itself is on its backdrop
      const current = modals.find((m) => m.dialog === dialog);
      if (current && ask(current)) dialog.close();
    });
  }
  dialog.addEventListener('close', () => {
    const at = modals.indexOf(entry);
    if (at >= 0) modals.splice(at, 1);
    for (const m of [...menus]) if (dialog.contains(m.panel)) closeMenu(m);
    if (remove) dialog.remove();
    if (opener && opener.isConnected && opener.focus) opener.focus();
  }, { once: true });
  modals.push(entry);
  dialog.showModal();
  return dialog;
}

export function closeAll() {
  for (const m of [...menus]) closeMenu(m);
  for (const m of [...modals].reverse()) if (m.dialog.open) m.dialog.close();
}

// ------------------------------------------------------------------ the shared listeners
document.addEventListener('pointerdown', (event) => {
  swallow = false;
  for (const m of [...menus].reverse()) {
    if (m.panel.contains(event.target) || m.opener?.contains(event.target)) break;
    closeMenu(m);
    swallow = true;
  }
}, true);
document.addEventListener('click', () => { setTimeout(() => { swallow = false; }, 0); }, true);

// Escape: the innermost menu first; then the top dialog, asking first when it holds unsent input. Handled on keydown
// (the dialog's own cancel event is a fallback): a browser may refuse to let a page cancel that event.
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  const inner = menus[menus.length - 1];
  if (inner) {
    event.preventDefault();
    closeMenu(inner, { focus: true });
    return;
  }
  const top = modals[modals.length - 1];
  if (top && top.dirty && top.dirty()) {
    event.preventDefault();
    if (window.confirm(t('popup.discard'))) top.dialog.close();
  }
}, true);

function onMove(event) {
  for (const m of [...menus]) if (!(event.target instanceof Node && m.panel.contains(event.target))) closeMenu(m);
}
window.addEventListener('scroll', onMove, true);
window.addEventListener('resize', onMove);

// Viewing as someone (admins only; server: auth.py, the rules in web/README.md "Viewing as someone").
// * viewAsBox(): the header's search box with a dropdown of accounts (e-mail, role), filtered as one types; arrows move,
//   Enter chooses, Esc closes. Keys typed into it never reach the page's keys (keys.js ignores typing; the box stops
//   its own arrows, Enter and Esc too). Choosing starts the mode (POST /api/view-as) and loads the account's landing.
// * viewBanner(view): while viewing, the strip above the header, in the admin's own language (tOwn), never dismissed:
//   "Viewing as <name> (<role>) · nothing is saved", the same search box (to view as someone else instead) and Exit
//   (POST /api/view-as/exit: back to the admin's page from before). Its tooltip states the limits.
// Both reload the page after the server has changed the session, so every part of the page is drawn for the right
// person: nothing of the page before is kept.
import { api, h } from './api.js';
import { tOwn } from './i18n.js';

// a tool holding an unsaved edit asks before the page changes (tools/kit.js guardLeave)
const mayLeave = () => !window.__de2Leave || window.__de2Leave();

let users = null; // the accounts, read once per page load (GET /api/view-as/users)

async function start(id) {
  if (!mayLeave()) return;
  let answer;
  try {
    answer = await api('/api/view-as', { method: 'POST', body: { id, back: location.pathname + location.search } });
  } catch (_) { return; } // the toast said why
  location.assign(answer.to);
}

export async function exitView() {
  let answer;
  try {
    answer = await api('/api/view-as/exit', { method: 'POST' });
  } catch (_) { return; }
  location.assign(answer.to);
}

export function viewAsBox() {
  const listId = 'view-as-list';
  const input = h('input', {
    type: 'search', class: 'view-as-input', role: 'combobox', 'aria-expanded': 'false', 'aria-controls': listId,
    'aria-autocomplete': 'list', autocomplete: 'off', spellcheck: 'false',
    placeholder: tOwn('view_as.placeholder'), 'aria-label': tOwn('view_as.label'), title: tOwn('view_as.label'),
  });
  const list = h('ul', { id: listId, class: 'view-as-list', role: 'listbox', hidden: true });
  let shown = [];
  let active = -1;

  function close() {
    list.hidden = true;
    input.setAttribute('aria-expanded', 'false');
    input.removeAttribute('aria-activedescendant');
    active = -1;
  }

  function draw() {
    const query = input.value.trim().toLowerCase();
    if (users === null) {
      list.replaceChildren(h('li', { class: 'muted' }, tOwn('view_as.loading')));
    } else {
      shown = users.filter((u) => !query || u.email.toLowerCase().includes(query)
        || tOwn(`role.${u.role}`).toLowerCase().includes(query) || u.role.includes(query));
      active = shown.length ? Math.min(Math.max(active, 0), shown.length - 1) : -1;
      list.replaceChildren(...(shown.length ? shown.map((u, i) => h('li', {
        id: `view-as-${u.id}`, role: 'option', class: 'view-as-option', 'aria-selected': i === active ? 'true' : 'false',
        onmousedown: (event) => { event.preventDefault(); start(u.id); },
      }, h('span', {}, u.email), h('span', { class: 'badge' }, tOwn(`role.${u.role}`))))
        : [h('li', { class: 'muted' }, tOwn('view_as.none'))]));
      if (active >= 0) input.setAttribute('aria-activedescendant', `view-as-${shown[active].id}`);
      else input.removeAttribute('aria-activedescendant');
      list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
    }
    list.hidden = false;
    input.setAttribute('aria-expanded', 'true');
  }

  async function open() {
    draw();
    if (users !== null) return;
    try {
      users = (await api('/api/view-as/users')).users;
    } catch (_) { users = []; }
    if (!list.hidden) draw();
  }

  input.addEventListener('focus', open);
  input.addEventListener('input', () => { active = 0; open(); });
  input.addEventListener('blur', close);
  input.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      event.stopPropagation();
      if (list.hidden) { open(); return; }
      if (shown.length) active = (active + (event.key === 'ArrowDown' ? 1 : shown.length - 1)) % shown.length;
      draw();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      event.stopPropagation();
      if (!list.hidden && active >= 0 && shown[active]) start(shown[active].id);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      if (!list.hidden) close();
      else input.blur();
    }
  });
  return h('div', { class: 'view-as' }, input, list);
}

// The banner while viewing: the admin's, not part of the person's view (its own colours, the admin's language).
export function viewBanner(view) {
  return h('div', { class: 'view-as-banner', role: 'region', 'aria-label': tOwn('view_as.region'), title: tOwn('view_as.limits') },
    h('strong', {}, tOwn('view_as.banner', { name: view.name, role: tOwn(`role.${view.role}`) })),
    h('span', { class: 'view-as-limits' }, tOwn('view_as.limits_short')),
    h('span', { class: 'view-as-tools' }, viewAsBox(),
      h('button', { type: 'button', class: 'button primary', onclick: exitView }, tOwn('view_as.exit'))));
}

// Another tab started, replaced or ended the mode (or it ended by itself): this page was drawn for someone else. Said
// in the banner's place until reloaded; nothing on the page can be trusted to be the right person's.
export function outOfDate() {
  if (document.getElementById('view-as-stale')) return;
  const bar = h('div', { id: 'view-as-stale', class: 'view-as-banner stale', role: 'alert' },
    h('strong', {}, tOwn('view_as.out_of_date')),
    h('button', { type: 'button', class: 'button primary', onclick: () => location.reload() }, tOwn('view_as.reload')));
  document.body.prepend(bar);
}

// Users (admin only): the accounts that may sign in. The admin adds a manager or labeler by e-mail, changes between
// the two, and removes them; admins are only the addresses in the server's signin.toml and cannot be changed here.
// Recordings are given to labelers on the Recordings page.
// API: GET /api/accounts -> {accounts: [{id, email, role, recording}]}; POST /api/accounts {email, role};
//      POST /api/accounts/{id}/role {role}; DELETE /api/accounts/{id}.
import { api, h, toast } from '../api.js';
import { fill } from '../common.js';
import { t } from '../i18n.js';

const GIVEN = ['labeler', 'manager'];

export async function render(main, context) {
  main.append(h('h1', {}, t('users.title')));
  if (context.user.role !== 'admin') {
    main.append(h('p', {}, t('auth.admin_only')));
    return;
  }
  const list = h('div', {});
  main.append(addForm(() => draw()), list);

  async function draw() {
    const { accounts } = await api('/api/accounts');
    const rows = accounts.map((account) => row(account, draw));
    fill(list,
      h('table', { class: 'align-table users-table' },
        h('thead', {}, h('tr', {}, ['email', 'role', 'recording', 'actions'].map((k) => h('th', {}, t(`users.col.${k}`))))),
        h('tbody', {}, rows)),
      h('p', { class: 'muted small-text' }, t('users.admin_note')));
  }
  await draw();
}

function addForm(changed) {
  const email = h('input', { type: 'email', required: true, maxlength: 254, autocomplete: 'off', autocapitalize: 'none',
    spellcheck: 'false', 'aria-label': t('users.col.email') });
  const role = h('select', { 'aria-label': t('users.col.role') }, GIVEN.map((r) => h('option', { value: r }, t(`role.${r}`))));
  const button = h('button', { type: 'submit', class: 'button primary' }, t('users.add'));
  const form = h('form', { class: 'actions users-add' },
    h('label', { class: 'field inline' }, h('span', {}, t('users.col.email')), email),
    h('label', { class: 'field inline' }, h('span', {}, t('users.col.role')), role),
    button);
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    button.disabled = true;
    try {
      const { account } = await api('/api/accounts', { method: 'POST', body: { email: email.value, role: role.value } });
      toast(t('users.added', { email: account.email, role: t(`role.${account.role}`) }));
      email.value = '';
      await changed();
    } catch (_) { /* the toast said why */ } finally {
      button.disabled = false;
      email.focus();
    }
  });
  return h('section', { class: 'card' }, h('h2', {}, t('users.add_title')), h('p', { class: 'muted' }, t('users.add_help')), form);
}

function row(account, changed) {
  if (account.role === 'admin') {
    return h('tr', {}, h('td', {}, account.email), h('td', {}, h('span', { class: 'badge' }, t('role.admin'))),
      h('td', {}, t('users.all_recordings')), h('td', { class: 'muted small-text' }, t('users.fixed')));
  }
  const role = h('select', { 'aria-label': `${t('users.col.role')}: ${account.email}` },
    GIVEN.map((r) => h('option', { value: r, selected: r === account.role }, t(`role.${r}`))));
  role.addEventListener('change', async () => {
    if (account.recording && role.value !== 'labeler'
        && !window.confirm(t('users.confirm_role', { email: account.email, recording: account.recording }))) {
      role.value = account.role;
      return;
    }
    try {
      await api(`/api/accounts/${account.id}/role`, { method: 'POST', body: { role: role.value } });
      toast(t('users.role_changed', { email: account.email, role: t(`role.${role.value}`) }));
      await changed();
    } catch (_) {
      role.value = account.role;
    }
  });
  const remove = h('button', { type: 'button', class: 'button small danger' }, t('users.remove'));
  remove.addEventListener('click', async () => {
    if (!window.confirm(t('users.confirm_remove', { email: account.email }))) return;
    remove.disabled = true;
    try {
      await api(`/api/accounts/${account.id}`, { method: 'DELETE' });
      toast(t('users.removed', { email: account.email }));
      await changed();
    } catch (_) {
      remove.disabled = false;
    }
  });
  const recording = account.role === 'manager' ? t('users.all_recordings')
    : account.recording ? h('a', { href: `/r/${encodeURIComponent(account.recording)}/work` }, account.recording)
      : h('span', { class: 'muted' }, t('users.no_recording'));
  return h('tr', {}, h('td', {}, account.email), h('td', {}, role), h('td', {}, recording), h('td', {}, remove));
}

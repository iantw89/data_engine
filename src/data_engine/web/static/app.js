// Router. Everybody signs in first (/login). An admin: / -> dataset list, /d/<id> -> the engine's dashboard,
// /d/<id>/tasks -> task runner, /users -> users and assignments. A labeler or validator: / -> "My work",
// /d/<id>/tasks -> task runner of a recording that is theirs; nothing else (the server enforces it: web/access.py).
import { setCrumbs, h, api, setMe } from './util.js';
import { setLanguage, t, LANGUAGES } from './i18n.js';

const main = document.getElementById('main');
const path = decodeURIComponent(location.pathname).replace(/\/+$/, '') || '/';
let match;

function userMenu(user) {
  const admin = user.role === 'admin';
  const language = h('select', { 'aria-label': t('menu.language'), onchange: async (e) => {
    try { await api('/api/me', { method: 'POST', body: { language: e.target.value } }); localStorage.setItem('de.language', e.target.value); } catch (_) { /* stays as it was */ }
    location.reload();
  } }, Object.entries(LANGUAGES).map(([value, label]) => h('option', { value, selected: value === user.language }, label)));
  const signOut = h('button', { class: 'btn small', type: 'button', onclick: async () => {
    try { await api('/api/logout', { method: 'POST' }); } catch (_) { /* gone either way */ }
    location.assign('/login');
  } }, t('menu.signOut'));
  document.getElementById('usermenu').replaceChildren(...[
    admin ? h('a', { class: 'menu-link', href: '/' }, t('menu.datasets')) : h('a', { class: 'menu-link', href: '/' }, t('menu.myWork')),
    admin ? h('a', { class: 'menu-link', href: '/users' }, t('menu.users')) : null,
    h('a', { class: 'menu-link', href: '/help' }, t('menu.help')),
    h('span', { class: 'menu-user', title: user.role }, user.display || user.name),
    language, signOut].filter(Boolean));
}

async function boot() {
  try {
    let user;
    try { user = (await api('/api/me')).user; } catch (error) {
      // A server started before accounts existed has no such route: it is the owner's own, on their computer, and
      // behaves as it did until it is restarted. (A server with accounts never answers 404 here.)
      if (!error || error.status !== 404) throw error;
      user = { name: 'reviewer', display: 'restart the server to sign in', role: 'admin', language: 'en' };
    }
    setMe(user);
    setLanguage(user.language);  // the admin's own pages (dashboard, users) are still English only; every shared page follows this
    userMenu(user);
    const admin = user.role === 'admin';
    if ((match = path.match(/^\/d\/([^/]+)\/people\/(\d+)$/))) {
      const { renderPerson } = await import('./review.js');
      document.body.dataset.page = 'person';
      await renderPerson(main, match[1], match[2]);
    } else if ((match = path.match(/^\/d\/([^/]+)\/inconsistencies$/))) {
      const { renderInconsistencies } = await import('./inconsistencies.js');
      document.body.dataset.page = 'inconsistencies';
      await renderInconsistencies(main, match[1]);
    } else if ((match = path.match(/^\/d\/([^/]+)\/people$/))) {
      const { renderPeople } = await import('./review.js');
      document.body.dataset.page = 'people';
      await renderPeople(main, match[1]);
    } else if (path === '/help') {
      const { renderHelp } = await import('./help.js');
      document.body.dataset.page = 'help';
      await renderHelp(main);
    } else if ((match = path.match(/^\/d\/([^/]+)\/tasks$/))) {
      const { renderRunner } = await import('./runner.js');
      document.body.dataset.page = 'runner';
      await renderRunner(main, match[1]);
    } else if (admin && (match = path.match(/^\/d\/([^/]+)$/))) {
      const { renderDataset } = await import('./dashboard.js');
      document.body.dataset.page = 'dataset';
      await renderDataset(main, match[1]);
    } else if (admin && path === '/users') {
      const { renderUsers } = await import('./home.js');
      document.body.dataset.page = 'users';
      await renderUsers(main);
    } else if (admin) {
      const { renderIndex } = await import('./dashboard.js');
      document.body.dataset.page = 'index';
      await renderIndex(main);
    } else {
      const { renderHome } = await import('./home.js');
      document.body.dataset.page = 'home';
      await renderHome(main, user);
    }
  } catch (error) {
    if (error && error.status === 401) return;  // on the way to the sign-in page
    console.error(error);
    setCrumbs([{ text: 'error' }]);
    main.replaceChildren(h('div', { class: 'panel error-box', role: 'alert' },
      h('h2', {}, 'Something went wrong'), h('p', {}, String(error && error.message ? error.message : error)),
      h('p', {}, h('a', { href: '/' }, 'Back'))));
  }
}
boot();

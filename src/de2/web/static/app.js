// The page shell: header (recording, progress, language, user), section tabs, and a client-side router.
// Each page is a module in pages/ that exports render(main, context); context = {recording, params, user, dev, navigate}.
import { LANGUAGES, browserLanguage, language, loadCatalog, setLanguage, setOwnLanguage, t, translate } from './i18n.js';
import { api, expectViewing, h, toast } from './api.js';
import { outOfDate, viewAsBox, viewBanner } from './viewas.js';
import { IMAGE_SIZES, imageSize, setImageSize } from './crop.js';
import { closeAll } from './popup.js';
import { setContext } from './tools/kit.js';
// THE key map on every page from the first one (keys.js: ? K C L; answers.js: Z, which undoes only where Recent answers
// is on the page and elsewhere says where answers are undone - never nothing, never an answer not shown)
import './tools/answers.js';
import './report.js'; // browser-side errors: reported to the server and said truthfully (never "the server")
import './tools/totop.js'; // "Back to top" while scrolling up a long page
import './tools/linkhints.js'; // a person's page prepared while the pointer rests on a link to it (prefetch.js)
import './presence.js'; // the page's activity signal, for the admin's time spent (only on the person's own input)

// user: whom every page is drawn for - the account an admin views as while viewing as someone (auth.py), else the
// signed-in person; view: {id, name, role, real: {name, language}} while viewing, the banner's only (no page reads it)
const context = { user: null, dev: false };
let view = null;

const page = (name) => () => import(`./pages/${name}.js`);
const ROUTES = [
  { pattern: /^\/$/, load: page('recordings') },
  { pattern: /^\/help$/, load: page('help') },
  { pattern: /^\/guide$/, load: page('guide'), reads: false },
  { pattern: /^\/users$/, load: page('users') },
  // THE landing of a recording: its People page. Every way into a recording that does not target something in it (the
  // recordings list, the Users page) links to /r/<recording> and lands here.
  { pattern: /^\/r\/([^/]+)\/?$/, redirect: (recording) => `/r/${recording}/people` },
  // Suggested: the machine's questions one at a time (pages/work.js). /work is its earlier address, kept for bookmarks and
  // links (query kept: a person run, a review run, a prompt).
  { pattern: /^\/r\/([^/]+)\/work$/, redirect: (recording) => `/r/${recording}/suggested${location.search}` },
  { pattern: /^\/r\/([^/]+)\/suggested$/, load: page('work'), tab: 'suggested' },
  { pattern: /^\/r\/([^/]+)\/people$/, load: page('people'), tab: 'people' },
  { pattern: /^\/r\/([^/]+)\/people\/(\d+)$/, load: page('person'), tab: 'people' },
  { pattern: /^\/r\/([^/]+)\/log$/, load: page('log'), tab: 'log' },
  { pattern: /^\/r\/([^/]+)\/admin$/, load: page('admin'), tab: 'admin' },
  { pattern: /^\/r\/([^/]+)\/publish$/, load: page('publish'), tab: 'admin' },
  { pattern: /^\/r\/([^/]+)\/help$/, load: page('help'), tab: 'help' },
  { pattern: /^\/r\/([^/]+)\/guide$/, load: page('guide'), tab: 'guide', reads: false },
];
// reads: false - a page that reads nothing of the recording in its address (the Guide): no recording in view
// People first: the main workflow is there (the owner, 2026-12-08); Suggested holds the machine's questions
const TABS = ['people', 'suggested', 'log', 'guide', 'help'];

// a tool holding an unsaved edit asks before the page changes (tools/kit.js guardLeave)
const mayLeave = () => !window.__de2Leave || window.__de2Leave();

export function navigate(path, { replace = false } = {}) {
  if (!replace && !mayLeave()) return;
  if (replace) history.replaceState(null, '', path);
  else history.pushState(null, '', path);
  route().then(() => document.getElementById('main').focus({ preventScroll: true }));
}

function languageSwitch() {
  const select = h('select', { id: 'language', 'aria-label': t('lang.label') },
    LANGUAGES.map((code) => h('option', { value: code, selected: code === language() }, t(`lang.${code}`))));
  select.addEventListener('change', async () => {
    // viewing as someone: the page's language changes for this page only; nothing of the person's is saved
    setLanguage(select.value, !view);
    if (!context.dev && !view) {
      try {
        const answer = await api('/api/me', { method: 'POST', body: { language: select.value } });
        context.user = answer.user;
      } catch (_) { /* the toast said why; the page still switches */ }
    }
    route();
    document.getElementById('language')?.focus();
  });
  return h('label', { class: 'language' }, select);
}

// The one image-size setting of the application (crop.js), on every page.
function sizeSwitch() {
  const select = h('select', { id: 'image-size', 'aria-label': t('size.label') },
    Object.keys(IMAGE_SIZES).map((code) => h('option', { value: code, selected: code === imageSize() }, t(`size.${code}`))));
  select.addEventListener('change', () => setImageSize(select.value));
  return h('label', { class: 'language' }, h('span', { class: 'muted small-text' }, t('size.label')), select);
}

function header(recording, tab, reads = true) {
  const user = context.user;
  const left = [h('a', { class: 'brand', href: '/' }, t('app.name'))];
  // Progress: filled in from the recording's summary (api_state.progress); not on the Guide, which reads nothing of
  // the recording
  const progress = recording && reads;
  if (recording) {
    left.push(h('span', { class: 'recording-name' }, recording));
    if (progress) left.push(h('span', { class: 'progress', id: 'progress', hidden: true, 'aria-label': t('header.progress') }));
  }
  const tabs = recording
    ? TABS.concat(user && user.role === 'admin' ? ['admin'] : []).map((name) => h('a', { href: `/r/${encodeURIComponent(recording)}/${name}`, 'aria-current': name === tab ? 'page' : false }, t(`nav.${name}`)))
    : [h('a', { href: '/', 'aria-current': location.pathname === '/' ? 'page' : false }, t('nav.recordings')),
      h('a', { href: '/guide', 'aria-current': location.pathname === '/guide' ? 'page' : false }, t('nav.guide')),
      h('a', { href: '/help', 'aria-current': location.pathname === '/help' ? 'page' : false }, t('nav.help'))];
  // Accounts belong to no recording: the admin's link to them is beside the name, on every page; and the search box
  // to view as someone (while viewing it is in the banner, which is the admin's, not in the person's header)
  const users = user && user.role === 'admin' && !context.dev
    ? h('a', { class: 'button', href: '/users', 'aria-current': location.pathname === '/users' ? 'page' : false }, t('nav.users'))
    : null;
  const viewAs = user && user.role === 'admin' && !context.dev && !view ? viewAsBox() : null;
  const who = context.dev
    ? h('span', { class: 'badge warn' }, t('header.dev'))
    : h('span', { class: 'user' }, t('header.user', { name: user.display || user.name }),
      user.role ? h('span', { class: 'badge' }, t(`role.${user.role}`)) : null);
  const signOut = context.dev ? null : h('button', { type: 'button', class: 'button', onclick: async () => {
    try { await api('/api/logout', { method: 'POST' }); } finally { location.assign('/login'); }
  } }, t('header.signout'));
  const bar = document.getElementById('header');
  bar.replaceChildren(
    view ? viewBanner(view) : '',
    h('div', { class: 'header-row' }, h('div', { class: 'header-left' }, left),
      h('div', { class: 'header-right' }, sizeSwitch(), languageSwitch(), viewAs, who, users, signOut)),
    h('nav', { class: 'tabs', 'aria-label': t('nav.label') }, tabs),
  );
  if (progress) showProgress(recording);
}

export async function showProgress(recording) {
  let answer;
  try {
    answer = await api(`/api/r/${encodeURIComponent(recording)}/summary`, { quiet: true });
  } catch (_) { return; }
  const progress = answer.summary && answer.summary.progress;
  const box = document.getElementById('progress');
  if (!progress || !box) return;
  box.textContent = t('progress.text', { share: `${(progress.share * 100).toFixed(1)}%`, count: progress.people, min: progress.min_clear });
  box.hidden = false;
}

export async function route() {
  const path = location.pathname;
  const main = document.getElementById('main');
  closeAll(); // menus and dialogs belong to the page they were opened on
  window.dispatchEvent(new Event('de2-routed'));
  for (const entry of ROUTES) {
    const match = path.match(entry.pattern);
    if (!match) continue;
    const params = match.slice(1).map(decodeURIComponent);
    if (entry.redirect) return navigate(entry.redirect(match[1]), { replace: true });
    const recording = path.startsWith('/r/') ? params[0] : null;
    // THE recording in view, for every page, from its address (null when none, or on a page that reads nothing of it):
    // what the tools act on (kit.js ctx: Z undoes only there, the change bus's watcher asks only there). No page sets
    // it, so no page keeps the recording of the page before it.
    setContext({ recording: entry.reads === false ? null : recording, prompt: null, user: context.user,
      admin: context.dev || Boolean(context.user && context.user.role === 'admin') });
    header(recording, entry.tab, entry.reads !== false);
    const module = await entry.load();
    main.replaceChildren();
    document.title = recording ? `${recording} - ${t('app.name')}` : t('app.name');
    await module.render(main, { ...context, recording, params, navigate });
    return undefined;
  }
  setContext({ recording: null, prompt: null });
  header(null, null);
  main.replaceChildren(h('p', {}, t('page.not_found')));
  return undefined;
}

document.addEventListener('click', (event) => {
  const link = event.target.closest('a[href]');
  if (!link || link.target || event.defaultPrevented || event.button !== 0
      || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const url = new URL(link.href, location.href);
  if (url.hash && url.pathname === location.pathname) return; // the skip link and in-page anchors
  if (url.origin !== location.origin || url.pathname.startsWith('/api/') || url.pathname.startsWith('/static/')) return;
  event.preventDefault();
  if (url.pathname + url.search !== location.pathname + location.search) navigate(url.pathname + url.search);
});
let shown = location.pathname + location.search;
window.addEventListener('popstate', () => {
  if (!mayLeave()) { history.pushState(null, '', shown); return; } // stay: the unsaved edit is kept
  route();
});
window.addEventListener('de2-routed', () => { shown = location.pathname + location.search; });

async function start() {
  await loadCatalog();
  setLanguage(browserLanguage(), false);
  translate();
  const me = await api('/api/me');
  context.user = me.user;
  context.dev = Boolean(me.dev);
  view = me.view || null;
  expectViewing(view ? view.id : null);
  if (view) {
    // the page in the viewed person's language (theirs when they chose one, else this browser's); the banner in the
    // admin's own. Nothing is remembered in this browser for either.
    setOwnLanguage(view.real.language || browserLanguage());
    setLanguage(me.user.language || browserLanguage(), false);
  } else if (me.user.language) setLanguage(me.user.language);
  translate();
  if (me.view_ended) toast(t(me.view_ended.code), 'error'); // it ended by itself: said once, in the admin's language
  await route();
}

window.addEventListener('de2-view-changed', outOfDate);

start();

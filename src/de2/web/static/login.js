// Sign-in page: the only page reachable without an account (with style.css and i18n). Google, or a code by e-mail:
// POST /api/login/code {email} (the same answer for every address), then POST /api/login/verify {email, code, next}.
import { browserLanguage, language, loadCatalog, setLanguage, t, translate } from './i18n.js';

const $ = (id) => document.getElementById(id);
// Only a path of this site is followed after signing in.
const query = new URLSearchParams(location.search);
const wanted = query.get('next') || '/';
const next = /^\/(?!\/)[\w\-./@%]*$/.test(wanted) ? wanted : '/';
const view = { error: null, sent: null };

function fail(code, values = {}) {
  view.error = [code, values];
  $('error').textContent = t(code, values);
  $('error').hidden = false;
}

async function post(path, body) {
  const response = await fetch(path, {
    method: 'POST', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' },
    body: JSON.stringify(body),
  });
  return { ok: response.ok, data: await response.json().catch(() => ({})) };
}

function showSent() {
  if (view.sent) $('sent').textContent = t('login.code_sent', { email: view.sent.email, count: view.sent.minutes });
}

function step(which) {
  $('ask').hidden = which !== 'ask';
  $('verify').hidden = which !== 'verify';
  (which === 'ask' ? $('email') : $('code')).focus();
}

async function start() {
  await loadCatalog();
  setLanguage(browserLanguage(), false);
  translate();
  $('language').value = language();
  $('language').addEventListener('change', () => {
    setLanguage($('language').value);
    translate();
    showSent();
    if (view.error) fail(...view.error);
  });
  const error = query.get('error');
  if (error && /^login\.[a-z_]+$/.test(error)) fail(error);
  let options = { google: false, email: false };
  try {
    const response = await fetch('/api/login/options', { credentials: 'same-origin' });
    options = await response.json();
  } catch (_) {
    fail('error.network');
  }
  if (options.dev) { location.replace(next); return; }
  $('google').href = `/auth/google?next=${encodeURIComponent(next)}`;
  $('google').hidden = !options.google;
  $('or').hidden = !(options.google && options.email);
  $('none').hidden = options.google || options.email;
  if (options.email) step('ask');

  $('ask').addEventListener('submit', async (event) => {
    event.preventDefault();
    $('error').hidden = true;
    view.error = null;
    $('ask-button').disabled = true;
    try {
      const { ok, data } = await post('/api/login/code', { email: $('email').value });
      if (!ok) { fail(data.code || 'error.internal', data.values || {}); return; }
      view.sent = { email: $('email').value.trim(), minutes: data.minutes };
      showSent();
      $('code').value = '';
      step('verify');
    } catch (_) {
      fail('error.network');
    } finally {
      $('ask-button').disabled = false;
    }
  });
  $('verify').addEventListener('submit', async (event) => {
    event.preventDefault();
    $('error').hidden = true;
    view.error = null;
    $('verify-button').disabled = true;
    try {
      const { ok, data } = await post('/api/login/verify', { email: view.sent.email, code: $('code').value, next });
      if (ok) {
        if (data.user && data.user.language) setLanguage(data.user.language);
        location.replace(data.next || next);
        return;
      }
      fail(data.code || 'error.internal', data.values || {});
    } catch (_) {
      fail('error.network');
    } finally {
      $('verify-button').disabled = false;
    }
  });
  $('again').addEventListener('click', () => {
    $('error').hidden = true;
    view.error = null;
    step('ask');
  });
}

start();

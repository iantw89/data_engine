// Sign-in page: the only page reachable without an account (with style.css and i18n).
import { browserLanguage, language, loadCatalog, setLanguage, t, translate } from './i18n.js';

const $ = (id) => document.getElementById(id);
// Only a path of this site is followed after signing in.
const wanted = new URLSearchParams(location.search).get('next') || '/';
const next = /^\/(?!\/)[\w\-./@%]*$/.test(wanted) ? wanted : '/';

function fail(code, values = {}) {
  $('error').textContent = t(code, values);
  $('error').hidden = false;
  $('first').hidden = code !== 'auth.no_accounts';
}

async function start() {
  await loadCatalog();
  setLanguage(browserLanguage(), false);
  translate();
  $('language').value = language();
  $('language').addEventListener('change', () => { setLanguage($('language').value); translate(); });
  $('form').addEventListener('submit', async (event) => {
    event.preventDefault();
    $('error').hidden = true;
    $('button').disabled = true;
    try {
      const response = await fetch('/api/login', {
        method: 'POST', credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'de2' },
        body: JSON.stringify({ name: $('name').value, password: $('password').value }),
      });
      const data = await response.json().catch(() => ({}));
      if (response.ok) {
        if (data.user && data.user.language) setLanguage(data.user.language);
        location.replace(next);
        return;
      }
      fail(data.code || 'error.internal', data.values || {});
    } catch (_) {
      fail('error.network');
    } finally {
      $('button').disabled = false;
    }
  });
  $('name').focus();
}

start();

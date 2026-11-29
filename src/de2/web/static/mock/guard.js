// MOCK-UP (temporary, for the owner's approval; docs/REDESIGN-purity-lookalike.md): NOTHING IS SAVED.
// Loaded first: every request goes through this guard. Allowed: GET (reads) and POST edit/preview (what an answer
// WOULD do; it changes nothing). Anything else - a commit, an undo, a skip - is refused here, in the browser, before
// it reaches the server. The mock's own words are merged into the i18n catalogue as it loads (keys "mock.*").
import { TEXT } from './text.js';

const realFetch = window.fetch.bind(window);
export const blocked = [];

window.fetch = async (input, init = {}) => {
  const url = typeof input === 'string' ? input : input.url;
  const method = String((init && init.method) || (typeof input === 'object' && input.method) || 'GET').toUpperCase();
  const path = new URL(url, location.href).pathname;
  if (path === '/static/i18n.json') {
    const response = await realFetch(input, init);
    const catalog = await response.json();
    return new Response(JSON.stringify({ ...catalog, ...TEXT }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  }
  if (method === 'GET' || method === 'HEAD' || (method === 'POST' && path.endsWith('/edit/preview'))) return realFetch(input, init);
  blocked.push({ method, path, at: Date.now() });
  window.dispatchEvent(new CustomEvent('mock-blocked', { detail: { method, path } }));
  return new Response(JSON.stringify({ code: 'mock.blocked', values: {} }), { status: 403, headers: { 'Content-Type': 'application/json' } });
};

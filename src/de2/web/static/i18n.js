// Every string a person reads comes from i18n.json: {key: {en, es}}.
// t(key, values): {placeholder} substitution; plurals by values.count through Intl.PluralRules
// (keys "x.one" / "x.other", asked for as t('x', {count})). A missing key shows as the key itself.

export const LANGUAGES = ['en', 'es'];
const STORED = 'de2.language';
let catalog = {};
let current = 'en';

export async function loadCatalog() {
  const response = await fetch('/static/i18n.json', { credentials: 'same-origin' });
  catalog = await response.json();
}

export function browserLanguage() {
  try {
    const stored = localStorage.getItem(STORED);
    if (LANGUAGES.includes(stored)) return stored;
  } catch (_) { /* storage blocked */ }
  for (const wanted of navigator.languages || [navigator.language || 'en']) {
    const short = String(wanted).slice(0, 2).toLowerCase();
    if (LANGUAGES.includes(short)) return short;
  }
  return 'en';
}

export function setLanguage(language, remember = true) {
  current = LANGUAGES.includes(language) ? language : 'en';
  document.documentElement.lang = current;
  if (remember) {
    try { localStorage.setItem(STORED, current); } catch (_) { /* storage blocked */ }
  }
}

export function language() {
  return current;
}

function format(value) {
  return typeof value === 'number' ? new Intl.NumberFormat(current).format(value) : String(value);
}

export function t(key, values = {}) {
  // every string of viewing as someone is the admin's, wherever a page shows it (a refused answer's box too)
  return tIn(own && key.startsWith('view_as.') ? own : current, key, values);
}

// A string in a given language: what is the admin's own while they view as someone (the banner, Exit, "nothing is
// saved"), in the admin's language whatever the page's (app.js setOwnLanguage).
function tIn(lang, key, values = {}) {
  let entry = catalog[key];
  if (!entry && typeof values.count === 'number' && catalog[`${key}.other`]) {
    const category = new Intl.PluralRules(lang).select(values.count);
    entry = catalog[`${key}.${category}`] || catalog[`${key}.other`];
  }
  if (!entry) return key;
  const text = entry[lang] ?? entry.en;
  return text.replace(/\{(\w+)\}/g, (whole, name) => (name in values ? format(values[name]) : whole));
}

// Viewing as someone: the page speaks the viewed person's language, the banner the admin's own (null: not viewing).
let own = null;
export function setOwnLanguage(lang) { own = LANGUAGES.includes(lang) ? lang : null; }
export function tOwn(key, values = {}) { return tIn(own || current, key, values); }

// Fill every element with data-i18n="key" under root.
export function translate(root = document) {
  for (const element of root.querySelectorAll('[data-i18n]')) element.textContent = t(element.dataset.i18n);
}

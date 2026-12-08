// Guide: the labelers' working guide in the interface's language (Spanish -> guia.md, English -> guide.en.md),
// with a table of contents from its headings; printable. The server renders the Markdown to safe HTML (guide.py:
// raw HTML escaped, only http/https/mailto or relative links, images only from the guide's own images folder) and
// reads it from <data root>/_guide at each request, so a corrected guide shows without a release.
// API: GET /api/guide?lang= -> {available, lang, title, html, toc: [{level, id, text}]}.
// Static reading: it reads nothing of a recording (not even the header's progress, app.js), opens no tool and takes
// no lock. Of the keys, the image keys find no image here and do nothing; ? (the key sheet), K C L still work; Z says
// that nothing is undone from here (answers are undone where they are listed, on the pages of the recording).
import { api, h } from '../api.js';
import { language, t } from '../i18n.js';
import { layer } from '../tools/keys.js';
import { setContext } from '../tools/kit.js';

export async function render(main) {
  setContext({ recording: null, prompt: null }); // no recording here: the change bus's watcher does not ask (kit.js)
  const box = h('div', { class: 'guide' });
  main.append(box);
  layer({ scope: 'page', el: box, keys: [{ keys: ['Z'], label: null, why: () => t('guide.no_undo') }] });
  const answer = await api(`/api/guide?lang=${encodeURIComponent(language())}`);
  if (!answer.available) {
    box.className = ''; // one column: no contents to show beside it
    box.append(h('h1', {}, t('nav.guide')), h('p', { class: 'card' }, t('guide.missing')));
    return;
  }
  const text = h('article', { class: 'guide-text', lang: answer.lang });
  // safe HTML from the server's renderer (guide.py), parsed once into nodes (a parsed document runs no script)
  text.append(...new DOMParser().parseFromString(answer.html, 'text/html').body.childNodes);
  const toc = answer.toc.length ? h('nav', { class: 'guide-toc', 'aria-label': t('guide.contents') },
    h('h2', {}, t('guide.contents')),
    h('ol', {}, answer.toc.map((x) => h('li', { class: `toc-${x.level}` }, h('a', { href: `#${x.id}` }, x.text))))) : null;
  const tools = h('p', { class: 'guide-tools' },
    answer.lang !== language() ? h('span', { class: 'muted' }, t('guide.other_language', { language: t(`lang.${answer.lang}`) })) : null,
    h('button', { type: 'button', class: 'button', onclick: () => window.print() }, t('guide.print')));
  if (toc) box.append(h('aside', { class: 'guide-side', 'data-scroll': 'guide-toc' }, toc));
  box.append(h('div', { class: 'guide-main' }, tools, text));
  if (answer.title) document.title = `${answer.title} - ${t('app.name')}`;
  if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
}

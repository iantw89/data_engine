// Help: the four words of the application, one sentence each, for someone who has never labelled data.
import { h } from '../api.js';
import { t } from '../i18n.js';

const TERMS = ['detection', 'tracklet', 'track', 'identity'];

export function render(main) {
  main.append(
    h('h1', {}, t('help.title')),
    h('p', {}, t('help.intro')),
    h('dl', { class: 'glossary' }, TERMS.map((term) => [
      h('dt', {}, t(`help.term.${term}`)),
      h('dd', {}, t(`help.def.${term}`)),
    ])),
    h('p', { class: 'muted' }, t('help.keyboard')),
  );
}

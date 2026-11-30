// Log: the evidence log, newest first, with Undo of an answer after a confirmation (docs/REDESIGN.md 12.3).
// API: GET /api/r/{dataset}/log?limit=&offset=&author=&kind=
//      -> {entries: [{id, ts, author, source, kind, status, imported, human, summary: {code, values}, dets, target,
//          answer, undo_answer}], total, authors}
//      POST /api/r/{dataset}/edit/undo {answer} (common.js logRow)
import { api, h, recordingPath } from '../api.js';
import { t } from '../i18n.js';
import { fill, logRow } from '../common.js';
import { keepPlace, loadCatalogue, onChanged, setContext } from '../tools/kit.js';
import { imageCell } from '../tools/detection.js';
import { showRecent } from '../tools/answers.js';

const PAGE = 50;
const KINDS = ['member', 'verdict', 'tracklet_cut', 'one_object', 'label', 'undo', 'same', 'different', 'cut', 'reject', 'retract'];

export async function render(main, context) {
  const view = { offset: 0, author: '', kind: '' };
  // the images are the tools' image cells: verdict letters and "Someone else" (the person's viewer in a dialog)
  setContext({ recording: context.recording, admin: context.dev || (context.user && context.user.role === 'admin'), user: context.user, prompt: null });
  await loadCatalogue().catch(() => null);
  showRecent();
  const root = h('div', { class: 'log-page' });
  main.append(root);

  async function paint() {
    const query = new URLSearchParams({ limit: String(PAGE), offset: String(view.offset) });
    if (view.author) query.set('author', view.author);
    if (view.kind) query.set('kind', view.kind);
    const data = await api(recordingPath(context.recording, `/log?${query}`));
    const author = h('select', {}, h('option', { value: '' }, t('log.everyone')),
      data.authors.map((a) => h('option', { value: a, selected: a === view.author }, a)));
    author.addEventListener('change', () => { view.author = author.value; view.offset = 0; paint(); });
    const kind = h('select', {}, h('option', { value: '' }, t('log.all_kinds')),
      KINDS.map((k) => h('option', { value: k, selected: k === view.kind }, t(`kind.${k}`))));
    kind.addEventListener('change', () => { view.kind = kind.value; view.offset = 0; paint(); });
    const last = Math.min(data.total, view.offset + data.entries.length);
    fill(root,
      h('h1', {}, t('nav.log')),
      h('p', {}, t('log.intro_now')),
      h('div', { class: 'controls' },
        h('label', { class: 'field inline' }, h('span', {}, t('log.author')), author),
        h('label', { class: 'field inline' }, h('span', {}, t('log.kind')), kind)),
      h('p', { class: 'muted' }, t('log.range', { from: data.total ? view.offset + 1 : 0, to: last, count: data.total })),
      data.entries.length ? h('ul', { class: 'log' }, data.entries.map((item) => logRow(context, item, () => keepPlace(paint), (d) => imageCell(d, 'small'))))
        : h('p', {}, t('log.empty')),
      h('div', { class: 'actions' },
        view.offset > 0 ? h('button', { type: 'button', class: 'button', onclick: async () => { view.offset = Math.max(0, view.offset - PAGE); await paint(); window.scrollTo(0, 0); } }, t('log.newer')) : null,
        last < data.total ? h('button', { type: 'button', class: 'button', onclick: async () => { view.offset += PAGE; await paint(); window.scrollTo(0, 0); } }, t('log.older')) : null));
  }

  await paint();
  // an edit made from a Log image (a verdict, "Someone else"): the log read again (the change bus keeps the reader's
  // place); forgotten with the page
  const off = onChanged(() => { if (root.isConnected) return paint(); off(); return null; });
}

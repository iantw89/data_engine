// Helpers the Log and (old) Work pages share: names, times, a log row with Undo. They used to live in pages/person.js;
// the Person and People pages are now built from ../tools/ (docs/REDESIGN.md 12.5).
// TODO(next builder, Work port): logRow still undoes old-path statements through POST retract (api_state.py); answers
// made through edit/commit carry undo_answer and should be undone with POST edit/undo instead.
import { api, h, recordingPath, toast } from './api.js';
import { language, t } from './i18n.js';
import { showProgress } from './app.js';
import { modal } from './popup.js';

export function personName(p) {
  if (p.label) return p.label;
  return t(p.cls === 'person' || !p.cls ? 'identity.person' : 'identity.other', { n: String(p.id) });
}

export function clock(instant, hz = 10) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const total = Math.floor(instant / hz);
  const s = total % 60;
  const m = Math.floor(total / 60) % 60;
  const hours = Math.floor(total / 3600);
  const pad = (x) => String(x).padStart(2, '0');
  return hours ? `${hours}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

export function when(ts) {
  const date = new Date(ts);
  if (Number.isNaN(date.getTime())) return ts;
  return new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(date);
}

const ID_VALUES = ['kept', 'other', 'new', 'target', 'id'];

export function summaryText(summary) {
  if (!summary) return '';
  const values = { ...(summary.values || {}) };
  for (const name of ID_VALUES) if (typeof values[name] === 'number') values[name] = String(values[name]);
  return t(summary.code, values);
}

export function fill(element, ...children) {
  element.replaceChildren(...children.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false));
}

export function crop(recording, det, size = 'main', extra = {}) {
  return h('de-crop', { recording, det: String(det), size, ...extra });
}

function dialog(title, ...children) {
  const box = h('dialog', { class: 'panel-dialog', 'aria-label': title },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, title),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('crop.close'))),
    ...children);
  return modal(box);
}

export function said(item) {
  if (item.kind === 'reject') return t(`said.reject.${item.reason || 'not_object'}`);
  if (item.kind === 'same' && !item.human) return t('said.machine');
  return t(`said.${item.kind}`);
}

async function undo(context, item, after) {
  let answer;
  try {
    answer = item.undo_answer
      ? await api(recordingPath(context.recording, '/edit/undo'), { method: 'POST', body: { answer: item.undo_answer } })
      : await api(recordingPath(context.recording, '/retract'), { method: 'POST', body: { evidence: item.id } });
  } catch (_) { return null; }
  toast(item.undo_answer ? t(answer.result.code, answer.result.values) : summaryText(answer.summary));
  showProgress(context.recording);
  if (after) await after(answer);
  return answer;
}

// One evidence row (Log page), with Undo after a confirmation.
export function logRow(context, item, after) {
  const status = h('span', { class: `badge status-${item.status}` }, t(`status.${item.status}`));
  const who = item.imported ? t('log.by_imported', { name: item.author, when: when(item.ts) })
    : t('log.by', { name: item.author, when: when(item.ts) });
  const row = h('li', { class: 'log-row' },
    h('div', { class: 'log-head' }, h('strong', {}, said(item)), status,
      item.imported ? h('span', { class: 'badge' }, t('log.imported')) : null,
      !item.human ? h('span', { class: 'badge' }, t('log.machine')) : null,
      h('span', { class: 'muted' }, `#${item.id}`)),
    h('p', { class: 'log-summary' }, summaryText(item.summary)),
    h('p', { class: 'muted' }, who),
    item.dets.length ? h('div', { class: 'crops small' }, item.dets.map((d) => crop(context.recording, d, 'small'))) : null);
  if (item.undo || item.undo_answer) {
    row.append(h('div', { class: 'actions' }, h('button', { type: 'button', class: 'button', onclick: () => {
      let box = null;
      box = dialog(t('undo.title'),
        h('p', {}, t('undo.what')),
        h('p', {}, h('strong', {}, summaryText(item.summary))),
        h('div', { class: 'crops small' }, item.dets.map((d) => crop(context.recording, d, 'small'))),
        h('p', { class: 'muted' }, t('undo.how')),
        h('div', { class: 'actions' },
          h('button', { type: 'button', class: 'button primary', onclick: async () => {
            box.close();
            await undo(context, item, after);
          } }, t('edit.undo')),
          h('button', { type: 'button', class: 'button', onclick: () => box.close() }, t('undo.cancel'))));
    } }, t('edit.undo'))));
  }
  return row;
}

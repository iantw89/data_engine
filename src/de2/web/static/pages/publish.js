// Publish (admin): what blocks publishing the whole recording, how many people are finished, and label-set drafts.
// API: GET  /api/r/{dataset}/publish -> {blocked_by: [{code, values}], notes: [{code, values}], drafts: [{tag, where,
//            produced_at, check, tracks, positions, detections}], job: {running, stage, done, total, seconds}}
//      GET  /api/r/{dataset}/done -> {summary: {done, assessed, settled_in_span, done_share, ...}, lanes}
//      POST /api/r/{dataset}/publish/draft -> 202 (its own process; poll GET publish while job.running)
//      POST /api/r/{dataset}/publish/cancel -> stops it
//      POST /api/r/{dataset}/publish/store -> always 409 publish.drafts_only (only drafts in this milestone)
import { api, h, recordingPath } from '../api.js';
import { language, t } from '../i18n.js';

function when(ts) {
  const date = new Date(ts);
  return Number.isNaN(date.getTime()) ? ts : new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(date);
}

const POLL_MS = 3000;

function checkLine(check) {
  if (!check) return t('publish.check_none');
  return check.ok ? t('publish.check_ok') : t('publish.check_failed', { errors: check.error_count ?? 1 });
}

export async function render(main, context) {
  const root = h('div', { class: 'publish-page' });
  main.append(root);
  let timer = null;

  async function paint() {
    const [state, done] = await Promise.all([
      api(recordingPath(context.recording, '/publish')),
      api(recordingPath(context.recording, '/done'), { quiet: true }).catch(() => null),
    ]);
    const job = state.job || {};
    const gate = state.blocked_by.length
      ? h('ul', { class: 'gate' }, state.blocked_by.map((b) => h('li', {}, t(b.code, b.values))))
      : h('p', {}, t('publish.gate_none'));
    const notes = (state.notes || []).map((n) => h('p', { class: 'muted' }, t(n.code, n.values)));
    const s = done && done.summary;
    const doneLine = s ? h('p', {}, t('publish.done', {
      done: s.done, assessed: s.assessed, settled: s.settled_in_span, share: `${(s.done_share * 100).toFixed(1)}%`,
    })) : null;
    const build = h('button', { type: 'button', class: 'button primary', disabled: job.running, onclick: async () => {
      try { await api(recordingPath(context.recording, '/publish/draft'), { method: 'POST' }); } catch (_) { return; }
      paint();
    } }, t('publish.build'));
    const cancel = job.running ? h('button', { type: 'button', class: 'button', onclick: async () => {
      try { await api(recordingPath(context.recording, '/publish/cancel'), { method: 'POST' }); } catch (_) { return; }
      paint();
    } }, t('publish.cancel')) : null;
    const stage = job.stage ? h('p', { role: 'status' }, t('publish.progress', {
      stage: t(`publish.stage.${job.stage}`) + (job.stage === 'cameras' && job.total ? ` ${job.done + 1}/${job.total}` : ''),
      seconds: job.seconds ?? 0 })) : null;
    // publishing itself needs a confirmation step that is not designed yet: shown, switched off, and said why
    const store = h('button', { type: 'button', class: 'button', disabled: true, title: t('publish.drafts_only') }, t('publish.store'));
    const drafts = state.drafts.length
      ? h('ul', { class: 'drafts' }, state.drafts.map((d) => h('li', {},
        h('div', {}, t('publish.draft_row', { tag: d.tag, when: when(d.produced_at), tracks: d.tracks, positions: d.positions,
          detections: d.detections, where: d.where })),
        h('div', { class: d.check && d.check.ok ? 'ok' : 'muted' }, checkLine(d.check)))))
      : h('p', { class: 'muted' }, t('publish.drafts_none'));
    root.replaceChildren(...[ // (null parts left out: replaceChildren would print them as "null")
      h('h1', {}, t('publish.title')),
      h('p', {}, t('publish.intro')),
      h('h2', {}, t('publish.gate')), gate, ...notes, doneLine,
      h('div', { class: 'actions' }, build, cancel, store),
      h('p', { class: 'muted small-text' }, t('publish.drafts_only')),
      stage,
      h('h2', {}, t('publish.drafts')), drafts,
    ].filter((x) => x !== null && x !== undefined));
    clearTimeout(timer);
    if (job.running && root.isConnected) timer = setTimeout(paint, POLL_MS);
  }

  await paint();
}

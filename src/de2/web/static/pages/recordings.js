// Recordings: GET /api/recordings -> {recordings: [{dataset, summary: {imported, detections, cameras, progress (shown)},
// labeler (admins and managers)}]}. An admin or a manager gives a recording to a labeler (one each way):
// GET /api/accounts, POST /api/r/{dataset}/labeler {name (the labeler's e-mail) | null}.
import { api, h, toast } from '../api.js';
import { t } from '../i18n.js';

const NEW_COMMAND = 'python -m de2 new DATASET';

function facts(summary) {
  if (!summary.imported) return [h('span', { class: 'muted' }, t('recordings.not_imported'))];
  const items = [t('recordings.detections', { count: summary.detections }), t('recordings.cameras', { count: summary.cameras })];
  const p = summary.progress;
  if (p) {
    items.push(t('progress.text', { share: `${(p.share * 100).toFixed(1)}%`, count: p.people, min: p.min_clear }));
  }
  return items.map((text) => h('span', {}, text));
}

function labelerChoice(item, labelers) {
  const select = h('select', { 'aria-label': `${t('recordings.labeler')}: ${item.dataset}` },
    h('option', { value: '' }, t('recordings.nobody')),
    labelers.map((user) => h('option', { value: user.name, selected: user.name === item.labeler }, user.display || user.name)));
  select.addEventListener('change', async () => {
    const name = select.value || null;
    try {
      await api(`/api/r/${encodeURIComponent(item.dataset)}/labeler`, { method: 'POST', body: { name } });
      item.labeler = name;
      toast(name ? t('recordings.assigned', { recording: item.dataset, name }) : t('recordings.unassigned', { recording: item.dataset }));
    } catch (_) {
      select.value = item.labeler || '';
    }
  });
  return h('label', { class: 'field' }, h('span', {}, t('recordings.labeler')), select);
}

export async function render(main, context) {
  const admin = context.user.role === 'admin';
  const assigns = admin || context.user.role === 'manager';
  const [{ recordings }, users] = await Promise.all([
    api('/api/recordings'),
    assigns ? api('/api/accounts', { quiet: true }).catch(() => ({ accounts: [] })) : Promise.resolve({ accounts: [] }),
  ]);
  const labelers = (users.accounts || []).filter((user) => user.role === 'labeler');
  main.append(h('h1', {}, t('recordings.title')));
  if (!recordings.length) {
    if (admin) {
      main.append(h('p', {}, t('recordings.empty')), h('p', {}, t('recordings.empty_how')),
        h('pre', { class: 'command' }, h('code', {}, NEW_COMMAND)));
    } else {
      main.append(h('p', {}, t('recordings.none_assigned')));
    }
    return;
  }
  // a recording the pipeline is still preparing (admins only): its step and a link to the pipeline page
  const preparing = (item) => {
    const p = item.preparing;
    const stage = p.stage ? t(`pipeline.stage.${p.stage}`) : '–';
    return h('li', { class: 'card' }, h('h2', {}, item.dataset),
      h('p', { class: 'facts' }, h('span', {}, t('recordings.preparing', { stage })),
        p.status ? h('span', { class: p.status === 'needs_admin' ? 'badge warn' : 'badge' }, t(`pipeline.status.${p.status}`)) : null),
      h('a', { class: 'button', href: `/r/${encodeURIComponent(item.dataset)}/admin?section=pipeline` }, t('recordings.preparing_open')));
  };
  main.append(h('ul', { class: 'cards' }, recordings.map((item) => item.preparing ? preparing(item) : h('li', { class: 'card' },
    h('h2', {}, h('a', { href: `/r/${encodeURIComponent(item.dataset)}/work` }, item.dataset)),
    h('p', { class: 'facts' }, facts(item.summary)),
    assigns && labelers.length ? labelerChoice(item, labelers) : null))));
}

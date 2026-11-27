// Admin: Reconcile (docs/REDESIGN.md sections 1 and 11; de2/reconcile.py, de2/web/api_admin.py).
// API: GET  /api/r/{dataset}/admin/reconcile -> {locked, job: {status, progress, stale, plan, result, error}, last}
//      POST /api/r/{dataset}/admin/reconcile/plan {t0?, t1?, identities?}
//      GET  /api/r/{dataset}/admin/reconcile/items?offset=&limit=
//      POST /api/r/{dataset}/admin/reconcile/apply {items: [id] | null}, .../keep {item}, .../discard, .../undo {id}
// Items come ordered by the detections they would move (`affected`); each has a `status` (open | applied | kept |
// gone | needs_recompute) and `why`. A seen-apart item has `view`: one camera's frame with both sides' boxes.
import { api, h, recordingPath } from '../api.js';
import { language, t } from '../i18n.js';

// machine rules in plain words (never the raw rule name)
const RULES = { attach: 'reconcile.rule.attach', 'import:assoc': 'reconcile.rule.assoc', 'import:link': 'reconcile.rule.link' };
function ruleText(rule) { return t(RULES[rule] || 'reconcile.rule.other'); }
function when(ts) {
  const date = new Date(ts);
  return Number.isNaN(date.getTime()) ? ts : new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(date);
}

const PAGE = 40;
const HZ = 10;

function clock(instant) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const s = Math.floor(instant / HZ);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export async function render(main, context) {
  const path = (rest) => recordingPath(context.recording, `/admin/reconcile${rest}`);
  const root = h('div', { class: 'admin-page' });
  main.append(root);
  const view = { offset: 0, chosen: new Set(), timer: null };
  if (context.user.role !== 'admin') {
    root.append(h('p', {}, t('auth.admin_only')));
    return;
  }

  function stop() { if (view.timer) { clearTimeout(view.timer); view.timer = null; } }

  function reasonText(item) {
    const r = item.reason || {};
    const d = r.detail || {};
    if (item.op === 'add') {
      return t('reconcile.reason.attach', { matched: d.n_match ?? '?', compared: d.n_compared ?? '?' });
    }
    if (r.kind === 'seen_apart' || r.kind === 'two_poses') {
      return t(`reconcile.reason.${r.kind}`, { instants: d.instants ?? '?', distance: d.distance_m ?? d.heights ?? '?' });
    }
    return t(`reconcile.reason.${r.kind === 'said_different' || r.kind === 'not_proposed' ? r.kind : 'other'}`);
  }

  // One camera's whole frame with both sides' boxes (a: orange, b: blue), drawn on a canvas.
  function roomView(v) {
    const canvas = h('canvas', { class: 'reconcile-room', role: 'img', 'aria-label': t('reconcile.room', { camera: v.camera }) });
    const image = new Image();
    image.onload = () => {
      const scale = image.naturalWidth / (v.size ? v.size[0] : image.naturalWidth);
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      const g = canvas.getContext('2d');
      g.drawImage(image, 0, 0);
      g.lineWidth = Math.max(3, image.naturalWidth / 300);
      [[v.a, '#ff7a00'], [v.b, '#1e90ff']].forEach(([b, color]) => {
        g.strokeStyle = color;
        g.strokeRect(b[0] * scale, b[1] * scale, (b[2] - b[0]) * scale, (b[3] - b[1]) * scale);
      });
    };
    const query = new URLSearchParams({ cam: v.camera, frame: String(v.frame), w: '960' });
    image.src = `${recordingPath(context.recording, '/frame')}?${query}`;
    return h('figure', { class: 'reconcile-room-figure' }, canvas, h('figcaption', { class: 'muted' }, t('reconcile.room', { camera: v.camera })));
  }

  function itemRow(item) {
    const open = item.status === 'open';
    const box = h('input', { type: 'checkbox', checked: view.chosen.has(item.id), disabled: !open, 'aria-label': t('reconcile.choose') });
    box.addEventListener('change', () => { if (box.checked) view.chosen.add(item.id); else view.chosen.delete(item.id); });
    const crops = [item.a, item.b].map((det) => h('de-crop', { recording: context.recording, det: String(det), w: '128', skeleton: true, toggle: true }));
    const ids = (item.identities || []).flatMap((id, i) => [i ? ', ' : '',
      h('a', { href: `/r/${encodeURIComponent(context.recording)}/people/${id}` }, t('identity.person', { n: String(id) }))]);
    return h('li', { class: `reconcile-item ${item.op}` },
      h('label', { class: 'reconcile-head' }, box, h('strong', {}, t(`reconcile.op.${item.op}`)),
        h('span', { class: 'muted' }, ` · ${ruleText(item.rule)}`)),
      h('p', {}, h('strong', {}, t('reconcile.affected', { count: item.affected || 0 })),
        open ? null : h('span', { class: 'badge' }, ` ${t(`reconcile.status.${item.status}`)}`),
        item.why ? h('span', { class: 'muted' }, ` (${t(`reconcile.why_status.${item.why}`)})`) : null),
      h('p', {}, reasonText(item)),
      h('p', { class: 'muted' }, t('reconcile.item.where', {
        a: item.cameras[0], b: item.cameras[1], from: clock(item.t[0][0]), to: clock(item.t[0][1]),
        count: item.dets[0] + item.dets[1],
      })),
      item.view ? roomView(item.view) : null,
      h('div', { class: 'crops' }, crops),
      ids.length ? h('p', {}, t('reconcile.item.people'), ' ', ids) : null,
      open ? h('div', { class: 'actions' },
        h('button', { type: 'button', class: 'button', onclick: () => act('/apply', { items: [item.id] }) }, t('reconcile.accept_one')),
        h('button', { type: 'button', class: 'button', onclick: () => act('/keep', { item: item.id }) },
          t(item.op === 'remove' ? 'reconcile.keep_same' : 'reconcile.keep_leave'))) : null);
  }

  // Undo asks on the page (not a browser pop-up): a first click shows what it will do and a confirm button.
  function undoArea(last) {
    const area = h('div', { class: 'actions' });
    const ask = () => area.replaceChildren(h('p', {}, t('reconcile.undo_confirm')),
      h('button', { type: 'button', class: 'button primary', onclick: () => act('/undo', { id: last.id }) }, t('reconcile.undo')),
      h('button', { type: 'button', class: 'button', onclick: () => area.replaceChildren(first) }, t('undo.cancel')));
    const first = h('button', { type: 'button', class: 'button', onclick: ask }, t('reconcile.undo'));
    area.append(first);
    return area;
  }

  async function act(rest, body) {
    stop();
    await api(path(rest), { method: 'POST', body: body || {} });
    view.chosen.clear();
    await paint();
  }

  async function paint() {
    stop();
    const data = await api(path(''));
    const job = data.job;
    const parts = [
      h('h1', {}, t('reconcile.title')),
      h('p', {}, t('reconcile.why')),
      h('p', { class: 'muted' }, t('reconcile.how')),
    ];
    if (data.locked) parts.push(h('p', { class: 'badge warn' }, t('reconcile.locked', { by: data.locked.by || '', what: data.locked.what || '' })));
    const t0 = h('input', { type: 'number', min: '0', step: '1', inputmode: 'numeric' });
    const t1 = h('input', { type: 'number', min: '0', step: '1', inputmode: 'numeric' });
    const people = h('input', { type: 'text', placeholder: '12, 40' });
    const startPlan = async () => {
      const body = {};
      if (t0.value !== '') body.t0 = Math.round(Number(t0.value) * HZ);
      if (t1.value !== '') body.t1 = Math.round(Number(t1.value) * HZ);
      const ids = people.value.split(/[,\s]+/).filter(Boolean).map(Number).filter(Number.isInteger);
      if (ids.length) body.identities = ids;
      await act('/plan', body);
    };
    const running = job && job.status === 'running';
    parts.push(h('div', { class: 'controls' },
      h('label', { class: 'field inline' }, h('span', {}, t('reconcile.from_s')), t0),
      h('label', { class: 'field inline' }, h('span', {}, t('reconcile.to_s')), t1),
      h('label', { class: 'field inline' }, h('span', {}, t('reconcile.people')), people),
      h('button', { type: 'button', class: 'button primary', disabled: running || Boolean(data.locked), onclick: startPlan }, t('reconcile.compute'))));

    if (job) {
      if (running) {
        const p = job.progress || {};
        parts.push(h('p', { role: 'status' }, t('reconcile.running', { stage: t(`reconcile.stage.${p.stage}`), done: p.done, total: p.total })),
          h('progress', { max: String(p.total || 1), value: String(p.done || 0) }));
        view.timer = setTimeout(paint, 1000);
      } else if (job.status === 'failed') {
        parts.push(h('p', { class: 'badge warn' }, t('reconcile.failed')));
      } else if (job.status === 'done' && job.plan) {
        const plan = job.plan;
        const e = plan.effect;
        if (job.result) {
          parts.push(h('p', { role: 'status' }, t('reconcile.applied', { count: job.result.accepted, skipped: job.result.skipped, dets: job.result.effect.dets_changing })));
        }
        const counts = plan.status || {};
        parts.push(h('p', { class: 'muted' }, t('reconcile.statuses', {
          open: counts.open || 0, applied: counts.applied || 0, kept: counts.kept || 0,
          gone: (counts.gone || 0) + (counts.needs_recompute || 0),
        })));
        parts.push(h('p', {}, t('reconcile.summary', {
          remove: plan.counts.remove, add: plan.counts.add, splits: e.splits.length, merges: e.merges.length,
          dets: e.dets_changing, open: e.newly_alone.length, seconds: plan.timings.total_s,
        })));
        const page = await api(path(`/items?offset=${view.offset}&limit=${PAGE}`));
        parts.push(h('div', { class: 'actions' },
          h('button', { type: 'button', class: 'button primary', disabled: !(counts.open > 0), onclick: () => act('/apply', { items: null }) }, t('reconcile.accept_all')),
          h('button', { type: 'button', class: 'button', disabled: !(counts.open > 0), onclick: () => act('/apply', { items: [...view.chosen] }) }, t('reconcile.accept_selected')),
          h('button', { type: 'button', class: 'button', onclick: () => act('/discard') }, t('reconcile.discard'))));
        parts.push(page.items.length ? h('ul', { class: 'reconcile-items' }, page.items.map(itemRow)) : h('p', {}, t('reconcile.nothing')));
        const last = Math.min(page.total, view.offset + page.items.length);
        parts.push(h('div', { class: 'actions' },
          view.offset > 0 ? h('button', { type: 'button', class: 'button', onclick: () => { view.offset = Math.max(0, view.offset - PAGE); paint(); } }, t('log.newer')) : null,
          last < page.total ? h('button', { type: 'button', class: 'button', onclick: () => { view.offset += PAGE; paint(); } }, t('log.older')) : null));
      }
    }
    if (data.last && data.last.undone) parts.push(h('p', { role: 'status' }, t('reconcile.was_undone', { when: when(data.last.ts) })));
    if (data.last && !data.last.undone) {
      parts.push(h('h2', {}, t('reconcile.last')),
        h('p', {}, t('reconcile.last_text', { by: data.last.author, when: when(data.last.ts), count: data.last.accepted, dets: data.last.effect.dets_changing })),
        undoArea(data.last));
    }
    root.replaceChildren(...parts);
  }

  window.addEventListener('popstate', stop, { once: true });
  await paint();
}

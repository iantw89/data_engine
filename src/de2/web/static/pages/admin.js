// Admin: the new-recording pipeline (Pipeline, Alignment, Calibration; de2/pipeline, docs/REDESIGN.md section 2) and
// Reconcile (sections 1 and 11; de2/reconcile.py). One page; the section is ?section=pipeline|alignment|calibration|
// reconcile. The pipeline sections work on a recording that is still being prepared (no State, invisible to labelers).
// Pipeline API: GET /api/r/{dataset}/admin/pipeline, POST .../pipeline/continue, GET .../alignment[?gen=],
//      GET .../alignment/check?gen=&camera=&segment=&center=, POST .../alignment/confirm|reject|correct,
//      GET .../alignment/job, GET .../calibration, POST .../calibration/confirm, GET .../change, POST .../change/apply
// Reconcile API:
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

async function renderReconcile(main, context) {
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
    const crops = [item.a, item.b].map((det) => h('de-crop', { recording: context.recording, det: String(det) }));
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

// ===================================================================================================== the pipeline
const SECTIONS = ['pipeline', 'alignment', 'calibration', 'reconcile'];
// colours of the joints whose epipolar curves are drawn (shoulders, wrists, ankles; left / right)
const JOINT_COLOR = { 5: '#f59e0b', 6: '#fde047', 9: '#ef4444', 10: '#f472b6', 15: '#22d3ee', 16: '#3b82f6' };
const BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];

function sectionNav(recording, current, available) {
  return h('nav', { class: 'actions', 'aria-label': t('admin.sections') }, available.map((name) => h('a', {
    class: name === current ? 'button primary' : 'button', href: `/r/${encodeURIComponent(recording)}/admin?section=${name}`,
    'aria-current': name === current ? 'page' : false,
  }, t(`admin.section.${name}`))));
}

export async function render(main, context) {
  if (context.user.role !== 'admin') {
    main.append(h('p', {}, t('auth.admin_only')));
    return;
  }
  let status = null;
  try {
    status = await api(recordingPath(context.recording, '/admin/pipeline'), { quiet: true });
  } catch (_) { status = null; }
  const available = status ? (status.ready ? SECTIONS : SECTIONS.slice(0, 3)) : ['reconcile'];
  const wanted = new URLSearchParams(location.search).get('section');
  const section = available.includes(wanted) ? wanted : (status && !status.ready ? 'pipeline' : available[available.length - 1]);
  if (available.length > 1) main.append(sectionNav(context.recording, section, available));
  if (section === 'reconcile') return renderReconcile(main, context);
  const root = h('div', { class: 'admin-page' });
  main.append(root);
  if (section === 'pipeline') return renderPipeline(root, context);
  if (section === 'alignment') return renderAlignment(root, context);
  return renderCalibration(root, context);
}

function stateText(row) {
  const prog = row.progress || {};
  if (row.state === 'done') return t('pipeline.state.done', { seconds: row.seconds ?? '–' });
  if (prog.status && prog.status !== 'done') return t(`pipeline.status.${prog.status}`);
  return t(`pipeline.state.${row.state}`);
}

async function renderPipeline(root, context) {
  const path = (rest) => recordingPath(context.recording, `/admin/pipeline${rest}`);
  let timer = null;
  const stop = () => { if (timer) { clearTimeout(timer); timer = null; } };
  window.addEventListener('popstate', stop, { once: true });
  async function paint() {
    stop();
    const st = await api(path(''));
    const parts = [h('h1', {}, t('pipeline.title')),
      h('p', {}, st.ready ? t('pipeline.ready') : t('pipeline.preparing')),
      h('p', { class: 'muted' }, t('pipeline.how'))];
    const rows = st.stages.map((row) => {
      const prog = row.progress || {};
      const needs = prog.status === 'needs_admin' && row.state !== 'done';
      const link = needs && ['align', 'calibration'].includes(row.stage)
        ? h('a', { class: 'button small', href: `/r/${encodeURIComponent(context.recording)}/admin?section=${row.stage === 'align' ? 'alignment' : 'calibration'}` }, t('pipeline.open_decision'))
        : null;
      const queue = row.queue && row.state !== 'done' ? h('details', {}, h('summary', {}, t('pipeline.queue_lines')),
        h('pre', { class: 'command' }, h('code', {}, [row.queue.submit, row.queue.run, row.queue.wait].join('\n')))) : null;
      return h('tr', {},
        h('td', {}, t(`pipeline.stage.${row.stage}`)),
        h('td', {}, needs ? h('span', { class: 'badge warn' }, stateText(row)) : stateText(row)),
        h('td', { class: 'muted' }, row.state === 'done' ? (row.message || '') : (prog.message || ''), link, queue));
    });
    parts.push(h('table', { class: 'align-table' }, h('thead', {}, h('tr', {}, h('th', {}, t('pipeline.col.stage')),
      h('th', {}, t('pipeline.col.state')), h('th', {}, t('pipeline.col.detail')))), h('tbody', {}, rows)));
    const running = st.running || st.started_here;
    parts.push(h('div', { class: 'actions' },
      h('button', { type: 'button', class: 'button primary', disabled: running, onclick: async () => {
        await api(path('/continue'), { method: 'POST' });
        await paint();
      } }, running ? t('pipeline.running') : t('pipeline.continue'))));
    if (st.first_prompts && st.first_prompts.length) {
      parts.push(h('h2', {}, t('pipeline.first_prompts')), h('ol', {}, st.first_prompts.map((q) =>
        h('li', {}, t(q.sentence.code, q.sentence.values), h('span', { class: 'muted' }, ` · ${t('pipeline.leverage', { value: q.leverage ?? '–' })}`)))));
    }
    root.replaceChildren(...parts);
    if (running) timer = setTimeout(paint, 3000);
  }
  await paint();
}

// --------------------------------------------------------------------------- calibration
async function renderCalibration(root, context) {
  const path = (rest) => recordingPath(context.recording, `/admin/calibration${rest}`);
  async function paint() {
    const data = await api(path(''));
    const parts = [h('h1', {}, t('calibration.title')), h('p', {}, t('calibration.why'))];
    if (!data.decision) {
      root.replaceChildren(...parts, h('p', {}, t('calibration.none')));
      return;
    }
    const d = data.decision;
    parts.push(h('p', { class: d.state === 'confirmed' ? '' : 'badge warn' }, t(`calibration.state.${d.state}`)));
    const rows = Object.entries(d.cameras).map(([camera, c]) => {
      const choices = ['use_standard', ...(c.correction_available ? ['use_corrected'] : []), 'exclude_camera'];
      const actions = c.state === 'confirmed' && c.automatic ? null : h('div', { class: 'actions' }, choices.map((choice) =>
        h('button', { type: 'button', class: c.choice === choice ? 'button small primary' : 'button small', onclick: async () => {
          await api(path('/confirm'), { method: 'POST', body: { camera, choice } });
          await paint();
        } }, t(`calibration.choice.${choice}`))));
      return h('tr', {},
        h('td', {}, camera),
        h('td', {}, t(`calibration.status.${c.status}`)),
        h('td', {}, t('calibration.numbers', { shift: c.median_shift_px ?? '–', rotation: c.rotation_deg ?? '–', residual: c.residual_px ?? '–', inliers: c.inliers ?? '–' })),
        h('td', {}, c.state === 'confirmed'
          ? t('calibration.decided', { choice: t(`calibration.choice.${c.choice}`), by: c.automatic ? t('calibration.automatic') : c.by, when: when(c.at) })
          : h('span', { class: 'badge warn' }, t('calibration.waiting')),
        c.explanation ? h('p', { class: 'muted' }, c.explanation) : null, actions));
    });
    parts.push(h('table', { class: 'align-table' }, h('thead', {}, h('tr', {}, ['camera', 'status', 'numbers', 'decision'].map((k) => h('th', {}, t(`calibration.col.${k}`))))), h('tbody', {}, rows)));
    if (d.state === 'confirmed') parts.push(h('p', {}, t('calibration.go_on')), h('a', { class: 'button', href: `/r/${encodeURIComponent(context.recording)}/admin?section=pipeline` }, t('admin.section.pipeline')));
    root.replaceChildren(...parts);
  }
  await paint();
}

// --------------------------------------------------------------------------- alignment
function seconds(s) { return s === null || s === undefined ? '–' : `${(+s).toFixed(2)} s`; }
function minutes(s) { const v = Math.max(0, s); return `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, '0')}`; }

// The cost-versus-shift curve of one 5-minute block, as a small plot (lowest point = the best shift).
function curvePlot(block) {
  const width = 96;
  const height = 40;
  const canvas = h('canvas', { width: String(width), height: String(height), role: 'img',
    'aria-label': t('alignment.curve_label', { from: minutes(block.t[0]), residual: block.subframe ?? '–' }) });
  const g = canvas.getContext('2d');
  const lags = block.lags || [];
  const curve = block.curve || [];
  if (curve.length >= 2) {
    const lo = Math.min(...curve);
    const hi = Math.max(...curve);
    const x = (i) => 4 + ((lags[i] - lags[0]) / Math.max(1, lags[lags.length - 1] - lags[0])) * (width - 8);
    const y = (v) => height - 4 - ((v - lo) / Math.max(1e-9, hi - lo)) * (height - 10);
    g.strokeStyle = '#94a3b8';
    g.beginPath();
    g.moveTo(x(lags.indexOf(0)), 2);
    g.lineTo(x(lags.indexOf(0)), height);
    g.stroke();
    g.strokeStyle = '#2563eb';
    g.lineWidth = 1.5;
    g.beginPath();
    curve.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v))));
    g.stroke();
    const best = curve.indexOf(lo);
    g.fillStyle = Math.abs(block.subframe ?? 0) > 0.5 ? '#dc2626' : '#16a34a';
    g.beginPath();
    g.arc(x(best), y(lo), 3, 0, 2 * Math.PI);
    g.fill();
  }
  return h('figure', { class: 'crop-cell' }, canvas, h('figcaption', { class: 'muted small-text' },
    t('alignment.block', { from: minutes(block.t[0]), residual: block.subframe ?? '–', n: block.n })));
}

function drawPose(g, kp, color, scale, x0, y0, width = 2) {
  if (!kp) return;
  g.lineWidth = width;
  g.strokeStyle = color;
  for (const [a, b] of BONES) {
    if (kp[a] && kp[b]) {
      g.beginPath();
      g.moveTo((kp[a][0] - x0) * scale, (kp[a][1] - y0) * scale);
      g.lineTo((kp[b][0] - x0) * scale, (kp[b][1] - y0) * scale);
      g.stroke();
    }
  }
  for (const [j, c] of Object.entries(JOINT_COLOR)) {
    const p = kp[+j];
    if (!p) continue;
    g.fillStyle = c;
    g.beginPath();
    g.arc((p[0] - x0) * scale, (p[1] - y0) * scale, 4, 0, 2 * Math.PI);
    g.fill();
  }
}

// One frame, cut to `win` (native pixels), with what to draw on it.
function frameCanvas(context, camera, frame, size, win, draw, label, widthPx = 300) {
  const scale = widthPx / (win[2] - win[0]);
  const canvas = h('canvas', { width: String(widthPx), height: String(Math.round((win[3] - win[1]) * scale)), role: 'img', 'aria-label': label });
  const image = new Image();
  image.onload = () => {
    const g = canvas.getContext('2d');
    const k = image.naturalWidth / size[0];
    g.drawImage(image, win[0] * k, win[1] * k, (win[2] - win[0]) * k, (win[3] - win[1]) * k, 0, 0, canvas.width, canvas.height);
    draw(g, scale, win[0], win[1]);
  };
  const query = new URLSearchParams({ cam: camera, frame: String(frame), w: '2048' });
  image.src = `${recordingPath(context.recording, '/admin/pipeline/frame')}?${query}`;
  return canvas;
}

function windowAround(box, size, curves) {
  const w = box[2] - box[0];
  const hgt = box[3] - box[1];
  const side = Math.max(0.35 * w, 0.5 * (0.9 * hgt - w)); // the person large, a little room for the moving limbs
  let x0 = box[0] - side;
  let x1 = box[2] + side;
  let y0 = box[1] - 0.12 * hgt;
  let y1 = box[3] + 0.12 * hgt;
  x0 = Math.max(0, x0); y0 = Math.max(0, y0); x1 = Math.min(size[0], x1); y1 = Math.min(size[1], y1);
  return [x0, y0, x1, y1];
}

async function renderAlignment(root, context) {
  const path = (rest) => recordingPath(context.recording, `/admin/alignment${rest}`);
  const view = { gen: null, open: null, center: {}, moment: {}, timer: null };
  const stop = () => { if (view.timer) { clearTimeout(view.timer); view.timer = null; } };
  window.addEventListener('popstate', stop, { once: true });

  async function act(rest, body) {
    await api(path(rest), { method: 'POST', body });
    await paint();
  }

  async function checkPanel(data, cam, seg) {
    const key = `${cam.camera}/${seg.segment}`;
    const center = view.center[key] ?? 0;
    const box = h('div', { class: 'statement' }, h('p', { class: 'muted' }, t('alignment.check_loading')));
    const query = new URLSearchParams({ gen: String(data.generation.gen), camera: cam.camera, segment: String(seg.segment), center: String(center) });
    api(`${path('/check')}?${query}`).then((check) => {
      const parts = [h('h3', {}, t('alignment.check_title')), h('p', {}, t('alignment.check_how'))];
      const centers = [[0, t('alignment.center.proposed')]];
      if (check.stored_shift !== null && check.stored_shift !== undefined && check.stored_shift !== 0) centers.push([check.stored_shift, t('alignment.center.stored', { shift: check.stored_shift })]);
      const input = h('input', { type: 'number', class: 'narrow', step: '1', value: String(center), 'aria-label': t('alignment.center.label') });
      parts.push(h('div', { class: 'controls' },
        centers.map(([value, label]) => h('button', { type: 'button', class: value === center ? 'button small primary' : 'button small', onclick: () => { view.center[key] = value; paint(); } }, label)),
        h('label', { class: 'field inline' }, h('span', {}, t('alignment.center.label')), input),
        h('button', { type: 'button', class: 'button small', onclick: () => { view.center[key] = Math.round(Number(input.value) || 0); paint(); } }, t('alignment.center.show'))));
      if (!check.moments.length) {
        parts.push(h('p', { class: 'badge warn' }, t(`alignment.check_none.${check.reason || 'no_moment'}`)));
      }
      const m = check.moments[view.moment[key] ?? 0];
      if (check.moments.length > 1) {
        parts.push(h('div', { class: 'actions' }, check.moments.map((mm, i) => h('button', {
          type: 'button', class: i === (view.moment[key] ?? 0) ? 'button small primary' : 'button small',
          onclick: () => { view.moment[key] = i; paint(); },
        }, t('alignment.moment', { n: i + 1, time: clock(mm.instant), camera: mm.reference.camera })))));
      }
      if (m) {
        const size = check.sizes[cam.camera];
        const win = windowAround(m.box, size, m.curves);
        const ref = m.reference;
        const rsize = check.sizes[ref.camera];
        const rwin = windowAround(ref.box, rsize, {});
        parts.push(h('p', {}, t('alignment.moment_text', { time: clock(m.instant), camera: cam.camera, reference: ref.camera, speed: m.speed })));
        const tiles = [h('figure', { class: 'crop-cell' }, frameCanvas(context, ref.camera, ref.frame, rsize, rwin,
          (g, s, x0, y0) => drawPose(g, ref.kp, '#ffffff', s, x0, y0, 3), t('alignment.reference', { camera: ref.camera }), 220),
        h('figcaption', { class: 'muted small-text' }, t('alignment.reference', { camera: ref.camera })))];
        for (const f of m.frames) {
          tiles.push(h('figure', { class: 'crop-cell' }, frameCanvas(context, cam.camera, f.frame, size, win, (g, s, x0, y0) => {
            for (const [j, curve] of Object.entries(m.curves)) {
              g.strokeStyle = JOINT_COLOR[j];
              g.lineWidth = 2;
              g.setLineDash([6, 4]);
              g.beginPath();
              curve.forEach((p, i) => (i ? g.lineTo((p[0] - x0) * s, (p[1] - y0) * s) : g.moveTo((p[0] - x0) * s, (p[1] - y0) * s)));
              g.stroke();
              g.setLineDash([]);
            }
            f.detections.forEach((d, i) => { if (i !== f.person) drawPose(g, d.kp, 'rgba(255,255,255,0.35)', s, x0, y0, 1); });
            if (f.person !== null && f.person !== undefined) drawPose(g, f.detections[f.person].kp, '#ffffff', s, x0, y0, 2);
          }, t('alignment.shift_label', { shift: f.shift }), 340),
          h('figcaption', { class: f.shift === 0 ? 'small-text' : 'muted small-text' }, f.shift === 0 ? t('alignment.shift_zero') : t('alignment.shift_label', { shift: f.shift > 0 ? `+${f.shift}` : f.shift }))));
        }
        parts.push(h('div', { class: 'crops' }, tiles));
        parts.push(h('p', { class: 'muted small-text' }, t('alignment.legend')));
        view.shown = { moment: m.instant, reference: ref.camera, shifts: check.shifts, center, page: 'alignment-check' };
      }
      box.replaceChildren(...parts);
    }).catch(() => box.replaceChildren(h('p', { class: 'badge warn' }, t('alignment.check_failed'))));
    return box;
  }

  function segmentActions(data, cam, seg) {
    const gen = data.generation.gen;
    const confirmed = seg.state.state === 'confirmed';
    const offset = h('input', { type: 'number', class: 'narrow', step: '1', value: String(seg.offset_frames ?? 0), 'aria-label': t('alignment.correct_label') });
    const reason = h('input', { type: 'text', 'aria-label': t('alignment.reject_reason'), placeholder: t('alignment.reject_reason') });
    const shown = () => ({ ...(view.shown || { page: 'alignment-table' }), ...(view.note ? { note: view.note } : {}) });
    return h('div', { class: 'actions' },
      confirmed ? null : h('button', { type: 'button', class: 'button small primary', onclick: () => act('/confirm', { gen, items: [{ camera: cam.camera, segment: seg.segment }], shown: shown() }) }, t('alignment.confirm')),
      h('label', { class: 'field inline' }, h('span', { class: 'small-text' }, t('alignment.correct_label')), offset),
      h('button', { type: 'button', class: 'button small', onclick: async () => {
        await api(path('/correct'), { method: 'POST', body: { gen, camera: cam.camera, segment: seg.segment, offset_frames: Math.round(Number(offset.value)), shown: shown() } });
        await paint();
      } }, t('alignment.correct')),
      confirmed ? null : reason,
      confirmed ? null : h('button', { type: 'button', class: 'button small', onclick: () => act('/reject', { gen, camera: cam.camera, segment: seg.segment, reason: reason.value, shown: shown() }) }, t('alignment.reject')));
  }

  async function paint() {
    stop();
    const query = view.gen ? `?gen=${view.gen}` : '';
    const [data, job] = await Promise.all([api(path(query)), api(path('/job'), { quiet: true }).catch(() => ({ job: null }))]);
    const parts = [h('h1', {}, t('alignment.title')), h('p', {}, t('alignment.why'))];
    if (job.job && job.job.status === 'running') {
      parts.push(h('p', { role: 'status', class: 'badge warn' }, t('alignment.correcting')));
      view.timer = setTimeout(paint, 3000);
    } else if (job.job && job.job.status === 'failed') {
      parts.push(h('p', { class: 'error' }, t(job.job.error.code, job.job.error.values)));
    }
    if (!data.generation) {
      root.replaceChildren(...parts, h('p', {}, t('alignment.none')));
      return;
    }
    const g = data.generation;
    const select = h('select', { 'aria-label': t('alignment.generation_label') }, data.generations.map((x) => h('option', { value: String(x.gen), selected: x.gen === g.gen },
      t('alignment.generation_option', { gen: x.gen, state: t(`alignment.gen_state.${x.state}`), by: t(`alignment.made_by.${x.made_by}`) }))));
    select.addEventListener('change', () => { view.gen = Number(select.value); paint(); });
    parts.push(h('div', { class: 'controls' }, h('label', { class: 'field inline' }, h('span', {}, t('alignment.generation_label')), select),
      h('span', { class: g.state === 'confirmed' ? 'badge' : 'badge warn' }, t(`alignment.gen_state.${g.state}`))));
    parts.push(h('p', { class: 'muted' }, t(data.auto_confirm ? 'alignment.auto_on' : 'alignment.auto_off', { frames: data.gate_settings.frames })));
    const note = h('input', { type: 'text', value: view.note || '', 'aria-label': t('alignment.note'), placeholder: t('alignment.note') });
    note.addEventListener('input', () => { view.note = note.value.slice(0, 500); });
    parts.push(h('label', { class: 'field' }, h('span', {}, t('alignment.note')), note));
    if (g.state === 'superseded') parts.push(h('p', { class: 'badge warn' }, t('alignment.superseded_by', { gen: g.superseded_by })));
    for (const cam of data.cameras) {
      const drift = cam.drift || {};
      parts.push(h('h2', {}, cam.camera, drift.drift ? h('span', { class: 'badge warn' }, t('alignment.drift', { rate: drift.drift_frames_per_hour })) : null));
      for (const seg of cam.segments) {
        const key = `${cam.camera}/${seg.segment}`;
        const gate = seg.gate || {};
        const st = seg.state || {};
        const stored = seg.stored_shift;
        const head = h('div', { class: 'statement' },
          h('p', {}, h('strong', {}, t('alignment.segment', { n: seg.segment + 1, begins: t(`alignment.begins.${seg.begins}`), from: minutes(seg.start_time), to: minutes(seg.end_time) }))),
          h('p', {}, t('alignment.offset', { frames: seg.offset_frames ?? '–', seconds: seconds(seg.offset_seconds) }), ' · ',
            t(`alignment.status.${seg.status}`), ' · ', t('alignment.confidence', { value: t(`alignment.conf.${seg.confidence}`) }),
            stored !== null && stored !== undefined ? h('span', { class: stored ? 'badge warn' : 'badge' }, stored ? t('alignment.stored_differs', { shift: stored > 0 ? `+${stored}` : stored }) : t('alignment.stored_same')) : null),
          h('p', {}, gate.passes ? h('span', { class: 'badge' }, t('alignment.gate_pass', { worst: gate.worst_block ?? '–' }))
            : h('span', { class: 'badge warn' }, t('alignment.gate_fail', { reasons: (gate.reasons || []).map((r) => t(`alignment.gate_reason.${r}`)).join(', '), worst: gate.worst_block ?? '–' })),
          ' ', st.state === 'confirmed' ? h('span', { class: 'badge' }, t('alignment.confirmed_by', { by: st.by, when: when(st.at) }))
            : h('span', { class: 'badge warn' }, t(`alignment.seg_state.${st.state}`))),
          seg.notes.length ? h('p', { class: 'muted small-text' }, seg.notes.join(' · ')) : null,
          h('div', { class: 'crops' }, seg.blocks.map(curvePlot)),
          h('div', { class: 'actions' }, h('button', { type: 'button', class: 'button small', onclick: () => { view.open = view.open === key ? null : key; view.shown = null; paint(); } },
            view.open === key ? t('alignment.hide_check') : t('alignment.show_check'))),
          g.state !== 'superseded' ? segmentActions(data, cam, seg) : null);
        parts.push(head);
        if (view.open === key) parts.push(await checkPanel(data, cam, seg));
      }
    }
    if (g.state === 'proposed') {
      parts.push(h('div', { class: 'actions' }, h('button', { type: 'button', class: 'button primary', onclick: () => act('/confirm', { gen: g.gen, items: null, shown: { page: 'alignment-all', ...(view.note ? { note: view.note } : {}) } }) }, t('alignment.confirm_all'))));
    }
    if (g.state === 'confirmed') parts.push(h('p', {}, t('alignment.go_on')), h('a', { class: 'button', href: `/r/${encodeURIComponent(context.recording)}/admin?section=pipeline` }, t('admin.section.pipeline')));
    if (data.statements.length) {
      parts.push(h('h2', {}, t('alignment.statements')), h('ul', { class: 'plain' }, data.statements.slice().reverse().map((s) => h('li', {},
        t(`alignment.said.${s.action}`, { by: s.by, when: when(s.ts), camera: s.camera ?? '', segment: (s.segment ?? 0) + 1, gen: s.gen, offset: s.offset_frames ?? '', next: s.new_gen ?? '' })))));
    }
    root.replaceChildren(...parts);
  }
  await paint();
}

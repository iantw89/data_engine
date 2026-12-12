// Admin: the new-recording pipeline (Pipeline, Alignment, Calibration; de2/pipeline, docs/REDESIGN.md section 2) and
// Reconcile (sections 1 and 11; de2/reconcile.py). One page; the section is ?section=pipeline|alignment|calibration|
// reconcile. The pipeline sections work on a recording that is still being prepared (no State, invisible to labelers).
// Pipeline API: GET /api/r/{dataset}/admin/pipeline, POST .../pipeline/continue, GET .../alignment[?gen=],
//      GET .../alignment/check?gen=&stretch=&center=, POST .../alignment/confirm|reject|correct,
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
    parts.push(view.sameTime || (view.sameTime = sameTimePanel(context)));
    root.replaceChildren(...parts);
  }

  window.addEventListener('popstate', stop, { once: true });
  await paint();
}

// The same-time rule over every person (docs/REDESIGN.md 14.6, 15.1): the SAME pass that runs after every answer, with
// the widest scope. Shown first (POST same-time/plan, nothing changes), applied only as shown (POST same-time/apply
// with the plan's fingerprint; 409 same_time.stale when anything was stated since: plan again).
function sameTimePanel(context) {
  const path = (rest) => recordingPath(context.recording, `/admin/same-time${rest}`);
  const box = h('section', { class: 'same-time-panel', 'aria-label': t('sametime.admin.title') });
  const S = { plan: null, result: null, error: null, busy: false };
  const draw = () => {
    const parts = [h('h2', {}, t('sametime.admin.title')), h('p', { class: 'muted' }, t('sametime.admin.why'))];
    parts.push(h('div', { class: 'actions' },
      h('button', { type: 'button', class: 'button', disabled: S.busy, onclick: plan }, t('sametime.admin.plan')),
      S.plan ? h('button', { type: 'button', class: 'button primary', disabled: S.busy || !(S.plan.counts && S.plan.counts.cut), onclick: apply },
        t('sametime.admin.apply', { count: S.plan.counts.cut || 0 })) : null));
    if (S.busy) parts.push(h('p', { role: 'status' }, t('tools.thinking')));
    if (S.error) parts.push(h('p', { class: 'badge warn' }, t(S.error.code || 'sametime.admin.failed', S.error.values || {})));
    if (S.plan) {
      const c = S.plan.counts || {};
      parts.push(h('p', {}, t('sametime.admin.counts', { cut: c.cut || 0, held: c.held || 0, odd: c.odd || 0, seconds: S.plan.plan_s ?? '–' })));
      parts.push(h('ul', { class: 'reconcile-items' }, (S.plan.items || []).slice(0, 50).map((it) => h('li', {},
        h('strong', {}, t(`sametime.admin.status.${it.status}`, { identity: String(it.identity) })), ' ',
        h('span', { class: 'muted' }, t('sametime.admin.item', { pairs: it.pairs ?? 0, camera: (it.measurement || {}).camera ?? '–',
          links: (it.links || []).length, sides: (it.sides || []).map((s) => (s.tracklets || []).length).join(' / ') || '–' }))))));
    }
    if (S.result) {
      parts.push(h('p', { role: 'status' }, t('sametime.admin.applied', { withdrawn: (S.result.withdrawn || []).length,
        dets: (S.result.changed || {}).dets ?? 0, seconds: S.result.apply_s ?? '–' })));
    }
    box.replaceChildren(...parts);
  };
  async function plan() {
    S.busy = true; S.error = null; S.result = null; draw();
    try { S.plan = await api(path('/plan'), { method: 'POST', body: {}, quiet: true }); } catch (e) { S.error = { code: e.code || 'sametime.admin.failed', values: e.values || {} }; }
    S.busy = false; draw();
  }
  async function apply() {
    S.busy = true; S.error = null; draw();
    try { S.result = await api(path('/apply'), { method: 'POST', body: { fingerprint: S.plan.fingerprint }, quiet: true }); S.plan = null; } catch (e) { S.error = { code: e.code || 'sametime.admin.failed', values: e.values || {} }; }
    S.busy = false; draw();
  }
  draw();
  return box;
}

// ===================================================================================== a new calibration (imported)
// docs/REDESIGN.md 16, de2/recalibrate.py. The recording's calibration VERSION (data_management id, hash), the
// dataset's active version in data_management ("differs" when it is not the recording's: the recording never follows
// it by itself), the dataset's versions to switch to, "Show the plan" (computed on a copy in the background: nothing
// changes), then "Apply exactly this plan" with the plan's fingerprint (refused when anything was answered since).
// Undo = a recalibration back to the previous version. No file path is typed: versions come from data_management.
// API: GET /api/r/{dataset}/admin/recalibration -> {current: {calibration, imported, pipeline, last},
//        data_management: {dataset, active, active_differs, recording, versions[] | error}, locked, job}
//      POST .../recalibration/plan {version} -> {job};  POST .../recalibration/apply {fingerprint} -> {job}
const KINDS = ['seen_apart', 'two_poses', 'inconsistent', 'said_different', 'not_proposed', 'redundant', 'attach', 'kept_rule', 'same_time', 'two_looks'];
function kindText(kind) { return t(`recal.kind.${KINDS.includes(kind) ? kind : 'other'}`); }
function countsText(obj) {
  const parts = Object.entries(obj || {}).map(([k, n]) => `${kindText(k)} ${n}`);
  return parts.length ? parts.join(', ') : '–';
}
function stageText(stage) {
  const s = String(stage || 'queued');
  if (s.startsWith('baseline:')) return `${t('recal.stage.baseline')} · ${stageText(s.slice(9))}`;
  return s.startsWith('reconcile:') ? t(`reconcile.stage.${s.slice(10)}`) : t(`recal.stage.${s}`);
}
function shortSha(d) { return d && d.sha256 ? d.sha256.slice(0, 12) : '–'; }
function fileName(d) { return d && d.version ? d.version : (d && d.path ? d.path : '–'); }

async function renderRecalibration(root, context) {
  const path = (rest) => recordingPath(context.recording, `/admin/recalibration${rest}`);
  let timer = null;
  const stop = () => { if (timer) { clearTimeout(timer); timer = null; } };
  window.addEventListener('popstate', stop, { once: true });
  const input = h('select', { 'aria-label': t('recal.version_choose') });
  let error = null;

  async function send(rest, body) {
    error = null;
    try { await api(path(rest), { method: 'POST', body, quiet: true }); } catch (e) { error = { code: e.code || 'recalibration.failed', values: e.values || {} }; }
    await paint();
  }

  function planView(p) {
    const m = p.measures || {};
    const b = m.before || {};
    const a = m.after || {};
    const idn = p.identities || {};
    const links = p.links || {};
    const kinds = (obj) => Object.entries(obj || {}).map(([k, n]) => `${kindText(k.split(':').pop())} ${n}`).join(', ') || '–';
    const partView = (title, why, part) => {
      const people = Object.entries((part || {}).people || {});
      return [h('h3', {}, title), why ? h('p', { class: 'muted' }, why) : null,
        h('p', {}, part && part.count ? t('recal.cause.line', { count: part.count, kinds: kinds(part.by_kind) }) : t('recal.cause.none')),
        people.length ? h('details', {}, h('summary', {}, t('recal.cause.people', { count: people.length })),
          h('ul', { class: 'reconcile-items' }, people.map(([i, c]) => h('li', {}, t('recal.split_why', { identity: i, why: kinds(c) }))))) : null];
    };
    const c = p.cause || {};
    const cal = c.calibration || {};
    const out = [
      h('p', {}, t('recal.files', { old: fileName(p.old), old_sha: shortSha(p.old), new: fileName(p.new), new_sha: shortSha(p.new) })),
      ...partView(t('recal.cause.independent_title'), t('recal.cause.independent_why'), c.independent),
      h('h3', {}, t('recal.cause.calibration_title')),
      ...partView(t('recal.cause.new'), null, cal.new),
      ...partView(t('recal.cause.avoided'), null, cal.avoided),
      h('h3', {}, t('recal.cause.whole_title')),
      h('p', {}, t('recal.links', { removed: links.removed ?? 0, reasons: countsText(links.remove_by_reason), added: links.added ?? 0,
        rules: countsText(links.add_by_rule), same_time: links.same_time_withdrawn ?? 0, sup_add: links.supporting_add ?? 0, sup_remove: links.supporting_remove ?? 0 })),
      h('p', {}, t('recal.people', { splits: (idn.splits || []).length, merges: (idn.merges || []).length, dets: idn.dets_changing ?? 0,
        identities: idn.identities_changing ?? 0, alone: idn.newly_alone ?? 0 })),
    ];
    const why = Object.entries(idn.why || {});
    if (why.length) out.push(h('ul', { class: 'reconcile-items' }, why.slice(0, 30).map(([i, c]) =>
      h('li', {}, t('recal.split_why', { identity: i, why: Object.entries(c).map(([k, n]) => `${kindText(k.split(':').pop())} ${n}`).join(', ') })))));
    const opened = Object.entries((p.prompts || {}).opened || {});
    out.push(h('p', {}, opened.length ? t('recal.prompts', { count: opened.reduce((s, [, n]) => s + n, 0), kinds: opened.map(([k, n]) => `${k.split(':')[0]} ${n}`).join(', ') }) : t('recal.prompts_none')));
    out.push(h('p', {}, t('recal.measures', { before: b.positions ?? '–', after: a.positions ?? '–', share_before: b.people_share_median ?? '–',
      share_after: a.people_share_median ?? '–', jumps_before: b.jumps ?? '–', jumps_after: a.jumps ?? '–' })));
    const cams = Object.keys(b.reprojection || {});
    const cell = (r) => (r && r.median_px !== null && r.median_px !== undefined ? `${r.median_px} / ${r.p90_px}` : '–');
    out.push(h('h3', {}, t('recal.reproj_title')), h('table', { class: 'align-table' },
      h('thead', {}, h('tr', {}, ['camera', 'before', 'after'].map((k) => h('th', {}, t(`recal.col.${k}`))))),
      h('tbody', {}, cams.map((c) => h('tr', {}, h('td', {}, c), h('td', {}, cell(b.reprojection[c])), h('td', {}, cell((a.reprojection || {})[c])))))));
    const people = m.people || [];
    if (people.length) {
      out.push(h('details', {}, h('summary', {}, t('recal.person_title')), h('table', { class: 'align-table' },
        h('thead', {}, h('tr', {}, ['person', 'before', 'after'].map((k) => h('th', {}, t(`recal.col.${k}`))))),
        h('tbody', {}, people.map((r) => h('tr', {}, h('td', {}, r.label || String(r.identity)),
          h('td', {}, r.before ?? '–'), h('td', {}, r.after ?? '–')))))));
    }
    const ha = p.human_apart || {};
    out.push(h('p', { class: (ha.new || []).length ? 'badge warn' : '' }, (ha.new || []).length
      ? t('recal.human_apart', { count: ha.new.length, ids: ha.new.slice(0, 20).join(', ') }) : t('recal.human_apart_none')));
    out.push(h('p', { class: 'muted' }, t('recal.time', { seconds: (p.timings || {}).plan_s ?? '–' })));
    return out;
  }

  async function paint() {
    stop();
    const data = await api(path(''));
    const cur = data.current || {};
    const job = data.job;
    const parts = [h('h1', {}, t('recal.title')), h('p', {}, t('recal.why')), h('p', { class: 'muted' }, t('recal.how'))];
    if (cur.pipeline) {
      root.replaceChildren(...parts, h('p', {}, t('recal.pipeline')));
      return;
    }
    if (data.locked) parts.push(h('p', { class: 'badge warn' }, t('reconcile.locked', { by: data.locked.by || '', what: data.locked.what || '' })));
    parts.push(h('p', {}, t('recal.current', { file: fileName(cur.calibration), sha: shortSha(cur.calibration) })));
    const dm = data.data_management || {};
    const mine = cur.calibration || {};
    if (mine.match === 'content') parts.push(h('p', { class: 'muted' }, t('recal.matched_by_content', { file_sha: (mine.file_sha256 || '').slice(0, 12) })));
    if (!mine.version) parts.push(h('p', { class: 'badge warn' }, t('recal.unregistered')));
    if (dm.error) {
      parts.push(h('p', { class: 'badge warn' }, t('recal.dm_error', { error: t(dm.error) })));
    } else {
      parts.push(h('p', { class: dm.active_differs ? 'badge warn' : '' }, dm.active
        ? t(dm.active_differs ? 'recal.dm_active_differs' : 'recal.dm_active_same', { version: dm.active.version, sha: shortSha(dm.active) })
        : t('recal.dm_no_active')));
    }
    const versions = (dm.versions || []).filter((v) => !v.in_use);
    input.replaceChildren(...versions.map((v) => h('option', { value: v.version },
      `${v.version} (${(v.sha256 || '').slice(0, 12)})${v.active ? ` · ${t('recal.version_active')}` : ''}`)));
    if (cur.imported && cur.calibration && cur.imported.sha256 !== cur.calibration.sha256) {
      parts.push(h('p', { class: 'muted' }, t('recal.imported', { file: fileName(cur.imported), sha: shortSha(cur.imported) })));
    }
    const running = job && job.status === 'running';
    parts.push(h('div', { class: 'controls' },
      h('label', { class: 'field' }, h('span', {}, t('recal.version_choose')), input),
      h('button', { type: 'button', class: 'button', disabled: running || Boolean(data.locked) || !versions.length,
        onclick: () => send('/plan', { version: input.value }) }, t('recal.plan'))));
    if (error) parts.push(h('p', { class: 'badge warn' }, t(error.code, error.values)));
    if (job) {
      const p = job.progress || {};
      if (running) {
        parts.push(h('p', { role: 'status' }, t(`recal.running.${job.kind}`, { stage: stageText(p.stage), done: p.done, total: p.total })),
          h('progress', { max: String(p.total || 1), value: String(p.done || 0) }));
        timer = setTimeout(paint, 2000);
      } else if (job.status === 'failed') {
        const e = job.error || {};
        parts.push(h('p', { class: 'badge warn' }, t(e.code || 'recalibration.failed', e.values || { what: '' })));
      } else if (job.status === 'done' && job.kind === 'plan' && job.result) {
        parts.push(...planView(job.result), h('div', { class: 'actions' },
          h('button', { type: 'button', class: 'button primary', disabled: Boolean(data.locked),
            onclick: () => send('/apply', { fingerprint: job.result.fingerprint }) }, t('recal.apply'))));
      }
    }
    const last = cur.last;
    if (last) {
      parts.push(h('p', { role: 'status' }, t('recal.applied', { by: last.by, when: when(last.ts), old: fileName(last.old), new: fileName(last.new),
        exact: t(last.exact ? 'recal.exact' : 'recal.not_exact'), backup: last.backup || '–' })));
      parts.push(h('p', { class: 'muted' }, t('recal.undo', { file: fileName(last.old) })));
    }
    root.replaceChildren(...parts);
  }
  await paint();
}

// ===================================================================================================== the pipeline
const SECTIONS = ['pipeline', 'alignment', 'calibration', 'reconcile'];
// colours of the joints whose epipolar curves are drawn (shoulders, wrists, ankles; left / right)
const JOINT_COLOR = { 5: '#f59e0b', 6: '#fde047', 9: '#ef4444', 10: '#f472b6', 15: '#22d3ee', 16: '#3b82f6' };
const BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];

// Publish is a section of Admin with a page of its own (pages/publish.js, /r/<recording>/publish).
export function sectionNav(recording, current, available) {
  const href = (name) => `/r/${encodeURIComponent(recording)}/${name === 'publish' ? 'publish' : `admin?section=${name}`}`;
  return h('nav', { class: 'actions', 'aria-label': t('admin.sections') }, available.map((name) => h('a', {
    class: name === current ? 'button primary' : 'button', href: href(name),
    'aria-current': name === current ? 'page' : false,
  }, t(`admin.section.${name}`))));
}

// The Admin sections this recording has. A recording still in preparation has no state to publish.
export async function adminSections(context) {
  let status = null;
  try {
    status = await api(recordingPath(context.recording, '/admin/pipeline'), { quiet: true });
  } catch (_) { status = null; }
  // an imported recording (no pipeline): Reconcile and its Calibration (de2.recalibrate, docs 16)
  const available = status ? (status.ready ? SECTIONS.concat('publish') : SECTIONS.slice(0, 3)) : ['reconcile', 'recalibration', 'publish'];
  return { status, available };
}

export async function render(main, context) {
  if (context.user.role !== 'admin') {
    main.append(h('p', {}, t('auth.admin_only')));
    return;
  }
  const { status, available } = await adminSections(context);
  const own = available.filter((name) => name !== 'publish');
  const wanted = new URLSearchParams(location.search).get('section');
  const section = own.includes(wanted) ? wanted : (status && !status.ready ? 'pipeline' : (status ? own[own.length - 1] : 'reconcile'));
  if (available.length > 1) main.append(sectionNav(context.recording, section, available));
  if (section === 'reconcile') return renderReconcile(main, context);
  if (section === 'recalibration') {
    const box = h('div', { class: 'admin-page' });
    main.append(box);
    return renderRecalibration(box, context);
  }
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
      ...(st.ready && st.pending && st.pending.length ? [h('p', { class: 'badge warn' }, t('pipeline.ready_pending', { gen: st.in_use_generation ?? '–', stage: t(`pipeline.stage.${st.pending[0]}`) }))] : []),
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
// One calm page for a windowed alignment (data_management.alignment): per camera a small timeline of the offset (a
// step plot; file joins and dropouts marked; coloured by status), then the STRETCHES a person acts on (runs of equal
// offset; a camera alternating between two neighbouring integers near a half frame is one stretch). Flagged stretches
// come first; one button confirms the whole generation when nothing is flagged.
function minutes(s) { const v = Math.max(0, s); return `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, '0')}`; }
const STATUS_COLOR = ['#16a34a', '#d97706', '#dc2626', '#2563eb']; // solved, carried, unresolved, manual

// The offset of one camera over the recording: x = common time, y = offset (frames); joins / dropouts marked.
function offsetTimeline(cam, span, label) {
  const width = 880;
  const height = 74;
  const canvas = h('canvas', { width: String(width), height: String(height), role: 'img', 'aria-label': label });
  const g = canvas.getContext('2d');
  const values = cam.windows.map((w) => w[2]).filter((v) => v !== null && v !== undefined);
  if (!values.length) return canvas;
  const lo = Math.min(...values) - 1;
  const hi = Math.max(...values) + 1;
  const x = (t) => 36 + ((t - span[0]) / Math.max(1, span[1] - span[0])) * (width - 44);
  const y = (v) => height - 10 - ((v - lo) / Math.max(1, hi - lo)) * (height - 20);
  g.font = '11px sans-serif';
  g.fillStyle = '#94a3b8';
  for (let v = lo + 1; v <= hi - 1; v += 1) {
    g.fillText(String(v), 2, y(v) + 4);
    g.strokeStyle = 'rgba(148,163,184,0.25)';
    g.beginPath(); g.moveTo(34, y(v)); g.lineTo(width, y(v)); g.stroke();
  }
  for (const b of cam.breaks) { // b: [camera time, continuous, note]; drawn near its common time
    g.strokeStyle = b[1] ? '#64748b' : '#dc2626';
    g.setLineDash(b[1] ? [3, 3] : []);
    g.beginPath(); g.moveTo(x(b[0]), 0); g.lineTo(x(b[0]), height); g.stroke();
    g.setLineDash([]);
  }
  g.lineWidth = 3;
  for (const w of cam.windows) {
    if (w[2] === null || w[2] === undefined) {
      g.fillStyle = 'rgba(220,38,38,0.25)';
      g.fillRect(x(w[0]), 0, Math.max(1, x(w[1]) - x(w[0])), height);
      continue;
    }
    g.strokeStyle = STATUS_COLOR[w[3]];
    g.beginPath(); g.moveTo(x(w[0]), y(w[2])); g.lineTo(x(w[1]), y(w[2])); g.stroke();
  }
  return canvas;
}

function stretchText(s) {
  if (s.kind === 'unresolved') return t('alignment.stretch.unresolved');
  if (s.kind === 'alternating') return t('alignment.stretch.alternating', { a: s.offsets[0], b: s.offsets[1], position: s.position ?? '–' });
  return t('alignment.stretch.constant', { offset: s.offsets[0] });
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

function windowAround(box, size) {
  const w = box[2] - box[0];
  const hgt = box[3] - box[1];
  const side = Math.max(0.35 * w, 0.5 * (0.9 * hgt - w)); // the person large, a little room for the moving limbs
  return [Math.max(0, box[0] - side), Math.max(0, box[1] - 0.12 * hgt), Math.min(size[0], box[2] + side), Math.min(size[1], box[3] + 0.12 * hgt)];
}

async function renderAlignment(root, context) {
  const path = (rest) => recordingPath(context.recording, `/admin/alignment${rest}`);
  const view = { gen: null, open: undefined, center: {}, moment: {}, timer: null, note: '', shown: null };
  const stop = () => { if (view.timer) { clearTimeout(view.timer); view.timer = null; } };
  window.addEventListener('popstate', stop, { once: true });
  const withNote = (shown) => ({ ...(shown || {}), ...(view.note ? { note: view.note } : {}) });

  async function act(rest, body) {
    await api(path(rest), { method: 'POST', body });
    await paint();
  }

  async function checkPanel(data, s) {
    const key = s.key;
    const center = view.center[key] ?? 0;
    const box = h('div', { class: 'statement' }, h('p', { class: 'muted' }, t('alignment.check_loading')));
    const query = new URLSearchParams({ gen: String(data.generation.gen), stretch: key, center: String(center) });
    api(`${path('/check')}?${query}`).then((check) => {
      const parts = [h('h3', {}, t('alignment.check_title'))];
      const how = parts.length; // the explanation of the lines goes here when the moment shown has lines
      const centers = [[0, t('alignment.center.proposed')]];
      if (check.stored_shift) centers.push([check.stored_shift, t('alignment.center.stored', { shift: check.stored_shift })]);
      const input = h('input', { type: 'number', class: 'narrow', step: '1', value: String(center), 'aria-label': t('alignment.center.label') });
      parts.push(h('div', { class: 'controls' },
        centers.map(([value, label]) => h('button', { type: 'button', class: value === center ? 'button small primary' : 'button small', onclick: () => { view.center[key] = value; paint(); } }, label)),
        h('label', { class: 'field inline' }, h('span', {}, t('alignment.center.label')), input),
        h('button', { type: 'button', class: 'button small', onclick: () => { view.center[key] = Math.round(Number(input.value) || 0); paint(); } }, t('alignment.center.show'))));
      if (!check.moments.length) parts.push(h('p', { class: 'badge warn' }, t(`alignment.check_none.${check.reason || 'no_moment'}`)));
      const m = check.moments[view.moment[key] ?? 0];
      if (check.moments.length > 1) {
        parts.push(h('div', { class: 'actions' }, check.moments.map((mm, i) => h('button', {
          type: 'button', class: i === (view.moment[key] ?? 0) ? 'button small primary' : 'button small',
          onclick: () => { view.moment[key] = i; paint(); },
        }, t('alignment.moment', { n: i + 1, time: clock(mm.instant), camera: mm.reference.camera })))));
      }
      if (m) {
        // A moment's kind (alignment._find_moments): fast, slow (the same picture, weaker evidence) or plain (no
        // person matched in two cameras: the whole frames, no curves).
        const plain = m.kind === 'plain';
        const size = check.sizes[check.camera];
        const win = plain ? [0, 0, size[0], size[1]] : windowAround(m.box, size);
        const ref = m.reference;
        const rsize = check.sizes[ref.camera];
        if (!plain) parts.splice(how, 0, h('p', {}, t('alignment.check_how')));
        if (m.kind === 'slow' || plain) parts.push(h('p', { class: 'badge warn' }, t(`alignment.check_kind.${m.kind}`)));
        parts.push(h('p', {}, plain ? t('alignment.moment_plain', { time: clock(m.instant), camera: check.camera, reference: ref.camera })
          : t('alignment.moment_text', { time: clock(m.instant), camera: check.camera, reference: ref.camera, speed: m.speed })));
        const tiles = [h('figure', { class: 'crop-cell' }, frameCanvas(context, ref.camera, ref.frame, rsize, plain ? [0, 0, rsize[0], rsize[1]] : windowAround(ref.box, rsize),
          (g, sc, x0, y0) => { drawPose(g, ref.kp, '#ffffff', sc, x0, y0, 3); (ref.detections || []).forEach((d) => drawPose(g, d.kp, '#ffffff', sc, x0, y0, 1)); },
          t('alignment.reference', { camera: ref.camera }), plain ? 480 : 220),
        h('figcaption', { class: 'muted small-text' }, t('alignment.reference', { camera: ref.camera })))];
        for (const f of m.frames) {
          tiles.push(h('figure', { class: 'crop-cell' }, frameCanvas(context, check.camera, f.frame, size, win, (g, sc, x0, y0) => {
            for (const [j, curve] of Object.entries(m.curves)) {
              g.strokeStyle = JOINT_COLOR[j];
              g.lineWidth = 2;
              g.setLineDash([6, 4]);
              g.beginPath();
              curve.forEach((q, i) => (i ? g.lineTo((q[0] - x0) * sc, (q[1] - y0) * sc) : g.moveTo((q[0] - x0) * sc, (q[1] - y0) * sc)));
              g.stroke();
              g.setLineDash([]);
            }
            f.detections.forEach((d, i) => { if (i !== f.person) drawPose(g, d.kp, plain ? '#ffffff' : 'rgba(255,255,255,0.35)', sc, x0, y0, 1); });
            if (f.person !== null && f.person !== undefined) drawPose(g, f.detections[f.person].kp, '#ffffff', sc, x0, y0, 2);
          }, t('alignment.shift_label', { shift: f.shift }), plain ? 480 : 340),
          h('figcaption', { class: f.shift === 0 ? 'small-text' : 'muted small-text' }, f.shift === 0 ? t('alignment.shift_zero') : t('alignment.shift_label', { shift: f.shift > 0 ? `+${f.shift}` : f.shift }))));
        }
        parts.push(h('div', { class: 'crops' }, tiles), h('p', { class: 'muted small-text' }, t(plain ? 'alignment.legend_plain' : 'alignment.legend')));
        view.shown = { moment: m.instant, reference: ref.camera, shifts: check.shifts, center, kind: m.kind || 'fast', page: 'alignment-check' };
      }
      box.replaceChildren(...parts);
    }).catch(() => box.replaceChildren(h('p', { class: 'badge warn' }, t('alignment.check_failed'))));
    return box;
  }

  async function stretchCard(data, s, open) {
    const gen = data.generation.gen;
    const st = s.state || {};
    const confirmed = st.state === 'confirmed';
    const editable = data.generation.state !== 'superseded';
    const offset = h('input', { type: 'number', class: 'narrow', step: '1', value: String(s.offsets[0] ?? 0), 'aria-label': t('alignment.correct_label') });
    const reason = h('input', { type: 'text', 'aria-label': t('alignment.reject_reason'), placeholder: t('alignment.reject_reason') });
    const shown = () => withNote(view.open === s.key && view.shown ? view.shown : { page: 'alignment-list' });
    const counts = { solved: 0, carried: 0, unresolved: 0, manual: 0, ...s.windows };
    const card = h('div', { class: 'statement' },
      h('p', {}, h('strong', {}, `${s.camera} · ${minutes(s.start)}–${minutes(s.end)}`), ' · ', stretchText(s),
        s.stored_shift ? h('span', { class: 'badge warn' }, t('alignment.stored_differs', { shift: s.stored_shift > 0 ? `+${s.stored_shift}` : s.stored_shift })) : null),
      h('p', { class: 'muted small-text' }, t('alignment.counts', { windows: s.last_window - s.first_window + 1, solved: counts.solved, carried: counts.carried, unresolved: counts.unresolved, manual: counts.manual }),
        s.step ? ` · ${t('alignment.step', { step: s.step > 0 ? `+${s.step}` : s.step })}` : ''),
      s.vs_solver !== null && s.vs_solver !== undefined ? h('p', {}, h('span', { class: s.vs_solver > 0 ? 'badge warn' : 'badge' },
        t(s.vs_solver > 0 ? 'alignment.vs_solver_worse' : 'alignment.vs_solver_better', { px: Math.abs(s.vs_solver).toFixed(2) }))) : null,
      s.flags.length ? h('p', {}, h('span', { class: 'badge warn' }, s.flags.map((f) => t(`alignment.flag.${f}`)).join(' · '))) : null,
      h('p', {}, confirmed ? h('span', { class: 'badge' }, t('alignment.confirmed_by', { by: st.by, when: when(st.at) }))
        : h('span', { class: st.state === 'rejected' ? 'badge warn' : 'badge' }, t(`alignment.seg_state.${st.state || 'proposed'}`))),
      h('div', { class: 'actions' },
        h('button', { type: 'button', class: 'button small', onclick: () => { view.open = view.open === s.key ? null : s.key; view.shown = null; paint(); } },
          open ? t('alignment.hide_check') : t('alignment.show_check')),
        editable && !confirmed && st.state !== 'rejected' ? h('button', { type: 'button', class: 'button small primary', onclick: () => act('/confirm', { gen, stretches: [s.key], shown: shown() }) }, t('alignment.confirm')) : null,
        editable ? h('label', { class: 'field inline' }, h('span', { class: 'small-text' }, t('alignment.correct_label')), offset) : null,
        editable ? h('button', { type: 'button', class: 'button small', onclick: async () => {
          await api(path('/correct'), { method: 'POST', body: { gen, stretch: s.key, offset_frames: Math.round(Number(offset.value)), shown: shown() } });
          await paint();
        } }, t('alignment.correct')) : null,
        editable && !confirmed ? reason : null,
        editable && !confirmed ? h('button', { type: 'button', class: 'button small', onclick: () => act('/reject', { gen, stretch: s.key, reason: reason.value, shown: shown() }) }, t('alignment.reject')) : null));
    return open ? [card, await checkPanel(data, s)] : [card];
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
    if (data.in_use) parts.push(h('p', { class: 'muted' }, t('alignment.in_use', { gen: data.in_use })));
    const option = (x) => t('alignment.generation_option', { gen: x.gen, state: t(`alignment.gen_state.${x.state}`), by: t(`alignment.made_by.${x.made_by}`) });
    if (!data.generation) {
      root.replaceChildren(...parts, h('p', {}, t('alignment.none')));
      return;
    }
    const g = data.generation;
    const select = h('select', { 'aria-label': t('alignment.generation_label') }, data.generations.map((x) => h('option', { value: String(x.gen), selected: x.gen === g.gen }, option(x))));
    select.addEventListener('change', () => { view.gen = Number(select.value); view.open = undefined; paint(); });
    parts.push(h('div', { class: 'controls' }, h('label', { class: 'field inline' }, h('span', {}, t('alignment.generation_label')), select),
      h('span', { class: g.state === 'confirmed' ? 'badge' : 'badge warn' }, t(`alignment.gen_state.${g.state}`))));
    if (g.state === 'superseded') parts.push(h('p', { class: 'badge warn' }, t('alignment.superseded_by', { gen: g.superseded_by })));
    parts.push(h('p', { class: 'muted' }, t(data.auto_confirm ? 'alignment.auto_on' : 'alignment.auto_off')));
    const note = h('input', { type: 'text', value: view.note, 'aria-label': t('alignment.note'), placeholder: t('alignment.note') });
    note.addEventListener('input', () => { view.note = note.value.slice(0, 500); });
    parts.push(h('label', { class: 'field' }, h('span', {}, t('alignment.note')), note));
    const byKey = {};
    for (const cam of data.cameras) for (const s of cam.stretches) byKey[s.key] = s;
    if (view.open === undefined) view.open = data.attention[0] || null; // the first flagged stretch, already open
    const waiting = Object.values(byKey).filter((s) => (s.state || {}).state !== 'confirmed');
    if (g.state !== 'superseded' && waiting.length) {
      parts.push(h('div', { class: 'actions' },
        h('button', { type: 'button', class: 'button primary', disabled: !waiting.some((s) => !s.flags.length), onclick: () => act('/confirm', { gen: g.gen, stretches: null, shown: withNote({ page: 'alignment-all' }) }) },
          data.flagged ? t('alignment.confirm_unflagged') : t('alignment.confirm_all')),
        h('span', { class: 'muted' }, data.flagged ? t('alignment.flagged', { count: data.flagged }) : t('alignment.nothing_flagged'))));
    }
    const span = [Math.min(...data.cameras.flatMap((c) => c.windows.map((w) => w[0])).filter(Number.isFinite)),
      Math.max(...data.cameras.flatMap((c) => c.windows.map((w) => w[1])).filter(Number.isFinite))];
    if (data.attention.length) {
      parts.push(h('h2', {}, t('alignment.attention')));
      for (const key of data.attention) parts.push(...await stretchCard(data, byKey[key], view.open === key));
    }
    for (const cam of data.cameras) {
      const sm = cam.summary || {};
      parts.push(h('h2', {}, cam.camera, h('span', { class: 'muted small-text' }, ` ${t('alignment.shares', {
        solved: Math.round((sm.solved || 0) * 100), carried: Math.round((sm.carried || 0) * 100), unresolved: Math.round((sm.unresolved || 0) * 100) })}`)));
      parts.push(offsetTimeline(cam, span, t('alignment.timeline_label', { camera: cam.camera })));
      const rows = cam.stretches.filter((s) => !data.attention.includes(s.key));
      for (const s of rows) parts.push(...await stretchCard(data, s, view.open === s.key));
    }
    parts.push(h('p', { class: 'muted small-text' }, t('alignment.timeline_legend')));
    if (g.state === 'confirmed') parts.push(h('p', {}, t('alignment.go_on')), h('a', { class: 'button', href: `/r/${encodeURIComponent(context.recording)}/admin?section=pipeline` }, t('admin.section.pipeline')));
    if (data.statements.length) {
      parts.push(h('h2', {}, t('alignment.statements')), h('ul', { class: 'plain' }, data.statements.slice().reverse().map((s) => h('li', {},
        t(`alignment.said.${s.action}`, { by: s.by, when: when(s.ts), stretch: s.stretch ?? '', gen: s.gen, offset: s.offset_frames ?? '–', next: s.new_gen ?? '' }),
        (s.shown || {}).note ? h('span', { class: 'muted' }, ` — ${s.shown.note}`) : null))));
    }
    root.replaceChildren(...parts);
  }
  await paint();
}

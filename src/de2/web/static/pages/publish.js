// Publish (admin; docs/REDESIGN.md 17): build a draft, mark every person of interest or not, look at the draft and
// its differences, then confirm by typing the version - the four sets are made in data_management. No undo: a
// correction is a newer version.
// API (api_publish.py): GET publish -> {blocked_by, drafts, job, publishing, real_store_cleared}
//   GET publish/identities?sort=&offset= -> {rows, total, tail, floor, of_interest, thresholds}
//   GET publish/identities/tail?offset= -> {rows, total};  GET publish/identities/thumbs?identity= -> {dets}
//   POST publish/interest {seen, of_interest};  POST publish/draft;  POST publish/cancel
//   GET publish/preconditions?tag=&calibration= -> {blocked, acknowledge, calibration, sets, order, supersedes}
//   GET publish/compare?tag= -> {reference, previous};  POST publish/confirm {tag, typed, acknowledged, calibration}
import { api, h, recordingPath } from '../api.js';
import { language, t } from '../i18n.js';
import { kbd, setContext, thumbImg } from '../tools/kit.js';
import { layer } from '../tools/keys.js';
import { adminSections, sectionNav } from './admin.js';

const POLL_MS = 3000;

function when(ts) {
  const date = new Date(ts);
  return Number.isNaN(date.getTime()) ? ts : new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(date);
}
const pct = (x) => `${Math.round((x || 0) * 1000) / 10}%`;
const num = (x) => new Intl.NumberFormat(language()).format(x ?? 0);
const mmss = (s) => (s === null || s === undefined ? '–' : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`);

// a floor heatmap on the extent shared by every row (comparable between people): the long side of the floor runs
// across (the same for every row), at least 2 px per 25 cm cell; grey = where anyone on this page was measured, so a
// person's area is seen in the room; red = this person, darker where they were more often
const FLOOR_LONG_PX = 200;
function floorMap(cells, ext, footprint) {
  if (!cells || !ext) return h('canvas', { class: 'heat floor', width: 2, height: 2 });
  const across = ext.nx >= ext.ny; // floor x across when it is the long side, else floor y across
  const cols = across ? ext.nx : ext.ny;
  const rows = across ? ext.ny : ext.nx;
  const s = Math.max(2, Math.floor(FLOOR_LONG_PX / cols));
  const c = h('canvas', { class: 'heat floor', width: cols * s, height: rows * s, title: t('publish.people.floor') });
  const g = c.getContext('2d');
  const at = (x, y) => (across ? [x * s, (ext.ny - 1 - y) * s] : [y * s, x * s]);
  g.fillStyle = 'rgba(128,128,128,0.12)';
  g.fillRect(0, 0, cols * s, rows * s);
  g.fillStyle = 'rgba(128,128,128,0.35)';
  for (const key of footprint || []) { const [x, y] = key.split(',').map(Number); const [px, py] = at(x, y); g.fillRect(px, py, s, s); }
  const max = Math.max(...cells.map((x) => x[2]));
  for (const [x, y, n] of cells) {
    g.fillStyle = `rgba(220,50,20,${0.45 + 0.55 * Math.log1p(n) / Math.log1p(max)})`;
    const [px, py] = at(x, y);
    g.fillRect(px - 1, py - 1, s + 2, s + 2); // a little larger than the cell: a few instants stay visible
  }
  return c;
}

// an image-plane heatmap over a dim frame of the person's main camera (a person never measured in 3D)
function imageMap(recording, image) {
  const W = 160;
  if (!image) return h('span', { class: 'heat none muted' }, '–');
  const H = Math.round(W * image.height / image.width);
  const box = h('div', { class: 'heat image', title: t('publish.people.image', { camera: image.camera }) });
  box.style.width = `${W}px`; // (CSSOM: the page's CSP refuses style attributes)
  box.style.height = `${H}px`;
  const img = h('img', { alt: '', class: 'dim', width: W, height: H, 'data-src': `${recordingPath(recording, '/frame')}?cam=${encodeURIComponent(image.camera)}&frame=${image.frame}&w=320` });
  const c = h('canvas', { width: W, height: H });
  const g = c.getContext('2d');
  const [bx, by] = image.bins;
  const max = Math.max(1, ...image.cells.map((x) => x[2]));
  for (const [x, y, n] of image.cells) {
    g.fillStyle = `rgba(255,80,40,${0.2 + 0.8 * Math.log1p(n) / Math.log1p(max)})`;
    g.fillRect(x * W / bx, y * H / by, W / bx + 0.5, H / by + 0.5);
  }
  box.append(img, c);
  return box;
}

// a refusal's values as words: lists joined, the stale draft's reasons translated
function said(b) {
  const v = { ...(b.values || {}) };
  if (Array.isArray(v.what)) v.what = v.what.map((w) => t(`publish.stale.${w}`)).join(', ');
  for (const k of Object.keys(v)) if (Array.isArray(v[k])) v[k] = v[k].join(', ');
  return t(b.code, v);
}

function whyText(row) {
  return t(row.why.code, row.why.values);
}

export async function render(main, context) {
  setContext({ recording: context.recording, admin: true, user: context.user, prompt: null });
  // Publish is a section of Admin: the same section buttons as on the Admin page
  const { available } = await adminSections(context);
  if (available.includes('publish')) main.append(sectionNav(context.recording, 'publish', available));
  const root = h('div', { class: 'publish-page' });
  main.append(root);
  const ui = { sort: 'interest', offset: 0, tail: false, tailOffset: 0, tag: null, acks: new Set(), calibration: null, focus: null, compare: null };
  let timer = null;
  const lazy = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      lazy.unobserve(e.target);
      e.target.dispatchEvent(new Event('visible'));
    }
  }, { rootMargin: '200px' });

  const top = h('section', {});
  const people = h('section', { class: 'people-list' });
  const confirmBox = h('section', { class: 'confirm' });
  root.append(h('h1', {}, t('publish.title')), h('p', {}, t('publish.intro')), h('p', { class: 'warn' }, t('publish.no_undo')), top, people, confirmBox);

  async function setInterest(row, value) {
    const dets = row.seen && row.seen.length ? row.seen : null;
    if (!dets) { await loadThumbs(row); }
    try {
      await api(recordingPath(context.recording, '/publish/interest'), { method: 'POST', body: { seen: row.seen, of_interest: value } });
    } catch (_) { return; }
    await paintPeople();
    paintConfirm();
  }

  async function loadThumbs(row, strip = null) {
    if (!row.seen) {
      try {
        row.seen = (await api(recordingPath(context.recording, `/publish/identities/thumbs?identity=${row.identity}`), { quiet: true })).dets;
      } catch (_) { row.seen = []; }
    }
    if (strip) strip.replaceChildren(...row.seen.map((d) => thumbImg(d, 'publish-thumb')));
  }

  function personRow(row, floor, footprint = null) {
    const strip = h('div', { class: 'thumbs' });
    const heat = row.floor ? floorMap(row.floor, floor, footprint) : imageMap(context.recording, row.image);
    const toggle = h('input', { type: 'checkbox', checked: row.of_interest, 'aria-label': t(ui.scope === 'of_interest_only' ? 'publish.people.export_this' : 'publish.people.toggle'), onchange: () => setInterest(row, toggle.checked) });
    const source = row.source === 'human'
      ? t('publish.people.set_by', { name: row.statement.author, when: when(row.statement.ts) })
      : t('publish.people.suggested');
    const status = row.status ? t(`publish.people.status.${row.status.status}`) + (row.status.pending ? ' …' : '') : '';
    const el = h('div', { class: `person-row ${row.of_interest ? 'interest' : ''}`, tabindex: '0', 'data-identity': String(row.identity),
      onfocus: () => { ui.focus = row; }, onmouseenter: () => { ui.focus = row; } },
    h('label', { class: 'toggle' }, toggle, ' ', t(ui.scope === 'of_interest_only' ? 'publish.people.export_this' : 'publish.people.of_interest'), ' ', kbd('I'), ' / ', kbd('N')),
    h('div', { class: 'who' },
      h('strong', {}, row.label || t('identity.person', { n: row.identity })),
      h('div', { class: 'small-text' }, whyText(row)),
      h('div', { class: 'muted small-text' }, source),
      row.statement && row.statement.disagree ? h('div', { class: 'warn small-text' }, t('publish.people.disagree')) : null),
    strip, heat,
    h('div', { class: 'pfacts small-text' },
      h('div', {}, t('publish.people.span', { from: mmss(row.from_s), to: mmss(row.to_s) })),
      h('div', {}, t('publish.people.cameras', { count: row.cameras.length })),
      h('div', {}, t('publish.people.detections', { count: num(row.n), clear: num(row.n_clear) })),
      h('div', {}, t('publish.people.share_3d', { share: pct(row.share_3d) })),
      h('div', {}, status)));
    el.addEventListener('visible', () => {
      loadThumbs(row, strip);
      const img = el.querySelector('img.dim[data-src]');
      if (img) img.src = img.dataset.src;
    });
    lazy.observe(el);
    return el;
  }

  layer({ scope: 'page', el: root, keys: [
    { keys: ['I'], label: 'publish.people.key_i', run: () => { if (!ui.focus) return false; setInterest(ui.focus, true); return true; } },
    { keys: ['N'], label: 'publish.people.key_n', run: () => { if (!ui.focus) return false; setInterest(ui.focus, false); return true; } },
  ] });

  async function paintPeople() {
    let list;
    try {
      list = await api(recordingPath(context.recording, `/publish/identities?sort=${ui.sort}&offset=${ui.offset}`));
    } catch (_) { return; }
    ui.scope = list.scope;
    const sorter = h('select', { 'aria-label': t('publish.people.sort'), onchange: () => { ui.sort = sorter.value; ui.offset = 0; paintPeople(); } },
      ['interest', 'detections', 'span', 'share_3d', 'status'].map((s) => h('option', { value: s, selected: s === ui.sort }, t(`publish.people.sort.${s}`))));
    const footprint = new Set(list.rows.flatMap((r) => (r.floor || []).map(([x, y]) => `${x},${y}`)));
    const rows = list.rows.map((r) => personRow(r, list.floor, footprint));
    const pager = list.total > list.limit ? h('div', { class: 'pager' },
      h('button', { type: 'button', class: 'button', disabled: ui.offset === 0, onclick: () => { ui.offset = Math.max(0, ui.offset - list.limit); paintPeople(); } }, t('log.newer')),
      h('span', {}, t('log.range', { from: ui.offset + 1, to: Math.min(list.total, ui.offset + list.limit), count: list.total })),
      h('button', { type: 'button', class: 'button', disabled: ui.offset + list.limit >= list.total, onclick: () => { ui.offset += list.limit; paintPeople(); } }, t('log.older'))) : null;
    const tail = h('details', { class: 'tail', open: ui.tail, ontoggle: () => { ui.tail = tail.open; if (tail.open) paintTail(tailBody); } },
      h('summary', {}, t(list.scope === 'of_interest_only' ? 'publish.people.tail_scoped' : 'publish.people.tail', { count: num(list.tail.identities), clear: num(list.tail.clear) })));
    const tailBody = h('div', {});
    tail.append(tailBody);
    if (ui.tail) paintTail(tailBody);
    people.replaceChildren(...[
      h('h2', {}, t('publish.people.title')),
      h('p', { class: list.scope === 'of_interest_only' ? 'warn' : 'muted' }, t(list.scope === 'of_interest_only' ? 'publish.people.intro_scoped' : 'publish.people.intro', { count: list.of_interest, total: list.total + list.tail.identities, ...list.thresholds })),
      h('label', {}, t('publish.people.sort'), ' ', sorter),
      ...rows, pager, list.tail.identities ? tail : null,
    ].filter(Boolean));
  }

  async function paintTail(body) {
    let list;
    try {
      list = await api(recordingPath(context.recording, `/publish/identities/tail?offset=${ui.tailOffset}`));
    } catch (_) { return; }
    body.replaceChildren(...list.rows.map((r) => personRow(r, null)),
      h('div', { class: 'pager' },
        h('button', { type: 'button', class: 'button', disabled: ui.tailOffset === 0, onclick: () => { ui.tailOffset = Math.max(0, ui.tailOffset - list.limit); paintTail(body); } }, t('log.newer')),
        h('span', {}, t('log.range', { from: ui.tailOffset + 1, to: Math.min(list.total, ui.tailOffset + list.limit), count: list.total })),
        h('button', { type: 'button', class: 'button', disabled: ui.tailOffset + list.limit >= list.total, onclick: () => { ui.tailOffset += list.limit; paintTail(body); } }, t('log.older'))));
  }

  let state = null;
  async function paintTop() {
    state = await api(recordingPath(context.recording, '/publish'));
    const job = state.job || {};
    const gate = state.blocked_by.length
      ? h('ul', { class: 'gate' }, state.blocked_by.map((b) => h('li', {}, said(b))))
      : h('p', {}, t('publish.gate_none'));
    const build = h('button', { type: 'button', class: 'button primary', disabled: job.running, onclick: async () => {
      try { await api(recordingPath(context.recording, '/publish/draft'), { method: 'POST' }); } catch (_) { return; }
      paintTop();
    } }, t('publish.build'));
    const cancel = job.running ? h('button', { type: 'button', class: 'button', onclick: async () => {
      try { await api(recordingPath(context.recording, '/publish/cancel'), { method: 'POST' }); } catch (_) { return; }
      paintTop();
    } }, t('publish.cancel')) : null;
    const stage = job.stage ? h('p', { role: 'status' }, t('publish.progress', {
      stage: t(`publish.stage.${job.stage}`) + (job.stage === 'cameras' && job.total ? ` ${job.done + 1}/${job.total}` : ''),
      seconds: job.seconds ?? 0 })) : null;
    const jobError = job.stage === 'failed' && job.error === 'publish.nobody_of_interest' ? h('p', { class: 'error' }, t(job.error)) : null;
    const pub = state.publishing || {};
    const pubLine = pub.stage ? h('p', { role: 'status', class: pub.error ? 'error' : '' },
      pub.error ? said(pub.error) : t('publish.publishing', { tag: pub.tag, stage: t(`publish.pstage.${pub.stage}`) })) : null;
    top.replaceChildren(...[
      h('h2', {}, t('publish.gate')), gate,
      h('h2', {}, t('publish.drafts')),
      h('div', { class: 'actions' }, build, cancel), stage, jobError, pubLine,
      state.drafts.length ? null : h('p', { class: 'muted' }, t('publish.drafts_none')),
    ].filter(Boolean));
    if (!ui.tag && state.drafts.length) ui.tag = state.drafts[0].tag;
    clearTimeout(timer);
    if ((job.running || pub.running) && root.isConnected) timer = setTimeout(async () => { await paintTop(); paintConfirm(); }, POLL_MS);
  }

  async function paintConfirm() {
    if (!state || !state.drafts.length || !ui.tag) { confirmBox.replaceChildren(); return; }
    const d = state.drafts.find((x) => x.tag === ui.tag) || state.drafts[0];
    let pre;
    try {
      pre = await api(recordingPath(context.recording, `/publish/preconditions?tag=${encodeURIComponent(d.tag)}${ui.calibration ? '&calibration=recording' : ''}`), { quiet: true });
    } catch (e) { confirmBox.replaceChildren(h('p', { class: 'error' }, t(e.code || 'error.internal', e.values || {}))); return; }
    const picker = state.drafts.length > 1 ? h('select', { onchange: () => { ui.tag = picker.value; ui.acks.clear(); paintConfirm(); } },
      state.drafts.map((x) => h('option', { value: x.tag, selected: x.tag === d.tag }, `${x.tag} · ${when(x.produced_at)}`))) : null;
    const ids = d.identities || {};
    const summary = h('ul', { class: 'draft-summary' },
      h('li', {}, t('publish.summary.detections', { count: num(d.detections), share: pct(d.share_in_3d), human: num(d.human_reviewed) })),
      h('li', {}, t('publish.summary.tracks', { tracks: num(d.tracks), positions: num(d.positions), interpolated: num(d.interpolated), share: pct(d.share_interpolated) })),
      h('li', {}, t('publish.summary.identities', { count: num(ids.identities), interest: num(ids.of_interest), with3d: num(ids.with_3d_track) })),
      h('li', { class: d.check && d.check.ok ? 'ok' : 'error' }, d.check ? (d.check.ok ? t('publish.check_ok') : t('publish.check_failed', { errors: d.check.error_count ?? 1 })) : t('publish.check_none')),
      h('li', {}, t('publish.summary.calibration', { version: (d.calibration || {}).version || '–', file: (d.calibration || {}).file || '–', sha: ((d.calibration || {}).sha256 || '').slice(0, 12) })),
      d.published ? h('li', { class: 'ok' }, t('publish.summary.published', { by: d.published.by, when: when(d.published.at), status: d.published.status })) : null);
    const sets = h('ol', { class: 'set-names' }, pre.order.map((k) => h('li', {}, h('code', {}, pre.sets[k]))));
    const blocks = pre.blocked.length ? h('ul', { class: 'gate' }, pre.blocked.map((b) => h('li', {}, said(b)))) : null;
    const cal = pre.calibration || {};
    const calBox = cal.differs ? h('div', { class: 'calibration-choice' },
      h('p', {}, t('publish.calibration.differs', { recording: (cal.recording || {}).version || '–', active: (cal.active || {}).version || t('publish.calibration.none') })),
      h('label', {}, h('input', { type: 'checkbox', checked: ui.calibration === 'recording', onchange: (e) => { ui.calibration = e.target.checked ? 'recording' : null; paintConfirm(); } }),
        ' ', t('publish.calibration.use_recording', { version: (cal.recording || {}).version || '–' }))) : null;
    const acks = pre.acknowledge.length ? h('div', { class: 'acks' },
      h('p', {}, t('publish.ack.intro', { count: pre.acknowledge.length })),
      pre.acknowledge.map((e) => h('label', { class: 'ack' }, h('input', { type: 'checkbox', checked: ui.acks.has(e.identity), onchange: (ev) => { if (ev.target.checked) ui.acks.add(e.identity); else ui.acks.delete(e.identity); refresh(); } }),
        ' ', t('publish.ack.person', { name: e.label || t('identity.person', { n: e.identity }), clear: num(e.n_clear) })))) : null;
    const typed = h('input', { type: 'text', autocomplete: 'off', spellcheck: 'false', placeholder: d.tag, 'aria-label': t('publish.confirm.type', { tag: d.tag }), oninput: () => refresh() });
    const go = h('button', { type: 'button', class: 'button danger', disabled: true, onclick: async () => {
      go.disabled = true;
      try {
        await api(recordingPath(context.recording, '/publish/confirm'), { method: 'POST', body: { tag: d.tag, typed: typed.value, acknowledged: [...ui.acks], calibration: ui.calibration } });
      } catch (_) { refresh(); return; }
      await paintTop();
      paintConfirm();
    } }, t('publish.confirm.go', { count: pre.order.length }));
    function refresh() {
      const acked = pre.acknowledge.every((e) => ui.acks.has(e.identity));
      go.disabled = !(typed.value.trim() === d.tag && !pre.blocked.length && acked && !(state.publishing || {}).running && !d.published);
    }
    const cmpBox = h('div', { class: 'compare' });
    const cmpButton = h('button', { type: 'button', class: 'button', onclick: async () => {
      cmpBox.replaceChildren(h('p', { role: 'status' }, t('publish.compare.running')));
      try { ui.compare = await api(recordingPath(context.recording, `/publish/compare?tag=${encodeURIComponent(d.tag)}`)); } catch (_) { cmpBox.replaceChildren(); return; }
      cmpBox.replaceChildren(...compareView(ui.compare));
    } }, t('publish.compare.show'));
    confirmBox.replaceChildren(...[
      h('h2', {}, t('publish.confirm.title')), picker,
      scopeLine(pre.scope), summary,
      h('h3', {}, t('publish.confirm.sets')), sets,
      pre.supersedes.length ? h('p', { class: 'muted small-text' }, t('publish.confirm.supersedes', { sets: pre.supersedes.join(', ') })) : null,
      blocks, calBox, acks,
      h('h3', {}, t('publish.compare.title')), cmpButton, cmpBox,
      h('p', { class: 'warn' }, t('publish.no_undo')),
      h('label', { class: 'type-to-confirm' }, t('publish.confirm.type', { tag: d.tag }), ' ', typed), go,
    ].filter(Boolean));
    refresh();
  }

  // the scope, impossible to miss: who is exported and who is left out
  function scopeLine(s) {
    if (!s || s.kind !== 'of_interest_only') return h('p', { class: 'muted' }, t('publish.scope.all'));
    const total = (s.exported.identities || 0) + (s.left_out.identities || 0);
    return h('div', { class: 'warn scope-line' },
      h('strong', {}, t('publish.scope.line', { exported: num(s.exported.identities), total: num(total), left: num(s.left_out.identities), dets: num(s.left_out.detections) })),
      h('div', { class: 'small-text' }, t('publish.scope.consumer')),
      s.differs_from_previous && s.previous ? h('div', { class: 'small-text' }, t('publish.scope.differs', { tag: s.previous.tag, kind: t(`publish.scope.kind.${s.previous.kind}`) })) : null);
  }

  function compareView(c) {
    const out = [];
    if (c.reference) {
      const r = c.reference;
      out.push(h('h4', {}, t('publish.compare.reference', { name: r.name })),
        h('p', {}, t('publish.compare.detections', { matched: num(r.detections.matched), ref: num(r.detections.reference), share: pct(r.detections.share_of_reference), mine: pct(r.detections.share_of_draft), iou: r.min_iou })),
        h('p', {}, t('publish.compare.tracks', { mapped: r.tracks.mapped, ref: r.tracks.reference })),
        r.tracks.not_exported ? h('p', {}, t('publish.compare.not_exported', { count: r.tracks.not_exported })) : null,
        h('table', { class: 'compare-table' }, h('tr', {}, ['publish.compare.col.track', 'publish.compare.col.person', 'publish.compare.col.share', 'publish.compare.col.other', 'publish.compare.col.none'].map((k) => h('th', {}, t(k)))),
          r.tracks.rows.map((x) => h('tr', {}, h('td', {}, String(x.reference_track)),
            h('td', {}, x.status === 'not_exported' ? t('publish.compare.person_not_exported', { id: x.not_exported_identity }) : (x.identity === null ? '–' : String(x.identity))),
            h('td', {}, x.status === 'not_exported' ? '–' : pct(x.share)), h('td', {}, num(x.in_other_identities)), h('td', {}, num(x.in_no_identity))))),
        h('p', {}, r.positions.compared ? t('publish.compare.positions', { compared: num(r.positions.compared), median: r.positions.median_in, p90: r.positions.p90_in, within: num(r.positions.within_tolerance), tol: r.positions.tolerance_in, camera: r.positions.camera }) : t('publish.compare.no_positions')));
    } else {
      out.push(h('p', { class: 'muted' }, c.reference_error ? t(c.reference_error) : t('publish.compare.no_reference')));
    }
    if (c.previous) {
      const p = c.previous;
      out.push(h('h4', {}, t('publish.compare.previous', { tag: p.tag })),
        p.scope_differs ? h('p', { class: 'warn' }, t('publish.compare.scope_differs', { now: t(`publish.scope.kind.${p.scope}`), before: t(`publish.scope.kind.${p.previous_scope}`) })) : null,
        h('p', {}, t('publish.compare.prev_tracks', { paired: p.tracks.paired, same: p.tracks.same_members, only_new: p.tracks.only_new, only_old: p.tracks.only_old })),
        h('p', {}, t('publish.compare.prev_positions', { compared: num(p.positions.compared), within: num(p.positions.within_tolerance), median: p.positions.median_in ?? '–' })));
    } else {
      out.push(h('p', { class: 'muted' }, t('publish.compare.no_previous')));
    }
    return out.filter(Boolean);
  }

  await paintTop();
  await paintPeople();
  await paintConfirm();
}

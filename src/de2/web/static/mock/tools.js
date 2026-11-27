// CLICKABLE MOCK-UP of the three edit tools of docs/REDESIGN.md 12.5 (identity, tracklet, detection) composed on one
// page for one person: /static/mock/tools.html?ds=<recording>&identity=<id>
//
// Real data, read only: GET person/{id}, people, person/{id}/candidates, work/strip, work/step, crop, room, dets.
// NOTHING is ever sent that changes state: window.fetch is wrapped below and refuses every method but GET / HEAD, and
// every "commit" only changes the fake state `S` in this tab (Undo restores a snapshot). What the server cannot give
// yet (the preview of an edit, the chain, suggestions for detached groups, the machine's reasons) is made up from the
// real data and marked `// FAKE:`.
import { h, recordingPath } from '../api.js';
import { loadCatalog, setLanguage, browserLanguage, language, t } from '../i18n.js';
import { clockText, setImageSize, imageSize, IMAGE_SIZES, caption, cropSource, requestHeight } from '../crop.js';
import { menu, hideMenu, modal } from '../popup.js';
import { T, N } from './tools-text.js';

// ------------------------------------------------------------------ nothing leaves this tab
const realFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const method = String(init.method || (input instanceof Request ? input.method : 'GET')).toUpperCase();
  if (method !== 'GET' && method !== 'HEAD') {
    console.warn('mock: blocked', method, input);
    return Promise.reject(new Error('mock: blocked'));
  }
  return realFetch(input, init);
};
async function get(path) {
  const r = await realFetch(path, { credentials: 'same-origin', headers: { Accept: 'application/json' } });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}

// ------------------------------------------------------------------ state
const params = new URLSearchParams(location.search);
const S = {
  ds: params.get('ds') || '',
  identity: Number(params.get('identity')),
  scenario: 'a',
  hz: 10,
  seconds: 0,
  person: null,          // GET person/{id}
  people: [],            // GET people (for suggestions and pickers)
  cands: { suggested: [], people: [] },
  label: null,
  rows: [],              // tracklets: {id, tl, lo, hi, camera, t0, t1, n, track, samples:[det], status, group, one}
  sel: new Set(), anchor: null, focus: null,
  pending: null,         // {level: 'tracklet'|'identity', action, target, chainPick, split: {row, marks: Map}}
  look: null,            // row id whose "over time" strip is open
  more: new Set(),       // rows (and 'identity') whose "More" is open
  shortOpen: new Set(),  // collapsed short tracklets opened: `${track}/${camera}`
  verdicts: new Map(),   // det -> verdict
  groups: [],            // after a detach: {id, rows, options, choice, done}
  merged: [], apart: [], // identity-level fake results
  result: null,          // {text, at}
  history: [],
  hover: null,           // the .img-cell under the pointer
  perCamera: false,
  renaming: false,
};
const el = new Map(); // row id -> element
let nextId = 1;

// ------------------------------------------------------------------ small helpers
function mmss(instant) {
  if (instant === null || instant === undefined || instant < 0) return '–';
  const total = Math.floor(instant / S.hz);
  const s = total % 60;
  const m = Math.floor(total / 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}
const span = (a, b) => `${mmss(a)}–${mmss(b)}`;
function kbd(k) { return h('kbd', { class: 'kbd', 'aria-hidden': 'true' }, k); }
function personName(p) {
  if (!p) return '';
  if (p.kind === 'new') return T('name.new');
  if (p.kind === 'unassigned') return T('name.unassigned');
  return p.label || T('name.person', { n: String(p.id) });
}
function selfName() { return S.label || T('name.person', { n: String(S.identity) }); }
function fill(node, ...kids) { node.replaceChildren(...kids.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false)); }
function rowsIn() { return S.rows.filter((r) => r.status === 'in'); }
function rowById(id) { return S.rows.find((r) => r.id === id); }
function selRows() { return S.rows.filter((r) => S.sel.has(r.id)); }
function sum(list, f) { return list.reduce((a, x) => a + f(x), 0); }
function trackClass(k) { return `sw-${((k ?? 0) % 6 + 6) % 6}`; }
function when(ts) {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? String(ts) : new Intl.DateTimeFormat(language(), { dateStyle: 'medium', timeStyle: 'short' }).format(d);
}
function snapshot() {
  return { rows: S.rows.map((r) => ({ ...r, samples: [...r.samples] })), verdicts: new Map(S.verdicts), label: S.label,
    groups: S.groups.map((g) => ({ ...g, rows: [...g.rows] })), merged: [...S.merged], apart: [...S.apart] };
}
function remember() { S.history.push(snapshot()); }
function undo() {
  const snap = S.history.pop();
  if (!snap) return;
  Object.assign(S, { rows: snap.rows, verdicts: snap.verdicts, label: snap.label, groups: snap.groups, merged: snap.merged, apart: snap.apart });
  const at = S.result ? S.result.at : null;
  S.sel.clear(); S.pending = null;
  S.result = { text: T('res.undone'), at, undo: false };
  build();
}

// ------------------------------------------------------------------ images: <de-crop> plus the detection tool's corner
const VERDICTS = ['fine', 'not_object', 'mixed', 'bad_pose', 'unusable'];
const VERDICT_TEXT = { fine: ['v.fine', 'v.fine_long'], not_object: ['v.not_object'], mixed: ['v.mixed'], bad_pose: ['v.bad_pose', 'v.bad_pose_long'],
  unusable: ['v.unusable', 'v.unusable_long'] };

function cell(det, size = 'thumb', row = null) {
  const box = h('span', { class: 'img-cell', 'data-det': String(det), 'data-orig': String(det) });
  if (row !== null) box.dataset.row = String(row);
  box.append(h('de-crop', { recording: S.ds, det: String(det), size }));
  const button = h('button', { type: 'button', class: 'v-btn', title: T('v.button'), 'aria-label': T('v.button'), 'aria-haspopup': 'menu',
    onclick: (e) => { e.stopPropagation(); openVerdicts(box, button); } }, '⚑');
  box.append(button);
  box.addEventListener('pointerenter', () => { S.hover = box; box.classList.add('hot'); });
  box.addEventListener('pointerleave', () => { if (S.hover === box) S.hover = null; box.classList.remove('hot'); });
  box.addEventListener('click', (e) => e.stopPropagation()); // a click on an image enlarges it; it never selects the row
  paintVerdict(box);
  return box;
}

// a plain image inside a button (a picker entry, a chain node): no nested controls
function thumb(det) {
  const img = h('img', { class: 'thumb-img', alt: t('crop.alt', { det }), loading: 'lazy', src: cropSource(S.ds, det, requestHeight('small')) });
  img.addEventListener('error', () => img.replaceWith(h('span', { class: 'crop-missing' }, t('crop.missing'))));
  return img;
}

function paintVerdict(box) {
  const det = Number(box.dataset.det);
  const v = S.verdicts.get(det);
  box.querySelector('.v-badge')?.remove();
  for (const name of VERDICTS) box.classList.remove(`v-${name}`);
  if (!v || v === 'fine') return;
  box.classList.add(`v-${v}`);
  box.append(h('span', { class: `v-badge ${v}` }, T(`v.badge.${v}`),
    h('button', { type: 'button', title: T('v.take_back'), 'aria-label': T('v.take_back'), onclick: (e) => { e.stopPropagation(); setVerdict(box, 'fine'); } }, '✕')));
}
function repaintVerdicts(det) {
  for (const box of document.querySelectorAll(`.img-cell[data-det="${det}"]`)) paintVerdict(box);
}

let vMenu = null;
function openVerdicts(box, opener) {
  if (vMenu) { hideMenu(vMenu); vMenu.remove(); }
  const det = Number(box.dataset.det);
  const current = S.verdicts.get(det) || 'fine';
  const items = [...VERDICTS.map((v) => [v, VERDICT_TEXT[v]]), ['someone_else', ['v.someone_else', 'v.someone_else_long']]];
  const panel = h('div', { class: 'v-menu', role: 'menu', 'aria-label': T('v.menu') }, h('h3', {}, T('v.menu')));
  items.forEach(([v, [label, long]], k) => {
    if (v === 'someone_else') panel.append(h('hr'));
    panel.append(h('button', { type: 'button', role: 'menuitem', class: v === current ? 'current' : null, 'data-n': String(k + 1),
      onclick: () => { close(); if (v === 'someone_else') someoneElse(box); else setVerdict(box, v); } },
    h('span', { class: 'n' }, String(k + 1)), h('span', {}, T(label)), long ? h('small', {}, T(long)) : null));
  });
  function close() { hideMenu(panel); panel.remove(); if (vMenu === panel) vMenu = null; }
  panel.addEventListener('keydown', (e) => {
    const b = panel.querySelector(`button[data-n="${e.key}"]`);
    if (b) { e.preventDefault(); e.stopPropagation(); b.click(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const list = [...panel.querySelectorAll('button')];
      const at = list.indexOf(document.activeElement);
      list[(at + (e.key === 'ArrowDown' ? 1 : -1) + list.length) % list.length].focus();
    }
  });
  document.body.append(panel);
  const r = box.getBoundingClientRect();
  panel.style.left = `${Math.max(8, Math.min(r.left, innerWidth - 280))}px`;
  const high = panel.offsetHeight || 300;
  // below the image when it fits, else above it, else beside it
  if (r.bottom + 4 + high <= innerHeight) panel.style.top = `${r.bottom + 4}px`;
  else if (r.top - 4 - high >= 0) panel.style.top = `${r.top - 4 - high}px`;
  else {
    panel.style.top = `${Math.max(8, innerHeight - high - 8)}px`;
    panel.style.left = `${r.right + 8 + 280 < innerWidth ? r.right + 8 : Math.max(8, r.left - 8 - panel.offsetWidth)}px`;
  }
  vMenu = panel;
  menu(panel, opener);
  const watch = new MutationObserver(() => { if (panel.hidden) { watch.disconnect(); panel.remove(); if (vMenu === panel) vMenu = null; } });
  watch.observe(panel, { attributes: true, attributeFilter: ['hidden'] });
  (panel.querySelector('button.current') || panel.querySelector('button')).focus();
}

async function where(box) {
  const info = await caption(S.ds, Number(box.dataset.det));
  return info ? { camera: info.camera, time: clockText(info.t, S.hz) } : { camera: '', time: '' };
}

async function setVerdict(box, v) {
  const det = Number(box.dataset.det);
  const before = S.verdicts.get(det) || 'fine';
  if (before === v) return;
  remember();
  if (v === 'fine') S.verdicts.delete(det); else S.verdicts.set(det, v);
  repaintVerdicts(det);
  const w = await where(box);
  const text = v === 'fine' ? T('res.verdict_back', w) : T('res.verdict', { ...w, verdict: T(VERDICT_TEXT[v][0]) });
  S.result = { text, at: box.dataset.row ? Number(box.dataset.row) : 'identity', undo: true };
  placeResult();
  if (S.pending) renderDock(); // the preview line mentions verdicts inside the selection
}

// "Someone else" is not a verdict: it selects the image's tracklet with "Not this person" chosen.
async function someoneElse(box) {
  let id = box.dataset.row ? Number(box.dataset.row) : null;
  if (id === null) {
    // FAKE: an image of the header has no tracklet id on the page; find the row of its camera and time
    const info = await caption(S.ds, Number(box.dataset.det));
    const hit = info && rowsIn().find((r) => r.camera === info.camera && r.t0 <= info.t && info.t <= r.t1);
    if (!hit) return;
    id = hit.id;
  }
  S.sel = new Set([id]);
  S.anchor = id;
  S.focus = id;
  choose('not_this');
  el.get(id)?.scrollIntoView({ block: 'nearest' });
}

// , and . : the image steps along its own tracklet (GET work/step)
async function stepImage(box, by) {
  const det = Number(box.dataset.det);
  let info;
  try { info = await get(`${recordingPath(S.ds, '/work/step')}?det=${det}&by=${by}`); } catch (_) { return; }
  if (info.det === det) return;
  box.dataset.det = String(info.det);
  box.querySelector('de-crop').setAttribute('det', String(info.det));
  const off = (Number(box.dataset.offset) || 0) + by; // at either end of the tracklet the server stops early
  box.dataset.offset = String(off);
  box.querySelector('.step-chip')?.remove();
  const text = off > 0 ? `+${off}` : String(off);
  if (Number(box.dataset.det) !== Number(box.dataset.orig)) box.append(h('span', { class: 'step-chip', title: T('v.stepped', { n: text }) }, text));
  paintVerdict(box);
}

function currentImage() {
  if (S.hover && S.hover.isConnected) return S.hover;
  const a = document.activeElement && document.activeElement.closest && document.activeElement.closest('.img-cell');
  if (a) return a;
  const row = S.focus !== null ? el.get(S.focus) : null;
  return row ? row.querySelector('.img-cell') : null;
}

// ------------------------------------------------------------------ the banner (the mock's own) and the help sheet
function banner() {
  const box = document.getElementById('banner');
  const lang = h('select', { 'aria-label': T('mock.language'), onchange: (e) => { setLanguage(e.target.value); build(); } },
    h('option', { value: 'en' }, 'English'), h('option', { value: 'es' }, 'Español'));
  lang.value = language();
  const size = h('select', { 'aria-label': T('mock.size'), onchange: (e) => setImageSize(e.target.value) },
    Object.keys(IMAGE_SIZES).map((k) => h('option', { value: k }, T(`size.${k}`))));
  size.value = imageSize();
  const scen = h('select', { 'aria-label': 'scenario', onchange: (e) => { S.scenario = e.target.value; S.pending && (S.pending.chainPick = null); renderDock(); renderIdentityPanel(); } },
    ['a', 'b', 'c', 'c2', 'd'].map((k) => h('option', { value: k }, T(`mock.sc.${k}`))));
  scen.value = S.scenario;
  fill(box,
    h('div', { class: 'group' }, h('strong', {}, '⚠ ', T('mock.banner')), h('span', {}, T('mock.banner_more'))),
    h('div', { class: 'group' },
      h('label', { class: 'group' }, T('mock.language'), lang),
      h('label', { class: 'group' }, T('mock.size'), size),
      h('button', { type: 'button', class: 'button', onclick: help }, T('mock.keys'), kbd('?')),
      h('label', { class: 'mock-control', title: 'Mock control: not part of the design' }, T('mock.scenario'), scen)));
}

function help() {
  const row = (keys, text) => [h('dt', {}, keys.map((k) => h('kbd', {}, k))), h('dd', {}, T(text))];
  const box = h('dialog', { class: 'panel-dialog help-sheet', 'aria-label': T('help.title') },
    h('div', { class: 'panel-dialog-bar' }, h('h2', {}, T('help.title')),
      h('button', { type: 'button', class: 'button', onclick: () => box.close() }, T('help.close'))),
    h('h3', {}, T('help.select')),
    h('dl', {}, row(['↑', '↓'], 'help.k.updown'), row(['Space'], 'help.k.space'), row(['Shift', '↑↓ / click'], 'help.k.shift'),
      row(['A'], 'help.k.all'), row(['W'], 'help.k.track'), row(['E'], 'help.k.camera'), row(['Esc'], 'help.k.esc')),
    h('h3', {}, T('help.act')),
    h('dl', {}, row(['1', '…', '6'], 'help.k.digits'), row(['Enter'], 'help.k.enter'), row(['V'], 'help.k.v'), row(['U'], 'help.k.undo'),
      row(['J', 'X', 'R'], 'help.k.identity')),
    h('h3', {}, T('help.look')),
    h('dl', {}, row(['K'], 'help.k.k'), row(['C'], 'help.k.c'), row(['L'], 'help.k.l'), row([',', '.'], 'help.k.step'),
      row(['←', '→'], 'help.k.lr'), row(['T'], 'help.k.t'), row(['I'], 'help.k.i'), row(['?'], 'help.k.help')));
  modal(box);
}

// ------------------------------------------------------------------ the identity tool (header)
function identityTool() {
  const p = S.person.person;
  const rows = rowsIn();
  const t0 = Math.min(...rows.map((r) => r.t0));
  const t1 = Math.max(...rows.map((r) => r.t1));
  const cams = [...new Set(rows.map((r) => r.camera))];
  const dets = sum(rows, (r) => r.n);
  const name = h('h1', {}, selfName(), S.merged.length ? h('span', { class: 'merged' }, '+ ', S.merged.map(personName).join(', ')) : null);
  const actions = h('div', { class: 'id-actions' },
    h('button', { type: 'button', class: 'button', onclick: () => chooseIdentity('same_as') }, T('id.same_as'), kbd('J')),
    h('button', { type: 'button', class: 'button', onclick: () => chooseIdentity('apart') }, T('id.apart'), kbd('X')),
    h('button', { type: 'button', class: 'button', onclick: startRename }, T('id.rename'), kbd('R')),
    h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(S.more.has('identity')), onclick: () => toggleMore('identity') },
      S.more.has('identity') ? T('tl.less') : T('tl.more')));
  const box = h('section', { class: 'id-tool', 'aria-label': selfName() },
    h('div', { class: 'id-top' },
      h('div', { class: 'id-name' }, name,
        h('div', { class: 'facts-line' }, h('span', {}, T('id.seen', { from: mmss(t0), to: mmss(t1) })), h('span', {}, N('cameras', cams.length)),
          h('span', {}, N('tracklets', rows.length)), h('span', {}, N('dets', dets))),
        S.renaming ? renameRow() : actions,
        timeline()),
      h('div', { class: 'id-reps' }, (p.reps || []).slice(0, 5).map((d) => cell(d, 'small')))),
    h('div', { class: 'id-panel', id: 'id-panel' }),
    S.result && S.result.at === 'identity' ? resultLine() : null,
    S.more.has('identity') ? identityMore() : null);
  return box;
}

function axisTicks() {
  const seconds = S.seconds || 1;
  const steps = [30, 60, 120, 300, 600];
  const step = steps.find((s) => seconds / s <= 10) || 600;
  const ticks = [];
  for (let s = 0; s <= seconds; s += step) {
    const x = h('span', {}, mmss(s * S.hz));
    x.style.left = `${(100 * s) / seconds}%`;
    ticks.push(x);
  }
  return h('div', { class: 'tl-axis', 'aria-hidden': 'true' }, ticks);
}
function placeBar(bar, t0, t1) {
  const total = S.seconds * S.hz || 1;
  bar.style.left = `${(100 * Math.max(0, t0)) / total}%`;
  bar.style.width = `${(100 * Math.max(1, t1 - t0 + 1)) / total}%`;
}
function tracksNow() {
  // tracks of the rows still in (a split part keeps its track)
  const by = new Map();
  for (const r of rowsIn()) {
    const k = r.track ?? 0;
    if (!by.has(k)) by.set(k, { k, t0: r.t0, t1: r.t1, rows: [] });
    const tr = by.get(k);
    tr.t0 = Math.min(tr.t0, r.t0); tr.t1 = Math.max(tr.t1, r.t1); tr.rows.push(r);
  }
  return [...by.values()].sort((a, b) => a.k - b.k);
}
function timeline() {
  const lanes = [h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }), axisTicks())];
  const bars = h('div', { class: 'tl-bars' });
  for (const tr of tracksNow()) {
    const bar = h('button', { type: 'button', class: `tl-bar ${trackClass(tr.k)}`, 'data-track': String(tr.k),
      title: T('id.track_title', { k: tr.k, from: mmss(tr.t0), to: mmss(tr.t1), tracklets: N('tracklets', tr.rows.length) }),
      onclick: (e) => selectMany(tr.rows.map((r) => r.id), e.shiftKey || e.ctrlKey || e.metaKey) }, String(tr.k));
    placeBar(bar, tr.t0, tr.t1);
    bars.append(bar);
  }
  lanes.push(h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }, T('id.tracks'), ' · ',
    h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(S.perCamera), onclick: () => { S.perCamera = !S.perCamera; build(); } },
      `${T('id.per_camera')} ${S.perCamera ? '▾' : '▸'}`)), bars));
  if (S.perCamera) {
    const cams = [...new Set(rowsIn().map((r) => r.camera))].sort();
    for (const cam of cams) {
      const lane = h('div', { class: 'tl-bars thin' });
      for (const r of rowsIn().filter((x) => x.camera === cam)) {
        const bar = h('button', { type: 'button', class: `tl-bar ${trackClass(r.track)}`, 'data-row': String(r.id), tabindex: '-1',
          title: `${cam} ${span(r.t0, r.t1)} · ${N('dets', r.n)}`, onclick: (e) => clickRow(r.id, e) });
        placeBar(bar, r.t0, r.t1);
        lane.append(bar);
      }
      lanes.push(h('div', { class: 'tlane' }, h('span', { class: 'tlane-label' }, cam), lane));
    }
  }
  return h('div', { class: 'tl-time' }, lanes);
}

function identityMore() {
  const p = S.person;
  const human = (p.statements || []).filter((s) => s.human).slice(0, 6);
  return h('div', { class: 'fold' },
    h('h4', {}, T('id.statements')),
    human.length ? h('ul', {}, human.map((s) => h('li', {}, h('strong', {}, s.author), ` · ${when(s.ts)} · `, t(s.summary.code, stringIds(s.summary.values)),
      h('div', { class: 'crops' }, (s.dets || []).slice(0, 6).map((d) => cell(d, 'small')))))) : h('p', { class: 'muted' }, T('id.no_statements')),
    h('h4', {}, T('id.held')),
    h('ul', {}, (p.held || []).map((x) => h('li', {}, x.source === 'human' ? T('id.held_human', { statements: x.statements, edges: x.edges })
      : T('id.held_machine', { rule: x.source.replace(/^machine:/, ''), edges: x.edges })))),
    h('h4', {}, T('id.ids')),
    h('p', { class: 'muted' }, `identity ${S.identity} · ${S.ds}`));
}
function stringIds(values = {}) {
  const v = { ...values };
  for (const k of ['kept', 'other', 'new', 'target', 'id']) if (typeof v[k] === 'number') v[k] = String(v[k]);
  return v;
}

function startRename() {
  S.renaming = true;
  build();
  document.getElementById('rename-input')?.focus();
}
function renameRow() {
  const input = h('input', { id: 'rename-input', type: 'text', value: S.label || '', maxlength: '60', 'aria-label': T('id.rename_label') });
  const save = () => {
    const label = input.value.trim() || null;
    S.renaming = false;
    if (label === S.label) { build(); return; }
    remember();
    S.label = label;
    S.result = { text: T('res.rename', { label: label || T('name.person', { n: String(S.identity) }) }), at: 'identity', undo: true };
    build();
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); save(); }
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); S.renaming = false; build(); }
  });
  return h('div', { class: 'rename-row' }, h('label', { for: 'rename-input' }, T('id.rename_label')), input,
    h('button', { type: 'button', class: 'button primary', onclick: save }, T('id.rename_save'), kbd('Enter')),
    h('button', { type: 'button', class: 'button', onclick: () => { S.renaming = false; build(); } }, T('pv.cancel'), kbd('Esc')));
}

function chooseIdentity(action) {
  S.sel.clear();
  S.pending = { level: 'identity', action, target: null, chainPick: null };
  updateSelection();
  renderDock();
  renderIdentityPanel();
  document.querySelector('#id-panel .pick')?.focus();
}

function renderIdentityPanel() {
  const panel = document.getElementById('id-panel');
  if (!panel) return;
  const p = S.pending;
  if (!p || p.level !== 'identity') { fill(panel); return; }
  if (!p.target) {
    fill(panel, picker(T(p.action === 'same_as' ? 'id.pick_same' : 'id.pick_apart', { name: selfName() }), false,
      (target) => { p.target = target; renderIdentityPanel(); panel.querySelector('.pv-commit')?.focus(); }, cancelPending));
    return;
  }
  fill(panel, previewBox(p));
}

// ------------------------------------------------------------------ the tracklet tool
const SHORT_N = 12;   // tracklets with fewer detections than this are folded per track and camera when there are many
const SHORT_FOLD = 4;

function trackletTool() {
  const rows = rowsIn();
  const cams = [...new Set(rows.map((r) => r.camera))].sort();
  const chips = h('div', { class: 'chips' }, T('tl.cameras'), ':',
    cams.map((c) => {
      const list = rows.filter((r) => r.camera === c);
      return h('button', { type: 'button', class: 'chip', 'data-camera': c, title: T('tl.camera_title', { camera: c }),
        onclick: (e) => selectMany(list.map((r) => r.id), e.shiftKey || e.ctrlKey || e.metaKey) }, `${c} · ${list.length}`);
    }),
    h('button', { type: 'button', class: 'chip', 'data-camera': '*', onclick: selectAllToggle }, T('tl.all'), kbd('A')));
  const list = h('div', { class: 'tl-list', id: 'tl-list', role: 'group', 'aria-label': T('tl.title') });
  el.clear();
  const order = [...S.rows].sort((a, b) => ((a.track ?? 1e9) - (b.track ?? 1e9)) || a.camera.localeCompare(b.camera) || (a.t0 - b.t0));
  const tracks = tracksNow();
  const placedGroups = new Set();
  let lastTrack = null;
  // short tracklets of one track and camera, folded
  const shortKey = (r) => `${r.track}/${r.camera}`;
  const shortCount = new Map();
  for (const r of rows) if (r.n < SHORT_N) shortCount.set(shortKey(r), (shortCount.get(shortKey(r)) || 0) + 1);
  const shortPlaced = new Set();
  for (const r of order) {
    if (r.track !== lastTrack) {
      lastTrack = r.track;
      const tr = tracks.find((x) => x.k === r.track);
      if (tr) list.append(trackHead(tr));
    }
    if (S.result && S.result.at === r.id) list.append(resultLine());
    if (r.status === 'left' || r.status === 'gone') {
      const g = S.groups.find((x) => x.rows.includes(r.id));
      if (g && !placedGroups.has(g.id)) { placedGroups.add(g.id); list.append(groupCard(g)); }
      continue;
    }
    const key = shortKey(r);
    if (r.n < SHORT_N && (shortCount.get(key) || 0) > SHORT_FOLD && !S.shortOpen.has(key)) {
      if (!shortPlaced.has(key)) { shortPlaced.add(key); list.append(shortFold(rows.filter((x) => shortKey(x) === key && x.n < SHORT_N), key)); }
      continue;
    }
    const node = trackletRow(r);
    el.set(r.id, node);
    list.append(node);
    if (S.look === r.id) list.append(stripPanel(r, 'look'));
  }
  return h('section', { class: 'tl-tool', 'aria-label': T('tl.title') },
    h('div', { class: 'tl-toolbar' }, h('h2', {}, T('tl.title'), ' ', h('span', { class: 'muted' }, `(${rows.length})`)), chips,
      h('span', { class: 'hint' }, T('tl.hint'))),
    list);
}

function trackHead(tr) {
  const ids = tr.rows.map((r) => r.id);
  const box = h('input', { type: 'checkbox', 'aria-label': T('tl.select_track'), tabindex: '-1', 'data-track': String(tr.k) });
  const head = h('div', { class: 'track-head', 'data-track': String(tr.k), title: T('tl.select_track'),
    onclick: (e) => { selectMany(ids, e.shiftKey || e.ctrlKey || e.metaKey); } },
  box, h('span', { class: `sw ${trackClass(tr.k)}` }), h('strong', {}, T('id.track', { k: tr.k })),
  h('span', { class: 'muted' }, `${span(tr.t0, tr.t1)} · ${N('tracklets', tr.rows.length)} · ${N('dets', sum(tr.rows, (r) => r.n))}`));

  return head;
}

function shortFold(list, key) {
  const box = h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': T('tl.short', { count: list.length, camera: list[0].camera, dets: N('dets', sum(list, (r) => r.n)) }) });
  const node = h('div', { class: 'tl-short', 'data-short': key, onclick: () => selectMany(list.map((r) => r.id), true) },
    box, h('span', {}, T('tl.short', { count: list.length, camera: list[0].camera, dets: N('dets', sum(list, (r) => r.n)) }),
      ` · ${span(Math.min(...list.map((r) => r.t0)), Math.max(...list.map((r) => r.t1)))}`),
    h('span', { class: 'crops' }, list.slice(0, 3).map((r) => cell(r.samples[0], 'small', r.id))),
    h('button', { type: 'button', class: 'linkish', onclick: (e) => { e.stopPropagation(); S.shortOpen.add(key); build(); } }, T('tl.show')));
  node.dataset.rows = list.map((r) => r.id).join(',');

  return node;
}

function trackletRow(r) {
  const check = h('input', { type: 'checkbox', tabindex: '-1', 'aria-label': `${r.camera} ${span(r.t0, r.t1)}` });

  const node = h('div', { class: 'tl-row', role: 'checkbox', tabindex: S.focus === r.id ? '0' : '-1', 'data-row': String(r.id), 'aria-checked': 'false',
    'aria-label': `${r.camera} ${span(r.t0, r.t1)}, ${N('dets', r.n)}` },
    check,
    h('div', { class: 'tl-meta' },
      h('span', { class: 'cam' }, r.camera),
      h('span', {}, span(r.t0, r.t1)),
      h('span', { class: 'muted' }, N('dets', r.n)),
      r.one ? h('span', { class: 'tl-badge' }, '✓ ', T('act.one_person')) : null,
      h('span', { class: 'row-tools' },
        h('button', { type: 'button', class: 'linkish', title: 'T', onclick: (e) => { e.stopPropagation(); toggleLook(r.id); } }, T('tl.over_time')),
        h('button', { type: 'button', class: 'linkish', title: 'I', 'aria-expanded': String(S.more.has(r.id)), onclick: (e) => { e.stopPropagation(); toggleMore(r.id); } },
          S.more.has(r.id) ? T('tl.less') : T('tl.more')))),
    h('div', { class: 'tl-crops' }, r.samples.map((d) => cell(d, 'thumb', r.id))),
    S.more.has(r.id) ? rowMore(r) : null);
  node.addEventListener('click', (e) => clickRow(r.id, e));
  node.addEventListener('focusin', () => { if (S.focus !== r.id) { S.focus = r.id; markFocus(); } });
  return node;
}

function rowMore(r) {
  const other = rowsIn().find((x) => x.camera !== r.camera && x.t0 <= r.t1 && r.t0 <= x.t1);
  const human = (S.person.statements || []).find((s) => s.human);
  return h('div', { class: 'fold' },
    h('h4', {}, T('tl.earlier')),
    // FAKE: which earlier answers named this tracklet (the server will return them per object)
    human && r.n > 40 ? h('p', {}, T('tl.earlier_fake', { who: human.author, when: when(human.ts), k: r.track ?? 1 })) : h('p', { class: 'muted' }, T('tl.none')),
    h('h4', {}, T('tl.reasons')),
    // FAKE: the machine's reason for this tracklet's place (3D association with another camera)
    other ? h('p', {}, T('tl.reason_fake', { camera: other.camera, time: mmss(Math.max(r.t0, other.t0)), dist: '0.14' })) : h('p', { class: 'muted' }, T('tl.none')),
    h('h4', {}, T('id.ids')),
    h('p', { class: 'muted' }, `tracklet ${r.tl}${r.id !== r.tl ? ` (part ${r.lo}–${r.hi})` : ''} · ${r.origin || ''}`));
}

function toggleMore(id) {
  if (S.more.has(id)) S.more.delete(id); else S.more.add(id);
  build();
  if (id !== 'identity') focusRow(id);
}
function toggleLook(id) {
  S.look = S.look === id ? null : id;
  build();
  focusRow(id);
}

// ------------------------------------------------------------------ selection
function visibleOrder() {
  return [...document.querySelectorAll('#tl-list .tl-row, #tl-list .tl-short')].flatMap((n) => (n.dataset.rows ? n.dataset.rows.split(',').map(Number) : [Number(n.dataset.row)]));
}
function clickRow(id, e) {
  if (e.shiftKey && S.anchor !== null) {
    const order = visibleOrder();
    const a = order.indexOf(S.anchor);
    const b = order.indexOf(id);
    if (a >= 0 && b >= 0) for (const x of order.slice(Math.min(a, b), Math.max(a, b) + 1)) S.sel.add(x);
  } else if (S.sel.has(id)) S.sel.delete(id);
  else S.sel.add(id);
  S.anchor = id;
  S.focus = id;
  selectionChanged();
}
// a track, a camera, a fold of short tracklets: a plain click selects exactly these (again: none); with Shift / Ctrl
// they are added to the selection (again: taken out)
function selectMany(ids, add) {
  const all = ids.length > 0 && ids.every((x) => S.sel.has(x));
  if (add) {
    for (const x of ids) if (all) S.sel.delete(x); else S.sel.add(x);
  } else {
    S.sel = all && S.sel.size === ids.length ? new Set() : new Set(ids);
  }
  S.anchor = ids[ids.length - 1] ?? null;
  if (ids.length) S.focus = ids[0];
  selectionChanged();
}
function selectAllToggle() {
  const ids = rowsIn().map((r) => r.id);
  S.sel = ids.every((x) => S.sel.has(x)) ? new Set() : new Set(ids);
  selectionChanged();
}
function selectionChanged() {
  if (S.pending && S.pending.level === 'identity') { S.pending = null; renderIdentityPanel(); }
  // the preview follows the selection: the chosen action stays, its preview is computed again (a split restarts)
  if (S.pending && S.pending.split && !S.sel.has(S.pending.split.row)) S.pending.split = null;
  if (S.pending) S.pending.chainPick = null;
  if (!S.sel.size) S.pending = null;
  updateSelection();
  renderDock();
}
function updateSelection() {
  for (const [id, node] of el) {
    const on = S.sel.has(id);
    node.classList.toggle('on', on);
    node.setAttribute('aria-checked', String(on));
    node.querySelector('input[type=checkbox]').checked = on;
  }
  for (const node of document.querySelectorAll('.tl-short')) {
    const ids = node.dataset.rows.split(',').map(Number);
    const on = ids.every((x) => S.sel.has(x));
    node.classList.toggle('on', on);
    node.querySelector('input').checked = on;
    node.querySelector('input').indeterminate = !on && ids.some((x) => S.sel.has(x));
  }
  for (const node of document.querySelectorAll('.track-head')) {
    const k = Number(node.dataset.track);
    const ids = rowsIn().filter((r) => (r.track ?? 0) === k).map((r) => r.id);
    const n = ids.filter((x) => S.sel.has(x)).length;
    const box = node.querySelector('input');
    box.checked = n === ids.length && n > 0;
    box.indeterminate = n > 0 && n < ids.length;
  }
  for (const bar of document.querySelectorAll('.tl-bar[data-track]')) {
    const k = Number(bar.dataset.track);
    const ids = rowsIn().filter((r) => (r.track ?? 0) === k).map((r) => r.id);
    bar.classList.toggle('on', ids.length > 0 && ids.every((x) => S.sel.has(x)));
  }
  for (const bar of document.querySelectorAll('.tl-bar[data-row]')) bar.classList.toggle('on', S.sel.has(Number(bar.dataset.row)));
  for (const chip of document.querySelectorAll('.chip[data-camera]')) {
    const c = chip.dataset.camera;
    const ids = rowsIn().filter((r) => c === '*' || r.camera === c).map((r) => r.id);
    chip.classList.toggle('on', ids.length > 0 && ids.every((x) => S.sel.has(x)));
  }
  markFocus();
}
function markFocus() {
  for (const [id, node] of el) {
    node.tabIndex = id === S.focus ? 0 : -1;
    node.classList.toggle('focus', id === S.focus && document.activeElement !== node && node.contains(document.activeElement));
  }
}
function focusRow(id) {
  const node = el.get(id);
  if (!node) return;
  S.focus = id;
  markFocus();
  node.focus({ preventScroll: false });
  node.scrollIntoView({ block: 'nearest' });
}

// ------------------------------------------------------------------ the dock: selection, actions, preview line
const ACTIONS = [
  ['not_this', 'act.not_this'], ['belongs', 'act.belongs'], ['not_person', 'act.not_person'],
  ['split', 'act.split'], ['one_person', 'act.one_person'], ['not_sure', 'act.not_sure'],
];
let dock = null;

function renderDock() {
  dock?.remove();
  dock = null;
  const rows = selRows();
  if (!rows.length) return;
  const p = S.pending && S.pending.level === 'tracklet' ? S.pending : null;
  dock = h('div', { class: 'dock', role: 'region', 'aria-label': T('sel.summary', { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', sum(rows, (r) => r.n)) }) });
  dock.append(h('div', { class: 'dock-top' },
    h('span', { class: 'sel-text' }, T('sel.summary', { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', sum(rows, (r) => r.n)) })),
    h('button', { type: 'button', class: 'linkish clear-sel', title: T('sel.clear'), 'aria-label': T('sel.clear'), onclick: clearSelection }, '✕', kbd('Esc')),
    h('div', { class: 'acts', role: 'toolbar' }, ACTIONS.map(([a, label], k) => h('button', { type: 'button', class: 'button', 'aria-pressed': String(p ? p.action === a : false),
      title: a === 'split' ? T('act.split_long') : null, onclick: () => choose(a) }, kbd(String(k + 1)), T(label)))),
    ));
  if (p) dock.append(pendingBody(p, rows));
  // right under the last selected row; sticky to the bottom of the window when that row is below it
  const order = visibleOrder();
  const lastId = order.filter((x) => S.sel.has(x)).pop();
  let anchor = lastId !== undefined ? (el.get(lastId)
    || [...document.querySelectorAll('.tl-short')].find((n) => n.dataset.rows.split(',').map(Number).includes(lastId))) : null;
  if (anchor && anchor.nextElementSibling && anchor.nextElementSibling.classList.contains('strip-panel')) anchor = anchor.nextElementSibling;
  if (anchor) anchor.after(dock); else document.getElementById('tl-list')?.prepend(dock);
}

function pendingBody(p, rows) {
  if (p.action === 'belongs' && !p.target) {
    return picker(T('pv.pick_target'), true, (target) => { p.target = target; renderDock(); dock?.querySelector('.pv-commit')?.focus(); }, cancelPending);
  }
  if (p.action === 'split') {
    if (rows.length > 1 && !p.split) return whichTracklet(rows, p);
    if (!p.split) p.split = { row: rows[0].id, marks: new Map() };
    const r = rowById(p.split.row);
    const slot = h('div', { class: 'pv-slot' }, previewBox(p));
    p.split.refresh = () => fill(slot, previewBox(p));
    return h('div', {}, stripPanel(r, 'split', p.split), slot);
  }
  return previewBox(p);
}

function choose(action) {
  if (!S.sel.size) return;
  S.pending = { level: 'tracklet', action, target: null, chainPick: null, split: null };
  updateSelection();
  renderDock();
  const focusable = dock && (dock.querySelector('.pick') || dock.querySelector('.pv-commit:not([disabled])') || dock.querySelector('.chain-link:not(.machine):not(.new)') || dock.querySelector('.which button') || dock.querySelector('.strip-panel button'));
  focusable?.focus({ preventScroll: true });
  dock?.scrollIntoView({ block: 'nearest' });
}
function cancelPending() {
  const level = S.pending ? S.pending.level : null;
  S.pending = null;
  if (level === 'identity') renderIdentityPanel();
  renderDock();
  if (S.focus !== null) focusRow(S.focus);
}
function clearSelection() {
  S.sel.clear();
  S.pending = null;
  updateSelection();
  renderDock();
}

// "Which tracklet changes person?" on a multi-selection: the likeliest first (FAKE: the longest, as if it had a gap)
function whichTracklet(rows, p) {
  const ranked = [...rows].sort((a, b) => b.n - a.n);
  return h('div', { class: 'preview' }, h('p', {}, T('pv.split_which')),
    h('div', { class: 'which' }, ranked.map((r, k) => h('div', { class: `which-item${k === 0 ? ' sugg' : ''}` },
      h('div', { class: 'crops' }, [r.samples[0], r.samples[Math.floor(r.samples.length / 2)], r.samples[r.samples.length - 1]]
        .filter((d, i, a) => d !== undefined && a.indexOf(d) === i).map((d) => cell(d, 'small', r.id))),
      h('div', { class: 'txt' }, h('strong', {}, r.camera), ` ${span(r.t0, r.t1)} · ${N('dets', r.n)}`, k === 0 ? h('small', {}, T('pv.split_likely')) : null),
      h('button', { type: 'button', class: `button${k === 0 ? ' primary' : ''}`, onclick: () => { p.split = { row: r.id, marks: new Map() }; renderDock(); dock?.querySelector('.strip-panel button')?.focus(); } },
        T('pv.this_one'), k < 6 ? kbd(String(k + 1)) : null)))));
}

// ------------------------------------------------------------------ target picker (Belongs with… / Same person as… / Keep apart from…)
function picker(title, allowNew, onPick, onCancel) {
  const listBox = h('div', { class: 'pick-list' });
  const input = h('input', { type: 'search', placeholder: T('pv.filter'), 'aria-label': T('pv.filter') });
  let shown = [];
  const draw = (items) => {
    shown = items.slice(0, allowNew ? 5 : 6);
    fill(listBox, shown.map((c, k) => h('button', { type: 'button', class: `pick${c.p !== undefined && c.p !== null ? ' sugg' : ''}`, onclick: () => onPick(c) },
      kbd(String(k + 1)), h('span', { class: 'crops' }, (c.thumbs || []).slice(0, 2).map((d) => thumb(d))),
      h('span', { class: 'who' }, h('strong', {}, personName(c)), h('small', {}, `${span(c.t0, c.t1)}${c.p !== undefined && c.p !== null ? ` · ${T('pv.suggested')}` : ''}`)))),
    allowNew ? h('button', { type: 'button', class: 'button pick-new', onclick: () => onPick({ kind: 'new' }) }, kbd(String(shown.length + 1)), T('name.new_button')) : null);
  };
  const base = [...S.cands.suggested, ...S.cands.people].filter((c) => c.id !== S.identity && !S.merged.some((m) => m.id === c.id));
  draw(base);
  let timer = null;
  input.addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const q = input.value.trim();
      if (!q) { draw(base); return; }
      try {
        const data = await get(`${recordingPath(S.ds, `/person/${S.identity}/candidates`)}?limit=8&q=${encodeURIComponent(q)}`);
        draw([...data.suggested, ...data.people]);
      } catch (_) { /* keep the list */ }
    }, 200);
  });
  const box = h('div', { class: 'picker preview' },
    h('div', { class: 'picker-head' }, h('strong', {}, title), input,
      h('button', { type: 'button', class: 'linkish', onclick: onCancel }, T('pv.cancel'), kbd('Esc'))),
    listBox);
  box.addEventListener('keydown', (e) => {
    if (/^[1-9]$/.test(e.key) && (e.target === input ? e.altKey : true)) {
      const k = Number(e.key) - 1;
      const buttons = [...listBox.querySelectorAll('button')];
      if (buttons[k]) { e.preventDefault(); e.stopPropagation(); buttons[k].click(); }
    }
  });
  box.dataset.picker = '1';
  return box;
}

// ------------------------------------------------------------------ the preview line, and what stands against it
function previewBox(p) {
  const rows = p.level === 'tracklet' ? selRows() : [];
  const dets = sum(rows, (r) => r.n);
  const v = { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', dets), name: selfName(), target: personName(p.target) };
  let what;
  let ready = true;
  switch (p.action) {
    case 'not_this': what = T('pv.not_this', v); break;
    case 'belongs': what = p.target && p.target.kind === 'new' ? T('pv.belongs_new', v) : T('pv.belongs', v); break;
    case 'not_person': what = T('pv.not_person', v); break;
    case 'one_person': what = T('pv.one_person', v); break;
    case 'not_sure': what = T('pv.not_sure', v); break;
    case 'same_as': what = T('pv.same_as', { ...v, dets: N('dets', sum(rowsIn(), (r) => r.n) + (p.target.n || 0)) }); break;
    case 'apart': what = T('pv.apart', v); break;
    case 'split': {
      const plan = splitPlan(p);
      if (!plan) { what = T('pv.split_none'); ready = false; break; }
      what = T('pv.split', { camera: plan.row.camera, from: mmss(plan.row.t0), to: mmss(plan.row.t1), marks: T('sp.marks', { count: plan.marks.length }),
        parts: plan.parts.length, keep: span(plan.keep.t0, plan.keep.t1), name: selfName() });
      break;
    }
    default: what = '';
  }
  // verdicts inside the selection
  const inside = new Set(rows.flatMap((r) => [...document.querySelectorAll(`.img-cell[data-row="${r.id}"]`)].map((b) => Number(b.dataset.det))));
  const judged = [...inside].filter((d) => S.verdicts.has(d)).length;
  const against = ready ? againstBlock(p, rows) : null;
  const blocked = against && against.dataset.blocks === '1' && p.chainPick === null;
  const commitText = against && against.dataset.commit ? against.dataset.commit : T('pv.commit');
  const commit = h('button', { type: 'button', class: `button primary pv-commit${against && against.dataset.alt ? '' : ''}`, disabled: !ready || blocked,
    onclick: () => commitPending(p) }, blocked ? T('d.commit_blocked') : commitText, ready && !blocked ? kbd('Enter') : null);
  const buttons = h('div', { class: 'pv-buttons' },
    against && against.dataset.alt === 'split' ? h('button', { type: 'button', class: 'button primary', onclick: splitFirst }, T('c2.split'), kbd('4')) : null,
    against && against.dataset.alt === 'split' ? (commit.classList.remove('primary'), commit) : commit,
    h('button', { type: 'button', class: 'button', onclick: cancelPending }, T('pv.cancel'), kbd('Esc')));
  return h('div', { class: 'preview', 'aria-live': 'polite' },
    h('p', { class: 'will' }, what),
    judged ? h('p', { class: 'muted' }, T('pv.verdicts', { images: N('images', judged) })) : null,
    against,
    buttons);
}

function splitFirst() {
  const rows = selRows();
  const longest = [...rows].sort((a, b) => b.n - a.n)[0];
  S.sel = new Set([longest.id]);
  S.pending = { level: 'tracklet', action: 'split', target: null, chainPick: null, split: { row: longest.id, marks: new Map() } };
  updateSelection();
  renderDock();
  dock?.querySelector('.strip-panel button')?.focus();
}

function earlier() {
  // FAKE: the earlier answer is made up; its author and time are those of a real human statement about this person
  const s = (S.person.statements || []).find((x) => x.human);
  return { who: s ? s.author : 'ian', when: when(s ? s.ts : Date.now() - 86400000) };
}

function againstBlock(p, rows) {
  if (p.action === 'not_sure') return null;
  const sc = p.action === 'split' && !['a', 'b'].includes(S.scenario) ? 'a' : S.scenario;
  const first = rows[0];
  if (sc === 'a') return h('p', { class: 'pv-ok' }, '✓ ', T('pv.nothing_against'));
  if (sc === 'b') {
    // FAKE: the machine links the edit cuts (the server's preview names them)
    const t1 = first ? first.t0 + 8 : (S.person.person.t0 || 0) + 40;
    const t2 = first ? Math.max(first.t0 + 20, first.t1 - 15) : t1 + 120;
    return h('p', { class: 'pv-machine' }, '⛓ ', T('pv.machine', { links: T('pv.links', { count: rows.length > 1 ? 3 : 2 }), t1: mmss(t1), t2: mmss(t2) }));
  }
  const e = earlier();
  if (sc === 'c') {
    // FAKE: the images that earlier answer saw: two of the selection and two other views of this person
    const seen = [...(first ? first.samples.slice(0, 2) : []), ...(S.person.person.reps || []).slice(0, 3)].slice(0, 5);
    const box = h('div', { class: 'warn-box', role: 'note' },
      h('h4', {}, '⚠ ', T('c.title')),
      h('p', {}, T('c.said', { ...e, name: selfName() })),
      h('div', { class: 'crops' }, seen.map((d) => cell(d, 'small'))));
    box.dataset.commit = T('c.proceed');
    return box;
  }
  if (sc === 'c2') {
    const long = [...rows].sort((a, b) => b.n - a.n)[0] || rowsIn()[0];
    const early = long.samples[0];
    const late = long.samples[long.samples.length - 1];
    const box = h('div', { class: 'warn-box', role: 'note' },
      h('h4', {}, '⚠ ', T('c2.title')),
      h('p', {}, T('c2.said', { ...e, name: selfName(), early: mmss(long.t0 + 3), late: mmss(long.t1 - 3) })),
      h('div', { class: 'seen-pair' },
        h('figure', {}, cell(early, 'small', long.id), h('figcaption', {}, T('c2.earlier'))),
        h('figure', {}, cell(late, 'small', long.id), h('figcaption', {}, T('c2.now')))));
    box.dataset.commit = T('c.proceed');
    box.dataset.alt = 'split';
    return box;
  }
  return chainBlock(p, rows, e);
}

// (d) the chain: tracklets and links that cannot all be true; the person names the link that is wrong (or splits)
function chainBlock(p, rows, e) {
  // FAKE: the whole chain. Nodes are real tracklets of this person (and the target's real images); links are made up.
  const s0 = rows[0] || null;
  const others = rowsIn().filter((r) => !S.sel.has(r.id)).sort((a, b) => b.n - a.n);
  const pickDiff = (cams) => others.find((r) => !cams.includes(r.camera)) || others.find((r) => !cams.includes(r.id)) || others[0];
  const a = pickDiff(s0 ? [s0.camera] : []);
  const b = others.find((r) => r !== a && r.camera !== (a && a.camera)) || others.find((r) => r !== a);
  const membership = p.action === 'belongs' || p.action === 'same_as';
  const target = p.target && p.target.thumbs ? p.target : null;
  const nodes = [];
  const links = [];
  const who2 = 'ana'; // FAKE: a second labeler
  if (p.level === 'identity' || !s0) {
    const r0 = rowsIn()[0];
    nodes.push({ det: r0.samples[0], label: `${selfName()}`, row: r0.id, mine: true });
  } else {
    nodes.push({ det: s0.samples[Math.floor(s0.samples.length / 2)], label: T('d.selection'), row: s0.id, mine: true });
  }
  if (a) { links.push({ kind: 'same', who: e.who, when: e.when }); nodes.push({ det: a.samples[0], label: `${a.camera} ${mmss(a.t0)}`, row: a.id }); }
  if (b) { links.push({ kind: 'machine' }); nodes.push({ det: b.samples[0], label: `${b.camera} ${mmss(b.t0)}`, row: b.id }); }
  if (membership && target) {
    links.push({ kind: 'different', who: who2, when: when(Date.now() - 3 * 3600000) });
    nodes.push({ det: target.thumbs[0], label: personName(target), row: null });
    links.push({ kind: 'new', text: T('d.new_same') });
  } else {
    links.push({ kind: 'new', text: T('d.new_different') });
  }
  const linkText = (l) => (l.kind === 'same' ? T('d.same', { who: l.who }) : l.kind === 'different' ? T('d.different', { who: l.who }) : l.kind === 'machine' ? T('d.machine') : l.text);
  const chain = h('div', { class: 'chain', role: 'group', 'aria-label': T('d.title') });
  nodes.forEach((n, k) => {
    chain.append(h('button', { type: 'button', class: `chain-node${n.mine ? ' mine' : ''}`, title: n.row !== null ? T('act.split') : '',
      onclick: () => { if (n.row !== null) { S.sel = new Set([n.row]); S.pending = { level: 'tracklet', action: 'split', target: null, chainPick: null, split: { row: n.row, marks: new Map() } }; updateSelection(); renderDock(); renderIdentityPanel(); } } },
    thumb(n.det), h('span', { class: 'muted' }, n.label)));
    const l = links[k];
    if (!l) return;
    const picked = p.chainPick === k;
    const link = h('button', { type: 'button', class: `chain-link ${l.kind}${picked ? ' picked' : ''}`, 'aria-pressed': String(picked), disabled: l.kind === 'machine' || l.kind === 'new' ? true : null,
      onclick: () => { p.chainPick = picked ? null : k; (p.level === 'identity' ? renderIdentityPanel : renderDock)(); document.querySelector('.pv-commit:not([disabled])')?.focus(); } },
    h('span', {}, linkText(l)), h('span', { class: 'line' }), h('span', {}, l.kind === 'machine' ? T('d.machine_note') : l.when || ''));
    chain.append(link);
  });
  // the loop closes back to the first node
  if (links.length > nodes.length - 1 && links[links.length - 1].kind === 'new') {
    chain.append(h('span', { class: 'chain-node mine back', 'aria-hidden': 'true' }, thumb(nodes[0].det), h('span', { class: 'muted' }, nodes[0].label)));
  }
  const box = h('div', { class: 'chain-box', role: 'group' },
    h('h4', {}, '⛔ ', T('d.title')), h('p', {}, T('d.how')), chain,
    p.chainPick !== null ? h('p', {}, T('d.picked', { link: linkText(links[p.chainPick]), when: links[p.chainPick].when })) : null);
  box.dataset.blocks = '1';
  box.dataset.pickText = p.chainPick !== null ? linkText(links[p.chainPick]) : '';
  return box;
}

// ------------------------------------------------------------------ the zooming split strip (and "over time")
const STRIP_N = 12;
function stripPanel(r, mode, split = null) {
  const panel = h('div', { class: `strip-panel${mode === 'look' ? ' look' : ''}` }, h('p', { class: 'muted' }, T('mock.loading')));
  const view = split ? (split.view = split.view || { lo: r.lo, hi: r.hi, stack: [] }) : { lo: r.lo, hi: r.hi, stack: [] };
  async function load() {
    let data;
    try {
      data = await get(`${recordingPath(S.ds, '/work/strip')}?tracklet=${r.tl}&lo=${view.lo}&hi=${view.hi}&n=${STRIP_N}`);
    } catch (_) { fill(panel, h('p', { class: 'error' }, T('sp.unavailable'))); return; }
    const dets = data.dets;
    if (split) split.last = data;
    const cells = [];
    dets.forEach((d, k) => {
      const c = cell(d.det, 'thumb', r.id);
      const li = h('li', { class: 'strip-cell' }, c);
      if (split && d.i > r.lo) {
        const badge = h('span', { class: 'badge warn' }, T('sp.marked'));
        const mark = h('button', { type: 'button', class: 'button small', title: T('sp.mark_title') }, T('sp.mark'));
        const paint = () => {
          const on = split.marks.has(d.det);
          li.classList.toggle('marked', on);
          mark.classList.toggle('primary', on);
          mark.setAttribute('aria-pressed', String(on));
          if (on) li.prepend(badge); else badge.remove();
        };
        mark.addEventListener('click', () => {
          if (split.marks.has(d.det)) split.marks.delete(d.det); else split.marks.set(d.det, { i: d.i, t: d.t, det: d.det });
          paint();
          split.refresh?.();
        });
        li.append(mark);
        paint();
      }
      cells.push(li);
      const next = dets[k + 1];
      if (next && next.i - d.i > 1) {
        cells.push(h('li', { class: 'strip-gap' }, h('button', { type: 'button', class: 'button small zoom', title: T('sp.zoom_title'),
          onclick: () => { view.stack.push([view.lo, view.hi]); view.lo = d.i; view.hi = next.i; load(); } }, '🔍', h('span', { class: 'small-text' }, T('sp.zoom', { count: next.i - d.i - 1 })))));
      }
    });
    const head = mode === 'look' ? T('sp.look', { camera: r.camera, from: mmss(r.t0), to: mmss(r.t1), dets: N('dets', r.n) })
      : T('sp.title', { camera: r.camera, from: mmss(r.t0), to: mmss(r.t1), dets: N('dets', r.n) });
    fill(panel,
      h('h4', {}, head),
      mode === 'split' ? h('p', { class: 'how' }, T('sp.how')) : null,
      h('div', { class: 'nav' },
        h('span', { class: 'muted' }, data.consecutive ? T('sp.consecutive', { from: clockText(dets[0].t, S.hz), to: clockText(dets[dets.length - 1].t, S.hz) })
          : T('sp.spread', { count: dets.length, from: clockText(dets[0].t, S.hz), to: clockText(dets[dets.length - 1].t, S.hz) })),
        view.stack.length ? h('button', { type: 'button', class: 'button small', onclick: () => { [view.lo, view.hi] = view.stack.pop(); load(); } }, T('sp.zoom_out')) : null,
        view.lo > r.lo || view.hi < r.hi ? h('button', { type: 'button', class: 'button small', onclick: () => { view.lo = r.lo; view.hi = r.hi; view.stack = []; load(); } }, T('sp.whole')) : null,
        mode === 'look' ? h('button', { type: 'button', class: 'button small', onclick: () => toggleLook(r.id) }, T('sp.close'), kbd('T')) : null),
      h('ol', { class: 'strip work-strip' }, cells));
  }
  load();
  return panel;
}
function splitPlan(p) {
  const sp = p.split;
  if (!sp || !sp.marks.size) return null;
  const row = rowById(sp.row);
  const marks = [...sp.marks.values()].sort((a, b) => a.i - b.i);
  const parts = [];
  let lo = row.lo;
  let t0 = row.t0;
  for (const m of marks) {
    parts.push({ lo, hi: m.i - 1, t0, t1: m.t - 1 });
    lo = m.i; t0 = m.t;
  }
  parts.push({ lo, hi: row.hi, t0, t1: row.t1 });
  for (const part of parts) part.n = part.hi - part.lo + 1;
  // FAKE: the part that stays is the largest (the server keeps the part the person's statements vouch for)
  const keep = parts.reduce((a, b) => (b.n > a.n ? b : a));
  return { row, marks, parts, keep };
}

// ------------------------------------------------------------------ commit (in this tab only)
async function commitPending(p) {
  const rows = p.level === 'tracklet' ? selRows() : [];
  const ids = rows.map((r) => r.id);
  const v = { count: rows.length, tracklets: N('tracklets', rows.length), dets: N('dets', sum(rows, (r) => r.n)), name: selfName(), target: personName(p.target) };
  const sc = S.scenario;
  const against = sc === 'c' || sc === 'c2' ? T('res.replaced', earlier()) : '';
  const chainNote = sc === 'd' && p.chainPick !== null ? (document.querySelector('.chain-box')?.dataset.pickText || '') : '';
  remember();
  let text = '';
  const at = ids[0] ?? 'identity';
  switch (p.action) {
    case 'not_this': {
      text = T('res.not_this', v);
      for (const r of rows) r.status = 'left';
      makeGroups(rows);
      break;
    }
    case 'belongs':
      text = p.target.kind === 'new' ? T('res.group_new', v) : T('res.belongs', v);
      for (const r of rows) r.status = 'gone';
      S.groups.push({ id: nextId++, rows: ids, options: [p.target], choice: 0, done: p.target, quiet: true });
      break;
    case 'not_person':
      text = T('res.not_person', v);
      for (const r of rows) r.status = 'gone';
      S.groups.push({ id: nextId++, rows: ids, options: [{ kind: 'not_person' }], choice: 0, done: { kind: 'not_person' }, quiet: true });
      break;
    case 'one_person':
      text = T('res.one_person', v);
      for (const r of rows) r.one = true;
      break;
    case 'not_sure':
      text = T('res.not_sure');
      break;
    case 'same_as':
      text = T('res.same_as', v);
      S.merged.push(p.target);
      break;
    case 'apart':
      text = T('res.apart', v);
      S.apart.push(p.target);
      break;
    case 'split': {
      const plan = splitPlan(p);
      if (!plan) return;
      text = T('res.split', { camera: plan.row.camera, from: mmss(plan.row.t0), to: mmss(plan.row.t1), parts: plan.parts.length });
      const at0 = S.rows.indexOf(plan.row);
      const made = [];
      for (const [k, part] of plan.parts.entries()) {
        let samples = [];
        try {
          const d = await get(`${recordingPath(S.ds, '/work/strip')}?tracklet=${plan.row.tl}&lo=${part.lo}&hi=${part.hi}&n=6`);
          samples = d.dets.map((x) => x.det);
          part.t0 = d.dets[0].t; part.t1 = d.dets[d.dets.length - 1].t;
        } catch (_) { samples = plan.row.samples.slice(0, 2); }
        made.push({ ...plan.row, id: 1e9 + nextId++, lo: part.lo, hi: part.hi, t0: part.t0, t1: part.t1,
          n: part.n, samples, status: part === plan.keep ? 'in' : 'left', part: k + 1 });
      }
      S.rows.splice(at0, 1, ...made);
      for (const m of made.filter((x) => x.status === 'left')) makeGroups([m]);
      S.result = { text: [text, against, chainNote && T('res.chain', { link: chainNote })].filter(Boolean).join(' '), at: made[0].id, undo: true };
      S.pending = null;
      S.sel.clear();
      build();
      focusGroup();
      return;
    }
    default: break;
  }
  S.result = { text: [text, against, chainNote && T('res.chain', { link: chainNote })].filter(Boolean).join(' '), at, undo: true };
  S.pending = null;
  S.sel.clear();
  build();
  if (p.action === 'not_this') focusGroup();
  else if (at !== 'identity') focusRow(rowsIn().find((r) => r.id === at)?.id ?? rowsIn()[0]?.id);
}

// FAKE: tracklets that leave together are grouped by track (the server groups by the links among them), and the
// suggestion is a real person seen at that time (the server will use where people stand in 3D)
function makeGroups(rows) {
  const byTrack = new Map();
  for (const r of rows) {
    const k = r.track ?? 0;
    if (!byTrack.has(k)) byTrack.set(k, []);
    byTrack.get(k).push(r);
  }
  for (const list of byTrack.values()) {
    const t0 = Math.min(...list.map((r) => r.t0));
    const t1 = Math.max(...list.map((r) => r.t1));
    const seen = new Set([S.identity, ...S.groups.flatMap((g) => g.options.filter((o) => o && o.id).map((o) => o.id))]);
    const pool = [...S.cands.suggested, ...S.people.filter((x) => x.t0 <= t1 && t0 <= x.t1)].filter((x) => !seen.has(x.id));
    const uniq = [];
    for (const x of pool) if (!uniq.some((u) => u.id === x.id)) uniq.push(x);
    const options = [...uniq.slice(0, 3).map((x) => ({ ...x, thumbs: x.thumbs || x.reps || [] })), { kind: 'new' }, { kind: 'unassigned' }];
    S.groups.push({ id: nextId++, rows: list.map((r) => r.id), t0, t1, options, choice: 0, done: null });
  }
}

function groupCard(g) {
  const rows = g.rows.map(rowById).filter(Boolean);
  const v = { count: rows.length, tracklets: N('tracklets', rows.length) };
  if (g.done) {
    if (g.quiet) return h('div', { class: 'result-gone' }, `${rows.map((r) => `${r.camera} ${span(r.t0, r.t1)}`).join(', ')} → ${g.done.kind === 'not_person' ? T('act.not_person') : personName(g.done)}`);
    const text = g.done.kind === 'new' ? T('res.group_new', v) : g.done.kind === 'unassigned' ? T('res.group_unassigned', v) : T('res.group', { ...v, target: personName(g.done) });
    return h('div', { class: 'result-gone' }, `${rows.map((r) => `${r.camera} ${span(r.t0, r.t1)}`).join(', ')} · ${text}`);
  }
  const best = g.options[g.choice];
  const select = h('select', { 'aria-label': T('grp.change'), onchange: (e) => { g.choice = Number(e.target.value); build(); focusGroup(); } },
    g.options.map((o, k) => h('option', { value: String(k) }, `${k + 1} · ${personName(o)}`)));
  select.value = String(g.choice);
  const card = h('div', { class: 'group-card', 'data-group': String(g.id), tabindex: '-1' },
    h('h4', {}, T('grp.title'), ' ', h('span', { class: 'muted' }, T('grp.group', { tracklets: N('tracklets', rows.length), from: mmss(g.t0), to: mmss(g.t1) }))),
    h('div', { class: 'group-body' },
      h('div', { class: 'crops' }, rows.flatMap((r) => r.samples.slice(0, rows.length > 2 ? 1 : 3).map((d) => cell(d, 'small', null)))),
      h('span', { class: 'arrow', 'aria-hidden': 'true' }, '→'),
      best && best.thumbs ? h('div', { class: 'target-crops' }, best.thumbs.slice(0, 2).map((d) => cell(d, 'small'))) : null,
      h('div', { class: 'sugg' },
        best && best.id !== undefined ? h('p', {}, T('grp.suggested', { target: personName(best) })) : h('p', {}, h('strong', {}, personName(best))),
        h('div', { class: 'row' },
          h('button', { type: 'button', class: 'button primary', onclick: () => confirmGroup(g) }, T('grp.confirm'), kbd('Enter')),
          h('span', { class: 'muted' }, T('grp.change')), select,
          h('span', { class: 'muted small-text' }, `1–${g.options.length}`)))));
  return card;
}
function activeGroup() { return S.groups.find((g) => !g.done); }
function focusGroup() {
  const g = activeGroup();
  for (const c of document.querySelectorAll('.group-card')) c.classList.toggle('active', g && c.dataset.group === String(g.id));
  if (!g) return;
  const card = document.querySelector(`.group-card[data-group="${g.id}"]`);
  card?.querySelector('.button.primary')?.focus({ preventScroll: true });
  card?.scrollIntoView({ block: 'nearest' });
}
function confirmGroup(g, choice = g.choice) {
  remember();
  g.choice = choice;
  g.done = g.options[choice];
  for (const id of g.rows) { const r = rowById(id); if (r) r.status = 'gone'; }
  const v = { count: g.rows.length, tracklets: N('tracklets', g.rows.length) };
  S.result = { text: g.done.kind === 'new' ? T('res.group_new', v) : g.done.kind === 'unassigned' ? T('res.group_unassigned', v) : T('res.group', { ...v, target: personName(g.done) }),
    at: g.rows[0], undo: true };
  build();
  focusGroup();
}

function resultLine() {
  const r = S.result;
  return h('div', { class: 'result', role: 'status' }, h('span', {}, '✓ ', r.text),
    r.undo && S.history.length ? h('button', { type: 'button', class: 'button', onclick: undo }, T('res.undo'), kbd('U')) : null);
}
function placeResult() {
  document.querySelectorAll('.result').forEach((n) => n.remove());
  if (!S.result) return;
  const line = resultLine();
  if (S.result.at === 'identity') { document.getElementById('id-panel')?.after(line); return; }
  const anchor = el.get(S.result.at);
  if (anchor) anchor.before(line); else document.getElementById('tl-list')?.prepend(line);
}

// ------------------------------------------------------------------ building the page
function build() {
  banner();
  const main = document.getElementById('main');
  const y = scrollY;
  fill(main, identityTool(), trackletTool());
  updateSelection();
  renderDock();
  renderIdentityPanel();
  scrollTo(0, y);
}

// ------------------------------------------------------------------ one keyboard scheme for all three tools
document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a' && !e.target.closest('input, textarea')) { e.preventDefault(); selectAllToggle(); }
    return;
  }
  if (e.target.closest && e.target.closest('input, textarea, select')) {
    if (e.key === 'Escape' && S.pending) { e.preventDefault(); cancelPending(); }
    return;
  }
  if (document.querySelector('dialog[open]')) return;
  if (vMenu && !vMenu.hidden) return; // the verdict menu handles its own keys
  const key = e.key;
  const lower = key.length === 1 ? key.toLowerCase() : key;
  const onButton = e.target.closest && e.target.closest('button');
  const g = activeGroup();
  const p = S.pending;

  if (key === '?') { e.preventDefault(); help(); return; }
  if (key === 'Escape') {
    if (S.renaming) return;
    if (p) { e.preventDefault(); cancelPending(); return; }
    if (S.look !== null) { e.preventDefault(); toggleLook(S.look); return; }
    if (S.sel.size) { e.preventDefault(); clearSelection(); return; }
    return;
  }
  if (/^[1-9]$/.test(key)) {
    const k = Number(key) - 1;
    const pickerBox = document.querySelector('[data-picker="1"]');
    if (pickerBox) { const b = [...pickerBox.querySelectorAll('.pick-list button')][k]; if (b) { e.preventDefault(); b.click(); } return; }
    const which = dock && dock.querySelector('.which');
    if (which) { const b = [...which.querySelectorAll('.which-item > button')][k]; if (b) { e.preventDefault(); b.click(); } return; }
    if (S.sel.size && k < ACTIONS.length) { e.preventDefault(); choose(ACTIONS[k][0]); return; }
    if (g && k < g.options.length) { e.preventDefault(); confirmGroup(g, k); return; }
    return;
  }
  if (key === 'Enter') {
    if (onButton) return; // a focused button does what it says (an image enlarges, Do it commits)
    const commit = document.querySelector('.pv-commit:not([disabled])');
    if (p && commit) { e.preventDefault(); commit.click(); return; }
    if (!p && g) { e.preventDefault(); confirmGroup(g); return; }
    const img = currentImage();
    if (img) { e.preventDefault(); img.querySelector('.crop-button')?.click(); }
    return;
  }
  if (key === 'ArrowDown' || key === 'ArrowUp') {
    const order = [...el.keys()];
    if (!order.length) return;
    e.preventDefault();
    const at = order.indexOf(S.focus);
    const next = order[Math.max(0, Math.min(order.length - 1, at < 0 ? 0 : at + (key === 'ArrowDown' ? 1 : -1)))];
    if (e.shiftKey) {
      if (S.anchor === null) S.anchor = S.focus ?? next;
      S.sel.add(next);
      if (S.focus !== null) S.sel.add(S.focus);
      selectionChanged();
    }
    focusRow(next);
    return;
  }
  if (key === 'ArrowLeft' || key === 'ArrowRight') {
    const row = S.focus !== null ? el.get(S.focus) : null;
    if (!row) return;
    const cells = [...row.querySelectorAll('.tl-crops .crop-button')];
    if (!cells.length) return;
    e.preventDefault();
    const at = cells.indexOf(document.activeElement);
    const next = cells[Math.max(0, Math.min(cells.length - 1, at < 0 ? 0 : at + (key === 'ArrowRight' ? 1 : -1)))];
    next.focus();
    return;
  }
  if (key === ' ' && e.target.classList && e.target.classList.contains('tl-row')) {
    e.preventDefault();
    clickRow(Number(e.target.dataset.row), { shiftKey: e.shiftKey });
    return;
  }
  const img = currentImage();
  switch (lower) {
    case 'a': e.preventDefault(); selectAllToggle(); break;
    case 'w': {
      const r = rowById(S.focus);
      if (r) { e.preventDefault(); selectMany(rowsIn().filter((x) => x.track === r.track).map((x) => x.id), e.shiftKey); }
      break;
    }
    case 'e': {
      const r = rowById(S.focus);
      if (r) { e.preventDefault(); selectMany(rowsIn().filter((x) => x.camera === r.camera).map((x) => x.id), e.shiftKey); }
      break;
    }
    case 'u': e.preventDefault(); undo(); break;
    case 'v': if (img) { e.preventDefault(); openVerdicts(img, img.querySelector('.v-btn')); } break;
    case ',': case '<': if (img) { e.preventDefault(); stepImage(img, e.shiftKey || key === '<' ? -10 : -1); } break;
    case '.': case '>': if (img) { e.preventDefault(); stepImage(img, e.shiftKey || key === '>' ? 10 : 1); } break;
    case 't': {
      const id = img && img.dataset.row ? Number(img.dataset.row) : S.focus;
      if (id !== null && rowById(id)) { e.preventDefault(); toggleLook(id); }
      break;
    }
    case 'i': if (S.focus !== null) { e.preventDefault(); toggleMore(S.focus); } break;
    case 'j': e.preventDefault(); chooseIdentity('same_as'); break;
    case 'x': e.preventDefault(); chooseIdentity('apart'); break;
    case 'r': e.preventDefault(); startRename(); break;
    default: break;
  }
});

// ------------------------------------------------------------------ start
async function start() {
  try { await loadCatalog(); } catch (_) { /* crop.js strings show as keys */ }
  setLanguage(params.get('lang') || browserLanguage(), false);
  if (params.get('scenario')) S.scenario = params.get('scenario');
  banner();
  const main = document.getElementById('main');
  if (!S.ds || !Number.isFinite(S.identity)) { fill(main, h('p', { class: 'error' }, T('mock.params'))); return; }
  fill(main, h('p', { class: 'muted' }, T('mock.loading')));
  try {
    const base = recordingPath(S.ds);
    const [person, people, cands] = await Promise.all([
      get(`${base}/person/${S.identity}?limit=200&per=6&statements=40`),
      get(`${base}/people?limit=150&sort=size`).catch(() => ({ people: [] })),
      get(`${base}/person/${S.identity}/candidates?limit=8`).catch(() => ({ suggested: [], people: [] })),
    ]);
    S.person = person;
    S.hz = person.timeline.hz || 10;
    S.seconds = person.timeline.seconds || 1;
    S.label = person.person.label || null;
    S.people = (people.people || []).filter((x) => x.id !== S.identity).map((x) => ({ ...x, thumbs: x.reps }));
    S.cands = cands;
    S.rows = person.tracklets.map((r) => ({ id: r.id, tl: r.id, lo: 0, hi: r.n - 1, camera: r.camera, t0: r.t0, t1: r.t1, n: r.n, track: r.track,
      origin: r.origin, samples: r.samples.map((s) => s.det), status: 'in', one: false }));
  } catch (err) {
    fill(main, h('p', { class: 'error' }, T('mock.load_error')), h('p', { class: 'muted' }, String(err.message || err)));
    return;
  }
  build();
}
start();

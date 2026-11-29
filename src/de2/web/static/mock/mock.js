// MOCK-UP (temporary, for the owner's approval): purity prompts (A) and look-alike suggestions (B), on real data.
// NOTHING IS SAVED: guard.js (imported first) lets only GET and POST edit/preview through.
// Built from the REAL tools (static/tools/*): image cells with their verdict keys, the viewer + edit bar, the person
// chooser, the preview line. What the server does not compute yet comes from data/<recording>.json, made read-only by
// the measurement script (scratchpad/measure/build_mock.py): the two-group split of each identity the purity rule
// flags (recording model, 2-means x minority share >= 0.4) and the look-alike sets of chosen flags (cos >= 0.75 and
// rel >= 0.10 pre-ticked, cos >= 0.5 listed). Simulated parts are marked FAKE below.
// URL: /static/mock/index.html?r=<recording>[&a=<identity>|&b=<small|big|novectors>]
import { blocked } from './guard.js';
import { LANGUAGES, language, loadCatalog, setLanguage, t } from '../i18n.js';
import { IMAGE_SIZES, imageSize, setImageSize } from '../crop.js';
import { clock, count, ctx, fill, get, h, kbd, loadCatalogue, nameOf, setContext, span, toast, typing } from '../tools/kit.js';
import { imageCell } from '../tools/detection.js';
import { host, viewerWithBar } from '../tools/someone.js';
import { neighboursPage, noData } from './neighbours.js';

const params = new URLSearchParams(location.search);
const recording = params.get('r') || 'golden_20250505071549_20250505080000@refix';
const main = document.getElementById('main');
let data = null;
let detachKeys = null;

// Notes on the cases, written by the builder after looking at them (not computed). FAKE: human judgement, by eye.
const NOTES = {
  'golden_20250505071549_20250505080000@refix': {
    a17: 'The reference (golden) agrees: the right group is reference person 3, the left one is someone else. A real mix-up.',
    a22: 'The reference (golden) agrees: two different people (reference 15 and 0). A real mix-up.',
  },
  felix_20251223173052_20251223183103: {
    a163: 'By eye: two different people (a man in a beanie and a dark tee; a woman in a white top). A real mix-up.',
    a65: 'By eye: probably ONE person (grey hoodie) seen from another camera through a rack - a false alarm. This is what an unneeded prompt costs.',
    a34: 'By eye: unclear - the same man may have put on a blue jacket at 2:54 (one person, two outfits), or it is another man. Today’s compare thumbnails show none of the right group.',
  },
};

// a refused write: the application's own error toast says "Mock-up: nothing is saved" (code mock.blocked)

async function boot() {
  await loadCatalog();
  setLanguage((() => { try { return localStorage.getItem('de2.language') || 'en'; } catch (_) { return 'en'; } })(), false);
  setContext({ recording, admin: false, user: null });
  const [people] = await Promise.all([get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null), loadCatalogue()]);
  setContext({ hz: (people && people.timeline && people.timeline.hz) || 10, seconds: (people && people.timeline && people.timeline.seconds) || 600 });
  data = await (await fetch(`/static/mock/data/${recording.replace('@', '_at_')}.json`)).json();
  // part C (neighbours check): computed for golden only (the owner's hand-marked runs are there)
  data.c = await fetch(`/static/mock/data/${recording.replace('@', '_at_')}.c.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  draw();
}

function header() {
  fill(document.getElementById('mock-banner'), h('span', {}, t('mock.banner')), h('small', {}, t('mock.banner_more')));
  const lang = h('select', { 'aria-label': t('lang.label') }, LANGUAGES.map((c) => h('option', { value: c, selected: c === language() }, t(`lang.${c}`))));
  lang.addEventListener('change', () => { setLanguage(lang.value); draw(); });
  const size = h('select', { 'aria-label': t('size.label') }, Object.keys(IMAGE_SIZES).map((c) => h('option', { value: c, selected: c === imageSize() }, t(`size.${c}`))));
  size.addEventListener('change', () => setImageSize(size.value));
  fill(document.getElementById('header'), h('div', { class: 'header-row' },
    h('div', { class: 'header-left' }, h('a', { class: 'brand', href: `/static/mock/index.html?r=${encodeURIComponent(recording)}` }, t('mock.title')), h('span', { class: 'recording-name' }, recording)),
    h('div', { class: 'header-right' }, h('label', { class: 'language' }, h('span', { class: 'muted small-text' }, t('size.label')), size), h('label', { class: 'language' }, lang))));
}

function draw() {
  if (detachKeys) { detachKeys(); detachKeys = null; }
  header();
  const a = params.get('a');
  const b = params.get('b');
  const cc = params.get('c');
  if (a) purityPage(data.purity.find((p) => String(p.identity) === a));
  else if (b) lookalikePage(data.lookalike.find((x) => x.case === b));
  else if (cc) { const c = data.c && data.c.cases.find((x) => x.case === cc); if (c) neighboursPage(main, c, link, keys); else noData(main); }
  else indexPage();
}
const link = (q) => `/static/mock/index.html?r=${encodeURIComponent(recording)}&${q}`;

function indexPage() {
  const note = NOTES[recording] || {};
  fill(main, h('div', { class: 'tools' },
    h('h1', {}, t('mock.title')), h('p', {}, t('mock.index_intro')), h('p', { class: 'muted small-text' }, t('mock.data_from', { when: data.computed })),
    h('h2', {}, t('mock.part_a')),
    h('div', { class: 'mock-cases' }, data.purity.map((p) => h('div', { class: 'mock-case' },
      h('a', { href: link(`a=${p.identity}`) }, nameOf({ identity: p.identity })), ' ',
      h('span', { class: 'muted small-text' }, t('mock.score', { score: p.score })),
      h('div', { class: 'small-text' }, `${count('dets', p.a.n)} | ${count('dets', p.b.n)}`, p.today_shows_b ? '' : ' · ', p.today_shows_b ? null : h('strong', {}, t('mock.today_no_b'))),
      note[`a${p.identity}`] ? h('div', { class: 'small-text' }, note[`a${p.identity}`]) : null))),
    h('h2', {}, t('mock.part_b')),
    h('div', { class: 'mock-cases' }, data.lookalike.map((x) => h('div', { class: 'mock-case' },
      h('a', { href: link(`b=${x.case}`) }, t(`mock.case.${x.case}`)), ' ',
      h('span', { class: 'muted small-text' }, `${nameOf({ identity: x.identity })} · ${x.flagged.camera} · ${count('tracklets', x.pre.length)} + ${x.list_total}`)))),
    h('h2', {}, t('mock.part_c')),
    data.c ? h('div', { class: 'mock-cases' }, data.c.cases.map((x) => h('div', { class: 'mock-case' },
      h('a', { href: link(`c=${x.case}`) }, t(`mock.c_case.${x.case}`)), ' ',
      h('span', { class: 'muted small-text' }, `${t(`mock.c_verdict.${x.verdict}`)} · ${x.camera} · ${count('dets', x.dets.length)}`))))
      : h('p', { class: 'muted' }, t('mock.c_nodata'))));
}

// a person's data as the server has it NOW, and which of the mock's tracklets are still in it
async function personNow(id, tracklets) {
  const p = await get(`/edit/person/${id}?per=6`, { quiet: true });
  const have = new Set(p.tracks.flatMap((tr) => tr.cameras.flatMap((c) => c.tracklets.map((x) => x.id))));
  return { p, missing: tracklets.filter((x) => !have.has(x)).length };
}

// ------------------------------------------------------------------ A. the purity prompt
async function purityPage(c) {
  if (!c) { indexPage(); return; }
  const name = nameOf({ identity: c.identity });
  const { p, missing } = await personNow(c.identity, [...c.a.tracklets, ...c.b.tracklets]).catch(() => ({ p: null, missing: 0 }));
  const i = data.purity.indexOf(c);
  const nextCase = data.purity[(i + 1) % data.purity.length];
  const total = Math.max(1, ctx.seconds * ctx.hz);
  // FAKE: the compare prompts waiting for this person are not computed by the server yet (the Engine would hold them)
  const waiting = null;
  const bothBar = h('div', { class: 'both-bar', 'aria-hidden': 'true' });
  const tl = new Map((p ? p.tracks.flatMap((tr) => tr.cameras.flatMap((cam) => cam.tracklets)) : []).map((x) => [x.id, x]));
  for (const [g, list] of [['a', c.a.tracklets], ['b', c.b.tracklets]]) {
    for (const id of list.slice(0, 1500)) {
      const x = tl.get(id);
      if (!x) continue;
      const s = h('span', { class: g });
      s.style.left = `${(100 * x.t0) / total}%`;
      s.style.width = `${(100 * Math.max(1, x.t1 - x.t0)) / total}%`;
      bothBar.append(s);
    }
  }
  const group = (g, cls, title) => h('section', { class: `grp ${cls}`, 'aria-label': title },
    h('h2', {}, title),
    h('div', { class: 'muted small-text' }, t('mock.group_facts', { span: span(g.t0, g.t1), cameras: count('cameras', g.cameras.length), tracklets: count('tracklets', g.tracklets.length), dets: count('dets', g.n) })),
    h('div', { class: 'muted small-text' }, g.cameras.join(', ')),
    h('div', { class: 'crops' }, g.thumbs.map((d) => imageCell(d, 'small'))),
    g.reference ? h('div', { class: 'small-text' }, t('mock.ref_says', { who: Object.entries(g.reference).map(([k, v]) => `#${k} × ${v}`).join(', ') || '–' })) : null);
  const says = h('div', { class: 'says-slot' });
  const toolSlot = h('div', { class: 'tool-slot' });
  const bTls = new Set(c.b.tracklets);
  const today = h('div', { class: 'today' }, h('h3', {}, t('mock.today_title', { name })),
    h('div', { class: 'crops' }, c.today_thumbs.map((d) => { const cell = imageCell(d, 'small'); return cell; })),
    h('p', { class: c.today_shows_b ? 'muted small-text' : 'warn' }, c.today_shows_b ? t('mock.today_has_b', { count: '≥ 1' }) : t('mock.today_no_b')));
  const note = (NOTES[recording] || {})[`a${c.identity}`];
  const answer = (kind) => {
    fill(toolSlot);
    if (kind === 'yes') { fill(says, h('div', { class: 'mock-says' }, '✓ ', t('mock.yes_records', { name }), ' ', h('a', { href: link(`a=${nextCase.identity}`) }, t('mock.next')))); return; }
    if (kind === 'unsure') { fill(says, h('div', { class: 'mock-says' }, t('mock.unsure_does', { name }), ' ', h('a', { href: link(`a=${nextCase.identity}`) }, t('mock.next')))); return; }
    if (kind === 'skip') { fill(says, h('div', { class: 'mock-says' }, t('mock.skip_does', { name }), ' ', h('a', { href: link(`a=${nextCase.identity}`) }, t('mock.next')))); return; }
    if (!p) return;
    // the REAL tracklet tool: the right group selected; "No" also chooses Not this person (preview, then "Where do these go?")
    fill(says, h('div', { class: 'mock-says' }, kind === 'no' ? t('mock.no_how', { count: c.b.tracklets.length }) : t('mock.some_how', { name })));
    const V = viewerWithBar(p, { compact: false });
    host(toolSlot, { identity: c.identity, viewer: () => V });
    fill(toolSlot, V.el);
    const ids = c.b.tracklets.filter((x) => V.byId(x));
    ids.slice(0, 20).forEach((x) => V.reveal(x, false));
    V.sel = new Set(ids);
    V.paintSelection();
    V.render && V.render();
    if (kind === 'no') V.bar.choose('not_this'); else V.bar.render();
    toolSlot.scrollIntoView({ block: 'start' });
  };
  fill(main, h('div', { class: 'tools work-page' },
    h('p', {}, h('a', { href: link('') }, '← ', t('mock.back'))),
    h('div', { class: 'flow', role: 'list', 'aria-label': t('mock.flow_title') },
      h('span', { class: 'step now', role: 'listitem' }, '1 ', t('mock.flow_1', { name })), h('span', { class: 'arrow' }, '→'),
      h('span', { class: 'step', role: 'listitem' }, '2 ', waiting ? t('mock.flow_2', { name, count: waiting }) : t('mock.flow_2_none', { name }))),
    h('p', { class: 'why-line muted' }, t('mock.why', { name })),
    h('div', { class: 'prompt' },
      h('h1', { class: 'question-text', tabindex: '-1' }, t('mock.question')),
      missing ? h('p', { class: 'warn' }, t('mock.changed', { count: missing })) : null,
      h('div', { class: 'groups2' }, group(c.a, 'a', t('mock.group_a', { name })), group(c.b, 'b', t('mock.group_b'))),
      bothBar,
      c.unmeasured.tracklets ? h('p', { class: 'muted small-text' }, t('mock.unmeasured', { count: c.unmeasured.tracklets, dets: c.unmeasured.n })) : null,
      h('p', { class: 'muted small-text' }, t('mock.score', { score: c.score })),
      note ? h('div', { class: 'mock-note' }, h('strong', {}, t('mock.case_note'), ': '), note) : null,
      today,
      says,
      h('div', { class: 'answer-bar' },
        h('button', { type: 'button', class: 'button big primary', onclick: () => answer('yes') }, kbd('Y'), t('mock.yes')),
        h('button', { type: 'button', class: 'button big', onclick: () => answer('no') }, kbd('X'), t('mock.no')),
        h('button', { type: 'button', class: 'button', onclick: () => answer('some') }, kbd('3'), t('mock.some')),
        h('button', { type: 'button', class: 'button', onclick: () => answer('unsure') }, kbd('4'), t('edit.tracklet.not_sure')),
        h('button', { type: 'button', class: 'button', onclick: () => answer('skip') }, kbd('N'), t('tools.work.skip'))),
      toolSlot)));
  keys((e) => {
    const k = (e.key || '').toLowerCase();
    if (e.target.closest && e.target.closest('.tool-slot')) return false; // the tool has its own keys
    const map = { y: 'yes', x: 'no', 3: 'some', 4: 'unsure', n: 'skip' };
    if (map[k]) { answer(map[k]); return true; }
    return false;
  });
}

// ------------------------------------------------------------------ B. look-alike suggestions
async function lookalikePage(x) {
  if (!x) { indexPage(); return; }
  const name = nameOf({ identity: x.identity });
  const { p, missing } = await personNow(x.identity, [x.flagged.tracklet, ...x.pre.map((y) => y.tracklet)]).catch(() => ({ p: null, missing: 0 }));
  const f = x.flagged;
  const toolSlot = h('div', { class: 'tool-slot' });
  fill(main, h('div', { class: 'tools person-page' },
    h('p', {}, h('a', { href: link('') }, '← ', t('mock.back'))),
    h('h1', {}, t(`mock.case.${x.case}`)),
    h('p', {}, t('mock.la_context', { name, camera: f.camera, span: span(f.t0, f.t1), dets: count('dets', f.n) })),
    h('p', { class: 'muted small-text' }, t('mock.la_flag_sim')),
    missing ? h('p', { class: 'warn' }, t('mock.changed', { count: missing })) : null,
    h('div', { class: 'crops' }, imageCell(f.det, 'thumb')),
    toolSlot));
  if (!p) return;
  const V = viewerWithBar(p, { compact: false });
  fill(toolSlot, V.el);
  // FAKE: the flag is simulated - the tool opens as someone.js opens it after "Someone else" (Not this person chosen)
  V.reveal(f.tracklet, true);
  V.bar.choose('not_this');
  const ticked = new Set(x.pre.map((y) => y.tracklet).filter((id) => V.byId(id)));
  const open = new Set();
  const sync = () => {
    V.sel = new Set([f.tracklet, ...ticked].filter((id) => V.byId(id)));
    V.paintSelection();
    if (V.bar.pending) V.bar.pending.server = undefined;
    V.bar.render();
  };
  // the panel lives in the edit bar, right under the selection line; redrawn whenever the bar is
  function panel() {
    const box = h('div', { class: 'la-panel', 'aria-live': 'polite' });
    if (!f.vectors) { box.append(h('p', { class: 'la-novec' }, t('mock.la_novec'))); return box; }
    const all = [...x.pre, ...x.list];
    if (!all.length) { box.append(h('p', { class: 'muted' }, t('mock.la_title_none', { name }))); return box; }
    const tickedItems = all.filter((y) => ticked.has(y.tracklet));
    box.append(h('h3', {}, t('mock.la_title', { count: x.pre.length + x.list_total })),
      h('p', { class: 'la-count' }, t('mock.la_count', { tracklets: count('tracklets', 1 + tickedItems.length), dets: count('dets', f.n + tickedItems.reduce((s, y) => s + y.n, 0)) })),
      h('button', { type: 'button', class: 'button small', disabled: !ticked.size, onclick: () => { ticked.clear(); sync(); } }, t('mock.la_untick')));
    if (x.guard) box.append(h('p', { class: 'warn' }, t('mock.la_guard', { name })));
    const item = (y, band) => h('li', { class: 'la-item' }, h('label', {},
      h('input', { type: 'checkbox', checked: ticked.has(y.tracklet), onchange: (e) => { if (e.target.checked) ticked.add(y.tracklet); else ticked.delete(y.tracklet); sync(); } }),
      imageCell(y.det, 'small', { row: y.tracklet }),
      h('span', {}, h('strong', {}, y.camera), ` ${span(y.t0, y.t1)} · ${count('dets', y.n)}`),
      h('span', { class: 'muted small-text' }, band ? t('mock.la_reason_band', { cos: y.cos.toFixed(2) }) : t('mock.la_reason', { cos: y.cos.toFixed(2) }))));
    if (x.pre.length) {
      box.append(h('p', { class: 'small-text' }, t('mock.la_pre', { name })));
      if (x.pre.length <= 12) box.append(h('ul', { class: 'la-list' }, x.pre.map((y) => item(y, false))));
      else {
        // hundreds: summarised per camera lane, each lane expandable, tickable as a whole
        const lanes = new Map();
        for (const y of x.pre) { if (!lanes.has(y.camera)) lanes.set(y.camera, []); lanes.get(y.camera).push(y); }
        for (const [cam, list] of [...lanes.entries()].sort((a, b) => b[1].length - a[1].length)) {
          const on = list.filter((y) => ticked.has(y.tracklet)).length;
          const all2 = h('input', { type: 'checkbox', checked: on === list.length, 'aria-label': t('mock.la_tick_lane', { camera: cam }),
            onchange: (e) => { for (const y of list) { if (e.target.checked) ticked.add(y.tracklet); else ticked.delete(y.tracklet); } sync(); } });
          all2.indeterminate = on > 0 && on < list.length;
          const lane = h('div', { class: 'la-lane' }, h('div', { class: 'la-lane-head' }, all2,
            h('span', {}, t('mock.la_lane', { camera: cam, tracklets: count('tracklets', list.length), dets: count('dets', list.reduce((s, y) => s + y.n, 0)) })),
            h('span', { class: 'crops' }, list.slice(0, 4).map((y) => imageCell(y.det, 'small', { row: y.tracklet }))),
            h('button', { type: 'button', class: 'linkish', 'aria-expanded': String(open.has(cam)), onclick: () => { if (open.has(cam)) open.delete(cam); else open.add(cam); V.bar.render(); } },
              open.has(cam) ? t('mock.la_hide') : t('mock.la_show'))));
          if (open.has(cam)) lane.append(h('ul', { class: 'la-list' }, list.map((y) => item(y, false))));
          box.append(lane);
        }
      }
    }
    if (x.list.length) {
      const band = h('details', { class: 'la-band' }, h('summary', {}, t('mock.la_band'), ` (${x.list.length})`),
        h('ul', { class: 'la-list' }, x.list.map((y) => item(y, !x.guard))),
        x.list_total > x.list.length ? h('p', { class: 'muted small-text' }, t('mock.la_band_more', { count: x.list_total - x.list.length })) : null);
      if (x.guard || !x.pre.length) band.open = true;
      box.append(band);
    }
    return box;
  }
  const inject = () => {
    const dock = V.el.querySelector('.dock');
    if (!dock || dock.querySelector('.la-panel') || dock.querySelector('.la-split-note')) return;
    const top = dock.querySelector('.dock-top');
    if (V.bar.pending && V.bar.pending.action === 'not_this') top.after(panel());
    else if (V.bar.pending && V.bar.pending.action === 'split') top.after(h('p', { class: 'la-split-note muted small-text' }, t('mock.la_split_note')));
  };
  new MutationObserver(inject).observe(V.el, { childList: true, subtree: true });
  sync();
  inject();
  keys(() => false);
}

// keys of the page (the tools' own keys - verdict letters, the chooser's digits - keep working)
function keys(fn) {
  const onKey = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e.target)) return;
    if (document.querySelector('dialog[open]')) return;
    if (e.target.closest && e.target.closest('.chooser, .dock')) return;
    if (fn(e)) e.preventDefault();
  };
  document.addEventListener('keydown', onKey);
  detachKeys = () => document.removeEventListener('keydown', onKey);
}

boot().catch((err) => { fill(main, h('p', { class: 'error' }, String(err && err.message ? err.message : err))); console.error(err, blocked); });

// MOCK-UP (temporary, for the owner's approval) - the DECIDED design of 2026-11-29: every suggestion is a
// PRE-SELECTION INSIDE A TOOL THAT ALREADY EXISTS, the person confirms or trims it; nothing new to learn.
//   C. neighbours check -> the SPLIT VIEW opens on the image's tracklet with the suggested stretch marked and painted;
//   B. look-alikes -> PRE-TICKED ROWS in the tracklet list of the viewer, one line in the edit bar;
//   A. purity -> an ordinary prompt that opens the PERSON VIEW with the suspect tracklets unfolded and pre-selected.
// NOTHING IS SAVED: guard.js (imported first) lets only GET and POST edit/preview through.
// Real: the people, crops, tracklets, the tools (viewer, edit bar, chooser, preview line, the split view's code), the
// server's split-parts suggestion and previews, the scores in data/*.json (measured read-only:
// scratchpad/measure/build_mock.py, neigh_cases2.py). FAKE (marked below): what the server does not do yet.
// URL: /static/mock/index.html?r=<recording>[&a=<identity>|&b=<small|big|novectors>|&c=<case>]
import { blocked } from './guard.js';
import { LANGUAGES, language, loadCatalog, setLanguage, t } from '../i18n.js';
import { IMAGE_SIZES, imageSize, setImageSize } from '../crop.js';
import { clock, count, ctx, fill, get, h, kbd, loadCatalogue, nameOf, preview, say, setContext, span, typing } from '../tools/kit.js';
import { imageCell } from '../tools/detection.js';
import { viewerWithBar } from '../tools/someone.js';
import { splitPreset } from './split_preset.js';

const params = new URLSearchParams(location.search);
const recording = params.get('r') || 'golden_20250505071549_20250505080000@refix';
const main = document.getElementById('main');
let data = null;
let detachKeys = null;
// B: the proposed caps on pre-ticked look-alikes (besides "never more than half of the person")
const PRE_MAX_TRACKLETS = 30;
const PRE_MAX_DETS = 5000;

// Notes on the cases, written by the builder after looking at them (not computed). FAKE: human judgement, by eye.
const NOTES = {
  'golden_20250505071549_20250505080000@refix': {
    a17: 'The reference (golden) agrees: the suspect tracklets are reference person 3, the rest someone else. A real mix-up.',
    a22: 'The reference (golden) agrees: two different people (reference 15 and 0). A real mix-up.',
  },
  felix_20251223173052_20251223183103: {
    a163: 'By eye: two different people (a man in a beanie and a dark tee; a woman in a white top). A real mix-up.',
    a65: 'By eye: probably ONE person (grey hoodie) seen from another camera through a rack - a false alarm.',
    a34: 'By eye: unclear - the same man may have put on a blue jacket at 2:54, or it is another man. Today’s compare thumbnails show none of the suspect tracklets.',
  },
};

async function boot() {
  await loadCatalog();
  setLanguage((() => { try { return localStorage.getItem('de2.language') || 'en'; } catch (_) { return 'en'; } })(), false);
  setContext({ recording, admin: false, user: null });
  const [people] = await Promise.all([get('/people?limit=1&min_clear=1000000000', { quiet: true }).catch(() => null), loadCatalogue()]);
  setContext({ hz: (people && people.timeline && people.timeline.hz) || 10, seconds: (people && people.timeline && people.timeline.seconds) || 600 });
  const stem = recording.replace('@', '_at_');
  data = await (await fetch(`/static/mock/data/${stem}.json`)).json();
  data.c = await fetch(`/static/mock/data/${stem}.c.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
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
  const c = params.get('c');
  if (a) purityPage(data.purity.find((p) => String(p.identity) === a));
  else if (b) lookalikePage(data.lookalike.find((x) => x.case === b));
  else if (c && data.c) neighboursPage(data.c.cases.find((x) => x.case === c));
  else indexPage();
}
const link = (q) => `/static/mock/index.html?r=${encodeURIComponent(recording)}${q ? `&${q}` : ''}`;
const back = () => h('p', {}, h('a', { href: link('') }, '← ', t('mock.back')));

function indexPage() {
  const note = NOTES[recording] || {};
  fill(main, h('div', { class: 'tools' },
    h('h1', {}, t('mock.title')), h('p', {}, t('mock.index_intro')), h('p', { class: 'mock-note' }, t('mock.principle')),
    h('h2', {}, t('mock.part_c')),
    data.c ? h('div', { class: 'mock-cases' }, data.c.cases.map((x) => h('div', { class: 'mock-case' },
      h('a', { href: link(`c=${x.case}`) }, t(`mock.c_case.${x.case}`)), ' ',
      h('span', { class: 'muted small-text' }, `${t(`mock.c_verdict.${x.verdict}`)} · ${x.camera} · ${x.stretch ? count('dets', x.stretch.n) : '1'}`))))
      : h('p', { class: 'muted' }, t('mock.c_nodata')),
    h('h2', {}, t('mock.part_b')),
    h('div', { class: 'mock-cases' }, data.lookalike.map((x) => h('div', { class: 'mock-case' },
      h('a', { href: link(`b=${x.case}`) }, t(`mock.case.${x.case}`)), ' ',
      h('span', { class: 'muted small-text' }, `${nameOf({ identity: x.identity })} · ${x.flagged.camera} · ${count('tracklets', x.pre.length)} + ${x.list_total}`)))),
    h('h2', {}, t('mock.part_a')),
    h('p', { class: 'muted' }, t('mock.a_machine')),
    h('div', { class: 'mock-cases' }, data.purity.map((p) => h('div', { class: 'mock-case' },
      h('a', { href: link(`a=${p.identity}`) }, nameOf({ identity: p.identity })), ' ',
      h('span', { class: 'muted small-text' }, t('mock.score', { score: p.score })),
      note[`a${p.identity}`] ? h('div', { class: 'small-text' }, note[`a${p.identity}`]) : null)))));
}

async function personNow(id, tracklets) {
  const p = await get(`/edit/person/${id}?per=6`, { quiet: true });
  const have = new Set(p.tracks.flatMap((tr) => tr.cameras.flatMap((c) => c.tracklets.map((x) => x.id))));
  return { p, missing: tracklets.filter((x) => !have.has(x)).length };
}
// mark rows of the viewer's tracklet list (re-applied after every render)
function markRows(V, classes) {
  const paint = () => {
    for (const [cls, ids] of Object.entries(classes)) {
      for (const id of ids) {
        const node = V.el.querySelector(`.trk-row[data-row="${id}"]`);
        if (node && !node.classList.contains(cls)) {
          node.classList.add(cls);
          if (!node.querySelector('.mock-tag')) node.append(h('span', { class: 'mock-tag small-text' }, t(`mock.tag.${cls}`)));
        }
      }
    }
  };
  new MutationObserver(paint).observe(V.el, { childList: true, subtree: true });
  paint();
}
// a line injected right under the edit bar's selection line, re-injected when the bar redraws
function barLine(V, make) {
  const inject = () => {
    const dock = V.el.querySelector('.dock');
    if (!dock || dock.querySelector('.mock-barline')) return;
    const el = make();
    if (!el) return;
    el.classList.add('mock-barline');
    dock.querySelector('.dock-top').after(el);
  };
  new MutationObserver(inject).observe(V.el, { childList: true, subtree: true });
  inject();
  // FAKE (workaround, reported): when the bar redraws while its preview is being fetched, the new preview slot stays
  // empty in the current edit bar; the mock asks the preview again
  setInterval(() => {
    const slot = V.el.querySelector('.dock .pending > .pv-slot');
    const p = V.bar && V.bar.pending;
    if (slot && !slot.childNodes.length && p && p.choice && p.server) V.bar.render();
  }, 1500);
}

// ------------------------------------------------------------------ C. neighbours check inside the split view
async function neighboursPage(c) {
  if (!c) { indexPage(); return; }
  const name = c.identity !== null ? nameOf({ identity: c.identity }) : t('mock.c_nobody');
  const verdict = t(`mock.c_verdict.${c.verdict}`);
  const seedT = c.t[c.seed_i];
  const slot = h('div', { class: 'tool-slot' });
  const owner = new Set(c.owner_marked || []);
  fill(main, h('div', { class: 'tools person-page' }, back(),
    h('h1', {}, t(`mock.c_case.${c.case}`)),
    h('p', {}, t('mock.c_context', { verdict, camera: c.camera, time: clock(seedT), name })),
    h('p', { class: 'muted small-text' }, t('mock.c_seed_sim')),
    h('div', { class: 'crops' }, imageCell(c.seed, 'thumb', { row: c.tracklet })),
    slot));
  const s = c.stretch;
  const vkey = { mixed: '!M', not_object: '!P', unusable: '!U' }[c.verdict];
  // no neighbour looks the same: the verdict applies to this one image at once (no view opens)
  if (!s) {
    const got = await preview({ level: 'detection', action: c.verdict, targets: [c.seed], accept: false });
    fill(slot, h('div', { class: 'mock-says' }, h('p', {}, t('mock.c_at_once')), got.preview ? h('p', { class: 'pv-will' }, say(got.preview.sentence)) : null));
    return;
  }
  // the whole tracklet looks like it
  if (s.lo === 0 && s.hi === c.n - 1) {
    const { p } = await personNow(c.identity, [c.tracklet]);
    const open = () => {
      const V = viewerWithBar(p, { compact: false, openTracks: [] });
      fill(slot, V.el);
      V.reveal(c.tracklet, true);
      V.bar.choose('not_person'); // the existing tracklet-level "Not a person" (real), pre-chosen
      barLine(V, () => h('p', { class: 'suggestion' }, '💡 ', t('mock.c_whole_like', { count: c.n })));
      V.el.querySelector('.dock')?.scrollIntoView({ block: 'nearest' });
    };
    if (c.preselect) { open(); return; }
    // over 300 images: offered, not pre-selected - the verdict stays on the one image unless the person takes it
    const got = await preview({ level: 'detection', action: c.verdict, targets: [c.seed], accept: false });
    fill(slot, h('div', { class: 'mock-says' }, h('p', {}, t('mock.c_offer_long', { count: c.n, from: clock(c.t0), to: clock(c.t1) })),
      got.preview ? h('p', { class: 'pv-will' }, say(got.preview.sentence)) : null,
      c.note ? h('p', { class: 'warn' }, t('mock.c_real_person')) : null,
      h('button', { type: 'button', class: 'button', onclick: open }, t('mock.c_take_offer', { count: c.n }))));
    return;
  }
  // a stretch: the split view on the tracklet, the stretch marked and painted
  const row = { id: c.tracklet, n: c.n, t0: c.t0, t1: c.t1, camera: c.camera, samples: [c.seed], track: 1 };
  const marks = [];
  if (s.lo > 0) marks.push({ det: c.dets[s.lo], i: s.lo, t: c.t[s.lo] });
  if (s.hi + 1 < c.n) marks.push({ det: c.dets[s.hi + 1], i: s.hi + 1, t: c.t[s.hi + 1] });
  const pad = Math.max(4, Math.round(s.n * 0.3));
  const make = () => splitPreset({ rows: [row], identity: c.identity !== null ? { id: c.identity, label: null } : null, rest: () => [],
    preset: c.preselect ? { marks, paint: vkey, window: { lo: Math.max(0, s.lo - pad), hi: Math.min(c.n - 1, s.hi + 1 + pad) }, dets: c.dets } : null,
    onDone: () => {}, onCancel: () => {} });
  const view = make();
  const ownerLine = owner.size ? (() => {
    const inside = c.dets.slice(s.lo, s.hi + 1).filter((d) => owner.has(d)).length;
    const ts = c.dets.map((d, i) => (owner.has(d) ? c.t[i] : null)).filter((x) => x !== null);
    return h('p', { class: 'mock-note' }, t('mock.c_owner_vs', { marked: owner.size, from: clock(Math.min(...ts)), to: clock(Math.max(...ts)), count: s.n, inside, extra: s.n - inside }));
  })() : null;
  fill(slot, h('p', { class: 'suggestion' }, '💡 ', t(`mock.c_reason.${c.verdict}`, { count: s.n, from: clock(c.t[s.lo]), to: clock(c.t[s.hi]) })),
    ownerLine, h('p', { class: 'muted small-text' }, t('mock.c_split_how')), h('section', { class: 'c-split' }, view));
  // on the strip: the images of the suggested stretch tinted, the owner's own hand marks, and the two marks named for
  // what they are here (FAKE: the real badge says "new person"; for a verdict stretch a mark is an end of the stretch)
  const inStretch = new Set(c.dets.slice(s.lo, s.hi + 1));
  const tag = () => {
    for (const cell of view.querySelectorAll('.strip .img-cell[data-det]')) {
      const d = Number(cell.dataset.det);
      cell.classList.toggle('c-in', c.preselect && inStretch.has(d));
      cell.classList.toggle('c-owner', owner.has(d));
    }
    for (const li of view.querySelectorAll('.strip-cell.marked')) {
      const badge = li.querySelector('.badge');
      const d = Number(li.querySelector('.img-cell')?.dataset.det);
      const want = d === c.dets[s.lo] ? t('mock.c_mark_start') : t('mock.c_mark_after');
      if (badge && badge.textContent !== want) badge.textContent = want;
    }
  };
  new MutationObserver(tag).observe(view, { childList: true, subtree: true });
  keys(() => false);
}

// ------------------------------------------------------------------ B. look-alikes = pre-ticked rows in the viewer
async function lookalikePage(x) {
  if (!x) { indexPage(); return; }
  const name = nameOf({ identity: x.identity });
  const f = x.flagged;
  const { p, missing } = await personNow(x.identity, [f.tracklet]).catch(() => ({ p: null, missing: 0 }));
  const slot = h('div', { class: 'tool-slot' });
  fill(main, h('div', { class: 'tools person-page' }, back(),
    h('h1', {}, t(`mock.case.${x.case}`)),
    h('p', {}, t('mock.la_context', { name, camera: f.camera, span: span(f.t0, f.t1), dets: count('dets', f.n) })),
    h('p', { class: 'muted small-text' }, t('mock.la_trigger')),
    missing ? h('p', { class: 'warn' }, t('mock.changed', { count: missing })) : null,
    slot));
  if (!p) return;
  const V = viewerWithBar(p, { compact: false, openTracks: [] });
  window.__mockV = V;
  fill(slot, V.el);
  // the strict set, best first, within the caps: never more than half the person, at most 30 tracklets / 5,000 dets
  const pre = [];
  let dets = 0;
  for (const y of (x.guard ? [] : x.pre)) {
    if (pre.length >= PRE_MAX_TRACKLETS || dets + y.n > PRE_MAX_DETS || !V.byId(y.tracklet)) continue;
    pre.push(y);
    dets += y.n;
  }
  const overCap = (x.guard ? [] : x.pre).filter((y) => !pre.includes(y));
  const band = [...overCap.slice(0, 0), ...x.list].filter((y) => V.byId(y.tracklet)).slice(0, 12);
  const ticked = new Set(pre.map((y) => y.tracklet));
  for (const id of [f.tracklet, ...pre.map((y) => y.tracklet), ...band.map((y) => y.tracklet)]) V.reveal(id, false);
  V.sel = new Set([f.tracklet, ...ticked]);
  V.paintSelection();
  V.bar.choose('not_this');
  markRows(V, { 'mock-sug': [...ticked], 'mock-band': band.map((y) => y.tracklet), 'mock-flag': [f.tracklet] });
  barLine(V, () => {
    if (!f.vectors) return h('p', { class: 'la-novec' }, t('mock.la_novec'));
    if (!x.pre.length && !x.list.length) return h('p', { class: 'muted' }, t('mock.la_title_none', { name }));
    const still = [...ticked].filter((id) => V.sel.has(id)).length;
    return h('div', { class: 'la-line' },
      h('span', {}, '💡 ', t('mock.la_added', { count: still, dets: count('dets', pre.filter((y) => V.sel.has(y.tracklet)).reduce((a, y) => a + y.n, 0)) })), ' ',
      h('span', { class: 'muted small-text' }, t('mock.la_reason_line', { name })), ' ',
      h('button', { type: 'button', class: 'button small', disabled: !still, onclick: () => {
        for (const id of ticked) V.sel.delete(id);
        V.paintSelection();
        if (V.bar.pending) V.bar.pending.server = undefined;
        V.bar.render();
      } }, t('mock.la_untick')),
      band.length ? h('div', { class: 'small-text' }, t('mock.la_band_rows', { count: band.length })) : null,
      overCap.length ? h('div', { class: 'small-text warn' }, t('mock.la_cap', { count: overCap.length, max: PRE_MAX_TRACKLETS, dets: PRE_MAX_DETS.toLocaleString() })) : null,
      x.guard ? h('div', { class: 'small-text warn' }, t('mock.la_guard', { name })) : null);
  });
  V.el.querySelector('.dock')?.scrollIntoView({ block: 'nearest' });
  keys(() => false);
}

// ------------------------------------------------------------------ A. purity = a prompt that opens the person view
async function purityPage(c) {
  if (!c) { indexPage(); return; }
  const name = nameOf({ identity: c.identity });
  const { p, missing } = await personNow(c.identity, c.b.tracklets).catch(() => ({ p: null, missing: 0 }));
  const i = data.purity.indexOf(c);
  const nextCase = data.purity[(i + 1) % data.purity.length];
  const says = h('div', { class: 'says-slot' });
  const slot = h('div', { class: 'tool-slot' });
  const note = (NOTES[recording] || {})[`a${c.identity}`];
  // cos between the two groups' mean appearance (1 - the separation the score used)
  const similar = (1 - c.sep).toFixed(2);
  fill(main, h('div', { class: 'tools work-page' }, back(),
    h('p', { class: 'muted small-text' }, t('mock.a_machine')),
    h('div', { class: 'prompt' },
      h('h1', { class: 'question-text', tabindex: '-1' }, t('mock.a_question')),
      h('p', { class: 'muted' }, t('mock.a_why', { name, tracklets: count('tracklets', c.b.tracklets.length) })),
      missing ? h('p', { class: 'warn' }, t('mock.changed', { count: missing })) : null,
      note ? h('div', { class: 'mock-note' }, h('strong', {}, t('mock.case_note'), ': '), note) : null,
      h('div', { class: 'answer-bar' },
        h('button', { type: 'button', class: 'button big', onclick: () => notThis() }, kbd('1'), t('edit.tracklet.not_this')),
        h('button', { type: 'button', class: 'button big primary', onclick: () => allThem() }, kbd('Y'), t('mock.a_all', { name })),
        h('button', { type: 'button', class: 'button', onclick: () => fill(says, h('div', { class: 'mock-says' }, t('mock.unsure_does', { name }))) }, kbd('4'), t('edit.tracklet.not_sure')),
        h('button', { type: 'button', class: 'button', onclick: () => { location.href = link(`a=${nextCase.identity}`); } }, kbd('N'), t('tools.work.skip'))),
      says, slot,
      h('div', { class: 'today' }, h('h3', {}, t('mock.today_title', { name })),
        h('div', { class: 'crops' }, c.today_thumbs.map((d) => imageCell(d, 'small'))),
        h('p', { class: c.today_shows_b ? 'muted small-text' : 'warn' }, c.today_shows_b ? t('mock.today_has_b', { count: '≥ 1' }) : t('mock.today_no_b'))))));
  if (!p) return;
  // the PERSON VIEW: everything folded, the suspect tracklets unfolded and pre-selected
  const V = viewerWithBar(p, { compact: false, openTracks: [] });
  fill(slot, V.el);
  const ids = c.b.tracklets.filter((x) => V.byId(x)).slice(0, 60);
  for (const id of ids) V.reveal(id, false);
  V.sel = new Set(ids);
  V.paintSelection();
  V.bar.render();
  markRows(V, { 'mock-sug': ids });
  function notThis() { V.bar.choose('not_this'); V.el.querySelector('.dock')?.scrollIntoView({ block: 'nearest' }); }
  function allThem() {
    // FAKE: "They are all <name>" - the record and the non-blocking warning the preview would show
    fill(says, h('div', { class: 'mock-says' },
      h('div', { class: 'against geometry' }, h('p', { class: 'warn' }, '⚠ ', t('mock.a_unlike', { similar }))),
      h('p', {}, t('mock.a_all_records', { name, tracklets: count('tracklets', ids.length) })),
      h('a', { href: link(`a=${nextCase.identity}`) }, t('mock.next'))));
  }
  keys((e) => {
    const k = (e.key || '').toLowerCase();
    if (k === '1') { notThis(); return true; }
    if (k === 'y') { allThem(); return true; }
    if (k === 'n') { location.href = link(`a=${nextCase.identity}`); return true; }
    return false;
  });
}

// keys of the page (the tools' own keys - verdict letters, the chooser's digits - keep working)
function keys(fn) {
  const onKey = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || typing(e.target)) return;
    if (document.querySelector('dialog[open]')) return;
    if (e.target.closest && e.target.closest('.chooser, .dock, .strip-panel')) return;
    if (fn(e)) e.preventDefault();
  };
  document.addEventListener('keydown', onKey);
  detachKeys = () => document.removeEventListener('keydown', onKey);
}

boot().catch((err) => { fill(main, h('p', { class: 'error' }, String(err && err.message ? err.message : err))); console.error(err, blocked); });

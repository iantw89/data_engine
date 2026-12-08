// The ONE person chooser (docs/REDESIGN.md 12.5): everywhere a person is picked.
// chooser({title, about: {tracklets, t0, t1, camera, exclude}, suggested, noNew, noUnknown, extras, picked, onPick,
//          onCancel, compact}) -> element (call .focusFirst() to put the keys in it)
// Order: the machine's suggestions as cards (3 thumbnails nearest the person's mean appearance, name, when seen, one
// plain reason; GET edit/suggest for the tracklets, unless `suggested` is given); "Show more" extends the ranked list
// with the people seen around that time (GET edit/people); search by name or number (server side, every identity);
// quick filters (seen at the same time / in this camera); then the fixed choices: `extras`, "A new person" ({kind:
// 'new'}: a separate identity the person may name, never suggested elsewhere) and "I don't know yet (leave
// unassigned)" ({kind: 'unknown'}: left as it is, for the machine's follow-up and a later prompt) - two different
// choices. Keys: 1-8 the visible cards (while the search box is empty), 9 a new person, 0 I don't know yet, + more,
// Esc cancel.
// The cards are drawn ONCE per opening, and a card once drawn never moves: the list is held (the placeholder
// "Thinking…") until both the suggestions (GET edit/suggest) and the people seen around that time (GET edit/people) are
// known, or SUGGEST_WAIT_MS has passed, then drawn in one go, suggestions first. What arrives later (a slow request,
// either one) never reorders a drawn card: a drawn card that turns out to be a suggestion gets its mark and reason in
// place; anyone new goes after the drawn cards (into a free card slot, else first behind "Show more"), and "N likely"
// counts them. A failed request counts as known (nothing to add). Typing a search shows its own answer meanwhile; an
// empty box shows the held list again. Only the person's own acts re-order: a quick filter (time, camera) starts the
// list afresh. A chooser closed meanwhile draws nothing more.
// A host takes its chooser through keptChooser(holder, key, options): while it stays open, the host drawing itself
// again gets the SAME element back (the search text, the focus, the lists already loaded and the order of the cards
// stay); a pick or a cancel closes it, so the next opening starts empty and asks afresh. A host that hides it any other
// way closes it with closeChooser(holder).
import { clock, count, fill, focusByKeyboard, get, h, kbd, nameOf, say, span, t, thumbImg } from './kit.js';
import { layer } from './keys.js';

const FIRST = 3;
const MORE = 6;
// The longest the list is held for the suggestions before what is known is drawn (owner's brief 2026-12-08, "about 1
// s"; a page wait, not a data threshold, so it lives here with the other page waits, as detection.js NEIGH_WAIT_MS).
// Not yet measured: GET edit/suggest's time on felix and golden is the open measurement (web README, Known issues).
const SUGGEST_WAIT_MS = 1000;

export function keptChooser(holder, key, options) {
  const kept = holder.keptChooser;
  if (kept && kept.key === key && !kept.el.closed) {
    // the host takes it out and puts it back: the control that had the keys gets them back once it is on the page again
    const a = document.activeElement;
    if (a && kept.el.contains(a)) queueMicrotask(() => { if (a.isConnected && (!document.activeElement || document.activeElement === document.body)) a.focus({ preventScroll: true }); });
    return kept.el;
  }
  const el = chooser(options);
  holder.keptChooser = { key, el };
  setTimeout(() => { if (el.isConnected && !el.closed) el.focusFirst(); }, 0); // (once, when it opens)
  return el;
}

export function closeChooser(holder) {
  if (holder.keptChooser) holder.keptChooser.el.closed = true;
}

function chooser(given) {
  // a pick or a cancel closes it (keptChooser then makes a new one the next time it is opened)
  const o = { ...given,
    onPick: (c) => { root.closed = true; given.onPick(c); },
    onCancel: given.onCancel ? () => { root.closed = true; given.onCancel(); } : null };
  const about = o.about || {};
  const exclude = new Set((about.exclude || []).map(Number));
  const st = { suggested: o.suggested || null, pool: [], poolTotal: 0, poolKnown: false, shown: FIRST, filters: { time: false, camera: false }, found: null,
    loading: !o.suggested, held: true, order: [] }; // (order: the identities of the cards drawn, in their places)
  const root = h('div', { class: `chooser${o.compact ? ' compact' : ''}`, role: 'group', 'aria-label': o.title });
  const input = h('input', { type: 'search', class: 'ch-search', placeholder: t('tools.ch.search'), 'aria-label': t('tools.ch.search') });
  const cards = h('div', { class: 'ch-cards' });
  const moreRow = h('div', { class: 'ch-more' });
  let visible = [];

  const chip = (k, label) => {
    const b = h('button', { type: 'button', class: 'chip', 'aria-pressed': 'false', onclick: () => {
      st.filters[k] = !st.filters[k];
      st.order = []; // (the person asked for another list: it is ranked afresh)
      b.setAttribute('aria-pressed', String(st.filters[k]));
      b.classList.toggle('on', st.filters[k]);
      loadPool(true);
    } }, label);
    return b;
  };
  const keep = (p) => p && !exclude.has(Number(p.identity));
  const pass = (p) => (!st.filters.time || about.t0 === undefined || (p.t0 <= about.t1 && about.t0 <= p.t1))
    && (!st.filters.camera || !about.camera || (p.cameras || []).includes(about.camera));
  function ranked() {
    const out = [];
    const seen = new Set();
    for (const p of [...(st.suggested || []).map((x) => ({ ...x, likely: true })), ...st.pool]) {
      if (!keep(p) || seen.has(p.identity) || !pass(p)) continue;
      seen.add(p.identity);
      out.push(p);
    }
    return out;
  }
  // the ranked list with the cards already drawn kept in their places, anyone new after them
  function arranged() {
    const list = ranked();
    const byId = new Map(list.map((p) => [p.identity, p]));
    const drawn = new Set(st.order);
    return [...st.order.filter((id) => byId.has(id)).map((id) => byId.get(id)), ...list.filter((p) => !drawn.has(p.identity))];
  }
  // the list is drawn once both are known (a failure counts as known), or when the wait is over
  function release() {
    if (!st.held) return;
    st.held = false;
    clearTimeout(holdTimer);
    draw();
  }
  const settled = () => { if (st.held && st.poolKnown && !st.loading) release(); else draw(); };
  function card(p, k) {
    const picked = o.picked && o.picked.identity === p.identity;
    return h('button', { type: 'button', class: `ch-card${p.likely ? ' likely' : ''}${picked ? ' picked' : ''}`, onclick: () => o.onPick({ kind: 'person', ...p }) },
      k < 8 ? kbd(String(k + 1)) : h('span', { class: 'kbd-space' }),
      h('span', { class: 'ch-thumbs' }, (p.thumbs || []).slice(0, o.compact ? 2 : 3).map((d) => thumbImg(d))),
      h('span', { class: 'ch-who' }, h('strong', {}, nameOf(p)), h('small', {}, `${span(p.t0, p.t1)} · ${count('cameras', (p.cameras || []).length)}`),
        h('small', { class: 'ch-why' }, p.why ? say(p.why) : t('tools.ch.seen_then', { from: clock(p.t0) }))));
  }
  function draw() {
    if (st.found) {
      visible = st.found.filter(keep).slice(0, 8);
      fill(cards, visible.length ? visible.map(card) : h('p', { class: 'muted' }, t('tools.ch.none')));
      fill(moreRow, st.foundTotal > 8 ? h('span', { class: 'muted' }, t('tools.ch.more_found', { count: st.foundTotal - 8 })) : null);
      return;
    }
    if (root.closed) return;
    if (st.held) { // nothing drawn yet: one placeholder, in the reserved card row (tools.css .ch-cards)
      visible = [];
      fill(cards, h('p', { class: 'muted ch-held' }, t('tools.thinking')));
      fill(moreRow);
      return;
    }
    const list = arranged();
    visible = list.slice(0, st.shown);
    st.order = visible.map((p) => p.identity);
    fill(cards, visible.length ? visible.map(card) : h('p', { class: 'muted' }, st.loading || !st.poolKnown ? t('tools.thinking') : t('tools.ch.none')));
    const rest = list.length - visible.length + Math.max(0, st.poolTotal - st.pool.length);
    fill(moreRow, st.loading && visible.length ? h('span', { class: 'muted small-text ch-thinking' }, t('tools.ch.thinking')) : null,
      rest > 0 ? h('button', { type: 'button', class: 'linkish', onclick: showMore }, t('tools.ch.show_more', { count: Math.min(MORE, rest), left: rest }), kbd('+')) : null,
      (st.suggested || []).length ? h('span', { class: 'muted small-text' }, t('tools.ch.counts', { likely: (st.suggested || []).filter(keep).length })) : null);
  }
  async function showMore() {
    st.shown += MORE;
    if (ranked().length < st.shown && st.pool.length < st.poolTotal) await loadPool(false);
    draw();
  }
  function poolQuery(offset) {
    const q = new URLSearchParams({ offset: String(offset), limit: '24' });
    if (exclude.size) q.set('exclude', [...exclude].join(','));
    // without a filter the pool is the people seen around that time (they are the likeliest), then everyone
    if (st.filters.time || (!st.filters.camera && about.t0 !== undefined && about.t0 >= 0)) {
      q.set('t0', String(Math.max(0, about.t0 - (st.filters.time ? 0 : 600))));
      q.set('t1', String(about.t1 + (st.filters.time ? 0 : 600)));
    }
    if (st.filters.camera && about.camera) q.set('camera', about.camera);
    return q;
  }
  async function loadPool(reset) {
    if (reset) { st.pool = []; st.poolTotal = 0; }
    const call = (st.poolCall = (st.poolCall || 0) + 1);
    try {
      const data = await get(`/edit/people?${poolQuery(st.pool.length)}`, { quiet: true });
      if (call !== st.poolCall) return; // (an older list's answer: a filter changed meanwhile)
      st.pool.push(...data.people);
      st.poolTotal = data.total;
    } catch (_) { /* the suggestions and the search still work */ }
    st.poolKnown = true;
    settled();
  }
  let timer = null;
  input.addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const q = input.value.trim();
      if (!q) { st.found = null; draw(); return; }
      const query = new URLSearchParams({ q, limit: '8' });
      if (exclude.size) query.set('exclude', [...exclude].join(','));
      // the answer to an older search (the box changed meanwhile) is dropped, a failed one too
      let data;
      try { data = await get(`/edit/people?${query}`, { quiet: true }); } catch (_) { data = { people: [], total: 0 }; }
      if (input.value.trim() !== q) return;
      st.found = data.people;
      st.foundTotal = data.total;
      draw();
    }, 180);
  });
  const fixed = h('div', { class: 'ch-fixed' },
    (o.extras || []).map((x, i) => h('button', { type: 'button', class: `button${o.picked && o.picked.kind === x.kind && o.picked.k === x.k ? ' primary' : ''}`, onclick: () => o.onPick(x) },
      x.key ? kbd(x.key) : null, x.text || nameOf(x))),
    o.noNew ? null : h('button', { type: 'button', class: `button${o.picked && o.picked.kind === 'new' ? ' primary' : ''}`, onclick: () => o.onPick({ kind: 'new' }) }, kbd('9'), t('tools.ch.new')),
    o.noUnknown ? null : h('button', { type: 'button', class: `button${o.picked && o.picked.kind === 'unknown' ? ' primary' : ''}`, onclick: () => o.onPick({ kind: 'unknown' }) }, kbd('0'), t('tools.ch.unknown')),
    o.onCancel ? h('button', { type: 'button', class: 'linkish', onclick: o.onCancel }, t('tools.cancel'), kbd('Esc')) : null);
  root.append(
    h('div', { class: 'ch-head' }, h('strong', {}, o.title), input,
      h('span', { class: 'chips' }, about.t0 !== undefined && about.t0 >= 0 ? chip('time', t('tools.ch.f_time')) : null,
        about.camera ? chip('camera', t('tools.ch.f_camera', { camera: about.camera })) : null)),
    cards, moreRow, fixed);
  // its keys (keys.js, scope chooser: while it is on the page they win over every tool's): 1-8 the visible cards and
  // + more while the search box is empty, 9 a new person, 0 I don't know yet, Esc cancel, ↓ from the search box
  const empty = () => !input.value;
  layer({ scope: 'chooser', el: root, keys: [
    { keys: ['1', '2', '3', '4', '5', '6', '7', '8'], label: 'help.keys.chooser', inInput: true,
      why: () => (empty() && st.held ? t('tools.ch.held') : null), // (while the list is held: said, not nothing)
      run: (e) => { if (!empty()) return false; const p = visible[Number(e.key) - 1]; if (p) o.onPick({ kind: 'person', ...p }); return true; } },
    { keys: ['9'], label: 'help.keys.chooser_new', inInput: true, run: () => { if (!empty() || o.noNew) return false; o.onPick({ kind: 'new' }); return true; } },
    { keys: ['0'], label: 'help.keys.chooser_unknown', inInput: true, run: () => { if (!empty() || o.noUnknown) return false; o.onPick({ kind: 'unknown' }); return true; } },
    { keys: ['+', '='], label: 'help.keys.chooser_more', inInput: true, why: () => (empty() && st.held ? t('tools.ch.held') : null), run: () => { if (!empty()) return false; showMore(); return true; } },
    { keys: ['Escape'], label: 'help.keys.esc', inInput: true, run: () => { if (!o.onCancel) return false; o.onCancel(); return true; } },
    { keys: ['ArrowDown'], label: null, inInput: true, run: (e) => { if (e.target !== input) return false; focusByKeyboard(cards.querySelector('button')); return true; } }, // (an arrow move: keyboard focus)
  ] });
  root.focusFirst = () => input.focus({ preventScroll: true });
  const holdTimer = setTimeout(release, SUGGEST_WAIT_MS);
  draw();
  loadPool(true);
  if (!o.suggested && about.tracklets && about.tracklets.length) {
    const q = new URLSearchParams({ tracklets: about.tracklets.slice(0, 500).join(',') });
    if (exclude.size) q.set('exclude', [...exclude].join(','));
    get(`/edit/suggest?${q}`, { quiet: true }).then((data) => { st.suggested = data.suggested; }).catch(() => { st.suggested = []; })
      .finally(() => { st.loading = false; settled(); });
  } else {
    st.loading = false;
  }
  return root;
}

// what a choice is called in a sentence
export function choiceName(c) {
  if (!c) return '';
  if (c.kind === 'new') return t('tools.ch.new');
  if (c.kind === 'unknown') return t('tools.ch.unknown');
  if (c.kind === 'stays') return t('tools.ch.stays', { name: nameOf(c.person) });
  return c.text || nameOf(c);
}

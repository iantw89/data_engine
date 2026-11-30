// The chain view (docs/REDESIGN.md 12.2 and 12.7): earlier answers that only TOGETHER contradict the answer being
// previewed (A = B, B = C, ... and now "the last is not the first"). The person decides which link is wrong (or, for a
// chain held through machine links, accepts the default: the machine's weakest links give way), so every LINK must be
// judgeable and every TRACKLET in it inspectable. chainView(item, memo, {onChange, onNode}) -> {el, ready}
// * the one-row diagram (chainlayout.js): tracklets and links, long chains collapsed; a tracklet opens its strip;
// * the links, one compact line each (all of them, however long the chain): which two tracklets, who said what and
//   when (or the machine's rule and its strength), and the link's own choice - "This one is wrong" for a person's
//   answer, "gives way by default" / "stays" for a machine link. Opening a link shows what it was based on (the
//   server's `basis`): the images that person SAW per side, where the answer was given, or the rule's anchor pair and
//   measurements; when they cannot be shown any more it says why, in words. Images load when the link opens (the batch
//   crop route first);
// * "Show this tracklet": a read-only strip of it (session.js lookStrip), inside the chain view; "Find it in the list"
//   where a viewer on the page lists it (registry.viewerHolding): the viewer reveals it, the pending edit and its
//   preview stay as they are, and "Back to your unsaved answer" (Esc) returns to the chain;
// * images here are for LOOKING (detection.js `look`): skeleton K, room view C, magnifier L, enlarge and , . work; a
//   verdict would be a second intention while this edit is pending (12.7: one pending edit), so the verdict keys say
//   so instead of acting;
// * keys (keys.js, scope `chain`, before the split session's and the edit bar's): S / Shift+S next / previous link, G
//   open / close the link in focus, Shift+G "this one is wrong" on it, Esc back one level (chainlayout.escLevel), else
//   the edit bar's Esc.
// `memo` (the pending edit's, kept across re-renders): picks, expanded (the diagram), open (links), strips, focus,
// returning (the person went to the list).
import { clock, ctx, fill, h, kbd, say, t, thumbImg, when } from './kit.js';
import { imageCell } from './detection.js';
import { chainKeep, chainLayout, escLevel, pairCaption, stepLink, whoGivesWay } from './chainlayout.js';
import { layer } from './keys.js';
import { viewerHolding } from './registry.js';
import { lookStrip } from './session.js';
import { warmCrops } from '../crop.js';

const WARM_WAIT_MS = 1500; // a link's images are drawn when the batch render answered, or after this at the latest
let seq = 0;

export function chainView(item, memo, { onChange, onNode } = {}) {
  memo.picks = memo.picks || new Set();
  memo.open = memo.open || new Set();
  memo.strips = memo.strips || [];
  memo.warm = memo.warm || new Set();
  memo.stripEls = memo.stripEls || new Map();
  memo.id = memo.id || `chain-${++seq}`;
  if (memo.focus === undefined) memo.focus = null;
  const links = item.links || [];
  const nodes = item.tracklets || [];
  const n = links.length;
  const picks = memo.picks;
  const machine = Boolean(item.machine);
  const picked = links.filter((l) => !l.new && !l.machine && picks.has(l.evidence));
  const ready = machine || picked.length > 0;
  const box = h('div', { class: `chain-box${ready ? ' open' : ''}`, role: 'group', 'aria-label': t('tools.pv.chain_title'), 'data-chain': memo.id });

  const nodeText = (k) => {
    const tl = nodes[k];
    return tl && tl.camera ? `${tl.camera} ${clock(tl.t0)}–${clock(tl.t1)}` : t('tools.pv.chain_unknown');
  };
  function pick(l) {
    if (!l || l.new || l.machine || !l.may_give_way) return false;
    if (picks.has(l.evidence)) picks.delete(l.evidence);
    else { if (machine) picks.clear(); picks.add(l.evidence); }
    if (onChange) onChange();
    return true;
  }
  function toggleStrip(k) {
    const key = nodes[k] ? nodes[k].tracklet : null;
    if (key === null) return;
    const at = memo.strips.indexOf(key);
    if (at >= 0) memo.strips.splice(at, 1); else memo.strips.push(key);
    draw();
    if (at < 0) box.querySelector(`.chain-strip[data-tl="${key}"]`)?.scrollIntoView({ block: 'nearest' });
  }
  function toggleLink(i, focus = true) {
    if (focus) memo.focus = i;
    if (memo.open.has(i)) { memo.open.delete(i); draw(); return; }
    memo.open.add(i);
    draw();
    if (!memo.warm.has(i)) { // the link's images: rendered on the server in one batch, then drawn
      const started = performance.now();
      const dets = basisDets(links[i]);
      Promise.race([warmCrops(ctx.recording, dets, 'small'), new Promise((r) => setTimeout(r, WARM_WAIT_MS))]).then(() => {
        memo.warm.add(i);
        memo.lastExpandMs = Math.round(performance.now() - started);
        if (box.isConnected) draw();
      });
    }
    box.querySelector(`.chain-li[data-link="${i}"]`)?.scrollIntoView({ block: 'nearest' });
  }

  // ---------------------------------------------------------------- the one-row diagram
  function diagram() {
    const row = h('div', { class: 'chain' });
    const node = (k, again) => {
      const tl = nodes[k];
      const det = tl && tl.dets && tl.dets[0] ? tl.dets[0].det : null;
      const shown = tl && memo.strips.includes(tl.tracklet);
      return h('button', { type: 'button', class: `chain-node${k === 0 ? ' mine' : ''}${again ? ' again' : ''}${shown ? ' shown' : ''}`,
        title: t(shown ? 'tools.chain.hide_tl' : 'tools.chain.show_tl'), 'aria-pressed': String(Boolean(shown)), onclick: () => toggleStrip(k) },
      det !== null ? thumbImg(det) : null,
      h('span', { class: 'muted' }, tl && tl.camera ? `${tl.camera} ${clock(tl.t0)}` : t('tools.pv.chain_unknown')),
      tl && tl.cut_from !== null && tl.cut_from !== undefined ? h('span', { class: 'muted' }, t('tools.pv.chain_cut_now')) : null,
      again ? h('span', { class: 'chain-again' }, t('tools.pv.chain_again')) : null);
    };
    const link = (l, i) => {
      const focus = memo.focus === i ? ' focus' : '';
      if (l.new) {
        return h('span', { class: `chain-link new${focus}` }, h('span', {}, l.relation === 'same' ? t('tools.pv.chain_new_same') : t('tools.pv.chain_new_different')),
          h('span', { class: 'line' }), h('span', {}, t('tools.pv.chain_yours')));
      }
      if (l.machine) {
        const gives = l.cut && !picked.length;
        const also = l.also || [];
        return h('span', { class: `chain-link machine${gives ? ' picked auto' : ''}${focus}` }, h('span', {}, t('tools.pv.chain_machine')),
          h('span', { class: 'line' }), h('span', {}, gives ? t('tools.pv.chain_machine_gives') : t('tools.pv.chain_machine_stays')),
          also.length ? h('span', { class: 'chain-also' }, t('tools.pv.chain_also', { count: also.length, rules: [...new Set(also.map((x) => x.rule))].join(', ') })) : null);
      }
      const on = picks.has(l.evidence);
      return h('button', { type: 'button', class: `chain-link ${l.relation}${on ? ' picked' : ''}${focus}`, 'aria-pressed': String(on), onclick: () => pick(l) },
        h('span', {}, l.relation === 'same' ? t('tools.pv.chain_same', { who: l.author }) : t('tools.pv.chain_different', { who: l.author })),
        h('span', { class: 'line' }), h('span', {}, l.ts ? when(l.ts) : ''));
    };
    for (const x of chainLayout(links, nodes.length, chainKeep(links, picks, memo.expanded))) {
      if (x.node !== undefined) row.append(node(x.node, x.again));
      else if (x.link !== undefined) row.append(link(links[x.link], x.link));
      else row.append(h('button', { type: 'button', class: 'chain-elided', onclick: () => { memo.expanded = true; draw(); } }, t('tools.pv.chain_elided', { count: x.elided })));
    }
    fitChain(row);
    return row;
  }

  // ---------------------------------------------------------------- the links, one line each
  function ruleWords(rule) {
    const key = `tools.chain.rule.${String(rule || '').replace(/:/g, '_')}`;
    const text = t(key, { rule });
    return text === key ? t('tools.chain.rule.machine', { rule }) : text;
  }
  function what(l) {
    if (l.new) return [h('strong', {}, t('tools.pv.chain_yours')), ': ', l.relation === 'same' ? t('tools.pv.chain_new_same') : t('tools.pv.chain_new_different')];
    if (l.machine) {
      const b = l.basis || {};
      return [t('tools.chain.machine_by', { rule: ruleWords(l.rule) }), b.strength ? h('span', { class: 'muted' }, ` · ${t(`tools.chain.strength.${b.strength}`)}`) : null];
    }
    return [h('strong', {}, l.relation === 'same' ? t('tools.chain.same_by', { who: l.author }) : t('tools.chain.diff_by', { who: l.author })),
      h('span', { class: 'muted' }, ` · ${l.ts ? when(l.ts) : ''}`)];
  }
  function choice(l, i) {
    if (l.new) return null;
    if (l.machine) {
      const gives = l.cut && !picked.length;
      return h('span', { class: `cl-machine${gives ? ' gives' : ''}` }, gives ? t('tools.chain.gives_default') : t('tools.pv.chain_machine_stays'));
    }
    if (!l.may_give_way) return null;
    const on = picks.has(l.evidence);
    return h('button', { type: 'button', class: `button small cl-wrong${on ? ' on' : ''}`, 'aria-pressed': String(on), onclick: () => { memo.focus = i; pick(l); } },
      on ? t('tools.chain.wrong_on') : t('tools.chain.wrong'), memo.focus === i ? kbd('Shift+G') : null);
  }
  function linkList() {
    return h('ol', { class: 'chain-links', 'aria-label': t('tools.chain.links_title') }, links.map((l, i) => {
      const open = memo.open.has(i);
      const on = !l.new && !l.machine && picks.has(l.evidence);
      return h('li', { class: `chain-li${memo.focus === i ? ' focus' : ''}${on ? ' picked' : ''}${l.new ? ' new' : ''}${l.machine ? ' machine' : ''}`, 'data-link': String(i) },
        h('div', { class: 'cl-line' },
          h('button', { type: 'button', class: 'linkish cl-toggle', 'aria-expanded': String(open), title: open ? t('tools.chain.hide') : t('tools.chain.show'),
            onclick: () => toggleLink(i) }, open ? '▾' : '▸', ` ${i + 1}. `, open ? t('tools.chain.hide') : t('tools.chain.show'), memo.focus === i ? kbd('G') : null),
          h('span', { class: 'cl-ends' }, `${nodeText(l.from)} ↔ ${nodeText(l.to)}`),
          h('span', { class: 'cl-what' }, what(l)),
          choice(l, i)),
        open ? evidence(l, i) : null);
    }));
  }

  // ---------------------------------------------------------------- a link's evidence
  function crops(list, i) {
    if (!memo.warm.has(i)) return h('span', { class: 'muted small-text' }, t('app.loading'));
    return h('span', { class: 'crops' }, list.map((x) => {
      const cell = imageCell(x.det, 'small', { look: true });
      if (x.here) { cell.classList.add('here'); cell.title = t('tools.chain.here'); }
      return cell;
    }));
  }
  function side(s, caption, i) {
    const more = (s.n || 0) - (s.seen || []).length;
    return h('figure', {}, h('figcaption', {}, caption), (s.seen || []).length ? crops(s.seen, i) : h('span', { class: 'muted small-text' }, '–'),
      more > 0 ? h('figcaption', { class: 'muted' }, t('tools.chain.more_seen', { count: more })) : null);
  }
  function missingLine(missing) {
    const kinds = Object.keys(missing || {});
    if (!kinds.length) return null;
    const count = kinds.reduce((a, k) => a + missing[k], 0);
    return h('p', { class: 'warn small-text' }, t('tools.chain.missing', { count, why: kinds.map((k) => t(`tools.chain.why.${k}`)).join(', ') }));
  }
  function ends(l) {
    return h('div', { class: 'cl-nodes' }, [l.from, l.to].map((k) => {
      const tl = nodes[k];
      const shown = tl && memo.strips.includes(tl.tracklet);
      return h('button', { type: 'button', class: 'button small', 'aria-pressed': String(Boolean(shown)), onclick: () => toggleStrip(k) },
        shown ? t('tools.chain.hide_tl') : t('tools.chain.show_tl'), `: ${nodeText(k)}`);
    }));
  }
  function evidence(l, i) {
    const b = l.basis || {};
    const out = h('div', { class: 'cl-evidence' });
    if (b.kind === 'statement') {
      const origin = b.origin === 'import' && b.task ? t('tools.chain.origin.import_task', { task: b.task }) : t(`tools.chain.origin.${b.origin}`);
      out.append(h('p', {}, h('strong', {}, b.author || l.author), ` · ${when(b.ts || l.ts)} · ${origin}`, b.said ? ` · ${say(b.said)}` : ''));
      if (l.other_author) out.append(h('p', { class: 'muted small-text' }, t('tools.chain.other_author', { who: b.author || l.author })));
      if (b.available) {
        const [a, c] = [b.sides[0] || { seen: [] }, b.sides[1] || { seen: [] }];
        out.append(h('div', { class: 'seen-pair' }, side(a, t('tools.chain.saw', { who: b.author || l.author }), i),
          side(c, b.relation === 'different' ? t('tools.chain.saw_diff') : t('tools.chain.saw_same'), i)));
      }
      const miss = missingLine(b.missing);
      if (miss) out.append(miss);
    } else if (b.kind === 'new') {
      if (b.available) {
        out.append(h('div', { class: 'seen-pair' }, side(b.sides[0], t('tools.chain.new_title'), i),
          side(b.sides[1], l.relation === 'different' ? t('tools.chain.saw_diff') : t('tools.chain.saw_same'), i)));
      }
    } else if (b.kind === 'machine') {
      out.append(machineLine(b, i, true));
      if ((b.also || []).length) {
        out.append(h('h5', {}, t('tools.chain.also_title')), h('ul', { class: 'cl-also' }, b.also.map((x) => h('li', {}, machineLine(x, i, false)))));
      }
    }
    if (!b.available && b.reason) out.append(h('p', { class: 'muted' }, t(b.reason)));
    out.append(ends(l));
    return out;
  }
  function machineLine(b, i, main) {
    const sentence = b.measured ? [say(b.measured), b.measured.values && b.measured.values.how ? ` ${t(`tools.chain.how.${b.measured.values.how}`)}` : '']
      : [main ? `${ruleWords(b.rule)} ` : '', h('span', { class: 'muted' }, t('tools.chain.not_kept'))];
    const cap = pairCaption(b);
    return h('div', { class: 'cl-machine-ev' },
      h('p', {}, main ? null : h('strong', {}, `${ruleWords(b.rule)}: `), ...sentence,
        b.strength ? h('span', { class: 'muted' }, ` · ${t(`tools.chain.strength.${b.strength}`)}`) : null,
        !main && b.cut !== undefined ? h('span', { class: 'muted' }, ` · ${b.cut ? t('tools.chain.gives_default') : t('tools.pv.chain_machine_stays')}`) : null),
      b.available ? h('figure', {}, crops(b.pair, i), cap ? h('figcaption', {}, say(cap)) : null)
        : (b.reason ? h('p', { class: 'muted small-text' }, t(b.reason)) : null),
      missingLine(b.missing));
  }

  // ---------------------------------------------------------------- a tracklet's strip
  function stripPanel(key) {
    const k = nodes.findIndex((x) => x.tracklet === key);
    if (k < 0) return null;
    const tl = nodes[k];
    const s = tl.strip;
    const V = s ? viewerHolding(s.tracklet) : null;
    let el = memo.stripEls.get(key);
    if (s && !el) {
      el = lookStrip({ id: s.tracklet, n: s.n, camera: s.camera, t0: s.t0, t1: s.t1 }, { look: true });
      memo.stripEls.set(key, el);
    }
    return h('div', { class: 'chain-strip', 'data-tl': String(key) },
      h('div', { class: 'cs-head' }, h('strong', {}, nodeText(k)),
        V ? h('button', { type: 'button', class: 'button small', onclick: () => find(s.tracklet) }, '↧ ', t('tools.chain.find')) : null,
        V && onNode ? h('button', { type: 'button', class: 'button small', onclick: () => onNode({ ...tl, tracklet: s.tracklet }) }, t('tools.pv.chain_node')) : null,
        h('button', { type: 'button', class: 'button small', onclick: () => toggleStrip(k) }, t('tools.chain.hide_tl'), kbd('Esc'))),
      s && s.part ? h('p', { class: 'muted small-text' }, t('tools.chain.strip_part', { from: clock(tl.t0), to: clock(tl.t1) })) : null,
      el || h('p', { class: 'muted' }, t('tools.pv.chain_unknown')));
  }
  function find(tracklet) {
    const V = viewerHolding(tracklet);
    if (!V) return;
    memo.returning = true;
    V.reveal(tracklet, false); // the viewer redraws; its edit bar (and this chain) are drawn again with the same memo
    showReturn(memo);
  }

  // ---------------------------------------------------------------- drawing, keys
  function how() {
    if (machine) return picked.length ? t('tools.pv.chain_instead', { count: picked.length }) : t('tools.pv.chain_how_machine');
    if (ready) return t('tools.pv.chain_picked', { count: picked.length });
    return t('tools.chain.blocking', { who: whoGivesWay(links).join(', ') || '–' });
  }
  function draw() {
    fill(box,
      h('h4', {}, machine ? '⛓ ' : '⛔ ', machine ? t('tools.pv.chain_title_machine') : t('tools.pv.chain_title')),
      h('p', {}, how()),
      diagram(),
      linkList(),
      memo.strips.map((key) => stripPanel(key)),
      h('p', { class: 'muted small-text chain-hint' }, t('tools.chain.keys'), ' · ', t('tools.chain.look_only')));
  }
  draw();

  if (memo.layer) memo.layer.remove();
  const focusLine = () => box.querySelector(`.chain-li[data-link="${memo.focus}"]`)?.scrollIntoView({ block: 'nearest' });
  memo.layer = layer({ scope: 'chain', el: box, keys: [
    { keys: ['S'], label: 'help.keys.chain_step', run: () => { if (!n) return false; memo.focus = stepLink(n, memo.focus, 1); draw(); focusLine(); return true; } },
    { keys: ['Shift+S'], label: 'help.keys.chain_step', run: () => { if (!n) return false; memo.focus = stepLink(n, memo.focus, -1); draw(); focusLine(); return true; } },
    { keys: ['G'], label: 'help.keys.chain_open', run: () => { if (!n) return false; if (memo.focus === null) memo.focus = stepLink(n, null, 1); toggleLink(memo.focus); return true; } },
    { keys: ['Shift+G'], label: 'help.keys.chain_pick', run: () => (memo.focus === null ? false : pick(links[memo.focus])) },
    { keys: ['Escape'], label: 'help.keys.chain_back', run: () => {
      const level = escLevel(memo);
      if (level === 'back') back(memo);
      else if (level === 'strip') { memo.strips.pop(); draw(); } else if (level === 'link') { memo.open.delete(memo.focus); draw(); } else if (level === 'links') { memo.open.clear(); draw(); } else return false;
      return true;
    } },
  ] });
  return { el: box, ready };
}

// the links' images (what an opened link draws)
function basisDets(l) {
  const b = (l && l.basis) || {};
  const out = [];
  for (const s of b.sides || []) for (const x of s.seen || []) out.push(x.det);
  for (const x of b.pair || []) out.push(x.det);
  for (const a of b.also || []) for (const x of a.pair || []) out.push(x.det);
  return out;
}

// "Back to your unsaved answer": one chip at the bottom of the window while the person looks at a chain's tracklet in
// the list; Esc or a click scrolls back to the chain (the edit bar's preview was never closed)
let chip = null;
let chipTimer = null;
function showReturn(memo) {
  if (!chip) {
    chip = h('div', { class: 'chain-return', role: 'status' });
    document.body.append(chip);
  }
  fill(chip, h('button', { type: 'button', class: 'button primary', onclick: () => back(memo) }, '↩ ', t('tools.chain.back'), kbd('Esc')));
  chip.hidden = false;
  clearInterval(chipTimer);
  chipTimer = setInterval(() => { // the answer was committed or cancelled meanwhile: nothing to go back to
    if (!document.querySelector(`.chain-box[data-chain="${memo.id}"]`)) { memo.returning = false; hideReturn(); }
  }, 1000);
}
function hideReturn() {
  clearInterval(chipTimer);
  if (chip) chip.hidden = true;
}
function back(memo) {
  memo.returning = false;
  hideReturn();
  const box = document.querySelector(`.chain-box[data-chain="${memo.id}"]`);
  if (!box) return;
  box.scrollIntoView({ block: 'center' });
  const focus = box.querySelector(`.chain-li[data-link="${memo.focus}"] .cl-toggle`) || box.querySelector('.cl-toggle');
  focus?.focus({ preventScroll: true });
}

// a chain is one row while it fits its box; when it does not (a long expanded chain, a narrow column) it is drawn as a
// column (.stacked) - never wrapped, which put a link at the end of a line and the tracklet it joins on the next one
function fitChain(row) {
  const fit = () => {
    if (!row.isConnected) return;
    row.classList.remove('stacked');
    if (row.scrollWidth > row.clientWidth + 1) row.classList.add('stacked');
  };
  requestAnimationFrame(fit);
  setTimeout(fit, 0); // also where no frame is drawn (a background tab): reading scrollWidth lays the row out
  row.addEventListener('load', fit, true); // images change the width as they arrive
  if (window.ResizeObserver) {
    let w = -1;
    const ro = new ResizeObserver(() => {
      if (!row.isConnected) { ro.disconnect(); return; }
      if (row.clientWidth !== w) { w = row.clientWidth; fit(); }
    });
    ro.observe(row);
  }
}

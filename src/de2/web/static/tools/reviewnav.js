// The review nav of "Look at these first" (the tracklets that agree least with the rest of the person: GET
// edit/agreement). A click on one of them starts it: a small floating bar that steps through the flagged tracklets
// (previous / next: each is revealed and selected, so every tool of the page acts on it as usual) and says one of them
// looks right.
//
// "Looks right" is the purity answer "They are all this person" for that one tracklet (tracklet all_this, a human
// statement): the images shown of it are linked to the person's summary images (the identity panel's, GET edit/thumbs)
// - the rest of the person the reader judged it against. The server then leaves it out of the list (looks.agreement:
// a flagged tracklet held by a human `same` is not listed). The other flagged tracklets are left open (left_open), so
// none of them is vouched for by a summary image that happens to lie in it. What stands against it (measured apart,
// a statement) is shown in the bar and needs the usual choice before anything is saved.
//
// States: off -> (click a flagged tracklet) on at k of n -> prev / next (on, another k) | looks right (saved: next
// open one, or off when none is left) | the person moves or splits a flagged tracklet with any other tool (it leaves
// the list: the bar follows) | x (off; the list stays) | the page leaves the person (the bar is inside the viewer and
// goes with it; a new person starts off).
import { commit, fill, get, h, nameOf, preview, say, t } from './kit.js';
import { againstView, previewButtons } from './preview.js';

const SUMMARY_K = 5; // the identity panel's summary images (tools/identity.js loadReps)

export function createReviewNav(V) {
  const N = { ids: null, at: null, busy: false, pv: null, el: h('div', { class: 'review-nav', role: 'region', 'aria-label': t('tools.rn.title') }) };

  const open = () => (N.ids || []).filter((id) => V.flagged.some((f) => f.tracklet === id));

  N.start = (id) => {
    V.filterOff('review'); // a review of the suspects shows every tracklet, and says so (viewer.js time filter)
    const flagged = V.flagged.map((f) => f.tracklet);
    // keep the order of the list as it was when the review started (a reload of the list does not reshuffle it)
    N.ids = N.ids ? [...N.ids, ...flagged.filter((x) => !N.ids.includes(x))] : flagged;
    N.at = id;
    N.pv = null;
  };
  N.stop = () => { N.ids = null; N.at = null; N.pv = null; V.render(); };
  N.reset = () => { N.ids = null; N.at = null; N.pv = null; };

  function go(step) {
    const list = open();
    if (!list.length) return N.stop();
    const all = N.ids;
    // from the current one (even when it just left the list) to the next open one in the review's order
    let i = all.indexOf(N.at);
    for (let n = 0; n < all.length; n += 1) {
      i = (i + step + all.length) % all.length;
      if (list.includes(all[i])) break;
    }
    N.at = all[i];
    N.pv = null;
    V.filterOff('review');
    V.reveal(N.at, true);
  }

  function seenOf(id) {
    const shown = [...V.el.querySelectorAll(`.img-cell[data-row="${id}"]`)].map((c) => Number(c.dataset.det)).slice(0, 6);
    return shown.length ? shown : V.byId(id).samples.slice(0, 1);
  }

  async function looksRight() {
    const id = N.at;
    const r = V.byId(id);
    if (!r || N.busy) return;
    N.busy = true;
    V.render();
    try {
      let rest = [];
      try {
        const got = await get(`/edit/thumbs?identities=${V.person.id}&k=${SUMMARY_K}`, { quiet: true });
        rest = ((got.people[String(V.person.id)] || {}).thumbs || []).map(Number);
      } catch (_) { rest = []; }
      const seen = seenOf(id);
      const mine = new Set(seen.concat(r.samples));
      rest = rest.filter((d) => !mine.has(d));
      const req = { level: 'tracklet', action: 'all_this', targets: [id], seen: { [id]: seen }, identity: V.person.id, rest,
        left_open: open().filter((x) => x !== id) };
      const got = await preview({ ...req, accept: false });
      if (got.error) { N.pv = { error: got.error }; return; }
      const save = async (accept) => {
        N.busy = true;
        V.render();
        const reply = await commit({ ...req, accept });
        N.busy = false;
        if (reply.error || reply.refused) { N.pv = { error: reply.error || { code: 'edit.stale' } }; V.render(); return; }
        V.flagged = V.flagged.filter((f) => f.tracklet !== id); // the server's list follows (loadAgreement after the reload)
        N.pv = null;
        if (open().length) go(1); else N.stop();
      };
      if ((got.preview.against || []).length || got.preview.blocked) {
        N.pv = { got: got.preview, save }; // the reader looks at what stands against it first
        return;
      }
      N.busy = false;
      await save(got.preview.accept && got.preview.accept.length ? got.preview.accept : false);
    } finally {
      N.busy = false;
      if (N.ids) V.render();
    }
  }

  // the bar, or null when the review is off or nothing is left (called by the viewer's render)
  N.view = () => {
    if (!N.ids) return null;
    const list = open();
    if (!list.length) { N.ids = null; N.at = null; return null; }
    const k = list.indexOf(N.at);
    const name = nameOf(V.person);
    const here = k >= 0;
    let panel = null;
    if (N.pv && N.pv.error) panel = h('p', { class: 'error small-text' }, t(N.pv.error.code, N.pv.error.values));
    else if (N.pv && N.pv.got) {
      const v = againstView(N.pv.got, {}, { onChange: () => {} });
      panel = h('div', { class: 'rn-pv', 'data-scroll': 'rn-pv' }, h('p', { class: 'pv-will' }, say(N.pv.got.sentence)), v.el,
        previewButtons({ view: v,
          onCommit: () => N.pv.save(v.accept.length ? v.accept : false), onCancel: () => { N.pv = null; V.render(); } }));
    }
    fill(N.el,
      h('div', { class: 'rn-row' },
        h('span', { class: 'rn-count' }, '⚑ ', here ? t('tools.rn.at', { k: k + 1, n: list.length }) : t('tools.rn.left', { count: list.length })),
        h('button', { type: 'button', class: 'button', title: t('tools.rn.prev'), 'aria-label': t('tools.rn.prev'), onclick: () => go(-1) }, '◀'),
        h('button', { type: 'button', class: 'button', title: t('tools.rn.next'), 'aria-label': t('tools.rn.next'), onclick: () => go(1) }, '▶'),
        h('button', { type: 'button', class: 'button primary', disabled: !here || N.busy || Boolean(N.pv && N.pv.got),
          title: t('tools.rn.looks_right_hint', { name }), onclick: looksRight }, '✓ ', t('tools.rn.looks_right', { name })),
        h('span', { class: 'rn-why muted', title: t('tools.rn.looks_right_hint', { name }) }, '?'),
        h('button', { type: 'button', class: 'linkish rn-close', title: t('tools.rn.close'), 'aria-label': t('tools.rn.close'), onclick: N.stop }, '×')),
      panel);
    return N.el;
  };

  return N;
}

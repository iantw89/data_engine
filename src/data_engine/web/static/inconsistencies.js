// Suspected inconsistencies (tasks/inconsistency.py): places where the answers given cannot all be right, or where
// something looks wrong. For everybody who may see a recording.
//
//   inconsistencySection(id)   the section of the task page: a count and the list; an item opens a compact view
//   /d/<id>/inconsistencies    the same list as a page of its own (linked from My work, People and the dashboard)
//
// Every item is a suspicion, never a fact. A verdict is a new answer of its own (the earlier answers are never
// edited); it can be taken back until a round has applied it.
import { h, setChildren, api, toast, setCrumbs, me } from './util.js';
import { t, extend } from './i18n.js';
import { panelFigure } from './runner.js';
import { clock } from './people.js';

extend({
  en: {
    'inc.title': 'Suspected inconsistencies', 'inc.none': 'Nothing looks inconsistent right now.',
    'inc.intro': 'Places where the answers given cannot all be right, or where something looks wrong. These are suspicions, not facts: open one, look at the images and say what you see. Your verdict is a new answer of its own; nothing that was said before is edited.',
    'inc.open': 'Look', 'inc.count': '{n} to look at', 'inc.count.1': '1 to look at', 'inc.chip': 'Suspected inconsistencies {n}',
    'inc.chipTitle': 'Answers that cannot all be right, and things that look wrong: open the list',
    'inc.kind.clash': 'Answers that cannot all be right', 'inc.kind.appearance': 'An answer that looks wrong',
    'inc.kind.same_time': 'Joined, but tracked at the same time', 'inc.kind.two_people': 'A track that may hold two people',
    'inc.kind.odd_crop': 'An image that looks like someone else',
    'inc.row.tracks': 'tracks {list}', 'inc.row.track': 'track {n}', 'inc.row.more': ' and {n} more',
    'inc.row.clashes': 'against {n} other answers', 'inc.row.clashes.1': 'against 1 other answer',
    'inc.row.looksSame': 'looks like the same person', 'inc.row.looksDifferent': 'looks like different people',
    'inc.row.overlap': 'together for {s}',
    'inc.why.clash': 'These answers cannot all be right: one says two tracks show different people, the others join the same tracks into one person. The answer shown first is the one that looks most likely to be wrong; the others are what it stands against.',
    'inc.why.appearance': 'Nothing contradicts this answer yet, but the images of its two sides look the other way to the computer.',
    'inc.why.same_time': 'Somebody joined these into one person, but both are tracked at the same time ({s}). Either they are two people and the join was wrong, or one person is being tracked twice.',
    'inc.why.two_people': 'The earlier images of this track (A) look unlike its later images (B). It may hold two people.',
    'inc.why.odd_crop': 'Image A looks unlike the other images of its track (B). It may show someone else.',
    'inc.said.same': 'said these show the same person', 'inc.said.different': 'said these show different people',
    'inc.said.flag': 'marked image 1 as someone else than 2', 'inc.who.you': 'You', 'inc.who.someone': 'A reviewer',
    'inc.waits': 'in effect here; the tracks change at the next round', 'inc.suspect': 'most likely wrong',
    'inc.looks.same': 'To the computer the two sides look like the same person.',
    'inc.looks.different': 'To the computer the two sides look like different people.',
    'inc.coexist': 'The two tracks are tracked at the same time.',
    'inc.moreImages': '+{n} not shown',
    'inc.opt.wrongSame': 'This was wrong: they are different people', 'inc.opt.wrongDifferent': 'This was wrong: it is the same person',
    'inc.opt.wrongFlag': 'This was wrong: image 1 is the same person', 'inc.opt.stands': 'Nothing is wrong with the first answer',
    'inc.opt.standsTime': 'It is one person, tracked twice', 'inc.opt.split': 'Two people: A and B are different',
    'inc.opt.standsTrack': 'It is one person', 'inc.opt.otherPerson': 'A is someone else', 'inc.opt.notPerson': 'A is not a person',
    'inc.opt.standsCrop': 'A is the same person as B', 'inc.opt.unsure': 'Not sure',
    'inc.opt.mixedTracklet': 'A tracklet here holds two people', 'inc.hint.mixedTracklet': 'Opens "one person all the way?" on the single-camera tracks with detections of both. Nothing is recorded until it is answered; this item waits for it. Where:',
    'inc.tracklets.opened': '{n} continuity question(s) opened for whoever answers them. This item waits for them.',
    'inc.hint.wrong': 'The answer is taken back and the opposite is recorded, for the images shown here.',
    'inc.hint.stands': 'Nothing is recorded. The item is not listed again.', 'inc.hint.unsure': 'Left for somebody else; not shown to you again.',
    'inc.readOnly': 'You can look at this; a verdict is not among your tasks on this recording right now.',
    'inc.recorded': 'Recorded. It takes effect with the next round.', 'inc.gone': 'This item is no longer listed.',
    'inc.pending': 'Verdicts in effect here (the tracks change at the next round; until then they can be taken back)', 'inc.undo': 'Take back', 'inc.close': 'Close',
    'inc.choice.wrong': 'an answer was called wrong', 'inc.choice.split': 'two people', 'inc.choice.other_person': 'someone else',
    'inc.choice.not_person': 'not a person', 'inc.choice.stands': 'nothing wrong', 'inc.choice.unsure': 'not sure',
    'inc.before': 'A: earlier', 'inc.after': 'B: later', 'inc.crop': 'A: the image', 'inc.others': 'B: the rest of the track',
  },
  es: {
    'inc.title': 'Posibles incoherencias', 'inc.none': 'Ahora mismo nada parece incoherente.',
    'inc.intro': 'Sitios donde las respuestas dadas no pueden ser todas ciertas, o donde algo parece estar mal. Son sospechas, no hechos: abre una, mira las imágenes y di lo que ves. Tu veredicto es una respuesta nueva; no se cambia nada de lo que se dijo antes.',
    'inc.open': 'Mirar', 'inc.count': '{n} por mirar', 'inc.count.1': '1 por mirar', 'inc.chip': 'Posibles incoherencias {n}',
    'inc.chipTitle': 'Respuestas que no pueden ser todas ciertas y cosas que parecen estar mal: abre la lista',
    'inc.kind.clash': 'Respuestas que no pueden ser todas ciertas', 'inc.kind.appearance': 'Una respuesta que parece equivocada',
    'inc.kind.same_time': 'Unidas, pero seguidas al mismo tiempo', 'inc.kind.two_people': 'Una pista que puede tener dos personas',
    'inc.kind.odd_crop': 'Una imagen que parece de otra persona',
    'inc.row.tracks': 'pistas {list}', 'inc.row.track': 'pista {n}', 'inc.row.more': ' y {n} más',
    'inc.row.clashes': 'contra otras {n} respuestas', 'inc.row.clashes.1': 'contra otra respuesta',
    'inc.row.looksSame': 'parece la misma persona', 'inc.row.looksDifferent': 'parecen personas distintas',
    'inc.row.overlap': 'juntas durante {s}',
    'inc.why.clash': 'Estas respuestas no pueden ser todas ciertas: una dice que dos pistas son de personas distintas y las otras unen esas mismas pistas en una sola persona. La respuesta que se muestra primero es la que parece más probablemente equivocada; las demás son con las que choca.',
    'inc.why.appearance': 'Nada contradice todavía esta respuesta, pero al ordenador las imágenes de sus dos lados le parecen lo contrario.',
    'inc.why.same_time': 'Alguien unió estas pistas en una persona, pero las dos se siguen al mismo tiempo ({s}). O son dos personas y la unión estaba mal, o se está siguiendo dos veces a una misma persona.',
    'inc.why.two_people': 'Las primeras imágenes de esta pista (A) no se parecen a las últimas (B). Puede tener dos personas.',
    'inc.why.odd_crop': 'La imagen A no se parece a las demás imágenes de su pista (B). Puede ser de otra persona.',
    'inc.said.same': 'dijo que es la misma persona', 'inc.said.different': 'dijo que son personas distintas',
    'inc.said.flag': 'marcó la imagen 1 como otra persona distinta de 2', 'inc.who.you': 'Tú', 'inc.who.someone': 'Alguien',
    'inc.waits': 'ya cuenta aquí; las pistas cambian en la próxima ronda', 'inc.suspect': 'la más probablemente equivocada',
    'inc.looks.same': 'Al ordenador los dos lados le parecen la misma persona.',
    'inc.looks.different': 'Al ordenador los dos lados le parecen personas distintas.',
    'inc.coexist': 'Las dos pistas se siguen al mismo tiempo.',
    'inc.moreImages': '+{n} sin mostrar',
    'inc.opt.wrongSame': 'Estaba mal: son personas distintas', 'inc.opt.wrongDifferent': 'Estaba mal: es la misma persona',
    'inc.opt.wrongFlag': 'Estaba mal: la imagen 1 es la misma persona', 'inc.opt.stands': 'La primera respuesta está bien',
    'inc.opt.standsTime': 'Es una persona, seguida dos veces', 'inc.opt.split': 'Dos personas: A y B son distintas',
    'inc.opt.standsTrack': 'Es una sola persona', 'inc.opt.otherPerson': 'A es otra persona', 'inc.opt.notPerson': 'A no es una persona',
    'inc.opt.standsCrop': 'A es la misma persona que B', 'inc.opt.unsure': 'No estoy seguro',
    'inc.opt.mixedTracklet': 'Un tracklet aquí tiene a dos personas', 'inc.hint.mixedTracklet': 'Abre "¿una sola persona todo el tiempo?" en los tracks de una cámara con detecciones de las dos. No se anota nada hasta que se responda; esto espera a esa respuesta. Dónde:',
    'inc.tracklets.opened': 'Se abrieron {n} preguntas de continuidad para quien las responda. Esto espera a esas respuestas.',
    'inc.hint.wrong': 'Se retira la respuesta y se anota lo contrario, para las imágenes que se ven aquí.',
    'inc.hint.stands': 'No se anota nada. No se vuelve a listar.', 'inc.hint.unsure': 'Queda para otra persona; a ti no se te vuelve a mostrar.',
    'inc.readOnly': 'Puedes mirarlo; dar un veredicto no está ahora entre tus tareas en esta grabación.',
    'inc.recorded': 'Anotado. Tendrá efecto en la próxima ronda.', 'inc.gone': 'Esto ya no está en la lista.',
    'inc.pending': 'Veredictos que ya cuentan aquí (las pistas cambian en la próxima ronda; hasta entonces se pueden retirar)', 'inc.undo': 'Retirar', 'inc.close': 'Cerrar',
    'inc.choice.wrong': 'una respuesta estaba mal', 'inc.choice.split': 'dos personas', 'inc.choice.other_person': 'otra persona',
    'inc.choice.not_person': 'no es una persona', 'inc.choice.stands': 'nada está mal', 'inc.choice.unsure': 'no estoy seguro',
    'inc.before': 'A: antes', 'inc.after': 'B: después', 'inc.crop': 'A: la imagen', 'inc.others': 'B: el resto de la pista',
  },
});

const tn = (key, n, values) => t(n === 1 ? `${key}.1` : key, { n, ...(values || {}) });
const when = (seconds) => (seconds ? new Date(seconds * 1000).toLocaleString() : '');
const duration = (s) => { const whole = Math.round(s); return s >= 60 ? `${Math.floor(whole / 60)} min ${whole % 60} s` : `${Math.round(s * 10) / 10} s`; };

function trackList(tracks) {
  const shown = (tracks || []).slice(0, 4).join(', ');
  const text = (tracks || []).length === 1 ? t('inc.row.track', { n: tracks[0] }) : t('inc.row.tracks', { list: shown });
  return text + ((tracks || []).length > 4 ? t('inc.row.more', { n: tracks.length - 4 }) : '');
}

function describe(item) {
  const parts = [trackList(item.tracks)];
  if (item.clashes) parts.push(tn('inc.row.clashes', item.clashes));
  if (item.looks) parts.push(t(item.looks === 'same' ? 'inc.row.looksSame' : 'inc.row.looksDifferent'));
  if (item.overlap_s) parts.push(t('inc.row.overlap', { s: duration(item.overlap_s) }));
  return parts.join(' - ');
}

// ------------------------------------------------------------------ one item, compact
function openItem(id, itemId, onDone) {
  const q = encodeURIComponent(id);
  const ctx = { id, context: false, lens: true, figures: new Set(), shift: 0 };  // what the runner's figures need
  const body = h('div', { class: 'inc-body' }, h('p', { class: 'muted' }, '...'));
  const close = () => { box.remove(); document.removeEventListener('keydown', onKey, true); for (const node of document.querySelectorAll('.lens')) node.remove(); };
  function onKey(e) {
    if (e.key !== 'Escape') return;
    const enlarged = document.querySelector('.overlay.lightbox');
    if (enlarged) return;  // the enlarged image is on top: it closes first (a click, or the runner's own Escape)
    e.stopPropagation(); close();
  }
  const box = h('div', { class: 'overlay inc-dialog', role: 'dialog', 'aria-label': t('inc.title'), onclick: (e) => { if (e.target === box) close(); } },
    h('div', { class: 'inc-card panel' }, body));
  document.addEventListener('keydown', onKey, true);
  document.body.append(box);

  const figures = (side, cls) => h('div', { class: `inc-strip ${cls || ''}` },
    (side.panels || []).map((panel) => panelFigure(ctx, panel, { lo: 300, hi: 640, cls: 'inc-fig' })),
    side.more ? h('span', { class: 'muted small inc-more' }, t('inc.moreImages', { n: side.more })) : null);

  async function send(item, choice, extra) {
    try {
      await api(`/api/datasets/${q}/inconsistencies/resolve`, { method: 'POST', body: { item: item.id, choice, ...(extra || {}) } });
      toast(t('inc.recorded'), 'ok'); close(); if (onDone) onDone();
    } catch (e) { toast(e.message, 'error'); }
  }

  async function askTracklets(item) {
    try {
      const result = await api(`/api/datasets/${q}/inconsistencies/resolve`, { method: 'POST', body: { item: item.id, choice: 'mixed_tracklet' } });
      if (result.answerable && result.tasks.length) { location.assign(`/d/${q}/tasks?task=${result.tasks[0]}`); return; }
      toast(t('inc.tracklets.opened', { n: result.tasks.length }), 'ok'); close(); if (onDone) onDone();
    } catch (e) { toast(e.message, 'error'); }
  }

  function draw(item) {
    const can = item.can_resolve;
    const button = (label, hint, onclick, cls) => h('button', { class: `btn ${cls || ''}`, type: 'button', title: hint, disabled: !can, onclick }, label);
    const rows = [];
    for (const answer of item.answers || []) {
      const who = answer.mine ? t('inc.who.you') : answer.by || t('inc.who.someone');
      const said = t(answer.flag ? 'inc.said.flag' : `inc.said.${answer.kind}`);
      const label = answer.kind === 'same' ? t('inc.opt.wrongSame') : answer.flag ? t('inc.opt.wrongFlag') : t('inc.opt.wrongDifferent');
      rows.push(h('section', { class: `inc-answer ${answer.suspect ? 'suspect' : ''} said-${answer.kind}` },
        h('div', { class: 'inc-answer-head' },
          h('strong', {}, `${who} ${said}`),
          answer.suspect && (item.answers || []).length > 1 ? h('span', { class: 'chip hot' }, t('inc.suspect')) : null,
          h('span', { class: 'muted small' }, [when(answer.when), answer.pending ? t('inc.waits') : ''].filter(Boolean).join(' - '))),
        h('div', { class: 'inc-sides' }, figures(answer.a, 'side-1'), h('div', { class: 'inc-vs' }, answer.kind === 'same' ? '=' : '≠'), figures(answer.b, 'side-2')),
        h('div', { class: 'inc-answer-foot' },
          h('span', { class: 'muted small' }, [answer.looks ? t(`inc.looks.${answer.looks}`) : '', answer.coexist ? t('inc.coexist') : '',
            answer.own !== undefined && answer.own !== null ? `(${answer.own} / ${answer.generic})` : ''].filter(Boolean).join(' ')),
          button(label, t('inc.hint.wrong'), () => send(item, 'wrong', { statement: answer.sid, shown: { a: answer.a.keys, b: answer.b.keys } }),
            answer.suspect ? 'primary' : ''))));
    }
    if (item.track_view) {
      const view = item.track_view;
      rows.push(h('section', { class: 'inc-answer' },
        h('div', { class: 'inc-sides' },
          h('div', {}, h('div', { class: 'muted small' }, t('inc.before')), figures(view.before, 'side-1')),
          h('div', { class: 'inc-vs' }, '?'),
          h('div', {}, h('div', { class: 'muted small' }, t('inc.after')), figures(view.after, 'side-2')))));
    }
    if (item.crop_view) {
      const view = item.crop_view;
      rows.push(h('section', { class: 'inc-answer' },
        h('div', { class: 'inc-sides' },
          h('div', {}, h('div', { class: 'muted small' }, t('inc.crop')), figures(view.crop, 'side-1')),
          h('div', { class: 'inc-vs' }, '?'),
          h('div', {}, h('div', { class: 'muted small' }, t('inc.others')), figures(view.others, 'side-2')))));
    }
    const foot = [];
    for (const option of item.options || []) {
      if (option.value === 'wrong') continue;  // offered with each answer
      const key = { stands: item.kind === 'same_time' ? 'standsTime' : item.kind === 'two_people' ? 'standsTrack' : item.kind === 'odd_crop' ? 'standsCrop' : 'stands',
        split: 'split', other_person: 'otherPerson', not_person: 'notPerson', unsure: 'unsure', mixed_tracklet: 'mixedTracklet' }[option.value];
      const hint = option.value === 'stands' ? t('inc.hint.stands') : option.value === 'unsure' ? t('inc.hint.unsure') : t('inc.hint.wrong');
      let extra = {};
      if (option.value === 'split') extra = { shown: { before: item.track_view.before.keys, after: item.track_view.after.keys } };
      if (option.value === 'other_person') extra = { shown: { others: item.crop_view.others.keys } };
      if (option.value === 'mixed_tracklet') {  // opens the continuity question(s): answered on the strip, not here
        const where = (item.tracklets || []).map((x) => `${x.camera} ${clock(x.from_s)}-${clock(x.to_s)}`).join(', ');
        foot.push(button(t('inc.opt.mixedTracklet'), `${t('inc.hint.mixedTracklet')} ${where}`, () => askTracklets(item)));
        continue;
      }
      foot.push(button(t(`inc.opt.${key}`), hint, () => send(item, option.value, extra),
        ['split', 'other_person'].includes(option.value) ? 'primary' : ''));
    }
    setChildren(body,
      h('div', { class: 'inc-head' },
        h('h2', {}, t(`inc.kind.${item.kind}`), ' ', h('span', { class: 'count' }, trackList(item.tracks))),
        h('button', { class: 'btn small', type: 'button', onclick: close }, t('inc.close'))),
      h('p', { class: 'inc-why' }, t(`inc.why.${item.kind}`, { s: duration(item.overlap_s || 0) })),
      rows,
      h('div', { class: 'inc-foot' }, can ? null : h('span', { class: 'muted' }, t('inc.readOnly')), foot));
  }

  api(`/api/datasets/${q}/inconsistencies/item?item=${encodeURIComponent(itemId)}`).then(draw).catch((e) => {
    setChildren(body, h('div', { class: 'error-box', role: 'alert' }, e.status === 404 ? t('inc.gone') : e.message),
      h('p', {}, h('button', { class: 'btn', type: 'button', onclick: close }, t('inc.close'))));
    if (onDone) onDone();
  });
}

// ------------------------------------------------------------------ the list
function listing(id, data, refresh) {
  const q = encodeURIComponent(id);
  const user = me();
  async function undo(mark) {
    try { await api(`/api/datasets/${q}/inconsistencies/${mark.task}/undo`, { method: 'POST' }); refresh(); } catch (e) { toast(e.message, 'error'); }
  }
  const rows = (data.items || []).map((item) => h('tr', { class: `inc-row kind-${item.kind}`, onclick: () => openItem(id, item.id, refresh) },
    h('td', {}, h('strong', {}, t(`inc.kind.${item.kind}`))),
    h('td', { class: 'small' }, describe(item)),
    h('td', { class: 'task-go' }, h('button', { class: 'btn small', type: 'button' }, t('inc.open')))));
  const pending = (data.pending || []).map((mark) => h('li', {},
    `${mark.mine ? t('inc.who.you') : mark.by || t('inc.who.someone')}: ${t(`inc.kind.${mark.kind}`)} (${trackList(mark.tracks)}) - ${t(`inc.choice.${mark.choice}`)} `,
    h('span', { class: 'muted small' }, when(mark.time)), ' ',
    mark.can_undo && data.can_resolve && (mark.mine || (user && user.role === 'admin'))
      ? h('button', { class: 'btn small', type: 'button', onclick: () => undo(mark) }, t('inc.undo')) : null));
  return [
    rows.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'task-list inc-list' }, h('tbody', {}, rows))) : h('p', { class: 'muted' }, t('inc.none')),
    pending.length ? [h('h3', {}, t('inc.pending')), h('ul', { class: 'review-marks' }, pending)] : null];
}

// The section of the task page: closed until asked for, with the count in its heading.
export function inconsistencySection(id) {
  const q = encodeURIComponent(id);
  const count = h('span', { class: 'count' }, '');
  const inner = h('div', { class: 'inc-section-body' });
  const node = h('details', { class: 'panel inc-section', id: 'inconsistencies' },
    h('summary', {}, h('strong', {}, t('inc.title')), ' ', count), h('p', { class: 'muted small' }, t('inc.intro')), inner);
  let last = null;
  const listeners = new Set();
  async function refresh() {
    let data;
    try { data = await api(`/api/datasets/${q}/inconsistencies`); } catch (_) { return; }  // an older server: no section
    node.hidden = false;
    count.textContent = tn('inc.count', data.count);
    const signature = JSON.stringify(data);
    if (signature !== last) { last = signature; setChildren(inner, listing(id, data, refresh)); }
    for (const listener of listeners) listener(data.count);
  }
  node.hidden = true;
  refresh();
  return { node, refresh, onCount: (listener) => listeners.add(listener), open: () => { node.open = true; node.scrollIntoView({ block: 'start' }); } };
}

// The same list as a page.
export async function renderInconsistencies(root, id) {
  const q = encodeURIComponent(id);
  const user = me();
  setCrumbs(user && user.role !== 'admin' ? [{ text: t('home.title'), href: '/' }, { text: t('inc.title') }]
    : [{ text: 'Datasets', href: '/' }, { text: id, href: `/d/${q}` }, { text: t('inc.title') }]);
  const page = h('div', { class: 'page dashboard inc-page' });
  root.replaceChildren(page);
  let last = null;
  async function refresh() {
    let data;
    try { data = await api(`/api/datasets/${q}/inconsistencies`); } catch (e) { setChildren(page, h('div', { class: 'panel error-box', role: 'alert' }, e.message)); return; }
    const signature = JSON.stringify(data);
    if (signature === last) return;
    last = signature;
    setChildren(page, h('h1', {}, t('inc.title'), ' ', h('span', { class: 'count' }, tn('inc.count', data.count))),
      h('p', { class: 'muted' }, t('inc.intro')), listing(id, data, refresh));
  }
  await refresh();
  const wanted = new URLSearchParams(location.search).get('item');
  if (wanted) openItem(id, wanted, refresh);
  setInterval(() => { if (!document.hidden && !document.querySelector('.inc-dialog')) refresh(); }, 10000);
}

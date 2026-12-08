// "Back to top": on a long page, a button floating at the top centre while the person scrolls UP - the way back to
// the page's head (the tabs, the person's timeline) without turning the wheel all the way. It appears on an upward
// scroll far from the top, stays TOP_STAY_MS after the scrolling stops (time to reach and click it; longer while the
// pointer or the keyboard is on it; its text is set each time it appears, in the language of that moment), and goes
// away at once on a downward scroll or near the top. Only the PERSON's scrolling counts - the wheel, a finger, the
// scrollbar: the window moved by a redraw that keeps its place (kit.keepPlace) neither shows nor hides it. Scrolling
// with the keyboard does not bring it (keys.js alone listens for keys, rule 4; Home is the keyboard's way to the top).
// One for the app.
import { h } from '../api.js';
import { t } from '../i18n.js';

const TOP_FAR = 1.5; // shown from this many window heights below the top
const TOP_STAY_MS = 4000;
const INPUT_MS = 700; // a scroll this soon after the person's input is theirs (a wheel's glide included)
let input = -Infinity; // when the person last did something that scrolls
let pressed = false; // a button is down (dragging the scrollbar)
const theirs = () => pressed || performance.now() - input <= INPUT_MS;
let way = 0; // which way that input scrolls: -1 up, 1 down, 0 either (a finger, the scrollbar)
const did = (w) => { input = performance.now(); way = w; };
window.addEventListener('wheel', (e) => did(Math.sign(e.deltaY)), { passive: true, capture: true });
window.addEventListener('touchmove', () => did(0), { passive: true, capture: true });
window.addEventListener('mousedown', () => { pressed = true; way = 0; }, true);
window.addEventListener('mouseup', () => { pressed = false; did(0); }, true);
let last = window.scrollY;
let timer = null;
let held = false; // the pointer or the keyboard is on it
const button = h('button', { type: 'button', class: 'button to-top', hidden: true,
  onclick: () => { window.scrollTo({ top: 0 }); hide(); } });
const label = () => { button.textContent = `↑ ${t('app.to_top')}`; };
function hide() { clearTimeout(timer); timer = null; if (button.contains(document.activeElement)) button.blur(); button.hidden = true; }
function later() { clearTimeout(timer); timer = setTimeout(() => { if (held) later(); else hide(); }, TOP_STAY_MS); }
for (const ev of ['pointerenter', 'focus']) button.addEventListener(ev, () => { held = true; });
for (const ev of ['pointerleave', 'blur']) button.addEventListener(ev, () => { held = false; if (!button.hidden) later(); });
window.addEventListener('scroll', () => {
  const y = window.scrollY;
  const up = y < last;
  const down = y > last;
  last = y;
  if (y < window.innerHeight * TOP_FAR) { hide(); return; }
  if (!theirs()) return;
  if (down && way >= 0) { hide(); return; } // (the window nudged down by a redraw during an upward glide: not theirs)
  if (!up || way > 0) return;
  if (button.hidden) { label(); button.hidden = false; }
  later();
}, { passive: true });
window.addEventListener('de2-routed', () => { last = window.scrollY; hide(); });
document.body.append(button);

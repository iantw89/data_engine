// Resting the pointer on a link to a person's page (any page: People's lanes, Person's "likeliest", the admin's
// lists...) prepares that page: its data is read (GET edit/person/{id}, handed to the Person page by prefetch.recall)
// and the images of its first view are hinted (prefetch.js), so the page opens without waiting for either. Its
// "Look at these first" list (GET edit/agreement, ~1 s the first time, then the server's cache) is asked for too.
import { api } from '../api.js';
import { hint, remember, remembered } from '../prefetch.js';

const REST_MS = 300; // the pointer resting this long on the link (passing over a list of names asks for nothing)
const PERSON_LINK = /^\/r\/([^/]+)\/people\/(\d+)$/;

export function personUrl(recording, id) { return `/api/r/${encodeURIComponent(recording)}/edit/person/${id}?per=6`; }

let timer = null;
document.addEventListener('pointerover', (event) => {
  if (event.pointerType !== 'mouse') return;
  const a = event.target.closest && event.target.closest('a[href]');
  if (!a) return;
  let url;
  try { url = new URL(a.href, location.href); } catch (_) { return; }
  const m = url.origin === location.origin && url.pathname.match(PERSON_LINK);
  if (!m || url.pathname === location.pathname) return;
  clearTimeout(timer);
  const leave = () => { clearTimeout(timer); a.removeEventListener('pointerleave', leave); };
  a.addEventListener('pointerleave', leave);
  timer = setTimeout(() => prepare(decodeURIComponent(m[1]), Number(m[2])), REST_MS);
});

// (also for a button that opens a person in place: People's "Closer")
export async function prepare(recording, id) {
  const url = personUrl(recording, id);
  if (remembered(url)) return;
  const read = api(url, { quiet: true });
  remember(url, read);
  try {
    const data = await read;
    api(`/api/r/${encodeURIComponent(recording)}/edit/agreement?identity=${id}`, { quiet: true }).catch(() => {});
    const { firstImages } = await import('./viewer.js'); // (the tools load with the first page that uses them)
    hint(recording, `link:${id}`, firstImages(data));
  } catch (_) { /* the page reads it again */ }
}

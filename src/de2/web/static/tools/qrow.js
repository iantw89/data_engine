// The rules of the Person page's 3D row and its time filter (docs/REDESIGN.md 12.5.3), as plain functions so they are
// checked without a browser (tests_de2/test_quality_page.py runs them in node). The drawing is tools/sight.js, the
// filter's list and chip tools/viewer.js, the wiring tools/identity.js.

// de2.quality: the 3D row's kinds 1..5 (0: the person has no detection then); stretches name them
export const KINDS = [null, 'agree', 'two', 'mismatch', 'nomeet', 'one'];

// the run [t0, t1, ...] of sorted, disjoint `runs` that holds `instant`, or null
export function runAt(runs, instant) {
  let lo = 0;
  let hi = runs.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (runs[m][1] < instant) lo = m + 1; else hi = m; }
  return lo < runs.length && runs[lo][0] <= instant ? runs[lo] : null;
}

// What a click on the 3D row at `instant` opens: nothing on green or where the person is not seen (the click then only
// moves the slider); else the listed stretch of the kind drawn there (bridged over short interruptions; a mismatch
// names its camera and tracklet), else the drawn run itself (the cameras don't meet: never listed, still clickable).
export function stretchAt(q, instant) {
  if (!q) return null;
  const run = runAt(q.kinds, instant);
  const kind = run ? KINDS[run[2]] : null;
  if (!kind || kind === 'agree') return null;
  const s = q.stretches.find((x) => x.kind === kind && x.t0 <= instant && instant <= x.t1);
  return s || { kind, t0: run[0], t1: run[1] };
}

// The time filter: null (off) | {mode: 'instant', t} | {mode: 'span', t0, t1, ...}. The design's state table:
//   event \ state          off                  instant              span
//   slider moved           off (nothing)        instant at t         instant at t
//   toggle (the list header's button: shown only while off)
//                          instant at t         off                  off
//   chip "Show all"        -                    off                  off
//   a stretch clicked      span                 span                 the new span
//   review of suspects     off                  off (said)           off (said)
//   commit / undo / change kept                 kept (re-counted)    kept
//   gap panel opened       unchanged            unchanged            unchanged
//   navigate away and back off (page state is not kept: a new page starts off)
export function nextFilter(f, ev) {
  switch (ev.type) {
    case 'slider': return f ? { mode: 'instant', t: ev.t } : null;
    case 'toggle': return f ? null : { mode: 'instant', t: ev.t };
    case 'show_all':
    case 'review': return null;
    case 'stretch': return { mode: 'span', t0: ev.t0, t1: ev.t1, why: ev.why || null, action: ev.action || null };
    default: return f; // a commit, an undo, a change elsewhere, the gap panel: the filter stays as it is
  }
}

// The gaps of a person's timeline and the gap panel's choice among them ("What might be missing?", tools/identity.js),
// as plain functions so the rules are checked without a browser (tests_de2/test_gap_nav.py).
// * A gap is a stretch of more than one second (hz instants) where the person has no track: between two of its tracks,
//   before its first or after its last (from the recording's start, to its end). Overall, not per camera: a track
//   holds every camera's tracklets. Tracks themselves already join stretches apart by at most config.TRACK_GAP_S.
// * The list is in time order; previous / next move along it and stop at its ends (no wrap).
// * The panel opens at the longest gap inside the time the person is seen (between two tracks), or the longest of all
//   when there is none inside: where something is most likely missing. From there it moves in time order.
// * After a change (an answer, an undo, a change made elsewhere) the list is computed again and the selection follows
//   the gap it was on: the gap overlapping it most (it may have shrunk or split), else the first gap after where it
//   started, else the last one; none when the person has no gap left.

export function gapList(tracks, total, hz) {
  const list = [...tracks].sort((a, b) => a.t0 - b.t0);
  const out = [];
  const end = Math.max(1, Math.round(total));
  let at = 0;
  for (const tr of list) {
    if (tr.t0 - at > hz) out.push({ t0: at, t1: tr.t0 });
    at = Math.max(at, tr.t1);
  }
  if (end - at > hz) out.push({ t0: at, t1: end });
  return out;
}

// the index the panel opens at (-1: no gap)
export function defaultGap(list, total) {
  const end = Math.max(1, Math.round(total));
  const all = list.map((_, i) => i);
  const inner = all.filter((i) => list[i].t0 > 0 && list[i].t1 < end);
  const len = (i) => list[i].t1 - list[i].t0;
  return (inner.length ? inner : all).reduce((best, i) => (best < 0 || len(i) > len(best) ? i : best), -1);
}

// the index of the gap that follows `was` ({t0, t1}) in a recomputed list (-1: none left)
export function reselect(list, was) {
  if (!list.length) return -1;
  if (!was) return -1;
  let best = -1;
  let most = 0;
  list.forEach((g, i) => {
    const overlap = Math.min(g.t1, was.t1) - Math.max(g.t0, was.t0);
    if (overlap > most) { most = overlap; best = i; }
  });
  if (best >= 0) return best;
  const after = list.findIndex((g) => g.t0 >= was.t0);
  return after >= 0 ? after : list.length - 1;
}

// one step along the list (-1 at its ends)
export function step(list, i, dir) {
  const j = i + (dir < 0 ? -1 : 1);
  return i >= 0 && j >= 0 && j < list.length ? j : -1;
}

// From a stretch that is not one of the gaps (the 3D row's "only 2 cameras" / "one camera only", which the panel also
// opens on): the first gap after it (dir > 0) or the last one before it (-1: none that way). Previous / next from
// there move along the gap list as above.
export function around(list, span, dir) {
  if (dir > 0) return list.findIndex((g) => g.t0 >= span.t1);
  for (let i = list.length - 1; i >= 0; i -= 1) if (list[i].t1 <= span.t0) return i;
  return -1;
}

// the latest of a series of requests: take() before asking, current(token) when the answer arrives - an answer for a
// request that is no longer the latest (another gap chosen meanwhile, the panel closed, a newer read) is dropped
export function latest() {
  let n = 0;
  return { take: () => ++n, current: (token) => token === n };
}

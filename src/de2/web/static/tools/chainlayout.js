// The order in which a chain of links is drawn (docs/REDESIGN.md 12.2), and the chain view's other decisions (below),
// with no DOM, so they can be checked on their own.
// A chain is a CYCLE: link i joins tracklets[link.from] and tracklets[link.to]; the last link (the closing
// `different`, often the person's own new answer) goes back to the FIRST tracklet. Drawn in one row, every drawn link
// stands between the two nodes it joins, so the closing link ends at the first tracklet drawn again (`again`: "the
// first one again") - never at the right edge with nothing after it. Collapsed links become one "N links in between"
// marker that stands between two drawn nodes; a drawn link never touches a marker.
// chainLayout(links, nTracklets, keep) -> [{node: k, again}, {link: i}, {elided: count}, ...]
//   keep(i): whether link i is drawn (all of them when the chain is not collapsed).
export function chainLayout(links, nTracklets, keep = () => true) {
  const out = [];
  const ends = (l, i) => [Number.isInteger(l.from) ? l.from : i, Number.isInteger(l.to) ? l.to : (i + 1) % nTracklets];
  let last = null; // the node drawn last
  let hidden = 0;
  const node = (k) => {
    if (last === k && out.length && out[out.length - 1].node !== undefined) return;
    out.push({ node: k, again: out.some((x) => x.node === k) });
    last = k;
  };
  links.forEach((l, i) => {
    const [a, b] = ends(l, i);
    if (!keep(i)) { hidden += 1; return; }
    if (hidden) {
      if (last === null) node(ends(links[0], 0)[0]);
      out.push({ elided: hidden });
      hidden = 0;
      last = null;
    }
    node(a);
    out.push({ link: i });
    node(b);
  });
  if (hidden) { // the last links are collapsed: the marker leads back to where the chain closes
    if (last === null) node(ends(links[0], 0)[0]);
    out.push({ elided: hidden });
    node(ends(links[links.length - 1], links.length - 1)[1]);
  }
  if (!links.length && nTracklets) node(0);
  return out;
}

// The rest of the chain view's decisions, DOM-free too (chainview.js draws them):
// * chainKeep(links, picks, expanded): which links the one-row diagram draws - all while the chain has at most 6 links
//   or the person expanded it; else the first, the last two (the closing one among them), the picked ones and the ones
//   the machine cuts. (The list of links under the diagram always has every link, one compact line each.)
export const CHAIN_ROW_MAX = 6;
export function chainKeep(links, picks = new Set(), expanded = false) {
  const n = links.length;
  return (i) => n <= CHAIN_ROW_MAX || expanded || i === 0 || i >= n - 2 || linkIds(links[i]).some((id) => picks.has(id)) || Boolean(links[i].cut);
}
// * linkIds(link): the statements a person's link stands for - itself and every statement equivalent to it
//   (docs/REDESIGN.md 12.9: one link, one choice); isPicked(link, picks): the person marked it wrong (any of them picked)
export function linkIds(l) {
  const eq = (l && l.equivalent) || [];
  if (eq.length) return eq.map((x) => x.evidence);
  return l && l.evidence !== null && l.evidence !== undefined ? [l.evidence] : [];
}
export function isPicked(l, picks) { return Boolean(l) && !l.new && !l.machine && linkIds(l).some((id) => picks.has(id)); }
// * conflictDiff(chain, earlier): what makes a later chain of one preview ANOTHER contradiction than the chains before
//   it - {nodes: [k: its tracklets that none of them has], links: [i: its people's links whose statements none of them
//   has]}; both empty for the first chain
export function conflictDiff(chain, earlier = []) {
  if (!earlier.length) return { nodes: [], links: [] };
  const tls = new Set(earlier.flatMap((c) => (c.tracklets || []).map((x) => x.tracklet)));
  const ids = new Set(earlier.flatMap((c) => (c.links || []).flatMap(linkIds)));
  const nodes = (chain.tracklets || []).map((x, k) => (x && !tls.has(x.tracklet) ? k : null)).filter((k) => k !== null);
  const links = (chain.links || []).map((l, i) => (!l.new && !l.machine && !linkIds(l).some((id) => ids.has(id)) ? i : null))
    .filter((i) => i !== null);
  return { nodes, links };
}
// * stepLink(n, focus, by): the link in focus after S (+1) / Shift+S (-1): from none to the first (or the last), then
//   along the chain, stopping at its ends (a cycle drawn as a row: wrapping would jump from the closing link to the first)
export function stepLink(n, focus, by) {
  if (!n) return null;
  if (focus === null || focus === undefined || focus < 0 || focus >= n) return by < 0 ? n - 1 : 0;
  return Math.max(0, Math.min(n - 1, focus + by));
}
// * whoGivesWay(links): the people whose earlier answers could give way, in chain order, each once (a blocking chain
//   says plainly whose answer has to be undone or superseded) - every author of a link's equivalent statements
export function whoGivesWay(links) {
  const authors = (l) => ((l.equivalent || []).length ? l.equivalent.map((x) => x.author) : [l.author]);
  return [...new Set(links.filter((l) => l.may_give_way).flatMap(authors).filter(Boolean))];
}
// * escLevel(v): what Esc backs out of, one level at a time - back from the list to the chain ("find it in the list"
//   was used), else the last strip opened, else the link in focus when it is open, else any open link; null: nothing
//   (the key goes on to the edit bar: cancel the pending edit). v = {returning, strips: [...], open: Set, focus}
export function escLevel(v) {
  if (v.returning) return 'back';
  if (v.strips && v.strips.length) return 'strip';
  if (v.open && v.focus !== null && v.focus !== undefined && v.open.has(v.focus)) return 'link';
  if (v.open && v.open.size) return 'links';
  return null;
}
// * pairCaption(basis): the words under a machine link's two images: the same moment from two cameras / two cameras a
//   little apart (a borrowed pose) / last seen - first seen (a join across time) / plainly the two images
export function pairCaption(b) {
  if (!b || !b.pair || b.pair.length !== 2) return null;
  const gap = b.gap_s;
  const oneCam = b.pair[0].camera && b.pair[0].camera === b.pair[1].camera; // an attach borrowing a pose nearby, a hand-off
  if (oneCam && gap !== null && gap !== undefined) return { code: 'tools.chain.pair_one_cam', values: { gap_s: Math.abs(gap) } };
  if (b.simultaneous === true) return gap ? { code: 'tools.chain.pair_near', values: { gap_s: Math.abs(gap) } } : { code: 'tools.chain.pair_same', values: {} };
  if (b.simultaneous === false && gap !== null && gap !== undefined) return { code: 'tools.chain.pair_across', values: { gap_s: gap } };
  return { code: 'tools.chain.pair_plain', values: {} };
}

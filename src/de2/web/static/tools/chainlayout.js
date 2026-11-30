// The order in which a chain of links is drawn (docs/REDESIGN.md 12.2), with no DOM, so it can be checked on its own.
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

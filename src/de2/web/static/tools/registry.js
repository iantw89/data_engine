// What is open on the page that more than one tool must find (no logic here):
// * the split sessions, ONE per tracklet (session.js registers, detection.js and someone.js look up): an image verdict
//   or "someone else" on an image of a tracklet whose session is open goes INTO that session.
// * the hosts of people's tracklets (someone.js's host(): every viewer on the page registers one): "someone else" finds
//   the viewer that holds an image's tracklet; the chain view finds where a tracklet of a chain is listed on the page
//   ("Find it in the list": viewerHolding).
export const sessions = new Map(); // tracklet id -> session
export const hosts = new Set(); // {el, identity(), viewer(), unfold()}

export function sessionFor(tracklet) {
  if (tracklet === null || tracklet === undefined) return null;
  const s = sessions.get(Number(tracklet));
  if (s && !s.root.isConnected) { sessions.delete(Number(tracklet)); return null; }
  return s || null;
}

// the viewer OPEN on the page that lists this tracklet (nothing is unfolded or fetched), or null
export function viewerHolding(tracklet) {
  if (tracklet === null || tracklet === undefined) return null;
  for (const x of [...hosts]) {
    if (!x.el.isConnected) { hosts.delete(x); continue; }
    const V = x.viewer();
    if (V && V.el.isConnected && V.byId(Number(tracklet))) return V;
  }
  return null;
}

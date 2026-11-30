// What is open on the page that more than one tool must find (no logic here):
// * the split sessions, ONE per tracklet (session.js registers, detection.js and someone.js look up): an image verdict
//   or "someone else" on an image of a tracklet whose session is open goes INTO that session.
export const sessions = new Map(); // tracklet id -> session

export function sessionFor(tracklet) {
  if (tracklet === null || tracklet === undefined) return null;
  const s = sessions.get(Number(tracklet));
  if (s && !s.root.isConnected) { sessions.delete(Number(tracklet)); return null; }
  return s || null;
}

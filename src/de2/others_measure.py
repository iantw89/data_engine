"""How right are the defaults of "What happens to the others"? (docs/REDESIGN.md 15.3) - rerun on a SCRATCH copy:

    python -m de2.others_measure DATASET --data-root C:\\data_engine_data\\_next\\<something>_scratch [--limit N]

Every answer of a person in force that moved something out of a person (a ``not_belong`` that cut inside an identity)
is undone, its own actions previewed again (the groups as the page would show them, with their defaults), and redone.
Each group's members are then judged by where they are in the state as it stands - after every later answer: with
what was moved (follow was right), with the person (stay was right) or elsewhere (unassigned was right). Prints one
line per reason and default (members' detections agreeing / judged) and the preview time. The copy IS edited (undo and
redo leave it as it was, with two more rows per answer); the refusal to run outside a ``_scratch`` root is the guard.
The owner's decision of 2026-12-01 keeps "only / mostly through what moved" unassigned until this shows otherwise on
real answers (injected mixtures favour follow: 99.9 %)."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path


def measure(st, limit: int = 10 ** 9, out=print) -> dict:
    from .state import EditError
    answers = []
    for aid, payload in st._conn.execute(
            "SELECT answer, payload FROM evidence WHERE source='human' AND kind='member' "
            "AND status IN ('applied','noop') ORDER BY id DESC"):
        if json.loads(payload or "{}").get("relation") == "different" and aid not in answers:
            answers.append(aid)
    agree, judged, times, done = defaultdict(int), defaultdict(int), [], 0
    for aid in answers[:limit]:
        rows = st._conn.execute("SELECT kind, payload, result FROM evidence WHERE answer=? ORDER BY id", (aid,)).fetchall()
        eff = ((json.loads(rows[0][2] or "{}").get("answer") or {}).get("effect") or {})
        acts = [(json.loads(p or "{}")).get("action") for _k, p, _r in rows]
        if not eff.get("split") or any(a is None or a.get("action") == "verdict_range" for a in acts):
            continue
        acts = [dict(a, others={}) if a["action"] == "not_belong" else a for a in acts]
        try:
            with st.lock:
                u = st.undo(aid, "measure")
        except (EditError, KeyError):
            continue
        try:
            t0 = time.perf_counter()
            with st.lock:
                pv = st._preview_locked(acts, "measure", None, None, "human", stale=False)
            times.append(time.perf_counter() - t0)
            groups = []
            for o in pv.get("others") or []:
                first = lambda ts: [int(st.dets_of(t)[0]) for t in ts if st.has_tracklet(t)]  # noqa: E731
                for g in o["groups"]:
                    groups.append((g["reason"], g["default"], [(int(st.dets_of(t)[0]), int(st.tracklet_summary(t)["n"]))
                                                               for t in g["tracklets"] if st.has_tracklet(t)],
                                   first(o["moved"]), first(o["rest"])))
        except EditError:
            groups = []
        finally:
            with st.lock:
                st.undo(u.answer, "measure")  # redo: as it was
        done += 1

        def where(d):
            t = st.tracklet_of_det(d)
            return st.identity_of(t) if t >= 0 else None
        for reason, dflt, members, moved, rest in groups:
            mv, rs = {where(d) for d in moved} - {None}, {where(d) for d in rest} - {None}
            for d, n in members:
                w = where(d)
                ended = "follow" if w in mv else "stay" if w in rs else "unassoc"
                judged[(reason, dflt)] += n
                agree[(reason, dflt)] += n if ended == dflt else 0
    out(f"answers that moved something out and could be replayed: {done} (of {len(answers)} with a not_belong)")
    for k in sorted(judged):
        out(f"  {k[0]:15s} default {k[1]:8s}: {agree[k]} of {judged[k]} detections agree "
            f"({agree[k] / judged[k]:.3f})" if judged[k] else f"  {k}: -")
    if times:
        times.sort()
        out(f"preview s median {times[len(times) // 2]:.2f}, max {times[-1]:.2f}")
    return {"answers": done, "agree": dict(agree), "judged": dict(judged)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=10 ** 9)
    a = ap.parse_args(argv)
    if "_scratch" not in str(a.data_root):
        raise SystemExit("refused: run it on a scratch copy (a data root whose name contains _scratch)")
    from . import geometry3d, sametime
    from .state import State
    from .workspace import Workspace
    st = State.open(Workspace.of(a.dataset, a.data_root))
    geometry3d.register()
    sametime.register()
    with st.lock:
        geometry3d.Geometry.maybe(st)
    measure(st, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

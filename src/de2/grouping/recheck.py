"""The re-check after an answer (owner, 2026-12-06; design https://claude.ai/artifact/Ji8Ad2rXv42Cwc9x8TKgP3): the
grouping's own proposers and committer, run where the answer changed something, so the joins an answer made possible
are made at once instead of at the next full grouping.

* **Where it changed** (the focus): the tracklets that changed hands with the answer, its trims and the same-time
  rule - each tracklet's identity before the answer (``membership``) against now: a tracklet away from the part of
  its old person that kept most of it, in a person most of which was someone else, or new (a cut). Pieces that fell
  off with the answer are such tracklets like any other (owner, 2026-12-06). The focus is their time spans, widened by
  ``RECHECK_REACH_S``.
* **Changed people** C: the identities ``State.changed_since`` names (the answer, its trims, the same-time rule).
  **Scope**: C and every identity alive in the focus. A candidate needs one side in C, the other in scope, and an
  anchor in the focus: a pair the answer changed nothing about is not tried again (the last grouping judged it).
* **Rules**, in the grouping's order, each through ``commit.Committer`` (every State check at every merge - the
  same-time check among them, so no clash table is built here; a human statement is never overridden): ``autofit``;
  ``colocated``, ``handoff``, ``attach``; ``continuation``; then small fragments (``fragments.py``). The two-view
  ``geometry`` rule is not run: its evidence is a whole-recording table (about 90 s on felix); the attach rule (a
  person's 3D pose against a tracklet) covers a tracklet joining a person here, and the full grouping and reconcile
  still run geometry.
* **Rounds**: while a round joins something, the next one looks at what that round moved, up to ``RECHECK_ROUNDS``.
* **Belongs to the answer**: every link is committed with ``follows`` = the answer, so undoing the answer withdraws
  them in the same transaction.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from .. import config
from . import rules
from .commit import Committer, group_ids
from .evidence import Cells

log = logging.getLogger(__name__)

AUTHOR = "recheck"


def membership(state) -> np.ndarray:
    """Identity id of every tracklet now (-1: none): the snapshot taken before an answer."""
    with state.lock:
        tl = np.asarray(state.tracklet_of)
        n = max(int(tl.max(initial=-1)) + 1, state.next_tracklet_id())
        return group_ids(state, n)


def moved(before: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Tracklets (now in an identity) that changed hands between the two snapshots: new, away from the part of their
    old identity that kept most of it, or in an identity most of which was someone else."""
    n = len(now)
    b = np.full(n, -1, np.int64)
    b[:min(n, len(before))] = before[:n]
    live = np.flatnonzero(now >= 0)
    bb, nn = b[live], now[live]
    out = bb < 0
    old = np.flatnonzero(bb >= 0)
    if len(old):
        u, cnt = np.unique(np.stack([bb[old], nn[old]], axis=1), axis=0, return_counts=True)
        # old identity -> the new one holding most of it; new identity -> the old one most of it was (a tie: the
        # part that kept its id)
        stay, major = {}, {}
        for (x, y), c in zip(u.tolist(), cnt.tolist()):
            k = (c, x == y)
            if k > stay.get(x, ((0, False), None))[0]:
                stay[x] = (k, y)
            if k > major.get(y, ((0, False), None))[0]:
                major[y] = (k, x)
        out[old] = [stay[x][1] != y or major[y][1] != x for x, y in zip(bb[old].tolist(), nn[old].tolist())]
    return live[out]


def _merge(spans, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """Sorted, merged intervals of these spans widened by `pad` instants."""
    if not spans:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    iv = sorted((a - pad, b + pad) for a, b in spans)
    lo, hi = [iv[0][0]], [iv[0][1]]
    for a, b in iv[1:]:
        if a <= hi[-1] + 1:
            hi[-1] = max(hi[-1], b)
        else:
            lo.append(a)
            hi.append(b)
    return np.array(lo, np.int64), np.array(hi, np.int64)


def _inside(x: np.ndarray, iv) -> np.ndarray:
    lo, hi = iv
    if not len(lo):
        return np.zeros(len(x), bool)
    k = np.searchsorted(lo, x, "right") - 1
    return (k >= 0) & (x <= hi[np.maximum(k, 0)])


def _meets(t0: int, t1: int, iv) -> bool:
    lo, hi = iv
    k = int(np.searchsorted(lo, t1, "right")) - 1
    return k >= 0 and hi[k] >= t0


def _empty_cells() -> Cells:
    z = np.zeros(0, np.int64)
    return Cells(z, z, z, z, z, z, np.zeros(0, np.float64), z, z, z, z)


def _focused(cand: rules.Candidates, state, changed_tls, scope_tls, iv) -> rules.Candidates:
    """The candidates with one side in a changed person, the other in scope, and an anchor in the focus."""
    if not len(cand):
        return cand
    tl = np.asarray(state.tracklet_of)
    T = np.asarray(state.det["t"])
    ta, tb = tl[cand.a], tl[cand.b]
    ca, cb = np.isin(ta, changed_tls), np.isin(tb, changed_tls)
    sa, sb = np.isin(ta, scope_tls), np.isin(tb, scope_tls)
    near = _inside(T[cand.a], iv) | _inside(T[cand.b], iv)
    return cand.take(np.flatnonzero(((ca & sb) | (cb & sa)) & near))


def _spans(state, tracklets, keep=lambda t: True) -> list:
    out = []
    for t in tracklets:
        s = state.tracklet_summary(int(t))
        if s["t0"] >= 0 and keep(int(t)):
            out.append((s["t0"], s["t1"]))
    return out


def run(state, changed, follows=None, before: np.ndarray | None = None, author: str = AUTHOR,
        log_fn=lambda *a: None, progress=lambda *a, **k: None) -> dict:
    """The re-check on the identities `changed` (a set; None = everything changed: not run), the focus from
    `before` (``membership`` before the answer; None: the changed people's whole spans). `progress(code, done,
    total, **values)`: what it is on (de2.activity). Returns {rounds, committed: {rule: n}, joined: [{identity,
    tracklets}], focus_s, ms, skipped?}."""
    from ..geometry3d import Geometry
    from . import _attach_candidates, _autofit_by_det, fragments, tracks3d
    started = time.perf_counter()
    out = {"rounds": 0, "committed": {}, "joined": [], "focus_s": 0.0, "ms": 0.0}
    if changed is None:
        out["skipped"] = "everything_changed"
        return out
    g = Geometry.maybe(state)
    if g is None:
        out["skipped"] = "no_geometry"
        return out
    reach = int(round(config.RECHECK_REACH_S * config.SYNC_HZ))
    start = membership(state)
    todo = {int(i) for i in changed if state.has_identity(int(i))}
    with state.lock:
        if before is None:
            spans = [(r["t0"], r["t1"]) for r in state.identities() if r["id"] in todo and r["t0"] >= 0]
        else:
            spans = _spans(state, moved(before, start).tolist(), lambda t: state.identity_of(t) in todo)
    iv = _merge(spans, reach)
    out["focus_s"] = round(float((iv[1] - iv[0] + 1).sum()) / config.SYNC_HZ, 1)
    fwd = bwd = None
    for r in range(config.RECHECK_ROUNDS):
        if not todo or not len(iv[0]):
            break
        out["rounds"] += 1
        round_start = membership(state)
        with state.lock:
            scope = set(todo)
            for x in state.identities():
                if x["t0"] >= 0 and _meets(x["t0"], x["t1"], iv):
                    scope.add(x["id"])
            changed_tls = np.array(sorted({int(t) for i in todo for t in state.tracklets_of(i)}), np.int64)
            scope_tls = np.array(sorted({int(t) for i in scope for t in state.tracklets_of(i)}), np.int64)
            tl_all = np.asarray(state.tracklet_of).astype(np.int64)
        cm = Committer(state, _empty_cells(), {}, len(round_start), author=author, context={"recheck": True},
                       follows=follows)

        def on(rule, done=None, total=None):
            progress("activity.recheck", done, total, round=r + 1, rule=rule, people=len(scope))

        on("autofit")
        if fwd is None:
            fwd, bwd = _autofit_by_det(state)
        masked = np.where(np.isin(tl_all, scope_tls), tl_all, -1)
        cm.run(_focused(rules.autofit(state.det, masked, fwd, bwd), state, changed_tls, scope_tls, iv))
        near = list(zip(iv[0].tolist(), iv[1].tolist()))
        for name in ("colocated", "handoff", "attach"):
            on(name)
            tr = tracks3d(state, g, want_joints=(name == "attach"), only=scope)
            if name == "attach":
                cand, _n = _attach_candidates(state, g.kp, g.boxes, g.cams, tr, near=near)
            else:
                cand = getattr(rules, name)(tr)
            cm.run(_focused(cand, state, changed_tls, scope_tls, iv), rounds=1 if name != "colocated" else None)
        on("continuation")
        tr = tracks3d(state, g, want_joints=False, only=scope)
        cm.run(_focused(rules.continuation(tr), state, changed_tls, scope_tls, iv), rounds=1)
        for name, rep in cm.reports.items():
            if rep.committed:
                out["committed"][name] = out["committed"].get(name, 0) + rep.committed
        # small fragments in the focus: joined to a changed person, or a changed fragment joined to someone
        with state.lock:
            big = {x["id"] for x in state.identities() if x["n_clear"] >= config.PEOPLE_MIN_CLEAR}
            frags = []
            for t in fragments.lone_fragments(state, big):
                s = state.tracklet_summary(t)
                if s["t0"] >= 0 and _meets(s["t0"], s["t1"], iv) and state.identity_of(t) in scope:
                    frags.append(t)
        tk = fragments.tracker(state) if frags else None
        edges = []
        on("fragment", 0, len(frags))
        for k, t in enumerate(frags):
            on("fragment", k)
            with state.lock:
                d = fragments.decide(state, g, t, big, tk)
                own = state.identity_of(t)
            if d["edge"] is not None and (d["join"] in todo or own in todo):
                edges.append(d["edge"])
        if edges:
            o = state.add_machine_edges(fragments.RULE, edges, author=author, context={"recheck": True},
                                        no_bridge=True, follows=follows)
            n = len(edges) - len(o.changes.get("skipped") or [])
            if n:
                out["committed"]["fragment"] = out["committed"].get("fragment", 0) + n
        # the next round looks at what this round moved
        now = membership(state)
        mv = moved(round_start, now).tolist()
        with state.lock:
            todo = {int(now[t]) for t in mv if state.has_identity(int(now[t]))}
            iv = _merge(_spans(state, mv), reach)
        log_fn(f"recheck round {r + 1}: {out['committed']}")
    # what joined: per identity now, the tracklets that came from another identity than most of it
    if out["committed"]:
        now = membership(state)
        by: dict = {}
        for t in moved(start, now).tolist():
            if t < len(start) and start[t] >= 0:
                by.setdefault(int(now[t]), []).append(int(t))
        out["joined"] = [{"identity": i, "tracklets": sorted(tls)} for i, tls in sorted(by.items())]
    out["ms"] = round(1000 * (time.perf_counter() - started), 1)
    return out

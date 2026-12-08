"""The same-time rule (docs/REDESIGN.md section 14; owner's rules R1-R7 of 2026-11-30).

ONE measurement: two tracklets of one camera are a **conflict pair** when their usable detections (no flag in ``OUT``)
share at least ``config.APART_MIN_INSTANTS`` sync instants that are not double detections and the median hip-centre gap
at those instants exceeds ``config.VIEW_APART_HEIGHTS`` body heights (the view test of ``Geometry.seen_apart``, per
tracklet pair; ``pair``). It is a function of the two tracklets' detections and flags only (content-cached), never of
the identity they are in. 3D distance and the two-view test are confirmation only: they never make a pair.

R1 - a machine link may not hold a conflict pair together. For one identity (``status``):
* ``clear``: no conflict pair.
* ``held``: some pair's two tracklets are joined by a path of HUMAN `same` links (``a human path joins the two
  sides``: the identity's human-link components put both ends of a pair in one component). The machine cuts NOTHING in
  that identity; every pair is shown as the answer(s) that hold it (R5) or waits on them.
* ``odd``: no human path joins a pair, but the pairs cannot be split into two sides (an odd cycle, three or more people
  at once - over tracklets, or over the human-link components): nothing is cut; the strongest pair is shown (R7).
* ``cut``: the pairs two-colour (over the human-link components, so no human path joins the colours): ONE minimum cut
  over the machine links separates the colours (``state.min_separation``: human links infinite, machine links by score,
  the side moving fewer detections) - R2. It is finite by construction, and after it no pair lies inside an identity
  (every pair has one end on each side of the cut).
A pair covered by an answer that accepted crossing it (``State.answer_accepts``: R4 / R5 "it stands"; ``standing``
records every pair the warning was about) is still counted (``accepted``) but takes no part in the status: it holds
nothing, is never cut, never asked again and does not make a person impure (``_classify``, the one place). An identity
whose pairs are all accepted is ``clear``.

R2 - the cut is withdrawn as ONE machine un-link (``State.retract_edges``, source ``machine:same_time``) whose context
records the measurement (camera, instants, heights, example detections of the strongest pair, how many pairs). R3 - when
both sides' main parts are people-sized (>= ``config.PEOPLE_MIN_CLEAR`` clear detections) a "same person?" compare is
raised between them with reason ``same_time`` (``questions.raise_suspicion``); a smaller part is left unassigned.

ONE pass, scoped: ``enforce(state, identities=None)`` = ``plan`` (show only) + ``apply``. ``identities=None`` is every
identity (an import, the admin's plan / apply for existing recordings); a scope is what an operation touched (an answer,
an undo, a reconcile, a detection change). The heavy part (the minimum cut) is computed OUTSIDE the State's lock on what
one locked read returned and applied only when the identity did not change since (``State.changed_any``; else computed
again): docs/REDESIGN.md 5a. What stops a loop: the rule only ever withdraws machine links; the links it withdraws are
inactive afterwards and no machine path re-adds a link across a pair (``check``: the State check every machine merge
meets refuses a merge that would put a pair in one identity). Retracting the withdrawal re-activates the links; the next
pass withdraws them again while the measurement stands (one row per pass, no automatic repetition) - a person who wants
them together answers the comparison "same" (a human link: never cut).

Derived state (5a): ``sametime.pair`` (content: the two tracklets' detections + OUT bits + det_epoch), ``sametime.pairs``
and ``sametime.status`` (identity caches: valid while the identity is not in ``changed_since``), ``sametime.accepts``
(epoch cache). Inside an edit attempt only the content cache is used.
"""
from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from . import config
from .graph import CutNetwork, UnionFind
from .state import OUT, State, link_capacity, min_separation

log = logging.getLogger(__name__)

REASON = "same_time"
RULE = "same_time"
SOURCE = "machine:" + RULE
AUTHOR = "same_time"


# --------------------------------------------------------------------------- the measurement
def _geometry(st: State):
    from .geometry3d import Geometry
    with st.lock:
        return Geometry.maybe(st)


def _tl_key(st: State, t: int) -> bytes:
    d = np.asarray(st.dets_of(t), np.int64)
    h = hashlib.blake2b(d.tobytes(), digest_size=16)
    h.update(((st.flags[d] & OUT) != 0).astype(np.uint8).tobytes())
    return h.digest()


def _pair(st: State, g, a: dict, b: dict, keys: dict) -> dict | None:
    """The conflict test of two tracklets of one camera (summaries a, b with id / camera); None or the measurement
    {tracklets: [a, b], camera, instants, heights, t, example: [det of a, det of b]} (the example is the instant whose
    gap is nearest the median). Caller holds the lock."""
    ta, tb = int(a["id"]), int(b["id"])
    cache = st.derived.content_cache("sametime.pair", config.TRACKLET_CACHE_KEPT)
    for t in (ta, tb):
        if t not in keys:
            keys[t] = _tl_key(st, t)
    key = (st.det_epoch(), keys[ta], keys[tb])
    got = cache.get(key, False)
    if got is not False:
        return None if got is None else dict(got, tracklets=[ta, tb])
    t_all, flags = st.det["t"], st.flags
    da, db = (np.asarray(st.dets_of(x), np.int64) for x in (ta, tb))
    da, db = da[(flags[da] & OUT) == 0], db[(flags[db] & OUT) == 0]
    _, ia, ib = np.intersect1d(t_all[da], t_all[db], return_indices=True)
    keep = t_all[da][ia] >= 0
    x, y = da[ia][keep], db[ib][keep]
    out = None
    if len(x) >= config.APART_MIN_INSTANTS:
        double, gap = g.view_gap(x, y)
        nd = ~double
        n = int(nd.sum())
        if n >= config.APART_MIN_INSTANTS:
            med = float(np.median(gap[nd]))
            if med > config.VIEW_APART_HEIGHTS:
                k = int(np.flatnonzero(nd)[np.argmin(np.abs(gap[nd] - med))])
                out = {"camera": a["camera"], "instants": n, "heights": round(med, 3), "t": int(t_all[x[k]]),
                       "example": [int(x[k]), int(y[k])]}
    cache.put(key, out)
    return None if out is None else dict(out, tracklets=[ta, tb])


def pairs_among(st: State, g, tracklets, across=None) -> list[dict]:
    """Every conflict pair among these tracklets (caller holds the lock; usable inside an attempt): per camera, the
    tracklets in time order, pairs overlapping by >= APART_MIN_INSTANTS instants measured. ``across`` (a set): only
    pairs with exactly one end in it (a merge of two groups: the pairs it would put together)."""
    by_cam: dict = defaultdict(list)
    rec = st._tracklets  # the State's own records (camera, t0, t1): read under its lock, never kept
    for t in tracklets:
        r = rec.get(int(t))
        if r is not None and r.t0 >= 0:
            by_cam[r.camera].append((r.t0, r.t1, int(t)))
    if across is not None:  # only cameras both groups are seen in
        by_cam = {c: rows for c, rows in by_cam.items()
                  if any(x[2] in across for x in rows) and not all(x[2] in across for x in rows)}
    out, keys = [], {}
    for camera, rows in by_cam.items():
        rows.sort()
        for i, (a0, a1, a) in enumerate(rows):
            for b0, b1, b in rows[i + 1:]:
                if b0 > a1:
                    break
                if min(a1, b1) - b0 + 1 < config.APART_MIN_INSTANTS:
                    continue
                if across is not None and ((a in across) == (b in across)):
                    continue
                p = _pair(st, g, {"id": a, "camera": camera}, {"id": b, "camera": camera}, keys)
                if p is not None:
                    out.append(p)
    out.sort(key=lambda p: (-p["instants"], p["tracklets"]))
    return out


def conflicts(st: State, identity: int) -> list[dict]:
    """The identity's conflict pairs, strongest first (identity cache outside attempts)."""
    cache = st.derived.identity_cache("sametime.pairs", config.IDENTITY_CACHE_KEPT)
    held = cache.get(int(identity))
    if held is not None:
        return held
    g = _geometry(st)
    with st.lock:
        epoch = st.epoch()
        out = [] if g is None else pairs_among(st, g, st.tracklets_of(int(identity)))
    cache.put(int(identity), out, epoch)
    return out


def check(state: State, tracklets_a, tracklets_b) -> dict | None:
    """The State check (every merge of two groups meets it; a human join as a geometry warning): None, or kind
    ``two_poses`` with the strongest conflict pair the merge would put in one identity."""
    g = state.derived.peek("geometry")
    if g is None:
        return None
    a = {int(t) for t in tracklets_a}
    got = pairs_among(state, g, sorted(a | {int(t) for t in tracklets_b}), across=a)
    if not got:
        return None
    across = []  # every pair the merge would put together, side a first (the warning names them: take_out)
    for q in got:
        flip = q["tracklets"][0] not in a
        ta, tb = q["tracklets"][::-1] if flip else q["tracklets"]
        da, db = q["example"][::-1] if flip else q["example"]
        across.append({"tracklets": [int(ta), int(tb)], "camera": q["camera"], "instants": q["instants"],
                       "t": q["t"], "example": [int(da), int(db)],
                       "n": [len(state.dets_of(int(ta))), len(state.dets_of(int(tb)))]})
    p = across[0]
    x, y = p["example"]
    return {"kind": "two_poses", "detail": {"instants": p["instants"], "heights": got[0]["heights"],
                                            "camera": p["camera"], "t": p["t"], "example": {"a": [x], "b": [y]},
                                            "pair": True, "across": across}}


def take_out_choice(across, weight: dict, fixed=(), confirmed=(), limit: int = 14) -> dict | None:
    """Pure: which tracklets to take out of their person first so that a join meets none of its conflict pairs
    (``across``: ``check``'s pairs, [{tracklets: [a, b], ...}]). A choice is a set of tracklets with an end of every
    pair (a vertex cover of the pairs; exhaustive over at most ``limit`` tracklets). The best one takes out the fewest
    tracklets ``confirmed`` - placed by other cameras of their own person at those moments (edits._confirmed:
    ``Geometry.measure``'s two-view verdict ``consistent``, no camera pair ``apart``) - and then the fewest
    detections (``weight``: tracklet -> detections). ``fixed``: tracklets the answer itself names (never taken out).
    It is ``clear`` when every other choice takes out more confirmed tracklets, or as many and at least
    ``config.SAME_TIME_TAKE_OUT_CLEAR`` times the detections.
    Returns ``{tracklets, dets, clear, other}`` (``other``: the next best real alternative {tracklets, dets} or None),
    or None (no choice without a named tracklet, or too many tracklets to choose among)."""
    edges = [tuple(int(x) for x in p["tracklets"]) for p in across]
    nodes = sorted({t for e in edges for t in e} - {int(x) for x in fixed})
    if not edges or len(nodes) > limit or any(a not in nodes and b not in nodes for a, b in edges):
        return None
    w = {t: int(weight.get(t, 0)) for t in nodes}
    sure = {int(x) for x in confirmed}
    sets = []
    for mask in range(1, 1 << len(nodes)):
        pick = {nodes[k] for k in range(len(nodes)) if mask >> k & 1}
        if all(a in pick or b in pick for a, b in edges):
            sets.append((len(pick & sure), sum(w[t] for t in pick), len(pick), sorted(pick)))
    if not sets:
        return None
    sets.sort()
    best = sets[0]
    # the next best set that is not the best one with more added (a real alternative: other tracklets)
    other = next((x for x in sets[1:] if not set(best[3]) <= set(x[3])), None)
    clear = other is None or other[0] > best[0] or other[1] >= config.SAME_TIME_TAKE_OUT_CLEAR * max(best[1], 1)
    return {"tracklets": best[3], "dets": best[1], "clear": bool(clear), "confirmed": best[0],
            "other": None if other is None else {"tracklets": other[3], "dets": other[1]}}


# --------------------------------------------------------------------------- accepted crossings (R4 / R5 "it stands")
def accepts(st: State) -> set:
    """{(det, det)} of the answers in force that accepted crossing a measured conflict (epoch cache; read fresh inside
    an attempt)."""
    if st.in_attempt():
        return {tuple(x) for x in st.answer_accepts()}
    cache = st.derived.epoch_cache("sametime.accepts", 2)
    got = cache.get("all")
    if got is None:
        e = st.epoch()
        got = {tuple(x) for x in st.answer_accepts()}
        cache.put("all", got, e)
    return got


def _accepted(st: State, acc: set) -> set:
    """{(tracklet, tracklet)} (both orders) the accepted detection pairs lie in now."""
    tl = st.tracklet_of
    out = set()
    for a, b in acc:
        if 0 <= a < st.n_det and 0 <= b < st.n_det:
            x, y = int(tl[a]), int(tl[b])
            out |= {(x, y), (y, x)}
    return out


# --------------------------------------------------------------------------- classification of one identity
def _components(nodes, links, every: bool = False) -> dict:
    """{tracklet: component} over the human links (``every``: over every link given)."""
    uf = UnionFind()
    for t in nodes:
        uf.add(t)
    for u, v, _i, src, _s, _e in links:
        if every or src == "human":
            uf.union(u, v)
    return {t: uf.find(t) for t in nodes}


def _colour(pairs_by_node: dict):
    """Two-colour a graph {node: [neighbours]}: (colour, components, odd) - odd True when it is not bipartite."""
    col, comps, odd = {}, [], False
    for s in sorted(pairs_by_node, key=str):
        if s in col:
            continue
        col[s] = 0
        q, cur = deque([s]), [s]
        while q:
            u = q.popleft()
            for v in pairs_by_node[u]:
                if v not in col:
                    col[v] = 1 - col[u]
                    q.append(v)
                    cur.append(v)
                elif col[v] == col[u]:
                    odd = True
        comps.append(cur)
    return col, comps, odd


def _statement_path(links, a, b) -> list:
    """The fewest human statements whose `same` links join tracklet a to b (State._statement_path's search)."""
    t2s, s2t = defaultdict(set), defaultdict(set)
    for u, v, _i, src, _s, ev in links:
        if src == "human" and ev is not None:
            t2s[u].add(ev)
            t2s[v].add(ev)
            s2t[ev] |= {u, v}
    prev, used, q = {a: None}, set(), deque([a])
    while q:
        u = q.popleft()
        for s in sorted(t2s[u]):
            if s in used:
                continue
            used.add(s)
            for v in sorted(s2t[s]):
                if v in prev:
                    continue
                prev[v] = (u, s)
                if v == b:
                    out, x = [], v
                    while prev[x] is not None:
                        x, ls = prev[x]
                        out.append(ls)
                    return sorted(set(out))
                q.append(v)
    return []


def _classify(identity, pairs, nodes, links, weight, acc_tl) -> dict:
    """Pure (no State): the status of one identity from what one locked read returned (see the module docstring)."""
    out = {"identity": int(identity), "status": "clear", "pairs": len(pairs), "strongest": pairs[0] if pairs else None,
           "held": [], "waiting": 0, "odd": None, "cut": None, "accepted": 0}
    if not pairs:
        return out
    # THE one place an accepted crossing is honoured (R4 / R5 "it stands"): an accepted pair is still counted, but it
    # takes no part in the decision - it holds nothing, is cut by nothing and is asked about by nothing
    open_ = [p for p in pairs if tuple(p["tracklets"]) not in acc_tl]
    out["accepted"] = len(pairs) - len(open_)
    if not open_:
        return out
    pairs = open_
    comp = _components(nodes, links)
    held = [p for p in pairs if comp[p["tracklets"][0]] == comp[p["tracklets"][1]]]
    if held:
        groups: dict = {}
        for p in held:
            key = tuple(_statement_path(links, *p["tracklets"]))
            groups.setdefault(key, []).append(p)
        out["status"] = "held"
        out["held"] = [{"statements": list(k), "pairs": len(v), "strongest": v[0]}
                       for k, v in sorted(groups.items(), key=lambda kv: -kv[1][0]["instants"])]
        heldset = {tuple(p["tracklets"]) for p in held}
        out["waiting"] = sum(1 for p in pairs if tuple(p["tracklets"]) not in heldset)
        return out
    adj_t: dict = defaultdict(list)
    adj_c: dict = defaultdict(list)
    for p in pairs:
        a, b = p["tracklets"]
        adj_t[a].append(b)
        adj_t[b].append(a)
        adj_c[comp[a]].append(comp[b])
        adj_c[comp[b]].append(comp[a])
    _, _, odd_t = _colour(adj_t)
    col, comps, odd_c = _colour(adj_c)
    if odd_t or odd_c:
        out["status"] = "odd"
        out["odd"] = pairs[0]
        return out
    # two sides over the human-link components; each colour component oriented to the cheaper cut (greedy, largest
    # first - the audit's orientation)
    members = defaultdict(list)
    for t in nodes:
        members[comp[t]].append(t)
    caps = [(u, v, link_capacity(src, s)) for u, v, _i, src, s, _e in links]
    comps.sort(key=lambda c: -sum(len(members[x]) for x in c))
    side = lambda c, k: [t for x in c if col[x] == k for t in members[x]]  # noqa: E731
    S, T = side(comps[0], 0), side(comps[0], 1)
    net = CutNetwork(nodes, caps) if len(comps) > 1 else None  # built once: the same values as min_cut, bit for bit
    for c in comps[1:]:
        X, Y = side(c, 0), side(c, 1)
        if net.value(S + X, T + Y) <= net.value(S + Y, T + X):
            S, T = S + X, T + Y
        else:
            S, T = S + Y, T + X

    class _E:
        __slots__ = ("id", "source", "score")

        def __init__(self, i, src, s):
            self.id, self.source, self.score = i, src, s

    es = [(u, v, _E(i, src, s)) for u, v, i, src, s, _e in links]
    cut = min_separation(nodes, es, S, T, lambda t: weight.get(t, 0))
    out["status"] = "cut"
    out["cut"] = {"edges": sorted({e.id for e in cut}), "sides": [sorted(S), sorted(T)]}
    return out


def _separate(identity, pairs, nodes, links, weight, S, T) -> dict | None:
    """Pure: what a person's `different` between tracklets S and T inside one identity leads to when it lies across the
    identity's measured pairs (docs/REDESIGN.md 14.4, the negative answer): None when it does not (no measured pair
    shares a tracklet with it - the State's ordinary not_belong settle applies); {kind: 'held', pair} when a human path
    still joins two tracklets of a measured pair (that pair's answers are asked next: nothing is cut); {kind: 'cut',
    edges, sides} = R2's ONE cut between the measured sides with the person's different as one more pair (it is
    already one of them when they judged a measured pair); None when the sides cannot be formed (odd)."""
    on = {t for p in pairs for t in p["tracklets"]}
    if not pairs or not (set(S) | set(T)) & on:
        return None
    comp = _components(nodes, links)
    held = [p for p in pairs if comp[p["tracklets"][0]] == comp[p["tracklets"][1]]]
    if held:
        best = min(held, key=lambda p: (len(_statement_path(links, *p["tracklets"])), -p["instants"],
                                        p["tracklets"]))
        return {"kind": "held", "pair": best}
    pseudo = [{"tracklets": [a, b], "instants": 0, "camera": None, "heights": 0.0, "t": 0, "example": [0, 0]}
              for a in S for b in T if (a, b) not in {tuple(p["tracklets"]) for p in pairs}
              and (b, a) not in {tuple(p["tracklets"]) for p in pairs}]
    s = _classify(identity, list(pairs) + pseudo, nodes, links, weight, set())
    if s["status"] != "cut":
        return None
    return {"kind": "cut", "edges": s["cut"]["edges"], "sides": s["cut"]["sides"]}


def separation(state: State, ctx, identity: int, S, T) -> dict | None:
    """State.separations: the negative answer on a held person (see _separate), inside the attempt (content caches
    only). For 'held' the path of the fewest statements joining the pair, as State._obstacle takes it."""
    g = state.derived.peek("geometry")
    if g is None:
        return None
    members = state.tracklets_of(int(identity))
    pairs = pairs_among(state, g, members)
    if not pairs:
        return None
    nodes, links, weight = state.identity_links(int(identity))
    got = _separate(identity, pairs, nodes, links, weight, list(S), list(T))
    if got and got["kind"] == "held":
        _n, edges = state._identity_graph(int(identity))
        a, b = got["pair"]["tracklets"]
        got["path"] = state._statement_path(edges, [a], [b])
    return got


def _read(st: State, identity: int) -> tuple:
    """One locked read: (epoch, pairs, nodes, links, weights, accepted tracklet pairs)."""
    with st.lock:
        if not st.has_identity(int(identity)):
            raise KeyError(identity)
        epoch = st.epoch()
        pairs = conflicts(st, identity)
        nodes, links, weight = st.identity_links(int(identity)) if pairs else ([], [], {})
        acc = _accepted(st, accepts(st)) if pairs else set()
        return st.epoch(), pairs, nodes, links, weight, acc


def status(st: State, identity: int, cut: bool = True) -> dict:
    """The rule's view of one identity (see the module docstring). ``cut``: compute the minimum cut of a ``cut``
    identity (outside the lock); False: stop at the status (prompts, done). Kept per identity (cut included)."""
    cache = st.derived.identity_cache("sametime.status", config.IDENTITY_CACHE_KEPT)
    held = cache.get(int(identity))
    if held is not None and (held["status"] != "cut" or held["cut"] is not None or not cut):
        return held
    epoch, pairs, nodes, links, weight, acc = _read(st, identity)
    if not pairs:
        out = _classify(identity, [], [], [], {}, set())
    elif not cut:
        # the status without the minimum cut (cheap): classify with a stand-in for the cut
        out = _classify_status_only(identity, pairs, nodes, links, acc)
    else:
        out = _classify(identity, pairs, nodes, links, weight, acc)
    out["epoch"] = epoch
    cache.put(int(identity), out, epoch)
    return out


def _classify_status_only(identity, pairs, nodes, links, acc_tl) -> dict:
    open_ = [p for p in pairs if tuple(p["tracklets"]) not in acc_tl]
    if not open_:  # every pair accepted: _classify's answer, without any cut
        return _classify(identity, pairs, nodes, links, {}, acc_tl)
    comp = _components(nodes, links)
    if any(comp[p["tracklets"][0]] == comp[p["tracklets"][1]] for p in open_):
        return _classify(identity, pairs, nodes, links, {}, acc_tl)  # held: no cut computed
    adj_t, adj_c = defaultdict(list), defaultdict(list)
    for p in open_:
        a, b = p["tracklets"]
        adj_t[a].append(b)
        adj_t[b].append(a)
        adj_c[comp[a]].append(comp[b])
        adj_c[comp[b]].append(comp[a])
    if _colour(adj_t)[2] or _colour(adj_c)[2]:
        return _classify(identity, pairs, nodes, links, {}, acc_tl)
    return {"identity": int(identity), "status": "cut", "pairs": len(pairs), "strongest": pairs[0], "held": [],
            "waiting": 0, "odd": None, "cut": None, "accepted": len(pairs) - len(open_)}


def prompt_pair(s: dict) -> dict | None:
    """What a ``held`` / ``odd`` identity is put to the person with (R5 / R7): ONE pair - held: of the groups of pairs
    held by the same statements, the one held by the FEWEST statements (ties: the strongest), its strongest pair, with
    those statements (the preview of "Not this person" then shows them: one statement, or the chain view); odd: its
    strongest pair no answer accepted. None when every pair is accepted. ``{pair, statements, kind, open}``."""
    if s["status"] == "held":
        if not s["held"]:
            return None
        g = min(s["held"], key=lambda h: (len(h["statements"]), -h["strongest"]["instants"], h["strongest"]["tracklets"]))
        return {"pair": g["strongest"], "statements": list(g["statements"]), "kind": "held",
                "open": s["pairs"] - s["accepted"]}
    if s["status"] == "odd" and s["odd"] is not None:
        return {"pair": s["odd"], "statements": [], "kind": "odd", "open": s["pairs"] - s["accepted"]}
    return None


def pair_of(st: State, da: int, db: int) -> dict | None:
    """The conflict pair the tracklets of detections da, db form now, in that order, when they are in one identity and
    the measurement still holds (none accepted it): the measurement, else None. A prompt's settle rule."""
    with st.lock:
        if not (0 <= da < st.n_det and 0 <= db < st.n_det):
            return None
        a, b = int(st.tracklet_of[da]), int(st.tracklet_of[db])
        if a < 0 or b < 0 or a == b:
            return None
        i = st.identity_of(a)
        if i is None or st.identity_of(b) != i:
            return None
    for p in open_pairs(st, i):
        if set(p["tracklets"]) == {a, b}:
            return p if p["tracklets"][0] == a else dict(p, tracklets=[a, b], example=p["example"][::-1])
    return None


def human_components(st: State, identity: int) -> dict:
    """{tracklet: its human-link component} of one identity (identity cache ``sametime.components``)."""
    cache = st.derived.identity_cache("sametime.components", config.IDENTITY_CACHE_KEPT)
    held = cache.get(int(identity))
    if held is not None:
        return held
    with st.lock:
        epoch = st.epoch()
        nodes, links, _w = st.identity_links(int(identity))
        out = _components(nodes, links)
    cache.put(int(identity), out, epoch)
    return out


def open_pairs(st: State, identity: int) -> list[dict]:
    """The identity's conflict pairs no answer accepted crossing (what makes it impure: done.pure)."""
    pairs = conflicts(st, identity)
    if not pairs:
        return []
    with st.lock:
        acc = _accepted(st, accepts(st))
    return [p for p in pairs if tuple(p["tracklets"]) not in acc]


# --------------------------------------------------------------------------- R4: an answer's links across a conflict
def standing(state: State, ctx) -> dict | None:
    """State.standing: the conflict pairs an answer's own human `same` links cross - pairs the answer brings together
    (their two tracklets are in one identity only through the answer's own links: a join of two people, whose check
    warned) or whose two tracklets the human links of their identity join after the answer, which were not joined
    before it or have an end among the tracklets the answer names. The strongest is the ONE geometry item; every pair of
    those identities is what an accept records (``_classify`` then leaves them out of every decision)."""
    g = state.derived.peek("geometry")
    if g is None:
        return None
    own = ctx["own"]
    named, ids = set(), set()
    for s in own:
        for i in state._by_ev.get(s, ()):
            e = state._edges[i]
            if e.active and e.kind == "same" and e.source == "human":
                named |= {e.ta, e.tb}
    for t in named:
        i = state.identity_of(t)
        if i is not None:
            ids.add(i)
    if not ids:
        return None
    acc = _accepted(state, accepts(state))
    crossed, covered = [], []
    for i in sorted(ids):
        members = state.tracklets_of(i)
        pairs = pairs_among(state, g, members)
        if not pairs:
            continue
        nodes, links, _w = state.identity_links(i)
        after = _components(nodes, links)
        without = [x for x in links if not (x[3] == "human" and x[5] in own)]
        before = _components(nodes, without)
        apart = _components(nodes, without, every=True)  # the parts the answer's own links join into one identity
        mine = []
        for p in pairs:
            a, b = p["tracklets"]
            if (a, b) in acc:
                continue
            if apart[a] != apart[b] or (after[a] == after[b] and (before[a] != before[b] or a in named or b in named)):
                mine.append(p)
        if not mine:
            continue
        crossed += mine
        # what the person affirms is "the two parts this person is measured into are one person": the accept covers
        # every pair of the identity at the time of the answer (each lies between its measured sides); pairs that
        # arise later (new detections, a later join) are new measurements and are asked anew
        covered += pairs
    if not crossed:
        return None
    crossed.sort(key=lambda p: (-p["instants"], p["tracklets"]))
    p = crossed[0]
    return {"item": {"kind": "geometry", "check": "two_poses",
                     "detail": {"instants": p["instants"], "heights": p["heights"], "camera": p["camera"], "t": p["t"],
                                "example": {"a": [p["example"][0]], "b": [p["example"][1]]}, "pair": True,
                                "pairs": len(covered), "cameras": len({x["camera"] for x in covered})}},
            "accepted": [list(x["example"]) for x in covered]}


# --------------------------------------------------------------------------- R1 / R2 / R3: the one pass
def multi(st: State) -> list[int]:
    """The identities with two or more tracklets (only they can hold a pair); kept per epoch."""
    cache = st.derived.epoch_cache("sametime.multi", 2)
    got = cache.get("ids")
    if got is None:
        with st.lock:
            e = st.epoch()
            got = [int(r["id"]) for r in st.identities() if r.get("n_tracklets", 2) >= 2]
        cache.put("ids", got, e)
    return got


def _scope(st: State, identities) -> list[int]:
    if identities is None:
        return list(multi(st))
    with st.lock:
        return sorted({int(i) for i in identities if i is not None and st.has_identity(int(i))})


def _measure(p: dict) -> dict:
    return {"camera": p["camera"], "tracklets": list(p["tracklets"]), "instants": p["instants"],
            "heights": p["heights"], "t": p["t"], "example": list(p["example"])}


def plan(st: State, identities=None, progress=None) -> dict:
    """Show only: what the rule would do on these identities (None: all). ``{epoch, items: [{identity, status, pairs,
    strongest, cut: {edges, sides} | None, held: [{statements, pairs, strongest}], waiting, odd, accepted}], counts}``
    - only identities with a conflict pair are listed."""
    started = time.perf_counter()
    ids = _scope(st, identities)
    items = []
    for k, i in enumerate(ids):
        if progress and k % 500 == 0:
            progress(k, len(ids))
        for _ in range(3):
            try:
                s = status(st, i)
                break
            except KeyError:  # changed while being read: read again
                s = None
                if not st.has_identity(i):
                    break
        if s is None or s["status"] == "clear":
            continue
        items.append(dict(s))
    counts = defaultdict(int)
    for it in items:
        counts[it["status"]] += 1
    return {"epoch": st.epoch(), "identities": len(ids), "items": items, "counts": dict(counts),
            "plan_s": round(time.perf_counter() - started, 2)}


def _sides_parts(st: State, sides) -> list:
    """After a withdrawal: per side, the identity holding most of its clear detections, and that part's clear count."""
    out = []
    for side in sides:
        clear: dict = defaultdict(int)
        for t in side:
            if st.has_tracklet(t):
                i = st.identity_of(t)
                if i is not None:
                    clear[i] += int(st.tracklet_summary(t)["n_clear"])
        if clear:
            i = max(clear, key=lambda x: (clear[x], -x))
            out.append((i, int(st.identity_summary(i)["n_clear"])))
        else:
            out.append((None, 0))
    return out


def _withdraw(st: State, item: dict, author: str) -> dict | None:
    """Apply one ``cut`` item if the identity is unchanged since it was computed (else None: compute again)."""
    from . import questions
    i = item["identity"]
    with st.lock:
        if not st.has_identity(i) or st.changed_any({i}, item["epoch"]):
            return None
        edges = [e for e in item["cut"]["edges"] if (st.edge(e) or {}).get("active")]
        if not edges:
            return None
        before = st.identity_summary(i)
        p = item["strongest"]
        ctx = {"same_time": {"identity": i, "pairs": item["pairs"], "measurement": _measure(p),
                             "sides": [len(x) for x in item["cut"]["sides"]], "links": len(edges)}}
        o = st.retract_edges(edges, author, source=SOURCE, context=ctx)
        parts = _sides_parts(st, item["cut"]["sides"])
    rec = {"identity": i, "evidence": o.evidence_id, "status": o.status, "links": edges, "measurement": _measure(p),
           "pairs": item["pairs"], "before": {"n": before["n"], "n_clear": before["n_clear"]},
           "parts": [{"identity": x, "n_clear": n} for x, n in parts], "dets_changed": int(o.changes.get("dets") or 0),
           "identities": list(o.changes.get("identities") or []), "raised": []}
    (a, na), (b, nb) = parts
    if a is not None and b is not None and a != b and min(na, nb) >= config.PEOPLE_MIN_CLEAR:
        big, small = (a, b) if na >= nb else (b, a)
        rec["raised"] = questions.raise_suspicion(
            st, author, [{"from": big, "identity": small}], REASON, cause=o.evidence_id,
            values={"camera": p["camera"], "t": p["t"], "time": _clock(p["t"]), "instants": p["instants"],
                    "links": len(edges), "count": len(edges)})
    return rec


def _clock(t: int) -> str:
    s = float(t) / config.SYNC_HZ
    return f"{int(s // 60)}:{s % 60:04.1f}"


def apply(st: State, plan_: dict, author: str = AUTHOR) -> dict:
    """Apply a plan's ``cut`` items (each revalidated: an identity changed since is computed again, at most 3 times),
    then the identities the withdrawals made are checked again (they are clear by construction; anything else is
    reported). Returns {withdrawn: [...], held, odd, skipped: [{identity, why}], apply_s}."""
    started = time.perf_counter()
    withdrawn, skipped = [], []
    todo = [it for it in plan_["items"] if it["status"] == "cut"]
    for it in todo:
        rec = None
        for _ in range(3):
            rec = _withdraw(st, it, author)
            if rec is not None:
                break
            try:
                it = status(st, it["identity"])
            except KeyError:
                it = None
            if it is None or it["status"] != "cut":
                break
        if rec is None:
            skipped.append({"identity": int(it["identity"]) if it else None,
                            "why": "changed" if it is None else it["status"]})
            continue
        withdrawn.append(rec)
    after = {x for r in withdrawn for x in r["identities"]}
    again = [s for s in plan(st, after)["items"] if s["status"] == "cut"] if after else []
    for s in again:  # by construction none (every pair has one end on each side); said if it happens
        skipped.append({"identity": s["identity"], "why": "still_cut"})
    return {"withdrawn": withdrawn, "held": [it for it in plan_["items"] if it["status"] == "held"],
            "odd": [it for it in plan_["items"] if it["status"] == "odd"], "skipped": skipped,
            "apply_s": round(time.perf_counter() - started, 2)}


def enforce(st: State, identities=None, author: str = AUTHOR) -> dict:
    """The standing rule on these identities (None: all): plan + apply. Called after every operation that can put a
    conflict pair under machine links: an import, a grouping, a reconcile, an answer or undo (its identities), a
    detection change. Nothing to do -> an empty report, nothing written."""
    if _geometry(st) is None:
        return {"withdrawn": [], "held": [], "odd": [], "skipped": [], "apply_s": 0.0, "no_geometry": True}
    p = plan(st, identities)
    if not any(it["status"] == "cut" for it in p["items"]):
        return {"withdrawn": [], "held": [it for it in p["items"] if it["status"] == "held"],
                "odd": [it for it in p["items"] if it["status"] == "odd"], "skipped": [], "apply_s": 0.0}
    return apply(st, p, author)


# --------------------------------------------------------------------------- the widest scope, for an admin
# The same pass over every person, shown first (``admin_plan``) and applied only as shown (``admin_apply`` with the
# plan's fingerprint: the evidence ids and statuses, ``reconcile.fingerprint``). Nothing here knows about a recording,
# a person or a statement: it is ``plan`` / ``apply`` with the scope "all".
def _said(st: State, ids) -> list:
    out = []
    for s in ids:
        row = st.evidence(int(s)) or {}
        out.append({"evidence": int(s), "author": row.get("author"), "ts": row.get("ts"), "kind": row.get("kind"),
                    "source": row.get("source")})
    return out


def _brief(st: State, it: dict) -> dict:
    """One plan item as the admin reads it: per person what would be withdrawn (with the measurement and the sides'
    sizes, and whether a comparison would be raised), what is held and by which answers, what is odd."""
    s = it["strongest"]
    out = {"identity": it["identity"], "status": it["status"], "pairs": it["pairs"], "accepted": it["accepted"],
           "measurement": _measure(s), "time": _clock(s["t"])}
    with st.lock:
        if it["status"] == "cut":
            sides = it["cut"]["sides"]
            clear = [sum(int(st.tracklet_summary(t)["n_clear"]) for t in side if st.has_tracklet(t)) for side in sides]
            out.update(links=[st.edge(e) and {"edge": e, "rule": st.edge(e)["source"], "score": st.edge(e)["score"]}
                              for e in it["cut"]["edges"]],
                       sides=[{"tracklets": len(x), "clear": c} for x, c in zip(sides, clear)],
                       comparison=bool(min(clear) >= config.PEOPLE_MIN_CLEAR))
        elif it["status"] == "held":
            item = prompt_pair(it)
            out.update(held=[{"statements": _said(st, h["statements"]), "pairs": h["pairs"],
                              "measurement": _measure(h["strongest"])} for h in it["held"]],
                       waiting=it["waiting"], asked=None if item is None else {
                           "statements": item["statements"], "measurement": _measure(item["pair"])})
        else:
            out["odd"] = _measure(it["odd"]) if it.get("odd") else None
    return out


def admin_plan(st: State, by: str) -> dict:
    """Show only, over every person: ``{fingerprint, epoch, counts, items: [_brief], plan_s}``; the plan is kept with
    the State (registry object ``sametime.admin_plan``) for ``admin_apply``."""
    from . import reconcile
    fp = reconcile.fingerprint(st)
    p = plan(st, None)
    shown = {"fingerprint": fp, "epoch": p["epoch"], "by": by, "identities": p["identities"], "counts": p["counts"],
             "items": [_brief(st, it) for it in p["items"]], "plan_s": p["plan_s"]}
    st.derived.put("sametime.admin_plan", {"fingerprint": fp, "plan": p, "shown": shown})
    return shown


class Stale(Exception):
    """The state changed after the plan was shown (an answer was saved): show the plan again."""


class NoPlan(Exception):
    """No plan was shown for this fingerprint."""


def admin_apply(st: State, fingerprint: str, by: str, backup_root=None) -> dict:
    """Apply the plan shown with this fingerprint, under the recording lock (reconcile.hold: changing requests get
    ``recording.locked`` meanwhile), after a backup of the state (``<data root>/_backups/<recording>.before_same_time-
    <time>/``: reconcile.snapshot - the database by SQLite backup, the arrays linked). Stale when anything was stated
    since the plan (nothing is applied); idempotent (a second apply finds nothing to withdraw). Returns the report:
    {backup, withdrawn: [{identity, evidence, links, measurement, parts, dets_changed, raised}], comparisons, held:
    [{identity, statements}], odd, skipped, changed: {identities, dets}, apply_s}."""
    from . import reconcile
    kept = st.derived.peek("sametime.admin_plan")
    if not kept or kept["fingerprint"] != fingerprint:
        raise NoPlan(fingerprint)
    with reconcile.hold(st, by, "same_time"):
        if reconcile.fingerprint(st) != fingerprint:
            raise Stale(fingerprint)
        root = Path(backup_root) if backup_root else Path(st.ws.root).parent / "_backups"
        backup = root / f"{st.ws.root.name}.before_same_time-{time.strftime('%Y%m%d-%H%M%S')}"
        reconcile.snapshot(st, backup)
        rep = apply(st, kept["plan"], by)
        st.verify()
    st.derived.drop("sametime.admin_plan")
    return {"backup": str(backup), "withdrawn": [
        {k: w[k] for k in ("identity", "evidence", "links", "measurement", "parts", "dets_changed", "raised")}
        for w in rep["withdrawn"]],
        "comparisons": sum(len(w["raised"]) for w in rep["withdrawn"]),
        "held": [{"identity": it["identity"], "asked": (prompt_pair(it) or {}).get("statements")} for it in rep["held"]],
        "odd": [it["identity"] for it in rep["odd"]], "skipped": rep["skipped"],
        "changed": {"identities": sorted({x for w in rep["withdrawn"] for x in w["identities"]}),
                    "dets": sum(w["dets_changed"] for w in rep["withdrawn"])}, "apply_s": rep["apply_s"]}


def register() -> None:
    State.register_standing(standing)
    State.register_separation(separation)

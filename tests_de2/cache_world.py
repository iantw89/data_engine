"""A synthetic recording with geometry AND appearance vectors for the cache-discipline tests (docs/REDESIGN.md 5a), a
generator of random edits through the one edit path, and the comparison of every cached read with a fresh
computation from a State loaded again from the stored files.

    w = make_world(tmp_path, monkeypatch)          # World: state, geometry, vectors, names
    acts = random_edit(w.state, rng)               # a list of edit actions (or None)
    problems = compare(w)                          # [] when every cache equals a fresh computation from a reload

Written to run against the code before the redesign too (the e1/e4/e6/e8/e9 regressions): only APIs both have.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from de2 import appearance
from de2.state import BAD_POSE, OUT, State
from test_geometry3d import build_scene

EXTRA = [("q0", 0, 1, 0, 59, 2), ("q1", 1, 1, 0, 59, 2), ("q2", 2, 1, 0, 59, 2),  # person 1 tracked twice
         ("p2c3", 3, 2, 32, 59, 0), ("r0", 3, 1, 0, 29, 1), ("r1", 3, 1, 30, 59, 1),
         ("s0", 0, 0, 0, 14, 1), ("s1", 1, 2, 40, 59, 1), ("s2", 2, 0, 10, 25, 1)]
NO_VECTORS = ("p0c3", "r0", "s0")  # tracklets without appearance vectors (the proposers' index must skip them right)


@dataclass
class World:
    state: State
    geometry: object
    cams: list
    boxes: np.ndarray
    kp: np.ndarray
    vectors: dict
    tracklets: dict
    dets: dict


def make_world(tmp_path, monkeypatch, name: str = "cw") -> World:
    sc = build_scene(tmp_path, name=name, extra=EXTRA)
    st = sc.state
    st.add_machine_edges("link", [(sc.dets["q0"][0], sc.dets["q1"][0], 0.9), (sc.dets["q1"][0], sc.dets["q2"][0], 0.9)],
                         checks=False)
    rng = np.random.default_rng(5)
    person = np.full(st.n_det, -1)
    for nm, k in sc.tracklets.items():
        person[sc.dets[nm]] = sc.person_of_tracklet[k]
    base = {p: rng.normal(size=16) for p in range(3)}
    skip = {d for nm in NO_VECTORS for d in sc.dets[nm]}
    keep = np.asarray([d for d in range(st.n_det) if d not in skip], np.int64)
    vectors = {}
    for model, noise in (("recording", 0.3), ("generic", 0.6)):
        v = np.stack([base[int(person[d])] + noise * rng.normal(size=16) for d in keep]).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        vectors[model] = (keep, v)
    monkeypatch.setattr(appearance, "load", lambda state: {m: (d.copy(), v) for m, (d, v) in vectors.items()})
    try:  # the single-camera tracker's ids for de2.groups (code before the groups has no such module)
        from de2 import groups
        monkeypatch.setattr(groups, "_load_tracker", lambda state: (np.asarray(state.det["cam"], np.int64) << 32)
                            | (np.asarray(state.det["frame"], np.int64) // 40))
    except ImportError:
        pass
    g = sc.geometry
    return World(st, g, sc.cams, g.boxes.arr, g.kp.arr, vectors, sc.tracklets, sc.dets)


# --------------------------------------------------------------------------- random edits (the one edit path)
def _ok(st, t):
    d = np.asarray(st.dets_of(t), np.int64)
    return d[(st.flags[d] & OUT) == 0]


def _idents(st, min_n=6):
    return [r for r in st.identities() if r["n"] >= min_n]


def _tracklet(st, rng, r, min_n=8):
    tls = [t for t in st.tracklets_of(r["id"]) if len(_ok(st, t)) >= min_n]
    return int(rng.choice(tls)) if tls else None


def random_edit(st, rng, kind=None, groups=False):
    """(actions, kind) of a random edit (actions None when the draw found nothing to do). groups: the draw includes
    a group accept / 'Not P' (one statement per member in one answer: State._apply_batch)."""
    with st.lock:
        rs = _idents(st)
        if not rs:
            return None, "none"
        kind = kind or str(rng.choice(["cut_move", "cut_move", "range", "range", "badpose", "merge", "merge", "split",
                                       "all", "fine", "one"] + (["group", "notgroup"] if groups else [])))
        r = rs[int(rng.integers(len(rs)))]
        t = _tracklet(st, rng, r)
        if t is None:
            return None, kind
        d = _ok(st, t)
        if kind == "cut_move":
            others = [x for x in rs if x["id"] != r["id"]]
            if not others or len(d) < 8:
                return None, kind
            o = others[int(rng.integers(len(others)))]
            to = _tracklet(st, rng, o, 3)
            if to is None:
                return None, kind
            k = int(rng.integers(3, len(d) - 3))
            nt = st.next_tracklet_id()
            return [{"action": "cut", "tracklet": t, "at": [int(d[k])], "seen": [int(d[0]), int(d[k])]},
                    {"action": "not_belong", "a": {"tracklets": [nt], "seen": [int(d[k])]},
                     "b": {"tracklets": [t], "seen": [int(d[0])]}},
                    {"action": "belong", "a": {"tracklets": [nt], "seen": [int(d[k])]},
                     "b": {"tracklets": [to], "identity": o["id"], "seen": [int(_ok(st, to)[0])]}}], kind
        if kind in ("range", "badpose"):
            a = int(rng.integers(0, len(d) - 2))
            b = min(len(d) - 1, a + int(rng.integers(1, 12)))
            v = "bad_pose" if kind == "badpose" else str(rng.choice(["not_object", "mixed", "unusable", "bad_pose"]))
            if kind == "badpose" and rng.random() < 0.5:
                return [{"action": "verdict", "dets": [int(x) for x in d[a:b + 1]], "verdict": "bad_pose"}], kind
            return [{"action": "verdict_range", "tracklet": t, "first": int(d[a]), "last": int(d[b]), "verdict": v}], kind
        if kind == "fine":
            dd = np.asarray(st.dets_of(t), np.int64)
            fl = dd[(st.flags[dd] & (OUT | BAD_POSE)) != 0]
            if not len(fl):
                return None, kind
            return [{"action": "verdict", "dets": [int(x) for x in fl[:20]], "verdict": "fine"}], kind
        if kind == "merge":
            others = [x for x in rs if x["id"] != r["id"]]
            if not others:
                return None, kind
            o = others[int(rng.integers(len(others)))]
            to = _tracklet(st, rng, o, 3)
            if to is None:
                return None, kind
            return [{"action": "belong", "a": {"tracklets": [t], "identity": r["id"], "seen": [int(d[0])]},
                     "b": {"tracklets": [to], "identity": o["id"], "seen": [int(_ok(st, to)[0])]}}], kind
        if kind == "one":
            return [{"action": "one_object", "tracklet": t, "seen": [int(d[0]), int(d[-1])]}], kind
        if kind in ("group", "notgroup"):  # a group accept / 'Not P': one statement per member, one answer (a batch)
            others = [x for x in rs if x["id"] != r["id"]]
            if len(others) < 2:
                return None, kind
            pick = [others[int(i)] for i in rng.choice(len(others), size=min(len(others), int(rng.integers(2, 6))),
                                                       replace=False)]
            b = {"tracklets": [t], "identity": r["id"], "seen": [int(d[0])]}
            acts = []
            for o in pick:
                to = _tracklet(st, rng, o, 3)
                if to is not None:
                    acts.append({"action": "belong" if kind == "group" else "not_belong",
                                 "a": {"tracklets": [to], "identity": o["id"], "seen": [int(_ok(st, to)[0])]},
                                 "b": dict(b)})
            return (acts or None), kind
        tls = [x for x in st.tracklets_of(r["id"]) if x != t and len(_ok(st, x))]
        if not tls:
            return None, kind
        u = int(rng.choice(tls))
        rel = "not_belong" if kind == "split" else "belong"
        return [{"action": rel, "a": {"tracklets": [t], "identity": r["id"], "seen": [int(d[0])]},
                 "b": {"tracklets": [u], "identity": r["id"], "seen": [int(_ok(st, u)[0])]}}], kind


# --------------------------------------------------------------------------- content of a State
def content_hash(st) -> str:
    """Everything the in-memory State holds that a derived value can depend on (ids included)."""
    with st.lock:
        h = hashlib.sha256()
        h.update(np.asarray(st._tl_of).tobytes())
        h.update(np.asarray(st._flags).tobytes())
        for k in sorted(st._cols):
            h.update(np.asarray(st._cols[k]).tobytes())
        for t in sorted(st._tracklets):
            r = st._tracklets[t]
            h.update(json.dumps([t, r.identity, st.dets_of(t).tolist()] + [getattr(r, k, None) for k in
                                ("n", "n_clear", "t0", "t1", "n_ok", "nc_ok", "t0_ok", "t1_ok")]).encode())
        for i in sorted(st._identities):
            r = st._identities[i]
            h.update(json.dumps([i, r.label, r.n, r.n_clear, r.t0, r.t1, sorted(st._members.get(i, ()))]).encode())
        for e in sorted(st._edges):
            x = st._edges[e]
            h.update(json.dumps([x.id, x.kind, x.ta, x.tb, x.active, x.source, x.score]).encode())
        h.update(json.dumps([sorted(st._rejects), sorted(st._member_st), sorted(st._one_obj)]).encode())
    return h.hexdigest()


def identity_signatures(st) -> dict:
    """{identity: digest of its content}: members, label, their detections and flags, the edges at its tracklets."""
    out = {}
    with st.lock:
        for i in st._identities:
            h = hashlib.sha256()
            r = st._identities[i]
            h.update(json.dumps([r.label]).encode())
            for t in sorted(st._members.get(i, ())):
                d = np.asarray(st.dets_of(t), np.int64)
                h.update(np.int64(t).tobytes() + d.tobytes() + np.asarray(st._flags[d]).tobytes())
                for eid in sorted(st._adj.get(t, ())):
                    x = st._edges[eid]
                    h.update(json.dumps([x.id, x.kind, x.ta, x.tb, x.active]).encode())
            out[i] = h.hexdigest()
    return out


# --------------------------------------------------------------------------- fresh from the stored files
def reload(w: World):
    """A State loaded again from the stored files (not the process-wide one) with its own fresh Geometry."""
    from de2.geometry3d import Geometry
    fs = State(w.state.ws)
    g2 = Geometry(fs, w.cams, w.boxes, w.kp, cache_dir=None)
    if hasattr(fs, "derived"):
        fs.derived.put("geometry", g2)
    else:  # the code before the registry
        Geometry.install(fs, g2)
    return fs, g2


def _same_pos(p, q) -> bool:
    if not (np.array_equal(p.t, q.t) and np.array_equal(p.dets, q.dets)):
        return False
    a, b = p.root, q.root
    return bool(np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)],
                                                                               atol=1e-6))


def _fresh_quality(fs, g2, i):
    """A person's 3D row computed now, from nothing kept: the rows triangulated again, classified again."""
    from de2 import quality
    ck, t, table, key, tl = g2.person_rows(i)
    used, conf, loo = g2._quality_rows(key, table)
    action, quiet, suspects = quality.classify(tl, key >= 0, used, conf, loo)
    return quality.Result(ck, t, table, tl, action, quiet, (table >= 0).sum(axis=1), suspects)


def compare(w: World, engine: bool = True) -> list:
    """Every cached read of the live State against a fresh computation from a reload; [] when all agree. Run with
    nothing else changing the State (the caller pauses its readers and waits for the background work)."""
    from de2 import config, done, looks, propose, questions, suspects
    from de2.grouping import decide
    from synthetic import fingerprint
    st, g = w.state, w.geometry
    problems = []
    fs, g2 = reload(w)
    try:
        a, b = fingerprint(st)["mem"], fingerprint(fs)["mem"]
        for k in a:
            if a[k] != b[k]:
                problems.append(("state_differs_from_reload", k))
        if hasattr(st, "_flags_c"):
            with st.lock:
                if not (np.array_equal(st._flags_c, st._flags) and np.array_equal(st._tl_of_c, st._tl_of)):
                    problems.append(("committed_copies_differ", None))
        ids = [r["id"] for r in fs.identities()]
        # geometry
        for i in ids:
            if not _same_pos(g.positions(i), g2._compute(fs.tracklets_of(i))):
                problems.append(("positions", i))
        # the 3D row (de2.quality: memo rows and the per-person result kept by content) against one computed now
        from de2 import quality
        for i in ids:
            mine, now = quality.compute(st, g, g.person_rows(i)), _fresh_quality(fs, g2, i)
            if not all(np.array_equal(getattr(mine, f), getattr(now, f)) for f in ("t", "dets", "tl", "action", "quiet")) \
                    or mine.suspects != now.suspects:
                problems.append(("quality", i))
        # the proposers' index (incremental) against one built now (D6)
        live = propose._index(st, g)
        fresh = propose._Index(fs, g2)
        fresh.refresh()
        for i in ids:
            k, k2 = live.pos_of.get(i), fresh.pos_of.get(i)
            if k is None or k2 is None or not live.valid[k] or not fresh.valid[k2]:
                if (k is None or not live.valid[k]) != (k2 is None or not fresh.valid[k2]):
                    problems.append(("index_row", i))
                continue
            for f in ("t0", "t1", "n_clear", "n_tracklets", "first_t", "last_t"):
                if getattr(live, f)[k] != getattr(fresh, f)[k2]:
                    problems.append(("index_" + f, i))
            if hasattr(fresh, "measured"):
                (ta, ra), (tb, rb) = live.measured(i), fresh.measured(i)
                if not (np.array_equal(ta, tb) and np.array_equal(ra, rb)):
                    problems.append(("index_track", i))
            for m in fresh._pooled_vec:
                pa, pb = live._pooled_vec[m].get(i), fresh._pooled_vec[m].get(i)
                if (pa is None) != (pb is None) or (pa is not None and not np.allclose(pa, pb, atol=1e-9)):
                    problems.append(("index_pooled_" + m, i))
        # links and attach (the proposers' kept results, and what the questions use)
        lim = 2 * config.QUESTION_MAX_CANDIDATES
        lone = [fs.tracklets_of(i)[0] for i in ids if len(fs.tracklets_of(i)) == 1]
        cached_links = getattr(propose, "links_cached", None)
        for i in ids:
            now = propose.links(fs, i, limit=lim)
            if cached_links is not None and cached_links(st, i, limit=lim) != now:
                problems.append(("links_cached", i))
            if propose.links(st, i, limit=lim) != now:
                problems.append(("links_live_index", i))
        cached_attach = getattr(propose, "attach_cached", None)
        for t in lone:
            now = propose.attach(fs, t)
            if cached_attach is not None and cached_attach(st, t) != now:
                problems.append(("attach_cached", t))
        if engine:
            eng = questions.Engine.of(st)
            for i in ids:
                if r_n_clear(fs, i) < 1:
                    continue
                mine = eng._links_of(i, stale_ok=False)
                if mine != propose.links(fs, i, limit=questions.LINKS_LIMIT if hasattr(questions, "LINKS_LIMIT")
                                         else lim):
                    problems.append(("engine_links", i))
            for i in ids:
                page = done.of_identity(st, i, wait=False)
                blocking = done.of_identity(fs, i)
                if page.get("pending"):
                    # 14.1 decision D: while the same-time pass is due (machine links hold a measured pair: an undo
                    # brought one back, a State-level commit ran without the follow-up pass) the page says pending -
                    # by design; it must be exactly that case, and the rest of the page must equal the computation
                    from de2 import sametime as _st
                    if _st.status(st, i, cut=False)["status"] != "cut":
                        problems.append(("done_pending_without_a_due_pass", i))
                    page = {k: v for k, v in page.items() if k != "pending"}
                    pure = dict((page.get("checks") or {}).get("pure") or {})
                    pure.pop("pending", None)
                    if page.get("checks"):
                        page = dict(page, checks=dict(page["checks"], pure=pure))
                if {k: v for k, v in page.items() if k != "pending"} != blocking:
                    problems.append(("done_page", i))
        # the same-time rule (docs/REDESIGN.md 14): its pairs, the accepts and each person's status, kept per identity
        from de2 import sametime
        for i in ids:
            if sametime.conflicts(st, i) != sametime.conflicts(fs, i):
                problems.append(("same_time_pairs", i))
            x = {k: v for k, v in sametime.status(st, i, cut=False).items() if k not in ("epoch", "cut")}
            y = {k: v for k, v in sametime.status(fs, i, cut=False).items() if k not in ("epoch", "cut")}
            if x != y:
                problems.append(("same_time_status", i))
        if sametime.accepts(st) != sametime.accepts(fs):
            problems.append(("same_time_accepts", None))
        # appearance: looks (content-keyed) and the join warning's tracklet means (decide.Looks)
        suspects._vecs(fs)
        if hasattr(suspects, "install"):
            suspects.install(fs, suspects._vecs(fs))
        for i in ids:
            for fn in ("mean_vector", "thumbs"):
                x, y = getattr(looks, fn)(st, i), getattr(looks, fn)(fs, i)
                if (x is None) != (y is None) or (x is not None and not np.allclose(np.asarray(x, float),
                                                                                  np.asarray(y, float), atol=1e-6)):
                    problems.append(("looks_" + fn, i))
            if looks.purity(st, i) != looks.purity(fs, i):
                problems.append(("looks_purity", i))
        # suggested groups of unassigned people (de2.groups): the chains kept at the epoch and the suggestions from them
        try:
            from de2 import groups
        except ImportError:
            groups = None
        if groups is not None:
            cg, fg = groups.chains(st), groups._compute(fs)
            if (cg.groups, cg.neigh, sorted(cg.small), cg.forbid) != (fg.groups, fg.neigh, sorted(fg.small), fg.forbid):
                problems.append(("groups_chains", None))
            else:
                ents = cg.groups + [[m] for m in sorted(cg.small) if m not in cg.group_of]
                for g_ in ents[:8]:
                    a = groups.decide(groups.signals(st, cg, g_, wait=True))
                    b = groups.decide(groups.signals(fs, fg, g_, wait=True))
                    if (a["person"], a["signature"], a["disagree"]) != (b["person"], b["signature"], b["disagree"]):
                        problems.append(("groups_suggestion", tuple(g_)))
        lk, lk2 = decide.looks_of(st), decide.looks_of(fs)
        for i in ids:
            ma, na = lk.group("recording", st.tracklets_of(i))
            mb, nb = lk2.group("recording", fs.tracklets_of(i))
            if na != nb or (ma is None) != (mb is None) or (ma is not None and not np.allclose(ma, mb, atol=1e-6)):
                problems.append(("decide_looks", i))
    finally:
        g2.close() if hasattr(g2, "close") else None
        fs._conn.close()
    return problems


def r_n_clear(st, i) -> int:
    try:
        return int(st.identity_summary(i)["n_clear"])
    except KeyError:
        return 0

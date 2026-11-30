"""A small synthetic scene for de2 tests: a few cameras, people walking in and out of view, tracklets with known
truth (some fragmented, some impure = an identity switch inside one tracklet), machine `same` edges (mostly right,
a few wrong ones with low scores) and some noise detections in no tracklet.

    ws, st, truth = make_workspace(tmp_path)            # de2 Workspace, open State, Truth
    scene = make_scene(seed=1, n_people=8)              # the arrays only, to call State.create yourself

Detections: one per person, camera and sync instant while visible; frame = t * FPS_MULT + camera; idx = row in that
frame. Nothing here reads real data or writes outside the given directory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from de2.state import State
from de2.workspace import Workspace

FPS_MULT = 3  # native frames per sync instant (30 fps against 10 Hz)


@dataclass
class Truth:
    n_people: int
    person_of_det: np.ndarray            # -1 for noise detections
    person_of_tracklet: dict             # tracklet -> person of its first detection
    switches: dict                       # impure tracklet -> det where the second person starts
    wrong_edges: list                    # machine edges (a, b) joining different people
    tracklets_of_person: dict = field(default_factory=dict)


@dataclass
class Scene:
    det: dict
    tracklet_of: np.ndarray
    tracklets: dict
    machine_edges: list
    truth: Truth


def make_scene(seed: int = 0, n_cams: int = 3, n_people: int = 6, n_instants: int = 400, p_fragment: float = 0.3,
               n_switches: int = 2, n_wrong: int = 3, n_noise: int = 40, rule: str = "link") -> Scene:
    rng = np.random.default_rng(seed)
    segs = []  # [cam, person, t0, t1]
    for p in range(n_people):
        for c in range(n_cams):
            k = int(rng.integers(1, 4))
            cuts = np.sort(rng.choice(np.arange(5, n_instants - 5), size=2 * k, replace=False))
            for j in range(k):
                segs.append([c, p, int(cuts[2 * j]), int(cuts[2 * j + 1])])
    # tracklets: list of parts [(person, t0, t1)] on one camera
    tracklets = []
    for c, p, t0, t1 in segs:
        if t1 - t0 >= 6 and rng.random() < p_fragment:
            m = int(rng.integers(t0 + 2, t1 - 2))
            tracklets.append((c, [(p, t0, m)]))
            tracklets.append((c, [(p, m + 1, t1)]))
        else:
            tracklets.append((c, [(p, t0, t1)]))
    # identity switches: one tracklet that continues with another person on the same camera
    switches_made = 0
    order = rng.permutation(len(tracklets))
    used = set()
    for i in order:
        if switches_made >= n_switches:
            break
        if i in used:
            continue
        ci, parts_i = tracklets[i]
        if len(parts_i) != 1:
            continue
        for j in order:
            if j == i or j in used:
                continue
            cj, parts_j = tracklets[j]
            if cj != ci or len(parts_j) != 1 or parts_j[0][0] == parts_i[0][0]:
                continue
            if parts_j[0][1] > parts_i[0][2] + 1:
                tracklets[i] = (ci, parts_i + parts_j)
                tracklets[j] = None
                used |= {i, j}
                switches_made += 1
                break
    tracklets = [x for x in tracklets if x is not None]

    cam, frame, t, person, tl = [], [], [], [], []
    for tid, (c, parts) in enumerate(tracklets):
        for p, t0, t1 in parts:
            ts = np.arange(t0, t1 + 1)
            cam.append(np.full(len(ts), c))
            frame.append(ts * FPS_MULT + c)
            t.append(ts)
            person.append(np.full(len(ts), p))
            tl.append(np.full(len(ts), tid))
    nz_cam = rng.integers(0, n_cams, n_noise)
    nz_t = rng.integers(0, n_instants, n_noise)
    cam.append(nz_cam)
    frame.append(nz_t * FPS_MULT + nz_cam)
    t.append(nz_t)
    person.append(np.full(n_noise, -1))
    tl.append(np.full(n_noise, -1))
    cam, frame, t = np.concatenate(cam), np.concatenate(frame), np.concatenate(t)
    person, tl = np.concatenate(person), np.concatenate(tl)
    # detection ids in store order (camera, frame); idx = row within the frame
    o = np.lexsort((tl, frame, cam))
    cam, frame, t, person, tl = cam[o], frame[o], t[o], person[o], tl[o]
    key = cam.astype(np.int64) * 10 ** 9 + frame
    first = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    idx = np.arange(len(key)) - np.repeat(first, np.diff(np.r_[first, len(key)]))
    n = len(cam)
    det = {"cameras": [f"cam{c}" for c in range(n_cams)], "cam": cam, "frame": frame, "idx": idx, "t": t,
           "clear": rng.random(n) < 0.7, "kept": tl >= 0}

    first_det = {}
    dets_of = {}
    for d in np.argsort(frame, kind="stable"):
        if tl[d] >= 0:
            dets_of.setdefault(int(tl[d]), []).append(int(d))
    for tid, ds in dets_of.items():
        first_det[tid] = ds[0]
    person_of_tracklet = {tid: int(person[ds[0]]) for tid, ds in dets_of.items()}
    switches = {}
    for tid, ds in dets_of.items():
        ps = person[ds]
        ch = np.flatnonzero(ps != ps[0])
        if len(ch):
            switches[tid] = ds[int(ch[0])]
    by_person: dict = {}
    for tid, ds in sorted(dets_of.items(), key=lambda kv: int(t[kv[1][0]])):
        by_person.setdefault(person_of_tracklet[tid], []).append(tid)
    edges = []
    for p, tids in sorted(by_person.items()):
        for x, y in zip(tids, tids[1:]):
            edges.append((rule, dets_of[x][-1], dets_of[y][0], float(rng.uniform(0.5, 1.0))))
    wrong = []
    tids = sorted(dets_of)
    while len(wrong) < n_wrong:
        x, y = (int(v) for v in rng.choice(tids, 2, replace=False))
        if person_of_tracklet[x] != person_of_tracklet[y]:
            a, b = dets_of[x][len(dets_of[x]) // 2], dets_of[y][len(dets_of[y]) // 2]
            edges.append((rule, a, b, float(rng.uniform(0.05, 0.3))))
            wrong.append((a, b))
    truth = Truth(n_people, person, person_of_tracklet, switches, wrong, by_person)
    meta = {tid: {"origin": f"import:{tid}"} for tid in dets_of}
    return Scene(det, tl, meta, edges, truth)


def make_workspace(tmp_path, seed: int = 0, name: str = "syn", **kw):
    """Create a de2 workspace for a synthetic scene under tmp_path. Returns (Workspace, State, Truth)."""
    scene = make_scene(seed=seed, **kw)
    ws = Workspace(name, tmp_path / name)
    st = State.create(ws, scene.det, scene.tracklet_of, scene.tracklets, scene.machine_edges,
                      source={"synthetic": {"seed": seed, **kw}})
    scene.truth.scene = scene
    return ws, st, scene.truth


def make_tiny(tmp_path, spans, edges=(), name: str = "tiny", rule: str = "link", clear: bool = True):
    """A hand-made workspace: tracklet k = spans[k] = (camera, t0, t1), one detection per instant; machine edges
    (k1, k2, score) join tracklet k1's last detection to k2's first. Returns (State, dets) where dets[k] is the
    time-ordered list of tracklet k's detection ids."""
    cam, frame, t, tl = [], [], [], []
    for k, (c, t0, t1) in enumerate(spans):
        ts = np.arange(t0, t1 + 1)
        cam += [c] * len(ts)
        frame += (ts * FPS_MULT + c).tolist()
        t += ts.tolist()
        tl += [k] * len(ts)
    cam, frame, t, tl = (np.array(x) for x in (cam, frame, t, tl))
    idx = np.zeros(len(cam), np.int64)
    seen: dict = {}
    for i, key in enumerate(zip(cam.tolist(), frame.tolist())):
        idx[i] = seen.get(key, 0)
        seen[key] = idx[i] + 1
    dets = [np.flatnonzero(tl == k)[np.argsort(frame[tl == k], kind="stable")].tolist() for k in range(len(spans))]
    det = {"cameras": [f"cam{c}" for c in range(int(cam.max()) + 1)], "cam": cam, "frame": frame, "idx": idx,
           "t": t, "clear": np.full(len(cam), clear)}
    medges = [(rule, dets[x][-1], dets[y][0], s) for x, y, s in edges]
    st = State.create(Workspace(name, tmp_path / name), det, tl, None, medges, source={"tiny": True})
    return st, dets


def state_hash(st: State) -> str:
    """Canonical hash of what a state MEANS, independent of ids that an undo cannot give back: the tracklet partition
    (tracklet id -> its detections), flags, active edges (kind, anchors, source, score, owner), the identity partition
    as sets of tracklets with their labels, and which statements are in force. Identity ids, evidence rows that
    were added and counters are left out."""
    import hashlib
    import json as _json
    with st.lock:
        first = {t: int(st.dets_of(t)[0]) if len(st.dets_of(t)) else -t - 1 for t in st._tracklets}
        tl = sorted(st.dets_of(t).tolist() for t in st._tracklets)  # tracklets by content (ids may be new)
        idents = sorted((sorted(first[t] for t in st._members[i]), st._identities[i].label) for i in st._identities)
        key = {}  # a statement by what it says, not by its row id (a redo makes new rows saying the same)
        for eid, kind, source, payload in st._conn.execute("SELECT id, kind, source, payload FROM evidence"):
            p = _json.loads(payload or "null") or {}
            if "action" in p:
                a = dict(p["action"])
                for s in ("a", "b"):
                    if isinstance(a.get(s), dict):
                        a[s] = {"seen": a[s]["seen"]}
                a.pop("tracklets", None) if a.get("action") == "tracklet_not_object" else None
                a.pop("tracklet", None)
                k = ("edit", _json.dumps(a, sort_keys=True))
            elif source.startswith("machine:") and kind == "same" and "edges" in p:
                k = (source, _json.dumps(p["edges"]))
            else:
                k = ("row", eid)
            # a digest, not the text: the key is repeated once per edge (a machine row's edge list is megabytes on a
            # real workspace, and its 30,000 edges each carried a copy into the blob: tens of GB)
            key[eid] = hashlib.sha1(_json.dumps(k).encode()).hexdigest()
        edges = sorted((e.kind, e.a, e.b, e.source, e.score, key.get(e.evidence))
                       for e in st._edges.values() if e.active)
        live = sorted((key[i], s) for i, s in st._conn.execute(
            "SELECT id, status FROM evidence WHERE status IN ('applied','noop','superseded') AND kind<>'undo'"))
        blob = _json.dumps({"tl": tl, "id": idents, "e": edges, "f": st.flags.tolist(), "live": live},
                           sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def fingerprint(st: State) -> dict:
    """Everything a state holds, in memory AND in the database and array files (for 'nothing changed' tests)."""
    with st.lock:
        mem = {
            "ident": dict(st._ident), "members": {k: sorted(v) for k, v in st._members.items() if v},
            "identities": {i: r.row() for i, r in st._identities.items()},
            "tracklets": {t: r.row() + tuple(getattr(r, k) for k in ("n_ok", "nc_ok", "t0_ok", "t1_ok"))
                          for t, r in st._tracklets.items()},
            "edges": {e.id: tuple(getattr(e, k) for k in e.__slots__) for e in st._edges.values()},
            "adj": {k: sorted(v) for k, v in st._adj.items() if v},
            "by_ev": {k: sorted(v) for k, v in st._by_ev.items() if v},
            "by_cut": {k: sorted(v) for k, v in st._by_cut.items() if v},
            "dets": {t: st.dets_of(t).tolist() for t in st._tracklets},
            "tl_of": st._tl_of.tolist(), "flags": st._flags.tolist(),
            "rejects": sorted(st._rejects), "member_st": sorted(st._member_st), "one_obj": sorted(st._one_obj),
            "counters": (st._next_edge, st._next_tracklet, st._next_identity, st._gen),
        }
        db = snapshot(st)
        db["evidence_all"] = st._conn.execute("SELECT * FROM evidence ORDER BY id").fetchall()
        db["asked"] = st._conn.execute("SELECT * FROM asked ORDER BY id").fetchall()
    return {"mem": mem, "db": db}


def snapshot(st: State) -> dict:
    """Everything a state stores except evidence time stamps: for comparing two states."""
    c = st._conn
    return {
        "tracklets": c.execute("SELECT * FROM tracklets ORDER BY id").fetchall(),
        "identities": c.execute("SELECT * FROM identities ORDER BY id").fetchall(),
        "edges": c.execute("SELECT * FROM edges ORDER BY id").fetchall(),
        "evidence": c.execute("SELECT id, author, source, kind, payload, status, result, retracts "
                              "FROM evidence ORDER BY id").fetchall(),
        "meta": c.execute("SELECT * FROM meta WHERE key NOT IN ('created') ORDER BY key").fetchall(),
        "tracklet_of": np.load(st.ws.tracklet_of_npy).tolist(),
        "flags": np.load(st.ws.flags_npy).tolist(),
    }

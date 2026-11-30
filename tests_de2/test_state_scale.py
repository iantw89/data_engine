"""de2.state at the scale of a real recording (docs/REDESIGN.md section 5): 2,000,000 detections, 26,000 tracklets,
14,000 identities, 30,000 machine edges. Targets: State.open < 5 s, any single operation < 100 ms."""
import gc
import time

import numpy as np

from de2.state import State
from de2.workspace import Workspace

N_DET, N_TL, N_ID, N_EDGE, N_CAM = 2_000_000, 26_000, 14_000, 30_000, 12
OP_LIMIT_S = 0.100
OPEN_LIMIT_S = 5.0


def big_scene(seed=0):
    rng = np.random.default_rng(seed)
    # identity of each tracklet: every identity gets one; the rest go to a few large ones and many small ones
    ident = np.r_[np.arange(N_ID), np.zeros(2000, np.int64), np.ones(1000, np.int64),
                  rng.integers(2, 3000, N_TL - N_ID - 3000)]
    rng.shuffle(ident)
    lengths = rng.integers(10, 145, N_TL)
    lengths = np.maximum(1, (lengths * (N_DET / lengths.sum())).astype(np.int64))
    lengths[0] = 3500  # one long tracklet (a receptionist), for the range verdict
    lengths[-1] += N_DET - lengths.sum()
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    cam = rng.integers(0, N_CAM, N_TL)
    t0 = rng.integers(0, 36_000, N_TL)
    tl = np.repeat(np.arange(N_TL), lengths)
    t = t0[tl] + (np.arange(N_DET) - starts[tl])
    frame = t * 3 + cam[tl]
    cam_d = cam[tl]
    key = cam_d.astype(np.int64) << 32 | frame
    o = np.argsort(key, kind="stable")
    ks = key[o]
    first = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    rank = np.arange(N_DET) - np.repeat(first, np.diff(np.r_[first, N_DET]))
    idx = np.empty(N_DET, np.int64)
    idx[o] = rank
    det = {"cameras": [f"c{i}" for i in range(N_CAM)], "cam": cam_d, "frame": frame, "idx": idx, "t": t,
           "clear": rng.random(N_DET) < 0.6}
    # machine edges: a chain through each identity's tracklets, then random edges inside identities
    by = np.argsort(ident, kind="stable")
    same = ident[by][1:] == ident[by][:-1]
    x, y = by[:-1][same], by[1:][same]
    seg_first = np.r_[0, np.flatnonzero(np.diff(ident[by])) + 1]
    seg_len = np.diff(np.r_[seg_first, N_TL])
    seg_of = np.repeat(np.arange(len(seg_first)), seg_len)
    extra = N_EDGE - len(x)
    multi = np.flatnonzero(seg_len[seg_of] > 1)
    p = rng.choice(multi, 2 * extra)
    q = seg_first[seg_of[p]] + rng.integers(0, seg_len[seg_of[p]])
    keep = np.flatnonzero(p != q)[:extra]
    x = np.r_[x, by[p][keep]]
    y = np.r_[y, by[q][keep]]
    assert len(x) == N_EDGE
    a = starts[x] + lengths[x] - 1
    b = starts[y]
    scores = rng.uniform(0.3, 1.0, len(a))
    edges = [("link", int(u), int(v), float(s)) for u, v, s in zip(a, b, scores)]
    return det, tl, edges, ident, starts, lengths


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def test_scale(tmp_path, capsys):
    t_all = time.perf_counter()
    (det, tl, edges, ident, starts, lengths), t_gen = timed(big_scene)
    ws = Workspace("big", tmp_path / "big")
    st, t_create = timed(lambda: State.create(ws, det, tl, None, edges, source={"synthetic": "scale"}))
    assert len(st._identities) == N_ID and st.n_det == N_DET
    st.close()
    st, t_open = timed(lambda: State.open(ws))

    sizes = {i: len(m) for i, m in st._members.items()}
    big = max(sizes, key=sizes.get)
    singles = [i for i, n in sizes.items() if n == 1][:20]
    members = st.tracklets_of(big)
    first = lambda tr: int(st.dets_of(tr)[0])  # noqa: E731
    times = {}
    # about as many open conflicts as felix has: 6 same_tracklet, 6 said_different held inside the largest identity
    for k in range(6):
        d = st.dets_of(members[20 + k])
        assert st.say_different([int(d[0])], [int(d[-1])], "u").status == "conflict"
        u, v = (first(st.tracklets_of(singles[8 + 2 * k + j])[0]) for j in (0, 1))
        st.say_different([u], [v], "u")
        st.say_same([u], [first(members[30 + k])], "u")
        assert st.say_same([v], [first(members[30 + k])], "u").status == "conflict"
    assert len(st.conflicts()) == 12

    def op(name, fn):
        gc.collect()  # a full collection of the earlier tests' garbage is not the operation's time
        out, dt = timed(fn)
        times[name] = dt
        return out

    s1 = op("say_same (two single tracklets)", lambda: st.say_same(
        [first(st.tracklets_of(singles[0])[0])], [first(st.tracklets_of(singles[1])[0])], "u"))
    s2 = op("say_same (into the largest identity)", lambda: st.say_same(
        [first(members[0])], [first(st.tracklets_of(singles[2])[0])], "u"))
    d1 = op("say_different (min cut in the largest identity)", lambda: st.say_different(
        [first(members[1])], [first(members[-1])], "u"))
    assert d1.status == "applied"
    tr = st.tracklets_of(st.identity_of(members[1]))[0]
    d = st.dets_of(tr)
    c1 = op("cut (rewrites tracklet_of)", lambda: st.cut(int(d[len(d) // 2]), "u"))
    r1 = op("reject tracklet (rewrites flags)", lambda: st.reject(tracklet=members[5], reason="not_object",
                                                                   author="u"))
    op("add_machine_edges (10 edges)", lambda: st.add_machine_edges(
        "attach", [(first(members[k]), first(st.tracklets_of(singles[3])[0]) if k == 2 else first(members[k + 1]),
                    0.7) for k in range(2, 12)]))
    lone = first(st.tracklets_of(singles[4])[0])
    st.say_different([lone], [first(members[-2])], "u")
    s3 = op("say_same (human different through machine edges: min cut in the largest identity)",
            lambda: st.say_same([lone], [first(members[3])], "u"))
    assert s3.status == "applied" and st.identity_of(st.tracklet_of_det(lone)) != st.identity_of(members[-2])
    d20 = st.dets_of(members[20])
    f1 = op("cut that frees a held same_tracklet different (12 open conflicts)",
            lambda: st.cut(int(d20[len(d20) // 2]), "u", keep_apart=False))
    assert [x[1] for x in f1.changes["retried"]] in (["applied"], ["noop"])
    op("retract say_same", lambda: st.retract(s2.evidence_id, "u"))
    op("retract say_different", lambda: st.retract(d1.evidence_id, "u"))
    op("retract cut (re-join)", lambda: st.retract(c1.evidence_id, "u"))
    op("retract reject", lambda: st.retract(r1.evidence_id, "u"))
    k = np.flatnonzero(st.det["cam"] == 0)[:1000]
    dc = op("change_detections (bulk: 1,000 retired, 1,000 appended)", lambda: st.change_detections(
        retire=k, append={"cam": np.zeros(1000), "frame": 2 ** 23 + np.arange(1000), "idx": np.zeros(1000),
                          "t": np.full(1000, -1)}, tracklet_of_new=np.full(1000, st.meta_get("next_tracklet")),
        new_tracklets={int(st.meta_get("next_tracklet")): "scale"}))
    op("retract change_detections (bulk)", lambda: st.retract(dc.evidence_id, "u", source="machine:detections"))
    # edits (section 12): preview and commit of each kind, and undo
    def sd(t, k=0, ident=False):
        d = st.dets_of(t)
        return {"tracklets": [t], "identity": st.identity_of(t) if ident else None, "seen": [int(d[k])]}

    members = st.tracklets_of(st.identity_of(members[40]))
    lone = [st.tracklets_of(i)[0] for i in sorted(st._members) if len(st._members[i]) == 1][100:110]
    edits = {
        "belong (two single tracklets)": [{"action": "belong", "a": sd(lone[0]), "b": sd(lone[1])}],
        "belong (into the largest identity)": [{"action": "belong", "a": sd(lone[2]), "b": sd(members[40], 0, True)}],
        "not_belong (min cut in the largest identity)": [{"action": "not_belong", "a": sd(members[41]),
                                                          "b": sd(members[-3], 0, True)}],
        "cut (rewrites tracklet_of)": [{"action": "cut", "tracklet": members[42],
                                        "at": [int(st.dets_of(members[42])[len(st.dets_of(members[42])) // 2])]}],
        "verdict unusable on a tracklet (rewrites flags)": [{"action": "verdict",
                                                             "dets": st.dets_of(members[43]).tolist(),
                                                             "verdict": "unusable"}],
    }
    for name, edit in edits.items():
        plan = op(f"preview {name}", lambda: st.preview(edit, "u"))
        a = op(f"commit {name}", lambda: st.commit(edit, "u", accept=True))
        assert a.plan["effect"]["dets"] == plan["effect"]["dets"]
    s1 = st.commit([{"action": "belong", "a": sd(lone[3]), "b": sd(members[44], 0, True)}], "u")
    op("preview not_belong against one statement (direct)", lambda: st.preview(
        [{"action": "not_belong", "a": sd(lone[3]), "b": sd(members[44])}], "v"))
    a = op("commit not_belong superseding it", lambda: st.commit(
        [{"action": "not_belong", "a": sd(lone[3]), "b": sd(members[44])}], "v", accept=True))
    assert a.superseded == [s1.answer]
    op("undo (restores the superseded statement)", lambda: st.undo(a.answer, "v"))
    last = st.log(1)[0]["answer"]
    op("undo of the undo (re-applies)", lambda: st.undo(last, "v"))
    long_d = st.dets_of(0)
    assert len(long_d) >= 3200
    rng = [{"action": "verdict_range", "tracklet": 0, "first": int(long_d[100]), "last": int(long_d[3099]),
            "verdict": "not_object", "seen": [int(long_d[100]), int(long_d[3099])]}]
    op("preview verdict_range (3,000 detections)", lambda: st.preview(rng, "u"))
    ra = op("commit verdict_range (3,000 detections)", lambda: st.commit(rng, "u"))
    assert ra.plan["effect"]["cut"] == [] and int((st.flags[long_d] & 1).sum()) == 3000
    op("verdicts_of (200 visible detections)", lambda: st.verdicts_of(long_d[:200]))
    op("undo verdict_range (3,000 detections)", lambda: st.undo(ra.answer, "u"))
    op("identities()", lambda: st.identities())
    op("tracks_of(largest)", lambda: st.tracks_of(big))
    op("det_of_key (first call builds the index)", lambda: st.det_of_key(st.key_of_det(12345)))
    _, t_verify = timed(st.verify)

    with capsys.disabled():
        print(f"\n[de2 scale] {N_DET:,} dets, {N_TL:,} tracklets, {N_ID:,} identities, {len(edges):,} machine edges; "
              f"largest identity {sizes[big]} tracklets")
        print(f"[de2 scale] generate {t_gen:.2f} s, create {t_create:.2f} s, open {t_open:.2f} s, "
              f"verify {t_verify:.2f} s")
        for k, v in times.items():
            print(f"[de2 scale]   {k}: {v * 1000:.1f} ms")
        print(f"[de2 scale] total {time.perf_counter() - t_all:.1f} s")
    assert t_open < OPEN_LIMIT_S
    slow = {k: v for k, v in times.items() if not k.startswith("det_of_key") and "bulk" not in k and v > OP_LIMIT_S}
    assert not slow, slow

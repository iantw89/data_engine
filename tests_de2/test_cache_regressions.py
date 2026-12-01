"""The cache audit's reproductions (2026-11-30, e1 / e4 / e6 / e8 / e9) as regression tests on a synthetic recording
with geometry and appearance vectors. Each failed on the code before the redesign of derived state (docs/REDESIGN.md
5a) and passes after; they use only APIs both have, so they can be run against either.

e1  a committed bad_pose verdict (and its undo) never reached the identity's cached positions (D1).
e4  a reader on another thread read the flags of a preview's dry run and kept what it computed (D2).
e6  decide.Looks / looks kept a tracklet's appearance under counts and a SUM of flags: a "mixed" verdict moved from one
    detection to another kept the key (D4, D4b).
e8  the proposers' index kept up to date differed from one built from scratch (D6: the first build counted a tracklet
    again for each member tracklet without vectors before it).
e9  live links differed from links over a fresh index (D6, through the appearance similarity)."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from cache_world import make_world, reload, _same_pos
from de2 import edits, looks, propose, suspects
from de2.grouping import decide
from de2.state import OUT, State

USER = "ana"


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


def _load_vectors(st):
    held = suspects._vecs(st)
    if hasattr(suspects, "install"):
        suspects.install(st, held)
    else:  # the code before the registry
        suspects._vectors[st] = held


def _fresh_positions(w, identity):
    fs, g2 = reload(w)
    try:
        return g2._compute(fs.tracklets_of(identity))
    finally:
        fs._conn.close()


def test_e1_a_bad_pose_verdict_and_its_undo_reach_the_positions(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    i = st.identity_of(w.tracklets["p0c0"])
    before = g.positions(i)
    assert before.measured[5:16].all()
    bad = w.dets["p0c0"][5:16] + w.dets["p0c1"][5:16]  # two of its three views: no longer measured there
    a = st.commit([{"action": "verdict", "dets": bad, "verdict": "bad_pose"}], USER)
    after = g.positions(i)
    assert not after.measured[5:16].any(), "a committed bad_pose verdict must reach the positions"
    assert _same_pos(after, _fresh_positions(w, i))
    st.undo(a.answer, USER)
    assert _same_pos(g.positions(i), _fresh_positions(w, i)) and g.positions(i).measured[5:16].all()


def test_e4_a_reader_on_another_thread_never_keeps_what_a_dry_run_showed(tmp_path, monkeypatch):
    """Forced interleaving: B (positions of person 1) pauses right after its last tracklet read; A previews "not a
    person" on a stretch of person 1's first tracklet and lets B finish INSIDE the dry run; then nothing B kept may
    differ from a fresh computation."""
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    i = st.identity_of(w.tracklets["p1c0"])
    members = st.tracklets_of(i)
    last = members[-1]
    at_point, go_on = threading.Event(), threading.Event()
    # B pauses after its last read made under the lock: the old geometry read each tracklet under it and the flags
    # without it (paused after the last tracklet); the redesigned one reads a group in one locked read (paused after
    # the identity's member list)
    method = "tracklets_of" if hasattr(g, "_read") else "dets_of"
    real = getattr(State, method)

    def hooked(self, x):
        out = real(self, x)
        if threading.current_thread().name == "B" and not at_point.is_set() and \
                (method == "tracklets_of" or int(x) == int(last)):
            at_point.set()
            go_on.wait(30)
        return out

    monkeypatch.setattr(State, method, hooked)
    tb = threading.Thread(target=lambda: g.positions(i), name="B")
    tb.start()
    assert at_point.wait(30)
    d = np.asarray(st.dets_of(members[0]), np.int64)
    d = d[(st.flags[d] & OUT) == 0]
    real_plan = st._plan_from

    def plan_from(ctx):  # inside the dry run: B goes on (the old code finished here, reading the dry run's flags)
        go_on.set()
        tb.join(0.5)
        return real_plan(ctx)

    monkeypatch.setattr(st, "_plan_from", plan_from)
    st.preview([{"action": "verdict_range", "tracklet": members[0], "first": int(d[0]), "last": int(d[-1]),
                 "verdict": "not_object"}], USER)
    monkeypatch.undo()
    tb.join(30)
    assert not tb.is_alive()
    assert _same_pos(g.positions(i), _fresh_positions(w, i)), "a dry run's flags were kept"


def test_e6_appearance_follows_a_verdict_moved_between_detections(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st = w.state
    _load_vectors(st)
    t = w.tracklets["p1c0"]
    i = st.identity_of(t)
    lk = decide.looks_of(st)
    x, y = w.dets["p1c0"][5], w.dets["p1c0"][40]
    st.commit([{"action": "verdict", "dets": [x], "verdict": "mixed"}], USER)
    lk.group("recording", [t])
    looks.mean_vector(st, i)
    st.commit([{"action": "verdict", "dets": [x], "verdict": "fine"}, {"action": "verdict", "dets": [y],
                                                                        "verdict": "mixed"}], USER)
    assert int(st.flags[x]) == 0 and int(st.flags[y]) != 0
    # fresh: the unit mean of the recording model's vectors of the usable detections
    det, vec = w.vectors["recording"]
    pos = {int(d): k for k, d in enumerate(det)}

    def fresh(tracklets):
        dd = np.concatenate([np.asarray(st.dets_of(u), np.int64) for u in tracklets])
        dd = dd[(st.flags[dd] & OUT) == 0]
        xs = np.asarray([vec[pos[int(d)]] for d in dd if int(d) in pos], np.float64)
        s = xs.sum(axis=0)
        return s / np.linalg.norm(s), len(xs)

    m, n = lk.group("recording", [t])
    fm, fn = fresh([t])
    assert n == fn and np.allclose(m, fm, atol=1e-6), "decide.Looks kept the appearance from before"
    mv = looks.mean_vector(st, i)
    assert np.allclose(mv, fresh(st.tracklets_of(i))[0], atol=1e-5), "looks kept the mean from before"


def _commits(w):
    """Edits that touch the identity holding person 1's tracklets and r0 (no vectors) before r1 (vectors) - in the old
    first build r1 was counted twice - and two others."""
    st, t = w.state, w.tracklets
    p1 = st.identity_of(t["p1c0"])
    st.commit([{"action": "belong", "a": {"tracklets": [t["r0"], t["r1"]], "seen": [w.dets["r0"][0], w.dets["r1"][0]]},
                "b": {"tracklets": [t["p1c0"]], "identity": p1, "seen": [w.dets["p1c0"][0]]}}], USER, accept=True)
    st.commit([{"action": "verdict", "dets": w.dets["p0c0"][3:9], "verdict": "mixed"}], USER, accept=True)
    st.commit([{"action": "belong", "a": {"tracklets": [t["p2c3"]], "seen": [w.dets["p2c3"][0]]},
                "b": {"tracklets": [t["p2c0"]], "seen": [w.dets["p2c0"][0]]}}], USER, accept=True)


def test_e8_the_proposers_index_kept_up_to_date_equals_one_built_now(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    live = propose._index(st, g)
    _commits(w)
    live = propose._index(st, g)
    fs, g2 = reload(w)
    try:
        fresh = propose._Index(fs, g2)
        fresh.refresh()
        bad = []
        for i, k in fresh.pos_of.items():
            if not fresh.valid[k]:
                continue
            k1 = live.pos_of.get(i)
            assert k1 is not None and live.valid[k1], i
            for m in fresh._pooled_vec:
                a, b = live._pooled_vec[m].get(i), fresh._pooled_vec[m].get(i)
                if (a is None) != (b is None) or (a is not None and not np.allclose(a, b, atol=1e-9)):
                    bad.append((m, i))
        assert not bad, f"pooled appearance differs from a rebuild for {bad}"
    finally:
        fs._conn.close()


def test_e9_live_links_equal_links_over_a_fresh_index(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    st, g = w.state, w.geometry
    for r in st.identities():
        propose.links(st, r["id"])  # the index built, as the pages do
    _commits(w)
    fs, g2 = reload(w)
    try:
        for r in fs.identities():
            assert propose.links(st, r["id"], limit=16) == propose.links(fs, r["id"], limit=16), r["id"]
    finally:
        fs._conn.close()

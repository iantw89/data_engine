"""de2.lookalikes: the Person page's "Add look-alike pieces" - which fragments are offered (a look from the person's
tracklets that look like the rest of them and those a labeler confirmed, strict views only, never one seen with the person, never one a person placed), and the commit: one
answer of the labeler whose links are its machine follow-up, refused where a human "not the same" stands, and taken
back whole by Undo (and given again by redo)."""
import numpy as np
import pytest

from de2 import config, edits, lookalikes
from de2.state import EDIT_KINDS
from synthetic import make_tiny, state_hash

# X = tracklets 0..3 (four cameras, t 0-9, machine links); A = 4 (cam0, t 20-29), B = 5 (cam1, t 20-29),
# C = 6 (cam0, t 5-9: seen with X in cam0)
SPANS = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29), (1, 20, 29), (0, 5, 9)]
EDGES = [(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9)]


def install(monkeypatch, st, d, looks: dict, held=(0, 1, 2, 3), full=None):
    """Vectors per tracklet (looks: tracklet -> unit vector); `held`: the tracklets a labeler's `same` holds; `full`:
    the detections with a full pose (default all); persons from 20 usable detections."""
    n = st.n_det
    vec = np.zeros((n, 4), np.float32)
    have = np.zeros(n, bool)
    for t, v in looks.items():
        vec[d[t]] = v
        have[d[t]] = True
    dets = np.flatnonzero(have).astype(np.int64)
    monkeypatch.setattr(lookalikes, "_vectors", lambda st_: (dets, vec[dets], None))
    monkeypatch.setattr(lookalikes, "_held_tracklets", lambda st_, tls: [int(t) for t in tls if int(t) in set(held)])
    ok = np.ones(n, bool) if full is None else np.isin(np.arange(n), list(full))
    monkeypatch.setattr(lookalikes, "_full_pose", lambda st_, ds: ok[np.asarray(ds, np.int64)])
    monkeypatch.setattr(config, "LOOKALIKE_FRAGMENT_MAX_DETS", 20)


E1, E2 = np.array([1, 0, 0, 0], np.float32), np.array([0, 1, 0, 0], np.float32)


def scene(tmp_path):
    return make_tiny(tmp_path, SPANS, edges=EDGES, name="alike")


def request(st, fragments):
    return {"level": "identity", "action": "lookalikes", "targets": [st.identity_of(0)], "fragments": fragments}


def test_offered_only_what_looks_like_the_person(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1, 5: E2, 6: E1})
    found = lookalikes.find(st, x, admin=True)
    assert found["ready"]
    # A looks like X; B does not; C looks like X but is seen with X in cam0 at t 5-9 (two objects)
    assert [f["identity"] for f in found["fragments"]] == [st.identity_of(4)]
    f = found["fragments"][0]
    assert f["n"] == 10 and f["n_tracklets"] == 1 and f["cameras"] == ["cam0"] and f["details"]["cos"] >= 0.99
    assert all(int(st.tracklet_of[x_["det"]]) == 4 for x_ in f["images"])
    assert "details" not in lookalikes.find(st, x)["fragments"][0]  # a labeler sees no scores


def test_a_look_without_answers_and_strict_views_only(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    # nobody answered about X: its look is its own tracklets'
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1}, held=())
    assert [f["identity"] for f in lookalikes.find(st, x)["fragments"]] == [st.identity_of(4)]
    # no full pose of X at all: no look
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1}, held=(), full=[*d[4]])
    assert lookalikes.find(st, x) == {"identity": x, "ready": False, "fragments": [], "dets": 0, "reason": "few_views"}
    # A has too few full poses (2 < LOOKALIKE_MIN_VIEWS): never compared
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1}, full=[*d[0], *d[1], d[4][0], d[4][1]])
    assert lookalikes.find(st, x)["fragments"] == []
    assert lookalikes.find(st, st.identity_of(4))["reason"] == "not_a_person"


def test_a_tracklet_unlike_the_rest_is_left_out_of_the_look(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    E3 = np.array([0.6, 0.8, 0, 0], np.float32)  # cos 0.6 with E1: neither with X's look nor with B's
    # tracklet 3 of X looks like B: left out, X's look stays E1, B is not offered, A is
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E2, 4: E1, 5: E2}, held=())
    assert lookalikes._look_tracklets(st, lookalikes._vectors(st), st.tracklets_of(x)) == [0, 1, 2]
    assert [f["identity"] for f in lookalikes.find(st, x)["fragments"]] == [st.identity_of(4)]
    # a tracklet a labeler's "same" holds always counts
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E3, 4: E1, 5: E2}, held=(3,))
    assert lookalikes._look_tracklets(st, lookalikes._vectors(st), st.tracklets_of(x)) == [0, 1, 2, 3]


def test_a_placed_fragment_is_never_moved(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1}, held=(0, 1, 2, 3, 4))
    assert lookalikes.find(st, st.identity_of(0))["fragments"] == []


def test_one_answer_its_links_a_machine_follow_up_undo_and_redo(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1, 5: E2})
    frag = st.identity_of(4)
    before = state_hash(st)
    pv = edits.preview(st, request(st, [frag]), "lab")
    assert state_hash(st) == before
    assert pv["sentence"]["code"] == "edit.effect.lookalikes" and pv["sentence"]["values"]["count"] == 1
    out = edits.commit(st, request(st, [frag]), "lab")
    assert st.identity_of(4) == x
    assert out["result"]["code"] == "edit.result.lookalikes" and out["result"]["values"]["dets"] == 10
    rows = [r for r in st.log(limit=20) if r["id"] >= out["answer"]]
    human = [r for r in rows if r["source"] == "human"]
    machine = [r for r in rows if r["source"] == "machine:lookalike"]
    assert [r["kind"] for r in human] == ["lookalikes"] and "lookalikes" in EDIT_KINDS
    assert len(machine) == 1 and machine[0]["kind"] == "same" and machine[0]["follows"] == out["answer"]
    # the join is the machine's: no human `same` link holds the piece
    assert not any(e["source"] == "human" for e in st.edges_of_tracklet(4, kind="same"))
    st.verify()
    after = state_hash(st)
    u = edits.undo(st, out["answer"], "lab")
    assert st.identity_of(4) != x and state_hash(st) == before
    st.verify()
    edits.undo(st, u["answer"], "lab")  # undo of the undo: given again, once
    assert st.identity_of(4) == x and state_hash(st) == after
    assert len([r for r in st.log(limit=50) if r["source"] == "machine:lookalike" and r["status"] == "applied"]) == 1
    st.verify()


def test_refused_where_a_person_said_not_the_same(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E1})
    frag = st.identity_of(4)
    edits.commit(st, {"level": "identity", "action": "apart", "targets": [frag], "seen": [d[4][1]],
                      "other": {"identity": x, "seen": [d[0][1]]}}, "lab")
    assert lookalikes.find(st, x)["fragments"] == []  # never offered against a person's "not the same"
    with pytest.raises(edits.Stale):
        edits.commit(st, request(st, [frag]), "lab")
    assert st.identity_of(4) != x


def test_a_page_drawn_before_a_change_is_stale(tmp_path, monkeypatch):
    st, d = scene(tmp_path)
    install(monkeypatch, st, d, {0: E1, 1: E1, 2: E1, 3: E1, 4: E2})
    with pytest.raises(edits.Stale):
        edits.commit(st, request(st, [st.identity_of(4)]), "lab")  # no longer looks alike: nothing to add


def test_vectors_of_too_few_clear_views_are_no_vectors(tmp_path, monkeypatch):
    """Vectors that cover too few of the clear views (missing, or void after a re-detection) are "appearance not
    ready", not "too few views" of every person."""
    from de2 import appearance
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    vec = np.tile(E1, (st.n_det, 1))
    some = np.sort(np.concatenate([d[t][:2] for t in range(7)])).astype(np.int64)  # 2 of 10 per tracklet
    monkeypatch.setattr(appearance, "load", lambda st_: {config.LOOKALIKE_MODEL: (some, vec[some])})
    assert lookalikes.find(st, x)["reason"] == "no_vectors"
    every = np.arange(st.n_det, dtype=np.int64)
    monkeypatch.setattr(appearance, "load", lambda st_: {config.LOOKALIKE_MODEL: (every, vec)})
    st.derived.put("lookalikes.vectors", None)
    assert lookalikes.find(st, x)["reason"] != "no_vectors"

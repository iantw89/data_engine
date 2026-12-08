"""The re-check after an answer (de2/grouping/recheck.py): the grouping's rules on the people an answer changed, its
joins belonging to the answer (undo withdraws them), a person's statement never overridden."""
from __future__ import annotations

import pytest

from de2 import config, edits
from de2.grouping import recheck
from test_geometry3d import build_scene


@pytest.fixture()
def scene(tmp_path, monkeypatch):
    # f1 (3 instants) and f5 (5 instants): person 1 seen by camera 3 alone, each its own unassigned person
    sc = build_scene(tmp_path, extra=[("f1", 3, 1, 40, 42, 0), ("f5", 3, 1, 50, 54, 0)])
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 20)
    monkeypatch.setattr(edits.FollowUps, "background", False)
    return sc


def _ident(sc, name):
    return sc.state.identity_of(sc.tracklets[name])


def test_the_recheck_joins_what_fits_a_changed_person_and_leaves_unchanged_pairs(scene):
    sc = scene
    st = sc.state
    p1, p0c3 = _ident(sc, "p1c0"), _ident(sc, "p0c3")
    rep = recheck.run(st, {p1})
    assert _ident(sc, "f1") == p1 and _ident(sc, "f5") == p1
    assert sum(rep["committed"].values()) == 2
    assert sorted(t for j in rep["joined"] for t in j["tracklets"]) == sorted([sc.tracklets["f1"], sc.tracklets["f5"]])
    assert all(j["identity"] == p1 for j in rep["joined"])
    # p0's own camera-3 tracklet is not tried again: neither p0 nor it changed
    assert _ident(sc, "p0c3") == p0c3 != _ident(sc, "p0c0")


def test_nothing_changed_nothing_tried(scene):
    st = scene.state
    assert recheck.run(st, set())["committed"] == {}
    assert recheck.run(st, None)["skipped"] == "everything_changed"


def test_an_answer_rechecks_its_people_and_undo_takes_the_joins_back(scene, monkeypatch):
    sc = scene
    st = sc.state
    p1 = _ident(sc, "p1c0")
    d = sc.dets
    out = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [sc.tracklets["p1c2"]],
                            "seen": {str(sc.tracklets["p1c2"]): [d["p1c2"][5]]}, "identity": p1,
                            "rest": [d["p1c0"][5], d["p1c1"][5]]}, "u")
    keep = _ident(sc, "p1c0")
    assert _ident(sc, "f1") == keep and _ident(sc, "f5") == keep
    assert _ident(sc, "p1c2") != keep  # the person said it is not this person: never joined back
    assert any(n["code"] == "edit.note.recheck" for n in out["notes"])
    for name in ("f1", "f5"):
        edges = st.edges_of_tracklet(sc.tracklets[name], kind="same")
        assert edges and all(e["source"].startswith("machine:") for e in edges)
    edits.undo(st, out["answer"], "u")
    p1 = _ident(sc, "p1c0")
    assert _ident(sc, "p1c2") == p1
    assert _ident(sc, "f1") != p1 and _ident(sc, "f5") != p1 and _ident(sc, "f1") != _ident(sc, "f5")
    assert all(e["source"] != "machine:fragment" for n in ("f1", "f5")
               for e in st.edges_of_tracklet(sc.tracklets[n], kind="same", active=True))


def test_what_changed_hands():
    import numpy as np
    # identity 1 = tracklets 0, 1, 2; 2 = 3, 4. After: 2 went to its own person 7, 4 joined 1, 5 is new (a cut)
    before = np.array([1, 1, 1, 2, 2], np.int64)
    now = np.array([1, 1, 7, 2, 1, 1], np.int64)
    assert recheck.moved(before, now).tolist() == [2, 4, 5]
    # a merge of two whole people: the smaller side changed hands, the bigger did not
    assert recheck.moved(before, np.array([1, 1, 1, 1, 1], np.int64)).tolist() == [3, 4]
    assert recheck.moved(before, before.copy()).tolist() == []


def test_only_where_the_answer_changed_hands(scene):
    sc = scene
    st = sc.state
    p1 = _ident(sc, "p1c0")
    rep = recheck.run(st, {p1}, before=recheck.membership(st))  # p1 "changed" but no tracklet changed hands
    assert rep["rounds"] == 0 and rep["committed"] == {}
    assert _ident(sc, "f1") != p1

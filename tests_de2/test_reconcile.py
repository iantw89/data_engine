"""Reconcile (de2.reconcile): a plan that never changes the state, apply as logged machine statements, undo, stale
plans, the lock. Synthetic workspaces; a registered check stands in for the geometry (seen apart)."""
from __future__ import annotations

import threading

import numpy as np
import pytest

from de2 import reconcile
from de2.reconcile import Locked
from de2.state import State
from synthetic import make_tiny, make_workspace, snapshot

# tracklets 0 and 1 overlap (two cameras), 2 follows on camera 0, 3 is alone on camera 1 later
SPANS = [(0, 0, 20), (1, 0, 20), (0, 25, 40), (1, 60, 80)]
EDGES = [(0, 1, 0.9), (1, 2, 0.5)]


def refuse(pairs):
    """A check refusing to merge groups that put the two tracklets of a pair on different sides."""
    def check(state, ta, tb):
        for x, y in pairs:
            if (x in ta and y in tb) or (y in ta and x in tb):
                return {"kind": "seen_apart", "detail": {"why": "test"}}
        return None
    return check


def partition(st):
    return sorted(sorted(st.tracklets_of(r["id"])) for r in st.identities())


def test_plan_changes_nothing_and_lists_the_refused_link(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS, EDGES)
    State.register_check(refuse([(1, 2)]))
    before = snapshot(st)
    plan = reconcile.plan(st, workdir=tmp_path)
    assert snapshot(st) == before
    assert plan.notes == ["no_geometry"]
    assert [(i["op"], i["rule"], i["ta"], i["tb"], i["reason"]["kind"]) for i in plan.items] == \
        [("remove", "link", 1, 2, "seen_apart")]
    assert plan.effect["splits"] and plan.effect["dets_changing"] == len(dets[2])
    assert plan.counts["remove"] == 1 and plan.counts["add"] == 0
    assert not list(tmp_path.glob("de2-reconcile-*"))  # the snapshot is removed


def test_apply_and_undo(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS, EDGES)
    State.register_check(refuse([(1, 2)]))
    plan = reconcile.plan(st, workdir=tmp_path)
    start = partition(st)
    rec = reconcile.apply(st, plan, "boss")
    assert partition(st) == sorted([[0, 1], [2], [3]])
    assert rec["verify"] == "ok" and rec["accepted"] == [1]
    authors = {r["author"] for r in st.log(limit=20)[:len(rec["written"])]}
    assert authors == {"reconcile:" + rec["id"]}
    unlink = [w for w in rec["written"] if w["op"] == "unlink"][0]
    row = st.evidence(unlink["evidence"])
    assert row["kind"] == "unlink" and row["payload"]["context"]["reconcile"] == rec["id"]
    assert reconcile.records(st)[-1]["id"] == rec["id"]
    # a new plan finds nothing more to do
    assert reconcile.plan(st, workdir=tmp_path).items == []
    reconcile.undo(st, rec["id"], "boss")
    assert partition(st) == start
    st.verify()


def test_partial_accept_keeps_the_rest_reviewable(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS + [(0, 45, 55)], EDGES + [(2, 4, 0.5)])
    State.register_check(refuse([(1, 2), (2, 4)]))
    plan = reconcile.plan(st, workdir=tmp_path)
    assert len(plan.items) == 2 and all(i["status"] == "open" for i in plan.items)
    first = next(i for i in plan.items if (i["ta"], i["tb"]) == (2, 4))
    other = next(i for i in plan.items if (i["ta"], i["tb"]) == (1, 2))
    rec = reconcile.apply(st, plan, "boss", accept=[first["id"]])
    assert rec["accepted"] == [first["id"]]
    assert first["status"] == "applied" and other["status"] == "open"  # still reviewable, re-checked
    st.say_same([dets[3][0]], [dets[0][0]], "ana")  # the state moves on: the item's identity changed
    assert reconcile.revalidate(st, plan) == []  # re-checked with the checks: still a problem
    rec = reconcile.apply(st, plan, "boss", accept=[other["id"]])
    assert other["status"] == "applied" and rec["accepted"] == [other["id"]]
    assert st.identity_of(2) != st.identity_of(1) and st.identity_of(4) != st.identity_of(2)
    st.verify()


def test_items_that_no_longer_apply_say_why(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS + [(0, 45, 55)], EDGES + [(2, 4, 0.5)])
    State.register_check(refuse([(1, 2), (2, 4)]))
    plan = reconcile.plan(st, workdir=tmp_path)
    item = next(i for i in plan.items if (i["ta"], i["tb"]) == (2, 4))
    st.say_different([dets[2][0]], [dets[4][0]], "ana")  # a person separates them first
    changed = reconcile.revalidate(st, plan)
    assert {"id": item["id"], "status": "gone", "why": item["why"], "was": "open"} in changed
    assert item["why"] in ("link_gone", "already_apart")
    rec = reconcile.apply(st, plan, "boss", accept=[item["id"]])
    assert rec["accepted"] == [] and rec["refused"][0]["id"] == item["id"]


def test_keep_as_is_on_a_removal_is_a_forced_same(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS, EDGES)
    State.register_check(refuse([(1, 2)]))
    plan = reconcile.plan(st, workdir=tmp_path)
    out = reconcile.keep(st, plan, plan.items[0]["id"], "boss")
    assert out["status"] == "kept" and out["why"] == "said_same"
    row = st.evidence(out["evidence"])
    assert row["kind"] == "same" and row["source"] == "human" and row["payload"]["force"]
    assert row["payload"]["context"]["verdict"] == "keep"
    assert reconcile.plan(st, workdir=tmp_path).items == []  # remembered: not listed again
    st.retract(out["evidence"], "boss")  # undoable: the item comes back
    assert [i["ta"] for i in reconcile.plan(st, workdir=tmp_path).items] == [1]


def test_keep_as_is_on_an_attach_is_remembered_in_asked(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS, EDGES)
    item = {"id": 1, "op": "add", "rule": "attach", "a": dets[3][0], "b": dets[0][0], "ta": 3, "tb": 0,
            "score": 1.0, "reason": {"kind": "attach", "detail": {}}, "status": "open", "why": None}
    item["sig"] = reconcile._signature(st, item)
    plan = reconcile.Plan("tiny", None, reconcile.fingerprint(st), "now", [item], id="p1")
    out = reconcile.keep(st, plan, 1, "boss")
    assert out["status"] == "kept" and out["why"] == "declined"
    rows = st.asked_get(shape=reconcile.KEEP_SHAPE)
    assert rows and rows[0]["state"] == "answered" and rows[0]["anchors"] == {"tracklet": dets[3][0], "to": dets[0][0]}
    assert reconcile._is_declined(st, reconcile._declined(st), 3, st.identity_of(0))
    assert not reconcile._is_declined(st, reconcile._declined(st), 3, st.identity_of(3))


def test_items_are_ordered_by_detections_affected(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 0, 20), (0, 25, 30), (0, 32, 90)],
                         [(0, 1, 0.9), (1, 2, 0.5), (1, 3, 0.5)])
    State.register_check(refuse([(1, 2), (1, 3)]))
    plan = reconcile.plan(st, workdir=tmp_path)
    # the smaller part of the split moves: {0, 1} (42) against {3} (59), and {2} (6)
    assert [(i["tb"], i["affected"]) for i in plan.items] == [(3, len(dets[0]) + len(dets[1])), (2, len(dets[2]))]


def test_scope_by_identity(tmp_path):
    st, dets = make_tiny(tmp_path, SPANS + [(1, 45, 55), (0, 60, 70)], EDGES + [(4, 5, 0.5)])
    State.register_check(refuse([(1, 2), (4, 5)]))
    plan = reconcile.plan(st, scope={"identities": [st.identity_of(4)]}, workdir=tmp_path)
    assert [(i["ta"], i["tb"]) for i in plan.items] == [(4, 5)]
    plan = reconcile.plan(st, scope={"t0": 0, "t1": 30}, workdir=tmp_path)
    assert [(i["ta"], i["tb"]) for i in plan.items] == [(1, 2)]


def test_lock_marker_and_refusal(tmp_path):
    st, _ = make_tiny(tmp_path, SPANS, EDGES)
    assert reconcile.is_locked(st) is None
    with reconcile.hold(st, "boss", "reconcile") as h:
        marker = reconcile.is_locked(st)
        assert marker["id"] == h.id and marker["by"] == "boss"
        assert reconcile._meta(st.ws)["id"] == h.id  # visible to other processes too
        with pytest.raises(Locked):
            with reconcile.hold(st, "ana", "reconcile"):
                pass
        # another thread waits for the State lock: it cannot change anything meanwhile
        done = threading.Event()
        threading.Thread(target=lambda: (st.identities(), done.set()), daemon=True).start()
        assert not done.wait(0.2)
    assert done.wait(5)
    assert reconcile.is_locked(st) is None and reconcile._meta(st.ws) is None


def test_plan_on_a_scene_with_human_statements(tmp_path):
    ws, st, truth = make_workspace(tmp_path)
    t = truth.wrong_edges[0]
    st.say_different([t[0]], [t[1]], "ana")
    before = snapshot(st)
    plan = reconcile.plan(st, workdir=tmp_path)  # no check registered: the kept rules all come back
    assert snapshot(st) == before
    assert all(i["reason"]["kind"] != "seen_apart" for i in plan.items)
    rec = reconcile.apply(st, plan, "boss")
    assert rec["verify"] == "ok"
    st.verify()


# --------------------------------------------------------------------------- the admin page's API
def test_admin_routes_plan_apply_and_the_lock(tmp_path):
    import time
    from fastapi.testclient import TestClient
    from de2.web.app import create_app
    from de2.web.auth import Book

    password, post = "correct horse battery", {"X-Requested-With": "de2"}
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", password, "admin")
        book.add_user("ana", password, "labeler")
        book.assign("tiny", "ana", by="boss")
    st, dets = make_tiny(data, SPANS, EDGES)
    State.register_check(refuse([(1, 2)]))

    def client(who):
        c = TestClient(create_app(data), follow_redirects=False)
        assert c.post("/api/login", json={"name": who, "password": password}, headers=post).status_code == 200
        return c

    ana, boss = client("ana"), client("boss")
    assert ana.get("/api/r/tiny/admin/reconcile").status_code == 403
    assert ana.post("/api/r/tiny/admin/reconcile/plan", json={}, headers=post).status_code == 403
    assert boss.get("/api/r/tiny/admin/reconcile").json()["job"] is None
    assert boss.post("/api/r/tiny/admin/reconcile/apply", json={}, headers=post).json()["code"] == "reconcile.no_plan"
    boss.post("/api/r/tiny/admin/reconcile/plan", json={}, headers=post)
    for _ in range(100):
        job = boss.get("/api/r/tiny/admin/reconcile").json()["job"]
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "done" and not job["stale"] and job["plan"]["counts"]["remove"] == 1
    items = boss.get("/api/r/tiny/admin/reconcile/items").json()
    assert items["total"] == 1 and items["items"][0]["reason"]["kind"] == "seen_apart"
    # while the recording is locked, changes by anybody are refused
    with reconcile.hold(st, "boss", "reconcile"):
        same = {"level": "identity", "action": "same_as", "targets": [st.identity_of(3)], "seen": [dets[3][0]],
                "other": {"identity": st.identity_of(0), "seen": [dets[0][0]]}}
        r = ana.post("/api/r/tiny/edit/commit", json=same, headers=post)
        assert r.status_code == 409 and r.json()["code"] == "recording.locked"
        assert boss.get("/api/r/tiny/admin/reconcile").json()["locked"]["by"] == "boss"
    out = boss.post("/api/r/tiny/admin/reconcile/apply", json={"items": None}, headers=post).json()
    assert out["job"]["status"] == "done" and out["job"]["result"]["accepted"] == 1
    assert out["job"]["plan"]["status"] == {"applied": 1}
    assert st.identity_of(2) != st.identity_of(1)
    last = boss.get("/api/r/tiny/admin/reconcile").json()["last"]
    assert boss.post("/api/r/tiny/admin/reconcile/undo", json={"id": last["id"]}, headers=post).status_code == 200
    assert st.identity_of(2) == st.identity_of(1)
    # keep as is through the page's API
    boss.post("/api/r/tiny/admin/reconcile/plan", json={}, headers=post)
    for _ in range(100):
        if boss.get("/api/r/tiny/admin/reconcile").json()["job"]["status"] != "running":
            break
        time.sleep(0.05)
    item = boss.get("/api/r/tiny/admin/reconcile/items").json()["items"][0]
    out = boss.post("/api/r/tiny/admin/reconcile/keep", json={"item": item["id"]}, headers=post).json()
    assert out["kept"]["status"] == "kept" and out["job"]["plan"]["status"] == {"kept": 1}
    assert st.identity_of(2) == st.identity_of(1)

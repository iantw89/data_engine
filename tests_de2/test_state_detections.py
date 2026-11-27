"""de2.state: meta, unlink (retract_edges), notify_reset and change_detections (the detection table)."""
import json
import os

import numpy as np
import pytest

from de2 import config
from de2.state import RETIRED, STORE_RECOVERED, State
from synthetic import make_tiny, snapshot


def partition(st):
    return {frozenset(st.tracklets_of(i["id"])) for i in st.identities()}


def test_meta_get_set(tmp_path):
    st, _ = make_tiny(tmp_path, [(0, 0, 5)])
    assert st.meta_get("locked") is None and st.meta_get("locked", "x") == "x"
    st.meta_set("locked", json.dumps({"by": "me"}))
    assert json.loads(st.meta_get("locked")) == {"by": "me"}
    st.meta_set("locked", None)
    assert st.meta_get("locked") is None
    assert st.meta_get("next_tracklet") == "1"
    with pytest.raises(ValueError):
        st.meta_set("next_tracklet", 5)
    st.verify()


def test_retract_edges_unlink_and_undo(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.9), (1, 2, 0.9)])
    h = st.say_same([dets[0][3]], [dets[2][3]], "ian")
    e12 = [e for e in st._edges.values() if e.source == "machine:link" and {e.ta, e.tb} == {1, 2}][0]
    with pytest.raises(ValueError):
        st.retract_edges([st.edges_of_evidence(h.evidence_id)[0]["id"]], "bot", source="machine:reconcile")
    st.retract(h.evidence_id, "ian")
    o = st.retract_edges([e12.id], "bot", source="machine:reconcile", context={"reconcile": "x"})
    assert o.status == "applied" and partition(st) == {frozenset({0, 1}), frozenset({2})}
    row = st.evidence(o.evidence_id)
    assert row["kind"] == "unlink" and row["payload"]["context"] == {"reconcile": "x"} and e12.cut_by == o.evidence_id
    st.verify()
    r = st.retract(o.evidence_id, "bot", source="machine:reconcile")
    assert e12.active == 1 and len(partition(st)) == 1
    st.verify()
    st.retract(r.evidence_id, "bot", source="machine:reconcile")  # withdrawing the undo unlinks again
    assert e12.active == 0 and len(partition(st)) == 2
    st.verify()
    m = st.add_machine_edges("attach", [(dets[1][1], dets[2][1], 0.5)], context={"reconcile": "y"})
    assert st.evidence(m.evidence_id)["payload"]["context"] == {"reconcile": "y"}


def test_notify_reset_on_close(tmp_path):
    st, _ = make_tiny(tmp_path, [(0, 0, 5)])
    got = []
    st.subscribe(got.append)
    st.notify_reset("something", what=1)
    st.close()
    assert [(o.status, o.changes["reset"]) for o in got] == [("reset", "something"), ("reset", "closed")]
    assert got[0].changes["what"] == 1 and got[0].changes["retried"] == []


def _scene(tmp_path):
    # tracklet 0: cam0 t 0..10; tracklet 1: cam1 t 0..10, one identity; tracklet 2: cam0 t 20..30 alone
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (0, 20, 30)], [(0, 1, 0.9)])
    return st, dets


def test_change_detections_and_retract(tmp_path):
    st, dets = _scene(tmp_path)
    before = snapshot(st)
    src_before = st.ws.source_json.read_text(encoding="utf-8")
    det_before = {k: np.array(v) for k, v in st.det.items() if k != "cameras"}
    got = []
    st.subscribe(got.append)
    n = st.n_det
    upd = np.array(dets[0][:5])
    i0 = st.identity_of(0)
    o = st.change_detections(
        update={"ids": upd, "gen": np.ones(5), "idx": np.full(5, 1), "clear": np.zeros(5, bool)},
        retire=[dets[1][4]],
        append={"cam": [0, 0, 1], "frame": [11 * 3, 12 * 3, 99 * 3 + 1], "idx": [0, 0, 0], "t": [11, 12, 99],
                "gen": [1, 1, 1]},
        tracklet_of_new=[0, 0, 3], new_tracklets={3: "redetect:x"},
        source_update={"detection_stores": {"0": "old", "1": "new"}}, author="replace:x", source="machine:redetect",
        context={"replace": "x"})
    assert o.status == "applied" and st.n_det == n + 3
    assert (st.det["gen"][upd] == 1).all() and (st.det["idx"][upd] == 1).all() and not st.det["clear"][upd].any()
    assert st.flags[dets[1][4]] & RETIRED and st.tracklet_of[dets[1][4]] == 1
    assert st.tracklet_of[n] == 0 and st.dets_of(0)[-2:].tolist() == [n, n + 1]
    assert st.tracklet_summary(3)["origin"] == "redetect:x" and st.identity_of(3) is not None
    assert st.identity_summary(i0)["n"] == 11 + 2 + 10  # two appended in, one retired out
    assert st.ws.source()["detection_stores"] == {"0": "old", "1": "new"}
    d = o.changes["detections"]
    assert set(d) == {"n_det", "appended", "removed", "updated", "retired", "unretired", "cameras", "frames", "source",
                      "tracklets_new", "tracklets_removed"}
    assert d["appended"] == [n, n + 3] and d["cameras"] == ["cam0", "cam1"] and d["source"] is True
    assert d["updated"].tolist() == upd.tolist() and d["retired"].tolist() == [dets[1][4]]
    assert d["tracklets_new"] == [3] and d["frames"]["cam1"][1] == 99 * 3 + 1
    assert got[-1] is not None and got[-1].changes["detections"]["n_det"] == n + 3
    row = st.evidence(o.evidence_id)
    assert row["kind"] == "detections" and row["result"]["detections"]["updated"] == 5  # counts in the row
    st.verify()
    st.close()
    st = State.open(st.ws)
    st.verify()
    r = st.retract(o.evidence_id, "replace:x", source="machine:redetect")
    assert r.changes["detections"]["removed"] == [n, n + 3] and r.changes["detections"]["tracklets_removed"] == [3]
    after = snapshot(st)
    for k in ("tracklets", "identities", "tracklet_of", "flags"):
        assert after[k] == before[k], k
    assert st.ws.source_json.read_text(encoding="utf-8") == src_before
    for k, v in det_before.items():
        assert np.array_equal(st.det[k], v), k
    st.verify()
    with pytest.raises(ValueError, match="not_reapplicable"):
        st.retract(r.evidence_id, "replace:x", source="machine:redetect")


def test_change_detections_retract_blocked_by_later_use(tmp_path):
    st, dets = _scene(tmp_path)
    n = st.n_det
    o = st.change_detections(append={"cam": [0], "frame": [40 * 3], "idx": [0], "t": [40]}, tracklet_of_new=[2])
    s = st.say_same([n], [dets[1][0]], "ian")
    with pytest.raises(ValueError, match="depended_on"):
        st.retract(o.evidence_id, "machine", source="machine:detections")
    st.retract(s.evidence_id, "ian")
    o2 = st.change_detections(retire=[dets[0][0]])
    with pytest.raises(ValueError, match="depended_on"):  # a later detection change
        st.retract(o.evidence_id, "machine", source="machine:detections")
    st.retract(o2.evidence_id, "machine", source="machine:detections")
    st.retract(o.evidence_id, "machine", source="machine:detections")
    assert st.n_det == n and not any(e.a >= n or e.b >= n for e in st._edges.values())
    with pytest.raises(ValueError, match="gone"):  # the same named a detection that no longer exists
        st.retract([r for r in st.log(50) if r["kind"] == "retract" and r["retracts"] == s.evidence_id][0]["id"],
                   "ian")
    st.verify()


def test_change_detections_validation(tmp_path):
    st, dets = _scene(tmp_path)
    base = config.RECOVER_IDX_BASE
    with pytest.raises(ValueError, match="key"):  # an existing (camera, frame, idx)
        st.change_detections(append={"cam": [0], "frame": [0], "idx": [0], "t": [0]})
    with pytest.raises(ValueError, match="idx"):
        st.change_detections(append={"cam": [0], "frame": [0], "idx": [base], "t": [0]})
    with pytest.raises(ValueError, match="idx"):
        st.change_detections(append={"cam": [0], "frame": [0], "idx": [1], "t": [0], "store": [STORE_RECOVERED]})
    with pytest.raises(ValueError, match="camera"):
        st.change_detections(append={"cam": [1], "frame": [5], "idx": [3], "t": [1]}, tracklet_of_new=[0])
    with pytest.raises(ValueError, match="new id"):
        st.change_detections(append={"cam": [0], "frame": [5], "idx": [3], "t": [1]}, tracklet_of_new=[1],
                             new_tracklets={1: "x"})
    with pytest.raises(ValueError, match="cannot change"):
        st.change_detections(update={"ids": [0], "cam": [1]})
    o = st.change_detections(append={"cam": [0], "frame": [0], "idx": [base], "t": [0], "store": [STORE_RECOVERED]},
                             tracklet_of_new=[3], new_tracklets={3: "recover:b"})
    assert st.det["store"][st.n_det - 1] == STORE_RECOVERED and o.status == "applied"
    st.verify()


def test_change_detections_crash_safety(tmp_path, monkeypatch):
    st, dets = _scene(tmp_path)
    ws = st.ws
    before = snapshot(st)
    real = np.savez

    def boom(*a, **k):
        raise RuntimeError("injected")
    monkeypatch.setattr(np, "savez", boom)
    with pytest.raises(RuntimeError):
        st.change_detections(append={"cam": [0], "frame": [40 * 3], "idx": [0], "t": [40]})
    monkeypatch.setattr(np, "savez", real)
    assert snapshot(st) == before and st.n_det == len(before["tracklet_of"])
    assert not any(p.exists() for p in st._next_paths().values())
    st.verify()
    # a crash between the commit and the renames: the next open finishes them
    real_replace = os.replace
    state = {"done": False}

    def fail_once(src, dst):
        if not state["done"] and str(src).endswith("det.npz.next"):
            state["done"] = True
            raise RuntimeError("crash")
        return real_replace(src, dst)
    monkeypatch.setattr(os, "replace", fail_once)
    with pytest.raises(RuntimeError):
        st.change_detections(append={"cam": [0], "frame": [40 * 3], "idx": [0], "t": [40]}, tracklet_of_new=[2])
    monkeypatch.setattr(os, "replace", real_replace)
    assert st.n_det == len(before["tracklet_of"]) + 1  # reloaded: the committed change rolled forward
    st.verify()
    st.close()
    st = State.open(ws)
    assert st.tracklet_of[-1] == 2
    st.verify()


def test_workspace_without_store_column_opens(tmp_path):
    st, dets = _scene(tmp_path)
    ws = st.ws
    st.close()
    with np.load(ws.det_npz) as z:
        cols = {k: z[k] for k in z.files if k != "store"}
    np.savez(ws.det_npz, **cols)
    st = State.open(ws)
    assert (st.det["store"] == 0).all()
    st.verify()
    with np.load(ws.det_npz) as z:
        assert "store" not in z.files  # nothing written until the next detection change
    st.change_detections(retire=[dets[0][0]])
    with np.load(ws.det_npz) as z:
        assert "store" in z.files
    st.verify()

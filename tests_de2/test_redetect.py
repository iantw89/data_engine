"""Replacing detections (de2.redetect): ids kept for matched detections, retired ones flagged, new ones joined to the
tracklet they continue, human statements still resolving, rollback. A synthetic store in the old shard format; no
real data, nothing outside tmp_path."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from de2 import redetect
from de2.reconcile import Stale
from de2.state import RETIRED, State
from de2.workspace import Workspace

FRAMES = 60
CAMS = ["cam0", "cam1"]


def person_box(p, f, c):
    x = 60 + 180 * p + 2 * f + 7 * c
    return np.array([x, 100, x + 90, 320, 0.9], np.float32)


def keypoints(box, rng=None, jitter=0.0):
    x0, y0, x1, y1 = box[:4]
    xs = np.linspace(x0 + 10, x1 - 10, 17)
    ys = np.linspace(y0 + 10, y1 - 10, 17)
    kp = np.stack([xs, ys, np.full(17, 0.9)], axis=1).astype(np.float32)
    if rng is not None and jitter:
        kp[:, :2] += rng.uniform(-jitter, jitter, (17, 2))
    return kp


def write_store(root: Path, dets: dict) -> Path:
    """dets: {camera: {frame: [(box, kp), ...]}} -> shard store at root."""
    for c in CAMS:
        d = root / c
        d.mkdir(parents=True, exist_ok=True)
        counts = np.array([len(dets[c].get(f, [])) for f in range(FRAMES)], np.int64)
        rows = [x for f in range(FRAMES) for x in dets[c].get(f, [])]
        boxes = np.array([b for b, _ in rows], np.float32).reshape(-1, 5)
        kps = np.array([k for _, k in rows], np.float32).reshape(-1, 17, 3)
        np.savez(d / "000000.npz", frames=np.arange(FRAMES), counts=counts, boxes=boxes, keypoints=kps)
    return root


def scene(tmp_path: Path):
    """Three people seen by two cameras; person 1 has a hole at cam0 frame 30 (the new store fills it)."""
    old = {c: {} for c in CAMS}
    for ci, c in enumerate(CAMS):
        for f in range(FRAMES):
            for p in range(3):
                if (c, p, f) == ("cam0", 1, 30):
                    continue
                b = person_box(p, f, ci)
                old[c].setdefault(f, []).append((b, keypoints(b)))
    store = write_store(tmp_path / "old_store", old)
    dataset = {"dataset_id": "syn_1_2", "scene": "syn", "start": "1", "end": "2", "cameras": {c: {
        "camera_id": c, "calibration_id": None, "width": 1280, "height": 720, "fps": 10.0,
        "parts": [{"path": str(tmp_path / "missing.mp4"), "trim": 0, "count": FRAMES}]} for c in CAMS}}
    (tmp_path / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    np.savez(tmp_path / "sync_table.npz", cameras=np.array(CAMS),
             native=np.stack([np.arange(FRAMES), np.arange(FRAMES)], axis=1))
    cam, frame, idx, person = [], [], [], []
    for ci, c in enumerate(CAMS):
        for f in range(FRAMES):
            for k, (b, _) in enumerate(old[c].get(f, [])):
                cam.append(ci), frame.append(f), idx.append(k)
                person.append(int(round((b[0] - 60 - 2 * f - 7 * ci) / 180)))
    cam, frame, idx, person = map(np.array, (cam, frame, idx, person))
    tl = (cam * 3 + person).astype(np.int32)
    det = {"cameras": CAMS, "cam": cam, "frame": frame, "idx": idx, "t": frame, "clear": np.ones(len(cam), bool),
           "kept": np.ones(len(cam), bool)}
    first = {t: int(np.flatnonzero(tl == t)[0]) for t in range(6)}
    edges = [("import:assoc", first[p], first[3 + p], 1.0) for p in range(3)]
    source = {"detection_store": {"path": str(store)}, "dataset_json": {"path": str(tmp_path / "dataset.json")},
              "sync_table": {"path": str(tmp_path / "sync_table.npz")}, "calibration": None}
    ws = Workspace("syn", tmp_path / "ws")
    st = State.create(ws, det, tl, None, edges, source=source)
    return ws, st, old, person


def perturbed(tmp_path: Path, old: dict, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    new = {c: {} for c in CAMS}
    for c in CAMS:
        for f in range(FRAMES):
            rows = []
            for b, _ in old[c].get(f, []):
                if c == "cam0" and f == 10 and b[0] < 200:  # person 0 at cam0 frame 10: not found again
                    continue
                nb = b.copy()
                nb[:4] += rng.uniform(-3, 3, 4)
                rows.append((nb, keypoints(nb, rng, 2.0)))
            if c == "cam0" and f == 30:  # the hole of person 1 filled
                b = person_box(1, f, 0)
                rows.append((b, keypoints(b)))
            if c == "cam1" and f == 40:  # somebody new, far away
                b = np.array([1000, 300, 1080, 520, 0.9], np.float32)
                rows.append((b, keypoints(b)))
            rows = rows[::-1]  # another row order than the old store
            new[c][f] = rows
    return write_store(tmp_path / "new_store", new)


def test_replace_keeps_ids_retires_and_joins(tmp_path):
    ws, st, old, person = scene(tmp_path)
    n = st.n_det
    retire_me = int(np.flatnonzero((st.det["cam"] == 0) & (st.det["frame"] == 10) & (person == 0))[0])
    other = int(np.flatnonzero((st.det["cam"] == 1) & (person == 1))[5])
    st.say_different([retire_me], [other], "ana")
    st.reject(dets=[int(np.flatnonzero((st.det["cam"] == 1) & (person == 2))[3])], reason="bad_pose", author="ana")
    idents_before = {t: st.identity_of(t) for t in range(6)}
    new_store = perturbed(tmp_path, old)
    plan = redetect.plan_replace(st, new_store)
    c = plan.counts
    assert c["current"] == n and c["retired"] == 1 and c["matched"] == n - 1
    assert c["new"] == 2 and c["new_kept"] == 2
    assert [x["det"] for x in plan.retired_named] == [retire_me]
    assert plan.retired_named[0]["statement"] == "active"
    # the plan wrote nothing
    assert st.n_det == n and not (st.flags & RETIRED).any()

    rec = redetect.apply_replace(st, plan, "boss")
    assert st.n_det == n + 2
    det = st.det
    assert st.flags[retire_me] & RETIRED and st.tracklet_of[retire_me] == 0  # kept in its tracklet, out of identity
    live = np.setdiff1d(np.arange(n), [retire_me])
    assert (det["gen"][live] == 1).all() and det["gen"][retire_me] == 0
    # each kept id now points at the new row of the same person (same frame, box near the old one)
    boxes, _ = redetect.observations(ws, det, live)
    for d, b in zip(live.tolist(), boxes):
        p = int(person[d])
        assert abs(b[0] - person_box(p, int(det["frame"][d]), int(det["cam"][d]))[0]) < 4
    # the filled hole joined person 1's cam0 tracklet; the newcomer is a tracklet of its own
    filled = n + int(np.flatnonzero(det["frame"][n:] == 30)[0])
    newcomer = n + int(np.flatnonzero(det["frame"][n:] == 40)[0])
    assert st.tracklet_of[filled] == 1
    assert st.tracklet_of[newcomer] >= 6 and st.tracklet_summary(int(st.tracklet_of[newcomer]))["origin"].startswith(
        "redetect:")
    # identities unchanged except the retired detection; statements still resolve
    assert {t: st.identity_of(t) for t in range(6)} == idents_before
    for r in st.log(limit=100):
        for d in (r["payload"] or {}).get("a", []) + (r["payload"] or {}).get("dets", []):
            assert 0 <= d < st.n_det
    st.verify()
    src = ws.source()
    assert src["detection_store"]["path"] == str(new_store) and src["detection_stores"]["0"] == str(tmp_path / "old_store")
    assert st.log(limit=1)[0]["kind"] == "detections"
    assert rec["reconcile_scope"]

    # rollback while nothing was said since
    redetect.rollback_replace(st, rec["id"], "boss")
    assert st.n_det == n and not (st.flags & RETIRED).any()
    assert ws.source()["detection_store"]["path"] == str(tmp_path / "old_store")
    st.verify()


def test_a_replace_that_voids_the_appearance_pass_requests_it_again(tmp_path, monkeypatch):
    """The dense pass is keyed by observation: a replace leaves it void, and nothing else would notice (felix 12-22,
    12-23 17:30 on 2026-12-10). The replace asks for it again; without a pass it asks for nothing."""
    from de2 import embed
    ws, st, old, _ = scene(tmp_path)
    rec = redetect.apply_replace(st, redetect.plan_replace(st, perturbed(tmp_path, old)), "boss")
    assert rec["appearance"] is None and not embed.request_path(ws).exists()  # no pass: nothing to redo
    ws, st, old, _ = scene(tmp_path / "b")
    asked = []
    monkeypatch.setattr(embed, "plan_share", lambda ws_, out=None: 0.02)
    monkeypatch.setattr(embed, "request", lambda ws_, why, by: asked.append((why, by)))
    rec = redetect.apply_replace(st, redetect.plan_replace(st, perturbed(tmp_path / "b", old)), "boss")
    assert rec["appearance"] == {"share": 0.02, "requested": True}
    assert asked == [(f"replace {rec['id']}", redetect.SOURCE)]


def test_stale_plan_and_no_rollback_after_a_statement(tmp_path):
    ws, st, old, person = scene(tmp_path)
    plan = redetect.plan_replace(st, perturbed(tmp_path, old))
    st.say_same([int(np.flatnonzero(st.tracklet_of == 0)[0])], [int(np.flatnonzero(st.tracklet_of == 4)[0])], "ana")
    with pytest.raises(Stale):
        redetect.apply_replace(st, plan, "boss")
    plan = redetect.plan_replace(st, tmp_path / "new_store")
    rec = redetect.apply_replace(st, plan, "boss")
    st.say_different([int(np.flatnonzero(st.tracklet_of == 2)[0])], [int(np.flatnonzero(st.tracklet_of == 5)[0])],
                     "ana")
    with pytest.raises(Stale):
        redetect.rollback_replace(st, rec["id"], "boss")
    st.verify()


def test_matching_is_one_to_one_and_reports_ambiguity():
    from types import SimpleNamespace
    b = np.array([[0, 0, 100, 200, 0.9], [5, 0, 105, 200, 0.9]], np.float32)  # two near-identical boxes
    kp = np.stack([keypoints(x) for x in b])
    store = SimpleNamespace(start=np.array([0, 2]), boxes=b[::-1].copy(), keypoints=kp[::-1].copy())
    mo, mn, ms, amb = redetect.match_frames(np.array([0, 0]), b, kp, store)
    assert sorted(mo.tolist()) == [0, 1] and len(set(mn.tolist())) == 2
    assert dict(zip(mo.tolist(), mn.tolist())) == {0: 1, 1: 0}
    assert amb.all()


def test_a_new_detection_does_not_revive_a_rejected_tracklet(tmp_path):
    """A rejected tracklet (every detection not_object) is in no identity, so its machine `same` edges join nothing.
    A new detection beside its detections does not join it (it is a tracklet of its own): the tracklet stays out, and
    the identities a human said are different stay apart (felix 12-22, where reviving three rejected tracklets merged
    them)."""
    ws, st, old, person = scene(tmp_path)
    first = lambda t: int(np.flatnonzero(st.tracklet_of == t)[0])  # noqa: E731
    st.reject(tracklet=1, reason="not_object", author="ana")  # person 1 at cam0: the tracklet with the hole
    st.say_same([first(1)], [first(5)], "ana", source="machine:assoc")  # bridge 1-5 besides the import's 1-4
    st.say_different([first(4)], [first(5)], "ana")
    assert st.identity_of(1) is None and st.identity_of(4) != st.identity_of(5)
    plan = redetect.plan_replace(st, perturbed(tmp_path, old))
    redetect.apply_replace(st, plan, "boss")
    filled = st.n_det - 2 + int(np.flatnonzero(st.det["frame"][st.n_det - 2:] == 30)[0])
    assert st.tracklet_of[filled] >= 6  # not joined to the rejected tracklet
    assert st.identity_of(1) is None and st.identity_of(4) != st.identity_of(5)
    st.verify()


def _same_time_cut(st):
    """Stand-in for the same-time rule after a replace: one machine statement by its author."""
    from de2 import sametime
    machine = next(e for e in st._edges.values() if e.active and e.kind == "same" and e.source != "human")
    st.retract_edges([machine.id], sametime.AUTHOR, source="machine:same_time")
    return {"withdrawn": [1]}


def test_a_replace_that_fails_its_check_is_undone(tmp_path, monkeypatch):
    from de2 import sametime
    ws, st, old, person = scene(tmp_path)
    n, idents = st.n_det, {t: st.identity_of(t) for t in range(6)}
    plan = redetect.plan_replace(st, perturbed(tmp_path, old))
    monkeypatch.setattr(sametime, "enforce", lambda state, *a, **k: _same_time_cut(state))
    real = State.verify
    monkeypatch.setattr(State, "verify", lambda self: (_ for _ in ()).throw(AssertionError("injected")))
    with pytest.raises(AssertionError, match="injected"):
        redetect.apply_replace(st, plan, "boss")
    monkeypatch.setattr(State, "verify", real)
    assert st.n_det == n and not (st.flags & RETIRED).any()
    assert {t: st.identity_of(t) for t in range(6)} == idents
    assert ws.source()["detection_store"]["path"] == str(tmp_path / "old_store")
    st.verify()


def test_rollback_undoes_the_same_time_statements_of_the_replace(tmp_path, monkeypatch):
    from de2 import sametime
    ws, st, old, person = scene(tmp_path)
    n, idents = st.n_det, {t: st.identity_of(t) for t in range(6)}
    plan = redetect.plan_replace(st, perturbed(tmp_path, old))
    monkeypatch.setattr(sametime, "enforce", lambda state, *a, **k: _same_time_cut(state))
    rec = redetect.apply_replace(st, plan, "boss")
    assert len(rec["follow_ups"]) == 1
    redetect.rollback_replace(st, rec["id"], "boss")
    assert st.n_det == n and {t: st.identity_of(t) for t in range(6)} == idents
    st.verify()


def test_autofit_still_reads_after_detections_are_appended(tmp_path):
    """Autofit's passes are per row of the store the recording was imported from (``raw_<camera>``). Detections a
    replace (or recovery) appends come after the import's camera-ordered block: the imported ones keep their track,
    the appended ones have none. (After the felix replace every detection read as untracked: the reader needed the
    whole table in camera order.)"""
    from de2.grouping import _autofit_by_det
    ws, st, old, person = scene(tmp_path)
    cam = np.asarray(st.det["cam"])
    labels = {f"raw_{c}": (100 * ci + person[cam == ci]).astype(np.int32) for ci, c in enumerate(CAMS)}
    np.savez(tmp_path / "labels.npz", **labels)
    src = json.loads(ws.source_json.read_text(encoding="utf-8"))
    src["autofit"] = {"forward": {"path": str(tmp_path / "labels.npz")}, "backward": None}
    ws.source_json.write_text(json.dumps(src), encoding="utf-8")
    want = 100 * cam + person
    fwd, bwd = _autofit_by_det(st)
    assert np.array_equal(fwd, want) and (bwd == -1).all()
    n = st.n_det
    redetect.apply_replace(st, redetect.plan_replace(st, perturbed(tmp_path, old)), "boss")
    assert st.n_det > n and not (np.diff(np.asarray(st.det["cam"])) >= 0).all()
    fwd, _ = _autofit_by_det(st)
    assert np.array_equal(fwd[:n], want) and (fwd[n:] == -1).all()

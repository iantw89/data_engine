"""de2.detstore and the geometry / proposers reacting to detection changes: a new generation for some frames, recovered
detections appended, a rebuild from an empty cache with two generations, and retracts. Synthetic 3D scene of
test_geometry3d with real shard stores written under tmp_path."""
from __future__ import annotations

import json
import shutil

import numpy as np

from de2 import propose
from de2.detstore import Column, DetStore
from de2.geometry3d import Geometry
from de2.state import STORE_RECOVERED
from test_geometry3d import FPS_MULT, W, H, build_scene, ident


def write_store(root, cam_of, frame_of, idx_of, boxes, kps, n_cams, frames):
    for c in range(n_cams):
        d = root / f"cam{c}"
        d.mkdir(parents=True, exist_ok=True)
        sel = np.flatnonzero(cam_of == c)
        sel = sel[np.lexsort((idx_of[sel], frame_of[sel]))]
        counts = np.bincount(frame_of[sel], minlength=frames)
        np.savez(d / "000000.npz", frames=np.arange(frames), counts=counts, boxes=boxes[sel], keypoints=kps[sel])
    return root


def with_stores(tmp_path):
    """build_scene, its observations written as the generation-0 store, Geometry reading through DetStore."""
    s = build_scene(tmp_path)
    st = s.state
    det = st.det
    boxes, kps = np.asarray(s.geometry.boxes.arr), np.asarray(s.geometry.kp.arr)
    frames = int(det["frame"].max()) + 1
    s0 = write_store(tmp_path / "store0", det["cam"], det["frame"], det["idx"], boxes, kps, 4, frames)
    old = tmp_path / "old"
    old.mkdir()
    dataset = {"dataset_id": "syn_1_2", "scene": "syn", "start": "1", "end": "2", "cameras": {f"cam{c}": {
        "camera_id": f"cam{c}", "calibration_id": None, "width": W, "height": H, "fps": 30.0,
        "parts": [{"path": str(tmp_path / "missing.mp4"), "trim": 0, "count": frames}]} for c in range(4)}}
    (old / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    src = json.loads(st.ws.source_json.read_text())
    src.update({"detection_store": {"path": str(s0)}, "dataset_json": {"path": str(old / "dataset.json")},
                "old_workspace": str(old)})
    st.ws.source_json.write_text(json.dumps(src))
    s.geometry.close()
    ds = DetStore.of(st.ws, st)
    s.geometry = Geometry.install(st, Geometry(st, s.cams, Column(ds, "boxes"), Column(ds, "kp"),
                                               cache_dir=st.ws.cache / "positions"))
    return s, boxes, kps, frames


def test_detstore_reads_what_the_arrays_hold(tmp_path):
    s, boxes, kps, _ = with_stores(tmp_path)
    ds = DetStore.of(s.state.ws, s.state)
    d = np.arange(s.state.n_det)
    b, k = ds.observations(d)
    np.testing.assert_array_equal(b, boxes)
    np.testing.assert_array_equal(k, kps)
    one = s.dets["p0c0"][3]
    dets, fb = ds.frame_boxes(0, int(s.state.det["frame"][one]))
    assert one in dets.tolist() and len(dets) == 2  # p0 and p1 in cam0 then
    s.geometry.close()


def test_a_store_made_without_the_state_is_replaced_without_hanging(tmp_path):
    import threading

    s, boxes, _, _ = with_stores(tmp_path)
    st = s.state
    DetStore.of(st.ws, st).close()
    plain = DetStore.of(st.ws)  # e.g. appearance.build or the images, before the geometry
    out = []
    t = threading.Thread(target=lambda: out.append(DetStore.of(st.ws, st)), daemon=True)
    t.start()
    t.join(timeout=20)
    assert out and out[0] is not plain
    np.testing.assert_array_equal(out[0].boxes([0, 1]), boxes[:2])
    s.geometry.close()


def test_new_generation_changes_touched_frames_only_and_retract_restores(tmp_path):
    s, boxes, kps, frames = with_stores(tmp_path)
    st, g = s.state, s.geometry
    p0, p1, p2 = ident(s, "p0c0"), ident(s, "p1c0"), ident(s, "p2c0")
    before = g.positions(p0)
    n_tri = g.stats["triangulated"]
    # generation 1: cam0's view of p0 at t 10..14 moved 60 px (the rest as it was)
    touched = np.array(s.dets["p0c0"][10:15])
    kps1 = kps.copy()
    kps1[touched, :, 0] += 60
    det = st.det
    s1 = write_store(tmp_path / "store1", det["cam"], det["frame"], det["idx"], boxes, kps1, 4, frames)
    o = st.change_detections(update={"ids": touched, "gen": np.ones(len(touched))},
                             source_update={"detection_stores": {"0": str(tmp_path / "store0"), "1": str(s1)}},
                             source="machine:test", author="test")
    after = g.positions(p0)
    assert g.stats["triangulated"] - n_tri == len(touched)  # only the touched instants triangulated again
    same = np.ones(len(before), bool)
    same[10:15] = False
    np.testing.assert_array_equal(after.joints[same], before.joints[same])
    assert (after.n_views[10:15] < before.n_views[10:15]).all()  # the moved view fails the reprojection gate
    np.testing.assert_allclose(np.asarray(g.kp[int(touched[0])])[:, 0], kps1[touched[0], :, 0])
    # the proposers still work on the new table
    assert g.seen_apart(st.tracklets_of(p0), st.tracklets_of(p1))["kind"] == "seen_apart"
    assert propose.attach(st, s.tracklets["p0c3"])[0]["identity"] == p0
    assert propose.links(st, p0)[0]["identity"] == p2
    # retract: the previous table again, the earlier results without triangulating
    n_tri = g.stats["triangulated"]
    st.retract(o.evidence_id, author="test", source="machine:test")
    back = g.positions(p0)
    np.testing.assert_array_equal(back.joints, before.joints)
    assert g.stats["triangulated"] == n_tri
    st.verify()
    g.close()


def test_recovered_detections_give_rays_and_crops(tmp_path):
    s, boxes, kps, frames = with_stores(tmp_path)
    st, g = s.state, s.geometry
    p1 = ident(s, "p1c0")
    assert (g.positions(p1).n_views == 3).all()
    # p1 as cam3 would have seen it at t 20..24: recovered detections (store 1)
    ts = np.arange(20, 25)
    cam = s.cams[3]
    kp_rec = np.zeros((len(ts), 17, 3), np.float32)
    box_rec = np.zeros((len(ts), 5), np.float32)
    for k, t in enumerate(ts):
        pix = cam.project(s.truth[1][t])
        kp_rec[k, :, :2], kp_rec[k, :, 2] = pix, 0.9
        box_rec[k] = [*(pix.min(axis=0) - 5), *(pix.max(axis=0) + 5), 0.8]
    n0 = st.n_det
    new = np.arange(n0, n0 + len(ts))
    root = st.ws.root / "recovered"
    root.mkdir()
    idx = np.full(len(ts), 32768, np.int32)
    np.savez(root / "batch_x.npz", det=new, cam=np.full(len(ts), 3, np.int16), frame=(ts * FPS_MULT + 0).astype(np.int32),
             idx=idx, t=ts.astype(np.int32), box=box_rec, keypoints=kp_rec, identity=np.full(len(ts), p1),
             tier=np.full(len(ts), "A"))
    (root / "index.json").write_text(json.dumps({"shared": int(n0), "batches": [
        {"batch": "x", "file": "batch_x.npz", "first": int(n0), "count": len(ts)}]}))
    tl = int(st.meta_get("next_tracklet"))
    st.change_detections(append={"cam": np.full(len(ts), 3), "frame": ts * FPS_MULT, "idx": idx, "t": ts,
                                 "store": np.full(len(ts), STORE_RECOVERED)},
                         tracklet_of_new=np.full(len(ts), tl), new_tracklets={tl: "recover:x"},
                         source="machine:recover", author="test")
    st.add_machine_edges("recover", [(int(new[0]), s.dets["p1c0"][20], 1.0)])
    p = g.positions(p1)
    assert (p.n_views[20:25] == 4).all() and (p.n_views[:20] == 3).all()
    b, k = DetStore.of(st.ws, st).detection(int(new[2]))
    np.testing.assert_allclose(k, kp_rec[2])
    from de2.web.images import Images
    box, keypoints = Images(tmp_path)._lookup(st.ws.dataset, int(new[2]))  # what a crop is drawn from
    np.testing.assert_allclose(box, box_rec[2])
    st.verify()
    g.close()


def test_rebuild_from_an_empty_cache_with_two_generations(tmp_path):
    s, boxes, kps, frames = with_stores(tmp_path)
    st, g = s.state, s.geometry
    p0 = ident(s, "p0c0")
    touched = np.array(s.dets["p0c1"][5:8])
    kps1 = kps.copy()
    kps1[touched, :, 1] += 1.0  # a slightly different reading
    det = st.det
    s1 = write_store(tmp_path / "store1", det["cam"], det["frame"], det["idx"], boxes, kps1, 4, frames)
    st.change_detections(update={"ids": touched, "gen": np.ones(len(touched))},
                         source_update={"detection_stores": {"0": str(tmp_path / "store0"), "1": str(s1)}},
                         source="machine:test", author="test")
    want = g.positions(p0)
    g.close()
    DetStore.of(st.ws, st).close()
    shutil.rmtree(st.ws.cache)
    ds = DetStore.of(st.ws, st)
    g2 = Geometry.install(st, Geometry(st, s.cams, Column(ds, "boxes"), Column(ds, "kp"),
                                       cache_dir=st.ws.cache / "positions"))
    got = g2.positions(p0)
    np.testing.assert_array_equal(got.joints, want.joints)
    np.testing.assert_allclose(np.asarray(g2.kp[touched]), kps1[touched])
    g2.close()

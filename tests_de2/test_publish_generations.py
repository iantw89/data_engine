"""A redetected workspace (de2.redetect) keeps older generations' detections next to the new ones, in other stores and
after them in the table; publish reads each camera's rows in (frame, idx) order, each from its generation's store."""
import types

import numpy as np

from de2 import publish


def _store(root, camera, frames, per_frame, base):
    """A raw store with ``per_frame[f]`` detections in frame f; box x0 = base + 10 f + i, keypoint x = the same."""
    d = root / camera
    d.mkdir(parents=True)
    counts = np.array([per_frame[f] for f in frames], np.int64)
    boxes = np.concatenate([[[base + 10 * f + i, 0, 1, 1, 0.9] for i in range(per_frame[f])] for f in frames]
                           ).astype(np.float32)
    kps = np.zeros((len(boxes), 17, 3), np.float32)
    kps[:, :, 0] = boxes[:, :1]
    np.savez(d / "000000.npz", frames=np.array(frames), counts=counts, boxes=boxes, keypoints=kps)


def _state(tmp_path, det, stores, current):
    ws = types.SimpleNamespace(source=lambda: {"detection_stores": {str(g): str(p) for g, p in stores.items()},
                                               "detection_store": {"path": str(current)}})
    return types.SimpleNamespace(det={k: np.asarray(v) for k, v in det.items()}, ws=ws)


def test_rows_from_their_generation(tmp_path):
    from data_engine.store import load_camera
    g0, g1 = tmp_path / "raw", tmp_path / "raw_v2"
    _store(g0, "cam-0", [0, 1, 2], {0: 2, 1: 1, 2: 2}, 1000)      # old generation
    _store(g1, "cam-0", [0, 1, 2], {0: 1, 1: 2, 2: 1}, 2000)      # the redetect (current)
    # table: the new generation's rows (frame order), then two kept old ones (frame 2 idx 1, frame 0 idx 1)
    det = {"cam": [0, 0, 0, 0, 0, 0], "frame": [0, 1, 1, 2, 2, 0], "idx": [0, 0, 1, 0, 1, 1],
           "gen": [1, 1, 1, 1, 0, 0]}
    state = _state(tmp_path, det, {0: g0, 1: g1}, g1)
    ids = np.arange(6)
    ids = ids[np.lexsort((state.det["idx"][ids], state.det["frame"][ids]))]
    dets = publish._camera_detections(state, state.ws.source(), "cam-0", ids, 3, load_camera)
    assert dets.frame_of_row.tolist() == state.det["frame"][ids].tolist() == [0, 0, 1, 1, 2, 2]
    # det 0 (gen 1, f0 i0) -> 2000; det 5 (gen 0, f0 i1) -> 1001; det 3 (gen 1, f2 i0) -> 2020; det 4 (gen 0, f2 i1)
    assert dets.boxes[:, 0].tolist() == [2000, 1001, 2010, 2011, 2020, 1021]
    assert dets.keypoints[:, 0, 0].tolist() == dets.boxes[:, 0].tolist()
    assert dets.covered.all()


def test_current_store_read_as_is(tmp_path):
    from data_engine.store import load_camera
    g0 = tmp_path / "raw"
    _store(g0, "cam-0", [0, 1], {0: 2, 1: 1}, 1000)
    det = {"cam": [0, 0, 0], "frame": [0, 0, 1], "idx": [0, 1, 0], "gen": [0, 0, 0]}
    state = _state(tmp_path, det, {0: g0}, g0)
    dets = publish._camera_detections(state, state.ws.source(), "cam-0", np.arange(3), 2, load_camera)
    assert dets.boxes[:, 0].tolist() == [1000, 1001, 1010]

"""The Autofit stage uses Autofit's native tracker only after it reproduced the Python tracker (stages/autofit.py)."""
from __future__ import annotations

import numpy as np

from data_engine.config import Site
from data_engine.stages import autofit


def labels(path, raw, t=None, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"raw_cam-0": np.asarray(raw, np.int32), "t_cam-0": np.asarray(t if t is not None else np.arange(len(raw)), np.int32),
              "pose_xyz": np.zeros((2, 12, 3), np.float32), **extra}
    np.savez(path, **arrays)
    return path


def test_two_label_files_agree_only_when_every_detection_has_the_same_track(tmp_path):
    reference = labels(tmp_path / "a" / "labels.npz", [0, 0, 1, -1, 1])
    same, said = autofit.same_assignments(reference, labels(tmp_path / "b" / "labels.npz", [0, 0, 1, -1, 1]))
    assert same and "0 of 10 values differ (4 detections assigned)" in said
    # poses may differ in the last digits: only the assignments are compared
    moved = labels(tmp_path / "c" / "labels.npz", [0, 0, 1, -1, 1], pose_xyz=np.ones((2, 12, 3), np.float32))
    assert autofit.same_assignments(reference, moved)[0]
    # one detection in another track, or the same grouping under other numbers: not the same output
    assert not autofit.same_assignments(reference, labels(tmp_path / "d" / "labels.npz", [0, 0, 1, -1, 0]))[0]
    assert not autofit.same_assignments(reference, labels(tmp_path / "e" / "labels.npz", [1, 1, 0, -1, 0]))[0]
    # fed at another sync index
    assert not autofit.same_assignments(reference, labels(tmp_path / "f" / "labels.npz", [0, 0, 1, -1, 1], t=[0, 1, 2, 3, 5]))[0]


def test_agreement_needs_something_to_agree_on(tmp_path):
    empty = labels(tmp_path / "a" / "labels.npz", [-1, -1, -1])
    same, said = autofit.same_assignments(empty, labels(tmp_path / "b" / "labels.npz", [-1, -1, -1]))
    assert not same and "assigned nothing" in said, "a window in which nothing was tracked proves nothing"
    assert not autofit.same_assignments(empty, tmp_path / "missing" / "labels.npz")[0]
    short = labels(tmp_path / "c" / "labels.npz", [0, 0])
    assert not autofit.same_assignments(labels(tmp_path / "d" / "labels.npz", [0, 0, 1]), short)[0]


def test_the_native_tracker_is_used_only_when_built_and_given_weights(tmp_path):
    repo = tmp_path / "Autofit"
    tool = repo / "native" / "tools" / "run_native_worker.py"
    module = repo / "native" / "python" / "autofit_native"
    weights = tmp_path / "weights.afw"
    site = Site({"repos": {"autofit": str(repo)}, "models": {"autofit_raynet_native": str(weights)}})
    assert autofit.native_worker(site) is None, "no native tree"
    tool.parent.mkdir(parents=True)
    tool.write_text("")
    module.mkdir(parents=True)
    weights.write_bytes(b"w")
    assert autofit.native_worker(site) is None, "not built"
    (module / "_core.cp311-win_amd64.pyd").write_bytes(b"")
    assert autofit.native_worker(site) == (tool, weights)
    weights.unlink()
    assert autofit.native_worker(site) is None, "no weights"
    assert autofit.native_worker(Site({"repos": {"autofit": str(repo)}, "models": {}})) is None, "not configured"

"""The pose model of a workspace: all of a model's bytes are its identity; a workspace keeps the model its
detections were made with and refuses to read with another one."""

import json
from pathlib import Path

import pytest

from test_stages_glue import context, env, install_dataset, make_dataset, write_shard  # noqa: F401  (env is a fixture)
from data_engine import pose_model
from data_engine.stages import detect, recover
from data_engine.workspace import file_sha256


def external_model(directory: Path, weights: dict[str, bytes], graph: bytes = b"graph") -> Path:
    """An .onnx whose weights are in files next to it (the ONNX external-data entry: key "location")."""
    directory.mkdir(parents=True, exist_ok=True)
    data = graph
    for name, content in weights.items():
        (directory / name).write_bytes(content)
        data += b"\x0a\x08location\x12" + bytes([len(name)]) + name.encode() + b"\x0a\x06offset\x12\x010"
    path = directory / "model.onnx"
    path.write_bytes(data)
    return path


# --------------------------------------------------------------------------- what a model is
def test_a_single_file_model_is_its_file_hash(tmp_path):
    model = tmp_path / "plain.onnx"
    model.write_bytes(b"weights inside")
    assert pose_model.external_files(model) == []
    assert pose_model.identity(model) == (file_sha256(model), 1)


def test_the_identity_covers_the_weight_files_outside_the_onnx(tmp_path):
    a = external_model(tmp_path / "a", {"w0": b"one", "w1": b"two"})
    b = external_model(tmp_path / "b", {"w0": b"one", "w1": b"TWO"})
    assert pose_model.external_files(a) == ["w0", "w1"]
    assert file_sha256(a) == file_sha256(b), "the two graphs are the same file"
    (sha_a, files), (sha_b, _) = pose_model.identity(a), pose_model.identity(b)
    assert files == 3 and sha_a != sha_b and sha_a != file_sha256(a)
    (tmp_path / "a" / "w1").write_bytes(b"changed afterwards")
    assert pose_model.identity(a)[0] != sha_a, "a changed weight file is another model"
    (tmp_path / "a" / "w1").unlink()
    with pytest.raises(pose_model.PoseModelUnavailable, match="model file missing"):
        pose_model.identity(a)


def test_a_release_that_no_longer_matches_its_manifest_is_refused(tmp_path):
    model = external_model(tmp_path / "release", {"w0": b"one"})
    sha, _ = pose_model.identity(model)
    (tmp_path / "release" / "manifest.json").write_text(json.dumps({"content_sha256": sha}), encoding="utf-8")
    assert pose_model.identity(model)[0] == sha
    (tmp_path / "release" / "w0").write_bytes(b"another")
    with pytest.raises(pose_model.PoseModelUnavailable, match="manifest"):
        pose_model.identity(model)


# --------------------------------------------------------------------------- which model a workspace reads with
def detect_worker(seen, frames=6):
    def worker(args, stdout):
        seen.append(args["--vitpose"])
        write_shard(Path(args["--out"]), "c0", 0, range(frames))
        return 0
    return worker


def switch_site_model(env, tmp_path, name="huge"):
    new = external_model(tmp_path / name, {"w0": b"huge weights"})
    env.site.values["models"]["vitpose_onnx"] = str(new)
    return new


def test_detect_pins_the_model_and_a_switched_site_changes_new_datasets_only(env, tmp_path):
    install_dataset(env, make_dataset(("c0",), frames=6))
    first = env.site.model("vitpose_onnx")
    seen = []
    env.fake.handlers["detect_rfdetr_pose.py"] = detect_worker(seen)
    assert pose_model.resolve(env.workspace).source == "site"
    result = detect.run(context(env, "detect"))
    assert result.status == "done" and seen == [str(first)]
    pin = pose_model.pinned(env.workspace)
    assert pin["path"] == str(first) and pin["sha256"] == file_sha256(first) == result.inputs["vitpose_onnx_sha256"]

    switch_site_model(env, tmp_path)  # the site moves to another model
    model = pose_model.resolve(env.workspace)
    assert (model.path, model.source) == (first, "pinned"), "this workspace keeps its model"
    again = detect.run(context(env, "detect"))
    assert again.status == "done" and again.inputs["vitpose_onnx"] == str(first) and again.inputs["vitpose_onnx_source"] == "pinned"


def test_a_resumed_detect_reads_with_the_pinned_model(env, tmp_path):
    install_dataset(env, make_dataset(("c0",), frames=6))
    first = env.site.model("vitpose_onnx")
    env.fake.handlers["detect_rfdetr_pose.py"] = lambda args, stdout: 1  # stopped before any shard
    assert detect.run(context(env, "detect")).status == "failed"
    switch_site_model(env, tmp_path)
    seen = []
    env.fake.handlers["detect_rfdetr_pose.py"] = detect_worker(seen)
    assert detect.run(context(env, "detect")).status == "done" and seen == [str(first)]


def test_a_new_dataset_gets_the_sites_model_with_all_of_its_files(env, tmp_path):
    install_dataset(env, make_dataset(("c0",), frames=6))
    new = switch_site_model(env, tmp_path)
    seen = []
    env.fake.handlers["detect_rfdetr_pose.py"] = detect_worker(seen)
    result = detect.run(context(env, "detect"))
    assert result.status == "done" and seen == [str(new)]
    assert result.inputs["vitpose_onnx_files"] == 2 and result.inputs["vitpose_onnx_sha256"] == pose_model.identity(new)[0] != file_sha256(new)


def test_a_workspace_from_before_the_pin_reads_with_the_legacy_model(env, tmp_path):
    install_dataset(env, make_dataset(("c0",), frames=6))
    old = env.site.model("vitpose_onnx")
    write_shard(env.workspace.detections_dir, "c0", 0, range(6))  # detections, and no pin
    new = switch_site_model(env, tmp_path)
    assert pose_model.resolve(env.workspace).path == new, "a site that names no legacy model has only the one"
    env.site.values["models"]["vitpose_onnx_legacy"] = str(old)
    model = pose_model.resolve(env.workspace)
    assert (model.path, model.source, model.sha256) == (old, "legacy", file_sha256(old))
    # where the detect run recorded the model it used, the legacy model must be that one
    manifest = env.workspace.write_manifest("detect", 0, config={}, inputs={"vitpose_onnx_sha256": "f" * 64}, outputs={}, status="ok")
    env.db.finish_stage(env.db.start_stage("detect", 0, None), "ok", manifest=manifest)
    with pytest.raises(pose_model.PoseModelUnavailable, match="not read with another one"):
        pose_model.resolve(env.workspace)


def test_a_missing_or_changed_pinned_model_is_refused_not_replaced(env, tmp_path, monkeypatch):
    install_dataset(env, make_dataset(("c0",), frames=6))
    first = env.site.model("vitpose_onnx")
    env.fake.handlers["detect_rfdetr_pose.py"] = detect_worker([])
    assert detect.run(context(env, "detect")).status == "done"
    switch_site_model(env, tmp_path)
    solution = tmp_path / "solution"
    solution.mkdir()
    monkeypatch.setattr(recover, "latest_solution", lambda root: solution)
    monkeypatch.setattr(recover, "load_scene", lambda *a, **k: pytest.fail("recovery must not start with another model"))

    first.write_bytes(b"retrained in place")
    result = recover.run(context(env, "recover"))
    assert result.status == "failed" and "has changed" in result.message and "not read with another one" in result.message
    first.unlink()
    result = recover.run(context(env, "recover"))
    assert result.status == "failed" and "model file missing" in result.message and "not read with another one" in result.message
    with pytest.raises(pose_model.PoseModelUnavailable):
        pose_model.resolve(env.workspace)

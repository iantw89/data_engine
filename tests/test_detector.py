"""The engine's detector is RF-DETR; its score thresholds replace the YOLO-scale ones of the recipe wherever the
engine uses them, and they are an input of the stages that use them."""

from pathlib import Path

from test_stages_glue import context, env, install_dataset, make_dataset, write_shard  # noqa: F401  (env is a fixture)
from data_engine import config, detector
from data_engine.engine import STAGE, Engine
from data_engine.stages import autofit, detect


def test_the_detect_stage_runs_rfdetr_boxes_then_vitpose(env):
    install_dataset(env, make_dataset(("c0",), frames=6))
    order = []
    env.fake.handlers["detect_rfdetr_boxes.py"] = lambda args, stdout: order.append("boxes") or 0

    def pose(args, stdout):
        order.append("pose")
        assert Path(args["--boxes"]) == env.workspace.path("detections", "rfdetr_boxes")
        write_shard(Path(args["--out"]), "c0", 0, range(6))
        return 0
    env.fake.handlers["detect_rfdetr_pose.py"] = pose
    result = detect.run(context(env, "detect"))
    assert result.status == "done", result.message
    assert order == ["boxes", "pose"] and result.inputs["detector"] == "rfdetr"
    boxes = env.fake.calls("detect_rfdetr_boxes.py")[0]
    assert boxes[boxes.index("--floor") + 1] == "0.15" and boxes[boxes.index("--resolution") + 1] == "1520"


def test_a_missing_checkpoint_fails_the_stage(env):
    install_dataset(env, make_dataset(("c0",), frames=6))
    Path(env.site.values["models"]["rfdetr"]["checkpoint"]).unlink()
    result = detect.run(context(env, "detect"))
    assert result.status == "failed" and "model file missing" in result.message


SCORES = {"postfilter": {"score_floor": 0.392}, "tracklets": {"track_high_thresh": 0.428},
          "autofit_tracker": {"track_high_thresh": 0.595}}


def test_rfdetr_runs_with_the_yolo_scale_thresholds_since_the_golden_comparison():
    assert config.RECIPE["detector_scores"] == {}
    assert detector.effective("postfilter") == config.RECIPE["postfilter"]
    assert autofit.tracker_settings() == {}


def test_rfdetr_thresholds_replace_the_yolo_scale_ones(monkeypatch):
    monkeypatch.setitem(config.RECIPE, "detector_scores", SCORES)
    assert detector.effective("postfilter")["score_floor"] == 0.392
    assert detector.effective("postfilter")["pose_tau"] == config.RECIPE["postfilter"]["pose_tau"]
    assert detector.effective("tracklets")["track_high_thresh"] == 0.428
    assert detector.effective("geometry") == config.RECIPE["geometry"], "sections without scores are unchanged"
    assert autofit.tracker_settings() == {"track_high_thresh": 0.595}


def test_the_thresholds_are_an_input_of_tracklets_and_autofit(env, monkeypatch):
    install_dataset(env, make_dataset(("c0",), frames=6))
    engine = Engine(env.workspace)
    empty = {name: engine.input_hash(STAGE[name]) for name in ("tracklets", "autofit", "solve")}
    monkeypatch.setitem(config.RECIPE, "detector_scores", SCORES)
    before = {name: engine.input_hash(STAGE[name]) for name in ("tracklets", "autofit", "solve")}
    assert before["tracklets"] != empty["tracklets"], "a non-empty section is an input"
    changed = {**SCORES, "postfilter": {"score_floor": 0.5}}
    monkeypatch.setitem(config.RECIPE, "detector_scores", changed)
    after = {name: engine.input_hash(STAGE[name]) for name in ("tracklets", "autofit", "solve")}
    assert after["tracklets"] != before["tracklets"] and after["autofit"] != before["autofit"]
    assert after["solve"] == before["solve"], "solve follows through its upstream, not the section"


def test_a_damaged_picture_on_the_gpu_decoder_reads_the_rest_on_the_cpu(env):
    install_dataset(env, make_dataset(("c0",), frames=6))
    asked = []

    def boxes(args, stdout):
        asked.append(args["--decode"])
        return 3 if args["--decode"] == "gpu" else 0
    env.fake.handlers["detect_rfdetr_boxes.py"] = boxes
    env.fake.handlers["detect_rfdetr_pose.py"] = lambda args, stdout: write_shard(Path(args["--out"]), "c0", 0, range(6)) or 0
    result = detect.run(context(env, "detect"))
    assert result.status == "done", result.message
    assert asked == ["gpu", "cpu"]


def test_with_the_onnx_export_both_models_run_in_one_pass(env):
    install_dataset(env, make_dataset(("c0",), frames=6))
    onnx = Path(env.site.values["models"]["rfdetr"]["checkpoint"]).with_name("model_b8_1520x2040.onnx")
    onnx.write_bytes(b"onnx")
    env.site.values["models"]["rfdetr"]["onnx"] = str(onnx)
    asked = []

    def one_pass(args, stdout):
        asked.append(args["--decode"])
        assert Path(args["--boxes"]) == env.workspace.path("detections", "rfdetr_boxes")
        assert Path(args["--onnx"]) == onnx and args["--floor"] == "0.15"
        if args["--decode"] == "gpu":
            return 3  # a damaged picture: the rest is read on the CPU
        write_shard(Path(args["--out"]), "c0", 0, range(6))
        return 0
    env.fake.handlers["detect_rfdetr_trt.py"] = one_pass
    result = detect.run(context(env, "detect"))
    assert result.status == "done", result.message
    assert asked == ["gpu", "cpu"]
    assert not env.fake.calls("detect_rfdetr_boxes.py") and not env.fake.calls("detect_rfdetr_pose.py")
    assert result.inputs["rfdetr"]["runtime"] == "onnxruntime-tensorrt-fp16" and result.inputs["rfdetr"]["onnx_sha256"]


def test_without_the_onnx_export_the_two_phases_run(env):
    install_dataset(env, make_dataset(("c0",), frames=6))
    env.site.values["models"]["rfdetr"]["onnx"] = str(env.workspace.path("missing.onnx"))
    env.fake.handlers["detect_rfdetr_boxes.py"] = lambda args, stdout: 0
    env.fake.handlers["detect_rfdetr_pose.py"] = lambda args, stdout: write_shard(Path(args["--out"]), "c0", 0, range(6)) or 0
    result = detect.run(context(env, "detect"))
    assert result.status == "done", result.message
    assert env.fake.calls("detect_rfdetr_boxes.py") and "runtime" not in result.inputs["rfdetr"]

"""The Autofit stage replays the tracker forward and backward with the reviewers' answers (stages/autofit.py).

Every worker is faked: what is tested is which passes run with which arguments, and when tracks are reused."""
from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
from test_autofit_hints import alone, answer, key, scene_with

from data_engine.stages import autofit


class Workers:
    """Stands in for ``subprocess`` in the stage: writes a labels file where a worker would."""
    STDOUT = None

    def __init__(self):
        self.commands, self.native_differs, self.fail = [], False, None

    def run(self, command, **_):
        self.commands.append(command)
        script, out = Path(command[1]).name, Path(command[command.index("--out") + 1])
        if self.fail and self.fail in command:
            return types.SimpleNamespace(returncode=3)
        out.mkdir(parents=True, exist_ok=True)
        ids = np.array([1, 1, 2 if self.native_differs and script == "run_native_worker.py" else 1])
        np.savez(out / "labels.npz", raw_c0=ids, t_c0=np.arange(3))
        return types.SimpleNamespace(returncode=0)

    def full(self):
        """(script, direction, has hints, has --no-merger) of the runs over the whole recording."""
        return [(Path(c[1]).name, "backward" if "--reverse" in c else "forward", "--hints" in c, "--no-merger" in c)
                for c in self.commands if "--t-end" not in c]


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    repo = tmp_path / "autofit"
    (repo / "trackers").mkdir(parents=True)
    (repo / "trackers" / "human_bot_sort.py").write_text("")
    (tmp_path / "python.exe").write_text("")
    site = types.SimpleNamespace(repo=lambda name: repo, interpreter=lambda name: tmp_path / "python.exe")
    root = tmp_path / "workspace"
    workspace = types.SimpleNamespace(site=site, root=root, path=lambda *parts: root.joinpath(*parts))
    answers = []
    context = types.SimpleNamespace(workspace=workspace, round=3, stage="autofit", db=types.SimpleNamespace(constraints=lambda: list(answers)),
                                    log=lambda *args, **kwargs: None)
    scene = scene_with(alone())
    workers = Workers()
    state = types.SimpleNamespace(context=context, answers=answers, scene=scene, workers=workers, out=root / "evidence" / "autofit",
                                  native=None, run=lambda: autofit.run(context))
    monkeypatch.setattr(autofit, "subprocess", workers)
    monkeypatch.setattr(autofit, "load_scene", lambda *args, **kwargs: scene)
    monkeypatch.setattr(autofit, "input_signature", lambda context: {"sync_table": "s", "detections": "kept"})
    monkeypatch.setattr(autofit, "native_worker", lambda site: state.native)
    return state


def test_both_directions_are_tracked_and_reused_until_an_answer_changes_the_hints(stage):
    result = stage.run()
    assert stage.workers.full() == [("autofit_tracks.py", "forward", False, True), ("autofit_tracks.py", "backward", False, True)]
    assert (stage.out / "labels.npz").is_file() and (stage.out / "reverse" / "labels.npz").is_file()
    assert result.outputs["labels_backward"] == "evidence/autofit/reverse/labels.npz" and result.metrics["hints"] is None
    assert not (stage.out / "hints.npz").exists(), "no answers: the tracker is told nothing"
    stage.workers.commands.clear()
    again = stage.run()
    assert stage.workers.commands == [] and again.metrics["reused"] and again.output_hash == result.output_hash
    # an answer of a machine is not a reviewer's; a re-identification joins linked tracks, not detections
    stage.answers.append({**answer("different", [key(stage.scene, 0, 5)], [key(stage.scene, 1, 5)]), "source": "engine"})
    stage.answers.append(answer("same", [key(stage.scene, 0, 5)], [key(stage.scene, 1, 50)], task_type="reidentify"))
    assert stage.run().metrics["reused"] and stage.workers.commands == []
    # a reviewer's "different": both passes are replayed with it
    stage.answers.append(answer("different", [key(stage.scene, 0, 5)], [key(stage.scene, 1, 5)]))
    replayed = stage.run()
    assert stage.workers.full() == [("autofit_tracks.py", "forward", True, True), ("autofit_tracks.py", "backward", True, True)]
    assert replayed.metrics["hints"]["different_pairs"] == 1 and replayed.output_hash != result.output_hash
    assert "with reviewer hints" in replayed.message
    with np.load(stage.out / "hints.npz") as hints:
        assert len(hints["different"]) == 1 and int(hints["bind"]) == 0
    stage.workers.commands.clear()
    assert stage.run().metrics["reused"] and stage.workers.commands == []
    # the answer is withdrawn: the hints go, and the tracks made with them are not reused
    stage.answers.clear()
    stage.run()
    assert [run[2] for run in stage.workers.full()] == [False, False] and not (stage.out / "hints.npz").exists()


def test_the_native_tracker_tracks_each_direction_without_a_comparison_run(stage, tmp_path):
    """Its parity with the Python reference is Autofit's own test suite (native/tests), not run at every round."""
    stage.native = (tmp_path / "run_native_worker.py", tmp_path / "weights.afw")
    stage.answers.append(answer("bad_pose", [key(stage.scene, 0, 7)]))
    result = stage.run()
    assert not [c for c in stage.workers.commands if "--t-end" in c], "no comparison window"
    assert [(Path(c[1]).name, "--reverse" in c, "--hints" in c) for c in stage.workers.commands] == [
        ("run_native_worker.py", False, True), ("run_native_worker.py", True, True)]
    assert {item["tracker"] for item in result.metrics["passes"].values()} == {"native"}


def test_the_recipe_can_hold_the_native_tracker_back(tmp_path, monkeypatch):
    repo = tmp_path / "autofit"
    (repo / "native" / "tools").mkdir(parents=True)
    (repo / "native" / "tools" / "run_native_worker.py").write_text("")
    (repo / "native" / "python" / "autofit_native").mkdir(parents=True)
    (repo / "native" / "python" / "autofit_native" / "_core.pyd").write_text("")
    weights = tmp_path / "w.afw"
    weights.write_text("")
    site = type("Site", (), {"repo": lambda self, name: repo, "model": lambda self, name: weights})()
    assert autofit.native_worker(site) is not None
    monkeypatch.setitem(autofit.RECIPE, "autofit_replay", {**autofit.RECIPE["autofit_replay"], "native": False})
    assert autofit.native_worker(site) is None


def test_a_failed_pass_fails_the_stage_and_nothing_is_reused(stage):
    stage.workers.fail = "--reverse"
    result = stage.run()
    assert result.status == "failed" and "backward" in result.message
    stage.workers.fail = None
    stage.workers.commands.clear()
    assert not stage.run().metrics["reused"] and len(stage.workers.full()) == 2


def test_tracker_settings_of_the_recipe_reach_both_trackers_and_are_an_input(stage, tmp_path, monkeypatch):
    """RECIPE["autofit_tracker"]: empty means Autofit's own configuration (no argument, nothing in the signature);
    a setting is written to a file both workers get, and other settings mean other tracks."""
    import json

    monkeypatch.setitem(autofit.RECIPE, "detector_scores", {})  # RF-DETR's thresholds: the next test
    stage.native = (tmp_path / "run_native_worker.py", tmp_path / "weights.afw")
    stage.run()
    assert not any("--tracker-config" in command for command in stage.workers.commands)
    assert "tracker" not in json.loads((stage.out / "inputs.json").read_text())

    monkeypatch.setitem(autofit.RECIPE, "autofit_tracker", {"match_thresh": 30})
    stage.workers.commands.clear()
    stage.run()
    commands = stage.workers.commands
    assert commands and all("--tracker-config" in command for command in commands)
    assert {Path(command[1]).name for command in commands} == {"run_native_worker.py"}
    assert json.loads(Path(commands[0][commands[0].index("--tracker-config") + 1]).read_text()) == {"match_thresh": 30.0}
    assert json.loads((stage.out / "inputs.json").read_text())["tracker"] == {"match_thresh": 30.0}

    stage.workers.commands.clear()
    stage.run()
    assert not stage.workers.commands  # same settings: reused

    monkeypatch.setitem(autofit.RECIPE, "autofit_tracker", {"proximity_thresh": 12})
    with pytest.raises(ValueError, match="proximity_thresh"):
        stage.run()


def test_rfdetr_score_thresholds_replace_autofits_own(stage, monkeypatch):
    """RECIPE["detector_scores"]["autofit_tracker"]: Autofit's YOLO-scale thresholds, replaced by RF-DETR's."""
    import json

    monkeypatch.setitem(autofit.RECIPE, "detector_scores", {"autofit_tracker": {"track_high_thresh": 0.595}})
    stage.run()
    command = next(c for c in stage.workers.commands if "--tracker-config" in c)
    written = json.loads(Path(command[command.index("--tracker-config") + 1]).read_text())
    assert written == {k: float(v) for k, v in autofit.RECIPE["detector_scores"]["autofit_tracker"].items()}

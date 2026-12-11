"""de2.pipeline's machinery (core): manifests, staleness, resume, kill-and-rerun, the runner's stops, timeouts, the lock.
The stages are replaced by small fakes that write files under inputs/ (no recording, no other interpreter)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from de2.pipeline import core, stages
from de2.pipeline.core import Pipeline, Result

NAMES = core.ORDER


class Fakes:
    """fingerprint_<stage> / run_<stage> for every stage: each writes inputs/<stage>.txt from a setting."""

    def __init__(self, monkeypatch):
        self.calls: list = []
        self.settings = {n: "v1" for n in NAMES}
        self.output = {n: "out1" for n in NAMES}
        self.result = {n: "done" for n in NAMES}
        self.fail_once: set = set()
        for n in NAMES:
            monkeypatch.setattr(stages, f"fingerprint_{n}", self._fp(n))
            monkeypatch.setattr(stages, f"run_{n}", self._run(n))

    def _fp(self, n):
        return lambda p: {"setting": self.settings[n]}

    def _run(self, n):
        def run(p: Pipeline) -> Result:
            self.calls.append(n)
            p.inputs.mkdir(parents=True, exist_ok=True)
            (p.inputs / f"{n}.partial").write_text("half", encoding="utf-8")
            if n in self.fail_once:
                self.fail_once.discard(n)
                raise RuntimeError(f"{n} was killed half way")
            if self.result[n] != "done":
                return Result(self.result[n], f"{n} stops", evidence={"why": n})
            (p.inputs / f"{n}.txt").write_text(self.output[n], encoding="utf-8")
            if n == "warm":
                core.write_json(p.ready_path, {"ready": core.now()})
            return Result(outputs={"file": self.output[n]}, metrics={"n": 1}, message=f"{n} ok")
        return run


@pytest.fixture
def fakes(monkeypatch):
    return Fakes(monkeypatch)


def run(tmp_path, **kw):
    return core.run("rec_20250101000000_20250101010000", tmp_path, in_process=True, log=lambda m: None, **kw)


def test_all_stages_run_once_and_write_manifests(tmp_path, fakes):
    out = run(tmp_path, no_reid=True)
    assert out["stopped"] is None and out["ready"]
    assert fakes.calls == [n for n in NAMES if n != "reid"]
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    m = p.manifest("align")
    assert m["status"] == "done" and m["inputs"]["setting"] == "v1"
    assert set(m["inputs"]["upstream"]) == {"detect", "calibration"}
    assert m["outputs"] == {"file": "out1"} and m["output_digest"] and "code" in m and m["seconds"] is not None
    fakes.calls.clear()
    run(tmp_path)
    assert fakes.calls == []  # everything is done: nothing reruns
    st = core.status(p)
    assert [r["state"] for r in st["stages"]] == ["done"] * 7 + ["skipped", "done", "done"]


def test_changed_setting_reruns_the_stage_and_only_what_its_output_changes(tmp_path, fakes):
    run(tmp_path, no_reid=True)
    fakes.calls.clear()
    fakes.settings["tracklets"] = "v2"  # same output: downstream stays done
    run(tmp_path)
    assert fakes.calls == ["tracklets"]
    fakes.calls.clear()
    fakes.settings["tracklets"] = "v3"
    fakes.output["tracklets"] = "out2"  # new output: autofit and group are stale
    fakes.output["group"] = "out2"      # group's new output: decide and warm too
    fakes.output["decide"] = "out2"
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    assert core.state_of(p, "tracklets")["state"] == "stale"
    run(tmp_path)
    assert fakes.calls == ["tracklets", "autofit", "group", "decide", "warm"]


def test_a_killed_stage_leaves_no_manifest_and_a_rerun_completes_it(tmp_path, fakes):
    fakes.fail_once.add("group")
    out = run(tmp_path, no_reid=True)
    assert out["stopped"]["stage"] == "group" and out["stopped"]["status"] == "failed"
    assert "killed half way" in out["stopped"]["message"]
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    assert p.manifest("group") is None and p.read_progress("group")["status"] == "failed"
    assert not p.ready_path.exists()  # warm never ran: nobody sees the recording
    fakes.calls.clear()
    out = run(tmp_path)
    assert out["stopped"] is None and fakes.calls == ["group", "decide", "warm"]


def test_from_reruns_that_stage_and_everything_after(tmp_path, fakes):
    run(tmp_path, no_reid=True)
    fakes.calls.clear()
    run(tmp_path, from_="autofit")
    assert fakes.calls == ["autofit", "group", "decide", "warm"]


def test_from_with_until_keeps_the_later_manifests(tmp_path, fakes):
    run(tmp_path, no_reid=True)
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    fakes.calls.clear()
    run(tmp_path, from_="autofit", until="autofit")
    assert fakes.calls == ["autofit"]
    assert p.manifest("group") is not None and p.manifest("warm") is not None  # kept: stale only if autofit's output moved


def test_from_runs_that_stage_even_when_an_earlier_one_reads_stale(tmp_path, fakes):
    run(tmp_path, no_reid=True)
    fakes.settings["ingest"] = "v2"  # e.g. the ingest fingerprint changed form: everything after reads stale
    fakes.calls.clear()
    run(tmp_path, from_="autofit", until="autofit")
    assert fakes.calls == ["autofit"]  # ingest .. tracklets are taken as they are, not rerun
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    assert p.manifest("autofit") is not None and core.state_of(p, "ingest")["state"] == "stale"


def test_until_stops_after_that_stage(tmp_path, fakes):
    run(tmp_path, no_reid=True, until="calibration")
    assert fakes.calls == ["ingest", "detect", "calibration"]


def test_needs_admin_stops_what_depends_on_it_and_runs_the_rest(tmp_path, fakes):
    fakes.result["calibration"] = "needs_admin"
    out = run(tmp_path, no_reid=True)
    assert out["stopped"]["stage"] == "calibration" and out["stopped"]["status"] == "needs_admin"
    assert fakes.calls == ["ingest", "detect", "calibration", "tracklets"]  # tracklets needs only detect
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    assert core.state_of(p, "autofit")["state"] == "blocked"
    assert p.read_progress("calibration")["evidence"] == {"why": "calibration"}
    fakes.result["calibration"] = "done"
    fakes.calls.clear()
    out = run(tmp_path)
    assert out["stopped"] is None and fakes.calls == ["calibration", "align", "autofit", "group", "decide", "warm"]


def test_optional_reid_waiting_for_its_gpu_job_does_not_block_warm(tmp_path, fakes):
    fakes.result["reid"] = "waiting_gpu"
    out = run(tmp_path)
    assert out["stopped"] is None and out["ready"]
    assert "reid" in fakes.calls and fakes.calls[-1] == "warm"


def test_a_failed_stage_stops_the_run(tmp_path, fakes):
    fakes.result["detect"] = "failed"
    out = run(tmp_path, no_reid=True)
    assert out["stopped"]["stage"] == "detect" and fakes.calls == ["ingest", "detect"]


def test_run_process_kills_on_timeout(tmp_path):
    started = time.time()
    code, _ = core.run_process([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log", 1.5)
    assert code == 124 and time.time() - started < 30
    assert "timeout" in (tmp_path / "x.log").read_text(encoding="utf-8")


def test_child_process_writes_its_result(tmp_path):
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    p.dir.mkdir(parents=True)
    p.set_options()
    # a real child process with the real stages: detect is blocked (ingest has no manifest) and says so
    r = core.run_stage_child(p, "detect")
    assert r.status == "failed" and "blocked" in r.message


def test_a_second_run_is_refused_while_one_holds_the_lock(tmp_path, fakes):
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    p.dir.mkdir(parents=True)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        core.write_json(p.lock_path, {"pid": other.pid, "since": core.now()})
        with pytest.raises(core.Busy):
            run(tmp_path)
    finally:
        other.kill()
        other.wait()
    run(tmp_path, no_reid=True)  # a lock of a process that is gone is ignored
    assert fakes.calls


def test_is_ready_and_dataset_listing(tmp_path, fakes):
    from de2 import workspace
    from synthetic import make_tiny
    st, _ = make_tiny(tmp_path, [(0, 0, 10)], name="rec_20250101000000_20250101010000")
    st.close()
    p = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.set_options()
    assert workspace.datasets(tmp_path) == [] and workspace.preparing(tmp_path) == [p.dataset]
    core.write_json(p.ready_path, {"ready": core.now()})
    assert workspace.datasets(tmp_path) == [p.dataset] and workspace.preparing(tmp_path) == []


def test_decide_runs_after_reid_and_again_when_new_vectors_arrive(tmp_path, fakes):
    """Order: group -> reid (optional, GPU) -> decide -> warm. Without vectors (reid waiting) decide runs on geometry
    alone and the recording becomes READY; when the vectors arrive (reid's output) decide runs again, then warm."""
    fakes.result["reid"] = "waiting_gpu"
    out = run(tmp_path)
    assert out["ready"] and fakes.calls.index("reid") < fakes.calls.index("decide") < fakes.calls.index("warm")
    assert [s.name for s in core.STAGES][-3:] == ["reid", "decide", "warm"]
    fakes.calls.clear()
    fakes.result["reid"] = "done"
    # decide's real fingerprint names reid's output: model the vectors' arrival by its setting changing with it
    fakes.settings["decide"] = "vectors"
    fakes.output["decide"] = "out2"
    out = run(tmp_path)
    assert fakes.calls == ["reid", "decide", "warm"] and out["ready"]

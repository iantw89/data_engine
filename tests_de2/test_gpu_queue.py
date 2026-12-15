"""The one gate of GPU work (``de2.pipeline.gpu.in_queue``): no queue job, no start; and a started job ends itself
when the queue no longer runs it, because gpuq's stop of the launcher does not reach the container."""
import json

import pytest

from de2.pipeline import gpu


def test_no_queue_job_no_start(monkeypatch):
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="detect.not_in_queue"):
        gpu.in_queue("detect")


@pytest.mark.parametrize("record, stop", [
    ({"status": "running"}, None),
    ({"status": "pending"}, None),
    ({"status": "running", "cancel_requested": True}, "cancel requested"),
    ({"status": "cancelled"}, "the queue has it cancelled"),
    ({"status": "done"}, "the queue has it done"),
    ({"status": "failed"}, "the queue has it failed"),
    ({"status": "stale"}, "the queue has it stale"),
])
def test_the_job_stops_when_the_queue_no_longer_runs_it(tmp_path, record, stop):
    path = tmp_path / "job.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert gpu.queue_says_stop(path) == stop


def test_a_record_it_cannot_read_stops_nothing(tmp_path):
    assert gpu.queue_says_stop(tmp_path / "missing.json") is None  # Drive reconnecting, or an id the queue never had
    (tmp_path / "half.json").write_text('{"status": "runn', encoding="utf-8")  # a write in progress
    assert gpu.queue_says_stop(tmp_path / "half.json") is None


def test_the_watch_ends_the_process_when_told(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"status": "running", "cancel_requested": True}), encoding="utf-8")
    ended, said = [], []
    monkeypatch.setattr(gpu, "QUEUE_CHECK_SECONDS", 0.0)
    monkeypatch.setattr(gpu.os, "_exit", lambda code: (ended.append(code), (_ for _ in ()).throw(SystemExit)))
    with pytest.raises(SystemExit):
        gpu._watch("j1", path, said.append)
    assert ended == [143] and "cancel requested" in said[0]

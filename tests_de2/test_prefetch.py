"""Images made ahead of time from the pages' hints (de2/web/prefetch.py, static/prefetch.js): the queue's order (the
newest scope first, a scope's new hint replacing its old one, the page's order kept, runs of one camera in frame
order), its limits, that it never opens or reopens a recording, stands back while the server is busy with image
requests, and the hint route (checked input, who may send it, the release of a recording dropping its hints).
Throwaway accounts and recordings in a temporary data root."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from de2.web import prefetch
from de2.web.app import release_recording
from de2.web.auth import LABELER_API
from de2.web.images import Images
from de2.web.prefetch import Prefetcher
from accounts import accounts
from test_web_shell import client, fake_old_workspace, make_recording

POST = {"X-Requested-With": "de2"}


class FakeImages:
    """What the Prefetcher uses of images.Images: places, warm-ups recorded, a switchable 'busy'."""

    def __init__(self, places=None):
        self.places = places or {}
        self.made: list = []
        self.busy = False
        self.lock = threading.Lock()

    def place(self, dataset, det):
        return self.places.get(det)

    def wait_quiet(self, timeout, room=1):
        if self.busy:
            time.sleep(min(timeout, 0.01))
            return False
        return True

    def warm(self, dataset, kind, det, size, pad):
        with self.lock:
            self.made.append((dataset, kind, det, size))
        return True


def crop(det, size=256):
    return ("crop", det, size, 0.25)


def queue(places=None):
    p = Prefetcher(FakeImages(places))
    p._start = lambda: None  # no worker: the tests take the runs themselves
    return p


def dets(run):
    return [it[1] for it in run[1]]


def test_the_newest_scope_goes_first_and_a_new_hint_replaces_its_scope():
    p = queue()
    p.hint("rec", 1, "person:5/viewer", [crop(1), crop(2)])
    p.hint("rec", 1, "next", [crop(10)])
    assert dets(p._next()) == [10]                      # the newer scope first
    p.hint("rec", 1, "person:5/viewer", [crop(3), crop(4)])  # replaces 2 (and moves the scope to the front)
    assert dets(p._next()) == [3]
    assert dets(p._next()) == [4]
    assert p.status("rec")["queued"] == 0
    p.hint("rec", 1, "a", [crop(7)])
    p.hint("rec", 1, "a", [])                            # an empty hint cancels the scope
    assert p.status("rec")["queued"] == 0


def test_people_and_recordings_have_their_own_scopes_and_a_release_drops_a_recording():
    p = queue()
    p.hint("rec", 1, "viewer", [crop(1)])
    p.hint("rec", 2, "viewer", [crop(2)])                # another person's page: not replaced
    p.hint("other", 1, "viewer", [crop(3)])
    assert p.status("rec")["queued"] == 2
    p.forget("rec")
    assert p.status("rec")["queued"] == 0 and p.status("other")["queued"] == 1


def test_limits_drop_the_oldest_scopes(monkeypatch):
    monkeypatch.setattr(prefetch, "PENDING", 5)
    p = queue()
    p.hint("rec", 1, "old", [crop(d) for d in range(4)])
    p.hint("rec", 1, "new", [crop(d) for d in range(10, 14)])
    assert p.status("rec")["queued"] == 4 and dets(p._next()) == [10]
    p.hint("rec", 1, "big", [crop(d) for d in range(100, 120)])
    assert p.status("rec")["queued"] == 5               # one scope over the limit alone is cut to it


def test_a_run_is_the_next_items_of_one_camera_close_in_time_in_frame_order():
    # det -> (camera, frame): 1..3 one tracklet of camera 0 (listed out of frame order), 4 camera 1, 5 camera 0 far away
    places = {1: (0, 120), 2: (0, 100), 3: (0, 140), 4: (1, 100), 5: (0, 5000)}
    p = queue(places)
    p.hint("rec", 1, "viewer", [crop(1), crop(4), crop(2), crop(5), crop(3)])
    assert dets(p._next()) == [2, 1, 3]                  # one stretch of camera 0, decoded forward
    assert dets(p._next()) == [4]
    assert dets(p._next()) == [5]


def test_the_workers_make_everything_and_stand_back_while_the_server_is_busy():
    fake = FakeImages()
    p = Prefetcher(fake)
    try:
        fake.busy = True
        p.hint("rec", 1, "viewer", [crop(d) for d in range(30)])
        time.sleep(0.2)
        assert fake.made == []                           # busy with requests: nothing made
        fake.busy = False
        deadline = time.time() + 5
        while len(fake.made) < 30 and time.time() < deadline:
            time.sleep(0.02)
        assert sorted(m[2] for m in fake.made) == list(range(30))
        assert p.status("rec")["made"] == 30
    finally:
        p.close()
    assert not any(th.is_alive() for th in p._threads)
    assert p.hint("rec", 1, "viewer", [crop(1)]) == {"queued": 0}  # closed: no new work


def test_wait_quiet_counts_the_image_requests_being_answered(tmp_path):
    images = Images(tmp_path)
    try:
        assert images.wait_quiet(0.01, room=1)
        with images.foreground():
            assert not images.wait_quiet(0.01, room=1)
            assert images.wait_quiet(0.01, room=2)       # room for one more beside it
        assert images.wait_quiet(0.01, room=1)
    finally:
        images.close()


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", role="admin")
    old = fake_old_workspace(tmp_path)
    make_recording(data, "rec_a", old, {"cam": [0, 0, 0], "frame": [0, 1, 2], "idx": [0, 0, 0], "cameras": ["cam0"]})
    return data


def test_a_warm_up_never_opens_or_reopens_a_recording(root):
    images = Images(root)
    try:
        assert images.warm("rec_a", "crop", 0, 256) is False
        assert not images.is_open("rec_a")               # a closed recording stays closed
        images.source("rec_a")                           # a page asked for one of its images
        assert images.warm("rec_a", "crop", 0, 256) is False  # (its video is missing: not made, and no exception)
        assert images.warm("rec_a", "room", 0, 640) is False
        assert images.warm("rec_a", "crop", 99, 256) is False  # past the end
        images.prefetch._start = lambda: None            # (no worker: the hints stay queued)
        images.prefetch.hint("rec_a", 1, "viewer", [crop(0), crop(1)])
        assert images.prefetch.status("rec_a")["queued"] == 2
        (root / "rec_a" / "pipeline").mkdir()            # (release_recording writes its marker there)
        assert release_recording(root, "rec_a", images)
        assert images.prefetch.status("rec_a")["queued"] == 0
        assert images.warm("rec_a", "crop", 1, 256) is False and not images.is_open("rec_a")
    finally:
        images.close()


def test_many_requests_release_a_recording_at_once(root):
    """Every request to a recording the pipeline (or a reset) asked for comes through release_recording, on several
    threads of one process: each must write the release record without taking another's temporary file."""
    import threading
    images = Images(root)
    try:
        pipeline = root / "rec_a" / "pipeline"
        pipeline.mkdir()
        (pipeline / "rebuild.json").write_text('{"since": "2026-12-08T00:00:00+00:00"}', encoding="utf-8")
        errors, start = [], threading.Barrier(16)

        def one():
            try:
                start.wait()
                release_recording(root, "rec_a", images)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        for _ in range(20):  # each round: no release record yet, 16 threads arrive together
            (pipeline / "released.json").unlink(missing_ok=True)
            start.reset()
            threads = [threading.Thread(target=one) for _ in range(16)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert not errors, errors[:3]
            assert json.loads((pipeline / "released.json").read_text(encoding="utf-8"))["at"]
        assert not list(pipeline.glob("*.tmp"))
    finally:
        images.close()


def test_the_hint_route_checks_its_input_and_answers_at_once(root):
    c = client(root, "boss")
    url = "/api/r/rec_a/prefetch"
    ok = c.post(url, json={"scope": "viewer", "items": [{"det": 0, "size": 256}, {"det": 1, "kind": "room", "size": 640}]},
                headers=POST)
    assert ok.status_code == 200 and ok.json() == {"queued": 2}
    for bad in ({"items": "x"}, {"items": [{"det": 3, "size": 256}]}, {"items": [{"det": 0, "size": 10}]},
                {"items": [{"det": 0, "size": 256, "kind": "video"}]}, {"items": [{"size": 256}]},
                {"items": [{"det": 0, "size": 256}] * (prefetch.PER_HINT + 1)}):
        r = c.post(url, json=bad, headers=POST)
        assert r.status_code == 422 and r.json()["code"] == "error.invalid", (bad, r.text)
    assert c.post(url, json={"items": []}, headers=POST).json() == {"queued": 0}
    status = c.get(url).json()
    assert {"queued", "hinted", "made", "cached"} <= set(status)


def test_a_labeler_may_send_hints_but_not_read_the_counts():
    def allowed(method, path):
        return any(method in methods and rx.match(path) for methods, rx in LABELER_API)
    assert allowed("POST", "/api/r/rec_a/prefetch")
    assert not allowed("GET", "/api/r/rec_a/prefetch")

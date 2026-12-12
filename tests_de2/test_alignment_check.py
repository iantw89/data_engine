"""The visual check of an alignment stretch (alignment.check): an admin always gets something to look at.

The principle: whenever the stretch's camera and another camera both have frames in the stretch, the check shows a
moment. It is the best kind the detections allow (fast movement matched in two cameras, else the fastest matched
person, else the whole frames), each moment says which kind it is, and a cached answer from an earlier version of the
check is never served.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from de2 import config
from de2.pipeline import alignment
from test_pipeline_alignment import fake_worker, p  # noqa: F401  (the pipeline fixture)

STRETCH = "cam1:0-3"  # the fake solver's first stretch of cam1: instants 0..1199, cam1 shows frame t + 3


def person(x: float, wrist: float, y: float = 100.0) -> tuple:
    """A standing person 300 px tall at ``x``, every joint seen, the left wrist ``wrist`` px to the right."""
    kp = np.zeros((17, 3))
    kp[:, 0] = x + 50
    kp[:, 1] = y + np.linspace(10, 290, 17)
    kp[:, 2] = 0.9
    kp[9, 0] += wrist
    return np.array([x, y, x + 100, y + 300, 0.9]), kp


class Store:
    """What alignment._Store gives: calibrated cameras and the detections of a frame. ``people[camera]`` is a function
    frame -> [person]."""

    def __init__(self, people: dict):
        self.people = people
        self.cams = {"cam0": "cam0", "cam1": "cam1"}
        self.dataset = SimpleNamespace(cameras={c: SimpleNamespace(width=2048, height=1536) for c in self.cams})

    def camera(self, name: str):
        return None

    def frame(self, name: str, f: int):
        found = self.people[name](f) if f >= 0 else []
        if not found:
            return np.zeros((0, 5)), np.zeros((0, 17, 3))
        return np.stack([b for b, _ in found]), np.stack([k for _, k in found])


@pytest.fixture
def stretch(p, monkeypatch):  # noqa: F811
    """A proposed generation, and a way to put people in front of its two cameras."""
    alignment.propose(p)
    # the curve of a point is a short line through the same pixel: two cameras match where their joints coincide
    monkeypatch.setattr(alignment, "epipolar", lambda ref, to, points: [
        [[float(x) - 5, float(y)], [float(x) + 5, float(y)]] for x, y in np.asarray(points, float).reshape(-1, 2)])

    def show(people: dict) -> dict:
        monkeypatch.setattr(alignment._Store, "of", classmethod(lambda cls, pipe: Store(people)))
        return alignment.check(p, 1, STRETCH)
    return SimpleNamespace(p=p, show=show)


def moving(px_per_frame: float, x: float = 300.0):
    return lambda f: [person(x, px_per_frame * f)]


def test_fast_movement_seen_by_two_cameras_is_shown_with_its_curves(stretch):
    fast = 300 * config.ALIGN_CHECK_MIN_SPEED * 2
    c = stretch.show({"cam0": moving(0), "cam1": moving(fast)})
    assert c["reason"] is None and c["moments"]
    for m in c["moments"]:
        assert m["kind"] == "fast" and m["reference"]["camera"] == "cam0" and m["curves"] and m["box"]
        assert [f["shift"] for f in m["frames"]] == c["shifts"] and all(f["person"] == 0 for f in m["frames"])


def test_without_fast_movement_the_fastest_matched_person_is_shown_and_named_slow(stretch):
    slow = 300 * config.ALIGN_CHECK_MIN_SPEED / 4
    c = stretch.show({"cam0": moving(0), "cam1": moving(slow)})
    assert c["reason"] is None and c["moments"]
    assert {m["kind"] for m in c["moments"]} == {"slow"}
    assert all(m["curves"] and m["speed"] < config.ALIGN_CHECK_MIN_SPEED for m in c["moments"])


def test_fast_moments_are_never_mixed_with_slow_ones(stretch):
    fast = 300 * config.ALIGN_CHECK_MIN_SPEED * 2
    # fast only during the first ten seconds: the other moments would have to be slow ones
    c = stretch.show({"cam0": moving(0), "cam1": lambda f: [person(300.0, fast * min(f, 100))]})
    assert c["moments"] and {m["kind"] for m in c["moments"]} == {"fast"}


@pytest.mark.parametrize("people", [
    {"cam0": moving(0, x=1500.0), "cam1": moving(40)},  # people in both, nobody matched
    {"cam0": moving(0), "cam1": lambda f: []},           # nobody in the stretch's camera
    {"cam0": lambda f: [], "cam1": lambda f: []},        # nobody at all
])
def test_with_nobody_matched_the_whole_frames_are_shown(stretch, people):
    c = stretch.show(people)
    assert c["reason"] is None and 1 <= len(c["moments"]) <= config.ALIGN_CHECK_MOMENTS
    for m in c["moments"]:
        assert m["kind"] == "plain" and m["box"] is None and m["curves"] == {} and m["person"] is None
        ref = m["reference"]
        assert ref["camera"] == "cam0" and ref["box"] is None and ref["frame"] == m["instant"]
        assert m["frame"] == m["instant"] + 3  # the frame the proposed offset pairs with the reference's
        assert len(ref["detections"]) == len(people["cam0"](ref["frame"]))
        assert [f["shift"] for f in m["frames"]] == c["shifts"]
        assert all(f["person"] is None and len(f["detections"]) == len(people["cam1"](f["frame"]))
                   for f in m["frames"])
    instants = [m["instant"] for m in c["moments"]]
    assert instants == sorted(instants) and all(b - a >= 300 for a, b in zip(instants, instants[1:]))


def test_plain_moments_prefer_the_instants_where_the_camera_sees_people(stretch):
    c = stretch.show({"cam0": moving(0, x=1500.0), "cam1": lambda f: [person(300.0, 0)] if 600 <= f < 640 else []})
    assert c["moments"][0]["kind"] == "plain"
    assert any(600 <= m["frame"] < 640 for m in c["moments"])


def test_a_camera_without_video_in_the_stretch_says_so(stretch):
    table = alignment.gen_dir(stretch.p, 1) / "sync_table.npz"
    with np.load(table) as z:
        data = {k: z[k] for k in z.files}
    data["native"] = data["native"].copy()
    data["native"][:1200, list(data["cameras"]).index("cam1")] = -1
    np.savez(table, **data)
    c = stretch.show({"cam0": moving(0), "cam1": moving(40)})
    assert c["moments"] == [] and c["reason"] == "no_video"


def test_no_other_camera_with_a_frame_leaves_nothing_to_compare(stretch):
    table = alignment.gen_dir(stretch.p, 1) / "sync_table.npz"
    with np.load(table) as z:
        data = {k: z[k] for k in z.files}
    data["native"] = data["native"].copy()
    data["native"][:1200, list(data["cameras"]).index("cam0")] = -1
    np.savez(table, **data)
    c = stretch.show({"cam0": moving(0), "cam1": moving(40)})
    assert c["moments"] == [] and c["reason"] == "no_moment"


def test_an_answer_cached_by_an_earlier_version_of_the_check_is_recomputed(stretch):
    cache = alignment.gen_dir(stretch.p, 1) / "check" / f"{STRETCH.replace(':', '_')}.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"moments": [], "reason": "no_moment"}), encoding="utf-8")  # as version 1 stored it
    c = stretch.show({"cam0": moving(0), "cam1": lambda f: []})
    assert c["moments"] and c["reason"] is None
    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert stored["version"] == alignment.CHECK_VERSION and len(stored["moments"]) == len(c["moments"])
    # and the current version's answer is served as stored
    again = stretch.show({"cam0": moving(0), "cam1": moving(40)})
    assert [m["instant"] for m in again["moments"]] == [m["instant"] for m in c["moments"]]


def test_every_kind_and_reason_has_text_in_both_languages():
    from pathlib import Path
    text = json.loads((Path(alignment.__file__).parents[1] / "web" / "static" / "i18n.json").read_text(encoding="utf-8"))
    for key in ("alignment.check_kind.slow", "alignment.check_kind.plain", "alignment.moment_plain",
                "alignment.legend_plain", "alignment.check_none.no_moment", "alignment.check_none.no_video",
                "alignment.check_none.no_calibration"):
        assert text[key]["en"] and text[key]["es"], key

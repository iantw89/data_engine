"""What the server is working on (de2/activity.py): tasks with progress and requests in flight, read without the
State's lock."""
from __future__ import annotations

import threading

from de2 import activity


def test_tasks_and_requests():
    b = activity.Board()
    with b.task("activity.assess", total=3) as tk:
        tk.step(1, identity=7)
        snap = b.snapshot()
        assert snap["tasks"][0]["code"] == "activity.assess"
        assert snap["tasks"][0]["done"] == 1 and snap["tasks"][0]["total"] == 3
        assert snap["tasks"][0]["values"] == {"identity": 7} and snap["tasks"][0]["answer"] is None
        tk.step(code="activity.followup.recheck")
        assert b.snapshot()["tasks"][0]["values"] == {}
        with b.task("activity.followup.queued", answer=12):
            assert b.snapshot()["tasks"][-1]["answer"] == 12
    assert b.snapshot()["tasks"] == []
    k1, k2 = b.request_started("/a"), b.request_started("/b")
    assert b.snapshot()["requests"]["n"] == 2
    assert b.snapshot(exclude=k2)["requests"]["n"] == 1
    b.request_ended(k1)
    b.request_ended(k2)
    assert b.snapshot()["requests"] == {"n": 0, "oldest": 0.0}


def test_readable_while_the_state_lock_is_held(tmp_path):
    from test_geometry3d import build_scene
    sc = build_scene(tmp_path)
    st = sc.state
    board = activity.board(st)
    got = {}
    with st.lock:  # another thread holds the State's lock: the board still answers
        t = threading.Thread(target=lambda: got.setdefault("snap", activity.board(st).snapshot()))
        t.start()
        t.join(5)
    assert "snap" in got and activity.board(st) is board


def test_a_labeler_may_read_what_the_server_is_working_on():
    from de2.web.auth import LABELER_API
    assert any("GET" in methods and rx.match("/api/r/rec/activity") for methods, rx in LABELER_API)


def test_an_answers_followup_is_on_the_board_from_submit_until_it_ends(tmp_path, monkeypatch):
    """The page that made an answer says the server is still on it while the answer's work is on the board
    (activity.js): from the commit's reply on, queued behind an earlier answer included, with no gap, until it ends."""
    from test_geometry3d import build_scene
    from de2.edits import FollowUps
    st = build_scene(tmp_path).state
    fu = FollowUps(st)
    go, began = threading.Event(), threading.Event()

    def work_in(answer, groups, res, tk):
        began.set()
        assert go.wait(10)
    monkeypatch.setattr(fu, "_work_in", work_in)
    board = activity.board(st)
    fu.submit(1, "u", [], [], same_time=st.epoch())
    fu.submit(2, "u", [], [], same_time=st.epoch())
    assert began.wait(10)
    tasks = {x["answer"]: x for x in board.snapshot()["tasks"]}
    assert tasks[1]["code"] == "activity.followup.same_time"
    assert tasks[2]["code"] == "activity.followup.queued"  # waiting behind answer 1: already on the board
    go.set()
    for _ in range(200):
        if not board.snapshot()["tasks"]:
            break
        threading.Event().wait(0.05)
    assert board.snapshot()["tasks"] == []
    assert fu.submit(3, "u", [], []) and board.snapshot()["tasks"] == []  # nothing to do: nothing on the board

"""What the server is doing for one recording, readable WITHOUT the State's lock (owner, 2026-12-07: "a more useful
status than 'Loading...', and maybe progress ... to show that things are proceeding and the work isn't stuck").

Long work (the questions' warm-up, ranking the People page's candidates, an answer's follow-up and re-check) says what
it is on here: a task with a sentence ({code, values}: the page translates it), done/total when it can count, and
when it last moved. The requests in flight are counted too (the web middleware). ``GET /api/r/{dataset}/activity``
reads it under this board's own small lock only, so a page whose requests are all queued behind the State's lock can
still say what they are waiting for, and say so plainly when nothing has moved for a while.

The board is one per State (``state.derived.object('activity')``); it holds no derived state (only the
descriptions of work in progress), so a reset may drop it."""
from __future__ import annotations

import itertools
import threading
import time


class Task:
    """One piece of work in progress (a context manager: it leaves the board when done)."""

    def __init__(self, board: "Board", code: str, values: dict | None, total: int | None, answer: int | None = None):
        self.board, self.code, self.values = board, code, dict(values or {})
        self.answer = int(answer) if answer is not None else None  # the answer whose work this is (its follow-up)
        self.done, self.total = 0, total
        self.started = self.moved = time.monotonic()
        self.id = next(board._ids)
        self.thread = threading.current_thread().name

    def step(self, done: int | None = None, total: int | None = None, code: str | None = None, **values) -> None:
        """Progress: `done` of `total` (either may stay), or a new sentence (`code`, `values`)."""
        with self.board._lock:
            if done is not None:
                self.done = int(done)
            if total is not None:
                self.total = int(total)
            if code is not None:
                self.code = code
                self.values = {}
            self.values.update(values)
            self.moved = time.monotonic()

    def __enter__(self) -> "Task":
        return self

    def __exit__(self, *exc) -> None:
        self.board._end(self)


class Board:
    def __init__(self):
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._tasks: dict[int, Task] = {}
        self._requests: dict[int, tuple[str, float]] = {}

    def task(self, code: str, values: dict | None = None, total: int | None = None,
             answer: int | None = None) -> Task:
        t = Task(self, code, values, total, answer)
        with self._lock:
            self._tasks[t.id] = t
        return t

    def _end(self, t: Task) -> None:
        with self._lock:
            self._tasks.pop(t.id, None)

    def request_started(self, path: str) -> int:
        k = next(self._ids)
        with self._lock:
            self._requests[k] = (path, time.monotonic())
        return k

    def request_ended(self, k: int) -> None:
        with self._lock:
            self._requests.pop(k, None)

    def snapshot(self, exclude: int | None = None) -> dict:
        """{tasks: [{code, values, done, total, seconds, still, answer}], requests: {n, oldest}} - seconds since each
        task started, ``still``: seconds since it last moved, ``answer``: the answer whose work it is (or null: a page
        that made that answer keeps saying the server is still on it until it leaves); requests in flight (but
        `exclude`, the asking one)."""
        now = time.monotonic()
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda t: t.started)
            out = [{"code": t.code, "values": dict(t.values), "done": t.done, "total": t.total,
                    "seconds": round(now - t.started, 1), "still": round(now - t.moved, 1), "answer": t.answer}
                   for t in tasks]
            ages = [now - s for k, (_p, s) in self._requests.items() if k != exclude]
        return {"tasks": out, "requests": {"n": len(ages), "oldest": round(max(ages), 1) if ages else 0.0}}


def board(state) -> Board:
    """The recording's board (made on first use)."""
    return state.derived.object("activity", Board)


def task(state, code: str, values: dict | None = None, total: int | None = None, answer: int | None = None) -> Task:
    """A task on `state`'s board (``with activity.task(st, 'activity.x', {...}, total=n) as t: ... t.step(i)``);
    `answer`: the answer whose work it is (an answer's follow-up)."""
    return board(state).task(code, values, total, answer)

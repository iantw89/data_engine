"""Time spent: how long a person worked on a recording (web README "Time spent"; REDESIGN section 9).

**The definition, the one place it is computed.** A person's activity in a recording is every moment the server
recorded them acting there:

* their answers and undos (the statement log: ``evidence`` rows with ``source = 'human'``, by ``author``),
* their skips, not sure, still not sure and notes (the ``asked`` rows they wrote, by ``by``),
* the same two kinds of events of the states a reset replaced (``with_kept``: ``de2.reset`` copies them into the
  recording's ``resets/`` before it puts the pristine state back, so working time survives a reset),
* the page's activity signal (``user_activity`` in ``app.sqlite3``): at most one per tab every 30 s while they press a
  key, click, scroll, move the pointer or a slider on a page of the recording, and only while the tab is visible.

Active time = the sum of the pauses between consecutive moments of that merged list that are shorter than
``config.ACTIVITY_IDLE_S``; a longer pause counts nothing (not capped: dropped). An event alone counts nothing. Events
of two tabs or two devices are one list, so time is never counted twice. Every moment is the server's clock (an answer's
``ts``, a signal's arrival), never the browser's.

**Exact by construction.** Nothing is kept: the time is computed on every read from the stored events (each recording's
state read through its own read-only connection, never the State's lock; on the real data root 5-9 ms per recording,
2026-12-08). An undo is an event of its own and leaves the undone answer's moment in place: both were work.

**The signal** (``POST /api/presence``, ``static/presence.js``): ``{recording, page, ago_ms}``; ``recording`` is the
recording in the page's address (None on the recordings list, the Users page, and the Guide or Help outside a
recording), ``page`` one of ``config.ACTIVITY_PAGES``, ``ago_ms`` how long before sending the last input was (the
signal that ends a window of input is sent at the window's end; at most 60 s is believed). Nothing about what is on the
page is sent or kept. Written only for a signed-in person (the gate answers 401 otherwise), never in ``--dev`` mode
(no person), and never while an admin views the application as another user (``viewing_as``). At most one row per
person and recording every ``config.ACTIVITY_COALESCE_S``: about 120 rows per hour of work, at most 360.

**Past work.** Before the signal existed only answers were recorded: a day of a person in a recording with answers and
no signal says ``page_signal: false`` ("answers only, undercounts").
"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path

from fastapi import Body, FastAPI, Query, Request

from .. import config
from .. import workspace as workspaces
from .errors import AppError

AGO_MAX_S = 60.0  # the most of a signal's ``ago_ms`` believed (the page sends at most 30 s late)


# --------------------------------------------------------------------------- the definition
def counted(times, idle: float = None) -> list[tuple[float, float]]:
    """The counted stretches of a list of moments (epoch seconds, any order, duplicates allowed): runs of moments whose
    consecutive pauses are all shorter than ``idle``. A lone moment is a stretch of length 0."""
    idle = config.ACTIVITY_IDLE_S if idle is None else idle
    out: list[tuple[float, float]] = []
    for t in sorted(times):
        if out and t - out[-1][1] < idle:
            out[-1] = (out[-1][0], t)
        else:
            out.append((t, t))
    return out


def active_seconds(times, idle: float = None) -> float:
    """THE definition: the sum of the pauses shorter than ``idle`` between consecutive moments."""
    return sum(b - a for a, b in counted(times, idle))


def by_day(stretches, tz) -> dict[str, float]:
    """Seconds of each counted stretch per calendar day in ``tz`` (a stretch over midnight is split at it)."""
    days: dict[str, float] = {}
    for a, b in stretches:
        cur = a
        while True:
            d = datetime.fromtimestamp(cur, tz).date()
            midnight = datetime.combine(d + timedelta(days=1), dtime(0), tz).timestamp()
            end = min(b, midnight)
            days[d.isoformat()] = days.get(d.isoformat(), 0.0) + (end - cur)
            if end >= b:
                break
            cur = end
    return days


def zone(name: str | None):
    """The admin's time zone (an IANA name from the page); UTC when it is missing or unknown here."""
    if name:
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo(name), name
        except Exception:  # noqa: BLE001 - an unknown name or no tz database: said in the answer
            pass
    return timezone.utc, "UTC"


# --------------------------------------------------------------------------- the stored events
def answer_events(state_path: Path) -> tuple[list[tuple], list[tuple]]:
    """A recording's person events, read without the State: ``(evidence, asked)``, ``evidence`` as (author, epoch,
    kind, answer) of ``source='human'`` rows, ``asked`` as (by, epoch, answer). A recording whose state cannot be read
    (being rebuilt, no file) has none."""
    if not state_path.is_file():
        return [], []
    try:
        conn = sqlite3.connect(f"{state_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return [], []
    try:
        ev = [(a, _epoch(ts), k, n) for a, ts, k, n in
              conn.execute("SELECT author, ts, kind, answer FROM evidence WHERE source = 'human'")]
        asked = [(b, _epoch(ts), n) for b, ts, n in
                 conn.execute("SELECT by, ts, answer FROM asked WHERE by IS NOT NULL")]
    except sqlite3.Error:  # an empty or older workspace: no such table
        return [], []
    finally:
        conn.close()
    return [e for e in ev if e[1] is not None], [a for a in asked if a[1] is not None]


def with_kept(events: tuple[list, list], root: Path) -> tuple[list, list]:
    """A recording's person events plus those its resets kept (``de2.reset``: a reset replaces the state, so it
    copies the people's events to ``resets/<id>.events.json`` first). A kept answer is numbered ``<reset>:<answer>``
    (answer numbers start again after a reset). The same event in two places is counted once: one that is in the
    state again (a backup put back by hand, or by a reset to that backup), and one that two resets kept (the work was
    put back and reset again). The same event = the same person, moment, kind and answer number."""
    from .. import reset
    ev, asked = list(events[0]), list(events[1])
    seen_ev = {(a, t, k, n) for a, t, k, n in ev}
    seen_asked = {(b, t, n) for b, t, n in asked}
    for kept in reset.kept_events(root):
        tag = kept.get("reset", "")
        rows = [(author, _epoch(ts), kind, answer) for author, ts, kind, answer in kept.get("evidence") or []]
        rows = [r for r in rows if r[1] is not None and r not in seen_ev]
        ev += [(a, t, k, None if n is None else f"{tag}:{n}") for a, t, k, n in rows]
        seen_ev.update(rows)
        rows = [(by, _epoch(ts), answer) for by, ts, answer in kept.get("asked") or []]
        rows = [r for r in rows if r[1] is not None and r not in seen_asked]
        asked += [(b, t, None if n is None else f"{tag}:{n}") for b, t, n in rows]
        seen_asked.update(rows)
    return ev, asked


def _epoch(ts) -> float | None:
    try:
        moment = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


# --------------------------------------------------------------------------- the table
def table(accounts: list[dict], page_rows: list[tuple], recordings: dict[str, tuple[list, list]], tz_name=None,
          idle: float = None) -> dict:
    """The admin's table. ``accounts``: ``Book.accounts()``; ``page_rows``: (user, dataset, page, ts) of
    ``user_activity``; ``recordings``: dataset -> ``answer_events`` of it. One row per person per recording (dataset ''
    = page activity outside a recording)."""
    idle = config.ACTIVITY_IDLE_S if idle is None else idle
    tz, tz_name = zone(tz_name)
    by_name = {a["name"]: a for a in accounts}
    names = set(by_name)
    for ev, _asked in recordings.values():
        names |= {e[0] for e in ev}
    cells: dict[tuple[str, str], dict] = {}

    def cell(name: str, dataset: str) -> dict:
        return cells.setdefault((name, dataset), {"answers": set(), "undos": set(), "set_aside": 0, "answer_t": [],
                                                  "page_t": []})

    for dataset, (ev, asked) in recordings.items():
        for author, t, kind, answer in ev:
            c = cell(author, dataset)
            c["answer_t"].append(t)
            (c["undos"] if kind == "undo" else c["answers"]).add(answer)
        for by, t, answer in asked:
            if by not in names:  # a machine's row (the decide stage's): not a person
                continue
            c = cell(by, dataset)
            c["answer_t"].append(t)
            if answer is None:
                c["set_aside"] += 1
    for name, dataset, _page, t in page_rows:
        cell(name, dataset or "")["page_t"].append(float(t))
    since = min((float(r[3]) for r in page_rows), default=None)
    rows = []
    for (name, dataset), c in cells.items():
        everything = counted(c["answer_t"] + c["page_t"], idle)
        alone = counted(c["answer_t"], idle)
        days_all, days_alone = by_day(everything, tz), by_day(alone, tz)
        signal_days = {datetime.fromtimestamp(t, tz).date().isoformat() for t in c["page_t"]}
        moments = c["answer_t"] + c["page_t"]
        account = by_name.get(name)
        rows.append({
            "user": name, "role": account["role"] if account else None, "dataset": dataset,
            "active_s": round(sum(b - a for a, b in everything), 1),
            "answers_only_s": round(sum(b - a for a, b in alone), 1),
            "first": min(moments), "last": max(moments),
            "answers": len(c["answers"] - {None}), "undos": len(c["undos"] - {None}), "set_aside": c["set_aside"],
            "page_events": len(c["page_t"]),
            "days": [{"day": d, "active_s": round(days_all.get(d, 0.0), 1),
                      "answers_only_s": round(days_alone.get(d, 0.0), 1), "page_signal": d in signal_days}
                     for d in sorted(set(days_all) | signal_days)],
        })
    order = {"labeler": 0, "manager": 1, "admin": 2, None: 3}
    rows.sort(key=lambda r: (order.get(r["role"], 3), r["user"], r["dataset"] == "", r["dataset"]))
    return {"idle_s": idle, "tz": tz_name, "signal_since": since, "rows": rows}


# --------------------------------------------------------------------------- who the signal is about
def viewing_as(request: Request) -> bool:
    """True while an admin views the application as another user. The view-as mode (``Auth.resolve``, main 7cb634b)
    puts the effective user in ``request.state.user``, the session's own in ``request.state.real_user`` and the viewed
    account in ``request.state.view``. Its gate already refuses this POST while viewing (it is not one of
    ``auth.VIEW_ONLY_CALLS``, and must not become one); this is the second, explicit refusal: nothing is counted for the
    viewed user, and the admin's own looking is not their work either."""
    real = getattr(request.state, "real_user", None)
    user = getattr(request.state, "user", None)
    return bool(real and user and real.get("id") != user.get("id")) or bool(getattr(request.state, "view", None))


# --------------------------------------------------------------------------- routes
def install(app: FastAPI, auth, data_root: Path) -> None:
    data_root = Path(data_root)

    @app.post("/api/presence")
    def presence(request: Request, body: dict = Body(...)) -> dict:
        """The page's activity signal (every signed-in role). ``{recorded: false}`` is not an error the page shows."""
        page = body.get("page")
        if page not in config.ACTIVITY_PAGES:
            raise AppError(422, "error.invalid", field="page")
        dataset = body.get("recording") or ""
        if not isinstance(dataset, str):
            raise AppError(422, "error.invalid", field="recording")
        if dataset:
            auth.check(request, dataset, workspaces.datasets(data_root))  # 404 for one the person may not see
        user = request.state.user
        if auth.dev or viewing_as(request) or user is None or not user.get("name"):
            return {"recorded": False}
        try:
            ago = min(max(float(body.get("ago_ms") or 0) / 1000.0, 0.0), AGO_MAX_S)
        except (TypeError, ValueError):
            ago = 0.0
        with auth.book() as book:
            written = book.activity_add(user["name"], dataset, page, time.time() - ago, config.ACTIVITY_COALESCE_S)
        return {"recorded": written}

    @app.get("/api/time-spent")
    def time_spent(request: Request, tz: str | None = Query(None, max_length=64)) -> dict:
        """Admin: the time table (``table``), days and the zone in ``tz`` (the admin's browser's)."""
        user = request.state.user
        if user is None or user["role"] != "admin":
            raise AppError(403, "auth.admin_only")
        with auth.book() as book:
            accounts, page_rows = book.accounts(), book.activity_rows()
        recordings = {d: with_kept(answer_events(ws.db), ws.root)
                      for d in workspaces.datasets(data_root) for ws in [workspaces.Workspace.of(d, data_root)]}
        return table(accounts, page_rows, recordings, tz)

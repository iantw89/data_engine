"""Continuity questions asked at once, from a page, instead of at the next round.

The solve asks "one person all the way?" about a single-camera raw tracklet when reviewers' answers say it holds
two people (``stages/solve.human_unknowns``). Three pages see that earlier and could not ask it until a round ran:

* a person's page (``tasks/review.py``): a crop marked "not this person" whose raw tracklet keeps other
  detections in the person next to it. Taking the crop out says nothing about its neighbours; whether the tracker
  changed person there is the question (owner, 2026-11-25).
* a Build people screen (``tasks/cluster.py``): a crop flagged out of its group (``SCREEN_FLAGS``) whose raw tracklet
  keeps detections in its group's person next to it - the same question as on a person's page (``after_screen``).
* a suspected inconsistency (``tasks/inconsistency.py``) between two groups of tracks, where one raw tracklet has
  detections in both groups: the tracker may have followed two people under one box, and the inconsistency is its
  symptom. The verdict "a tracklet here holds two people" opens the question (owner, 2026-11-25).

Nothing is decided here: the question is an ordinary ``continuity`` task, answered on the strip and applied by
the next round like the solve's own (``tasks/apply._strip``). It carries ``asked_live`` (who opened it, from where),
which keeps it open while no unknown of the solve names it (``stages/tasks.run``); answered, it is done.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REACH = 150        # native frames (about 15 s) of the raw tracklet looked at around what was marked
MIN_LEFT = 5       # detections of the raw tracklet still in the person for a marked crop to raise a question
MIN_APART = 20     # frames: a cut works on 2 s windows (stages/solve.WINDOW); closer crops cannot be separated
CROPS = 10
PRIORITY = 30.0    # above the solve's own continuity questions (20): a person is waiting for it


def _arrays(workspace, index, camera: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(raw tracklet, linked track by the index's solution, native frame) per raw detection row of a camera."""
    cache = index.__dict__.setdefault("_continuity", {})
    if camera not in cache:
        path = Path(workspace.root) / "tracklets" / f"{camera}.npz"
        if not path.is_file():  # no raw tracklets for this camera: no strip can be asked about it
            empty = np.zeros(0, np.int64)
            cache[camera] = (empty, empty, empty)
            return cache[camera]
        with np.load(path) as tracklets:
            raw = tracklets["tracklet"].astype(np.int64)
        with np.load(Path(index.directory) / "solution.npz") as solution:
            linked = solution[f"identity_{camera}"].astype(np.int64) if f"identity_{camera}" in solution.files \
                else np.full(len(raw), -1, np.int64)
        frame = workspace.detections.camera(camera).frame_of_row
        cache[camera] = (raw, linked, np.asarray(frame))
    return cache[camera]


def _pick(rows: np.ndarray, must=()) -> list[int]:
    """At most CROPS rows spread evenly over ``rows`` (time-ordered), with every row of ``must`` among them."""
    rows = [int(row) for row in rows]
    must = [int(row) for row in must if int(row) in rows]
    if len(rows) <= CROPS:
        return rows
    picks = sorted({rows[i] for i in np.linspace(0, len(rows) - 1, CROPS).round().astype(int)})
    for row in must:
        if row not in picks:
            nearest = min((p for p in picks if p not in must), key=lambda p: abs(rows.index(p) - rows.index(row)), default=None)
            if nearest is not None:
                picks[picks.index(nearest)] = row
    return sorted(picks, key=rows.index)


def around_marked(workspace, index, marked: list[str], person_tracks: set[int], *, flag: bool = True,
                 why: str | None = None) -> list[dict]:
    """Strips for crops marked "not this person": per raw tracklet, the stretch around the marked crops, when at
    least MIN_LEFT of its unmarked detections there are still in the person."""
    from ..store import parse_det_key

    by_tracklet: dict[tuple[str, int], list[int]] = {}
    for key in marked:
        camera, _frame, _det = parse_det_key(key)
        raw, _linked, _frame_of = _arrays(workspace, index, camera)
        row = workspace.detections.camera(camera).row_of_key(key)
        if row < len(raw) and raw[row] >= 0:
            by_tracklet.setdefault((camera, int(raw[row])), []).append(int(row))
    found = []
    for (camera, tracklet), rows_marked in by_tracklet.items():
        raw, linked, frame = _arrays(workspace, index, camera)
        lo, hi = int(frame[rows_marked].min()) - REACH, int(frame[rows_marked].max()) + REACH
        rows = np.flatnonzero((raw == tracklet) & (frame >= lo) & (frame <= hi))
        rows = rows[np.argsort(frame[rows], kind="stable")]
        left = [int(r) for r in rows if int(r) not in rows_marked and int(linked[r]) in person_tracks]
        if len(left) < MIN_LEFT:
            continue
        span = rows[(frame[rows] >= min(frame[left + rows_marked])) & (frame[rows] <= max(frame[left + rows_marked]))]
        if int(frame[span[-1]]) - int(frame[span[0]]) < MIN_APART:
            continue
        found.append(_strip(workspace, camera, span, frame, must=rows_marked, flagged=rows_marked if flag else (),
                            left=len(left) if flag else None, why=why or f"you marked {len(rows_marked)} crop(s) of this single-camera track as not the person, "
                                f"but {len(left)} detections of the same track next to them are still in the person. "
                                "Either the track changes person here, or the marked crops are someone else "
                                "for a moment only"))
    return found


def between(workspace, index, first: set[int], second: set[int], limit: int = 3) -> list[dict]:
    """Strips where one raw tracklet has detections in both groups of linked tracks: around each change from one
    group to the other, within REACH. The longest-held first; at most ``limit``."""
    found = []
    for camera in index.cameras:
        raw, linked, frame = _arrays(workspace, index, camera)
        in_first, in_second = np.isin(linked, list(first)), np.isin(linked, list(second))
        shared = np.intersect1d(raw[in_first & (raw >= 0)], raw[in_second & (raw >= 0)])
        for tracklet in shared:
            rows = np.flatnonzero(raw == tracklet)
            rows = rows[np.argsort(frame[rows], kind="stable")]
            side = np.where(in_first[rows], 1, np.where(in_second[rows], 2, 0))
            labelled = np.flatnonzero(side > 0)
            changes = [k for k in range(1, len(labelled)) if side[labelled[k]] != side[labelled[k - 1]]]
            last_at = None
            for k in changes:
                at = int(frame[rows[labelled[k]]])
                if last_at is not None and at - last_at < REACH:
                    continue  # back and forth within one stretch: its first strip shows it
                if len([s for s in found if s.get("tracklet") == (camera, int(tracklet))]) >= 2:
                    break  # a tracklet that changes many times: its first changes say enough
                last_at = at
                window = rows[(frame[rows] >= at - REACH // 2) & (frame[rows] <= at + REACH // 2)]
                if len(window) < 2 or int(frame[window[-1]]) - int(frame[window[0]]) < MIN_APART:
                    continue
                held = int(min((side[labelled] == 1).sum(), (side[labelled] == 2).sum()))
                found.append({**_strip(workspace, camera, window, frame, must=[int(rows[labelled[k]]), int(rows[labelled[k - 1]])],
                                       why="one single-camera track has detections in both people of this suspected "
                                           "inconsistency: the tracker may have followed two people under one box"),
                              "held": held, "tracklet": (camera, int(tracklet))})
    found.sort(key=lambda strip: -strip["held"])
    seen, out = set(), []
    for strip in found:
        if strip["subject"] not in seen:
            seen.add(strip["subject"])
            out.append(strip)
    return out[:limit]


def through(workspace, index, track: int, at_by_camera: dict[str, int], limit: int = 3) -> list[dict]:
    """Strips of the raw tracklets that run through a moment inside one linked track (``at_by_camera``: that
    moment as a native frame of each camera): each with detections of the track within REACH // 2 before and after
    it. The most detections first."""
    found = []
    for camera, at in at_by_camera.items():
        raw, linked, frame = _arrays(workspace, index, camera)
        if not len(raw):
            continue
        near = (linked == track) & (raw >= 0) & (np.abs(frame - at) <= REACH // 2)
        for tracklet in np.unique(raw[near]):
            rows = np.flatnonzero(near & (raw == tracklet))
            rows = rows[np.argsort(frame[rows], kind="stable")]
            if not len(rows) or frame[rows[0]] >= at or frame[rows[-1]] < at or int(frame[rows[-1]] - frame[rows[0]]) < MIN_APART:
                continue  # it has to be there before and after the change
            found.append({**_strip(workspace, camera, rows, frame,
                                   why="the crops of this track look like two people before and after this moment, and "
                                       "this single-camera track runs through it: the tracker may have followed two people "
                                       "under one box"), "held": int(len(rows))})
    found.sort(key=lambda strip: -strip["held"])
    return found[:limit]


def _strip(workspace, camera: str, span: np.ndarray, frame: np.ndarray, *, must=(), flagged=(), left: int | None = None,
           why: str = "") -> dict:
    detections = workspace.detections.camera(camera)
    picks = _pick(span, must)
    keys = [detections.key(int(row)) for row in picks]
    flagged_keys = [detections.key(int(row)) for row in flagged if row in picks]
    return {"camera": camera, "keys": keys, "flagged_keys": flagged_keys, "detections": int(len(span)),
            "left_in_track": left, "span_frames": [int(frame[span[0]]), int(frame[span[-1]])],
            "t": int((int(frame[span[0]]) + int(frame[span[-1]])) // 2), "why": why,
            "subject": f"tracklet_purity:{keys[0]}|{keys[-1]}"}


def open_task(workspace, strip: dict, *, user: str, origin: dict) -> int:
    """The continuity task for ``strip``: created, or the open one with the same crops. Returns its id."""
    from ..stages.tasks import base_payload, panel, text_key, time_text

    db = workspace.db
    context = type("Context", (), {"workspace": workspace})()
    seconds, clock = time_text(context, strip["t"])
    facts = {"detections in between": strip["detections"]}
    if strip.get("left_in_track") is not None:
        facts["detections still in the track"] = strip["left_in_track"]
    payload = base_payload("continuity", f"Where does this track change person? {strip['camera']} at {clock}",
                           strip["why"], facts, seconds)
    payload["title_key"] = text_key("task.purity.title", camera=strip["camera"], clock=clock)
    payload["evidence_keys"] = {"detections in between": "task.ev.between", "detections still in the track": "task.ev.leftInTrack"}
    flagged = set(strip.get("flagged_keys") or [])
    payload["panels"] = [panel(context, key, label=f"{n + 1} flagged" if key in flagged else str(n + 1))
                         for n, key in enumerate(strip["keys"])]
    payload["reference_keys"] = strip["keys"]
    payload["asked_live"] = {**origin, "by": user}
    task_id = db.add_task("continuity", strip["subject"], payload, priority=PRIORITY, round_number=db.current_round())
    if task_id is None:  # the same question is open (or answered and waiting): that one
        rows = db.query("SELECT id FROM tasks WHERE type = 'continuity' AND subject = ? AND status IN ('open', 'answered') "
                        "ORDER BY id DESC LIMIT 1", (strip["subject"],))
        task_id = int(rows[0]["id"])
    else:
        db.log(f"continuity question {task_id} opened by {user} from {origin.get('from')}", stage="tasks")
    return task_id


def asked_for(db, item_id: str) -> list[int]:
    """Continuity tasks opened from a suspected inconsistency that are not answered and applied yet."""
    return [task["id"] for status in ("open", "answered") for task in db.tasks(status=status, task_type="continuity")
            if (task["payload"].get("asked_live") or {}).get("item") == item_id]


# every flag on a Build people screen that takes a crop out of its group: "mixed" (two people in one pose) and
# "unsure" are where the tracker is most likely to change person too (owner, 2026-11-25); a bad pose alone says
# nothing about who it is
SCREEN_FLAGS = ("other_person", "not_person", "mixed", "unsure")


def after_screen(workspace, index, task: dict, *, user: str) -> list[int]:
    """Strips for the crops flagged "someone else", "not a person", "mixed" or "unsure" on an answered Build people screen
    (``tasks/cluster.py``), opened now, with ``asked_live`` naming the screen. Per group of the screen (the person so
    far, each candidate) the person is that group's linked tracks: a flagged crop whose single-camera track keeps
    detections in them asks whether the track changes person there (``around_marked``). Open questions this screen
    opened before and does not ask now (an answer changed) are withdrawn. A screen of another index than ``index``
    asks nothing: its tracks are not this index's."""
    from .cluster import shown_groups

    payload, answer = task["payload"], task.get("answer") or {}
    if int((payload.get("cluster") or {}).get("round", -1)) != int(index.round):
        return []
    images = (answer.get("images") or {}) if task["status"] == "answered" else {}
    tracks_of = {str((payload.get("reference") or {}).get("id", "A")): (payload.get("reference") or {}).get("tracks") or []}
    tracks_of.update({str(c["id"]): c.get("tracks") or [] for c in payload.get("candidates") or []})
    asked = []
    for gid, part in shown_groups(payload).items():
        marked = [key for key in part["judged"] + part["more"]
                  if (images.get(key) or {}).get("exclude") in SCREEN_FLAGS]
        if not marked or not tracks_of.get(gid):
            continue
        for strip in around_marked(workspace, index, marked, {int(t) for t in tracks_of[gid]}):
            tid = open_task(workspace, strip, user=user, origin={"from": "cluster", "screen": int(task["id"])})
            if tid not in asked:
                asked.append(tid)
    withdraw_screen(workspace, int(task["id"]), keep=asked)
    return asked


def withdraw_screen(workspace, screen_id: int, keep=()) -> int:
    """Withdraw the open continuity questions a Build people screen opened (it was reopened or answered again)."""
    withdrawn = 0
    for opened in workspace.db.tasks(status="open", task_type="continuity"):
        if (opened["payload"].get("asked_live") or {}).get("screen") == screen_id and opened["id"] not in keep:
            workspace.db.set_task_status(opened["id"], "superseded")
            withdrawn += 1
    return withdrawn

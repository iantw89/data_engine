"""Person review: one page per person as built so far - every track joined into it, in time order, with crops.

Anybody who may see a dataset may look (the labeler at their own work, the validator at the final check, the
admin). Whoever may also work on it can say two things there, and both are recorded as a later human answer, never
by editing an earlier one:

* **this track is not this person** - the track is taken out, the others stay together. Recorded when the engine
  next runs as ``different`` (the person's crops shown, the track's crops shown); the joins that had put the track
  into the person are superseded by it, and what such a join said about the *other* tracks is recorded again
  (``carried_from``), so nothing else a person said is lost. Where the rest of the person hung together only
  through the removed track, they are kept together by the reviewer's word (``same``, marked ``kept_by_review``):
  the page showed them as one person and the reviewer took out one track only.
* **this crop is not this person** - recorded like the image flag "someone else": ``different`` (the crop, the
  other crops of its track that were shown).

A crop or track left alone on the page says nothing (owner, 2026-11-22: the absence of a rejection is not an
approval).

Until a round has applied them, the marks are answered tasks of type ``person_review``; ``tasks/cluster.state_of``
reads them (``marks``), so the people chart and the next Build people screens follow at once. After a round a built
person is one track of the new solution, and the page shows that track's crops.
"""
from __future__ import annotations

import time

import numpy as np

from ..config import RECIPE
from ..solve.cluster_index import ClusterIndex

TASK_TYPE, UI = "person_review", "person_review"
CROPS_PER_TRACK, CROPS_ALONE = 4, 24  # crops shown of a track among several / of a person that is one track


class ReviewError(ValueError):
    """A mark that cannot be taken; the message is fit to show."""


def _pending(db) -> list[dict]:
    return sorted(db.tasks(status="answered", task_type=TASK_TYPE), key=lambda task: task["id"])


def marks(workspace, index: ClusterIndex) -> tuple[list[tuple[int, int]], list[tuple[int, int]], set[str]]:
    """What the reviews no round has applied yet say, as track positions of ``index``:
    (pairs kept apart, pairs kept together, keys of crops marked)."""
    apart: list[tuple[int, int]] = []
    together: list[tuple[int, int]] = []
    crops: set[str] = set()
    for task in _pending(workspace.db):
        info = task["payload"]
        rest = index.tracks_of_keys(workspace, (info.get("person") or {}).get("all") or [])
        for item in info.get("removed") or []:
            for x in index.tracks_of_keys(workspace, item.get("all") or []):
                apart += [(r, x) for r in rest if r != x]
        for a, b in info.get("keep") or []:
            first, second = index.tracks_of_keys(workspace, a), index.tracks_of_keys(workspace, b)
            if first and second:
                together.append((first[0], second[0]))
        crops.update(key for item in info.get("crops") or [] for key in [item["key"]])
    # verdicts on suspected inconsistencies that no round has applied yet (tasks/inconsistency.py): an answer
    # "same" that was taken back keeps the two apart at once, a crop called someone else is not shown again
    from . import inconsistency
    more_apart, more_crops = inconsistency.pending_marks(workspace, index)
    apart += more_apart
    crops |= more_crops
    return apart, together, crops


def _spread(index: ClusterIndex, crops: np.ndarray, count: int) -> list[int]:
    from .cluster import _pick

    return _pick(index, crops, count)


def person(workspace, index: ClusterIndex, state, linked_track: int) -> dict | None:
    """The person that the track ``linked_track`` belongs to: its tracks in time order with crops to look at."""
    from ..stages.tasks import panel
    from .cluster import HZ

    position = index.position().get(int(linked_track))
    if position is None:
        return None
    members = sorted(state.members(position), key=lambda k: (int(index.first[k]), int(index.track[k])))
    context = type("Context", (), {"workspace": workspace})()
    count = CROPS_ALONE if len(members) == 1 else CROPS_PER_TRACK
    tracks = []
    for k in members:
        crops = np.array([c for c in index.crops_of(k) if index.crop_key[int(c)] not in state.avoid], np.int64)
        shown = _spread(index, crops if len(crops) else index.crops_of(k), count)
        tracks.append({"track": int(index.track[k]), "first_s": round(int(index.first[k]) / HZ, 1),
                       "last_s": round((int(index.last[k]) + 1) / HZ, 1), "detections": int(index.detections[k]),
                       "clear_views": int(index.head[k]),
                       "panels": [panel(context, index.crop_key[c], label="") for c in shown],
                       "keys": [index.crop_key[c] for c in shown]})
    root = state.find(position)
    from . import done as done_module

    checked = done_module.assess(workspace, index)
    person_checked = checked["people"].get(checked["by_track"].get(position))
    return {"track": min(item["track"] for item in tracks), "tracks": tracks, "built": root in state.finished,
            # the four checks of tasks/done.py, with what is still open under each and the estimates
            "done": done_module.of_person(person_checked, index) if person_checked is not None else None,
            "done_summary": {name: checked["summary"].get(name) for name in ("calibration", "min_chance", "gap_s")},
            "clear_views": int(index.head[members].sum()), "detections": int(index.detections[members].sum()),
            "round": int(index.round),
            "marks": [{"task": task["id"], "by": task["answered_by"], "time": task["answered"],
                       "removed": [item["track"] for item in task["payload"].get("removed") or []],
                       "crops": len(task["payload"].get("crops") or [])}
                      for task in _pending(workspace.db)]}


def record(workspace, index: ClusterIndex, user: str, linked_track: int, remove_tracks=(), crops=(), shown=None) -> dict:
    """Take the marks of one visit to a person's page: tracks that are not this person, crops that are not this
    person. ``shown``: {track linked track: [keys of the crops the page showed of it]} - what the reviewer looked at;
    a verdict binds those crops and nothing else."""
    from .cluster import state_of

    db = workspace.db
    state = state_of(workspace, index)
    where = index.position()
    position = where.get(int(linked_track))
    if position is None:
        raise ReviewError("this person is not in the latest solution any more; open the page again")
    members = state.members(position)
    linked_track_of = {k: int(index.track[k]) for k in members}
    removing = sorted({where[int(t)] for t in remove_tracks if int(t) in where})
    if any(k not in members for k in removing) or len(removing) != len(set(int(t) for t in remove_tracks)):
        raise ReviewError("a track marked is not part of this person (the page is out of date: open it again)")
    if removing and len(removing) >= len(members):
        raise ReviewError("at least one track has to stay: take out the ones that are not this person")
    shown = {int(track): [str(key) for key in keys] for track, keys in (shown or {}).items()}
    all_keys = {k: [index.crop_key[int(c)] for c in index.crops_of(k)] for k in members}
    for k in members:  # what the page showed must be crops of that track
        if any(key not in all_keys[k] for key in shown.get(linked_track_of[k], [])):
            raise ReviewError("the page is out of date: open it again")
    looked = {k: shown.get(linked_track_of[k]) or [] for k in members}
    rest = [k for k in members if k not in removing]
    key_track = {key: k for k in members for key in all_keys[k]}
    marked = []
    for key in dict.fromkeys(str(key) for key in crops):
        k = key_track.get(key)
        if k is None or key not in looked[k]:
            raise ReviewError("a crop marked was not on the page")
        if k in removing:
            continue  # its whole track is taken out
        others = [other for other in looked[k] if other != key and other not in crops]
        if not others:
            raise ReviewError(f"every crop shown of track {linked_track_of[k]} is marked: take the track out instead")
        marked.append({"key": key, "track": linked_track_of[k], "others": others})
    if not removing and not marked:
        raise ReviewError("nothing is marked")
    person_shown = [key for k in rest for key in looked[k] if key not in crops]
    if removing and not person_shown:
        raise ReviewError("no crop of the tracks that stay was on the page")
    removed = []
    for k in removing:
        if not looked[k]:
            raise ReviewError(f"no crop of track {linked_track_of[k]} was on the page")
        removed.append({"track": linked_track_of[k], "keys": looked[k], "all": all_keys[k]})
    # Do the tracks that stay still hang together without the removed ones? Where they do not, the reviewer's word
    # keeps them together: the page showed them as one person and only the marked tracks were taken out.
    keep = []
    if removing:
        trial = state_of(workspace, index, extra_different=[(r, x) for x in removing for r in rest])
        parts: dict[int, list[int]] = {}
        for k in rest:
            parts.setdefault(trial.find(k), []).append(k)
        groups = sorted(parts.values(), key=lambda part: (-int(index.head[part].sum()), linked_track_of[part[0]]))
        for other in groups[1:]:
            a, b = groups[0][0], other[0]
            keep.append([looked[a] or all_keys[a][:CROPS_PER_TRACK], looked[b] or all_keys[b][:CROPS_PER_TRACK]])
    payload = {
        "ui": UI, "title": f"Person review: track {min(linked_track_of.values())}",
        "question": "Which tracks or crops on this person's page are not this person?",
        "round": int(index.round),
        "person": {"tracks": [linked_track_of[k] for k in rest], "keys": person_shown, "all": [key for k in rest for key in all_keys[k]]},
        "removed": removed, "keep": keep, "crops": marked,
    }
    stamp = int(time.time() * 1000)
    task_id = db.add_task(TASK_TYPE, f"person_review:{all_keys[position][0]}:{stamp}", payload, priority=0.0,
                          round_number=db.current_round())
    if task_id is None:
        raise ReviewError("the same marks were just taken")
    db.answer_task(task_id, {"removed": [item["track"] for item in removed], "crops": [item["key"] for item in marked]}, user)
    db.log(f"person review by {user}: track {min(linked_track_of.values())}: {len(removed)} tracks taken out, {len(marked)} crops marked",
           stage="tasks")
    return db.task(task_id)


def undo(workspace, task_id: int, user: str, admin: bool) -> bool:
    """Take a review back before a round has applied it (one's own; the admin: anybody's)."""
    task = workspace.db.task(task_id)
    if task is None or task["type"] != TASK_TYPE or task["status"] != "answered":
        return False
    if not admin and task["answered_by"] != user:
        raise ReviewError("this review is somebody else's")
    workspace.db.set_task_status(task_id, "superseded")
    # a continuity question these marks opened (tasks/continuity.py) goes with them while nobody has answered it
    for opened in workspace.db.tasks(status="open", task_type="continuity"):
        if (opened["payload"].get("asked_live") or {}).get("review") == int(task_id):
            workspace.db.set_task_status(opened["id"], "superseded")
    workspace.db.log(f"person review {task_id} taken back by {user}", stage="tasks")
    return True


def apply(workspace, task: dict, round_number: int, add) -> tuple[int, bool]:
    """Turn a review into constraints (``tasks/apply.py`` calls it; ``add`` is its ``_add``)."""
    info = task["payload"]
    person = info.get("person") or {}
    created = 0
    for item in info.get("removed") or []:
        track_all = set(item.get("all") or [])
        new = add(workspace, "different", person.get("keys") or [], item["keys"], task, round_number,
                  review="not_this_person", track=item["track"])
        created += 1
        # the joins that put the track into the person are taken back by this answer; what such a join said about
        # other tracks is said again
        for row in workspace.db.constraints("same"):
            if row.get("source") != "human" or not row.get("a") or not row.get("b"):
                continue
            a, b = list(row["a"]), list(row["b"])
            in_a, in_b = [key for key in a if key in track_all], [key for key in b if key in track_all]
            if not (in_a or in_b) or (len(in_a) == len(a) and len(in_b) == len(b)):
                continue  # not about this track, or inside it
            workspace.db.supersede_constraint(row["id"], new)
            left_a, left_b = [key for key in a if key not in track_all], [key for key in b if key not in track_all]
            if left_a and left_b:
                add(workspace, "same", left_a, left_b, task, round_number, carried_from=row["id"])
                created += 1
    for a, b in info.get("keep") or []:
        add(workspace, "same", a, b, task, round_number, kept_by_review=True)
        created += 1
    for item in info.get("crops") or []:
        add(workspace, "different", [item["key"]], item["others"], task, round_number, image_flag="other_person",
            review="not_this_person")
        created += 1
    return created, True


def settings() -> dict:
    return RECIPE["cluster"]

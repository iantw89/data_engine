"""Step 1: one row per answered felix task, with the context of the question and what the reviewer said.

    .venv\\Scripts\\python.exe experiments\\answer_generalisation\\build_table.py

Reads the felix workspace read-only (database through a scratch copy). Writes ``<scratch>/tasks.json``:

  id, type, basis (round whose solution the question showed), answered (unix), seconds (since the previous
  answer; None after a pause of more than 5 minutes), t (recording seconds), outcome (per type, see ``outcome``),
  groups {gid: {keys, cameras, identity_basis (identity of each image in the basis solution), identity_last (in
  round 19), pos (median 3D root of the images in round 19's tracks, or None), crowd (largest share of an image's
  box covered by another person's box), verdict}}, flags {key: flag}, evidence (the numbers the question showed),
  strip {keys, switches, who} for continuity questions.

The context features used later (``clusters.py``, ``replay.py``) all come from this table.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from common import FELIX, SCRATCH, Felix, answered_tasks, database, group_keys, image_flags, parse_key, verdicts

LAST = 19


def positions(felix: Felix):
    """(camera, row) -> index into round 19's 3D tracks; and the root positions."""
    with np.load(FELIX / "rounds" / f"r{LAST:03d}" / "tracks3d.npz") as z:
        rows, root, t, identity = z["rows"], z["root"], z["t"], z["identity"]
        cameras = [str(c) for c in z["cameras"]]
    lookup = {}
    for j, camera in enumerate(cameras):
        index = np.full(len(felix.t[camera]), -1, np.int32)
        used = rows[:, j] >= 0
        index[rows[used, j]] = np.flatnonzero(used)
        lookup[camera] = index
    return lookup, root, t, identity


def outcome(task: dict) -> str:
    answer, payload, kind = task["answer"], task["payload"], task["type"]
    said = dict(verdicts(task))
    if kind == "swap_check":
        stay = [c["id"] for c in payload["candidates"] if c.get("continuation")]
        other = [c["id"] for c in payload["candidates"] if not c.get("continuation")]
        s = any(said.get(g) == "same" for g in stay)
        o = any(said.get(g) == "same" for g in other)
        if "unsure" in said.values():
            return "unsure"
        return "both" if s and o else "stay" if s else "swap" if o else "neither"
    if kind in ("reidentify", "cross_view_match"):
        if "same" in said.values():
            order = [c["id"] for c in payload["candidates"]]
            first = min(order.index(g) for g, v in said.items() if v == "same" and g in order)
            return f"same:{first + 1}"
        if "unsure" in said.values():
            return "unsure"
        return "none" if said else "flags_only"
    if kind == "pose_ownership":
        return {"same": "duplicate", "different": "two_people"}.get(next(iter(said.values()), ""), "unsure")
    if kind == "detection_triage":
        return str(answer.get("verdict") or "flags_only")
    if kind == "continuity":
        return f"break:{len(answer.get('switches') or [])}" if answer.get("verdict") == "break" else str(answer.get("verdict"))
    return str(answer.get("choice"))


def main() -> None:
    felix = Felix()
    lookup, root, _, _ = positions(felix)
    tasks = answered_tasks(database())
    table = []
    for task in tasks:
        payload = task["payload"]
        row = {"id": task["id"], "type": task["type"], "status": task["status"], "basis": task["basis"],
               "created_round": task["round"], "answered": task["answered"], "seconds": task["seconds"],
               "t": payload.get("time_seconds"), "outcome": outcome(task), "flags": image_flags(task),
               "evidence": payload.get("evidence"), "subject": task["subject"], "groups": {}}
        said = dict(verdicts(task))

        def describe(keys: list[str]) -> dict:
            place = []
            for key in keys:
                found = felix.row(key)
                if found is not None and lookup[found[0]][found[1]] >= 0:
                    place.append(root[lookup[found[0]][found[1]]])
            place = [p for p in place if np.isfinite(p).all()]
            crowd = [felix.crowding(key)[0] for key in keys]
            boxes = [felix.box(key) for key in keys]
            return {"keys": keys, "cameras": sorted({parse_key(k)[0] for k in keys}),
                    "identity_basis": [felix.identity(k, task["basis"]) for k in keys],
                    "identity_last": [felix.identity(k, LAST) for k in keys],
                    "sync": [felix.sync(k) for k in keys],
                    "tracklet": [int(felix.tracklet[f[0]][f[1]]) if (f := felix.row(k)) else -1 for k in keys],
                    "pos": [round(float(v), 3) for v in np.median(place, axis=0)] if place else None,
                    "crowd": [round(c, 3) for c in crowd],
                    "centre": [[round(float((b[0] + b[2]) / 2), 1), round(float((b[1] + b[3]) / 2), 1)] if b is not None else None
                               for b in boxes]}

        if payload.get("ui") == "reference_candidates":
            for gid, keys in group_keys(task).items():
                row["groups"][gid] = {**describe(keys), "verdict": said.get(gid)}
            for candidate in payload.get("candidates", []):
                extra = {k: candidate[k] for k in ("track", "continuation", "ranking") if k in candidate}
                row["groups"][candidate["id"]].update(extra)
            other = payload.get("other_before") or payload.get("comparison")
            row["other_before"] = task["answer"].get("other_before")
        elif payload.get("ui") == "strip":
            keys = [key for panel in payload.get("panels", []) for key in panel.get("highlight", [])][:len(payload.get("panels", []))]
            row["groups"]["A"] = {**describe(keys), "verdict": None}
            row["strip"] = {k: task["answer"].get(k) for k in ("switches", "who", "unclear", "not_person", "mixed")}
        table.append(row)
    (SCRATCH / "tasks.json").write_text(json.dumps(table), encoding="utf-8")
    # the candidates' captions (the evidence a question showed in words), read by clusters.py and analysis.py
    captions = {task["id"]: [c.get("caption", "") for c in task["payload"].get("candidates", [])] for task in tasks}
    (SCRATCH / "captions.json").write_text(json.dumps(captions), encoding="utf-8")
    print(len(table), "answered tasks")
    for kind, count in sorted(Counter((r["type"], r["outcome"]) for r in table).items()):
        print(kind, count)


if __name__ == "__main__":
    main()

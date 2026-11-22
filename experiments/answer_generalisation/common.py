"""Shared helpers of the answer-generalisation study (read-only on the workspaces).

Not a script. Everything is written under ``C:\\data_engine_data\\_scratch\\answer_generalisation`` (``SCRATCH``).

* ``database()``            a scratch copy of the felix engine database (read-only connection + ``.backup()``),
                            opened read-only. The workspace database itself is never opened for writing.
* ``Felix``                 detection keys -> row, box, sync time, 2D tracklet, and the identity / component a
                            detection had in the solution of a given round (``rounds/rNNN/solution.npz``).
* ``answered_tasks()``      every task with an answer, in the order the reviewer answered, with the seconds since
                            the previous answer (the only record of how long an answer took).
* ``verdicts(task)``        the task's answer as a list of judged pairs of image groups.
* ``wilson(k, n)``          95% Wilson interval.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

SCRATCH = Path(r"C:\data_engine_data\_scratch\answer_generalisation")
FELIX = Path(r"C:\data_engine_data\felix_20251223173052_20251223183103")
GOLDEN = Path(r"C:\data_engine_data\golden_20250505071549_20250505080000@first600s")
EXHAUSTIVE_FLAGS_FROM = 1795241460.0  # 2026-11-19 22:11 local (-08:00): image flags before it undercount
PAUSE_S = 300.0  # a gap between two answers longer than this is a break, not working time


def database(path: Path = FELIX, name: str = "felix") -> sqlite3.Connection:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    target = SCRATCH / f"{name}.sqlite3"
    if not target.is_file():
        source = sqlite3.connect(f"file:{path / 'engine.sqlite3'}?mode=ro", uri=True)
        copy = sqlite3.connect(str(target))
        source.backup(copy)
        copy.close(), source.close()
    connection = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rule_of_three(n: int, confidence: float = 0.95) -> float:
    """Upper bound of the error rate after ``n`` checks without an error."""
    return 1.0 - (1.0 - confidence) ** (1.0 / n) if n else 1.0


def parse_key(key: str) -> tuple[str, int, int]:
    camera, frame, index = key.rsplit("/", 2)
    return camera, int(frame), int(index)


class Felix:
    """Read-only arrays of the felix workspace needed to describe the context of a task."""

    def __init__(self, root: Path = FELIX):
        self.root = root
        from data_engine.workspace import Workspace

        self.ws = Workspace(root.name)
        with np.load(root / "evidence" / "autofit" / "labels.npz") as z:
            self.cameras = [str(c) for c in z["cameras"]]
            self.t = {c: z[f"t_{c}"].astype(np.int32) for c in self.cameras}  # sync index per raw row
        self.det = {c: self.ws.detections.camera(c) for c in self.cameras}
        self.tracklet, self.kept = {}, {}
        for c in self.cameras:
            with np.load(root / "tracklets" / f"{c}.npz") as z:
                self.tracklet[c], self.kept[c] = z["tracklet"], z["kept"]

    def row(self, key: str) -> tuple[str, int] | None:
        camera, frame, index = parse_key(key)
        try:
            return camera, self.det[camera].row(frame, index)
        except (KeyError, IndexError):
            return None

    @lru_cache(maxsize=8)
    def solution(self, round_number: int) -> dict:
        with np.load(self.root / "rounds" / f"r{round_number:03d}" / "solution.npz") as z:
            return {name: z[name] for name in z.files}

    def identity(self, key: str, round_number: int) -> int:
        found = self.row(key)
        if found is None:
            return -1
        camera, row = found
        values = self.solution(round_number)[f"identity_{camera}"]
        return int(values[row]) if row < len(values) else -1

    def component(self, key: str, round_number: int) -> int:
        found = self.row(key)
        if found is None:
            return -1
        camera, row = found
        values = self.solution(round_number)[f"component_{camera}"]
        return int(values[row]) if row < len(values) else -1

    def box(self, key: str) -> np.ndarray | None:
        found = self.row(key)
        return None if found is None else self.det[found[0]].boxes[found[1], :4]

    def sync(self, key: str) -> int:
        found = self.row(key)
        return -1 if found is None else int(self.t[found[0]][found[1]])

    def crowding(self, key: str) -> tuple[float, int]:
        """(largest share of this box covered by another kept box of the same frame, number of other kept boxes
        that cover at least 10% of it)."""
        found = self.row(key)
        if found is None:
            return float("nan"), 0
        camera, row = found
        _, frame, _ = parse_key(key)
        rows = self.det[camera].rows(frame)
        boxes = self.det[camera].boxes[rows, :4]
        kept = self.kept[camera][rows].copy()
        own = row - rows.start
        kept[own] = False
        box = boxes[own]
        area = max(1e-6, float((box[2] - box[0]) * (box[3] - box[1])))
        if not kept.any():
            return 0.0, 0
        others = boxes[kept]
        w = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
        h = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
        share = w * h / area
        return float(share.max()), int((share >= 0.1).sum())


SOLUTION_ROUNDS = (17, 18, 19)


def answered_tasks(connection: sqlite3.Connection) -> list[dict]:
    """Tasks with an answer, ordered by the time of the answer. ``seconds``: time since the previous answer,
    None after a pause or for the first answer. ``basis``: the round whose solution the question showed (the last
    round finished before the answer, among the rounds that kept a solution)."""
    finished = {r["round"]: r["finished"] for r in connection.execute("select round, finished from rounds") if r["finished"]}
    rows = connection.execute("select * from tasks where answer is not null and answered is not null order by answered").fetchall()
    out, previous = [], None
    for r in rows:
        task = dict(r)
        task["payload"], task["answer"] = json.loads(task["payload"]), json.loads(task["answer"])
        gap = None if previous is None else task["answered"] - previous
        task["seconds"] = gap if gap is not None and gap <= PAUSE_S else None
        previous = task["answered"]
        basis = max((n for n in SOLUTION_ROUNDS if finished.get(n, 1e18) <= task["answered"]), default=None)
        task["basis"] = basis if basis is not None else SOLUTION_ROUNDS[0]
        out.append(task)
    return out


def group_keys(task: dict) -> dict[str, list[str]]:
    """Image groups of a group task: ``A`` (reference) and one per candidate id."""
    payload = task["payload"]
    groups = {"A": list(payload.get("reference_keys") or [])}
    if not groups["A"]:
        groups["A"] = [key for panel in (payload.get("reference") or {}).get("panels", []) for key in panel.get("highlight", [])]
    for candidate in payload.get("candidates", []):
        groups[candidate["id"]] = list(candidate.get("keys") or
                                       [key for panel in candidate.get("panels", []) for key in panel.get("highlight", [])])
    return groups


def image_flags(task: dict) -> dict[str, str]:
    """key -> 'other_person' | 'mixed' | 'not_person' | 'unsure' | 'bad_pose' for the images flagged in an answer."""
    out = {}
    for key, flags in (task["answer"].get("images") or {}).items():
        if not isinstance(flags, dict):
            continue
        if flags.get("exclude"):
            out[key] = flags["exclude"]
        elif flags.get("bad_pose"):
            out[key] = "bad_pose"
    return out


def verdicts(task: dict) -> list[tuple[str, str]]:
    """(candidate id, verdict) for the candidates of a group task that got a verdict."""
    return [(str(k), str(v)) for k, v in (task["answer"].get("candidates") or {}).items() if v]

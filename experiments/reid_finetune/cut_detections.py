"""Detections cut by the image border: how many are trained on, and can their labels and poses be trusted?

    python experiments/reid_finetune/cut_detections.py golden
    python experiments/reid_finetune/cut_detections.py felix

A box that touches the image border shows a part of a person; the pose model may fit a whole skeleton into it.
``reid_finetune.sample`` lets such detections into the training sample when they pass the rest of the gate
(joints found, little overlap, tall enough). This script counts them and asks two questions:

golden  is the engine's identity of a border-cut detection right as often as that of an uncut one? (reference:
        the identity's person by majority against the detection's own reference person)
felix   are the detections a reviewer flagged "bad pose" border-cut more often than others, and do they pass the
        training gate?

Read-only on the workspaces (the felix database through a copy).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.evaluation import load_reference  # noqa: E402
from data_engine.reid_finetune import sample  # noqa: E402
from data_engine.solve import link_ranking  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402

STORE = Path("C:/Users/iantw/git/data_management/data/labels")
GATE = RECIPE["reid_finetune"]["gate"]


def quality_of(scene, camera, rows, sizes):
    q = link_ranking.view_quality(camera, rows, sizes[camera.index], scene.joint_peak, 4.0)
    width, height = sizes[camera.index]
    boxes = camera.detections.boxes[rows, :4]
    sides = (boxes[:, 0] <= 4).astype(int) + (boxes[:, 1] <= 4) + (boxes[:, 2] >= width - 4) + (boxes[:, 3] >= height - 4)
    aspect = (boxes[:, 3] - boxes[:, 1]) / np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
    gate = (q["joints"] >= GATE["min_joints"]) & (q["overlap"] <= GATE["max_overlap"]) & (q["height"] >= GATE["min_height_px"])
    return q, sides, aspect, gate


def share(a, b) -> str:
    return f"{int(a)} of {int(b)} ({100 * a / max(b, 1):.1f}%)"


def golden() -> None:
    ws, scene = common.open_workspace("golden")
    sizes = sample.image_sizes(scene)
    reference = load_reference(scene, STORE, common.WORKSPACES["golden"].split("@")[0])
    with np.load(ws.latest_round_file("solution.npz")) as solution:
        identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
    votes: dict[int, Counter] = {}
    for camera in scene.cameras:
        use = (identity_of[camera.index] >= 0) & (reference.person[camera.index] >= 0)
        for a, b in zip(identity_of[camera.index][use], reference.person[camera.index][use]):
            votes.setdefault(int(a), Counter())[int(b)] += 1
    person_of = {identity: count.most_common(1)[0][0] for identity, count in votes.items()}
    rows_out = []
    for camera in scene.cameras:
        rows = np.flatnonzero((identity_of[camera.index] >= 0) & (reference.person[camera.index] >= 0) & camera.kept & (camera.t >= 0))
        q, sides, aspect, gate = quality_of(scene, camera, rows, sizes)
        right = np.array([person_of[int(i)] for i in identity_of[camera.index][rows]]) == reference.person[camera.index][rows]
        rows_out.append(np.stack([q["cut"], gate, right, sides, q["joints"]], axis=1))
    data = np.concatenate(rows_out)
    cut, gate, right, sides, joints = (data[:, i] for i in range(5))
    cut, gate, right = cut.astype(bool), gate.astype(bool), right.astype(bool)
    print(f"golden: {len(data)} detections with an engine identity and a reference person")
    print("| detections | count | identity right |")
    print("|---|---|---|")
    for name, use in (("not cut, pass the training gate", ~cut & gate), ("cut by the border, pass the training gate", cut & gate),
                      ("... cut on one side", cut & gate & (sides == 1)), ("... cut on two or more sides", cut & gate & (sides >= 2)),
                      ("not cut, fail the gate", ~cut & ~gate), ("cut, fail the gate", cut & ~gate)):
        print(f"| {name} | {int(use.sum())} | {share(right[use].sum(), use.sum())} |")
    print(f"share of the gate-passing detections that are cut: {share((cut & gate).sum(), gate.sum())}")


def felix() -> None:
    ws, scene = common.open_workspace("felix")
    sizes = sample.image_sizes(scene)
    by_name = {camera.camera: camera for camera in scene.cameras}
    db = sqlite3.connect(str(common.database_copy(ws, "felix_cut")))
    flagged: dict[int, set] = {camera.index: set() for camera in scene.cameras}
    for (a,) in db.execute("select a from constraints where source='human' and kind='bad_pose' and active=1"):
        for key in json.loads(a):
            try:
                camera, frame, det = parse_det_key(key)
                flagged[by_name[camera].index].add(int(by_name[camera].detections.row(frame, det)))
            except (KeyError, ValueError, IndexError):
                pass
    # every detection a reviewer was shown in an answered task: the base the flags are a share of
    shown: dict[int, set] = {camera.index: set() for camera in scene.cameras}

    def keys_of(node):
        if isinstance(node, dict):
            for name, value in node.items():
                if name in ("keys", "reference_keys", "highlight") and isinstance(value, list):
                    yield from (v for v in value if isinstance(v, str))
                else:
                    yield from keys_of(value)
        elif isinstance(node, list):
            for value in node:
                yield from keys_of(value)

    for (payload,) in db.execute("select payload from tasks where answer is not null"):
        for key in keys_of(json.loads(payload)):
            try:
                camera, frame, det = parse_det_key(key)
                shown[by_name[camera].index].add(int(by_name[camera].detections.row(frame, det)))
            except (KeyError, ValueError, IndexError):
                pass
    stats = Counter()
    for camera in scene.cameras:
        for name, rows in (("flagged", flagged[camera.index]), ("shown", shown[camera.index] - flagged[camera.index])):
            rows = np.array(sorted(rows), np.int64)
            if not len(rows):
                continue
            q, sides, aspect, gate = quality_of(scene, camera, rows, sizes)
            stats[name] += len(rows)
            stats[f"{name}_cut"] += int(q["cut"].sum())
            stats[f"{name}_gate"] += int(gate.sum())
            stats[f"{name}_cut_gate"] += int((q["cut"] & gate).sum())
    print("felix: detections a reviewer was shown in answered tasks")
    print("| | count | cut by the border | pass the training gate | cut and pass the gate |")
    print("|---|---|---|---|---|")
    for name, label in (("flagged", "flagged 'bad pose'"), ("shown", "shown and not flagged")):
        n = stats[name]
        print(f"| {label} | {n} | {share(stats[name + '_cut'], n)} | {share(stats[name + '_gate'], n)} | {share(stats[name + '_cut_gate'], n)} |")
    cut_rate_flag = stats["flagged_cut"] / max(stats["flagged"], 1)
    print(f"of the shown detections that are cut, flagged 'bad pose': "
          f"{share(stats['flagged_cut'], stats['flagged_cut'] + stats['shown_cut'])}; of those not cut: "
          f"{share(stats['flagged'] - stats['flagged_cut'], stats['flagged'] - stats['flagged_cut'] + stats['shown'] - stats['shown_cut'])}")
    # the training sample of the felix bench (rank_questions.py felix train)
    cache = common.SCRATCH / "rank_felix" / "train_crops.npz"
    if cache.is_file():
        with np.load(cache) as data:
            picked = data["picked"]
        cut = total = hit = 0
        for camera in scene.cameras:
            rows = picked[picked[:, 0] == camera.index, 1]
            if len(rows):
                q, *_ = quality_of(scene, camera, rows, sizes)
                cut += int(q["cut"].sum())
                total += len(rows)
                hit += len(set(rows.tolist()) & flagged[camera.index])
        print(f"training sample of the felix bench: {share(cut, total)} cut by the border; {hit} of its crops were flagged 'bad pose'")


if __name__ == "__main__":
    {"golden": golden, "felix": felix}[sys.argv[1]]()

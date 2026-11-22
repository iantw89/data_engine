"""Evaluation set 1 (golden): which of two or three nearby people is this detection?

    python experiments/part_appearance/build_decisions.py

For every labelled detection (the query: a reference person P in one camera at one instant) the candidates are P
and the one or two other reference people nearest to it in the same frame - the people whose boxes cover most of
the query's box, else the nearest boxes. Each candidate is known from its *clear views* in the same camera between
3 s and 30 s before or after the query (``link_ranking``'s rule: 13+ joints, not cut, overlap <= 0.2, 96+ px; the
six nearest in time, as many as the engine uses per camera). Queries of the first 300 s are the tuning half,
those of the last 300 s the test half; a gallery never crosses the halves.

Writes <scratch>/decisions_golden.pkl: a list of dicts
    camera, row, person, t, half, overlap (largest share of the box covered by any kept box),
    cover (share covered by the nearest candidate's box), hidden (share of the query's own part regions hidden by
    a person in front, engine 3D order), joints, height, clear (the query itself is a clear view),
    candidates [(person, [gallery rows])]  (the first is the true person), rival_rows [row of each rival in the frame]
Truth comes from the golden reference; it is used to build and score the set only.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from context import FrameContext  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve import link_ranking  # noqa: E402

GAP_MIN, GAP_MAX, PER_GALLERY = 30, 300, 6  # sync frames (10 Hz)
HALF = 3000


def main() -> None:
    ws, scene = common.open_workspace("golden")
    reference = common.golden_reference(scene)
    context = FrameContext(scene, common.latest_round_file(ws, "tracks3d.npz"))
    sizes = common.image_sizes(scene)
    recipe = RECIPE["link_ranking"]
    out, dropped = [], {"no rival in the frame": 0, "a candidate has no clear view nearby": 0}
    for camera in scene.cameras:
        store = common.CropStore(common.SCRATCH / "crops" / "golden", camera.camera)
        person = reference.person[camera.index]
        rows = store.rows[(person[store.rows] >= 0) & (camera.t[store.rows] >= 0)]
        quality = link_ranking.view_quality(camera, rows, sizes[camera.index], scene.joint_peak, recipe["border_px"])
        clear = link_ranking.clear_view(quality, recipe)
        t, who = camera.t[rows], person[rows]
        share = np.load(common.SCRATCH / "desc" / "golden" / f"{camera.camera}.npz")
        slot = {int(r): i for i, r in enumerate(share["rows"])}
        own3d, plain = share["share_occ3d"], share["hist_plain"].sum(axis=2)
        region = np.maximum(plain, 1)
        hidden_all = 1.0 - (share["hist_occ3d"].sum(axis=2).sum(axis=1) / np.maximum(plain.sum(axis=1), 1))
        clear_rows = {}
        for p in np.unique(who):
            mine = np.flatnonzero((who == p) & clear)
            clear_rows[int(p)] = (rows[mine], t[mine])
        boxes = camera.detections.boxes
        frame_of = camera.detections.frame_of_row
        by_frame: dict[int, list[int]] = {}
        for i, row in enumerate(rows):
            by_frame.setdefault(int(frame_of[row]), []).append(i)

        def gallery(p: int, t0: int, half: int):
            g_rows, g_t = clear_rows.get(int(p), (np.zeros(0, np.int64), np.zeros(0, np.int64)))
            gap = np.abs(g_t - t0)
            ok = (gap >= GAP_MIN) & (gap <= GAP_MAX) & ((g_t >= HALF) == bool(half))
            order = np.argsort(gap[ok], kind="stable")[:PER_GALLERY]
            return [int(r) for r in g_rows[ok][order]]

        for members in by_frame.values():
            for i in members:
                row = int(rows[i])
                others = [j for j in members if who[j] != who[i]]
                if not others:
                    dropped["no rival in the frame"] += 1
                    continue
                mine = boxes[row, :4].astype(np.float64)
                other = boxes[rows[others], :4].astype(np.float64)
                w = np.clip(np.minimum(mine[2], other[:, 2]) - np.maximum(mine[0], other[:, 0]), 0, None)
                h = np.clip(np.minimum(mine[3], other[:, 3]) - np.maximum(mine[1], other[:, 1]), 0, None)
                cover = w * h / max((mine[2] - mine[0]) * (mine[3] - mine[1]), 1e-9)
                centre = np.hypot((other[:, 0] + other[:, 2] - mine[0] - mine[2]) / 2, (other[:, 1] + other[:, 3] - mine[1] - mine[3]) / 2)
                order = np.lexsort((centre, -cover))[:2]
                half = int(t[i] >= HALF)
                candidates = [(int(who[i]), gallery(who[i], int(t[i]), half))]
                rival_rows = []
                for k in order:
                    j = others[k]
                    candidates.append((int(who[j]), gallery(who[j], int(t[i]), half)))
                    rival_rows.append(int(rows[j]))
                if not candidates[0][1] or not candidates[1][1]:
                    dropped["a candidate has no clear view nearby"] += 1
                    continue
                if len(candidates) == 3 and not candidates[2][1]:
                    candidates, rival_rows = candidates[:2], rival_rows[:1]
                out.append({"camera": camera.index, "row": row, "person": int(who[i]), "t": int(t[i]), "half": half,
                            "overlap": float(quality["overlap"][i]), "cover": float(cover[order[0]]),
                            "hidden": float(hidden_all[slot[row]]), "joints": int(quality["joints"][i]),
                            "height": float(quality["height"][i]), "clear": bool(clear[i]),
                            "candidates": candidates, "rival_rows": rival_rows})
        print(camera.camera, "queries so far", len(out), flush=True)
    with open(common.SCRATCH / "decisions_golden.pkl", "wb") as handle:
        pickle.dump(out, handle)
    cover = np.array([q["cover"] for q in out])
    half = np.array([q["half"] for q in out])
    print("queries", len(out), "dropped", dropped)
    for lo, hi in ((0, 1e-9), (1e-9, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
        use = (cover >= lo) & (cover < hi)
        print(f"  cover [{lo:.1f}, {hi:.1f}): tuning {int((use & (half == 0)).sum())}, test {int((use & (half == 1)).sum())}")


if __name__ == "__main__":
    main()

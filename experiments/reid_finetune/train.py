"""Train a recording-specific model with the engine's own code, into the scratch directory (GPU).

    python experiments/reid_finetune/train.py golden --out g0 --half 0          # first 300 s of golden only
    python experiments/reid_finetune/train.py felix --out f17 --round 17 --exclude ROWS.npz
    options: --seed 0 (training seed)   --steps N   --blank-share X   --noise SHARE (see below)
             --round N      labels from that round's solution (default: the latest solved round)
             --exclude FILE rows per camera name that must not be trained on (npz)
             --half 0|1     only the first / last 3000 sync frames (golden: 300 s)
             --human        also use the reviewer's "different" answers as known negatives (not for a model that is
                            scored against those answers)
             --merge SHARE  wrong tracks, kind 1: SHARE of the identities are merged with a random identity they
                            are known to differ from (two people train as one)
             --swap SHARE   wrong tracks, kind 2 (an identity switch): SHARE of the identities exchange their
                            labels with such an identity from a random moment on (both tracks then hold both people)

Writes <scratch>/models/<out>/model.pt + model.json. The crops are cut once per (workspace, round, half, exclude)
and kept in <scratch>/crops/.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.engine import Context  # noqa: E402
from data_engine.reid_finetune import crops, sample, train  # noqa: E402
from data_engine.reid_finetune.context import FrameContext  # noqa: E402


def main() -> None:
    positional, named = common.options(sys.argv[1:])
    name, out = positional[0], named["out"]
    ws, scene = common.open_workspace(name)
    recipe = dict(RECIPE["reid_finetune"])
    if "steps" in named:
        recipe["steps"] = int(named["steps"])
    if "blank-share" in named:
        recipe["blank_share"] = float(named["blank-share"])
    round_dir = ws.round_dir(int(named["round"])) if "round" in named else ws.latest_round_file("solution.npz").parent
    exclude = None
    if "exclude" in named:
        with np.load(named["exclude"]) as data:
            exclude = {camera.index: data[camera.camera].astype(np.int64) for camera in scene.cameras if camera.camera in data.files}
    t_range = None
    if "half" in named:
        t_range = (0, 3000) if named["half"] == "0" else (3000, 10 ** 9)
    human = ()
    if "--human" in sys.argv:
        from data_engine.db import Database
        from data_engine.stages import solve as stage
        ws.__dict__["db"] = Database(common.database_copy(ws, f"{name}_{out}"))
        human = stage.load_constraints(Context(ws, 0, "solve"), scene)[0].different
    chosen = sample.from_round(scene, round_dir, recipe, exclude=exclude, human_different=human, t_range=t_range)
    print(f"{name} {round_dir.name}: {chosen.counts()}", flush=True)
    key = hashlib.sha256(np.ascontiguousarray(chosen.picked[:, :2]).tobytes()).hexdigest()[:12]
    cache = common.SCRATCH / "crops" / f"{name}_{round_dir.name}_{key}.npz"
    started = time.time()
    held = crops.load(cache, chosen.picked)
    if held is None:
        held = crops.cut(ws, scene, FrameContext(scene, round_dir / "tracks3d.npz"), chosen.picked)
        crops.save(cache, chosen.picked, *held)
    images, others, valid = held
    print(f"crops: {int(valid.sum())} of {len(valid)} in {time.time() - started:.0f} s ({cache.name})", flush=True)
    label, different = chosen.label.copy(), chosen.different.copy()
    merge, swap = float(named.get("merge", 0)), float(named.get("swap", 0))
    damaged = []  # (identity, identity, kind): the pairs of people whose tracks were made wrong
    if merge > 0 or swap > 0:
        rng = np.random.default_rng(1000)  # the same damage for every training seed
        classes = len(chosen.ids)
        used = np.zeros(classes, bool)
        t = chosen.picked[:, 3]
        for k in rng.permutation(classes)[:int(round((merge + swap) * classes))]:
            rivals = np.flatnonzero(different[k] & ~used)
            if used[k] or not len(rivals):
                continue
            r = int(rng.choice(rivals))
            used[k] = used[r] = True
            mine, theirs = label == k, label == r
            if len(damaged) % 100 < round(100 * merge / (merge + swap)):  # two people as one
                label[mine] = r
                different[r] |= different[k]
                different[:, r] |= different[:, k]
                different[k] = False
                different[:, k] = False
                different[r, r] = False
                damaged.append((int(chosen.ids[k]), int(chosen.ids[r]), "merge"))
            else:  # the two exchange labels from a moment both are seen around
                common_t = np.intersect1d(t[mine], t[theirs])
                moment = int(rng.choice(common_t)) if len(common_t) else int(np.median(np.concatenate([t[mine], t[theirs]])))
                label[mine & (t >= moment)] = r
                label[theirs & (t >= moment)] = k
                damaged.append((int(chosen.ids[k]), int(chosen.ids[r]), "swap"))
        print(f"wrong tracks made: {len(damaged)} pairs of {classes} identities", flush=True)
    model = train.base_model(ws)
    result = train.finetune(model, images[valid], others[valid], label[valid], chosen.picked[valid, 3], different, recipe,
                            seed=int(named.get("seed", 0)))
    info = {"dataset": ws.dataset_id, "labels_from": round_dir.name, "half": named.get("half"), "excluded": "exclude" in named,
            "human_different_pairs": len(human), "merge": merge, "swap": swap, "damaged": damaged, "recipe": recipe,
            **chosen.counts(), "crops_used": int(valid.sum()), **result}
    path = train.save(common.SCRATCH / "models" / out, model, info)
    print("saved", path, {k: info[k] for k in ("crops_used", "identities", "pairs_known_different", "loss_first_100",
                                               "loss_last_100", "train_seconds")})


if __name__ == "__main__":
    main()

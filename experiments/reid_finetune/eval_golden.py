"""Golden, held out by time: which of two nearby people is this detection? (the engine's own crop and mask code)

    python experiments/reid_finetune/eval_golden.py cut                 # crops of the test-half decisions (CPU)
    python experiments/reid_finetune/eval_golden.py score [NAME ...] [--pairs-of NAME]   # NAME = <scratch>/models/NAME

The decisions are those of ``experiments/part_appearance/build_decisions.py`` (read from its scratch directory):
a detection of the last 300 s against the true person and the nearest other person, each known from up to six
clear views in the same camera 3-30 s away, by how much of the detection's box the other person's box covers.
Models trained on the first 300 s (``train.py golden --half 0``) have seen the people but not these moments.

``score`` prints, per model and input (``plain`` = the box, ``blank`` = other people blanked), the accuracy by
cover with a 95% interval over encounters, and - for a model trained on deliberately wrong tracks
(``train.py --merge / --swap``) - the accuracy on decisions between exactly the people whose tracks were mixed.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.evaluation import load_reference  # noqa: E402
from data_engine.reid_finetune import crops, train  # noqa: E402
from data_engine.reid_finetune.context import FrameContext  # noqa: E402
from data_engine.reid_finetune.regions import model_input  # noqa: E402

DECISIONS = Path("C:/data_engine_data/_scratch/part_appearance/decisions_golden.pkl")
STORE = Path("C:/Users/iantw/git/data_management/data/labels")
OUT = common.SCRATCH / "golden_decisions"


def test_queries() -> list[dict]:
    with open(DECISIONS, "rb") as handle:
        return [q for q in pickle.load(handle) if q["half"] == 1]


def cut() -> None:
    ws, scene = common.open_workspace("golden")
    queries = test_queries()
    rows = {camera.index: set() for camera in scene.cameras}
    for q in queries:
        rows[q["camera"]].add(q["row"])
        for _, gallery in q["candidates"][:2]:
            rows[q["camera"]].update(gallery)
    picked = np.concatenate([np.stack([np.full(len(r), c), sorted(r)], axis=1) for c, r in rows.items() if r]).astype(np.int64)
    started = time.time()
    context = FrameContext(scene, ws.latest_round_file("tracks3d.npz"))
    images, others, valid = crops.cut(ws, scene, context, picked)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "picked.npy", picked), np.save(OUT / "valid.npy", valid)
    np.save(OUT / "images.npy", images), np.save(OUT / "others.npy", others)
    print(f"{len(picked)} crops ({int(valid.sum())} usable) in {time.time() - started:.0f} s")


def vectors(ws, name: str, blank: bool) -> np.ndarray:
    path = OUT / "emb" / f"{name}_{'blank' if blank else 'plain'}.npy"
    if path.is_file():
        return np.load(path)
    import torch

    images, others = np.load(OUT / "images.npy", mmap_mode="r"), np.load(OUT / "others.npy", mmap_mode="r")
    model = train.base_model(ws)
    if name != "general":
        model.load_state_dict(torch.load(common.SCRATCH / "models" / name / "model.pt", map_location="cpu", weights_only=True), strict=False)
        model.cuda().eval()
    out = np.zeros((len(images), 2048), np.float32)
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            index = range(start, min(start + 128, len(images)))
            x = np.stack([model_input(images[i], others[i] if blank else None) for i in index])
            out[start:start + len(x)] = torch.nn.functional.normalize(model(torch.from_numpy(x).cuda()).float(), dim=1).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def score(names: list[str]) -> None:
    ws, scene = common.open_workspace("golden")
    queries = test_queries()
    picked, valid = np.load(OUT / "picked.npy"), np.load(OUT / "valid.npy")
    slot = {(int(c), int(r)): i for i, (c, r) in enumerate(picked) if valid[i]}
    cover = np.array([q["cover"] for q in queries])
    person = np.array([q["person"] for q in queries])
    rival = np.array([q["candidates"][1][0] for q in queries])
    group = np.array([q["camera"] for q in queries], np.int64) * 10000 + person * 100 + rival
    reference = load_reference(scene, STORE, common.WORKSPACES["golden"].split("@")[0])
    with np.load(ws.latest_round_file("solution.npz")) as solution:
        votes: dict[int, Counter] = {}
        for camera in scene.cameras:
            identity, who = solution[f"identity_{camera.camera}"], reference.person[camera.index]
            use = (identity >= 0) & (who >= 0)
            for a, b in zip(identity[use], who[use]):
                votes.setdefault(int(a), Counter())[int(b)] += 1
    person_of = {identity: count.most_common(1)[0][0] for identity, count in votes.items()}
    rng = np.random.default_rng(0)

    def interval(right: np.ndarray, use: np.ndarray) -> str:
        if not use.any():
            return "-"
        ids, inverse = np.unique(group[use], return_inverse=True)
        hits = np.bincount(inverse, weights=right[use].astype(float), minlength=len(ids))
        count = np.bincount(inverse, minlength=len(ids)).astype(float)
        draws = rng.integers(0, len(ids), (1000, len(ids)))
        values = hits[draws].sum(axis=1) / count[draws].sum(axis=1)
        return f"{100 * hits.sum() / count.sum():.1f} ({100 * np.quantile(values, 0.025):.1f}-{100 * np.quantile(values, 0.975):.1f})"

    print(f"golden, last 300 s: {len(queries)} decisions, {int((cover >= 0.2).sum())} with cover >= 0.2 "
          f"({len(np.unique(group[cover >= 0.2]))} encounters)")
    print("| model | input | apart | cover 0-0.2 | cover >= 0.2 | cover >= 0.5 | all | mixed pairs, cover >= 0.2 | other pairs, cover >= 0.2 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in ["general"] + names:
        mixed = np.zeros(len(queries), bool)
        note = ""
        manifest = common.SCRATCH / "models" / (PAIRS_OF or name) / "model.json"
        if (PAIRS_OF or name != "general") and manifest.is_file():
            damaged = json.loads(manifest.read_text(encoding="utf-8")).get("damaged") or []
            pairs = {frozenset((person_of.get(a), person_of.get(b))) for a, b, _ in damaged} - {frozenset((None,))}
            pairs = {p for p in pairs if len(p) == 2 and None not in p}
            mixed = np.array([frozenset((int(a), int(b))) in pairs for a, b in zip(person, rival)])
            note = f" ({len(damaged)} wrong tracks, {len(pairs)} pairs of people)" if damaged else ""
        for blank in (False, True):
            table = vectors(ws, name, blank)
            right = np.zeros(len(queries), bool)
            known = np.zeros(len(queries), bool)
            for i, q in enumerate(queries):
                c = q["camera"]
                query = slot.get((c, q["row"]))
                sims = []
                for _, gallery in q["candidates"][:2]:
                    held = [slot[(c, r)] for r in gallery if (c, r) in slot]
                    if query is None or not held:
                        sims = None
                        break
                    mean = table[held].sum(axis=0)
                    sims.append(float(table[query] @ (mean / max(np.linalg.norm(mean), 1e-9))))
                if sims is not None:
                    known[i], right[i] = True, sims[0] > sims[1]
            cells = [interval(right, known & (cover < 1e-9)), interval(right, known & (cover >= 1e-9) & (cover < 0.2)),
                     interval(right, known & (cover >= 0.2)), interval(right, known & (cover >= 0.5)), interval(right, known),
                     interval(right, known & mixed & (cover >= 0.2)) + (f" of {int((known & mixed & (cover >= 0.2)).sum())}" if mixed.any() else ""),
                     interval(right, known & ~mixed & (cover >= 0.2)) if mixed.any() else "-"]
            print(f"| {name}{note} | {'blank' if blank else 'plain'} | " + " | ".join(cells) + " |", flush=True)


PAIRS_OF = ""  # --pairs-of NAME: every model is also scored on the pairs of people whose tracks NAME was trained wrong on

if __name__ == "__main__":
    arguments = sys.argv[2:]
    if "--pairs-of" in arguments:
        PAIRS_OF = arguments[arguments.index("--pairs-of") + 1]
        arguments = [a for a in arguments if a not in ("--pairs-of", PAIRS_OF)]
    {"cut": cut, "score": lambda: score(arguments)}[sys.argv[1]]()

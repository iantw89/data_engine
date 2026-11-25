"""Does the recording's own model put the right earlier track first in the engine's re-identification questions?

    python experiments/reid_finetune/rank_questions.py felix|golden prepare      # solve, rows, crops (one decoding pass)
    python experiments/reid_finetune/rank_questions.py felix|golden train NAME [--seed 0] [--human] [--steps N]
    python experiments/reid_finetune/rank_questions.py felix|golden rank [NAME ...] [--limit X]   # tables
    python experiments/reid_finetune/rank_questions.py felix|golden simulate METHOD [<round size> ...]

The bench is the one of ``experiments/question_order``: the recording associated once with every answer except the
re-identification answers, which are taken away. What is left open is the engine's real list of
re-identification questions (a track that starts inside the recording, and the earlier tracks that could be the
same person - a dozen on average, shown four at a time, likeliest first). The record of what the reviewer answered
(felix) or the reference (golden) says which earlier track is the right one.

``train`` fine-tunes on THAT solution (identities without any re-identification answer; ``--human`` adds the other
answers' "different" pairs as known negatives), so the model has not seen what it is scored on. ``rank`` orders
every question's candidates with ``solve/link_ranking.py`` as the engine does, for each way of comparing
appearance, and reports where the right track lands. ``simulate`` then counts the answers a reviewer needs until
the record is exhausted (``experiments/question_order/simulate.py``, the engine's order of questions).

Ways of comparing appearance (METHOD):
    motion              no appearance at all
    general             the engine today: fast-reid on the box, clear views only
    general_any         fast-reid on the box, every view tall enough
    general_blank[_any] fast-reid with the other people blanked (no training)
    NAME[_plain][_any]  the model trained as NAME, others blanked (``_plain``: the box as it is)

Nothing is written to the workspace; everything is under <scratch>/rank_<bench>/.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "question_order"))
import common  # noqa: E402
import simulate  # noqa: E402

from data_engine import reid  # noqa: E402
from data_engine.config import RECIPE  # noqa: E402
from data_engine.evaluation import load_reference  # noqa: E402
from data_engine.reid_finetune import crops, sample, train  # noqa: E402
from data_engine.reid_finetune.context import FrameContext  # noqa: E402
from data_engine.reid_finetune.regions import model_input  # noqa: E402
from data_engine.solve.pipeline import _atom_pairs, identify  # noqa: E402
from data_engine.stages import solve as stage  # noqa: E402

STRICT = dict(RECIPE["link_ranking"])
# every view that is tall enough and shows a few joints: the others in the box are blanked instead of avoided
ANY = {**STRICT, "min_joints": 5, "max_overlap": 1.0, "min_height_px": 48, "border_px": -1e9}
# log-likelihood curves of the fine-tuned model's similarity (golden, experiments/part_appearance section 6)
TUNED_CURVE = {"same_camera": [24.0, 0.40], "cross_camera": [12.0, 0.39], "limit": 6.0}


LIMIT = 0.0  # --limit X: the most appearance may add to or take from a candidate's score (default: the recipe's 6)


def quiet(*_, **__):
    pass


def directory(which: str) -> Path:
    path = common.SCRATCH / f"rank_{which}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def bench(which: str) -> SimpleNamespace:
    """The question-order bench plus the base solution (no re-identification answer) and the record's verdicts."""
    s = simulate.setup(which, "reid_finetune")
    labels = s.associated.labels
    last = identify(s.units, s.associated, RECIPE, s.full, recovered=s.recovered, log=quiet)
    if which == "golden":
        reference = load_reference(s.scene, simulate.STORE, simulate.BENCH[which][0].split("@")[0])
        votes: dict[int, Counter] = {}
        for camera in s.scene.cameras:
            person, label = reference.person[camera.index], np.asarray(labels.label[camera.index])
            use = (person >= 0) & (label >= 0)
            for who, track in zip(person[use], label[use]):
                votes.setdefault(int(track), Counter())[int(who)] += 1
        person_of = {track: count.most_common(1)[0][0] for track, count in votes.items()}

        def truth(later: int, earlier: int) -> str:
            if later not in person_of or earlier not in person_of:
                return "unknown"
            return "same" if person_of[later] == person_of[earlier] else "different"
    else:
        final_identity = np.asarray(last.linked_track_of_label)
        summaries = {x.label: x for x in last.summaries if x is not None}
        spans: dict[int, list[tuple[int, int]]] = {}
        for label, summary in summaries.items():
            spans.setdefault(int(final_identity[label]), []).append((summary.t_first, summary.t_last))
        atom_label = {atom: label for label, atoms in labels.members().items() for atom in atoms}
        said_different = set()
        for a, b in _atom_pairs(s.full.different, labels.atom):
            if a in atom_label and b in atom_label:
                x, y = int(final_identity[atom_label[a]]), int(final_identity[atom_label[b]])
                said_different.update({(x, y), (y, x)})
        together: dict[tuple[int, int], bool] = {}

        def truth(later: int, earlier: int) -> str:
            x, y = int(final_identity[later]), int(final_identity[earlier])
            if x == y:
                return "same"
            if (x, y) in said_different:
                return "different"
            if (x, y) not in together:
                together[(x, y)] = together[(y, x)] = any(a0 <= b1 and b0 <= a1 for a0, a1 in spans.get(x, [])
                                                          for b0, b1 in spans.get(y, []))
            return "different" if together[(x, y)] else "unknown"

    base = identify(s.units, s.associated, RECIPE, s.base, recovered=s.recovered, log=quiet)
    s.truth, s.base_solved = truth, base
    return s


def solution_arrays(solved) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, dict]:
    """What ``stages/solve.save_solution`` writes, in memory: identity per row, the 3D tracks, positions for depth."""
    scene = solved.scene
    multi = stage.multi_camera(scene, solved.labels)
    identity_of = []
    for camera in scene.cameras:
        component = solved.labels.label[camera.index]
        identity_of.append(np.where((component >= 0) & multi[np.clip(component, 0, None)],
                                    solved.linked_track_of_label[np.clip(component, 0, None)], -1).astype(np.int32))
    frames = solved.frames
    keep = multi[frames.label]
    return identity_of, solved.linked_track_of_label[frames.label[keep]], frames.t[keep], \
        {"rows": frames.rows[keep], "root": frames.root[keep]}


def wanted_rows(solved, recipe: dict) -> dict[int, np.ndarray]:
    """The detections the ranking would embed under ``recipe`` (asked for by the engine's own code)."""
    asked: dict[int, np.ndarray] = {}

    def collect(rows_by_camera):
        asked.update(rows_by_camera)
        raise RuntimeError("rows collected")

    stage.rank_link_candidates(solved, collect, quiet, recipe)
    return asked


def prepare(which: str) -> None:
    s = bench(which)
    solved, scene = s.base_solved, s.base_solved.scene
    out = directory(which)
    identity_of, track_identity, track_t, positions = solution_arrays(solved)
    np.savez(out / "solution.npz", track_identity=track_identity, track_t=track_t, **positions,
             **{f"identity_{camera.camera}": identity_of[camera.index] for camera in scene.cameras})
    rows = {}
    for name, recipe in (("strict", STRICT), ("any", ANY)):
        rows[name] = wanted_rows(solved, recipe)
        print(name, "rows", {scene.cameras[c].camera: len(r) for c, r in rows[name].items()}, flush=True)
    union = {c: np.union1d(rows["strict"].get(c, []), rows["any"].get(c, [])).astype(np.int64) for c in range(len(scene.cameras))}
    picked = np.concatenate([np.stack([np.full(len(r), c), r], axis=1) for c, r in union.items() if len(r)]).astype(np.int64)
    started = time.time()
    held = crops.cut(s.workspace, scene, FrameContext(scene, positions), picked)
    print(f"{len(picked)} crops cut in {time.time() - started:.0f} s", flush=True)
    np.save(out / "crops_picked.npy", picked)
    np.save(out / "crops_images.npy", held[0])
    np.save(out / "crops_others.npy", held[1])
    np.save(out / "crops_valid.npy", held[2])
    starts = [end for end in solved.links.open_ends if end["end"] == "start" and end["candidates"]]
    found = Counter(s.truth(end["component"], option["component"]) for end in starts for option in end["candidates"])
    with_same = sum(any(s.truth(end["component"], o["component"]) == "same" for o in end["candidates"]) for end in starts)
    print(f"{len(starts)} track starts with candidates, {sum(len(e['candidates']) for e in starts)} candidates; the record "
          f"says {dict(found)}; {with_same} starts have the right track among their candidates")


def train_model(which: str, name: str, named: dict) -> None:
    ws, scene = common.open_workspace(which)
    out = directory(which)
    recipe = dict(RECIPE["reid_finetune"])
    if "steps" in named:
        recipe["steps"] = int(named["steps"])
    with np.load(out / "solution.npz") as data:
        identity_of = [data[f"identity_{camera.camera}"] for camera in scene.cameras]
        track_identity, track_t = data["track_identity"], data["track_t"]
        positions = {"rows": data["rows"], "root": data["root"]}
    human = ()
    if "--human" in sys.argv:  # the reviewer's "different" answers, without the re-identification answers
        s = simulate.setup(which, "reid_finetune_train")
        human = s.base.different
    chosen = sample.choose(scene, identity_of, track_identity, track_t, recipe, human_different=human)
    print(chosen.counts(), "human different pairs", len(human), flush=True)
    cache = out / "train_crops.npz"
    held = crops.load(cache, chosen.picked)
    if held is None:
        held = crops.cut(ws, scene, FrameContext(scene, positions), chosen.picked)
        crops.save(cache, chosen.picked, *held)
    images, others, valid = held
    model = train.base_model(ws)
    result = train.finetune(model, images[valid], others[valid], chosen.label[valid], chosen.picked[valid, 3],
                            chosen.different, recipe, seed=int(named.get("seed", 0)))
    train.save(out / "models" / name, model, {"bench": which, "human_different_pairs": len(human), "recipe": recipe,
                                              **chosen.counts(), "crops_used": int(valid.sum()), **result})
    print("saved", name, result)


class Crops:
    """The crops of ``prepare`` and embeddings of them, kept per (model, input)."""

    def __init__(self, which: str, ws, scene):
        out = directory(which)
        self.out, self.ws, self.scene = out, ws, scene
        self.picked = np.load(out / "crops_picked.npy")
        self.valid = np.load(out / "crops_valid.npy")
        self.images = np.load(out / "crops_images.npy", mmap_mode="r")
        self.others = np.load(out / "crops_others.npy", mmap_mode="r")

    def table(self, model_name: str, blank: bool) -> list[tuple[np.ndarray, np.ndarray]]:
        path = self.out / "emb" / f"{model_name}_{'blank' if blank else 'plain'}.npy"
        if path.is_file():
            vectors = np.load(path)
        else:
            import torch

            model = train.base_model(self.ws)
            if model_name != "general":
                state = torch.load(self.out / "models" / model_name / "model.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state, strict=False)
                model.cuda().eval()
            vectors = np.zeros((len(self.picked), 2048), np.float32)
            with torch.inference_mode():
                for start in range(0, len(self.picked), 128):
                    index = np.arange(start, min(start + 128, len(self.picked)))
                    x = np.stack([model_input(self.images[i], self.others[i] if blank else None) for i in index])
                    z = model(torch.from_numpy(x).cuda()).float()
                    vectors[index] = torch.nn.functional.normalize(z, dim=1).cpu().numpy()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
            del model
        result = []
        for camera in self.scene.cameras:
            mine = np.flatnonzero((self.picked[:, 0] == camera.index) & self.valid)
            slot = np.full(len(camera.kept), -1, np.int32)
            slot[self.picked[mine, 1]] = np.arange(len(mine), dtype=np.int32)
            result.append((slot, vectors[mine]))
        return result


def method(crop_store: Crops, name: str):
    """(embed function or None, link-ranking recipe) of a METHOD name."""
    if name == "motion":
        return None, STRICT
    gate = ANY if name.endswith("_any") else STRICT
    name = name.removesuffix("_any")
    if name == "general":
        table, curve = crop_store.table("general", False), STRICT["appearance"]
    elif name == "general_blank":
        table, curve = crop_store.table("general", True), STRICT["appearance"]
    elif name.endswith("_plain"):
        table, curve = crop_store.table(name.removesuffix("_plain"), False), TUNED_CURVE
    else:
        table, curve = crop_store.table(name, True), TUNED_CURVE
    return (lambda _rows: table), {**gate, "appearance": {**curve, "limit": LIMIT or curve["limit"]}}


def rank(which: str, names: list[str]) -> None:
    s = bench(which)
    solved = s.base_solved
    crop_store = Crops(which, s.workspace, solved.scene)
    starts = [end for end in solved.links.open_ends if end["end"] == "start" and end["candidates"]]
    methods = ["motion", "general", "general_any", "general_blank", "general_blank_any"]
    for name in names:
        methods += [name, f"{name}_any", f"{name}_plain_any"]
    print(f"\n{which}: {len(starts)} track starts with candidates (median {int(np.median([len(e['candidates']) for e in starts]))} "
          f"candidates)")
    print("| method | starts with the right track among the candidates | right track first | in the first 4 | mean place | "
          "appearance compared (pairs) | a right track above a wrong one (pairs) | appearance alone: above (pairs) | "
          "similarity of all right against all wrong pairs, AUC (right / wrong) |")
    print("|---|---|---|---|---|---|---|---|---|")
    results = {}
    for name in methods:
        embed, recipe = method(crop_store, name)
        ranked = stage.rank_link_candidates(solved, embed, quiet, recipe)
        places, above, pairs, compared, total = [], 0, 0, 0, 0
        alone_above, alone_pairs = 0.0, 0
        similar = {"same": [], "different": []}
        for later, options in ranked.items():
            verdicts = [s.truth(later, option["component"]) for option in options]
            for option, verdict in zip(options, verdicts):
                if verdict in similar and option["similarity"] is not None:
                    similar[verdict].append(option["similarity"])
            total += len(options)
            compared += sum(option["similarity"] is not None for option in options)
            if "same" not in verdicts:
                continue
            places.append(verdicts.index("same") + 1)
            for i, a in enumerate(verdicts):
                for j, b in enumerate(verdicts):
                    if a == "same" and b == "different":
                        pairs += 1
                        above += i < j
                        sa, sb = options[i]["similarity"], options[j]["similarity"]
                        if sa is not None and sb is not None:
                            alone_pairs += 1
                            alone_above += 1.0 if sa > sb else 0.5 if sa == sb else 0.0
        places = np.array(places)
        results[name] = {"starts": len(places), "first": int((places == 1).sum()), "first4": int((places <= 4).sum()),
                         "mean_place": float(places.mean()), "compared": compared, "candidates": total,
                         "above": above, "pairs": pairs, "alone_above": alone_above, "alone_pairs": alone_pairs}
        r = results[name]
        print(f"| {name} | {r['starts']} | {r['first']} ({100 * r['first'] / max(r['starts'], 1):.0f}%) | {r['first4']} "
              f"({100 * r['first4'] / max(r['starts'], 1):.0f}%) | {r['mean_place']:.2f} | {compared} of {total} | "
              f"{100 * above / max(pairs, 1):.1f}% of {pairs} | "
              f"{100 * alone_above / max(alone_pairs, 1):.1f}% of {alone_pairs} | "
              + (f"{reid.roc_auc(np.array(similar['same']), np.array(similar['different'])):.3f} ({len(similar['same'])} / "
                 f"{len(similar['different'])})" if similar["same"] and similar["different"] else "-") + " |", flush=True)
    (directory(which) / "rank.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


def run_simulation(which: str, name: str, sizes: list[int]) -> None:
    """``experiments/question_order/simulate.py`` with the candidates ordered by METHOD."""
    s = simulate.setup(which, f"rank_{name}")
    ws, scene = s.workspace, s.scene
    embed, recipe = method(Crops(which, ws, scene), name)
    original = stage.rank_link_candidates
    stage.rank_link_candidates = lambda solved, _embed, log: original(solved, embed, log, recipe)
    simulate.setup = lambda *_: s
    sys.argv = ["simulate.py", which, f"rank_{name}"] + [f"volume:{size}" for size in sizes]
    simulate.main()


if __name__ == "__main__":
    positional, named = common.options(sys.argv[1:])
    which, command = positional[0], positional[1]
    LIMIT = float(named.get("limit", 0))
    if command == "prepare":
        prepare(which)
    elif command == "train":
        train_model(which, positional[2], named)
    elif command == "rank":
        rank(which, positional[2:])
    elif command == "simulate":
        run_simulation(which, positional[2], [int(x) for x in positional[3:]] or [40])

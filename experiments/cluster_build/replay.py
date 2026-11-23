"""Replay of the "build a person" screens before they were built: which score orders the candidates, how many to show.

    python experiments/cluster_build/replay.py golden     # truth: the reference; tracks cut into fragments
    python experiments/cluster_build/replay.py felix      # round-19 tracks against the answers applied in round 20

A screen: an anchor (the largest group of tracks that is not finished) and the N tracks most similar to it among
those that never coexist with it. An oracle reviewer (golden) rules every offered track in or out; a screen on
which nothing is ruled in finishes the anchor.

golden   The engine's identities are few (31 for 17 people), so each is cut into fragments of 20 to 120 s - what an
         early felix round looks like (290 identities for a few dozen people). Two models bracket what the engine
         would have: fast-reid without any training (it has been told nothing: the lower bracket), and the model
         fine-tuned on the first 300 s with whole identities (``experiments/reid_finetune``: g0), scored on the
         fragments of the last 300 s only - it knows the people but not these moments (the upper bracket). Both
         are scored on those fragments only (on the CPU a crop takes a third of a second). The
         model the engine would really have - fine-tuned on the fragments themselves, never told that two of them
         are one person - was not trained: the owner's GPU was busy and nothing may be trained (2026-11-22).
         Artificial cuts are also kinder than real track breaks (no occlusion or change of camera at the cut).
         Everything here runs on the CPU.
felix    The workspace's model was trained on round 19 before the 149 answers of round 20 were applied. For every
         pair of round-19 identities those answers call the same / different: where does the other one land in the
         first screen of the larger one?

Nothing is written to a workspace; everything is under C:\\data_engine_data\\_scratch\\cluster_build.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.evaluation import load_reference  # noqa: E402
from data_engine.reid_finetune import crops, sample, train  # noqa: E402
from data_engine.reid_finetune import model as recording  # noqa: E402
from data_engine.reid_finetune.context import FrameContext  # noqa: E402
from data_engine.reid_finetune.regions import model_input  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path("C:/data_engine_data/_scratch/cluster_build")
STORE = Path("C:/Users/iantw/git/data_management/data/labels")
WORKSPACES = {"golden": "golden_20250505071549_20250505080000@first600s", "felix": "felix_20251223173052_20251223183103"}
MAX_CROPS, MIN_CROPS = 24, 4
SCORES = ("mean", "median", "q75", "same_camera")


def open_workspace(name: str):
    ws = Workspace(WORKSPACES[name])
    return ws, load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def embed(ws, state_file: Path | None, images: np.ndarray, others: np.ndarray, cache: Path, use: np.ndarray | None = None) -> np.ndarray:
    """Unit vectors of the crops (``use``: only these; the rest stay zero). On the CPU: the GPU is not ours."""
    if cache.is_file():
        return np.load(cache)
    import torch

    torch.set_num_threads(8)
    net = train.base_model(ws, "cpu")
    if state_file is not None:
        net.load_state_dict(torch.load(state_file, map_location="cpu", weights_only=True), strict=False)
    net.eval()
    out = np.zeros((len(images), 2048), np.float32)
    todo = np.arange(len(images)) if use is None else np.flatnonzero(use)
    started = time.time()
    with torch.inference_mode():
        for start in range(0, len(todo), 32):
            index = todo[start:start + 32]
            x = np.stack([model_input(images[i], others[i]) for i in index])
            out[index] = torch.nn.functional.normalize(net(torch.from_numpy(x)).float(), dim=1).numpy()
            if start % 640 == 0:
                print(f"  embedded {start + len(index)} of {len(todo)} ({time.time() - started:.0f} s)", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


class Tracks:
    """Tracks with their sampled crops: ``crops_of[k]`` indexes ``vectors`` / ``camera``; ``size[k]`` detections;
    ``coexist`` (k, k) bool."""

    def __init__(self, ids, crops_of, vectors, camera, size, coexist):
        self.ids, self.crops_of, self.vectors, self.camera = list(ids), crops_of, vectors, camera
        self.size, self.coexist = np.asarray(size), coexist
        self.pairs = vectors @ vectors.T
        self.mean = np.stack([self._unit(vectors[c].sum(axis=0)) for c in crops_of])

    @staticmethod
    def _unit(v):
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def score(self, how: str, group: list[int], other: list[int]) -> float:
        a = np.concatenate([self.crops_of[k] for k in group])
        b = np.concatenate([self.crops_of[k] for k in other])
        if len(a) > 96:
            a = a[np.linspace(0, len(a) - 1, 96).astype(int)]
        if len(b) > 96:
            b = b[np.linspace(0, len(b) - 1, 96).astype(int)]
        if how == "mean":
            return float(self._unit(self.vectors[a].sum(axis=0)) @ self._unit(self.vectors[b].sum(axis=0)))
        block = self.pairs[np.ix_(a, b)]
        if how == "median":
            return float(np.median(block))
        if how == "q75":
            return float(np.quantile(block, 0.75))
        same = self.camera[a][:, None] == self.camera[b][None, :]
        return float(np.median(block[same])) if same.sum() >= 4 else float(np.median(block)) - 0.05


def build_tracks(picked, valid, vectors, identity_size: dict, coexist_of) -> Tracks:
    """``picked`` (n, 4): camera index, row, track id, t. Tracks with at least MIN_CROPS usable crops; at most MAX_CROPS
    each, evenly over time."""
    ids, crops_of = [], []
    for track in np.unique(picked[valid, 2]):
        mine = np.flatnonzero(valid & (picked[:, 2] == track))
        if len(mine) < MIN_CROPS:
            continue
        mine = mine[np.argsort(picked[mine, 3], kind="stable")]
        if len(mine) > MAX_CROPS:
            mine = mine[np.linspace(0, len(mine) - 1, MAX_CROPS).astype(int)]
        ids.append(int(track)), crops_of.append(mine)
    return Tracks(ids, crops_of, vectors, picked[:, 0], [identity_size.get(i, 0) for i in ids], coexist_of(ids))


def simulate(tracks: Tracks, person: list[int], how: str, n: int) -> dict:
    """An oracle reviewer builds people: screens, decisions, joins, and what is gathered at the end."""
    k = len(tracks.ids)
    group = [[i] for i in range(k)]  # by group id; merged groups become empty
    of = list(range(k))
    apart: set[frozenset] = set()
    finished: set[int] = set()
    screens = decisions = joins = offered_true = 0
    decoy_above, true_shown, decoy_screens, decoy_first = 0, 0, 0, 0
    first_screen_precision = []

    def coexists(g: int, h: int) -> bool:
        return bool(tracks.coexist[np.ix_(group[g], group[h])].any())

    def size(g: int) -> int:
        return int(tracks.size[group[g]].sum())

    while True:
        live = sorted((g for g in range(k) if group[g] and g not in finished), key=lambda g: (-size(g), g))
        if not live:
            break
        g = live[0]
        while True:
            others = [h for h in range(k) if group[h] and h != g]
            free = [h for h in others if not coexists(g, h) and frozenset((g, h)) not in apart]
            scored = sorted(((tracks.score(how, group[g], group[h]), h) for h in free), reverse=True)[:n]
            if not scored:
                finished.add(g)
                break
            rivals = [h for h in others if coexists(g, h)]
            screens += 1
            decisions += len(scored)
            ins = [h for _, h in scored if person[group[h][0]] == person[group[g][0]]]
            offered_true += len(ins)
            if len(group[g]) == 1:
                first_screen_precision.append(len(ins) / len(scored))
            if rivals:
                decoy = max(tracks.score(how, group[g], group[h]) for h in rivals)
                decoy_screens += 1
                decoy_first += decoy >= scored[0][0]
                for value, h in scored:
                    if person[group[h][0]] == person[group[g][0]]:
                        true_shown += 1
                        decoy_above += decoy > value
            for _, h in scored:
                if h not in ins:
                    apart.add(frozenset((g, h)))
            if not ins:
                finished.add(g)
                break
            for h in ins:
                joins += len(group[h])
                group[g] += group[h]
                group[h] = []
                finished.discard(h)
                apart = {frozenset(g if x == h else x for x in pair) for pair in apart}
                apart = {pair for pair in apart if len(pair) == 2}
    total = float(tracks.size.sum())
    best: dict[int, int] = {}
    for g in range(k):
        if group[g]:
            who = Counter()
            for i in group[g]:
                who[person[i]] += int(tracks.size[i])
            p, amount = who.most_common(1)[0]
            best[p] = max(best.get(p, 0), amount)
    people = len(set(person))
    return {"score": how, "n": n, "tracks": k, "people": people, "groups_left": sum(1 for g in group if g),
            "screens": screens, "decisions": decisions, "joins": joins, "joins_needed": k - people,
            "joins_per_screen": round(joins / max(screens, 1), 2), "offered_true_share": round(offered_true / max(decisions, 1), 3),
            "first_screen_true_share": round(float(np.mean(first_screen_precision)), 3) if first_screen_precision else None,
            "gathered_share": round(sum(best.values()) / total, 4),
            "decoy_outranks_true_member": round(decoy_above / max(true_shown, 1), 3),
            "decoy_scores_first": round(decoy_first / max(decoy_screens, 1), 3)}


def table(rows: list[dict]) -> str:
    names = list(rows[0])
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(str(row[name]) for name in names) + " |" for row in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------- golden
def golden() -> None:
    ws, scene = open_workspace("golden")
    out = SCRATCH / "golden"
    out.mkdir(parents=True, exist_ok=True)
    round_dir = ws.latest_round_file("solution.npz").parent
    with np.load(round_dir / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as data:
        track_identity, track_t = data["identity"].astype(np.int64), data["t"].astype(np.int64)
    # every identity cut into fragments of 20 to 120 s
    rng = np.random.default_rng(0)
    cuts = {}
    for identity in np.unique(track_identity[track_identity >= 0]):
        t = track_t[track_identity == identity]
        edges, at = [int(t.min())], int(t.min())
        while at < int(t.max()):
            at += int(rng.integers(200, 1201))
            edges.append(at)
        cuts[int(identity)] = np.array(edges)

    def fragment(identity: np.ndarray, t: np.ndarray) -> np.ndarray:
        result = np.full(len(identity), -1, np.int64)
        for who, edges in cuts.items():
            mine = (identity == who) & (t >= 0)
            result[mine] = who * 1000 + np.clip(np.searchsorted(edges, t[mine], side="right") - 1, 0, 998)
        return result

    fragment_of = [fragment(identity_of[camera.index].astype(np.int64), camera.t.astype(np.int64)) for camera in scene.cameras]
    track_fragment = fragment(track_identity, track_t)
    recipe = dict(RECIPE["reid_finetune"])
    chosen = sample.choose(scene, fragment_of, track_fragment, track_t, recipe)
    print("golden fragments:", chosen.counts(), flush=True)
    cache = out / "crops.npz"
    held = crops.load(cache, chosen.picked)
    if held is None:
        held = crops.cut(ws, scene, FrameContext(scene, round_dir / "tracks3d.npz"), chosen.picked)
        crops.save(cache, chosen.picked, *held)
    images, others, valid = held
    state = Path("C:/data_engine_data/_scratch/reid_finetune/models/g0/model.pt")  # trained earlier; nothing is trained here
    later = chosen.picked[:, 3] >= 3000
    reference = load_reference(scene, STORE, WORKSPACES["golden"].split("@")[0])
    # A fragment's person: the reference's majority over its labelled detections (the reference labels a part of
    # the frames; a crop on the training grid is rarely one of them).
    votes: dict[int, Counter] = {}
    for camera in scene.cameras:
        who, mine = reference.person[camera.index], fragment_of[camera.index]
        both = (who >= 0) & (mine >= 0)
        for a, b in zip(mine[both].tolist(), who[both].tolist()):
            votes.setdefault(a, Counter())[b] += 1
    person_of = {a: count.most_common(1)[0][0] for a, count in votes.items()}
    share_of = {a: count.most_common(1)[0][1] / sum(count.values()) for a, count in votes.items()}
    truth = np.array([person_of.get(int(a), -1) for a in chosen.picked[:, 2]])
    sizes = Counter()
    for camera in scene.cameras:
        values, counts = np.unique(fragment_of[camera.index][fragment_of[camera.index] >= 0], return_counts=True)
        sizes.update(dict(zip(values.tolist(), counts.tolist())))
    presence_ids = chosen.ids

    def coexist_of(ids):
        index = np.searchsorted(presence_ids, ids)
        return chosen.different[np.ix_(index, index)]

    report = []
    # Only the last 300 s are embedded (about 4,200 crops per model): on the CPU a crop takes a third of a second.
    for name, state_file, part in (("fast-reid, no training; fragments of the last 300 s", None, later),
                                   ("fine-tuned on the first 300 s (g0); fragments of the last 300 s", state, later)):
        use = valid & (truth >= 0) & part
        vectors = embed(ws, state_file, images, others, out / f"emb_{'g0' if state_file else 'general'}_later.npy", use=use)
        tracks = build_tracks(chosen.picked, use, vectors, sizes, coexist_of)
        person = [person_of[i] for i in tracks.ids]
        purity = [share_of[i] for i in tracks.ids]
        print(f"\n## golden, {name}: {len(tracks.ids)} fragments of {len(set(person))} people "
              f"(labelled detections of a fragment that show its person: {np.mean(purity):.3f}); "
              f"{int(tracks.coexist.sum() // 2)} of {len(tracks.ids) * (len(tracks.ids) - 1) // 2} pairs coexist", flush=True)
        rows = [simulate(tracks, person, how, 8) for how in SCORES]
        print(table(rows), flush=True)
        report.append({"model": name, "rows": rows})
        if part is not None:
            best = max(rows, key=lambda row: (row["gathered_share"], -row["decisions"]))["score"]
            rows = [simulate(tracks, person, best, n) for n in (4, 6, 8, 12, 16)]
            print(f"\nscore `{best}`, by the number of candidates on a screen:")
            print(table(rows), flush=True)
            report.append({"model": name, "by_n": rows})
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- felix
def felix() -> None:
    ws, scene = open_workspace("felix")
    out = SCRATCH / "felix"
    out.mkdir(parents=True, exist_ok=True)
    round_dir = ws.round_dir(19)
    with np.load(round_dir / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as data:
        track_identity, track_t = data["identity"].astype(np.int64), data["t"].astype(np.int64)
    store = recording.CropStore(ws.path("evidence", "reid_crops"))  # read only
    step = int(RECIPE["reid_finetune"]["step_frames"])
    picked, images, others = [], [], []
    for camera in scene.cameras:
        rows = store.rows(camera.camera)
        rows = rows[(identity_of[camera.index][rows] >= 0) & (camera.t[rows] >= 0) & (camera.t[rows] % step == 0)]
        image, other, ok = store.get(camera.camera, rows)
        rows, image, other = rows[ok], np.asarray(image)[ok], np.asarray(other)[ok]
        picked.append(np.stack([np.full(len(rows), camera.index), rows, identity_of[camera.index][rows], camera.t[rows]], axis=1))
        images.append(image), others.append(other)
    picked, images, others = np.concatenate(picked).astype(np.int64), np.concatenate(images), np.concatenate(others)
    print(f"felix r019: {len(picked)} kept crops on the training grid, {len(np.unique(picked[:, 2]))} identities", flush=True)
    vectors = embed(ws, ws.path(recording.DIRECTORY, "model.pt"), images, others, out / "emb_tuned.npy")
    del images, others
    ids_all = np.unique(track_identity[track_identity >= 0])
    presence = np.zeros((len(ids_all), int(track_t.max()) + 1), np.float32)
    presence[np.searchsorted(ids_all, track_identity[track_identity >= 0]), track_t[track_identity >= 0]] = 1.0
    together = (presence @ presence.T) >= int(RECIPE["reid_finetune"]["coexist_frames"])
    sizes = Counter()
    for camera in scene.cameras:
        values, counts = np.unique(identity_of[camera.index][identity_of[camera.index] >= 0], return_counts=True)
        sizes.update(dict(zip(values.tolist(), counts.tolist())))

    def coexist_of(ids):
        index = np.searchsorted(ids_all, ids)
        found = together[np.ix_(index, index)].copy()
        np.fill_diagonal(found, False)
        return found

    tracks = build_tracks(picked, np.ones(len(picked), bool), vectors, sizes, coexist_of)
    position = {identity: k for k, identity in enumerate(tracks.ids)}
    print(f"{len(tracks.ids)} identities with at least {MIN_CROPS} crops; "
          f"{int(tracks.coexist.sum() // 2)} of {len(tracks.ids) * (len(tracks.ids) - 1) // 2} pairs coexist", flush=True)
    # the answers applied in round 20, as pairs of round-19 identities
    index = {camera.camera: camera for camera in scene.cameras}

    def identities(keys) -> set[int]:
        found = set()
        for key in keys:
            try:
                camera, frame, det = parse_det_key(key)
                row = index[camera].detections.row(frame, det)
            except (KeyError, ValueError, IndexError):
                continue
            identity = int(identity_of[index[camera].index][row])
            if identity in position:
                found.add(identity)
        return found

    db = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    pairs = {"same": set(), "different": set()}
    for kind, a, b in db.execute("SELECT kind, a, b FROM constraints WHERE source = 'human' AND round = 20 AND active = 1 "
                                 "AND kind IN ('same', 'different', 'split')"):
        first, second = identities(json.loads(a)), identities(json.loads(b))
        for x in first:
            for y in second - {x}:
                pairs["same" if kind == "same" else "different"].add(frozenset((x, y)))
    pairs["different"] -= pairs["same"]
    print({kind: len(found) for kind, found in pairs.items()}, "pairs of round-19 identities named by the answers of round 20", flush=True)
    rows = []
    for how in SCORES:
        line = {"score": how}
        for kind in ("same", "different"):
            ranks, sizes_of, coexisting = [], [], 0
            for pair in pairs[kind]:
                x, y = sorted(pair, key=lambda i: -tracks.size[position[i]])
                g, h = position[x], position[y]
                if tracks.coexist[g, h]:
                    coexisting += 1
                    continue
                free = [j for j in range(len(tracks.ids)) if j != g and not tracks.coexist[g, j]]
                mine = tracks.score(how, [g], [h])
                ranks.append(1 + sum(tracks.score(how, [g], [j]) > mine for j in free))
                sizes_of.append(len(free))
            ranks = np.array(ranks)
            line.update({f"{kind}: pairs": len(ranks), f"{kind}: coexist (never offered)": coexisting,
                         f"{kind}: in the first 4": int((ranks <= 4).sum()), f"{kind}: in the first 8": int((ranks <= 8).sum()),
                         f"{kind}: in the first 16": int((ranks <= 16).sum()),
                         f"{kind}: median place": float(np.median(ranks)) if len(ranks) else None,
                         f"{kind}: candidates (median)": float(np.median(sizes_of)) if len(ranks) else None})
        # the decoy: the most similar coexisting identity against the first candidate of every identity's first screen
        first = above = 0
        for g in range(len(tracks.ids)):
            free = [j for j in range(len(tracks.ids)) if j != g and not tracks.coexist[g, j]]
            rivals = [j for j in range(len(tracks.ids)) if tracks.coexist[g, j]]
            if not free or not rivals:
                continue
            top = sorted((tracks.score(how, [g], [j]) for j in free), reverse=True)[:8]
            decoy = max(tracks.score(how, [g], [j]) for j in rivals)
            first += 1
            above += decoy > top[-1]
        line["decoy would be among the first 8"] = f"{above} of {first}"
        rows.append(line)
        print(json.dumps(line), flush=True)
    print()
    print(table(rows))
    (out / "report.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    started = time.time()
    {"golden": golden, "felix": felix}[sys.argv[1]]()
    print(f"\n{time.time() - started:.0f} s")

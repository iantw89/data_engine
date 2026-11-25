"""What reaches the solve: the engine's own solve on a scratch copy of golden, with a variant's tracklets put in.

    python experiments/reid_tracking/solve_check.py copy
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_tracking\\solve\\site.json
    python experiments/reid_tracking/solve_check.py run adopted/full general_blank/full ...
    python experiments/reid_tracking/solve_check.py table

``copy`` makes the copy (database through a read-only connection; videos are read where the dataset says) and the
site file that points the data root at it. ``run`` replaces the copy's ``tracklets/`` by the variant's
(``tracklets.py``), removes the kept association state (its key does not see a file that was swapped), runs
``data-engine run --force solve --until solve`` there and scores the solution against the reference: the whole
recording and its second half. The live workspace is only read.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import common

ROOT = common.SCRATCH / "solve"
SITE = ROOT / "site.json"
GIT = Path("C:/Users/iantw/git")
ID_STRIDE = 1_000_000


def copy() -> None:
    source, target = Path("C:/data_engine_data") / common.GOLDEN, ROOT / "data_root" / common.GOLDEN
    target.mkdir(parents=True, exist_ok=True)
    for name in ("frame_index", "detections", "tracklets", "manifests", "calibration", "alignment", "recovered", "evidence"):
        if (source / name).is_dir() and not (target / name).exists():
            shutil.copytree(source / name, target / name)
    shutil.copy2(source / "dataset.json", target / "dataset.json")
    (target / "logs").mkdir(exist_ok=True)
    database = target / "engine.sqlite3"
    if not database.is_file():
        live = sqlite3.connect(f"file:{source / 'engine.sqlite3'}?mode=ro", uri=True)
        mine = sqlite3.connect(str(database))
        live.backup(mine)
        live.close(), mine.close()
    venv = lambda repo: str(GIT / repo / ".venv" / "Scripts" / "python.exe")  # noqa: E731
    site = {"data_root": str(ROOT / "data_root"), "hold_stages": ["recover"],
            "repos": {"data_management": str(GIT / "data_management"), "cvat_labeling": str(GIT / "cvat_labeling"),
                      "autofit": str(GIT / "Autofit"), "fast_reid": str(GIT / "fast-reid")},
            "interpreters": {"engine": venv("data_engine"), "data_management": venv("data_management"), "autofit": venv("Autofit")},
            "models": {"reid_fastreid": str(GIT / "fast-reid" / "pretrained_download" / "msmt_sbs_R50.pth")}}
    SITE.write_text(json.dumps(site, indent=1), encoding="utf-8")
    print(f"copy in {target}; site file {SITE}")


def put_tracklets(ws, name: str) -> None:
    """The variant's per-camera files with global ids, and the index, as the tracklet stage writes them."""
    from tracklets import directory

    target = ws.path("tracklets")
    cameras = sorted(ws.dataset.cameras)
    index = {key: [] for key in ("tracklet", "camera", "first", "last", "size")}
    for camera_index, camera in enumerate(cameras):
        with np.load(directory(name) / f"{camera}.npz") as data:
            kept, tracklet, tracker = data["kept"], data["tracklet"], data["tracker"]
        tracklet = np.where(tracklet >= 0, tracklet + camera_index * ID_STRIDE, -1).astype(np.int32)
        np.savez_compressed(target / f"{camera}.npz", kept=kept, tracklet=tracklet, tracker=tracker)
        frames = ws.detections.camera(camera).frame_of_row
        for tid in np.unique(tracklet[tracklet >= 0]):
            rows = np.flatnonzero(tracklet == tid)
            index["tracklet"].append(tid), index["camera"].append(camera_index)
            index["first"].append(frames[rows[0]]), index["last"].append(frames[rows[-1]]), index["size"].append(len(rows))
    np.savez_compressed(target / "index.npz", cameras=np.array(cameras), tracklet=np.array(index["tracklet"], np.int32),
                        camera=np.array(index["camera"], np.int16), first=np.array(index["first"], np.int32),
                        last=np.array(index["last"], np.int32), size=np.array(index["size"], np.int32))


def scores(scene, reference, labels, restrict=None) -> dict:
    from data_engine.evaluation import Reference, cross_camera_pairs, score

    if restrict is not None:
        person = [np.where(camera.t >= restrict, reference.person[camera.index], -1) for camera in scene.cameras]
        reference = Reference(person, reference.labelled_frames, reference.observations, reference.matched, reference.people)
    s, p = score(scene, reference, labels), cross_camera_pairs(scene, reference, labels)
    per = s["per_person"]
    return {"coverage": s["coverage"], "labels": s["labels"], "mixed_labels": s["mixed_labels"], "impure": s["impure_observations"],
            "fragments_per_person": round(float(np.mean([v["fragments"] for v in per.values()])), 2),
            "largest_share": s["largest_fragment_share_mean"], "pair_precision": p["precision"], "pair_recall": p["recall"],
            "wrong_pairs": p["wrong_pairs"]}


def run(names: list[str]) -> None:
    from data_engine.config import RECIPE
    from data_engine.evaluation import load_reference
    from data_engine.solve.scene import load_scene
    from data_engine.workspace import Workspace

    assert os.environ.get("DATA_ENGINE_CONFIG", "").replace("\\", "/").lower() == str(SITE).replace("\\", "/").lower(), \
        "set DATA_ENGINE_CONFIG to the copy's site file: this command writes into the workspace it opens"
    for name in names:
        out = ROOT / "results" / (name.replace("/", "__") + ".json")
        if out.is_file():
            continue
        ws = Workspace(common.GOLDEN)
        assert str(ROOT).replace("\\", "/").lower() in str(ws.root).replace("\\", "/").lower(), ws.root
        put_tracklets(ws, name)
        shutil.rmtree(ws.path("solve_state"), ignore_errors=True)
        ws.db.close()
        started = time.time()
        log = ROOT / "results" / (name.replace("/", "__") + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as stream:
            code = subprocess.run([sys.executable, "-m", "data_engine.cli", "run", common.GOLDEN, "--force", "autofit", "solve",
                                   "--until", "solve"], cwd=str(common.REPO), stdout=stream, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONPATH": str(common.REPO / "src"), "PYTHONIOENCODING": "utf-8"}).returncode
        ws = Workspace(common.GOLDEN)
        scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
        reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
        solution = ws.latest_round_file("solution.npz")
        with np.load(solution) as data:
            per_camera = lambda prefix: [data[f"{prefix}_{camera.camera}"] for camera in scene.cameras]  # noqa: E731
            component, identity, atom = per_camera("component"), per_camera("identity"), per_camera("atom")
        run_row = ws.db.latest_stage_run("solve", "done") or {}
        metrics = run_row.get("metrics") or {}
        unknowns = {row["kind"]: int(row["n"]) for row in ws.db.query(
            "SELECT kind, COUNT(*) AS n FROM unknowns WHERE status = 'open' GROUP BY kind")}
        result = {"variant": name, "exit": code, "seconds": round(time.time() - started, 1), "solution": str(solution),
                  "tracklets": int(sum(len(np.unique(camera.raw_tracklet[camera.raw_tracklet >= 0])) for camera in scene.cameras)),
                  "atoms": int(sum(len(np.unique(a[a >= 0])) for a in atom)),
                  "components": int(len(np.unique(np.concatenate([c[c >= 0] for c in component])))),
                  "identities": int(len(np.unique(np.concatenate([i[i >= 0] for i in identity])))),
                  "open_unknowns": unknowns, "open_unknowns_total": int(sum(unknowns.values())),
                  "coverage_metrics": metrics.get("coverage"), "message": run_row.get("message"),
                  "component": scores(scene, reference, component), "identity": scores(scene, reference, identity),
                  "component_second_half": scores(scene, reference, component, common.HALF),
                  "identity_second_half": scores(scene, reference, identity, common.HALF)}
        ws.db.close()
        out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        print(f"{name}: exit {code}, {result['tracklets']} tracklets -> {result['atoms']} pieces -> {result['components']} components -> "
              f"{result['identities']} identities; open questions {result['open_unknowns_total']}; identity: "
              f"{result['identity']} ({result['seconds']} s)", flush=True)


def table() -> None:
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "results").glob("*.json"))]
    header = ("variant", "tracklets", "pieces", "components", "identities", "open questions", "comp. mixed", "comp. impure",
              "id. mixed", "id. impure", "id. fragments/person", "id. pair precision", "id. pair recall", "coverage")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for scope, suffix in (("all 600 s", ""), ("second half", "_second_half")):
        for r in rows:
            c, i = r["component" + suffix], r["identity" + suffix]
            print(f"| {r['variant']} ({scope}) | {r['tracklets']} | {r['atoms']} | {r['components']} | {r['identities']} | "
                  f"{r['open_unknowns_total']} | {c['mixed_labels']} | {c['impure']} | {i['mixed_labels']} | {i['impure']} | "
                  f"{i['fragments_per_person']} | {i['pair_precision']} | {i['pair_recall']} | {i['coverage']} |")
    for r in rows:
        print(r["variant"], "open questions by kind:", r["open_unknowns"])


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "table"
    if command == "copy":
        copy()
    elif command == "run":
        run(sys.argv[2:])
    else:
        table()

"""What reaches the solve: the engine's own solve on a scratch copy of golden with a configuration's Autofit ids.

    python experiments/autofit_search/solve.py copy
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\autofit_search\\solve\\site.json
    python experiments/autofit_search/solve.py stage                 # the engine's own Autofit stage, then the solve
    python experiments/autofit_search/solve.py run BATCH NAME...     # needs the configuration's all_f and all_b runs
    python experiments/autofit_search/solve.py table

The copy has no recovered poses as extra Autofit detections (``evidence/autofit/extra.npz`` removed: they carry no
appearance vectors), so the Autofit stage of the copy and the runs of ``sweep.py`` read the same detections; recovery
is held. ``run`` puts a configuration's forward and backward ids where the stage keeps its own (the stage's record of
its inputs stays, so it reuses them), removes the kept association and runs ``data-engine run --force solve --until
solve``. Scores: identities against the reference, whole recording and second half; open questions.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reid_tracking"))

import common  # noqa: E402
import solve_check  # noqa: E402
import sweep  # noqa: E402

ROOT = sweep.OUT / "solve"
solve_check.ROOT, solve_check.SITE = ROOT, ROOT / "site.json"


def copy() -> None:
    solve_check.copy()
    site = json.loads((ROOT / "site.json").read_text(encoding="utf-8"))
    site["models"]["autofit_raynet_native"] = r"C:\data_engine_data\_models\autofit\camera_ray_net.afw"  # the stage's native tracker
    (ROOT / "site.json").write_text(json.dumps(site, indent=1), encoding="utf-8")
    extra = ROOT / "data_root" / common.GOLDEN / "evidence" / "autofit" / "extra.npz"
    extra.unlink(missing_ok=True)


def engine(*stages: str) -> int:
    assert os.environ.get("DATA_ENGINE_CONFIG", "").replace("\\", "/").lower() == str(ROOT / "site.json").replace("\\", "/").lower(), \
        "set DATA_ENGINE_CONFIG to the copy's site file: this command writes into the workspace it opens"
    while sweep.free_commit_gb() < sweep.FLOOR_GB + 3:  # the solve of golden holds about 3 GB
        time.sleep(15)
    log = ROOT / "engine.log"
    with open(log, "a", encoding="utf-8") as stream:
        return subprocess.run([sys.executable, "-m", "data_engine.cli", "run", common.GOLDEN, "--force", *stages, "--until", "solve"],
                              cwd=str(common.REPO), stdout=stream, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONPATH": str(common.REPO / "src"), "PYTHONIOENCODING": "utf-8"}).returncode


def result(name: str, code: int, started: float) -> dict:
    from data_engine.config import RECIPE
    from data_engine.evaluation import load_reference
    from data_engine.solve.scene import load_scene
    from data_engine.workspace import Workspace

    ws = Workspace(common.GOLDEN)
    assert str(ROOT).replace("\\", "/").lower() in str(ws.root).replace("\\", "/").lower(), ws.root
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    with np.load(ws.latest_round_file("solution.npz")) as data:
        per = lambda prefix: [data[f"{prefix}_{camera.camera}"] for camera in scene.cameras]  # noqa: E731
        component, identity, atom = per("component"), per("identity"), per("atom")
    unknowns = {row["kind"]: int(row["n"]) for row in ws.db.query(
        "SELECT kind, COUNT(*) AS n FROM unknowns WHERE status = 'open' GROUP BY kind")}
    found = {"variant": name, "exit": code, "seconds": round(time.time() - started, 1),
             "atoms": int(sum(len(np.unique(a[a >= 0])) for a in atom)),
             "components": int(len(np.unique(np.concatenate([c[c >= 0] for c in component])))),
             "identities": int(len(np.unique(np.concatenate([i[i >= 0] for i in identity])))),
             "open_unknowns": unknowns, "open_unknowns_total": int(sum(unknowns.values())),
             "component": solve_check.scores(scene, reference, component), "identity": solve_check.scores(scene, reference, identity),
             "identity_second_half": solve_check.scores(scene, reference, identity, common.HALF)}
    ws.db.close()
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / (name.replace("/", "_").replace(" ", "_") + ".json")).write_text(json.dumps(found, indent=1, default=str), encoding="utf-8")
    print(name, {k: found[k] for k in ("exit", "seconds", "atoms", "components", "identities", "open_unknowns_total")},
          found["identity"], flush=True)
    return found


def stage() -> None:
    started = time.time()
    shutil.rmtree(ROOT / "data_root" / common.GOLDEN / "solve_state", ignore_errors=True)
    result("the engine's own Autofit stage", engine("autofit", "solve"), started)


def run(batch: str, names: list[str]) -> None:
    specs = sweep.batch(batch)
    workspace = ROOT / "data_root" / common.GOLDEN
    for name in names:
        source = sweep.RUNS / sweep.key_of(specs[name])
        assert (source / "all_f" / "labels.npz").is_file() and (source / "all_b" / "labels.npz").is_file(), name
        target = workspace / "evidence" / "autofit"
        for which, where in (("all_f", target), ("all_b", target / "reverse")):
            where.mkdir(parents=True, exist_ok=True)
            for file in ("labels.npz", "meta.json"):
                shutil.copy2(source / which / file, where / file)
        shutil.rmtree(workspace / "solve_state", ignore_errors=True)
        started = time.time()
        code = engine("solve")
        for which, where in (("all_f", target), ("all_b", target / "reverse")):  # the stage must not have run again
            assert (where / "labels.npz").read_bytes() == (source / which / "labels.npz").read_bytes(), "the Autofit stage ran again"
        result(name, code, started)


def table() -> None:
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "results").glob("*.json"))]
    header = ("variant", "pieces", "components", "identities", "open questions", "id. mixed", "id. impure", "id. fragments/person",
              "id. pair precision", "id. pair recall", "coverage", "2nd half: mixed", "impure", "pair recall")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        i, s = r["identity"], r["identity_second_half"]
        print(f"| {r['variant']} | {r['atoms']} | {r['components']} | {r['identities']} | {r['open_unknowns_total']} | "
              f"{i['mixed_labels']} | {i['impure']} | {i['fragments_per_person']} | {i['pair_precision']} | {i['pair_recall']} | "
              f"{i['coverage']} | {s['mixed_labels']} | {s['impure']} | {s['pair_recall']} |")
    for r in rows:
        print(r["variant"], "open questions by kind:", r["open_unknowns"])


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "copy":
        copy()
    elif command == "stage":
        stage()
    elif command == "run":
        run(sys.argv[2], sys.argv[3:])
    else:
        table()

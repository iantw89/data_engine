"""Bench for "an applied answer closes its question": the felix solve, decided again without touching the workspace.

Not a script of its own (see ``reproduce.py`` and ``measure.py``). Everything is read from the workspace and
written under ``C:\\data_engine_data\\_scratch\\reasks`` (``SCRATCH``):

* the engine database is copied (read-only connection + ``.backup()``) and only the copy is opened;
* the association is a kept one - the workspace's own (``solve_state/associated.pkl``: round 19 as it ran, with
  the Autofit evidence of that round) or the one of ``experiments/question_order`` (Autofit replayed forward and
  backward with the reviewer's answers as hints, which is what the next round will use) - or is computed here
  into a scratch file (``associate=True``; about 15 minutes for the felix hour);
* the swap check's appearance cue reads the embeddings the workspace holds and embeds nothing;
* ``swap_check.json`` and the like go to the scratch directory (``Workspace.round_dir`` is redirected).

``Bench.solve()`` runs what the solve stage runs after the association: identity, the unknowns of every kind the
stage owns, the swap check. It works with the code before and after the change (the baseline is run from a
``git archive`` of the parent commit with ``PYTHONPATH`` pointing at it).
"""
from __future__ import annotations

import json
import pickle
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRATCH = Path(r"C:\data_engine_data\_scratch\reasks")
REPLAY = Path("C:/data_engine_data/_scratch/autofit_replay")
WORKSPACES = {"felix": "felix_20251223173052_20251223183103",
              "golden": "golden_20250505071549_20250505080000@first600s"}
# evidence name -> (forward labels, backward labels or None, kept association or None), per workspace
EVIDENCE = {
    ("felix", "round19"): ("{ws}/evidence/autofit/labels.npz", None, "{ws}/solve_state/associated.pkl"),
    ("felix", "replay"): (str(REPLAY / "stage_felix/evidence/autofit/labels.npz"),
                          str(REPLAY / "stage_felix/evidence/autofit/reverse/labels.npz"),
                          r"C:\data_engine_data\_scratch\question_order\association_felix.pkl"),
    ("golden", "replay"): (str(REPLAY / "fixed_golden_forward/labels.npz"), str(REPLAY / "fixed_golden_reverse/labels.npz"),
                           r"C:\data_engine_data\_scratch\question_order\association_golden.pkl"),
}


def quiet(*_, **__):
    pass


def copy_database(workspace_root: Path, name: str) -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    target = SCRATCH / f"_db_{name}.sqlite3"
    for suffix in ("", "-wal", "-shm"):
        Path(str(target) + suffix).unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{workspace_root / 'engine.sqlite3'}?mode=ro", uri=True)
    copy = sqlite3.connect(str(target))
    source.backup(copy)
    source.close(), copy.close()
    return target


def setup(which: str = "felix", evidence: str = "round19", *, name: str = "bench", associate: str | None = None,
          apply_pending: bool = False, log=print) -> SimpleNamespace:
    """``associate``: a scratch file name; the association is computed with the code under test and kept there (read
    again when it exists). ``apply_pending``: the answered tasks that no round has applied yet are applied to the
    copy of the database first (what the next round would do)."""
    from data_engine import reid
    from data_engine.config import RECIPE
    from data_engine.db import Database
    from data_engine.engine import Context
    from data_engine.solve.pipeline import associate_and_refine, identify, unit_scene
    from data_engine.solve.scene import load_scene
    from data_engine.stages import solve as stage
    from data_engine.tasks.carry import flagged_unsure
    from data_engine.workspace import Workspace

    started = time.time()
    ws = Workspace(WORKSPACES[which])
    out = SCRATCH / f"out_{name}"
    out.mkdir(parents=True, exist_ok=True)
    ws.__dict__["db"] = Database(copy_database(ws.root, f"{which}_{name}"))
    ws.round_dir = lambda _number: out  # nothing of a round is written into the workspace
    context = Context(ws, ws.db.current_round(), "solve")
    context.log = lambda message, level="info": log(f"[solve] {message}")
    applied = 0
    if apply_pending:
        from data_engine.tasks.apply import apply_task_answer

        round_number = ws.db.current_round() + 1
        for task in ws.db.tasks(status="answered"):
            apply_task_answer(ws, task, round_number)
            ws.db.set_task_status(task["id"], "applied", applied_round=round_number)
            applied += 1
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    constraints, info = stage.load_constraints(context, scene)
    forward, backward, kept = (None if value is None else value.format(ws=ws.root) for value in EVIDENCE[(which, evidence)])
    constraints.external = stage.autofit_evidence(scene, Path(forward), Path(backward) if backward else None)
    stage.apply_image_answers(scene, constraints)
    units, unit_stats = unit_scene(scene, RECIPE, constraints)
    if associate:
        kept = SCRATCH / associate
        if kept.is_file():
            with open(kept, "rb") as handle:
                associated = pickle.load(handle)
        else:
            associated = associate_and_refine(units, RECIPE, constraints, step=2 if scene.T > 40000 else 1, log=log,
                                              unit_stats=unit_stats)
            with open(kept, "wb") as handle:
                pickle.dump(associated, handle, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        with open(kept, "rb") as handle:
            state = pickle.load(handle)
        associated = state["associated"] if isinstance(state, dict) else state
    recovered = stage.recovered_positions(context, units, associated)

    # Appearance, read only: the embeddings the workspace holds (swap check: evidence/appearance; link ranking:
    # evidence/appearance_links). Nothing is embedded; a detection without an embedding has none.
    names = [camera.camera for camera in scene.cameras]

    def table(directory: str):
        result = []
        for camera in names:
            slot = np.full(len(ws.detections.camera(camera).boxes), -1, np.int32)
            vectors = np.zeros((0, 1), np.float32)
            if (ws.path("evidence", directory) / f"{camera}.npz").is_file():
                held, vectors = reid.load_embeddings(ws.path("evidence", directory), camera)
                slot[held] = np.arange(len(held), dtype=np.int32)
                vectors = reid.l2_normalize(vectors)
            result.append((slot, vectors))
        return result

    tables = {}

    def embedder(_workspace, _cameras, _log=print, *, directory: str = "appearance", incremental: bool = False):
        def embed(_rows_by_camera):
            if directory not in tables:
                tables[directory] = table(directory)
            return tables[directory]
        return embed

    from data_engine import appearance

    appearance.embedder = embedder
    answered = ws.db.tasks(status="answered") + ws.db.tasks(status="applied")

    def solve(use: "stage.Constraints | None" = None) -> SimpleNamespace:
        """Identity, unknowns and swap check on the kept association, as ``stages/solve.run`` does them."""
        given = constraints if use is None else use
        solved = identify(units, associated, RECIPE, given, recovered=recovered, log=quiet)
        ranked = stage.rank_link_candidates(solved, embedder(ws, names, directory="appearance_links"), quiet)
        closed = {"closed": info["closed"]} if "closed" in info else {}  # (the code before the change has none)
        unknowns = stage.extract_unknowns(solved, info["resolved_keys"], ranked=ranked, avoid=flagged_unsure(answered),
                                          same=given.same, **closed)
        unknowns.update(stage.human_unknowns(solved, given))
        swaps = stage.swap_unknowns(context, scene, solved, given, info["resolved_keys"], recovered)
        unknowns["identity_swap"] = swaps["unknowns"]
        swap_check = json.loads((out / "swap_check.json").read_text(encoding="utf-8"))
        return SimpleNamespace(solved=solved, unknowns=unknowns, swaps=swaps, swap_check=swap_check, ranked=ranked)

    return SimpleNamespace(workspace=ws, context=context, scene=scene, units=units, associated=associated,
                           recovered=recovered, constraints=constraints, info=info, solve=solve, out=out,
                           applied=applied, seconds=time.time() - started, stage=stage)


def row_identity(solved) -> list[np.ndarray]:
    """Identity per raw row per camera (-1: none; single-camera components have none), as ``solution.npz`` has it."""
    from data_engine.stages.solve import multi_camera

    multi = multi_camera(solved.scene, solved.labels)
    out = []
    for camera in solved.scene.cameras:
        component = solved.labels.label[camera.index]
        out.append(np.where((component >= 0) & multi[np.clip(component, 0, None)],
                            solved.linked_track_of_label[np.clip(component, 0, None)], -1).astype(np.int32))
    return out


def key_rows(scene, keys) -> list[tuple[int, int]]:
    from data_engine.store import parse_det_key

    index = {camera.camera: camera for camera in scene.cameras}
    out = []
    for key in keys:
        try:
            camera, frame, det = parse_det_key(key)
            out.append((index[camera].index, index[camera].detections.row(frame, det)))
        except (KeyError, ValueError):
            pass
    return out


def still_open(db, unknowns: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The study's measure: unknowns that are open and whose subject has an applied task. kind -> [{subject, tasks}]."""
    applied: dict[str, list[int]] = {}
    for task in db.tasks(status="applied"):
        applied.setdefault(task["subject"], []).append(task["id"])
    found: dict[str, list[dict]] = {}
    for kind, items in unknowns.items():
        for item in items:
            if item["subject"] in applied:
                found.setdefault(kind, []).append({"subject": item["subject"], "tasks": applied[item["subject"]]})
    return found


def dump(bench: SimpleNamespace, result: SimpleNamespace, path: Path) -> dict:
    """What the measures need from one solve, independent of the code that solved (``run.py compare``)."""
    from data_engine.solve.pipeline import coverage_metrics
    from data_engine.stages.solve import multi_camera

    solved = result.solved
    blocked = [entry for entry in solved.association.solution.blocked if entry.get("source") == "human"]
    out = {"label": [np.asarray(label) for label in solved.labels.label],
           "identity_of_label": np.asarray(solved.linked_track_of_label),
           "multi": multi_camera(solved.scene, solved.labels),
           "unknowns": result.unknowns, "swap_summary": result.swaps["summary"],
           "swap_entries": [{k: entry.get(k) for k in ("kind", "status", "a", "b", "t", "machine_status", "human_same",
                                                         "anchor_keys", "reference_keys")}
                            for entry in result.swap_check["entries"]],
           "coverage": coverage_metrics(solved), "links": len(solved.links.accepted),
           "links_human": sum(1 for link in solved.links.accepted if link.get("source") == "human"),
           "links_held": list(solved.links.conflicts), "human_links_blocked": blocked,
           # which components a person's answer joined: with them a single-camera piece carries its identity
           # (stages/solve.identified); a dump of the code before the change has none and publishes none
           "human_links": [dict(link) for link in solved.links.accepted if link.get("source") == "human"]
           if hasattr(__import__("data_engine.stages.solve", fromlist=["x"]), "identified") else [],
           "human_links_applied": sum(1 for entry in solved.association.solution.accepted if entry.get("source") == "human"),
           "double_detections": [entry for entry in solved.association.solution.accepted if entry.get("double_detections")],
           "refused": [refused for event in solved.log for refused in event.get("merge_refused", [])],
           "database": str(bench.workspace.db.path), "workspace": bench.workspace.dataset_id}
    with open(path, "wb") as handle:
        pickle.dump(out, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def measures(dumped: dict) -> dict:
    """The discrepancy measures of a dumped solve, with the check of the code on the path (``answer_check``)."""
    from data_engine.db import Database
    from data_engine.stages.solve import answer_check
    from data_engine.workspace import Workspace

    ws = Workspace(dumped["workspace"])
    db = Database(Path(dumped["database"]))
    names = sorted({key.split("/")[0] for row in db.constraints() for key in row["a"] + row["b"] if key.count("/") == 2})
    from data_engine.solve.scene import load_sync

    cameras = [SimpleNamespace(camera=name, index=index, detections=ws.detections.camera(name))
               for index, name in enumerate(load_sync(ws)[0])]
    scene = SimpleNamespace(cameras=cameras)
    labels = SimpleNamespace(label=dumped["label"],
                             next_label=lambda: max((int(label.max()) for label in dumped["label"] if len(label)), default=-1) + 1)
    solved = SimpleNamespace(labels=labels, identity_of_label=dumped["identity_of_label"],
                             links=SimpleNamespace(accepted=dumped.get("human_links", [])))
    return answer_check(db, scene, solved, dumped["unknowns"])


if __name__ == "__main__":
    sys.exit("not a script: see run.py")

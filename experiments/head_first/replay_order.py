"""Measurement 3a (felix): does answering the HEAD re-identification questions first make the TAIL ones easier?

    python experiments/head_first/replay_order.py felix|golden <round size> [<round size> ...]

The bench of ``experiments/question_order`` (its association is read from
``<scratch of question_order>/association_<bench>.pkl``, never rewritten; the database copy goes to this experiment's
scratch): the recording associated once with every answer except the re-identification answers; only identity is
decided again after each round of answers. The record (felix: what the reviewer's answers imply; golden: the
reference) answers what it can, exactly as in ``question_order/simulate.py``.

A question is HEAD when the track it is about (the later component) holds >= 100 head detections (clear view, seen by
2+ cameras in the latest solution; ``common``) and they are >= 50% of its detections; otherwise TAIL.

Orders compared (within a round the first <round size> answerable questions are answered):
  volume       the engine's order (detections of the track in question)
  head_first   head questions first (by volume), tail questions only when no head question can be answered
  tail_first   the reverse

Per round: open head / tail questions, their feasible candidates (earlier tracks that could be the person), answers
given to head / tail questions, identities. Tail questions that disappear without being answered were settled by
other answers. One JSON line per round to <scratch>/replay_<bench>.jsonl; table in <scratch>/report_replay_<bench>.txt.
"""
from __future__ import annotations

import copy
import json
import pickle
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "question_order"))
import common  # noqa: E402
import simulate  # noqa: E402  (BENCH, REID, constants only; its setup() writes into its own scratch and is not used)

from data_engine import reid  # noqa: E402
from data_engine.config import RECIPE  # noqa: E402
from data_engine.db import Database  # noqa: E402
from data_engine.engine import Context  # noqa: E402
from data_engine.evaluation import load_reference  # noqa: E402
from data_engine.solve.pipeline import _atom_pairs, identify, unit_scene  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.stages import solve as stage  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402
from data_engine.tasks.carry import flagged_unsure  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

ASSOCIATION = Path(r"C:\data_engine_data\_scratch\question_order")


def quiet(*_, **__):
    pass


def setup(which: str) -> SimpleNamespace:
    """``question_order/simulate.setup`` with this experiment's scratch for the database copy; the association
    is read from the question-order cache (it must exist: computing it takes about 15 minutes for felix)."""
    ws = Workspace(simulate.BENCH[which][0])
    db_copy = common.SCRATCH / f"_bench_db_{which}.sqlite3"
    db_copy.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    target = sqlite3.connect(str(db_copy))
    source.backup(target)
    source.close(), target.close()
    ws.__dict__["db"] = Database(db_copy)
    context = Context(ws, 0, "solve")
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    index = {camera.camera: camera for camera in scene.cameras}

    def rows(keys):
        return [(index[camera].index, index[camera].detections.row(frame, det))
                for camera, frame, det in (parse_det_key(key) for key in keys)]

    full, info_full = stage.load_constraints(context, scene)
    evidence = stage.autofit_evidence(scene, *simulate.BENCH[which][1:])
    full.external = evidence
    stage.apply_image_answers(scene, full)
    units, unit_stats = unit_scene(scene, RECIPE, full)
    with open(ASSOCIATION / f"association_{which}.pkl", "rb") as handle:
        associated = pickle.load(handle)
    recovered = stage.recovered_positions(context, units, associated)
    answered = ws.db.tasks(status="answered") + ws.db.tasks(status="applied")
    avoid = flagged_unsure(answered)
    connection = sqlite3.connect(str(db_copy))
    connection.execute(f"update constraints set active=0 where active=1 and {simulate.REID}")
    connection.commit(), connection.close()
    ws.__dict__["db"] = Database(db_copy)
    base, info_base = stage.load_constraints(Context(ws, 0, "solve"), scene)
    base.external = evidence
    out_dir = ws.path("evidence", "appearance_links")
    table = []
    for camera in scene.cameras:  # the engine's embeddings, read only
        slot = np.full(len(ws.detections.camera(camera.camera).boxes), -1, np.int32)
        vectors = np.zeros((0, 1), np.float32)
        if (out_dir / f"{camera.camera}.npz").is_file():
            held, vectors = reid.load_embeddings(out_dir, camera.camera)
            slot[held] = np.arange(len(held), dtype=np.int32)
            vectors = reid.l2_normalize(vectors)
        table.append((slot, vectors))

    def solve(constraints, resolved):
        solved = identify(units, associated, RECIPE, constraints, recovered=recovered, log=quiet)
        ranked = stage.rank_link_candidates(solved, lambda _: table, quiet)
        unknowns = stage.extract_unknowns(solved, resolved, ranked=ranked, avoid=avoid, same=constraints.same)
        return solved, ranked, [u for u in unknowns["identity_link"] if "policy" not in u["detail"]], unknowns

    return SimpleNamespace(workspace=ws, scene=scene, units=units, associated=associated, full=full, info_full=info_full,
                           base=base, info_base=info_base, solve=solve, rows=rows)


def main() -> None:
    which = sys.argv[1]
    sizes = [int(x) for x in sys.argv[2:]] or [10]
    started = time.time()
    s = setup(which)
    labels = s.associated.labels
    # head detections per component (component numbers are fixed: only identity is decided again)
    table = common.detection_table(which)
    dirs = common.round_dirs(which)
    final = common.round_view(which, dirs[-1], table)
    head = table["clear"] & common.head_mask(which, table, final)
    if which == "golden":
        head = table["clear"] & final["multi"]  # every detection, not only the labelled frames
    n_comp = max(int(np.max(lab)) for lab in labels.label if len(lab)) + 1
    comp_total = np.zeros(n_comp, np.int64)
    comp_head = np.zeros(n_comp, np.int64)
    for camera in s.scene.cameras:
        sel = np.flatnonzero(table["cam"] == camera.index)
        lab = np.asarray(labels.label[camera.index])[table["row"][sel]]
        ok = lab >= 0
        np.add.at(comp_total, lab[ok], 1)
        np.add.at(comp_head, lab[ok], head[sel][ok].astype(np.int64))

    def is_head(q) -> bool:
        c = q["detail"]["component"]
        return comp_head[c] >= 100 and comp_head[c] >= 0.5 * comp_total[c]

    last, _, _, _ = s.solve(s.full, s.info_full["resolved_keys"])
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
        spans: dict[int, list[tuple[int, int]]] = {}
        for summary in (x for x in last.summaries if x is not None):
            spans.setdefault(int(final_identity[summary.label]), []).append((summary.t_first, summary.t_last))
        atom_label = {atom: label for label, atoms in labels.members().items() for atom in atoms}
        said_different = set()
        for a, b in _atom_pairs(s.full.different, labels.atom):
            if a in atom_label and b in atom_label:
                x, y = int(final_identity[atom_label[a]]), int(final_identity[atom_label[b]])
                said_different.update({(x, y), (y, x)})

        def truth(later: int, earlier: int) -> str:
            x, y = int(final_identity[later]), int(final_identity[earlier])
            if x == y:
                return "same"
            if (x, y) in said_different:
                return "different"
            together = any(a0 <= b1 and b0 <= a1 for a0, a1 in spans.get(x, []) for b0, b1 in spans.get(y, []))
            return "different" if together else "unknown"

    def verdicts(q):
        found = [truth(q["detail"]["component"], c["component"]) for c in q["detail"]["candidates"]]
        return found if "same" in found or "unknown" not in found else None

    log_path = common.SCRATCH / f"replay_{which}.jsonl"
    log_path.unlink(missing_ok=True)
    print(f"bench ready in {time.time() - started:.0f} s", flush=True)
    summary = []
    for size in sizes:
        for policy in ("volume", "head_first", "tail_first"):
            constraints = copy.copy(s.base)
            constraints.same, constraints.different = list(s.base.same), list(s.base.different)
            constraints.across_time = list(s.base.across_time)
            resolved = set(s.info_base["resolved_keys"])
            asked = Counter()
            answered_subjects: set[str] = set()
            round_number = 0
            start_tail = None
            history = []
            while True:
                solved, ranked, questions, _ = s.solve(constraints, resolved)
                heads = [q for q in questions if is_head(q)]
                tails = [q for q in questions if not is_head(q)]
                answerable = [(q, v) for q in questions for v in [verdicts(q)] if v is not None]
                ans_head = sum(1 for q, _ in answerable if is_head(q))
                record = {"policy": policy, "size": size, "round": round_number, "asked_head": asked["head"],
                          "asked_tail": asked["tail"], "open_head": len(heads), "open_tail": len(tails),
                          "feasible_head": int(sum(q["detail"].get("feasible_candidates", 0) for q in heads)),
                          "feasible_tail": int(sum(q["detail"].get("feasible_candidates", 0) for q in tails)),
                          "answerable_head": ans_head, "answerable_tail": len(answerable) - ans_head,
                          "tail_subjects": sorted(q["subject"] for q in tails),
                          "answered_subjects": sorted(answered_subjects),
                          "identities": len({int(solved.linked_track_of_label[x.label]) for x in solved.summaries
                                             if x is not None and x.n_measured >= 5})}
                if start_tail is None:
                    start_tail = record
                history.append(record)
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps({k: v for k, v in record.items() if k not in ("tail_subjects", "answered_subjects")}), flush=True)
                if not answerable:
                    break
                if policy == "volume":
                    key = lambda item: (-item[0]["severity"], item[0]["subject"])
                elif policy == "head_first":
                    key = lambda item: (not is_head(item[0]), -item[0]["severity"], item[0]["subject"])
                else:
                    key = lambda item: (is_head(item[0]), -item[0]["severity"], item[0]["subject"])
                answerable.sort(key=key)
                for q, found in answerable[:size]:
                    detail = q["detail"]
                    reference = s.rows(detail["reference_keys"])
                    for candidate, verdict in zip(detail["candidates"], found):
                        pair = (reference, s.rows(candidate["keys"]))
                        if verdict == "same":
                            constraints.same.append(pair)
                            constraints.across_time.append(pair)
                        elif verdict == "different":
                            constraints.different.append(pair)
                    if "same" not in found and int(detail.get("feasible_candidates", 0)) <= len(detail["candidates"]):
                        resolved.update(detail["reference_keys"])
                    asked["head" if is_head(q) else "tail"] += 1
                    answered_subjects.add(q["subject"])
                round_number += 1
            # when the head questions the record can answer were all answered (head_first), the tail as it stood
            summary.append((policy, size, history))
    lines = [f"# Head-first replay of re-identification questions ({which})", "",
             "| Order | round size | answers (head / tail) | rounds | at the start: open head / tail, feasible per tail question | "
             "when no head question is answerable any more: open tail, feasible per tail question, tail answers so far | end: open head / tail | identities |",
             "|---|---|---|---|---|---|---|---|"]
    for policy, size, history in summary:
        first, end = history[0], history[-1]
        moment = next((h for h in history if h["answerable_head"] == 0), end)
        lines.append(f"| {policy} | {size} | {end['asked_head']} / {end['asked_tail']} | {len(history) - 1} | "
                     f"{first['open_head']} / {first['open_tail']}, {first['feasible_tail'] / max(first['open_tail'], 1):.1f} | "
                     f"{moment['open_tail']}, {moment['feasible_tail'] / max(moment['open_tail'], 1):.1f}, {moment['asked_tail']} | "
                     f"{end['open_head']} / {end['open_tail']} | {end['identities']} |")
    common.write_report(f"report_replay_{which}.txt", lines + settled_lines(summary))


def settled_lines(summary) -> list[str]:
    """Tail questions that disappeared without being answered, per order, by the end of the run."""
    out = [""]
    for policy, size, history in summary:
        first = set(history[0]["tail_subjects"])
        end = history[-1]
        gone = first - set(end["tail_subjects"]) - set(end["answered_subjects"])
        answered_tail = len(first & set(end["answered_subjects"]))
        out.append(f"{policy}, round size {size}: of {len(first)} tail questions at the start, {answered_tail} were answered "
                   f"and {len(gone)} disappeared without an answer (settled by other answers, or their anchor changed).")
    return out


def report_from_log(which: str) -> None:
    """Rebuild the report from <scratch>/replay_<bench>.jsonl without running the bench again."""
    runs: dict[tuple, list] = {}
    for line in (common.SCRATCH / f"replay_{which}.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        runs.setdefault((record["policy"], record["size"]), []).append(record)
    summary = [(policy, size, history) for (policy, size), history in runs.items()]
    text = (common.SCRATCH / f"report_replay_{which}.txt").read_text(encoding="utf-8").splitlines()
    table = [line for line in text if line.startswith(("#", "|"))]
    common.write_report(f"report_replay_{which}.txt", [table[0], ""] + table[1:] + settled_lines(summary))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "report":
        report_from_log(sys.argv[1])
    else:
        main()

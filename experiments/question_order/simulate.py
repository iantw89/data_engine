"""Does the ORDER of re-identification questions change how many a reviewer has to answer?

    python experiments/question_order/simulate.py felix|golden <name> <policy>:<round size> [...]

felix: a reviewer is simulated from what the felix reviewer already said. The recording is associated once, with
all answers and the Autofit evidence of both passes (kept in <scratch>/association_<bench>.pkl); after that
only identity is decided again, which is all a re-identification answer changes. Start: no re-identification
answer. Then, round by round: the open re-identification questions are ordered by a policy, the first
<round size> the record can answer are answered, identity is decided again. Results: REPORT.md.

What the record knows about a pair of tracks (later track L, earlier track E):
  same        L and E are one identity in the last solve (with all answers);
  different   a reviewer called detections of the two identities different people, or the two identities are
              tracked at the same time;
  unknown     neither. A question with an unknown candidate and no "same" cannot be answered from the record
              and is never asked (it stays open, and its candidates stay in contention).

golden: the reference says who every detection is, so every question can be answered: a track is the person
most of its detections show ("same" / "different"; a track without reference detections is unknown).

Policies:
  volume             the engine's order: detections of the track in question
  contention         volume + the expected volume of OTHER questions the answer takes a candidate away from
                     (an earlier track can be continued by one later track only); expectation over the
                     candidates with probability from the ranking score
  contention_oracle  the same with the true answer instead of the expectation (an upper bound for it)
  random:<seed>      random order

Nothing is written to the workspace. One JSON line per round goes to <scratch>/<name>.jsonl.
"""
from __future__ import annotations

import copy
from collections import Counter
import json
import math
import pickle
import random
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine import reid  # noqa: E402
from data_engine.config import RECIPE  # noqa: E402
from data_engine.db import Database  # noqa: E402
from data_engine.engine import Context  # noqa: E402
from data_engine.evaluation import load_reference  # noqa: E402
from data_engine.solve.pipeline import _atom_pairs, associate_and_refine, identify, unit_scene  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.stages import solve as stage  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402
from data_engine.tasks.carry import flagged_unsure  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path(r"C:\data_engine_data\_scratch\question_order")
STORE = Path("C:/Users/iantw/git/data_management/data/labels")
REPLAY = Path("C:/data_engine_data/_scratch/autofit_replay")
# Workspace, and Autofit as the engine replays it since 2026-11-21 (forward and backward; felix: with all
# reviewer answers as hints).
BENCH = {
    "felix": ("felix_20251223173052_20251223183103", REPLAY / "stage_felix/evidence/autofit/labels.npz",
              REPLAY / "stage_felix/evidence/autofit/reverse/labels.npz"),
    "golden": ("golden_20250505071549_20250505080000@first600s", REPLAY / "fixed_golden_forward/labels.npz",
               REPLAY / "fixed_golden_reverse/labels.npz"),
}
REID = "source='human' and kind in ('same', 'different', 'undeterminable') and json_extract(detail, '$.task_type') = 'reidentify'"


def quiet(*_, **__):
    pass


def setup(which: str, name: str) -> SimpleNamespace:
    """The felix scene with the last solve's association, the constraints with and without the
    re-identification answers, and ``solve(constraints, resolved keys)`` that decides identity again."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ws = Workspace(BENCH[which][0])
    db_copy = SCRATCH / f"_db_{which}_{name}.sqlite3"
    db_copy.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    target = sqlite3.connect(str(db_copy))
    source.backup(target)
    source.close(), target.close()
    ws.__dict__["db"] = Database(db_copy)
    context = Context(ws, 0, "solve")
    started = time.time()
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    index = {camera.camera: camera for camera in scene.cameras}

    def rows(keys):
        out = []
        for key in keys:
            camera, frame, det = parse_det_key(key)
            out.append((index[camera].index, index[camera].detections.row(frame, det)))
        return out

    full, info_full = stage.load_constraints(context, scene)
    evidence = stage.autofit_evidence(scene, *BENCH[which][1:])
    full.external = evidence
    stage.apply_image_answers(scene, full)
    units, unit_stats = unit_scene(scene, RECIPE, full)
    kept = SCRATCH / f"association_{which}.pkl"
    if kept.is_file():
        with open(kept, "rb") as handle:
            associated = pickle.load(handle)
    else:  # about 15 minutes for the felix hour; every run of this experiment shares it
        associated = associate_and_refine(units, RECIPE, full, step=2 if scene.T > 40000 else 1,
                                          log=lambda message, *_, **__: print(message, flush=True), unit_stats=unit_stats)
        with open(kept, "wb") as handle:
            pickle.dump(associated, handle, protocol=pickle.HIGHEST_PROTOCOL)
    recovered = stage.recovered_positions(context, units, associated)
    answered = ws.db.tasks(status="answered") + ws.db.tasks(status="applied")
    avoid = flagged_unsure(answered)
    connection = sqlite3.connect(str(db_copy))
    removed = connection.execute(f"select kind, count(*) from constraints where active=1 and {REID} group by 1").fetchall()
    connection.execute(f"update constraints set active=0 where active=1 and {REID}")
    connection.commit(), connection.close()
    ws.__dict__["db"] = Database(db_copy)
    base, info_base = stage.load_constraints(Context(ws, 0, "solve"), scene)
    base.external = evidence

    out_dir = ws.path("evidence", "appearance_links")
    names = [camera.camera for camera in scene.cameras]
    table = []
    for camera in names:  # the embeddings the engine has, read only: nothing new is embedded here
        slot = np.full(len(ws.detections.camera(camera).boxes), -1, np.int32)
        vectors = np.zeros((0, 1), np.float32)
        if (out_dir / f"{camera}.npz").is_file():
            held, vectors = reid.load_embeddings(out_dir, camera)
            slot[held] = np.arange(len(held), dtype=np.int32)
            vectors = reid.l2_normalize(vectors)
        table.append((slot, vectors))

    def embed(_rows_by_camera):
        return table

    def solve(constraints, resolved):
        solved = identify(units, associated, RECIPE, constraints, recovered=recovered, log=quiet)
        ranked = stage.rank_link_candidates(solved, embed, quiet)
        unknowns = stage.extract_unknowns(solved, resolved, ranked=ranked, avoid=avoid, same=constraints.same)
        questions = [u for u in unknowns["identity_link"] if "policy" not in u["detail"]]
        return solved, ranked, questions, unknowns

    return SimpleNamespace(workspace=ws, scene=scene, units=units, associated=associated, recovered=recovered, full=full,
                           info_full=info_full, base=base, info_base=info_base, solve=solve, rows=rows,
                           removed=dict(removed), seconds=time.time() - started)


def main() -> None:
    which, name = sys.argv[1], sys.argv[2]
    runs = [(spec.rsplit(":", 1)[0], int(spec.rsplit(":", 1)[1])) for spec in sys.argv[3:]]
    s = setup(which, name)
    associated, full, info_full, base, info_base, solve, rows = s.associated, s.full, s.info_full, s.base, s.info_base, s.solve, s.rows
    removed, started = s.removed, time.time() - s.seconds

    # ---- the record: the last solve, with every answer
    last, _, last_questions, _ = solve(full, info_full["resolved_keys"])
    labels = associated.labels
    if which == "golden":
        # The reference says who every detection is: a track is the person most of its detections show.
        reference = load_reference(s.scene, STORE, BENCH[which][0].split("@")[0])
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
        for a, b in _atom_pairs(full.different, labels.atom):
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

    def eligible_identities(solved) -> int:
        return len({int(solved.linked_track_of_label[s.label]) for s in solved.summaries if s is not None and s.n_measured >= 5})

    def verdicts(question) -> list[str] | None:
        detail = question["detail"]
        found = [truth(detail["component"], candidate["component"]) for candidate in detail["candidates"]]
        return found if "same" in found or "unknown" not in found else None

    def scores(policy: str, solved, ranked, questions) -> dict[str, float]:
        if policy == "volume":
            return {q["subject"]: q["severity"] for q in questions}
        if policy.startswith("random"):
            rng = random.Random(int(policy.split(":")[1]) + len(questions))
            return {q["subject"]: rng.random() for q in questions}
        identity = solved.linked_track_of_label
        ends = {end["component"]: end for end in solved.links.open_ends if end["end"] == "start"}
        feasible, severity = {}, {}
        for q in questions:
            later = q["detail"]["component"]
            options = ranked.get(later) or ends.get(later, {}).get("candidates", [])
            feasible[later] = [(option["component"], int(identity[option["component"]]), float(option.get("score", 0.0)))
                               for option in options]
            severity[later] = q["severity"]
        listed: dict[int, set[int]] = {}
        for later, options in feasible.items():
            for _, who, _ in options:
                listed.setdefault(who, set()).add(later)

        def knock_on(who: int, asking: int) -> float:
            """Volume of the other questions that lose this candidate, each by its share of that question."""
            return sum(severity[other] / len({w for _, w, _ in feasible[other]}) for other in listed.get(who, ()) if other != asking)

        result = {}
        for q in questions:
            later = q["detail"]["component"]
            options = feasible[later]
            if policy == "contention_oracle":
                gain = sum(knock_on(who, later) for who in {who for component, who, _ in options if truth(later, component) == "same"})
            else:
                weights = [math.exp(min(score, 20.0)) for _, _, score in options]
                total = 1.0 + sum(weights)  # 1.0: "none of these"
                gain = sum(weight / total * knock_on(who, later) for (_, who, _), weight in zip(options, weights))
            result[q["subject"]] = q["severity"] + gain
        return result

    print(f"loaded in {time.time() - started:.0f} s; removed re-identification answers {removed}; last solve: "
          f"{eligible_identities(last)} identities, {len(last_questions)} open re-identification questions", flush=True)
    log_path = SCRATCH / f"{which}_{name}.jsonl"
    for policy, size in runs:
        constraints = copy.copy(base)
        constraints.same, constraints.different = list(base.same), list(base.different)
        constraints.across_time = list(base.across_time)
        resolved = set(info_base["resolved_keys"])
        asked = said_same = said_none = round_number = 0
        while True:
            tick = time.time()
            solved, ranked, questions, unknowns = solve(constraints, resolved)
            answerable = [(q, v) for q in questions for v in [verdicts(q)] if v is not None]
            sources: dict[str, int] = {}
            for link in solved.links.accepted:
                sources[link["source"]] = sources.get(link["source"], 0) + 1
            listed: dict[int, int] = {}
            for q in questions:
                for who in {c["identity"] for c in q["detail"]["candidates"]}:
                    listed[who] = listed.get(who, 0) + 1
            record = {"run": name, "policy": policy, "round_size": size, "round": round_number, "asked": asked,
                      "said_same": said_same, "said_none": said_none, "open_questions": len(questions),
                      "open_volume": int(sum(q["severity"] for q in questions)), "answerable": len(answerable),
                      "identities": eligible_identities(solved), "links": sources,
                      "feasible_candidates": int(sum(q["detail"].get("feasible_candidates", 0) for q in questions)),
                      "feasible": {q["subject"]: int(q["detail"].get("feasible_candidates", 0)) for q in questions},
                      "open_other": {kind: len(items) for kind, items in unknowns.items() if kind != "identity_link"},
                      "questions_sharing_a_shown_candidate": sum(
                          1 for q in questions if any(listed[c["identity"]] > 1 for c in q["detail"]["candidates"])),
                      "seconds": round(time.time() - tick, 1)}
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps({key: value for key, value in record.items() if key != "feasible"}), flush=True)
            if not answerable:
                break
            order = scores(policy, solved, ranked, questions)
            answerable.sort(key=lambda item: (-order[item[0]["subject"]], item[0]["subject"]))
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"run": name, "policy": policy, "round_size": size, "round": round_number,
                                         "answered": [q["subject"] for q, _ in answerable[:size]]}) + chr(10))
            for question, found in answerable[:size]:
                detail = question["detail"]
                reference = rows(detail["reference_keys"])
                for candidate, verdict in zip(detail["candidates"], found):
                    pair = (reference, rows(candidate["keys"]))
                    if verdict == "same":
                        constraints.same.append(pair)
                        constraints.across_time.append(pair)
                    elif verdict == "different":
                        constraints.different.append(pair)
                if "same" in found:
                    said_same += 1
                else:
                    said_none += 1
                    if int(detail.get("feasible_candidates", 0)) <= len(detail["candidates"]):
                        resolved.update(detail["reference_keys"])  # no candidate is left: "someone not tracked before"
                asked += 1
            round_number += 1


if __name__ == "__main__":
    main()

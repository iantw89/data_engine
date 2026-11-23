"""The conflict questions of felix round 21, built with the code under test on a copy of the database."""
import json
import sys

WT = "C:/data_engine_data/_scratch/wt_conflict"
sys.path.insert(0, WT + "/src")
sys.path.insert(0, WT + "/experiments/reasks")
import bench  # noqa: E402

from data_engine.stages import tasks as stage_tasks  # noqa: E402
from data_engine.tasks.apply import outcome  # noqa: E402
from data_engine.web.validate import validate_answer  # noqa: E402

bench.EVIDENCE[("felix", "r21")] = ("{ws}/evidence/autofit/labels.npz", "{ws}/evidence/autofit/reverse/labels.npz",
                                    "{ws}/solve_state/associated.pkl")
b = bench.setup("felix", "r21", name="conflict", log=lambda *a, **k: None)
print("set up in", round(b.seconds), "s", flush=True)
result = b.solve()
reported = result.unknowns["answer_conflict"]
conflicts = b.stage.answer_conflicts(b.workspace.db.constraints(), b.scene, result.solved, reported)
print(len(reported), "reported by the solver ->", len(conflicts), "unknowns;",
      sum(1 for u in conflicts if not u["detail"].get("not_askable")), "can be asked", flush=True)
result.unknowns["answer_conflict"] = conflicts
head = b.stage.head_measure(b.context, result.solved, result.unknowns, b.constraints)
print("head measure:", {k: head[k] for k in ("settled_share", "people") if k in (head or {})}, flush=True)
out = []
for unknown in conflicts:
    detail = unknown["detail"]
    print("\n==", unknown["subject"], "severity", unknown["severity"], "head", detail.get("head"))
    if detail.get("not_askable"):
        print("   not asked:", detail["not_askable"])
        continue
    task_type, payload = stage_tasks.contradiction_task(b.context, unknown)
    print("  ", payload["title"])
    print("  ", payload["question"])
    for group in payload["panel_groups"]:
        print("   ", group["caption"], [(p["label"], p["highlight"][0]) for p in group["panels"]])
    for option in payload["options"]:
        answer = validate_answer(payload["ui"], payload, {"choice": option["value"]})
        said = outcome({"id": 1, "type": task_type, "subject": unknown["subject"], "payload": payload, "answer": answer})
        print("   ", option["hotkey"], option["label"], "->", [(c["kind"], c["a"], c["b"][:3], len(c["b"])) for c in said["constraints"]])
    out.append({"subject": unknown["subject"], "payload": payload})
json.dump(out, open("C:/data_engine_data/_scratch/conflict_rehearsal.json", "w"), indent=1, default=int)

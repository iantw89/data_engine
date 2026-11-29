"""Publication's write-back: the recording's CONFIRMED alignment generation and calibration decision go back to
data_management when the label set is published (owner, 2026-11-28: "... then written back to data_management when we
publish the label set").

Publication itself stays refused in code (``de2.publish.publish`` raises ``Refused('publish.drafts_only')`` while
``publish.PUBLISH_ENABLED`` is False); it calls ``write_back`` after publishing, so this is wired but unreachable until
then. ``write_back`` refuses data_management's real stores unless ``real=True`` (publication's own call) and runs
``workers/writeback_dm.py`` in data_management's interpreter, which calls:

* ``data_management.alignment_store.save_alignment(StoredAlignment(status="human_confirmed", checkpoints=...),
  store_dir=<label store>)`` - the range's app-review ``frame_alignment`` label set;
* ``data_management.calibration_store.register_calibration(dataset, <decided calibration>, produced_by, reasons,
  provenance, replace=True, root=<calibration store>)`` - only when the decision changed a camera.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .core import WORKERS, Pipeline, child_env, read_json, run_process, write_json


class Refused(RuntimeError):
    def __init__(self, code: str, **values):
        super().__init__(code)
        self.code, self.values = code, values


def plan(p: Pipeline) -> dict:
    """What would be written: built only from the confirmed generation and the confirmed calibration decision that
    the State uses (source.json), never from a pending or proposed one."""
    from data_engine.dataset import parse_dataset_id
    src = p.source()
    gen = src.get("alignment_generation")
    if not gen:
        raise Refused("writeback.no_alignment")
    if (src.get("pending") or {}):
        raise Refused("writeback.pending_generation")
    status = read_json(Path(gen["dir"]) / "status.json") or {}
    if status.get("state") not in ("confirmed", "superseded") or not all(
            v.get("state") == "confirmed" for cam in status.get("segments", {}).values() for v in cam.values()):
        raise Refused("writeback.not_confirmed")
    payload = read_json(Path(gen["alignment_json"]))
    cameras = list(payload["cameras"])
    mn = min(payload["offsets"].values())
    offsets = {c: int(v) - mn for c, v in payload["offsets"].items()}
    running, checkpoints = dict(payload["offsets"]), []
    for cp in sorted(payload["checkpoints"], key=lambda c: c["aligned_index"]):
        running.update({c: int(v) for c, v in cp["offsets"].items()})
        common = int(cp["aligned_index"]) + mn
        checkpoints.append({"common_t": common, "time_model": "frames",
                            "native_offsets": {c: int(v) - mn for c, v in running.items()},
                            "cameras": {c: int(cp["aligned_index"]) + int(v) for c, v in running.items()},
                            "notes": f"de2 alignment generation {gen['generation']}: segment boundary"})
    scene, start, end = parse_dataset_id(p.source_dataset)
    statements = [s for s in _statements(p) if s.get("gen") == gen["generation"]]
    alignment = {"scene": scene, "start": start, "end": end, "camera_ids": cameras, "native_offsets": offsets,
                 "sample_fps": payload["nominal_fps"], "checkpoints": checkpoints,
                 "method": f"de2 alignment generation {gen['generation']} (data_management alignment_propose + "
                           "alignment_verify; confirmed per camera and segment in the Data Engine)",
                 "notes": "confirmed by " + ", ".join(sorted({s["by"] for s in statements})) if statements else ""}
    cal = None
    decision = src.get("calibration_decision") or {}
    if src.get("calibration"):
        note = (read_json(Path(src["calibration"]["path"])) or {}).get("data_engine") or {}
        changed = {c: v for c, v in (note.get("cameras") or {}).items() if v.get("applied") in ("corrected", "excluded")}
        cal = {"path": src["calibration"]["path"], "store": bool(changed), "excluded": note.get("excluded_cameras"),
               "produced_by": "de2 calibration decision",
               "reasons": {str(v["calibration_id"]): {"camera": c, **{k: v.get(k) for k in (
                   "status", "median_shift_px", "rotation_deg", "residual_px", "applied", "decided_by", "statement")}}
                   for c, v in changed.items()},
               "provenance": {"workspace": p.dataset, "decision": decision}}
    return {"dataset": p.source_dataset, "alignment": alignment, "calibration": cal, "generation": gen["generation"]}


def _statements(p: Pipeline) -> list:
    from .alignment import statements
    return statements(p)


def _real_stores() -> tuple[Path, Path]:
    from data_engine.config import load_site
    dm = load_site().repo("data_management")
    return (dm / "data" / "labels").resolve(), (dm / "data" / "calibrations").resolve()


def write_back(p: Pipeline, labels_store: Path, calibration_store: Path | None = None, *, real: bool = False,
               interpreter: Path | None = None) -> dict:
    """Write the plan into the given stores (data_management's interpreter). The real stores only with ``real``."""
    labels_store = Path(labels_store).resolve()
    calibration_store = Path(calibration_store).resolve() if calibration_store is not None else None
    real_labels, real_cal = _real_stores()
    if not real and (labels_store == real_labels or calibration_store == real_cal):
        raise Refused("writeback.real_store")
    value = plan(p)
    if interpreter is None:
        from data_engine.config import load_site
        interpreter = load_site().interpreter("data_management")
    with tempfile.TemporaryDirectory(prefix="de2_writeback_") as tmp:
        plan_path = Path(tmp) / "plan.json"
        write_json(plan_path, value)
        cmd = [interpreter, WORKERS / "writeback_dm.py", "--plan", plan_path, "--labels-store", labels_store]
        if calibration_store is not None:
            cmd += ["--calibration-store", calibration_store]
        env = child_env()
        env.pop("PYTHONPATH", None)
        log = p.dir / "logs" / "writeback.log"
        code, last = run_process(cmd, log, 600, env=env)
        if code != 0:
            raise RuntimeError(f"write-back failed (exit {code}): {last}")
        lines = [x for x in log.read_text(encoding="utf-8").splitlines() if x.startswith("{")]
    result = json.loads(lines[-1])
    return {"plan": value, "written": result}

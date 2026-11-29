"""Publication's write-back: the recording's CONFIRMED alignment generation and calibration decision go back to
data_management when the label set is published (owner, 2026-11-28: "... then written back to data_management when we
publish the label set").

Publication itself stays refused in code (``de2.publish.publish`` raises ``Refused('publish.drafts_only')`` while
``publish.PUBLISH_ENABLED`` is False); it calls ``write_back`` after publishing, so this is wired but unreachable until
then. ``write_back`` refuses data_management's real stores unless ``real=True`` (publication's own call) and runs
``workers/writeback_dm.py`` in data_management's interpreter, which makes data_management's one call for it:
``label_sets.alignment_record.save_confirmed(dataset, Alignment.from_dict(<generation's alignment.json>),
clocks=, frame_indices= (the generation's timeline.npz), confirmed_by=, confirmed_at=, evidence={generation,
statements, sync table digest, library commit}, calibration={path, produced_by, reasons, provenance, excluded} - only
when the decision changed a camera - store_dir=, calibration_root=)``.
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
    src = p.source()
    gen = src.get("alignment_generation")
    if not gen:
        raise Refused("writeback.no_alignment")
    if (src.get("pending") or {}):
        raise Refused("writeback.pending_generation")
    d = Path(gen["dir"])
    status = read_json(d / "status.json") or {}
    from .alignment import is_legacy
    if is_legacy(status):  # an earlier aligner's generation cannot be stored as the library's Alignment
        raise Refused("writeback.legacy_generation")
    if not status.get("stretches") or not all(v.get("state") == "confirmed" for v in status["stretches"].values()):
        raise Refused("writeback.not_confirmed")
    said = [s for s in _statements(p) if s.get("gen") == gen["generation"]]
    confirmed_by = sorted({v["by"] for v in status["stretches"].values() if v.get("by")})
    confirmed_at = max(v["at"] for v in status["stretches"].values() if v.get("at"))
    notes = sorted({str((s.get("shown") or {}).get("note")) for s in said if (s.get("shown") or {}).get("note")})
    cal = None
    decision = src.get("calibration_decision") or {}
    if src.get("calibration"):
        note = (read_json(Path(src["calibration"]["path"])) or {}).get("data_engine") or {}
        changed = {c: v for c, v in (note.get("cameras") or {}).items() if v.get("applied") in ("corrected", "excluded")}
        if changed:
            cal = {"path": src["calibration"]["path"], "excluded": bool(note.get("excluded_cameras")),
                   "produced_by": "de2 calibration decision",
                   "reasons": {str(v["calibration_id"]): {"camera": c, **{k: v.get(k) for k in (
                       "status", "median_shift_px", "rotation_deg", "residual_px", "applied", "decided_by",
                       "statement")}} for c, v in changed.items()},
                   "provenance": {"workspace": p.dataset, "decision": decision}}
    return {"dataset": p.source_dataset, "alignment": str(d / "alignment.json"), "timeline": str(d / "timeline.npz"),
            "confirmed_by": ", ".join(confirmed_by), "confirmed_at": confirmed_at, "notes": " | ".join(notes),
            "evidence": {"de2_generation": gen["generation"], "made_by": status.get("made_by"),
                         "statements": [s["id"] for s in said], "sync_table_sha256": status.get("sync_table_sha256"),
                         "library": status.get("library")},
            "calibration": cal, "generation": gen["generation"]}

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

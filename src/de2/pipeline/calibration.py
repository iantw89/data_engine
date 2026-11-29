"""The calibration DECISION of a recording: data_management's mount check against the site calibration, then a
choice per camera that an admin confirms (unchanged cameras are confirmed automatically).

The check is the old stage's (``data_engine.stages.calibration``: ``resolve_base`` asks data_management which
calibration the dataset starts from; ``workers/calibration_dm.py`` runs ``data_management.mount_check`` - SIFT
background match against the calibration capture, rotation fit; ``describe`` words the evidence of a camera that needs
attention). ``inputs/calibration/decision.json``: per camera the check's numbers, the choice (``use_standard`` |
``use_corrected`` | ``exclude_camera``), its state (``proposed`` | ``confirmed``) with who and when and the statement;
``statements.jsonl`` logs every confirmation. ``calibration.json`` (the engines' schema with the ``data_engine`` note
the old stage writes) is written only from a fully confirmed decision; a correction is applied only on an explicit
``use_corrected``, as in the old stage.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path

from .. import config
from .core import OLD_WORKERS, Pipeline, child_env, file_sha256, now, read_json, run_process, write_json

CHOICES = ("use_standard", "use_corrected", "exclude_camera")
_lock = threading.RLock()


class CalibrationError(ValueError):
    def __init__(self, code: str, **values):
        super().__init__(code)
        self.code, self.values = code, values


def folder(p: Pipeline) -> Path:
    return p.inputs / "calibration"


def decision(p: Pipeline) -> dict | None:
    return read_json(folder(p) / "decision.json")


def check(p: Pipeline) -> dict:
    """Run (or reuse) the mount check; returns {base, mount_check}. Old stage functions, a pipeline context."""
    from data_engine.stages import calibration as old

    from .oldview import OldContext
    ctx = OldContext(p, "calibration")
    base = old.resolve_base(ctx)  # data_management's calibration_store_dm worker (resolve mode)
    if "error" in base:
        raise RuntimeError(f"dataset calibration: {base['error']}")
    source = Path(base["path"])
    out = folder(p)
    check_path = out / "mount_check.json"
    from data_engine.dataset import Dataset
    dataset = Dataset.load(p.dataset_json)
    held = old.reusable_mount_check(check_path, file_sha256(p.dataset_json), file_sha256(source), list(dataset.cameras))
    if held is None:
        site = ctx.workspace.site
        cmd = [site.interpreter("data_management"), OLD_WORKERS / "calibration_dm.py", "--dataset-json", p.dataset_json,
               "--dataset", p.source_dataset, "--video-root", site["video_root"], "--calibration", source,
               "--out", out, "--samples", config.CALIBRATION_SAMPLES]
        env = child_env()
        env.pop("PYTHONPATH", None)
        code, last = run_process(cmd, p.log_path("calibration"), config.PIPELINE_TIMEOUT_S["calibration"], env=env)
        if code != 0 or not check_path.is_file():
            raise RuntimeError(f"calibration worker exited with code {code}: {last}")
        held = read_json(check_path)
    return {"base": {**base, "path": str(source)}, "mount_check": held, "mount_check_sha256": file_sha256(check_path)}


def propose(p: Pipeline, checked: dict) -> dict:
    """The decision for this mount check: earlier confirmations of the SAME check are kept; an unchanged camera is
    confirmed automatically (use_standard, by 'pipeline'); every other camera waits for the admin."""
    from data_engine.dataset import Dataset
    from data_engine.stages import calibration as old
    dataset = Dataset.load(p.dataset_json)
    held = decision(p) or {}
    same = held.get("mount_check_sha256") == checked["mount_check_sha256"]
    cameras = {}
    for name, cam in sorted(dataset.cameras.items()):
        result = checked["mount_check"]["cameras"].get(name) or {"status": "inconclusive",
                                                                "reason": "camera missing from the mount check"}
        result = {**result, "calibration_id": result.get("calibration_id") or cam.calibration_id}
        correction = bool(result.get("corrected_rvec") and result.get("corrected_tvec"))
        entry = {"calibration_id": result["calibration_id"], "status": result["status"],
                 "median_shift_px": result.get("median_shift_px"), "rotation_deg": result.get("rotation_deg"),
                 "residual_px": result.get("residual_px"), "matches": result.get("matches"),
                 "inliers": result.get("inliers"), "reason": result.get("reason", ""),
                 "correction_available": correction, "frames": cam.frame_count}
        prior = (held.get("cameras") or {}).get(name) if same else None
        if prior and prior.get("state") == "confirmed":
            entry.update({k: prior[k] for k in ("choice", "state", "by", "at", "statement", "automatic") if k in prior})
        elif result["status"] == "unchanged":
            row = _statement(p, by="pipeline", camera=name, choice="use_standard", automatic=True,
                             shown={"status": "unchanged", "median_shift_px": result.get("median_shift_px")})
            entry.update(choice="use_standard", state="confirmed", by="pipeline", at=row["ts"], statement=row["id"],
                         automatic=True)
        else:
            entry.update(choice=None, state="proposed", evidence=old.describe(name, result, cam.frame_count))
        cameras[name] = entry
    value = {"mount_check_sha256": checked["mount_check_sha256"], "base": checked["base"], "cameras": cameras,
             "samples": config.CALIBRATION_SAMPLES, "updated": now()}
    value["state"] = "confirmed" if all(c["state"] == "confirmed" for c in cameras.values()) else "proposed"
    with _lock:
        write_json(folder(p) / "decision.json", value)
    return value


def _statement(p: Pipeline, **row) -> dict:
    with _lock:
        path = folder(p) / "statements.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        n = sum(1 for _ in open(path, encoding="utf-8")) if path.is_file() else 0
        row = {"id": n + 1, "ts": now(), **row}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return row


def statements(p: Pipeline) -> list[dict]:
    path = folder(p) / "statements.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.is_file() else []


def confirm(p: Pipeline, camera: str, choice: str, by: str) -> dict:
    """The admin's choice for one camera (logged with the evidence shown)."""
    if choice not in CHOICES:
        raise CalibrationError("calibration.bad_choice", choice=str(choice)[:40])
    with _lock:
        value = decision(p)
        if value is None or camera not in value["cameras"]:
            raise CalibrationError("calibration.unknown_camera", camera=str(camera)[:60])
        entry = value["cameras"][camera]
        if choice == "use_corrected" and not entry.get("correction_available"):
            raise CalibrationError("calibration.no_correction", camera=camera)
        row = _statement(p, by=by, camera=camera, choice=choice, automatic=False,
                         shown={k: entry.get(k) for k in ("status", "median_shift_px", "rotation_deg", "residual_px",
                                                          "matches", "inliers", "reason", "correction_available")})
        entry.update(choice=choice, state="confirmed", by=by, at=row["ts"], statement=row["id"], automatic=False)
        value["state"] = "confirmed" if all(c["state"] == "confirmed" for c in value["cameras"].values()) else "proposed"
        value["updated"] = now()
        write_json(folder(p) / "decision.json", value)
        return value


def write_calibration(p: Pipeline, value: dict) -> Path:
    """calibration.json from a confirmed decision (the old stage's schema and ``data_engine`` note)."""
    if value["state"] != "confirmed":
        raise CalibrationError("calibration.not_confirmed")
    base = Path(value["base"]["path"])
    calibration = json.loads(base.read_text(encoding="utf-8"))
    note_cameras, excluded = {}, []
    check_path = folder(p) / "mount_check.json"
    checked = (read_json(check_path) or {}).get("cameras", {})
    for name, entry in value["cameras"].items():
        cid = str(entry["calibration_id"])
        applied = "standard"
        if entry["choice"] == "exclude_camera":
            applied = "excluded"
            calibration["cameras"].pop(cid, None)
            excluded.append(name)
        elif entry["choice"] == "use_corrected":
            result = checked.get(name) or {}
            if result.get("corrected_rvec") and result.get("corrected_tvec") and cid in calibration["cameras"]:
                applied = "corrected"
                calibration["cameras"][cid] = copy.deepcopy(calibration["cameras"][cid])
                calibration["cameras"][cid]["rvec"] = list(result["corrected_rvec"])
                calibration["cameras"][cid]["tvec"] = list(result["corrected_tvec"])
        elif entry["choice"] == "use_standard" and entry["status"] != "unchanged":
            applied = "standard (accepted by a human)"
        note_cameras[name] = {"calibration_id": entry["calibration_id"], "status": entry["status"],
                              "median_shift_px": entry.get("median_shift_px"), "rotation_deg": entry.get("rotation_deg"),
                              "residual_px": entry.get("residual_px"), "reason": entry.get("reason", ""),
                              "correction_available": entry.get("correction_available"),
                              "human_decision": entry["choice"] if not entry.get("automatic") else None,
                              "decided_by": entry.get("by"), "statement": entry.get("statement"), "applied": applied}
    calibration["data_engine"] = {
        "source": str(base), "source_sha256": file_sha256(base), "dataset": p.dataset,
        "base": {"source": value["base"].get("source"), "cameras_overridden": value["base"].get("cameras_overridden", [])},
        "mount_check_sha256": value["mount_check_sha256"], "cameras": note_cameras, "excluded_cameras": excluded,
        "note": "de2 calibration decision: corrections applied only on an explicit use_corrected; see cameras[*].applied."}
    # one file per decision (source.json names it: a State keeps the calibration it was made with until the
    # generation-change path moves it); calibration.json is the copy the old workers read
    from .core import digest
    choices = digest({c: v["choice"] for c, v in sorted(value["cameras"].items())})
    target = folder(p) / f"calibration_{value['mount_check_sha256'][:8]}_{choices[:8]}.json"
    write_json(target, calibration)
    write_json(folder(p) / "calibration.json", calibration)
    return target


def geometry_digest(path: Path) -> str:
    """What later stages depend on: the cameras' geometry only (a decision that keeps the standard calibration does
    not change alignment and everything after it, as in the old stage)."""
    from .core import digest
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return digest({cid: {k: cam[k] for k in ("K", "D", "rvec", "tvec")} for cid, cam in data["cameras"].items()})

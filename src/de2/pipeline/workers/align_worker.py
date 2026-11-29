"""An alignment generation with data_management's shared library. Runs in data_management's interpreter.

    propose  --dataset-json D --store S --calibration C --index-dir I --out GEN_DIR
    verify   --dataset-json D --store S --calibration C --index-dir I --out GEN_DIR --model MODEL.json

``propose``: RecordingEvidence from the detection store exactly as the alignment measurement builds it
(``align_analysis/ws_evidence.py``: the old align worker's ``load_detections`` / ``timeline_frames`` / ``build_clock``,
``PoseTable.from_arrays``, one ``Join`` per file boundary with its verified flag), then
``alignment_propose.propose_alignment(evidence, AlignmentSettings())`` (no prior: a new recording has none) and its
verification (``proposal.verification``: ``alignment_verify`` on the proposed model).
``verify``: the model in MODEL.json (per camera, per segment ``offset_seconds``, ``status``, ...; a generation with an
admin's corrected offset) verified with ``alignment_verify.verify_alignment``.

Both write into GEN_DIR: ``proposal.json`` (the model and, for propose, the windows), ``verification.json``,
``sync_table.npz`` (``AlignmentModel.sync_table(clocks)`` with ``native`` as frame indices, the engines' format),
``segments.json`` (timeline / frame-index boundaries per segment), ``settings.json``, ``library.json`` (the
library's commit). Nothing is written anywhere else (the frame-time cache goes to ``--index-dir``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SRC))

from data_engine.dataset import Camera, Dataset, Part  # noqa: E402
from data_engine.workers import align_dm as A  # noqa: E402


def git_identity(path: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=60).stdout.strip()
    try:
        return {"repository": path.name, "git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"repository": path.name, "error": str(exc)}


def load(dataset_json: Path, store: Path, calibration: Path, index_dir: Path):
    """RecordingEvidence, clocks and timeline->frame maps (the measurement's ws_evidence.load, inputs named)."""
    from data_management.alignment_model import CameraRecording, Join, PoseTable, RecordingEvidence
    from data_management.calibration import load_calibrations_json

    dataset = Dataset.load(dataset_json)
    calibrations = load_calibrations_json(calibration)
    cameras, keeps, clocks = {}, {}, {}
    for cid, cam in sorted(dataset.cameras.items()):
        det = A.load_detections(store, cid)
        if det is None:
            raise SystemExit(f"{cid}: no detections in {store}")
        keep = A.timeline_frames(cam.parts)
        selected = Camera(**{**vars(cam), "parts": [Part(p.path, p.trim + p.overlap, p.count - p.overlap, p.verified, 0)
                                                    for p in cam.parts]})
        if len(keep) != cam.frame_count:
            det = det.on_timeline(keep)
        clock = A.build_clock(selected, A.index_dir_for({cid: selected}, index_dir))
        joins, first = [], 0
        for i, part in enumerate(selected.parts):
            if i:
                joins.append(Join(first, bool(part.verified), Path(part.path).name))
            first += part.count
        poses = PoseTable.from_arrays(det.frames, det.counts, det.boxes, det.keypoints, (cam.width, cam.height))
        cameras[cid] = CameraRecording(cid, clock, poses, str(cam.calibration_id), tuple(joins), None)
        keeps[cid], clocks[cid] = keep, clock
    return RecordingEvidence(cameras, calibrations), clocks, keeps


def model_from(evidence, data: dict):
    """An AlignmentModel from its ``to_dict()`` (segments recomputed from the evidence; they must match)."""
    from data_management.alignment_model import AlignmentModel, SegmentOffset, segments_of

    cameras = {}
    for c, rows in data["cameras"].items():
        segs = segments_of(evidence.cameras[c])
        if len(segs) != len(rows) or any(s.first_frame != r["first_frame"] for s, r in zip(segs, rows)):
            raise SystemExit(f"{c}: the model's segments differ from the recording's")
        cameras[c] = [SegmentOffset(s, r["offset_seconds"], r["status"], tuple(r.get("sources") or ()),
                                    int(r.get("windows") or 0), int(r.get("discovery_windows") or 0),
                                    r.get("spread_frames"), r.get("confidence") or "none", list(r.get("notes") or []))
                      for s, r in zip(segs, rows)]
    return AlignmentModel(data["anchor"], float(data["sample_fps"]), cameras)


def write(out: Path, model, verification, clocks, keeps, settings, extra: dict) -> None:
    from dataclasses import asdict

    out.mkdir(parents=True, exist_ok=True)
    table = model.sync_table(clocks)
    for i, c in enumerate(str(n) for n in table["cameras"]):
        table["native"][:, i] = A.to_frame_index(table["native"][:, i], keeps[c])
    tmp = out / "sync_table.tmp.npz"
    np.savez_compressed(tmp, **table)
    tmp.replace(out / "sync_table.npz")
    segments = {c: [{"segment": e.segment.index, "first_frame": e.segment.first_frame,
                     "last_frame": e.segment.last_frame, "first_index": int(keeps[c][e.segment.first_frame]),
                     "last_index": int(keeps[c][e.segment.last_frame]), "start_time": e.segment.start_time,
                     "end_time": e.segment.end_time, "begins": e.segment.begins, "begin_note": e.segment.begin_note}
                    for e in rows] for c, rows in model.cameras.items()}
    files = {"proposal.json": {"model": model.to_dict(), **extra},
             "verification.json": verification.to_dict() if verification is not None else None,
             "segments.json": segments,
             "settings.json": {k: v for k, v in asdict(settings).items() if k != "extra"},
             "library.json": {"data_management": git_identity(SRC.parents[1] / "data_management"),
                              "data_engine_worktree": git_identity(SRC.parent)}}
    for name, value in files.items():
        tmp = out / (name + ".tmp")
        tmp.write_text(json.dumps(value, indent=1, default=float), encoding="utf-8")
        tmp.replace(out / name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("propose", "verify"))
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="verify: the model to verify (AlignmentModel.to_dict())")
    args = parser.parse_args()

    from data_management.alignment_propose import propose_alignment
    from data_management.alignment_settings import AlignmentSettings
    from data_management.alignment_verify import prepare_geometry, verify_alignment

    started = time.time()
    evidence, clocks, keeps = load(args.dataset_json, args.store, args.calibration, args.index_dir)
    print(f"loaded {len(evidence.cameras)} cameras in {time.time() - started:.1f} s", flush=True)
    settings = AlignmentSettings()
    geometry = prepare_geometry(evidence)
    if args.mode == "propose":
        proposal = propose_alignment(evidence, settings, geometry=geometry, log=lambda m: print(m, flush=True))
        d = proposal.to_dict(windows=True)
        extra = {"windows": d.get("windows"), "windows_summary": d["windows_summary"], "notes": proposal.notes,
                 "seconds": d["seconds"], "mode": "propose"}
        write(args.out, proposal.model, proposal.verification, clocks, keeps, settings, extra)
    else:
        model = model_from(evidence, json.loads(args.model.read_text(encoding="utf-8")))
        t0 = time.time()
        verification = verify_alignment(evidence, model, settings, geometry=geometry)
        write(args.out, model, verification, clocks, keeps, settings,
              {"mode": "verify", "seconds": {"verify": round(time.time() - t0, 1)}, "notes": []})
    print(f"done in {time.time() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

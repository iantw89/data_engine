"""An alignment generation with data_management's shared alignment (``data_management.alignment``, the contract in
data_management/docs/ALIGNMENT.md). Runs in data_management's interpreter.

    propose  --dataset-json D --store S --calibration C --index-dir I --out GEN_DIR
    correct  ... --out GEN_DIR --alignment PARENT/alignment.json --camera CAM --first W --last W --offset O|none

``propose``: per camera a ``CameraEvidence`` - the timeline (frame index -> camera-clock seconds, the repeated overlap
frames of file joins removed: the old align worker's ``timeline_frames`` / ``build_clock``), the detections on it
(``PoseTable.from_arrays``), the camera's calibration, and its ``Break``s (each file join, ``continuous`` when the
join was content-verified; each dropout longer than 1.5 frame periods, continuous) - then ``solve_recording``.
``correct``: ``alignment.with_offset(camera, first, last, offset)`` of the parent generation, checked with
``check_alignment`` (the objective's curve at the given offsets, no search).

Both write into GEN_DIR: ``alignment.json`` (``Alignment.to_dict()``), ``sync_table.npz`` (``Alignment.sync_table``
with ``native`` as frame indices: the engines' format, plus ``status``), ``timeline.npz`` (per camera the timeline's
frame indices and clock times: what ``label_sets.alignment_record.save_confirmed`` needs), ``settings.json``,
``library.json`` (the library's commit). Nothing is written anywhere else (the frame-time cache goes to
``--index-dir``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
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
    """{camera: CameraEvidence}, {camera: timeline frame indices}."""
    from data_management.alignment import Break, CameraEvidence, PoseTable
    from data_management.calibration import load_calibrations_json

    dataset = Dataset.load(dataset_json)
    calibrations = load_calibrations_json(calibration)
    evidence, keeps = {}, {}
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
        times = np.asarray(clock.times, float)
        breaks, first = [], 0
        for i, part in enumerate(selected.parts):
            if i:
                breaks.append(Break(first, bool(part.verified),
                                    f"{Path(part.path).name} ({'verified' if part.verified else 'unverified'} join)"))
            first += part.count
        period = float(np.median(np.diff(times))) if len(times) > 1 else 0.1
        for i in np.flatnonzero(np.diff(times) > 1.5 * period) + 1:
            if not any(b.frame == int(i) for b in breaks):
                breaks.append(Break(int(i), True, f"dropout {times[i] - times[i - 1]:.2f} s"))
        poses = PoseTable.from_arrays(det.frames, det.counts, det.boxes, det.keypoints, (cam.width, cam.height))
        cal = calibrations.get(str(cam.calibration_id)) if cam.calibration_id is not None else None
        evidence[cid] = CameraEvidence(cid, times, poses, cal, tuple(sorted(breaks, key=lambda b: b.frame)))
        keeps[cid] = keep
    return evidence, keeps


def write(out: Path, alignment, evidence, keeps, extra: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clocks = {c: evidence[c].times for c in evidence}
    table = alignment.sync_table(clocks)
    for i, c in enumerate(str(n) for n in table["cameras"]):
        col = table["native"][:, i]
        table["native"][:, i] = np.where(col >= 0, keeps[c][np.clip(col, 0, len(keeps[c]) - 1)], -1)
    np.savez_compressed(out / "sync_table.tmp.npz", **table)
    (out / "sync_table.tmp.npz").replace(out / "sync_table.npz")
    timeline = {}
    for c in evidence:
        timeline[f"frames_{c}"] = np.asarray(keeps[c], np.int64)
        timeline[f"times_{c}"] = np.asarray(evidence[c].times, float)
    np.savez_compressed(out / "timeline.tmp.npz", cameras=np.array(sorted(evidence)), **timeline)
    (out / "timeline.tmp.npz").replace(out / "timeline.npz")
    files = {"alignment.json": alignment.to_dict(), "run.json": extra,
             "settings.json": asdict(alignment.settings),
             "library.json": {"data_management": git_identity(SRC.parents[1] / "data_management"),
                              "data_engine_worktree": git_identity(SRC.parent)}}
    for name, value in files.items():
        tmp = out / (name + ".tmp")
        tmp.write_text(json.dumps(value, indent=1, default=float), encoding="utf-8")
        tmp.replace(out / name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("propose", "correct"))
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, help="correct: the parent generation's alignment.json")
    parser.add_argument("--camera")
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--offset", help="whole frames, or 'none' (unresolved)")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    from data_management.alignment import Alignment, SolverSettings, check_alignment, solve_recording

    started = time.time()
    evidence, keeps = load(args.dataset_json, args.store, args.calibration, args.index_dir)
    print(f"loaded {len(evidence)} cameras in {time.time() - started:.1f} s", flush=True)
    t0 = time.time()
    if args.mode == "propose":
        alignment = solve_recording(evidence, SolverSettings(), log=lambda m: print(m, flush=True))
        extra = {"mode": "propose", "seconds": {"load": round(t0 - started, 1), "solve": round(time.time() - t0, 1),
                                                **alignment.seconds}}
    else:
        parent = Alignment.from_dict(json.loads(args.alignment.read_text(encoding="utf-8")))
        offset = None if str(args.offset).lower() == "none" else int(args.offset)
        corrected = parent.with_offset(args.camera, args.first, args.last, offset, note=args.note or "set by hand")
        alignment = check_alignment(evidence, corrected)
        extra = {"mode": "correct", "camera": args.camera, "first_window": args.first, "last_window": args.last,
                 "offset": offset, "seconds": {"load": round(t0 - started, 1), "check": round(time.time() - t0, 1)}}
    write(args.out, alignment, evidence, keeps, extra)
    print(f"done in {time.time() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

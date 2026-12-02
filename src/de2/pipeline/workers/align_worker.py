"""An alignment generation with data_management's shared alignment (``data_management.alignment``, the contract in
data_management/docs/ALIGNMENT.md). Runs in data_management's interpreter.

    propose  --dataset-json D --store S (--dataset ID --calibration-version V | --calibration C) --index-dir I --out GEN_DIR
    correct  ... --out GEN_DIR --alignment PARENT/alignment.json --solved FIRST/alignment.json --camera CAM --first W
             --last W --offset O|none

``propose``: ``alignment_evidence.evidence_from_dataset_json`` (the library's recorded-evidence builder: timelines,
detections, calibrations, breaks) then ``solve_recording``. ``correct``: the parent generation's
``with_offset(camera, first, last, offset)``, checked with ``check_correction`` against the solver's own alignment
(``--solved``: the first generation): only the changed entries are re-evaluated, marked ``manual``, with
``vs_solver`` (the objective there minus at the solver's offset; negative = better).
Both write into GEN_DIR: ``alignment.json`` (``Alignment.to_dict()``), ``sync_table.npz`` (``Alignment.sync_table``
with ``native`` as frame indices: the engines' format, plus ``status``), ``timeline.npz`` (per camera the timeline's
frame indices and clock times: what ``label_sets.alignment_record.save_confirmed`` needs), ``settings.json``,
``stretches.json`` (``Alignment.stretches`` per camera: what a person reads), ``library.json`` (the library's commit),
``run.json``. Nothing is written anywhere else (the frame-time cache goes to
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


def git_identity(path: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=60).stdout.strip()
    try:
        return {"repository": path.name, "git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"repository": path.name, "error": str(exc)}


def _dm_repo() -> Path:
    """data_management's repository, as its own package says (no path of ours)."""
    import data_management
    return Path(data_management.__file__).resolve().parents[2]


def calibration_path(args) -> Path:
    """``--calibration-version`` (with ``--dataset``): the version's stored file, resolved by data_management's
    calibration_store; ``--calibration``: a de2 candidate file."""
    if (args.calibration is None) == (args.calibration_version is None):
        raise SystemExit("give --dataset D --calibration-version V, or --calibration FILE")
    if args.calibration is not None:
        return args.calibration
    from data_management import calibration_store
    r = calibration_store.get_calibration(args.dataset, args.calibration_version,
                                          **({"root": args.calibration_root} if args.calibration_root else {}))
    print(f"calibration {r.version} ({r.sha256[:12]}) from data_management", flush=True)
    return Path(r.path)


def load(dataset_json: Path, store: Path, calibration: Path, index_dir: Path):
    """data_management's recorded-evidence builder: ({camera: CameraEvidence}, clocks, frame indices)."""
    from data_management.alignment_evidence import evidence_from_dataset_json

    index_dir.mkdir(parents=True, exist_ok=True)
    rec = evidence_from_dataset_json(dataset_json, store, calibration, index_dir=index_dir)
    return rec.evidence, rec.clocks, rec.frame_indices

def write(out: Path, alignment, clocks, keeps, extra: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table = alignment.sync_table(clocks)
    for i, c in enumerate(str(n) for n in table["cameras"]):
        col = table["native"][:, i]
        table["native"][:, i] = np.where(col >= 0, keeps[c][np.clip(col, 0, len(keeps[c]) - 1)], -1)
    np.savez_compressed(out / "sync_table.tmp.npz", **table)
    (out / "sync_table.tmp.npz").replace(out / "sync_table.npz")
    timeline = {}
    for c in clocks:
        timeline[f"frames_{c}"] = np.asarray(keeps[c], np.int64)
        timeline[f"times_{c}"] = np.asarray(clocks[c], float)
    np.savez_compressed(out / "timeline.tmp.npz", cameras=np.array(sorted(clocks)), **timeline)
    (out / "timeline.tmp.npz").replace(out / "timeline.npz")
    stretches = {c: [s.to_dict() for s in alignment.stretches(c)] for c in alignment.cameras}
    files = {"alignment.json": alignment.to_dict(), "stretches.json": stretches, "run.json": extra,
             "settings.json": asdict(alignment.settings),
             "library.json": {"data_management": git_identity(_dm_repo()),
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
    parser.add_argument("--calibration", type=Path, default=None, help="a de2 candidate calibration file")
    parser.add_argument("--dataset", default=None, help="data_management dataset id (with --calibration-version)")
    parser.add_argument("--calibration-version", default=None, help="data_management calibration version id")
    parser.add_argument("--calibration-root", default=None, help="data_management calibration store (tests)")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, help="correct: the parent generation's alignment.json")
    parser.add_argument("--solved", type=Path, help="correct: the solver's own alignment.json (the first generation)")
    parser.add_argument("--camera")
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--offset", help="whole frames, or 'none' (unresolved)")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    from data_management.alignment import Alignment, SolverSettings, check_correction, solve_recording

    started = time.time()
    evidence, clocks, keeps = load(args.dataset_json, args.store, calibration_path(args), args.index_dir)
    print(f"loaded {len(evidence)} cameras in {time.time() - started:.1f} s", flush=True)
    t0 = time.time()
    if args.mode == "propose":
        alignment = solve_recording(evidence, SolverSettings(), log=lambda m: print(m, flush=True))
        extra = {"mode": "propose", "seconds": {"load": round(t0 - started, 1), "solve": round(time.time() - t0, 1),
                                                **alignment.seconds}}
    else:
        read = lambda path: Alignment.from_dict(json.loads(path.read_text(encoding="utf-8")))  # noqa: E731
        parent, solved = read(args.alignment), read(args.solved or args.alignment)
        offset = None if str(args.offset).lower() == "none" else int(args.offset)
        corrected = parent.with_offset(args.camera, args.first, args.last, offset, note=args.note or "set by hand")
        alignment = check_correction(evidence, solved, corrected)
        changed = [w.cameras[args.camera].vs_solver for w in alignment.windows
                   if args.first <= w.index <= args.last and w.cameras[args.camera].vs_solver is not None]
        extra = {"mode": "correct", "camera": args.camera, "first_window": args.first, "last_window": args.last,
                 "offset": offset, "vs_solver": round(float(np.median(changed)), 4) if changed else None,
                 "seconds": {"load": round(t0 - started, 1), "check": round(time.time() - t0, 1)}}
    write(args.out, alignment, clocks, keeps, extra)
    print(f"done in {time.time() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
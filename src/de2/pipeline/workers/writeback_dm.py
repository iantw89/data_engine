"""Write a recording's confirmed alignment and calibration back to data_management. Runs in data_management's
interpreter; started only by ``de2.pipeline.writeback.write_back`` (publication).

    writeback_dm.py --plan PLAN.json --labels-store DIR [--calibration-store DIR]

* alignment: ``data_management.alignment_store.save_alignment(StoredAlignment(..., status="human_confirmed"),
  store_dir=DIR)`` - the range's app-review ``frame_alignment`` label set; per-segment offsets as checkpoints at each
  segment's first aligned index (StoredAlignment holds one offset per camera plus checkpoints);
* calibration: when the decision changed any camera (a correction applied, a camera left out),
  ``data_management.calibration_store.register_calibration(dataset, file, ..., root=DIR, replace=True)``; a decision
  that keeps the standard calibration everywhere stores nothing (the dataset resolves to the default).

Prints one JSON line: what was written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--labels-store", type=Path, required=True)
    parser.add_argument("--calibration-store", type=Path, default=None)
    args = parser.parse_args()
    from data_management.alignment_store import StoredAlignment, save_alignment

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    a = plan["alignment"]
    aln = StoredAlignment(scene=a["scene"], start=a["start"], end=a["end"], camera_ids=a["camera_ids"],
                          native_offsets={k: int(v) for k, v in a["native_offsets"].items()},
                          sample_fps=float(a["sample_fps"]), notes=a["notes"], status="human_confirmed",
                          method=a["method"], checkpoints=a["checkpoints"], time_model="frames",
                          clock_fps=float(a["sample_fps"]))
    path = save_alignment(aln, store_dir=args.labels_store)
    out = {"alignment_set": str(path)}
    c = plan.get("calibration")
    if c and c.get("store"):
        if args.calibration_store is None:
            raise SystemExit("the decision changed the calibration but no --calibration-store was given")
        from data_management.calibration_store import register_calibration
        record = register_calibration(plan["dataset"], Path(c["path"]), produced_by=c["produced_by"],
                                      reasons=c.get("reasons"), provenance=c.get("provenance"), replace=True,
                                      allow_removed=bool(c.get("excluded")), root=args.calibration_store)
        out["calibration"] = {"sha256": record.get("sha256"), "cameras_overridden": record.get("cameras_overridden")}
    else:
        out["calibration"] = None
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Write a recording's confirmed alignment and calibration decision back to data_management. Runs in data_management's
interpreter; started only by ``de2.pipeline.writeback.write_back`` (publication).

    writeback_dm.py --plan PLAN.json --labels-store DIR [--calibration-store DIR]

One call: ``data_management.label_sets.alignment_record.save_confirmed(dataset, Alignment.from_dict(...),
clocks=..., frame_indices=..., confirmed_by=..., confirmed_at=..., evidence=..., calibration=... or None,
store_dir=DIR, calibration_root=DIR)``. Prints one JSON line: what was written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--labels-store", type=Path, required=True)
    parser.add_argument("--calibration-store", type=Path, default=None)
    args = parser.parse_args()
    from data_management.alignment import Alignment
    from data_management.label_sets.alignment_record import save_confirmed

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    alignment = Alignment.from_dict(json.loads(Path(plan["alignment"]).read_text(encoding="utf-8")))
    with np.load(plan["timeline"]) as z:
        cameras = [str(c) for c in z["cameras"]]
        clocks = {c: z[f"times_{c}"] for c in cameras}
        frames = {c: z[f"frames_{c}"] for c in cameras}
    calibration = plan.get("calibration")
    if calibration and args.calibration_store is None:
        raise SystemExit("the decision changed the calibration but no --calibration-store was given")
    out = save_confirmed(plan["dataset"], alignment, clocks=clocks, frame_indices=frames,
                         confirmed_by=plan["confirmed_by"], confirmed_at=plan["confirmed_at"],
                         evidence=plan["evidence"], notes=plan.get("notes", ""), calibration=calibration,
                         store_dir=args.labels_store, calibration_root=args.calibration_store)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

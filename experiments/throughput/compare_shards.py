"""Are two detection stores the same, array for array?   python compare_shards.py DIR_A DIR_B"""
import sys
from pathlib import Path

import numpy as np

a, b = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(path.relative_to(a) for path in a.rglob("*.npz"))
other = sorted(path.relative_to(b) for path in b.rglob("*.npz"))
differing, arrays, rows = [], 0, 0
if files != other:
    differing.append(f"file lists differ: {len(files)} / {len(other)}")
for name in files:
    if not (b / name).is_file():
        continue
    with np.load(a / name) as x, np.load(b / name) as y:
        for key in sorted(set(x.files) | set(y.files)):
            arrays += 1
            if key not in x.files or key not in y.files or x[key].shape != y[key].shape \
                    or not np.array_equal(x[key], y[key], equal_nan=x[key].dtype.kind == "f"):
                differing.append(f"{name}:{key}")
        rows += len(x["boxes"]) if "boxes" in x.files else 0
print(f"{len(files)} shards, {arrays} arrays, {rows} detections:", "IDENTICAL" if not differing else f"DIFFERENT {differing[:8]}")
raise SystemExit(1 if differing else 0)

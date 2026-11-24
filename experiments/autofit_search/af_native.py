"""Autofit's NATIVE tracker with settings passed in from outside (experiments/autofit_search).

Run with the AUTOFIT interpreter from the Autofit repository root: Autofit's own ``native/tools/run_native_worker.py``
with one more argument, ``--overrides FILE.json`` = {"config": {...}, "constants": {...}}:

``config``     track_high_thresh, track_low_thresh, new_track_thresh, track_buffer, match_thresh
``constants``  match_keypoint_confidence, cluster_distance_threshold, reinit_enabled, reinit_min_age, reinit_window,
               reinit_min_multi_cam_frames, reinit_multi_cam_min_dets, reinit_buffer_size

The native tracker has no appearance (``with_reid`` must be off). The tool only passes the five ``config`` keys on;
the others are given to ``autofit_native.tracker_config`` here. The Autofit repository is not changed.
"""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

overrides = {}
if "--overrides" in sys.argv:
    at = sys.argv.index("--overrides")
    overrides = json.loads(Path(sys.argv[at + 1]).read_text(encoding="utf-8"))
    del sys.argv[at:at + 2]

AUTOFIT = Path.cwd()
TOOL = AUTOFIT / "native" / "tools" / "run_native_worker.py"
if not TOOL.is_file():
    sys.exit("run from the Autofit repository root")
sys.path.insert(0, str(AUTOFIT / "native" / "python"))
import autofit_native as an  # noqa: E402

CONFIG = dict(overrides.get("config") or {})
CONSTANTS = dict(overrides.get("constants") or {})
original = an.tracker_config


def tracker_config(yaml_config=None, frame_rate=30.0, **more):
    merged = {**(yaml_config or {}), **CONFIG}
    return original(merged, frame_rate=frame_rate, **{**CONSTANTS, **more})


an.tracker_config = tracker_config
sys.argv[0] = str(TOOL)
out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
try:
    runpy.run_path(str(TOOL), run_name="__main__")
except SystemExit as stop:
    if out is not None and out.is_dir():
        (out / "overrides.json").write_text(json.dumps(overrides, indent=1), encoding="utf-8")
    raise stop

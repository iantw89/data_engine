"""The Autofit part of the 2026-11-23 check: probe runs (``autofit_probe.py``) side by side, and their scores.

    python experiments/reid_tracking/autofit_check.py run NAME [NAME ...]     # in parallel, CPU
    python experiments/reid_tracking/autofit_check.py table
    python experiments/reid_tracking/autofit_check.py probe                   # what the probes counted

A name is ``<vectors>.<fusion>[.refresh][@first]`` (or with ``+`` for ``.``); ``@first``: sync t < 2400 only. Scored exactly as ``autofit_eval.py`` does.
Outputs: ``C:\\data_engine_data\\_scratch\\reid_check\\autofit``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import autofit_eval
import common

OUT = common.SCRATCH.parent / "reid_check" / "autofit"
FUSIONS = {
    "none": {"kind": "none"},
    "autofit6": {"kind": "autofit", "proximity": 6},
    "autofit25": {"kind": "autofit", "proximity": 25},
    "autofit6cam": {"kind": "autofit", "proximity": 6, "emb": "camera"},
    "autofit25cam": {"kind": "autofit", "proximity": 25, "emb": "camera"},
}


def fusion(name: str) -> dict:
    """``sum_w0.3_s0.6``, ``veto_b0.3``, ``sumveto_w0.3_s0.6_b0.2`` (own-camera memory) or a name of FUSIONS."""
    if name in FUSIONS:
        return FUSIONS[name]
    kind, *parts = name.split("_")
    found = {"kind": kind, "emb": "camera"}
    for part in parts:
        found[{"w": "w", "s": "scale", "b": "below"}[part[0]]] = float(part[1:])
    return found


def parse(name: str) -> dict:
    body, _, scope = name.partition("@")
    vectors, how, *rest = body.split("+" if "+" in body else ".")  # "+" where a fusion's numbers hold a point
    return {"features": vectors, "fusion": fusion(how), "refresh": "refresh" in rest,
            "t_end": common.FIRST_END if scope == "first" else None, "proximity": None}


def directory(name: str) -> Path:
    return OUT / name.replace("@", "__")


def run(names: list[str]) -> None:
    ws, scene = common.open_golden()
    interpreter = ws.site.interpreter("autofit")
    order = ",".join(camera.camera for camera in scene.cameras)
    running = []
    for name in names:
        spec, target = parse(name), directory(name)
        if (target / "labels.npz").is_file():
            continue
        target.mkdir(parents=True, exist_ok=True)
        command = [str(interpreter), str(Path(__file__).with_name("autofit_probe.py")), "--workspace", str(ws.root),
                   "--calibration", str(ws.path("calibration", "calibration.json")), "--variant", "kept", "--no-merger",
                   "--out", str(target), "--embeddings", str(common.SCRATCH / "emb" / f"{spec['features']}.npy"),
                   "--picked", str(common.SCRATCH / "emb" / "picked.npy"), "--camera-order", order]
        if spec["t_end"] is not None:
            command += ["--t-end", str(spec["t_end"])]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8", "PROBE_OUT": str(target),
               "PROBE_PERSON": str(OUT.parent / "person.npy"), "PROBE_REFRESH": "1" if spec["refresh"] else "0",
               "PROBE_FUSION": json.dumps(spec["fusion"]), "AUTOFIT_THREADS": "3", "OMP_NUM_THREADS": "3",
               "MKL_NUM_THREADS": "3"}
        log = open(target / "worker.log", "w", encoding="utf-8")
        running.append((name, time.time(), subprocess.Popen(command, cwd=str(autofit_eval.AUTOFIT), stdout=log,
                                                             stderr=subprocess.STDOUT, env=env)))
    for name, started, process in running:
        print(f"{name}: exit {process.wait()} after {time.time() - started:.0f} s", flush=True)


def names_done() -> list[str]:
    return sorted(p.name.replace("__", "@") for p in OUT.iterdir() if (p / "labels.npz").is_file()) if OUT.is_dir() else []


def table() -> None:
    autofit_eval.OUT = OUT
    autofit_eval.variants = lambda: {name: parse(name) for name in names_done()}
    autofit_eval.table()


def probe() -> None:
    keys = ("ray_net_loaded", "frames", "tracks_in_calls", "tracks_with_memory", "detections_in_calls", "detections_with_vector",
            "update_features_calls", "track_update_calls", "track_update_on_ray_net_path", "memory_refreshed_by_probe",
            "cells_in_matching_range", "cells_in_gate", "cells_in_gate_with_both_vectors", "cells_in_gate_similarity_above_0.88",
            "cells_cost_lowered", "cells_cost_raised", "calls_with_a_track_with_2_candidates_in_gate",
            "calls_with_a_track_with_2_candidates_in_range", "match_calls_step0", "match_calls_step1", "match_calls_step2",
            "calls_assignment_differs", "calls_assignment_differs_step0", "calls_assignment_differs_step1",
            "calls_assignment_differs_step2", "matches", "matches_changed", "duplicate_pairs_spatial",
            "duplicate_pairs_with_appearance", "matched_pairs_with_both_vectors", "matched_similarity_percentiles_5_25_50_75_95",
            "matched_similarity_above_0.88", "largest_difference_from_autofits_own_cost")
    rows = {name: json.loads((directory(name) / "probe.json").read_text(encoding="utf-8")) for name in names_done()
            if (directory(name) / "probe.json").is_file()}
    print("| | " + " | ".join(rows) + " |")
    print("|---|" + "---|" * len(rows))
    for key in keys:
        print(f"| {key} | " + " | ".join(str(row.get(key, 0)) for row in rows.values()) + " |")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "table"
    {"run": lambda: run(sys.argv[2:]), "table": table, "probe": probe}[command]()

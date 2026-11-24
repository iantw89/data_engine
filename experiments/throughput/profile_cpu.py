"""The CPU side of the recovery (planning, the cache, the acceptance gate) with every crop served from a kept cache.

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\throughput\\site.json
    python experiments/throughput/profile_cpu.py CACHE.npz [DATASET] [--processes N] [--profile] [--save OUT.npz]

Runs ``coverage.recover_iteratively`` exactly as the stage does (no seed), reading poses from ``CACHE.npz`` (a
``poses_cache.npz`` of an earlier run of the same solution); a crop that is not in it is an error. Prints the time
and, with ``--profile``, the functions it goes to. ``--processes``: judge the cases in that many processes
(``coverage.AcceptPool``). ``--save`` writes the recovered arrays, to compare two runs (``compare A B``).
"""
from __future__ import annotations

import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def option(name: str, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def compare(a: str, b: str) -> None:
    with np.load(a) as da, np.load(b) as db:
        differing = [name for name in sorted(set(da.files) | set(db.files))
                     if name not in da.files or name not in db.files or da[name].shape != db[name].shape
                     or not np.array_equal(da[name], db[name], equal_nan=da[name].dtype.kind == "f")]
        print(f"{len(da.files)} arrays, {len(da['t'])} positions:", "IDENTICAL" if not differing else f"DIFFERENT in {differing}")


def main() -> None:
    from data_engine.config import RECIPE
    from data_engine.solve import coverage
    from data_engine.solve.scene import load_scene
    from data_engine.stages.recover import job_keys, latest_solution
    from data_engine.workspace import Workspace

    arguments = [value for index, value in enumerate(sys.argv[1:], 1) if not value.startswith("--")
                 and sys.argv[index - 1] not in ("--processes", "--save")]
    if arguments[0] == "compare":
        return compare(arguments[1], arguments[2])
    cache_path = Path(arguments[0])
    dataset = arguments[1] if len(arguments) > 1 else "golden_20250505071549_20250505080000@first600s"
    workspace = Workspace(dataset)
    recipe, geometry = RECIPE["coverage"], RECIPE["geometry"]
    directory = latest_solution(workspace.root)
    started = time.perf_counter()
    scene = load_scene(workspace, joint_peak=geometry["joint_peak"], rays=False)
    with np.load(directory / "tracks3d.npz") as data:
        tracks = {name: data[name] for name in ("identity", "t", "root", "xyz", "component", "rows")}
    print(f"{dataset}: solution {directory.name}, scene loaded in {time.perf_counter() - started:.1f} s")

    with np.load(cache_path) as data:
        keys, keypoints_all, box_all = data["keys"], data["keypoints"], data["box"]
    raw = np.ascontiguousarray(keys, np.int64).tobytes()
    slot = {raw[i:i + 48]: i // 48 for i in range(0, len(raw), 48)}
    clock = {"read": 0.0, "crops": 0}

    def read(plan):
        tick = time.perf_counter()
        wanted = np.ascontiguousarray(job_keys(plan), np.int64).tobytes()
        index = np.fromiter((slot.get(wanted[i:i + 48], -1) for i in range(0, len(wanted), 48)), np.int64, len(wanted) // 48)
        missing = index < 0
        if missing.any() and "--allow-missing" not in sys.argv:
            raise SystemExit(f"{int(missing.sum())} of {len(index)} crops are not in the cache: another solution or code")
        clock["read"] += time.perf_counter() - tick
        clock["crops"] += len(index)
        clock["missing"] = clock.get("missing", 0) + int(missing.sum())
        keypoints, boxes = keypoints_all[np.maximum(index, 0)].copy(), box_all[np.maximum(index, 0)].copy()
        keypoints[missing], boxes[missing] = np.nan, np.nan  # as a crop the worker could not read (timing runs only)
        return keypoints, boxes

    profiler = cProfile.Profile() if "--profile" in sys.argv else None
    processes = int(option("--processes", 1))
    started = time.perf_counter()
    pool = coverage.AcceptPool(scene, processes) if processes > 1 else None
    pool_seconds = time.perf_counter() - started
    if profiler:
        profiler.enable()
    try:
        result = coverage.recover_iteratively(
            scene, tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64), tracks["root"], tracks["xyz"],
            read, geometry, recipe, log=lambda message: None, **({"pool": pool} if pool is not None else {}))
    finally:
        if pool is not None:
            pool.close()
    if profiler:
        profiler.disable()
    seconds = time.perf_counter() - started
    arrays = result["arrays"]
    print(f"{processes} process(es) (started in {pool_seconds:.1f} s): {len(result['passes'])} passes, {clock['crops']} crops "
          f"looked up ({clock.get('missing', 0)} not in the cache), {len(arrays['t'])} positions recovered in {seconds:.1f} s "
          f"(cache lookups {clock['read']:.1f} s)")
    if profiler:
        stats = pstats.Stats(profiler)
        stats.sort_stats("cumulative").print_stats(28)
        stats.sort_stats("tottime").print_stats(22)
    if "--save" in sys.argv:
        out = Path(option("--save"))
        np.savez_compressed(out, **arrays, rejected=np.array(sorted(
            f"{key[0]}:{key[1]}:{record['reason']}:{record.get('pass')}:{record.get('failed')}"
            for key, record in result["rejected"].items())))
        print("saved", out)


if __name__ == "__main__":
    main()

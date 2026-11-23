"""A label-free comparison of pose refiners on a recording: do the 2D joints of one person agree across cameras?

For a window of a solved workspace, every (identity, instant) seen by two or more calibrated cameras is taken with
the boxes the detector stored. Each model reads the same boxes (same crop: 3:4, x1.25, 256x192; HF decode); the body
joints (COCO 5..16) are triangulated with the engine's own routine (``geometry.triangulate_views``) and reported:

    gated      the engine's rule (peak >= joint_peak, 2+ views, ray angle, every used view within 12 px at 1280
               scale, worst view dropped while more than two remain): share of joints triangulated, views used,
               residual of the used views
    all views  no peak gate and no rejection: every view the person has a detection in is used; the residual is
               then a plain measure of how well the 2D joints of the views agree

No human label enters, so the numbers are not anchored on the prelabels of any model. Nothing is written into the
workspace. Runs in cvat_labeling's ViTPose environment with the engine's ``src`` on the path:

    python multiview_consistency.py --dataset felix_... --round 22 --t0 12000 --count 600 \
        --model b_ft_v6=DIR --model h_plus=DIR [--load name=OUT_DIR/keypoints_name.npz] --out OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

SCRATCH = Path(r"C:\data_engine_data\_scratch\vitpose_h")
os.environ.setdefault("HF_HOME", str(SCRATCH / "hf_download"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
VIT = Path(r"C:\Users\iantw\git\cvat_labeling\finetuning\vitpose")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(VIT.parent))
sys.path.insert(0, str(VIT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor  # noqa: E402
from transformers.models.vitpose.modeling_vitpose import VitPoseEstimatorOutput  # noqa: E402

import experiment as ex  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.geometry import triangulate_views  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

BODY = np.arange(5, 17)


def observations(scene, round_dir: Path, t0: int, count: int):
    """Rows of the window that carry an identity, grouped: (identity, t) seen by 2+ calibrated cameras."""
    with np.load(round_dir / "solution.npz") as solution:
        identity = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    found: dict[tuple[int, int], dict[int, int]] = {}
    for camera in scene.cameras:
        if camera.cam is None:
            continue
        for t in range(t0, min(t0 + count, scene.T)):
            for row in camera.rows_at(t):
                who = int(identity[camera.index][row])
                if who >= 0:
                    views = found.setdefault((who, t), {})
                    views[camera.index] = -1 if camera.index in views else int(row)  # two rows of one camera: not used
    groups = [(key, {c: r for c, r in views.items() if r >= 0}) for key, views in sorted(found.items())]
    return [(key, views) for key, views in groups if len(views) >= 2]


def read_model(model_dir: Path, scene, rows_by_camera: dict[int, np.ndarray], batch: int, log) -> dict[int, np.ndarray]:
    """Keypoints (rows, 17, 3) per camera index for the given detection rows, read by the model from the video."""
    processor = VitPoseImageProcessor.from_pretrained(VIT / "pretrained", local_files_only=True)
    model = VitPoseForPoseEstimation.from_pretrained(model_dir, local_files_only=True)
    experts = getattr(model.config.backbone_config, "num_experts", 1) or 1
    for module in model.modules():  # ViTPose+: only the body expert (index 0) is used; the others are multiplied by zero
        if hasattr(module, "experts") and getattr(module, "num_experts", 1) > 1:
            module.experts = torch.nn.ModuleList([module.experts[0]])
            module.num_experts = 1
    model = model.cuda().eval()
    frames_source = scene.workspace.frames
    output = {c: np.full((len(rows), 17, 3), np.nan, np.float32) for c, rows in rows_by_camera.items()}
    lock = threading.Lock()
    pending: list[tuple[int, int, torch.Tensor, np.ndarray]] = []  # camera, position, crop tensor, box
    done = {"crops": 0}

    def flush(force=False):
        while len(pending) >= batch or (force and pending):
            part = pending[:batch]
            del pending[:batch]
            pixels = torch.stack([item[2] for item in part]).cuda()
            extra = {"dataset_index": torch.zeros(len(pixels), dtype=torch.long, device="cuda")} if experts > 1 else {}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                maps = model(pixel_values=pixels, **extra).heatmaps.float().cpu()
            decoded = processor.post_process_pose_estimation(
                VitPoseEstimatorOutput(heatmaps=maps), boxes=[[ex.coco(item[3]).tolist() for item in part]])[0]
            for item, pose in zip(part, decoded):
                points = np.concatenate([pose["keypoints"].numpy(), pose["scores"].numpy().reshape(-1, 1)], axis=1)
                output[item[0]][item[1]] = points
            done["crops"] += len(part)

    def camera_thread(index: int):
        camera = scene.cameras[index]
        rows = rows_by_camera[index]
        frame_of_row = camera.detections.frame_of_row[rows]
        order = np.argsort(frame_of_row, kind="stable")
        current, image = -1, None
        for position in order:
            frame = int(frame_of_row[position])
            if frame != current:
                image = cv2.cvtColor(frames_source.read(camera.camera, frame), cv2.COLOR_BGR2RGB)
                current = frame
            box = camera.detections.boxes[rows[position], :4].astype(np.float32)
            tensor = ex.crop(image, box)[0]
            with lock:
                pending.append((index, int(position), tensor, box))
                flush()

    started = time.time()
    threads = [threading.Thread(target=camera_thread, args=(index,), daemon=True) for index in rows_by_camera]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        time.sleep(10)
        log(f"  {done['crops']} crops read ({time.time() - started:.0f} s)")
    with lock:
        flush(force=True)
    del model
    torch.cuda.empty_cache()
    return output


def triangulate(scene, groups, keypoints: dict[int, dict[int, np.ndarray]], geometry: dict, *, gated: bool):
    """``keypoints[camera][row] -> (17, 3)``. Returns per (group, joint): triangulated, views used, mean residual."""
    cameras = [camera for camera in scene.cameras if camera.cam is not None]
    slot = {camera.index: v for v, camera in enumerate(cameras)}
    count = len(groups) * len(BODY)
    native = np.full((len(cameras), count, 2), np.nan)
    usable = np.zeros((len(cameras), count), bool)
    for g, (_key, views) in enumerate(groups):
        for index, row in views.items():
            points = keypoints[index][row][BODY]
            block = slice(g * len(BODY), (g + 1) * len(BODY))
            native[slot[index], block] = points[:, :2]
            usable[slot[index], block] = np.isfinite(points[:, :2]).all(axis=1) & ((points[:, 2] >= scene.joint_peak) if gated else True)
    xyz, used, residual = triangulate_views(
        [camera.cam for camera in cameras], np.nan_to_num(native), usable,
        max_reprojection_px=geometry["max_reprojection_px"] if gated else 1e9,
        min_ray_angle_deg=geometry["min_ray_angle_deg"] if gated else 0.0)
    ok = np.isfinite(xyz).all(axis=1)
    views = used.sum(axis=0)
    with np.errstate(invalid="ignore"):
        mean_residual = np.where(ok, np.nanmean(np.where(used, residual, np.nan), axis=0), np.nan)
        worst = np.where(ok, np.nanmax(np.where(used, residual, -np.inf), axis=0), np.nan)
    return {"ok": ok, "views": views, "residual": mean_residual, "worst": worst, "seen": usable.sum(axis=0),
            "detections": np.repeat([len(v) for _k, v in groups], len(BODY))}


def summary(result: dict) -> dict:
    ok, residual = result["ok"], result["residual"]
    at_least_two = result["detections"] >= 2
    out = {"joints": int(at_least_two.sum()), "triangulated": int(ok.sum()), "share_triangulated": float(ok.sum() / max(at_least_two.sum(), 1)),
           "views_used_mean": float(result["views"][ok].mean()) if ok.any() else None,
           "views_seen_mean": float(result["seen"][at_least_two].mean())}
    if ok.any():
        values = residual[ok]
        out.update(residual_mean_px=float(values.mean()), residual_median_px=float(np.median(values)),
                   residual_p90_px=float(np.percentile(values, 90)), residual_p99_px=float(np.percentile(values, 99)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--t0", type=int, required=True)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--model", action="append", default=[], help="name=directory of a HF ViTPose checkpoint")
    parser.add_argument("--load", action="append", default=[],
                        help="name=keypoints_NAME.npz of an earlier run on the same window (not read again)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = lambda text: print(text, flush=True)  # noqa: E731
    workspace = Workspace(args.dataset)
    geometry = RECIPE["geometry"]
    scene = load_scene(workspace, joint_peak=geometry["joint_peak"], rays=False)
    groups = observations(scene, workspace.root / "rounds" / f"r{args.round:03d}", args.t0, args.count)
    rows_by_camera: dict[int, list[int]] = {}
    for _key, views in groups:
        for index, row in views.items():
            rows_by_camera.setdefault(index, []).append(row)
    rows_by_camera = {index: np.array(sorted(set(rows)), np.int64) for index, rows in rows_by_camera.items()}
    position = {index: {int(row): i for i, row in enumerate(rows)} for index, rows in rows_by_camera.items()}
    crops = sum(len(rows) for rows in rows_by_camera.values())
    log(f"{args.dataset} round {args.round}, instants {args.t0}..{args.t0 + args.count - 1}: {len(groups)} (identity, instant) groups "
        f"seen by 2+ cameras, {crops} detections in {len(rows_by_camera)} cameras")
    report = {"dataset": args.dataset, "round": args.round, "t0": args.t0, "count": args.count, "groups": len(groups),
              "detections": crops, "body_joints": len(groups) * len(BODY), "geometry": geometry, "models": {}}

    def as_lookup(per_camera):  # camera -> row -> (17, 3)
        return {index: {int(row): per_camera[index][i] for row, i in position[index].items()} for index in per_camera}

    readings = {"stored (production path, B fine-tuned)": as_lookup(
        {index: scene.cameras[index].detections.keypoints[rows] for index, rows in rows_by_camera.items()})}
    for item in args.load:
        name, path = item.split("=", 1)
        with np.load(path) as held:
            per_camera = {index: held[scene.cameras[index].camera] for index in rows_by_camera}
        assert all(len(per_camera[index]) == len(rows) for index, rows in rows_by_camera.items()), "another window"
        readings[name] = as_lookup(per_camera)
    for item in args.model:
        name, directory = item.split("=", 1)
        log(f"reading with {name}")
        started = time.time()
        per_camera = read_model(Path(directory), scene, rows_by_camera, args.batch, log)
        np.savez_compressed(args.out / f"keypoints_{name}.npz", **{scene.cameras[index].camera: value for index, value in per_camera.items()})
        readings[name] = as_lookup(per_camera)
        report.setdefault("seconds", {})[name] = round(time.time() - started, 1)
    results = {}
    for name, lookup in readings.items():
        results[name] = {"gated": triangulate(scene, groups, lookup, geometry, gated=True),
                         "all_views": triangulate(scene, groups, lookup, geometry, gated=False)}
        report["models"][name] = {mode: summary(result) for mode, result in results[name].items()}
        log(f"{name}: " + json.dumps(report["models"][name]))
    names = list(results)
    report["paired"] = {}
    for a in names:
        for b in names:
            if a >= b:
                continue
            both = results[a]["all_views"]["ok"] & results[b]["all_views"]["ok"]
            ra, rb = results[a]["all_views"]["residual"][both], results[b]["all_views"]["residual"][both]
            report["paired"][f"{a} | {b}"] = {
                "joints_in_both": int(both.sum()), "all_views_residual_mean_px": [float(ra.mean()), float(rb.mean())],
                "all_views_residual_median_px": [float(np.median(ra)), float(np.median(rb))],
                "first_lower_share": float((ra < rb).mean()),
                "gated_triangulated_first_only": int((results[a]["gated"]["ok"] & ~results[b]["gated"]["ok"]).sum()),
                "gated_triangulated_second_only": int((~results[a]["gated"]["ok"] & results[b]["gated"]["ok"]).sum())}
    (args.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log("complete")


if __name__ == "__main__":
    main()

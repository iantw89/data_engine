"""KPR (keypoint-promptable ReID, Somers et al., ECCV 2024) embeddings of the crops of a crop store.

Runs in KPR's own environment, from its repository, through ``run_safe.py`` (torch.load stays weights-only):

    cd C:\\data_engine_data\\_scratch\\kpr\\repo
    set PYTHONPATH=.   set MPLBACKEND=Agg   set WANDB_MODE=disabled   set HF_HUB_OFFLINE=1
    ..\\venv\\Scripts\\python.exe ..\\run_safe.py C:\\Users\\iantw\\git\\data_engine\\experiments\\part_appearance\\kpr_embed.py golden
                                [--batch 64] [--limit N] [--variants posneg,pos,none]
                                [--cameras golden-0,golden-1] [--threads 2] [--out NAME]

Needs ``extract_crops.py`` and ``kpr_export.py`` for the store. Model: the authors' demo weights (Swin-v2 base,
trained on Occluded-PoseTrack; ``configs/kpr/imagenet/kpr_occ_posetrack_test.yaml``), input 256 x 128, the box crop
as the engine cuts it. Keypoints: the detector's COCO-17 points with their heatmap peak as the confidence; KPR
ignores points at or below ``cfg.model.kpr.keypoints.vis_thresh`` (0.3, the engine's own joint gate). Variants:

    posneg   the target's keypoints as positive prompts, the other people's as negative prompts (the intended use)
    pos      the target's keypoints only
    none     no prompt: the image alone

Writes <scratch>/kpr_emb/<store>/<variant>/<camera>.npz: rows, emb (n, 9, 512) float16 - the foreground embedding
and the eight part embeddings (head, left / right arm, torso, left / right leg, left / right feet), L2-normalised -
and vis (n, 9) the model's part visibility; plus <scratch>/kpr_emb/<store>/cost.json (ms per crop, GPU memory).
This script imports nothing of the engine.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

SCRATCH = Path(r"C:\data_engine_data\_scratch\part_appearance")
CONFIG = "configs/kpr/imagenet/kpr_occ_posetrack_test.yaml"


class Crops:
    """The crop store of ``common.CropStore`` (JPEG blob + index), read without the engine."""

    def __init__(self, directory: Path, camera: str):
        with np.load(directory / f"{camera}.npz") as index:
            self.rows, self.offset, self.geometry = index["rows"].astype(np.int64), index["offset"].astype(np.int64), index["geometry"]
        self.slot = {int(r): i for i, r in enumerate(self.rows)}
        self.blob = np.memmap(directory / f"{camera}.bin", dtype=np.uint8, mode="r")

    def image(self, row: int):
        i = self.slot[int(row)]
        return cv2.imdecode(np.asarray(self.blob[self.offset[i]:self.offset[i + 1]]), cv2.IMREAD_COLOR), self.geometry[i]


def box_crop(image: np.ndarray, geometry, box, keypoints: np.ndarray, negatives: np.ndarray):
    """The box cut out of the stored crop, and the keypoints in its pixels."""
    x0, y0, s = geometry
    a, b = max(0, int(np.floor((box[0] - x0) * s))), max(0, int(np.floor((box[1] - y0) * s)))
    c, d = min(image.shape[1], int(np.ceil((box[2] - x0) * s))), min(image.shape[0], int(np.ceil((box[3] - y0) * s)))
    if c - a < 3 or d - b < 6:
        return None

    def local(points):
        out = points.astype(np.float64).copy()
        out[..., 0] = (out[..., 0] - x0) * s - a
        out[..., 1] = (out[..., 1] - y0) * s - b
        inside = (out[..., 0] >= 0) & (out[..., 0] < c - a) & (out[..., 1] >= 0) & (out[..., 1] < d - b)
        out[..., 2] = np.where(inside, out[..., 2], 0.0)  # a point outside the crop is not a prompt
        out[..., 0], out[..., 1] = np.clip(out[..., 0], 0, c - a - 1), np.clip(out[..., 1], 0, d - b - 1)
        return out

    return np.ascontiguousarray(image[b:d, a:c]), local(keypoints), local(negatives)


def main() -> None:
    from torchreid.data import ImageDataset
    from torchreid.scripts.builder import build_config
    from torchreid.tools.feature_extractor import KPRFeatureExtractor
    from torchreid.utils.tools import extract_test_embeddings

    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    store_name = arguments[0]
    batch, limit = int(options.get("batch", 64)), int(options.get("limit", 0))
    variants = options.get("variants", "posneg,pos,none").split(",")
    out_name = options.get("out", store_name)
    only_cameras = options["cameras"].split(",") if "cameras" in options else None
    if "threads" in options:
        torch.set_num_threads(int(options["threads"]))
        cv2.setNumThreads(int(options["threads"]))
    cfg = build_config(config_path=CONFIG)
    cfg.use_gpu = torch.cuda.is_available()
    extractor = KPRFeatureExtractor(cfg, verbose=False)
    print("vis_thresh", cfg.model.kpr.keypoints.vis_thresh, "| prompt", cfg.model.kpr.keypoints.prompt_masks,
          cfg.model.kpr.keypoints.prompt_preprocess, "| negative prompts", cfg.model.kpr.keypoints.use_negative_keypoints,
          "| test embeddings", cfg.model.kpr.test_embeddings, "| binary visibility", cfg.model.kpr.testing_binary_visibility_score,
          flush=True)

    spent = {"crops": 0, "prepare_s": 0.0, "model_s": 0.0}

    def embed(samples: list[dict]):
        images, prompts = [], []
        t0 = time.time()
        for sample in samples:
            done = ImageDataset.getitem(sample, cfg, extractor.keypoints_to_prompt_masks, extractor.prompt_preprocess,
                                        extractor.keypoints_to_target_masks, extractor.target_preprocess, extractor.preprocess,
                                        load_masks=True)
            images.append(done["image"]), prompts.append(done["prompt_masks"])
        t1 = time.time()
        with torch.inference_mode():
            output = extractor.model(images=torch.stack(images), prompt_masks=torch.stack(prompts))
            embeddings, visibility, _, _ = extract_test_embeddings(output, cfg.model.kpr.test_embeddings)
            embeddings = torch.nn.functional.normalize(embeddings.float(), p=2, dim=-1)
            result = embeddings.cpu().numpy(), visibility.float().cpu().numpy()
        spent["prepare_s"] += t1 - t0
        spent["model_s"] += time.time() - t1
        return result

    source = SCRATCH / "kpr_in" / store_name
    torch.cuda.reset_peak_memory_stats()
    for path in sorted(source.glob("*.npz")):
        camera = path.stem
        if only_cameras is not None and camera not in only_cameras:
            continue
        with np.load(path) as data:
            rows, boxes, keypoints = data["rows"], data["box"], data["keypoints"]
            neg_start, neg_keypoints = data["neg_start"], data["neg_keypoints"]
        if limit:
            rows = rows[:limit]
        crops = Crops(SCRATCH / "crops" / store_name, camera)
        out = {v: (np.zeros((len(rows), 9, 512), np.float16), np.zeros((len(rows), 9), np.float16)) for v in variants}
        valid = np.zeros(len(rows), bool)
        started = time.time()
        for begin in range(0, len(rows), batch):
            prepared, index = [], []
            for i in range(begin, min(begin + batch, len(rows))):
                image, geometry = crops.image(rows[i])
                cut = box_crop(image, geometry, boxes[i], keypoints[i], neg_keypoints[neg_start[i]:neg_start[i + 1]])
                if cut is not None:
                    prepared.append(cut), index.append(i)
            if not prepared:
                continue
            index = np.array(index)
            for variant in variants:
                samples = []
                for image, points, negatives in prepared:
                    if variant == "none":
                        samples.append({"image": image})
                    else:
                        samples.append({"image": image, "keypoints_xyc": points.copy(),
                                        "negative_kps": negatives.copy() if variant == "posneg" else np.zeros((0, 17, 3))})
                embeddings, visibility = embed(samples)
                out[variant][0][index], out[variant][1][index] = embeddings, visibility
            valid[index] = True
            spent["crops"] += len(index)
        for variant in variants:
            target = SCRATCH / "kpr_emb" / out_name / variant
            target.mkdir(parents=True, exist_ok=True)
            np.savez(target / f"{camera}.tmp.npz", rows=rows[valid], emb=out[variant][0][valid], vis=out[variant][1][valid])
            (target / f"{camera}.tmp.npz").replace(target / f"{camera}.npz")
        print(f"{camera}: {int(valid.sum())} crops x {len(variants)} variants in {time.time() - started:.0f} s", flush=True)
    passes = max(spent["crops"] * len(variants), 1)
    cost = {"crops": spent["crops"], "variants": variants, "batch": batch,
            "ms_per_crop_prepare_cpu": round(1000 * spent["prepare_s"] / passes, 2),
            "ms_per_crop_model_gpu": round(1000 * spent["model_s"] / passes, 2),
            "gpu_memory_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20), "gpu_memory_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20)}
    name = "cost.json" if only_cameras is None else f"cost_{'_'.join(only_cameras)}.json"
    (SCRATCH / "kpr_emb" / out_name / name).write_text(json.dumps(cost, indent=1), encoding="utf-8")
    print(cost)


if __name__ == "__main__":
    main()

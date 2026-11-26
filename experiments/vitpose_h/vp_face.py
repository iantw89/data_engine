"""ViTPose-H fine-tune that keeps the face: the release recipe (vp_release.py) plus face supervision.

The curated labels have no face joints (COCO 0-4), only one ``head_center`` point per person. The released
fine-tune (h_plus_ft_v8) left the five face heatmaps unsupervised (``experiment.targets``: ``mask[:5] = False``)
while the shared weights moved, and its face joints drifted to the bottom of the box. This variant adds:

1. **Cached teacher face targets.** The pretrained ViTPose+-H (the release's own starting weights) predicts the
   five face joints once, on every person's un-augmented crop (``cache``). They are stored in image coordinates
   and, during training, go through the same augmentation as the labels (jitter, scale, horizontal flip with
   left/right swapped - the recipe has no rotation) and are drawn as heatmap targets like the body joints,
   weighted by the teacher's confidence (joints under 0.3 are left out). No teacher runs during training.
2. **A head-region hinge.** On frontal views where the teacher is confident, the offset between the annotators'
   ``head_center`` and the teacher's face centroid is measured (in box heights: median and the 90th percentile of
   the remaining distance = the tolerance). In training, the student's face centroid (soft-argmax of the five
   face heatmaps) is pulled towards ``head_center - offset`` only beyond that tolerance: it moves the face as a
   whole and does not fight the teacher about its shape.

Metrics on top of the release's body metrics (reviewed boxes): face joints outside their box (+10%), the
offset-corrected distance from the face centroid to the labelled head point, and agreement with the teacher.

    <cvat_labeling/finetuning/vitpose venv> vp_face.py cache   --model HF_H_PLUS --name hplus
    <same>                                   vp_face.py train   --model HF_H_PLUS --teacher hplus --name h_plus_ft_v8_face [--resume]
    <same>                                   vp_face.py metrics --model DIR --teacher hplus --label LABEL
    <same>                                   vp_face.py metrics --teacher hplus --label teacher   (the cached teacher itself)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_experiment as vp  # noqa: E402
import vp_release as vr  # noqa: E402
from vp_experiment import ex  # noqa: E402

FACE = 5
FLIP19 = np.concatenate([ex.FLIP, [17, 18]])  # 17 COCO joints, then head_center and the expected face centre
CONF = 0.3  # face joints under this teacher confidence are not targets (the engine's joint_peak)
BETA = 30.0  # soft-argmax sharpness on the 64x48 heatmaps
SPLITS = ("train", "val_gym", "val_felix", "test_old", "test_new")
REPORT = ("val_gym", "val_felix", "test_old", "test_new")


@torch.inference_mode()
def predict3(model, processor, images, boxes, batch=16):
    """``vp_experiment.predict`` with the joint confidences: per image, per person, 17 x (x, y, score)."""
    from transformers.models.vitpose.modeling_vitpose import VitPoseEstimatorOutput

    output = []
    for image, image_boxes in zip(images, boxes, strict=True):
        poses = []
        for start in range(0, len(image_boxes), batch):
            part = image_boxes[start:start + batch]
            pixels = torch.stack([ex.crop(image, b)[0] for b in part]).to(vp.DEVICE)
            with vp.amp():
                maps = vp.heatmaps(model, pixels).float().cpu()
            decoded = processor.post_process_pose_estimation(
                VitPoseEstimatorOutput(heatmaps=maps), boxes=[[ex.coco(b).tolist() for b in part]])[0]
            poses.extend([np.concatenate([p["keypoints"].numpy(), p["scores"].numpy()[:, None]], 1).tolist() for p in decoded])
        output.append(poses)
    return output


class OnnxPose:
    """The released ONNX model (onnxruntime CUDA, fp32) behind the same crop and decoding as ``predict3``."""

    def __init__(self, path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=[p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()])

    def maps(self, pixels):
        return torch.from_numpy(self.session.run(None, {"pixel_values": pixels.cpu().numpy()})[0])


@torch.inference_mode()
def predict_onnx(runner, processor, images, boxes, batch=16):
    from transformers.models.vitpose.modeling_vitpose import VitPoseEstimatorOutput

    output = []
    for image, image_boxes in zip(images, boxes, strict=True):
        poses = []
        for start in range(0, len(image_boxes), batch):
            part = image_boxes[start:start + batch]
            maps = runner.maps(torch.stack([ex.crop(image, b)[0] for b in part]))
            decoded = processor.post_process_pose_estimation(
                VitPoseEstimatorOutput(heatmaps=maps), boxes=[[ex.coco(b).tolist() for b in part]])[0]
            poses.extend([np.concatenate([p["keypoints"].numpy(), p["scores"].numpy()[:, None]], 1).tolist() for p in decoded])
        output.append(poses)
    return output


def key(record, index):
    return f"{record['image_sha256']}:{index}"


# --------------------------------------------------------------------------- teacher cache

@torch.inference_mode()
def cache(args):
    parts = vr.sets()
    processor = vp.VitPoseImageProcessor.from_pretrained(vp.VIT / "pretrained", local_files_only=True) \
        if hasattr(vp, "VitPoseImageProcessor") else None
    from transformers import VitPoseImageProcessor
    processor = VitPoseImageProcessor.from_pretrained(vp.VIT / "pretrained", local_files_only=True)
    model, _, _ = vr.load(args.model)
    model.eval()
    out = {}
    for name in SPLITS:
        records = parts[name]
        images = [ex.read_rgb(r["image"]) for r in records]
        poses = predict3(model, processor, images, [[t["box"] for t in r["targets"]] for r in records])
        for record, image_poses in zip(records, poses, strict=True):
            for index, pose in enumerate(image_poses):
                out[key(record, index)] = np.asarray(pose, np.float32).round(2).tolist()
        print("cached", name, sum(len(r["targets"]) for r in records), "people", flush=True)
    offset = fit_offset(parts["train"], out)
    path = vr.RUNS / f"teacher_{args.name}.json"
    ex.save_json(path, {"model": str(args.model), "weights_sha256": ex.digest(args.model / "model.safetensors"),
                        "crop": "experiment.crop, un-augmented, reviewed box", "offset": offset, "poses": out})
    print("OFFSET", json.dumps(offset), "->", path, flush=True)


def face_centroid(points, weights=None):
    """Weighted centroid of the face joints (x, y); weights default to the confidences at or above CONF."""
    w = points[:FACE, 2] * (points[:FACE, 2] >= CONF) if weights is None else weights
    if w.sum() <= 0:
        return None
    return (points[:FACE, :2] * w[:, None]).sum(0) / w.sum()


def fit_offset(records, teacher):
    """head_center - teacher face centroid, in box heights, over frontal confident views of the training set."""
    rows = []
    for record in records:
        for index, target in enumerate(record["targets"]):
            head = np.asarray(target.get("head_center") or [0, 0, 0], np.float32)
            pose = np.asarray(teacher[key(record, index)], np.float32)
            if head[2] <= 0 or min(pose[0, 2], pose[1, 2], pose[2, 2]) < .5:  # nose and both eyes: a frontal view
                continue
            height = target["box"][3] - target["box"][1]
            rows.append((head[:2] - face_centroid(pose)) / height)
    rows = np.asarray(rows)
    offset = np.median(rows, axis=0)
    remaining = np.linalg.norm(rows - offset, axis=1)
    return {"offset_box_heights": offset.round(5).tolist(), "tolerance_box_heights": float(np.percentile(remaining, 90)),
            "median_remaining_box_heights": float(np.median(remaining)), "people": int(len(rows)),
            "rule": "frontal views (teacher nose and both eyes >= .5) of the training split; offset = median of "
                    "(head_center - face centroid) / box height; tolerance = 90th percentile of the distance left"}


# --------------------------------------------------------------------------- training data

def crop19(image, box, points, augment):
    """``experiment.crop`` with 19 points (17 joints, head_center, expected face centre); also returns the scale."""
    from transformers.models.vitpose.image_processing_vitpose import box_to_center_and_scale, get_warp_matrix
    import cv2

    center, scale = box_to_center_and_scale(ex.coco(box), 192, 256)
    if augment:
        center += np.random.uniform(-.08, .08, 2) * scale * 200
        scale *= np.random.uniform(.85, 1.15)
    matrix = get_warp_matrix(0, center * 2, np.array([191, 255]), scale * 200)
    rgb = cv2.warpAffine(image, matrix, (192, 256), flags=cv2.INTER_LINEAR)
    points = np.array(points, np.float32).copy()
    points[:, :2] = points[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    if augment:
        if np.random.rand() < .5:
            rgb = rgb[:, ::-1].copy()
            points[:, 0] = 191 - points[:, 0]
            points = points[FLIP19]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1:] *= np.random.uniform(.9, 1.1, 2)
        hsv[..., 1:] = hsv[..., 1:].clip(0, 255)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    tensor = torch.from_numpy(((rgb.astype(np.float32) / 255 - ex.MEAN) / ex.STD).transpose(2, 0, 1).copy())
    return tensor, points, float(abs(matrix[0, 0]))


class FacePeople(Dataset):
    """(pixels, heatmaps 17, mask 17, expected face centre in heatmap px (2), tolerance in heatmap px, has head)."""

    def __init__(self, records, teacher, offset, augment, lazy=False, face_targets="soft", gate=3.0):
        self.face_targets, self.gate = face_targets, gate
        # lazy: read each image when it is used (DataLoader workers; the eager dict is 2 GB per worker on Windows)
        self.lazy = lazy
        self.images = {} if lazy else {r["image"]: ex.read_rgb(r["image"]) for r in records}
        self.people = [(r, i, t) for r in records for i, t in enumerate(r["targets"])]
        self.teacher, self.augment = teacher, augment
        self.offset = np.asarray(offset["offset_box_heights"], np.float32)
        self.tolerance = float(offset["tolerance_box_heights"])

    def __len__(self):
        return len(self.people)

    def __getitem__(self, index):
        record, i, target = self.people[index]
        height = target["box"][3] - target["box"][1]
        points = np.zeros((19, 3), np.float32)
        points[:17] = np.asarray(target["keypoints"], np.float32)
        points[:FACE] = np.asarray(self.teacher[key(record, i)], np.float32)[:FACE]
        head = np.asarray(target.get("head_center") or [0, 0, 0], np.float32)
        points[17] = head
        points[18, :2] = head[:2] - self.offset * height
        points[18, 2] = head[2]
        image = ex.read_rgb(record["image"]) if self.lazy else self.images[record["image"]]
        # gate: a confident teacher face far from the annotators' head (someone else's head) is not distilled
        gated = False
        centroid = face_centroid(points[:FACE])
        if self.gate and head[2] > 0 and centroid is not None:
            gated = np.linalg.norm(centroid - points[18, :2]) > self.gate * self.tolerance * height
        pixels, points, scale = crop19(image, target["box"], points, self.augment)
        heatmap, mask = ex.targets(points[:17])  # body: labels; face masked out here
        inside = (points[:FACE, 0] >= 0) & (points[:FACE, 0] <= 191) & (points[:FACE, 1] >= 0) & (points[:FACE, 1] <= 255)
        if self.face_targets == "masked":  # first face release: confident teacher joints only, weighted by confidence
            face = points[:FACE, 2] * (points[:FACE, 2] >= CONF) * inside * (not gated)
            mask[:FACE] = torch.from_numpy(face.astype(np.float32))
        else:
            # soft: every face channel is supervised. Inside the crop the target is the teacher's peak at its own height
            # (its confidence), so a face the teacher does not see teaches a weak peak; a face joint outside the crop
            # teaches an empty map. A gated person's face channels are left to the hinge.
            amplitude = np.where(inside, points[:FACE, 2], 0.0).astype(np.float32)
            heatmap[:FACE] *= torch.from_numpy(amplitude)[:, None, None]
            mask[:FACE] = 0.0 if gated else 1.0
        stride = np.array([191 / 47, 255 / 63], np.float32)
        expected = torch.from_numpy(points[18, :2] / stride)
        tolerance = torch.tensor(self.tolerance * height * scale / stride[0], dtype=torch.float32)
        return pixels, heatmap, mask, expected, tolerance, torch.tensor(float(head[2] > 0))


def soft_centroid(maps, weights):
    """Face centroid (heatmap px) from a soft-argmax of channels 0-4; uniform weights where none are given."""
    face = maps[:, :FACE].float()
    n, c, h, w = face.shape
    prob = torch.softmax(face.reshape(n, c, -1) * BETA, -1).reshape(n, c, h, w)
    ys = torch.arange(h, device=maps.device, dtype=torch.float32)
    xs = torch.arange(w, device=maps.device, dtype=torch.float32)
    coords = torch.stack([(prob.sum(2) * xs).sum(-1), (prob.sum(3) * ys).sum(-1)], -1)  # (n, 5, 2)
    w_ = torch.where(weights.sum(1, keepdim=True) > 0, weights, torch.ones_like(weights))
    return (coords * w_[..., None]).sum(1) / w_.sum(1, keepdim=True)


def losses(maps, expected, mask, centre, tolerance, has_head, hinge_weight):
    body = ex.masked_loss(maps[:, FACE:], expected[:, FACE:], mask[:, FACE:])
    face = ex.masked_loss(maps[:, :FACE], expected[:, :FACE], mask[:, :FACE]) if mask[:, :FACE].sum() > 0 else maps.sum() * 0
    # centroid weights: the target's peak height (the teacher's confidence; 0 outside the crop) where the channel is
    # supervised - the v1 weights (mask = confidence, unit peaks) are unchanged by this
    weights = mask[:, :FACE] * expected[:, :FACE].amax((-1, -2))
    distance = torch.linalg.norm(soft_centroid(maps, weights) - centre, dim=-1)
    excess = torch.relu(distance - tolerance) / 48.0
    hinge = (excess ** 2 * has_head).sum() / has_head.sum().clamp_min(1)
    return body, face, hinge, body + face + hinge_weight * hinge


# --------------------------------------------------------------------------- metrics

def face_metrics(records, poses, teacher, offset):
    """Reviewed boxes. poses: per image, per person, 17x3 (x, y, peak)."""
    off = np.asarray(offset["offset_box_heights"]); tol = offset["tolerance_box_heights"]
    outside, confident, head_dist, agree = 0, 0, [], []
    for record, image_poses in zip(records, poses, strict=True):
        for index, (target, pose) in enumerate(zip(record["targets"], image_poses, strict=True)):
            pose = np.asarray(pose, np.float32)
            x0, y0, x1, y1 = target["box"]
            w, h = x1 - x0, y1 - y0
            ok = pose[:FACE, 2] >= CONF
            nx, ny = (pose[:FACE, 0] - x0) / w, (pose[:FACE, 1] - y0) / h
            outside += int((ok & ((nx < -.1) | (nx > 1.1) | (ny < -.1) | (ny > 1.1))).sum())
            confident += int(ok.sum())
            head = np.asarray(target.get("head_center") or [0, 0, 0], np.float32)
            centre = face_centroid(pose)
            if head[2] > 0 and centre is not None:
                head_dist.append(float(np.linalg.norm(head[:2] - centre - off * h) / h))
            if teacher is not None:
                t = np.asarray(teacher[key(record, index)], np.float32)
                both = ok & (t[:FACE, 2] >= CONF)
                agree += (np.linalg.norm(pose[:FACE, :2][both] - t[:FACE, :2][both], axis=1) / h).tolist()
    head_dist, agree = np.asarray(head_dist), np.asarray(agree)
    return {"face_joints_confident": confident,
            "face_outside_box_share": outside / max(confident, 1),
            "head_people": int(len(head_dist)),
            "head_distance_median_box_heights": float(np.median(head_dist)) if len(head_dist) else None,
            "head_distance_p90_box_heights": float(np.percentile(head_dist, 90)) if len(head_dist) else None,
            "head_within_tolerance_share": float((head_dist <= tol).mean()) if len(head_dist) else None,
            "teacher_joints_compared": int(len(agree)),
            "teacher_distance_median_box_heights": float(np.median(agree)) if len(agree) else None,
            "teacher_within_0.05_share": float((agree <= .05).mean()) if len(agree) else None}


def metrics(args):
    from transformers import VitPoseImageProcessor

    parts = vr.sets()
    held = json.loads((vr.RUNS / f"teacher_{args.teacher}.json").read_text())
    teacher, offset = held["poses"], held["offset"]
    report = {"label": args.label, "model": str(args.model or args.onnx or "cached teacher"), "offset": offset}
    processor = VitPoseImageProcessor.from_pretrained(vp.VIT / "pretrained", local_files_only=True)
    runner = OnnxPose(args.onnx) if args.onnx else None
    if args.model:
        model, _, _ = vr.load(args.model)
        model.eval()
    for name in REPORT:
        records = parts[name]
        boxes = [[t["box"] for t in r["targets"]] for r in records]
        if args.model or runner:
            images = [ex.read_rgb(r["image"]) for r in records]
            poses = predict3(model, processor, images, boxes) if args.model else predict_onnx(runner, processor, images, boxes)
            body = ex.metrics(records, boxes, poses)["overall"]
            report[name] = {"body_pck_0.10": body["pck_0.10_matched"], "body_pck_0.05": body["pck_0.05_matched"],
                            "body_mean_px": body["mean_error_px_matched"]}
        else:
            poses = [[teacher[key(r, i)] for i in range(len(r["targets"]))] for r in records]
            body = ex.metrics(records, boxes, poses)["overall"]
            report[name] = {"body_pck_0.10": body["pck_0.10_matched"], "body_pck_0.05": body["pck_0.05_matched"],
                            "body_mean_px": body["mean_error_px_matched"]}
        report[name].update(face_metrics(records, poses, teacher, offset))
        print(args.label, name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in report[name].items()}), flush=True)
    ex.save_json(vr.RUNS / f"face_metrics_{args.label}.json", report)


# --------------------------------------------------------------------------- training

def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def setup(args, parts, teacher, offset):
    """Model, optimizer and loaders with the speed options. None of them changes the recipe: the same effective batch
    (``--batch``, run as ``--micro`` chunks), the same augmentation (cv2, in worker processes), the same loss."""
    from transformers import VitPoseForPoseEstimation

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = VitPoseForPoseEstimation.from_pretrained(args.model, local_files_only=True)
    if args.attn != "eager":
        # the wrapper refuses an attention implementation at load time, but the backbone's attention dispatches on
        # its config at every forward (VitPoseBackboneSelfAttention), so it is set there
        model.backbone.config._attn_implementation = args.attn
        assert model.backbone.encoder.layer[0].attention.attention.config._attn_implementation == args.attn
    parameters = sum(p.numel() for p in model.parameters())
    removed = vp.prune_experts(model)
    model = model.to(vp.DEVICE)
    if args.compile:
        # compile each transformer block (same shapes every step); the expert routing stays eager
        for layer in model.backbone.encoder.layer:
            layer.compile(mode=args.compile)
    lazy = args.workers > 0
    loader = dict(num_workers=args.workers, persistent_workers=lazy, pin_memory=True,
                  worker_init_fn=seed_worker if lazy else None, prefetch_factor=4 if lazy else None)
    train_loader = DataLoader(FacePeople(parts["train"], teacher, offset, True, lazy, args.face_targets, args.gate), batch_size=args.batch, shuffle=True, **loader)
    val_loaders = {n: DataLoader(FacePeople(parts[n], teacher, offset, False, lazy, args.face_targets, args.gate), batch_size=args.batch, shuffle=False, **loader)
                   for n in ("val_gym", "val_felix")}
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 2e-5},
                                   {"params": model.head.parameters(), "lr": 2e-4}], weight_decay=.01, fused=args.fused)
    return model, removed, parameters, train_loader, val_loaders, optimizer


def step(model, optimizer, batch, args):
    pixels, expected, mask, centre, tolerance, has_head = (t.cuda(non_blocking=True) for t in batch)
    optimizer.zero_grad(set_to_none=True)
    sums = torch.zeros(4, device=pixels.device)
    for part in torch.arange(len(pixels), device=pixels.device).split(args.micro):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            maps = vp.heatmaps(model, pixels[part])
        terms = losses(maps, expected[part], mask[part], centre[part], tolerance[part], has_head[part], args.hinge_weight)
        (terms[-1] * (len(part) / len(pixels))).backward()
        sums += torch.stack([t.detach().float() for t in terms]) * len(part)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return sums, len(pixels)


def bench(args):
    """Time ``--steps`` real training steps after warm-up: images/s, share of time waiting for data, GPU memory."""
    parts = vr.sets()
    held = json.loads((vr.RUNS / f"teacher_{args.teacher}.json").read_text())
    model, _, _, train_loader, _, optimizer = setup(args, parts, held["poses"], held["offset"])
    model.train()
    iterator = iter(train_loader)

    def batch():
        nonlocal iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            return next(iterator)

    warm = time.perf_counter()
    for _ in range(8):
        step(model, optimizer, batch(), args)
    torch.cuda.synchronize()
    warm = time.perf_counter() - warm
    torch.cuda.reset_peak_memory_stats()
    wait = compute = 0.0
    images = 0
    for _ in range(args.steps):
        t0 = time.perf_counter()
        b = batch()
        t1 = time.perf_counter()
        _, n = step(model, optimizer, b, args)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        wait += t1 - t0
        compute += t2 - t1
        images += n
    total = wait + compute
    result = {"config": {k: getattr(args, k) for k in ("workers", "micro", "batch", "fused", "attn", "tf32", "compile")},
              "images_per_s": round(images / total, 1), "data_wait_share": round(wait / total, 3),
              "train_seconds_per_epoch_estimate": round(len(train_loader.dataset) / (images / total)),
              "warmup_seconds": round(warm, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
    print("BENCH", json.dumps(result), flush=True)

def train(args):
    from transformers import VitPoseImageProcessor

    vp.seed_everything(args.seed)
    parts = vr.sets()
    held = json.loads((vr.RUNS / f"teacher_{args.teacher}.json").read_text())
    teacher, offset = held["poses"], held["offset"]
    processor = VitPoseImageProcessor.from_pretrained(vp.VIT / "pretrained", local_files_only=True)
    out = vr.RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "resume.pt"
    if (out / "provenance.json").exists() and not (args.resume and state_path.exists()):
        raise FileExistsError("this run exists: use --resume to continue it, or a new name")
    model, removed, parameters, train_loader, val_loaders, optimizer = setup(args, parts, teacher, offset)
    ex.save_json(out / "provenance.json", {
        "model": str(args.model), "weights_sha256": ex.digest(args.model / "model.safetensors"), "parameters": parameters,
        "teacher": args.teacher, "teacher_weights_sha256": held["weights_sha256"], "offset": offset, "seed": args.seed,
        "command": sys.argv, "data": vr.DATA.name, "records_sha256": ex.digest(vr.DATA / "records.json"),
        "recipe": "vp_release.py (curated v8, held-out felix validation, same optimizer/schedule/augmentation) plus face "
                  "targets from the cached teacher (confidence-weighted, >= 0.3) and a head-region hinge",
        "loss": "body masked MSE (labels, joints 5-16) + face masked MSE (teacher, joints 0-4) + hinge_weight * "
                "mean over people with a head label of (max(0, |soft-argmax face centroid - (head_center - offset)| - tolerance) / 48)^2",
        "hinge_weight": args.hinge_weight, "beta": BETA, "face_targets": args.face_targets, "gate_tolerances": args.gate,
        "selection": "lowest body-only masked heatmap MSE over val_gym + val_felix (the release's rule, so the body side is comparable)",
        "training": {"max_epochs": args.epochs, "patience": args.patience, "batch": args.batch, "micro_batch": args.micro,
                     "workers": args.workers, "fused_adamw": args.fused, "attention": args.attn, "tf32": args.tf32,
                     "compile": args.compile}})
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: .1 + .9 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2)
    best, stale, history, first = float("inf"), 0, [], 1
    if args.resume and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        best, stale, history, first = state["best"], state["stale"], state["history"], state["epoch"] + 1
        random.setstate(state["python"]); np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"]); torch.cuda.set_rng_state_all(state["cuda"])
        del state
        print("RESUMED after epoch", first - 1, flush=True)
    # validation is not augmented: its inputs are the same every epoch, so they are built once and kept on the GPU
    # (about 0.6 GB for val_gym + val_felix); each epoch's validation is then forward passes only
    val_cache = {name: [tuple(t.cuda() for t in batch) for batch in loader] for name, loader in val_loaders.items()}
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, args.epochs + 1):
        if stale >= args.patience:
            break
        started = time.perf_counter()
        model.train()
        sums = np.zeros(4); count = 0
        for batch in train_loader:
            batch_sums, n = step(model, optimizer, batch, args)
            sums += batch_sums.cpu().numpy()
            count += n
        model.eval()
        val = {}
        with torch.inference_mode():
            for name, batches in val_cache.items():
                acc = torch.zeros(4, device="cuda"); n = 0
                for pixels, expected, mask, centre, tolerance, has_head in batches:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        maps = torch.cat([vp.heatmaps(model, p) for p in pixels.split(args.micro)])
                    terms = losses(maps, expected, mask, centre, tolerance, has_head, args.hinge_weight)
                    acc += torch.stack([t.float() for t in terms]) * len(pixels); n += len(pixels)
                val[name] = acc.cpu().numpy() / n
        body_val = float(np.mean([v[0] for v in val.values()]))
        improved = body_val < best
        if improved:
            best, stale = body_val, 0
            vp.save(model, removed, out / "best")
            processor.save_pretrained(out / "best")
            ex.save_json(out / "selection.json", {"epoch": epoch, "val_body_mse": body_val})
        else:
            stale += 1
        item = {"epoch": epoch, "train": dict(zip(("body", "face", "hinge", "total"), (sums / count).round(6).tolist())),
                **{f"{n}": dict(zip(("body", "face", "hinge", "total"), v.round(6).tolist())) for n, v in val.items()},
                "val_body_mse": body_val, "selected": improved, "seconds": time.perf_counter() - started, "stale": stale}
        history.append(item)
        ex.save_json(out / "history.json", history)
        print("EPOCH", json.dumps(item), flush=True)
        scheduler.step()
        if epoch % args.resume_every and stale < args.patience and epoch < args.epochs:
            continue  # the resume state (model + optimizer, 7.6 GB) is written every --resume-every epochs
        temporary = out / "resume.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "best": best, "stale": stale, "history": history, "python": random.getstate(),
                    "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}, temporary)
        os.replace(temporary, state_path)
    ex.save_json(out / "training_summary.json", {"epochs": len(history), "best_val_body_mse": best,
                                                 "selected_epoch": json.loads((out / "selection.json").read_text())["epoch"],
                                                 "max_gpu_memory_bytes": torch.cuda.max_memory_allocated()})
    state_path.unlink(missing_ok=True)
    print("COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cache", "train", "metrics", "bench"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--onnx", type=Path, help="metrics of an ONNX release instead of a checkpoint")
    parser.add_argument("--name")
    parser.add_argument("--teacher")
    parser.add_argument("--label")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--micro", type=int, default=8, help="micro-batch per forward/backward (release: 8 = batch 16 / accumulate 2)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--attn", default="eager", choices=("eager", "sdpa", "flash_attention_2"))
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--compile", default=None, choices=(None, "default", "max-autotune-no-cudagraphs"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--resume-every", type=int, default=3, help="write the resume state every N epochs")
    parser.add_argument("--hinge-weight", type=float, default=0.05)
    parser.add_argument("--face-targets", default="soft", choices=("soft", "masked"),
                        help="soft (v2): every face channel supervised, teacher peak at its confidence, empty outside the "
                             "crop; masked (v1 release): confident teacher joints inside the crop only")
    parser.add_argument("--gate", type=float, default=3.0,
                        help="drop the teacher face where it is more than GATE x tolerance from the labelled head "
                             "(someone else's head); 0 = off (v1)")
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    {"cache": cache, "train": train, "metrics": metrics, "bench": bench}[args.mode](args)


if __name__ == "__main__":
    main()

"""ViTPose size comparison (2026-11-23), with the protocol of cvat_labeling/finetuning/vitpose/experiment.py.

A scratch copy: nothing under cvat_labeling is written. That script's own functions (crop, targets, People,
masked_loss, metrics) are imported, so crops (3:4, x1.25, 256x192), augmentation, loss, decode (HF UDP/DARK) and
metrics are the ones curated v6 was trained and scored with. The one addition is ``dataset_index`` for the ViTPose+
checkpoints (mixture of experts; index 0 is the COCO body expert).

    vp_experiment.py eval  --model DIR --name NAME                       -> runs/eval_NAME/metrics.json
    vp_experiment.py train --model DIR --name NAME --data curated_v6     -> runs/NAME/{best,best_loss,history.json,...}

Evaluation sets (people, images):
    val   curated_v6 validation: 341 people, 42 images, cameras of the 20250505071549 recording, frames 240..300.
          Used to select every fine-tuned checkpoint (and curated v6 itself): not an independent test.
    test  curated_v7_al test: 448 people, 55 images drawn at random from two felix recordings that no model here
          was trained on. Labels are human-reviewed prelabels of the curated v6 models (see the report).
Protocols: ``oracle`` - the reviewed boxes; ``fixed`` - the boxes of the curated v6 YOLO (conf .25, IoU .3), the
same for every model, matched to the reviewed people (IoU >= .1); a missed person counts as missed joints.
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

SCRATCH = Path(r"C:\data_engine_data\_scratch\vitpose_h")
os.environ.setdefault("HF_HOME", str(SCRATCH / "hf_download"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
VIT = Path(r"C:\Users\iantw\git\cvat_labeling\finetuning\vitpose")
FT = VIT.parent
sys.path.insert(0, str(FT))
sys.path.insert(0, str(VIT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor  # noqa: E402
from transformers.models.vitpose.modeling_vitpose import VitPoseEstimatorOutput  # noqa: E402

import experiment as ex  # noqa: E402  (cvat_labeling/finetuning/vitpose/experiment.py)

V6_RUN = Path(r"C:\cvat_labeling_data\20250505071549\pilot\vitpose_curated_v6_20261101\training")
DETECTOR = FT / "runs" / "curated_v6" / "weights" / "best.pt"
DEVICE = "cuda"  # --device cpu: the same protocol in fp32 on the CPU (when the GPU's memory is taken)


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16) if DEVICE == "cuda" else torch.autocast("cpu", enabled=False)


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


JOINTS = {"shoulders": (5, 6), "elbows": (7, 8), "wrists": (9, 10), "hips": (11, 12), "knees": (13, 14), "ankles": (15, 16)}


def heatmaps(model, pixels):
    experts = getattr(model.config.backbone_config, "num_experts", 1) or 1
    extra = {"dataset_index": torch.zeros(len(pixels), dtype=torch.long, device=pixels.device)} if experts > 1 else {}
    return model(pixel_values=pixels, **extra).heatmaps


def prune_experts(model):
    """ViTPose+ evaluates all six dataset experts in every block and multiplies five of them by zero. With the body
    expert (index 0) alone the output is the same; a third of the block's multiplications and 262M parameters
    (their gradients and optimizer state: 4 GB) go. Returns the experts taken out, for ``save``."""
    removed = []
    for module in model.modules():
        if hasattr(module, "experts") and hasattr(module, "num_experts") and module.num_experts > 1:
            removed.append((module, list(module.experts)[1:]))
            module.experts = torch.nn.ModuleList([module.experts[0]])
            module.num_experts = 1
    return removed


def save(model, removed, path):
    """Save a complete ViTPose+ checkpoint: the trained body expert and the other experts as they came."""
    for module, others in removed:
        module.experts = torch.nn.ModuleList([module.experts[0], *others])
        module.num_experts = len(module.experts)
    model.save_pretrained(path)
    for module, _others in removed:
        module.experts = torch.nn.ModuleList([module.experts[0]])
        module.num_experts = 1


@torch.inference_mode()
def predict(model, processor, images, boxes, batch=16):
    output = []
    for image, image_boxes in zip(images, boxes, strict=True):
        poses = []
        for start in range(0, len(image_boxes), batch):
            part = image_boxes[start:start + batch]
            pixels = torch.stack([ex.crop(image, b)[0] for b in part]).to(DEVICE)
            with amp():
                maps = heatmaps(model, pixels).float().cpu()
            decoded = processor.post_process_pose_estimation(
                VitPoseEstimatorOutput(heatmaps=maps), boxes=[[ex.coco(b).tolist() for b in part]])[0]
            poses.extend([p["keypoints"].numpy().tolist() for p in decoded])
        output.append(poses)
    return output


def load_sets():
    v6 = json.loads((FT / "data" / "curated_v6" / "records.json").read_text())
    v7 = json.loads((FT / "data" / "curated_v7_al" / "records.json").read_text())
    val = [r for r in v6 if r["split"] == "val"]
    test = [r for r in v7 if r["split"] == "test"]
    cache = json.loads((V6_RUN / "yolo_predictions.json").read_text())
    assert cache["finetuned"]["sha256"] == ex.digest(DETECTOR)
    assert json.loads((V6_RUN / "provenance.json").read_text())["records_sha256"] == ex.digest(FT / "data" / "curated_v6" / "records.json")
    test_cache = SCRATCH / "runs" / "yolo_test_predictions.json"
    if test_cache.exists():
        detected = json.loads(test_cache.read_text())
    else:
        detected = detector_outputs(test, DETECTOR)
        detected["records_sha256"] = ex.digest(FT / "data" / "curated_v7_al" / "records.json")
        test_cache.parent.mkdir(parents=True, exist_ok=True)
        ex.save_json(test_cache, detected)
    return {"val": {"records": val, "fixed": cache["finetuned"]["boxes"]},
            "test": {"records": test, "fixed": detected["boxes"]}}


def detector_outputs(records, checkpoint):
    """experiment.detector_outputs on the chosen device (same thresholds: conf .25, IoU .3, 1280, no half)."""
    from ultralytics import YOLO

    model = YOLO(checkpoint)
    device = 0 if DEVICE == "cuda" else "cpu"
    results = [model.predict(r["image"], imgsz=1280, rect=False, device=device, conf=.25, iou=.3, max_det=300, half=False,
                             verbose=False)[0] for r in records]
    return {"boxes": [p.boxes.xyxy.cpu().tolist() for p in results], "poses": [p.keypoints.data.cpu().tolist() for p in results],
            "scores": [p.boxes.conf.cpu().tolist() for p in results], "sha256": ex.digest(checkpoint), "checkpoint": str(checkpoint),
            "device": DEVICE}


def breakdown(records, result):
    """Per joint pair, visibility, person height and border contact, over the joints that were scored."""
    rows = []
    samples = iter(result["samples"])
    for record in records:
        for target in record["targets"]:
            sample = next(samples)
            x0, y0, x1, y1 = target["box"]
            border = x0 <= 2 or y0 <= 2 or x1 >= record["width"] - 3 or y1 >= record["height"] - 3
            for joint, visible, error, normalized in zip(sample["joint_indices"], sample["visibility"], sample["errors_px"],
                                                         sample["normalized_errors"], strict=True):
                rows.append((joint, visible, error, normalized, y1 - y0, border))
    data = np.array(rows, np.float64).reshape(-1, 6)

    def stat(mask):
        part = data[mask]
        if not len(part):
            return {"joints": 0}
        return {"joints": int(len(part)), "pck_0.10": float((part[:, 3] <= .1).mean()), "pck_0.05": float((part[:, 3] <= .05).mean()),
                "mean_px": float(part[:, 2].mean()), "median_px": float(np.median(part[:, 2])),
                "p90_px": float(np.percentile(part[:, 2], 90))}

    groups = {"all": stat(np.ones(len(data), bool)), "visible": stat(data[:, 1] == 2), "occluded": stat(data[:, 1] == 1),
              "height_under_100px": stat(data[:, 4] < 100), "height_100_200px": stat((data[:, 4] >= 100) & (data[:, 4] < 200)),
              "height_200px_up": stat(data[:, 4] >= 200), "box_at_border": stat(data[:, 5] == 1), "box_inside": stat(data[:, 5] == 0)}
    for name, pair in JOINTS.items():
        groups[name] = stat(np.isin(data[:, 0], pair))
    return groups, data


def evaluate(model, processor, sets, images, out: Path | None = None):
    report = {}
    for name, item in sets.items():
        records = item["records"]
        golden = [[t["box"] for t in r["targets"]] for r in records]
        for protocol, boxes in (("oracle", golden), ("fixed", item["fixed"])):
            sync()
            started = time.perf_counter()
            poses = predict(model, processor, images[name], boxes)
            sync()
            seconds = time.perf_counter() - started
            result = ex.metrics(records, boxes, poses)
            groups, data = breakdown(records, result)
            report[f"{name}_{protocol}"] = {"overall": result["overall"], "groups": groups, "seconds": seconds,
                                            "crops": sum(len(b) for b in boxes)}
            if out is not None:
                np.save(out / f"joints_{name}_{protocol}.npy", data)  # joint, visibility, px, normalized, height, border
    return report


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("eval", "train"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", default="curated_v6")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--accumulate", type=int, default=1,
                        help="split every batch into this many parts and accumulate their gradients: the same update as "
                             "the whole batch (no batch-dependent layer; the parts are weighted by their supervised joints), "
                             "with the memory of batch/accumulate. ViTPose+-H at 16 needs 20 GB.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    global DEVICE
    DEVICE = args.device
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    sets = load_sets()
    images = {name: [ex.read_rgb(r["image"]) for r in item["records"]] for name, item in sets.items()}
    processor = VitPoseImageProcessor.from_pretrained(VIT / "pretrained", local_files_only=True)
    model = VitPoseForPoseEstimation.from_pretrained(args.model, local_files_only=True)
    parameters = sum(p.numel() for p in model.parameters())
    removed = prune_experts(model)
    model.to(DEVICE)
    info = {"model": str(args.model), "name": args.name, "parameters": parameters,
            "parameters_used": sum(p.numel() for p in model.parameters()), "weights_sha256": ex.digest(args.model / "model.safetensors"),
            "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu fp32", "seed": args.seed, "command": sys.argv}

    if args.mode == "eval":
        out = SCRATCH / "runs" / f"eval_{args.name}"
        out.mkdir(parents=True, exist_ok=True)
        model.eval()
        report = evaluate(model, processor, sets, images, out)
        ex.save_json(out / "metrics.json", {**info, "report": report})
        print("EVAL", args.name, json.dumps({k: {m: v["overall"][m] for m in ("pck_0.10_matched", "pck_0.10_end_to_end", "mean_error_px_matched")}
                                              for k, v in report.items()}), flush=True)
        return

    out = SCRATCH / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "provenance.json").exists():
        raise FileExistsError("use a new training output directory rather than overwrite an existing run")
    records_path = FT / "data" / args.data / "records.json"
    records = json.loads(records_path.read_text())
    train = [r for r in records if r["split"] == "train"]
    val = sets["val"]["records"]
    assert sorted(r["image_sha256"] for r in records if r["split"] == "val") == sorted(r["image_sha256"] for r in val), "the validation split is curated v6's"
    test_images = {r["image_sha256"] for r in sets["test"]["records"]}
    assert not test_images & {r["image_sha256"] for r in train}, "the test images are never trained on"
    fixed_boxes = sets["val"]["fixed"]
    provenance = {**info, "data": args.data, "records_sha256": ex.digest(records_path),
                  "split": {"train_images": len(train), "train_people": sum(len(r["targets"]) for r in train),
                            "val_images": len(val), "val_people": sum(len(r["targets"]) for r in val)},
                  "training": {"max_epochs": args.epochs, "patience": args.patience, "batch": args.batch,
                               "accumulate": args.accumulate, "optimizer": "AdamW",
                               "backbone_lr": 2e-5, "head_lr": 2e-4, "weight_decay": .01, "schedule": "cosine decay to 10% initial LR",
                               "precision": "bfloat16 autocast; fp32 MSE and weights", "recipe": "cvat_labeling/finetuning/vitpose/experiment.py",
                               "selection": "max fixed curated-v6-YOLO-box validation body PCK@.10; latest on ties",
                               "early_stopping": f"{args.patience} consecutive epochs without lower golden-box validation masked heatmap MSE"},
                  "script_sha256": ex.digest(__file__), "recipe_script_sha256": ex.digest(VIT / "experiment.py")}
    ex.save_json(out / "provenance.json", provenance)
    model.eval()
    before = evaluate(model, processor, sets, images)
    ex.save_json(out / "pretrained_metrics.json", before)
    print("BASELINE", json.dumps({k: v["overall"]["pck_0.10_end_to_end"] for k, v in before.items()}), flush=True)
    torch.cuda.empty_cache()
    train_loader = DataLoader(ex.People(train, True), batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(ex.People(val, False), batch_size=args.batch, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 2e-5},
                                   {"params": model.head.parameters(), "lr": 2e-4}], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: .1 + .9 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2)
    best_pck, best_loss, stale, history = -1., float("inf"), 0, []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_sum, train_count = 0., 0
        for pixels, expected, mask in train_loader:
            pixels, expected, mask = pixels.cuda(), expected.cuda(), mask.cuda()
            optimizer.zero_grad(set_to_none=True)
            total, value = mask.sum().clamp_min(1), 0.
            for part in torch.arange(len(pixels), device=pixels.device).chunk(args.accumulate):
                if not len(part) or not mask[part].sum():
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    piece = ex.masked_loss(heatmaps(model, pixels[part]), expected[part], mask[part]) * (mask[part].sum() / total)
                if not torch.isfinite(piece):
                    raise RuntimeError("nonfinite training loss")
                piece.backward()
                value += piece.item()
            loss = torch.tensor(value)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            train_sum += loss.item() * mask.sum().item()
            train_count += mask.sum().item()
        model.eval()
        val_sum, val_count = 0., 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for pixels, expected, mask in val_loader:
                expected, mask = expected.cuda(), mask.cuda()
                maps = torch.cat([heatmaps(model, part) for part in pixels.cuda().chunk(args.accumulate)])
                loss = ex.masked_loss(maps, expected, mask)
                val_sum += loss.item() * mask.sum().item()
                val_count += mask.sum().item()
        fixed = ex.metrics(val, fixed_boxes, predict(model, processor, images["val"], fixed_boxes))
        pck, val_loss = fixed["overall"]["pck_0.10_end_to_end"], val_sum / val_count
        if pck >= best_pck:
            best_pck = pck
            save(model, removed, out / "best")
            processor.save_pretrained(out / "best")
            ex.save_json(out / "selection.json", {"epoch": epoch, "pck_0.10_end_to_end": pck, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            save(model, removed, out / "best_loss")
        else:
            stale += 1
        item = {"epoch": epoch, "train_mse": train_sum / train_count, "val_mse": val_loss, "fixed_detector_pck_0.10_end_to_end": pck,
                "seconds": time.perf_counter() - epoch_start, "loss_patience_used": stale}
        history.append(item)
        ex.save_json(out / "history.json", history)
        print("EPOCH", json.dumps(item), flush=True)
        scheduler.step()
        if stale >= args.patience:
            break
    ex.save_json(out / "training_summary.json", {"seconds": time.perf_counter() - started, "epochs": len(history),
                 "stopping": "loss_patience" if stale >= args.patience else "epoch_bound", "best_val_loss": best_loss,
                 "max_gpu_memory_bytes": torch.cuda.max_memory_allocated()})
    del optimizer, scheduler
    torch.cuda.empty_cache()
    for which in ("best", "best_loss"):
        state = VitPoseForPoseEstimation.from_pretrained(out / which, local_files_only=True).state_dict()
        model.load_state_dict({key: value for key, value in state.items() if key in model.state_dict()})
        del state
        model.eval()
        target = out / f"eval_{which}"
        target.mkdir(exist_ok=True)
        report = evaluate(model, processor, sets, images, target)
        ex.save_json(target / "metrics.json", {**info, "checkpoint": which, "report": report})
        print("FINAL", which, json.dumps({k: {m: v["overall"][m] for m in ("pck_0.10_matched", "pck_0.10_end_to_end", "mean_error_px_matched")}
                                           for k, v in report.items()}), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()

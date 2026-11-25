"""Fine-tune RF-DETR on the comparison's training images (class person), with the package's own recipe.

    <scratch venv> train_rfdetr.py --name rfdetr_l_ft_704 --resolution 704 [--size large] [--batch 2 --accum 8]

Data: ``<scratch>/data_coco`` (``make_data.py``): 440 training images; val_gym + val_felix (129 images) are the
``valid`` folder the package selects its best checkpoint on (COCO mAP of the EMA weights, its default rule) and stops
on (no better validation mAP for 10 epochs). The test images are not in that directory at all.
Recipe: the package defaults (AdamW, lr 1e-4, encoder 1.5e-4 with layer decay, EMA, multi-scale, its augmentation),
effective batch 16 as its documentation asks (batch x accumulation), at most 60 epochs, seed 0.
Resumable: run the same command again and it continues from the newest ``checkpoint_<epoch>.ckpt`` of the run
directory (one is written every third epoch).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

SCRATCH = Path(r"C:\data_engine_data\_scratch\rfdetr")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--size", default="large")
    parser.add_argument("--resolution", type=int, default=704)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--data", default="data_coco", help="data set folder in scratch (data_coco_native: make_native.py's 2048x1536 images)")
    parser.add_argument("--keep-aspect", action="store_true",
                        help="train on the frames' own aspect (4:3): --resolution is then the SHORT side; see KEEP_ASPECT")
    parser.add_argument("--checkpointing", action="store_true", help="gradient checkpointing in the backbone (less GPU memory)")
    args = parser.parse_args()
    import rfdetr
    import torch

    torch.backends.cudnn.benchmark = False
    out = SCRATCH / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    cls = {"large": "RFDETRLarge", "medium": "RFDETRMedium", "xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}[args.size]
    model = getattr(rfdetr, cls)(resolution=args.resolution, gradient_checkpointing=args.checkpointing)
    archives = sorted(out.glob("checkpoint_*.ckpt"), key=lambda path: int(path.stem.split("_")[1]))
    last = archives[-1] if archives else out / "none"
    options = dict(dataset_dir=str(SCRATCH / args.data), output_dir=str(out), epochs=args.epochs, batch_size=args.batch,
                   grad_accum_steps=args.accum, early_stopping=True, early_stopping_patience=10, seed=0, num_workers=0,
                   tensorboard=False, run_test=False, checkpoint_interval=3, progress_bar=None)
    if args.keep_aspect:
        # KEEP_ASPECT. The package's default recipe makes every training image square twice over: the data transform
        # (square_resize_div_64) and the per-batch multi-scale hook (F.interpolate to one int size). Off: the transform
        # resizes the short side to a scale of the multi-scale set per sample and keeps the aspect; the batch is padded
        # to the patch-and-window multiple. Its long-side cap (_COCO_MAX_SIZE, 1333 for COCO) is raised so that a 4:3
        # frame at the largest scale (short side resolution + 5 x 40) is not shrunk.
        import rfdetr.datasets.coco as coco_module
        coco_module._COCO_MAX_SIZE = int((args.resolution + 5 * 40) * 4 / 3) + 40
        options.update(square_resize_div_64=False, multi_scale="per-sample")
        # NO PADDING. A 4:3 scale's long side is rarely a multiple of patch x windows (40), so the batch would be padded
        # and the decoder's valid-size ratios come from the padding mask downsampled to the 20 px patch grid - rounded
        # by up to a patch. A first run showed the consequence: boxes 1-3 px too far right, growing with x (validation
        # mAP50:95 0.59 against 0.65 square, mAP50 level). So every training image is resized to the nearest multiples
        # of 40 after the augmentation (aspect changes by at most ~1.5%); the targets are normalised, so they stay exact.
        import torch.nn.functional as F

        original_getitem = coco_module.CocoDetection.__getitem__

        def getitem_div40(self, idx):
            image, target = original_getitem(self, idx)
            height, width = image.shape[-2:]
            size = (max(40, round(height / 40) * 40), max(40, round(width / 40) * 40))
            if size != (height, width):
                image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
                target["size"] = torch.tensor(size)
            return image, target

        coco_module.CocoDetection.__getitem__ = getitem_div40
    if last.is_file():
        options["resume"] = str(last)
    (out / "command.json").write_text(json.dumps({**vars(args), "options": options, "rfdetr": getattr(rfdetr, "__version__", None),
                                                  "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1), encoding="utf-8")
    model.train(**options)
    print("training finished", flush=True)

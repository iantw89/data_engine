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
    options = dict(dataset_dir=str(SCRATCH / "data_coco"), output_dir=str(out), epochs=args.epochs, batch_size=args.batch,
                   grad_accum_steps=args.accum, early_stopping=True, early_stopping_patience=10, seed=0, num_workers=0,
                   tensorboard=False, run_test=False, checkpoint_interval=3, progress_bar=None)
    if last.is_file():
        options["resume"] = str(last)
    (out / "command.json").write_text(json.dumps({**vars(args), "options": options, "rfdetr": getattr(rfdetr, "__version__", None),
                                                  "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1), encoding="utf-8")
    model.train(**options)
    print("training finished", flush=True)

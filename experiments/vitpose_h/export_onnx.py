"""Export a local Hugging Face ViTPose / ViTPose+ checkpoint to dynamic-batch ONNX heatmaps.

A scratch copy of data_management/scripts/export_live_vitpose.py (same opset, input and output names, eager
attention), with one addition for ViTPose+ checkpoints (mixture of experts): the graph holds the COCO body expert
(``dataset_index`` 0) alone, so the exported model takes ``pixel_values`` only, like the base model. The checkpoint
evaluates all six experts in every block and multiplies five by zero; leaving those out does not change the output
(checked: maximum difference 0) and removes about 29% of a block's multiplications.
Weights above 2 GB are written as external data next to the .onnx file.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-experts", action="store_true", help="export all six experts (for timing the difference)")
    args = parser.parse_args()
    import onnx
    import torch
    from transformers import VitPoseForPoseEstimation

    torch.set_num_threads(8)
    model = VitPoseForPoseEstimation.from_pretrained(args.model, local_files_only=True, attn_implementation="eager").cpu().eval()
    experts = getattr(model.config.backbone_config, "num_experts", 1) or 1
    if experts > 1 and not args.keep_experts:
        for module in model.modules():
            if hasattr(module, "experts") and getattr(module, "num_experts", 1) > 1:
                module.experts = torch.nn.ModuleList([module.experts[0]])
                module.num_experts = 1

    class Heatmaps(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            if experts > 1:
                index = torch.zeros(pixel_values.shape[0], dtype=torch.long)
                return self.model(pixel_values=pixel_values, dataset_index=index).heatmaps
            return self.model(pixel_values=pixel_values).heatmaps

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            Heatmaps(), (torch.zeros(2, 3, 256, 192),), str(args.output),
            input_names=["pixel_values"], output_names=["heatmaps"],
            dynamic_axes={"pixel_values": {0: "people"}, "heatmaps": {0: "people"}},
            opset_version=17, dynamo=False,
        )
    onnx.checker.check_model(str(args.output))
    size = sum(f.stat().st_size for f in args.output.parent.iterdir() if f.is_file())
    print(f"Validated dynamic-batch ONNX: {args.output} ({size / 2**30:.2f} GB in its directory, experts={experts})")


if __name__ == "__main__":
    main()

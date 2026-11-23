"""How long a training step of a ViTPose checkpoint takes here, and how much GPU memory it holds."""
import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers import VitPoseForPoseEstimation

path, micro, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deterministic = len(sys.argv) > 4 and sys.argv[4] == "det"
if deterministic:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
model = VitPoseForPoseEstimation.from_pretrained(path, local_files_only=True)
if len(sys.argv) > 5 and sys.argv[5] == "prune":
    for module in model.modules():
        if hasattr(module, "experts") and getattr(module, "num_experts", 1) > 1:
            module.experts = torch.nn.ModuleList([module.experts[0]]); module.num_experts = 1
print("parameters", sum(p.numel() for p in model.parameters()) // 10**6, "M", flush=True)
model = model.cuda().train()
experts = getattr(model.config.backbone_config, "num_experts", 1) or 1
opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 2e-5}, {"params": model.head.parameters(), "lr": 2e-4}], weight_decay=.01)
x = torch.randn(micro, 3, 256, 192, device="cuda")
y = torch.rand(micro, 17, 64, 48, device="cuda")
extra = {"dataset_index": torch.zeros(micro, dtype=torch.long, device="cuda")} if experts > 1 else {}
gb = lambda v: round(v / 2**30, 2)
for step in range(steps):
    torch.cuda.synchronize(); t = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ((model(pixel_values=x, **extra).heatmaps.float() - y) ** 2).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    opt.step()
    torch.cuda.synchronize()
    print(f"step {step}: {time.perf_counter() - t:.3f} s for {micro} samples; allocated {gb(torch.cuda.memory_allocated())} GB, reserved {gb(torch.cuda.memory_reserved())} GB, peak {gb(torch.cuda.max_memory_allocated())} GB", flush=True)
model.eval()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for batch in (8, 32):
        xb = torch.randn(batch, 3, 256, 192, device="cuda"); eb = {"dataset_index": torch.zeros(batch, dtype=torch.long, device="cuda")} if experts > 1 else {}
        model(pixel_values=xb, **eb); torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(5): model(pixel_values=xb, **eb)
        torch.cuda.synchronize(); print(f"inference batch {batch}: {5 * batch / (time.perf_counter() - t):.0f} crops/s", flush=True)

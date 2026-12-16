"""Print what is inside a checkpoint: parameter count, every tensor's shape/dtype/stats, file size, NaN check.

  python scripts/inspect_weights.py                      # checkpoints/final.pt
  python scripts/inspect_weights.py path/to/other.pt
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "checkpoints", "final.pt")
ck = torch.load(path, map_location="cpu", weights_only=False)
state = ck["state"]

print(f"file: {path}")
print(f"file size: {os.path.getsize(path)/1e6:.2f} MB")
print(f"format: PyTorch checkpoint (dict with keys: {', '.join(k for k in ck if k != 'opt')})")
cfg = ck["cfg"]
print("model config:", {k: v for k, v in cfg.items() if k != "vocab_sizes"})
print("field vocab sizes:", cfg["vocab_sizes"])
if "meta" in ck:
    print("fields:", [f["name"] for f in ck["meta"]["fields"]])
print(f"trained steps: {ck.get('step')}   wall clock: {ck.get('elapsed', 0)/3600:.2f} h")
total = sum(v.numel() for v in state.values())
print(f"total parameters: {total:,} ({total/1e6:.2f}M)\n")

print(f"{'tensor':<58}{'shape':<18}{'dtype':<14}{'params':>10}{'mean':>10}{'std':>9}{'absmax':>9}{'norm':>10}")
bad = 0
groups = {}
for name, w in state.items():
    wf = w.float()
    nan, inf = int(torch.isnan(wf).sum()), int(torch.isinf(wf).sum())
    bad += nan + inf
    flag = "  <-- NaN/Inf!" if nan or inf else ""
    print(f"{name:<58}{str(tuple(w.shape)):<18}{str(w.dtype).replace('torch.',''):<14}{w.numel():>10,}"
          f"{wf.mean():>10.4f}{wf.std() if w.numel() > 1 else 0:>9.4f}{wf.abs().max():>9.3f}{wf.norm():>10.3f}{flag}")
    g = name.split(".")[0]
    groups[g] = groups.get(g, 0) + w.numel()

print("\nparameters by module:")
for g, n in sorted(groups.items(), key=lambda x: -x[1]):
    print(f"  {g:<14}{n:>12,}  {100*n/total:5.1f}%")
print(f"\nNaN/Inf values found: {bad}  ->  {'OK, weights are clean' if bad == 0 else 'PROBLEM'}")

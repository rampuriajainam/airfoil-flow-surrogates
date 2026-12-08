"""Why is the pressure error so high? Per-sample validation error against free-stream speed.

    python error_vs_speed.py unet_l1_s0 [another_run ...]
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import Dimless, DimlessModel, GPUData
from metrics import relative_l2
from models import build

dev = "cuda"
data = GPUData(dev)
dl = Dimless(data)
x, y, fluid = data.val
speed = dl.scale(x)[:, 1, 0, 0].cpu().numpy()          # |v| per sample

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
out = {}
for run in sys.argv[1:]:
    s = json.load(open(f"runs/{run}/summary.json"))
    model = build(s["model"], s["modes"] or 16, s["pad"] or 0).to(dev)
    model.load_state_dict(torch.load(f"runs/{run}/best.pt", map_location=dev, weights_only=False))  # own checkpoints; FNO state dict stores its activation
    if s.get("dimless"):
        model = DimlessModel(model, dl)
    model.eval()
    with torch.no_grad():
        err = torch.stack([relative_l2(data.denorm(model(x[i:i + 1])), data.denorm(y[i:i + 1]),
                                       fluid[i:i + 1]) for i in range(len(x))]).cpu().numpy()
    for c, ax in enumerate(axes):
        ax.scatter(speed, err[:, c], s=6, alpha=0.6, label=run)
    slow, fast = speed < np.median(speed), speed >= np.median(speed)
    out[run] = {"slow_half": err[slow].mean(0).tolist(), "fast_half": err[fast].mean(0).tolist()}
    print(run, "slower half p/ux/uy:", err[slow].mean(0).round(3), " faster half:", err[fast].mean(0).round(3))
for c, (ax, n) in enumerate(zip(axes, ("pressure", "ux", "uy"))):
    ax.set_xlabel("free-stream speed")
    ax.set_ylabel("relative L2 (one sample)")
    ax.set_yscale("log")
    ax.set_title(n)
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/error_vs_speed.png", dpi=110)
json.dump(out, open("results/error_vs_speed.json", "w"), indent=1)

"""Evaluate every finished run: validation, test, test at 64x64, inference time.

Run this only after all models are trained and every choice is fixed (week 5).
Writes results/jainam_rampuria.csv in the protocol format and results/summary.md.
"""
import csv
import glob
import json
import os
import time

import numpy as np
import torch

from data import Dimless, DimlessModel, GPUData
from metrics import relative_l2
from models import build

dev = "cuda"
data = GPUData(dev)
os.makedirs("results", exist_ok=True)


@torch.no_grad()
def errors(model, split, step=1):
    """Relative L2 per channel. step=2 means inputs, targets and mask are subsampled to 64x64."""
    x, y, fluid = split
    x, y, fluid = x[..., ::step, ::step], y[..., ::step, ::step], fluid[..., ::step, ::step]
    total = torch.zeros(3, device=dev)
    for s in range(0, len(x), 64):
        pred = model(x[s:s + 64])
        total += relative_l2(data.denorm(pred), data.denorm(y[s:s + 64]), fluid[s:s + 64]) * len(pred)
    return (total / len(x)).tolist()


@torch.no_grad()
def inference_ms(model, reps=100):
    x = data.test[0][:1]
    for _ in range(10):
        model(x)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        model(x)
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


# Baseline: the mean field of the training part, per pixel, as one fixed prediction.
mean_field = torch.zeros(1, 3, 128, 128, device=dev)
for s in range(0, len(data.train[1]), 512):
    mean_field += data.train[1][s:s + 512].float().sum(0, keepdim=True)
mean_field /= len(data.train[1])


class MeanField(torch.nn.Module):
    def forward(self, x):
        h, w = x.shape[-2:]
        return mean_field[..., ::128 // h, ::128 // w].expand(len(x), -1, -1, -1)


rows = []
base = MeanField()
rows.append(dict(name="jainam", model="baseline_mean_field", params=0, seed="", train_minutes=0,
                 val=errors(base, data.val), test=errors(base, data.test),
                 test64=errors(base, data.test, 2), inference_ms="",
                 notes="per-pixel mean of the training-part targets"))

for path in sorted(glob.glob("runs/*/summary.json")):
    s = json.load(open(path))
    if s["name"].startswith("overfit") or "model" not in s:
        continue
    model = build(s["model"], s["modes"] or 16, s["pad"] or 0).to(dev)
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(path), "best.pt"), map_location=dev, weights_only=False))  # own checkpoints; FNO state dict stores its activation
    if s.get("dimless"):
        model = DimlessModel(model, Dimless(data))
    model.eval()
    label = s["model"] + (f"_m{s['modes']}_" + ("pad" if s["pad"] else "nopad") if s["model"] == "fno" else "")
    notes = (f"{s['loss']} loss on fluid pixels, Adam lr {s['lr']} cosine to {s['lr'] / 100}, "
             f"batch {s['batch']}, {s['epochs']} epochs (best {s['best_epoch']}), "
             f"budget {s['budget_minutes']} min or {s['max_epochs']} epochs on RTX 4060 Laptop")
    if s.get("fixed_budget"):
        label += "_fullbudget"
        notes += "; epochs planned from epoch 2 so the full budget is used"
    if s.get("dimless"):
        label += "_dimless"
        notes += "; targets p/|v|^2 and v/|v| (NOT the protocol normalisation)"
    rows.append(dict(name="jainam", model=label + f"_{s['loss']}", params=s["params"], seed=s["seed"],
                     train_minutes=s["train_minutes"], val=errors(model, data.val),
                     test=errors(model, data.test), test64=errors(model, data.test, 2),
                     inference_ms=round(inference_ms(model), 2), notes=notes))
    print(rows[-1]["model"], s["seed"], [round(v, 4) for v in rows[-1]["val"]],
          [round(v, 4) for v in rows[-1]["test"]])

cols = ["name", "model", "params", "seed", "train_minutes", "val_p", "val_ux", "val_uy",
        "test_p", "test_ux", "test_uy", "test64_p", "test64_ux", "test64_uy", "inference_ms", "notes"]
with open("results/jainam_rampuria.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in rows:
        w.writerow([r["name"], r["model"], r["params"], r["seed"], r["train_minutes"],
                    *[round(v, 4) for v in r["val"] + r["test"] + r["test64"]],
                    r["inference_ms"], r["notes"]])

# mean and spread over seeds, per model
groups = {}
for r in rows:
    groups.setdefault(r["model"], []).append(r)
with open("results/summary.md", "w", encoding="utf-8") as f:
    f.write("| model | params | seeds | val p | val ux | val uy | test p | test ux | test uy | "
            "test64 p | test64 ux | test64 uy | ms/sample |\n|" + "---|" * 13 + "\n")
    for name, rs in groups.items():
        a = np.array([r["val"] + r["test"] + r["test64"] for r in rs])
        m, sd = a.mean(0), a.std(0)
        cell = [f"{mu:.3f}" + (f" ± {s:.3f}" if len(rs) > 1 else "") for mu, s in zip(m, sd)]
        ms = rs[0]["inference_ms"]
        f.write(f"| {name} | {rs[0]['params']:,} | {len(rs)} | " + " | ".join(cell) + f" | {ms} |\n")
print(open("results/summary.md", encoding="utf-8").read())

"""Plots for the README: loss curves, prediction/truth/error, error vs FNO modes, worst test cases."""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import GPUData
from metrics import relative_l2
from models import build

dev = "cuda"
data = GPUData(dev)
choices = json.load(open("runs/choices.json"))
L, M, P = choices["loss"], choices["fno_modes"], choices["fno_pad"]
os.makedirs("figures", exist_ok=True)
NAMES = ("pressure", "ux", "uy")
FINAL = {"CNN": f"cnn_{L}_s0", "U-Net": f"unet_{L}_s0", "U-Net no skips": f"unet_noskip_{L}_s0",
         "FNO": f"fno_m{M}_{P}_{L}_s0"}


def load(run):
    s = json.load(open(f"runs/{run}/summary.json"))
    m = build(s["model"], s["modes"] or 16, s["pad"] or 0).to(dev)
    m.load_state_dict(torch.load(f"runs/{run}/best.pt", map_location=dev, weights_only=False))  # own checkpoints; FNO state dict stores its activation
    return m.eval()


def read_log(run):
    with open(f"runs/{run}/log.csv") as f:
        return list(csv.DictReader(f))


# 1. loss curves
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (title, run) in zip(axes, FINAL.items()):
    log = read_log(run)
    ep = [int(r["epoch"]) for r in log]
    ax.semilogy(ep, [float(r["train_loss"]) for r in log], label="train")
    ax.semilogy(ep, [float(r["val_loss"]) for r in log], label="val")
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.legend()
axes[0].set_ylabel(f"{L} loss (normalised, fluid pixels)")
fig.tight_layout()
fig.savefig("figures/loss_curves.png", dpi=110)

# 2. overfit check
fig, ax = plt.subplots(figsize=(6, 4))
for m in ("cnn", "unet", "fno"):
    log = read_log(f"overfit_{m}")
    ax.semilogy([int(r["step"]) for r in log], [float(r["train_loss"]) for r in log], label=m)
ax.set_xlabel("step")
ax.set_ylabel("MSE loss on 8 samples")
ax.set_title("Overfitting one batch of 8")
ax.legend()
fig.tight_layout()
fig.savefig("figures/overfit.png", dpi=110)


def show(x, y, fluid, preds, path, title):
    """Rows = fields. Columns = truth, then prediction and |error| for each model."""
    y = data.denorm(y[None])[0].cpu().numpy()
    air = ~fluid.cpu().numpy()
    ncol = 1 + 2 * len(preds)
    fig, axes = plt.subplots(3, ncol, figsize=(3.1 * ncol, 8.4))
    for r in range(3):
        t = np.ma.array(y[r], mask=air)
        lo, hi = t.min(), t.max()
        emax = max(np.abs(p[r] - y[r])[~air].max() for p in preds.values())
        panels = [(t, "truth", "viridis", lo, hi)]
        for name, p in preds.items():
            panels.append((np.ma.array(p[r], mask=air), name, "viridis", lo, hi))
            panels.append((np.ma.array(np.abs(p[r] - y[r]), mask=air), f"{name} |error|", "magma", 0, emax))
        for c, (img, t_, cmap, a, b) in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(img.T, origin="lower", cmap=cmap, vmin=a, vmax=b)
            ax.set_title(f"{NAMES[r]}: {t_}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


models = {k: load(v) for k, v in FINAL.items() if k != "U-Net no skips"}

# 3. same 3 validation samples for every model
xv, yv, fv = data.val
with torch.no_grad():
    for i in (0, 1, 2):
        preds = {k: data.denorm(m(xv[i:i + 1]))[0].cpu().numpy() for k, m in models.items()}
        show(xv[i], yv[i], fv[i], preds, f"figures/val_sample_{i}.png", f"validation sample {i}")

# 4. error vs number of FNO modes (validation, seed 0, padded)
modes = sorted(int(p.split("_m")[1].split("_")[0]) for p in glob.glob(f"runs/fno_m*_pad_{L}_s0"))
errs = np.array([json.load(open(f"runs/fno_m{m}_pad_{L}_s0/summary.json"))["val"] for m in modes])
fig, ax = plt.subplots(figsize=(6, 4))
for c in range(3):
    ax.plot(modes, errs[:, c], "o-", label=NAMES[c])
ax.set_xscale("log", base=2)
ax.set_xticks(modes)
ax.set_xticklabels(modes)
ax.set_xlabel("n_modes (library count, k_max = n_modes / 2)")
ax.set_ylabel("validation relative L2")
ax.set_title("FNO: error vs modes")
ax.legend()
fig.tight_layout()
fig.savefig("figures/fno_modes.png", dpi=110)

# 5. three worst test cases of the best model (by mean validation error over seed 0)
best_name = min(models, key=lambda k: sum(json.load(open(f"runs/{FINAL[k]}/summary.json"))["val"]))
bm = models[best_name]
xt, yt, ft = data.test
with torch.no_grad():
    pred = bm(xt)
    per = torch.stack([relative_l2(data.denorm(pred[i:i + 1]), data.denorm(yt[i:i + 1]), ft[i:i + 1])
                       for i in range(len(xt))])                    # [90, 3]
worst = per.mean(1).argsort(descending=True)[:3].tolist()
for k, i in enumerate(worst):
    show(xt[i], yt[i], ft[i], {best_name: data.denorm(pred[i:i + 1])[0].cpu().numpy()},
         f"figures/test_worst_{k}.png",
         f"{best_name}, test sample {i}, rel. L2 p/ux/uy = " + "/".join(f"{v:.3f}" for v in per[i].tolist()))

# where are the worst test wings: plot their masks together
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, i in zip(axes, worst):
    ax.imshow((~ft[i]).cpu().numpy().T, origin="lower", cmap="gray_r")
    ax.set_title(f"test {i}, mean err {per[i].mean():.3f}")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig("figures/test_worst_shapes.png", dpi=100)
json.dump({"best_model": best_name, "worst_test": worst,
           "worst_err": [per[i].tolist() for i in worst],
           "test_err_median": per.median(0).values.tolist()},
          open("results/worst_test.json", "w"), indent=1)
print("best:", best_name, "worst test:", worst)

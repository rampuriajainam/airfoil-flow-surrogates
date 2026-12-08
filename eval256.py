"""Test the 128-trained models on 256 x 256 inputs, against real 256 x 256 CFD (no retraining).

Ground truth comes from cfd256/gen_test.py (same generator as the dataset, re-run with
OpenFOAM v2112). My re-run is not bit-identical to the official 2018 data, so the fair
comparison is between two grids from MY pipeline:
    regen128 = my 256 result subsampled [::2, ::2]  (exactly the 128 grid points)
    256      = my full 256 result
The official 128 test error is printed next to it for reference.

    python eval256.py --dir ../airfoil_data/test256
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import EPS, Dimless, DimlessModel, GPUData
from metrics import relative_l2
from models import build

p = argparse.ArgumentParser()
p.add_argument("--dir", default="../airfoil_data/test256")
args = p.parse_args()
dev = "cuda"
data = GPUData(dev)
mean = torch.tensor(data.stats["mean"], device=dev).view(1, 6, 1, 1)
std = torch.tensor(data.stats["std"], device=dev).view(1, 6, 1, 1)

files = sorted(glob.glob(os.path.join(args.dir, "*.npz")))
raw = torch.tensor(np.stack([np.load(f)["a"] for f in files]), device=dev)    # [N, 6, 256, 256]
fluid256 = raw[:, 2] < 0.5
norm = (raw - mean) / (std + EPS)
x256, y256 = norm[:, :3], norm[:, 3:]
x128, y128, fluid128 = x256[..., ::2, ::2], y256[..., ::2, ::2], fluid256[..., ::2, ::2]
print(f"{len(files)} cases at {raw.shape[-1]} x {raw.shape[-1]}")

# official 128 test files with the same names (to measure how different my CFD re-run is)
names = [os.path.basename(f) for f in files]
off_dir = os.path.dirname(glob.glob("../airfoil_data/**/test/*.npz", recursive=True)[0])
official = torch.tensor(np.stack([np.load(os.path.join(off_dir, n))["a"] for n in names]), device=dev)
both = fluid128 & (official[:, 2] < 0.5)
gap = relative_l2(raw[:, 3:, ::2, ::2], official[:, 3:], both).tolist()
print("my re-run vs official 128 data, rel. L2 p/ux/uy:", [round(v, 4) for v in gap])
# per case: where my re-run agrees with the official data (ux within 5%). The others are
# mostly high-angle cases with separated flow, where 500 steady iterations do not converge.
case_gap = torch.stack([relative_l2(raw[i:i + 1, 3:, ::2, ::2], official[i:i + 1, 3:], both[i:i + 1])
                        for i in range(len(files))])
clean = (case_gap[:, 1] < 0.05)
print(f"clean subset: {int(clean.sum())} of {len(files)} cases")


@torch.no_grad()
def err(model, x, y, fluid, bs=8):
    total = torch.zeros(3, device=dev)
    for s in range(0, len(x), bs):
        total += relative_l2(data.denorm(model(x[s:s + bs])), data.denorm(y[s:s + bs]),
                             fluid[s:s + bs]) * len(x[s:s + bs])
    return (total / len(x)).tolist()


def load(run):
    s = json.load(open(f"runs/{run}/summary.json"))
    m = build(s["model"], s["modes"] or 16, s["pad"] or 0).to(dev)
    m.load_state_dict(torch.load(f"runs/{run}/best.pt", map_location=dev, weights_only=False))
    if s.get("dimless"):
        m = DimlessModel(m, Dimless(data))
    return m.eval()


groups = {"CNN": ["cnn_l1_s0", "cnn_l1_s1", "cnn_l1_s2"],
          "U-Net": ["unet_l1_s0", "unet_l1_s1", "unet_l1_s2"],
          "FNO": ["fno_m32_pad_l1_s0", "fno_m32_pad_l1_s1", "fno_m32_pad_l1_s2"],
          "U-Net, full budget": ["unet_l1_fullbudget_s0"],
          "FNO, full budget": ["fno_l1_fullbudget_s0"],
          "FNO, dimensionless": ["fno_m32_pad_l1_dimless_s0"]}
rows = []
for g, runs in groups.items():
    for subset, sel in (("all", torch.ones_like(clean)), ("clean", clean)):
        e128, e256 = [], []
        for r in runs:
            m = load(r)
            e128.append(err(m, x128[sel], y128[sel], fluid128[sel]))
            e256.append(err(m, x256[sel], y256[sel], fluid256[sel]))
        a, b = np.array(e128), np.array(e256)
        rows.append([g, subset, len(runs), *a.mean(0), *b.mean(0), *a.std(0), *b.std(0)])
        print(f"{g:22s} {subset:5s} 128: " + " ".join(f"{v:.3f}" for v in a.mean(0)) +
              "   256: " + " ".join(f"{v:.3f}" for v in b.mean(0)))

os.makedirs("results", exist_ok=True)
with open("results/test256.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "subset", "seeds", "regen128_p", "regen128_ux", "regen128_uy", "r256_p", "r256_ux",
                "r256_uy", "std128_p", "std128_ux", "std128_uy", "std256_p", "std256_ux", "std256_uy"])
    for r in rows:
        w.writerow([r[0], r[1], r[2]] + [round(v, 4) for v in r[3:]])
json.dump({"cases": len(files), "clean_cases": int(clean.sum()), "rerun_vs_official_128": gap,
           "rerun_vs_official_128_clean": relative_l2(raw[clean][:, 3:, ::2, ::2], official[clean][:, 3:],
                                                      both[clean]).tolist()}, open("results/test256_info.json", "w"), indent=1)

# picture: one 256 case, truth vs U-Net vs FNO (seed 0)
i = 0
show = {"U-Net": load("unet_l1_s0"), "FNO": load("fno_m32_pad_l1_s0")}
with torch.no_grad():
    preds = {k: data.denorm(m(x256[i:i + 1]))[0].cpu().numpy() for k, m in show.items()}
truth = data.denorm(y256[i:i + 1])[0].cpu().numpy()
air = ~fluid256[i].cpu().numpy()
fig, axes = plt.subplots(3, 5, figsize=(17, 9.5))
for r, nm in enumerate(("pressure", "ux", "uy")):
    t = np.ma.array(truth[r], mask=air)
    emax = max(np.abs(p[r] - truth[r])[~air].max() for p in preds.values())
    panels = [(t, "truth 256", "viridis", t.min(), t.max())]
    for k, pr in preds.items():
        panels += [(np.ma.array(pr[r], mask=air), k, "viridis", t.min(), t.max()),
                   (np.ma.array(np.abs(pr[r] - truth[r]), mask=air), f"{k} |error|", "magma", 0, emax)]
    for c, (img, title, cmap, lo, hi) in enumerate(panels):
        ax = axes[r, c]
        im = ax.imshow(img.T, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(f"{nm}: {title}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle(f"{names[i]} at 256 x 256, models trained only on 128 x 128")
fig.tight_layout()
fig.savefig("figures/test256_sample.png", dpi=90)

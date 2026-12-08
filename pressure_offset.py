"""How much of the pressure error is just a constant offset per sample?

Thuerey et al. remove the mean pressure of each sample because the offset is not well
defined by the inputs. Here I keep the protocol metric, but also compute it after
subtracting each sample's mean over fluid pixels from both prediction and truth.

    python pressure_offset.py unet_l1_s0 fno_m16_pad_l1_s0 ...
"""
import json
import sys

import torch

from data import Dimless, DimlessModel, GPUData
from metrics import relative_l2
from models import build

dev = "cuda"
data = GPUData(dev)
x, y, fluid = data.val
fm = fluid.unsqueeze(1).float()


def fluid_mean(t):
    return (t * fm).sum((2, 3), keepdim=True) / fm.sum((2, 3), keepdim=True)


out = {}
Y = data.denorm(y)
for run in sys.argv[1:]:
    s = json.load(open(f"runs/{run}/summary.json"))
    model = build(s["model"], s["modes"] or 16, s["pad"] or 0).to(dev)
    model.load_state_dict(torch.load(f"runs/{run}/best.pt", map_location=dev, weights_only=False))  # own checkpoints; FNO state dict stores its activation
    if s.get("dimless"):
        model = DimlessModel(model, Dimless(data))
    model.eval()
    with torch.no_grad():
        P = torch.cat([data.denorm(model(x[i:i + 64])) for i in range(0, len(x), 64)])
    raw = relative_l2(P, Y, fluid)[0].item()
    no_off = relative_l2(P - fluid_mean(P), Y - fluid_mean(Y), fluid)[0].item()
    out[run] = {"val_p": raw, "val_p_offset_removed": no_off}
    print(f"{run}: val p {raw:.3f}, with per-sample mean removed {no_off:.3f}")
json.dump(out, open("results/pressure_offset.json", "w"), indent=1)

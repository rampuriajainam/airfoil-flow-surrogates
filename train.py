"""Train one model.

    python train.py --model cnn --loss mse --seed 0 --minutes 20
    python train.py --model fno --modes 32 --pad 0.125 --seed 0
    python train.py --model cnn --overfit          # overfit 8 samples first (week 2 check)

Writes runs/<name>/log.csv (loss per epoch), best.pt (best on validation) and
summary.json. The final checkpoint is picked on validation only, as the protocol says.
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch

from data import Dimless, GPUData, prepare
from metrics import relative_l2
from models import build, count_params

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["cnn", "unet", "unet_noskip", "fno"])
p.add_argument("--loss", default="mse", choices=["mse", "l1"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--minutes", type=float, default=25)
p.add_argument("--max_epochs", type=int, default=300)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--modes", type=int, default=16)
p.add_argument("--pad", type=float, default=0.125)
p.add_argument("--overfit", action="store_true")
p.add_argument("--fixed_budget", action="store_true", help="plan epochs from epoch 2 (uses the full budget)")
p.add_argument("--dimless", action="store_true", help="p/|v|^2, v/|v| targets (breaks protocol, extra run)")
p.add_argument("--name", default=None)
p.add_argument("--data", default="../airfoil_data")
args = p.parse_args()

if args.name is None:
    args.name = args.model + (f"_m{args.modes}_pad{args.pad}" if args.model == "fno" else "") \
        + f"_{args.loss}_s{args.seed}"
out_dir = os.path.join("runs", args.name)
os.makedirs(out_dir, exist_ok=True)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"

prepare(args.data)
data = GPUData(dev)
model = build(args.model, args.modes, args.pad).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
n_params = count_params(model)
dl = Dimless(data) if args.dimless else None
print(f"{args.name}: {n_params:,} params")


def masked_loss(pred, y, fluid):
    """Mean error over fluid pixels only (airfoil pixels are always 0 and not interesting)."""
    m = fluid.unsqueeze(1).float()
    err = (pred - y) ** 2 if args.loss == "mse" else (pred - y).abs()
    return (err * m).sum() / (m.sum() * pred.shape[1])


@torch.no_grad()
def evaluate(split):
    """Relative L2 per channel on denormalised fields, fluid pixels only."""
    model.eval()
    x, y, fluid = split
    total = torch.zeros(3, device=dev)
    loss = 0.0
    for s in range(0, len(x), 64):
        xb, yb = x[s:s + 64], y[s:s + 64]
        pred = model(xb)
        target = dl.to_model(yb, xb) if dl else yb
        loss += masked_loss(pred, target, fluid[s:s + 64]).item() * len(pred)
        if dl:
            pred = dl.to_std(pred, xb)
        err = relative_l2(data.denorm(pred), data.denorm(yb), fluid[s:s + 64])
        total += err * len(pred)
    return loss / len(x), (total / len(x)).tolist()


if args.overfit:
    x, y, fluid = (t[:8] for t in data.train)
    x, y = x.float(), y.float()
    model.train()
    t0 = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train_loss"])
        for step in range(1, 2001):
            loss = masked_loss(model(x), y, fluid)
            opt.zero_grad()
            loss.backward()
            opt.step()
            w.writerow([step, loss.item()])
            if step in (1, 10, 100, 500, 1000, 2000):
                print(f"step {step:5d}  loss {loss.item():.6f}")
    json.dump({"name": args.name, "final_loss": loss.item(), "seconds": time.time() - t0},
              open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    raise SystemExit

x_tr, y_tr, f_tr = data.train
if dl:   # replace the training targets by the dimensionless ones (in place, chunked)
    for s in range(0, len(x_tr), 256):
        y_tr[s:s + 256] = dl.to_model(y_tr[s:s + 256], x_tr[s:s + 256]).half()
n = len(x_tr)
gen = torch.Generator(device=dev).manual_seed(args.seed)
budget = args.minutes * 60
n_epochs = None            # decided after the first epoch, so the cosine schedule fits the budget
best = (float("inf"), None, -1)
t_start = time.time()
log = open(os.path.join(out_dir, "log.csv"), "w", newline="")
w = csv.writer(log)
w.writerow(["epoch", "lr", "train_loss", "val_loss", "val_p", "val_ux", "val_uy", "minutes"])

epoch = 0
while True:
    epoch += 1
    model.train()
    perm = torch.randperm(n, device=dev, generator=gen)
    tot = 0.0
    for s in range(0, n - args.batch + 1, args.batch):     # drop the last partial batch
        idx = perm[s:s + args.batch]
        pred = model(x_tr[idx].float())
        loss = masked_loss(pred, y_tr[idx].float(), f_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item()
    train_loss = tot / (n // args.batch)
    val_loss, val_err = evaluate(data.val)
    minutes = (time.time() - t_start) / 60
    lr = opt.param_groups[0]["lr"]
    w.writerow([epoch, lr, train_loss, val_loss, *val_err, round(minutes, 2)])
    log.flush()
    score = sum(val_err) / 3
    if score < best[0]:
        best = (score, val_err, epoch)
        torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
    print(f"ep {epoch:3d}  lr {lr:.2e}  train {train_loss:.4f}  val {val_loss:.4f}  "
          f"relL2 p {val_err[0]:.4f} ux {val_err[1]:.4f} uy {val_err[2]:.4f}  {minutes:.1f} min",
          flush=True)

    # Plan the number of epochs from the SECOND epoch: the first one includes cuDNN
    # warm-up and is much slower. (My first runs used epoch 1 and so stopped early,
    # see the train_minutes column. Kept as they are; only runs with --fixed_budget use this.)
    if n_epochs is None and (epoch == 2 or not args.fixed_budget):
        if args.fixed_budget:
            t_epoch = time.time() - t_epoch_start
            n_epochs = epoch + int((budget - (time.time() - t_start)) / t_epoch)
        else:
            n_epochs = max(2, int(budget / (time.time() - t_start)))
        n_epochs = min(args.max_epochs, n_epochs)
        print(f"-> about {n_epochs} epochs fit in {args.minutes} min")
    t_epoch_start = time.time()
    if (n_epochs and epoch >= n_epochs) or time.time() - t_start > budget:
        break
    if n_epochs is None:
        continue
    # cosine decay from lr to lr/100 over the planned epochs
    for g in opt.param_groups:
        g["lr"] = args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * epoch / n_epochs)))
log.close()

summary = {"name": args.name, "model": args.model, "loss": args.loss, "seed": args.seed,
           "modes": args.modes if args.model == "fno" else None,
           "pad": args.pad if args.model == "fno" else None,
           "params": n_params, "epochs": epoch, "best_epoch": best[2],
           "train_minutes": round((time.time() - t_start) / 60, 1),
           "val": best[1], "batch": args.batch, "lr": args.lr,
           "budget_minutes": args.minutes, "max_epochs": args.max_epochs,
           "dimless": args.dimless, "fixed_budget": args.fixed_budget}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("best val", best[1], "at epoch", best[2])

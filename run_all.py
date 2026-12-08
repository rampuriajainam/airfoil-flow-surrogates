"""Run every experiment in order. Skips runs that already finished, so it can be restarted.

Each choice (loss, number of modes, padding) is made on the VALIDATION error of the
seed-0 runs. The test set is not touched here at all.
"""
import json
import os
import subprocess
import sys


def run(name, *flags):
    if os.path.exists(f"runs/{name}/summary.json"):
        print("skip", name)
    else:
        print("\n=== ", name, flush=True)
        subprocess.run([sys.executable, "train.py", "--name", name, *flags], check=True)
    return json.load(open(f"runs/{name}/summary.json"))


def mean_val(s):
    return sum(s["val"]) / 3


# sanity check first: can each model overfit 8 samples?
for m in ("cnn", "unet", "fno"):
    run(f"overfit_{m}", "--model", m, "--overfit")

# week 2: CNN with MSE and L1
mse = run("cnn_mse_s0", "--model", "cnn", "--loss", "mse")
l1 = run("cnn_l1_s0", "--model", "cnn", "--loss", "l1")
loss = "mse" if mean_val(mse) <= mean_val(l1) else "l1"
print("loss picked on val:", loss)

# week 2: U-Net, and the same U-Net without skips
run(f"unet_{loss}_s0", "--model", "unet", "--loss", loss)
run(f"unet_noskip_{loss}_s0", "--model", "unet_noskip", "--loss", loss)

# week 3: FNO with 8, 16, 32 modes (padded), then the best one without padding
fno = {m: run(f"fno_m{m}_pad_{loss}_s0", "--model", "fno", "--modes", str(m),
              "--pad", "0.125", "--loss", loss) for m in (8, 16, 32)}
modes = min(fno, key=lambda m: mean_val(fno[m]))
nopad = run(f"fno_m{modes}_nopad_{loss}_s0", "--model", "fno", "--modes", str(modes),
            "--pad", "0", "--loss", loss)
pad = "pad" if mean_val(fno[modes]) <= mean_val(nopad) else "nopad"
print("fno picked on val:", modes, pad)

# seeds 1 and 2 for the three final models
for seed in (1, 2):
    run(f"cnn_{loss}_s{seed}", "--model", "cnn", "--loss", loss, "--seed", str(seed))
    run(f"unet_{loss}_s{seed}", "--model", "unet", "--loss", loss, "--seed", str(seed))
    run(f"fno_m{modes}_{pad}_{loss}_s{seed}", "--model", "fno", "--modes", str(modes),
        "--pad", "0.125" if pad == "pad" else "0", "--loss", loss, "--seed", str(seed))

json.dump({"loss": loss, "fno_modes": modes, "fno_pad": pad},
          open("runs/choices.json", "w"), indent=1)
print("all done")

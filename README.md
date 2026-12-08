# Predicting airflow around wings: CNN vs U-Net vs FNO

My own run through the WiDS 6.0 project [wids-airflow-wings](https://github.com/rampuriajainam/wids-airflow-wings) (weeks 1, 2, 3 and 5).
The task: take an airfoil shape and the free-stream velocity, and predict the pressure and the two velocity components around it on a 128 x 128 grid.
I trained a plain CNN, a U-Net and an FNO on the same data with the same split and metric, and compared them on wing shapes they never saw.

Short version: **the FNO is the best of the three on every channel**, also when I give the U-Net the same training time, and it is the only one that still works on a different grid: downsampled to 64 x 64, and on a real 256 x 256 CFD run I made for the test wings (trained on 128 only, no retraining).
Pressure is hard for all of them. Most of that error is a constant pressure offset per sample that the inputs do not really determine.

## Data and setup

- Deep Flow Prediction dataset (Thuerey et al.), reduced set: 6400 training samples, 90 test samples (different wing shapes), each 6 x 128 x 128.
- Inputs: free-stream x, free-stream y, mask. Outputs: pressure p, ux, uy.
- Speeds are 10 to 100, angles up to about ±22 degrees. The data is not non-dimensionalised.
- I follow [PROTOCOL.md](https://github.com/rampuriajainam/wids-airflow-wings/blob/main/PROTOCOL.md): the same 90/10 train/val split (seed 0), the helper's normalisation (mean/std per channel over the train folder), and the relative L2 error per channel on denormalised fields, fluid pixels only.
- All choices (loss, number of modes, padding) were made on validation. I looked at the test set only at the end.
- Sanity check: the mean-field baseline gives val error 2.0656 / 0.6999 / 1.0935, exactly the number from week 1 with the course helpers, so split, stats and metric match.

Where I differ from the protocol:

- I trained on my laptop (RTX 4060 Laptop, 8 GB), not a Kaggle T4. So `train_minutes` and `inference_ms` are laptop numbers.
- Every run got a budget of 25 minutes (CNN capped at 300 epochs). The budget is split into epochs after the first epoch.
  The first epoch includes cuDNN warm-up and is much slower, so most runs stopped early (CNN about 3 min, U-Net about 9.5 min, FNO about 18 min).
  I noticed this only after the main runs. So I fixed it (`--fixed_budget`) and re-ran the U-Net and the FNO once with the real 25 minutes, to check the comparison is not just about training time. Those runs are marked "full budget".
- One extra run uses dimensionless targets (p/|v|², v/|v|, like Thuerey et al.). This breaks the "helper normalisation" rule on purpose and is reported separately.
- No week 4 model yet.

## Models

| model | what it is | params |
|---|---|---|
| CNN | 4 stride-2 convs down to 8 x 8, 4 transposed convs back up, ReLU, no skips | 1.08 M |
| U-Net | 4 levels (32-512 channels), 2 conv + BatchNorm + ReLU per level, skip connections (concat) at every level | 9.07 M |
| U-Net without skips | the same U-Net with the concats removed | 8.28 M |
| FNO | `neuraloperator` 2.0.0 FNO, 4 Fourier layers, width 32, 32 modes, 12.5% domain padding, x/y grid as extra inputs | 2.24 M |

Training for all: Adam, lr 1e-3 with cosine decay to 1e-5, batch 32, L1 loss on fluid pixels only.
The checkpoint with the best mean validation error is kept.

A note on modes: in `neuraloperator` 2.0, `n_modes=32` means 32 modes in total along each direction, positive and negative.
So it is k_max = 16 in the notation of the FNO paper.
I used width 32 (the paper's value) because width 64 was about 2x slower on my GPU.

## Results

Relative L2 error, lower is better (1.0 = as bad as predicting zeros). Mean ± std over seeds 0, 1, 2. Val is my 640-sample validation split, test is the 90 unseen wings.

| model | val p | val ux | val uy | test p | test ux | test uy | ms / sample |
|---|---|---|---|---|---|---|---|
| baseline (mean field) | 2.066 | 0.700 | 1.094 | 3.569 | 0.788 | 1.184 | - |
| CNN | 0.602 ± 0.006 | 0.065 ± 0.000 | 0.188 ± 0.000 | 0.634 ± 0.027 | 0.072 ± 0.000 | 0.212 ± 0.001 | 1.2 |
| U-Net | 0.578 ± 0.004 | 0.055 ± 0.001 | 0.133 ± 0.002 | 0.620 ± 0.015 | 0.056 ± 0.001 | 0.143 ± 0.003 | 4.9 |
| FNO (32 modes, padded) | **0.516 ± 0.002** | **0.042 ± 0.000** | **0.087 ± 0.001** | **0.501 ± 0.004** | **0.041 ± 0.001** | **0.091 ± 0.002** | 6.7 |

Same training time check (seed 0 only, real 25 min each):

| model | epochs | val p | val ux | val uy | test p | test ux | test uy |
|---|---|---|---|---|---|---|---|
| U-Net, full budget | 80 | 0.542 | 0.045 | 0.107 | 0.549 | 0.045 | 0.112 |
| FNO, full budget | 38 | 0.510 | 0.040 | 0.083 | 0.501 | 0.038 | 0.085 |

The U-Net gains a lot from the extra time (its loss curve was still going down), but the FNO still wins on all three channels.
Full per-run numbers in the protocol CSV format: [results/jainam_rampuria.csv](results/jainam_rampuria.csv).

Inference is a few milliseconds per sample on the laptop GPU, for a single sample at batch size 1.

## What I tried along the way (all on validation, seed 0)

**Overfit 8 samples first.** The U-Net and the FNO get the loss down to about 1e-4. The plain CNN gets stuck at about 0.017 and does not go lower.
The same training loop works for the other two, so I don't think it is a bug. My guess is that the 8 x 8 bottleneck with no skips just cannot carry the sharp detail near the wing.
You can also see it in the predictions: the CNN output is blocky, with square patches from the transposed convs ([figure](figures/val_sample_0.png)).

![overfit](figures/overfit.png)

**L1 vs MSE (CNN).** L1 was better on every channel: p 0.595 vs 0.772, ux 0.065 vs 0.072, uy 0.188 vs 0.217. So every later run uses L1.
My guess: with MSE the large errors right at the wing dominate the loss, and the rest of the field gets less attention.

**Skip connections.** U-Net 0.573 / 0.054 / 0.135 vs the same network without skips 0.595 / 0.066 / 0.174 (p / ux / uy).
So the skips help most for uy, which has the sharpest structure around the leading edge.
Without skips it is about as good as the small CNN, even with 8x more parameters.

**FNO modes.** More modes is better, and 32 was the best I tried:

| n_modes (k_max) | params | val p | val ux | val uy |
|---|---|---|---|---|
| 8 (4) | 0.18 M | 0.543 | 0.051 | 0.119 |
| 16 (8) | 0.60 M | 0.532 | 0.046 | 0.101 |
| 32 (16) | 2.24 M | 0.515 | 0.042 | 0.086 |

![modes](figures/fno_modes.png)

With few modes the FNO can only make smooth fields. The flow changes fastest right at the wing (leading edge, suction peak), so that is where it loses most.

**Padding.** With 32 modes: padded 0.515 / 0.042 / 0.086 vs not padded 0.519 / 0.041 / 0.090. That is a small difference at 128 x 128.
At 64 x 64 it matters more: uy 0.116 padded vs 0.147 not padded.
The FFT treats the field as periodic, and our flow is not periodic at the edges, so padding gives it some room.

## Unseen wings (test set)

- **Val vs test.** The CNN and the U-Net get a bit worse on the test wings (U-Net p 0.578 to 0.620). The FNO does not (0.516 to 0.501).
- **64 x 64 inputs.** I took every second pixel of the inputs (and of the target and mask for the metric) and ran the models directly on 64 x 64. All three can run at any size divisible by 16, so I did not resize anything.

| model | test p | test ux | test uy | test64 p | test64 ux | test64 uy |
|---|---|---|---|---|---|---|
| CNN | 0.634 | 0.072 | 0.212 | 0.830 | 0.170 | 0.404 |
| U-Net | 0.620 | 0.056 | 0.143 | 0.834 | 0.142 | 0.317 |
| U-Net without skips | 0.636 | 0.072 | 0.188 | 1.100 | 0.355 | 0.702 |
| FNO | 0.501 | 0.041 | 0.091 | 0.526 | 0.047 | 0.116 |

  The FNO barely changes. The CNN and U-Net roughly double their velocity error. My guess is that their 3 x 3 kernels now cover twice the physical distance, so the filters they learned no longer fit.
  So here the FNO does handle a different grid size better, as it is supposed to (the paper shows it for going up in resolution; this is going down).

- **Worst test cases (FNO).** The median test error is p 0.45, ux 0.028, uy 0.064, but a few samples are much worse:
  - Test sample 15 (e221 airfoil) is the slowest flow in the test set, speed 10.5. Its pressure only goes from about -30 to +50, so the small ripples the FNO puts all over the field are large compared to the signal. Relative p error 1.44.
  - Test samples 86 and 85 (mue139) are at -22.4 degrees, the very edge of the angle range, at high speed. Error about 1.05 for p and 0.2 for ux.

![worst](figures/test_worst_0.png)

## 256 x 256: new CFD for the test wings

The dataset only exists at 128 x 128, so for a finer-grid test I needed real ground truth.
I re-ran the CFD for all 90 test cases with the generator from [Deep-Flow-Prediction](https://github.com/thunil/Deep-Flow-Prediction) (`data/dataGen.py`): same airfoil, same free stream, same mesh template and solver settings (simpleFoam, Spalart-Allmaras, 500 iterations), and only changed the sampling grid to 256 x 256.
Script: [cfd256/gen_test.py](cfd256/gen_test.py). I ran it in WSL with OpenFOAM v2112 and gmsh 4.8. It takes about 2 min per case, so about 20 min for 90 cases with 12 running at a time.
Two small changes were needed for the newer versions: `-format msh2` for gmsh, and an explicit `freestreamValue uniform 0` for the `freestreamPressure` boundary.

On the 256 grid every second point is exactly a point of the 128 grid. So my 256 result subsampled `[::2, ::2]` is my own 128 version of each case, and the masks match the official files pixel for pixel.

**My re-run is not identical to the official data.** The difference (relative L2, p / ux / uy) is 0.51 / 0.085 / 0.19 over all 90 cases.
For attached flow it is close (ux within 2%). The big differences are high-angle cases with separated flow, where the steady solver does not really converge in 500 iterations, so the field at iteration 500 depends on small details (solver version, mesh).
So I compare the models on 128 vs 256 **from my own runs**, and also on the 55 "clean" cases where my run agrees with the official one (ux within 5%).

![rerun](figures/rerun_vs_official.png)

Models trained only on 128 x 128, run on 256 x 256 inputs without any change (mean over 3 seeds):

| model | cases | my 128 p | my 128 ux | my 128 uy | 256 p | 256 ux | 256 uy |
|---|---|---|---|---|---|---|---|
| CNN | all 90 | 0.645 | 0.110 | 0.294 | 0.973 | 0.186 | 0.512 |
| U-Net | all 90 | 0.559 | 0.103 | 0.240 | 0.841 | 0.164 | 0.458 |
| FNO | all 90 | 0.441 | 0.097 | 0.223 | **0.441** | **0.100** | **0.224** |
| CNN | clean 55 | 0.545 | 0.042 | 0.229 | 0.933 | 0.089 | 0.442 |
| U-Net | clean 55 | 0.482 | 0.040 | 0.186 | 0.822 | 0.072 | 0.420 |
| FNO | clean 55 | 0.285 | 0.030 | 0.155 | **0.282** | **0.031** | **0.156** |

The FNO gives the same error at 256 as at 128. The CNN and U-Net get roughly 1.5 to 2.5x worse.
This also holds for the full-budget U-Net (clean: ux 0.031 at 128, 0.073 at 256) and for the dimensionless FNO (clean: p 0.212 at 128, 0.209 at 256). All numbers are in [results/test256.csv](results/test256.csv).
The absolute numbers are higher than on the official test set because of the re-run differences above. The point here is the change from 128 to 256 on the same data.

![256](figures/test256_sample.png)

## Why is the pressure error so high?

All models sit at about 0.5 to 0.6 for pressure, while ux is around 0.04 to 0.07.
Two things I checked:

1. **Speed.** Pressure scales with speed squared, so maybe slow samples are the problem. Split by speed, the slower half is only slightly worse for the U-Net (0.605 vs 0.540) and not worse at all for the FNO ([figure](figures/error_vs_speed.png)). So that is not the main reason, even though the single worst test case is a slow one.
2. **A constant offset per sample.** Thuerey et al. remove the mean pressure of each sample because the offset is not well defined. If I remove each sample's mean (over fluid pixels) from both the prediction and the truth, the error drops a lot:

| model | val p | val p, offset removed |
|---|---|---|
| CNN | 0.595 | 0.402 |
| U-Net | 0.573 | 0.323 |
| U-Net without skips | 0.595 | 0.361 |
| FNO | 0.515 | 0.203 |
| FNO, dimensionless targets | 0.500 | 0.165 |

So for the FNO, more than half of the pressure error is just the offset. The shape of the pressure field is predicted much better than the headline number suggests.

**Dimensionless targets (extra run, breaks the protocol on purpose).** I trained the same FNO on p/|v|² and v/|v| (each then standardised), and converted back for the metric.
It is the best run I have: val 0.500 / 0.039 / 0.083, test 0.463 / 0.038 / 0.086, and the slow half of the samples improves the most.
It is a single seed, so I would not read too much into the small gap.

## Figures

- [loss curves](figures/loss_curves.png)
- the same 3 validation samples for CNN, U-Net and FNO: [0](figures/val_sample_0.png), [1](figures/val_sample_1.png), [2](figures/val_sample_2.png)
- [error vs modes](figures/fno_modes.png), [error vs speed](figures/error_vs_speed.png)
- worst test cases: [1](figures/test_worst_0.png), [2](figures/test_worst_1.png), [3](figures/test_worst_2.png), [their shapes](figures/test_worst_shapes.png)

## Run it

```
pip install -r requirements.txt
python ../wids-airflow-wings/utils/download_data.py --root ../airfoil_data   # 1.2 GB
python run_all.py          # overfit checks, then every training run in order (about 4 h on my laptop)
python train.py --model unet --loss l1 --fixed_budget --name unet_l1_fullbudget_s0   # the extra checks
python train.py --model fno --modes 32 --loss l1 --fixed_budget --name fno_l1_fullbudget_s0
python train.py --model fno --modes 32 --loss l1 --dimless --name fno_m32_pad_l1_dimless_s0
python evaluate.py         # val / test / test64 / timing -> results/
python plots.py
python pressure_offset.py cnn_l1_s0 unet_l1_s0 unet_noskip_l1_s0 fno_m32_pad_l1_s0
python error_vs_speed.py fno_m32_pad_l1_s0 fno_m32_pad_l1_dimless_s0
# 256 x 256 test (CFD in WSL with OpenFOAM v2112 + gmsh, generator repo cloned to /root/runs/dfp)
python3 cfd256/gen_test.py --src128 <official test folder> --dfp /root/runs/dfp/data --out <dir> --workers 12
python eval256.py --dir ../airfoil_data/test256
```

- `data.py`: converts the .npz files once into one normalised array, and loads the training set onto the GPU (much faster than reading files every epoch)
- `models.py`: CNN, U-Net (with or without skips) and FNO
- `train.py`: training loop, validation every epoch, best checkpoint on val
- `metrics.py`: relative L2, copied from the course repo

## What I would try next

- Predict pressure without its mean (or add the mean back as a separate scalar), since the offset is most of the error.
- Train with the full budget and 3 seeds everywhere. The U-Net was clearly still improving.
- Weight the loss near the wing, where all models make their largest errors.
- A week 4 model. I'd start with something that knows the geometry better than a 128 x 128 mask.

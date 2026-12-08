"""Data handling.

The course helper (utils/airfoil_data.py in wids-airflow-wings) reads one .npz per
sample every epoch, which is slow on my laptop. So I convert everything once into a
single normalised .npy file and then keep the training set on the GPU.

Everything follows PROTOCOL.md:
- same file order as the helper (sorted glob of the train folder)
- same split: random_split with val_fraction 0.1 and seed 0
- same normalisation: per-channel mean/std over the whole train folder
"""
import glob
import os

import numpy as np
import torch
from torch.utils.data import random_split

EPS = 1e-8
CACHE = "cache"


def find_split_dir(root, split):
    for dirpath, dirnames, _ in os.walk(root):
        if split in dirnames:
            return os.path.join(dirpath, split)
    raise FileNotFoundError(f"no '{split}' folder under {root}")


def list_files(root, split):
    return sorted(glob.glob(os.path.join(find_split_dir(root, split), "*.npz")))


def load_npz(path):
    with np.load(path) as f:
        return f[f.files[0]].astype(np.float32)   # (6, 128, 128)


def compute_stats(files):
    """Same as the helper: mean/std per channel over all pixels of all files."""
    s = np.zeros(6)
    s2 = np.zeros(6)
    n = 0
    for f in files:
        a = load_npz(f).astype(np.float64)
        s += a.sum(axis=(1, 2))
        s2 += (a ** 2).sum(axis=(1, 2))
        n += a.shape[1] * a.shape[2]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    return mean.astype(np.float32), std.astype(np.float32)


def split_indices(n, val_fraction=0.1, seed=0):
    """Exactly the split get_loaders() makes."""
    n_val = int(n * val_fraction)
    gen = torch.Generator().manual_seed(seed)
    tr, va = random_split(range(n), [n - n_val, n_val], generator=gen)
    return np.array(tr.indices), np.array(va.indices)


def prepare(root):
    """Write cache/{train,test}.npy (normalised, float32), masks and stats. Runs once."""
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(os.path.join(CACHE, "done")):
        return
    train_files = list_files(root, "train")
    test_files = list_files(root, "test")
    print(f"train files {len(train_files)}, test files {len(test_files)}")
    mean, std = compute_stats(train_files)
    np.savez(os.path.join(CACHE, "stats.npz"), mean=mean, std=std)

    for split, files in (("train", train_files), ("test", test_files)):
        out = np.lib.format.open_memmap(os.path.join(CACHE, f"{split}.npy"), mode="w+",
                                        dtype=np.float32, shape=(len(files), 6, 128, 128))
        masks = np.zeros((len(files), 128, 128), dtype=bool)
        for i, f in enumerate(files):
            a = load_npz(f)
            masks[i] = a[2] > 0.5            # raw mask: 1 = airfoil, 0 = fluid
            out[i] = (a - mean[:, None, None]) / (std[:, None, None] + EPS)
        out.flush()
        del out
        np.save(os.path.join(CACHE, f"{split}_airfoil.npy"), masks)
    open(os.path.join(CACHE, "done"), "w").close()


def load_stats():
    with np.load(os.path.join(CACHE, "stats.npz")) as f:
        return {"mean": f["mean"], "std": f["std"]}


def to_gpu(split, idx, device, dtype):
    """Copy samples idx of a cached split to the GPU in chunks (low RAM on my laptop)."""
    mm = np.load(os.path.join(CACHE, f"{split}.npy"), mmap_mode="r")
    out = torch.empty((len(idx), 6, 128, 128), dtype=dtype, device=device)
    for s in range(0, len(idx), 256):
        chunk = np.ascontiguousarray(mm[idx[s:s + 256]])
        out[s:s + 256] = torch.from_numpy(chunk).to(device=device, dtype=dtype)
    del mm
    x, y = out[:, :3], out[:, 3:]
    fluid = ~torch.from_numpy(np.load(os.path.join(CACHE, f"{split}_airfoil.npy"))[idx]).to(device)
    return x, y, fluid


class GPUData:
    """train (fp16 to save memory), val and test (fp32, used for the metric)."""

    def __init__(self, device):
        n = np.load(os.path.join(CACHE, "train.npy"), mmap_mode="r").shape[0]
        n_test = np.load(os.path.join(CACHE, "test.npy"), mmap_mode="r").shape[0]
        self.train_idx, self.val_idx = split_indices(n)
        self.stats = load_stats()
        self.train = to_gpu("train", self.train_idx, device, torch.float16)
        self.val = to_gpu("train", self.val_idx, device, torch.float32)
        self.test = to_gpu("test", np.arange(n_test), device, torch.float32)
        mean = torch.tensor(self.stats["mean"][3:], device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.stats["std"][3:], device=device).view(1, 3, 1, 1)
        self.denorm = lambda t: t * (std + EPS) + mean
        self.norm = lambda t: (t - mean) / (std + EPS)
        self.fs_mean = torch.tensor(self.stats["mean"][:2], device=device).view(1, 2, 1, 1)
        self.fs_std = torch.tensor(self.stats["std"][:2], device=device).view(1, 2, 1, 1)


class Dimless:
    """Optional, NOT the protocol normalisation (extra experiment, labelled as such).

    Like Thuerey et al. (arXiv 1810.08217): divide pressure by |v|^2 and velocity by |v|,
    where |v| is the free-stream speed of that sample, then standardise each channel with
    mean/std over the training part. The model is trained in this space; for the metric
    the prediction is converted back to the normal (protocol) space, so errors are comparable.
    """

    def __init__(self, data):
        self.d = data
        x, y, _ = data.train
        s = torch.zeros(3, device=y.device, dtype=torch.float64)
        s2 = torch.zeros_like(s)
        for i in range(0, len(x), 256):
            raw = data.denorm(y[i:i + 256].float()) / self.scale(x[i:i + 256])
            s += raw.double().sum((0, 2, 3))
            s2 += (raw.double() ** 2).sum((0, 2, 3))
        n = len(x) * 128 * 128
        self.m = (s / n).float().view(1, 3, 1, 1)
        self.s = (s2 / n - (s / n) ** 2).sqrt().float().view(1, 3, 1, 1)

    def scale(self, x):
        fs = x[:, :2].float() * (self.d.fs_std + EPS) + self.d.fs_mean     # raw free stream
        v = fs.pow(2).sum(1).sqrt().amax((-2, -1)).clamp_min(1e-3).view(-1, 1, 1, 1)
        return torch.cat([v ** 2, v, v], dim=1)

    def to_model(self, y, x):
        return (self.d.denorm(y.float()) / self.scale(x) - self.m) / self.s

    def to_std(self, pred, x):
        return self.d.norm((pred * self.s + self.m) * self.scale(x))


class DimlessModel(torch.nn.Module):
    """Wraps a model trained in the Dimless space so it outputs protocol-normalised fields."""

    def __init__(self, net, dimless):
        super().__init__()
        self.net, self.dl = net, dimless

    def forward(self, x):
        return self.dl.to_std(self.net(x), x)

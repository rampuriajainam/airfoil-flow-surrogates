"""Relative L2 error, copied from utils/metrics.py in wids-airflow-wings (unchanged)."""
import torch


def relative_l2(pred, target, mask=None):
    """Per-channel relative L2 error, averaged over the batch.

    pred, target: [B, C, H, W]. mask: bool, True = fluid pixel to include.
    Returns [C]: mean_b ||pred-target||_2 / ||target||_2.
    """
    if pred.dim() == 3:
        pred, target = pred.unsqueeze(0), target.unsqueeze(0)
    diff = pred - target
    if mask is not None:
        m = mask.to(torch.bool)
        while m.dim() < pred.dim():
            m = m.unsqueeze(-3) if m.dim() == 3 else m.unsqueeze(0)
        diff = diff * m
        target = target * m
    num = diff.pow(2).sum(dim=(-2, -1)).sqrt()
    den = target.pow(2).sum(dim=(-2, -1)).sqrt()
    return (num / (den + 1e-12)).mean(dim=0)

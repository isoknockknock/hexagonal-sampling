"""Quality / edge / efficiency metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from skimage.metrics import structural_similarity


def crop(a, m):
    return a if m <= 0 else a[m:-m, m:-m]


def mse(a, b, margin=0):
    return float(np.mean((crop(a, margin) - crop(b, margin)) ** 2))


def psnr(a, b, margin=0, peak=1.0):
    m = mse(a, b, margin)
    return float(10 * np.log10(peak ** 2 / max(m, 1e-12)))


def ssim(a, b, margin=0, peak=1.0):
    return float(structural_similarity(crop(a, margin), crop(b, margin), data_range=peak))


def edge_scores(mag, sd, near=1.0, far=3.0, n_thr=60):
    """Threshold-free edge detection accuracy against an analytic boundary.

    Samples with |sd| <= near are 'edge' (positives), samples with |sd| >= far
    are 'background' (negatives); the ambiguous ring in between is ignored.
    Returns (AUC, best F1 over thresholds)."""
    pos = np.abs(sd) <= near
    neg = np.abs(sd) >= far
    s = np.concatenate([mag[pos], mag[neg]])
    y = np.concatenate([np.ones(pos.sum()), np.zeros(neg.sum())])
    r = rankdata(s)
    n1, n0 = y.sum(), (1 - y).sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    best = 0.0
    for t in np.quantile(s, np.linspace(0.5, 0.995, n_thr)):
        pred = s >= t
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        best = max(best, f1)
    return float(auc), float(best)


def angular_error(gx, gy, nx, ny, mask):
    """Mean absolute angle (degrees) between the gradient (gx,gy) and the
    expected direction (nx,ny) on ``mask`` (sign-insensitive)."""
    g = np.hypot(gx, gy)[mask] + 1e-12
    n = np.hypot(nx, ny)[mask] + 1e-12
    c = np.abs(gx[mask] * nx[mask] + gy[mask] * ny[mask]) / (g * n)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))).mean())


def iou(a, b):
    a = a > 0.5; b = b > 0.5
    return float((a & b).sum() / max((a | b).sum(), 1))

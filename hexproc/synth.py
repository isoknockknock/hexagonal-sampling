"""Analytic test scenes that can be sampled *directly* on either lattice
(no resampling), so differences are due to the lattice only."""
from __future__ import annotations

import numpy as np
from scipy.special import erfc


def sd_disk(X, Y, cx, cy, r):
    return np.hypot(X - cx, Y - cy) - r


def sd_square(X, Y, cx, cy, half, theta_deg):
    t = np.radians(theta_deg)
    c, s = np.cos(t), np.sin(t)
    u = c * (X - cx) + s * (Y - cy)
    v = -s * (X - cx) + c * (Y - cy)
    qx, qy = np.abs(u) - half, np.abs(v) - half
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def render(sd, psf_sigma=0.7):
    """Intensity of an object (1 inside, 0 outside) seen through a Gaussian PSF:
    Phi(-sd/sigma).  Exact for straight edges, accurate for curved ones."""
    return 0.5 * erfc(sd / (np.sqrt(2) * psf_sigma))


def sd_normal(sd_fn, X, Y, eps=1e-3):
    """Numerical gradient of the signed distance = outward normal."""
    nx = (sd_fn(X + eps, Y) - sd_fn(X - eps, Y)) / (2 * eps)
    ny = (sd_fn(X, Y + eps) - sd_fn(X, Y - eps)) / (2 * eps)
    return nx, ny


def grating(X, Y, freq, theta_deg, phase=0.0):
    """sin(2 pi k.x + phase) with |k| = freq cycles/pixel along theta.
    Returns (f, fx, fy) with the exact analytic gradient."""
    t = np.radians(theta_deg)
    kx, ky = freq * np.cos(t), freq * np.sin(t)
    arg = 2 * np.pi * (kx * X + ky * Y) + phase
    f = np.sin(arg)
    c = np.cos(arg) * 2 * np.pi
    return f, c * kx / freq, c * ky / freq   # gradient = 2*pi*k*cos(arg); return per-unit k direction scaled by |k|

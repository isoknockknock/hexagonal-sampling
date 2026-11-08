"""Image-processing operators written once, for *any* lattice.

Each operator takes a lattice object (SquareLattice / HexLattice) and a data
array and uses only the lattice's neighbour offsets and physical offsets, so the
square baseline and the hexagonal implementation share exactly the same code
path.  Kernels are always defined in *physical* coordinates (pixel-pitch units),
which makes square and hexagonal results directly comparable.
"""
from __future__ import annotations

import numpy as np

from .lattice import Offsets


# ---------------------------------------------------------------- primitives
def correlate(lat, f: np.ndarray, off: Offsets, w: np.ndarray) -> np.ndarray:
    out = np.zeros_like(f, dtype=float)
    for a, b, wi in zip(off.a, off.b, w):
        if wi != 0.0:
            out += wi * lat.shifted(f, int(a), int(b))
    return out


def reduce_min(lat, f, off):
    out = None
    for a, b in zip(off.a, off.b):
        v = lat.shifted(f, int(a), int(b))
        out = v if out is None else np.minimum(out, v)
    return out


def reduce_max(lat, f, off):
    out = None
    for a, b in zip(off.a, off.b):
        v = lat.shifted(f, int(a), int(b))
        out = v if out is None else np.maximum(out, v)
    return out


# ------------------------------------------------------------------ smoothing
def mean_filter(lat, f, rho):
    off = lat.offsets(rho)
    return correlate(lat, f, off, np.full(len(off), 1.0 / len(off)))


def gaussian_weights(off: Offsets, sigma: float):
    w = np.exp(-(off.x ** 2 + off.y ** 2) / (2 * sigma ** 2))
    return w / w.sum()


def gaussian_filter(lat, f, sigma, truncate=3.0):
    off = lat.offsets(truncate * sigma)
    return correlate(lat, f, off, gaussian_weights(off, sigma))


# ------------------------------------------------------------------ gradients
def gradient_dog(lat, f, sigma, truncate=3.0):
    """Derivative-of-Gaussian gradient (identical definition on both lattices),
    normalised so that a unit-slope ramp gives unit derivative."""
    off = lat.offsets(truncate * sigma)
    g = np.exp(-(off.x ** 2 + off.y ** 2) / (2 * sigma ** 2))
    wx = off.x * g
    wy = off.y * g
    wx = wx / np.sum(wx * off.x)
    wy = wy / np.sum(wy * off.y)
    return correlate(lat, f, off, wx), correlate(lat, f, off, wy)


def gradient_central(lat, f):
    """Unsmoothed gradient: least-squares fit of a plane to the first-ring
    neighbours.  square -> classical central differences (4 neighbours),
    hexagonal -> 6-neighbour gradient."""
    off = lat.offsets(1.0, include_center=False) if lat.name == "square" \
        else lat.ring1()
    S = np.array([[np.sum(off.x ** 2), np.sum(off.x * off.y)],
                  [np.sum(off.x * off.y), np.sum(off.y ** 2)]])
    Si = np.linalg.inv(S)
    wx = Si[0, 0] * off.x + Si[0, 1] * off.y
    wy = Si[1, 0] * off.x + Si[1, 1] * off.y
    return correlate(lat, f, off, wx), correlate(lat, f, off, wy)


def smooth_binomial(lat, f):
    """Small smoothing used by the Sobel analogues:
    square [1 2 1]^T[1 2 1]/16, hexagonal centre weight 2 / ring weights 1 (/8)."""
    if lat.name == "square":
        k = np.array([1., 2., 1.])
        off = lat.offsets(1.5)
        w = np.array([k[int(a) + 1] * k[int(b) + 1] for a, b in zip(off.a, off.b)]) / 16.0
    else:
        off = lat.offsets(1.01 * lat.spacing)
        w = np.where((off.a == 0) & (off.b == 0), 2.0, 1.0) / 8.0
    return correlate(lat, f, off, w)


def gradient_sobel(lat, f):
    """Sobel-type operator = binomial smoothing followed by the first-ring
    gradient.  On the square lattice this is the classical Sobel operator."""
    return gradient_central(lat, smooth_binomial(lat, f))


def gradient_scharr(lat, f):
    """Scharr operator (rotation-optimised 3x3 kernel).  Square lattice only."""
    assert lat.name == "square"
    off = lat.offsets(1.5)
    sm = {-1: 3.0, 0: 10.0, 1: 3.0}
    wx = np.array([sm[int(b)] * int(a) for a, b in zip(off.a, off.b)]) / 32.0
    wy = np.array([sm[int(a)] * int(b) for a, b in zip(off.a, off.b)]) / 32.0
    return correlate(lat, f, off, wx), correlate(lat, f, off, wy)


def magnitude(gx, gy):
    return np.hypot(gx, gy)


# ------------------------------------------------------------------ sharpening
def unsharp(lat, f, sigma=1.0, amount=1.0):
    return f + amount * (f - gaussian_filter(lat, f, sigma))


def laplacian(lat, f):
    """Lattice Laplacian, exact for f = x^2 (d2f/dx2 = 2) on both lattices.
    square : isotropic 9-point stencil [1 4 1; 4 -20 4; 1 4 1]/6
    hex    : 7-point stencil (2/(3 d^2)) * sum_k (f_k - f_0)"""
    if lat.name == "square":
        off = lat.offsets(1.5)
        w = np.array([-20.0 if (a == 0 and b == 0) else (4.0 if (a == 0 or b == 0) else 1.0)
                      for a, b in zip(off.a, off.b)]) / 6.0
        return correlate(lat, f, off, w)
    d = lat.spacing
    off = lat.ring1()
    return (2.0 / (3.0 * d * d)) * (correlate(lat, f, off, np.ones(6)) - 6.0 * f)


def laplacian_sharpen(lat, f, amount=0.5):
    return f - amount * laplacian(lat, f)


# ----------------------------------------------------------------- morphology
def erode(lat, f, rho):
    return reduce_min(lat, f, lat.offsets(rho))


def dilate(lat, f, rho):
    return reduce_max(lat, f, lat.offsets(rho))


def opening(lat, f, rho):
    return dilate(lat, erode(lat, f, rho), rho)


def closing(lat, f, rho):
    return erode(lat, dilate(lat, f, rho), rho)

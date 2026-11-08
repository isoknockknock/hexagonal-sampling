"""Shared helpers for all experiments."""
from __future__ import annotations
import os, sys, time
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter as _scipy_gauss, map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hexproc import SquareLattice, HexLattice, ops
from hexproc.convert import hex_to_points, square_to_points, JincInterpolator

# Keep smoke-test outputs separate so QUICK=1 can never overwrite canonical results.
RESULTS_NAME = "results_quick" if os.environ.get("QUICK") == "1" else "results"
RESULTS = os.path.join(os.path.dirname(__file__), "..", RESULTS_NAME)
os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)

SENSOR = 256          # sensor resolution (square pixels per side)
SCALE = 2             # scene resolution = SCALE x sensor resolution
EVAL = SENSOR * SCALE # evaluation grid (finer than both lattices)
PRE_SIGMA = 0.5       # optical/area-integration prefilter, in sensor pixels


# ------------------------------------------------------------------ scenes
def _gray(a):
    a = a.astype(float)
    if a.ndim == 3:
        a = a @ np.array([0.299, 0.587, 0.114])
    return a / 255.0


def load_scenes(names=("camera", "astronaut", "moon", "coins", "chelsea", "rocket")):
    from skimage import data
    scenes = {}
    for n in names:
        im = _gray(getattr(data, n)())
        h, w = im.shape
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        im = im[y0:y0 + s, x0:x0 + s]
        im = cv2.resize(im, (EVAL, EVAL), interpolation=cv2.INTER_AREA if s > EVAL else cv2.INTER_CUBIC)
        scenes[n] = np.clip(im, 0, 1)
    return scenes


RECON_MODE = [os.environ.get("RECON", "spline")]    # 'spline' (cubic) or 'jinc' (isotropic Lanczos-jinc)
_JINC_CACHE: dict = {}


def _jinc(lat, X, Y):
    key = (lat.name, lat.shape, round(lat.spacing, 9), tuple(np.round(lat.origin, 9)), X.shape)
    if key not in _JINC_CACHE:
        if len(_JINC_CACHE) >= 2:
            _JINC_CACHE.pop(next(iter(_JINC_CACHE)))
        _JINC_CACHE[key] = JincInterpolator(lat, X, Y)
    return _JINC_CACHE[key]


# ------------------------------------------------------------ sensor model
class Sensor:
    """Samples one continuous scene (held as an EVAL x EVAL array) on a lattice
    after an identical Gaussian prefilter, and reconstructs lattice data back
    onto the EVAL grid with a cubic spline.  Physical units = sensor pixels."""

    def __init__(self, scene, density=1.0, sensor=SENSOR):
        self.scene = scene
        self.sensor = sensor
        self.scale = scene.shape[0] / sensor
        self.pre = _scipy_gauss(scene, PRE_SIGMA * self.scale, mode="reflect")
        self.sq = SquareLattice(sensor, sensor)
        self.hx = HexLattice.covering(sensor, sensor, density)
        ye, xe = np.mgrid[0:scene.shape[0], 0:scene.shape[1]].astype(float)
        self.Xe = (xe + 0.5) / self.scale - 0.5       # physical coords of eval pixels
        self.Ye = (ye + 0.5) / self.scale - 0.5
        self.margin = int(4 * self.scale * 2)           # eval-grid margin (8 sensor px)

    def lattice(self, name):
        return self.sq if name == "square" else self.hx

    def sample(self, name, image=None):
        img = self.pre if image is None else image
        lat = self.lattice(name)
        X, Y = lat.positions()
        return square_to_points(img, X * self.scale + 0.5 * self.scale - 0.5,
                                Y * self.scale + 0.5 * self.scale - 0.5)

    def reconstruct(self, name, data, mode=None):
        mode = mode or RECON_MODE[0]
        if mode == "jinc":
            return _jinc(self.lattice(name), self.Xe, self.Ye)(data)
        if name == "square":
            return square_to_points(data, self.Xe, self.Ye)
        return hex_to_points(data, self.hx, self.Xe, self.Ye)


# ------------------------------------------------------------------ filters
def smoothing_filters():
    """name -> function(lat, f).  Supports of the matched-size filters are
    expressed in physical units so both lattices are treated identically."""
    return {
        "mean_small": lambda lat, f: ops.mean_filter(lat, f, 1.5),
        "mean_r2": lambda lat, f: ops.mean_filter(lat, f, 2.0),
        "gauss_s1.0": lambda lat, f: ops.gaussian_filter(lat, f, 1.0),
        "gauss_s1.5": lambda lat, f: ops.gaussian_filter(lat, f, 1.5),
    }


def gradient_filters():
    return {
        "central": ops.gradient_central,
        "sobel": ops.gradient_sobel,
        "scharr": ops.gradient_scharr,           # square only
        "dog_s1.0": lambda lat, f: ops.gradient_dog(lat, f, 1.0),
        "dog_s1.5": lambda lat, f: ops.gradient_dog(lat, f, 1.5),
    }


def timeit(fn, repeat=5):
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best

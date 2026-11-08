"""Exp 2 - edge detection on analytic shapes sampled natively on each lattice.

The same continuous scene (disk or rotated square seen through a Gaussian PSF of
sigma = 0.7 px) is evaluated at the sample positions of both lattices, iid Gaussian
noise is added per sample, and the gradient magnitude is scored against the exact
analytic boundary (AUC, best-F1) and, for the disk, the gradient-direction error."""
import numpy as np, pandas as pd
from common import *
from hexproc import synth, metrics

N = 128
NOISE = [0.0, 0.1, 0.2, 0.3, 0.4]
SQ_ANGLES = np.arange(0, 90, 5)
TRIALS = 10
PSF = 0.7


def scene_list(rng):
    out = []
    for t in range(TRIALS * 2):
        c = (N - 1) / 2 + rng.uniform(-3, 3, 2)
        out.append(("disk", np.nan, lambda X, Y, c=c: synth.sd_disk(X, Y, c[0], c[1], 38)))
    for th in SQ_ANGLES:
        for t in range(TRIALS):
            c = (N - 1) / 2 + rng.uniform(-3, 3, 2)
            out.append(("square", float(th), lambda X, Y, c=c, th=th: synth.sd_square(X, Y, c[0], c[1], 30, th)))
    return out


def run():
    rng = np.random.default_rng(7)
    lats = {"square": SquareLattice(N, N), "hexagonal": HexLattice.covering(N, N)}
    grads = gradient_filters()
    scenes = scene_list(rng)
    rows, polar = [], []
    for si, (kind, th, sdf) in enumerate(scenes):
        for lname, lat in lats.items():
            X, Y = lat.positions()
            sd = sdf(X, Y)
            clean = synth.render(sd, PSF)
            nx, ny = synth.sd_normal(sdf, X, Y)
            m = 10
            valid = np.zeros_like(sd, bool); valid[m:-m, m:-m] = True
            band = (np.abs(sd) <= 1.0) & valid
            for nz in NOISE:
                img = clean + rng.normal(0, nz, clean.shape) if nz > 0 else clean
                for gname, fn in grads.items():
                    if gname == "scharr" and lname != "square":
                        continue
                    gx, gy = fn(lat, img)
                    mag = np.hypot(gx, gy)
                    sdv = np.where(valid, sd, 1e9)
                    auc, f1 = metrics.edge_scores(mag, sdv)
                    ang = np.nan
                    if kind == "disk":
                        ang = metrics.angular_error(gx, gy, nx, ny, band)
                        if nz == 0.0:
                            cx = X[band].mean(); cy = Y[band].mean()
                            phi = np.degrees(np.arctan2(Y[band] - cy, X[band] - cx))
                            for b in range(0, 360, 15):
                                sel = (phi >= b - 180) & (phi < b - 165)
                                polar.append(dict(lattice=lname, op=gname, scene=si, phi=b - 172.5,
                                                  mag=mag[band][sel].mean()))
                    rows.append(dict(scene=si, kind=kind, angle=th, lattice=lname, op=gname, noise=nz,
                                     auc=auc, f1=f1, ang_err=ang))
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp2_edges_raw.csv", index=False)
    pd.DataFrame(polar).to_csv(f"{RESULTS}/exp2_disk_polar.csv", index=False)
    s = df.groupby(["kind", "op", "lattice", "noise"]).agg(
        auc=("auc", "mean"), f1=("f1", "mean"), ang_err=("ang_err", "mean")).reset_index()
    # variability across square orientation
    sq = df[df.kind == "square"].groupby(["op", "lattice", "noise", "angle"]).f1.mean().reset_index()
    v = sq.groupby(["op", "lattice", "noise"]).f1.agg(["mean", "std", "min", "max"]).reset_index()
    v.columns = ["op", "lattice", "noise", "f1_mean", "f1_std_over_angle", "f1_min", "f1_max"]
    s.to_csv(f"{RESULTS}/exp2_edges_summary.csv", index=False)
    v.to_csv(f"{RESULTS}/exp2_edges_orientation.csv", index=False)
    return s, v


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    s, v = run()
    print(s[s.kind == "disk"].round(4).to_string())
    print(v.round(4).to_string())

"""Exp 4 - morphology on binary shapes sampled natively on each lattice.

4a  Orientation dependence: a square of side 60 rotated by theta is eroded / dilated
    with a *disk* structuring element of physical radius rho.  The exact area of
    the result is known analytically ((60-2rho)^2 and 60^2+4*60*rho+pi*rho^2); the
    measured area (samples x cell area) is compared for every theta.
4b  Salt-and-pepper removal (open-then-close) on a disk and a rotated square,
    scored by IoU with the clean shape."""
import numpy as np, pandas as pd
from common import *
from hexproc import synth, metrics
from hexproc.lattice import D_EQUAL_DENSITY

N = 160
SIDE = 60.0
RHOS = [2.0, 3.0, 4.0]
ANGLES = np.arange(0, 91, 5)
JIT = 6


def run():
    rng = np.random.default_rng(3)
    lats = {"square": SquareLattice(N, N), "hexagonal": HexLattice.covering(N, N)}
    rows = []
    for lname, lat in lats.items():
        X, Y = lat.positions()
        for th in ANGLES:
            for j in range(JIT):
                c = (N - 1) / 2 + rng.uniform(-4, 4, 2)
                img = (synth.sd_square(X, Y, c[0], c[1], SIDE / 2, th) <= 0).astype(float)
                a0 = img.sum() * lat.cell_area
                for rho in RHOS:
                    er = ops.erode(lat, img, rho).sum() * lat.cell_area
                    di = ops.dilate(lat, img, rho).sum() * lat.cell_area
                    rows.append(dict(lattice=lname, angle=th, rho=rho, trial=j,
                                     area0=a0, erode_area=er, dilate_area=di,
                                     erode_err_pct=100 * (er - (SIDE - 2 * rho) ** 2) / (SIDE - 2 * rho) ** 2,
                                     dilate_err_pct=100 * (di - (SIDE ** 2 + 4 * SIDE * rho + np.pi * rho ** 2)) /
                                     (SIDE ** 2 + 4 * SIDE * rho + np.pi * rho ** 2)))
    a = pd.DataFrame(rows); a.to_csv(f"{RESULTS}/exp4a_morph_raw.csv", index=False)
    sa = a.groupby(["lattice", "rho"]).agg(
        erode_bias=("erode_err_pct", "mean"), erode_rms=("erode_err_pct", lambda x: np.sqrt(np.mean(x ** 2))),
        erode_sd_angle=("erode_err_pct", "std"), dilate_bias=("dilate_err_pct", "mean"),
        dilate_rms=("dilate_err_pct", lambda x: np.sqrt(np.mean(x ** 2))), dilate_sd_angle=("dilate_err_pct", "std")).reset_index()
    sa.to_csv(f"{RESULTS}/exp4a_morph_summary.csv", index=False)

    # ---- 4b noise removal
    # Do not force a 1.0 physical radius on the hex lattice: its nearest
    # neighbours are D_EQUAL_DENSITY ~= 1.0746 away, so radius 1.0 would
    # select only the centre tap.  Instead compare the native nearest-ring
    # neighbourhoods explicitly (square: 5 taps; hex: 7 taps), and retain
    # one genuinely radius-matched comparison at rho=2.0 (13 taps each).
    se = {
        "nearest_neighbour_7_vs_5": {"square": 1.0, "hexagonal": D_EQUAL_DENSITY},
        "r2_matched": {"square": 2.0, "hexagonal": 2.0},
    }
    rows = []
    for lname, lat in lats.items():
        X, Y = lat.positions()
        for kind in ("disk", "square30"):
            for trial in range(10):
                c = (N - 1) / 2 + rng.uniform(-4, 4, 2)
                sd = synth.sd_disk(X, Y, c[0], c[1], 40) if kind == "disk" else synth.sd_square(X, Y, c[0], c[1], 35, 30)
                clean = (sd <= 0).astype(float)
                for p in (0.02, 0.05, 0.10):
                    flip = rng.random(clean.shape) < p
                    noisy = np.where(flip, 1 - clean, clean)
                    for sname, rr in se.items():
                        rho = rr[lname]
                        n_taps = len(lat.offsets(rho))
                        expected_taps = ({"square": 5, "hexagonal": 7}
                                         if sname == "nearest_neighbour_7_vs_5" else
                                         {"square": 13, "hexagonal": 13})[lname]
                        if n_taps != expected_taps:
                            raise RuntimeError(
                                f"Unexpected structuring-element support: {lname=} {sname=} "
                                f"radius={rho:.6f} produced {n_taps} taps; expected {expected_taps}."
                            )
                        out = ops.closing(lat, ops.opening(lat, noisy, rho), rho)
                        rows.append(dict(lattice=lname, shape=kind, noise_p=p, se=sname,
                                         se_radius=rho, se_taps=n_taps, trial=trial,
                                         iou=metrics.iou(out, clean), iou_noisy=metrics.iou(noisy, clean)))
    b = pd.DataFrame(rows); b.to_csv(f"{RESULTS}/exp4b_noise_raw.csv", index=False)
    sb = b.groupby(["shape", "se", "noise_p", "lattice"]).agg(iou=("iou", "mean"), iou_sd=("iou", "std")).reset_index()
    sb.to_csv(f"{RESULTS}/exp4b_noise_summary.csv", index=False)
    return sa, sb


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    sa, sb = run()
    print(sa.round(3).to_string()); print(sb.round(4).to_string())

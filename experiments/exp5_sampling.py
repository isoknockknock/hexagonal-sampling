"""Exp 5 - sampling efficiency.

5a  Alias-free region.  A plane wave of frequency f is free of aliasing iff f lies in
    the Brillouin zone (Voronoi cell of the reciprocal lattice).  We compute the
    largest alias-free |f| in every direction for both lattices of equal density.
5b  Reconstruction fidelity of natural scenes versus number of samples N for both
    lattices (same prefilter, same N, same evaluation grid)."""
import numpy as np, pandas as pd
from common import *
from hexproc import metrics
from hexproc.lattice import D_EQUAL_DENSITY, SQRT3_2


def reciprocal(A):
    return np.linalg.inv(A).T          # rows b_i with a_i . b_j = delta_ij -> columns


def brillouin_radius(basis, phis, n=4):
    """basis: 2x2 matrix whose rows are the lattice vectors."""
    B = np.linalg.inv(basis).T          # rows = reciprocal vectors b1, b2
    G = np.array([m * B[0] + k * B[1] for m in range(-n, n + 1) for k in range(-n, n + 1) if (m, k) != (0, 0)])
    out = []
    for p in phis:
        u = np.array([np.cos(p), np.sin(p)])
        proj = G @ u
        ok = proj > 1e-12
        out.append(np.min(np.sum(G[ok] ** 2, axis=1) / (2 * proj[ok])))
    return np.array(out)


def exp_alias():
    phis = np.radians(np.arange(0, 360, 1.0))
    sq = np.array([[1.0, 0], [0, 1.0]])
    d = D_EQUAL_DENSITY
    hx = np.array([[d, 0], [d / 2, d * SQRT3_2]])
    rs, rh = brillouin_radius(sq, phis), brillouin_radius(hx, phis)
    df = pd.DataFrame(dict(phi_deg=np.degrees(phis), r_square=rs, r_hex=rh))
    df.to_csv(f"{RESULTS}/exp5a_alias_free_radius.csv", index=False)
    # BZ area (polar integral) and inscribed circle
    area = lambda r: 0.5 * np.sum(r ** 2) * np.radians(1.0)
    summ = pd.DataFrame([
        dict(lattice="square", inscribed_radius=rs.min(), circumscribed_radius=rs.max(), bz_area=area(rs),
             rel_samples_for_circular_band=1.0),
        dict(lattice="hexagonal", inscribed_radius=rh.min(), circumscribed_radius=rh.max(), bz_area=area(rh),
             rel_samples_for_circular_band=(rs.min() / rh.min()) ** 2)])
    summ.to_csv(f"{RESULTS}/exp5a_alias_summary.csv", index=False)
    return df, summ


def exp_density(sizes=(32, 48, 64, 96, 128, 192, 256)):
    scenes = load_scenes(("camera", "astronaut", "moon", "coins", "chelsea", "rocket"))
    rows = []
    for n in sizes:
        for iname, scene in scenes.items():
            S = Sensor(scene, sensor=n)
            S.margin = int(8 * S.scale * 1.0)
            for lname in ("square", "hexagonal"):
                data = S.sample(lname)
                for mode in ("spline", "jinc"):
                    rec = S.reconstruct(lname, data, mode)
                    rows.append(dict(sensor=n, image=iname, lattice=lname, recon=mode,
                                     n_samples=S.lattice(lname).n_samples,
                                     psnr_scene=metrics.psnr(rec, scene, S.margin), ssim_scene=metrics.ssim(rec, scene, S.margin),
                                     psnr_prefiltered=metrics.psnr(rec, S.pre, S.margin),
                                     ssim_prefiltered=metrics.ssim(rec, S.pre, S.margin)))
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp5b_density_raw.csv", index=False)
    s = df.groupby(["recon", "sensor", "lattice"]).agg(n_samples=("n_samples", "first"), psnr_scene=("psnr_scene", "mean"), ssim_scene=("ssim_scene", "mean"),
                                                         psnr_prefiltered=("psnr_prefiltered", "mean"),
                                                         ssim_prefiltered=("ssim_prefiltered", "mean")).reset_index()
    s.to_csv(f"{RESULTS}/exp5b_density_summary.csv", index=False)
    return s


def exp_planewave(freqs=(0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55), N=96):
    """5c  RMSE of reconstructing analytic plane waves (unit amplitude, 36 orientations,
    random phase) sampled natively on each lattice, for both reconstruction kernels."""
    from hexproc.convert import JincInterpolator, hex_to_points, square_to_points
    rng = np.random.default_rng(0)
    sq, hx = SquareLattice(N, N), HexLattice.covering(N, N)
    Ye, Xe = np.mgrid[10:N - 10:0.5, 10:N - 10:0.5]
    Js, Jh = JincInterpolator(sq, Xe, Ye), JincInterpolator(hx, Xe, Ye)
    Xs, Ys = sq.positions(); Xh, Yh = hx.positions()
    rows = []
    for f in freqs:
        for th in range(0, 180, 5):
            t = np.radians(th); ph = rng.uniform(0, 2 * np.pi)
            fn = lambda X, Y: np.sin(2 * np.pi * f * (np.cos(t) * X + np.sin(t) * Y) + ph)
            ex = fn(Xe, Ye); e = lambda a: float(np.sqrt(np.mean((a - ex) ** 2)))
            rows += [dict(freq=f, angle=th, lattice="square", recon="spline", rmse=e(square_to_points(fn(Xs, Ys), Xe, Ye))),
                     dict(freq=f, angle=th, lattice="hexagonal", recon="spline", rmse=e(hex_to_points(fn(Xh, Yh), hx, Xe, Ye))),
                     dict(freq=f, angle=th, lattice="square", recon="jinc", rmse=e(Js(fn(Xs, Ys)))),
                     dict(freq=f, angle=th, lattice="hexagonal", recon="jinc", rmse=e(Jh(fn(Xh, Yh))))]
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp5c_planewave_raw.csv", index=False)
    s = df.groupby(["recon", "freq", "lattice"]).rmse.agg(["mean", "max"]).reset_index()
    s.to_csv(f"{RESULTS}/exp5c_planewave_summary.csv", index=False)
    return s


if __name__ == "__main__":
    print(exp_planewave().round(4).pivot_table(index=["recon", "freq"], columns="lattice", values="mean").to_string())
    pd.set_option("display.width", 200)
    df, summ = exp_alias(); print(summ.round(4).to_string())
    s = exp_density(); print(s.round(3).to_string())

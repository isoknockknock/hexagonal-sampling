"""Exp 3 - natural images under the sensor model.

Every scene (512x512 'continuous' image) is prefiltered (sigma = 0.5 sensor px) and
sampled on the square lattice (256x256) and on the hexagonal lattice with the same
number of samples.  Operators run natively on each lattice; results are
reconstructed with a cubic spline onto the common 512x512 evaluation grid and
compared with the same reference.  3a denoising, 3b sharpening, 3c edge detection
against a lattice-independent pseudo ground truth, 3d rotation equivariance."""
import os, zlib
import numpy as np, pandas as pd, cv2
from scipy.ndimage import gaussian_gradient_magnitude
from common import *
from hexproc import metrics

QUICK = os.environ.get("QUICK") == "1"
SCENES = load_scenes(("camera", "astronaut") if QUICK else
                     ("camera", "astronaut", "moon", "coins", "chelsea", "rocket"))
LATS = ("square", "hexagonal")


def _q(rec, ref, m):
    return metrics.psnr(rec, ref, m), metrics.ssim(rec, ref, m)


# ------------------------------------------------------------------ 3a denoise
def exp_denoise(seeds=(0, 1, 2), noise=(0.02, 0.05, 0.1, 0.2)):
    rows = []
    filt = smoothing_filters()
    for iname, scene in SCENES.items():
        S = Sensor(scene); ref = S.pre; m = S.margin
        for lname in LATS:
            lat = S.lattice(lname); clean = S.sample(lname)
            rec_clean = S.reconstruct(lname, clean)
            p, s = _q(rec_clean, ref, m)
            rows.append(dict(image=iname, lattice=lname, noise=0.0, seed=0, filter="none(roundtrip)",
                             psnr=p, ssim=s, psnr_native=np.inf))
            for nz in noise:
                for sd in seeds:
                    rng = np.random.default_rng(1000 * sd + int(nz * 1000) + zlib.crc32(iname.encode()) % 97)
                    noisy = clean + rng.normal(0, nz, clean.shape)
                    p, s = _q(S.reconstruct(lname, noisy), ref, m)
                    rows.append(dict(image=iname, lattice=lname, noise=nz, seed=sd, filter="none",
                                     psnr=p, ssim=s, psnr_native=metrics.psnr(noisy, clean, 8)))
                    for fname, fn in filt.items():
                        out = fn(lat, noisy)
                        p, s = _q(S.reconstruct(lname, out), ref, m)
                        rows.append(dict(image=iname, lattice=lname, noise=nz, seed=sd, filter=fname,
                                         psnr=p, ssim=s, psnr_native=metrics.psnr(out, clean, 8)))
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp3a_denoise_raw_{RECON_MODE[0]}.csv", index=False)
    return df


# ----------------------------------------------------------------- 3b sharpen
def exp_sharpen(blurs=(1.0, 1.5)):
    rows = []
    settings = [("unsharp_s1.0", a, lambda lat, f, a=a: ops.unsharp(lat, f, 1.0, a)) for a in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)]
    settings += [("unsharp_s1.5", a, lambda lat, f, a=a: ops.unsharp(lat, f, 1.5, a)) for a in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)]
    settings += [("laplacian", a, lambda lat, f, a=a: ops.laplacian_sharpen(lat, f, a)) for a in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5)]
    for iname, scene in SCENES.items():
        S0 = Sensor(scene); ref = S0.pre; m = S0.margin
        for sb in blurs:
            blurred = gaussian_filter_scene(scene, sb)
            for lname in LATS:
                lat = S0.lattice(lname); data = S0.sample(lname, blurred)
                p, s = _q(S0.reconstruct(lname, data), ref, m)
                rows.append(dict(image=iname, blur=sb, lattice=lname, op="none", amount=0.0, psnr=p, ssim=s))
                for name, a, fn in settings:
                    out = fn(lat, data)
                    p, s = _q(S0.reconstruct(lname, out), ref, m)
                    rows.append(dict(image=iname, blur=sb, lattice=lname, op=name, amount=a, psnr=p, ssim=s))
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/exp3b_sharpen_raw_{RECON_MODE[0]}.csv", index=False)
    # Per-scene diagnostics: flag optima that still sit at either sweep boundary.
    active = df[df.op != "none"]
    opt = active.loc[active.groupby(["image", "blur", "lattice", "op"]).psnr.idxmax(),
                     ["image", "blur", "lattice", "op", "amount", "psnr", "ssim"]].copy()
    bounds = active.groupby("op").amount.agg(["min", "max"])
    opt["at_sweep_boundary"] = [
        np.isclose(a, bounds.loc[o, "min"]) or np.isclose(a, bounds.loc[o, "max"])
        for o, a in zip(opt.op, opt.amount)]
    opt.to_csv(f"{RESULTS}/exp3b_sharpen_optima_{RECON_MODE[0]}.csv", index=False)
    return df


def gaussian_filter_scene(scene, extra_sigma):
    from scipy.ndimage import gaussian_filter
    tot = np.sqrt(PRE_SIGMA ** 2 + extra_sigma ** 2) * (scene.shape[0] / SENSOR)
    return gaussian_filter(scene, tot, mode="reflect")


# ---------------------------------------------------------------- 3c strong-edge / flat-region separability
def exp_edges(noise=(0.0, 0.05, 0.1, 0.2), seed=0):
    rows = []
    grads = {k: v for k, v in gradient_filters().items() if k in ("central", "sobel", "scharr", "dog_s1.0")}
    for iname, scene in SCENES.items():
        S = Sensor(scene); m = S.margin
        gt = gaussian_gradient_magnitude(scene, 1.0 * S.scale)[m:-m, m:-m]
        hi, lo = np.quantile(gt, 0.92), np.quantile(gt, 0.60)
        pos, neg = gt >= hi, gt <= lo
        from scipy.stats import rankdata
        for lname in LATS:
            lat = S.lattice(lname); clean = S.sample(lname)
            for nz in noise:
                rng = np.random.default_rng(seed + int(nz * 1000))
                noisy = clean + (rng.normal(0, nz, clean.shape) if nz > 0 else 0)
                for gname, fn in grads.items():
                    if gname == "scharr" and lname != "square":
                        continue
                    gx, gy = fn(lat, noisy)
                    mag = S.reconstruct(lname, np.hypot(gx, gy))[m:-m, m:-m]
                    sc = np.concatenate([mag[pos], mag[neg]])
                    y = np.concatenate([np.ones(pos.sum()), np.zeros(neg.sum())])
                    r = rankdata(sc); n1, n0 = y.sum(), (1 - y).sum()
                    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
                    rows.append(dict(image=iname, lattice=lname, op=gname, noise=nz, auc=auc))
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp3c_edges_raw_{RECON_MODE[0]}.csv", index=False)
    # This is strong-edge vs flat-region separability, not conventional edge F1/AUC.
    return df


# ------------------------------------------------------ 3d rotation equivariance
def _rotate(img, angle):
    h, w = img.shape
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def exp_rotation(angles=None):
    angles = angles if angles is not None else (np.arange(15, 180, 15) if not QUICK else [30, 45, 60, 90])
    pipelines = {
        "identity": lambda lat, f: f,
        "gauss_s1.0": lambda lat, f: ops.gaussian_filter(lat, f, 1.0),
        "sobel_mag": lambda lat, f: np.hypot(*ops.gradient_sobel(lat, f)),
        "dog_s1.0_mag": lambda lat, f: np.hypot(*ops.gradient_dog(lat, f, 1.0)),
        "unsharp": lambda lat, f: ops.unsharp(lat, f, 1.0, 1.0),
    }
    E = EVAL
    yy, xx = np.mgrid[0:E, 0:E]
    mask = np.hypot(xx - (E - 1) / 2, yy - (E - 1) / 2) <= 0.42 * E
    rows = []
    for iname, scene in SCENES.items():
        S0 = Sensor(scene)
        base = {(l, p): S0.reconstruct(l, fn(S0.lattice(l), S0.sample(l))) for l in LATS for p, fn in pipelines.items()}
        for th in angles:
            S = Sensor(_rotate(scene, th))
            for l in LATS:
                d = S.sample(l)
                for p, fn in pipelines.items():
                    rec = S.reconstruct(l, fn(S.lattice(l), d))
                    exp = _rotate(base[(l, p)], th)
                    err = np.sqrt(np.mean((rec - exp)[mask] ** 2))
                    rows.append(dict(image=iname, angle=th, lattice=l, op=p, rmse=err,
                                     nrmse_pct=100 * err / (np.std(exp[mask]) + 1e-9)))
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp3d_rotation_raw_{RECON_MODE[0]}.csv", index=False)
    return df


def run():
    out = {}
    for name, fn in [("denoise", exp_denoise), ("sharpen", exp_sharpen), ("edges", exp_edges), ("rotation", exp_rotation)]:
        t = time.perf_counter(); out[name] = fn(); print(name, "done in %.0fs" % (time.perf_counter() - t), flush=True)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    o = run()
    d = o["denoise"]; d = d[d.noise > 0]
    print(d.groupby(["noise", "filter", "lattice"])[["psnr", "ssim", "psnr_native"]].mean().round(3).unstack("lattice").to_string())
    print(o["denoise"][o["denoise"]["filter"] == "none(roundtrip)"].groupby("lattice").psnr.mean())
    sh = o["sharpen"]; print(sh.groupby(["blur", "op", "amount", "lattice"])[["psnr", "ssim"]].mean().round(3).unstack("lattice").to_string())
    print(o["edges"].groupby(["op", "noise", "lattice"]).auc.mean().round(4).unstack("lattice").to_string())
    print(o["rotation"].groupby(["op", "lattice"])[["rmse", "nrmse_pct"]].mean().round(4).unstack("lattice").to_string())

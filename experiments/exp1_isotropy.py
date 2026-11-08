"""Exp 1 - directional (an)isotropy of operators on analytic gratings.

A plane wave sin(2 pi k.x + phi) is evaluated *directly* at the sample positions of
each lattice (no resampling).  For a linear shift-invariant operator the output is
a sinusoid with gain |H(k)|; an isotropic operator has a gain independent of the
direction of k.  Gradient operators additionally have a direction error."""
import numpy as np, pandas as pd
from common import *

N = 96
ANGLES = np.arange(0, 180, 3)
FREQS = [0.05, 0.10, 0.15, 0.20, 0.30]


def run():
    rng = np.random.default_rng(1)
    sq, hx = SquareLattice(N, N), HexLattice.covering(N, N)
    lats = {"square": sq, "hexagonal": hx}
    smooth, grad = smoothing_filters(), gradient_filters()
    rows = []
    m = 12
    # Pair the phase across lattices for each frequency/orientation.
    phase_by = {(fr, th): rng.uniform(0, 2 * np.pi) for fr in FREQS for th in ANGLES}
    for lname, lat in lats.items():
        X, Y = lat.positions()
        for fr in FREQS:
            for th in ANGLES:
                ph = phase_by[(fr, th)]
                t = np.radians(th)
                kx, ky = fr * np.cos(t), fr * np.sin(t)
                arg = 2 * np.pi * (kx * X + ky * Y) + ph
                f = np.sin(arg)
                cr = lambda a: a[m:-m, m:-m]
                for sname, fn in smooth.items():
                    o = fn(lat, f)
                    rows.append(dict(lattice=lname, op=sname, kind="smooth", freq=fr, angle=th,
                                     gain=np.sqrt(np.mean(cr(o) ** 2) / np.mean(cr(f) ** 2)), dir_err=np.nan))
                ex, ey = 2 * np.pi * kx * np.cos(arg), 2 * np.pi * ky * np.cos(arg)
                for gname, fn in grad.items():
                    if gname == "scharr" and lname != "square":
                        continue
                    gx, gy = fn(lat, f)
                    gain = np.sqrt(np.mean(cr(gx) ** 2 + cr(gy) ** 2) / np.mean(cr(ex) ** 2 + cr(ey) ** 2))
                    mask = np.abs(np.cos(arg)) > 0.5
                    mask[:m] = mask[-m:] = False; mask[:, :m] = mask[:, -m:] = False
                    g = np.hypot(gx, gy)[mask] + 1e-12
                    c = np.abs(gx[mask] * np.cos(t) + gy[mask] * np.sin(t)) / g
                    err = np.degrees(np.arccos(np.clip(c, -1, 1))).mean()
                    rows.append(dict(lattice=lname, op=gname, kind="gradient", freq=fr, angle=th,
                                     gain=gain, dir_err=err))
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/exp1_isotropy_raw.csv", index=False)
    g = df.groupby(["kind", "op", "lattice", "freq"])
    s = g.agg(gain_mean=("gain", "mean"), gain_std=("gain", "std"), gain_min=("gain", "min"),
              gain_max=("gain", "max"), dir_err_mean=("dir_err", "mean"), dir_err_max=("dir_err", "max")).reset_index()
    s["gain_cv_pct"] = 100 * s.gain_std / s.gain_mean
    s["anisotropy_pct"] = 100 * (s.gain_max - s.gain_min) / s.gain_mean
    s.to_csv(f"{RESULTS}/exp1_isotropy_summary.csv", index=False)
    return s


if __name__ == "__main__":
    s = run()
    pd.set_option("display.width", 200)
    print(s[s.freq.isin([0.1, 0.2, 0.3])][["kind", "op", "lattice", "freq", "gain_mean", "anisotropy_pct", "dir_err_mean", "dir_err_max"]].round(3).to_string())

"""Exp 6 - computational cost: execution time, memory and arithmetic per sample."""
import tracemalloc
import numpy as np, pandas as pd, cv2
from scipy import ndimage as ndi
from common import *
from hexproc.convert import square_to_hex, hex_to_square, JincInterpolator


def run(sizes=(128, 256, 512)):
    rng = np.random.default_rng(0)
    rows = []
    for n in sizes:
        img = rng.random((n, n))
        sq = SquareLattice(n, n); hx = HexLattice.covering(n, n)
        hdata, _ = square_to_hex(img)
        lats = {"square": (sq, img), "hexagonal": (hx, hdata)}
        ops_ = {
            "gauss_s1.0": lambda lat, f: ops.gaussian_filter(lat, f, 1.0),
            "mean_small": smoothing_filters()["mean_small"],
            "sobel": lambda lat, f: ops.gradient_sobel(lat, f),
            "dog_s1.0": lambda lat, f: ops.gradient_dog(lat, f, 1.0),
            "unsharp": lambda lat, f: ops.unsharp(lat, f, 1.0, 1.0),
            "laplacian_sharpen": lambda lat, f: ops.laplacian_sharpen(lat, f, 0.5),
            "erode_r2": lambda lat, f: ops.erode(lat, f, 2.0),
            "opening_r2": lambda lat, f: ops.opening(lat, f, 2.0),
        }
        for lname, (lat, data) in lats.items():
            for oname, fn in ops_.items():
                fn(lat, data)                                  # warm caches
                t = timeit(lambda: fn(lat, data), 5)
                rows.append(dict(size=n, lattice=lname, task=oname, impl="generic-gather", ms=1e3 * t,
                                 ns_per_sample=1e9 * t / lat.n_samples, n_samples=lat.n_samples))
            off = lat.offsets(3.0)
            rows.append(dict(size=n, lattice=lname, task="taps_gauss_s1.0", impl="-", ms=np.nan, ns_per_sample=np.nan,
                             n_samples=len(off)))
        # optimised library baselines on the square lattice
        t = timeit(lambda: ndi.gaussian_filter(img, 1.0, mode="nearest"), 5)
        rows.append(dict(size=n, lattice="square", task="gauss_s1.0", impl="scipy.ndimage (optimised)", ms=1e3 * t,
                         ns_per_sample=1e9 * t / img.size, n_samples=img.size))
        f32 = img.astype(np.float32)
        t = timeit(lambda: (cv2.Sobel(f32, cv2.CV_32F, 1, 0),
                            cv2.Sobel(f32, cv2.CV_32F, 0, 1)), 5)
        rows.append(dict(size=n, lattice="square", task="sobel", impl="cv2.Sobel (optimised, both axes)", ms=1e3 * t,
                         ns_per_sample=1e9 * t / img.size, n_samples=img.size))
        # conversions
        t = timeit(lambda: square_to_hex(img), 3); rows.append(dict(size=n, lattice="hexagonal", task="square->hex (cubic)", impl="spline", ms=1e3 * t, ns_per_sample=1e9 * t / hx.n_samples, n_samples=hx.n_samples))
        t = timeit(lambda: hex_to_square(hdata, hx, n, n), 3); rows.append(dict(size=n, lattice="hexagonal", task="hex->square (cubic)", impl="spline", ms=1e3 * t, ns_per_sample=1e9 * t / hx.n_samples, n_samples=hx.n_samples))
        if n <= 256:
            Y, X = np.mgrid[0:n, 0:n].astype(float)
            t0 = time.perf_counter(); J = JincInterpolator(hx, X, Y); tb = time.perf_counter() - t0
            t = timeit(lambda: J(hdata), 3)
            rows.append(dict(size=n, lattice="hexagonal", task="hex->square (jinc) apply", impl="jinc", ms=1e3 * t, ns_per_sample=1e9 * t / hx.n_samples, n_samples=hx.n_samples))
            rows.append(dict(size=n, lattice="hexagonal", task="hex->square (jinc) weight setup", impl="jinc", ms=1e3 * tb, ns_per_sample=1e9 * tb / hx.n_samples, n_samples=hx.n_samples))
        # memory
        for lname, (lat, data) in lats.items():
            fn = ops_["gauss_s1.0"]
            tracemalloc.start(); fn(lat, data); cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            rows.append(dict(size=n, lattice=lname, task="peak_mem_MB_gauss", impl="tracemalloc (Python + tracked NumPy; native allocations may be omitted)", ms=np.nan,
                             ns_per_sample=np.nan, n_samples=lat.n_samples, mem_mb=peak / 2 ** 20))
            rows.append(dict(size=n, lattice=lname, task="storage_MB_float64", impl="-", ms=np.nan, ns_per_sample=np.nan,
                             n_samples=lat.n_samples, mem_mb=data.nbytes / 2 ** 20))
    df = pd.DataFrame(rows); df.to_csv(f"{RESULTS}/exp6_cost.csv", index=False)
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = run()
    d = df[df["size"] == 256]
    print(d.round(3).to_string())

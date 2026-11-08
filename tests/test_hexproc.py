"""Unit tests (pytest).  Run:  pytest -q tests"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hexproc import SquareLattice, HexLattice, ops, D_EQUAL_DENSITY
from hexproc.convert import square_to_hex, hex_to_square, JincInterpolator
from hexproc import synth, metrics


def test_hex_six_equidistant_neighbours():
    h = HexLattice(30, 30)
    off = h.ring1()
    assert len(off) == 6
    assert np.allclose(off.dist, D_EQUAL_DENSITY)
    # offsets realised through the odd-r storage layout agree with physical positions
    X, Y = h.positions()
    for a, b, ox, oy in zip(off.a, off.b, off.x, off.y):
        Xn, Yn = h.shifted(X, int(a), int(b)), h.shifted(Y, int(a), int(b))
        inner = (slice(3, -3), slice(3, -3))
        assert np.allclose((Xn - X)[inner], ox) and np.allclose((Yn - Y)[inner], oy)


def test_square_neighbours_not_equidistant():
    s = SquareLattice(10, 10)
    d = np.sort(s.offsets(1.5, include_center=False).dist)
    assert np.allclose(d[:4], 1.0) and np.allclose(d[4:], np.sqrt(2))


def test_equal_density():
    for n in (64, 128, 256):
        assert abs(HexLattice.covering(n, n).n_samples / n ** 2 - 1) < 0.015
    h = HexLattice(5, 5)
    assert np.isclose(h.cell_area, 1.0)


def test_linear_exactness_of_gradients_and_laplacian():
    for lat in (SquareLattice(40, 40), HexLattice.covering(40, 40)):
        X, Y = lat.positions()
        m = lat.edge_margin(4)
        f = 3 * X - 2 * Y + 5
        for fn in (ops.gradient_central, ops.gradient_sobel, lambda l, f: ops.gradient_dog(l, f, 1.0)):
            gx, gy = fn(lat, f)
            assert np.allclose(gx[m:-m, m:-m], 3) and np.allclose(gy[m:-m, m:-m], -2)
        L = ops.laplacian(lat, X ** 2 + Y ** 2)
        assert np.allclose(L[m:-m, m:-m], 4)


def test_hex_gaussian_ring_symmetry():
    h = HexLattice(30, 30)
    off = h.offsets(3.0)
    w = ops.gaussian_weights(off, 1.0)
    ring = np.isclose(off.dist, D_EQUAL_DENSITY)
    assert ring.sum() == 6 and np.allclose(w[ring], w[ring][0])
    assert np.isclose(w.sum(), 1.0)


def test_roundtrip_of_smooth_image():
    ref = np.fromfunction(lambda i, j: np.sin(i / 9) + np.cos(j / 7), (100, 100))
    d, lat = square_to_hex(ref)
    rt = hex_to_square(d, lat, 100, 100)
    assert np.abs(rt - ref)[6:-6, 6:-6].max() < 1e-3


def test_jinc_interpolator_reconstructs_both_lattices():
    N = 64
    Ye, Xe = np.mgrid[10:N - 10:0.5, 10:N - 10:0.5]
    f = lambda X, Y: np.sin(2 * np.pi * 0.15 * (0.6 * X + 0.8 * Y) + 0.3)
    for lat in (SquareLattice(N, N), HexLattice.covering(N, N)):
        X, Y = lat.positions()
        rec = JincInterpolator(lat, Xe, Ye)(f(X, Y))
        assert np.sqrt(np.mean((rec - f(Xe, Ye)) ** 2)) < 0.03


def test_morphology_duality_and_idempotence():
    rng = np.random.default_rng(0)
    for lat in (SquareLattice(50, 50), HexLattice.covering(50, 50)):
        img = (rng.random(lat.shape) > 0.5).astype(float)
        e = ops.erode(lat, img, 1.5); d = ops.dilate(lat, 1 - img, 1.5)
        assert np.allclose(e, 1 - d)                       # erosion = complement of dilation of complement
        o = ops.opening(lat, img, 1.5)
        assert np.allclose(ops.opening(lat, o, 1.5), o)    # opening is idempotent


def test_edge_scores_perfect_detector():
    lat = SquareLattice(64, 64); X, Y = lat.positions()
    sd = synth.sd_disk(X, Y, 32, 32, 15)
    auc, f1 = metrics.edge_scores(np.exp(-np.abs(sd)), sd)
    assert auc > 0.999 and f1 > 0.9

"""Square <-> hexagonal resampling and radially symmetric jinc reconstruction.

Square -> hex:
    Evaluate the square image at the physical hexagonal sample positions.

Hex -> square:
    Treat the hexagonal lattice as a linear image in axial coordinates and
    evaluate a cubic spline on that array.

Jinc reconstruction:
    Select every lattice sample inside the same physical-radius disk around
    each query point.  Candidate offsets are generated from a conservative
    bound around the nearest lattice sample, then each candidate is filtered
    by its *actual physical distance to the query*.  This avoids the old
    fixed rectangular axial window, whose truncation was asymmetric between
    square and hexagonal lattices.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .lattice import HexLattice, SQRT3_2


def square_to_hex(img: np.ndarray, density: float = 1.0, order: int = 3):
    """Resample a square image to a hexagonal lattice.

    Returns ``(data, HexLattice)``.
    """
    H, W = img.shape
    lat = HexLattice.covering(H, W, density)
    X, Y = lat.positions()
    data = map_coordinates(img.astype(float), [Y, X], order=order, mode="nearest")
    return data, lat


def hex_axial_array(data: np.ndarray, lat: HexLattice):
    """Fill the axial parallelogram from odd-r offset-layout data.

    Cells outside the stored set are edge-replicated.  Returns ``(A, qoff)``.
    """
    R, C = lat.shape
    qoff = (R + 1) // 2 + 1
    Q = qoff + C + 3
    r = np.arange(R)[:, None]
    q = np.arange(Q)[None, :] - qoff
    c = np.clip(q + r // 2, 0, C - 1)
    return data[np.broadcast_to(r, (R, Q)), c], qoff


def hex_to_square(data: np.ndarray, lat: HexLattice, height: int, width: int,
                  order: int = 3):
    """Reconstruct a ``height`` x ``width`` square-pixel image from hex samples."""
    A, qoff = hex_axial_array(data, lat)
    d = lat.spacing
    Y, X = np.mgrid[0:height, 0:width].astype(float)
    r_f = (Y - lat.origin[1]) / (d * SQRT3_2)
    q_f = (X - lat.origin[0]) / d - r_f / 2.0
    return map_coordinates(A, [r_f, q_f + qoff], order=order, mode="nearest")


def roundtrip(img: np.ndarray, density: float = 1.0, order: int = 3):
    data, lat = square_to_hex(img, density, order)
    return hex_to_square(data, lat, *img.shape, order=order)


# ---- reconstruction at arbitrary points (sensor-model protocol) ----
def hex_to_points(data: np.ndarray, lat: HexLattice, X: np.ndarray, Y: np.ndarray,
                  order: int = 3):
    """Cubic-spline reconstruction of hex samples at physical points ``(X,Y)``."""
    A, qoff = hex_axial_array(data, lat)
    d = lat.spacing
    r_f = (Y - lat.origin[1]) / (d * SQRT3_2)
    q_f = (X - lat.origin[0]) / d - r_f / 2.0
    return map_coordinates(A, [r_f, q_f + qoff], order=order, mode="nearest")


def square_to_points(data: np.ndarray, X: np.ndarray, Y: np.ndarray, order: int = 3):
    """Cubic-spline reconstruction of square samples at physical points ``(X,Y)``."""
    return map_coordinates(data.astype(float), [Y, X], order=order, mode="nearest")


def _nearest_hex_axial(qf: np.ndarray, rf: np.ndarray):
    """Round fractional axial coordinates to the nearest hexagonal sample.

    This is the standard cube-coordinate rounding procedure.  Its maximum
    physical residual is the hexagonal Voronoi-cell circumradius d/sqrt(3).
    """
    q_round = np.rint(qf).astype(np.int64)
    r_round = np.rint(rf).astype(np.int64)
    s_round = np.rint(-qf - rf).astype(np.int64)

    q_err = np.abs(q_round - qf)
    r_err = np.abs(r_round - rf)
    s_err = np.abs(s_round + qf + rf)

    fix_q = (q_err > r_err) & (q_err > s_err)
    fix_r = (~fix_q) & (r_err > s_err)
    q_round = np.where(fix_q, -r_round - s_round, q_round)
    r_round = np.where(fix_r, -q_round - s_round, r_round)
    return q_round, r_round


class JincInterpolator:
    """Reconstruct lattice samples using a radially symmetric windowed-jinc kernel.

    The kernel is evaluated as a function of physical distance for both
    lattices:

        h(r) = a * fc * J1(2*pi*fc*r) / r * sinc(r/R)
        fc = 1/sqrt(pi*a)

    where ``a`` is the lattice-cell area and ``R`` is the common physical
    support radius.  For each query point, only samples satisfying ``r < R``
    contribute.  The candidate list is deliberately generated with a slightly
    larger geometric bound, then clipped using the exact point-to-sample
    distances.  Thus the support is a disk, not a square/axial rectangle.

    ``half`` remains in the signature for compatibility with older calls; it
    is ignored.  Use ``radius`` to control the physical support radius.
    Weights are precomputed for the supplied query points and normalised to
    sum to one.
    """

    def __init__(self, lat, X, Y, half: int = 5, radius: float = 5.5):
        from scipy.special import j1

        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if X.shape != Y.shape:
            raise ValueError(f"X and Y must have the same shape; got {X.shape} and {Y.shape}")
        if radius <= 0 or not np.isfinite(radius):
            raise ValueError("radius must be a positive finite physical distance")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
            raise ValueError("query coordinates X and Y must be finite")

        self.shape = X.shape
        self.data_size = int(np.prod(lat.shape))
        x_flat = X.ravel()
        y_flat = Y.ravel()
        R_, C_ = lat.shape
        a = float(lat.cell_area)
        fc = 1.0 / np.sqrt(np.pi * a)

        if lat.name == "hexagonal":
            d = float(lat.spacing)
            r_f = (y_flat - lat.origin[1]) / (d * SQRT3_2)
            q_f = (x_flat - lat.origin[0]) / d - r_f / 2.0
            q0, r0 = _nearest_hex_axial(q_f, r_f)

            # The nearest hex sample is at most d/sqrt(3) from the query.
            # Therefore every sample within radius must lie within this
            # expanded disk around the rounded axial origin.
            candidate_bound = radius + d / np.sqrt(3.0)
            dr_max = int(np.ceil(candidate_bound / (d * SQRT3_2)))
            dq_max = int(np.ceil(candidate_bound / d + dr_max / 2.0))
            dr_grid, dq_grid = np.mgrid[-dr_max:dr_max + 1,
                                        -dq_max:dq_max + 1]
            dq_all = dq_grid.ravel()
            dr_all = dr_grid.ravel()
            dx_all = d * (dq_all + dr_all / 2.0)
            dy_all = d * SQRT3_2 * dr_all
            candidate_keep = np.hypot(dx_all, dy_all) <= candidate_bound + 1e-10
            dq = dq_all[candidate_keep]
            dr = dr_all[candidate_keep]

            # Each candidate is measured from the actual query, not from the
            # rounded axial origin.  The final dist < radius mask is the true
            # circular support for every query.
            b = r0[None, :] + dr[:, None]
            aa = q0[None, :] + dq[:, None]
            sx = lat.origin[0] + d * (aa + b / 2.0)
            sy = lat.origin[1] + d * SQRT3_2 * b
            rr = np.clip(b, 0, R_ - 1)
            cc = np.clip(aa + rr // 2, 0, C_ - 1)
        elif lat.name == "square":
            # The nearest square sample is at most sqrt(2)/2 away.
            candidate_bound = radius + np.sqrt(2.0) / 2.0
            k = int(np.ceil(candidate_bound))
            dy_grid, dx_grid = np.mgrid[-k:k + 1, -k:k + 1]
            dx_all = dx_grid.ravel()
            dy_all = dy_grid.ravel()
            candidate_keep = np.hypot(dx_all, dy_all) <= candidate_bound + 1e-10
            dx = dx_all[candidate_keep]
            dy = dy_all[candidate_keep]

            x0 = np.rint(x_flat).astype(np.int64)
            y0 = np.rint(y_flat).astype(np.int64)
            xx = x0[None, :] + dx[:, None]
            yy = y0[None, :] + dy[:, None]
            sx = xx.astype(np.float64)
            sy = yy.astype(np.float64)
            rr = np.clip(yy, 0, R_ - 1)
            cc = np.clip(xx, 0, C_ - 1)
        else:
            raise ValueError(f"Unsupported lattice type/name: {getattr(lat, 'name', None)!r}")

        dist = np.hypot(sx - x_flat[None, :], sy - y_flat[None, :])
        inside = dist < radius

        # Evaluate the jinc kernel safely at r=0 using its analytic limit.
        kernel = np.empty_like(dist, dtype=np.float64)
        zero = dist <= 1e-12
        kernel[zero] = a * np.pi * fc ** 2
        nonzero = ~zero
        kernel[nonzero] = (
            a * fc * j1(2.0 * np.pi * fc * dist[nonzero]) / dist[nonzero]
        )
        kernel *= np.sinc(dist / radius)
        kernel *= inside

        sums = kernel.sum(axis=0)
        bad = np.abs(sums) < 1e-10
        good = ~bad
        if np.any(good):
            kernel[:, good] /= sums[good]
        if np.any(bad):
            # Degenerate/small custom radii can leave a query with no usable
            # kernel sum.  Fall back to its nearest candidate sample rather
            # than returning NaNs or a zero-valued reconstruction.
            nearest = np.argmin(dist[:, bad], axis=0)
            kernel[:, bad] = 0.0
            kernel[nearest, np.flatnonzero(bad)] = 1.0

        self.idx = (rr * C_ + cc).astype(np.int32)
        self.w = kernel.astype(np.float32)

    def __call__(self, data):
        flat = np.asarray(data).ravel()
        if flat.size != self.data_size:
            raise ValueError(
                f"data must contain {self.data_size} lattice samples; got {flat.size}"
            )
        out = np.zeros(self.idx.shape[1], dtype=np.float64)
        for k in range(self.idx.shape[0]):
            out += self.w[k] * flat[self.idx[k]]
        return out.reshape(self.shape)

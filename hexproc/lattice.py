"""Sampling lattices: square and hexagonal.

Both lattices are stored as ordinary 2-D NumPy arrays ``data[row, col]`` together
with a *lattice object* that knows the physical position of every sample and the
position of its neighbours.  All lengths are expressed in "pixel pitch" units of
the reference square grid, so that the two lattices can be compared at equal
sampling density.

Hexagonal layout ("odd-r" offset layout)
----------------------------------------
Sample (r, c) sits at the physical position::

    x = x0 + d * (c + 0.5 * (r & 1))
    y = y0 + d * (sqrt(3)/2) * r

Every sample has six neighbours at distance ``d``.  Neighbours are addressed in
*axial* offsets (dq, dr) which are independent of row parity::

    physical offset = d * (dq + dr/2 ,  dr*sqrt(3)/2)
    column of neighbour (offset layout) = c + dq + (r+dr)//2 - r//2

The six first-ring neighbours are (+1,0) (-1,0) (0,+1) (0,-1) (+1,-1) (-1,+1).

Equal density: a hexagonal cell has area (sqrt(3)/2) d^2.  Setting this to the
square-pixel area (1) gives d = sqrt(2/sqrt(3)) ~= 1.0746.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

SQRT3_2 = np.sqrt(3.0) / 2.0
D_EQUAL_DENSITY = np.sqrt(2.0 / np.sqrt(3.0))          # ~1.0746

# first-ring neighbours in axial coordinates
HEX_RING1 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]


@dataclass
class Offsets:
    """A set of lattice offsets (relative to a sample)."""
    a: np.ndarray      # dx (square) or dq (hex), int
    b: np.ndarray      # dy (square) or dr (hex), int
    x: np.ndarray      # physical x offset
    y: np.ndarray      # physical y offset

    @property
    def dist(self):
        return np.hypot(self.x, self.y)

    def __len__(self):
        return len(self.a)


class SquareLattice:
    name = "square"
    spacing = 1.0
    origin = (0.0, 0.0)

    def __init__(self, rows: int, cols: int):
        self.shape = (rows, cols)

    # --- geometry ---------------------------------------------------------
    @property
    def n_samples(self):
        return self.shape[0] * self.shape[1]

    @property
    def cell_area(self):
        return 1.0

    def positions(self):
        R, C = self.shape
        Y, X = np.mgrid[0:R, 0:C]
        return X.astype(float), Y.astype(float)

    def offsets(self, rho: float, include_center: bool = True) -> Offsets:
        k = int(np.ceil(rho))
        dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
        dx, dy = dx.ravel(), dy.ravel()
        keep = np.hypot(dx, dy) <= rho + 1e-9
        if not include_center:
            keep &= ~((dx == 0) & (dy == 0))
        dx, dy = dx[keep], dy[keep]
        return Offsets(dx, dy, dx.astype(float), dy.astype(float))

    # --- data access ------------------------------------------------------
    def shifted(self, data: np.ndarray, a: int, b: int) -> np.ndarray:
        """value at (x+a, y+b) for every sample (edge replicated)."""
        R, C = data.shape
        r = np.clip(np.arange(R) + b, 0, R - 1)
        c = np.clip(np.arange(C) + a, 0, C - 1)
        return data[np.ix_(r, c)]

    def edge_margin(self, rho: float) -> int:
        return int(np.ceil(rho)) + 1


class HexLattice:
    name = "hexagonal"

    def __init__(self, rows: int, cols: int, d: float = D_EQUAL_DENSITY,
                 origin=(0.0, 0.0)):
        self.shape = (rows, cols)
        self.spacing = float(d)
        self.origin = (float(origin[0]), float(origin[1]))
        r = np.arange(rows)[:, None]
        self._r = np.broadcast_to(r, (rows, cols))
        self._c = np.broadcast_to(np.arange(cols)[None, :], (rows, cols))
        self._cache: dict = {}

    @classmethod
    def covering(cls, height: int, width: int, density: float = 1.0):
        """Hex lattice covering the footprint of a ``height`` x ``width`` square
        image with ``density`` times as many samples per unit area (density=1 ->
        (almost) exactly H*W samples).  The lattice is centred on the image."""
        d = D_EQUAL_DENSITY / np.sqrt(density)
        dy = d * SQRT3_2
        rows = int(round(height / dy))
        cols = int(round(width / d))
        x0 = (width - 1) / 2.0 - ((cols - 1) * d + d / 2.0) / 2.0
        y0 = (height - 1) / 2.0 - (rows - 1) * dy / 2.0
        return cls(rows, cols, d, origin=(x0, y0))
    # --- geometry ---------------------------------------------------------
    @property
    def n_samples(self):
        return self.shape[0] * self.shape[1]

    @property
    def cell_area(self):
        return SQRT3_2 * self.spacing ** 2

    def positions(self):
        d = self.spacing
        X = d * (self._c + 0.5 * (self._r & 1)) + self.origin[0]
        Y = d * SQRT3_2 * self._r + self.origin[1]
        return X.astype(float), Y.astype(float)

    def offsets(self, rho: float, include_center: bool = True) -> Offsets:
        d = self.spacing
        k = int(np.ceil(rho / (d * SQRT3_2))) + 2
        dr, dq = np.mgrid[-k:k + 1, -2 * k:2 * k + 1]
        dq, dr = dq.ravel(), dr.ravel()
        x = d * (dq + dr / 2.0)
        y = d * SQRT3_2 * dr
        keep = np.hypot(x, y) <= rho + 1e-9
        if not include_center:
            keep &= ~((dq == 0) & (dr == 0))
        return Offsets(dq[keep], dr[keep], x[keep], y[keep])

    def ring1(self) -> Offsets:
        dq = np.array([p[0] for p in HEX_RING1]); dr = np.array([p[1] for p in HEX_RING1])
        d = self.spacing
        return Offsets(dq, dr, d * (dq + dr / 2.0), d * SQRT3_2 * dr)

    # --- data access ------------------------------------------------------
    def shifted(self, data: np.ndarray, a: int, b: int) -> np.ndarray:
        """value of the neighbour with axial offset (dq=a, dr=b) of every sample."""
        key = (a, b)
        idx = self._cache.get(key)
        if idx is None:
            R, C = self.shape
            rn = np.clip(self._r + b, 0, R - 1)
            cn = np.clip(self._c + a + rn // 2 - self._r // 2, 0, C - 1)
            idx = (rn, cn)
            if len(self._cache) < 512:
                self._cache[key] = idx
        return data[idx]

    def edge_margin(self, rho: float) -> int:
        return int(np.ceil(rho / (self.spacing * SQRT3_2))) + 1

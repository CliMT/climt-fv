"""Uniform Cartesian grid (spec §5.9)."""

import math

import numpy as np

from climt_fv._xp import namespace
from climt_fv.reconstruct import HALO
from climt_fv.stencil import OpenCells, open_cells_from_closed


class CartesianGrid:
    """Uniform grid on the trailing ``len(shape)`` dimensions of an array.

    ``shape``, ``spacing`` and ``periodic`` describe those dimensions in order.
    """

    def __init__(self, shape, spacing, periodic):
        self.shape = tuple(int(n) for n in shape)
        self.spacing = tuple(float(d) for d in spacing)
        self.periodic = tuple(bool(p) for p in periodic)
        if not (len(self.shape) == len(self.spacing) == len(self.periodic)):
            raise ValueError("shape, spacing and periodic must have equal length")
        self.cell_measure = math.prod(self.spacing)

    def _index(self, axis) -> int:
        nd = len(self.shape)
        if not isinstance(axis, int) or not -nd <= axis <= -1:
            raise ValueError(f"axis must be a negative int in [-{nd}, -1], got {axis!r}")
        return nd + axis

    def is_periodic(self, axis) -> bool:
        return self.periodic[self._index(axis)]

    def face_shape(self, axis) -> tuple:
        i = self._index(axis)
        shape = list(self.shape)
        if not self.periodic[i]:
            shape[i] += 1
        return tuple(shape)

    def pad(self, q, axis):
        self._index(axis)
        xp = namespace(q)
        widths = [(0, 0)] * q.ndim
        widths[q.ndim + axis] = (HALO, HALO)
        mode = "wrap" if self.is_periodic(axis) else "edge"
        return xp.pad(q, widths, mode=mode)

    def open_cells(self, axis) -> OpenCells:
        i = self._index(axis)
        n = self.shape[i]
        if self.periodic[i]:
            closed = np.zeros(n, bool)
        else:
            closed = np.zeros(n + 1, bool)
            closed[[0, -1]] = True
        return open_cells_from_closed(closed, periodic=self.periodic[i])

    def courant(self, velocity, dt, axis):
        i = self._index(axis)
        xp = namespace(velocity, dt)
        fshape = self.face_shape(axis)
        c = xp.asarray(velocity) * (dt / self.spacing[i])
        # Leading batch dimensions of ``velocity`` are kept.
        c = xp.broadcast_to(c, np.broadcast_shapes(c.shape, fshape))
        if self.periodic[i]:
            return c
        wall = np.zeros(fshape[i], bool)
        wall[[0, -1]] = True
        wall = wall.reshape((-1,) + (1,) * (len(fshape) - 1 - i))
        return xp.where(wall, 0.0, c)

    def mass_from_dp(self, dp):
        return dp * self.cell_measure

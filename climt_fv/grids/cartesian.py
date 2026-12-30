"""Uniform Cartesian grid (spec §5.9)."""

import math

import numpy as np

from climt_fv._xp import namespace
from climt_fv.grids._departure import midpoint_courant
from climt_fv.reconstruct import HALO, pad_extrapolated
from climt_fv.stencil import OpenCells, check_wet, open_cells_from_closed, open_faces


class CartesianGrid:
    """Uniform grid on the trailing ``len(shape)`` dimensions of an array.

    ``shape``, ``spacing`` and ``periodic`` describe those dimensions in order.

    ``wet``, an array of ``shape``, is True (or 1) for wet cells and False (or 0) for land. A face beside land is
    closed, as a wall is: the stencils of the transport operators stop there, and ``courant`` is 0. Mass fluxes
    through closed faces are the caller's to set to 0 (``cgrid.close_faces``). What a field holds on land does not
    matter, but it must be finite; a mass may be 0 there.
    The mask is copied, and never traced by JAX. Without it all cells are wet.
    """

    def __init__(self, shape, spacing, periodic, wet=None):
        self.shape = tuple(int(n) for n in shape)
        self.spacing = tuple(float(d) for d in spacing)
        self.periodic = tuple(bool(p) for p in periodic)
        if not (len(self.shape) == len(self.spacing) == len(self.periodic)):
            raise ValueError("shape, spacing and periodic must have equal length")
        self.cell_measure = math.prod(self.spacing)
        self.wet = None if wet is None else check_wet(wet)
        if self.wet is not None and self.wet.shape != self.shape:
            raise ValueError(f"the mask of wet cells has the shape {self.wet.shape}, and the grid {self.shape}")
        self._beside_coasts = {}  # what open_cells found, by axis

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

    def pad(self, q, axis, *, extrapolate=False):
        if extrapolate and not self.is_periodic(axis):
            return pad_extrapolated(q, axis=axis)
        self._index(axis)
        xp = namespace(q)
        widths = [(0, 0)] * q.ndim
        widths[q.ndim + axis] = (HALO, HALO)
        mode = "wrap" if self.is_periodic(axis) else "edge"
        return xp.pad(q, widths, mode=mode)

    def open_cells(self, axis) -> OpenCells:
        i = self._index(axis)
        if self.wet is not None:
            if axis not in self._beside_coasts:
                is_open = np.moveaxis(open_faces(self.wet, axis, periodic=self.periodic[i]), axis, -1)
                self._beside_coasts[axis] = open_cells_from_closed(~is_open, periodic=self.periodic[i])
            return self._beside_coasts[axis]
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
        w = xp.asarray(velocity) / self.spacing[i]  # cells per unit time
        # Leading batch dimensions of ``velocity`` are kept.
        w = xp.broadcast_to(w, np.broadcast_shapes(w.shape, fshape))
        if self.wet is not None:  # a face without wind is its own departure point, so its number is exactly 0
            w = xp.where(open_faces(self.wet, axis, periodic=self.periodic[i]), w, 0.0)
        return midpoint_courant(w, dt, axis=axis, periodic=self.periodic[i])

    def mass_from_dp(self, dp):
        return dp * self.cell_measure

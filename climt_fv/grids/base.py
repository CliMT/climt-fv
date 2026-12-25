"""The ``Grid`` protocol (spec §5.9).

Axes are negative ints counted from the last dimension. Face k along an axis
lies between cells k-1 and k: a bounded axis has n+1 faces (faces 0 and n are
walls), a periodic axis has n faces.
"""

from typing import Protocol

from climt_fv.stencil import OpenCells


class Grid(Protocol):
    shape: tuple
    """Number of cells along each axis of the grid, without axes of tracers."""
    cell_measure: object
    """Length (1-D), area (2-D) or volume (3-D); broadcasts to cell arrays."""

    def pad(self, q, axis: int, *, extrapolate: bool = False):
        """``q`` with ``HALO`` ghost cells added on both sides of ``axis``.

        Beyond a wall they repeat the last cell or, with ``extrapolate``, lie
        on the straight line through the last two. A grid raises ValueError
        for ``extrapolate`` on an axis that ends in something else, as a
        pole."""

    def open_cells(self, axis: int) -> OpenCells:
        """Open-cell counts along ``axis``."""

    def is_periodic(self, axis: int) -> bool:
        """True if ``axis`` is periodic."""

    def courant(self, velocity, dt, axis: int):
        """Courant number on faces, in index direction and units of the
        upwind cell, from face-normal ``velocity``; exactly 0 at walls.

        It is the area swept between the face and its departure point under
        the wind along ``axis``, over the upwind cell's area, with the
        departure point from the midpoint rule (spec §5.6.2). It is second
        order in time when ``velocity`` is the time-centred wind, and not
        linear in ``dt`` unless the wind is uniform along the axis.

        The sign of ``velocity`` is grid-specific. ``CartesianGrid``: positive
        toward increasing index on every axis. ``LatLonGrid``: on axis −1
        (``courant_x``) the eastward u, which is increasing index; on axis −2
        (``courant_y``) the physical northward v, flipped to index direction
        when the rows run north-first (``north_first``)."""

    def mass_from_dp(self, dp):
        """Mass per cell, ``dp * cell_measure``."""

"""The ``Grid`` protocol (spec §5.9).

Axes are negative ints counted from the last dimension. Face k along an axis
lies between cells k-1 and k: a bounded axis has n+1 faces (faces 0 and n are
walls), a periodic axis has n faces.
"""

from typing import Protocol

from climt_fv.stencil import OpenCells


class Grid(Protocol):
    cell_measure: object
    """Length (1-D), area (2-D) or volume (3-D); broadcasts to cell arrays."""

    def pad(self, q, axis: int):
        """``q`` with ``HALO`` ghost cells added on both sides of ``axis``."""

    def open_cells(self, axis: int) -> OpenCells:
        """Open-cell counts along ``axis``."""

    def is_periodic(self, axis: int) -> bool:
        """True if ``axis`` is periodic."""

    def courant(self, velocity, dt, axis: int):
        """Courant number on faces, in index direction and units of the
        upwind cell, from face-normal ``velocity``; exactly 0 at walls.

        The sign of ``velocity`` is grid-specific. ``CartesianGrid``: positive
        toward increasing index on every axis. ``LatLonGrid``: on axis −1
        (``courant_x``) the eastward u, which is increasing index; on axis −2
        (``courant_y``) the physical northward v, flipped to index direction
        when the rows run north-first (``north_first``)."""

    def mass_from_dp(self, dp):
        """Mass per cell, ``dp * cell_measure``."""

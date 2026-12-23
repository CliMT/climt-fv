"""Polar Fourier filter for lat-lon grids (models layer)."""

import functools

import numpy as np

from climt_fv._xp import namespace

_POLE_TOL = 1e-12


# A bounded cache: simpler than weak references, and keeps at most 8 grids alive.
# Grids hash by identity, so there is one entry per grid object.
@functools.lru_cache(maxsize=8)
def _response(grid, lat_cut, nrow):
    """Read-only NumPy arrays for one configuration: the rows left alone, the
    filtered rows, the order that restores the rows after concatenating the
    two, and σ_m of the filtered rows, shape (filtered rows, nlon//2 + 1)."""
    lat = grid.lat if nrow == grid.nlat else grid.lat_edges
    pole = np.abs(np.abs(lat) - np.pi / 2) <= _POLE_TOL
    # A pole row is at π/2 whichever way its latitude rounds.
    filtered = np.where(pole, np.pi / 2, np.abs(lat)) > lat_cut
    keep, rows = np.flatnonzero(~filtered), np.flatnonzero(filtered)
    restore = np.argsort(np.concatenate([keep, rows]))

    s = np.abs(np.sin(np.arange(1, grid.nlon // 2 + 1) * np.pi / grid.nlon))  # |sin(mΔλ/2)|
    sigma = np.ones((rows.size, grid.nlon // 2 + 1))
    sigma[:, 1:] = np.minimum(1.0, np.cos(lat[rows])[:, None] / (np.cos(lat_cut) * s))
    sigma[pole[rows], 1:] = 0.0
    for a in (keep, rows, restore, sigma):
        a.flags.writeable = False
    return keep, rows, restore, sigma


def polar_filter(q, grid, *, lat_cut=np.deg2rad(45.0)):
    """Damp short zonal waves in the rows poleward of ``lat_cut``.

    ``q`` has shape (..., nrow, nlon). With nrow = nlat its rows are at
    ``grid.lat``; with nrow = nlat + 1 (v on a C-grid) they are at
    ``grid.lat_edges``. In each row with |φ| > ``lat_cut``, zonal wavenumber m
    is multiplied by

        σ_m(φ) = min(1, cos φ / (cos φ_c · |sin(mΔλ/2)|)),   σ_0 = 1,

    with φ_c = ``lat_cut``, and σ_m = 0 for m > 0 on a row at a pole. Other
    rows are returned bit for bit.

    The zonal centred gradient has eigenvalues 2|sin(mΔλ/2)| / (a cos φ Δλ).
    The filter caps them at their largest value at φ_c, so that explicit zonal
    wave speeds in every row are limited as at φ_c.

    Each row's mean is conserved, and so the row's mass when the filter is
    applied to a mass tendency. Energy is not conserved: the filter only
    removes variance.

    ``lat_cut`` (radians, in (0, π/2]) is an algorithmic parameter of the
    caller's configuration, static under ``jit``. The default is a starting
    value, not a tuned one.
    """
    lat_cut = float(lat_cut)
    if not 0.0 < lat_cut <= np.pi / 2:
        raise ValueError(f"lat_cut must lie in (0, π/2], got {lat_cut!r}")
    xp = namespace(q)
    q = xp.asarray(q)
    if q.ndim < 2:
        raise ValueError(f"q must have shape (..., nrow, nlon), got {q.shape}")
    nrow, nlon = q.shape[-2:]
    if nrow not in (grid.nlat, grid.nlat + 1):
        raise ValueError(f"q has {nrow} rows; the grid needs nlat = {grid.nlat} or nlat + 1")
    if nlon != grid.nlon:
        raise ValueError(f"q has {nlon} points in a row but nlon={grid.nlon}")

    keep, rows, restore, sigma = _response(grid, lat_cut, nrow)
    if rows.size == 0:
        return xp.array(q)  # a copy, as in every other case
    damped = xp.fft.irfft(xp.fft.rfft(q[..., rows, :], axis=-1) * sigma, n=nlon, axis=-1)
    return xp.concatenate([q[..., keep, :], damped], axis=-2)[..., restore, :]

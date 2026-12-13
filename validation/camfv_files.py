"""Readers for the CAM-FV files vendored from the Lauritzen et al. (2014) supplement.

Lauritzen, P. H., et al., 2014: A standard test case suite for two-dimensional
linear transport on the sphere: results from a collection of state-of-the-art
schemes. GMD 7, 105-145 (supplement ``gmd-7-105-2014-supplement.zip``). The
layouts below were established from the files themselves; the evidence is in
``tests/validation/test_mixing.py``.
"""

from pathlib import Path

import numpy as np

from validation.reference import REFERENCE_DIR

LZ_DIR = REFERENCE_DIR / "lauritzen2014"
ALL_TXT = LZ_DIR / "histogram" / "all.txt"
MIX_SIG_DIGITS = 6  # the scatter files are printed with C/gnuplot "%g": 6 significant digits


def mix_grid(npoints):
    """(lat, lon, area) of CAM-FV's regular latitude-longitude grid, flattened in the
    point order of the scatter files ``scatter/data/mix-CAM-FV-*.dat``.

    The grid has Δλ = Δθ, nlat rows from pole to pole inclusive and nlon = 2(nlat − 1)
    columns, so npoints = 2(nlat − 1)·nlat (29040 at 1.5°, 115680 at 0.75°). The
    files list latitude fastest, south pole first, in blocks of nlat, one block per
    longitude, from λ = 0 eastward. (Not longitude fastest: read that way, χ at
    t = T/2 does not match the exact cosine bells, and ℓ_r comes out 10-17% above the
    published values.) Rows are cells bounded at the midpoints between latitudes;
    the pole rows are half cells (polar caps of width Δθ/2). Area is the exact
    spherical area, normalised to sum to 1. Latitude and longitude in degrees.
    """
    nlat = int(round((1 + np.sqrt(1 + 2 * npoints)) / 2))
    nlon = 2 * (nlat - 1)
    if nlon * nlat != npoints:
        raise ValueError(f"{npoints} points is not a 2(n−1)·n pole-to-pole grid")
    lat = np.linspace(-90.0, 90.0, nlat)
    lon = np.arange(nlon) * (360.0 / nlon)
    dth = np.pi / (nlat - 1)
    edges = np.concatenate([[-np.pi / 2], -np.pi / 2 + dth * (np.arange(1, nlat) - 0.5), [np.pi / 2]])
    row_area = np.diff(np.sin(edges)) / (2.0 * nlon)  # Σ over the sphere = 1
    return np.tile(lat, nlon), np.repeat(lon, nlat), np.tile(row_area, nlon)


def read_mix_file(path):
    """(χ, ξ, area) from a CAM-FV scatter file: two whitespace-separated columns,
    χ (cosine bells, LSPT2012 eq. 11) then ξ (correlated cosine bells, eq. 13), one
    line per grid point at t = T/2, in the order of :func:`mix_grid`. Blank lines
    are ignored (the CFL0.2 files end with one). float64, flat."""
    data = np.loadtxt(Path(path), dtype=np.float64, ndmin=2)
    if data.shape[1] != 2:
        raise ValueError(f"{path}: expected 2 columns, got {data.shape[1]}")
    _, _, area = mix_grid(data.shape[0])
    return data[:, 0].copy(), data[:, 1].copy(), area


def mix_halfwidth(x, sig=MIX_SIG_DIGITS):
    """Half a unit in the last printed digit of values printed with ``sig``
    significant digits (the scatter files' "%g"): 0.5·10^(e − sig + 1), e the
    decimal exponent. Zero for zero."""
    x = np.asarray(x, dtype=np.float64)
    flat = x.ravel()
    e = np.array([int(f"{v:.{sig - 1}e}".split("e")[1]) if v != 0 else 0 for v in flat])
    h = np.where(flat != 0, 0.5 * 10.0 ** (e - sig + 1), 0.0)
    return h.reshape(x.shape)


def read_rough_file(path, variable="data"):
    """(lat, lon, q) from a CAM-FV slotted-cylinder file ``contour/data/rough-CAM-FV-*.nc``.

    ``data`` is the field at t = T/2 (attribute ``time`` = 2.5 in LSPT2012's
    non-dimensional T = 5); the 1.5° files also hold ``q2`` near t = T. q is float64
    with shape (nlat, nlon), rows south to north; lat and lon in degrees as in the
    file. The ``un`` files are placeholders holding 0.1 everywhere.
    """
    import netCDF4

    with netCDF4.Dataset(Path(path)) as ds:
        ds.set_auto_mask(False)
        var = ds.variables[variable]
        q = np.asarray(var[:], dtype=np.float64)
        if var.dimensions == ("lon", "lat"):
            q = q.T
        elif var.dimensions != ("lat", "lon"):
            raise ValueError(f"{path}:{variable}: unexpected dimensions {var.dimensions}")
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
    if lat[0] > lat[-1]:
        lat, q = lat[::-1], q[::-1]
    return lat, lon, q


def rough_file_time(path, variable="data"):
    """The ``time`` attribute of ``variable`` in a rough file, in LSPT2012's
    non-dimensional units (T = 5)."""
    import netCDF4

    with netCDF4.Dataset(Path(path)) as ds:
        return float(ds.variables[variable].getncattr("time"))


def read_all_txt(path=ALL_TXT):
    """Rows of the supplement's summary table ``histogram/all.txt`` (tab-separated,
    one scheme per row; ASCII export of ``all.xlsx``, whose second header row names
    the columns) as {row number: fields}, where fields[n − 1] is gnuplot's column $n."""
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        fields = tuple(line.split("\t"))
        rows[int(fields[0])] = fields
    return rows


def all_txt_value(row, col, path=ALL_TXT):
    """float(column ``col`` of row ``row``) of ``all.txt``, gnuplot $col numbering."""
    return float(read_all_txt(path)[row][col - 1])

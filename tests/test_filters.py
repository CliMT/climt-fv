import numpy as np
import pytest

from climt_fv.filters import polar_filter
from climt_fv.grids.latlon import LatLonGrid

L = 32
LAT_CUT = np.deg2rad(45.0)


@pytest.fixture(params=["gl", "dh", "mwss"])
def grid(request):
    return LatLonGrid.from_sampling(request.param, L)


@pytest.fixture(params=["centres", "edges"])
def lat(request, grid):
    """Latitudes of the rows of q: nrow = nlat, or nlat + 1 (v on a C-grid)."""
    return grid.lat if request.param == "centres" else grid.lat_edges


def _random(grid, lat):
    return np.random.default_rng(0).standard_normal((3, lat.size, grid.nlon)) + 0.7


def _on_pole(lat):
    return np.abs(np.abs(lat) - np.pi / 2) <= 1e-12


def _filtered(lat, lat_cut=LAT_CUT):
    return _on_pole(lat) & (lat_cut < np.pi / 2 - 1e-12) | ~_on_pole(lat) & (np.abs(lat) > lat_cut)


def _sigma(lat, m, nlon, lat_cut=LAT_CUT):
    """The documented response of zonal wavenumber m > 0 in the row at ``lat``."""
    if _on_pole(lat):
        return 0.0
    return min(1.0, np.cos(lat) / (np.cos(lat_cut) * abs(np.sin(m * np.pi / nlon))))


def _wave(grid, lat, m):
    return np.tile(np.cos(m * grid.lon), (lat.size, 1))


def test_rows_equatorward_unchanged(grid, lat):
    q = _random(grid, lat)
    out = polar_filter(q, grid)
    keep = ~_filtered(lat)
    assert keep.any() and not keep.all()
    np.testing.assert_array_equal(out[:, keep], q[:, keep])
    assert np.all(np.any(out[:, ~keep] != q[:, ~keep], axis=-1))


def test_input_not_modified(grid, lat):
    q = _random(grid, lat)
    before = q.copy()
    polar_filter(q, grid)
    polar_filter(q, grid, lat_cut=np.pi / 2)[...] = 0.0
    np.testing.assert_array_equal(q, before)


def test_row_mean_conserved(grid, lat):
    q = _random(grid, lat)
    out = polar_filter(q, grid)
    err = np.abs(out.mean(axis=-1) - q.mean(axis=-1))
    assert np.all(err <= 1e-14 * np.abs(q).max(axis=-1))


def test_never_amplifies(grid, lat):
    q = _random(grid, lat)
    out = polar_filter(q, grid)
    assert np.all(np.sum(out**2, axis=-1) <= np.sum(q**2, axis=-1) * (1 + 1e-14))


@pytest.mark.parametrize("lat_cut", [LAT_CUT, np.deg2rad(70.0)])
def test_response_matches_sigma(grid, lat, lat_cut):
    for m in (1, grid.nlon // 4, grid.nlon // 2):
        q = _wave(grid, lat, m)
        out = polar_filter(q, grid, lat_cut=lat_cut)
        for j in np.flatnonzero(_filtered(lat, lat_cut)):
            expected = _sigma(lat[j], m, grid.nlon, lat_cut) * q[j]
            assert np.max(np.abs(out[j] - expected)) <= 1e-12, (m, j)


def test_pole_rows_keep_only_the_mean():
    grid = LatLonGrid.from_sampling("mwss", L)
    for lat in (grid.lat, grid.lat_edges):
        q = _random(grid, lat)
        out = polar_filter(q, grid)
        pole = _on_pole(lat)
        assert pole.sum() == 2
        mean = q[:, pole].mean(axis=-1, keepdims=True)
        assert np.all(np.abs(out[:, pole] - mean) <= 1e-14 * np.abs(q[:, pole]).max(axis=-1, keepdims=True))


@pytest.mark.parametrize("towards", [0.0, 4.0])
def test_pole_rows_off_by_rounding(towards):
    """Pole rows one ulp inside or outside π/2 behave as rows on the pole."""
    base = LatLonGrid.from_sampling("mwss", L)

    def nudge(lat):
        lat = lat.copy()
        for j in (0, -1):
            lat[j] = np.sign(lat[j]) * np.nextafter(np.pi / 2, towards)
        return lat

    grid = LatLonGrid(nudge(base.lat), nudge(base.lat_edges), base.nlon, base.radius, None)
    for lat in (grid.lat, grid.lat_edges):
        q = _random(grid, lat)
        np.testing.assert_array_equal(polar_filter(q, grid, lat_cut=np.pi / 2), q)
        out = polar_filter(q, grid)
        for j in (0, -1):
            assert np.ptp(out[:, j], axis=-1).max() <= 1e-14 * np.abs(q[:, j]).max()


def test_no_row_filtered(grid, lat):
    q = _random(grid, lat)
    np.testing.assert_array_equal(polar_filter(q, grid, lat_cut=np.pi / 2), q)


@pytest.mark.parametrize("lat_cut", [LAT_CUT, np.pi / 2], ids=["filtered", "no-row-filtered"])
def test_float32_input_gives_float64(grid, lat, lat_cut):
    """The result is that of the same values in float64, whether or not a row is filtered."""
    q = _random(grid, lat).astype(np.float32)
    out = polar_filter(q, grid, lat_cut=lat_cut)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, polar_filter(q.astype(np.float64), grid, lat_cut=lat_cut))


def test_eigenvalue_cap(grid, lat):
    off_pole = ~_on_pole(lat)
    for m in range(1, grid.nlon // 2 + 1):
        q = _wave(grid, lat, m)
        out = polar_filter(q, grid)
        sigma = np.sum(out * q, axis=-1)[off_pole] / np.sum(q * q, axis=-1)[off_pole]
        speed = sigma * abs(np.sin(m * np.pi / grid.nlon)) / np.cos(lat[off_pole])
        assert np.all(speed <= (1 + 1e-12) / np.cos(LAT_CUT)), m


def test_rejects():
    grid = LatLonGrid.from_sampling("gl", L)
    q = np.zeros((grid.nlat, grid.nlon))
    with pytest.raises(ValueError, match="nlat"):
        polar_filter(np.zeros((grid.nlat + 2, grid.nlon)), grid)
    with pytest.raises(ValueError, match="nlon"):
        polar_filter(np.zeros((grid.nlat, grid.nlon + 1)), grid)
    with pytest.raises(ValueError, match="shape"):
        polar_filter(np.zeros(grid.nlon), grid)
    for lat_cut in (0.0, 2.0, np.nan):
        with pytest.raises(ValueError, match="lat_cut"):
            polar_filter(q, grid, lat_cut=lat_cut)

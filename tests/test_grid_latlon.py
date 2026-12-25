import numpy as np
import pytest

from climt_fv.grids.latlon import LatLonGrid
from climt_fv.reconstruct import HALO

A = 6.371e6


@pytest.mark.parametrize("sampling", ["gl", "mw", "mwss", "dh"])
def test_areas_sum_to_sphere(sampling):
    for L in (16, 32):
        g = LatLonGrid.from_sampling(sampling, L)
        total = np.sum(np.broadcast_to(g.cell_measure, (g.nlat, 1))) * g.nlon
        np.testing.assert_allclose(total, 4 * np.pi * A**2, rtol=1e-12)
    r = np.array([1.0, 2.0, 3.0]).reshape(3, 1, 1) * A
    g = LatLonGrid.from_sampling(sampling, 16, radius=r)
    assert g.nlev == 3
    total = np.sum(np.broadcast_to(g.cell_measure, (3, g.nlat, 1)), axis=(-2, -1)) * g.nlon
    np.testing.assert_allclose(total, 4 * np.pi * r.ravel() ** 2, rtol=1e-12)


def test_shapes_match_s2fft():
    expect = {"gl": (8, 15), "mw": (8, 15), "mwss": (9, 16), "dh": (16, 15)}
    for s, shape in expect.items():
        g = LatLonGrid.from_sampling(s, 8)
        assert (g.nlat, g.nlon) == g.shape == shape
        assert LatLonGrid.from_sampling(s, 8, nlev=3).shape == (3, *shape)
        assert g.lat.shape == (shape[0],) and g.lon.shape == (shape[1],)
        assert g.lat_edges.shape == (shape[0] + 1,)


def test_gl_areas_equal_quadrature():
    g = LatLonGrid.from_sampling("gl", 16, north_first=False)
    _, w = np.polynomial.legendre.leggauss(16)
    np.testing.assert_allclose(g.cell_measure[:, 0] * g.nlon, 2 * np.pi * A**2 * w, rtol=1e-12)


def test_pole_rows_are_wedges():
    g = LatLonGrid.from_sampling("mwss", 8)  # north first, poles are samples
    assert g.lat[0] == pytest.approx(np.pi / 2) and g.lat[-1] == pytest.approx(-np.pi / 2)
    assert g.lat_edges[0] == np.pi / 2 and g.lat_edges[-1] == -np.pi / 2
    dphi = np.pi / 8
    np.testing.assert_allclose(g.lat_edges[1], np.pi / 2 - dphi / 2, rtol=1e-14)
    np.testing.assert_allclose(g.lat_edges[-2], -np.pi / 2 + dphi / 2, rtol=1e-14)
    g = LatLonGrid.from_sampling("mw", 8)
    assert g.lat[-1] == pytest.approx(-np.pi / 2)
    dphi = 2 * np.pi / 15
    assert g.lat_edges[-1] == -np.pi / 2
    np.testing.assert_allclose(g.lat_edges[-2], -np.pi / 2 + dphi / 2, rtol=1e-13)


def _vfield(g):
    lat = g.lat[:, None]
    lon = g.lon[None, :]
    return np.cos(lat) * np.sin(lon) + 0.3 * np.sin(lat)


def test_row_order_mirrors():
    for s in ("gl", "mw", "mwss", "dh"):
        n = LatLonGrid.from_sampling(s, 8, north_first=True)
        f = LatLonGrid.from_sampling(s, 8, north_first=False)
        assert n.north_first and not f.north_first
        assert n.lat[0] > n.lat[-1]
        np.testing.assert_allclose(n.lat, f.lat[::-1], atol=1e-14)
        np.testing.assert_allclose(n.lat_edges, f.lat_edges[::-1], atol=1e-14)
        np.testing.assert_allclose(n.cell_measure, f.cell_measure[::-1], rtol=1e-14)
        np.testing.assert_allclose(n.len_y, f.len_y[::-1], rtol=1e-14, atol=1e-14 * A)
        vn = n.faces_from_centres(np.zeros((n.nlat, n.nlon)), _vfield(n))[1]
        vf = f.faces_from_centres(np.zeros((f.nlat, f.nlon)), _vfield(f))[1]
        np.testing.assert_allclose(vn, vf[::-1], atol=1e-14)
        cn = n.courant_y(vn, 600.0)
        cf = f.courant_y(vf, 600.0)
        np.testing.assert_allclose(cn, -cf[::-1], rtol=1e-14, atol=1e-14 * np.max(np.abs(cn)))


def test_odd_nlon_supported():
    g = LatLonGrid.from_sampling("gl", 16)
    assert g.nlon == 31
    q = np.arange(g.nlat * g.nlon, dtype=float).reshape(g.nlat, g.nlon)
    p = g.pad(q, -1)
    assert p.shape == (g.nlat, 31 + 2 * HALO)
    np.testing.assert_array_equal(p[:, :HALO], q[:, -HALO:])
    np.testing.assert_array_equal(p[:, -HALO:], q[:, :HALO])
    p = g.pad(q, -2)
    for k in range(HALO):
        np.testing.assert_array_equal(p[k], q[0])
        np.testing.assert_array_equal(p[-1 - k], q[-1])


@pytest.mark.parametrize("nlon,nlat,dt,expected", [
    # measured 1.2454, 2.8241, 3.8399
    (128, 62, 600.0, 1.25), (192, 94, 600.0, 2.82), (256, 128, 450.0, 3.84)])
def test_polar_courant_table(nlon, nlat, dt, expected):
    x, _ = np.polynomial.legendre.leggauss(nlat)
    lat_deg = np.degrees(np.arcsin(x))[::-1]
    g = LatLonGrid.from_latitudes(lat_deg, nlon, edges="gaussian")
    c = g.courant_x(np.full((nlat, nlon), 20.0), dt)
    assert c[0, 0] == pytest.approx(c[-1, 0], rel=1e-10)
    np.testing.assert_allclose(c[0, 0], expected, rtol=1e-2)


def test_from_latitudes_gaussian_validates():
    with pytest.raises(ValueError):
        LatLonGrid.from_latitudes(np.linspace(-80, 80, 10), 20, edges="gaussian")
    g = LatLonGrid.from_latitudes(np.linspace(-80, 80, 10), 20)
    assert not g.north_first
    assert g.lat_edges[0] == -np.pi / 2 and g.lat_edges[-1] == np.pi / 2


def test_radius_nlev_mismatch_raises():
    r = np.full((3, 1, 1), A)
    with pytest.raises(ValueError):
        LatLonGrid.from_sampling("gl", 8, radius=r, nlev=4)
    assert LatLonGrid.from_sampling("gl", 8, radius=r).nlev == 3
    assert LatLonGrid.from_sampling("gl", 8, radius=r, nlev=3).nlev == 3


def test_courant_dispatch():
    g = LatLonGrid.from_sampling("dh", 8)
    rng = np.random.default_rng(0)
    u = rng.standard_normal((g.nlat, g.nlon))
    v = rng.standard_normal((g.nlat + 1, g.nlon))
    np.testing.assert_array_equal(g.courant(u, 60.0, -1), g.courant_x(u, 60.0))
    np.testing.assert_array_equal(g.courant(v, 60.0, -2), g.courant_y(v, 60.0))
    with pytest.raises(ValueError):
        g.courant(u, 60.0, -3)
    c = g.courant_y(v, 60.0)
    assert np.all(c[[0, -1]] == 0.0)


def _face_errors(L, order):
    """Errors of ``faces_from_centres`` against the exact face means of
    u = cos φ cos λ and v = cos φ sin λ: u averaged in latitude over each
    x-face, (sin φ_b − sin φ_a)/(φ_b − φ_a)·cos λ_f, and v averaged in longitude
    over each y-face, cos φ_e·sin λ·sin(Δλ/2)/(Δλ/2)."""
    g = LatLonGrid.from_sampling("gl", L)
    lat, lon = g.lat[:, None], g.lon[None, :]
    u = np.cos(lat) * np.cos(lon)
    v = np.cos(lat) * np.sin(lon)
    ux, vy = g.faces_from_centres(u, v, order=order)
    dlon = 2 * np.pi / g.nlon
    lon_f = (g.lon - 0.5 * dlon)[None, :]
    e = g.lat_edges
    mean_cos = (np.diff(np.sin(e)) / np.diff(e))[:, None]
    eu = np.max(np.abs(ux - mean_cos * np.cos(lon_f)))
    le = e[:, None]
    away = np.abs(e) < np.radians(60.0)
    ev = np.max(np.abs(vy - np.cos(le) * np.sin(lon) * np.sin(dlon / 2) / (dlon / 2))[away])
    assert np.all(vy[[0, -1]] == 0.0)
    return eu, ev


@pytest.mark.parametrize("order,minimum", [(4, 3.8), (2, 1.9)])
def test_faces_from_centres_order(order, minimum):
    errs = np.array([_face_errors(L, order) for L in (32, 64, 128)])
    rates = np.log2(errs[:-1] / errs[1:])
    # measured rates against face means, L=32->64->128: order 4 u 4.06/4.03,
    # v 3.94/3.97; order 2 u 2.04/2.02, v 1.95/1.98 (u was 0.99/0.99 with the
    # point value at the cell-centre latitude)
    assert np.all(rates >= minimum), rates


def _stream_winds(lon, lat):
    """A non-divergent flow from ψ = cos²φ·sin²λ − 0.3·sin φ (u = −∂ψ/∂φ,
    v = (1/cos φ)·∂ψ/∂λ, unit sphere): u = sin²λ·sin 2φ + 0.3·cos φ,
    v = sin 2λ·cos φ. Its first part, like LSPT2012's deformational flow,
    makes u vary linearly with colatitude near the poles."""
    u = np.sin(lon) ** 2 * np.sin(2 * lat) + 0.3 * np.cos(lat)
    v = np.sin(2 * lon) * np.cos(lat)
    return u, v


def _max_divergence(g, order):
    """max over cells of |net outflow|/cell_measure, the outflow taken as
    u_x·len_x and v_y·len_y from ``faces_from_centres`` (in units of the
    wind over the radius)."""
    lat, lon = np.meshgrid(g.lat, g.lon, indexing="ij")
    ux, vy = g.faces_from_centres(*_stream_winds(lon, lat), order=order)
    sign = -1.0 if g.north_first else 1.0  # index direction of northward v
    fx, fy = ux * g.len_x, sign * vy * g.len_y
    net = (np.roll(fx, -1, axis=-1) - fx) + (fy[1:] - fy[:-1])
    return np.abs(net / g.cell_measure).max() * g.radius


@pytest.mark.parametrize("sampling", ["gl", "mw", "mwss", "dh"])
@pytest.mark.parametrize("order", [4, 2])
def test_face_fluxes_converge_to_nondivergent(sampling, order):
    """For a non-divergent flow the net outflow of the face fluxes from every
    cell, polar rows included, falls at 2nd order with resolution. With point
    values of u at the cell-centre latitude it stayed at ≈ 0.5 (wind/radius)
    in the polar rows for every L: the polar row's node is not at the middle
    of its latitude span, so u(φ_c)·Δφ misses ∫u dφ by a fixed fraction there,
    and courant_x multiplies by the face length R·Δφ."""
    errs = [_max_divergence(LatLonGrid.from_sampling(sampling, L, north_first=(L != 128)), order)
            for L in (64, 128, 256)]
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    # measured, L = 64->128->256: gl order 4 1.85/1.96 (set by the polar rows;
    # 4.0 in mid-latitudes; 1.26 from 32 to 64, not yet asymptotic), order 2
    # 2.02/2.01; mw, mwss and dh 1.95-2.05. Before the fix: ≈ 0 for gl, mw and
    # mwss, max ≈ 0.50; dh converged already (its polar nodes are centred).
    assert np.all(rates >= 1.7), (errs, rates)
    assert errs[0] < 0.01, errs


def test_open_cells_poles_closed():
    g = LatLonGrid.from_sampling("gl", 8)
    oc = g.open_cells(-2)
    assert oc.left[0] == 0 and oc.right[-1] == 0
    assert oc.left[-1] == HALO and oc.right[0] == HALO
    oc = g.open_cells(-1)
    np.testing.assert_array_equal(oc.left, [HALO] * g.nlon)
    assert g.is_periodic(-1) and not g.is_periodic(-2) and not g.is_periodic(-3)


def test_vertical_requires_nlev():
    g = LatLonGrid.from_sampling("gl", 8)
    with pytest.raises(ValueError):
        g.open_cells(-3)
    g = LatLonGrid.from_sampling("gl", 8, nlev=5)
    oc = g.open_cells(-3)
    assert oc.left.shape == (5,) and oc.left[0] == 0


def test_exported_from_grids():
    import climt_fv.grids as grids

    assert "LatLonGrid" in grids.__all__ and grids.LatLonGrid is LatLonGrid

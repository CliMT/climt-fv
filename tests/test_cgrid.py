"""C-grid operators with metrics: the Cartesian forms against the golden fixture, the sphere forms against identities
and solid-body rotation.

On the sphere the tests use random fields wherever an identity is exact, so that a wrong metric, sign or pole row
cannot cancel."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from climt_fv.cgrid import (
    CGridMetrics,
    corner_vorticity,
    divergence,
    grad_to_faces,
    kinetic_energy,
    laplacian_vector,
    mask_walls,
    pv_flux,
    to_centres,
    to_faces,
)
from climt_fv.grids import LatLonGrid

RADIUS = 6.371e6
SAMPLINGS = ("gl", "dh")
SCHEMES = ("energy", "enstrophy")
WALLS = ("no-slip", "free-slip")


def _max_abs(x):
    return np.max(np.abs(x))


# ------------------------------------------------------------------ Cartesian

GOLDEN = Path(__file__).resolve().parent / "golden" / "operators.npz"
DX, DY = 1.0e5, 1.5e5  # of the fixture's domains
VISCOSITY = 2.0e4  # SWParams' default, used by the fixture
TOPOLOGIES = {"closed": (False, False), "channel": (True, False), "periodic": (True, True)}


@pytest.fixture(params=list(TOPOLOGIES))
def golden(request):
    """(metrics, the fixture's arrays) of one golden domain."""
    prefix = f"{request.param}."
    with np.load(GOLDEN) as data:
        arrays = {key[len(prefix):]: data[key] for key in data.files if key.startswith(prefix)}
    return CGridMetrics.cartesian(DX, DY, *TOPOLOGIES[request.param]), arrays


def _matches(new, old):
    np.testing.assert_allclose(new, old, rtol=0, atol=1e-13 * _max_abs(old))


def test_to_faces_matches_golden(golden):
    m, a = golden
    _matches(to_faces(a["h"], -1, m, existing=True), a["h_at_u"])
    _matches(to_faces(a["h"], -2, m, existing=True), a["h_at_v"])


def test_divergence_matches_golden(golden):
    m, a = golden
    _matches(divergence(a["U"], a["V"], m), a["divergence"])


@pytest.mark.parametrize("walls", WALLS)
def test_corner_vorticity_matches_golden(golden, walls):
    m, a = golden
    _matches(corner_vorticity(a["u"], a["v"], m, walls=walls), a[f"corner_vorticity_{walls}"])


@pytest.mark.parametrize("scheme", SCHEMES)
def test_pv_flux_matches_golden(golden, scheme):
    m, a = golden
    Cu, Cv = pv_flux(a["q"], a["U"], a["V"], m, scheme)
    _matches(Cu, a[f"pv_flux_u_{scheme}"])
    _matches(Cv, a[f"pv_flux_v_{scheme}"])


@pytest.mark.parametrize("walls", WALLS)
def test_laplacian_vector_matches_golden(golden, walls):
    m, a = golden
    Vu, Vv = laplacian_vector(a["u"], a["v"], m, VISCOSITY, walls=walls)
    _matches(Vu, a[f"viscous_u_{walls}"])
    _matches(Vv, a[f"viscous_v_{walls}"])


def test_grad_to_faces_of_linear_field():
    m = CGridMetrics.cartesian(DX, DY, False, False)
    x, y = (np.arange(8) + 0.5) * DX, (np.arange(6) + 0.5) * DY
    c = 3.0e-5 * x[None, :] - 2.0e-5 * y[:, None]
    gx, gy = grad_to_faces(c, -1, m), grad_to_faces(c, -2, m)
    assert gx.shape == (6, 9) and gy.shape == (7, 8)
    np.testing.assert_allclose(gx[:, 1:-1], 3.0e-5, rtol=1e-12)
    np.testing.assert_allclose(gy[1:-1], -2.0e-5, rtol=1e-12)
    assert np.all(gx[:, [0, -1]] == 0.0) and np.all(gy[[0, -1]] == 0.0)


def test_unknown_options_raise():
    m = CGridMetrics.cartesian(DX, DY, True, True)
    z = np.zeros((4, 4))
    with pytest.raises(ValueError, match="walls"):
        corner_vorticity(z, z, m, walls="noslip")
    with pytest.raises(ValueError, match="scheme"):
        pv_flux(z, z, z, m, "sadourny")
    with pytest.raises(ValueError, match="axis"):
        to_faces(z, 0, m)


# ------------------------------------------------------------------ sphere


def _grid(sampling, L=32, **kwargs):
    return LatLonGrid.from_sampling(sampling, L, RADIUS, **kwargs)


def _random_fields(grid, seed=0):
    """Random u, v, U, V, q and h > 0 at their C-grid positions, with v = V = 0 on the polar faces."""
    rng = np.random.default_rng(seed)
    nlat, nlon = grid.nlat, grid.nlon

    def uniform(scale, rows):
        return scale * rng.uniform(-1.0, 1.0, (rows, nlon))

    f = {"u": uniform(20.0, nlat), "U": uniform(2.0e4, nlat), "h": 1.0e3 + uniform(300.0, nlat),
         "v": uniform(20.0, nlat + 1), "V": uniform(2.0e4, nlat + 1), "q": uniform(1.0e-7, nlat + 1)}
    f["v"][[0, -1]] = 0.0
    f["V"][[0, -1]] = 0.0
    return f


def _operators(f, m):
    """Every operator's output on the fields ``f``."""
    out = {"divergence": divergence(f["U"], f["V"], m),
           "corner_vorticity": corner_vorticity(f["u"], f["v"], m),
           "kinetic_energy": kinetic_energy(f["u"], f["v"], m),
           "mask_walls": mask_walls(f["q"], -2, m)}
    for name, axis in (("x", -1), ("y", -2)):
        out[f"to_faces_{name}"] = to_faces(f["h"], axis, m)
        out[f"to_faces_{name}_existing"] = to_faces(f["h"], axis, m, existing=True)
        out[f"to_centres_{name}"] = to_centres(f["q"], axis, m)
        out[f"grad_to_faces_{name}"] = grad_to_faces(f["h"], axis, m)
    for scheme in SCHEMES:
        out[f"pv_flux_u_{scheme}"], out[f"pv_flux_v_{scheme}"] = pv_flux(f["q"], f["U"], f["V"], m, scheme)
    out["laplacian_u"], out["laplacian_v"] = laplacian_vector(f["u"], f["v"], m, 1.0e5)
    return out


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_divergence_theorem(sampling):
    """Σ area·divergence = 0: every face's flux leaves one cell and enters its neighbour."""
    m = CGridMetrics.latlon(_grid(sampling))
    f = _random_fields(_grid(sampling))
    terms = m.area * divergence(f["U"], f["V"], m)
    assert abs(np.sum(terms)) < 1e-12 * np.sum(np.abs(terms))


def _solid_body(sampling, L, U=40.0):
    """(largest error of ζ at |φ| < 60° over 2U/r, ζ on the south and north pole corners over 2U/r) for u = U cos φ."""
    grid = _grid(sampling, L)
    u = np.broadcast_to(U * np.cos(grid.lat)[:, None], (grid.nlat, grid.nlon))
    zeta = corner_vorticity(u, np.zeros((grid.nlat + 1, grid.nlon)), CGridMetrics.latlon(grid)) / (2.0 * U / RADIUS)
    low = np.abs(grid.lat_edges) < np.radians(60.0)
    error = _max_abs(zeta[low] - np.sin(grid.lat_edges[low])[:, None])
    south, north = zeta[np.argmin(grid.lat_edges)], zeta[np.argmax(grid.lat_edges)]
    return error, south, north


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_solid_body_vorticity(sampling):
    """u = U cos φ, v = 0 has ζ = 2U sin φ/r: second order at |φ| < 60° (measured ratios 3.8 and 4.0), and ±2U/r at
    the poles to the O(Δφ²) of a cap that ends at the first row of centres."""
    coarse, south, north = _solid_body(sampling, 32)
    fine, _, _ = _solid_body(sampling, 64)
    assert coarse / fine >= 3.5
    np.testing.assert_allclose(north, 1.0, rtol=2e-3)
    np.testing.assert_allclose(south, -1.0, rtol=2e-3)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_polar_vorticity_is_cap_circulation(sampling):
    """With a random wind each pole has one ζ, and ζ·(cap area) is the circulation around the adjacent row."""
    grid = _grid(sampling)
    f = _random_fields(grid)
    zeta = corner_vorticity(f["u"], f["v"], CGridMetrics.latlon(grid))
    for row, sign in ((np.argmax(grid.lat), 1.0), (np.argmin(grid.lat), -1.0)):
        face = 0 if row == 0 else -1
        circulation = np.sum(f["u"][row]) * RADIUS * np.cos(grid.lat[row]) * 2.0 * np.pi / grid.nlon
        cap = 2.0 * np.pi * RADIUS**2 * (1.0 - abs(np.sin(grid.lat[row])))
        np.testing.assert_allclose(zeta[face], sign * circulation / cap, rtol=1e-11)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_shallow_water_energy_conserved(sampling):
    """The energy-conserving PV flux, the gradient of B and the divergence do no net work, whatever the state.

    With the Cartesian form of ``pv_flux`` or ``kinetic_energy`` the residual is 3e-7 to 2e-5 of the terms here."""
    grid = _grid(sampling)
    m = CGridMetrics.latlon(grid)
    f = _random_fields(grid)
    u, v, h, q = f["u"], f["v"], f["h"], f["q"]
    g = 9.8
    h_u, h_v = to_faces(h, -1, m), to_faces(h, -2, m)
    U, V = h_u * u, h_v * v
    Cu, Cv = pv_flux(q, U, V, m, "energy")
    B = g * h + kinetic_energy(u, v, m)
    dh = -divergence(U, V, m)
    weight_u, weight_v = m.len_u * m.dist_u, m.len_v * m.dist_v
    terms = [m.area * g * h * dh,
             weight_u * U * Cu, -weight_u * U * grad_to_faces(B, -1, m), weight_u * 0.5 * u**2 * to_faces(dh, -1, m),
             weight_v * V * Cv, -weight_v * V * grad_to_faces(B, -2, m), weight_v * 0.5 * v**2 * to_faces(dh, -2, m)]
    assert abs(sum(np.sum(t) for t in terms)) < 1e-13 * sum(np.sum(np.abs(t)) for t in terms)


def _flow_over_the_pole(sampling, L, exact_kinetic_energy=False):
    """(latitudes, largest errors of du/dt in each row, of dv/dt in each row) for steady solid rotation at speed 1
    about an equatorial axis of the unit sphere, without Coriolis.

    The potential Φ = ½|u|² balances the flow, so the exact tendency is 0 and what is left is the error."""
    grid = LatLonGrid.from_sampling(sampling, L, 1.0)
    m = CGridMetrics.latlon(grid)
    lat = grid.lat[:, None]
    u = -np.sin(lat) * np.cos(grid.lon - np.pi / grid.nlon)
    v = np.tile(np.sin(grid.lon), (grid.nlat + 1, 1))
    v[[0, -1]] = 0.0
    potential = 0.5 * (1.0 - np.cos(lat)**2 * np.cos(grid.lon)**2)
    B = potential + (potential if exact_kinetic_energy else kinetic_energy(u, v, m))
    Cu, Cv = pv_flux(corner_vorticity(u, v, m), u, v, m, "energy")
    du, dv = Cu - grad_to_faces(B, -1, m), Cv - grad_to_faces(B, -2, m)
    return grid.lat, np.max(np.abs(du), axis=-1), np.max(np.abs(dv), axis=-1)


def test_flow_over_the_pole():
    """On "dh" the momentum terms converge up to the poles: du/dt at first order (its largest error, 0.070 at L = 32
    and 0.034 at 64, is in the polar row), dv/dt at second (1.5e-3 and 3.7e-4)."""
    _, du_32, dv_32 = _flow_over_the_pole("dh", 32)
    _, du_64, dv_64 = _flow_over_the_pole("dh", 64)
    assert np.max(du_32) / np.max(du_64) >= 1.8
    assert np.max(du_64) <= 0.05
    assert np.max(dv_32) / np.max(dv_64) >= 3.5
    assert np.max(dv_64) <= 5e-4


def test_flow_over_the_pole_diverges_on_gl():
    """On "gl" the error of du/dt next to the poles grows with L (2.95 at L = 32, 5.89 at 64), and the kinetic energy is
    the cause: with its exact value the error falls (0.027, 0.014)."""
    # This records a known limitation, not a requirement. If you fixed it and this test now fails, turn it into the
    # test above and update the docstrings of CGridMetrics.latlon, kinetic_energy and laplacian_vector, the error
    # message of CGridMetrics.latlon, and HISTORY.rst.
    def polar_error(L, **kwargs):
        lat, du, _ = _flow_over_the_pole("gl", L, **kwargs)
        return np.max(du[np.abs(lat) > np.radians(60.0)])

    assert polar_error(64) > polar_error(32)
    assert polar_error(32, exact_kinetic_energy=True) / polar_error(64, exact_kinetic_energy=True) >= 1.8


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_pv_flux_schemes_agree_for_uniform_q(sampling):
    """The metrics of the enstrophy form: with q uniform it equals the energy form, checked by the test above."""
    grid = _grid(sampling)
    m = CGridMetrics.latlon(grid)
    f = _random_fields(grid)
    q = np.full_like(f["q"], 1.0e-7)
    for a, b in zip(pv_flux(q, f["U"], f["V"], m, "enstrophy"), pv_flux(q, f["U"], f["V"], m, "energy")):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * _max_abs(b))


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_laplacian_vector_dissipation(sampling):
    """Work of the viscous force on the wind = −A(Σ area·D² + Σ corner_area·ζ²), poles included: the gradients in
    ``laplacian_vector`` are adjoint to the divergence and vorticity only with the right metric in each."""
    grid = _grid(sampling)
    m = CGridMetrics.latlon(grid)
    f = _random_fields(grid)
    u, v, A = f["u"], f["v"], 1.0e5
    Vu, Vv = laplacian_vector(u, v, m, A)
    work = np.sum(m.len_u * m.dist_u * u * Vu) + np.sum(m.len_v * m.dist_v * v * Vv)
    D, zeta = divergence(u, v, m), corner_vorticity(u, v, m)
    np.testing.assert_allclose(work, -A * (np.sum(m.area * D**2) + np.sum(m.corner_area * zeta**2)), rtol=1e-12)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_row_order(sampling):
    """Winds are physical, so reversing the rows of the grid and of the inputs only reverses the rows of the result."""
    south_first = _grid(sampling, north_first=False)
    f = _random_fields(south_first)
    expected = _operators(f, CGridMetrics.latlon(south_first))
    flipped = {name: a[::-1] for name, a in f.items()}
    got = _operators(flipped, CGridMetrics.latlon(_grid(sampling, north_first=True)))
    for name, a in expected.items():
        np.testing.assert_allclose(got[name][::-1], a, rtol=1e-13, err_msg=name)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_polar_faces_are_zero(sampling):
    """v-face results are exactly 0 on the polar faces, where v has no direction."""
    grid = _grid(sampling)
    m = CGridMetrics.latlon(grid)
    out = _operators(_random_fields(grid), m)
    for name in ("grad_to_faces_y", "pv_flux_v_energy", "pv_flux_v_enstrophy", "laplacian_v", "mask_walls"):
        assert np.all(out[name][[0, -1]] == 0.0), name
        assert np.all(out[name][1:-1] != 0.0), name


@pytest.mark.parametrize("sampling", ["mw", "mwss"])
@pytest.mark.parametrize("north_first", [True, False])
def test_rows_on_poles_refused(sampling, north_first):
    with pytest.raises(ValueError, match='"gl"'):
        CGridMetrics.latlon(_grid(sampling, north_first=north_first))


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_levels(sampling):
    """Metrics of a grid with one radius per level, and every operator with them, are the single-radius ones level by
    level."""
    radii = RADIUS * np.array([1.0, 1.1, 1.2])
    deep = CGridMetrics.latlon(LatLonGrid.from_sampling(sampling, 32, radii[:, None, None]))
    levels = [_random_fields(_grid(sampling), seed=k) for k in range(3)]
    got = _operators({name: np.stack([f[name] for f in levels]) for name in levels[0]}, deep)
    for k, a in enumerate(radii):
        single = CGridMetrics.latlon(LatLonGrid.from_sampling(sampling, 32, a))
        for name in ("area", "len_u", "len_v", "dist_u", "dist_v", "corner_area"):
            metric = getattr(deep, name)
            assert metric.shape[0] == 3, name
            np.testing.assert_allclose(metric[k], getattr(single, name), rtol=1e-14, err_msg=name)
        for field in ("periodic_x", "periodic_y", "poles", "sign_y"):
            assert getattr(deep, field) == getattr(single, field)
        for name, value in _operators(levels[k], single).items():
            np.testing.assert_allclose(got[name][k], value, rtol=0, atol=1e-13 * _max_abs(value), err_msg=name)


def test_shallow_water_geometry_carries_the_metrics():
    from climt_fv.shallow_water import SWParams, geometry

    p = SWParams(nx=12, ny=9, Lx=1.2e6, Ly=1.35e6)
    for periodic_x in (False, True):
        g = geometry(dataclasses.replace(p, periodic_x=periodic_x))
        assert g.metrics == CGridMetrics.cartesian(g.dx, g.dy, periodic_x, False)

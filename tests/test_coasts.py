"""Coasts on a Cartesian grid: land is a mask of cells, and nothing crosses or looks across the faces beside it."""

import numpy as np
import pytest

import climt_fv
from climt_fv import _xp, reconstruct
from climt_fv.cgrid import (
    CGridMetrics,
    close_faces,
    corner_vorticity,
    divergence,
    grad_to_faces,
    kinetic_energy,
    laplacian_vector,
    pv_flux,
    to_corners,
    to_faces,
)
from climt_fv.grids import CartesianGrid
from climt_fv.limiters import colella_sekora
from climt_fv.stencil import open_faces
from climt_fv.transport import face_value, ffsl_sweep, mol_step, mol_tendency
from tests.coast_helpers import TOPOLOGIES, embed, random_coast, random_fields, with_land_edge

SCHEMES = [scheme for scheme in reconstruct.SCHEMES if scheme != "weno5js"]  # which needs an eps
LIMITERS = (None, "positive", "monotone", "colella_sekora")

# ------------------------------------------------------------------ the grid


def test_open_faces_need_two_wet_cells():
    wet = np.array([[1, 1, 0, 1]], bool)
    assert open_faces(wet, -1, periodic=True).tolist() == [[True, True, False, False]]
    assert open_faces(wet, -1, periodic=False).tolist() == [[False, True, False, False, False]]


def test_open_cells_stop_at_the_coast():
    grid = CartesianGrid((1, 6), (1.0, 1.0), (True, True), wet=[[1, 1, 1, 0, 1, 1]])
    cells = grid.open_cells(-1)
    assert cells.left.tolist() == [[2, 3, 3, 0, 0, 1]] and cells.right.tolist() == [[2, 1, 0, 0, 3, 3]]


@pytest.mark.parametrize("periodic", (True, False))
def test_open_cells_along_y_have_the_cell_axis_last(periodic):
    wet = random_coast()
    along_y = CartesianGrid((9, 11), (1.0, 1.0), (periodic, True), wet=wet).open_cells(-2)
    along_x = CartesianGrid((11, 9), (1.0, 1.0), (True, periodic), wet=wet.T).open_cells(-1)
    assert all(np.array_equal(a, b) for a, b in zip(along_y, along_x))


def test_a_transposed_mask_is_refused():
    with pytest.raises(ValueError, match=r"\(11, 9\).*\(9, 11\)"):
        CartesianGrid((9, 11), (1.0, 1.0), (True, True), wet=random_coast().T)


def test_masks_of_numbers():
    wet = random_coast()
    grid = CartesianGrid((9, 11), (1.0, 1.0), (True, True), wet=wet.astype(float))
    assert grid.wet.dtype == bool and np.array_equal(grid.wet, wet)
    with pytest.raises(ValueError, match="0 or 1"):
        CartesianGrid((9, 11), (1.0, 1.0), (True, True), wet=0.3 * wet)


def test_the_grid_keeps_its_own_mask():
    wet = random_coast()
    grid = CartesianGrid((9, 11), (1.0, 1.0), (True, True), wet=wet)
    expected = CartesianGrid((9, 11), (1.0, 1.0), (True, True), wet=wet.copy()).open_cells(-1)
    wet[:] = False
    assert np.array_equal(grid.open_cells(-1).left, expected.left)


def test_without_a_mask_the_grid_has_none():
    assert CartesianGrid((3, 4), (1.0, 1.0), (True, False)).wet is None


# ------------------------------------------------------------------ transport


def _coast_with_lakes():
    """A mask with lakes of one cell and channels one cell wide, and its grid."""
    wet = random_coast((40, 48), wet=0.6, seed=2)
    along_x, along_y = (open_faces(wet, axis, periodic=True) for axis in (-1, -2))
    faces = along_x + np.roll(along_x, -1, -1) + 0 + along_y + np.roll(along_y, -1, -2)
    assert (wet & (faces == 0)).any() and (wet & (faces == 2)).any()
    return wet, CartesianGrid(wet.shape, (1.0, 1.0), (True, True), wet=wet)


@pytest.mark.parametrize("axis", (-1, -2))
@pytest.mark.parametrize("limiter", LIMITERS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_land_values_do_not_reach_open_faces(scheme, limiter, axis):
    wet, grid = _coast_with_lakes()
    is_open = open_faces(wet, axis, periodic=True)
    rng = np.random.default_rng(3)
    q, flux = rng.random((2, *wet.shape)), np.where(is_open, rng.normal(size=wet.shape), 0.0)  # two layers, one mask
    low, high = (face_value(np.where(wet, q, land), flux, grid, axis=axis, scheme=scheme, limiter=limiter)
                 for land in (0.0, 1e9))
    assert np.array_equal(low[:, is_open], high[:, is_open])
    assert np.isfinite(low).all() and abs(low[:, is_open]).max() < 10


@pytest.mark.parametrize("axis", (-1, -2))
@pytest.mark.parametrize("limiter", LIMITERS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_land_along_the_edge_is_a_wall(scheme, limiter, axis):
    ny, nx = 9, 11
    basin = CartesianGrid((ny, nx), (1.0, 1.0), (False, False))
    plane = CartesianGrid((ny + 1, nx + 1), (1.0, 1.0), (True, True), wet=with_land_edge(ny, nx))
    rng = np.random.default_rng(4)
    q, flux = rng.random((ny, nx)), rng.normal(size=basin.face_shape(axis))
    expected = face_value(q, flux, basin, axis=axis, scheme=scheme, limiter=limiter)
    got = face_value(embed(q, plane.shape, 1e9), embed(flux, plane.shape, 0.0), plane, axis=axis, scheme=scheme,
                     limiter=limiter)
    inner = (slice(None), slice(1, -1)) if axis == -1 else (slice(1, -1), slice(None))
    np.testing.assert_allclose(got[:flux.shape[0], :flux.shape[1]][inner], expected[inner], rtol=0, atol=1e-13)


def test_ffsl_sweep_does_not_see_land():
    wet, grid = _coast_with_lakes()
    rng = np.random.default_rng(5)
    q, mass = rng.random(wet.shape), 1.0 + rng.random(wet.shape)
    flux = 0.1 * open_faces(wet, -1, periodic=True) * rng.normal(size=wet.shape).clip(-1, 1)
    low, high = (ffsl_sweep(mass, np.where(wet, q, land), grid, -1, mass_flux=flux, limiter="colella_sekora")[1]
                 for land in (0.0, 1e9))
    assert np.array_equal(low[wet], high[wet])


@pytest.mark.parametrize("axis", (-1, -2))
def test_extrapolation_beyond_walls_is_refused_beside_coasts(axis):
    """It would take the stencils across the coasts too, and its line through the last two cells across land."""
    grid = CartesianGrid((9, 11), (1.0, 1.0), (False, False), wet=random_coast())
    with pytest.raises(ValueError, match="extrapolate.*coast"):
        face_value(np.ones((9, 11)), np.zeros(grid.face_shape(axis)), grid, axis=axis, scheme="upwind3",
                   walls="extrapolate")


def test_extrapolation_does_not_concern_a_periodic_axis():
    grid = CartesianGrid((9, 11), (1.0, 1.0), (False, True), wet=random_coast())
    q, flux = np.random.default_rng(7).random((2, 9, 11))
    got, expected = (face_value(q, flux, grid, axis=-1, scheme="upwind3", walls=walls)
                     for walls in ("extrapolate", "lower_order"))
    assert np.array_equal(got, expected)


def _layer(topology):
    """(grid, air mass, q, fluxes per second in x and y) of a layer beside a random coast."""
    x, y = TOPOLOGIES[topology]
    grid = CartesianGrid((9, 11), (1.0, 1.0), (y, x), wet=random_coast())
    rng = np.random.default_rng(8)
    fluxes = tuple(0.1 * rng.uniform(-1, 1, grid.face_shape(axis)) * open_faces(grid.wet, axis, periodic=periodic)
                   for axis, periodic in ((-1, x), (-2, y)))
    return grid, 1.0 + rng.random((2, 9, 11)), rng.random((2, 9, 11)), fluxes


@pytest.mark.parametrize("topology", list(TOPOLOGIES))
@pytest.mark.parametrize("scheme, limiter", [("upwind3", limiter) for limiter in LIMITERS] + [("weno5z", None)])
def test_a_layer_may_have_no_thickness_on_land(topology, scheme, limiter):
    grid, mass, q, fluxes = _layer(topology)
    how = dict(axes=(-1, -2), scheme=scheme, limiter=limiter)
    empty = np.where(grid.wet, mass, 0.0)
    expected, _ = mol_tendency(mass * q, mass, fluxes, grid, **how)
    got, _ = mol_tendency(empty * q, empty, fluxes, grid, **how)
    assert np.array_equal(got[:, grid.wet], expected[:, grid.wet]) and np.all(got[:, ~grid.wet] == 0.0)
    after = mol_step(empty * q, empty, fluxes, grid, 1.0, positive=True, **how)
    assert np.isfinite(after).all() and np.all(after[:, ~grid.wet] == 0.0)
    np.testing.assert_allclose(after.sum(), (empty * q).sum(), rtol=1e-13)


@pytest.mark.parametrize("topology", list(TOPOLOGIES))
@pytest.mark.parametrize("axis", (-1, -2))
@pytest.mark.parametrize("drive", ("mass_flux", "courant"))
def test_a_swept_layer_may_have_no_thickness_on_land(topology, axis, drive):
    grid, mass, q, fluxes = _layer(topology)
    given = {drive: fluxes[axis == -2]}
    empty = np.where(grid.wet, mass, 0.0)
    expected = ffsl_sweep(mass, q, grid, axis, **given)
    got = ffsl_sweep(empty, q, grid, axis, **given)
    for a, b in zip(got[:2], expected[:2]):
        assert np.array_equal(a[:, grid.wet], b[:, grid.wet])
    assert np.all(got[0][:, ~grid.wet] == 0.0) and np.array_equal(got[1][:, ~grid.wet], q[:, ~grid.wet])


@pytest.mark.parametrize("topology", list(TOPOLOGIES))
@pytest.mark.parametrize("axis", (-1, -2))
def test_courant_numbers_are_zero_beside_land(topology, axis):
    grid, _, _, _ = _layer(topology)
    is_open = open_faces(grid.wet, axis, periodic=grid.is_periodic(axis))
    wind = np.random.default_rng(9).uniform(-1, 1, (2, *is_open.shape))
    low, high = (grid.courant(np.where(is_open, wind, on_land), 0.5, axis) for on_land in (0.0, 1e9))
    assert np.array_equal(low, high) and np.all(low[:, ~is_open] == 0.0) and np.all(low[:, is_open] != 0.0)


def test_each_tracer_has_its_own_limiter_beside_a_coast():
    grid, _, _, (flux, _) = _layer("channel")
    q = np.random.default_rng(10).random((len(LIMITERS), 9, 11))
    together = face_value(q, flux, grid, axis=-1, scheme="upwind3", limiter=LIMITERS)
    for a, tracer, limiter in zip(together, q, LIMITERS):
        assert np.array_equal(a, face_value(tracer, flux, grid, axis=-1, scheme="upwind3", limiter=limiter))


@pytest.mark.parametrize("axis", (-1, -2))
def test_the_limiter_is_as_it_was_beside_walls(axis):
    """There the padding already repeats the last cell."""
    grid = CartesianGrid((9, 11), (1.0, 1.0), (False, False))
    padded = grid.pad(np.random.default_rng(6).random((9, 11)), axis)
    edges = reconstruct.edge_pairs(padded, "upwind3", axis=axis, open_cells=grid.open_cells(axis))
    old = colella_sekora(padded, *edges, axis=axis)
    new = colella_sekora(padded, *edges, axis=axis, open_cells=grid.open_cells(axis))
    assert all(np.array_equal(a, b) for a, b in zip(old, new))


# ------------------------------------------------------------------ momentum and mass on the C grid

DX, DY = 1.0e5, 1.5e5
WALLS = ("no-slip", "free-slip")


@pytest.fixture(params=list(TOPOLOGIES))
def coast(request):
    """(metrics with a random coast, random fields in two layers), for each kind of edges."""
    topology = TOPOLOGIES[request.param]
    return CGridMetrics.cartesian(DX, DY, *topology, wet=random_coast()), random_fields((9, 11), *topology)


def _operators(f, m):
    """Everything on the C grid that knows of coasts, by name and position."""
    out = {("grad_x", "u"): grad_to_faces(f["p"], -1, m), ("grad_y", "v"): grad_to_faces(f["p"], -2, m),
           ("divergence", "h"): divergence(f["U"], f["V"], m),
           ("kinetic_energy", "h"): kinetic_energy(f["u"], f["v"], m),
           ("to_corners", "q"): to_corners(f["h"], m)}
    for scheme in ("energy", "enstrophy"):
        out[f"Cu_{scheme}", "u"], out[f"Cv_{scheme}", "v"] = pv_flux(f["q"], f["U"], f["V"], m, scheme)
    for walls in WALLS:
        out[f"vorticity_{walls}", "q"] = corner_vorticity(f["u"], f["v"], m, walls=walls)
        out[f"Vu_{walls}", "u"], out[f"Vv_{walls}", "v"] = laplacian_vector(f["u"], f["v"], m, 2.0, walls=walls)
    return out


def test_the_flux_of_vorticity_does_no_work_beside_coasts(coast):
    m, f = coast
    U, V = close_faces(f["U"], -1, m), close_faces(f["V"], -2, m)
    Cu, Cv = pv_flux(f["q"], U, V, m, "energy")
    assert abs(U * Cu).sum() > 0
    assert abs((U * Cu).sum() + (V * Cv).sum()) < 1e-13 * (abs(U * Cu).sum() + abs(V * Cv).sum())


def test_pressure_work_is_what_the_flux_brings(coast):
    m, f = coast
    work = (f["U"] * grad_to_faces(f["p"], -1, m)).sum() + (f["V"] * grad_to_faces(f["p"], -2, m)).sum()
    np.testing.assert_allclose(work, -(f["p"] * divergence(f["U"], f["V"], m)).sum(), rtol=1e-12)


def test_corners_average_wet_cells_only():
    m = CGridMetrics.cartesian(1.0, 1.0, False, False, wet=[[1, 1], [1, 0]])
    got = to_corners(np.array([[1.0, 2.0], [3.0, 1e9]]), m)
    assert got.tolist() == [[1.0, 1.5, 2.0], [2.0, 2.0, 2.0], [3.0, 3.0, 0.0]]
    assert m.wet_corners.tolist() == [[1, 2, 1], [2, 3, 1], [1, 1, 0]]


def test_corners_without_a_mask_average_the_cells_that_exist():
    m = CGridMetrics.cartesian(1.0, 1.0, False, True)
    h = random_fields((9, 11), False, True)["h"]
    assert np.array_equal(to_corners(h, m), to_faces(to_faces(h, -1, m, existing=True), -2, m, existing=True))


def test_faces_are_closed_by_walls_and_coasts():
    walls = CGridMetrics.cartesian(1.0, 1.0, False, False)
    coast = CGridMetrics.cartesian(1.0, 1.0, False, False, wet=[[1, 1], [1, 0]])
    assert close_faces(np.ones((2, 3)), -1, walls).tolist() == [[0, 1, 0], [0, 1, 0]]
    assert close_faces(np.ones((2, 3)), -1, coast).tolist() == [[0, 1, 0], [0, 0, 0]]
    assert close_faces(np.ones((3, 2)), -2, coast).tolist() == [[0, 0], [1, 0], [0, 0]]


@pytest.mark.parametrize("wet", (None, np.ones((3, 3), bool)))
def test_close_faces_refuses_other_axes(wet):
    with pytest.raises(ValueError, match="axis"):
        close_faces(np.ones((3, 3)), 1, CGridMetrics.cartesian(1.0, 1.0, True, True, wet=wet))


def test_land_and_closed_faces_do_not_matter(coast):
    m, f = coast
    is_open = {"h": m.wet, "p": m.wet, "u": m.open_u, "U": m.open_u, "v": m.open_v, "V": m.open_v,
               "q": m.wet_corners > 0}
    low, high = (_operators({name: np.where(is_open[name], a, land) for name, a in f.items()}, m)
                 for land in (0.0, 1e9))
    for (name, position), a in low.items():
        assert np.array_equal(a, high[name, position]), name
        assert np.all(a[:, ~is_open[position]] == 0.0) and np.any(a != 0.0), name


def test_land_along_the_edge_is_a_wall_for_momentum():
    f = random_fields((9, 11), False, False)
    basin = CGridMetrics.cartesian(DX, DY, False, False)
    plane = CGridMetrics.cartesian(DX, DY, True, True, wet=with_land_edge(9, 11))
    for name, axis in (("u", -1), ("U", -1), ("v", -2), ("V", -2)):
        f[name] = close_faces(f[name], axis, basin)
    got = _operators({name: embed(a, (10, 12), 1e9) for name, a in f.items()}, plane)
    for key, a in _operators(f, basin).items():
        np.testing.assert_allclose(got[key], embed(a, (10, 12), 0.0), rtol=0, atol=1e-13 * abs(a).max(), err_msg=key[0])


@pytest.mark.parametrize("walls, expected", [("no-slip", 2 * (-3 / 1 + 5 / 2)), ("free-slip", 0.0)])
def test_vorticity_at_a_headland(walls, expected):
    """The cell north-east of the corner is land, so v is known only to the west of it and u only to the south."""
    m = CGridMetrics.cartesian(1.0, 2.0, False, False, wet=[[1, 1], [1, 0]])
    u, v = np.zeros((2, 3)), np.zeros((3, 2))
    u[0, 1], v[1, 0] = 5.0, 3.0
    assert corner_vorticity(u, v, m, walls=walls)[1, 1] == expected


@pytest.mark.parametrize("walls", WALLS)
def test_viscosity_only_removes_energy(coast, walls):
    m, f = coast
    u, v = close_faces(f["u"], -1, m), close_faces(f["v"], -2, m)
    Vu, Vv = laplacian_vector(u, v, m, 2.0, walls=walls)
    D, zeta = divergence(u, v, m), corner_vorticity(u, v, m, walls=walls)
    loss = 2.0 * ((D**2).sum() + (zeta**2 / np.where(m.wet_corners == 4, 1.0, 2.0)).sum())
    assert np.any(zeta[:, m.wet_corners < 4] != 0) == (walls == "no-slip")
    np.testing.assert_allclose((u * Vu).sum() + (v * Vv).sum(), -loss, rtol=1e-12)


def test_no_mask_leaves_the_metrics_as_they_were():
    m = CGridMetrics.cartesian(1.0, 2.0, True, False)
    assert m.wet is m.open_u is m.open_v is m.wet_corners is None
    assert m == CGridMetrics.cartesian(1.0, 2.0, True, False)


def test_metrics_refuse_a_mask_they_cannot_use():
    with pytest.raises(ValueError, match="0 or 1"):
        CGridMetrics.cartesian(1.0, 1.0, True, True, wet=0.3 * random_coast())
    with pytest.raises(ValueError, match="two axes"):
        CGridMetrics.cartesian(1.0, 1.0, True, True, wet=np.ones((2, 9, 11), bool))


@pytest.mark.parametrize("name", ("namespace", "tree_map", "is_jax_array"))
def test_array_helpers_are_public(name):
    assert name in climt_fv.__all__ and getattr(climt_fv, name) is getattr(_xp, name)

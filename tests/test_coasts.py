"""Coasts on a Cartesian grid: land is a mask of cells, and nothing crosses or looks across the faces beside it."""

import numpy as np
import pytest

from climt_fv import reconstruct
from climt_fv.grids import CartesianGrid
from climt_fv.stencil import open_faces
from climt_fv.transport import face_value, ffsl_sweep
from tests.coast_helpers import random_coast, with_land_edge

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
    with_land, flux_beside_land = np.full((ny + 1, nx + 1), 1e9), np.zeros((ny + 1, nx + 1))
    with_land[:ny, :nx] = q
    flux_beside_land[:flux.shape[0], :flux.shape[1]] = flux
    expected = face_value(q, flux, basin, axis=axis, scheme=scheme, limiter=limiter)
    got = face_value(with_land, flux_beside_land, plane, axis=axis, scheme=scheme, limiter=limiter)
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

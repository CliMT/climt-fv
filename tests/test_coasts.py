"""Coasts on a Cartesian grid: land is a mask of cells, and nothing crosses or looks across the faces beside it."""

import numpy as np
import pytest

from climt_fv.grids import CartesianGrid
from climt_fv.stencil import open_faces
from tests.coast_helpers import random_coast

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

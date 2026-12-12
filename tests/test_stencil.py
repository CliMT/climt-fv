import numpy as np
import pytest

from climt_fv.stencil import cell_half_width, edge_half_widths, open_cells_from_closed


def _walls(n):
    closed = np.zeros(n + 1, bool)
    closed[[0, -1]] = True
    return closed


def test_open_cells_channel():
    oc = open_cells_from_closed(_walls(8), periodic=False)
    np.testing.assert_array_equal(oc.left, [0, 1, 2, 3, 3, 3, 3, 3])
    np.testing.assert_array_equal(oc.right, oc.left[::-1])


def test_open_cells_interior_face():
    closed = np.zeros(10, bool)
    closed[4] = True
    oc = open_cells_from_closed(closed, periodic=True)
    assert oc.left[4] == 0 and oc.right[3] == 0
    assert oc.left[5] == 1 and oc.right[2] == 1


def test_bounded_requires_end_walls():
    closed = _walls(8)
    closed[0] = False
    with pytest.raises(ValueError):
        open_cells_from_closed(closed, periodic=False)


def test_half_widths_channel():
    oc = open_cells_from_closed(_walls(8), periodic=False)
    np.testing.assert_array_equal(cell_half_width(oc), [0, 1, 2, 2, 2, 2, 1, 0])
    hL, hR = edge_half_widths(oc)
    np.testing.assert_array_equal(hL, [0, 1, 2, 3, 3, 3, 2, 1])
    np.testing.assert_array_equal(hR, [1, 2, 3, 3, 3, 2, 1, 0])

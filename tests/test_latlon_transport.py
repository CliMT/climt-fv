"""Faces across the poles and the bound on what leaves a cell, on a latitude-longitude grid from pole to pole."""

import numpy as np
import pytest

from climt_fv import latlon_transport as lt
from climt_fv.reconstruct import SCHEMES

ROWS, COLUMNS = 24, 48
LAT = -np.pi / 2 + (np.arange(ROWS) + .5) * np.pi / ROWS
LON = 2 * np.pi * np.arange(COLUMNS) / COLUMNS


def flows(seed=0, levels=4):
    """(x, y, down) with either sign: on the west faces, on all row edges and on the interfaces between the levels."""
    k = np.random.default_rng(seed)
    y = k.standard_normal((levels, ROWS + 1, COLUMNS))
    y[:, [0, -1]] = 0.
    return k.standard_normal((levels, ROWS, COLUMNS)), y, k.standard_normal((levels - 1, ROWS, COLUMNS))


def left_over(room, x, y, down=None):
    """What stays of ``room`` when only the outflows are counted."""
    out = np.maximum(np.roll(x, -1, -1), 0) - np.minimum(x, 0) + np.maximum(y[..., 1:, :], 0)
    out = out - np.minimum(y[..., :-1, :], 0)
    if down is not None:
        wide = np.concatenate([0 * down[:1], down, 0 * down[:1]])
        out = out + np.maximum(wide[1:], 0) - np.minimum(wide[:-1], 0)
    return room - out


@pytest.mark.parametrize("scheme", [s for s in SCHEMES if s != "weno5js"])
def test_a_uniform_field_is_uniform_on_the_faces(scheme):
    x, y, _ = flows()
    c = np.full(x.shape, .7)
    np.testing.assert_allclose(lt.face_x(c, x, scheme, "monotone"), .7, rtol=1e-14)
    on_y = lt.face_y(c, y, scheme, "monotone")
    assert on_y.shape == y.shape and (on_y[:, [0, -1]] == 0).all()
    np.testing.assert_allclose(on_y[:, 1:-1], .7, rtol=1e-14)


def test_the_row_beyond_a_pole_lies_half_way_around():
    """A field that is linear in space near the pole, cos(lat) cos(lon), has a kink there if the pole is a wall."""
    c = np.cos(LAT)[:, None] * np.cos(LON)
    edges = .5 * (LAT[1:] + LAT[:-1])
    exact = np.cos(edges)[:, None] * np.cos(LON)
    y = np.ones((ROWS + 1, COLUMNS))
    for sign in (1, -1):
        error = abs(lt.face_y(c, sign * y, "upwind5", None)[1:-1] - exact).max(-1)
        assert error[[0, 1, -2, -1]].max() < 1.01 * error.max() < 1.5e-3


def test_no_cell_gives_more_than_it_may():
    x, y, down = flows()
    room = 2 * np.random.default_rng(1).random(x.shape)
    room[0, :3] = 0.
    a, b, c = lt.no_more_than(room, x, y, down)
    assert all(((0 <= factor) & (factor <= 1)).all() for factor in (a, b, c))
    left = left_over(room, a * x, b * y, c * down)
    assert left.min() >= 0 and left_over(room, x, y, down).min() < -1
    # cells that had enough give all of it: the factor of a flow is that of the cell it leaves
    enough = left_over(room, x, y, down) >= 0
    np.testing.assert_array_equal(np.where(x < 0, a, 1.)[enough], 1.)


def test_one_layer_needs_no_flow_between_layers():
    x, y, _ = flows()
    room = np.random.default_rng(1).random((ROWS, COLUMNS))
    a, b = lt.no_more_than(room, x[0], y[0])
    assert left_over(room, a * x[0], b * y[0]).min() >= 0
    np.testing.assert_array_equal(lt.no_more_than(np.full_like(room, 1e3), x[0], y[0])[0], 1.)


def test_a_cell_below_zero_gives_nothing():
    x, y, down = flows()
    a, _, _ = lt.no_more_than(np.full(x.shape, -1.), x, y, down)
    assert not (a * x).any()


def test_mending_fills_the_cells_below_zero_from_their_row():
    left = np.random.default_rng(3).standard_normal((4, ROWS, COLUMNS)) + .8
    left[:, 5] = abs(left[:, 5])                        # a row that needs nothing
    left[:, 7] -= 3.                                    # and one that has less than nothing in all
    left[0, 9] = 0.
    flow = lt.mending(left)
    after = left + flow - np.roll(flow, -1, -1)
    np.testing.assert_allclose(after.sum(-1), left.sum(-1), atol=1e-12)
    assert not flow[:, 5].any() and not flow[0, 9].any()
    # a row that owes more than it has: those that have give all of it, and the debts shrink in proportion
    owed = np.minimum(left[:, 7], 0)
    np.testing.assert_allclose(after[:, 7], owed * (left[:, 7].sum(-1) / owed.sum(-1))[:, None], atol=1e-12)
    rest = np.delete(np.arange(ROWS), 7)
    assert left[:, rest].min() < -1 and after[:, rest].min() > -1e-13
    # what is taken is in proportion to what is there
    gave = left[0, 3] > 0
    share = after[0, 3][gave] / left[0, 3][gave]
    np.testing.assert_allclose(share, share[0], rtol=1e-11)


@pytest.mark.parametrize("size", [1., 1e-20, 1e-160])
@pytest.mark.parametrize("shift", [.8, -.8, -9.])
def test_mending_does_not_know_where_a_row_starts(shift, size):
    """Nothing is left at the seam, whether the row has enough, owes more than it has or only owes."""
    left = size * (np.random.default_rng(3).standard_normal((ROWS, COLUMNS)) + shift)

    def after(left):
        flow = lt.mending(left)
        return left + flow - np.roll(flow, -1, -1)

    np.testing.assert_allclose(np.roll(after(np.roll(left, 11, -1)), -11, -1), after(left), rtol=0, atol=1e-13 * size)
    np.testing.assert_allclose(after(left).sum(-1), left.sum(-1), rtol=0, atol=1e-12 * size)
    if shift == -9.:
        assert not lt.mending(left).any()


def test_a_cell_that_would_be_drained_exactly_keeps_a_hair():
    """The factor does not jump at an outflow of all there is, and what stays is not below 0."""
    y = np.zeros((ROWS + 1, COLUMNS))
    for out in (1 - 5e-15, 1., 1 + 1e-15):
        x = np.zeros((ROWS, COLUMNS))
        x[:, 0] = -out
        factor = lt.no_more_than(np.ones((ROWS, COLUMNS)), x, y)[0][0, 0]
        np.testing.assert_allclose(factor * out, 1 - 1e-14, rtol=0, atol=1e-15)


def test_tracers_and_levels_together():
    """More axes in front, as for several tracers at once, give what each gives alone."""
    each = [flows(seed) for seed in range(3)]
    room = 2 * np.random.default_rng(1).random((3, *each[0][0].shape))
    together = lt.no_more_than(room, *(np.stack(field) for field in zip(*each)))
    for n, fields in enumerate(each):
        for got, want in zip(together, lt.no_more_than(room[n], *fields)):
            np.testing.assert_array_equal(got[n], want)


def test_a_grid_that_cannot_go_on_beyond_a_pole_is_refused():
    with pytest.raises(ValueError, match="even number of columns.*got 7"):
        lt.face_y(np.ones((4, 7)), np.ones((5, 7)), "upwind3")
    with pytest.raises(ValueError, match="at least 3 rows.*got 2"):
        lt.face_y(np.ones((2, 8)), np.ones((3, 8)), "upwind3")
    with pytest.raises(ValueError, match="at least 3 columns.*got 2"):
        lt.face_x(np.ones((4, 2)), np.ones((4, 2)), "upwind3")

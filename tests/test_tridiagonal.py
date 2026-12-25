"""The tridiagonal solver against a dense solve."""

import numpy as np
import pytest

from climt_fv import tridiagonal

SHAPES = [(1,), (2, 3), (28, 4, 5)]


def random_system(shape):
    """(below, diagonal, above, right) with a diagonal that dominates, levels along axis 0."""
    rng = np.random.default_rng(3)
    below, above, right = (rng.uniform(-1., 1., shape) for _ in range(3))
    return below, 2.5 + rng.uniform(0., 1., shape), above, right


def with_nan_corners(below, above):
    """Copies of ``below`` and ``above`` with nan in the two entries that lie outside the matrix."""
    below, above = below.copy(), above.copy()
    below[0], above[-1] = np.nan, np.nan
    return below, above


@pytest.mark.parametrize("shape", SHAPES)
def test_agrees_with_a_dense_solve(shape):
    below, diagonal, above, right = random_system(shape)
    dense = np.empty(shape)
    for column in np.ndindex(shape[1:]):
        at = (slice(None),) + column
        matrix = np.diag(diagonal[at]) + np.diag(below[at][1:], -1) + np.diag(above[at][:-1], 1)
        dense[at] = np.linalg.solve(matrix, right[at])
    np.testing.assert_allclose(tridiagonal.solve(below, diagonal, above, right), dense, rtol=1e-12)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_corners_are_not_read(shape):
    below, diagonal, above, right = random_system(shape)
    spoilt_below, spoilt_above = with_nan_corners(below, above)
    np.testing.assert_array_equal(tridiagonal.solve(spoilt_below, diagonal, spoilt_above, right),
                                  tridiagonal.solve(below, diagonal, above, right))


def test_integers_on_the_right_are_not_truncated():
    below, diagonal, above, _ = random_system((5, 2))
    right = np.arange(10).reshape(5, 2)
    x = tridiagonal.solve(below, diagonal, above, right)
    assert x.dtype == np.float64
    np.testing.assert_array_equal(x, tridiagonal.solve(below, diagonal, above, right.astype(float)))


def test_the_arguments_are_not_changed():
    system = random_system((28, 4, 5))
    before = [a.copy() for a in system]
    tridiagonal.solve(*system)
    for after, saved in zip(system, before):
        np.testing.assert_array_equal(after, saved)

"""The tridiagonal solver with JAX arrays: equal to NumPy, and differentiable."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import tridiagonal  # noqa: E402
from tests.test_tridiagonal import SHAPES, random_system, with_nan_corners  # noqa: E402


@pytest.mark.parametrize("shape", SHAPES)
def test_agrees_with_numpy_under_jit(shape):
    system = random_system(shape)
    x = jax.jit(tridiagonal.solve)(*map(jnp.asarray, system))
    np.testing.assert_allclose(x, tridiagonal.solve(*system), rtol=1e-13)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_corners_are_not_read_under_jit(shape):
    below, diagonal, above, right = random_system(shape)
    spoilt_below, spoilt_above = with_nan_corners(below, above)
    x = jax.jit(tridiagonal.solve)(*map(jnp.asarray, (spoilt_below, diagonal, spoilt_above, right)))
    np.testing.assert_allclose(x, tridiagonal.solve(below, diagonal, above, right), rtol=1e-13)


def test_integers_are_not_truncated():
    """On the right, and in all four arguments."""
    below, diagonal, above, _ = random_system((5, 2))
    right = np.arange(10).reshape(5, 2)
    ones = np.ones((5, 2), int)
    for system in ((below, diagonal, above, right), (ones, 3 * ones, ones, right)):
        for solve in (tridiagonal.solve, jax.jit(tridiagonal.solve)):
            x = solve(*map(jnp.asarray, system))
            assert x.dtype == jnp.float64
            np.testing.assert_allclose(x, tridiagonal.solve(*system), rtol=1e-13)


@pytest.mark.parametrize("shape", SHAPES)
def test_gradient_in_the_diagonal(shape):
    """With nan corners, and with the other three arguments left as NumPy arrays."""
    below, diagonal, above, right = random_system(shape)
    below, above = with_nan_corners(below, above)

    def loss(d):
        return (tridiagonal.solve(below, d, above, right)**2).sum()

    gradient = jax.jit(jax.grad(loss))(jnp.asarray(diagonal))
    assert np.isfinite(gradient).all()
    direction, step = np.random.default_rng(4).uniform(-1., 1., shape), 1e-5
    difference = (loss(jnp.asarray(diagonal + step * direction))
                  - loss(jnp.asarray(diagonal - step * direction))) / (2 * step)
    assert float((gradient * direction).sum()) == pytest.approx(float(difference), rel=1e-6)

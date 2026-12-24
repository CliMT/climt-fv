"""Face values under JAX: parity with NumPy and a finite derivative."""

import numpy as np
import pytest

from climt_fv import CartesianGrid, face_value

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

GRID = CartesianGrid((8, 6, 10), (.1, .2, .3), (False, True, True))


@pytest.mark.parametrize("axis", (-1, -3))
def test_parity_and_gradient(axis):
    jnp = jax.numpy
    rng = np.random.default_rng(2)
    q, U = rng.standard_normal(GRID.shape), rng.standard_normal(GRID.face_shape(axis))

    def value(a, b):
        return face_value(a, b, GRID, axis=axis, scheme="upwind3")

    np.testing.assert_allclose(value(jnp.asarray(q), jnp.asarray(U)), value(q, U), rtol=1e-12, atol=1e-15)
    grad = jax.grad(lambda a: jnp.sum(value(a, jnp.asarray(U))**2))(jnp.asarray(q))
    dq = rng.standard_normal(GRID.shape)
    h = 1e-6
    fd = (np.sum(value(q + h * dq, U)**2) - np.sum(value(q - h * dq, U)**2)) / (2 * h)
    np.testing.assert_allclose(np.sum(np.asarray(grad) * dq), fd, rtol=1e-6)

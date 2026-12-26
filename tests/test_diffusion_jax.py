"""``column_diffusion`` with JAX arrays: equal to NumPy, and differentiable."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import column_diffusion  # noqa: E402
from tests.test_diffusion import SHAPES, random_column  # noqa: E402


@pytest.mark.parametrize("shape", SHAPES)
def test_agrees_with_numpy_under_jit(shape):
    inputs = random_column(shape)
    new, fluxes = jax.jit(column_diffusion)(*jax.tree_util.tree_map(jnp.asarray, inputs))
    expected_new, expected_fluxes = column_diffusion(*inputs)
    np.testing.assert_allclose(new, expected_new, rtol=1e-12)
    np.testing.assert_allclose(fluxes, expected_fluxes, rtol=1e-12)


@pytest.mark.parametrize("shape", SHAPES)
def test_agrees_with_numpy_on_temperatures(shape):
    inputs = random_column(shape, values=(250., 300.))
    c, _, conductance, _, _, first, last = inputs
    new, fluxes = jax.jit(column_diffusion)(*jax.tree_util.tree_map(jnp.asarray, inputs))
    expected_new, expected_fluxes = column_diffusion(*inputs)
    np.testing.assert_allclose(new, expected_new, rtol=1e-12)
    # a flux is a coefficient times a difference of values, so one rounding of c moves it by coefficient eps |c|,
    # however small the flux itself; 8 allows for the few roundings of the two solves
    coefficient = max(np.max(conductance, initial=0.), np.max(first[0]), np.max(last[0]))
    tolerance = 8 * np.finfo(float).eps * coefficient * abs(c).max()
    np.testing.assert_allclose(fluxes, expected_fluxes, rtol=0, atol=tolerance)


@pytest.mark.parametrize("shape", SHAPES[1:])
def test_gradient_in_the_conductance_and_the_exchange(shape):
    """The other arguments are left as NumPy arrays."""
    c, mass, conductance, flux, dt, (exchange, target), last = random_column(shape)

    def loss(k, h):
        return column_diffusion(c, mass, k, flux, dt, (h, target), last)[0].sum()

    gradients = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(conductance), jnp.asarray(exchange))
    rng, step = np.random.default_rng(4), 1e-5
    directions = [rng.uniform(-1., 1., np.shape(x)) for x in (conductance, exchange)]
    for i, (gradient, direction) in enumerate(zip(gradients, directions)):
        moved = [[jnp.asarray(x) for x in (conductance, exchange)] for _ in range(2)]
        moved[0][i] = moved[0][i] + step * direction
        moved[1][i] = moved[1][i] - step * direction
        difference = (loss(*moved[0]) - loss(*moved[1])) / (2 * step)
        assert float((gradient * direction).sum()) == pytest.approx(float(difference), rel=1e-6)

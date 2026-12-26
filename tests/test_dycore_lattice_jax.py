"""The dycore's face values: NumPy against JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore.config import face_value, level_value, tracer_levels, with_ends  # noqa: E402

RNG = np.random.default_rng(3)
C = RNG.standard_normal((5, 6, 6))
FLUX = RNG.standard_normal((5, 6, 6))


@pytest.mark.parametrize("scheme", ("centred2", "upwind3", "weno5z"))
@pytest.mark.parametrize("limiter", (None, "monotone"))
def test_numpy_and_jax_agree(scheme, limiter):
    def everything(c, flux):
        return (face_value(c, flux, (1, -1), scheme, limiter),
                with_ends(level_value(c, flux[1:], scheme, limiter)),
                level_value(c, flux[1:], scheme, limiter, positive_ends=True),
                level_value(c, flux[1:], scheme, limiter, tapered_ends=True))

    expected = everything(C, FLUX)
    got = jax.jit(everything)(jnp.asarray(C), jnp.asarray(FLUX))
    for a, b in zip(got, expected):
        assert a.dtype == jnp.float64
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)       # a 0 may come out as 1e-17


@pytest.mark.parametrize("scale", (0., 1e-300, 1e-160, 1e-149, 1., 1e150))
def test_the_gradient_through_tapered_ends_is_finite(scale):
    """Also where the step to an end layer is next to nothing beside the next one, or the other way round."""
    def total(c):
        return tracer_levels(c, jnp.asarray(FLUX[1:]), "upwind3", "monotone").sum()

    for ratios in ((1., 1., 1.), (1., 1e-300, 1e-300), (1e-300, 1., 1.), (1e-10, 1., 1.)):
        end, near, far = ratios
        steps = np.array([0., end, near, far, end])[:, None, None] * RNG.choice([-1., 0., 1.], C.shape)
        assert jnp.all(jnp.isfinite(jax.grad(total)(jnp.asarray(scale * np.cumsum(steps, 0)))))


def test_the_gradient_through_tapered_ends_is_that_of_a_difference():
    def total(c):
        return (tracer_levels(c, FLUX[1:], "upwind3", "monotone")**2).sum()

    along = np.random.default_rng(4).standard_normal(C.shape)
    difference = (total(C + 1e-6 * along) - total(C - 1e-6 * along)) / 2e-6
    np.testing.assert_allclose((jax.grad(total)(jnp.asarray(C)) * along).sum(), difference, rtol=1e-6)

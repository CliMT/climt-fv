"""The dycore's face values: NumPy against JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore.config import face_value, level_value, with_ends  # noqa: E402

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
                level_value(c, flux[1:], scheme, limiter, constant_ends=True))

    expected = everything(C, FLUX)
    got = jax.jit(everything)(jnp.asarray(C), jnp.asarray(FLUX))
    for a, b in zip(got, expected):
        assert a.dtype == jnp.float64
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)       # a 0 may come out as 1e-17

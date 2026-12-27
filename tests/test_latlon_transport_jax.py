"""The faces across the poles and the bound on outflow under JAX: the numbers of NumPy, and finite gradients."""

import numpy as np
import pytest

from climt_fv import latlon_transport as lt
from tests.test_latlon_transport import flows

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy

pytestmark = pytest.mark.jax


def test_jax_gives_the_numbers_of_numpy():
    x, y, down = flows()
    c = np.random.default_rng(2).random(x.shape)
    for scheme, limiter in (("upwind3", "monotone"), ("weno5z", None)):
        for face, flow in ((lt.face_x, x), (lt.face_y, y)):
            np.testing.assert_allclose(jax.jit(face, static_argnums=(2, 3))(c, flow, scheme, limiter),
                                       face(c, flow, scheme, limiter), rtol=0, atol=1e-13)
    np.testing.assert_allclose(jax.jit(lt.mending)(x), lt.mending(x), rtol=0, atol=1e-13)
    for got, want in zip(jax.jit(lt.no_more_than)(c, x, y, down), lt.no_more_than(c, x, y, down)):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13)


@pytest.mark.parametrize("amount", [0., 1e-300, 1e-160, 1e-90, 1.])
def test_the_gradient_is_finite_however_little_there_is(amount):
    """The slope of room/outflow with the outflow goes as 1/outflow: it must not overflow where a tracer has nearly
    vanished."""
    x, y, down = flows()

    def leaves(room):
        cut = lt.no_more_than(room / 10, room * x, jnp.pad(room, ((0, 0), (0, 1), (0, 0))) * y, room[1:] * down)
        return sum((factor**2).sum() for factor in cut)

    assert jnp.isfinite(jax.grad(leaves)(jnp.full(x.shape, amount))).all()
    assert jnp.isfinite(jax.grad(lambda left: (lt.mending(left)**2).sum())(amount * jnp.asarray(x))).all()

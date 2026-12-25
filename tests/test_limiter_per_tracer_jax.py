"""A limiter for each tracer under ``jit`` and ``grad``."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from tests.test_limiter_per_tracer import CALLS, NAMES, tracers  # noqa: E402


@pytest.mark.parametrize("name", ("split_sweeps with a vertical", "mol_tendency"))
def test_jit_agrees_with_numpy_and_differentiates(name):
    call, shape = CALLS[name]
    q = tracers(shape)

    @functools.partial(jax.jit, static_argnames="limiter")
    def jitted(q, limiter):
        return call(q, limiter)

    np.testing.assert_allclose(jitted(jnp.asarray(q), limiter=NAMES), call(q, NAMES), rtol=1e-12, atol=1e-14)
    slope = jax.grad(lambda q: jnp.sum(jitted(q, limiter=NAMES) ** 2))(jnp.asarray(q))
    assert np.all(np.isfinite(slope)) and np.any(slope)

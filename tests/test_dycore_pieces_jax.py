"""The shallow-water model of ``test_dycore_pieces`` under JAX: every piece inside the jitted scan of the run loop."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.driver import run  # noqa: E402
from tests.test_dycore_pieces import (  # noqa: E402
    BOTH, DEPTH, DT, GRAVITY, TRACER, L, State, guard, health, initial, integrate, step, uniformity_error)


def _integrate(nsteps, gravity=GRAVITY):
    state = State(*(jnp.asarray(a) for a in initial()))
    return run(step, state, DT, nsteps, health=health, guard=guard, traced=gravity, static=(L, True, BOTH),
               check_every=5).state


def test_matches_numpy():
    """Measured: 7e-14 of each field's maximum."""
    got, want = _integrate(40), integrate(40).state
    assert uniformity_error(State(*(np.asarray(a) for a in got))) <= 1e-13
    for name, a, b in zip(State._fields, got, want):
        assert isinstance(a, jax.Array), name
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11 * np.max(np.abs(b)), err_msg=name)


def test_gradient_with_respect_to_gravity():
    """Reverse mode through the filter, the sub-steps and the scan, against a centred difference."""
    def loss(gravity):
        return jnp.sum((_integrate(10, gravity).tracer / TRACER - DEPTH)**2)

    eps = 1e-4
    centred = (loss(GRAVITY + eps) - loss(GRAVITY - eps)) / (2.0 * eps)
    np.testing.assert_allclose(jax.grad(loss)(GRAVITY), centred, rtol=1e-6)

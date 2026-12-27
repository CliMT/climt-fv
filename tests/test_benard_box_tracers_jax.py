"""Passive tracers in the compressible Bénard box under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from tests import tracer_promises as promise  # noqa: E402
from tests.benard_box_helpers import start  # noqa: E402
from tests.test_benard_box_tracers import model, run_of  # noqa: E402

COMPILED = promise.in_jax(model(wrap=lambda one: jax.jit(one, static_argnums=(1, 2))))      # one for all tests


@pytest.mark.parametrize("check", (promise.conserved, promise.never_negative))
def test_promises(check):
    check(COMPILED)


def test_numpy_and_jax_agree():
    promise.numpy_is_jax(model(), compiled=COMPILED)


def test_run_agrees_with_numpy():
    config, column, state = start("full", wind=5., rain=2e-3)
    dye = np.random.default_rng(0).random((2, *config.dycore.shape))
    expected = run_of(config, column, state, dye).state.air.tracers
    on_jax = jax.tree_util.tree_map(jnp.asarray, state)
    np.testing.assert_allclose(run_of(config, column, on_jax, jnp.asarray(dye), check_every=3).state.air.tracers,
                               expected, rtol=1e-10)

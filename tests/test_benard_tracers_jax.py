"""Passive tracers in the Boussinesq box under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from climt_fv.benard import max_stable_dt, run  # noqa: E402
from tests import tracer_promises as promise  # noqa: E402
from tests.benard_tracer_helpers import CONFIG, PARAMS, SPEED, model  # noqa: E402

COMPILED = promise.in_jax(model(wrap=lambda one: jax.jit(one, static_argnums=(1, 2))))    # one for all tests


@pytest.mark.parametrize("check", (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
                                   promise.each_as_alone, promise.never_negative, promise.limited))
def test_promises(check):
    check(COMPILED)


def test_numpy_and_jax_agree():
    promise.numpy_is_jax(model(), compiled=COMPILED)


def test_the_gradient_is_finite():
    promise.gradient(model())


def test_run_with_and_without_tracers():
    dt = max_stable_dt(CONFIG, PARAMS, speed=SPEED)
    dye = promise.with_tracers(model(), promise.ratios(model()))
    in_jax = COMPILED.state._replace(tracers=jax.numpy.asarray(dye.tracers))
    np.testing.assert_allclose(run(in_jax, CONFIG, PARAMS, dt, 6, check_every=4).state.tracers,
                               run(dye, CONFIG, PARAMS, dt, 6).state.tracers, rtol=1e-10, atol=1e-13)
    # a tree_map over a state turns () into an array of length 0 in some hands
    empty = COMPILED.state._replace(tracers=jax.numpy.zeros(0))
    assert run(empty, CONFIG, PARAMS, dt, 3).state.tracers == ()
    promise.bad_value(COMPILED, lambda s: run(s, CONFIG, PARAMS, dt, 3))

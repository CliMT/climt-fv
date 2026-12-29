"""Passive tracers in the planar shallow-water model under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.shallow_water import SWState, max_stable_dt, run  # noqa: E402
from tests import tracer_promises as promise  # noqa: E402
from tests.sw_tracer_helpers import PARAMS, model, rough  # noqa: E402
from tests.test_sw_tracers import check_forcing_of_tracers  # noqa: E402


COMPILED = promise.in_jax(model(wrap=lambda one: jax.jit(one, static_argnums=(1, 2))))    # one for all tests


@pytest.mark.parametrize("check", (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
                                   promise.each_as_alone, promise.never_negative, promise.limited))
def test_promises(check):
    check(COMPILED)


def test_numpy_and_jax_agree():
    promise.numpy_is_jax(model(), compiled=COMPILED)


def test_forcing_of_tracers_is_checked():
    check_forcing_of_tracers(jnp.asarray)


def test_the_gradient_is_finite():
    promise.gradient(model())


def test_run_with_and_without_tracers():
    dt, state = max_stable_dt(PARAMS), promise.in_jax(model()).state
    dye = state._replace(tracers=jnp.stack([state.h, 2 * state.h]))
    expected = run(rough(PARAMS)._replace(tracers=np.asarray(dye.tracers)), PARAMS, dt, 6)
    np.testing.assert_allclose(run(dye, PARAMS, dt, 6, check_every=4).state.tracers, expected.state.tracers, rtol=1e-11)
    mapped = SWState(*(jnp.asarray(x) for x in rough(PARAMS)))      # turns () into an array of length 0
    assert run(mapped, PARAMS, dt, 3).state.tracers == ()
    promise.bad_value(promise.in_jax(model()), lambda s: run(s, PARAMS, dt, 3))


def test_vmap_over_the_wind_still_works_without_tracers():
    from dataclasses import replace

    p = replace(PARAMS, wind="single", tau0=.1)
    state = promise.in_jax(model()).state
    speeds = jax.vmap(lambda scale: run(state, p, 100., 3, wind_scale=scale).state.u)(jnp.asarray([1., 2.]))
    assert speeds.shape == (2, *state.u.shape)

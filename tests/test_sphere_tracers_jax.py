"""Tracers on the sphere under JAX: the promises again, parity with NumPy, gradients and compiled runs."""

import functools

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from climt_fv.dycore import sphere  # noqa: E402
from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from tests import tracer_promises as promise  # noqa: E402
from tests.sphere_tracer_models import MODELS  # noqa: E402


@functools.lru_cache
def compiled(name):
    """(the model in NumPy with a compiled step, its run); once per model, since compiling takes most of the time."""
    model, run = MODELS[name]()
    return model._replace(step=jax.jit(model.step, static_argnums=(1, 2))), run


@pytest.mark.parametrize("name", MODELS)
def test_numpy_is_jax(name):
    model, quick = MODELS[name]()[0], compiled(name)[0].step

    def step(state, limiter, positive):
        return (quick if promise.is_jax_array(state[0]) else model.step)(state, limiter, positive)

    promise.numpy_is_jax(model._replace(step=step))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("check", (promise.air_unchanged, promise.alone, promise.each_as_alone),
                         ids=lambda check: check.__name__)
def test_promise(check, name):
    check(promise.in_jax(compiled(name)[0]))


@pytest.mark.parametrize("name", MODELS)
def test_many_tracers_of_two_kinds_are_two_programs(name):
    promise.compiles_once_per_choice(MODELS[name]()[0])


@pytest.mark.parametrize("name", MODELS)
def test_gradient(name):
    promise.gradient(compiled(name)[0])


@pytest.mark.parametrize("name", MODELS)
def test_a_compiled_run(name):
    """With tracers, with none in either form, and with a value that is not finite."""
    model, run = compiled(name)
    model = promise.in_jax(model)
    start = promise.with_tracers(model, promise.ratios(model))
    end = run(start).state
    np.testing.assert_allclose((end.tracers * model.area).sum(axis=tuple(range(1, end.tracers.ndim))),
                               (start.tracers * model.area).sum(axis=tuple(range(1, end.tracers.ndim))), rtol=1e-12)
    for nothing in ((), jax.numpy.zeros(0)):
        assert run(model.state._replace(tracers=nothing)).state.tracers == ()
    promise.bad_value(model, run)


def test_many_grounds_at_once():
    """A run without tracers under ``jax.vmap`` over the ground: the health of the state is one traced number."""
    jnp = jax.numpy
    config, planet, column, state = cases.tropical_cyclone(8, 4)
    state = jax.tree.map(jnp.asarray, state)
    hill = 100. * np.random.default_rng(3).random((8, 16))
    grounds = jnp.stack([jnp.zeros((8, 16)), jnp.asarray(hill)])

    def end(ground):
        return sphere.run(state, config, planet, column._replace(ground=ground), 100., 2).state

    both = jax.vmap(end)(grounds)
    per_area = np.cos(config.latitudes)[:, None]
    np.testing.assert_allclose((both.mass * per_area).sum((1, 2, 3)), (state.mass * per_area).sum(), rtol=1e-12)
    for i, ground in enumerate(grounds):
        np.testing.assert_allclose(both.v[i], end(ground).v, rtol=0, atol=1e-10 * abs(both.v).max())
    assert abs(both.v[1] - both.v[0]).max() > 1e-3 * abs(both.v).max()

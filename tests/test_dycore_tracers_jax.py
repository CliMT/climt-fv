"""Tracers in the box under JAX: the same cut as in NumPy, with finite gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore.model import run  # noqa: E402
from climt_fv.dycore.motion import no_more_than  # noqa: E402
from tests import tracer_promises as promises  # noqa: E402
from tests.test_dycore_tracers import PLANET, box, every_lattice, flows  # noqa: E402


@every_lattice
def test_the_cut_is_that_of_numpy(shape, lattice):
    across, down, geometry = flows(shape, lattice)
    room = np.random.default_rng(1).uniform(0, 2, shape)
    want = no_more_than(room, across, down, geometry)
    got = jax.jit(lambda *a: no_more_than(*a, geometry))(room, across, down)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("amount", [0., 1e-300, 1e-160, 1e-140, 1.])
def test_the_gradient_of_the_cut_is_finite(amount):
    """By the amount c of a tracer whose flows are c x ``across`` and which holds a tenth of what would leave."""
    across, down, geometry = flows((4, 5, 6), "hexagons")

    def left(c):
        flowing, sinking = no_more_than(.1 * c, tuple(c * f for f in across), c.mean(axis=0) * down, geometry)
        return sum(jnp.sum(f) for f in flowing) + jnp.sum(sinking)

    gradient = jax.jit(jax.grad(left))(jnp.full((4, 5, 6), amount))
    assert jnp.isfinite(gradient).all()


def jitted(model):
    """The model with its step compiled, one program for each choice of options."""
    return model._replace(step=jax.jit(model.step, static_argnums=(1, 2)))


KINDS = ("slice", "hydrostatic", "hexagons-sub-steps")


@pytest.mark.parametrize("name", KINDS)
def test_jax_gives_what_numpy_gives(name):
    model, _, _, _ = box(name)
    compiled = jitted(model)

    def either(state, limiter, positive):
        return (compiled if isinstance(state.mass, jax.Array) else model).step(state, limiter, positive)

    promises.numpy_is_jax(model._replace(step=either))


@pytest.mark.parametrize("name", KINDS)
def test_the_air_does_not_notice_under_jax(name):
    promises.air_unchanged(promises.in_jax(jitted(box(name)[0])))


@pytest.mark.parametrize("name", KINDS)
def test_each_tracer_has_its_own_choice_under_jax(name):
    promises.each_as_alone(promises.in_jax(jitted(box(name)[0])))
    promises.compiles_once_per_choice(box(name)[0])


@pytest.mark.parametrize("name", ("slice", "slice-sub-steps"))
def test_the_gradient_by_the_tracers_is_finite(name):
    promises.gradient(box(name)[0])


@pytest.mark.parametrize("name", ("slice", "slice-sub-steps"))
def test_a_compiled_run_carries_tracers_or_none(name):
    model, config, column, dt = box(name)
    other = promises.in_jax(model)
    state = promises.with_tracers(model, promises.ratios(model))
    want = run(state, config, PLANET, column, dt, 3).state.tracers
    got = run(promises.with_tracers(other, promises.ratios(model)), config, PLANET, column, dt, 3).state.tracers
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * want.max())
    for nothing in ((), jnp.zeros(0)):
        assert run(other.state._replace(tracers=nothing), config, PLANET, column, dt, 3).state.tracers == ()


def test_a_compiled_run_names_a_bad_tracer():
    model, config, column, dt = box("slice")
    promises.bad_value(promises.in_jax(model), lambda state: run(state, config, PLANET, column, dt, 2))


def test_runs_map_over_the_planet_with_tracers_and_without():
    """One value of the health check for air and tracers: a second that the mapped input leaves alone would break it."""
    model, config, column, dt = box("slice")
    state = promises.in_jax(model).state

    def fastest(g0, tracers):
        planet = PLANET._replace(g0=g0)
        return run(state._replace(tracers=tracers), config, planet, column, dt, 2).state.w.max()

    for tracers in ((), .5 * state.mass[None]):
        first, second = jax.vmap(lambda g0: fastest(g0, tracers))(jnp.array([9.8, 9.7]))
        assert first != second

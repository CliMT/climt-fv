"""The compressible box between plates with acoustic sub-steps under JAX: parity with NumPy, runs from noise in three
dimensions, and the gradient of a step."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv import dycore
from climt_fv._xp import tree_map
from climt_fv.benard import box
from tests.benard_helpers import on_jax
from tests.benard_plates_helpers import LATTICES, layer
from tests.dycore_helpers import rough_state
from tests.helpers import assert_tree_allclose

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)


def noisy(case, size=1.):
    """``case`` with random winds of ``size`` m/s."""
    config, params, column, state = case
    rng = np.random.default_rng(3)
    wind = tuple(size * rng.standard_normal(u.shape) for u in state.air.wind)
    air = state.air._replace(wind=wind, w=size * rng.standard_normal(state.air.w.shape))
    return config, params, column, state._replace(air=air)


def split(state):
    """What moves (the winds, w and the heat of their friction) and the rest of ``state``.

    The winds are small beside sound, so rounding is larger in them: two NumPy runs of 10 steps, from starts that differ
    in the last digit, differ by up to 1.3e-12 of the largest wind and by 1e-14 of the other fields.
    """
    air, ledger = state.air, state.ledger
    rest = state._replace(air=air._replace(wind=(), w=0. * air.w), ledger=ledger._replace(returned=0.))
    return (air.wind, air.w, ledger.returned), rest


@pytest.mark.parametrize("lattice", LATTICES)
def test_numpy_and_jax_agree(lattice):
    config, params, column, state = noisy(layer(1e4, lattice))
    dt = float(box.max_stable_dt(state, config, params, column))
    got, expected = (box.run(s, config, params, column, dt, 10).state for s in (on_jax(state), state))
    (moving, still), (his_moving, his_still) = split(got), split(expected)
    assert_tree_allclose(moving, his_moving, rtol=1e-12, atol_scale=1e-11)
    assert_tree_allclose(still, his_still, rtol=1e-12, atol_scale=1e-12)


def test_numpy_and_jax_agree_on_the_entropy_budget():
    config, params, column, state = noisy(layer(1e4))
    config = replace(config, entropy=True)
    params = params._replace(tau_rad=86400.)
    state = state._replace(ledger=box.zero_ledger(config))
    dt = float(box.max_stable_dt(state, config, params, column))
    got, expected = (box.run(s, config, params, column, dt, 10).state for s in (on_jax(state), state))
    for mine, his in zip(got.ledger.entropy, expected.ledger.entropy, strict=True):
        largest = max(abs(value) for value in his.values())
        assert mine.keys() == his.keys() and largest > 0.
        for name, value in his.items():         # by name: JAX sorts a dictionary
            assert float(mine[name]) == pytest.approx(float(value), abs=1e-11 * largest), name


def test_a_batch_of_states_and_viscosities_is_each_alone():
    config, params, column, state = noisy(layer(1e4))
    state = tree_map(jax.numpy.asarray, state)
    dt = .5 * float(box.max_stable_dt(state, config, params, column))
    pair = tree_map(lambda a: jax.numpy.stack([a, 1.001 * a]), state)
    values = params.viscosity * jax.numpy.array([1., .7])

    def one(state, viscosity):
        return box.step(state, config, params._replace(viscosity=viscosity), column, dt)

    both = jax.jit(jax.vmap(one))(pair, values)
    for k in range(2):
        alone = one(tree_map(lambda a: a[k], pair), values[k])
        assert_tree_allclose(tree_map(lambda a: a[k], both), alone, rtol=1e-12, atol_scale=1e-12)


@pytest.mark.parametrize("options", ({}, {"n_acoustic": 4}))
def test_forces_under_jit_vmap_and_grad(options):
    """The dycore's own function, with drag and heating that depend on the state."""
    config = dycore.DycoreConfig((4, 3, 5), 2e3, **options)
    planet = dycore.Planet.earth()
    state, column = rough_state(config, planet, 1)

    def advance(state, drag):
        def forces(at):
            pull = tuple(-drag * u for u in at.wind)
            return dycore.Forces(pull, 10. * at.mass / 1e3, -drag * at.w), sum(p.sum() for p in pull)
        return dycore.step_with_forces(state, config, planet, column, 1., forces)

    expected = [advance(state, drag) for drag in (5., 20.)]
    drags, given = jax.numpy.array([5., 20.]), tree_map(jax.numpy.asarray, state)
    both = jax.jit(jax.vmap(advance, in_axes=(None, 0)))(given, drags)
    for k in range(2):
        assert_tree_allclose(tree_map(lambda a: a[k], both), expected[k], rtol=1e-12, atol_scale=1e-12)

    def booked(drag):
        return advance(given, drag)[2]

    slope = (float(booked(5.01)) - float(booked(4.99))) / .02
    assert float(jax.grad(booked)(5.)) == pytest.approx(slope, rel=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
def test_noise_decays_in_three_dimensions(lattice):
    """2400 steps at the limit itself, below the onset of convection: the wind must die out, not only stay finite."""
    config, params, column, state = noisy(layer(1e3, lattice), .1)
    dt = float(box.max_stable_dt(state, config, params, column, safety=1.)) * .98       # the wind of the noise slows
    after = box.run(on_jax(state), config, params, column, dt, 2400).state
    assert float(np.max(np.abs(after.air.w))) < .1 * float(np.max(np.abs(state.air.w)))


@pytest.mark.slow
def test_the_gradient_of_a_step_is_its_finite_difference():
    """Slow only to compile."""
    config, params, column, state = noisy(layer(1e4, cells=6))
    state = tree_map(jax.numpy.asarray, state)
    dt = float(box.max_stable_dt(state, config, params, column))

    def heat(viscosity):
        now = box.step(state, config, params._replace(viscosity=viscosity), column, dt)
        return now.ledger.lid_heat + jax.numpy.sum(now.air.w**2)

    value = float(params.viscosity)
    h = 1e-4 * value
    difference = float(heat(value + h) - heat(value - h)) / (2 * h)
    assert jax.grad(heat)(value) == pytest.approx(difference, rel=1e-6)

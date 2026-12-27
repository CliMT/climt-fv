"""The hydrostatic model on the sphere under JAX: parity with NumPy, restarts and gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.flatten_util  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.dycore.cases import simple_physics  # noqa: E402
from climt_fv.dycore.cases import sphere as cases  # noqa: E402
from climt_fv.dycore.sphere import (  # noqa: E402
    SphereState, air, from_winds, max_stable_dt, run, step, tendency, totals)
from tests.dycore_sphere_helpers import PLANET, random_state  # noqa: E402
from tests.helpers import assert_tree_allclose  # noqa: E402


def _to_jax(state):
    return jax.tree.map(jnp.asarray, state)


@pytest.mark.parametrize("options", [dict(), dict(limiter="colella_sekora"), dict(upwind=0., limiter=None),
                                     dict(polar_filter="fluxes"), dict(polar_filter="fluxes", limiter="monotone")],
                         ids=str)
def test_tendency_and_longest_step_are_numpys(options):
    config, state, column = random_state(water=2, **options)
    room = tuple(w / 2e4 for w in state.water)

    def both(state, planet, column, room):
        rates, report = tendency(state, config, planet, column, room=room)
        return rates, report.heat, max_stable_dt(state, config, planet, column)
    want = both(state, PLANET, column, room)
    assert_tree_allclose(jax.jit(both)(_to_jax(state), PLANET, column, room), want, rtol=0, atol_scale=1e-12)


@pytest.mark.parametrize("polar_filter", ["winds", "fluxes"])
def test_a_jet_round_the_pole_is_stable_at_the_longest_step(polar_filter):
    """No wave of the model linearised about it grows by more in a step of RK3 than in the exact solution. In the narrow
    rows a broad wave is filtered little, and there the wind carries it twice as fast as its width at ``lat_cut`` says:
    with that width in the limit the fastest wave grew by 1.11 a step."""
    planet = cases.PLANET._replace(omega=0.)
    config, planet, column, state = cases.held_suarez(8, 4, polar_filter=polar_filter, planet=planet)
    lat = config.latitudes[:, None]
    u = np.broadcast_to(600. * np.sin(lat)**8 * np.ones(config.columns), config.shape)
    state = _to_jax(from_winds(state.mass, u, 0 * state.v, air(state, planet, column).T, (), config, planet, column))
    flat, tree = jax.flatten_util.ravel_pytree(state)
    lever = planet.radius * np.cos(lat) * np.ones(config.shape)
    size, _ = jax.flatten_util.ravel_pytree(SphereState(state.mass, state.mass * lever * 300., 300. + 0 * state.v,
                                                        state.mass * planet.cp_dry))
    rates = jax.jacfwd(lambda x: jax.flatten_util.ravel_pytree(tendency(tree(x * size), config, planet, column)[0])[0]
                       / size)
    z = float(max_stable_dt(state, config, planet, column, safety=1.)) * np.linalg.eigvals(jax.jit(rates)(flat / size))
    growth = abs(1 + z + z**2 / 2 + z**3 / 6) / np.exp(np.maximum(z.real, 0))
    print(f"{polar_filter}: largest growth in a step over the exact one {growth.max():.4f}")
    assert growth.max() < 1.001


def test_any_one_input_may_be_traced():
    """The others stay NumPy, as in a gradient by one field or one constant."""
    config, planet, column, state = cases.tropical_cyclone(8, 4)
    physics = simple_physics.forcing()

    def everything(state, planet, column):
        rates, _ = tendency(state, config, planet, column)
        return (rates, max_stable_dt(state, config, planet, column), totals(state, config, planet, column),
                cases.held_suarez_forcing(state, 600., config, planet, column),
                physics(state, 600., config, planet, column))
    leaves, tree = jax.tree.flatten((state, planet, column))
    want = jax.tree.structure(everything(state, planet, column))
    for n, leaf in enumerate(leaves):
        def by_one(q):
            return everything(*jax.tree.unflatten(tree, [*leaves[:n], q, *leaves[n + 1:]]))
        assert jax.tree.structure(jax.eval_shape(by_one, jnp.asarray(leaf, dtype=float))) == want, n


def test_run_with_physics_is_numpys():
    config, planet, column, state = cases.tropical_cyclone(8, 6)
    dt = max_stable_dt(state, config, planet, column)
    options = dict(forcing=simple_physics.forcing(), save_every=4, check_every=3)
    want = run(state, config, planet, column, dt, 8, **options)
    got = run(_to_jax(state), config, planet, column, dt, 8, **options)
    assert isinstance(got.state.mass, jax.Array)
    assert_tree_allclose(got.snapshots, want.snapshots, rtol=0, atol_scale=1e-11)


def test_restart_is_bit_for_bit():
    """Six steps, and three from what three steps left after a visit to NumPy, as through a file."""
    config, planet, column, state = cases.baroclinic_wave(12, 6)
    model, state = (config, planet, column, 600.), _to_jax(state)
    options = dict(forcing=cases.held_suarez_forcing, check_every=3)
    whole = run(state, *model, 6, **options).state
    half = jax.tree.map(np.asarray, run(state, *model, 3, **options).state)
    again = run(_to_jax(half), *model, 3, **options).state
    for a, b in zip(jax.tree.leaves(whole), jax.tree.leaves(again)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_gradient_by_a_warm_patch():
    """How the kinetic energy after a step depends on the entropy of one cell, against a central difference."""
    config, planet, column, state = cases.baroclinic_wave(8, 4)
    state, patch = _to_jax(state), jnp.zeros(config.shape).at[2, 5, 7].set(1.)

    def kinetic(warmth):
        moved, _ = step(state._replace(entropy=state.entropy * (1 + warmth * patch)), config, planet, column, 600.)
        return totals(moved, config, planet, column).kinetic

    kinetic = jax.jit(kinetic)
    slope, small = float(jax.jit(jax.grad(kinetic))(0.)), 1e-4
    difference = float(kinetic(small) - kinetic(-small)) / (2 * small)
    assert abs(slope) > 0 and slope == pytest.approx(difference, rel=1e-5)


@pytest.mark.parametrize("polar_filter", ["winds", "fluxes"])
def test_gradients_at_rest_by_every_input(polar_filter):
    """At rest the sum around a pole is 0/0; the gradients by state, planet and column stay finite."""
    config, planet, column, state = cases.held_suarez(8, 4, polar_filter=polar_filter)
    zero = np.zeros(config.shape)

    def size(T, planet, column):
        calm = from_winds(state.mass, zero, zero[:, 1:], T, (1e-3 * state.mass,), config, planet, column)
        rates, _ = tendency(calm, config, planet, column, room=(calm.water[0] / 300.,))
        end = totals(calm, config, planet, column)
        return sum(jnp.sum(q**2) for q in (*rates[:4], *rates.water)) + end.kinetic + end.rest + end.wind

    column = column._replace(ground=np.zeros((8, 16)))
    slopes = jax.jit(jax.grad(size, argnums=(0, 1, 2)))(jnp.full(config.shape, 280.), planet, column)
    assert all(np.all(np.isfinite(q)) for q in jax.tree.leaves(slopes))
    for name in ("radius", "g0", "cp_dry"):         # the energy at rest is the enthalpy: r_dry does not matter
        assert getattr(slopes[1], name) != 0


def test_gradient_of_the_physics_in_calm_air():
    """Drag and evaporation grow with the speed, a square root that has no finite slope at 0."""
    config, planet, column, state = cases.tropical_cyclone(8, 4)
    zero, physics = np.zeros(config.shape), simple_physics.forcing()

    def total(u, v):
        calm = from_winds(state.mass, u, v, zero + 280., state.water, config, planet, column)
        after = physics(calm, 600., config, planet, column)
        return jnp.sum(after.v) + jnp.sum(after.angular_momentum) + jnp.sum(after.water[0])

    slopes = jax.jit(jax.grad(total, argnums=(0, 1)))(jnp.asarray(zero), jnp.asarray(zero[:, 1:]))
    assert all(np.isfinite(slope).all() and (slope != 0).any() for slope in slopes)


def test_float32_is_refused():
    config, state, column = random_state()
    with pytest.raises(JaxPrecisionError):
        tendency(jax.tree.map(lambda q: jnp.asarray(q, dtype=jnp.float32), state), config, PLANET, column)

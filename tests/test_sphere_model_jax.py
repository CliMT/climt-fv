"""Shallow water on the sphere under JAX: parity with NumPy, and gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.shallow_water import cases  # noqa: E402
from climt_fv.shallow_water.sphere import (  # noqa: E402
    SphereState, from_winds, max_stable_dt, run, step, tendency, total_angular_momentum, winds)
from tests.helpers import assert_tree_allclose, numpy_vs_jax  # noqa: E402
from tests.sphere_helpers import PLANET, random_state  # noqa: E402


def _to_jax(state):
    return jax.tree.map(jnp.asarray, state)


@pytest.mark.parametrize("upwind", [0., 1.])
def test_tendency_parity(upwind):
    config, state, ground = random_state(columns=15, upwind=upwind)

    def rates(state, planet, ground):
        return tendency(state, config, planet, ground)
    expected, got = rates(state, PLANET, ground), jax.jit(rates)(_to_jax(state), PLANET, jnp.asarray(ground))
    assert_tree_allclose(got, expected, rtol=1e-12, atol_scale=1e-12)


def test_run_parity():
    case = cases.mountain(10)
    dt = max_stable_dt(case.state, case.config, case.planet)
    options = dict(ground=case.ground, save_every=10, check_every=7)
    expected = run(case.state, case.config, case.planet, dt, 20, **options)
    got = run(_to_jax(case.state), case.config, case.planet, dt, 20, **options)
    assert isinstance(got.state.h, jax.Array)
    assert_tree_allclose(got.snapshots, expected.snapshots, rtol=1e-11, atol_scale=1e-11)


def test_max_stable_dt_parity():
    config, state, _ = random_state()
    numpy_vs_jax(lambda *state: max_stable_dt(SphereState(*state), config, PLANET), tuple(state), {})


def test_gradient_by_the_initial_depth():
    """Along one direction, against a central difference, through two steps."""
    case = cases.mountain(8)
    u, v = 20 * np.cos(case.config.latitudes)[:, None] * np.ones((1, 16)), np.zeros((7, 16))
    direction = np.random.default_rng(0).standard_normal((8, 16))
    dt = max_stable_dt(case.state, case.config, case.planet)

    def of_the_end(size):
        h = case.state.h + size * jnp.asarray(direction)
        end = run(from_winds(h, u, v, case.config, case.planet), case.config, case.planet, dt, 2, ground=case.ground)
        return jnp.sum((end.state.h - 5000)**2) + 1e3 * jnp.sum(end.state.v**2)

    slope = jax.grad(of_the_end)(0.)
    difference = (of_the_end(.1) - of_the_end(-.1)) / .2
    assert np.isfinite(slope) and slope != 0
    assert slope == pytest.approx(float(difference), rel=1e-6)


def test_gradients_at_rest_by_every_input():
    """At rest the sum around a pole is 0/0; the gradients by state, planet and ground stay finite."""
    case = cases.mountain(8)
    zero = np.zeros((8, 16))

    def of_the_end(h, planet, ground):
        state, _ = step(from_winds(h, zero, zero[1:], case.config, planet), case.config, planet, 300., ground)
        return sum(jnp.sum(q**2) for q in state[:3]) + total_angular_momentum(state, case.config, planet)[0]

    slopes = jax.grad(of_the_end, argnums=(0, 1, 2))(jnp.asarray(5000 - case.ground), PLANET, jnp.asarray(case.ground))
    assert all(np.all(np.isfinite(q)) for q in jax.tree.leaves(slopes))
    for name in ("radius", "omega", "g0"):
        assert getattr(slopes[1], name) != 0


def test_float32_is_refused():
    config, state, _ = random_state()
    with pytest.raises(JaxPrecisionError):
        tendency(SphereState(*(jnp.asarray(q, dtype=jnp.float32) for q in state)), config, PLANET)


def test_map_a_run_over_the_ground():
    config, state, ground = random_state()
    dt = max_stable_dt(state, config, PLANET)

    def depth(height):
        return run(_to_jax(state), config, PLANET, dt, 2, ground=height * ground).state.h

    heights = jnp.array([0., .1])
    np.testing.assert_allclose(jax.vmap(depth)(heights), jnp.stack([depth(h) for h in heights]), rtol=1e-12)


def test_single_precision_is_refused_everywhere():
    config, state, ground = random_state()
    state, single = _to_jax(state), jnp.asarray(ground, dtype=jnp.float32)
    a = state.angular_momentum.astype(jnp.float32)
    for call in (lambda: tendency(state, config, PLANET, single),
                 lambda: run(state, config, PLANET, 1., 1, ground=single),
                 lambda: winds(state._replace(angular_momentum=a), config, PLANET),
                 lambda: winds(state, config, PLANET._replace(radius=jnp.float32(PLANET.radius)))):
        with pytest.raises(JaxPrecisionError):
            call()


def test_gradient_at_hardly_any_wind():
    """The square of the flow over the pole underflows here."""
    config, state, _ = random_state()
    v = jnp.full(state.v.shape, 1e-88)
    slope = jax.grad(lambda v: jnp.sum(tendency(_to_jax(state)._replace(v=v), config, PLANET)[0].v))(v)
    assert np.isfinite(slope).all()

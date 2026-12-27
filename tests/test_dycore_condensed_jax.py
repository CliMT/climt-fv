"""The condensation step under JAX: the numbers of NumPy and a right gradient."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore import thermo  # noqa: E402
from climt_fv.dycore.sources import condensed  # noqa: E402
from tests.cloud_physics import condense  # noqa: E402
from tests.test_dycore_condensed import BOTH, PARAMS, PLANET, moist_air  # noqa: E402


def saturated(state, config, column, hydrostatic):
    depth = state.z[:-1] - state.z[1:]
    p, T = thermo.pressure_temperature(state.mass, state.entropy, state.water, depth, PLANET)
    amount = condense(state.mass, *state.water, T, p, depth, hydrostatic, PARAMS)
    return condensed(amount, state, config, PLANET, column, into=1)


@BOTH
def test_as_in_numpy(hydrostatic):
    config, state, column = moist_air(hydrostatic)
    got = jax.jit(lambda s: saturated(s, config, column, hydrostatic))(jax.tree_util.tree_map(jnp.asarray, state))
    want = saturated(state, config, column, hydrostatic)
    for a, b in zip((got.entropy, got.z, *got.water), (want.entropy, want.z, *want.water), strict=True):
        assert abs(np.asarray(a) - b).max() <= 1e-12 * abs(b).max()


@BOTH
def test_the_gradient(hydrostatic):
    """Of a weighted sum of the vapour, by entropy and vapour before, against a centred difference."""
    config, state, column = moist_air(hydrostatic)
    k = np.random.default_rng(2)
    weights, by_entropy, by_vapour = (k.standard_normal(config.shape) for _ in range(3))
    by_entropy, by_vapour = state.mass * by_entropy, state.water[0] * by_vapour

    def moved(t):
        water = (state.water[0] + t * by_vapour, *state.water[1:])
        new = state._replace(entropy=state.entropy + t * by_entropy, water=water)
        return saturated(new, config, column, hydrostatic)

    def vapour(t):
        return (weights * moved(t).water[0])[cells].sum()

    # cells that stay cloudy or stay clear: at the edge of the cloud the function has a kink
    h = 1e-5
    cells = np.logical_and.reduce([(moved(t).water[1] > 0) == (moved(0.).water[1] > 0) for t in (-h, h)])
    assert cells.mean() > .99
    difference = (vapour(h) - vapour(-h)) / (2 * h)
    assert float(jax.jit(jax.grad(vapour))(0.)) == pytest.approx(difference, rel=1e-6)


@BOTH
def test_the_gradient_where_nothing_condenses(hydrostatic):
    """Air that is saturated already condenses 0, exactly in many cells, but not after a small change of its vapour. Of
    the entropy, by the vapour, against a centred difference."""
    config, state, column = moist_air(hydrostatic)
    state = saturated(state, config, column, hydrostatic)
    k = np.random.default_rng(2)
    weights, by_vapour = k.standard_normal(config.shape), state.water[0] * k.standard_normal(config.shape)

    def moved(t):
        return saturated(state._replace(water=(state.water[0] + t * by_vapour, *state.water[1:])), config, column,
                         hydrostatic)

    h = 1e-5
    unmoved = moved(0.).water[1] == state.water[1]
    cells = np.logical_and.reduce([(moved(t).water[1] > 0) == (state.water[1] > 0) for t in (-h, 0., h)])
    assert (unmoved & cells & (state.water[1] > 0)).sum() > 50

    def entropy(t):
        return (weights * moved(t).entropy)[cells].sum()

    assert float(jax.jit(jax.grad(entropy))(0.)) == pytest.approx((entropy(h) - entropy(-h)) / (2 * h), rel=1e-6)


@BOTH
def test_a_finite_gradient_without_water(hydrostatic):
    config, state, column = moist_air(hydrostatic)

    def total(vapour):
        water = (vapour, 0 * vapour, 0 * vapour)
        return jnp.sum(saturated(state._replace(water=water), config, column, hydrostatic).entropy)

    assert jnp.isfinite(jax.jit(jax.grad(total))(jnp.zeros(config.shape))).all()

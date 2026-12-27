"""The compressible box between plates with acoustic sub-steps under JAX: parity with NumPy, runs from noise in three
dimensions, and the gradient of a step."""

import numpy as np
import pytest

from climt_fv._xp import tree_map
from climt_fv.benard import box
from tests.benard_helpers import on_jax
from tests.benard_plates_helpers import LATTICES, layer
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


@pytest.mark.parametrize("lattice", LATTICES)
def test_numpy_and_jax_agree(lattice):
    config, params, column, state = noisy(layer(1e4, lattice))
    dt = float(box.max_stable_dt(state, config, params, column))
    got, expected = (box.run(s, config, params, column, dt, 10).state for s in (on_jax(state), state))
    assert_tree_allclose(got, expected, rtol=1e-12, atol_scale=1e-12)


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

"""The compressible Bénard box under JAX: parity with NumPy, with the configuration static and the parameters traced."""

import numpy as np
import pytest

from climt_fv.benard import box
from climt_fv.driver import _jax_chunk
from tests.benard_box_helpers import KINDS, PARAMS, in_air, start
from tests.benard_helpers import on_jax
from tests.helpers import assert_tree_allclose, compiled_chunks

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402


@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("kind", KINDS)
def test_numpy_and_jax_agree(kind, hydrostatic):
    config, column, state = start(kind, hydrostatic=hydrostatic, wind=5., rain=2e-3, humidity=1.)
    got, expected = (box.run(s, config, PARAMS, column, .5, 20, save_every=10) for s in (on_jax(state), state))
    assert_tree_allclose(got.state, expected.state, rtol=1e-12, atol_scale=1e-12)
    assert_tree_allclose(got.snapshots, expected.snapshots, rtol=1e-12, atol_scale=1e-12)


def test_numpy_and_jax_agree_between_plates():
    params = PARAMS._replace(viscosity=10., prandtl=.7, t_lid=230.)
    config, column, state = start("dry", surface="plates", wind=5.)
    got, expected = (box.run(s, config, params, column, .5, 20).state for s in (on_jax(state), state))
    assert_tree_allclose(got, expected, rtol=1e-12, atol_scale=1e-12)


def test_runs_that_differ_in_params_share_one_compilation():
    config, column, state = start("full", (5, 4, 4))            # a grid no other test uses
    before = compiled_chunks()
    first, second = (box.run(on_jax(state), config, params, column, .5, 3).state
                     for params in (PARAMS, PARAMS._replace(exchange=.1)))
    assert _jax_chunk()._cache_size() - before == 1
    assert np.max(np.abs(first.slab.energy - second.slab.energy)) > 1.


def test_the_guard_of_a_jax_run_names_the_fall_speed():
    config, column, state = start("full", (6, 4, 4), 1e4, hydrostatic=True, depth=200., humidity=1.4, noise=0.)
    params = PARAMS._replace(tau=60.)       # so long that condensation allows the step
    with pytest.raises(FloatingPointError, match="step 1.*fall speed"):
        box.run(on_jax(state), config, params, column, 8., 3, check_every=1)


@pytest.mark.parametrize("name", ("e_ref", "tau"))
def test_evaporation_follows_the_parameters_of_the_box(name):
    """Rain has no copy of them that could stay behind."""
    config, _, state = start("full", rain=2e-3, humidity=.5)
    params = PARAMS._replace(tau=300.)      # so long that it limits the evaporation in some layers
    air = jax.tree_util.tree_map(jnp.asarray, state.air)

    def evaporation(value):
        out = in_air(air, "full", config.dycore, params._replace(**{name: value}))[0]
        return jnp.sum(out["rain evaporating"].water[0])

    value = getattr(params, name)
    step = 1e-4 * value
    slope = float(evaporation(value + step) - evaporation(value - step)) / (2 * step)
    assert abs(slope) * value > 1e-3 * evaporation(value) > 0
    assert jax.grad(evaporation)(value) == pytest.approx(slope, rel=1e-5)


@pytest.mark.slow
def test_the_gradient_of_a_run_that_starts_without_rain_is_its_finite_difference():
    """No air is near saturation, so no rain ever forms. Slow only to compile."""
    config, column, state = start("full", (4, 4, 4), wind=2.)
    start_ = on_jax(state)

    def measure(value):
        after = box.run(start_, config, PARAMS._replace(exchange=value), column, .5, 10).state
        return after.ledger.evaporation + after.ledger.rain

    value = PARAMS.exchange
    h = 1e-5 * value
    difference = float(measure(value + h) - measure(value - h)) / (2 * h)
    assert abs(value * difference) > 1e-4         # about what evaporates in the 5 s
    assert jax.grad(measure)(value) == pytest.approx(difference, rel=1e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_runs_vmap_over_params(kind):
    """Also without rain, where the health check's fall speed is 0."""
    config, column, state = start(kind, (5, 4, 4), wind=2.)
    start_ = on_jax(state)

    def energy(value):
        return box.run(start_, config, PARAMS._replace(exchange=value), column, .5, 3).state.slab.energy

    values = (.01, .1)
    got = jax.vmap(energy)(jax.numpy.array(values))
    for one, value in zip(got, values):
        np.testing.assert_allclose(one, energy(value), rtol=1e-13)

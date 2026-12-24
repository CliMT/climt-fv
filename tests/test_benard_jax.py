"""The Boussinesq tendency and run under JAX: parity with NumPy, with the configuration static and the parameters
traced."""

import numpy as np
import pytest

from climt_fv._xp import tree_map
from climt_fv.benard import BoussinesqConfig, BoussinesqParams, cases, run, tendency
from climt_fv.driver import _jax_chunk
from tests.benard_helpers import on_jax, random_state
from tests.helpers import assert_tree_allclose

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("shape", ((8, 6, 10), (8, 1, 9)))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_tendency_agrees_with_numpy(shape, hydrostatic):
    config = BoussinesqConfig(shape, hydrostatic=hydrostatic, scalar_scheme="upwind5", momentum_scheme="upwind5")
    state, params = random_state(config), BoussinesqParams(ra=1e4)
    got = jax.jit(tendency, static_argnums=1)(tree_map(jax.numpy.asarray, state), config, params)
    tree_map(lambda a: np.testing.assert_equal(a.dtype, np.float64), got)
    assert_tree_allclose(got, tendency(state, config, params), rtol=1e-12)


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_run_agrees_with_numpy(hydrostatic):
    """Twelve steps, in chunks that do not end where the snapshots are taken."""
    config, params, state = cases.box(1e5, cells=6, hydrostatic=hydrostatic)
    got, expected = (run(s, config, params, .02, 12, save_every=4, check_every=5) for s in (on_jax(state), state))
    assert_tree_allclose(got.snapshots, expected.snapshots, rtol=1e-11, atol_scale=1e-12)
    assert_tree_allclose(got.state, expected.state, rtol=1e-11, atol_scale=1e-12)


@pytest.mark.parametrize("lower", ("plate", "bulk"))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_a_rainy_run_agrees_with_numpy(hydrostatic, lower):
    config, params, state = cases.rainy(2e6, .38, levels=8, lower=lower, hydrostatic=hydrostatic)
    got, expected = (run(s, config, params, .02, 12).state for s in (on_jax(state), state))
    assert expected.ledger.rain > 1e-3
    tree_map(lambda a: np.testing.assert_equal(a.dtype, np.float64), got)
    assert_tree_allclose(got, expected, rtol=1e-11, atol_scale=1e-12)


def test_new_parameters_do_not_recompile():
    config, params, state = cases.box(1e5, cells=5)              # a grid no other test uses
    before = _jax_chunk()._cache_size()
    first, second = (run(on_jax(state), config, params._replace(ra=ra), .02, 3).state for ra in (1e5, 1e4))
    assert _jax_chunk()._cache_size() - before == 1
    assert np.max(abs(first.b - second.b)) > 1e-3


def test_the_guard_speaks_under_grad():
    """There |w| dt/dz can be compared but not printed."""
    config, params, state = cases.box(1e5, cells=5, hydrostatic=True)

    def final_heat(speed):
        fast = on_jax(state)._replace(w=speed * jax.numpy.ones_like(state.w))
        return jax.numpy.mean(run(fast, config, params, .02, 0).state.b)

    assert jax.grad(final_heat)(1.) == 0
    with pytest.raises(FloatingPointError, match=r"step 0.*w.*dt"):
        jax.grad(final_heat)(30.)


def test_a_refused_step_is_a_value_error_under_grad():
    """There the parameters, and so the limit, cannot be printed."""
    config, params, state = cases.box(1., cells=5)

    def final_heat(ra):
        return jax.numpy.mean(run(on_jax(state), config, params._replace(ra=ra), .05, 1).state.b)

    with pytest.raises(ValueError, match=r"dt must be > 0.*diffusion"):
        jax.grad(final_heat)(1.)

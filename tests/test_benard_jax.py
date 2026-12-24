"""The Boussinesq tendency under JAX: parity with NumPy, with the configuration static and the parameters traced."""

import numpy as np
import pytest

from climt_fv._xp import tree_map
from climt_fv.benard import BoussinesqConfig, BoussinesqParams, tendency
from tests.benard_helpers import random_state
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

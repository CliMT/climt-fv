"""The dycore's sources: NumPy against JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore import sources as S  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import slopes  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import rough_state  # noqa: E402

PLANET = Planet.earth()


@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
@pytest.mark.parametrize("nonhydrostatic", (True, False))
def test_numpy_and_jax_agree(nonhydrostatic, lattice):
    config = DycoreConfig((4, 5, 6), 2e3, lattice, nonhydrostatic)
    state, column = rough_state(config, PLANET, 2, hills=200.)
    rate = np.random.default_rng(1).uniform(0, 1e-3, config.shape)
    flux = np.random.default_rng(2).uniform(0, 1e-2, (config.shape[0] + 1, *config.shape[1:]))
    flux[0] = 0

    def everything(state, rate, flux, planet, column):
        fell, fallen = S.falling(flux, state, config, planet)
        rained, reached = S.raining_out(rate, state, config, planet)
        parts = (S.condensation(rate, state), fell, rained, S.leaving(rate, state, config, planet),
                 S.from_ground(rate[0], 300., state, config, planet),
                 S.Sources.zero(state)._replace(momentum=S.with_local_wind(rate, state, config), force_w=rate))
        total = S.add(*parts)
        return parts, fallen, reached, S.source_rates(total, state, slopes(state, config, planet, column), config)

    expected = everything(state, rate, flux, PLANET, column)
    got = jax.jit(everything)(*jax.tree_util.tree_map(jnp.asarray, (state, rate, flux, PLANET, column)))
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected), strict=True):
        assert a.dtype == jnp.float64
        # atol: rates are differences of large terms, so small values carry the round-off of the field's largest
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * np.abs(b).max())

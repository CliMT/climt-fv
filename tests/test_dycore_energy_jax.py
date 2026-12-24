"""The dycore's energy, slopes and balanced heights: NumPy against JAX, with planet and column traced."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import balanced_heights, slopes, total_energy  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import rough_state  # noqa: E402

PLANET = Planet.earth()


@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
@pytest.mark.parametrize("nonhydrostatic", (True, False))
@pytest.mark.parametrize("species", (0, 1, 2))
def test_numpy_and_jax_agree(species, nonhydrostatic, lattice):
    config = DycoreConfig((4, 5, 6), 1e4, lattice, nonhydrostatic)
    state, column = rough_state(config, PLANET, species, hills=200.)

    def everything(state, planet, column):
        return (total_energy(state, config, planet, column), slopes(state, config, planet, column),
                balanced_heights(state.mass, state.entropy, state.water, state.z[-1], planet, column))

    expected = everything(state, PLANET, column)
    got = jax.jit(everything)(*jax.tree_util.tree_map(jnp.asarray, (state, PLANET, column)))
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected), strict=True):
        assert a.dtype == jnp.float64
        # atol: the slopes in z of a balanced state cancel to round-off of the field's largest value
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * np.abs(b).max())

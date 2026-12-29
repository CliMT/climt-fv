"""Adiabatic motion of the dycore: NumPy against JAX, with planet and column traced."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import UNLIMITED  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import slopes  # noqa: E402
from climt_fv.dycore import motion as M  # noqa: E402
from climt_fv.dycore.state import DycoreState, interface_mass  # noqa: E402
from climt_fv.dycore.thermo import balanced_temperature, mixture, pressure_temperature  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import rough_state  # noqa: E402

PLANET = Planet.earth()


@pytest.mark.parametrize("scheme", ("centred2", "upwind3", "weno5z"))
@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_numpy_and_jax_agree(hydrostatic, lattice, scheme):
    config = DycoreConfig((4, 5, 6), 2e3, lattice, hydrostatic, scheme, scheme)
    state, column = rough_state(config, PLANET, 2, hills=200.)
    source = np.random.default_rng(1).uniform(-1e-3, 1e-3, config.shape)

    def everything(state, source, planet, column):
        return M.motion(state, slopes(state, config, planet, column), source, config, planet, column)

    expected = everything(state, source, PLANET, column)
    got = jax.jit(everything)(*jax.tree_util.tree_map(jnp.asarray, (state, source, PLANET, column)))
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected), strict=True):
        assert a.dtype == jnp.float64
        # atol: rates are differences of large terms, so small values carry the round-off of the field's largest
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11 * np.abs(b).max())


@pytest.mark.parametrize("species", (0, 1, 2))
def test_exchange_moves_the_heights_as_in_a_balanced_column(species):
    """The closed form of the depths' rate of change against the derivative of M R T/p, with its water terms.

    The pressure changes by -flux x dp/dm, with dp/dm = g0 - lift: the state is far from balance."""
    config = DycoreConfig((4, 5, 6), 2e3)
    state, column = rough_state(config, PLANET, species, hills=200.)
    state = DycoreState(*jax.tree_util.tree_map(jnp.asarray, tuple(state)))
    fluxes, _ = M._mass_fluxes(state, 0 * state.mass, config.geometry, column)
    carried = [M._transport(total, state.mass, fluxes, config, UNLIMITED)
               for total in (state.entropy, *state.water)]
    p, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)

    def depth(mass, entropy, water, p):
        return mass * mixture(mass, water, PLANET)[0] * balanced_temperature(mass, entropy, water, p, PLANET) / p

    lift = slopes(state, config, PLANET, column).z[:-1] / interface_mass(state.mass)
    assert jnp.abs(lift).max() > .1 * PLANET.g0
    lift = jnp.concatenate([lift, jnp.zeros_like(lift[:1])])
    dp_dm = PLANET.g0 - .5 * (lift[1:] + lift[:-1])
    change = (-(fluxes.down[1:] - fluxes.down[:-1]), carried[0].exchange, tuple(c.exchange for c in carried[1:]),
              -.5 * dp_dm * (fluxes.down[1:] + fluxes.down[:-1]))
    _, rate = jax.jvp(depth, (state.mass, state.entropy, state.water, p), change)
    balanced, _ = M._exchange_of_heights(state, fluxes, carried, p, T, lift[:-1], PLANET)
    expected = jnp.cumsum(rate[::-1], axis=0)[::-1]
    assert jnp.abs(expected).max() > .1
    np.testing.assert_allclose(balanced, expected, rtol=0, atol=1e-12 * np.abs(expected).max())

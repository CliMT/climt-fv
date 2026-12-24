"""Air at rest in stable stratification has no growing mode in the discrete model either.

Eigenvalues of the dycore's rates, linearised about isothermal air at rest over flat ground (docs/vertical_slice.md,
section 3)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore import motion as M  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import balanced_heights, slopes  # noqa: E402
from climt_fv.dycore.state import Column, DycoreState, interface_mass  # noqa: E402
from climt_fv.dycore.thermo import pressure_temperature, sigma  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402

PLANET = Planet.earth()
P_TOP, P_GROUND = 2e4, 1e5
LAYERS = (("mass", 10, 2e3), ("mass", 20, 500.), ("depth", 10, 500.), ("depth", 20, 500.))
layers_of = pytest.mark.parametrize("layers", LAYERS, ids=lambda x: f"{x[0]}-{x[1]}-{x[2]:.0f}m")


def growth(layers, nonhydrostatic, rates_of, columns=8):
    """Largest real part of the eigenvalues, 1/s, of ``rates_of(state, config, column)`` for a slice of columns.

    ``layers``: of equal "mass" or "depth", their number and the cells' width in m.
    """
    equal, nz, spacing = layers
    share = np.linspace(0, 1, nz + 1)
    p = P_TOP + share * (P_GROUND - P_TOP) if equal == "mass" else P_GROUND * (P_TOP / P_GROUND)**(1 - share)
    config = DycoreConfig((nz, 1, columns), spacing, "squares", nonhydrostatic, "centred2", "centred2")
    column = Column(P_TOP, (np.diff(p) / (P_GROUND - P_TOP))[:, None, None])
    mass = np.diff(p)[:, None, None] / PLANET.g0 * np.ones(config.shape)
    entropy = mass * sigma(288., (.5 * (p[1:] + p[:-1]))[:, None, None], mass, (), PLANET)
    z = balanced_heights(mass, entropy, (), 0., PLANET, column)
    zero = np.zeros(config.shape)

    # each field scaled so that the matrix is well conditioned; a hydrostatic z and w do not evolve
    fields = [(zero, 1.), (mass, mass), (entropy, 1e3 * mass)]
    if nonhydrostatic:
        fields += [(z[:-1], 1e3), (zero, 1.)]
    scales = [scale * np.ones(config.shape) for _, scale in fields]
    start = jnp.concatenate([(field / scale).ravel() for (field, _), scale in zip(fields, scales)])

    def rate(y):
        parts = [part.reshape(config.shape) * scale for part, scale in zip(jnp.split(y, len(fields)), scales)]
        if nonhydrostatic:
            heights, w = jnp.concatenate([parts[3], jnp.zeros((1, 1, columns))]), parts[4]
        else:
            heights, w = balanced_heights(parts[1], parts[2], (), 0., PLANET, column), jnp.zeros(config.shape)
        r = rates_of(DycoreState((parts[0],), parts[1], parts[2], (), heights, w), config, column)
        moved = (r.wind[0], r.mass, r.entropy, r.z[:-1], r.w)
        return jnp.concatenate([(c / scale).ravel() for c, scale in zip(moved, scales)])

    assert np.abs(rate(start)).max() < 1e-10            # it is at rest
    return np.linalg.eigvals(np.asarray(jax.jit(jax.jacfwd(rate))(start))).real.max()


def whole_motion(state, config, column):
    return M.motion(state, slopes(state, config, PLANET, column), 0 * state.mass, config, PLANET, column)[0]


@layers_of
@pytest.mark.parametrize("nonhydrostatic", (True, False))
def test_no_mode_grows_at_rest(layers, nonhydrostatic):
    assert growth(layers, nonhydrostatic, whole_motion) * 3600 < 1e-8


@layers_of
def test_the_linear_growth_test_can_fail(layers):
    """Negative control: layers that exchange mass move their interfaces with the mass, not as in balance."""
    def naive_motion(state, config, column):
        rates = whole_motion(state, config, column)
        fluxes, _ = M._mass_fluxes(state, 0 * state.mass, config.geometry, column)
        carried = [M._transport(state.entropy, state.mass, fluxes, config)]
        p, T = pressure_temperature(state.mass, state.entropy, (), state.z[:-1] - state.z[1:], PLANET)
        lift = slopes(state, config, PLANET, column).z[:-1] / interface_mass(state.mass)
        balanced, with_the_mass = M._exchange_of_heights(state, fluxes, carried, p, T, lift, PLANET)
        lift = with_the_mass - balanced
        return rates._replace(z=rates.z + jnp.concatenate([lift, jnp.zeros_like(lift[:1])]))

    assert growth(layers, True, naive_motion) * 3600 > 1.

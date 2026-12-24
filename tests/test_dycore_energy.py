"""The dycore's energy, its derivatives and the heights in hydrostatic balance."""

import numpy as np
import pytest

from climt_fv.dycore.config import DycoreConfig, behind
from climt_fv.dycore.energy import balanced_heights, kinetic, slopes, total_energy
from climt_fv.dycore.state import interface_mass
from climt_fv.planet import Planet
from tests.dycore_helpers import rough_state

PLANET = Planet.earth()
# squares, hexagons and a slice, each non-hydrostatic and hydrostatic
CONFIGS = [DycoreConfig(shape, 1e4, lattice, nonhydrostatic)
           for shape, lattice in (((4, 5, 6), "squares"), ((4, 5, 6), "hexagons"), ((4, 1, 6), "squares"))
           for nonhydrostatic in (True, False)]
IDS = [f"{c.lattice}-ny{c.shape[1]}-{'nonhydrostatic' if c.nonhydrostatic else 'hydrostatic'}" for c in CONFIGS]


@pytest.mark.jax
@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
@pytest.mark.parametrize("species", (0, 1, 2))
def test_slopes_are_the_derivatives_of_the_energy(species, config):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    state, column = rough_state(config, PLANET, species, hills=200.)
    traced = jax.tree_util.tree_map(jax.numpy.asarray, state)
    gradient = jax.grad(total_energy)(traced, config, PLANET, column)
    columns = config.shape[1] * config.shape[2]

    closed = slopes(state, config, PLANET, column)
    weight, shifts = config.geometry.weight, config.geometry.shifts
    expected = closed._asdict()
    expected["wind"] = tuple(weight * .5 * (state.mass + behind(state.mass, s)) * u
                             for u, s in zip(state.wind, shifts))
    expected["w"] = interface_mass(state.mass) * state.w if config.nonhydrostatic else np.zeros(config.shape)

    assert len(expected["water"]) == species
    for name, field in expected.items():
        got = jax.tree_util.tree_leaves(getattr(gradient, name))
        for a, b in zip(got, jax.tree_util.tree_leaves(field), strict=True):
            # atol: the slopes in z of a balanced state cancel to round-off of the field's largest value
            np.testing.assert_allclose(columns * np.asarray(a), b, rtol=1e-11, atol=1e-11 * np.abs(b).max())


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
@pytest.mark.parametrize("species", (0, 1, 2))
def test_balanced_heights_leave_no_vertical_force(species, config):
    state, column = rough_state(config, PLANET, species, hills=200.)
    z = balanced_heights(state.mass, state.entropy, state.water, state.z[-1], PLANET, column)
    force = slopes(state._replace(z=z), config, PLANET, column).z
    assert np.all(np.abs(force[:-1]) < 1e-9 * PLANET.g0 * state.mass)


@pytest.mark.parametrize("species", (0, 2))
def test_heights_follow_the_ground(species):
    state, column = rough_state(CONFIGS[0], PLANET, species, hills=200.)
    ground = state.z[-1]
    z = balanced_heights(state.mass, state.entropy, state.water, ground, PLANET, column)
    raised = balanced_heights(state.mass, state.entropy, state.water, ground + 100., PLANET, column)
    np.testing.assert_array_equal(z[-1], ground)
    np.testing.assert_allclose(raised - z, 100., rtol=1e-11)
    flat = balanced_heights(state.mass, state.entropy, state.water, 50., PLANET, column)
    np.testing.assert_array_equal(flat[-1], 50.)
    assert flat.shape == state.z.shape
    assert np.all(np.diff(flat, axis=0) < 0)


@pytest.mark.parametrize("config", CONFIGS[1::2], ids=IDS[1::2])
def test_hydrostatic_energy_leaves_w_out(config):
    state, column = rough_state(config, PLANET, 1)
    moving = state._replace(w=np.full(config.shape, 3.))
    np.testing.assert_array_equal(kinetic(moving, config), kinetic(state, config))
    assert total_energy(moving, config, PLANET, column) == total_energy(state, config, PLANET, column)


def test_interface_mass_halves_the_top_layer():
    mass = np.array([2., 4., 8.])[:, None, None]
    np.testing.assert_array_equal(interface_mass(mass).ravel(), [1., 3., 6.])


@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_rough_state_is_reproducible_over_hills(config):
    state, _ = rough_state(config, PLANET, 2, hills=200.)
    again, _ = rough_state(config, PLANET, 2, hills=200.)
    np.testing.assert_array_equal(state.z, again.z)
    np.testing.assert_array_equal(state.entropy, again.entropy)
    ground = state.z[-1]
    assert ground.min() == 0. and ground.max() == 200.
    assert np.ptp(ground, axis=1).max() > 0
    assert config.shape[1] == 1 or np.ptp(ground, axis=0).max() > 0
    assert np.all(np.diff(state.z, axis=0) < 0)

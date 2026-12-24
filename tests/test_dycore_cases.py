"""The dycore's test cases, the viscosity of the density current and the linear reference for the waves."""

import numpy as np
import pytest

from climt_fv.dycore.cases.slice import bubble, density_current, diffusion, front, hill, wave
from climt_fv.dycore.config import DycoreConfig, ahead, behind, with_ends
from climt_fv.dycore.energy import balanced_heights, slopes
from climt_fv.dycore.model import tendency
from climt_fv.dycore.motion import motion
from climt_fv.dycore.sources import source_rates
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import pressure_temperature, sigma
from climt_fv.planet import Planet
from tests.dycore_helpers import rough_state

PLANET = Planet.earth()
LENGTH = 1.6e5      # of the waves' box, m
DEPTH = 287. * 250. / 9.81 * np.log(4.)     # of the waves' air, m


# ------------------------------------------------------------------ the linear reference


@pytest.fixture
def linear_waves():
    pytest.importorskip("scipy")
    from tests.reference import linear_waves as module
    return module


@pytest.mark.parametrize("hydrostatic", (True, False))
@pytest.mark.parametrize("wavelength", (2e5, 4e3))
def test_the_reference_has_no_growing_mode(linear_waves, wavelength, hydrostatic):
    *_, least = linear_waves.evolve(2 * np.pi / wavelength, np.ones(64), 0., 250., 1e5, 2.5e4, hydrostatic, 24)
    assert least > -1e-12       # smallest over largest squared frequency


@pytest.mark.parametrize("wavelength", (2e5, 4e3))
def test_the_fastest_hydrostatic_wave_of_the_reference(linear_waves, wavelength):
    k = 2 * np.pi / wavelength
    *_, omega, _ = linear_waves.evolve(k, np.ones(64), 0., 250., 1e5, 2.5e4, True, 24)
    assert omega.max() / k == pytest.approx(246.537, rel=1e-5)


@pytest.mark.parametrize("hydrostatic", (True, False))
def test_the_reference_returns_its_start(linear_waves, hydrostatic):
    z = np.linspace(0, DEPTH, 41)
    start = linear_waves.solve(linear_waves.bubble, LENGTH, 0., z, 160, hydrostatic=hydrostatic)
    exact = linear_waves.bubble((np.arange(160) + .5) * 1e3, (z / DEPTH)[:, None])
    np.testing.assert_allclose(start[0], exact, rtol=0, atol=1e-12)
    assert np.abs(start[1]).max() == 0 == np.abs(start[2]).max()


# ------------------------------------------------------------------ the cases


def temperature(state, planet):
    return pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], planet)


def test_wave():
    config, planet, column, state = wave(10)
    assert config.shape == (10, 1, 160) and config.spacing == 1e3 and config.nonhydrostatic
    assert column.p_top == 2.5e4 and column.shares.sum() == pytest.approx(1)
    depth = state.z[0] - state.z[-1]
    np.testing.assert_allclose(depth, DEPTH, rtol=2e-3)     # the layers' pressure is the mean of their interfaces'
    assert (state.wind[0] == 20.).all() and not state.w.any()
    _, T = temperature(state, planet)
    x = (np.arange(160) + .5) * 1e3
    s = (np.arange(10)[::-1] + .5) / 10
    want = 250 + .01 * np.sin(np.pi * s)[:, None] / (1 + ((x - 8e4) / 5e3)**2)
    np.testing.assert_allclose(T[:, 0], want, rtol=0, atol=1e-10)
    assert not wave(10, nonhydrostatic=False)[0].nonhydrostatic


@pytest.mark.parametrize("nonhydrostatic", (True, False))
@pytest.mark.parametrize("nz, bar", ((10, 1.25 * 6.7e-3), (20, 1.25 * 2.1e-3), (40, 1.25 * 5.9e-4)))
def test_rest_over_a_hill_with_a_lapse_rate(nz, bar, nonhydrostatic):
    """The false acceleration of docs/vertical_slice.md, section 4, for 6.5 K/km."""
    config, planet, column, state = hill(nz, lapse=6.5e-3, nonhydrostatic=nonhydrostatic)
    _, T = temperature(state, planet)
    p, _ = temperature(state, planet)
    np.testing.assert_allclose(T, 288 * (p / 1e5)**(planet.r_dry * 6.5e-3 / planet.g0), rtol=2e-3)
    rates, _ = motion(state, slopes(state, config, planet, column), 0 * state.mass, config, planet, column)
    assert np.abs(rates.wind[0]).max() < bar


def test_density_current():
    config, planet, column, state = density_current(400.)
    assert config.shape == (16, 1, 128) and config.spacing == 400.
    np.testing.assert_allclose(state.z[0] - state.z[-1], 6400., rtol=0, atol=150.)     # the cold air is shallower
    p, T = temperature(state, planet)
    theta = T * (p / 1e5)**(-planet.r_dry / planet.cp_dry) - 300
    assert theta.max() == pytest.approx(0, abs=1e-10) and -17 < theta.min() < -16       # -15 K in temperature
    np.testing.assert_allclose(theta, theta[:, :, ::-1], rtol=0, atol=1e-10)


def test_front_is_where_the_lowest_layer_is_1_k_colder():
    config, planet, column, state = density_current(400.)
    p, _ = temperature(state, planet)
    x = (np.arange(128) + .5) * 400. - 25600.
    theta = 300 - 4 * np.clip((1e4 - np.abs(x)) / 4e3, 0, 1)     # -1 K at |x| = 9000 m
    T = theta * (p / 1e5)**(planet.r_dry / planet.cp_dry)
    state = state._replace(entropy=state.mass * sigma(T, p, state.mass, (), planet))
    assert front(state, config, planet) == pytest.approx(9000., abs=1e-6)
    with pytest.raises(ValueError, match="no front"):
        front(state, config, planet, theta=250.)


@pytest.mark.parametrize("lattice", (None, "squares", "hexagons"))
def test_bubble(lattice):
    config, planet, column, state = bubble(500., excess=3., lattice=lattice)
    side = 500. * np.sqrt(np.sqrt(3) / 2) if lattice == "hexagons" else 500.
    n = round(1e4 / side)
    assert config.shape == (round(6e3 / side), 1 if lattice is None else n, n)
    assert config.lattice == (lattice or "squares") and state.water == ()
    p, T = temperature(state, planet)
    excess = T * (p / 1e5)**(-planet.r_dry / planet.cp_dry) - 300
    assert excess.min() == pytest.approx(0, abs=1e-10) and 2.5 < excess.max() < 3.5     # excess is in temperature


def test_bubbles_of_squares_and_hexagons_hold_the_same_heat():
    heat = []
    for lattice in ("squares", "hexagons"):
        config, planet, column, state = bubble(250., lattice=lattice)
        p, T = temperature(state, planet)
        excess = T * (p / 1e5)**(-planet.r_dry / planet.cp_dry) - 300
        heat.append((state.mass * excess).sum(axis=0).mean() * (config.shape[2] * (
            250. * (np.sqrt(np.sqrt(3) / 2) if lattice == "hexagons" else 1)))**2)
    assert heat[1] == pytest.approx(heat[0], rel=.01)


def test_bubble_with_water():
    config, planet, column, state = bubble(500., humidity=.01)
    vapour, condensate = state.water
    np.testing.assert_allclose(vapour, .01 * state.mass, rtol=1e-12)
    assert not condensate.any()
    np.testing.assert_allclose(state.z, balanced_heights(state.mass, state.entropy, state.water, 0., planet, column))


# ------------------------------------------------------------------ viscosity


def prototype_diffusion(state, planet, viscosity, d):
    """The rates of u, entropy and w of the slice prototype (evidence/2026-12-24-slice/slice_runs.py)."""
    p, T = temperature(state, planet)
    dz = state.z[:-1] - state.z[1:]
    shift = (0, 1)
    exner = (p / 1e5)**(planet.r_dry / planet.cp_dry)

    def spread(f, mass, depth):
        x = viscosity * .5 * (mass + behind(mass, shift)) * (f - behind(f, shift)) / d
        rho = (mass[1:] + mass[:-1]) / (depth[1:] + depth[:-1])
        z = with_ends(viscosity * rho * (f[:-1] - f[1:]) / (.5 * (depth[1:] + depth[:-1])))
        return (ahead(x, shift) - x) / d + z[:-1] - z[1:]

    M_u = .5 * (state.mass + behind(state.mass, shift))
    u = spread(state.wind[0], M_u, .5 * (dz + behind(dz, shift))) / M_u
    entropy = planet.cp_dry * exner / T * spread(T / exner, state.mass, dz)
    M_w = .5 * np.concatenate([state.mass[:1], state.mass[1:] + state.mass[:-1]])
    full = np.concatenate([state.w, 0 * state.w[:1]])
    flux = viscosity * state.mass / dz * (full[:-1] - full[1:]) / dz
    x = viscosity * .5 * (M_w + behind(M_w, shift)) * (state.w - behind(state.w, shift)) / d
    w = ((ahead(x, shift) - x) / d + np.concatenate([0 * flux[:1], flux[:-1]]) - flux) / M_w
    return u, entropy, w


@pytest.mark.parametrize("nonhydrostatic", (True, False))
def test_diffusion_is_the_prototypes(nonhydrostatic):
    config = DycoreConfig((6, 1, 8), 500., nonhydrostatic=nonhydrostatic)
    state, column = rough_state(config, PLANET, 0, hills=200.)
    sources = diffusion(75.)(state, 0., config, PLANET, column)
    rates = source_rates(sources, state, slopes(state, config, PLANET, column), config)
    u, entropy, w = prototype_diffusion(state, PLANET, 75., 500.)
    np.testing.assert_allclose(rates.wind[0], u, rtol=0, atol=1e-13 * np.abs(u).max())
    np.testing.assert_allclose(rates.entropy, entropy, rtol=0, atol=1e-11 * np.abs(entropy).max())
    np.testing.assert_allclose(rates.w, w if nonhydrostatic else 0 * w, rtol=0, atol=1e-13 * np.abs(w).max())
    assert not sources.mass.any() and not np.abs(rates.mass).any()


@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
def test_diffusion_damps_a_wave_at_its_rate(lattice):
    """theta' = cos(k x) in layers of equal depth decays at viscosity k^2, to second order in the spacing."""
    n, d, viscosity = 32, 100., 75.
    config = DycoreConfig((4, n, n), d, lattice)
    nz = config.shape[0]
    x = (np.arange(n) + .5 * (lattice == "hexagons") * np.arange(n)[:, None]) * d + 0 * np.arange(n)[:, None]
    k = 4 * np.pi / (n * d)      # periodic on the rhombus of hexagons too
    theta = 300 + np.cos(k * x) * np.ones((nz, 1, 1))
    column = Column(2e4, np.full((nz, 1, 1), 1 / nz))
    mass, z = np.ones(config.shape) * 1e3, np.arange(nz, -1, -1)[:, None, None] * 500. * np.ones((1, n, n))
    p = 5e4
    T = theta * (p / 1e5)**(PLANET.r_dry / PLANET.cp_dry)
    entropy = mass * sigma(T, p, mass, (), PLANET)
    # the pressure of a layer follows from its depth: take the depth that gives p
    z = z / 500. * mass[0] * PLANET.r_dry * T[0] / p
    zero = np.zeros(config.shape)
    state = DycoreState(tuple(zero for _ in config.geometry.shifts), mass, entropy, (), z, zero)
    rates = source_rates(diffusion(viscosity)(state, 0., config, PLANET, column), state,
                         slopes(state, config, PLANET, column), config)
    change = rates.entropy / mass / PLANET.cp_dry * theta
    np.testing.assert_allclose(change[1], -viscosity * k**2 * np.cos(k * x), rtol=0, atol=2e-2 * viscosity * k**2)


def test_diffusion_is_one_function_per_viscosity():
    assert diffusion(75.) is diffusion(75)
    assert diffusion(75.) is not diffusion(50.)


def test_diffusion_refuses_water():
    config, planet, column, state = bubble(500., humidity=.01)
    with pytest.raises(ValueError, match="dry air"):
        tendency(state, config, planet, column, diffusion(75.)(state, 0., config, planet, column))

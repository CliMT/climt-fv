"""The state after an amount has condensed at once: its energy stays for any amount, and saturation makes entropy."""

import numpy as np
import pytest

from climt_fv.benard.physics import saturation_pressure
from climt_fv.dycore import Column, DycoreConfig, DycoreState, balanced_heights, thermo, totals
from climt_fv.dycore.sources import condensed
from tests.benard_box_helpers import PARAMS
from tests.cloud_physics import condense

PLANET = PARAMS.planet
BOTH = pytest.mark.parametrize("hydrostatic", (False, True))


def moist_air(hydrostatic, rain=True, seed=0):
    """(config, state, column): layers of 220 to 310 K, of humidity 0.3 to 1.3, half of them with up to 5 g/kg of cloud
    and with or without rain, at rest."""
    config = DycoreConfig((8, 20, 25), 1e3, hydrostatic=hydrostatic)
    k = np.random.default_rng(seed)
    p_i = np.linspace(2e4, 1e5, 9)[:, None, None]
    p = .5 * (p_i[1:] + p_i[:-1]) + np.zeros(config.shape)
    mass = np.diff(p_i, axis=0) / PLANET.g0 + np.zeros(config.shape)
    T = np.linspace(225., 305., 8)[:, None, None] + k.uniform(-5, 5, config.shape)
    e = k.uniform(.3, 1.3, config.shape) * saturation_pressure(T, "cloudy", PARAMS)
    q = PLANET.r_dry / PLANET.r_vap * e / (p - (1 - PLANET.r_dry / PLANET.r_vap) * e)
    cloud = np.maximum(k.uniform(-5e-3, 5e-3, config.shape), 0.)
    water = (mass * q, mass * cloud, mass * (k.uniform(0, 3e-3, config.shape) if rain else 0.))
    entropy = mass * thermo.sigma(T, p, mass, water, PLANET)
    column = Column(2e4, np.full((8, 1, 1), 1 / 8))
    z = balanced_heights(mass, entropy, water, 0., PLANET, column)
    still = np.zeros(config.shape)
    return config, DycoreState((still, still), mass, entropy, water, z, still), column


def air_of(state):
    """(p, T, depth) of the layers."""
    depth = state.z[:-1] - state.z[1:]
    return *thermo.pressure_temperature(state.mass, state.entropy, state.water, depth, PLANET), depth


def to_condense(state, hydrostatic, params=PARAMS):
    p, T, depth = air_of(state)
    return condense(state.mass, *state.water, T, p, depth, hydrostatic, params)


def humidity(state):
    p, T, _ = air_of(state)
    R = thermo.mixture(state.mass, state.water, PLANET)[0]
    return state.water[0] / state.mass * PLANET.r_vap / R * p / saturation_pressure(T, "cloudy", PARAMS)


def entropy_of(state):
    """The entropy of the layers up to a constant, J/kg/K, with the mixing of dry air and vapour and the constant of
    the vapour that the state's ``entropy`` leaves out."""
    q, r_c = state.water[0] / state.mass, sum(state.water[1:]) / state.mass
    dry, R = 1 - q - r_c, thermo.mixture(state.mass, state.water, PLANET)[0]
    constant = PLANET.latent_ref / PLANET.t_ref + PLANET.r_vap * np.log(PARAMS.e_ref / PLANET.p_ref)
    return (state.entropy / state.mass - dry * PLANET.r_dry * np.log(dry * PLANET.r_dry / R)
            - q * PLANET.r_vap * np.log(q * PLANET.r_vap / R) + q * constant)


@BOTH
def test_any_amount_keeps_the_energy(hydrostatic):
    config, state, column = moist_air(hydrostatic)
    share = np.random.default_rng(1).uniform(-1, .9, config.shape)
    amount = np.where(share < 0, share * state.water[1], share * state.water[0])
    after = condensed(amount, state, config, PLANET, column, into=1)
    got, want = (totals(s, config, PLANET, column).energy for s in (after, state))
    assert got == pytest.approx(want, rel=1e-13)
    assert abs(air_of(after)[1] - air_of(state)[1]).max() > 10.
    np.testing.assert_array_equal(after.water[2], state.water[2])
    np.testing.assert_allclose(sum(after.water), sum(state.water), rtol=1e-14)
    if not hydrostatic:                 # and each layer its own
        def internal(s):
            _, T, _ = air_of(s)
            h = thermo.enthalpies(T, PLANET)
            dry = s.mass - sum(s.water)
            R = thermo.mixture(s.mass, s.water, PLANET)[0]
            return dry * h[0] + s.water[0] * h[1] + sum(s.water[1:]) * h[2] - s.mass * R * T
        np.testing.assert_allclose(internal(after), internal(state), rtol=1e-12)
        np.testing.assert_array_equal(after.z, state.z)


@pytest.mark.parametrize("rain", (False, True))
@BOTH
def test_condense_leaves_saturated_air_or_no_cloud_and_makes_entropy(hydrostatic, rain):
    config, state, column = moist_air(hydrostatic, rain)
    after = condensed(to_condense(state, hydrostatic), state, config, PLANET, column, into=1)
    H, cloudy = humidity(after), after.water[1] > 0
    assert .2 < cloudy.mean() < .9
    np.testing.assert_allclose(H[cloudy], 1., rtol=1e-12)
    assert H[~cloudy].max() <= 1 + 1e-12 and after.water[1].min() >= 0
    if not hydrostatic:                 # balancing the heights keeps pressure and entropy of each layer too
        assert (entropy_of(after) - entropy_of(state)).min() >= -1e-12
    assert (entropy_of(after) - entropy_of(state)).max() > .5
    again = to_condense(after, hydrostatic)
    assert abs(again / state.mass).max() < 1e-15


@BOTH
def test_nothing_to_condense_changes_no_bit(hydrostatic):
    config, state, column = moist_air(hydrostatic)
    state = state._replace(water=(.1 * state.water[0], -1e-9 * state.mass, state.water[2]))
    if hydrostatic:
        z = balanced_heights(state.mass, state.entropy, state.water, state.z[-1], PLANET, column)
        state = state._replace(z=z)
    amount = to_condense(state, hydrostatic)
    assert (amount == 0).all()          # cloud below zero counts as none
    after = condensed(amount, state, config, PLANET, column, into=1)
    for a, b in zip((after.entropy, *after.water, after.z), (state.entropy, *state.water, state.z), strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_saturation_pressure_of_another_latent_heat_destroys_entropy():
    """The negative control. At given energy and volume saturated air has the most entropy, if the saturation pressure
    belongs to the latent heat of the dycore. One of a latent heat 3 % larger takes the air away from there."""
    config, state, column = moist_air(False)
    state = condensed(to_condense(state, False), state, config, PLANET, column, into=1)
    wrong = PARAMS._replace(planet=PLANET._replace(latent_ref=1.03 * PLANET.latent_ref))
    p, T, depth = air_of(state)
    low, high = -state.water[1], state.water[0].copy()
    for _ in range(60):                 # by bisection: ``condense`` would warm the air by the wrong latent heat too
        x = .5 * (low + high)
        warm = thermo.temperature_after(x, state.mass, state.water, T, False, PLANET)
        above = (state.water[0] - x) * PLANET.r_vap * warm / depth > saturation_pressure(warm, "cloudy", wrong)
        low, high = np.where(above, x, low), np.where(above, high, x)
    x = np.where(state.water[1] > 0, x, 0.)
    made = entropy_of(condensed(x, state, config, PLANET, column, into=1)) - entropy_of(state)
    assert made.max() < 1e-12 and made.min() < -1e-3

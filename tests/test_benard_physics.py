"""What the processes in the air of the compressible Bénard box bring."""

import warnings

import numpy as np
import pytest

from climt_fv.benard.physics import (BoxParams, air_planet, evaporation_rate, fall_speed, in_air, saturation,
                                     saturation_pressure)
from climt_fv.dycore import DycoreConfig, Planet, balanced_heights, thermo
from tests.dycore_helpers import rough_state

KINDS = ("dry", "dilute", "full")
MOIST = ("dilute", "full")
LATTICES = ("squares", "hexagons")
SPECIES = {"dry": 0, "dilute": 1, "full": 2}
PARAMS = BoxParams(Planet.earth(), e_ref=3533., exchange=.01, tau=20., t_rad=200., tau_rad=40 * 86400.,
                   slab_heat=1e6, t_ground=300.)


def make(kind, lattice="squares", params=PARAMS):
    """(state, column, config) far from balance and saturation."""
    config = DycoreConfig((6, 8, 8), 2000., lattice=lattice)
    state, column = rough_state(config, air_planet(kind, params.planet), SPECIES[kind])
    return state, column, config


def diagnostics(state, kind, params=PARAMS):
    """(depth, p, T) of the layers."""
    depth = state.z[:-1] - state.z[1:]
    p, T = thermo.pressure_temperature(state.mass, state.entropy, state.water, depth,
                                       air_planet(kind, params.planet))
    return depth, p, T


def all_finite(out, fallen):
    fields = [a for s in out.values() for a in (s.mass, *s.water, *s.momentum, s.energy, s.force_w)]
    return all(np.all(np.isfinite(a)) for a in (*fields, fallen.mass, fallen.energy, *fallen.momentum))


def test_dilute_air_gets_the_diluted_planet():
    planet = PARAMS.planet
    assert air_planet("dilute", planet) == planet.diluted()
    assert air_planet("dry", planet) == planet
    assert air_planet("full", planet) == planet


@pytest.mark.parametrize("kind", MOIST)
def test_saturation_pressure_obeys_clausius_clapeyron(kind):
    planet = PARAMS.planet
    T = np.linspace(200., 340., 15)
    step = 1e-3
    slope = (np.log(saturation_pressure(T + step, kind, PARAMS))
             - np.log(saturation_pressure(T - step, kind, PARAMS))) / (2 * step)
    latent = thermo.latent_heat(T, planet) if kind == "full" else planet.latent_ref
    np.testing.assert_allclose(slope, latent / (planet.r_vap * T**2), rtol=1e-6)
    assert saturation_pressure(planet.t_ref, kind, PARAMS) == pytest.approx(PARAMS.e_ref, rel=1e-14)


@pytest.mark.parametrize("kind", MOIST)
def test_saturation_of_ordinary_air(kind):
    state, _, _ = make(kind)
    _, p, T = diagnostics(state, kind)
    planet = PARAMS.planet
    R = thermo.mixture(state.mass, state.water, planet)[0] if kind == "full" else planet.r_dry
    np.testing.assert_allclose(saturation(p, T, state.mass, state.water, kind, PARAMS),
                               R * saturation_pressure(T, kind, PARAMS) / (planet.r_vap * p), rtol=1e-14)


def boiling(kind, params):
    """(state, column, config) of air at 320 K in balance, which boils at every level for e_ref = 1e6 Pa."""
    state, column, config = make(kind)
    planet = air_planet(kind, params.planet)
    _, p, _ = diagnostics(state, kind)
    entropy = state.mass * thermo.sigma(320., p, state.mass, state.water, planet)
    z = balanced_heights(state.mass, entropy, state.water, 0., planet, column)
    return state._replace(entropy=entropy, z=z), column, config


@pytest.mark.parametrize("kind", MOIST)
def test_boiling_air_saturates_at_one(kind):
    params = PARAMS._replace(e_ref=1e6)
    state, _, config = boiling(kind, params)
    _, p, T = diagnostics(state, kind, params)
    assert np.all(saturation_pressure(T, kind, params) >= p)
    assert np.all(saturation(p, T, state.mass, state.water, kind, params) == 1.)
    out, fallen = in_air(state, kind, config, params)
    assert all_finite(out, fallen)
    assert np.all(out["condensation"].water[0] == 0.)


@pytest.mark.parametrize("kind", MOIST)
def test_air_at_the_boiling_point_and_pure_vapour_saturate_at_one(kind):
    T = PARAMS.planet.t_ref
    mass = np.ones((1, 1, 1))
    vapour = (mass,) if kind == "dilute" else (mass, 0 * mass)
    p = np.full_like(mass, PARAMS.e_ref)        # e_s == p at t_ref
    assert np.all(saturation(p, T, mass, vapour, kind, PARAMS) == 1.)
    assert np.all(saturation(.5 * p, T, mass, vapour, kind, PARAMS) == 1.)
    # Below boiling: pure vapour saturates at e_s/p; dilute vapour has the gas constant of dry air.
    ratio = PARAMS.planet.r_dry / PARAMS.planet.r_vap if kind == "dilute" else 1.
    np.testing.assert_allclose(saturation(4 * p, T, mass, vapour, kind, PARAMS), ratio / 4, rtol=1e-14)


@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("kind", MOIST)
def test_a_little_negative_water_gives_no_rain_and_no_infinity(kind, lattice):
    state, _, config = make(kind, lattice)
    state = state._replace(water=tuple(-1e-6 * state.mass for _ in state.water))
    out, fallen = in_air(state, kind, config, PARAMS)
    assert all_finite(out, fallen)
    assert np.all(out["condensation"].water[0] == 0.)
    assert np.all(fallen.mass == 0.)
    if kind == "full":
        assert np.all(out["falling rain"].mass == 0.)
        assert np.all(out["rain evaporating"].water[0] == 0.)


def test_negative_vapour_does_not_speed_up_evaporation():
    params = PARAMS._replace(tau=1e6)       # the limit rain / tau binds
    state, _, config = make("full", params=params)
    state = state._replace(water=(-1e-6 * state.mass, state.water[1]))
    out, _ = in_air(state, "full", config, params)
    assert np.all(out["rain evaporating"].water[0] <= state.water[1] / params.tau)


def test_the_drops_fit():
    assert fall_speed(1e-3, 1.16) == pytest.approx(21.93 * 1e-3**.1911 * 1.16**-.380)
    assert fall_speed(0., 1.16) == fall_speed(-1e-3, 1.16) > 0.
    # Design section 6: 10 mm/h of rain at 850 hPa loses 0.6 % of itself per second in dry air.
    planet = PARAMS.planet
    content, T, p = 5.2e-4, 288., 850e2
    rate = evaporation_rate(content, p / (planet.r_dry * T), T, p, saturation_pressure(T, "full", PARAMS),
                            planet.r_vap)
    assert rate / content == pytest.approx(6e-3, rel=.1)
    assert evaporation_rate(-content, 1., T, p, 1700., planet.r_vap) == 0.


def test_the_drops_fit_in_cold_thin_air():
    content, density, T, p, e_s, r_vap = 3e-5, .5, 220., 3.2e4, 2.7, 461.5
    latent = 2.47e6
    diffusivity = (1e-7 * 220.**1.75 * (1 / 18.015 + 1 / 28.97)**.5
                   / (3.2e4 / 101325. * (13.1**(1 / 3) + 19.7**(1 / 3))**2))
    resistance = (latent / (461.5 * 220.) - 1) * latent / (.025 * 220.) + 461.5 * 220. / (diffusivity * 2.7)
    np.testing.assert_allclose(evaporation_rate(content, density, T, p, e_s, r_vap),
                               4.42e3 * 3e-5**.6742 * .5**.194 / resistance, rtol=1e-12)


@pytest.mark.jax
@pytest.mark.parametrize("kind", KINDS)
def test_traced_parameters_with_a_numpy_state(kind):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    state, _, config = make(kind)
    traced = jax.jit(lambda params: in_air(state, kind, config, params))(PARAMS)
    for one, other in zip(jax.tree.leaves(traced), jax.tree.leaves(in_air(state, kind, config, PARAMS))):
        np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lattice", LATTICES)
def test_dilute_rain_has_no_weight(lattice):
    state, _, config = make("dilute", lattice)
    out, fallen = in_air(state, "dilute", config, PARAMS)
    assert set(out) == {"radiation", "condensation"}
    one = out["condensation"]
    _, p, T = diagnostics(state, "dilute")
    q_s = saturation(p, T, state.mass, state.water, "dilute", PARAMS)
    rate = state.mass * np.maximum(state.water[0] / state.mass - q_s, 0.) / PARAMS.tau
    assert rate.max() > 0.
    np.testing.assert_allclose(one.water[0], -rate, rtol=1e-14)
    assert np.all(one.mass == 0.)
    assert all(np.all(m == 0.) for m in one.momentum)
    np.testing.assert_allclose(one.energy, PARAMS.planet.latent_ref * rate, rtol=1e-14)
    np.testing.assert_allclose(fallen.mass, rate.sum(axis=0), rtol=1e-14)
    assert np.all(fallen.energy == 0.)
    assert len(fallen.momentum) == len(state.wind)
    assert all(np.all(m == 0.) for m in fallen.momentum)


@pytest.mark.parametrize("lattice", LATTICES)
def test_condensation_moves_no_energy_and_no_mass(lattice):
    state, _, config = make("full", lattice)
    out, _ = in_air(state, "full", config, PARAMS)
    one = out["condensation"]
    _, p, T = diagnostics(state, "full")
    q_s = saturation(p, T, state.mass, state.water, "full", PARAMS)
    rate = state.mass * np.maximum(state.water[0] / state.mass - q_s, 0.) / PARAMS.tau
    assert rate.max() > 0.
    np.testing.assert_allclose(one.water[1], rate, rtol=1e-14)
    np.testing.assert_array_equal(one.water[0], -one.water[1])
    assert np.all(one.energy == 0.)
    assert np.all(one.mass == 0.)
    assert all(np.all(m == 0.) for m in one.momentum)


def test_rain_never_evaporates_faster_than_tau():
    params = PARAMS._replace(tau=200.)
    state, _, config = make("full", params=params)
    out, _ = in_air(state, "full", config, params)
    back = out["rain evaporating"].water[0]
    np.testing.assert_array_equal(out["rain evaporating"].water[1], -back)
    depth, p, T = diagnostics(state, "full")
    planet = params.planet
    R, _ = thermo.mixture(state.mass, state.water, planet)
    e_s = saturation_pressure(T, "full", params)
    H = state.water[0] / state.mass * planet.r_vap * p / (R * e_s)
    rain = state.water[1]
    drops = depth * evaporation_rate(rain / depth, state.mass / depth, T, p, e_s, planet.r_vap)
    capped = drops > rain / params.tau
    assert capped[H < 1].any() and not capped[H < 1].all() and (H >= 1).any()
    np.testing.assert_allclose(back, np.minimum(drops, rain / params.tau) * np.maximum(1 - H, 0.), rtol=1e-13)
    assert np.all(back <= rain / params.tau)
    assert np.all(back[H >= 1] == 0.)


@pytest.mark.parametrize("lattice", LATTICES)
def test_rain_falls_as_its_drops_do(lattice):
    state, _, config = make("full", lattice)
    out, fallen = in_air(state, "full", config, PARAMS)
    depth = state.z[:-1] - state.z[1:]
    rain = state.water[1]
    flux = rain / depth * fall_speed(rain / depth, state.mass / depth)
    np.testing.assert_allclose(fallen.mass, flux[-1], rtol=1e-14)
    np.testing.assert_allclose(out["falling rain"].mass[0], -flux[0], rtol=1e-14)


@pytest.mark.parametrize("lattice", LATTICES)
def test_what_falls_out_reaches_the_ground(lattice):
    state, _, config = make("full", lattice)
    out, fallen = in_air(state, "full", config, PARAMS)
    assert set(out) == {"radiation", "condensation", "rain evaporating", "falling rain"}
    water = [s for name, s in out.items() if name != "radiation"]
    for air, ground in ((sum(s.mass for s in water), fallen.mass),
                        (sum(s.energy for s in water), fallen.energy),
                        *((sum(s.momentum[i] for s in water), fallen.momentum[i])
                          for i in range(len(state.wind)))):
        assert np.abs(ground).sum() > 0.
        assert abs(air.sum() + ground.sum()) <= 1e-14 * (np.abs(air).sum() + np.abs(ground).sum())


@pytest.mark.parametrize("kind", KINDS)
def test_radiation_relaxes_the_temperature(kind):
    state, _, config = make(kind)
    out, fallen = in_air(state, kind, config, PARAMS)
    _, _, T = diagnostics(state, kind)
    _, cp = thermo.mixture(state.mass, state.water, air_planet(kind, PARAMS.planet))
    one = out["radiation"]
    np.testing.assert_allclose(one.energy, -state.mass * cp * (T - PARAMS.t_rad) / PARAMS.tau_rad, rtol=1e-14)
    assert np.all(one.mass == 0.) and all(np.all(w == 0.) for w in one.water)
    if kind == "dry":
        assert set(out) == {"radiation"}
        assert fallen.mass.shape == fallen.energy.shape == state.mass.shape[1:]
        assert np.all(fallen.mass == 0.) and np.all(fallen.energy == 0.)
        assert all(np.all(m == 0.) and m.shape == state.mass.shape[1:] for m in fallen.momentum)


@pytest.mark.parametrize("kind", KINDS)
def test_radiation_can_be_switched_off(kind):
    state, _, config = make(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out, _ = in_air(state, kind, config, PARAMS._replace(tau_rad=np.inf))
    assert np.all(out["radiation"].energy == 0.)

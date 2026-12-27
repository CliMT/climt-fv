"""What bounds a step of the compressible Bénard box, what no step may take, and which parameters it refuses."""

import numpy as np
import pytest

from climt_fv.benard import box, cases, entropy, physics
from climt_fv.benard.physics import Cloud, saturation, slab_at, slab_temperature
from climt_fv.dycore import DycoreConfig, Planet, energy, sources, thermo
from climt_fv.dycore.config import face_mean
from tests import cloud_physics
from tests.benard_box_helpers import LATTICES, PARAMS, air_planet, cloud_of, diagnostics, make, start
from tests.benard_box_helpers import physics as ground_physics


def cloudy(cloud=cloud_physics.CLOUD, cloud_params=cloud_physics.CloudParams(), **given):
    return cases.compressible_box("cloudy", cells=(6, 1, 8), depth=6e3, width=8e3, cloud=cloud,
                                  cloud_params=cloud_params, **given)


# Condensation

def excess(state, kind):
    _, p, T, _ = diagnostics(state, kind)
    return state.water[0] / state.mass - saturation(p, T, state.mass, state.water, kind, PARAMS)


@pytest.mark.parametrize("t_ground", (285., 305.))
@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("kind", ("dilute", "full"))
def test_the_limit_of_condensation_is_the_step_that_removes_the_excess(kind, hydrostatic, t_ground):
    """Condensing warms the air and raises saturation, so the excess decays several times faster than 1/tau."""
    config, column, state = start(kind, humidity=1., noise=0., hydrostatic=hydrostatic, t_ground=t_ground)
    air, planet = state.air, air_planet(kind, PARAMS.planet)
    x = 1e-6 * air.mass
    one = sources.Sources.zero(air)
    if kind == "dilute":
        one = one._replace(water=(-x,), energy=PARAMS.planet.latent_ref * x)
    else:
        one = sources.condensation(x, air)
    rates = sources.source_rates(one, air, energy.slopes(air, config.dycore, planet, column), config.dycore)
    after = air._replace(entropy=air.entropy + rates.entropy,
                         water=tuple(w + r for w, r in zip(air.water, rates.water)))
    after = physics._balanced(after, config.dycore, planet, column)
    faster = (excess(air, kind) - excess(after, kind)) / 1e-6
    assert faster.max() > 2.
    limits = box._limits(air, config, PARAMS, column)
    found, = (limit for name, limit in limits.items() if "tau" in name)
    assert found == pytest.approx(PARAMS.tau / faster.max(), rel=1e-4)


def test_a_step_at_the_limit_does_not_condense_too_much():
    params = PARAMS._replace(exchange=0., tau_rad=np.inf, tau=2.)
    config, column, state = start("full", humidity=1.05, noise=0., params=params)
    dt = box.max_stable_dt(state, config, params, column, safety=1.)
    assert dt < .5 * params.tau
    before, after = excess(state.air, "full"), excess(box.step(state, config, params, column, dt).air, "full")
    assert np.all(after > -.05 * before)


def test_air_that_boils_sets_no_limit():
    params = PARAMS._replace(e_ref=3e5, exchange=0.)        # above the pressure in every layer of 300 K
    config, column, state = start("full", humidity=.01, noise=0., lapse=0., params=params)
    limits = box._limits(state.air, config, params, column)
    assert min(limit for name, limit in limits.items() if "tau" in name) == params.tau


# Rain and cloud

def thin_rain(kind):
    """Thin layers of dry air with light rain, most of which evaporates or falls in a step of 16 s."""
    if kind == "full":
        config, params, column, state = cases.compressible_box("full", cells=(8, 1, 8), depth=8 * 46., width=8e3,
                                                               hydrostatic=True, humidity=.1, noise=0.)
    else:
        config, params, column, state = cloudy(humidity=.1, noise=0.)
    air = state.air
    depth = air.z[:-1] - air.z[1:]
    return config, params, air._replace(water=(*air.water[:-1], 1e-6 * depth))


@pytest.mark.parametrize("dt, short", ((1., False), (16., True)))
def test_no_layer_of_full_air_loses_more_rain_than_it_has(dt, short):
    config, params, air = thin_rain("full")
    out, _ = physics.in_air(air, "full", config.dycore, params, config.cloud, dt)
    free, _ = physics.in_air(air, "full", config.dycore, params, config.cloud)
    lost = -dt * (out["rain evaporating"].water[1] + out["falling rain"].water[1])[0]
    assert np.all(lost <= air.water[1][0] * (1 + 1e-14))
    if short:
        np.testing.assert_allclose(lost, air.water[1][0], rtol=1e-13)
    else:
        for name in ("rain evaporating", "falling rain"):
            np.testing.assert_array_equal(out[name].water[1], free[name].water[1])


def test_negative_vapour_evaporates_no_cloud_unasked():
    config, params, column, state = cloudy()
    vapour, cloud, rain = (np.array(water) for water in state.air.water)
    vapour[2] = -1e-6
    air = state.air._replace(water=(vapour, cloud + 1e-3, rain))
    nothing = Cloud(lambda mass, vapour, *rest: 0 * vapour, cloud_physics.rates)
    after = physics.saturated(air, "cloudy", nothing, config.dycore, params, column)
    for got, want in zip((after.entropy, *after.water), (air.entropy, *air.water)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kind", ("dry", "dilute", "full"))
def test_only_cloudy_air_comes_to_saturation(kind):
    config, column, state = start(kind)
    with pytest.raises(ValueError, match='"cloudy"'):
        physics.saturated(state.air, kind, cloud_of(kind), config.dycore, PARAMS, column)


def test_the_step_of_cloudy_air_is_that_of_the_air_that_run_starts_from():
    config, params, column, state = cloudy(humidity=1.3, noise=3.)
    dt = box.max_stable_dt(state, config, params, column, safety=1.)
    box.run(state, config, params, column, dt, 0)


# Dew

def dewy(lattice="squares", hydrostatic=False, height=0.):
    """(state, column, config, params) of "full" air over a ground 10 K below its coldest dew point."""
    state, column, config = make("full", lattice, hydrostatic)
    state = state._replace(z=state.z + height)
    return state, column, config, PARAMS._replace(t_ground=200.)


@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_dew_takes_its_own_wind_and_enthalpy_along(lattice, hydrostatic):
    """What stays behind keeps its wind and temperature, but for the height that the dew falls through."""
    state, column, config, params = dewy(lattice, hydrostatic)
    air = physics._balanced(state, config, params.planet, column)
    slab = slab_at(np.full(air.mass.shape[1:], 200.), np.zeros(air.mass.shape[1:]), "full", params)
    out, ground = ground_physics(air, slab, 1., "full", "fixed", config, params)
    dew = -ground.evaporation
    assert np.all(dew > 0)
    one = out["evaporation"]
    rates = sources.source_rates(one, air, energy.slopes(air, config, params.planet, column), config)
    for rate in rates.wind:
        np.testing.assert_allclose(rate, 0., atol=1e-18)
    _, _, T, _ = diagnostics(air, "full")
    carried = (thermo.enthalpies(T[-1], params.planet)[1] + energy.kinetic(air, config)[-1]
               + params.planet.g0 * air.z[-1])
    np.testing.assert_allclose(one.energy[-1], -dew * carried, rtol=1e-13)
    for momentum, u, shift in zip(one.momentum, air.wind, config.geometry.shifts):
        np.testing.assert_allclose(momentum[-1], -face_mean(dew[None], shift)[0] * u[-1], rtol=1e-13)


def test_dew_leaves_the_air_with_the_entropy_that_it_had():
    """So it produces only by the height that it falls through."""
    config, params, column, state = cases.compressible_box("full", cells=(8, 1, 6), depth=4e3, width=6e3, noise=0.,
                                                           surface="fixed", exchange=.01)
    params = params._replace(t_ground=270.)
    air = state.air._replace(wind=(0 * state.air.wind[0] + 5.,))
    state = state._replace(air=air)
    _, ground = ground_physics(air, state.slab, 1., "full", "fixed", config.dycore, params)
    dew = -np.mean(ground.evaporation)
    assert dew > 0
    made = entropy.terms(state, config, params, column, 1.).production["evaporation"]
    T = diagnostics(air, "full", params)[2][-1].mean()
    fall = .5 * (air.z[-2] - air.z[-1]).mean()
    assert made / dew == pytest.approx(params.planet.g0 * fall / T, rel=1e-9)


# The ground

def test_rain_does_not_warm_a_slab_for_being_high():
    config, params, column, state = cases.compressible_box("full", cells=(8, 1, 8), depth=8e3, width=8e3)
    params = params._replace(exchange=0.)
    air = state.air._replace(water=(state.air.water[0], 1e-3 * state.air.mass))
    changes = []
    for height in (0., 500.):
        raised = air._replace(z=air.z + height)
        slab = slab_at(np.full((1, 8), 300.), np.full((1, 8), 1e3), "full", params, height)
        _, ground = ground_physics(raised, slab, 1., "full", "slab", config.dycore, params)
        after = physics.Slab(slab.energy + 1e4 * ground.energy, slab.water + 1e4 * ground.water)
        changes.append(slab_temperature(after, "full", params, height) - 300.)
    np.testing.assert_allclose(changes[1], changes[0], rtol=1e-6)


# What is refused

@pytest.mark.parametrize("kind, name, value", (
    ("full", "tau", -1.), ("full", "tau", np.nan), ("dilute", "tau", 0.), ("full", "e_ref", -1.),
    ("full", "e_ref", np.inf), ("dry", "slab_heat", 0.), ("dry", "exchange", -.1), ("dry", "exchange", np.nan),
    ("dry", "tau_rad", 0.)))
def test_parameters_out_of_range_are_named(kind, name, value):
    config, column, state = start(kind)
    params = PARAMS._replace(**{name: value})
    for refuse in (lambda: box.max_stable_dt(state, config, params, column),
                   lambda: box.run(state, config, params, column, 1., 1)):
        with pytest.raises(ValueError, match=f"{name} must be"):
            refuse()


@pytest.mark.parametrize("name", ("viscosity", "prandtl", "t_lid"))
def test_plates_need_finite_numbers(name):
    config, column, state = start("dry", surface="plates")
    params = PARAMS._replace(viscosity=1., t_lid=230.)._replace(**{name: np.inf})
    with pytest.raises(ValueError, match=f"{name} must be"):
        box.max_stable_dt(state, config, params, column)


def test_parameters_that_are_not_used_are_not_checked():
    config, column, state = start("dry")
    box.max_stable_dt(state, config, PARAMS._replace(tau=-1., e_ref=-1., viscosity=np.nan, prandtl=0.), column)


def test_a_layer_whose_lid_is_below_zero_kelvin_is_refused():
    with pytest.raises(ValueError, match="contrast"):
        cases.thin_layer(1e4, contrast=1.5)


def test_entropy_is_a_switch():
    with pytest.raises(ValueError, match="entropy must be"):
        box.BoxConfig(DycoreConfig((8, 1, 8), 1e3), entropy="no")


def test_another_planet_brings_its_own_rain():
    planet = Planet.earth()._replace(g0=1.35)
    given = dict(cells=(8, 1, 8), depth=8e3, width=8e3)
    with pytest.raises(ValueError, match="cloud"):
        cases.compressible_box("full", planet=planet, **given)
    cases.compressible_box("full", planet=planet, cloud=cloud_of("full"), **given)
    cases.compressible_box("full", planet=Planet.earth(), **given)

"""Sources of mass, water, momentum and energy on the hydrostatic sphere
(docs/superpowers/specs/2026-12-28-sphere-sources-design.md)."""

import dataclasses

import numpy as np
import pytest

from climt_fv import BOUNDED, UNLIMITED
from climt_fv import angular_momentum as am
from climt_fv.dycore import sources as box_sources
from climt_fv.dycore import sphere, sphere_sources
from climt_fv.dycore.config import DycoreConfig, layer_mean
from climt_fv.dycore.energy import balanced_heights, slopes
from climt_fv.dycore.sources import Sources
from climt_fv.dycore.sphere import (SphereColumn, SphereConfig, air, from_winds, kinetic, max_stable_dt, rows_of, step,
                                    tendency, winds)
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import balanced_temperature, enthalpies, latent_heat
from tests.dycore_sphere_helpers import (PLANET, energy_rate, over_the_poles, random_sources, random_state,
                                         with_water)

both_filters = pytest.mark.parametrize("polar_filter", ("winds", "fluxes"))
AT_REST = PLANET._replace(omega=0.)


def traced(state, n=2, seed=4):
    """``state`` with ``n`` tracers."""
    ratios = np.random.default_rng(seed).random((n, *state.mass.shape))
    return state._replace(tracers=state.mass * ratios)


def arrays(state):
    return [*state[:4], *state.water, state.tracers]


def resting(levels, *, share=None, T=280., planet=AT_REST):
    """(config, state, column): air at rest over flat ground in layers of equal mass; ``share`` of it is vapour."""
    config, column = SphereConfig(levels, 4, 8), SphereColumn(1e4, np.full((levels, 1, 1), 1 / levels), 0.)
    mass = np.full(config.shape, 9e3 / levels)
    water = () if share is None else (share * mass,)
    v = np.zeros((levels, 3, 8))
    return config, from_winds(mass, 0 * mass, v, T + 0 * mass, water, config, planet, column), column


def nothing(state):
    return Sources(0., tuple(0. for _ in state.water), (0., 0.), 0., 0.)


@both_filters
@pytest.mark.parametrize("shares", ((), (.02,), (.96,), (.02, .01), (.9, .08)))
def test_rates_change_by_what_the_sources_bring(shares, polar_filter):
    config, state, column = random_state(polar_filter=polar_filter)
    k = np.random.default_rng(5)
    state = traced(with_water(state, config, column, *(q * (1 + .02 * k.random(config.shape)) for q in shares)))
    sources, area = random_sources(state), rows_of(config, PLANET).area
    rates, report = tendency(state, config, PLANET, column, sources)

    whole, size = energy_rate(state, rates, config, column)
    assert abs(whole - (sources.energy * area).sum()) <= 1e-13 * size
    turning = rates.angular_momentum * area
    assert abs(turning.sum() - report.torque - (sources.momentum[0] * area).sum()) <= 1e-13 * abs(turning).sum()
    for rate, source in zip((rates.mass, *rates.water, *rates.tracers),
                            (sources.mass, *sources.water, *sources.tracers), strict=True):
        assert abs(((rate - source) * area).sum()) <= 1e-13 * (abs(rate) * area).sum()
    whole = rates.mass.sum(0)
    assert abs(rates.mass - column.shares * whole).max() <= 1e-13 * abs(whole).max()


def test_ten_equal_layers():
    config, state, column = resting(10)
    taken = np.zeros(config.shape)
    taken[3] = -10.
    rates, report = tendency(state, config, AT_REST, column, nothing(state)._replace(mass=taken))
    down = np.array([1., 2., 3., -6., -5., -4., -3., -2., -1., 0.])
    np.testing.assert_allclose(report.down[1:], down[:, None, None] + 0 * taken, atol=1e-13 * 10)
    np.testing.assert_allclose(rates.mass, -1. + 0 * taken, atol=1e-13 * 10)


@both_filters
def test_sources_of_nothing_change_nothing(polar_filter):
    config, state, column = random_state(water=2, polar_filter=polar_filter)
    state = traced(state)
    dt = .5 * max_stable_dt(state, config, PLANET, column)
    without = step(state, config, PLANET, column, dt)[0]
    for a, b in zip(arrays(step(state, config, PLANET, column, dt, None)[0]), arrays(without)):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(arrays(step(state, config, PLANET, column, dt, nothing(state))[0]), arrays(without)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * abs(b).max())


@both_filters
def test_a_scalar_arrives_in_every_layer(polar_filter):
    config, state, column = random_state(water=1, polar_filter=polar_filter)
    state = traced(state)
    scalars = Sources(1e-3, (2e-3,), (1e5, .1), 10., 0., (3e-4, 0.))
    full = Sources(1e-3 + 0 * state.mass, (2e-3 + 0 * state.mass,), (1e5 + 0 * state.mass, .1 + 0 * state.v),
                   10. + 0 * state.mass, 0 * state.mass, np.stack([3e-4 + 0 * state.mass, 0 * state.mass]))
    for a, b in zip(arrays(tendency(state, config, PLANET, column, scalars)[0]),
                    arrays(tendency(state, config, PLANET, column, full)[0])):
        np.testing.assert_array_equal(a, b)


@both_filters
def test_mass_that_leaves_with_the_wind_of_its_layer_changes_no_wind(polar_filter):
    """The exchange between the layers would move wind too, so all layers have the same winds here."""
    config, state, column = random_state(polar_filter=polar_filter)
    u, v = (wind[:1] + 0 * wind for wind in winds(state, config, PLANET))
    state = from_winds(state.mass, u, v, air(state, PLANET, column).T, (), config, PLANET, column)
    rows, taken = rows_of(config, PLANET), -1e-2 * np.random.default_rng(2).random(config.shape)
    spin = rows.R * (u + PLANET.omega * rows.R)
    along_v = am.v_mass(taken * rows.area) / am.v_mass(rows.area + 0 * taken) * v
    sources = Sources(taken, (), (am.u_mass(taken) * spin, along_v), 0., 0.)
    still, _ = tendency(state, config, PLANET, column)
    rates, _ = tendency(state, config, PLANET, column, sources)

    def du(rates):
        return (rates.angular_momentum - am.u_mass(rates.mass) * spin) / am.u_mass(state.mass) / rows.R

    size = abs(u).max() * (abs(taken) / state.mass).max()
    assert abs(du(rates) - du(still)).max() <= 1e-10 * size
    assert abs(rates.v - still.v).max() <= 1e-10 * size


@both_filters
def test_sources_that_take_everything_leave_nothing_below_zero(polar_filter):
    config, state, column = random_state(water=1, polar_filter=polar_filter, limiter="monotone", wind=20.,
                                         tracer_positive=True)
    state = traced(state)
    dt, rows, most = .3 * max_stable_dt(state, config, PLANET, column), rows_of(config, PLANET), state.water[0].max()
    for _ in range(10):
        u, _ = winds(state, config, PLANET)
        taken = -state.water[0] / dt
        turning = am.u_mass(taken) * rows.R * (u + PLANET.omega * rows.R)
        sources = Sources(taken, (taken,), (turning, 0.), 0., 0., -state.tracers / dt)
        state, _ = step(state, config, PLANET, column, dt, sources)
        assert state.water[0].min() >= -1e-13 * most
        assert state.tracers.min() >= 0
    sphere.run(state, config, PLANET, column, dt, 1)        # a run can start from here


@pytest.mark.parametrize("polar_filter", sphere.POLAR_FILTERS)
def test_each_tracer_keeps_its_own_choice_with_sources(polar_filter):
    """Sources take all of three tracers: each gets what it gets when all have its ``Transport``."""
    config, state, column = random_state(water=1, polar_filter=polar_filter, wind=20.)
    state, dt = traced(state), .3 * max_stable_dt(state, config, PLANET, column)
    state = state._replace(tracers=np.stack([state.tracers[0]] * 3))
    sources = nothing(state)._replace(tracers=-state.tracers / dt)

    def moved(*choices):
        return step(state, dataclasses.replace(config, tracers=choices), PLANET, column, dt, sources)[0].tracers

    choices = UNLIMITED, dataclasses.replace(BOUNDED, positive=True), BOUNDED
    together = moved(*choices)
    for n, how in enumerate(choices):
        np.testing.assert_array_equal(together[n], moved(how, how, how)[n])
    assert together[0].min() < 0 and together[1].min() >= 0


def test_longest_step_counts_the_exchange_that_sources_drive():
    config, state, column = resting(10)
    taken = np.zeros(config.shape)
    taken[3] = -10.
    sources = nothing(state)._replace(mass=taken)
    slower, longest = (max_stable_dt(state, config, AT_REST, column, sources=given) for given in (sources, None))
    np.testing.assert_allclose(1 / slower - 1 / longest, 6 / state.mass[0, 0, 0] / .8, rtol=1e-12)


@pytest.mark.parametrize("change, message", (
    (lambda s: s._replace(mass=s.mass[-1]), r"sources.mass has shape \(10, 12\).*\(6, 10, 12\)"),
    (lambda s: s._replace(momentum=(s.momentum[0],) * 2), r"momentum\[1\] has shape \(6, 10, 12\).*\(6, 9, 12\)"),
    (lambda s: s._replace(momentum=s.momentum[:1]), "wind directions"),
    (lambda s: s._replace(water=s.water * 2), "water tuples differ in length: 1 in the state, 2 in the sources"),
    (lambda s: s._replace(force_w=s.mass), "force_w must be 0"),
    (lambda s: s._replace(tracers=(0., 0.)), "for 2 tracers, but the state has 0")))
def test_sources_that_do_not_fit_are_refused(change, message):
    config, state, column = random_state(water=1)
    sources = change(random_sources(state))
    for call in (lambda: tendency(state, config, PLANET, column, sources),
                 lambda: step(state, config, PLANET, column, 1., sources),
                 lambda: max_stable_dt(state, config, PLANET, column, sources=sources)):
        with pytest.raises(ValueError, match=message):
            call()


# ------------------------------------------------------------------ makers


def rain_that_partly_evaporates(state, seed=6):
    """Condensation in the upper layers and evaporation of less than that below, kg/m2/s."""
    rate = 1e-4 * np.random.default_rng(seed).random(state.mass.shape)
    rate[4:] *= -.9
    return rate


def on_the_globe(fallen, config):
    """(mass, angular momentum, energy, push along v) of ``fallen``, summed over the globe."""
    area = rows_of(config, PLANET).area + np.zeros(config.shape[1:])
    along_x, along_v = fallen.momentum
    return ((fallen.mass * area).sum(), (along_x * area).sum(), (fallen.energy * area).sum(),
            (along_v * am.v_mass(area)).sum())


@pytest.mark.parametrize("how", ("raining_out", "falling"))
def test_rain_and_what_reaches_the_ground_close(how):
    config, state, column = random_state(water=2)
    rate = rain_that_partly_evaporates(state)
    if how == "raining_out":
        sources, fallen = sphere_sources.raining_out(rate, state, config, PLANET, column)
    else:
        flux = np.concatenate([0 * rate[:1], np.cumsum(rate, axis=0)])
        sources, fallen = sphere_sources.falling(flux, state, config, PLANET, column)
    changed = 0 if how == "raining_out" else 1
    np.testing.assert_allclose(sources.water[changed], sources.mass, rtol=0, atol=0)
    assert not sources.water[1 - changed].any()
    got = sphere_sources.brought(sources, config, PLANET)
    area = rows_of(config, PLANET).area + np.zeros(config.shape)
    push_v = (sources.momentum[1] * am.v_mass(area)).sum()
    sizes = [(abs(field) * weight).sum() for field, weight in (
        (sources.mass, area), (sources.momentum[0], area), (sources.energy, area),
        (sources.momentum[1], am.v_mass(area)))]
    for air_gets, ground_gets, size in zip((got.mass, got.angular_momentum, got.energy, push_v),
                                           on_the_globe(fallen, config), sizes, strict=True):
        assert size > 0
        assert abs(air_gets + ground_gets) <= 1e-13 * size


def test_rain_takes_the_wind_and_energy_of_the_layer_it_leaves():
    config, state, column = random_state(water=1)
    rate = np.zeros(config.shape)
    rate[2] = 1e-4 * np.random.default_rng(1).random(config.shape[1:])
    sources, fallen = sphere_sources.raining_out(rate, state, config, PLANET, column)
    at, K = air(state, PLANET, column), kinetic(state, config, PLANET)
    energy = -rate[2] * (enthalpies(at.T, PLANET)[2] + K + PLANET.g0 * at.z[1:])[2]
    np.testing.assert_allclose(sources.energy[2], energy, rtol=1e-13)
    turning = -am.u_mass(rate)[2] * (state.angular_momentum / am.u_mass(state.mass))[2]
    np.testing.assert_allclose(sources.momentum[0][2], turning, rtol=1e-12)
    np.testing.assert_allclose(fallen.mass, rate[2], rtol=1e-15)


def test_column_at_rest_is_the_boxes():
    config, state, column = resting(6, share=.3, T=np.linspace(210, 295, 6)[:, None, None])
    at = air(state, AT_REST, column)
    box, box_column = DycoreConfig(config.shape, 1e5, "squares", True), Column(1e4, column.shares)
    still = 0 * state.mass
    z = balanced_heights(state.mass, state.entropy, state.water, still[0], AT_REST, box_column)
    air_box = DycoreState((still, still), state.mass, state.entropy, state.water, z, still)
    np.testing.assert_allclose(z, at.z, rtol=1e-13)
    rate = np.array([0, 1, 2, 2, -1, 0])[:, None, None] * 1e-4 + still
    pairs = [(sphere_sources.raining_out(rate, state, config, AT_REST, column),
              box_sources.raining_out(rate, air_box, box, AT_REST)),
             ((sphere_sources.leaving(abs(rate), state, config, AT_REST, column), None),
              (box_sources.leaving(abs(rate), air_box, box, AT_REST), None)),
             ((sphere_sources.from_ground(1e-4, 300., state, config, AT_REST, column), None),
              (box_sources.from_ground(1e-4, 300., air_box, box, AT_REST), None))]
    for (ours, to_ground), (theirs, box_ground) in pairs:
        np.testing.assert_allclose(ours.energy, theirs.energy, rtol=1e-12, atol=1e-12 * abs(theirs.energy).max())
        np.testing.assert_array_equal(ours.mass, theirs.mass)
        if to_ground is not None:
            np.testing.assert_allclose(to_ground.energy, box_ground.energy, rtol=1e-12)
        u, g = 0 * state.mass, sphere.gibbs(at.T, at.p, AT_REST)
        _, heat = sphere._pushed_and_heated(sphere._fitted(ours, state, config), state, at, u, g, config, AT_REST,
                                            rows_of(config, AT_REST))
        wanted = box_sources.source_rates(theirs, air_box, slopes(air_box, box, AT_REST, box_column), box).entropy
        np.testing.assert_allclose(heat / at.T, wanted, rtol=0, atol=1e-12 * abs(wanted).max())


@both_filters
def test_evaporation_slows_the_lowest_wind(polar_filter):
    """All layers have the same winds, so that the exchange between them moves none."""
    config, state, column = random_state(water=1, polar_filter=polar_filter)
    u, v = (wind[:1] + 0 * wind for wind in winds(state, config, PLANET))
    state = from_winds(state.mass, u, v, air(state, PLANET, column).T, state.water, config, PLANET, column)
    rows, rate = rows_of(config, PLANET), 1e-3 * np.random.default_rng(2).random(config.shape[1:])
    sources = sphere_sources.from_ground(rate, 300., state, config, PLANET, column)
    still, _ = tendency(state, config, PLANET, column)
    rates, _ = tendency(state, config, PLANET, column, sources)

    def du(rates):
        spin = rows.R * (u + PLANET.omega * rows.R)
        return (rates.angular_momentum - am.u_mass(rates.mass) * spin) / am.u_mass(state.mass) / rows.R

    slowed_u = -u[-1] * am.u_mass(rate) / am.u_mass(state.mass[-1])
    slowed_v = -v[-1] * am.v_mass(rate * rows.area) / am.v_mass(state.mass[-1] * rows.area)
    for change, slowed in ((du(rates) - du(still), slowed_u), (rates.v - still.v, slowed_v)):
        np.testing.assert_allclose(change[-1], slowed, rtol=0, atol=1e-9 * abs(slowed).max())
        assert abs(change[:-1]).max() <= 1e-9 * abs(slowed).max()


@pytest.mark.parametrize("shares", ((.02,), (.9,), (.02, .006), (.6, .18)))
def test_physics_gets_its_warming_and_its_water(shares):
    config, state, column = random_state()
    state, k = with_water(state, config, column, *shares), np.random.default_rng(3)
    dT, dq = 1e-4 * k.standard_normal(config.shape), [1e-8 * k.standard_normal(config.shape) for _ in shares]
    sources = sphere_sources.from_tendencies(dT, dq, state, config, PLANET, column)
    for source, rate in zip(sources.water, dq, strict=True):
        np.testing.assert_allclose(source, state.mass * rate, rtol=1e-14)
    np.testing.assert_allclose(sources.mass, sum(sources.water), rtol=1e-14)

    at, u = air(state, PLANET, column), winds(state, config, PLANET)[0]
    push, heat = sphere._pushed_and_heated(sphere._fitted(sources, state, config), state, at, u,
                                           sphere.gibbs(at.T, at.p, PLANET), config, PLANET, rows_of(config, PLANET))
    assert abs(push).max() <= 1e-15

    def temperature(t):
        return balanced_temperature(state.mass + t * sources.mass, state.entropy + t * heat / at.T,
                                    tuple(w + t * s for w, s in zip(state.water, sources.water)), at.p, PLANET)

    warming = .5 * (temperature(1.) - temperature(-1.))
    np.testing.assert_allclose(warming, dT, rtol=0, atol=1e-8 * abs(dT).max())


@pytest.mark.parametrize("share", (.02, .9))
def test_condensation_by_physics_takes_the_energy_of_the_liquid(share):
    config, state, column = random_state()
    state = with_water(state, config, column, share)
    at, taken = air(state, PLANET, column), 1e-4 * np.random.default_rng(3).random(config.shape)
    cp = (1 - share) * PLANET.cp_dry + share * PLANET.cp_vap
    dT = latent_heat(at.T, PLANET) * taken / state.mass / cp
    got = sphere_sources.from_tendencies(dT, (-taken / state.mass,), state, config, PLANET, column)
    liquid = enthalpies(at.T, PLANET)[2] + PLANET.g0 * layer_mean(at.z) + kinetic(state, config, PLANET)
    np.testing.assert_allclose(got.energy, -taken * liquid, rtol=0, atol=1e-12 * PLANET.latent_ref * taken.max())
    gone = sphere_sources.leaving(taken, state, config, PLANET, column)
    for ours, theirs in zip((got.mass, got.energy, *got.momentum), (gone.mass, gone.energy, *gone.momentum)):
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-10 * abs(theirs).max())


def test_condensation_and_conversion_bring_nothing_from_outside():
    config, state, column = random_state(water=2)
    rate = rain_that_partly_evaporates(state)
    into_drops = sphere_sources.condensation(rate, state)
    np.testing.assert_array_equal(into_drops.water[0], -rate)
    np.testing.assert_array_equal(into_drops.water[1], rate)
    assert not any(np.any(field) for field in (into_drops.mass, into_drops.energy, *into_drops.momentum))
    back = sphere_sources.conversion(rate, state, 1, 0)
    assert not any(np.any(field) for field in sphere_sources.add(into_drops, back).water)


def test_vapour_from_the_ground_has_the_height_and_temperature_of_the_ground():
    config, state, column = random_state(water=1)
    rate, T = 1e-4 * np.random.default_rng(8).random(config.shape[1:]), 290. + column.ground / 1e3
    got = sphere_sources.from_ground(rate, T, state, config, PLANET, column)
    assert np.ptp(column.ground) > 1000
    np.testing.assert_allclose(got.energy[-1], rate * (PLANET.cp_vap * T + PLANET.g0 * column.ground), rtol=1e-13)
    assert not got.energy[:-1].any()


def test_add_and_brought():
    config, state, column = random_state(water=1)
    state, area = traced(state), rows_of(config, PLANET).area
    first, second = random_sources(state, 1), random_sources(state, 2)
    both = sphere_sources.add(first, second, sphere_sources.zero(state))
    np.testing.assert_array_equal(both.momentum[1], first.momentum[1] + second.momentum[1])
    np.testing.assert_array_equal(both.tracers, first.tracers + second.tracers)
    got = sphere_sources.brought(both, config, PLANET)
    np.testing.assert_allclose(got.angular_momentum, ((first.momentum[0] + second.momentum[0]) * area).sum())
    np.testing.assert_allclose(got.tracers, ((first.tracers + second.tracers) * area).sum((1, 2, 3)))
    one = sphere_sources.brought(nothing(state)._replace(mass=1.), config, PLANET)
    np.testing.assert_allclose(one.mass, config.levels * 4 * np.pi * PLANET.radius**2, rtol=.01)
    alone = nothing(state)._replace(momentum=(0., second.momentum[1]))
    np.testing.assert_array_equal(sphere_sources.add(alone, first).momentum[1], both.momentum[1])
    with pytest.raises(ValueError, match=r"momentum\[1\] has shape \(6, 10, 12\)"):
        sphere_sources.add(first, first._replace(momentum=(0., first.mass)))


def test_makers_refuse_what_the_state_lacks():
    config, dry, column = random_state()
    _, moist, _ = random_state(water=1)
    more = config, PLANET, column
    for call, message in ((lambda: sphere_sources.raining_out(0., dry, *more), "raining_out needs vapour"),
                          (lambda: sphere_sources.leaving(0., dry, *more), "leaving needs vapour"),
                          (lambda: sphere_sources.from_ground(0., 300., dry, *more), "from_ground needs vapour"),
                          (lambda: sphere_sources.falling(0 * dry.mass, moist, *more), "falling needs condensate"),
                          (lambda: sphere_sources.condensation(0., moist), "condensation needs condensate"),
                          (lambda: sphere_sources.conversion(0., moist, 0, 1), "conversion needs condensate"),
                          (lambda: sphere_sources.from_ground(moist.mass, 300., moist, *more), "rate must be a scalar"),
                          (lambda: sphere_sources.raining_out(moist.mass[0], moist, *more), "three-dimensional"),
                          (lambda: sphere_sources.from_tendencies(0., (), moist, *more), "dq_dt has 0 entries"),
                          (lambda: sphere_sources.from_tendencies(dry.mass[0], (0.,), moist, *more), "dT_dt must be")):
        with pytest.raises(ValueError, match=message):
            call()


# ------------------------------------------------------------------ runs


def shower(mm_per_day, vapour=.01, **options):
    """(config, planet, column, state, processes): air that turns as a solid over the poles, on a planet that does not
    turn; rain with this peak from the middle layers, half of it evaporating from the ground."""
    config, planet, column, state = over_the_poles(16, 20., levels=8, **options)
    state = from_winds(state.mass, *winds(state, config, planet), air(state, planet, column).T,
                       (vapour * state.mass,), config, planet, column)
    lat, lon = config.latitudes[:, None], config.longitudes[None]
    where = np.exp(-(lat / .4)**2 - (np.angle(np.exp(1j * (lon - 2))) / .6)**2)
    profile = np.array([0, 0, .2, .3, .3, .2, 0, 0])[:, None, None]
    rate = mm_per_day / 86400

    def processes(state, t, config, planet, column):
        rain, _ = sphere_sources.raining_out(rate * profile * where, state, config, planet, column)
        more = config, planet, column
        return sphere_sources.add(rain, sphere_sources.from_ground(.5 * rate * where, 300., state, *more))

    return config, planet, column, state, processes


def an_hour(case, dt, *, told=lambda sources: sources):
    """(gap of the energy, W/m2, relative gaps of mass, water and angular momentum) after an hour of ``case``: change
    of the globe's totals less what its processes brought. ``told`` changes what the dycore gets of them."""
    config, planet, column, state, processes = case
    at_time = {}            # by time, since ``run`` asks once more for its check of dt

    def noted(state, t, *more):
        sources = processes(state, t, *more)
        at_time[t] = sphere_sources.brought(sources, config, planet)
        return told(sources)

    end = sphere.run(state, config, planet, column, dt, round(3600 / dt), processes=noted).state
    gained = at_time.values()
    before, after = (sphere.totals(one, config, planet, column) for one in (state, end))
    globe = (rows_of(config, planet).area * np.ones(config.shape[1:])).sum()
    energy = after.kinetic + after.rest - before.kinetic - before.rest - dt * sum(one.energy for one in gained)
    # the solid turning about an axis in the equator has no angular momentum about the pole: scale it by its size
    scale = before.mass * planet.radius * 20.
    return energy / globe / 3600, (
        abs(after.mass - before.mass - dt * sum(one.mass for one in gained)) / before.mass,
        abs(after.water[0] - before.water[0] - dt * sum(one.water[0] for one in gained)) / before.water[0],
        abs(after.wind - before.wind - dt * sum(one.angular_momentum for one in gained)) / scale)


@both_filters
def test_an_hour_of_rain_closes(polar_filter, monkeypatch):
    dry, wet = shower(0., polar_filter=polar_filter), shower(500., polar_filter=polar_filter)
    gaps = []
    for dt in (600., 300.):
        gap, others = an_hour(wet, dt)
        gaps.append(abs(gap - an_hour(dry, dt)[0]))
        assert max(others) <= 1e-13
    print(f"{polar_filter}: energy gap by the rain {gaps[0]:.2e} and {gaps[1]:.2e} W/m2 at 600 and 300 s")
    assert gaps[0] < 1e-3 and gaps[0] > 3 * gaps[1]

    # what it would show if the energy of the sources were left out, or if the rate of entropy, heat / T, were that of
    # the first stage for the whole step
    assert abs(an_hour(wet, 600., told=lambda s: s._replace(energy=0 * s.energy))[0]) > 10
    rule, kept = sphere._pushed_and_heated, []

    def of_the_first_stage(sources, state, at, *more):
        push, heat = rule(sources, state, at, *more)
        kept.append(heat / at.T)
        return push, kept[(len(kept) - 1) // 3 * 3] * at.T

    monkeypatch.setattr(sphere, "_pushed_and_heated", of_the_first_stage)
    assert abs(an_hour(wet, 600.)[0]) > .5


def test_a_run_refuses_a_step_too_long_for_the_first_sources():
    config, state, column = resting(10)
    taken = np.zeros(config.shape)
    taken[3] = -10.

    def processes(state, t, config, planet, column):
        return nothing(state)._replace(mass=taken)

    dt = .5 * max_stable_dt(state, config, AT_REST, column)
    sphere.run(state, config, AT_REST, column, dt, 1)
    with pytest.raises(ValueError, match=r"max_stable_dt\(state, config, planet, column, safety=1, sources=\.\.\.\)"):
        sphere.run(state, config, AT_REST, column, dt, 1, processes=processes)


def test_a_process_that_takes_more_than_a_layer_has_is_named():
    config, state, column = resting(4)

    def processes(state, t, config, planet, column):
        return nothing(state)._replace(mass=-(t > 0) * 2 * state.mass / 60.)

    with pytest.raises(FloatingPointError, match="step 3: .*process"):
        sphere.run(state, config, AT_REST, column, 60., 5, processes=processes, check_every=3)


def test_processes_act_in_the_step_and_the_forcing_after_it():
    config, planet, column, state, processes = shower(100.)
    calls = []

    def noted(state, t, *more):
        calls.append(t)
        return processes(state, t, *more)

    def forcing(state, dt, config, planet, column):
        return state._replace(v=state.v * (1 - dt / 86400))

    got = sphere.run(state, config, planet, column, 300., 1, processes=noted, forcing=forcing).state
    sources = processes(state, 0., config, planet, column)
    want = forcing(step(state, config, planet, column, 300., sources)[0], 300., config, planet, column)
    for a, b in zip(arrays(got), arrays(want), strict=True):
        np.testing.assert_array_equal(a, b)
    assert set(calls) == {0.}
    calls.clear()
    sphere.run(state, config, planet, column, 300., 0, processes=noted)
    assert not calls
    sphere.run(state, config, planet, column, 300., 3, processes=noted)
    assert calls[-3:] == [0., 300., 600.]


# ------------------------------------------------------------------ from the review of the branch


def test_makers_know_each_of_three_waters():
    config, state, column = random_state(water=3)
    rate, more = 1e-4 * np.random.default_rng(3).random(config.shape), (config, PLANET, column)
    flux = np.concatenate([0 * rate[:1], np.cumsum(rate, axis=0)])
    rain = sphere_sources.falling(flux, state, *more, which=2)[0]
    assert not rain.water[0].any() and not rain.water[1].any() and rain.water[2].any()
    # what is said to cross the lid is not read
    lid = sphere_sources.falling(flux + np.eye(7)[0][:, None, None], state, *more, which=2)[0]
    np.testing.assert_array_equal(lid.mass, rain.mass)
    cloud = sphere_sources.condensation(rate, state, into=2)
    assert not cloud.water[1].any() and cloud.water[2].any()
    gone = sphere_sources.leaving(rate, state, *more)
    assert gone.water[0].any() and not gone.water[1].any() and not gone.water[2].any()
    got = sphere_sources.from_tendencies(0., (0., 0., -rate / state.mass), state, *more)
    liquid = enthalpies(air(state, PLANET, column).T, PLANET)[2] + kinetic(state, config, PLANET)
    liquid = liquid + PLANET.g0 * layer_mean(air(state, PLANET, column).z)
    np.testing.assert_allclose(got.energy, -rate * liquid, rtol=1e-12)
    for call in (lambda: sphere_sources.falling(flux, state, *more), lambda: sphere_sources.condensation(rate, state)):
        with pytest.raises(ValueError, match="2 condensates: say which one"):
            call()


@both_filters
def test_the_report_and_the_step_limit_with_sources(polar_filter):
    """The report's heat is that of the motion: sources that bring energy alone do not change it."""
    config, state, column = random_state(polar_filter=polar_filter)
    warm, taken = nothing(state)._replace(energy=100.), np.zeros(config.shape)
    _, without = tendency(state, config, PLANET, column)
    _, report = tendency(state, config, PLANET, column, warm)
    np.testing.assert_array_equal(report.heat, without.heat)
    taken[3] = -10.
    thin = max_stable_dt(state, config, PLANET, column, sources=nothing(state)._replace(mass=taken))
    assert thin < .9 * max_stable_dt(state, config, PLANET, column)


def test_the_pair_of_rain_is_refused_with_advice():
    config, state, column = random_state(water=1)
    pair = sphere_sources.raining_out(1e-5, state, config, PLANET, column)
    for call in (lambda: tendency(state, config, PLANET, column, pair), lambda: sphere_sources.add(pair[0], pair),
                 lambda: sphere_sources.brought(pair, config, PLANET),
                 lambda: sphere.run(state, config, PLANET, column, 1., 1, processes=lambda *args: pair)):
        with pytest.raises(TypeError, match=r"\(sources, fallen\): give the first"):
            call()


def test_advice_for_the_sphere_names_what_the_sphere_has():
    config, state, column = random_state(water=1)
    with pytest.raises(ValueError, match="sphere_sources.zero"):
        tendency(state, config, PLANET, column, random_sources(state)._replace(water=()))
    with pytest.raises(ValueError, match=r"a value per row is rate\[:, None\] \+ 0 \* state.mass\[-1\]"):
        sphere_sources.from_ground(np.zeros(10), 300., state, config, PLANET, column)

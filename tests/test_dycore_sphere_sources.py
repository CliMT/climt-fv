"""Sources of mass, water, momentum and energy on the hydrostatic sphere
(docs/superpowers/specs/2026-12-28-sphere-sources-design.md)."""

import numpy as np
import pytest

from climt_fv import angular_momentum as am
from climt_fv.dycore import sphere
from climt_fv.dycore.sources import Sources
from climt_fv.dycore.sphere import (SphereColumn, SphereConfig, air, from_winds, max_stable_dt, rows_of, step, tendency,
                                    winds)
from tests.dycore_sphere_helpers import PLANET, energy_rate, random_sources, random_state, with_water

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

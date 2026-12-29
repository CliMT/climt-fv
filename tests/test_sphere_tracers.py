"""Passive tracers in the hydrostatic model and in shallow water on the sphere: the promises, and what is refused."""

import dataclasses

import numpy as np
import pytest

from climt_fv.dycore import sphere as hydrostatic
from climt_fv.dycore.cases import simple_physics
from climt_fv.dycore.cases import sphere as cases
from climt_fv.dycore.state import per_dry_air
from climt_fv.shallow_water import cases as shallow_cases
from climt_fv.shallow_water import sphere as shallow
from climt_fv.transport import BOUNDED
from tests import dycore_sphere_helpers, sphere_helpers
from tests import tracer_promises as promise
from tests.sphere_tracer_models import MODELS, hydrostatic_model, shallow_model

PLANET = dycore_sphere_helpers.PLANET
CHECKS = (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
          promise.each_as_alone, promise.never_negative, promise.limited)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__)
def test_promise(check, name):
    check(MODELS[name]()[0])


@pytest.mark.parametrize("name", MODELS)
def test_a_bad_value_stops_the_run(name):
    model, run = MODELS[name]()
    promise.bad_value(model, run)


@pytest.mark.parametrize("name", MODELS)
def test_a_tracer_is_checked_by_its_own_choice(name):
    promise.checked_by_its_own(*MODELS[name]())


def test_the_longest_step_needs_a_choice_for_each_tracer():
    config, state, column = dycore_sphere_helpers.random_state(water=0)
    flat, water, _ = sphere_helpers.random_state()
    for wrong in ((), (BOUNDED,) * 3):
        words = f"{len(wrong)} Transports.*2 tracers"
        with pytest.raises(ValueError, match=words):
            hydrostatic.max_stable_dt(state._replace(tracers=np.stack([state.mass] * 2)),
                                      dataclasses.replace(config, tracers=wrong), PLANET, column)
        with pytest.raises(ValueError, match=words):
            shallow.max_stable_dt(water._replace(tracers=np.stack([water.h] * 2)),
                                  dataclasses.replace(flat, tracers=wrong), sphere_helpers.PLANET)


@pytest.mark.parametrize("name", MODELS)
def test_uniform_stays_uniform_with_the_cut(name):
    """As long as no cell loses more than its air, so with weaker winds."""
    promise.uniform(MODELS[name](wind=5.)[0], positive=True)


@pytest.mark.parametrize("limiter", [None, "colella_sekora"])
def test_the_other_limiters_keep_the_total(limiter):
    for make in MODELS.values():
        promise.conserved(make()[0], limiter=limiter, positive=True)


@pytest.mark.parametrize("positive", [False, True])
def test_a_filter_of_the_fluxes_lets_a_tracer_leave_its_range_a_little(positive):
    """In 36 hours of 60 m/s over the poles, a cap of 1 over 0 with a sharp edge, and a smooth ring beside it. Measured:
    from -0.130 to 1.008 for the cap and from -0.051 to 1.034 for the ring; in four days the cap comes to 1.038."""
    config, planet, column, state = dycore_sphere_helpers.over_the_poles(24, 60., polar_filter="fluxes",
                                                                         tracer_positive=positive)
    lat = config.latitudes[:, None] * np.ones(config.columns)
    cap, ring = 1. * (lat > np.radians(60)), np.exp(-((lat - np.radians(70)) / .25)**2)
    state = state._replace(tracers=np.stack([cap * state.mass, ring * state.mass]))
    dt, least = float(hydrostatic.max_stable_dt(state, config, planet, column)), np.zeros(2)
    for _ in range(int(1.5 * 86400 / dt)):
        state, _ = hydrostatic.step(state, config, planet, column, dt)
        ratio = state.tracers / state.mass
        least = np.minimum(least, ratio.min((1, 2, 3)))
        assert (ratio.max((1, 2, 3)) < 1.05).all()
    print("least ratios:", least)
    assert (least == 0).all() if positive else ((least < -.01) & (least > -.15)).all()


def test_a_tracer_equal_to_the_vapour_follows_it():
    config, state, column = dycore_sphere_helpers.random_state(5, 8, 12, water=1, limiter=None, tracer_limiter=None)
    state = state._replace(tracers=state.water[0][None])
    dt = float(hydrostatic.max_stable_dt(state, config, PLANET, column))
    for _ in range(10):
        state, _ = hydrostatic.step(state, config, PLANET, column, dt)
    np.testing.assert_allclose(state.tracers[0], state.water[0], rtol=0, atol=1e-13 * abs(state.water[0]).max())


def test_tracers_in_the_totals():
    config, state, column = dycore_sphere_helpers.random_state(5, 8, 12)
    assert hydrostatic.totals(state, config, PLANET, column).tracers == ()
    sums = hydrostatic.totals(state._replace(tracers=np.stack([state.mass, 2 * state.mass])), config, PLANET, column)
    np.testing.assert_allclose(sums.tracers, [sums.mass, 2 * sums.mass], rtol=1e-14)
    config, state, _ = sphere_helpers.random_state()
    assert shallow.tracer_totals(state, config, PLANET) == ()
    area = shallow._rows(config, PLANET).area
    got = shallow.tracer_totals(state._replace(tracers=np.stack([state.h, 2 * state.h])), config, PLANET)
    np.testing.assert_allclose(got, np.array([1, 2]) * (state.h * area).sum(), rtol=1e-14)


def test_simple_physics_mixes_tracers_like_condensate():
    config, planet, column, state = cases.tropical_cyclone(12, 10)
    share = np.where(np.arange(config.levels) == config.levels - 1, 1e-3, 0.)[:, None, None]
    state = state._replace(v=state.v + 20., water=(state.water[0], share * state.mass),
                           tracers=np.stack([share * state.mass, state.mass]))
    new = simple_physics.forcing()(state, 600., config, planet, column)
    np.testing.assert_array_equal(new.tracers[0], new.water[1])
    np.testing.assert_allclose(new.tracers[1], state.mass, rtol=1e-13)


def test_per_dry_air_takes_the_state_of_the_sphere():
    _, state, _ = dycore_sphere_helpers.random_state(5, 8, 12, water=2)
    dry = state.mass - state.water[0] - state.water[1]
    np.testing.assert_allclose(per_dry_air(state._replace(tracers=.3 * dry[None])), .3, rtol=1e-13)


@pytest.mark.parametrize("module", [hydrostatic, shallow], ids=["hydrostatic", "shallow"])
def test_options_that_are_refused(module):
    args = (5, 8) if module is hydrostatic else (8,)
    assert module.SphereConfig(*args).tracers == BOUNDED
    for bad in (dict(tracer_limiter="minmod"), dict(tracer_limiter=("monotone", None)), dict(tracer_positive=1),
                dict(scalar_scheme="weno5js")):
        with pytest.raises(ValueError, match=next(iter(bad))):
            module.SphereConfig(*args, **bad)


@pytest.mark.parametrize("name", MODELS)
def test_tracers_that_are_refused(name):
    model, run = MODELS[name]()
    air = model.air(model.state)
    for wrong in (air, air[None, ..., :-1]):
        with pytest.raises(ValueError, match="tracers must have the shape"):
            run(model.state._replace(tracers=wrong))
        with pytest.raises(ValueError, match="tracers must have the shape"):
            model.step(model.state._replace(tracers=wrong), "monotone", False)


@pytest.mark.parametrize("name", MODELS)
def test_a_run_takes_any_kind_of_none_and_any_numbers(name):
    model, run = MODELS[name]()
    for nothing in ((), [], np.zeros(0), np.zeros((0, *np.shape(model.air(model.state))))):
        assert run(model.state._replace(tracers=nothing)).state.tracers == ()
    whole = np.ones((1, *np.shape(model.air(model.state))), dtype=int)
    assert run(model.state._replace(tracers=whole)).state.tracers.dtype == np.float64


@pytest.mark.parametrize("positive", [False, True])
def test_a_shallow_water_step_takes_a_list_of_tracers(positive):
    config, state, ground = sphere_helpers.random_state(wind=5., tracer_positive=positive)
    tracer = np.random.default_rng(2).random(state.h.shape)
    listed, stacked = (shallow.step(state._replace(tracers=q), config, PLANET, 60., ground)[0].tracers
                       for q in ([tracer, 2 * tracer], np.stack([tracer, 2 * tracer])))
    np.testing.assert_array_equal(listed, stacked)


def test_a_negative_tracer_is_refused_only_if_it_must_stay_positive():
    config, state, ground = sphere_helpers.random_state(10, 16)
    state = state._replace(tracers=-state.h[None])
    shallow.run(state, config, PLANET, 60., 1, ground=ground)
    with pytest.raises(ValueError, match="positive=True"):
        shallow.run(state, dataclasses.replace(config, tracer_positive=True), PLANET, 60., 1, ground=ground)


def test_shallow_water_refuses_odd_columns_only_with_tracers():
    config, state, ground = sphere_helpers.random_state(10, 15)
    shallow.step(state, config, PLANET, 60., ground)
    with pytest.raises(ValueError, match="even"):
        shallow.step(state._replace(tracers=state.h[None]), config, PLANET, 60., ground)


def _over_the_poles(scheme, depth=1., rows=24):
    """Fast shallow water that turns as a solid about an axis through the equator."""
    config = shallow.SphereConfig(rows, scalar_scheme=scheme, tracer_limiter=None)
    lat, lon = config.latitudes[:, None], config.longitudes[None]
    west, h = lon - np.pi / config.columns, np.full((rows, config.columns), depth)
    u = 40. * np.sin(lat) * np.cos(west)
    v = -40. * np.sin(lon) * np.ones((rows - 1, 1))
    return config, shallow.from_winds(h, u, v, config, PLANET)


def test_the_scheme_of_the_tracers_can_shorten_the_step():
    """RK3 allows centred6 a Courant number of 1.09, less than the sqrt(3) of the winds."""
    steps = {}
    for scheme in ("upwind3", "upwind5", "weno5z", "centred4", "centred6"):
        config, state = _over_the_poles(scheme)
        alone = shallow.max_stable_dt(state, config, PLANET)
        steps[scheme] = shallow.max_stable_dt(state._replace(tracers=state.h[None]), config, PLANET) / alone
    assert 1 >= steps["upwind3"] > steps["upwind5"] == steps["weno5z"] > steps["centred4"] > steps["centred6"] > .6
    config, state = _over_the_poles("centred6", depth=5000.)        # here the waves set the step
    assert (shallow.max_stable_dt(state, config, PLANET)
            == shallow.max_stable_dt(state._replace(tracers=state.h[None]), config, PLANET))


def test_models_are_rough_enough():
    """The cut with ``positive`` acts in both, or the promises about it prove nothing."""
    for make in (hydrostatic_model, shallow_model):
        model, _ = make()
        start = promise.with_tracers(model, promise.ratios(model))
        assert (promise.run(model, start, 3, "monotone", True).tracers
                != promise.run(model, start, 3, "monotone", False).tracers).any()


def carried_round(rows, over_the_poles, limiter="monotone", scheme="upwind3", days=1.):
    """rms error of a smooth ratio that a rigid rotation of shallow water has carried for ``days``, 30 degrees a day."""
    config, planet, ground, state = shallow_cases.steady_flow(rows, over_the_poles=over_the_poles,
                                                              tracer_limiter=limiter, scalar_scheme=scheme)
    lat, lon = np.meshgrid(config.latitudes, config.longitudes, indexing="ij")
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)

    def ratio(angle):
        """That after the turn: the start's where the water came from. The axis is z, or -x over the poles."""
        c, s = np.cos(angle), np.sin(angle)
        a, b, d = (x, y * c - z * s, z * c + y * s) if over_the_poles else (x * c + y * s, y * c - x * s, z)
        return np.exp(1.2 * a + b + .8 * d)

    state = state._replace(tracers=(ratio(0.) * state.h)[None])
    steps = int(np.ceil(days * shallow_cases.DAY / shallow.max_stable_dt(state, config, planet)))
    end = shallow.run(state, config, planet, days * shallow_cases.DAY / steps, steps, ground=ground).state
    error = end.tracers[0] / end.h - ratio(np.pi / 6 * days)
    return np.sqrt((error**2 * np.cos(lat)).sum() / np.cos(lat).sum())


@pytest.mark.parametrize("over_the_poles, limiter, scheme, at_least, at_most", [
    (False, None, "upwind3", 7, 9), (False, "monotone", "upwind3", 3.5, 9), (False, None, "upwind1", 1.7, 2.3),
    (True, None, "upwind3", 3, 9), (True, "monotone", "upwind3", 3, 9)])
def test_shallow_water_carries_a_smooth_tracer_to_the_right_place(over_the_poles, limiter, scheme, at_least, at_most):
    """The error falls by the order of the scheme when the spacing is halved; a limiter flattens the extremes."""
    coarse, fine = (carried_round(rows, over_the_poles, limiter, scheme) for rows in (16, 32))
    assert at_least < coarse / fine < at_most
    assert fine < (.07 if scheme == "upwind1" else .005)


def test_a_run_goes_on_from_where_a_forcing_took_all_of_a_tracer():
    """What a sink leaves of it is rounding, of either sign, and a run that keeps its tracers positive starts there."""
    config, state, column = dycore_sphere_helpers.random_state(6, 8, 12, water=1, wind=5.)
    config = dataclasses.replace(config, tracer_positive=True)
    dt = float(hydrostatic.max_stable_dt(state, config, PLANET, column))
    state = state._replace(tracers=np.random.default_rng(3).random((3, *state.mass.shape)) * state.mass)

    def run(state, share, steps=2):
        """``steps`` steps, after each of which a sink takes ``share`` of every tracer."""
        def sink(state, dt, *_):
            return state._replace(tracers=state.tracers - dt * (share * state.tracers / dt))
        return hydrostatic.run(state, config, PLANET, column, dt, steps, forcing=sink).state

    end = run(state, 1.)
    assert end.tracers.min() >= 0 and end.tracers.max() < 1e-9
    run(end, 1.)
    kept, config = config, dataclasses.replace(config, tracers=(config.tracers, BOUNDED, config.tracers))
    mixed = run(state, 1.)              # one that may be negative keeps what is left of it
    assert mixed.tracers[1].min() < 0 and mixed.tracers[[0, 2]].min() >= 0
    config = kept
    with pytest.raises(ValueError, match="positive=True"):         # a sink that takes more than there is still shows
        run(run(state, 1 + 1e-9, steps=1), 0.)

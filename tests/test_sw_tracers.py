"""Passive tracers in the planar shallow-water model."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.shallow_water import (
    SpongeSpec,
    SWState,
    energy,
    max_stable_dt,
    potential_enstrophy,
    rest_state,
    run,
    step,
    tendency,
    total_mass,
)
from tests import tracer_promises as promise
from tests.sw_tracer_helpers import PARAMS, model, rough

ALL = (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
       promise.each_as_alone, promise.never_negative, promise.limited)
DAMPED = replace(PARAMS, gamma_h=2e-5, sponges=(SpongeSpec("west", ((5e4, 1e-5),)),))


@pytest.mark.parametrize("check", ALL)
def test_promises(check):
    check(model())


@pytest.mark.parametrize("p", (PARAMS, replace(PARAMS, nonlinear=False), DAMPED,
                               replace(PARAMS, periodic_x=True, periodic_y=True, beta=0.)))
@pytest.mark.parametrize("positive", (False, True))
def test_uniform_stays_uniform_in_every_setting(p, positive):
    promise.uniform(model(p), positive=positive)


def test_a_bad_value_stops_the_run():
    promise.bad_value(model(), lambda state: run(state, PARAMS, max_stable_dt(PARAMS), 3))


def test_a_tracer_is_checked_by_its_own_choice():
    promise.checked_by_its_own(
        model(), lambda state, how: run(state, replace(PARAMS, tracers=how), max_stable_dt(PARAMS), 3))


def test_relaxed_water_has_the_ratio_of_its_cell():
    """At rest only the relaxation of h acts; it changes amounts with the depth and leaves the ratios alone."""
    state = rest_state(DAMPED)
    ratio = np.random.default_rng(0).random((2, *state.h.shape))
    h = 1.2 * state.h
    end = step(state._replace(h=h, tracers=h * ratio), replace(DAMPED, gprime=1e-12), 100.)[0]
    assert np.all(end.h < h)
    np.testing.assert_allclose(end.tracers / end.h, ratio, rtol=1e-6)
    assert np.all(end.tracers.sum((1, 2)) < (h * ratio).sum((1, 2)))        # the total is not kept


def test_the_cut_counts_what_the_damping_takes():
    """The damping also takes tracer that arrived during the step, so an empty cell could end below 0."""
    promise.never_negative(model(DAMPED))
    promise.never_negative(model(replace(DAMPED, gamma_h=3e-4)))


def test_the_cut_leaves_what_the_forcing_takes():
    """The forcing takes all that most cells hold, exactly; it is never cut, so the flow must leave it there."""
    p, dt = replace(PARAMS, tracer_positive=True), max_stable_dt(PARAMS)
    state = rough(PARAMS)
    amounts = state.h * promise.ratios(model(), 1)
    taken = -amounts / dt * (np.random.default_rng(4).random(state.h.shape) > .3)
    sink = SWState(0 * state.u, 0 * state.v, 0 * state.h, taken)
    end = step(state._replace(tracers=amounts), p, dt, forcing=lambda t: sink)[0].tracers
    assert end.min() >= 0       # so that a run can go on from it
    np.testing.assert_allclose(end.sum(), (amounts + dt * taken).sum(), rtol=1e-12)


def test_forcing_feeds_the_tracers():
    state = rough(PARAMS)
    ratio = promise.ratios(model())
    amounts, rate = state.h * ratio, 1e-3 * ratio[::-1]
    zero = SWState(0 * state.u, 0 * state.v, 0 * state.h)
    dt = max_stable_dt(PARAMS)
    fed = step(state._replace(tracers=amounts), PARAMS, dt, forcing=lambda t: zero._replace(tracers=rate))[0]
    np.testing.assert_allclose(fed.tracers.sum((1, 2)), (amounts + dt * rate).sum((1, 2)), rtol=1e-12)
    without = step(state._replace(tracers=amounts), PARAMS, dt, forcing=lambda t: zero)[0]
    np.testing.assert_allclose(without.tracers.sum((1, 2)), amounts.sum((1, 2)), rtol=1e-12)


def check_forcing_of_tracers(asarray=np.asarray):
    """One entry per tracer, scalar or field, in an array or a tuple; everything else is refused by name."""
    state = SWState(*(asarray(x) for x in rough(PARAMS)[:3]))
    cells, some = state.h.shape, asarray(promise.ratios(model(), 2))
    state = state._replace(tracers=state.h * some)

    def rate(given, state=state):
        forcing = SWState(0 * state.u, 0 * state.v, 0 * state.h, given)
        return tendency(state, PARAMS, forcing=lambda t: forcing)[0].tracers

    still = rate(())
    np.testing.assert_array_equal(still, tendency(state, PARAMS)[0].tracers)
    np.testing.assert_array_equal(rate(asarray(np.zeros(0))), still)
    two, field = asarray([1., 2.]), np.ones(cells)
    for given, added in ((some, some), (tuple(some), some), (two, two[:, None, None]), ((1., 2.), two[:, None, None]),
                         ((1., some[1]), np.stack([field, np.asarray(some[1])]))):
        np.testing.assert_allclose(rate(given), still + added, rtol=1e-13)
    for wrong in (1., some[0], some[:1], some[:, :1], (some[0],), (1., 2., 3.), asarray(np.ones(cells[1])),
                  (some[0], some[1].T)):
        with pytest.raises(ValueError, match="tracers of the forcing must have one entry for each of the 2 tracers"):
            rate(wrong)
    with pytest.raises(ValueError, match="each of the 0 tracers"):
        rate(some, state._replace(tracers=()))


def test_forcing_of_tracers_is_checked():
    check_forcing_of_tracers()


def test_the_flux_that_step_returns_is_still_that_of_the_water():
    state = rough(PARAMS)
    fluxes = step(state._replace(tracers=np.stack([state.h] * 2)), PARAMS, 100.)[1]
    for a, b in zip(fluxes, step(state, PARAMS, 100.)[1], strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(tendency(state, PARAMS)[1]) == 2


def test_the_diagnostics_ignore_the_tracers():
    state = rough(PARAMS)
    dye = state._replace(tracers=np.stack([state.h] * 2))
    for diagnostic in (energy, potential_enstrophy, total_mass):
        assert diagnostic(dye, PARAMS) == diagnostic(state, PARAMS) > 0


def test_run_prepares_the_tracers():
    state, dt = rough(PARAMS), max_stable_dt(PARAMS)
    dye = [np.full(state.h.shape, 2), np.full(state.h.shape, 3)]        # a list of integers
    end = run(state._replace(tracers=dye), PARAMS, dt, 4, save_every=2)
    assert end.state.tracers.dtype == np.float64 and end.snapshots.tracers.shape == (2, 2, *state.h.shape)
    assert run(state._replace(tracers=np.zeros(0)), PARAMS, dt, 2).state.tracers == ()
    with pytest.raises(ValueError, match=r"tracers must have the shape \(n, 16, 20\)"):
        run(state._replace(tracers=state.h), PARAMS, dt, 2)
    with pytest.raises(ValueError, match="positive=True"):
        run(state._replace(tracers=-state.h[None]), replace(PARAMS, tracer_positive=True), dt, 2)


@pytest.mark.parametrize("option, value", (("scalar_scheme", "upwind4"), ("scalar_scheme", "weno5js"),
                                           ("tracer_limiter", "none"),
                                           ("tracer_positive", 1)))
def test_options_are_checked(option, value):
    with pytest.raises(ValueError, match=option):
        replace(PARAMS, **{option: value})


def wave_error(n, scheme="upwind3", limiter=None):
    """Largest error of a wave that uniform water has carried once through the domain, on n cells."""
    p = replace(PARAMS, nx=n, ny=4, periodic_x=True, periodic_y=True, f0=0., beta=0., A=0., r=0., gprime=1e-6,
                scalar_scheme=scheme, tracer_limiter=limiter)
    x = np.arange(n + 1) / n * 2 * np.pi
    # means over the cells of 1 + sin(x)/2
    wave = np.broadcast_to(1 + .5 * n / (2 * np.pi) * np.diff(-np.cos(x)), (4, n))
    state = SWState(np.ones((4, n)), np.zeros((4, n)), np.full((4, n), p.H), p.H * wave[None])
    for _ in range(2 * n):
        state = step(state, p, .5 * p.Lx / n)[0]
    return np.abs(state.tracers[0] / state.h - wave).max()


def test_a_wave_comes_back_at_the_order_of_its_scheme():
    """Third order for "upwind3", second for "stable2", first for "upwind1", so the option is used and nothing else
    mixes the tracer."""
    for scheme, order in (("upwind3", 3), ("stable2", 2), ("upwind1", 1)):
        coarse, fine = wave_error(32, scheme), wave_error(64, scheme)
        assert np.log2(coarse / fine) == pytest.approx(order, abs=.25)
    assert wave_error(64) < 2e-3
    assert wave_error(64, limiter="monotone") < .02

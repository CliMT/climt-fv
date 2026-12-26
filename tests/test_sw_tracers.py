"""Passive tracers in the planar shallow-water model."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.shallow_water import SpongeSpec, SWState, max_stable_dt, rest_state, run, step, tendency
from tests import tracer_promises as promise
from tests.sw_tracer_helpers import PARAMS, model, rough

ALL = (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone, promise.never_negative,
       promise.limited)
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


def test_relaxed_water_has_the_ratio_of_its_cell():
    """At rest only the relaxation of h acts; it changes amounts with the depth and leaves the ratios alone."""
    state = rest_state(DAMPED)
    ratio = np.random.default_rng(0).random((2, *state.h.shape))
    h = 1.2 * state.h
    end = step(state._replace(h=h, tracers=h * ratio), replace(DAMPED, gprime=1e-12), 100.)[0]
    assert np.all(end.h < h)
    np.testing.assert_allclose(end.tracers / end.h, ratio, rtol=1e-6)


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
    assert end.min() >= -1e-12 * amounts.max()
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


def test_the_flux_that_step_returns_is_still_that_of_the_water():
    state = rough(PARAMS)
    fluxes = step(state._replace(tracers=np.stack([state.h] * 2)), PARAMS, 100.)[1]
    for a, b in zip(fluxes, step(state, PARAMS, 100.)[1], strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(tendency(state, PARAMS)[1]) == 2


def test_run_prepares_the_tracers():
    state, dt = rough(PARAMS), max_stable_dt(PARAMS)
    dye = [np.full(state.h.shape, 2), np.full(state.h.shape, 3)]        # a list of integers
    end = run(state._replace(tracers=dye), PARAMS, dt, 4, save_every=2)
    assert end.state.tracers.dtype == np.float64 and end.snapshots.tracers.shape == (2, 2, *state.h.shape)
    assert run(state._replace(tracers=np.zeros(0)), PARAMS, dt, 2).state.tracers == ()
    with pytest.raises(ValueError, match=r"tracers must have the shape \(n, 16, 20\)"):
        run(state._replace(tracers=state.h), PARAMS, dt, 2)
    with pytest.raises(ValueError, match="tracer_positive"):
        run(state._replace(tracers=-state.h[None]), replace(PARAMS, tracer_positive=True), dt, 2)


@pytest.mark.parametrize("option, value", (("scalar_scheme", "upwind4"), ("tracer_limiter", "none"),
                                           ("tracer_positive", 1)))
def test_options_are_checked(option, value):
    with pytest.raises(ValueError, match=option):
        replace(PARAMS, **{option: value})

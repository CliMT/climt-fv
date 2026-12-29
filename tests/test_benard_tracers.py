"""Passive tracers in the Boussinesq box."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv import Transport
from climt_fv.benard import budget, cases, max_stable_dt, run, step, tendency
from tests import tracer_promises as promise
from tests.benard_helpers import random_state
from tests.benard_tracer_helpers import CONFIG, PARAMS, SPEED, model

ALL = (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
       promise.each_as_alone, promise.never_negative, promise.limited)
MOIST = PARAMS._replace(q_lower=1., gamma=.2, alpha=3., beta=1.2)


@pytest.mark.parametrize("check", ALL)
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_promises(check, hydrostatic):
    check(model(replace(CONFIG, hydrostatic=hydrostatic)))


@pytest.mark.parametrize("config, params", ((replace(CONFIG, moist=True), MOIST),
                                            (replace(CONFIG, lower="bulk"), PARAMS._replace(exchange=.01)),
                                            (replace(CONFIG, extrapolate=("b", "winds"), slip=(True, True)), PARAMS)))
def test_promises_in_other_settings(config, params):
    for check in (promise.uniform, promise.conserved, promise.air_unchanged):
        check(model(config, params))


def test_a_tracer_is_checked_by_its_own_choice():
    dt = max_stable_dt(CONFIG, PARAMS, speed=SPEED)
    promise.checked_by_its_own(model(), lambda state, how: run(state, replace(CONFIG, tracers=how), PARAMS, dt, 3))


def test_the_strictest_of_the_tracers_sets_the_step():
    def longest(*schemes):
        return max_stable_dt(replace(CONFIG, tracers=tuple(map(Transport, schemes))), PARAMS, speed=100.)

    assert longest("upwind3", "centred6") == longest("centred6") < longest("upwind3", "upwind3")


def test_the_cut_counts_the_diffusion():
    """With nearly no wind, diffusion alone empties a cell; at the longest step it would take more than all."""
    state = random_state(CONFIG)
    still = state._replace(u=0 * state.u, v=0 * state.v, w=0 * state.w, b=0 * state.b)
    slow = PARAMS._replace(ra=10., b_lower=0., b_upper=0.)
    spike = np.zeros((1, *CONFIG.shape))
    spike[0, 4, 3, 5] = 1.
    dt = max_stable_dt(CONFIG, slow, safety=1.)
    free = step(still._replace(tracers=spike), CONFIG, slow, dt).tracers
    assert free.min() < -.01
    cut = step(still._replace(tracers=spike), replace(CONFIG, tracer_positive=True), slow, dt).tracers
    assert cut.min() >= 0
    np.testing.assert_allclose(cut.sum(), 1., rtol=1e-12)


def test_a_tracer_moves_and_diffuses_as_vapour_does():
    """Vapour that never condenses has the rate of a tracer in every cell away from the plates; through a plate vapour
    diffuses and a tracer does not."""
    config = replace(CONFIG, moist=True, tracer_limiter=None)
    params = MOIST._replace(gamma=0., alpha=0., tau=np.inf, pr=3.)      # nu is not kappa
    state = random_state(config)
    q = np.random.default_rng(3).random(config.shape)
    rate = tendency(state._replace(q=q, tracers=q[None]), config, params)
    np.testing.assert_allclose(rate.tracers[0, 1:-1], rate.q[1:-1], rtol=1e-12)
    assert np.abs(rate.tracers[0, 0] - rate.q[0]).max() > 1e-4
    np.testing.assert_allclose(rate.tracers.sum(), 0., atol=1e-10)


def test_run_prepares_the_tracers_and_the_budget_ignores_them():
    dt = max_stable_dt(CONFIG, PARAMS, speed=SPEED)
    start = random_state(CONFIG)
    dye = start._replace(tracers=[np.full(CONFIG.shape, 2), np.full(CONFIG.shape, 3)])      # integers, in a list
    end = run(dye, CONFIG, PARAMS, dt, 4, save_every=2)
    assert end.state.tracers.dtype == np.float64 and end.snapshots.tracers.shape == (2, 2, *CONFIG.shape)
    plain = run(start._replace(tracers=np.zeros(0)), CONFIG, PARAMS, dt, 4).state
    assert plain.tracers == ()
    assert budget(dye, end.state, CONFIG, PARAMS, 4 * dt) == budget(start, plain, CONFIG, PARAMS, 4 * dt)
    with pytest.raises(ValueError, match=r"tracers must have the shape \(n, 8, 6, 10\)"):
        run(start._replace(tracers=start.b), CONFIG, PARAMS, dt, 2)
    with pytest.raises(ValueError, match="positive=True"):
        run(start._replace(tracers=start.b[None]), replace(CONFIG, tracer_positive=True), PARAMS, dt, 2)


def test_a_bad_value_stops_the_run():
    promise.bad_value(model(), lambda state: run(state, CONFIG, PARAMS, max_stable_dt(CONFIG, PARAMS, speed=SPEED), 3))


def test_a_state_of_the_cases_takes_tracers():
    config, params, start = cases.rolls(1e4, levels=8)[:3]
    assert start.tracers == ()
    layer = np.zeros((1, *config.shape))
    layer[:, :2] = 1.
    end = run(start._replace(tracers=layer), config, params, max_stable_dt(config, params), 20).state
    np.testing.assert_allclose(end.tracers.sum(), layer.sum(), rtol=1e-12)
    assert end.tracers[0, 2].min() > 0


@pytest.mark.parametrize("option, value", (("tracer_limiter", "none"), ("tracer_positive", 1)))
def test_options_are_checked(option, value):
    with pytest.raises(ValueError, match=option):
        replace(CONFIG, **{option: value})

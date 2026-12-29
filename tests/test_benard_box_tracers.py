"""Passive tracers in the compressible Bénard box."""

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import pytest

from climt_fv.benard import box
from tests import tracer_promises as promise
from tests.benard_box_helpers import KINDS, PARAMS, start
from tests.test_benard_cloudy import STRONG, cloudy

ANY = (promise.conserved, promise.air_unchanged, promise.alone, promise.each_as_alone, promise.never_negative)
# only of air whose mass nothing but the wind changes: rain and vapour with weight come and go without tracer
WEIGHTLESS = (promise.uniform, promise.limited)


class Carrying(NamedTuple):
    """A ``BoxState`` with the tracers of its air beside it, where the promises look for them."""

    box: Any                # a BoxState without tracers
    tracers: Any = ()


def whole(state):
    return state.box._replace(air=state.box.air._replace(tracers=state.tracers))


def apart(state):
    return Carrying(state._replace(air=state.air._replace(tracers=())), state.air.tracers)


def with_dycore(config, **changes):
    return replace(config, dycore=replace(config.dycore, **changes))


def model(kind="full", entropy=False, wrap=lambda f: f, **options):
    """Wind, rain and a warm ground: everything that the box has moves mass."""
    config, column, state = start(kind, wind=5., rain=2e-3, noise=2., **options)
    config = replace(config, entropy=entropy)
    state = state._replace(ledger=box.zero_ledger(config))
    dt = box.max_stable_dt(state, config, PARAMS, column, safety=.6)

    def one(state, limiter, positive):
        chosen = with_dycore(config, tracers=promise.carried(limiter, positive))
        return apart(box.step(whole(state), chosen, PARAMS, column, dt))

    return promise.Model(apart(state), lambda s: s.box.air.mass, 1., wrap(one), tapered_ends=True)


@pytest.mark.parametrize("kind, check", (*(("full", check) for check in ANY),
                                         *(("dilute", check) for check in WEIGHTLESS)))
def test_promises(kind, check):
    check(model(kind))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_promises_in_every_kind(kind, hydrostatic):
    """With the entropy budget, whose numbers must not see the tracers either."""
    one = model(kind, entropy=kind != "dilute", hydrostatic=hydrostatic)
    for check in (promise.conserved, promise.air_unchanged, *(() if kind == "full" else (promise.uniform,))):
        check(one)


def test_water_with_weight_changes_the_ratio_of_a_uniform_tracer_a_little():
    """By no more than the share of the air that is water."""
    one = model("full")
    end = promise.run(one, promise.with_tracers(one, np.full((1, *one.air(one.state).shape), .7)), 5)
    change = np.max(np.abs(end.tracers / one.air(end) / .7 - 1))
    water = np.max(sum(end.box.air.water) / one.air(end))
    assert 1e-8 < change < water


def run_of(config, column, state, tracers, steps=4, **options):
    dt = box.max_stable_dt(state, config, PARAMS, column, safety=.6)
    state = state._replace(air=state.air._replace(tracers=tracers))
    return box.run(state, config, PARAMS, column, dt, steps, **options)


def test_run_prepares_the_tracers_and_the_budget_ignores_them():
    config, column, state = start("full", wind=5., rain=2e-3)
    cells = config.dycore.shape
    dye = [np.full(cells, 2), np.full(cells, 3)]            # integers, in a list
    end = run_of(config, column, state, dye, save_every=2)
    assert end.state.air.tracers.dtype == np.float64 and end.snapshots.air.tracers.shape == (2, 2, *cells)
    plain = run_of(config, column, state, np.zeros(0)).state
    assert plain.air.tracers == ()
    assert (box.budget(state, end.state, config, PARAMS, column, 1.)
            == box.budget(state, plain, config, PARAMS, column, 1.))
    with pytest.raises(ValueError, match=r"tracers must have the shape \(n, 8, 6, 6\)"):
        run_of(config, column, state, state.air.mass)
    with pytest.raises(ValueError, match="positive=True"):
        run_of(with_dycore(config, tracer_positive=True), column, state, -state.air.mass[None])


def test_a_tracer_is_checked_by_its_own_choice():
    config, column, state = start("full", wind=5., rain=2e-3, noise=2.)
    dt = box.max_stable_dt(state, config, PARAMS, column, safety=.6)

    def run(state, how):
        end = box.run(whole(state), with_dycore(config, tracers=how), PARAMS, column, dt, 3)
        return end._replace(state=apart(end.state))

    one = model("full")
    promise.checked_by_its_own(one._replace(state=apart(state)), run)


def test_a_bad_value_stops_the_run():
    config, column, state = start("full")
    bad = np.ones((2, *config.dycore.shape))
    bad[1, 2, 3, 4] = np.nan
    with pytest.raises(FloatingPointError, match="step 0: a passive tracer is not finite"):
        run_of(config, column, state, bad)


def test_with_acoustic_sub_steps():
    config, column, state = start("dilute", wind=5.)
    config = with_dycore(config, n_acoustic=4)
    ratio = np.random.default_rng(1).random((1, *config.dycore.shape))
    amounts = np.concatenate([.7 + 0 * ratio, ratio]) * state.air.mass
    end = run_of(config, column, state, amounts, 10).state.air
    np.testing.assert_allclose(end.tracers[0] / end.mass, .7, rtol=1e-12)
    np.testing.assert_allclose(end.tracers.sum((1, 2, 3)), amounts.sum((1, 2, 3)), rtol=1e-12)


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_cloudy_air_carries_tracers_that_change_nothing_else(hydrostatic):
    """Vapour that condenses, cloud that turns into rain and rain that falls leave the tracers where they are."""
    config, column, state = cloudy(with_entropy=True, wind=5., noise=2., hydrostatic=hydrostatic)
    ratio = np.random.default_rng(1).random((2, *config.dycore.shape))
    dt = box.max_stable_dt(state, config, STRONG, column, safety=.6)

    def end(tracers):
        carrying = state._replace(air=state.air._replace(tracers=tracers))
        return box.run(carrying, config, STRONG, column, dt, 5).state

    plain, tagged = end(()), end(ratio * state.air.mass)
    assert np.any(plain.air.water[1] != state.air.water[1]) and np.any(plain.ledger.rain > 0)
    for with_, without in zip(tagged.air._replace(tracers=()), plain.air._replace(tracers=())):
        np.testing.assert_array_equal(np.stack(with_) if isinstance(with_, tuple) and with_ else with_,
                                      np.stack(without) if isinstance(without, tuple) and without else without)
    np.testing.assert_allclose(tagged.air.tracers.sum((1, 2, 3)), (ratio * state.air.mass).sum((1, 2, 3)), rtol=1e-12)
    assert (box.budget(state, tagged, config, STRONG, column, 1.)
            == box.budget(state, plain, config, STRONG, column, 1.))

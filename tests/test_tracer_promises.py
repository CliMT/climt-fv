"""The promises about tracers hold for a toy model, and each fails for a toy that breaks it."""

import numpy as np
import pytest

from climt_fv import tracers
from tests import tracer_promises as promise
from tests.tracer_toy import DT, step, toy

ALL = (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
       promise.each_as_alone, promise.never_negative, promise.limited)


@pytest.mark.parametrize("check", ALL)
def test_the_toy_keeps_every_promise(check):
    check(toy())


def test_uniform_holds_with_the_cut():
    promise.uniform(toy(), positive=True)


def forgotten(state, limiter, positive):
    """Hands the tracers on unmoved."""
    return step(state, limiter, positive)._replace(tracers=state.tracers)


def lost(state, limiter, positive):
    new = step(state, limiter, positive)
    return new if tracers.none(new.tracers) else new._replace(tracers=(1 - 1e-9) * new.tracers)


def other_mass(state, limiter, positive):
    return step(state, limiter, positive, face_mass=lambda m: m)


def filled_up(state, limiter, positive):
    """Raises what is below 0 instead of cutting what leaves."""
    new = step(state, limiter, False)
    return new if tracers.none(new.tracers) or not positive else new._replace(tracers=np.maximum(new.tracers, 0))


def heavy(state, limiter, positive):
    new = step(state, limiter, positive)
    return new if tracers.none(new.tracers) else new._replace(mass=new.mass + 1e-15 * new.tracers.sum(axis=0))


def mixed_up(state, limiter, positive):
    new = step(state, limiter, positive)
    return new if tracers.none(new.tracers) else new._replace(tracers=new.tracers + 1e-14 * new.tracers.sum(axis=0))


def in_the_order_of_the_choices(state, limiter, positive):
    """Loses which tracer is which when they have different choices."""
    new = step(state, limiter, positive)
    if not isinstance(limiter, tuple):
        return new
    return new._replace(tracers=new.tracers[np.argsort([limiter.index(how) for how in limiter], kind="stable")])


def one_choice_for_all(state, limiter, positive):
    return step(state, limiter[:1] * len(limiter) if isinstance(limiter, tuple) else limiter, positive)


def uncut(state, limiter, positive):
    return step(state, limiter, False)


def unlimited(state, limiter, positive):
    return step(state, None, positive)


@pytest.mark.parametrize("broken, check", ((other_mass, promise.uniform), (forgotten, promise.conserved),
                                           (lost, promise.conserved),
                                           (filled_up, promise.conserved), (heavy, promise.air_unchanged),
                                           (mixed_up, promise.alone),
                                           (in_the_order_of_the_choices, promise.each_as_alone),
                                           (one_choice_for_all, promise.each_as_alone),
                                           (uncut, promise.never_negative),
                                           (unlimited, promise.limited)))
def test_a_toy_that_breaks_a_promise_is_found(broken, check):
    with pytest.raises(AssertionError):
        check(toy(broken))


def test_a_nan_is_found_only_by_a_run_that_looks():
    def careful(state):
        for n in range(4):
            if not tracers.finite(state.tracers):
                raise FloatingPointError(f"step {n}: a tracer is not finite (t = {n * DT})")
            state = step(state, None, False)

    promise.bad_value(toy(), careful)
    with pytest.raises(pytest.fail.Exception):
        promise.bad_value(toy(), lambda state: step(state, None, False))

    def early(state):
        if not tracers.finite(state.tracers):
            raise FloatingPointError("step 0: a tracer is not finite")
        for _ in range(3):
            state = step(state, None, False)

    with pytest.raises(pytest.fail.Exception):
        promise.bad_value(toy(), early)


def test_the_sharp_ratios_are_what_the_promises_need():
    ratio = promise.ratios(toy())
    assert ratio.shape == (3, 1, 40) and set(np.unique(ratio[:2])) == {0., 1.}
    np.testing.assert_array_equal(ratio[0] + ratio[1], 1.)

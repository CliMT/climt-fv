"""The stacked array of tracers and its options."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv import BOUNDED, SMOOTH, UNLIMITED, tracers

SHAPE = (3, 4, 5)
FIELDS = np.random.default_rng(0).random((2, *SHAPE))


@pytest.mark.parametrize("nothing", ((), [], np.zeros((0,)), np.zeros((0, *SHAPE))))
def test_no_tracers_come_in_several_kinds_and_leave_as_one(nothing):
    assert tracers.none(nothing)
    assert tracers.prepared(nothing, SHAPE, positive=True) == ()
    assert tracers.finite(nothing)


def test_each_returns_what_it_was_given_if_there_are_no_tracers():
    for nothing in ((), np.zeros((0,))):
        assert tracers.each(lambda c: 1 / 0, nothing) is nothing


def test_prepared_gives_float64_and_stacks_a_tuple():
    assert not tracers.none(FIELDS)
    for given in (FIELDS.astype(np.float32), np.ones((2, *SHAPE), dtype=int), tuple(FIELDS), list(FIELDS)):
        got = tracers.prepared(given, SHAPE)
        assert got.dtype == np.float64 and got.shape == (2, *SHAPE)
        np.testing.assert_array_equal(got, np.asarray(given))


@pytest.mark.parametrize("wrong", (FIELDS[0], FIELDS[:, :2], (FIELDS[0], FIELDS[0, :2]), 1.))
def test_prepared_refuses_another_shape_and_names_the_right_one(wrong):
    with pytest.raises(ValueError, match=r"tracers.*\(n, 3, 4, 5\)"):
        tracers.prepared(wrong, SHAPE)


def test_prepared_refuses_a_negative_tracer_only_if_it_must_stay_positive():
    field = FIELDS.copy()
    field[1, 0, 0, 0] = -1e-3
    np.testing.assert_array_equal(tracers.prepared(field, SHAPE), field)
    with pytest.raises(ValueError, match="tracer 1.*-0.001.*positive=True"):
        tracers.prepared(field, SHAPE, positive=True)


def test_a_nan_is_not_finite_and_not_taken_for_a_negative_value():
    field = FIELDS.copy()
    field[1, 2, 3, 4] = np.nan
    assert tracers.finite(FIELDS) and not tracers.finite(field)
    tracers.prepared(field, SHAPE, positive=True)


def test_each_takes_the_tracers_one_by_one_with_their_partners():
    got = tracers.each(lambda c, other: c[::-1] - 2 * other, FIELDS, FIELDS + 1)
    np.testing.assert_array_equal(got, FIELDS[:, ::-1] - 2 * (FIELDS + 1))


A, B, C = BOUNDED, SMOOTH, UNLIMITED


def test_a_function_takes_the_tracers_of_one_choice_together():
    """Its results, one array or several, come back in the order of the tracers."""
    amounts, partners, asked = np.arange(4.)[:, None], np.arange(10., 14.)[:, None], []

    def function(how, group, partner):
        asked.append((how, group[:, 0].tolist(), partner[:, 0].tolist()))
        return group + 100 * (how == B), partner

    got, partner = tracers.by_choice(function, (A, B, A, C), amounts, partners)
    assert asked == [(A, [0., 2.], [10., 12.]), (B, [1.], [11.]), (C, [3.], [13.])]
    np.testing.assert_array_equal(got[:, 0], [0., 101., 2., 3.])
    np.testing.assert_array_equal(partner, partners)
    one = tracers.by_choice(lambda how, group: 2 * group, (A, B, A, C), amounts)
    np.testing.assert_array_equal(one, 2 * amounts)


@pytest.mark.parametrize("same", (A, (A, A, A, A)))
def test_tracers_of_one_choice_are_handed_on_as_they_are(same):
    amounts = np.arange(4.)
    assert tracers.by_choice(lambda how, group: group, same, amounts) is amounts


def test_there_must_be_a_choice_for_each_tracer():
    for wrong, amounts in (((A, B), FIELDS[:1]), ((A,), ()), ((), FIELDS)):
        words = f"{len(wrong)} Transports.*{len(amounts)} tracers"
        with pytest.raises(ValueError, match=words):
            tracers.by_choice(lambda how, group: group, wrong, amounts)
        with pytest.raises(ValueError, match=words):
            tracers.prepared(amounts, SHAPE, positive=tracers.positive(wrong))
    assert tracers.by_choice(None, A, ()) == tracers.by_choice(None, (), ()) == ()


def test_only_a_tracer_that_must_stay_positive_is_refused():
    field = np.stack([FIELDS[0], -FIELDS[0]])
    kept = replace(A, positive=True)
    assert tracers.positive(kept) is True and tracers.positive((A, kept)) == (False, True)
    np.testing.assert_array_equal(tracers.prepared(field, SHAPE, positive=(True, False)), field)
    with pytest.raises(ValueError, match="tracer 1 is"):
        tracers.prepared(field, SHAPE, positive=(False, True))


def test_options_are_checked_by_name():
    tracers.check_options("monotone", True, (None, "monotone"))
    tracers.check_options(None, np.False_, (None, "monotone"))
    with pytest.raises(ValueError, match="tracer_limiter must be one of .*'monotone'.*got 'monoton'"):
        tracers.check_options("monoton", False, (None, "monotone"))
    with pytest.raises(ValueError, match="tracer_limiter"):
        tracers.check_options(["monotone"], False, (None, "monotone"))
    with pytest.raises(ValueError, match="tracer_positive must be True or False, got 1"):
        tracers.check_options(None, 1, (None, "monotone"))


def test_only_rounding_is_taken_for_nothing():
    before = np.array([[1., 1., 1., 0., -1.]])
    after = np.array([[-1e-15, -1e-13, 1e-15, -1e-30, 2.]])
    np.testing.assert_array_equal(tracers.without_rounding(after, before), [[0., -1e-13, 1e-15, -1e-30, 2.]])

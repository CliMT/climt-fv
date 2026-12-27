"""The stacked array of tracers and its options."""

import numpy as np
import pytest

from climt_fv import tracers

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
    with pytest.raises(ValueError, match="tracer 1.*-0.001.*tracer_positive"):
        tracers.prepared(field, SHAPE, positive=True)


def test_a_nan_is_not_finite_and_not_taken_for_a_negative_value():
    field = FIELDS.copy()
    field[1, 2, 3, 4] = np.nan
    assert tracers.finite(FIELDS) and not tracers.finite(field)
    tracers.prepared(field, SHAPE, positive=True)


def test_each_takes_the_tracers_one_by_one_with_their_partners():
    got = tracers.each(lambda c, other: c[::-1] - 2 * other, FIELDS, FIELDS + 1)
    np.testing.assert_array_equal(got, FIELDS[:, ::-1] - 2 * (FIELDS + 1))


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

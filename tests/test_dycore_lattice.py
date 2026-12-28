"""The dycore's configuration, its square and hexagonal lattices and the values on their faces."""

import numpy as np
import pytest

from climt_fv import CartesianGrid, face_value as library_face_value
from climt_fv.dycore.config import (
    DycoreConfig,
    _kept_slope,
    ahead,
    behind,
    face_value,
    level_value,
    tracer_levels,
    with_ends,
)
from tests.dycore_helpers import rotated, rotated_faces

SCHEMES = ("centred2", "upwind3", "upwind5", "weno5z")
LIMITERS = (None, "monotone", "colella_sekora")


def config(**kwargs):
    return DycoreConfig(**{"shape": (4, 6, 6), "spacing": 100., **kwargs})


def test_geometry_of_squares_slice_and_hexagons():
    squares = config().geometry
    assert squares.shifts == ((0, 1), (1, 0))
    assert squares.normals == ((1., 0.), (0., 1.))
    assert (squares.per_area, squares.distance, squares.weight) == (.01, 100., 1.)
    assert config(shape=(4, 1, 6)).geometry.shifts == ((0, 1),)
    assert config(shape=(4, 1, 6)).geometry.normals == ((1., 0.),)
    hexagons = config(lattice="hexagons").geometry
    assert hexagons.shifts == ((0, 1), (1, 0), (1, -1))
    assert (hexagons.per_area, hexagons.distance, hexagons.weight) == (2 / 300, 100., 2 / 3)
    # Each normal points from a cell centre to the neighbour ahead, the y index growing at 60 degrees to x.
    basis = np.array([[.5, 3**.5 / 2], [1., 0.]])  # positions of the neighbours at index steps (y, x)
    np.testing.assert_allclose(np.array(hexagons.shifts) @ basis, hexagons.normals, atol=1e-15)


def test_config_is_hashable():
    listed = config(shape=[4, 6, 6])
    assert listed.shape == (4, 6, 6)
    assert hash(listed) == hash(config())
    assert listed == config()


def test_one_limiter_serves_both_and_a_pair_is_for_entropy_and_water():
    for name in LIMITERS:
        assert config(limiter=name).limiters == (name, name)
    listed = config(limiter=["colella_sekora", "monotone"])     # as read from JSON
    assert listed.limiter == listed.limiters == ("colella_sekora", "monotone")
    assert hash(listed) == hash(config(limiter=("colella_sekora", "monotone")))
    assert config().limiters == ("colella_sekora", "monotone")
    assert config(limiter=None).limiters == (None, None)


def test_shifts_point_ahead_and_behind():
    c = np.arange(24.).reshape(2, 3, 4)
    assert ahead(c, (1, -1))[1, 0, 1] == c[1, 1, 0]
    assert behind(c, (1, -1))[1, 1, 0] == c[1, 0, 1]
    np.testing.assert_array_equal(behind(ahead(c, (1, -1)), (1, -1)), c)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("limiter", LIMITERS)
def test_face_values_are_the_librarys(scheme, limiter):
    rng = np.random.default_rng(0)
    shape = (3, 8, 9)
    c, flux = rng.standard_normal(shape), rng.standard_normal(shape)
    flux[rng.random(shape) < .2] = 0.
    grid = CartesianGrid(shape, (1., 1., 1.), (False, True, True))
    for shift, axis in (((0, 1), -1), ((1, 0), -2)):
        expected = library_face_value(c, flux, grid, axis=axis, scheme=scheme, limiter=limiter)
        np.testing.assert_array_equal(face_value(c, flux, shift, scheme, limiter), expected)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("limiter", LIMITERS)
def test_hexagons_have_three_equivalent_directions(scheme, limiter):
    shifts = config(lattice="hexagons").geometry.shifts
    rng = np.random.default_rng(2)
    c = rng.standard_normal((2, 7, 7))
    flux = [rng.standard_normal((2, 7, 7)) for _ in shifts]
    turned = rotated_faces(flux, shifts)
    value = [face_value(c, f, s, scheme, limiter) for f, s in zip(flux, shifts)]
    expected = [behind(rotated(value[2]), shifts[0]), rotated(value[0]), rotated(value[1])]     # c has no sign
    for f, s, v in zip(turned, shifts, expected):
        np.testing.assert_allclose(face_value(rotated(c), f, s, scheme, limiter), v, rtol=0, atol=1e-13)


def test_no_flux_takes_the_mean():
    c = np.random.default_rng(1).standard_normal((3, 4, 5))
    for shift in config(lattice="hexagons").geometry.shifts:
        value = face_value(c, np.zeros_like(c), shift, "upwind1")
        np.testing.assert_allclose(value, .5 * (c + behind(c, shift)), rtol=1e-15)
    value = level_value(c, np.zeros((2, 4, 5)), "upwind1")
    np.testing.assert_allclose(value, .5 * (c[:-1] + c[1:]), rtol=1e-15)


@pytest.mark.parametrize("limiter", LIMITERS)
def test_level_values_upwind_from_above_for_a_downward_flux(limiter):
    c = np.array([1., 2., 4., 8., 16.])
    np.testing.assert_allclose(level_value(c, np.ones(4), "upwind1", limiter), c[:-1], rtol=1e-15)
    np.testing.assert_allclose(level_value(c, -np.ones(4), "upwind1", limiter), c[1:], rtol=1e-15)


def interface_errors(nz, scheme, sign, levels=level_value, limiter=None):
    """Errors at the interior interfaces of layer means of sin(z), level 0 at the top."""
    z = np.linspace(2.3, .3, nz + 1)
    means = (np.cos(z[1:]) - np.cos(z[:-1])) / (z[:-1] - z[1:])
    return np.abs(levels(means, sign * np.ones(nz - 1), scheme, limiter) - np.sin(z[1:-1]))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("sign", (1, -1, 0))
def test_level_values_are_second_order_next_to_the_lid_and_the_ground(scheme, sign):
    coarse, fine = interface_errors(20, scheme, sign), interface_errors(40, scheme, sign)
    for k in (0, -1):
        assert coarse[k] / fine[k] > 3.5


@pytest.mark.parametrize("limiter", LIMITERS[1:])
@pytest.mark.parametrize("sign", (1, -1))
def test_positive_ends_change_only_the_end_layers_where_they_would_be_negative(limiter, sign):
    rng = np.random.default_rng(3)
    c, flux = rng.random((9, 4, 5)) * (rng.random((9, 4, 5)) > .4), sign * np.ones((8, 4, 5))
    plain = level_value(c, flux, "upwind3", limiter)
    positive = level_value(c, flux, "upwind3", limiter, positive_ends=True)
    end = 0 if sign > 0 else -1                                 # the end layer whose own value leaves it
    np.testing.assert_array_equal(np.delete(positive, end, 0), np.delete(plain, end, 0))
    assert np.all(positive[end][c[end] == 0] == 0) and np.any(plain[end][c[end] == 0] != 0)
    line = 3. + np.arange(9.)[:, None, None] * np.ones((1, 4, 5))
    np.testing.assert_array_equal(level_value(line, flux, "upwind3", limiter, positive_ends=True),
                                  level_value(line, flux, "upwind3", limiter))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("limiter", LIMITERS)
@pytest.mark.parametrize("sign", (1, -1))
def test_tapered_ends_keep_the_slope_of_an_end_layer_as_far_as_the_profile_goes_on(scheme, limiter, sign):
    rng = np.random.default_rng(3)
    c, flux = rng.standard_normal((9, 4, 5)), sign * np.ones((8, 4, 5))
    plain = level_value(c, flux, scheme, limiter)
    tapered = level_value(c, flux, scheme, limiter, tapered_ends=True)
    end, near, far = (0, 1, 2) if sign > 0 else (-1, -2, -3)    # the end layer whose own value leaves it
    np.testing.assert_array_equal(np.delete(tapered, end, 0), np.delete(plain, end, 0))
    kept = np.clip(2 * (c[near] - c[far]) / (c[end] - c[near]), 0, 1)
    assert np.any(kept == 0) and np.any(kept == 1) and np.any((kept > 0) & (kept < 1))
    np.testing.assert_allclose(tapered[end], c[end] + kept * (plain[end] - c[end]), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(level_value(-c, flux, scheme, limiter, tapered_ends=True), -tapered)


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("step, next_step, kept", (
    (1., 2., 1.), (2., 1., 1.), (4., 1., .5), (1., 0., 0.), (1., -1., 0.), (0., 1., 0.), (0., 0., 0.),
    (1e-160, 1e-160, 1.), (1e-160, 1e-161, 0.)))
def test_what_an_end_layer_keeps_of_its_slope(step, next_step, kept, sign):
    assert _kept_slope(sign * np.array([step]), sign * np.array([next_step]))[0] == kept


@pytest.mark.parametrize("limiter", LIMITERS)
def test_tracers_have_tapered_ends_under_the_monotone_limiter_only(limiter):
    rng = np.random.default_rng(3)
    c, flux = rng.random((9, 4, 5)), rng.standard_normal((8, 4, 5))
    np.testing.assert_array_equal(tracer_levels(c, flux, "upwind3", limiter),
                                  level_value(c, flux, "upwind3", limiter, tapered_ends=limiter == "monotone"))


@pytest.mark.parametrize("sign", (1, -1))
def test_tracers_in_a_smooth_profile_are_second_order_next_to_the_lid_and_the_ground(sign):
    coarse, fine = (interface_errors(nz, "upwind3", sign, tracer_levels, "monotone") for nz in (20, 40))
    for k in (0, -1):
        assert coarse[k] / fine[k] > 3.5


def test_ends_are_zero():
    c = np.ones((3, 2, 4))
    value = with_ends(c)
    assert value.shape == (5, 2, 4)
    assert np.all(value[[0, -1]] == 0)
    np.testing.assert_array_equal(value[1:-1], c)


@pytest.mark.parametrize("field, kwargs", (
    ("shape", {"shape": (2, 6, 6)}),
    ("shape", {"shape": (4, 6)}),
    ("shape", {"shape": (4, 0, 6)}),
    ("shape", {"shape": (4, 6.5, 6)}),
    ("shape", {"shape": (4, 1, 6), "lattice": "hexagons"}),
    ("spacing", {"spacing": 0.}),
    ("spacing", {"spacing": -1.}),
    ("spacing", {"spacing": float("nan")}),
    ("lattice", {"lattice": "triangles"}),
    ("scalar_scheme", {"scalar_scheme": "upwind7"}),
    ("momentum_scheme", {"momentum_scheme": "upwind7"}),
    ("scalar_scheme.*eps", {"scalar_scheme": "weno5js"}),
    ("momentum_scheme.*eps", {"momentum_scheme": "weno5js"}),
    ("hydrostatic must be True or False", {"hydrostatic": "no"}),
    ("hydrostatic must be True or False", {"hydrostatic": 0}),
    ("hydrostatic must be True or False", {"hydrostatic": None}),
    ("limiter", {"limiter": "positive"}),
    ("limiter", {"limiter": "minmod"}),
    ("limiter", {"limiter": ("monotone", "monotone", "monotone")}),
    ("limiter", {"limiter": ("monotone",)}),
    ("limiter", {"limiter": ()}),
    ("limiter", {"limiter": ("positive", None)}),
    ("limiter", {"limiter": (None, "minmod")}),
    ("limiter", {"limiter": (None, ("monotone", None))}),
))
def test_bad_configurations_name_the_field(field, kwargs):
    with pytest.raises(ValueError, match=field):
        config(**kwargs)


@pytest.mark.parametrize("field, value", [("n_acoustic", 3), ("n_acoustic", 0), ("n_acoustic", 2.5),
                                          ("n_acoustic", True), ("off_centring", -.1), ("off_centring", 1.1),
                                          ("off_centring", float("nan")), ("sound_damping", -.1),
                                          ("sound_damping", 1.1), ("sound_damping", float("nan"))])
def test_bad_acoustic_settings_name_the_field(field, value):
    with pytest.raises(ValueError, match=field):
        DycoreConfig((4, 1, 5), 1e3, **{"n_acoustic": 4, field: value})


def test_sub_steps_are_for_the_non_hydrostatic_model():
    with pytest.raises(ValueError, match="hydrostatic"):
        DycoreConfig((4, 1, 5), 1e3, hydrostatic=True, n_acoustic=4)


def test_explicit_is_the_default():
    assert DycoreConfig((4, 1, 5), 1e3).n_acoustic is None

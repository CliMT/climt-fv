"""``walls="extrapolate"``: face values next to walls from values extrapolated linearly beyond them."""

import inspect

import numpy as np
import pytest

from climt_fv import CartesianGrid, LatLonGrid, face_value, mol_step, mol_tendency
from tests.benard_helpers import on_jax

SCHEMES = ("centred2", "centred4", "centred6", "upwind3", "upwind5", "weno5z", "stable2")
GRID = CartesianGrid((8, 6, 10), (.1, .2, .3), (False, True, True))


def column(n):
    return CartesianGrid((n,), (1 / n,), (False,))


def centres(n):
    return (np.arange(n) + .5) / n


@pytest.mark.parametrize("wind", (1., -1.))
@pytest.mark.parametrize("limiter", (None, "monotone", "colella_sekora"))
@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_straight_line_is_exact_on_every_face(scheme, limiter, wind):
    n = 8
    value = face_value(3 - 2 * centres(n), np.full(n + 1, wind), column(n), axis=-1, scheme=scheme, limiter=limiter,
                       walls="extrapolate")
    np.testing.assert_allclose(value[1:-1], 3 - 2 * np.arange(1, n) / n, rtol=1e-13)
    assert np.all(value[[0, -1]] == 0)                           # a wall carries nothing


@pytest.mark.parametrize("scheme", ("upwind3", "upwind5", "weno5z"))
def test_the_default_carries_the_mean_of_the_cell_out_of_it(scheme):
    n = 8
    q = 3 - 2 * centres(n)
    for wind, face, cell in ((1., 1, 0), (-1., n - 1, n - 1)):
        value = face_value(q, np.full(n + 1, wind), column(n), axis=-1, scheme=scheme)
        assert value[face] == q[cell]


@pytest.mark.parametrize("scheme", ("centred4", "upwind3", "upwind5", "weno5z"))
def test_the_error_next_to_the_walls_falls_at_second_order(scheme):
    def error(n, walls):
        edges = np.arange(n + 1) / n
        mean = np.diff(np.exp(edges)) * n
        return max(np.max(abs(face_value(mean, np.full(n + 1, wind), column(n), axis=-1, scheme=scheme,
                                         walls=walls) - np.exp(edges))[1:-1]) for wind in (1., -1.))

    assert 3.5 < error(32, "extrapolate") / error(64, "extrapolate") < 4.5
    if scheme != "centred4":
        assert 1.8 < error(32, "lower_order") / error(64, "lower_order") < 2.2


@pytest.mark.parametrize("axis", (-1, -3))
@pytest.mark.parametrize("options", ({"scheme": "upwind5"}, {"scheme": "upwind3", "limiter": "monotone"}))
def test_the_flux_is_that_of_the_face_value(options, axis):
    rng = np.random.default_rng(0)
    q, U = rng.standard_normal(GRID.shape), rng.standard_normal(GRID.face_shape(axis))
    U[[0, -1]] = 0
    value = face_value(q, U, GRID, axis=axis, walls="extrapolate", **options)
    _, (flux,) = mol_tendency(q, 1., (U,), GRID, axes=(axis,), walls="extrapolate", **options)
    np.testing.assert_allclose(value * U, flux, rtol=1e-13, atol=1e-15)
    default = face_value(q, U, GRID, axis=axis, **options)
    assert np.array_equal(value, default) == (axis == -1)        # a periodic axis has no walls
    if axis == -3:                                               # upwind5 reaches two cells beyond a wall
        np.testing.assert_allclose(value[3:-3], default[3:-3], rtol=1e-13)


def test_the_default_is_to_lower_the_order():
    for function in (face_value, mol_tendency, mol_step):
        assert inspect.signature(function).parameters["walls"].default == "lower_order"


@pytest.mark.parametrize("backend", ("numpy", pytest.param("jax", marks=pytest.mark.jax)))
def test_one_cell_between_walls(backend):
    grid = CartesianGrid((1, 4), (1., 1.), (False, True))
    q, U = np.arange(1, 5).reshape(1, 4), np.full((2, 4), 3)
    if backend == "jax":
        q, U = on_jax((q, U))
    for limiter in (None, "monotone"):
        kept, _ = mol_tendency(q, 1., (U,), grid, axes=(-2,), scheme="upwind3", limiter=limiter, walls="extrapolate")
        assert kept.shape == (1, 4) and not np.any(kept)


def test_a_pole_is_not_a_wall():
    grid = LatLonGrid.from_latitudes(np.linspace(-78.75, 78.75, 8), 16, nlev=5)
    q = np.random.default_rng(0).standard_normal((5, 8, 16))
    with pytest.raises(ValueError, match="pole"):
        face_value(q, np.ones((5, 9, 16)), grid, axis=-2, scheme="upwind3", walls="extrapolate")
    line = np.broadcast_to(centres(5)[:, None, None], q.shape)
    value = face_value(line, np.ones((6, 8, 16)), grid, axis=-3, scheme="upwind3", walls="extrapolate")
    np.testing.assert_allclose(value[1:-1, 0, 0], np.arange(1, 5) / 5, rtol=1e-13)


@pytest.mark.parametrize("axis", (-1, -3))
def test_an_unknown_choice_is_refused(axis):
    with pytest.raises(ValueError, match="walls must be one of.*'reflect'"):
        face_value(np.ones(GRID.shape), np.ones(GRID.face_shape(axis)), GRID, axis=axis, scheme="upwind3",
                   walls="reflect")


def overturn(**options):
    """Smallest value, and change of the total, of a tracer that is 0 in the layer on the lower wall and 1 elsewhere."""
    nz, nx = 16, 32
    grid = CartesianGrid((nz, nx), (1., 1.), (False, True))
    stream = np.sin(np.pi * np.arange(nz + 1) / nz)[:, None] * np.sin(np.pi * np.arange(nx) / nz)
    stream[-1] = 0
    winds = (np.roll(stream, -1, -1) - stream, stream[:-1] - stream[1:])
    q = np.ones((nz, nx))
    q[0] = 0
    lowest = 0
    for _ in range(100):
        q = mol_step(q, 1., winds, grid, .3 / np.max(abs(winds[0])), axes=(-2, -1), scheme="upwind3",
                     limiter="monotone", **options)
        lowest = min(lowest, np.min(q))
    return lowest, np.sum(q) - (nz - 1) * nx


def test_what_the_limiter_holds_next_to_a_wall():
    """Its bounds are lost with extrapolation, and only positivity comes back with ``positive=True``."""
    default, beyond, positive = (overturn(**options) for options in (
        {}, {"walls": "extrapolate"}, {"walls": "extrapolate", "positive": True}))
    assert default[0] > -1e-14 and positive[0] > -1e-14
    assert beyond[0] < -.1
    assert max(abs(change) for _, change in (default, beyond, positive)) < 1e-10


@pytest.mark.jax
@pytest.mark.parametrize("options", ({"scheme": "upwind3"}, {"scheme": "weno5z", "limiter": "monotone"}))
def test_jax_agrees_and_differentiates(options):
    jax = pytest.importorskip("jax")
    rng = np.random.default_rng(2)
    q, dq = rng.standard_normal((2,) + GRID.shape)
    U = rng.standard_normal(GRID.face_shape(-3))

    def value(q, U):
        return face_value(q, U, GRID, axis=-3, walls="extrapolate", **options)

    q_jax, U_jax = on_jax((q, U))
    np.testing.assert_allclose(jax.jit(value)(q_jax, U_jax), value(q, U), rtol=1e-12, atol=1e-14)
    slope = np.sum(np.asarray(jax.grad(lambda a: (value(a, U_jax)**2).sum())(q_jax)) * dq)
    h = 1e-6
    np.testing.assert_allclose(slope, (np.sum(value(q + h * dq, U)**2) - np.sum(value(q - h * dq, U)**2)) / (2 * h),
                               rtol=1e-5)

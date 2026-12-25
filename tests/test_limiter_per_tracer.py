"""``limiter=(name, name, ...)``: a limiter for each tracer along the leading axis of ``q``."""

import numpy as np
import pytest

from climt_fv import CartesianGrid, LatLonGrid, face_value, mol_step, mol_tendency
from climt_fv.transport import ffsl_sweep, split_sweeps, vertical_ffsl

NAMES = ("monotone", None, "colella_sekora", "positive", "monotone")
SPHERE = LatLonGrid.from_latitudes(np.linspace(-72., 72., 5), 12)       # as many rows as tracers
DEEP = LatLonGrid.from_latitudes(np.linspace(-75., 75., 6), 12, nlev=5)  # as many levels as tracers
COLUMN = CartesianGrid((5,), (.2,), (False,))
SLICE = CartesianGrid((5, 12), (.1, .2), (False, True))
BOX = CartesianGrid((5, 6, 7), (.1, .2, .3), (False, True, True))


def _walled(array, axis):
    """``array`` with 0 on the first and last face along ``axis``."""
    faces = np.moveaxis(array.copy(), axis, 0)
    faces[[0, -1]] = 0
    return np.moveaxis(faces, 0, axis)


def _sweeps(grid, levels=()):
    rng = np.random.default_rng(1)
    nlat, nlon = grid.nlat, grid.nlon
    mass = grid.cell_measure * rng.uniform(.8, 1.2, levels + (nlat, nlon))
    cx = 1.5 + rng.uniform(-.3, .3, levels + (nlat, nlon))
    cy = _walled(rng.uniform(-.4, .4, levels + (nlat + 1, nlon)), -2)
    options = {"courant_x": cx, "courant_y": cy}
    if levels:
        faces = rng.uniform(-.1, .1, (levels[0] + 1, nlat, nlon)) * grid.cell_measure
        options["vertical_mass_flux"] = _walled(faces, 0)

    def call(q, limiter):
        return split_sweeps(mass, q, grid, limiter=limiter, **options)[1]
    return call, mass.shape


def _column():
    rng = np.random.default_rng(2)
    mass, flux = rng.uniform(.8, 1.2, 5), _walled(rng.uniform(-.3, .3, 6), 0)

    def call(q, limiter):
        return vertical_ffsl(mass, q, COLUMN, flux, axis=-1, limiter=limiter)[1]
    return call, (5,)


def _sweep_of_mass():
    rng = np.random.default_rng(3)
    mass, flux = rng.uniform(.8, 1.2, SLICE.shape), rng.uniform(-.3, .3, SLICE.shape)

    def call(q, limiter):
        return ffsl_sweep(mass, q, SLICE, -1, mass_flux=flux, limiter=limiter)[1]
    return call, SLICE.shape


def _faces():
    U = _walled(np.random.default_rng(4).standard_normal(SLICE.face_shape(-2)), 0)

    def call(q, limiter):
        return face_value(q, U, SLICE, axis=-2, scheme="upwind5", limiter=limiter, walls="extrapolate")
    return call, SLICE.shape


def _lines(grid, function=mol_step):
    rng = np.random.default_rng(5)
    axes = tuple(range(-len(grid.shape), 0))
    winds = tuple(_walled(rng.standard_normal(grid.face_shape(axis)), axis) for axis in axes)

    def call(q, limiter):
        if function is mol_tendency:
            return mol_tendency(q, 1., winds, grid, axes=axes, scheme="upwind3", limiter=limiter)[0]
        return mol_step(q, 1., winds, grid, .01, axes=axes, scheme="upwind3", limiter=limiter)
    return call, grid.shape


CALLS = {
    "split_sweeps": _sweeps(SPHERE),
    "split_sweeps with a vertical": _sweeps(DEEP, (5,)),
    "vertical_ffsl": _column(),
    "ffsl_sweep": _sweep_of_mass(),
    "face_value": _faces(),
    "mol_tendency": _lines(SLICE, mol_tendency),
    "mol_step 1-D": _lines(COLUMN),
    "mol_step 2-D": _lines(SLICE),
    "mol_step 3-D": _lines(BOX),
}


def tracers(shape, number=5):
    return np.random.default_rng(0).random((number,) + shape)


@pytest.fixture(params=CALLS)
def case(request):
    call, shape = CALLS[request.param]
    return call, tracers(shape)


def test_each_tracer_gets_its_own_limiter(case):
    call, q = case
    together = call(q, limiter=NAMES)
    assert not np.array_equal(together, call(q, limiter="monotone"))
    for i, name in enumerate(NAMES):
        np.testing.assert_array_equal(together[i], call(q[i], limiter=name))


def test_one_name_repeated_is_that_name(case):
    call, q = case
    np.testing.assert_array_equal(call(q, limiter=("monotone",) * 5), call(q, limiter="monotone"))


def test_a_list_works(case):
    call, q = case
    np.testing.assert_array_equal(call(q, limiter=list(NAMES)), call(q, limiter=NAMES))


def test_a_tuple_that_does_not_fit_is_refused(case):
    call, q = case
    for limiter, field in ((NAMES[:4], q), (NAMES + (None,), q), ((), q), (("monotone",), q), (NAMES, q[None]),
                           (NAMES, q[0]), (("monotone",) * 5, q[0])):    # q[0] has no tracers, but 5 rows or levels
        with pytest.raises(ValueError, match="limiter.*one name for each tracer"):
            call(field, limiter=limiter)


def _wind_with_fewer_axes(name):
    """call(q, limiter), and the shape of the air: 5 levels or rows, where the wind is the same on all of them."""
    rng = np.random.default_rng(7)
    if name == "mol_step":
        mass, winds = np.ones(BOX.shape), (np.zeros((6, 7)), rng.standard_normal((6, 7)))
        return lambda q, limiter: mol_step(q * mass, mass, winds, BOX, .01, axes=(-2, -1), scheme="upwind3",
                                           limiter=limiter), BOX.shape
    if name == "ffsl_sweep":
        mass, flux = np.ones((6, 7)), rng.uniform(-.3, .3, (6, 7))
        return lambda q, limiter: ffsl_sweep(mass, q, BOX, -1, mass_flux=flux, limiter=limiter)[1], BOX.shape
    grid, shape = (SLICE, SLICE.shape) if name == "face_value" else (DEEP, (5, DEEP.nlat, DEEP.nlon))
    flux = rng.standard_normal(shape[1:])
    return lambda q, limiter: face_value(q, flux, grid, axis=-1, scheme="upwind3", limiter=limiter), shape


@pytest.mark.parametrize("name", ("mol_step", "ffsl_sweep", "face_value", "face_value on a sphere with levels"))
def test_a_wind_with_fewer_axes_does_not_turn_levels_into_tracers(name):
    call, shape = _wind_with_fewer_axes(name)
    q = tracers(shape)
    with pytest.raises(ValueError, match="limiter.*one name for each tracer"):
        call(q[0], limiter=NAMES)
    if name != "ffsl_sweep":                                     # which needs the whole air mass
        together = call(q, limiter=NAMES)
        for i, limiter in enumerate(NAMES):
            np.testing.assert_array_equal(together[i], call(q[i], limiter=limiter))


def test_an_unknown_name_in_a_tuple_is_refused(case):
    call, q = case
    for limiter in (("monotone", "minmod") + NAMES[2:], ("minmod",) * 5):
        with pytest.raises(ValueError, match="unknown limiter 'minmod'"):
            call(q, limiter=limiter)


def test_a_family_is_not_touched_by_its_neighbour():
    rng = np.random.default_rng(6)
    x = np.repeat(rng.random((SPHERE.nlat, 4)), 3, axis=-1)
    start = np.stack([x, 1 - x, rng.random(x.shape)])
    cx = 1.5 + rng.uniform(-.3, .3, x.shape)
    cy = _walled(rng.uniform(-.1, .1, (SPHERE.nlat + 1, SPHERE.nlon)), 0)

    def run(q, limiter):
        mass = np.ones(x.shape) * SPHERE.cell_measure
        for step in range(20):
            mass, q = split_sweeps(mass, q, SPHERE, courant_x=cx * (-1)**step, courant_y=cy * (-1)**step,
                                   reverse=bool(step % 2), limiter=limiter)
        return q

    three = run(start, ("monotone", "monotone", "colella_sekora"))
    np.testing.assert_array_equal(three[:2], run(start[:2], "monotone"))
    np.testing.assert_allclose(three[0] + three[1], 1, rtol=1e-12)
    assert np.ptp(three[0]) > .05                                # the tracer has not been mixed away

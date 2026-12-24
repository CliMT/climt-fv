"""Face values of the method-of-lines fluxes."""

import numpy as np
import pytest

from climt_fv import CartesianGrid, face_value, mol_tendency

SCHEMES = ("centred2", "centred4", "upwind1", "upwind3", "upwind5", "weno5z")
GRID = CartesianGrid((8, 6, 10), (.1, .2, .3), (False, True, True))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("axis", (-1, -2, -3))
def test_flux_is_mass_flux_times_face_value(scheme, axis):
    rng = np.random.default_rng(0)
    q, U = rng.standard_normal(GRID.shape), rng.standard_normal(GRID.face_shape(axis))
    value = face_value(q, U, GRID, axis=axis, scheme=scheme)
    _, (flux,) = mol_tendency(q, 1.0, (U,), GRID, axes=(axis,), scheme=scheme)
    np.testing.assert_allclose(value * U, flux, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("axis", (-1, -3))
@pytest.mark.parametrize("options", ({"scheme": "upwind3", "limiter": "monotone"},
                                     {"scheme": "upwind5", "limiter": "positive"}, {"scheme": "weno5z", "p": 1}),
                         ids=("monotone", "positive", "weno5z_p1"))
def test_the_options_reach_the_face_value(options, axis):
    rng = np.random.default_rng(3)
    q, U = rng.random(GRID.shape)**4, rng.standard_normal(GRID.face_shape(axis))   # near 0 in places, never below
    value = face_value(q, U, GRID, axis=axis, **options)
    _, (flux,) = mol_tendency(q, 1.0, (U,), GRID, axes=(axis,), **options)
    np.testing.assert_allclose(value * U, flux, rtol=1e-13, atol=1e-15)
    assert np.any(value != face_value(q, U, GRID, axis=axis, scheme=options["scheme"]))     # they change it


def test_no_flux_takes_the_mean():
    q = np.random.default_rng(1).standard_normal(GRID.shape)
    value = face_value(q, np.zeros(GRID.face_shape(-1)), GRID, axis=-1, scheme="upwind1")
    np.testing.assert_allclose(value, .5 * (q + np.roll(q, 1, -1)), rtol=1e-15)


def test_no_flux_takes_the_mean_between_walls():
    q = np.random.default_rng(1).standard_normal(GRID.shape)
    value = face_value(q, np.zeros(GRID.face_shape(-3)), GRID, axis=-3, scheme="upwind1")
    np.testing.assert_allclose(value[1:-1], .5 * (q[1:] + q[:-1]), rtol=1e-15)
    assert np.all(value[[0, -1]] == 0)


def test_walls_have_no_face_value():
    value = face_value(np.ones(GRID.shape), np.ones(GRID.face_shape(-3)), GRID, axis=-3, scheme="upwind3")
    assert np.all(value[[0, -1]] == 0) and np.allclose(value[1:-1], 1)

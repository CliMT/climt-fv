"""Coasts under JAX: the same numbers as NumPy, and gradients that are finite and know nothing of land."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.cgrid import CGridMetrics, laplacian_vector, to_corners  # noqa: E402
from climt_fv.grids import CartesianGrid  # noqa: E402
from climt_fv.transport import face_value, ffsl_sweep, mol_tendency  # noqa: E402
from tests.coast_helpers import TOPOLOGIES, random_coast, random_fields  # noqa: E402
from tests.test_coasts import DX, DY, LIMITERS, WALLS, _operators  # noqa: E402


@pytest.fixture(params=list(TOPOLOGIES))
def coast(request):
    """(metrics, grid, random fields) of one random coast, for each kind of edges."""
    x, y = TOPOLOGIES[request.param]
    wet = random_coast()
    return (CGridMetrics.cartesian(DX, DY, x, y, wet=wet), CartesianGrid((9, 11), (DY, DX), (y, x), wet=wet),
            random_fields((9, 11), x, y))


def _jax(fields):
    return {name: jnp.asarray(a) for name, a in fields.items()}


def _close(got, expected, name):
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12 * abs(expected).max(), err_msg=str(name))


def test_parity_of_the_c_grid(coast):
    m, _, f = coast
    got = jax.jit(lambda fields: list(_operators(fields, m).values()))(_jax(f))
    for (name, expected), a in zip(_operators(f, m).items(), got):
        assert a.dtype == jnp.float64
        _close(a, expected, name)


@pytest.mark.parametrize("limiter", LIMITERS)
def test_parity_of_face_values(coast, limiter):
    m, grid, f = coast
    for axis, flux, is_open in ((-1, "U", m.open_u), (-2, "V", m.open_v)):
        def value(q, mass_flux):
            return face_value(q, mass_flux * is_open, grid, axis=axis, scheme="upwind3", limiter=limiter)
        _close(jax.jit(value)(jnp.asarray(f["h"]), jnp.asarray(f[flux])), value(f["h"], f[flux]), (limiter, axis))


@pytest.mark.parametrize("walls", WALLS)
def test_gradients_of_the_c_grid_are_finite_and_vanish_on_land(coast, walls):
    m, _, f = coast

    def loss(h, u, v):
        Vu, Vv = laplacian_vector(u, v, m, 1.0e10, walls=walls)
        return jnp.sum(Vu**2) + jnp.sum(Vv**2) + jnp.sum(to_corners(h, m)**2)

    grads = jax.grad(loss, argnums=(0, 1, 2))(*(jnp.asarray(f[name]) for name in "huv"))
    for g, is_open in zip(grads, (m.wet, m.open_u, m.open_v)):
        assert np.all(np.isfinite(g)) and np.all(np.asarray(g)[:, ~is_open] == 0.0) and np.any(np.asarray(g) != 0.0)


@pytest.mark.parametrize("limiter", LIMITERS)
def test_gradients_of_the_transport_are_finite_and_vanish_on_land(coast, limiter):
    m, grid, f = coast

    def loss(q):
        fluxes = (f[name] * is_open * face_value(q, jnp.asarray(f[name] * is_open), grid, axis=axis, scheme="upwind3",
                                                 limiter=limiter)
                  for axis, name, is_open in ((-1, "U", m.open_u), (-2, "V", m.open_v)))
        return sum(jnp.sum(F**2) for F in fluxes)

    g = np.asarray(jax.grad(loss)(jnp.asarray(f["h"])))
    assert np.all(np.isfinite(g)) and np.all(g[:, ~m.wet] == 0.0) and np.any(g != 0.0)


def test_gradients_are_finite_where_land_has_no_thickness(coast):
    m, grid, f = coast
    mass = np.where(m.wet, 1.0 + f["h"]**2, 0.0)
    fluxes = tuple(0.01 * f[name] * is_open for name, is_open in (("U", m.open_u), ("V", m.open_v)))

    def loss(mass, q):
        rate, _ = mol_tendency(mass * q, mass, fluxes, grid, axes=(-1, -2), scheme="upwind3", limiter="monotone")
        after, swept, _ = ffsl_sweep(mass, q, grid, -1, mass_flux=jnp.asarray(fluxes[0]))
        return jnp.sum(rate**2) + jnp.sum(after * swept**2)

    for g in jax.grad(loss, argnums=(0, 1))(jnp.asarray(mass), jnp.asarray(f["p"])):
        assert np.all(np.isfinite(g)) and np.any(np.asarray(g) != 0.0)

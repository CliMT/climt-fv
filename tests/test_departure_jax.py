"""JAX parity and gradients of the departure-point Courant numbers."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.grids._departure import midpoint_courant  # noqa: E402
from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
from climt_fv.grids.latlon import LatLonGrid  # noqa: E402
from tests.helpers import numpy_vs_jax  # noqa: E402


@pytest.mark.parametrize("periodic", [True, False])
def test_midpoint_parity(periodic):
    rng = np.random.default_rng(3)
    n = 12 if periodic else 13
    w = 3.0 + rng.standard_normal((2, n))
    numpy_vs_jax(midpoint_courant, (w, 0.7), {"periodic": periodic})


def test_cartesian_parity_bounded():
    g = CartesianGrid((6, 5), (2.0, 1.0), (False, True))
    rng = np.random.default_rng(4)
    u = rng.standard_normal(g.face_shape(-2))
    numpy_vs_jax(g.courant, (u, 0.3), {"axis": -2})
    numpy_vs_jax(g.courant, (rng.standard_normal(g.face_shape(-1)), 0.3), {"axis": -1})


def test_grad_finite_poles_zero_winds_and_large_courant():
    """No NaN or Inf in gradients: polar faces, zero winds, |c_x| ≫ 1."""
    g = LatLonGrid.from_sampling("gl", 8)
    lat = g.lat_edges[:, None]
    v = jnp.asarray(20.0 * np.cos(lat) * np.sin(g.lon[None, :]))
    u = jnp.asarray(40.0 + 10.0 * np.cos(g.lon) + 0.0 * g.lat[:, None])
    for field in (v, jnp.zeros_like(v)):
        gr = jax.grad(lambda x: jnp.sum(g.courant_y(x, 600.0) ** 2))(field)
        assert np.all(np.isfinite(np.asarray(gr)))
    for field in (u, jnp.zeros_like(u)):
        gr = jax.grad(lambda x: jnp.sum(g.courant_x(x, 86400.0) ** 2))(field)
        assert np.all(np.isfinite(np.asarray(gr)))
    assert float(jnp.max(jnp.abs(g.courant_x(u, 86400.0)))) > 3.0


def test_grad_matches_fd():
    """d/ds of Σ c(s·u)² against centred differences, away from faces."""
    g = CartesianGrid((16,), (1.0,), (True,))
    u = jnp.asarray(2.0 + 0.3 * np.sin(2 * np.pi * np.arange(16) / 16))

    def f(s):
        return jnp.sum(g.courant(s * u, 0.37, -1) ** 2)

    eps = 1e-6
    fd = (f(1.0 + eps) - f(1.0 - eps)) / (2 * eps)
    np.testing.assert_allclose(float(jax.grad(f)(1.0)), float(fd), rtol=1e-7)

"""JAX parity, vmap and the wind-scale gradient of split sweeps (spec §5.7.2; G, H3)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
from climt_fv.grids.latlon import LatLonGrid  # noqa: E402
from climt_fv.transport import split_sweeps  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402


def _case(kind, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "cartesian":
        grid = CartesianGrid((10, 13), (1.0, 2.0), (False, True))
    else:
        grid = LatLonGrid.from_sampling("gl", 8, north_first=(seed % 2 == 0))
    nlat, nlon = (10, 13) if kind == "cartesian" else (grid.nlat, grid.nlon)
    m = grid.cell_measure * rng.uniform(0.8, 1.2, (nlat, nlon))
    q = rng.uniform(0.0, 1.0, (2, nlat, nlon))
    cx = rng.uniform(-2.5, 2.5, nlat)[:, None] + rng.uniform(-0.3, 0.3, (nlat, nlon))
    cy = rng.uniform(-0.45, 0.45, (nlat + 1, nlon))
    cy[[0, -1]] = 0.0
    return grid, m, q, cx, cy


def _fn(grid, reverse, limiter="positive"):
    return lambda m, q, cx, cy: split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                                             reverse=reverse, limiter=limiter)


@pytest.mark.parametrize("kind", ["cartesian", "latlon"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limiter", [None, "positive", "monotone"])
def test_parity_split_sweeps(kind, reverse, limiter):
    for seed in (0, 1):
        grid, m, q, cx, cy = _case(kind, seed)
        numpy_vs_jax(_fn(grid, reverse, limiter), (m, q, cx, cy), {})


@pytest.mark.parametrize("kind", ["cartesian", "latlon"])
def test_vmap_split_sweeps(kind):
    grid, m, q, cx, cy = _case(kind)
    check_vmap(_fn(grid, False), (m, q[0], cx, cy), {})


@pytest.mark.parametrize("kind", ["cartesian", "latlon"])
def test_parity_batch_axis_on_mass_only(kind):
    """A leading level axis on mass and q but not on the Courant numbers (spec §5.2)."""
    grid, m, q, cx, cy = _case(kind)
    numpy_vs_jax(_fn(grid, False), (np.stack([m, 1.1 * m]), q, cx, cy), {})


def _grad_case():
    """A smooth hill in a smooth divergent flow on gl L = 8 with |c_y| ≤ 0.24 and
    c_x in [1.22, 1.72], so no Courant number is near a nonzero integer."""
    grid = LatLonGrid.from_sampling("gl", 8)
    lat, lon = grid.lat[:, None], grid.lon[None, :]
    u = 25 * np.cos(lat) + 1.5 * np.sin(lon) * np.cos(lat)
    v = 4 * np.cos(lon) * np.cos(lat)
    u_x, v_y = grid.faces_from_centres(u, v)
    dt = 0.24 / np.abs(grid.courant_y(v_y, 1.0)).max()
    cx, cy = grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)
    X = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                  np.sin(lat) + 0 * lon])
    X0 = np.array([0.0, 1.0, 0.0])
    q = 0.95 * np.exp(-2.0 * np.sum((X - X0[:, None, None]) ** 2, axis=0))
    w = 1.0 + 0.5 * np.sin(2 * lon) * np.cos(lat)
    return grid, cx, cy, q, w


def test_grad_wrt_wind_scale():
    """H3: g(s) = Σ A·q·w after 4 alternating steps with Courant numbers s·c
    (centred4, no limiter, smooth hill); jax.grad matches a central difference
    with h = 1e-6 to rtol 1e-5."""
    grid, cx, cy, q0, w = _grad_case()
    for c in (cx, cy):
        a = np.abs(c)
        assert np.all(np.abs(a - np.round(a))[a > 0.5] > 0.2)
    A = grid.cell_measure

    def g(s):
        m, q = jnp.asarray(A * np.ones_like(q0)), jnp.asarray(q0)
        for step in range(4):
            m, q = split_sweeps(m, q, grid, courant_x=s * cx, courant_y=s * cy,
                                reverse=bool(step % 2), limiter=None)
        return jnp.sum(A * q * w)

    s0, h = 1.0, 1e-6
    grad = jax.grad(g)(s0)
    fd = (g(s0 + h) - g(s0 - h)) / (2 * h)
    assert np.isfinite(float(grad))
    # measured: |grad − fd|/|fd| = 7.6e-10
    np.testing.assert_allclose(float(grad), float(fd), rtol=1e-5)

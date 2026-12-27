"""Deep-atmosphere lat-lon geometry: interface areas r²·Δλ·|Δ sin φ| and transport with per-level radii."""

import numpy as np
import pytest

from climt_fv.grids.latlon import LatLonGrid
from climt_fv.transport import split_sweeps

A = 6.371e6
SAMPLINGS = ["gl", "dh", "mwss"]
RADII = A * np.array([1.0, 1.1, 1.2])


def _grid(sampling, **kw):
    return LatLonGrid.from_sampling(sampling, 24, **kw)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_interface_measure_sums_to_sphere(sampling):
    g = _grid(sampling, nlev=3)
    r = A * np.array([1.0, 1.05, 1.15, 1.2])
    area = g.interface_measure(r)
    assert area.shape == (4, g.nlat, 1)
    np.testing.assert_allclose(area.sum(axis=(1, 2)) * g.nlon, 4 * np.pi * r**2, rtol=1e-13)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_equal_radii_match_cell_measure(sampling):
    g = _grid(sampling)
    for area in g.interface_measure(np.full(4, A)):
        np.testing.assert_allclose(area, g.cell_measure, rtol=1e-15)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_interface_measure_shapes(sampling):
    g = _grid(sampling, nlev=3)
    r = A * np.array([1.0, 1.05, 1.15, 1.2])
    np.testing.assert_array_equal(g.interface_measure(r), g.interface_measure(r[:, None, None]))
    # ties and top-down order are allowed
    np.testing.assert_array_equal(g.interface_measure(r[::-1]), g.interface_measure(r)[::-1])
    g.interface_measure(np.array([A, A, 1.1 * A, 1.1 * A]))


@pytest.mark.parametrize("sampling", SAMPLINGS)
@pytest.mark.parametrize("r, match", [
    (A * np.array([1.0, 1.2, 1.1, 1.3]), "monotone"),
    (A * np.array([-1.0, 1.0, 1.1, 1.2]), "positive"),
    (A * np.array([1.0, 1.1, 1.2]), "nlev"),
    (A * np.ones((4, 24, 1)), "shape"),
], ids=["non-monotone", "negative", "wrong-length", "horizontally-varying"])
def test_interface_measure_rejects(sampling, r, match):
    g = _grid(sampling, nlev=3)
    with pytest.raises(ValueError, match=match):
        g.interface_measure(r)


@pytest.mark.jax
@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_interface_measure_under_jit(sampling):
    """A traced r_interfaces is accepted and gives the NumPy result."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g = _grid(sampling, nlev=3)
    r = A * np.array([1.0, 1.05, 1.15, 1.2])
    out = jax.jit(g.interface_measure)(jax.numpy.asarray(r))
    np.testing.assert_allclose(np.asarray(out), g.interface_measure(r), rtol=1e-12)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_deep_cell_measure_per_level(sampling):
    g = _grid(sampling, radius=RADII[:, None, None])
    np.testing.assert_allclose(g.cell_measure.sum(axis=(1, 2)) * g.nlon, 4 * np.pi * RADII**2, rtol=1e-13)


def _tilted_winds(g, radii, alpha=0.4):
    """Solid-body rotation tilted by ``alpha`` rad with u, v ∝ r, one level per radius."""
    lon, lat = g.lon[None, :], g.lat[:, None]
    u0 = 2 * np.pi * A / (12 * 86400.0)
    s = (np.asarray(radii) / A)[:, None, None]
    u = s * u0 * (np.cos(lat) * np.cos(alpha) + np.sin(lat) * np.cos(lon) * np.sin(alpha))
    v = s * (-u0 * np.sin(lon) * np.sin(alpha) + 0.0 * lat)
    return u, v


def _courant(g, radii, dt=1800.0):
    u_x, v_y = g.faces_from_centres(*_tilted_winds(g, radii))
    return g.courant_x(u_x, dt), g.courant_y(v_y, dt)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_courant_equal_across_levels(sampling):
    """With u, v ∝ r the Courant numbers do not depend on the level, and level 0 gives those of the
    single-radius grid of radius a. A metric taken from the wrong level fails one of the two."""
    cx, cy = _courant(_grid(sampling, radius=RADII[:, None, None]), RADII)
    one_x, one_y = _courant(_grid(sampling, radius=A), RADII[:1])
    for c, one in ((cx, one_x), (cy, one_y)):
        tol = 1e-13 * np.abs(c[0]).max()
        np.testing.assert_allclose(c, np.broadcast_to(c[0], c.shape), rtol=0, atol=tol)
        np.testing.assert_allclose(c[0], one[0], rtol=0, atol=tol)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_split_sweeps_deep_conserves_mass(sampling):
    """Solid-body rotation tilted by 0.4 rad with u, v ∝ r, 10 steps of 1800 s on radii a, 1.1a, 1.2a:
    tracer mass is conserved on every level and a uniform q stays uniform."""
    g = _grid(sampling, radius=RADII[:, None, None])
    lon, lat = g.lon[None, :], g.lat[:, None]
    cx, cy = _courant(g, RADII)

    m = g.cell_measure * np.ones((3, g.nlat, g.nlon))
    bump = np.exp(-5 * (1 - np.cos(lat) * np.cos(lon)))
    q = np.stack([np.broadcast_to(bump, m.shape), np.full(m.shape, 0.7)])
    total = np.sum(m * q, axis=(-2, -1))
    for step in range(10):
        m, q = split_sweeps(m, q, g, courant_x=cx, courant_y=cy, reverse=bool(step % 2))
    drift = np.abs(np.sum(m * q, axis=(-2, -1)) / total - 1).max()
    spread = np.abs(q[1] / 0.7 - 1).max()
    print(f"{sampling}: mass drift {drift:.2e}, uniform-q error {spread:.2e}, "
          f"max |cx| {np.abs(cx).max():.2f}, max |cy| {np.abs(cy).max():.3f}")
    assert drift <= 1e-13
    assert spread <= 1e-13


@pytest.mark.parametrize("radius", [RADII, RADII[:, None], 0.0, -A, float("nan")], ids=str)
def test_a_radius_that_is_not_one_per_level_is_refused(radius):
    """One radius per level is (levels, 1, 1); (levels,) would be read as one per longitude."""
    with pytest.raises(ValueError, match="radius"):
        LatLonGrid.from_sampling("gl", 8, radius=radius)

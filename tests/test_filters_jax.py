import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.filters import polar_filter  # noqa: E402
from climt_fv.grids.latlon import LatLonGrid  # noqa: E402


@pytest.mark.parametrize("sampling", ["gl", "dh", "mwss"])
@pytest.mark.parametrize("extra", [0, 1])
def test_parity_under_jit_and_finite_grad(sampling, extra):
    grid = LatLonGrid.from_sampling(sampling, 32)  # fresh: the cache is first filled under jit
    q = np.random.default_rng(0).standard_normal((2, grid.nlat + extra, grid.nlon))
    out = jax.jit(lambda x: polar_filter(x, grid))(jnp.asarray(q))
    assert out.dtype == jnp.float64
    ref = polar_filter(q, grid)
    assert isinstance(ref, np.ndarray)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=0, atol=1e-13 * np.abs(ref).max())

    grad = jax.grad(lambda x: jnp.sum(polar_filter(x, grid)**2))(jnp.asarray(q))
    assert np.all(np.isfinite(grad))


@pytest.mark.parametrize("lat_cut", [np.deg2rad(45.0), np.pi / 2], ids=["filtered", "no-row-filtered"])
def test_float32_raises(lat_cut):
    """Unlike a NumPy array, which is converted."""
    grid = LatLonGrid.from_sampling("dh", 8)
    with pytest.raises(JaxPrecisionError):
        polar_filter(jnp.ones((grid.nlat, grid.nlon), dtype=jnp.float32), grid, lat_cut=lat_cut)

"""JAX parity of the lat-lon face interpolation and Courant numbers."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from climt_fv.grids.latlon import LatLonGrid  # noqa: E402
from tests.helpers import numpy_vs_jax  # noqa: E402


def _setup():
    g = LatLonGrid.from_sampling("gl", 8)
    rng = np.random.default_rng(1)
    u = rng.standard_normal((2, g.nlat, g.nlon))
    v = rng.standard_normal((2, g.nlat, g.nlon))
    return g, u, v


@pytest.mark.parametrize("order", [2, 4])
def test_faces_from_centres_parity(order):
    g, u, v = _setup()
    numpy_vs_jax(g.faces_from_centres, (u, v), {"order": order})


def test_courant_parity():
    g, u, v = _setup()
    ux, vy = g.faces_from_centres(u, v)
    numpy_vs_jax(g.courant_x, (ux, 600.0), {})
    numpy_vs_jax(g.courant_y, (vy, 600.0), {})

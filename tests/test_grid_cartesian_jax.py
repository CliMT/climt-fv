"""JAX path of the Cartesian grid (spec §5.9)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
from climt_fv.reconstruct import HALO  # noqa: E402


def test_pad_jax():
    g = CartesianGrid((4,), (1.0,), (True,))
    q = jnp.arange(4.0)
    p = g.pad(q, -1)
    assert isinstance(p, jax.Array)
    np.testing.assert_array_equal(np.asarray(p), np.pad(np.arange(4.0), HALO, mode="wrap"))

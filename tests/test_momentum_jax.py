"""Momentum carried with a layer, under JAX: the numbers of NumPy, and gradients that are finite beside dry cells."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import Transport  # noqa: E402
from climt_fv.cgrid import close_faces  # noqa: E402
from climt_fv.momentum import momentum_tendency  # noqa: E402
from tests.coast_helpers import TOPOLOGIES  # noqa: E402
from tests.test_momentum import CHOICES, DX, basin, coasting  # noqa: E402


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("transport", CHOICES, ids=repr)
def test_parity(topology, transport):
    m, f = basin(topology)

    def both(f):
        return (*momentum_tendency(f["u"], f["v"], f["U"], f["V"], m, transport),
                *momentum_tendency(f["u"], f["v"], f["U"], f["V"], m, transport, h=f["h"], dt=0.3))

    for a, b in zip(jax.jit(both)({k: jnp.asarray(a) for k, a in f.items()}), both(f)):
        assert a.dtype == jnp.float64
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * abs(b).max())


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_gradients_of_steps_beside_dry_cells(topology):
    m, f = basin(topology)
    h = jnp.where(m.wet, f["h"], 0.0)
    u, v = close_faces(jnp.asarray(f["u"]), -1, m), close_faces(jnp.asarray(f["v"]), -2, m)
    assert (h[..., m.wet] == 0).any()

    def total(h, u, v):
        # a scan, as in ``climt_fv.driver``: XLA takes minutes for a few steps written out on a periodic grid
        state, _ = jax.lax.scan(lambda s, _: coasting(s, m, 0.3, Transport()), (h, u, v), None, length=3)
        return sum((a**2).sum() for a in state)

    for g in jax.jit(jax.grad(total, argnums=(0, 1, 2)))(h, u, v):
        assert jnp.isfinite(g).all() and (g != 0).any()


def test_gradients_where_next_to_nothing_flows():
    m, f = basin("closed", coast=False)

    def total(h, U):
        return sum((M * 1e150).sum() for M in momentum_tendency(f["u"], f["v"], U, 0.0 * f["V"], m, h=h, dt=1.0))

    fields = jnp.full(f["h"].shape, 1e-165), jnp.full(f["u"].shape, 0.9e-165 * DX)
    for g in jax.grad(total, argnums=(0, 1))(*fields):
        assert jnp.isfinite(g).all()

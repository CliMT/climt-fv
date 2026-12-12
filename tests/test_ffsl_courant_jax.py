"""JAX parity, vmap and gradients of the FFSL swept flux."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import flux  # noqa: E402
from climt_fv.reconstruct import HALO, edge_pairs  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

N = 13


def _args(c_scale=3.7, seed=0):
    rng = np.random.default_rng(seed)
    q = 1.0 + rng.random(N)
    qL, qR = edge_pairs(np.pad(q, HALO, mode="wrap"), "centred4")
    c = rng.uniform(-c_scale, c_scale, N)
    mu = 0.5 + rng.random(N)
    return q, np.asarray(qL), np.asarray(qR), c, mu


def test_parity_periodic_large_courant():
    numpy_vs_jax(flux.swept_flux_courant, _args(), {"periodic": True})


def test_parity_bounded():
    q, qL, qR, _, mu = _args()
    c = np.random.default_rng(1).uniform(-0.9, 0.9, N + 1)
    numpy_vs_jax(flux.swept_flux_courant, (q, qL, qR, c, mu), {"periodic": False})


def test_vmap():
    check_vmap(flux.swept_flux_courant, _args(), {"periodic": True})


def test_grad_finite_at_integer_and_zero_courant():
    q, qL, qR, _, mu = _args()
    for c0, periodic, nf in [(2.0, True, N), (0.0, True, N), (-1.0, True, N), (0.0, False, N + 1)]:
        g = jax.grad(lambda c: jnp.sum(flux.swept_flux_courant(q, qL, qR, c, mu, periodic=periodic)))(
            jnp.full(nf, c0))
        assert np.all(np.isfinite(np.asarray(g)))
        g = jax.grad(lambda q_: jnp.sum(flux.swept_flux_courant(q_, qL, qR, jnp.full(nf, c0), mu,
                                                                periodic=periodic)))(jnp.asarray(q))
        assert np.all(np.isfinite(np.asarray(g)))


def test_grad_wrt_courant_matches_fd():
    q, qL, qR, c, mu = _args(c_scale=2.6, seed=3)
    w = np.random.default_rng(4).random(N)

    def f(s):
        return jnp.sum(w * flux.swept_flux_courant(q, qL, qR, s * c, mu, periodic=True))

    g = float(jax.grad(f)(1.0))
    h = 1e-6
    fd = (float(f(1.0 + h)) - float(f(1.0 - h))) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-6)

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.reconstruct import edge_pairs, stable_jump  # noqa: E402
from climt_fv.stencil import open_cells_from_closed  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

SCHEMES = ["upwind1", "upwind3", "upwind5", "centred2", "centred4", "centred6", "stable2"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_parity(scheme):
    q = np.random.default_rng(0).standard_normal((4, 17 + 6))
    numpy_vs_jax(edge_pairs, (q,), {"scheme": scheme})


@pytest.mark.parametrize("scheme", SCHEMES)
def test_vmap(scheme):
    q = np.random.default_rng(1).standard_normal(17 + 6)
    check_vmap(edge_pairs, (q,), {"scheme": scheme})


def test_float32_raises():
    with pytest.raises(JaxPrecisionError):
        edge_pairs(jnp.zeros(16, dtype=jnp.float32), "upwind3")


@pytest.mark.parametrize("scheme", SCHEMES)
def test_grad_matches_fd(scheme):
    x = np.linspace(0.0, 1.0, 16 + 6)
    q0 = jnp.asarray(np.sin(2 * np.pi * x))
    d = jnp.asarray(np.cos(3 * np.pi * x))
    w = jnp.asarray(np.random.default_rng(3).standard_normal(16))

    def g(s):
        return jnp.sum(w * edge_pairs(q0 + s * d, scheme)[1])

    h = 1e-6
    fd = (g(h) - g(-h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(g)(0.0), fd, rtol=1e-6)


def closed_ring(n=12):
    closed = np.zeros((3, n), bool)
    closed[1, [2, 7]] = True
    closed[2, [4, 5]] = True
    return closed


def test_parity_of_the_stable_jump_and_of_stable2_beside_closed_faces():
    closed = closed_ring()
    rng = np.random.default_rng(4)
    numpy_vs_jax(stable_jump, (rng.standard_normal((2, 3, 12)), ~closed), {"axis": -1})
    oc = open_cells_from_closed(closed, periodic=True)
    numpy_vs_jax(edge_pairs, (rng.standard_normal((2, 3, 18)),), {"scheme": "stable2", "open_cells": oc})
    traced = jax.jit(lambda x, o: stable_jump(x, o, axis=-1))(jnp.ones(12), jnp.asarray(~closed[1]))
    assert traced.shape == (12,)


def test_gradients_of_stable2_are_finite_where_the_field_is_flat():
    oc = open_cells_from_closed(closed_ring(), periodic=True)
    for q in (jnp.zeros((3, 18)), jnp.asarray(np.random.default_rng(1).standard_normal((3, 18)))):
        g = jax.grad(lambda q: sum((a**2).sum() for a in edge_pairs(q, "stable2", open_cells=oc)))(q)
        assert jnp.isfinite(g).all()

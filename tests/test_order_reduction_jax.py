import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.reconstruct import HALO, edge_pairs  # noqa: E402
from climt_fv.stencil import open_cells_from_closed  # noqa: E402
from tests.helpers import numpy_vs_jax  # noqa: E402

ALL = [
    ("upwind1", {}), ("upwind3", {}), ("upwind5", {}),
    ("centred2", {}), ("centred4", {}), ("centred6", {}),
    ("weno5js", {"eps": 1e-6}), ("weno5z", {"p": 1}), ("weno5z", {"p": 2}),
]
IDS = ["u1", "u3", "u5", "c2", "c4", "c6", "js", "z1", "z2"]


def _walled(n):
    closed = np.zeros(n + 1, bool)
    closed[[0, -1]] = True
    return open_cells_from_closed(closed, periodic=False)


@pytest.mark.parametrize("scheme,kw", ALL, ids=IDS)
def test_parity_with_open_cells(scheme, kw):
    n = 10
    q = np.random.default_rng(0).standard_normal((4, n + 2 * HALO))
    numpy_vs_jax(edge_pairs, (q,), {"scheme": scheme, "open_cells": _walled(n), **kw})


@pytest.mark.parametrize("scheme,kw", ALL, ids=IDS)
def test_grad_finite_with_walls(scheme, kw):
    n = 10
    oc = _walled(n)
    qbar = np.random.default_rng(1).standard_normal(n)

    def f(qi):
        q = jnp.pad(qi, HALO, mode="edge")
        qL, qR = edge_pairs(q, scheme, open_cells=oc, **kw)
        return jnp.sum(qL + qR)

    g = jax.grad(f)(jnp.asarray(qbar))
    assert np.all(np.isfinite(np.asarray(g)))
    # constant field too (WENO 0/0 guard)
    g0 = jax.grad(f)(jnp.zeros(n))
    assert np.all(np.isfinite(np.asarray(g0)))

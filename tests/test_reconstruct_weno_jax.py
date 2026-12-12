import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.reconstruct import _weno3_pair, edge_pairs  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

VARIANTS = [
    ("weno5js", {"eps": 1e-6}),
    ("weno5z", {"p": 1}),
    ("weno5z", {"p": 2}),
]
IDS = ["js", "z1", "z2"]


@pytest.mark.parametrize("scheme,kw", VARIANTS, ids=IDS)
def test_parity(scheme, kw):
    q = np.random.default_rng(0).standard_normal((4, 17 + 6))
    numpy_vs_jax(edge_pairs, (q,), {"scheme": scheme, **kw})


@pytest.mark.parametrize("scheme,kw", VARIANTS, ids=IDS)
def test_vmap(scheme, kw):
    q = np.random.default_rng(1).standard_normal(17 + 6)
    check_vmap(edge_pairs, (q,), {"scheme": scheme, **kw})


def test_weno3_parity():
    q = np.random.default_rng(4).standard_normal((3, 15 + 6))
    numpy_vs_jax(_weno3_pair, (q,), {"axis": -1, "kind": "z", "eps": 1e-40, "p": 2})


def test_grad_weno5z_matches_fd():
    x = np.linspace(0.0, 1.0, 16 + 6)
    q0 = jnp.asarray(np.sin(2 * np.pi * x))
    d = jnp.asarray(np.cos(3 * np.pi * x))
    w = jnp.asarray(np.random.default_rng(3).standard_normal(16))

    def g(s):
        return jnp.sum(w * edge_pairs(q0 + s * d, "weno5z", p=2)[1])

    h = 1e-6
    fd = (g(h) - g(-h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(g)(0.0), fd, rtol=1e-6)


_N = 20
ADVERSARIAL = {
    "zero": np.zeros(_N),
    "const": np.full(_N, 3.0),
    "step": (np.arange(_N) >= _N // 2).astype(float),
    "ramp": np.linspace(0.0, 1.0, _N),
    "step1e5": 1e5 * (np.arange(_N) >= _N // 2),
}


@pytest.mark.parametrize("scheme,kw", VARIANTS, ids=IDS)
@pytest.mark.parametrize("name", list(ADVERSARIAL))
def test_grad_finite_adversarial(scheme, kw, name):
    q = jnp.asarray(ADVERSARIAL[name], dtype=jnp.float64)
    g = jax.grad(lambda q: jnp.sum(edge_pairs(q, scheme, **kw)[1]))(q)
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("kind,eps", [("js", 1e-6), ("z", 1e-40)])
@pytest.mark.parametrize("name", list(ADVERSARIAL))
def test_weno3_grad_finite_adversarial(kind, eps, name):
    q = jnp.asarray(ADVERSARIAL[name], dtype=jnp.float64)
    g = jax.grad(lambda q: jnp.sum(_weno3_pair(q, axis=-1, kind=kind, eps=eps, p=2)[1]))(q)
    assert np.all(np.isfinite(np.asarray(g)))

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.reconstruct import edge_pairs  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

SCHEMES = ["upwind1", "upwind3", "upwind5", "centred2", "centred4", "centred6"]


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

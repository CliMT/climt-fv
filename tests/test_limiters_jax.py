import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import limiters as L  # noqa: E402
from climt_fv.reconstruct import HALO, edge_pairs  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

g = np.random.default_rng(0)
QBAR = g.standard_normal((3, 30))
QL, QR = QBAR + g.standard_normal((3, 30)), QBAR + g.standard_normal((3, 30))
QPAD = g.standard_normal((3, 30 + 2 * HALO))


@pytest.mark.parametrize("fn", [L.parabola_minimum, L.positive_parabola, L.ppm_monotone])
def test_parity_cellwise(fn):
    numpy_vs_jax(fn, (QBAR, QL, QR), {})
    check_vmap(fn, (QBAR[0], QL[0], QR[0]), {})


def test_parity_clip():
    numpy_vs_jax(L.clip_edges_to_neighbours, (QPAD, QL, QR), {})


@pytest.mark.parametrize("limiter", [None, "monotone", "positive", "colella_sekora"])
def test_parity_apply(limiter):
    numpy_vs_jax(L.apply_limiter, (QPAD, QL, QR), {"limiter": limiter})


@pytest.mark.parametrize("limiter", ["monotone", "positive", "colella_sekora"])
def test_grad_finite_adversarial(limiter):
    cases = {
        "zeros": np.zeros(12 + 2 * HALO),
        "step": np.pad(np.r_[np.zeros(6), np.ones(6)], HALO, mode="edge"),
        "constant": np.full(12 + 2 * HALO, 0.3),
        "tail": np.exp(-np.linspace(18.0, 27.0, 12 + 2 * HALO) ** 2),
    }
    for q in cases.values():
        def f(x):
            qL, qR = L.apply_limiter(x, *edge_pairs(x, "upwind5"), limiter)
            return jnp.sum(qL**2 + qR)

        gr = jax.grad(f)(jnp.asarray(q))
        assert np.all(np.isfinite(gr))
    # q6 = 0 (linear parabola) and qbar = 0 with negative edges, cell-wise
    qbar = jnp.array([1.0, 0.0, 0.0, 0.0])
    qL = jnp.array([0.5, -1.0, 0.0, -0.5])
    qR = jnp.array([1.5, 1.0, 0.0, -0.5])
    for fn in (L.positive_parabola, L.ppm_monotone):
        for k in range(3):
            gr = jax.grad(lambda a, b, c: jnp.sum(fn(a, b, c)[0] + fn(a, b, c)[1]), argnums=k)(qbar, qL, qR)
            assert np.all(np.isfinite(gr))
    gr = jax.grad(lambda a: jnp.sum(L.parabola_minimum(a, qL, qR)))(qbar)
    assert np.all(np.isfinite(gr))


def test_grad_finite_for_the_smallest_parabolas():
    """Squares of these differences underflow; the gradient must stay finite all the same."""
    qbar, qL, qR = (jnp.array(x) for x in ([1e-160, -1e-310, 1e-170], [-1e-160, -1.0, 3e-170], [3e-160, 1.0, 2e-170]))
    for fn in (L.parabola_minimum, lambda *cell: sum(L.positive_parabola(*cell))):
        for k in range(3):
            assert np.isfinite(jax.grad(lambda *cell: jnp.sum(fn(*cell)), argnums=k)(qbar, qL, qR)).all()

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
from climt_fv.integrate import ssp_rk3  # noqa: E402
from climt_fv.reconstruct import SCHEMES  # noqa: E402
from climt_fv.transport import mol_tendency  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

GRID = CartesianGrid((12, 10), (1.0, 1.0), (True, False))
g = np.random.default_rng(3)
TM = 1.0 + g.random((12, 10))
MASS = 1.0 + 0.1 * g.random((12, 10))
MY = 0.2 * g.standard_normal(GRID.face_shape(-2))
MX = 0.2 * g.standard_normal(GRID.face_shape(-1))
MX[:, [0, -1]] = 0.0


def one_step(tm, mass, my, mx, dt, *, scheme, limiter):
    def rhs(s):
        return mol_tendency(s, mass, (my, mx), GRID, axes=(-2, -1), scheme=scheme, limiter=limiter)

    return ssp_rk3(tm, rhs, dt)


def test_jit_parity_2d():
    numpy_vs_jax(one_step, (TM, MASS, MY, MX, 0.5), {"scheme": "weno5z", "limiter": "monotone"})


def test_vmap():
    check_vmap(one_step, (TM, MASS, MY, MX, 0.5), {"scheme": "upwind5", "limiter": None})


def test_grad_matches_fd():
    w = jnp.asarray(g.standard_normal((12, 10)))

    def J(scale):
        tm = scale * jnp.asarray(TM) * jnp.cos(jnp.arange(12.0))[:, None]
        for _ in range(5):
            tm, _ = one_step(tm, jnp.asarray(MASS), jnp.asarray(MY), jnp.asarray(MX), 0.5,
                             scheme="upwind5", limiter=None)
        return jnp.sum(w * tm / jnp.asarray(MASS))

    s0, h = 1.3, 1.3e-6
    fd = (J(s0 + h) - J(s0 - h)) / (2 * h)
    np.testing.assert_allclose(float(jax.grad(J)(s0)), float(fd), rtol=1e-6)


def _mass_fluxes(kind):
    if kind == "zero":
        return np.zeros(GRID.face_shape(-2)), np.zeros(GRID.face_shape(-1))
    my = 0.3 * np.ones(GRID.face_shape(-2))
    mx = -0.3 * np.ones(GRID.face_shape(-1))
    my[:, ::2] = 0.0
    my[::2, :] = 0.0
    mx[:, ::2] = 0.0
    mx[:, [0, -1]] = 0.0
    return my, mx


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("limiter", [None, "monotone", "positive"])
@pytest.mark.parametrize("flow", ["zero", "alternate"])
@pytest.mark.parametrize("field", ["const", "step"])
def test_grad_finite_adversarial(scheme, limiter, flow, field):
    my, mx = _mass_fluxes(flow)
    base = np.ones((12, 10)) if field == "const" else (np.arange(10) >= 5) * np.ones((12, 1))
    eps = 1e-12 if scheme == "weno5js" else None

    def J(tm):
        def rhs(s):
            return mol_tendency(s, jnp.ones((12, 10)), (my, mx), GRID, axes=(-2, -1),
                                scheme=scheme, limiter=limiter, eps=eps)

        new, _ = ssp_rk3(tm, rhs, 0.5)
        return jnp.sum(new**2)

    grad = jax.grad(J)(jnp.asarray(base, dtype=float))
    assert np.all(np.isfinite(np.asarray(grad)))

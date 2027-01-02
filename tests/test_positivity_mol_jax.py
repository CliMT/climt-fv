import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
from climt_fv.positivity import renormalise_outflow  # noqa: E402
from climt_fv.transport import mol_step  # noqa: E402
from tests.helpers import numpy_vs_jax  # noqa: E402

GRID = CartesianGrid((12, 10), (1.0, 1.0), (True, False))
g = np.random.default_rng(5)
TM = (g.random((12, 10)) > 0.5).astype(float)
TM[3, 4] = 1e-3  # overdrawn cell
MASS = np.ones((12, 10))
MY = 0.6 * np.ones(GRID.face_shape(-2))
MX = 0.7 * np.ones(GRID.face_shape(-1))
MX[:, [0, -1]] = 0.0


def step(tm, mass, my, mx, dt, *, scheme, integrator):
    return mol_step(tm, mass, (my, mx), GRID, dt, axes=(-2, -1), scheme=scheme,
                    integrator=integrator, positive=True)


@pytest.mark.parametrize("integrator", ["ssp_rk3", "ws_rk3"])
def test_parity_positive(integrator):
    numpy_vs_jax(step, (TM, MASS, MY, MX, 1.0), {"scheme": "upwind5", "integrator": integrator})


def test_grad_finite_overdrawn():
    def J(tm):
        return jnp.sum(step(tm, jnp.asarray(MASS), MY, MX, 1.0, scheme="upwind5", integrator="ssp_rk3") ** 2)

    grad = jax.grad(J)(jnp.asarray(TM))
    assert np.all(np.isfinite(np.asarray(grad)))


@pytest.mark.parametrize("size", (1.0, 1e-140, 1e-160, 1e-300, 0.0))
def test_the_gradient_is_finite_where_little_or_nothing_is_left(size):
    held = jnp.asarray(size * np.array([[0.0, 1.0, 0.0, 1.0, 1.0, 0.0]]))

    def kept(held):
        outflow = 3.0 * (held + jnp.roll(held, 1, -1))          # more than the cells hold
        return (1e3 * renormalise_outflow(held, (outflow,), 1.0, axes=(-1,), periodic=(True,))[0]).sum()

    assert jnp.all(jnp.isfinite(jax.grad(kept)(held)))


def test_a_traced_step_or_sink_is_enough():
    """With NumPy fields the length of the step or the sink may be the only traced input."""
    def left(dt, sink):
        (F,), gone = renormalise_outflow(np.full(4, 0.5), (np.ones(4),), dt, axes=(-1,), periodic=(True,), sink=sink)
        return jnp.sum(F) + jnp.sum(gone)

    assert np.isfinite(jax.grad(left)(2.0, np.ones(4)))
    assert np.isfinite(jax.grad(left, argnums=1)(2.0, jnp.ones(4))).all()


def test_the_shares_of_a_cut_under_jax():
    from climt_fv.positivity import outflow_shares

    rng = np.random.default_rng(8)
    held = np.where(rng.random((5, 6)) < 0.4, 0.0, rng.random((5, 6)))
    x, y = rng.standard_normal((5, 6)), rng.standard_normal((5, 6))
    x[:, 2], y[1] = 0.0, 0.0
    kw = {"axes": (-1, -2), "periodic": (True, True)}

    def shares(held, x, y):
        return outflow_shares(held, (x, y), 0.8, **kw)

    args = tuple(map(jnp.asarray, (held, x, y)))
    for a, b in zip(jax.jit(shares)(*args), shares(held, x, y)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)
    for fields in (args, (0 * args[0], *args[1:]), (args[0], 0 * args[1], 0 * args[2])):
        g = jax.grad(lambda *a: sum((s**2).sum() for s in shares(*a)), argnums=(0, 1, 2))(*fields)
        assert all(jnp.isfinite(a).all() for a in g)

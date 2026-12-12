import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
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

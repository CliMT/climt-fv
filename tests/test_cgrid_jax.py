"""C-grid operators with latitude-longitude metrics: NumPy vs JAX, and gradients at the poles."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.cgrid import (  # noqa: E402
    CGridMetrics,
    corner_vorticity,
    divergence,
    grad_to_faces,
    kinetic_energy,
    laplacian_vector,
    mask_walls,
    pv_flux,
    to_centres,
    to_faces,
)
from tests.test_cgrid import SAMPLINGS, _grid, _operators, _random_fields  # noqa: E402


@pytest.fixture(scope="module", params=SAMPLINGS)
def sphere(request):
    """(metrics, random fields) of a small grid."""
    grid = _grid(request.param, 12)
    return CGridMetrics.latlon(grid), _random_fields(grid)


def test_parity(sphere):
    m, f = sphere
    expected = _operators(f, m)
    got = jax.jit(lambda fields: _operators(fields, m))({name: jnp.asarray(a) for name, a in f.items()})
    for name, a in expected.items():
        assert got[name].dtype == jnp.float64, name
        np.testing.assert_allclose(got[name], a, rtol=0, atol=1e-13 * np.max(np.abs(a)), err_msg=name)


def test_gradients_are_finite_at_the_poles(sphere):
    """``len_v`` and ``dist_v`` are 0 on the polar faces: a division by them, even masked, would give NaN here."""
    m, f = sphere

    def loss(u, v):
        Vu, Vv = laplacian_vector(u, v, m, 1.0e5)
        return jnp.sum(divergence(u, v, m)**2) + jnp.sum(Vu**2) + jnp.sum(Vv**2)

    for grad in jax.grad(loss, argnums=(0, 1))(jnp.asarray(f["u"]), jnp.asarray(f["v"])):
        assert np.all(np.isfinite(grad))
        assert np.all(np.asarray(grad)[1:-1] != 0.0)


OPERATORS = {
    "to_faces": lambda f, m: to_faces(f["h"], -1, m),
    "to_centres": lambda f, m: to_centres(f["u"], -1, m),
    "grad_to_faces": lambda f, m: grad_to_faces(f["h"], -2, m),
    "divergence": lambda f, m: divergence(f["U"], f["V"], m),
    "corner_vorticity": lambda f, m: corner_vorticity(f["u"], f["v"], m),
    "kinetic_energy": lambda f, m: kinetic_energy(f["u"], f["v"], m),
    "pv_flux": lambda f, m: pv_flux(f["q"], f["U"], f["V"], m, "energy"),
    "laplacian_vector": lambda f, m: laplacian_vector(f["u"], f["v"], m, 1.0e5),
    "mask_walls": lambda f, m: mask_walls(f["q"], -2, m),
}


@pytest.mark.parametrize("name", list(OPERATORS))
def test_float32_raises(sphere, name):
    """Also where the first product is with a float64 metric, which would hide a float32 input."""
    m, f = sphere
    with pytest.raises(JaxPrecisionError):
        OPERATORS[name]({key: jnp.asarray(a, dtype=jnp.float32) for key, a in f.items()}, m)

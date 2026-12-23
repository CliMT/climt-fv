import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from tests.helpers import numpy_vs_jax  # noqa: E402
from tests.test_fast_step import acoustic_step, initial_state  # noqa: E402


def test_jit_parity():
    numpy_vs_jax(acoustic_step, (initial_state(), 4.0), {}, rtol=1e-13)


def test_grad_is_finite():
    def loss(state):
        (_, p), _ = acoustic_step(state, 4.0)
        return jnp.sum(p**2)

    grads = jax.grad(loss)(tuple(jnp.asarray(f) for f in initial_state()))
    for g in grads:
        assert np.all(np.isfinite(g))
        assert np.max(np.abs(g)) > 0.0

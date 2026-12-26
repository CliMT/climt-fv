"""The cloudy box under JAX: the numbers of NumPy, one compiled run, finite gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.benard import box  # noqa: E402
from tests.test_benard_cloudy import BOTH, STRONG, cloudy  # noqa: E402


@BOTH
def test_a_run_is_that_of_numpy(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, with_entropy=True)
    want = box.run(state, config, STRONG, column, .5, 5).state
    got = box.run(jax.tree_util.tree_map(jnp.asarray, state), config, STRONG, column, .5, 5).state
    assert want.air.water[1].max() > 1e-3 and want.air.water[2].max() > 1e-3
    for a, b in zip(jax.tree_util.tree_leaves(got.air), jax.tree_util.tree_leaves(want.air), strict=True):
        # a vapour of 1e-12 of the air where there is next to no cloud is round-off
        assert abs(np.asarray(a) - b).max() <= 1e-11 * abs(np.asarray(b)).max()
    for name, made in want.ledger.entropy.production.items():
        size = max(map(abs, want.ledger.entropy.production.values()))
        assert float(got.ledger.entropy.production[name]) == pytest.approx(made, abs=1e-9 * size), name


@BOTH
def test_the_gradient_is_finite_without_water(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, shape=(6, 1, 4))

    def warmth(vapour):
        air = state.air._replace(water=(vapour, 0 * vapour, 0 * vapour))
        end = box.step(state._replace(air=air), config, STRONG, column, .5)
        return jnp.sum(end.air.entropy) + jnp.sum(end.air.water[1])

    assert jnp.isfinite(jax.jit(jax.grad(warmth))(jnp.zeros(state.air.mass.shape))).all()

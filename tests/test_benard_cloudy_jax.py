"""The cloudy box under JAX: the numbers of NumPy, one compiled run, finite gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.benard import box  # noqa: E402
from climt_fv.benard.physics import in_air, saturated  # noqa: E402
from tests.test_benard_cloudy import BOTH, STRONG, cloudy  # noqa: E402


@BOTH
def test_a_run_is_that_of_numpy(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, with_entropy=True)
    want = box.run(state, config, STRONG, column, .5, 5).state
    got = box.run(jax.tree_util.tree_map(jnp.asarray, state), config, STRONG, column, .5, 5).state
    assert want.air.water[1].max() > 1e-3 and want.air.water[2].max() > 1e-3
    for a, b in zip(jax.tree_util.tree_leaves(got.air), jax.tree_util.tree_leaves(want.air), strict=True):
        np.testing.assert_allclose(np.asarray(a), b, rtol=0, atol=1e-12 * abs(np.asarray(b)).max())
    for name, made in want.ledger.entropy.production.items():
        size = max(map(abs, want.ledger.entropy.production.values()))
        assert float(got.ledger.entropy.production[name]) == pytest.approx(made, abs=1e-9 * size), name


def finite_without_water(measure, state):
    """Whether the derivative of ``measure``, of the air with this vapour and no other water, is finite where there is
    no vapour either."""
    def of(vapour):
        return measure(state.air._replace(water=(vapour, 0 * vapour, 0 * vapour)))

    return bool(jnp.isfinite(jax.jit(jax.grad(of))(jnp.zeros(state.air.mass.shape))).all())


@BOTH
def test_the_gradient_of_the_cloud_processes_is_finite_without_water(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, shape=(6, 1, 4))

    def measure(air):
        out, fallen = in_air(air, "cloudy", config.dycore, STRONG, config.cloud, .5)
        after = saturated(air, "cloudy", config.cloud, config.dycore, STRONG, column)
        return (sum(jnp.sum(one.energy) + sum(jnp.sum(w) for w in one.water) for one in out.values())
                + jnp.sum(fallen.mass) + jnp.sum(after.entropy) + jnp.sum(after.water[1]))

    assert finite_without_water(measure, state)


@pytest.mark.slow
@BOTH
def test_the_gradient_of_a_step_is_finite_without_water(hydrostatic):
    """Slow only to compile."""
    config, column, state = cloudy(hydrostatic=hydrostatic, shape=(6, 1, 4))

    def measure(air):
        end = box.step(state._replace(air=air), config, STRONG, column, .5)
        return jnp.sum(end.air.entropy) + jnp.sum(end.air.water[1])

    assert finite_without_water(measure, state)

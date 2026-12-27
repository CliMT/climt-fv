"""Several condensates under JAX: the numbers of NumPy."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore import sphere  # noqa: E402
from climt_fv.dycore.model import step  # noqa: E402
from climt_fv.dycore.sources import falling  # noqa: E402
from tests.dycore_sphere_helpers import random_state  # noqa: E402
from tests.test_dycore_condensates import HOW, PLANET, three_waters  # noqa: E402


def close(got, want):
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want), strict=True):
        assert abs(np.asarray(a) - b).max() <= 1e-12 * abs(np.asarray(b)).max()


@pytest.mark.parametrize("how", HOW, ids=str)
def test_a_step_of_the_box(how):
    config, state, column = three_waters(**how)

    def one(state, xp):
        rain = xp.concatenate([0 * state.water[2][:1], 1e-3 * state.water[2]])
        source, _ = falling(rain, state, config, PLANET, which=2)
        return step(state, config, PLANET, column, 2., source)

    close(jax.jit(lambda s: one(s, jnp))(jax.tree_util.tree_map(jnp.asarray, state)), one(state, np))


def test_a_step_on_the_sphere():
    config, state, column = random_state(water=3)
    got = jax.jit(lambda s: sphere.step(s, config, PLANET, column, 20.)[0])(jax.tree_util.tree_map(jnp.asarray, state))
    close(got, sphere.step(state, config, PLANET, column, 20.)[0])

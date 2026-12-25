"""The step with acoustic sub-steps under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import total_energy  # noqa: E402
from climt_fv.dycore.model import max_stable_dt, step  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import held_source, rough_state  # noqa: E402

PLANET = Planet.earth()


def _setting(shape, lattice):
    """(config, state, column, dt) with a step of twice the explicit one."""
    explicit = DycoreConfig(shape, 2e3, lattice)
    state, column = rough_state(explicit, PLANET, 2, hills=100.)
    dt = 2 * max_stable_dt(state, explicit, PLANET)
    return DycoreConfig(shape, 2e3, lattice, n_acoustic=4), state, column, dt


def _fields(state):
    return [*state.wind, state.mass, state.entropy, *state.water, state.z, state.w]


def test_the_step_can_be_traced():
    """Under ``jit`` with the config static, without compiling."""
    config, state, column, dt = _setting((4, 3, 5), "squares")
    new, returned = jax.eval_shape(jax.jit(step, static_argnums=1), state, config, PLANET, column, dt)
    assert new.z.shape == (5, 3, 5) and returned.shape == ()


@pytest.mark.slow  # XLA compiles the step
@pytest.mark.parametrize("shape, lattice", [((4, 1, 6), "squares"), ((4, 4, 5), "squares"), ((4, 4, 5), "hexagons")])
def test_numpy_and_jax_agree(shape, lattice):
    config, want, column, dt = _setting(shape, lattice)
    source = held_source(want)
    got = tree_map(jnp.asarray, want)
    jitted = jax.jit(step, static_argnums=1)
    for _ in range(10):
        want, want_returned = step(want, config, PLANET, column, dt, source)
        got, returned = jitted(got, config, PLANET, column, dt, source)
    assert isinstance(got.mass, jax.Array)
    for a, b in zip([*_fields(got), returned], [*_fields(want), want_returned], strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())


@pytest.mark.slow
def test_the_gradient_is_finite():
    """The final energy in g0, against a centred difference. Without ``jit``: XLA takes more than ten minutes to
    compile the backward pass as a whole."""
    config, state, column, dt = _setting((4, 3, 5), "squares")

    def energy(g0):
        planet, end = PLANET._replace(g0=g0), tree_map(jnp.asarray, state)
        for _ in range(2):
            end, _ = step(end, config, planet, column, dt)
        return total_energy(end, config, planet, column)

    h = 1e-5 * PLANET.g0
    difference = (energy(PLANET.g0 + h) - energy(PLANET.g0 - h)) / (2 * h)
    gradient = jax.grad(energy)(PLANET.g0)
    print(f"gradient {gradient}, difference {difference}")
    assert np.isfinite(gradient) and gradient != 0
    assert float(gradient) == pytest.approx(float(difference), rel=1e-5)

"""The step with acoustic sub-steps under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import balanced_heights, total_energy  # noqa: E402
from climt_fv.dycore.model import max_stable_dt, step  # noqa: E402
from climt_fv.dycore.state import Column, DycoreState  # noqa: E402
from climt_fv.dycore.thermo import sigma  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import held_source, resting_state, rough_state  # noqa: E402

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


@pytest.mark.parametrize("shape, lattice", [((4, 1, 6), "squares"),      # the fast suite compares numbers once
                                            pytest.param((4, 4, 5), "squares", marks=pytest.mark.slow),
                                            pytest.param((4, 4, 5), "hexagons", marks=pytest.mark.slow)])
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


def test_the_limit_under_jit_and_grad():
    """In air at rest no layer passes on mass: the term of the exchange is 0, and the gradient stays finite."""
    config = DycoreConfig((4, 3, 5), 2e3, n_acoustic=4)
    state, column = resting_state(config, PLANET)
    at_rest = tree_map(jnp.asarray, state)

    def limit(state, config, planet, column):
        return max_stable_dt(state, config, planet, column=column)

    want = limit(state, config, PLANET, column)
    assert float(jax.jit(limit, static_argnums=1)(at_rest, config, PLANET, column)) == pytest.approx(want, rel=1e-13)
    gradient = jax.grad(limit)(at_rest, config, PLANET, column)
    assert all(np.isfinite(a).all() for a in _fields(gradient))


# ------------------------------------------------------------------ noise in a wind, at the limit and beyond it


on_the_noise_boxes = pytest.mark.parametrize("shape, lattice", [((10, 1, 12), "squares"), ((10, 12, 12), "squares"),
                                                                ((10, 12, 12), "hexagons")])


def _noisy_wind(shape, lattice, along=(20., 20., 0.), **choices):
    """(config, state, column, limit): 10 layers of equal mass under a lid at 10 hPa, 288 K, cells of 1 km, a wind of
    20 m/s along x and y (on hexagons the third direction is the second less the first) with noise of 1e-6 m/s. The
    ``limit`` is that of the wind without the noise, with no margin. ``along`` holds other winds, one per direction."""
    config = DycoreConfig(shape, 1e3, lattice, **{"n_acoustic": 4, **choices})
    interfaces = np.linspace(1e3, 1e5, shape[0] + 1)[:, None, None]
    column = Column(1e3, np.full((shape[0], 1, 1), 1 / shape[0]))
    zero = np.zeros(shape)
    mass = np.diff(interfaces, axis=0) / PLANET.g0 + zero
    entropy = mass * sigma(288., .5 * (interfaces[1:] + interfaces[:-1]), mass, (), PLANET)
    z = balanced_heights(mass, entropy, (), 0., PLANET, column)
    state = DycoreState(tuple(zero + u for u in along[:len(config.geometry.shifts)]), mass, entropy, (), z, zero)
    limit = max_stable_dt(state, config, PLANET, safety=1., column=column)
    rng = np.random.default_rng(0)
    state = state._replace(wind=tuple(u + rng.uniform(-1e-6, 1e-6, shape) for u in state.wind))
    return config, tree_map(jnp.asarray, state), column, limit


def _noise(state):
    """The largest departure of the wind from its mean in the layer."""
    return max(float(jnp.abs(u - u.mean((-2, -1), keepdims=True)).max()) for u in state.wind)


def _growth_of_the_noise(shape, lattice, factor, steps, **choices):
    """The noise after ``steps`` of ``factor`` x the limit, over that at the start."""
    config, state, column, limit = _noisy_wind(shape, lattice, **choices)
    jitted, start = jax.jit(step, static_argnums=1), _noise(state)
    for _ in range(steps):
        state, _ = jitted(state, config, PLANET, column, factor * limit)
    ratio = _noise(state) / start
    print(f"{lattice} {shape}: {steps} steps of {factor} x {limit:.3f} s, noise end/start {ratio:.3g}, "
          f"per step {ratio**(1 / steps):.4f}")
    return ratio


@pytest.mark.slow
@on_the_noise_boxes
def test_noise_does_not_grow_at_the_limit(shape, lattice):
    assert _growth_of_the_noise(shape, lattice, 1., 400) < 1


@pytest.mark.slow
@pytest.mark.parametrize("n_acoustic, sound_damping", ((2, .05), (4, .5)))
def test_noise_does_not_grow_where_the_sub_step_sets_the_limit(n_acoustic, sound_damping):
    """The damping makes the longest stable sub-step shorter, by sqrt(1 + 4 sound_damping). At rest, as a wind brings a
    margin of its own."""
    assert _growth_of_the_noise((10, 1, 12), "squares", 1., 400, along=(0.,), n_acoustic=n_acoustic,
                                sound_damping=sound_damping) < 1


@pytest.mark.slow
@on_the_noise_boxes
def test_noise_grows_beyond_the_limit(shape, lattice):
    """Negative control, through ``step``, as ``run`` refuses such a step. With the damping of sound the noise still
    shrinks at 1.4 x the limit, and at 1.5 x the run blows up."""
    assert not _growth_of_the_noise(shape, lattice, 1.5, 200) < 10       # not a number is growth too


# From 60 m/s in the top layer to -20 m/s in the lowest. The lowest Richardson number is 3.6: the air itself is stable.
SHEAR = np.linspace(60., -20., 10)[:, None, None]


@pytest.mark.slow
@pytest.mark.parametrize("damping, grows", ((None, False), (0., True)))
def test_sound_does_not_grow_in_wind_with_shear(damping, grows):
    """At the default step, 0.8 x the limit, for an hour (issue 136). The negative control has no damping: the terms
    held over a stage feed the waves of sound that turn half a circle per step."""
    choices = {} if damping is None else {"sound_damping": damping}
    ratio = _growth_of_the_noise((10, 1, 48), "squares", .8, 640, along=(SHEAR,), **choices)
    assert not ratio < 1e3 if grows else ratio < 1      # not a number is growth too


@pytest.mark.slow
@pytest.mark.parametrize("lattice, along", (("squares", (SHEAR, 0. * SHEAR)),
                                            ("hexagons", (SHEAR, .5 * SHEAR, -.5 * SHEAR))))
def test_sound_does_not_grow_in_wind_with_shear_in_three_dimensions(lattice, along):
    assert _growth_of_the_noise((10, 24, 24), lattice, .8, 640, along=along) < 1

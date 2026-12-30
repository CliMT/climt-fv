"""The dycore's run loop under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.driver import _jax_chunk  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import total_energy  # noqa: E402
from climt_fv.dycore.model import max_stable_dt, run, step, tendency  # noqa: E402
from climt_fv.dycore.sources import Sources  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402
from tests.dycore_helpers import rough_state  # noqa: E402
from tests.helpers import compiled_chunks  # noqa: E402

PLANET = Planet.earth()


def _to_jax(tree):
    return tree_map(jnp.asarray, tree)


def _fields(state):
    return [*state.wind, state.mass, state.entropy, *state.water, state.z, state.w]


def _heating(state, t, config, planet, column):
    """A heating that grows in time, on either array library."""
    return Sources.zero(state)._replace(energy=10. * t * state.mass / state.mass)


@pytest.mark.parametrize("lattice, hydrostatic", [("squares", False), ("squares", True), ("hexagons", False)])
def test_numpy_and_jax_agree(lattice, hydrostatic):
    config = DycoreConfig((4, 4, 5), 2e3, lattice, hydrostatic)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    dt = max_stable_dt(state, config, PLANET)
    options = dict(processes=_heating, save_every=10, check_every=7)
    want = run(state, config, PLANET, column, dt, 20, **options)
    got = run(_to_jax(state), config, PLANET, column, dt, 20, **options)
    assert isinstance(got.state.mass, jax.Array)
    for a, b in zip(_fields(got.state) + _fields(got.snapshots) + [got.flux],
                    _fields(want.state) + _fields(want.snapshots) + [want.flux], strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())


@pytest.mark.slow  # XLA takes a few minutes to compile the backward pass
def test_grad_of_the_final_energy_in_gravity():
    """Against a centred difference in g0."""
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    dt = .9 * max_stable_dt(state, config, PLANET)

    def energy(g0):
        planet = PLANET._replace(g0=g0)
        end = run(_to_jax(state), config, planet, column, dt, 5, check_every=3).state
        return total_energy(end, config, planet, column)

    step = 1e-5 * PLANET.g0
    difference = (energy(PLANET.g0 + step) - energy(PLANET.g0 - step)) / (2 * step)
    gradient = jax.grad(energy)(PLANET.g0)
    assert np.isfinite(gradient) and gradient != 0
    assert float(gradient) == pytest.approx(float(difference), rel=1e-5)


def test_a_too_long_step_is_refused_under_grad():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    dt = 3 * max_stable_dt(state, config, PLANET)

    def mass(r_dry):
        planet = PLANET._replace(r_dry=r_dry)
        return jnp.sum(run(_to_jax(state), config, planet, column, dt, 1).state.mass)

    with pytest.raises(ValueError, match="stability limit"):
        jax.grad(mass)(PLANET.r_dry)


def test_a_failed_run_names_the_step():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    dt = max_stable_dt(state, config, PLANET)

    def processes(s, t, *args):
        return Sources.zero(s)._replace(energy=0 * s.mass + jnp.where(t > 4.5 * dt, jnp.nan, 0.))

    with pytest.raises(FloatingPointError, match="^step 8: "):
        run(_to_jax(state), config, PLANET, column, dt, 20, processes=processes, check_every=4)


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_the_shape_checks_pass_and_refuse_under_transformations(hydrostatic):
    """Traced only (``eval_shape``): compiling the backward pass of a step takes half a minute."""
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    state, column = rough_state(config, PLANET, 2)
    pair = tree_map(lambda c: jnp.stack([c, c]), _to_jax(state))

    def one(config, brought):
        def advance(state):
            sources = Sources.zero(state)._replace(energy=brought, mass=1e-4 * brought, force_w=brought)
            return step(state, config, PLANET, column, 1., sources)[0]
        return advance

    def scalar(advance):
        return lambda state: jnp.sum(advance(state).mass)

    for brought in (1., jnp.asarray(1.), np.ones(config.shape)):
        good = one(config, brought)
        assert jax.eval_shape(jax.jit(good), state).mass.shape == config.shape
        assert jax.eval_shape(jax.vmap(good), pair).z.shape == (2, 5, 3, 5)
        assert jax.eval_shape(jax.grad(scalar(good)), _to_jax(state)).w.shape == config.shape
        moved = jax.eval_shape(lambda s: tendency(s, config, PLANET, column, Sources.zero(s)), state)[0]
        assert moved.entropy.shape == config.shape
    bad = one(DycoreConfig((4, 3, 6), 2e3, hydrostatic=hydrostatic), 1.)
    for transformed, given in ((jax.jit(bad), state), (jax.vmap(bad), pair), (jax.grad(scalar(bad)), _to_jax(state))):
        with pytest.raises(ValueError, match=r"\(4, 3, 5\).*\(4, 3, 6\)"):
            jax.eval_shape(transformed, given)


def test_vmap_works_over_steps_but_not_over_runs_of_states():
    """As the docstring of ``run`` says."""
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    dt = .9 * max_stable_dt(state, config, PLANET)
    pair = tree_map(lambda c: jnp.stack([c, 1.001 * c]), _to_jax(state))
    both = jax.vmap(lambda s: step(s, config, PLANET, column, dt)[0])(pair)
    for k in range(2):
        alone = step(tree_map(lambda c: c[k], pair), config, PLANET, column, dt)[0]
        for a, b in zip(_fields(both), _fields(alone), strict=True):
            np.testing.assert_allclose(a[k], b, rtol=0, atol=1e-12 * np.abs(b).max())
    with pytest.raises(jax.errors.TracerBoolConversionError):
        jax.vmap(lambda s: run(s, config, PLANET, column, dt, 1).state)(pair)


def test_two_planets_share_one_compilation():
    config = DycoreConfig((3, 4, 7), 2e3)  # a shape no other test uses, so the first run compiles here
    state, column = rough_state(config, PLANET, 1)
    planets = (PLANET, PLANET._replace(g0=3.7, r_dry=190., cp_dry=840.))
    dt = min(max_stable_dt(state, config, p) for p in planets)
    before = compiled_chunks()
    ends = [run(_to_jax(state), config, p, column, dt, 5, check_every=3).state for p in planets]
    assert _jax_chunk()._cache_size() - before == 1
    assert np.abs(np.asarray(ends[0].mass - ends[1].mass)).max() > 0


@pytest.mark.parametrize("options", ({}, {"hydrostatic": True}, {"n_acoustic": 4}))
def test_any_one_input_of_the_limit_may_be_traced(options):
    """The others are NumPy arrays."""
    config = DycoreConfig((4, 3, 5), 2e3, **options)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    inputs = {**state._asdict(), "g0": PLANET.g0, "p_ref": PLANET.p_ref, "shares": column.shares}
    del inputs["tracers"]

    def limit(**given):
        given = {**inputs, **given}
        planet = PLANET._replace(g0=given.pop("g0"), p_ref=given.pop("p_ref"))
        shares = given.pop("shares")
        return max_stable_dt(state._replace(**given), config, planet, column=column._replace(shares=shares))

    for name, value in inputs.items():
        got = jax.jit(lambda x, name=name: limit(**{name: x}))(_to_jax(value))
        assert float(got) == pytest.approx(float(limit()), rel=1e-13), name

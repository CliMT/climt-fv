"""The run loop on the toy model of ``test_driver`` under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.driver import _jax_chunk, run  # noqa: E402
from tests.helpers import assert_tree_allclose, compiled_chunks  # noqa: E402
from tests.test_driver import (Pair, check_health_with_inputs, check_ramp, decay_step, finite,  # noqa: E402
                               finite_guard, initial)


def _to_jax(state):
    return Pair(*(jnp.asarray(x) for x in state))


def _bounded(xp, state):
    size = xp.max(xp.abs(state.a))
    return size < 100.0, size


def _bounded_guard(n, dt, ok, size):
    if not bool(ok):
        raise FloatingPointError(f"step {n}: |y| reached 100")


def test_jax_matches_numpy():
    kw = dict(health=finite, guard=finite_guard, traced=0.3, save_every=4, check_every=3)
    ref = run(decay_step, initial(), 0.1, 10, **kw)
    got = run(decay_step, _to_jax(initial()), 0.1, 10, **kw)
    assert isinstance(got.state, Pair) and isinstance(got.state.a, jax.Array)
    assert_tree_allclose(got.state, ref.state, rtol=1e-13)
    assert_tree_allclose(got.snapshots, ref.snapshots, rtol=1e-13)
    assert got.flux == ()
    assert got.t == ref.t


@pytest.mark.parametrize("nsteps", [0, 1, 7])
def test_time_dependent_step_with_flux(nsteps):
    """Seven steps in chunks of three: the last chunk is masked, and t carries over from one chunk to the next."""
    check_ramp(_to_jax(initial()), nsteps)


def test_health_with_inputs():
    check_health_with_inputs(_to_jax(initial()))


def test_grad_through_run():
    """The final state is (1 − k dt)ⁿ y₀, so d(Σy)/dk = −n dt (1 − k dt)ⁿ⁻¹ Σy₀."""
    k, dt, n = 0.3, 0.1, 10
    y0 = initial()

    def total(k):
        y = run(decay_step, _to_jax(y0), dt, n, health=finite, guard=finite_guard, traced=k, check_every=4).state
        return jnp.sum(y.a) + jnp.sum(y.b)

    want = -n * dt * (1 - k * dt) ** (n - 1) * (np.sum(y0.a) + np.sum(y0.b))
    assert float(jax.grad(total)(k)) == pytest.approx(want, rel=1e-12)


def test_grad_wrt_initial_state():
    """The final state is (1 − k dt)ⁿ y₀, so d(Σy)/dy₀ = (1 − k dt)ⁿ for every element."""
    k, dt, n = 0.3, 0.1, 10

    def total(y0):
        y = run(decay_step, y0, dt, n, health=finite, guard=finite_guard, traced=k, check_every=4).state
        return jnp.sum(y.a) + jnp.sum(y.b)

    for g in jax.grad(total)(_to_jax(initial())):
        np.testing.assert_allclose(np.asarray(g), (1 - k * dt) ** n, rtol=1e-12)


def test_guard_runs_under_grad():
    """y₀ = 1 and k dt = 3, so |y| = 2ⁿ passes 100 at step 7, and the check at step 10 raises. The health check returns
    a boolean, concrete under grad, and a float, which is a tracer: one tracer must not switch the guard off."""
    y0 = Pair(jnp.ones(3), jnp.ones(2))

    def total(k):
        return jnp.sum(run(decay_step, y0, 0.1, 20, health=_bounded, guard=_bounded_guard, traced=k,
                           check_every=5).state.a)

    with pytest.raises(FloatingPointError, match="^step 10:"):
        jax.grad(total)(30.0)


def test_traced_change_does_not_recompile():
    y0 = _to_jax(initial(m=7))  # a shape no other test uses, so the first run compiles here
    before = compiled_chunks()
    slow, fast = (run(decay_step, y0, 0.1, 10, health=finite, guard=finite_guard, traced=k, check_every=4).state.a
                  for k in (0.3, 0.6))
    assert _jax_chunk()._cache_size() - before == 1
    assert np.all(np.asarray(fast) < np.asarray(slow))


def test_a_jax_input_makes_a_jax_run():
    """A NumPy state with a traced or a JAX input runs the scan, as a JAX state does."""
    kw = dict(health=finite, guard=finite_guard, check_every=3)

    def total(k):
        return jnp.sum(run(decay_step, initial(), 0.1, 4, traced=k, **kw).state.a)

    assert isinstance(run(decay_step, initial(), 0.1, 4, traced=jnp.asarray(0.3), **kw).state.a, jax.Array)
    np.testing.assert_allclose(jax.grad(total)(0.3), (total(0.3 + 1e-6) - total(0.3 - 1e-6)) / 2e-6, rtol=1e-8)


@pytest.mark.parametrize("state", [initial(), _to_jax(initial())], ids=["numpy", "jax"])
def test_single_precision_inputs_are_refused(state):
    for given in (dict(traced=jnp.float32(0.3), dt=0.1), dict(traced=0.3, dt=jnp.float32(0.1))):
        with pytest.raises(JaxPrecisionError):
            run(decay_step, state, given["dt"], 2, health=finite, guard=finite_guard, traced=given["traced"])


def test_no_step_beyond_the_end():
    """The steps that a chunk computes and discards stay within the run, so what fails only later breaks no gradient."""
    def step(state, t, dt, k, static):          # its derivative by k is infinite at t = 0.4, the end of the run
        return Pair(*(y + dt * jnp.sqrt(k * (0.4 - t)) for y in state)), ()

    def total(k):
        return jnp.sum(run(step, _to_jax(initial()), 0.1, 4, health=finite, guard=finite_guard, traced=k,
                           check_every=3).state.a)

    assert np.isfinite(jax.grad(total)(1.0))

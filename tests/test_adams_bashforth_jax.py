"""Adams–Bashforth steps under JAX: jit, the run loop and gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import adams_bashforth, driver  # noqa: E402

START = np.linspace(0.5, 1.0, 6)


def rhs(y):
    return -y**2, 3.0 * y


def step(carry, t, dt, traced, static):
    state, flux, history = adams_bashforth(carry[0], rhs, dt, carry[1])
    return (state, history), flux


def health(xp, carry):
    return (xp.all(xp.isfinite(carry[0])),)


def guard(n, dt, finite):
    if not finite:
        raise FloatingPointError(f"step {n}")


def history(y, order):
    return tuple(rhs(y * (1.0 + 0.1 * k)) for k in range(1, order))


@pytest.mark.parametrize("order", (1, 3, 5))
def test_one_step_agrees_with_numpy(order):
    expected = adams_bashforth(START, rhs, 0.1, history(START, order))
    y = jnp.asarray(START)
    got = jax.jit(lambda y, past: adams_bashforth(y, rhs, 0.1, past))(y, history(y, order))
    assert jax.tree.structure(got) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(expected)):
        np.testing.assert_allclose(a, b, rtol=1e-15)


def test_the_run_loop_carries_the_history():
    def run(y):
        return driver.run(step, (y, history(y, 3)), 0.05, 30, health=health, guard=guard, check_every=10)

    ours, theirs = run(START), run(jnp.asarray(START))
    np.testing.assert_allclose(theirs.state[0], ours.state[0], rtol=1e-14)
    np.testing.assert_allclose(theirs.flux, ours.flux, rtol=1e-14)


def test_gradient_through_the_history():
    def end(scale):
        y, past = scale * START, history(scale * START, 3)
        for _ in range(5):
            y, _, past = adams_bashforth(y, rhs, 0.1, past)
        return (y**2).sum()

    eps = 1e-5
    expected = (end(1.0 + eps) - end(1.0 - eps)) / (2 * eps)
    assert float(jax.grad(end)(1.0)) == pytest.approx(expected, rel=1e-8)

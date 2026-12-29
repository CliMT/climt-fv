"""The promises about tracers under JAX, for the toy model."""

import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from tests import tracer_promises as promise  # noqa: E402
from tests.tracer_toy import step, toy  # noqa: E402

ALL = (promise.uniform, promise.conserved, promise.air_unchanged, promise.alone,
       promise.each_as_alone, promise.never_negative, promise.limited)
COMPILED = jax.jit(step, static_argnums=(1, 2))


@pytest.mark.parametrize("check", ALL)
def test_the_compiled_toy_keeps_every_promise(check):
    check(promise.in_jax(toy(COMPILED)))


def test_numpy_and_jax_agree():
    promise.numpy_is_jax(toy())
    promise.numpy_is_jax(toy(), compiled=promise.in_jax(toy(COMPILED)))


def test_a_step_that_differs_in_jax_is_found():
    def other(state, limiter, positive):
        new = step(state, limiter, positive)
        return new._replace(mass=new.mass * (1 + 1e-9)) if isinstance(new.mass, jax.Array) else new

    with pytest.raises(AssertionError):
        promise.numpy_is_jax(toy(other))


def test_the_gradient_is_finite():
    promise.gradient(toy())


def test_a_gradient_that_is_not_finite_is_found():
    def rooted(state, limiter, positive):
        new = step(state, limiter, positive)
        return new._replace(tracers=abs(new.tracers)**.5)

    with pytest.raises(AssertionError):
        promise.gradient(toy(rooted))


def test_a_gradient_that_is_zero_is_found():
    def stopped(state, limiter, positive):
        new = step(state, limiter, positive)
        return new._replace(tracers=jax.lax.stop_gradient(new.tracers))

    with pytest.raises(AssertionError):
        promise.gradient(toy(stopped))

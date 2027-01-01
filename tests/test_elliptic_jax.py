"""``climt_fv.elliptic`` under JAX: the numbers of NumPy, jit, vmap and gradients."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.elliptic import solve  # noqa: E402
from tests.test_elliptic import TOPOLOGIES, system  # noqa: E402

SHAPE = (9, 10)  # of all tests but the parity test: JAX compiles anew for every shape


def as_jax(kw):
    return {**kw, **{name: jnp.asarray(kw[name]) for name in ("r", "cu", "cv")}}


def a_system(a, seed):
    _, kw, wet = system(SHAPE, (True, False), 0.3, a, seed)
    return as_jax(kw), wet


@pytest.mark.parametrize("shape", [(16, 16), (13, 18), (7, 1), (1, 9)])
@pytest.mark.parametrize("periodic", TOPOLOGIES)
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_it_agrees_with_numpy(shape, periodic, a):
    _, kw, wet = system(shape, periodic, 0.3, a, seed=1)
    expected = solve(**kw)
    got = solve(**as_jax(kw))
    assert isinstance(got.x, jax.Array) and got.x.dtype == jnp.float64
    np.testing.assert_allclose(got.x, expected.x, rtol=0, atol=1e-12 * np.abs(expected.x).max())
    assert abs(int(got.iterations) - expected.iterations) <= 1
    assert got.residual <= 1e-10
    assert np.all(np.asarray(got.x)[~wet] == 0.0)


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_the_gradient_matches_finite_differences(a):
    kw, _ = a_system(a, seed=20)
    rng = np.random.default_rng(21)
    w = rng.standard_normal(SHAPE)
    fields = kw["r"], kw["cu"], kw["cv"]

    @jax.jit
    def loss(r, cu, cv):
        return jnp.sum(w * solve(**{**kw, "r": r, "cu": cu, "cv": cv}, tol=1e-13).x ** 2)

    gradients = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*fields)
    for k, (scale, h) in enumerate([(1.0, 1e-3), (1e8, 1e-5), (1e8, 1e-5)]):
        direction = scale * rng.uniform(-1, 1, fields[k].shape)
        plus, minus = (loss(*(f + sign * h * direction if i == k else f for i, f in enumerate(fields)))
                       for sign in (1, -1))
        difference = float(plus - minus) / (2 * h)
        assert float(jnp.sum(gradients[k] * direction)) == pytest.approx(difference, rel=1e-5)
        tangents = tuple(jnp.asarray(direction) if i == k else jnp.zeros_like(f) for i, f in enumerate(fields))
        assert float(jax.jvp(loss, fields, tangents)[1]) == pytest.approx(difference, rel=1e-5)


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_gradients_are_finite_where_nothing_flows(a):
    kw, wet = a_system(a, seed=22)
    rng = np.random.default_rng(23)
    w = rng.standard_normal(SHAPE)
    cu, cv = (jnp.where(rng.uniform(size=kw[name].shape) < 0.3, 0.0, kw[name]) for name in ("cu", "cv"))
    fields = jnp.zeros(SHAPE), cu, cv

    def run(r, cu, cv):
        return solve(**{**kw, "r": r, "cu": cu, "cv": cv})

    def losses(*f):
        x = run(*f).x
        return jnp.stack([jnp.sum(w * x ** 2), jnp.sum(w * x)])  # the cotangent of the first is 0 where x is

    reverse = jax.jit(jax.jacrev(losses, argnums=(0, 1, 2)))(*fields)
    assert all(np.all(np.isfinite(g)) for g in reverse)
    assert np.any(np.asarray(reverse[0][1]) != 0.0)
    forward = jax.jit(lambda *f: jax.jvp(losses, f, tuple(jnp.ones_like(g) for g in f))[1])(*fields)
    assert np.all(np.isfinite(forward))
    solution = jax.jit(run)(*fields)
    assert np.all(solution.x == 0.0) and solution.iterations == 0 and solution.residual == 0.0


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_it_runs_under_jit_and_vmap(a):
    kw, _ = a_system(a, seed=24)
    r = jnp.asarray(np.random.default_rng(25).standard_normal((4, *SHAPE)))
    one = jax.jit(lambda r: solve(**{**kw, "r": r}))
    together = jax.jit(jax.vmap(one))(r)
    for k in range(4):
        alone = one(r[k])
        np.testing.assert_allclose(together.x[k], alone.x, rtol=0, atol=1e-9 * np.abs(alone.x).max())
        assert together.iterations[k] == alone.iterations and together.residual[k] <= 1e-10


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_guess_is_a_start_without_a_gradient(a):
    kw, _ = a_system(a, seed=26)
    w = np.random.default_rng(27).standard_normal(SHAPE)
    run = jax.jit(lambda guess: solve(**kw, guess=guess))
    first = solve(**kw)
    again = run(first.x)
    assert first.iterations > 0 and again.iterations == 0
    np.testing.assert_allclose(again.x, first.x, rtol=0, atol=1e-9 * np.abs(first.x).max())

    def loss(r, guess):
        return jnp.sum(w * solve(**{**kw, "r": r}, guess=guess).x)

    with_r, with_guess = jax.jit(jax.grad(loss, argnums=(0, 1)))(kw["r"], first.x)
    without = jax.jit(jax.grad(lambda r: loss(r, None)))(kw["r"])
    assert np.all(with_guess == 0.0)
    np.testing.assert_allclose(with_r, without, rtol=0, atol=1e-8 * np.abs(without).max())


def test_an_r_uniform_under_a_lid_has_the_gradient_of_any_other():
    kw, wet = a_system(0.0, seed=28)
    w = np.random.default_rng(29).standard_normal(SHAPE)

    def gradient(r, w):
        return jax.grad(lambda r: jnp.sum(w * solve(**{**kw, "r": r}).x))(r)

    gradient = jax.jit(gradient)
    uniform = jnp.full(SHAPE, 0.1)
    assert np.all(solve(**{**kw, "r": uniform}).x == 0.0)
    expected = gradient(kw["r"], w)
    np.testing.assert_allclose(gradient(uniform, w), expected, rtol=0, atol=1e-8 * np.abs(expected).max())
    # a loss that is uniform in each basin does not depend on r, and the round-off of its right side is not solved
    flat = gradient(kw["r"], jnp.ones(SHAPE))
    assert np.abs(flat).max() <= 1e-10 * np.abs(expected).max()


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_an_r_that_is_not_finite_is_not_solved(a):
    kw, wet = a_system(a, seed=13)
    run = jax.jit(lambda r: solve(**{**kw, "r": r}))
    for value in np.nan, np.inf, 1e200:  # the last overflows in the norm
        assert not run(kw["r"].at[tuple(np.argwhere(wet)[0])].set(value)).residual <= 1e-10, value


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_derivative_whose_right_side_is_not_finite_is_not_0(a, value):
    kw, wet = a_system(a, seed=30)
    m = kw["m"]
    fields = kw["r"], kw["cu"], kw["cv"]
    w = jnp.asarray(np.random.default_rng(31).standard_normal(SHAPE))
    sea, land = tuple(np.argwhere(wet)[0]), tuple(np.argwhere(~wet)[0])

    def run(r, cu, cv):
        return solve(**{**kw, "r": r, "cu": cu, "cv": cv}).x

    backward = jax.jit(lambda cotangent: jax.vjp(run, *fields)[1](cotangent))
    for gradient, used in zip(backward(w.at[sea].set(value)), (wet, m.open_u, m.open_v)):
        gradient = np.asarray(gradient)
        assert not np.all(np.isfinite(gradient[used]))
        assert np.any(gradient != 0.0)
    for gradient, expected in zip(backward(w.at[land].set(value)), backward(w)):
        np.testing.assert_array_equal(gradient, expected)

    forward = jax.jit(lambda dr: jax.jvp(lambda r: run(r, *fields[1:]), (fields[0],), (dr,))[1])
    tangent = np.asarray(forward(w.at[sea].set(value)))
    assert np.all(np.isnan(tangent[wet])) and np.all(tangent[~wet] == 0.0)
    np.testing.assert_array_equal(forward(w.at[land].set(value)), forward(w))
    np.testing.assert_array_equal(run(fields[0].at[land].set(value), *fields[1:]), run(*fields))


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_the_tolerance_of_a_derivative_is_relative_to_its_right_side(a):
    kw, _ = a_system(a, seed=32)
    w = np.random.default_rng(33).standard_normal(SHAPE)
    gradient = jax.jit(jax.grad(lambda r, scale: scale * jnp.sum(w * solve(**{**kw, "r": r}).x ** 2)))
    expected = np.asarray(gradient(kw["r"], 1.0))
    for scale in 1e-12, 1e12:
        np.testing.assert_allclose(gradient(kw["r"], scale), scale * expected, rtol=0,
                                   atol=1e-9 * scale * np.abs(expected).max())


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_vmap_of_a_gradient_over_r_and_cu(a):
    kw, _ = a_system(a, seed=34)
    rng = np.random.default_rng(35)
    w = rng.standard_normal(SHAPE)
    r = jnp.asarray(rng.standard_normal((3, *SHAPE)))
    cu = kw["cu"] * jnp.asarray(1 + rng.uniform(size=(3, *kw["cu"].shape)))
    one = jax.jit(jax.grad(lambda r, cu: jnp.sum(w * solve(**{**kw, "r": r, "cu": cu}).x ** 2), argnums=(0, 1)))
    together = jax.jit(jax.vmap(one))(r, cu)
    for k in range(3):
        for got, alone in zip(together, one(r[k], cu[k])):
            np.testing.assert_allclose(got[k], alone, rtol=0, atol=1e-9 * np.abs(alone).max())


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_the_gradient_of_a_solve_with_a_coefficient_that_is_not_finite_is_not_0(a):
    kw, wet = a_system(a, seed=13)
    m = kw["m"]
    w = np.random.default_rng(36).standard_normal(SHAPE)
    losses = (lambda x: jnp.sum(x ** 2)), (lambda x: jnp.sum(w * x))  # a cotangent that is not finite, and one that is
    gradients = [jax.jit(jax.grad(lambda r, cu, cv, loss=loss: loss(solve(**{**kw, "r": r, "cu": cu, "cv": cv}).x),
                                  argnums=(0, 1))) for loss in losses]
    fields = {name: kw[name] for name in ("r", "cu", "cv")}
    for name, is_open in ("cu", m.open_u), ("cv", m.open_v):
        face = tuple(np.argwhere(is_open)[0])
        for value in np.nan, np.inf:
            bad = {**fields, name: fields[name].at[face].set(value)}
            for gradient in gradients:
                for g, used in zip(gradient(*bad.values()), (wet, m.open_u)):
                    g = np.asarray(g)
                    assert not np.all(np.isfinite(g[used])) and np.any(g != 0.0), (name, value)
    for value in np.nan, np.inf:
        closed = {**fields, "cu": jnp.where(m.open_u, fields["cu"], value),
                  "cv": jnp.where(m.open_v, fields["cv"], value)}
        for gradient in gradients:
            for got, expected in zip(gradient(*closed.values()), gradient(*fields.values())):
                np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_guess_much_larger_than_the_solution_is_not_used(a):
    kw, _ = a_system(a, seed=12)
    guess = solve(**kw).x
    small = {**kw, "r": 1e-6 * jnp.asarray(np.random.default_rng(15).standard_normal(SHAPE))}
    run = jax.jit(lambda guess: solve(**small, guess=guess))
    without, with_it = jax.jit(lambda: solve(**small))(), run(guess)
    assert with_it.residual <= 1e-10 and with_it.iterations == without.iterations
    np.testing.assert_allclose(with_it.x, without.x, rtol=0, atol=1e-12 * np.abs(without.x).max())
    nan = run(guess.at[jnp.asarray(kw["m"].wet)].set(np.nan))
    assert np.all(np.isnan(np.asarray(nan.x)[kw["m"].wet])) and not nan.residual <= 1e-10


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_the_gradient_through_steps_that_carry_x_as_the_guess(a):
    """As an ocean model steps: the right side depends on the last x, which is also the guess of the next solve."""
    kw, _ = a_system(a, seed=37)
    rng = np.random.default_rng(38)
    w = rng.standard_normal(SHAPE)

    @jax.jit
    def loss(r, cu):
        def step(x, k):
            x = solve(**{**kw, "r": 0.5 * x + jnp.cos(k) * r, "cu": cu}, guess=x, tol=1e-13).x
            return x, None

        x, _ = jax.lax.scan(step, jnp.zeros(SHAPE), jnp.arange(4.0))
        return jnp.sum(w * x ** 2)

    fields = kw["r"], kw["cu"]
    gradients = jax.jit(jax.grad(loss, argnums=(0, 1)))(*fields)
    for k, (scale, h) in enumerate([(1.0, 1e-3), (1e8, 1e-5)]):
        direction = scale * rng.uniform(-1, 1, fields[k].shape)
        plus, minus = (loss(*(f + sign * h * direction if i == k else f for i, f in enumerate(fields)))
                       for sign in (1, -1))
        assert float(jnp.sum(gradients[k] * direction)) == pytest.approx(float(plus - minus) / (2 * h), rel=1e-5)

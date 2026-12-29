"""Rain that falls through a column in one implicit step: budgets, limits, step lengths, and JAX."""

import numpy as np
import pytest

from climt_fv import settle_column

# Rain on Earth, about: 6 m/s at 1 g/m3. The least content keeps the power law above 0.
RAIN = (15., .13, 1e-9)
N, NCOL = 12, 5


@pytest.fixture(params=["numpy", pytest.param("jax", marks=pytest.mark.jax)])
def convert(request):
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        return jax.numpy.asarray
    return np.asarray


def column(n=N, ncol=NCOL, seed=0):
    """Contents (kg/m2, a third of them 0) and depths (m)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0., 2., (n, ncol)) * (rng.random((n, ncol)) > .33), rng.uniform(50., 800., (n, ncol))


def lose(layers, held, available):
    """Evaporates at a rate that goes with what is held, at most what there is."""
    want = layers["rate"] * held
    gone = available * want / (1. + want)
    return -gone, {"gone": gone, "held": held}


def close(out, content, gain=0.):
    """Water of each layer: what it has and gets is what it holds and loses."""
    held, through = np.asarray(out.held), np.asarray(out.through)
    size = np.abs(content).sum(axis=0) + np.abs(gain).sum()
    assert np.all(np.abs(held + through[:-1] - content - through[1:] - gain) <= 1e-15 * size)
    assert np.all(np.abs(held.sum(0) + through[0] - content.sum(0) - np.sum(gain * np.ones_like(held), axis=0))
                  <= 3e-15 * size)


@pytest.mark.parametrize("dt", (1., 600., 3600.))
def test_water_closes_and_nothing_goes_below_zero(convert, dt):
    content, depth = column()
    rate = np.full((N, NCOL), 1e-3 * dt)
    out = settle_column(convert(content), convert(depth), dt, RAIN, lose, {"rate": convert(rate)})
    gone = np.asarray(out.report["gone"])
    assert out.held.shape == gone.shape == (N, NCOL) and out.through.shape == (N + 1, NCOL)
    close(out, content, -gone)
    assert np.all(np.asarray(out.through[-1]) == 0) and np.asarray(out.held).min() >= 0
    assert np.asarray(out.through).min() >= 0 and gone.sum() > 0


def test_one_speed_for_all_is_solved_by_hand(convert):
    content, depth = column()
    out = settle_column(convert(content), convert(depth), 300., (5., 0., 1e-9))
    above, held = np.zeros(NCOL), np.empty((N, NCOL))
    for k in reversed(range(N)):
        held[k] = (content[k] + above) / (1 + 5. * 300. / depth[k])
        above = held[k] * 5. * 300. / depth[k]
    np.testing.assert_allclose(out.held, held, rtol=1e-13)
    np.testing.assert_allclose(out.through[0], above, rtol=1e-13)
    assert out.report is None


@pytest.mark.parametrize("exponent", (.05, .13, .5, 1.))
def test_what_falls_out_is_the_speed_of_what_is_left(convert, exponent):
    """(dt / depth) V held is what went through the bottom, at Courant numbers from 0.01 to 1000."""
    content = np.geomspace(1e-9, 10., 40)[None]
    depth = np.full_like(content, 100.)
    for courant in (.01, 1., 30., 1000.):
        dt = courant * 100. / 6.
        held = np.asarray(settle_column(convert(content), convert(depth), dt, (15., exponent, 1e-9)).held)
        speed = 15. * np.maximum(held / depth, 1e-9)**exponent
        assert np.all(np.abs(held * (1 + dt / depth * speed) - content) <= 1e-14 * content)
        assert np.all(held > 0) and np.all(held < content)


def test_a_steady_supply_gives_a_steady_flux(convert):
    """Whatever the step: rain made at 10 mm/h in the top layer reaches the ground at 10 mm/h."""
    supply = np.zeros((N, 1))
    supply[-1] = 10. / 3600.
    depth = np.full((N, 1), 300.)
    for dt in (30., 3600.):
        def step(held):
            return settle_column(held, convert(depth), dt, RAIN, lambda made, *_: (made * dt, None), convert(supply))

        held = convert(np.zeros((N, 1)))
        if not isinstance(held, np.ndarray):
            step = pytest.importorskip("jax").jit(step)
        for _ in range(int(3 * 3600 / dt) + 40):
            out = step(held)
            held = out.held
        np.testing.assert_allclose(np.asarray(out.through)[:-1] / dt, 10. / 3600., rtol=1e-6)
        content = np.asarray(held / depth)
        np.testing.assert_allclose(content * 15. * content**.13, 10. / 3600., rtol=1e-6)


def test_the_error_goes_with_the_step():
    content, depth = np.zeros((N, 1)), np.full((N, 1), 300.)
    content[-3:] = 1.

    def on_the_ground(dt):
        held, ground = content, 0.
        for _ in range(int(400 / dt)):
            held, through, _ = settle_column(held, depth, dt, RAIN)
            ground += through[0, 0]
        return ground

    exact = 2 * on_the_ground(.5) - on_the_ground(1.)
    errors = [abs(on_the_ground(dt) - exact) for dt in (20., 10., 5.)]
    assert 1.6 < errors[0] / errors[1] < 2.4 and 1.6 < errors[1] / errors[2] < 2.4


def test_content_below_zero_stays_where_it_is(convert):
    content, depth = column()
    content[3], content[7, 0] = -1e-9, -1e-6
    seen = settle_column(convert(content), convert(depth), 600., RAIN,
                         lambda layers, held, available: (0. * available, available)).report
    assert np.asarray(seen).min() >= 0
    out = settle_column(convert(content), convert(depth), 600., RAIN)
    close(out, content)
    # It is not filled from above, and what falls through does not know of it.
    without = settle_column(convert(np.maximum(content, 0.)), convert(depth), 600., RAIN)
    np.testing.assert_array_equal(out.through, without.through)
    np.testing.assert_allclose(out.held, np.asarray(without.held) + np.minimum(content, 0.), rtol=1e-15)


def test_all_may_evaporate(convert):
    content, depth = column()
    out = settle_column(convert(content), convert(depth), 600., RAIN,
                        lambda layers, held, available: (-available, available))
    assert np.all(np.asarray(out.held) == 0) and np.all(np.asarray(out.through) == 0)
    np.testing.assert_array_equal(out.report, content)


def test_one_layer_and_no_rain(convert):
    out = settle_column(convert([[2., 0.]]), convert([[100., 100.]]), 60., RAIN)
    close(out, np.array([[2., 0.]]))
    assert 0 < out.held[0, 0] < 2 and out.held[0, 1] == 0 and np.all(np.asarray(out.through)[:, 1] == 0)


def test_the_exchange_sees_what_is_left_of_the_pass_before(convert):
    """First the rain without an exchange, then with that of the pass before."""
    content, depth = column()
    layers = {"rate": convert(np.full((N, NCOL), .2))}
    plain = settle_column(convert(content), convert(depth), 300., RAIN)
    one, two, twenty, more = (settle_column(convert(content), convert(depth), 300., RAIN, lose, layers, passes=n)
                              for n in (1, 2, 20, 21))
    np.testing.assert_allclose(one.report["held"][-1], plain.held[-1], rtol=1e-15)
    np.testing.assert_allclose(two.report["held"][-1], one.held[-1], rtol=1e-15)
    np.testing.assert_allclose(twenty.report["held"], twenty.held, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(twenty.held, more.held, rtol=1e-12, atol=1e-15)
    default = settle_column(convert(content), convert(depth), 300., RAIN, lose, layers)
    np.testing.assert_array_equal(default.held, two.held)


def test_a_speed_for_each_layer(convert):
    content, depth = column()
    factor = np.linspace(10., 20., N)[:, None] * np.ones(NCOL)
    out = settle_column(convert(content), convert(depth), 60., (convert(factor), .13, 1e-9))
    held, through = np.asarray(out.held), np.asarray(out.through)
    there = held > 0
    left = (60. / depth * factor * np.maximum(held / depth, 1e-9)**.13 * held)[there]
    np.testing.assert_allclose(through[:-1][there], left, rtol=1e-11)


@pytest.mark.parametrize("bad, message", [
    (dict(content=np.ones(4)), "content"), (dict(depth=np.ones((4, 1))), "depth"),
    (dict(speed=(np.ones(4), .1, 1e-9)), "factor"), (dict(exchange=lose, layers={"rate": np.ones((3, 2))}), "layers"),
    (dict(exchange=lose, layers={"rate": 1.}), "layers"), (dict(exchange=lose, layers=None, passes=0), "passes"),
    (dict(speed=(15., -.1, 1e-9)), "exponent"), (dict(speed=(15., .1, 0.)), "least"),
    (dict(speed=(15., np.float64(-.1), 1e-9)), "exponent"), (dict(speed=(15., .1, np.float64(-1.))), "least")])
def test_what_does_not_fit_is_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        settle_column(**{**dict(content=np.ones((4, 2)), depth=np.ones((4, 2)), dt=1., speed=RAIN), **bad})


@pytest.mark.jax
def test_jax_gives_the_same_and_finite_slopes():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    content, depth = column()
    rate = np.full((N, NCOL), .3)

    def run(content, depth, rate, factor):
        return settle_column(content, depth, 600., (factor, .13, 1e-9), lose, {"rate": rate})

    want, got = run(content, depth, rate, 15.), jax.jit(run)(*map(jax.numpy.asarray, (content, depth, rate)), 15.)
    for a, b in ((want.held, got.held), (want.through, got.through), (want.report["gone"], got.report["gone"])):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-15)

    def ground(content, depth, rate, factor):
        return run(content, depth, rate, factor).through[0].sum()

    slopes = jax.grad(ground, argnums=(0, 1, 2, 3))(*map(jax.numpy.asarray, (content, depth, rate)), 15.)
    h = 1e-4
    centred = (ground(content, depth, rate, 15. + h) - ground(content, depth, rate, 15. - h)) / (2 * h)
    np.testing.assert_allclose(slopes[3], centred, rtol=1e-6)
    dry = jax.grad(ground, argnums=(0, 1, 2, 3))(*map(jax.numpy.asarray, (0 * content, depth, rate)), 15.)
    assert all(np.all(np.isfinite(x)) for x in (*slopes, *dry))


@pytest.mark.jax
def test_single_precision_is_refused():
    jnp = pytest.importorskip("jax.numpy")
    from climt_fv import JaxPrecisionError
    with pytest.raises(JaxPrecisionError):
        settle_column(jnp.ones((3, 2), dtype="float32"), np.ones((3, 2)), 1., RAIN)

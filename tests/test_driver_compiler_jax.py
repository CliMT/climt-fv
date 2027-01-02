"""The run loop keeps out the part of XLA that turns some loops into wrong numbers on a CPU (``climt_fv.driver``)."""

import functools
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jaxlib = pytest.importorskip("jaxlib")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from climt_fv import driver  # noqa: E402
from climt_fv.driver import run  # noqa: E402
from tests.helpers import assert_tree_allclose  # noqa: E402

_random = np.random.default_rng(0)
MASK = _random.random((6, 7)) > 0.25
THICKNESS = 300.0 * (1 + np.arange(2))[:, None, None] + 20.0 * _random.random((2, 6, 7))
EDGES = np.zeros((7, 7), bool)
EDGES[1:-1] = MASK[1:] & MASK[:-1]
PARAMETERS = 100.0, 600.0, 0.1


def one(*shape):
    return jnp.full(shape, 1.0)


def join(*parts):
    return jnp.concatenate(parts, 2)


def arithmetic(h, p, q, r):
    """What is left of the step of a model of layers between coasts, with every line gone that could go. It has no
    meaning, and it is not to be tidied: almost any other way to write it is compiled correctly."""
    bf = h
    bj = 0.25 * bf
    bk = bf + bj
    bm = bk[0:2, 0:6, 0:6]
    bn = join(one(2, 6, 1), bm)
    bo = jnp.broadcast_to(MASK, (2, 6, 7))
    bq = jnp.where(bo, bn, one(2, 6, 7))
    br = bq > 1e-10
    bs = bf / bn
    bu = jnp.where(br, bs, one(2, 6, 7))
    bv = bk.transpose(0, 2, 1)
    by = bv[0:2, 0:7, 5:6]
    bz = join(one(2, 7, 1), one(2, 7, 5), by)
    ca = bz.transpose(0, 2, 1)
    cb = jnp.broadcast_to(EDGES, (2, 7, 7))
    cd = jnp.where(cb, ca, one(2, 7, 7))
    ce = cd > 1e-10
    ch = jnp.where(ce, one(2, 7, 7) / ca, one(2, 7, 7))
    cl = bn[0:2, 0:6, 0:6]
    cm = join(one(2, 6, 1), cl)
    cn = bu * cm
    co = p * bk
    cp = cn - co
    cx = bv[0:2, 0:7, 0:5]
    cz = join(one(2, 7, 1), cx, one(2, 7, 1))
    da = cz.transpose(0, 2, 1)
    db = ch * da
    df = join(one(2, 7, 1), bv, one(2, 7, 1))
    dg = df[0:2, 0:7, 1:8]
    dh = df[0:2, 0:7, 0:7]
    di = dg - dh
    dj = di.transpose(0, 2, 1)
    dm = jnp.where(cb, dj, one(2, 7, 7))
    dn = dm / 20000.0
    do_ = p * dn
    dp = db - do_
    dq = cp / 30000.0
    dr = dp.transpose(0, 2, 1)
    ds = dr[0:2, 0:7, 1:7]
    dt = dr[0:2, 0:7, 0:6]
    du = -dt
    dv = ds + du
    dw = dv.transpose(0, 2, 1)
    dy = dq[0:2, 0:6, 0:1]
    dz = join(one(2, 6, 6), dy)
    ea = dw + dz
    eb = ea > 1e-150
    ed = jnp.where(eb, bk, one(2, 6, 7))
    ee = dp[0:2, 0:7, 1:6]
    eg = join(one(2, 7, 1), ee, one(2, 7, 1))
    eh = eg.transpose(0, 2, 1)
    ei = dq > 0.0
    ek = ed[0:2, 0:6, 0:6]
    el = join(one(2, 6, 1), ek)
    en = jnp.where(ei, el, ed)
    eo = eh * 20000.0
    er = jnp.where(bo, en, one(2, 6, 7))
    eu = jnp.where(cb, eo, one(2, 7, 7))
    ew = er[0:2, 0:6, 0:1]
    ex = join(one(2, 6, 6), ew)
    ey = ex - er
    ez = eu * 30000.0
    fa = ez.transpose(0, 2, 1)
    fb = fa[0:2, 0:7, 1:7]
    fc = fb.transpose(0, 2, 1)
    fd = ey + fc
    fe = jnp.cumsum(bk, 0)
    ff = q * fd
    fg = bf + ff
    fh = fg / q
    fj = fg[0:2, 0:6, 0:6]
    fk = join(one(2, 6, 1), fj)
    fl = fk + fg
    fm = fl > 1e-10
    fo = fh[0:2, 0:6, 0:6]
    fp = join(one(2, 6, 1), fo)
    fq = fp + fh
    fr = fq > 1e-10
    fs = lax.scan(lambda c, _: (c, jnp.ones((6, 7))), None, None, length=2, reverse=True)[1]
    fu = fe + fs
    fx = fu + r
    fz = fx / bj
    ga = fm & fr
    gc = jnp.where(ga, jnp.zeros((2, 6, 7)), fz)
    gf = jnp.where(bo, gc, jnp.zeros((2, 6, 7)))
    gh = jnp.concatenate([one(1, 6, 7), gf], 0)
    gi = gh[0:2, 0:6, 0:7]
    gj = gf + gi
    return (fh, gj)


def step(state, t, dt, traced, static):
    """Two sub-steps, as a loop inside the loop."""
    return lax.scan(lambda now, _: (arithmetic(now[0], *traced), None), state, None, length=2)[0], ()


def unchecked(xp, state):
    return ()


def no_guard(n, dt):
    pass


def final(p=PARAMETERS[0]):
    start = jnp.asarray(THICKNESS), jnp.zeros((2, 6, 7))
    return run(step, start, 0.1, 3, health=unchecked, guard=no_guard, traced=(p,) + PARAMETERS[1:],
               check_every=2).state


def test_a_loop_that_xla_gets_wrong():
    """Without the guard jaxlib 0.10.1 and 0.11.0 on an arm64 CPU give a second field that is wrong by a third of its
    largest value, in a plain run and under ``jax.jvp``. Other versions and platforms may pass without it."""
    with jax.disable_jit():
        right = final()
    p = PARAMETERS[0]
    try:
        assert_tree_allclose(final(), right, rtol=1e-12)
        assert_tree_allclose(jax.jvp(final, (p,), (1.0,))[0], right, rtol=1e-12)
        assert_tree_allclose(tuple(x[1] for x in jax.vmap(final)(jnp.array([2 * p, p]))), right, rtol=1e-12)
    except AssertionError:
        _, protected, default = driver._jitted_chunks()
        if protected is default:
            pytest.xfail("this jaxlib gets the loop wrong and has no option against it")
        raise


def test_the_option_is_known_where_it_exists():
    """A misspelt name would pass for a jaxlib without the option, and the test above would only xfail."""
    version = tuple(int(x) for x in jaxlib.__version__.split(".")[:3])
    if not (0, 10, 1) <= version <= (0, 11, 0):
        pytest.skip("not known to have the option")
    _, protected, default = driver._jitted_chunks()
    assert protected is not default


# Every way to call ``run``, on any jaxlib as if it knew the option and as if it did not (from 0.11.1 on it does not).
# y -> (1 - k dt) y, n times.
N, DT, K = 5, 0.1, 0.3
Y = np.array([1.0, 2.0, 4.0])
END = (1 - K * DT) ** N * Y.sum()
SLOPE = -N * DT * (1 - K * DT) ** (N - 1) * Y.sum()
CURVE = N * (N - 1) * DT ** 2 * (1 - K * DT) ** (N - 2) * Y.sum()


def decay(y, t, dt, k, static):
    return y * (1 - k * dt), ()


def total(k):
    return run(decay, jnp.asarray(Y), DT, N, health=unchecked, guard=no_guard, traced=k, check_every=2).state.sum()


def captured(k):
    """As ``total``, but ``run`` does not see that k is traced."""
    def step(y, t, dt, traced, static):
        return decay(y, t, dt, k, static)
    return run(step, jnp.asarray(Y), DT, N, health=unchecked, guard=no_guard, check_every=2).state.sum()


KNOWN, UNKNOWN = "xla_cpu_enable_fast_math", "xla_cpu_no_such_option"       # the first is off in any case


@pytest.fixture(params=[KNOWN, UNKNOWN], ids=["known", "unknown"])
def option(request, monkeypatch):
    """The option that ``run`` takes for its own, as if in a new process."""
    monkeypatch.setattr(driver, "_WITHOUT_FUSION_EMITTERS", {request.param: False})
    monkeypatch.setattr(driver, "_jitted_chunks", functools.lru_cache(driver._jitted_chunks.__wrapped__))
    return request.param


@pytest.mark.parametrize("message, warned", [("INTERNAL: something else", True),
                                             ("No such compile option: 'x'", False)])
def test_a_warning_if_the_compiler_cannot_be_asked(message, warned, monkeypatch):
    jit = jax.jit

    def failing_jit(function, **kwargs):
        if "compiler_options" in kwargs:
            raise RuntimeError(message)
        return jit(function, **kwargs)

    monkeypatch.setattr(jax, "jit", failing_jit)
    monkeypatch.setattr(driver, "_jitted_chunks", functools.lru_cache(driver._jitted_chunks.__wrapped__))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = total(jnp.asarray(K))
    ours = [str(w.message) for w in caught if w.category is RuntimeWarning]
    assert len(ours) == warned
    assert all("without" in w and message in w for w in ours)
    np.testing.assert_allclose(result, END, rtol=1e-12)


@pytest.fixture
def calls(monkeypatch):
    """(name, compiler options) for each call of a function jitted while the test runs."""
    calls, jit = [], jax.jit

    def logged_jit(function, **kwargs):
        jitted = jit(function, **kwargs)

        @functools.wraps(function)
        def logged(*args, **kw):
            calls.append((function.__name__, kwargs.get("compiler_options")))
            return jitted(*args, **kw)
        logged.lower = jitted.lower
        return logged

    monkeypatch.setattr(jax, "jit", logged_jit)
    return calls


WAYS = {
    "run": (lambda f: f(K), END),
    "jit": (lambda f: jax.jit(f)(K), END),
    "jit, k not an argument": (lambda f: jax.jit(lambda: f(K))(), END),
    "vmap": (lambda f: jax.vmap(f)(jnp.array([0.0, K]))[1], END),
    "jvp": (lambda f: jnp.stack(jax.jvp(f, (K,), (1.0,))), [END, SLOPE]),
    "grad": (lambda f: jax.grad(f)(K), SLOPE),
    "value_and_grad": (lambda f: jnp.stack(jax.value_and_grad(f)(K)), [END, SLOPE]),
    "jit of grad": (lambda f: jax.jit(jax.grad(f))(K), SLOPE),
    "grad of jit": (lambda f: jax.grad(jax.jit(f))(K), SLOPE),
    "vmap of grad": (lambda f: jax.vmap(jax.grad(f))(jnp.array([0.0, K]))[1], SLOPE),
    "grad of vmap": (lambda f: jax.grad(lambda k: jax.vmap(f)(k).sum())(jnp.array([0.0, K]))[1], SLOPE),
    "checkpoint": (lambda f: jax.checkpoint(f)(K), END),
    "grad of checkpoint": (lambda f: jax.grad(jax.checkpoint(f))(K), SLOPE),
    "grad of grad": (lambda f: jax.grad(jax.grad(f))(K), CURVE),
    "jacfwd of grad": (lambda f: jax.jacfwd(jax.grad(f))(K), CURVE),
}


@pytest.mark.parametrize("function", [total, captured])
@pytest.mark.parametrize("way", WAYS)
def test_every_way_to_call_it(way, function, option):
    call, expected = WAYS[way]
    # A function made here: jax.checkpoint keeps what it traced for a function that it has seen.
    np.testing.assert_allclose(call(lambda k: function(k)), expected, rtol=1e-12)


@pytest.mark.parametrize("way", WAYS)
def test_what_is_compiled_with_the_option(way, option, calls):
    """An option that this jaxlib does not know must not even be passed on in a transformation: a JAX that does not
    refuse it there fails when it compiles the whole, out of reach of ``run``."""
    WAYS[way][0](lambda k: total(k))
    loops = [options for name, options in calls if name == "chunk"]
    assert loops
    if way in ("run", "vmap", "jvp", "grad"):
        assert len(loops) == 3      # after 2, 4 and 5 steps: none is run twice
    if option == UNKNOWN:
        assert not any(options for _, options in calls)
    elif way in ("run", "vmap", "jvp"):
        assert all(options == {KNOWN: False} for options in loops)


def test_a_first_run_without_jit(option):
    """What ``run`` learns about the jaxlib is right also if JAX compiles nothing at the time."""
    with jax.disable_jit():
        total(K)
    np.testing.assert_allclose(total(K), END, rtol=1e-12)


@pytest.mark.parametrize("flag, value", [(jax.debug_nans, np.nan), (jax.debug_infs, np.inf)])
def test_an_unused_parameter_may_be_nan(flag, value):
    def step(y, t, dt, traced, static):
        return decay(y, t, dt, traced[0], static)

    traced = jnp.asarray(K, jnp.float64), jnp.asarray(value, jnp.float64)
    with flag(True):
        y = run(step, jnp.asarray(Y), DT, N, health=unchecked, guard=no_guard, traced=traced).state
    np.testing.assert_allclose(y.sum(), END, rtol=1e-12)


def test_an_error_of_the_step_is_raised_once():
    def step(y, t, dt, traced, static):
        raise ValueError("no such scheme")

    with pytest.raises(ValueError, match="no such scheme") as error:
        run(step, jnp.asarray(Y), DT, N, health=unchecked, guard=no_guard)
    assert error.value.__context__ is None

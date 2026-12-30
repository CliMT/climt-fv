"""Traced physical scalars (SWPhys) and the snapshot hook under JAX."""

import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.driver import _jax_chunk  # noqa: E402
from climt_fv import JaxPrecisionError  # noqa: E402
from climt_fv.shallow_water import (SWParams, SWState, WindSpec, geometry, max_stable_dt, run, step,  # noqa: E402
                                    tendency)
from tests.helpers import assert_tree_allclose, compiled_chunks  # noqa: E402


def _random_state(p, seed=0):
    rng = np.random.default_rng(seed)
    g = geometry(p)
    u = 0.1 * rng.standard_normal((p.ny, g.x_f.size))
    v = 0.1 * rng.standard_normal((g.y_f.size, p.nx))
    h = p.H * (1.0 + 0.1 * rng.standard_normal((p.ny, p.nx)))
    u = np.where(g.wall_u[None, :], 0.0, u)
    v = np.where(g.wall_v[:, None], 0.0, v)
    return SWState(u, v, h)


def _to_jax(s):
    return SWState(*(jnp.asarray(x) for x in s))


def test_run_phys_one_compile():
    """Two runs with the same p and different phys compile the chunk once.
    Each matches the NumPy run with the corresponding params: measured max
    relative difference ~1e-15; bar 1e-12."""
    # A grid no other test uses, so the first run compiles here.
    p = SWParams(nx=13, ny=9, Lx=1.3e6, Ly=1.35e6)
    pb = dataclasses.replace(p, gprime=0.027, H=430.0, r=3.0e-6, A=1.1e4)
    pc = dataclasses.replace(p, gprime=0.017, H=610.0, r=1.0e-6, A=2.6e4)
    s0 = _random_state(p)
    dt = min(max_stable_dt(pb), max_stable_dt(pc))
    before = compiled_chunks()
    got_b = run(_to_jax(s0), p, dt, 15, check_every=5, phys=pb.phys())
    got_c = run(_to_jax(s0), p, dt, 15, check_every=5, phys=pc.phys())
    assert _jax_chunk()._cache_size() - before == 1
    assert_tree_allclose(got_b.state, run(s0, pb, dt, 15, check_every=5).state, rtol=1e-12)
    assert_tree_allclose(got_c.state, run(s0, pc, dt, 15, check_every=5).state, rtol=1e-12)


def test_snapshot_hook_jax():
    p = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6)
    s0 = _random_state(p)
    dt = max_stable_dt(p)
    full = run(_to_jax(s0), p, dt, 20, save_every=5, check_every=7)
    cut = run(_to_jax(s0), p, dt, 20, save_every=5, check_every=7,
              snapshot=lambda st: st.h[:, 0])
    assert cut.snapshots.shape == (4, p.ny)
    np.testing.assert_array_equal(np.asarray(cut.snapshots), np.asarray(full.snapshots.h[:, :, 0]))


@pytest.mark.parametrize("nonlinear", [False, True])
def test_gamma_h_parity(nonlinear):
    """h damping γ_h > 0: the jitted tendency matches NumPy to 1e-12, and a
    JAX run with γ_h passed through phys matches the NumPy run with it in p
    (measured max relative difference ~1e-15)."""
    from climt_fv.shallow_water import tendency
    from tests.helpers import numpy_vs_jax

    p = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6, nonlinear=nonlinear, gamma_h=5.0e-6)
    s0 = _random_state(p)
    numpy_vs_jax(tendency, (s0,), {"p": p})
    p0 = dataclasses.replace(p, gamma_h=0.0)
    dt = max_stable_dt(p)
    got = run(_to_jax(s0), p0, dt, 12, check_every=4, phys=p.phys())
    ref = run(s0, p, dt, 12, check_every=4)
    assert_tree_allclose(got.state, ref.state, rtol=1e-12)


def _some_wind():
    return SWParams(nx=8, ny=8, wind="none", winds=(WindSpec("x", 0.1, time="sin", period=8.0e5),))


@pytest.mark.parametrize("nonlinear", [False, True])
def test_gradients_from_a_numpy_state(nonlinear):
    """Only the scalar is traced; the state is ``rest_state``'s NumPy one. The gradient is that from a JAX state."""
    p = dataclasses.replace(_some_wind(), nonlinear=nonlinear)
    s = _random_state(p)

    def value(state, **kw):
        return jnp.sum(step(state, p, 100.0, **kw)[0].u ** 2)

    def with_phys(name):
        return lambda x, state: value(state, t=1.0e5, phys=p.phys()._replace(**{name: x}))

    cases = [(lambda x, state: value(state, t=1.0e5, wind_scale=x), 1.0), (lambda x, state: value(state, t=x), 1.0e5)]
    cases += [(with_phys(name), getattr(p, name)) for name in ("H", "gprime", "r", "A", "gamma_h")]
    for f, x in cases:
        want = jax.grad(f)(x, _to_jax(s))
        assert float(jax.grad(f)(x, s)) == pytest.approx(float(want), rel=1e-12)


def test_single_precision_is_refused_wherever_it_enters():
    p = _some_wind()
    s, f32 = _to_jax(_random_state(p)), jnp.float32

    def forcing(field):
        zero = dict(u=0.0, v=0.0, h=0.0)
        return lambda t: SWState(**(zero | {field: jnp.full(getattr(s, field).shape, 0.1, f32)}))

    for call in (lambda: tendency(s, p, wind_scale=f32(0.1)), lambda: tendency(s, p, t=f32(1.0e5)),
                 lambda: tendency(s, p, phys=p.phys()._replace(H=f32(500.0))), lambda: step(s, p, f32(100.0)),
                 *(lambda field=field: tendency(s, p, forcing=forcing(field)) for field in "uvh")):
        with pytest.raises(JaxPrecisionError):
            call()


def test_tracers_of_the_forcing_in_single_precision_are_refused():
    p = _some_wind()
    s = _to_jax(_random_state(p))
    s = s._replace(tracers=s.h[None])
    for given in ((jnp.float32(1.0),), jnp.ones((1, 8, 8), jnp.float32)):
        with pytest.raises(JaxPrecisionError):
            tendency(s, p, forcing=lambda t: SWState(0.0, 0.0, 0.0, given))


def test_gradient_with_respect_to_an_initial_state():
    """The checks of ``run`` on the initial state leave it differentiable."""
    p = SWParams(nx=8, ny=8)
    s = _to_jax(_random_state(p))
    grad = jax.grad(lambda h: jnp.sum(run(s._replace(h=h), p, 100.0, 2).state.h ** 2))(s.h)
    assert np.isfinite(np.asarray(grad)).all() and float(jnp.abs(grad).max()) > 0

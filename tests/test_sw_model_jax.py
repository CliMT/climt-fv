"""Tendency and run of the shallow-water core: NumPy vs JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.shallow_water import (  # noqa: E402
    SWParams,
    SWState,
    geometry,
    max_stable_dt,
    rest_state,
    run,
    tendency,
)
from tests.helpers import assert_tree_allclose, numpy_vs_jax  # noqa: E402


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


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("walls", ["no-slip", "free-slip"])
def test_tendency_parity(nonlinear, walls):
    p = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6, nonlinear=nonlinear, walls=walls)
    numpy_vs_jax(tendency, (_random_state(p),), {"p": p})


@pytest.mark.parametrize("nonlinear", [False, True])
def test_run_parity(nonlinear):
    """30 steps, save_every=10, check_every=7 (so chunks cut across
    snapshots): NumPy and JAX snapshots agree to 1e-11 (measured max relative
    difference 7.7e-15 linear, 6.5e-15 nonlinear)."""
    p = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6, nonlinear=nonlinear)
    s0 = _random_state(p)
    dt = max_stable_dt(p)
    ref = run(s0, p, dt, 30, save_every=10, check_every=7)
    got = run(_to_jax(s0), p, dt, 30, save_every=10, check_every=7)
    assert isinstance(got.state.h, jax.Array)
    assert got.snapshots.h.shape == (3, p.ny, p.nx)
    assert_tree_allclose(got.snapshots, ref.snapshots, rtol=1e-11)
    assert_tree_allclose(got.state, ref.state, rtol=1e-11)
    assert_tree_allclose(got.flux, ref.flux, rtol=1e-11)
    assert float(got.t) == pytest.approx(ref.t, rel=1e-15)


def test_run_parity_forcing():
    p = SWParams(nx=10, ny=8, wind="none")
    dt = max_stable_dt(p)
    w = 2 * np.pi / 86400.0
    fu = 1e-6 * np.ones((p.ny, p.nx + 1))
    fv = np.zeros((p.ny + 1, p.nx))

    def forcing(t):
        xp = jnp if isinstance(t, jax.Array) else np
        return SWState(fu * xp.cos(w * t), fv, xp.zeros((p.ny, p.nx)) + 1e-5 * xp.sin(w * t))

    ref = run(rest_state(p), p, dt, 12, forcing=forcing, check_every=5)
    got = run(rest_state(p, jnp), p, dt, 12, forcing=forcing, check_every=5)
    assert_tree_allclose(got.state, ref.state, rtol=1e-11)


def test_dt_too_large_raises_jax():
    p = SWParams(nx=10, ny=8)
    with pytest.raises(ValueError, match="dt"):
        run(rest_state(p, jnp), p, 1.1 * max_stable_dt(p, safety=1.0), 10)


def test_thin_layer_raises_jax():
    """Review Focus 1 on the JAX path (the notebook's): the guard fires at
    the same step as NumPy (measured: step 200, the first check)."""
    p = SWParams(nonlinear=True, H=5.0, tau0=2.0)
    with pytest.raises(FloatingPointError, match=r"step \d+") as info:
        run(rest_state(p, jnp), p, max_stable_dt(p), 5000)
    assert int(str(info.value).split()[1].rstrip(":")) <= 200  # h < 0 after step 3


def test_grad_through_run_finite():
    """jax.grad through ``run`` (two masked chunks) with respect to the
    traced wind scale (τ₀ = 0.1·wind_scale N m⁻²). The objective is
    mean((h − H)²) after 20 steps, not mean h: the closed basin conserves
    mean h, so its derivative is 0 up to roundoff and a relative check is
    meaningless. Agrees with a centred finite difference (step 1e-3) to
    1e-6 relative."""
    p = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6, nonlinear=True)
    dt = max_stable_dt(p)
    s0 = rest_state(p, jnp)

    def obj(a):
        h = run(s0, p, dt, 20, check_every=8, wind_scale=a).state.h
        return jnp.mean((h - p.H) ** 2)

    g = float(jax.grad(obj)(1.0))
    eps = 1e-3
    fd = (float(obj(1.0 + eps)) - float(obj(1.0 - eps))) / (2 * eps)
    assert np.isfinite(g) and g != 0.0
    assert g == pytest.approx(fd, rel=1e-6)


def test_wind_scale_matches_tau0():
    """wind_scale=2 equals τ₀ doubled, NumPy and JAX (Review Focus 4: the
    traced scale must not be compiled in)."""
    p = SWParams(nx=14, ny=11)
    p2 = SWParams(nx=14, ny=11, tau0=2 * p.tau0)
    dt = max_stable_dt(p)
    ref = run(rest_state(p2), p2, dt, 30).state
    run(rest_state(p, jnp), p, dt, 30, wind_scale=1.0)  # compile with 1.0 first
    assert_tree_allclose(run(rest_state(p, jnp), p, dt, 30, wind_scale=2.0).state, ref, rtol=1e-11, atol_scale=1e-12)
    assert_tree_allclose(run(rest_state(p), p, dt, 30, wind_scale=2.0).state, ref, rtol=1e-11, atol_scale=1e-12)


def test_params_change_not_stale():
    """Review Focus 4: JAX runs with r = 2e-6 then r = 4e-6 (50 steps each)
    match the NumPy runs of each to 1e-11, and differ from each other."""
    outs = []
    for r in (2e-6, 4e-6):
        p = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6, r=r)
        dt = max_stable_dt(p)
        s0 = _random_state(p)
        got = run(_to_jax(s0), p, dt, 50).state
        assert_tree_allclose(got, run(s0, p, dt, 50).state, rtol=1e-11)
        outs.append(np.asarray(got.u))
    assert not np.allclose(outs[0], outs[1], rtol=1e-6)

"""Tendency, RK3 step and run loop of the shallow-water core (NumPy)."""

import math

import numpy as np
import pytest

from climt_fv.shallow_water import (
    RunResult,
    SWParams,
    SWState,
    geometry,
    max_stable_dt,
    rest_state,
    run,
    step,
    tendency,
)
from climt_fv.shallow_water.operators import divergence


def _random_state(p, seed=0):
    """u, v ~ 0.1 m/s random, h = H(1 + 0.1·noise); wall faces zero."""
    rng = np.random.default_rng(seed)
    g = geometry(p)
    u = 0.1 * rng.standard_normal((p.ny, g.x_f.size))
    v = 0.1 * rng.standard_normal((g.y_f.size, p.nx))
    h = p.H * (1.0 + 0.1 * rng.standard_normal((p.ny, p.nx)))
    u = np.where(g.wall_u[None, :], 0.0, u)
    v = np.where(g.wall_v[:, None], 0.0, v)
    return SWState(u, v, h)


# ---------------------------------------------------------------- tendency


@pytest.mark.parametrize("nonlinear", [False, True])
def test_rest_stays_at_rest(nonlinear):
    p = SWParams(wind="none", nonlinear=nonlinear, nx=20, ny=16)
    assert p.beta != 0
    s0 = rest_state(p)
    res = run(s0, p, max_stable_dt(p), 50)
    assert np.all(res.state.u == 0.0) and np.all(res.state.v == 0.0)
    assert np.all(res.state.h == p.H)


def test_tendency_terms_on_a_known_state():
    """Linear, f-plane, A = r = 0: a uniform u gives dv/dt = −f u inside,
    a ramp in h gives du/dt = −g′∂h/∂x, the wind gives τ/(ρ₀H)."""
    p = SWParams(nx=10, ny=8, beta=0.0, A=0.0, r=0.0, wind="single")
    g = geometry(p)
    s = rest_state(p)
    u = np.where(g.wall_u[None, :], 0.0, np.full(s.u.shape, 0.3))
    h = p.H + 1e-3 * g.x_c[None, :] * np.ones((p.ny, 1))
    tend, (U, V) = tendency(SWState(u, s.v, h), p)
    np.testing.assert_allclose(U, p.H * u, rtol=1e-15)
    np.testing.assert_allclose(V, 0.0, atol=0)
    # du/dt = −g′ ∂h/∂x + τ/(ρ₀ H) on interior faces
    du = -p.gprime * 1e-3 + g.tau_u / (p.rho0 * p.H)
    np.testing.assert_allclose(tend.u[:, 1:-1], np.broadcast_to(du, (p.ny, p.nx - 1)), rtol=1e-12)
    # dv/dt = −f ū on interior v-faces away from the x-walls (ū = 0.3 there)
    np.testing.assert_allclose(tend.v[1:-1, 1:-1], -p.f0 * 0.3, rtol=1e-12)
    assert np.all(tend.u[:, [0, -1]] == 0.0) and np.all(tend.v[[0, -1], :] == 0.0)


def test_tendency_wind_uses_h_when_nonlinear():
    p = SWParams(nx=10, ny=8, nonlinear=True, beta=0.0, f0=0.0, A=0.0, r=0.0)
    g = geometry(p)
    s = rest_state(p)
    h = np.full((p.ny, p.nx), 2.0 * p.H)
    tend, _ = tendency(SWState(s.u, s.v, h), p)
    np.testing.assert_allclose(tend.u[:, 1:-1],
                               np.broadcast_to(g.tau_u / (p.rho0 * 2.0 * p.H), (p.ny, p.nx - 1)),
                               rtol=1e-14)


def test_tendency_drag():
    p = SWParams(nx=10, ny=8, beta=0.0, f0=0.0, A=0.0, wind="none")
    g = geometry(p)
    s = rest_state(p)
    u = np.where(g.wall_u[None, :], 0.0, np.full(s.u.shape, 0.3))
    tend, _ = tendency(SWState(u, s.v, s.h), p)
    np.testing.assert_allclose(tend.u, -p.r * u, rtol=1e-15)


# ---------------------------------------------------------------- step and run


@pytest.mark.parametrize("nonlinear", [False, True])
def test_wall_faces_stay_zero(nonlinear):
    p = SWParams(nonlinear=nonlinear)
    res = run(rest_state(p), p, max_stable_dt(p), 200)
    assert np.all(res.state.u[:, [0, -1]] == 0.0)
    assert np.all(res.state.v[[0, -1], :] == 0.0)
    assert np.abs(res.state.u).max() > 0  # the wind did something


@pytest.mark.parametrize("nonlinear", [False, True])
def test_mass_conserved(nonlinear):
    """Measured |ΔΣh|/Σh₀ after 200 steps from rest, default basin: 7.6e-15
    (linear and nonlinear), round-off of the sums only."""
    p = SWParams(nonlinear=nonlinear)
    s0 = rest_state(p)
    res = run(s0, p, max_stable_dt(p), 200)
    m0 = s0.h.sum()
    assert abs(res.state.h.sum() - m0) / m0 < 1e-13


@pytest.mark.parametrize("nonlinear", [False, True])
def test_step_flux_closes_continuity(nonlinear):
    """h_new − h = −Δt·divergence(step flux) to 1e-13 of max|h_new − h|.

    Measured on a random state: max error 1.6e-13 m (linear) and 1.5e-13 m
    (nonlinear) on max|h_new − h| = 40 m and 43 m, i.e. 4e-15 relative."""
    p = SWParams(nonlinear=nonlinear, nx=24, ny=20, Lx=2.4e6)
    s = _random_state(p)
    dt = max_stable_dt(p)
    new, (U, V) = step(s, p, dt)
    dh = new.h - s.h
    pred = -dt * divergence(U, V, p, geometry(p))
    assert np.abs(dh).max() > 1.0
    assert np.abs(dh - pred).max() < 1e-13 * np.abs(dh).max()


def test_run_snapshots_and_result():
    p = SWParams(nx=12, ny=10)
    dt = max_stable_dt(p)
    s0 = rest_state(p)
    res = run(s0, p, dt, 25, save_every=10)
    assert isinstance(res, RunResult)
    assert res.snapshots.h.shape == (2, p.ny, p.nx)
    assert res.snapshots.u.shape == (2, p.ny, p.nx + 1)
    assert res.t == pytest.approx(25 * dt, rel=1e-15)
    # snapshot 2 is the state after step 20: rerun 20 steps
    r20 = run(s0, p, dt, 20)
    np.testing.assert_array_equal(res.snapshots.h[1], r20.state.h)
    # last-step flux
    s24 = run(s0, p, dt, 24).state
    _, flux = step(s24, p, dt, 24 * dt)
    np.testing.assert_array_equal(res.flux[0], flux[0])
    np.testing.assert_array_equal(res.flux[1], flux[1])
    assert run(s0, p, dt, 25).snapshots is None
    assert run(s0, p, dt, 5, save_every=10).snapshots.h.shape == (0, p.ny, p.nx)


def test_run_argument_checks():
    p = SWParams(nx=12, ny=10)
    s0 = rest_state(p)
    dt = max_stable_dt(p)
    for kw in ({"save_every": 0}, {"check_every": 0}):
        with pytest.raises(ValueError):
            run(s0, p, dt, 5, **kw)
    with pytest.raises(ValueError):
        run(s0, p, dt, -1)
    with pytest.raises(ValueError):
        run(s0, p, -dt, 5)


# ---------------------------------------------------------------- stability and guards


def test_max_stable_dt_formula():
    p = SWParams()
    dx = dy = 2.0e4
    s = 1 / dx**2 + 1 / dy**2
    f_max = p.f0 + p.beta * p.Ly / 2
    w = math.sqrt(f_max**2 + 4 * p.gprime * p.H * s)
    expected = min(math.sqrt(3) / w, 2.51 / (p.r + 4 * p.A * s))
    assert max_stable_dt(p, safety=1.0) == pytest.approx(expected, rel=1e-14)
    assert max_stable_dt(p) == pytest.approx(0.9 * expected, rel=1e-14)


def test_dt_too_large_raises():
    """Review Focus 2: ValueError before any step is taken."""
    p = SWParams()
    calls = []

    def forcing(t):
        calls.append(t)
        return SWState(0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="dt"):
        run(rest_state(p), p, 1.1 * max_stable_dt(p, safety=1.0), 10, forcing=forcing)
    assert calls == []


def test_thin_layer_raises():
    """Review Focus 1: a nonlinear run with H = 5 m and τ₀ = 2 N m⁻² drives h
    to ≤ 0 / NaN; run stops with FloatingPointError naming the step.
    Measured: h < 0 first after step 3 (min h = −3.0 m); the guard fires at
    the first check, 'step 200: u, v or h is no longer finite ...'."""
    p = SWParams(nonlinear=True, H=5.0, tau0=2.0)
    with pytest.raises(FloatingPointError, match=r"step \d+") as info:
        run(rest_state(p), p, max_stable_dt(p), 5000)
    # failure after step 3, so the named step is at most check_every = 200
    assert int(str(info.value).split()[1].rstrip(":")) <= 200


def test_bad_initial_state_raises_step_0():
    p = SWParams(nx=12, ny=10)
    s = rest_state(p)
    h = s.h.copy()
    h[3, 4] = np.nan
    with pytest.raises(FloatingPointError, match="step 0"):
        run(SWState(s.u, s.v, h), p, max_stable_dt(p), 5)


def test_guard_cadence_names_step_within_check_every():
    """The guard names a step at most check_every after the failure: NaN
    injected by the forcing at stage times t ≥ 7Δt (first seen in step 7 or
    8, depending on the rounding of the stage time 6Δt + Δt) is reported at
    step 10, the next check with check_every=5."""
    p = SWParams(nx=12, ny=10, wind="none")
    dt = max_stable_dt(p)

    def forcing(t):
        bad = np.nan if t >= 7 * dt else 0.0
        return SWState(0.0, 0.0, bad)

    with pytest.raises(FloatingPointError, match="step 10:"):
        run(rest_state(p), p, dt, 50, forcing=forcing, check_every=5)


def test_forcing_sees_stage_times():
    """RK3 stages see t, t + Δt, t + Δt/2: with dh/dt = cos(ωt), one step
    gives Simpson's rule, error (ωΔt)⁵/(2880ω).

    Brief bar: |h − H − sin(ωΔt)/ω| < (ωΔt)⁴/ω = 64.6 m. Measured error:
    5.8e-3 m (estimate 5.9e-3 m). The brief's bar alone cannot fail on wrong
    stage times (all stages at t: error 41 m; stages t, t, t + Δt/2: 20 m;
    third stage at t + Δt: 61 m), so a tighter bar, 10× the Simpson error
    estimate (5.9e-2 m), is also asserted."""
    p = SWParams(nx=8, ny=6, wind="none")
    w = 2 * math.pi / 86400.0
    dt = 3600.0
    zeros_u = np.zeros((p.ny, p.nx + 1))
    zeros_v = np.zeros((p.ny + 1, p.nx))

    def forcing(t):
        return SWState(zeros_u, zeros_v, np.full((p.ny, p.nx), math.cos(w * t)))

    new, _ = step(rest_state(p), p, dt, 0.0, forcing)
    err = np.abs(new.h - p.H - math.sin(w * dt) / w).max()
    assert err < (w * dt) ** 4 / w
    assert err < 10 * (w * dt) ** 5 / (2880 * w)
    # and the same through run (t carried by the loop)
    res = run(rest_state(p), p, dt, 1, forcing=forcing)
    np.testing.assert_array_equal(res.state.h, new.h)


def test_run_names_the_field_of_a_wrong_shape():
    p = SWParams(nx=12, ny=10)
    s = rest_state(p)
    for name, bad in (("u", s.u[:, :1]), ("v", s.v[:-1]), ("h", s.h[:1])):
        with pytest.raises(ValueError, match=f"{name} must have the shape"):
            run(s._replace(**{name: bad}), p, max_stable_dt(p), 2)


def test_run_refuses_flow_through_a_wall():
    """No tendency acts on a wall face, so a velocity there would stay, and carry water through the wall."""
    p = SWParams(nx=12, ny=10, wind="none")
    s = rest_state(p)
    u, v = s.u.copy(), s.v.copy()
    u[3, -1], v[0, 5] = 0.1, 0.1
    for bad, side in ((s._replace(u=u), "u"), (s._replace(v=v), "v")):
        with pytest.raises(ValueError, match=f"{side} is not 0 on"):
            run(bad, p, max_stable_dt(p), 2)
    x = geometry(p).x_f
    run(s._replace(u=np.tile(np.sin(np.pi * x / p.Lx), (10, 1))), p, max_stable_dt(p), 2)       # sin(π) = 1e-16
    q = SWParams(nx=12, ny=10, wind="none", periodic_x=True)
    run(rest_state(q)._replace(u=np.full((10, 12), 0.1)), q, max_stable_dt(q), 2)   # no wall in x


def test_a_negative_h_is_refused_unless_allowed():
    """In the linear model h ≤ 0 breaks no equation. The guard stays, because there the linear model no longer holds
    for a layer; ``positive_h=False`` is for an h that only stands for a pressure."""
    p = SWParams(nx=12, ny=10, wind="none")
    s = rest_state(p)
    h = s.h.copy()
    h[3, 4] = -1.0
    dt = max_stable_dt(p)
    with pytest.raises(FloatingPointError, match="step 0"):
        run(s._replace(h=h), p, dt, 5)
    assert np.isfinite(run(s._replace(h=h), p, dt, 5, positive_h=False).state.h).all()
    h[3, 4] = np.nan
    with pytest.raises(FloatingPointError, match="step 0"):
        run(s._replace(h=h), p, dt, 5, positive_h=False)
    with pytest.raises(ValueError, match="positive_h"):
        run(s, SWParams(nx=12, ny=10, nonlinear=True), dt, 5, positive_h=False)
    with pytest.raises(ValueError, match="positive_h"):
        run(s._replace(tracers=s.h[None]), p, dt, 5, positive_h=False)

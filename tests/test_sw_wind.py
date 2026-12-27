"""General wind specs (book eq. C.7) and the free Coriolis reference y0: gate 2.

Gate 2 (book Ch. 10): a uniform τʸ switched on over a doubly periodic f-plane
drives the inertial oscillation about the Ekman drift. With F = τ/(ρ₀H) and
U_E = F/f, u′ − f v = 0 and v′ + f u = F from rest give
u = U_E(1 − cos ft), v = U_E sin ft, and h stays H (uniform fields have no
divergence).
"""

import dataclasses
import math

import numpy as np
import pytest

from climt_fv.shallow_water import (
    SWParams,
    WindSpec,
    geometry,
    max_stable_dt,
    rest_state,
    run,
    tendency,
    wind_profile,
)

OMEGA = 7.292e-5
F30 = 2.0 * OMEGA * math.sin(math.radians(30.0))
H1 = 278.6
TAU0 = 0.15


def _fplane(winds, **kw):
    # Δx = 2 km makes max_stable_dt small enough (f·Δt ≈ 0.02) that RK3's
    # phase error over three inertial periods is small.
    base = dict(nx=8, ny=6, Lx=1.6e4, Ly=1.2e4, periodic_x=True, periodic_y=True,
                f0=F30, beta=0.0, H=H1, r=0.0, A=0.0, wind="none", winds=winds)
    base.update(kw)
    return SWParams(**base)


def test_wind_profiles():
    """X(x_m) = 1, X(x_m ± dx/2) = 0, ∫X dx = dx/2 (trapezoid on 2·10⁵
    points, measured error 2e-16 relative; bar 1e-10); plateau and flat sides."""
    x_m, dx = 3.0e6, 1.0e6
    assert wind_profile(np.array([x_m]), x_m, dx)[0] == 1.0
    np.testing.assert_allclose(wind_profile(np.array([x_m - dx / 2, x_m + dx / 2]), x_m, dx), 0.0,
                               atol=1e-15)
    s = np.linspace(0.0, 6.0e6, 200001)
    integral = np.trapezoid(wind_profile(s, x_m, dx), s)
    assert integral == pytest.approx(dx / 2, rel=1e-10)
    # Plateau: 1 within y_plateau, 0 beyond y_plateau + dy/2.
    y = np.linspace(-3.0e6, 3.0e6, 6001)
    Y = wind_profile(y, 0.0, 2.0e6, plateau=1.0e6)
    assert np.all(Y[np.abs(y) < 1.0e6] == 1.0)
    assert np.all(Y[np.abs(y) >= 2.0e6] == 0.0)
    assert np.all((Y >= 0) & (Y <= 1))
    # Flat west: X ≡ 1 for x ≤ x_m; the east side keeps its taper.
    X = wind_profile(s, x_m, dx, flat="west")
    assert np.all(X[s <= x_m] == 1.0)
    assert np.all(X[s >= x_m + dx / 2] == 0.0)
    # No centre: X ≡ 1.
    assert np.all(wind_profile(s, None, None) == 1.0)


def test_tau_terms_on_faces():
    p = SWParams(nx=10, ny=8, wind="none",
                 winds=(WindSpec("x", 0.1, x_m=1.0e6, dx=1.0e6), WindSpec("y", 0.2, y_m=1.0e6, dy=1.0e6)))
    g = geometry(p)
    (cx, ax, tx, ox), (cy, ay, ty, oy) = g.tau_terms
    assert (cx, cy) == ("x", "y") and tx == ty == "step" and ox == oy == 0.0
    assert ax.shape == (p.ny, p.nx + 1)
    assert ay.shape == (p.ny + 1, p.nx)
    np.testing.assert_allclose(ax[0], 0.1 * wind_profile(g.x_f, 1.0e6, 1.0e6))
    np.testing.assert_allclose(ay[:, 0], 0.2 * wind_profile(g.y_f, 1.0e6, 1.0e6))


def _ekman_ref(t, f, F):
    UE = F / f
    return UE * (1.0 - np.cos(f * t)), UE * np.sin(f * t)


def test_ekman_inertial_uniform_tau_y():
    """Gate 2. Three inertial periods (n = 554 steps) at max_stable_dt,
    f·Δt = 0.034. The error is RK3's amplitude damping of the inertial
    oscillation: |R(iθ)| = 1 − θ⁴/24 + O(θ⁶) per step, θ = fΔt, so the
    oscillation's amplitude U_E shrinks by n·θ⁴/24 = 3.08e-5 of U_E. At
    ft = 6π (cos = 1, sin = 0) that whole loss shows in u and almost none in v.
    Measured max |error| / U_E: u 3.10e-5 (0.6% off the prediction),
    v 5.3e-7. Bars: u within 5% of n·θ⁴/24, v 3e-6. h − H: 0 exactly."""
    p = _fplane((WindSpec("y", TAU0),))
    f = p.f0
    dt = max_stable_dt(p)
    T_in = 2.0 * math.pi / f
    n = int(round(3 * T_in / dt))
    res = run(rest_state(p), p, dt, n)
    t = n * dt
    UE = TAU0 / (p.rho0 * p.H * f)
    u_ref, v_ref = _ekman_ref(t, f, TAU0 / (p.rho0 * p.H))
    err_u = np.max(np.abs(res.state.u - u_ref)) / UE
    err_v = np.max(np.abs(res.state.v - v_ref)) / UE
    rk3_loss = n * (f * dt) ** 4 / 24
    assert err_u == pytest.approx(rk3_loss, rel=0.05), (err_u, rk3_loss)
    assert err_v < 3e-6, err_v
    np.testing.assert_array_equal(res.state.h, p.H)


def test_sin_time_factor():
    """T = sin(2πt/P), P = 2 d, against solve_ivp (rtol 1e-10) of
    u′ − fv = 0, v′ + fu = F sin ωt over 3 inertial periods. The error is
    again RK3's damping of the free inertial oscillation (n·(fΔt)⁴/24 =
    3.1e-5 of its amplitude). Measured max |error| / (F/f): 2.06e-5;
    bar 4e-5."""
    solve_ivp = pytest.importorskip("scipy.integrate").solve_ivp
    P = 2 * 86400.0
    p = _fplane((WindSpec("y", TAU0, time="sin", period=P),))
    f = p.f0
    F = TAU0 / (p.rho0 * p.H)
    w = 2 * math.pi / P
    dt = max_stable_dt(p)
    n = int(round(3 * 2 * math.pi / f / dt))
    res = run(rest_state(p), p, dt, n)
    sol = solve_ivp(lambda t, y: [f * y[1], -f * y[0] + F * math.sin(w * t)],
                    (0.0, n * dt), [0.0, 0.0], rtol=1e-10, atol=1e-14)
    u_ref, v_ref = sol.y[:, -1]
    scale = F / f
    err = max(np.max(np.abs(res.state.u - u_ref)), np.max(np.abs(res.state.v - v_ref))) / scale
    assert err < 4e-5, err


def test_x_wind_nonlinear_uses_h_face():
    """Nonlinear: the wind tendency divides by h at the face, not H."""
    p = _fplane((WindSpec("x", TAU0),), f0=0.0, nonlinear=True)
    s = rest_state(p)
    s = s._replace(h=s.h * 2.0)
    du = tendency(s, p)[0].u
    np.testing.assert_allclose(du, TAU0 / (p.rho0 * 2.0 * p.H), rtol=1e-14)


def test_legacy_wind_unchanged():
    """winds=() leaves the legacy tendency bit-identical."""
    p = SWParams(nx=10, ny=8)
    q = dataclasses.replace(p, y0=None, winds=(), sponges=())
    s = rest_state(p)
    s = s._replace(h=s.h + np.arange(80.0).reshape(8, 10) * 1e-3)
    a, b = tendency(s, p)[0], tendency(s, q)[0]
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_y0_reference_latitude():
    p = SWParams(nx=10, ny=20, Ly=2.0e6, f0=0.0, beta=2.29e-11, y0=5.0e5)
    g = geometry(p)
    row = np.flatnonzero(g.y_f == p.y0)
    assert row.size == 1
    assert g.f_v[row[0], 0] == p.f0
    np.testing.assert_allclose(g.f_u[:, 0], p.beta * (g.y_c - p.y0))
    # None keeps v0.1.0's Ly/2.
    q = dataclasses.replace(p, y0=None)
    np.testing.assert_allclose(geometry(q).f_v[:, 0], p.beta * (g.y_f - p.Ly / 2))


def test_wind_validation():
    with pytest.raises(ValueError, match="wind='none'"):
        SWParams(winds=(WindSpec("x", 0.1),))  # default wind="single"
    with pytest.raises(ValueError, match="component"):
        WindSpec("z", 0.1)
    with pytest.raises(ValueError, match="period"):
        WindSpec("x", 0.1, time="sin")
    with pytest.raises(ValueError, match="together"):
        WindSpec("x", 0.1, x_m=1.0)
    with pytest.raises(ValueError, match="WindSpec"):
        SWParams(wind="none", winds=("x",))


def test_a_patch_across_the_seam_of_a_periodic_axis():
    """The window is that of the nearest image of its centre: moving the patch along moves τ along."""
    base = dict(nx=40, ny=20, Lx=4.0e6, Ly=2.0e6, periodic_x=True, periodic_y=True, beta=0.0, wind="none")

    def tau(x_m, y_m):
        w = WindSpec("x", 0.1, x_m=x_m, dx=1.2e6, y_m=y_m, dy=8.0e5, y_plateau=1.0e5)
        return geometry(SWParams(winds=(w,), **base)).tau_terms[0][1]

    inside = tau(2.0e6, 1.0e6)
    np.testing.assert_allclose(tau(1.0e5, 1.0e6), np.roll(inside, -19, axis=1), atol=1e-15)
    np.testing.assert_allclose(tau(2.0e6, 0.0), np.roll(inside, -10, axis=0), atol=1e-15)
    np.testing.assert_allclose(tau(6.0e6, 1.0e6), inside, atol=1e-15)      # a whole turn further


def test_a_flat_side_needs_an_end():
    w = WindSpec("x", 0.1, x_m=1.0e6, dx=1.0e6, x_flat="west")
    with pytest.raises(ValueError, match="x_flat"):
        SWParams(periodic_x=True, wind="none", winds=(w,))
    SWParams(wind="none", winds=(w,))

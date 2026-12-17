"""Damping of h (gamma_h, the LCS A′/cₙ² term) and of u (r): gate 1.

On a doubly periodic f = 0 plane with uniform fields every transport,
pressure-gradient and viscous term vanishes, so each step multiplies the
damped anomaly by RK3's amplification factor 1 − a + a²/2 − a³/6, a = rate·dt.
"""

import numpy as np
import pytest

from climt_fv.shallow_water import SWParams, SWState, max_stable_dt, rest_state, run


def _plane(**kw):
    base = dict(nx=8, ny=6, Lx=8.0e5, Ly=6.0e5, periodic_x=True, periodic_y=True,
                f0=0.0, beta=0.0, r=0.0, A=0.0, wind="none")
    base.update(kw)
    return SWParams(**base)


def _rk3_factor(a):
    return 1.0 - a + a * a / 2.0 - a**3 / 6.0


def test_h_damping_rate():
    """(h − H)/η₀ after 40 steps equals R(γ_h·dt)⁴⁰: measured max relative
    error 3.7e-13 over the field (h is stored whole, so h − H loses about
    H/η₀ ≈ 170 ulps); bar 1e-12."""
    p = _plane(gamma_h=2.0e-5)
    eta0 = 3.0
    s0 = rest_state(p)
    s0 = SWState(s0.u, s0.v, s0.h + eta0)
    # a = γ_h·dt = 0.01 leaves R⁴⁰ ≈ 0.67, so h − H stays well above round-off.
    dt = 0.01 / p.gamma_h
    assert dt <= max_stable_dt(p)
    n = 40
    res = run(s0, p, dt, n)
    want = _rk3_factor(p.gamma_h * dt) ** n
    got = (res.state.h - p.H) / eta0
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert 0.5 < want < 0.9  # a clear decay, far from round-off
    np.testing.assert_array_equal(res.state.u, 0.0)
    np.testing.assert_array_equal(res.state.v, 0.0)


def test_u_damping_rate():
    """Uniform u with r > 0, γ_h = 0: u/u₀ after 40 steps equals R(r·dt)⁴⁰;
    h stays H. Measured max relative error 2e-16; bar 1e-12."""
    p = _plane(r=2.0e-5)
    u0 = 0.4
    s0 = rest_state(p)
    s0 = SWState(s0.u + u0, s0.v, s0.h)
    dt = 0.01 / p.r
    assert dt <= max_stable_dt(p)
    n = 40
    res = run(s0, p, dt, n)
    want = _rk3_factor(p.r * dt) ** n
    np.testing.assert_allclose(res.state.u / u0, want, rtol=1e-12)
    np.testing.assert_allclose(res.state.h, p.H, rtol=1e-15)


def test_max_stable_dt_gamma_h():
    """With γ_h far above every other rate the real-axis limit sets Δt."""
    p = _plane(gamma_h=1.0e-2, r=1.0e-6)
    assert max_stable_dt(p) == pytest.approx(0.9 * 2.51 / p.gamma_h, rel=1e-15)
    # r and γ_h enter as max(r, γ_h), not their sum.
    q = _plane(gamma_h=1.0e-2, r=1.0e-2)
    assert max_stable_dt(q) == pytest.approx(0.9 * 2.51 / 1.0e-2, rel=1e-15)


def test_gamma_h_in_phys():
    p = _plane(gamma_h=4.0e-6)
    assert p.phys().gamma_h == 4.0e-6
    assert SWParams().gamma_h == 0.0


def test_gamma_h_validation():
    with pytest.raises(ValueError, match="gamma_h"):
        SWParams(gamma_h=-1.0e-6)

"""climt_fv.lcs.waves: equatorial wave theory (Hermite functions, dispersion,
group velocity, free-wave fields) and the Ch. 7–8 initial states."""

import math

import numpy as np
import pytest

from climt_fv.lcs import BETA_EQ, G, Domain, Mode, h_from_p, p_from_h
from climt_fv.lcs import waves
from climt_fv.shallow_water import SWState, geometry, tendency

DAY = 86400.0
C = 2.64
MODE = Mode(C, 278.6)


def test_hermite_orthonormal():
    """∫ψᵢψⱼ dη = δᵢⱼ for i, j ≤ 4 (trapezoid on [−20, 20], 40001 points):
    measured max error 4e-16; bar 1e-10."""
    eta = np.linspace(-20.0, 20.0, 40001)
    psi = [waves.hermite_function(j, eta) for j in range(5)]
    for i in range(5):
        for j in range(5):
            val = np.trapezoid(psi[i] * psi[j], eta)
            assert abs(val - (i == j)) < 1e-10


def test_dispersion_roundtrip():
    """k_of_omega then omega_of_k returns ω (measured rel. error 2e-16; bar
    1e-10). At P = 45 d the long root is westward (k < 0) with the smaller |k|
    and a westward group velocity; the short root has an eastward one."""
    om = 2 * math.pi / (45 * DAY)
    kl = waves.k_of_omega(om, 1, C, BETA_EQ, "long")
    ks = waves.k_of_omega(om, 1, C, BETA_EQ, "short")
    assert kl < 0 and ks < 0 and abs(kl) < abs(ks)
    assert waves.group_velocity(om, kl, 1, C, BETA_EQ) < 0
    assert waves.group_velocity(om, ks, 1, C, BETA_EQ) > 0
    for k in (kl, ks):
        assert abs(waves.omega_of_k(k, 1, C, BETA_EQ, "rossby") / om - 1) < 1e-10
    # gravity waves at P = 3 d, j = 2
    og = 2 * math.pi / (3 * DAY)
    for br in ("long", "short"):
        k = waves.k_of_omega(og, 2, C, BETA_EQ, br)
        name = "gravity_east" if k > 0 else "gravity_west"
        assert abs(waves.omega_of_k(k, 2, C, BETA_EQ, name) / og - 1) < 1e-10
    # Yanai: k = ω/c − β/ω lies on the j = 0 cubic
    oy = 2 * math.pi / (15 * DAY)
    ky = waves.yanai_k(oy, C, BETA_EQ)
    assert abs(oy**3 / C**2 - (ky**2 + BETA_EQ / C) * oy - BETA_EQ * ky) < 1e-10 * oy**3 / C**2


@pytest.mark.parametrize("j,branch,P", [(1, "rossby", None), (2, "rossby", None),
                                        (1, "gravity_east", None), (1, "gravity_west", None),
                                        (0, "yanai", None)])
def test_group_velocity_fd(j, branch, P):
    """(2k + β/ω)/(2ω/c² + βk/ω²) vs a centred difference of ω(k) with
    δk = 1e-4 k: measured rel. error ≤ 4e-10; bar 1e-6."""
    k = -2 * math.pi / 5.0e6 if branch in ("rossby", "gravity_west") else 2 * math.pi / 5.0e6
    if branch == "yanai":
        def om(kk):
            return 0.5 * (C * kk + math.sqrt(C**2 * kk**2 + 4 * BETA_EQ * C))
    else:
        def om(kk):
            return waves.omega_of_k(kk, j, C, BETA_EQ, branch)
    dk = 1e-4 * abs(k)
    fd = (om(k + dk) - om(k - dk)) / (2 * dk)
    cg = waves.group_velocity(om(k), k, j, C, BETA_EQ)
    assert abs(cg / fd - 1) < 1e-6


# ------------------------------------------------------------------ tendency


def _cyclic(res, L_deg):
    return Domain(0.0, L_deg, -15.0, 15.0, res, "equatorial", periodic_x=True)


def _rel_l2(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b**2)))


def _err(domain, build):
    """Relative L2 error of tendency(state(0)) against the analytic ∂/∂t
    (taken as a centred difference in t of the exact fields with δt = 1 s,
    whose own error ~1e-10 is far below the spatial one), over u, v and p."""
    p = domain.params(MODE)
    s0 = build(domain, 0.0)
    sp, sm = build(domain, 1.0), build(domain, -1.0)
    dt_ex = SWState(*[(a - b) / 2.0 for a, b in zip(sp, sm)])
    d, _ = tendency(s0, p, phys=MODE.phys(0.0))
    num = np.concatenate([d.u.ravel(), d.v.ravel(), (d.h * MODE.gprime).ravel()])
    ex = np.concatenate([dt_ex.u.ravel(), dt_ex.v.ravel(), (dt_ex.h * MODE.gprime).ravel()])
    return _rel_l2(num, ex)


def _kelvin(domain, t):
    # Sinusoidal Kelvin wave, built here because equatorial_kelvin's compact
    # cosine has a kink at its edges that spoils second-order convergence.
    g = geometry(domain.params(MODE))
    y0 = domain.y_of(0.0)
    k = 2 * math.pi / domain.x_of(domain.lon_e)
    R0 = math.sqrt(C / BETA_EQ)
    p_c = G * 0.1 * np.cos(k * (g.x_c[None, :] - C * t)) * np.exp(-0.5 * ((g.y_c[:, None] - y0) / R0) ** 2)
    p_u = G * 0.1 * np.cos(k * (g.x_f[None, :] - C * t)) * np.exp(-0.5 * ((g.y_c[:, None] - y0) / R0) ** 2)
    return SWState(p_u / C, np.zeros((domain.ny + 1, domain.nx)), h_from_p(p_c, MODE))


def _rossby(domain, t):
    k = -2 * math.pi / domain.x_of(domain.lon_e)
    om = waves.omega_of_k(k, 1, C, BETA_EQ, "rossby")
    return waves.rossby_packet(domain, MODE, period_days=2 * math.pi / om / DAY, j=1, branch="long",
                               t=t, envelope=False)


def _yanai(domain, t):
    k = 2 * 2 * math.pi / domain.x_of(domain.lon_e)
    om = 0.5 * (C * k + math.sqrt(C**2 * k**2 + 4 * BETA_EQ * C))
    return waves.yanai_packet(domain, MODE, period_days=2 * math.pi / om / DAY, t=t, envelope=False)


@pytest.mark.parametrize("name,build,L,bar", [
    ("kelvin", _kelvin, 60.0, 1.5 * 8.0e-4),
    ("rossby", _rossby, 60.0, 1.5 * 6.6e-3),
    ("yanai", _yanai, 60.0, 1.5 * 6.3e-4),
])
def test_free_wave_tendency(name, build, L, bar):
    """tendency(state(t = 0)) equals the analytic ∂/∂t of the free wave on a
    cyclic equatorial β-plane (60° × 30°, one wavelength for Kelvin and
    Rossby j = 1, two for Yanai). Measured relative L2 errors
    (0.5°, 0.25°): Kelvin (3.2e-3, 8.0e-4), Rossby (2.6e-2, 6.6e-3),
    Yanai (2.5e-3, 6.3e-4); ratios 3.99 (and 4.00 at 0.125°). Bars: 1.5 × the 0.25° error and a
    coarse/fine ratio ≥ 3."""
    e_coarse = _err(_cyclic(0.5, L), build)
    e_fine = _err(_cyclic(0.25, L), build)
    assert e_fine <= bar
    assert e_coarse / e_fine >= 3.0


# ------------------------------------------------------------------ Ch. 7 states


def test_bump_amplitude():
    """Peak sea level of cosine_bump centred on a cell centre: 0.10 m
    (measured exactly, to rounding); bar 1e-12 m. u = v = 0."""
    d = Domain(0.0, 20.0, 10.0, 30.0, 0.25, "f")
    s = waves.cosine_bump(d, MODE, 10.125, 20.125, 3.0)
    assert abs(p_from_h(s.h, MODE).max() / G - 0.10) < 1e-12
    assert not s.u.any() and not s.v.any()


def test_coastal_kelvin_balance():
    """u·c == p on the row next to the southern wall (exact in construction;
    bar 1e-12 relative); p decays northward."""
    d = Domain(0.0, 40.0, 20.0, 40.0, 0.25, "beta")
    s = waves.coastal_kelvin(d, MODE, 20.0, 10.0)
    pc = p_from_h(s.h, MODE)
    g = geometry(d.params(MODE))
    pp = d.params(MODE)
    R = MODE.c / abs(pp.f0 + pp.beta * (0.0 - pp.y0))
    dx = 10.0 * math.pi / 180.0 * 6.37e6
    x_rel = g.x_f - d.x_of(20.0)
    X = np.where(np.abs(x_rel) < dx / 2, np.cos(np.pi * x_rel / dx), 0.0)
    p_u = G * 0.10 * X * math.exp(-g.y_c[0] / R)
    np.testing.assert_allclose(s.u[0] * MODE.c, p_u, rtol=1e-12, atol=1e-15)
    assert pc[0].max() > pc[10].max() > 0

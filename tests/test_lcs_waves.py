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
BAR_COASTAL_MEAS = 7.7e-4  # interior curvature error (πΔ/Δx)²/8 = 7.7e-4 of the peak
BAR_EQK_MEAS = 7.7e-4  # interior curvature error (πΔ/Δx)²/8 = 7.7e-4 of the peak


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


@pytest.mark.parametrize("j,branch", [(1, "rossby"), (2, "rossby"), (1, "gravity_east"),
                                      (1, "gravity_west"), (0, "yanai")])
def test_group_velocity_fd(j, branch):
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
    dt_ex = SWState(*[(a - b) / 2.0 for a, b in zip(sp[:3], sm[:3])])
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


def _p_at_u(pc, g):
    """Centre p linearly interpolated to the u faces, row by row."""
    return np.array([np.interp(g.x_f, g.x_c, row) for row in pc])


def test_coastal_kelvin_balance():
    """u·c against p (from s.h via p_from_h) interpolated to the u points on
    the wall row, window centred on a cell centre (lon_m = 20.125) so its
    edges fall between u faces: measured max error 7.7e-4 of the peak (the interior curvature
    estimate (πΔ/Δx)²/8 = 7.7e-4); bar 1.5×. Offshore decay along the window-centre column: p/p(wall row) =
    e^{−(y − y_wall)/R}, R = c/f at the wall, measured max error 9e-16;
    bar 1e-12. f ≤ 0 at the wall raises."""
    d = Domain(0.0, 40.0, 20.0, 40.0, 0.25, "beta")
    s = waves.coastal_kelvin(d, MODE, 20.125, 10.0)
    pc = p_from_h(s.h, MODE)
    pp = d.params(MODE)
    g = geometry(pp)
    err = np.max(np.abs(s.u[0] * MODE.c - _p_at_u(pc, g)[0])) / pc.max()
    assert err < 1.5 * BAR_COASTAL_MEAS
    R = MODE.c / (pp.f0 + pp.beta * (0.0 - pp.y0))
    i = int(np.argmin(np.abs(g.x_c - d.x_of(20.125))))
    col = pc[:, i]
    dec = np.max(np.abs(col / col[0] - np.exp(-(g.y_c - g.y_c[0]) / R)))
    assert dec < 1e-12
    with pytest.raises(ValueError, match="f > 0"):
        waves.coastal_kelvin(Domain(0.0, 40.0, -40.0, -20.0, 0.25, "beta"), MODE, 20.0, 10.0)


def test_equatorial_kelvin_structure():
    """Peak sea level d0·e^{−η²/2} = 0.102 m × 0.99975 on the rows next to the
    equator (a v row, so the centres sit at η = (Δ/2)/R₀; to rounding, bar
    1e-12 m); u·c matches p interpolated to u
    points (measured max error 7.7e-4 of the peak, the interior curvature
    estimate (πΔ/Δx)²/8 = 7.7e-4 for linear interpolation; bar
    1.5×); p symmetric
    about y0 (exact, bar 1e-12 relative). Non-equatorial domains raise."""
    d = Domain(0.0, 40.0, -10.0, 10.0, 0.25, "equatorial")
    s = waves.equatorial_kelvin(d, MODE, 20.125, 10.0)
    pc = p_from_h(s.h, MODE)
    g = geometry(d.params(MODE))
    j_eq = int(np.argmin(np.abs(g.y_c - d.params(MODE).y0)))
    # the equator is a v row, so the nearest centres sit at η = (Δ/2)/R₀
    R0 = math.sqrt(MODE.c / BETA_EQ)
    eta = (g.y_c[j_eq] - d.params(MODE).y0) / R0
    assert abs(pc.max() / G - 0.102 * math.exp(-0.5 * eta**2)) < 1e-12
    assert pc.max() / G <= 0.102 and np.argmax(pc.max(axis=1)) in (j_eq, j_eq - 1, j_eq + 1)
    err = np.max(np.abs(s.u * MODE.c - _p_at_u(pc, g))) / pc.max()
    assert err < 1.5 * BAR_EQK_MEAS
    np.testing.assert_allclose(pc, pc[::-1], rtol=0, atol=1e-12 * pc.max())
    for fn, args in ((waves.equatorial_kelvin, (20.0, 10.0)), (waves.rossby_packet, ()),
                     (waves.yanai_packet, ())):
        with pytest.raises(ValueError, match="equatorial"):
            fn(Domain(0.0, 40.0, -10.0, 10.0, 0.25, "beta"), MODE, *args)


@pytest.mark.parametrize("which", ["rossby", "yanai"])
def test_packet_envelope(which):
    """envelope=True: u, v, p vanish for |x′| ≥ Δx/2 (measured ≤ 2e-16 of the
    peak, from the edge column at |x′| = Δx/2 to rounding; bar 1e-12), and on
    every column with |x′| < Δx/2 each field, at its own grid positions,
    equals the unenveloped field times cos(πx′/Δx) (bar 1e-12 of the peak)."""
    d = Domain(0.0, 200.0, -15.0, 15.0, 0.5, "equatorial", periodic_x=True)
    fn = waves.rossby_packet if which == "rossby" else waves.yanai_packet
    lon_m, dlon = (90.0, 100.0) if which == "rossby" else (30.0, 60.0)
    on, off = fn(d, MODE, lon_m=lon_m, dlon=dlon), fn(d, MODE, lon_m=lon_m, dlon=dlon, envelope=False)
    p = d.params(MODE)
    g = geometry(p)
    half = dlon * math.pi / 180.0 * 6.37e6 / 2
    for xs, a, b in ((g.x_f, on.u, off.u), (g.x_c, on.v, off.v), (g.x_c, on.h, off.h)):
        if a is on.h:
            a, b = p_from_h(a, MODE), p_from_h(b, MODE)
        xr = (xs - d.x_of(lon_m) + 0.5 * p.Lx) % p.Lx - 0.5 * p.Lx
        peak = np.abs(b).max()
        outside = np.abs(xr) >= half
        # the edge column sits at |x′| = Δx/2 to rounding, where cos gives ~1e-16
        assert outside.any() and np.abs(a[:, outside]).max() <= 1e-12 * peak
        inside = ~outside
        assert inside.sum() > 10
        X = np.cos(np.pi * xr[inside] / (2 * half))[None, :]
        assert np.abs(a[:, inside] - b[:, inside] * X).max() <= 1e-12 * peak


@pytest.mark.parametrize("build, ratio", [
    (lambda d: waves.rossby_packet(d, MODE, d0=0.10, envelope=False), 0.2136),
    (lambda d: waves.yanai_packet(d, MODE, d0=0.10, envelope=False),
     math.sqrt(2.0) * math.pi ** -0.25 * math.exp(-0.5)),
])
def test_packet_peak_sea_level(build, ratio):
    """d0 of the packets is the coefficient p₀/g, not their peak sea level
    (module docstring). Measured 2026-12-18 at 0.25°, mode 1, no envelope:
    peak/d0 = 0.21359 (j = 1 Rossby, P = 45 d) and 0.64400 (Yanai; the
    analytic value is max ψ₁ = √2·π^{−1/4}e^{−1/2} = 0.64396). Bar 0.5% of
    the ratio, which the grid sampling of the structure's peak sets."""
    d = Domain(0.0, 120.0, -20.0, 20.0, 0.25, "equatorial", periodic_x=True)
    s = build(d)
    peak = np.abs(p_from_h(s.h, MODE)).max() / G
    assert abs(peak / 0.10 - ratio) < 5e-3 * ratio


# ------------------------------------------------------------------ the Yanai wave where k² = ω²/c²


def test_yanai_wave_where_the_general_formula_is_0_over_0():
    """At ω = (βc/2)^{1/2} (P = 13.2 d for mode 1) the Yanai wave has k = −ω/c, and the fields and group velocity of
    the general j are 0/0. (8.25) has no singularity: u = i(ω/c)y v, p = cu, and c_g = cω²/(ω² + βc) = c/3."""
    om = math.sqrt(0.5 * BETA_EQ * C)
    k = waves.yanai_k(om, C, BETA_EQ)
    assert waves.group_velocity(om, k, 0, C, BETA_EQ) == pytest.approx(C / 3, rel=1e-12)
    y = np.linspace(-1.0e6, 1.0e6, 9)
    u, v, p = waves.free_wave_fields(1.0e5, y, 0.0, 1.0, k, om, 0, C, BETA_EQ)
    vh = waves.hermite_function(0, y / math.sqrt(C / BETA_EQ))
    np.testing.assert_allclose(u, -om / C * y * vh * math.sin(k * 1.0e5), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(p, C * u, rtol=1e-12)
    np.testing.assert_allclose(v, vh * math.cos(k * 1.0e5), rtol=1e-12)


def test_yanai_fields_are_continuous_in_the_period():
    """1% to either side of that period the fields are those of the general j to 1e-10."""
    y = np.linspace(-1.0e6, 1.0e6, 9)
    for om in (0.99 * math.sqrt(0.5 * BETA_EQ * C), 1.01 * math.sqrt(0.5 * BETA_EQ * C)):
        k = waves.yanai_k(om, C, BETA_EQ)
        R0 = math.sqrt(C / BETA_EQ)
        vh = waves.hermite_function(0, y / R0)
        uh = (-1j * om * BETA_EQ * y * vh / C**2 - 1j * k * y / R0**2 * vh) / (k**2 - om**2 / C**2)
        u, _, p = waves.free_wave_fields(3.0e5, y, 0.0, 1.0, k, om, 0, C, BETA_EQ)
        want = (uh * np.exp(1j * k * 3.0e5)).real
        np.testing.assert_allclose(u, want, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(p, C * want, rtol=1e-10, atol=1e-13)


def test_the_general_dispersion_relation_refuses_the_yanai_wave():
    """For j = 0 the cubic has the root ω = −ck, which is no wave: it grows with |y|."""
    om = 2 * math.pi / (20 * DAY)
    with pytest.raises(ValueError, match="yanai_k"):
        waves.k_of_omega(om, 0, C, BETA_EQ, "long")
    with pytest.raises(ValueError, match="yanai_k"):
        waves.omega_of_k(-1.0e-6, 0, C, BETA_EQ, "rossby")
    with pytest.raises(ValueError, match="yanai_packet"):
        waves.rossby_packet(_cyclic(1.0, 60.0), MODE, j=0)
    with pytest.raises(ValueError, match="k ≤ 0"):
        waves.omega_of_k(1.0e-6, 1, C, BETA_EQ, "rossby")


# ------------------------------------------------------------------ walls


@pytest.mark.parametrize("build", [
    lambda d: waves.rossby_packet(d, MODE, envelope=False),
    lambda d: waves.yanai_packet(d, MODE, envelope=False),
    lambda d: waves.equatorial_kelvin(d, MODE, 0.0, 40.0)], ids=["rossby", "yanai", "kelvin"])
def test_no_flow_through_the_walls(build):
    """The velocity through a closed wall is 0, not the unbounded wave's there (0.7 of the largest v for the Rossby
    packet with walls at ±5°): the model would keep it for ever, and water would pass."""
    s = build(Domain(0.0, 60.0, -5.0, 5.0, 0.5, "equatorial"))
    assert np.all(s.v[[0, -1]] == 0) and np.all(s.u[:, [0, -1]] == 0)
    assert np.abs(s.u[:, 1:-1]).max() > 0
    cyclic = build(Domain(0.0, 60.0, -5.0, 5.0, 0.5, "equatorial", periodic_x=True))
    assert np.all(cyclic.v[[0, -1]] == 0) and np.abs(cyclic.u[:, 0]).max() > 0

"""Linear waves and geostrophic balance of the shallow-water core (spec §6.1,
validation gate items 1, 2, 3 and 5).

Every test runs the linear, inviscid, unforced model: r = A = 0, wind "none",
``nonlinear=False``. References are in ``tests/sw_reference.py``; the
measured numbers are recorded in each docstring (NumPy, Apple M3 Pro).
"""

import math

import numpy as np
import pytest

from climt_fv.shallow_water import SWParams, SWState, geometry, max_stable_dt, run, tendency
from tests.sw_reference import (
    cgrid_inertia_gravity_omega,
    geostrophic_bump_fields,
    inertia_gravity_omega,
    kelvin_fields,
    rossby_channel_omega,
    rossby_qg_fields,
    sw_channel_rossby_omega,
)

LX = 2.0e6
F0 = 1.0e-4
GPRIME, H = 0.2, 500.0  # g′H = 100 m² s⁻², c = 10 m s⁻¹, L_d = c/f₀ = 100 km
C = math.sqrt(GPRIME * H)
LD = C / F0


def _params(**kw):
    base = dict(Lx=LX, Ly=LX, f0=F0, gprime=GPRIME, H=H, wind="none", r=0.0, A=0.0,
                nonlinear=False)
    base.update(kw)
    return SWParams(**base)


def _f_plane(n):
    return _params(nx=n, ny=n, periodic_x=True, periodic_y=True, beta=0.0)


def _orders(errs):
    errs = np.abs(np.asarray(errs, dtype=float))
    return np.log2(errs[:-1] / errs[1:])


# ------------------------------------------------------------------ Fourier mode


def _mode_basis(p, k, ell):
    """u, v, h of the mode e^{i(kx + ly)}, each sampled at its own positions."""
    g = geometry(p)
    ub = np.exp(1j * (k * g.x_f[None, :] + ell * g.y_c[:, None]))
    vb = np.exp(1j * (k * g.x_c[None, :] + ell * g.y_f[:, None]))
    hb = np.exp(1j * (k * g.x_c[None, :] + ell * g.y_c[:, None]))
    return ub, vb, hb


def _tendency_matrix(p, k, ell):
    """3×3 complex matrix of ``tendency`` on the mode (k, l) and the largest
    residual of the tendency outside the mode.

    ``tendency`` is real-linear here (linear, r = A = 0, no wind), so it acts
    on a complex field as T(Re φ) + i·T(Im φ). Column j is the tendency of
    the j-th basis field (u, v or h) projected back onto the mode:
    M[i, j] = ⟨φ_i, T_i(φ_j)⟩/N."""
    basis = _mode_basis(p, k, ell)
    M = np.zeros((3, 3), dtype=complex)
    resid = 0.0
    for j in range(3):
        re = [np.zeros(b.shape) for b in basis]
        im = [np.zeros(b.shape) for b in basis]
        re[j], im[j] = basis[j].real, basis[j].imag
        t_re, _ = tendency(SWState(*re), p)
        t_im, _ = tendency(SWState(*im), p)
        for i in range(3):
            T = np.asarray(t_re[i]) + 1j * np.asarray(t_im[i])
            M[i, j] = np.vdot(basis[i], T) / basis[i].size
            resid = max(resid, float(np.max(np.abs(T - M[i, j] * basis[i]))))
    return M, resid


def test_inertia_gravity_discrete_dispersion():
    """Gate item 1: the C-grid dispersion relation (Arakawa & Lamb 1977) and
    the RK3 time error of an inertia–gravity eigenmode.

    Doubly periodic f-plane, nx = ny = 32, L = 2000 km, g′H = 100, mode
    (k, l) = (2·2π/Lx, 2π/Ly). Measured: the two non-zero eigenvalues of the
    tendency matrix are ±iω with |λ|/ω_C − 1 = 0 and 6.8e-16 against
    ``cgrid_inertia_gravity_omega`` (ω_C = 1.2003e-4 s⁻¹); the third (the
    geostrophic mode) has |λ|/ω_C = 3.7e-16; the tendency outside the mode is
    2.6e-17, 8e-15 of max|M| (bar 1e-12).

    One period 2π/ω_C, Δt = T/⌈T/Δt₀⌉ with Δt₀ = 0.5·max_stable_dt, Δt₀/2,
    Δt₀/4 (32, 63, 125 steps): phase error 3.10e-4, 2.07e-5, 1.34e-6 rad
    (orders 3.90, 3.95: RK3's phase error is ≈ (ωΔt)⁵/30 per step, so 4th
    order over a fixed time); amplitude error −1.95e-3, −2.59e-4, −3.32e-5
    (orders 2.91, 2.96: RK3's 3rd order, the "energy constant to the RK3
    error" of spec §6.1.1). Bars: phase < 1e-3 rad, both orders ≥ 2.8.
    Wall time 0.2 s."""
    p = _f_plane(32)
    k, ell = 2 * 2 * math.pi / p.Lx, 2 * math.pi / p.Ly
    M, resid = _tendency_matrix(p, k, ell)
    omega = cgrid_inertia_gravity_omega(k, ell, p)
    assert resid < 1e-12 * np.max(np.abs(M))  # the mode maps onto itself
    lam, vecs = np.linalg.eig(M)
    mags = np.sort(np.abs(lam))
    np.testing.assert_allclose(mags[1:], omega, rtol=1e-10)
    assert mags[0] < 1e-10 * omega
    assert np.max(np.abs(lam.real)) < 1e-10 * omega  # neutral: ±iω and 0

    # Integrate the eigenmode e^{iωt} for one period: back to its start.
    i = int(np.argmax(lam.imag))
    np.testing.assert_allclose(lam[i].imag, omega, rtol=1e-10)
    e = vecs[:, i]
    basis = _mode_basis(p, k, ell)
    period = 2 * math.pi / omega
    dt0 = 0.5 * max_stable_dt(p)
    phase_err, amp_err = [], []
    for m in range(3):
        nsteps = math.ceil(period / (dt0 / 2**m))
        s0 = SWState(*(np.real(e[j] * basis[j]) for j in range(3)))
        s0 = s0._replace(h=s0.h + p.H)
        out = run(s0, p, period / nsteps, nsteps).state
        # Re(c φ) projects onto φ as c/2.
        coef = np.array([2 * np.vdot(basis[j], np.asarray(out[j]) - (p.H if j == 2 else 0.0))
                         / basis[j].size for j in range(3)])
        a = np.vdot(e, coef) / np.vdot(e, e)
        phase_err.append(abs(np.angle(a)))
        amp_err.append(abs(a) - 1.0)
    assert phase_err[0] < 1e-3
    assert np.all(_orders(phase_err) >= 2.8), (phase_err, _orders(phase_err))
    assert np.all(_orders(amp_err) >= 2.8), (amp_err, _orders(amp_err))


def test_inertia_gravity_converges_to_continuous():
    """Gate item 1: the semi-discrete frequency → √(f₀² + g′H(k² + l²)).

    Same physical mode (k, l) = (2·2π/Lx, 2π/Ly) on doubly periodic f-planes
    nx = ny = 16, 32, 64; ω is the largest |eigenvalue| of the model's
    tendency matrix (not the formula). Measured relative errors 6.94e-2,
    1.78e-2, 4.48e-3 (orders 1.96, 1.99; 128 gives 1.12e-3, order 2.00).
    The test also checks the model eigenvalue against
    ``cgrid_inertia_gravity_omega`` at each grid (rtol 1e-10). Bar ≥ 1.9.
    Wall time < 0.1 s."""
    k, ell = 2 * 2 * math.pi / LX, 2 * math.pi / LX
    errs = []
    for n in (16, 32, 64):
        p = _f_plane(n)
        M, _ = _tendency_matrix(p, k, ell)
        w = np.max(np.abs(np.linalg.eigvals(M)))
        np.testing.assert_allclose(w, cgrid_inertia_gravity_omega(k, ell, p), rtol=1e-10)
        w_cont = inertia_gravity_omega(k, ell, p)
        errs.append((w - w_cont) / w_cont)
    assert np.all(_orders(errs) >= 1.9), (errs, _orders(errs))


# ------------------------------------------------------------------ Kelvin


def _kelvin_measure(n, nsnap=16):
    """Run a Kelvin wave for one period; return (c_m/c − 1, L_m/L_d − 1).

    Channel periodic in x (Lx = 2000 km), walls at y = 0 and W = 10·L_d,
    f-plane, dy = dx = Lx/n. Phase speed: the phase of the k-component of
    η in the row next to the south wall, unwrapped through ``nsnap``
    snapshots, c_m = −Δφ/(kT) (sign included, so a westward wave fails).
    Decay length: −1/slope of the least-squares line through
    log|η̂_k(y)| over the rows with y < 3·L_d, log|η̂_k| averaged over the
    ``nsnap`` snapshots spread evenly over the period."""
    W = 10 * LD
    ny = round(W / (LX / n))
    p = _params(nx=n, ny=ny, Ly=W, periodic_x=True, periodic_y=False, beta=0.0)
    g = geometry(p)
    k = 2 * math.pi / LX
    period = 2 * math.pi / (k * C)
    nsteps = nsnap * math.ceil(period / max_stable_dt(p) / nsnap)
    s0 = kelvin_fields(p, k, 0.0)
    res = run(s0, p, period / nsteps, nsteps, save_every=nsteps // nsnap)
    proj = np.exp(-1j * k * g.x_c) / n
    eta = np.concatenate([np.asarray(s0.h)[None] - p.H, np.asarray(res.snapshots.h) - p.H])
    eta_k = eta @ proj  # (nsnap + 1, ny)
    phi = np.unwrap(np.angle(eta_k[:, 0]))
    c_m = -(phi[-1] - phi[0]) / (k * period)
    near = g.y_c < 3 * LD
    log_amp = np.mean(np.log(np.abs(eta_k[1:, near])), axis=0)
    L_m = -1.0 / np.polyfit(g.y_c[near], log_amp, 1)[0]
    return c_m / C - 1.0, L_m / LD - 1.0


@pytest.mark.slow
def test_kelvin_wave_speed_and_decay():
    """Gate item 2: Kelvin wave along the south wall of an f-plane channel.

    η = e^{−y/L_d} cos(k(x − ct)), u = (g′/c)η, v = 0 (``kelvin_fields``),
    c = √(g′H) = 10 m s⁻¹, L_d = 100 km, k = 2π/Lx, one period 2π/(kc)
    = 2e5 s at Δt ≤ max_stable_dt; n = 32, 64, 128 (ny = 16, 32, 64).

    Measured phase-speed errors c_m/c − 1: −1.59e-3, −3.98e-4, −9.95e-5
    (orders 1.99, 2.00; the discrete speed is c·sin(kΔx/2)/(kΔx/2)).

    Decay length L_m/L_d − 1, from log|η̂_k| averaged over 16 snapshots
    across the period: −2.88e-2, −6.97e-3, −1.77e-3 (orders 2.05, 1.98;
    256 gives −4.38e-4, order 2.01), within 2% of the discrete-mode error
    below.

    Why averaged over the period rather than taken at t = T: the discrete
    Kelvin mode is exactly geometric in y, η ∝ aʲ with a = (1 − ε)/(1 + ε),
    ε = cos(kΔx/2)·Δy/(2L_d), so its decay length is L_d(1 + O(Δx²))
    (relative errors −2.84e-2, −6.98e-3, −1.74e-3); started from aʲ the
    measured length matches it to 4e-13 at all times. The continuous
    e^{−y/L_d} differs from aʲ at O(Δx²), and that difference leaves as
    inertia–gravity waves that beat against the Kelvin wave: the measured
    error swings between ≈ 0.5 and 1.5 times the discrete-mode error during
    the period and passes near zero close to t = T. At t = T alone the
    errors were −1.30e-2, −1.49e-3, −7.20e-4, −2.12e-4 (n = 32 … 256; orders
    3.13, 1.05, 1.76), O(Δx²) but with a coefficient near a zero crossing.
    The period average removes the beat. Bars: both orders ≥ 1.8.
    Wall time 0.35 s."""
    out = np.array([_kelvin_measure(n) for n in (32, 64, 128)])
    dc, dL = out[:, 0], out[:, 1]
    assert np.all(dc < 0) and np.all(np.abs(dc) < 2e-3), dc  # eastward, slightly slow
    assert np.all(_orders(dc) >= 1.8), (dc, _orders(dc))
    assert np.all(_orders(dL) >= 1.8), (dL, _orders(dL))


# ------------------------------------------------------------------ Rossby

ROSSBY_W = 5.0e5


def _rossby_measure(nx, periods=3, snaps_per_period=8):
    """Run the n = 1 QG Rossby mode for ``periods`` QG periods on a β-plane
    channel (Lx = 2000 km, W = 500 km, dy = dx = Lx/nx) and return the
    frequency from the phase drift of the k-component of h at mid-channel
    (mean of the two middle rows), unwrapped through the snapshots."""
    ny = round(ROSSBY_W / (LX / nx))
    p = _params(nx=nx, ny=ny, Ly=ROSSBY_W, periodic_x=True, periodic_y=False)
    g = geometry(p)
    k = 2 * math.pi / LX
    nsnap = periods * snaps_per_period
    t_end = periods * 2 * math.pi / abs(rossby_channel_omega(p, k, 1, ROSSBY_W))
    nsteps = nsnap * math.ceil(t_end / max_stable_dt(p) / nsnap)
    s0 = rossby_qg_fields(p, k, ROSSBY_W)
    res = run(s0, p, t_end / nsteps, nsteps, save_every=nsteps // nsnap)
    proj = np.exp(-1j * k * g.x_c) / nx
    h = np.concatenate([np.asarray(s0.h)[None], np.asarray(res.snapshots.h)]) - p.H
    mid = 0.5 * (h[:, ny // 2 - 1] + h[:, ny // 2])
    phi = np.unwrap(np.angle(mid @ proj))
    return -(phi[-1] - phi[0]) / t_end  # h ∝ e^{i(kx − ωt)}


def test_sw_channel_reference_converges():
    """The continuous-channel reference ``sw_channel_rossby_omega`` itself.

    The 1-D staggered eigen-solve in y converges at 2nd order (N = 100, 200,
    400, 800: differences −9.72e-11, −2.43e-11, −6.07e-12 s⁻¹, ratios 4.00,
    4.00), so the Richardson value from N = 400, 800 is accurate to
    ≪ 1e-6 relative. It sits 5.27e-4 (relative) from the QG formula
    ``rossby_channel_omega`` for W = 500 km, g′H = 100, β = 2e-11: the QG
    floor. Bars: ratios within 4 ± 0.1, |QG − SW|/|SW| < 1e-3.
    Wall time ≈ 1 s."""
    p = _params(nx=4, ny=4, Ly=ROSSBY_W, periodic_x=True)
    k = 2 * math.pi / LX
    w = [sw_channel_rossby_omega(p, k, 1, ROSSBY_W, N=N, extrapolate=False)
         for N in (100, 200, 400, 800)]
    d = np.diff(w)
    np.testing.assert_allclose(d[:-1] / d[1:], 4.0, atol=0.1)
    sw = sw_channel_rossby_omega(p, k, 1, ROSSBY_W)
    qg = rossby_channel_omega(p, k, 1, ROSSBY_W)
    assert abs(sw - w[-1]) < 1e-5 * abs(sw)
    assert abs(qg - sw) < 1e-3 * abs(sw)
    # The next Rossby mode is picked as such, not as n = 1.
    np.testing.assert_allclose(sw_channel_rossby_omega(p, k, 2, ROSSBY_W),
                               rossby_channel_omega(p, k, 2, ROSSBY_W), rtol=1e-2)


@pytest.mark.slow
def test_rossby_channel_frequency():
    """Gate item 3: n = 1 Rossby normal mode of a β-plane channel.

    W = 500 km, Lx = 2000 km, g′H = 100 (L_d = 100 km), f₀ = 1e-4,
    β = 2e-11, k = 2π/Lx; started from the QG mode ψ = ε sin(πy/W) cos(kx)
    (``rossby_qg_fields``); 3 QG periods (3 × 173 days) at Δt =
    max_stable_dt; nx = 32, 64, 128 with dy = dx (ny = 8, 16, 32). The
    frequency is the unwrapped phase drift of the k-component of h at
    mid-channel over the run (the odd-in-y n = 2 mode, excited by the β
    correction to the n = 1 structure, has a node there).

    Two references:

    - QG ``rossby_channel_omega`` (brief bar): ω_QG = −4.2071e-7 s⁻¹.
      Measured relative errors −4.81e-2, −1.15e-2, −2.44e-3: ≤ 0.03 at the
      finest grid and smaller at each refinement. Its floor, the distance
      between the QG formula and the continuous linear shallow-water
      channel mode, is 5.27e-4 here (βW/f₀ = 0.1, but the O(βW/f₀) term
      cancels in the y-symmetric channel), so it stays below the 3% bar;
      at nx = 256 the error against QG (−3.58e-4) is already below the
      floor and would not show the order.
    - The spec asks for 2nd order (§6.1.3), which only a reference without
      the floor can show: ``sw_channel_rossby_omega``, the normal-mode
      frequency of the continuous linear shallow-water channel equations
      with f = f₀ + β(y − W/2), by a 1-D eigen-solve in y (N = 400, 800,
      Richardson), ω_SW = −4.2093e-7 s⁻¹. Measured relative errors
      −4.86e-2, −1.20e-2, −2.97e-3 (orders 2.02, 2.02). Bar ≥ 1.8.

    Wall time 67 s with NumPy (13 368, 26 208, 52 128 steps; ≈ 0.7 ms per
    step at 128 × 32)."""
    pref = _params(nx=4, ny=4, Ly=ROSSBY_W, periodic_x=True)
    k = 2 * math.pi / LX
    qg = rossby_channel_omega(pref, k, 1, ROSSBY_W)
    sw = sw_channel_rossby_omega(pref, k, 1, ROSSBY_W)
    w = np.array([_rossby_measure(n) for n in (32, 64, 128)])
    err_qg = (w - qg) / qg
    err_sw = (w - sw) / sw
    assert abs(err_qg[-1]) <= 0.03, err_qg
    assert np.all(np.abs(err_qg[1:]) < np.abs(err_qg[:-1])), err_qg
    assert np.all(_orders(err_sw) >= 1.8), (err_sw, _orders(err_sw))


# ------------------------------------------------------------------ geostrophic balance


def test_geostrophic_balance_drift():
    """Gate item 5: a balanced bump stays put.

    Doubly periodic f-plane, L = 2000 km, g′H = 100, η = η₀ exp(cos(2πx/Lx)
    + cos(2πy/Ly)) minus its grid mean, u = −(g′/f₀)∂η/∂y and
    v = (g′/f₀)∂η/∂x from the analytic derivative at their own faces
    (``geostrophic_bump_fields``); 10 inertial periods 2π/f₀ at
    Δt ≤ max_stable_dt. The continuous balance misses the discrete
    (zero-frequency) geostrophic mode at O(Δx²); that part leaves as
    inertia–gravity waves, so ‖h − h₀‖₂/‖h₀ − H‖₂ is O(Δx²).
    Measured at nx = 16, 32, 64: 7.51e-3, 1.64e-3, 3.27e-4 (orders 2.20,
    2.32; 128 gives 7.80e-5, order 2.07). Bar ≥ 1.8. Wall time 0.4 s."""
    errs = []
    for n in (16, 32, 64):
        p = _f_plane(n)
        s0 = geostrophic_bump_fields(p)
        t_end = 10 * 2 * math.pi / p.f0
        nsteps = math.ceil(t_end / max_stable_dt(p))
        h = np.asarray(run(s0, p, t_end / nsteps, nsteps).state.h)
        errs.append(np.linalg.norm(h - s0.h) / np.linalg.norm(s0.h - p.H))
    assert np.all(_orders(errs) >= 1.8), (errs, _orders(errs))

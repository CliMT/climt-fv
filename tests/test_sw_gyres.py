"""Gyre diagnostics, Stommel (1948) and the Sverdrup interior (spec §5, §6.2;
validation gate items 6 and 8; Review Focus 3).

The reference ``gyre_reference`` (``tests/sw_reference.py``) solves the
linear steady vorticity equation

    A∇⁴ψ − r∇²ψ − β∂ψ/∂x = −k·∇×τ/(ρ₀H)

for ψ = F(x) sin(ky) exactly (exponentials plus a particular solution).
The slow tests run the linear model to steady state on JAX and compare the
transport streamfunction with H·ψ. Measured numbers are recorded in each
docstring (Apple M3 Pro, JAX CPU, x64).
"""

import math
import time

import numpy as np
import pytest

from climt_fv.shallow_water import (
    SWParams,
    SWState,
    analytic_widths,
    boundary_current_width,
    energy,
    geometry,
    max_stable_dt,
    potential_enstrophy,
    rest_state,
    resolution_warnings,
    run,
    sverdrup_transport,
    total_mass,
    transport_streamfunction,
)
from tests.sw_reference import gyre_profile, gyre_reference

L = 1.0e6
BETA = 2.0e-11


def _gyre_params(n=32, **kw):
    """Stommel test basin: L = 1000 km, δ_S = r/β = 125 km (4 cells at n = 32),
    g′H = 1250 m² s⁻² so the long Rossby wave βL_d² = 2.5 m s⁻¹ crosses the
    basin in 4e5 s ≈ 1/r."""
    base = dict(Lx=L, Ly=L, nx=n, ny=n, beta=BETA, gprime=2.5, H=500.0, r=2.5e-6, A=0.0,
                wind="single", nonlinear=False)
    base.update(kw)
    return SWParams(**base)


# ------------------------------------------------------------------ reference


def _fd_weights(order, offsets):
    """Finite-difference weights for the ``order``-th derivative on integer
    ``offsets`` (unit spacing), from the Taylor (Vandermonde) system."""
    offsets = np.asarray(offsets, dtype=float)
    V = np.vander(offsets, increasing=True).T
    b = np.zeros(offsets.size)
    b[order] = math.factorial(order)
    return np.linalg.solve(V, b)


def _fd(F, h, order, half=4):
    """Central (2·half)-th-order-accurate ``order``-th derivative of samples
    ``F`` (spacing h) at the interior points half … len − half − 1."""
    offs = np.arange(-half, half + 1)
    w = _fd_weights(order, offs)
    n = F.size
    out = sum(wk * F[half + o: n - half + o] for wk, o in zip(w, offs))
    return out / h**order


@pytest.mark.parametrize("case", ["stommel", "munk-free-slip", "both"])
def test_reference_satisfies_ode(case):
    """F(x) satisfies A(F'''' − 2k²F'' + k⁴F) − r(F'' − k²F) − βF' = τ₀k/(ρ₀H)
    and its boundary conditions.

    Residual by 11-point central differences (10th order for F', F'';
    8th order for F) on every 16th of 4000
    points (Δ = 4 km ≈ δ_M/12), relative to the largest term of the
    operator: on the full 250 m spacing the fourth difference loses
    ε(δ/Δ)⁴ ≈ 1e-5 to round-off. Measured residual: Stommel 1.7e-12,
    free-slip Munk 2.8e-10, both 5.1e-10 (bar 1e-8); |F| on the walls
    ≤ 7.8e-15·max|F|, |F''| ≤ 1.4e-14·max|F''|."""
    kw = {"stommel": dict(r=2.5e-6, A=0.0),
          "munk-free-slip": dict(r=0.0, A=2500.0),        # δ_M = (A/β)^{1/3} = 50 km
          "both": dict(r=1.0e-6, A=2500.0)}[case]
    p = _gyre_params(**kw, walls="free-slip")
    k = math.pi / p.Ly
    c = p.tau0 * k / (p.rho0 * p.H)
    x = np.linspace(0.0, p.Lx, 4000)
    F = gyre_profile(p, x, "free-slip")
    stride, half = 16, 5
    Fs, h = F[::stride], (x[1] - x[0]) * stride
    d1, d2 = _fd(Fs, h, 1, half), _fd(Fs, h, 2, half)
    d4 = _fd(Fs, h, 4, half) if p.A > 0 else 0.0 * d1
    Fi = Fs[half:-half]
    terms = [p.A * d4, -2 * p.A * k**2 * d2, p.A * k**4 * Fi, -p.r * d2, p.r * k**2 * Fi,
             -p.beta * d1]
    resid = sum(terms) - c
    scale = max(float(np.max(np.abs(t))) for t in terms)
    rel = float(np.max(np.abs(resid))) / scale
    assert rel < 1e-8, rel
    Fmax = float(np.max(np.abs(F)))
    assert abs(F[0]) < 1e-12 * Fmax and abs(F[-1]) < 1e-12 * Fmax
    if p.A > 0:
        F2 = gyre_profile(p, np.array([0.0, p.Lx]), "free-slip", deriv=2)
        F2max = float(np.max(np.abs(gyre_profile(p, x, "free-slip", deriv=2))))
        assert np.all(np.abs(F2) < 1e-12 * F2max), F2 / F2max


def test_reference_profile_derivatives():
    """``gyre_profile(..., deriv=n)`` is the n-th derivative of F (8th-order
    differences of the analytic F, n = 1, 2; of F'' for n = 3, 4).
    Measured: 3.6e-13, 4.8e-10, 6.3e-14, 2.7e-11 (bar 1e-8)."""
    p = _gyre_params(r=1.0e-6, A=2500.0, walls="free-slip")
    x = np.linspace(0.0, p.Lx, 4000)
    h = x[1] - x[0]
    prof = [gyre_profile(p, x, "free-slip", deriv=n) for n in range(5)]
    for n, (base, d) in enumerate([(0, 1), (0, 2), (2, 1), (2, 2)], start=1):
        fd = _fd(prof[base], h, d)
        exact = prof[base + d][4:-4]
        rel = float(np.max(np.abs(fd - exact)) / np.max(np.abs(exact)))
        assert rel < 1e-8, (n, rel)


def test_reference_shape_and_sign():
    """ψ = F(x) sin(πy/L_y): zero on all four walls, positive inside (an
    anticyclonic subtropical gyre for τ_x = −τ₀ cos(πy/L_y)), maximum west of
    mid-basin; no-slip with A > 0 is not separable (Task 6) and raises."""
    p = _gyre_params()
    x = np.linspace(0, p.Lx, 101)
    y = np.linspace(0, p.Ly, 81)
    psi = gyre_reference(p, x, y, p.walls)
    assert psi.shape == (81, 101)
    edge = np.concatenate([psi[0], psi[-1], psi[:, 0], psi[:, -1]])
    assert np.max(np.abs(edge)) < 1e-12 * np.max(psi)
    assert np.all(psi[1:-1, 1:-1] > 0)
    assert x[np.argmax(psi[40])] < 0.5 * p.Lx
    with pytest.raises(NotImplementedError):
        gyre_reference(_gyre_params(A=2500.0), x, y, "no-slip")


def _interior_transport_ratio(p, x0):
    """∫_{x0}^{Lx} v dx·H at y = L_y/2 from the reference, over the Sverdrup
    value for the same interval, sverdrup_transport(p)·(L_x − x0)/L_x.
    The integral is exact: H(ψ(L_x) − ψ(x0)) = −Hψ(x0)."""
    T = -p.H * float(gyre_reference(p, np.array([x0]), np.array([p.Ly / 2]), p.walls)[0, 0])
    return T / (sverdrup_transport(p) * (p.Lx - x0) / p.Lx)


def _p_factor(a):
    return -math.expm1(-a) / a


def test_reference_tends_to_sverdrup():
    """As friction falls, the reference's interior transport tends to the
    Sverdrup transport (gate item 8 as a limit; controller ruling 1(ii)).

    Stommel interior (x east of the boundary layer, sin(ky) = 1):
    F = F_p[1 − e^{−m₂(L_x − x)} − (1 − e^{−m₂L_x}) e^{m₁x}], F_p = c/(rk²),
    m₂ ≈ rk²/β, m₁ ≈ −β/r. With S = sverdrup_transport(p) = −HcL_x/β and
    D = L_x − x0, the transport east of x0 over S·D/L_x is

        R = P(a) − (L_x/D)·P(a_L)·e^{−x0/δ_S},   P(a) = (1 − e^{−a})/a,

    a = rk²D/β = δ_S k²D, a_L = δ_S k²L_x: the friction factor P(a) of the
    ruling, minus the tail of the western boundary current east of x0. At
    x0 = 3δ_S the tail is ≈ e^{−3} ≈ 5 % of the Sverdrup transport for every
    r, so the limit at that x0 is ≈ 1 − e^{−3}, not 1; at a fixed x0 = L_x/2
    the tail vanishes exponentially as r → 0 and R → 1. The remaining
    difference is O((kδ_S)²): the exact interior root is
    m₂ = (rk²/β)(1 − (kδ_S)² + …), so R − P(a) → −(kδ_S)² as a → 0.

    Measured (L = 1000 km; R, prediction, (R − pred)/(kδ_S)²):
      δ_S = 125 km:  x0 = 3δ_S  0.6107  0.6513  −0.26;  x0 = L/2  0.6680  0.7253  −0.37
      δ_S = 40 km:              0.7899  0.7980  −0.52;            0.8949  0.9075  −0.80
      δ_S = 12.5 km:            0.8932  0.8942  −0.70;            0.9683  0.9698  −0.94
      δ_S = 4 km:               0.9312  0.9313  −0.77;            0.9900  0.9902  −0.98
      δ_S = 1.25 km:            0.9442  0.9442  −0.79;            0.9969  0.9969  −0.99
    The ruling's P(a) alone misses R at x0 = 3δ_S by −0.0497 at small δ_S
    (the tail, (L_x/D)e^{−3} = 0.0498). Bars: |R − pred| ≤ 1.02(kδ_S)²;
    |R − 1| at x0 = L/2 decreasing, 3.1e-3 at δ_S = 1.25 km (bar 4e-3)."""
    rows = []
    for delta in (125e3, 40e3, 12.5e3, 4e3, 1.25e3):
        p = _gyre_params(r=delta * BETA)
        k = math.pi / p.Ly
        for x0 in (3 * delta, p.Lx / 2):
            D = p.Lx - x0
            R = _interior_transport_ratio(p, x0)
            pred = _p_factor(delta * k**2 * D) - (p.Lx / D) * _p_factor(
                delta * k**2 * p.Lx) * math.exp(-x0 / delta)
            rows.append((delta, x0, R, pred))
    for delta, x0, R, pred in rows:
        k_delta2 = (delta * math.pi / L) ** 2
        assert abs(R - pred) < 1.02 * k_delta2, (delta, x0, R, pred)
    half = [R for d, x0, R, _ in rows if x0 == L / 2]
    assert np.all(np.diff(np.abs(np.array(half) - 1.0)) < 0), half
    assert abs(half[-1] - 1.0) < 4e-3, half


# ------------------------------------------------------------------ diagnostics


def test_widths_undefined_without_beta():
    """Review Focus 3: β = 0, r = 0 or A = 0 give infinite widths and a
    warning (r = A = 0: no friction, no steady state), never a
    ZeroDivisionError."""
    p = SWParams(beta=0.0)
    w = analytic_widths(p, U=1.0)
    assert w == {"stommel": math.inf, "munk": math.inf, "inertial": math.inf}
    assert sverdrup_transport(p) == math.inf
    msgs = resolution_warnings(p, U=1.0)
    assert len(msgs) == 1 and "β" in msgs[0]
    p0 = SWParams(r=0.0, A=0.0)
    w0 = analytic_widths(p0, U=0.0)
    assert w0 == {"stommel": math.inf, "munk": math.inf, "inertial": math.inf}
    for msgs0 in (resolution_warnings(p0, U=0.0), resolution_warnings(p0)):
        assert len(msgs0) == 1 and "no friction" in msgs0[0], msgs0
        assert not any("Stommel" in m or "Munk" in m for m in msgs0)
    assert len(resolution_warnings(SWParams(r=0.0, A=0.0, beta=0.0))) == 2
    assert analytic_widths(SWParams())["inertial"] is None


def test_analytic_widths_values():
    p = SWParams()
    w = analytic_widths(p, U=0.5)
    assert w["stommel"] == pytest.approx(1.0e5, rel=1e-14)
    assert w["munk"] == pytest.approx(1.0e5, rel=1e-12)
    assert w["inertial"] == pytest.approx(math.sqrt(0.5 / 2e-11), rel=1e-14)


def test_resolution_warnings():
    """Defaults (δ_S = δ_M = 100 km on 20 km cells) are resolved;
    r = 2e-7 (δ_S = 10 km < 3·20 km) gives one Stommel message; a slow
    inertial current (U = 0.01 m s⁻¹, δ_I ≈ 22 km) gives an inertial one."""
    assert resolution_warnings(SWParams()) == []
    msgs = resolution_warnings(SWParams(r=2e-7))
    assert len(msgs) == 1 and "Stommel" in msgs[0]
    msgs = resolution_warnings(SWParams(), U=0.01)
    assert len(msgs) == 1 and "inertial" in msgs[0]
    msgs = resolution_warnings(SWParams(A=100.0))
    assert len(msgs) == 1 and "Munk" in msgs[0]


def test_sverdrup_transport_value():
    """L_x·(k·∇×τ)/(ρ₀β) at y = L_y/2 with ∇×τ = −τ₀π/L_y: southward."""
    p = SWParams()
    expect = -p.Lx * p.tau0 * math.pi / p.Ly / (p.rho0 * p.beta)
    assert sverdrup_transport(p) == pytest.approx(expect, rel=1e-14)
    assert sverdrup_transport(p) < 0
    assert abs(sverdrup_transport(SWParams(wind="double"))) < 1e-9 * abs(expect)
    assert sverdrup_transport(SWParams(wind="none")) == 0.0


def test_boundary_current_width_exponential():
    """V ∝ e^{−x/δ} at cell centres gives δ to O(Δx²); the sign of the
    current does not matter. Measured relative errors at n = 50, 100, 200
    (δ/Δx = 2.5, 5, 10): 2.34e-2, 5.01e-3, 1.08e-3, orders 2.23, 2.22
    (bar 1.5e-3 at n = 200, orders ≥ 1.8)."""
    errs = []
    for n in (50, 100, 200):
        p = SWParams(nx=n, ny=n)
        g = geometry(p)
        delta = 1.0e5
        prof = np.exp(-g.x_c / delta)
        V = np.tile(prof, (g.y_f.size, 1))
        errs.append(abs(boundary_current_width(V, p) / delta - 1.0))
        assert boundary_current_width(-V, p) == pytest.approx(boundary_current_width(V, p))
    assert errs[-1] < 1.5e-3, errs
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 1.8), (errs, orders)


def test_boundary_current_width_stops_at_zero_crossing():
    """Only the part west of the first zero crossing east of the maximum
    counts: a profile e^{−x/δ} − ε, crossing at x₀ = δ ln(1/ε), gives
    (δ(1 − ε) − εx₀)/(1 − ε) to O(Δx²). Measured 2.8e-4 at δ/Δx = 20
    (bar 5e-4)."""
    p = SWParams(nx=400, ny=10)
    g = geometry(p)
    delta, eps = 1.0e5, 0.05
    V = np.tile(np.exp(-g.x_c / delta) - eps, (g.y_f.size, 1))
    x0 = delta * math.log(1 / eps)
    expect = (delta * (1 - eps) - eps * x0) / (1 - eps)
    assert boundary_current_width(V, p) == pytest.approx(expect, rel=5e-4)


def _random_state(p, seed=0):
    rng = np.random.default_rng(seed)
    g = geometry(p)
    u = 0.1 * rng.standard_normal((p.ny, g.x_f.size))
    v = 0.1 * rng.standard_normal((g.y_f.size, p.nx))
    h = p.H * (1.0 + 0.1 * rng.standard_normal((p.ny, p.nx)))
    u = np.where(g.wall_u[None, :], 0.0, u)
    v = np.where(g.wall_v[:, None], 0.0, v)
    return SWState(u, v, h)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_energy_enstrophy_mass(nonlinear):
    """Sums agree with explicit loops over faces, corners and cells; in
    linear mode h_u = h_v = h_q = H. Energy equals the Sadourny form
    Σ_centres h·½(avg_x u² + avg_y v²) + ½g′h² (u = 0 on the walls)."""
    # Non-square cells (Review Focus 5): Δx = 100 km, Δy = 80 km, so the
    # vorticity and enstrophy fail if Δx and Δy are swapped. (Mass and
    # energy use only the product ΔxΔy, which a swap cannot change.)
    p = SWParams(nx=7, ny=5, Lx=7e5, Ly=4e5, nonlinear=nonlinear, walls="free-slip")
    g = geometry(p)
    assert g.dx != g.dy
    s = _random_state(p)
    u, v, h = s
    da = g.dx * g.dy
    assert total_mass(s, p) == pytest.approx(h.sum() * da, rel=1e-14)
    if nonlinear:
        hu = np.concatenate([h[:, :1], 0.5 * (h[:, 1:] + h[:, :-1]), h[:, -1:]], axis=1)
        hv = np.concatenate([h[:1], 0.5 * (h[1:] + h[:-1]), h[-1:]], axis=0)
        ke_c = h * 0.5 * (0.5 * (u[:, 1:] ** 2 + u[:, :-1] ** 2)
                          + 0.5 * (v[1:] ** 2 + v[:-1] ** 2))
        assert energy(s, p) == pytest.approx(
            (ke_c + 0.5 * p.gprime * h**2).sum() * da, rel=1e-13)
    else:
        hu, hv = p.H, p.H
    E = (0.5 * hu * u**2).sum() + (0.5 * hv * v**2).sum() + (0.5 * p.gprime * h**2).sum()
    assert energy(s, p) == pytest.approx(E * da, rel=1e-14)
    # corner vorticity, free-slip: zero on wall corners
    zeta = np.zeros((p.ny + 1, p.nx + 1))
    zeta[1:-1, 1:-1] = ((v[1:-1, 1:] - v[1:-1, :-1]) / g.dx - (u[1:, 1:-1] - u[:-1, 1:-1]) / g.dy)
    hq = np.full_like(zeta, p.H)
    if nonlinear:
        hpad = np.pad(h, 1, constant_values=np.nan)
        quad = np.stack([hpad[:-1, :-1], hpad[:-1, 1:], hpad[1:, :-1], hpad[1:, 1:]])
        hq = np.nanmean(quad, axis=0)
    q = (g.f_q + zeta) / hq
    assert potential_enstrophy(s, p) == pytest.approx((0.5 * hq * q**2).sum() * da, rel=1e-13)


def test_diagnostics_accept_jax_arrays():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy
    p = SWParams(nx=8, ny=6, nonlinear=True)
    s = _random_state(p)
    sj = SWState(*(jnp.asarray(x) for x in s))
    for fn in (energy, potential_enstrophy, total_mass):
        a, b = fn(s, p), fn(sj, p)
        assert isinstance(b, float) and b == pytest.approx(a, rel=1e-13)
    psi = transport_streamfunction(jnp.asarray(s.u) * p.H, p)
    assert isinstance(psi, np.ndarray)


def test_streamfunction_closes():
    """ψ[j + 1] = ψ[j] − U[j]·Δy from ψ = 0 on the south wall, so ψ on the
    north wall is Σ_j −U·Δy; for a discretely non-divergent flow built from a
    corner streamfunction ψ₀ (zero on the walls) the diagnostic returns ψ₀
    and |ψ_N| is round-off."""
    p = SWParams(nx=9, ny=6, Lx=9e5, Ly=4e5)  # Δx = 100 km ≠ Δy ≈ 66.7 km
    g = geometry(p)
    assert g.dx != g.dy
    rng = np.random.default_rng(1)
    U = rng.standard_normal((p.ny, p.nx + 1))
    psi = transport_streamfunction(U, p)
    assert psi.shape == (p.ny + 1, p.nx + 1)
    assert np.all(psi[0] == 0)
    np.testing.assert_allclose(psi[-1], -(U * g.dy).sum(axis=0), rtol=1e-13)
    psi0 = np.zeros((p.ny + 1, p.nx + 1))
    psi0[1:-1, 1:-1] = rng.standard_normal((p.ny - 1, p.nx - 1))
    U0 = -(psi0[1:] - psi0[:-1]) / g.dy
    out = transport_streamfunction(U0, p)
    np.testing.assert_allclose(out, psi0, atol=1e-13 * np.abs(psi0).max())
    assert np.abs(out[-1]).max() < 1e-13 * np.abs(out).max()


# ------------------------------------------------------------------ Stommel


_RUNS = {}


def _stommel_run(n, tol=1e-5):
    """Linear Stommel run from rest on JAX at max_stable_dt, continued in
    blocks of ⌈1/(rΔt)⌉ steps until ‖Δψ‖₂/‖ψ‖₂ over one block < ``tol``.
    Cached per (n, tol) (the Sverdrup test reuses the n = 128 run)."""
    if (n, tol) in _RUNS:
        return _RUNS[(n, tol)]
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy

    p = _gyre_params(n)
    dt = max_stable_dt(p)
    block = math.ceil(1.0 / (p.r * dt))
    state = rest_state(p, jnp)
    psi_old, change, blocks = None, math.inf, 0
    t0 = time.perf_counter()
    while change >= tol:
        res = run(state, p, dt, block, check_every=block)
        state, blocks = res.state, blocks + 1
        psi = transport_streamfunction(res.flux[0], p)
        if psi_old is not None:
            change = np.linalg.norm(psi - psi_old) / np.linalg.norm(psi)
        psi_old = psi
        assert blocks < 60, f"n = {n}: no steady state after {blocks}/r (change {change:.2e})"
    out = dict(p=p, res=res, psi=psi, blocks=blocks, dt=dt, steps=blocks * block,
               wall=time.perf_counter() - t0, change=change)
    _RUNS[(n, tol)] = out
    return out


def _psi_error(run_):
    p, psi = run_["p"], run_["psi"]
    g = geometry(p)
    ref = p.H * gyre_reference(p, g.x_f, g.y_f, p.walls)
    return float(np.linalg.norm(psi - ref) / np.linalg.norm(ref))


@pytest.mark.slow
@pytest.mark.jax
def test_stommel_converges():
    """Gate item 6: the linear model's steady ψ converges to Stommel's
    solution at 2nd order (δ_S = 125 km: 4, 8, 16 cells).

    ψ is ``transport_streamfunction`` of the last step's flux at the
    corners, against H·``gyre_reference`` there; error ‖ψ − ψ_ref‖₂/‖ψ_ref‖₂.
    Measured (JAX CPU, Apple M3 Pro): n = 32, 64, 128 give 2.646e-3,
    6.615e-4, 1.645e-4, orders 2.00, 2.01 (bar ≥ 1.8). Each run reached a
    block change < 1e-5 after 18 blocks of 1/r (7.1e-6, 7.3e-6, 7.2e-6):
    14 796, 29 574, 59 130 steps at Δt = 487, 244, 122 s, wall 3.1, 14.1,
    31.9 s (0.21, 0.48, 0.54 ms per step); ≈ 50 s for the test.
    Steadiness margin: the transient left at the stop, ≈ the block change
    over 1 − e^{−1} (≈ 1–1.5e-5), is ~10 % of the n = 128 error, so n = 256
    (error ≈ 4e-5) would need a tighter stop than 1e-5."""
    errs = [_psi_error(_stommel_run(n)) for n in (32, 64, 128)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders >= 1.8), (errs, orders)


@pytest.mark.slow
@pytest.mark.jax
def test_streamfunction_closes_steady():
    """The steady run's ψ on the north wall is ~0 (zero net zonal transport
    across each meridian).

    ψ_N(x) = −Σ_j U·Δy is the net zonal transport across the meridian x,
    which is minus the rate of change of the volume east of it, so it falls
    only as the run becomes steady: max|ψ_N|/max|ψ| = 3.1e-6, 4.0e-6,
    3.9e-6 for the runs stopped at a block change < 1e-5 (n = 32, 64, 128),
    about half the change. The n = 32 run is therefore continued to a block
    change < 1e-7: 29 blocks, change 8.2e-8, wall 4.9 s, max|ψ_N|/max|ψ|
    = 1.6e-8 (the brief's bar 1e-6 tightened to 1e-7)."""
    r = _stommel_run(32, tol=1e-7)
    psi = r["psi"]
    assert np.abs(psi[-1]).max() < 1e-7 * np.abs(psi).max()


@pytest.mark.slow
@pytest.mark.jax
def test_sverdrup_interior():
    """Gate item 8 (controller ruling 1(i)): the model's interior meridional
    transport ∫V dx at mid-basin over x ∈ [3δ_S, L_x] matches the same
    integral of the reference, at n = 128 (x = 3δ_S is face 48).

    The reference integral is exact, −Hψ_ref(3δ_S, L_y/2). Measured:
    model −5.8505e6 m³ s⁻¹, reference −5.8495e6 (−5.85 Sv), relative
    difference 1.62e-4 (2.57e-3 and 6.43e-4 at n = 32, 64: 2nd order).
    The ruling's 2 % bar is tightened to 5e-4. The reference itself is
    0.611 of the Sverdrup value over the same interval, the friction and
    boundary-layer-tail factors of ``test_reference_tends_to_sverdrup``."""
    r = _stommel_run(128)
    p = r["p"]
    g = geometry(p)
    V = np.asarray(r["res"].flux[1])
    jmid = p.ny // 2
    assert g.y_f[jmid] == p.Ly / 2
    x0 = 3 * p.r / p.beta
    i0 = int(round(x0 / g.dx))
    assert g.x_f[i0] == pytest.approx(x0)
    T_model = float(V[jmid, i0:].sum() * g.dx)
    T_ref = -p.H * float(gyre_reference(p, np.array([x0]), np.array([p.Ly / 2]), p.walls)[0, 0])
    assert T_model < 0 and T_ref < 0
    assert abs(T_model / T_ref - 1) < 5e-4, (T_model, T_ref)

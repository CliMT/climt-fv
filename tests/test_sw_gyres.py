"""Gyre diagnostics, Stommel (1948), Munk (1950) and the Sverdrup interior
(spec §5, §6.2; validation gate items 6, 7 and 8; Review Focus 3).

The reference ``gyre_reference`` (``tests/sw_reference.py``) solves the
linear steady vorticity equation

    A∇⁴ψ − r∇²ψ − β∂ψ/∂x = −k·∇×τ/(ρ₀H)

for ψ = F(x) sin(ky) exactly (exponentials plus a particular solution);
with no-slip walls and A > 0 it is not separable, and
``munk_noslip_reference`` solves it by finite differences (scipy.sparse).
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
from tests.sw_reference import (
    gyre_profile,
    gyre_reference,
    munk_fd_solve,
    munk_noslip_reference,
)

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
    u, v, h = s.u, s.v, s.h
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


@pytest.mark.jax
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
    """Linear Stommel run (``_steady_run``) on the n × n Stommel basin."""
    return _steady_run(_gyre_params(n), tol)


def _steady_run(p, tol=1e-5):
    """Linear run from rest on JAX at max_stable_dt, continued in blocks of
    ⌈1/(rΔt)⌉ steps until ‖Δψ‖₂/‖ψ‖₂ over one block < ``tol``.
    Cached per (p, tol) (the Sverdrup and overshoot tests reuse the n = 128
    runs)."""
    if (p, tol) in _RUNS:
        return _RUNS[(p, tol)]
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = jax.numpy

    n = p.nx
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
    _RUNS[(p, tol)] = out
    return out


def _psi_error(run_):
    p, psi = run_["p"], run_["psi"]
    g = geometry(p)
    ref = p.H * gyre_reference(p, g.x_f, g.y_f, p.walls)
    return float(np.linalg.norm(psi - ref) / np.linalg.norm(ref))


@pytest.mark.gate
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


@pytest.mark.gate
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


# ------------------------------------------------------------------ Munk

DELTA_M = 125.0e3
N_REF = 512  # 4 × the finest model n


def _munk_params(n=32, walls="no-slip", **kw):
    """Munk test basin (gate item 7): the Stommel basin with A = β·δ_M³
    (δ_M = (A/β)^{1/3} = 125 km, A ≈ 3.9e4 m² s⁻¹: 4, 8, 16 cells at
    n = 32, 64, 128) and a small drag r = 0.2·β·δ_M = 5e-7 s⁻¹ (also in the
    references) so the spin-up ends in ~10/r."""
    return _gyre_params(n, A=BETA * DELTA_M**3, r=0.2 * BETA * DELTA_M, walls=walls, **kw)


def _rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_munk_reference_manufactured():
    """The finite-difference solve with the no-slip ghost closure
    (ψ_{−1} = ψ_1 across each wall) converges at 2nd order to a manufactured
    solution with ψ = ∂ψ/∂n = 0 on all walls,

        ψ_e = sin²(πx/L_x) sin²(πy/L_y),

    forced by A∇⁴ψ_e − r∇²ψ_e − β∂ψ_e/∂x evaluated analytically. The basin
    is non-square (L_x = 1000 km, L_y = 600 km, n × n cells, so Δx ≠ Δy and
    the β∂/∂x term is not symmetric in x and y): a transposed axis fails.
    Measured relative L2 errors at n = 32, 64, 128: 6.12e-3, 1.53e-3,
    3.82e-4, orders 2.00, 2.00 (max-norm orders 2.00, 2.00; bar ≥ 1.9)."""
    p = _munk_params(walls="no-slip", Ly=6.0e5)
    a, b = math.pi / p.Lx, math.pi / p.Ly
    errs = []
    for n in (32, 64, 128):
        x = np.linspace(0.0, p.Lx, n + 1)[1:-1]
        y = np.linspace(0.0, p.Ly, n + 1)[1:-1]
        s = [np.sin(a * x) ** 2, a * np.sin(2 * a * x), 2 * a**2 * np.cos(2 * a * x),
             None, -8 * a**4 * np.cos(2 * a * x)]
        t = [np.sin(b * y) ** 2, None, 2 * b**2 * np.cos(2 * b * y), None,
             -8 * b**4 * np.cos(2 * b * y)]

        def outer(i, j):
            return t[j][:, None] * s[i][None, :]

        lap = outer(2, 0) + outer(0, 2)
        bih = outer(4, 0) + 2 * outer(2, 2) + outer(0, 4)
        forcing = p.A * bih - p.r * lap - p.beta * outer(1, 0)
        psi = munk_fd_solve(p, n, "no-slip", forcing=forcing)
        assert psi.shape == (n + 1, n + 1)
        assert np.all(psi[0] == 0) and np.all(psi[-1] == 0)
        assert np.all(psi[:, 0] == 0) and np.all(psi[:, -1] == 0)
        errs.append(_rel_l2(psi[1:-1, 1:-1], outer(0, 0)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders >= 1.9), (errs, orders)


def test_munk_reference_free_slip_matches_analytic():
    """With the free-slip ghost (ψ_{−1} = −ψ_1, ∇²ψ = 0 on the walls) the
    same finite-difference solve converges at 2nd order to the separable
    free-slip solution ``gyre_reference`` (Munk basin, A and r both on).
    This checks the operator, the forcing and its sign against an exact
    solution; the no-slip reference differs only in the ghost's sign.
    Measured relative L2 errors at n = 64, 128, 256: 3.60e-4, 8.99e-5,
    2.25e-5, orders 2.00, 2.00 (bar ≥ 1.9); solves 0.03, 0.07, 0.5 s."""
    p = _munk_params(walls="free-slip")
    errs = []
    for n in (64, 128, 256):
        psi = munk_fd_solve(p, n, "free-slip")
        x = np.linspace(0.0, p.Lx, n + 1)
        y = np.linspace(0.0, p.Ly, n + 1)
        errs.append(_rel_l2(psi, gyre_reference(p, x, y, "free-slip")))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders >= 1.9), (errs, orders)


_REF_LADDER = {}


def _reference_ladder():
    """The no-slip reference at n_ref = 128, 256, 512, each on the n = 128
    model's corners (every n_ref/128-th reference node, so the bilinear
    interpolation is exact there). Cached for the module."""
    if not _REF_LADDER:
        p = _munk_params(128, "no-slip")
        t0 = time.perf_counter()
        for n_ref in (128, 256, 512):
            _REF_LADDER[n_ref] = munk_noslip_reference(p, n_ref)
        _REF_LADDER["wall"] = time.perf_counter() - t0
    return _REF_LADDER


def test_munk_reference_self_converges():
    """The no-slip reference converges at 2nd order with n_ref: on the
    n = 128 corners, d₁ = ‖ψ₁₂₈ − ψ₂₅₆‖₂ and d₂ = ‖ψ₂₅₆ − ψ₅₁₂‖₂ (relative
    to ‖ψ₅₁₂‖₂) give the order log₂(d₁/d₂). Measured: d₁ = 4.89e-4,
    d₂ = 1.22e-4, order 2.00 (bar ≥ 1.9); the three solves take 8 s
    (n_ref = 512: 261 121 unknowns, ≈ 7.5 s). Richardson estimate of the
    n_ref = 512 error, d₂/(2^order − 1) = 4.1e-5;
    ``test_munk_no_slip_converges`` checks it against the model's error at
    n = 128."""
    ref = _reference_ladder()
    d1 = float(np.linalg.norm(ref[128] - ref[256]) / np.linalg.norm(ref[512]))
    d2 = float(np.linalg.norm(ref[256] - ref[512]) / np.linalg.norm(ref[512]))
    order = math.log2(d1 / d2)
    assert order >= 1.9, (d1, d2, order)


def _munk_error(run_):
    """‖ψ − ψ_ref‖₂/‖ψ_ref‖₂ at the model's corners: free slip against
    H·``gyre_reference``, no slip against H·``munk_noslip_reference`` at
    n_ref = 512."""
    p, psi = run_["p"], run_["psi"]
    g = geometry(p)
    if p.walls == "free-slip":
        ref = gyre_reference(p, g.x_f, g.y_f, "free-slip")
    else:
        ref = munk_noslip_reference(p, N_REF)
    return _rel_l2(psi, p.H * ref)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_munk_free_slip_converges():
    """Gate item 7, free slip: the linear model's steady ψ converges to the
    separable free-slip Munk solution (with r = 0.2βδ_M) at 2nd order.

    ψ is ``transport_streamfunction`` of the last step's flux at the
    corners, against H·``gyre_reference``(walls="free-slip") there.
    Measured (JAX CPU, Apple M3 Pro): n = 32, 64, 128 give relative L2
    errors 4.116e-3, 1.027e-3, 2.570e-4, orders 2.00, 2.00 (bar ≥ 1.8;
    max-norm orders 2.00, 2.00). Each run stopped after 6 blocks of 1/r
    (block change 4.2e-6, 4.7e-6, 4.9e-6 < 1e-5): 24 654, 49 278, 98 544
    steps at Δt = 487, 244, 122 s, wall 6.8, 42.7, 87.1 s; 124 s for the
    test in the full suite. Steadiness margin: the transient left at the stop (≲ 1e-5) is
    ≲ 4 % of the n = 128 error."""
    errs = [_munk_error(_steady_run(_munk_params(n, "free-slip"))) for n in (32, 64, 128)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders >= 1.8), (errs, orders)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_munk_no_slip_converges():
    """Gate item 7, no slip: the linear model's steady ψ converges to the
    finite-difference no-slip reference (n_ref = 512) at 2nd order, and the
    reference's own error is below 1/16 of the model's at n = 128.

    Measured (JAX CPU, Apple M3 Pro): n = 32, 64, 128 give relative L2
    errors 1.137e-2, 2.827e-3, 6.774e-4 against the n_ref = 512 reference,
    orders 2.01, 2.06 (bar ≥ 1.8). The reference's error (Richardson
    estimate 4.07e-5, ``test_munk_reference_self_converges``) is 1/16.6 of
    the n = 128 error, so it inflates the last order slightly: against the
    Richardson-extrapolated reference ψ₅₁₂ + (ψ₅₁₂ − ψ₂₅₆)/3 the errors are
    1.141e-2, 2.867e-3, 7.178e-4, orders 1.99, 2.00 (not asserted). Each
    run stopped after 3 blocks of 1/r (block change 2.3e-6, 2.3e-6, 2.2e-6
    < 1e-5; the no-slip transient decays faster than 1/r): 12 327, 24 639,
    49 272 steps, wall 5.0, 30.5, 44.0 s; 71 s for the test in the full
    suite, with the reference solves. The 1/16 margin is thin (16.6): if a
    model change breaks it, compare against the Richardson-extrapolated
    reference (error O(Δ⁴)) instead of loosening the bar."""
    errs = [_munk_error(_steady_run(_munk_params(n, "no-slip"))) for n in (32, 64, 128)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders >= 1.8), (errs, orders)
    ref = _reference_ladder()
    d1 = float(np.linalg.norm(ref[128] - ref[256]) / np.linalg.norm(ref[512]))
    d2 = float(np.linalg.norm(ref[256] - ref[512]) / np.linalg.norm(ref[512]))
    ref_err = d2 / (d1 / d2 - 1.0)
    assert ref_err < errs[-1] / 16, (ref_err, errs)


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_munk_overshoot():
    """Boundary-current structure of the n = 128 no-slip run (δ_M = 125 km):
    ``boundary_current_width`` matches the same diagnostic on the
    reference's V = H∂ψ/∂x (differences of the reference at the model's
    corners) within 15 %, and the whole mid-row V matches the reference's.

    Measured: V peaks at x = 129 km (24.36 m² s⁻¹), first zero crossing
    386.3 km (reference 386.3 km); width 235.44 km against the reference's
    235.39 km (relative difference 1.9e-4; 4.5e-3, 9.0e-4 at n = 32, 64).
    The mid-row V agrees with the reference's to 1.9e-3 of max|V| (2.8e-2,
    7.6e-3 at n = 32, 64; bar 5e-3).

    This run does not test the counter-current: at δ_M/L_x = 1/8 the
    no-slip layers fill the basin and the mid-row V never falls below the
    Sverdrup value (minimum −13.0 against −15.3 m² s⁻¹); a sign change of
    V east of the current happens in every closed gyre (interior flow is
    southward). ``test_munk_counter_current`` tests the overshoot at
    δ_M = 40 km."""
    r = _steady_run(_munk_params(128, "no-slip"))
    p = r["p"]
    g = geometry(p)
    jmid = p.ny // 2
    assert g.y_f[jmid] == p.Ly / 2
    V = np.asarray(r["res"].flux[1])
    psi_ref = p.H * munk_noslip_reference(p, N_REF)
    V_ref = (psi_ref[:, 1:] - psi_ref[:, :-1]) / g.dx
    w, w_ref = boundary_current_width(V, p), boundary_current_width(V_ref, p)
    assert abs(w / w_ref - 1.0) < 0.15, (w, w_ref)
    diff = np.abs(V[jmid] - V_ref[jmid]).max() / np.abs(V_ref[jmid]).max()
    assert diff < 5e-3, diff


@pytest.mark.gate
@pytest.mark.slow
@pytest.mark.jax
def test_munk_counter_current():
    """Spec §6.2.7, the Munk overshoot: with no-slip walls and a thinner
    layer, δ_M = 40 km (A = β·δ_M³ = 1280 m² s⁻¹, r = 0.2·β·δ_M = 1.6e-7
    s⁻¹, L = 1000 km, n = 128: 5.1 cells per δ_M), V at mid-basin east of
    the western boundary current falls below the interior Sverdrup value
    V_S = k·∇×τ/(ρ₀β) = ``sverdrup_transport``/L_x = −15.32 m² s⁻¹ (more
    southward: the counter-current of the boundary layer adds to the
    interior flow), in the model and in ``munk_noslip_reference``
    (n_ref = 512), and the two minima agree.

    Measured (JAX CPU, Apple M3 Pro): run to steady state (block change
    < 1e-5, 7 blocks, 271 s) the model minimum agrees with the reference
    minimum to 2.5e-4 relative. Model V_max 162.13 m² s⁻¹ at x = 50.8 km;
    minimum east of it −35.623 m² s⁻¹ (2.32·V_S) at x = 207.0 km = 5.18δ_M;
    reference −35.623 m² s⁻¹ at the same x (n_ref = 256: −35.622). East of
    the minimum V returns to the interior value (−15.09, −14.96 at x = 500,
    700 km). The test itself stops earlier: spin-up in 1/r = 6.25e6 s
    blocks of 51 323 steps at Δt = 122 s, block changes 4.7e-2, 9.5e-3,
    1.7e-3, so it stops after 4 blocks (tol 2e-3; the minimum is converged
    well before ψ is), 205 292 steps, 122 s in the test (167 s standalone).
    The relative difference of the minima after blocks 1–6 is 4.2e-2,
    1.5e-2, 1.0e-3, 3.1e-6, 1.6e-4, 2.3e-4: the 3.1e-6 at the stop is the
    difference passing near zero on its way to the converged 2.5e-4, not a
    closer agreement. Bar on the minima 2e-3, set from these values.

    Where the minimum sits: for r = 0 the no-slip boundary layer
    ψ ∝ 1 − e^{−x/2δ_M}(cos(√3x/2δ_M) + sin(√3x/2δ_M)/√3) has
    V ∝ e^{−x/2δ_M} sin(√3x/2δ_M), with extrema where tan(√3x/2δ_M) = √3:
    the maximum at x = 2πδ_M/(3√3) ≈ 1.21δ_M and the southward minimum at
    x = 8πδ_M/(3√3) ≈ 4.84δ_M. With r = 0.2βδ_M, ψ ∝ e^{sx/δ_M} needs
    s³ − 0.2s − 1 = 0, whose decaying roots s ≈ −0.533 ± 0.808i give
    V ∝ e^{−0.533x/δ_M} sin(0.808x/δ_M) and move the minimum to
    x ≈ 5.11δ_M; measured 5.18δ_M."""
    d = 40.0e3
    p = _gyre_params(128, A=BETA * d**3, r=0.2 * BETA * d, walls="no-slip")
    r = _steady_run(p, tol=2e-3)
    g = geometry(p)
    jmid = p.ny // 2
    assert g.y_f[jmid] == p.Ly / 2
    V_S = sverdrup_transport(p) / p.Lx
    assert V_S < 0
    psi_ref = p.H * munk_noslip_reference(p, N_REF)
    V_ref = (psi_ref[:, 1:] - psi_ref[:, :-1]) / g.dx
    minima = []
    for row in (np.asarray(r["res"].flux[1])[jmid], V_ref[jmid]):
        imax = int(np.argmax(row))
        assert row[imax] > 0 and g.x_c[imax] < 2 * d
        imin = imax + int(np.argmin(row[imax:]))
        assert row[imin] < V_S, (row[imin], V_S)
        assert 4 * d < g.x_c[imin] < 6.5 * d, g.x_c[imin] / d
        minima.append((imin, row[imin]))
    (i_m, v_m), (i_r, v_r) = minima
    assert abs(i_m - i_r) <= 1
    assert abs(v_m / v_r - 1.0) < 2e-3, (v_m, v_r)

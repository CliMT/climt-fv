"""Nonlinear terms: manufactured solution with walls, mass and energy
conservation (spec §6.3, validation gate item 9 and the mass and energy parts
of item 10; Review Focus 5: a non-square basin, L_x ≠ L_y and nx ≠ ny).

The manufactured solution (method of manufactured solutions, MMS) prescribes
smooth (u, v, h) that satisfy the wall conditions and adds the forcing
F = ∂(u, v, h)/∂t − RHS(u, v, h), with RHS the continuous right-hand side of
spec §3 for the switch setting the model solves:

    nonlinear:  ∂u/∂t = (f + ζ)v − ∂B/∂x + τ_x/(ρ₀h) − ru + A∇²u
                ∂v/∂t = −(f + ζ)u − ∂B/∂y − rv + A∇²v
                ∂h/∂t = −∂(hu)/∂x − ∂(hv)/∂y,      B = g′h + ½(u² + v²)
    linear:     ζ dropped from (f + ζ), B = g′h, and H in place of h in the
                mass flux and in τ_x/(ρ₀h).

So the exact fields solve the forced continuous equations, and the model's
error against them measures its truncation error. The forcing is built with
SymPy and evaluated at u-faces, v-faces and centres at each RK stage time.
Measured numbers are recorded in each docstring (NumPy, Apple M3 Pro).
"""

import dataclasses
import math

import numpy as np
import pytest
import sympy as sp

from climt_fv.shallow_water import (
    SWParams,
    SWState,
    energy,
    geometry,
    max_stable_dt,
    run,
    total_mass,
)

LX, LY = 1.5e6, 1.0e6  # non-square basin
DAY = 86400.0
OMEGA = 2 * math.pi / (10 * DAY)
U0 = V0 = 0.5  # m s⁻¹


def _orders(errs):
    errs = np.abs(np.asarray(errs, dtype=float))
    return np.log2(errs[:-1] / errs[1:])


# ------------------------------------------------------------------ manufactured fields


def _symbolic_fields(walls, p, x, y, t):
    """SymPy (u, v, h) of the manufactured solution for ``walls``.

    s(t) = 1 + ½ sin(ωt). No-slip: u = U₀ s sin²(πx/L_x) sin(2πy/L_y),
    v = V₀ s sin(2πx/L_x) sin²(πy/L_y) (both velocity components vanish on
    every wall). Free-slip: u = U₀ s sin(πx/L_x) cos(πy/L_y),
    v = V₀ s cos(πx/L_x) sin(πy/L_y) (normal velocity and
    ζ = (U₀/L_y − V₀/L_x)·π s sin(πx/L_x) sin(πy/L_y) vanish on every wall).
    h = H + η₀ cos(πx/L_x) cos(πy/L_y) s, η₀ = 0.1·H."""
    s = 1 + sp.sin(OMEGA * t) / 2
    ax, ay = sp.pi * x / p.Lx, sp.pi * y / p.Ly
    if walls == "no-slip":
        u = U0 * s * sp.sin(ax) ** 2 * sp.sin(2 * ay)
        v = V0 * s * sp.sin(2 * ax) * sp.sin(ay) ** 2
    else:
        u = U0 * s * sp.sin(ax) * sp.cos(ay)
        v = V0 * s * sp.cos(ax) * sp.sin(ay)
    h = p.H + 0.1 * p.H * sp.cos(ax) * sp.cos(ay) * s
    return u, v, h


def _continuous_rhs(u, v, h, p, x, y):
    """Continuous right-hand side of spec §3 for ``p.nonlinear`` (see module doc)."""
    f = p.f0 + p.beta * (y - p.Ly / 2)
    k = {"single": 1, "double": 2, "none": 0}[p.wind]
    tau_x = -p.tau0 * sp.cos(k * sp.pi * y / p.Ly) if k else sp.Integer(0)
    if p.nonlinear:
        absvort = f + sp.diff(v, x) - sp.diff(u, y)
        B = p.gprime * h + (u**2 + v**2) / 2
        hm = h
    else:
        absvort = f
        B = p.gprime * h
        hm = p.H

    def lap(a):
        return sp.diff(a, x, 2) + sp.diff(a, y, 2)

    ru = absvort * v - sp.diff(B, x) + tau_x / (p.rho0 * hm) - p.r * u + p.A * lap(u)
    rv = -absvort * u - sp.diff(B, y) - p.r * v + p.A * lap(v)
    rh = -sp.diff(hm * u, x) - sp.diff(hm * v, y)
    return ru, rv, rh


def manufactured(p):
    """(exact(t) -> SWState, forcing(t) -> SWState) for ``p``.

    Both sample u at the u-faces (x_f, y_c), v at the v-faces (x_c, y_f) and
    h at the centres (x_c, y_c) of ``geometry(p)``; the forcing is
    ∂(u, v, h)/∂t − ``_continuous_rhs``, lambdified to NumPy."""
    x, y, t = sp.symbols("x y t", real=True)
    fields = _symbolic_fields(p.walls, p, x, y, t)
    rhs = _continuous_rhs(*fields, p, x, y)
    forc = [sp.diff(a, t) - r for a, r in zip(fields, rhs)]
    g = geometry(p)
    pts = [(g.x_f[None, :], g.y_c[:, None]),
           (g.x_c[None, :], g.y_f[:, None]),
           (g.x_c[None, :], g.y_c[:, None])]
    shapes = [(p.ny, g.x_f.size), (g.y_f.size, p.nx), (p.ny, p.nx)]

    def sampler(exprs):
        fns = [sp.lambdify((x, y, t), e, "numpy") for e in exprs]

        def sample(tt):
            return SWState(*(np.broadcast_to(np.asarray(fn(X, Y, tt), dtype=float), shape).copy()
                             for fn, (X, Y), shape in zip(fns, pts, shapes)))
        return sample

    return sampler(fields), sampler(forc)


def _mms_params(n, nonlinear, walls, pv_scheme, square_cells=True):
    """Non-square β-plane basin, ny = n and nx = 3n/2 (Δx = Δy) or, with
    ``square_cells=False``, nx = n (Δx = 1.5·Δy); default r, A, f₀, β, g′,
    H, ρ₀, τ₀ and the single-gyre wind."""
    nx = 3 * n // 2 if square_cells else n
    return SWParams(Lx=LX, Ly=LY, nx=nx, ny=n, nonlinear=nonlinear, walls=walls,
                    pv_scheme=pv_scheme)


def _mms_errors(nonlinear, walls, pv_scheme, ns=(16, 32, 64), T=2 * DAY, square_cells=True):
    """Max-norm and RMS errors of (u, v, h) at T for each n in ``ns``.

    Δt = T/N₀·2⁻ᵐ with N₀ = ⌈T/(0.5·max_stable_dt)⌉ at ns[0], so Δt ∝ Δx and
    each run ends exactly at T. Returns (max errors, rms errors), each of
    shape (len(ns), 3)."""
    p0 = _mms_params(ns[0], nonlinear, walls, pv_scheme, square_cells)
    n0 = math.ceil(T / (0.5 * max_stable_dt(p0)))
    emax, erms = [], []
    for m, n in enumerate(ns):
        p = _mms_params(n, nonlinear, walls, pv_scheme, square_cells)
        exact, forcing = manufactured(p)
        nsteps = n0 * 2**m
        out = run(exact(0.0), p, T / nsteps, nsteps, forcing=forcing).state
        ref = exact(T)
        diffs = [np.asarray(a) - b for a, b in zip(out[:3], ref[:3])]
        emax.append([np.max(np.abs(d)) for d in diffs])
        erms.append([np.sqrt(np.mean(d**2)) for d in diffs])
    return np.array(emax), np.array(erms)


# ------------------------------------------------------------------ MMS


@pytest.mark.parametrize("pv_scheme", ["energy", "enstrophy"])
@pytest.mark.parametrize("walls", ["no-slip", "free-slip"])
@pytest.mark.parametrize("nonlinear", [False, True], ids=["linear", "nonlinear"])
def test_manufactured_solution_converges(nonlinear, walls, pv_scheme):
    """Gate item 9: every term on (PV flux, Bernoulli gradient, viscosity
    with its wall rule, drag, wind stress), error at 2nd order with Δt ∝ Δx.

    L_x = 1500 km, L_y = 1000 km, nx = 3n/2, ny = n, n = 16, 32, 64
    (Δx = Δy = 62.5, 31.25, 15.625 km), β-plane, r = 2e-6 s⁻¹,
    A = 2e4 m² s⁻¹, τ₀ = 0.1 N m⁻² (single gyre), T = 2 days,
    Δt = T/41, T/82, T/164 = 4215, 2107, 1054 s (0.5·max_stable_dt = 4318 s
    at n = 16, rounded down to divide T). Measured max-norm errors at n = 64
    (u, v in m s⁻¹, h in m) and the orders 16→32, 32→64:

        linear     no-slip    energy     u 1.57e-3 (1.98, 1.99)  v 7.47e-4 (2.26, 2.04)  h 0.403 (2.01, 1.99)
        linear     no-slip    enstrophy  u 1.56e-3 (1.99, 1.99)  v 7.51e-4 (2.24, 2.06)  h 0.413 (2.01, 1.95)
        linear     free-slip  energy     u 3.41e-4 (2.10, 2.05)  v 3.01e-4 (2.09, 1.99)  h 0.117 (1.85, 1.90)
        linear     free-slip  enstrophy  u 3.40e-4 (2.10, 2.05)  v 2.91e-4 (2.14, 2.05)  h 0.091 (2.03, 2.00)
        nonlinear  no-slip    energy     u 1.48e-3 (2.02, 2.00)  v 7.77e-4 (2.16, 2.00)  h 0.501 (1.99, 2.00)
        nonlinear  no-slip    enstrophy  u 1.49e-3 (2.02, 2.00)  v 7.63e-4 (2.17, 2.00)  h 0.490 (2.00, 2.01)
        nonlinear  free-slip  energy     u 3.51e-4 (2.10, 2.05)  v 3.36e-4 (1.98, 1.97)  h 0.136 (1.98, 1.96)
        nonlinear  free-slip  enstrophy  u 3.48e-4 (2.10, 2.05)  v 2.73e-4 (2.17, 2.06)  h 0.107 (1.99, 2.00)

    The RMS orders lie in 2.00–2.15 for every case. The h error is large
    against η₀ = 50 m, plausibly because L_d = √(g′H)/f₀ = 32 km is about one cell at
    n = 32: a velocity error δu shifts h by ~ f₀Lδu/g′ in balance.

    The no-slip ghost value of ζ on the wall is 2nd-order accurate here
    because the tangential velocity of these fields is odd about each wall.
    A side run (energy scheme, not kept as a test) with u times
    (1 + sin(πy/L_y))/2 and v times (1 + sin(πx/L_x))/2, whose tangential
    velocity has a non-zero second derivative on the wall, gave max-norm
    orders 1.90–2.19 for u, v and h up to n = 128, linear and nonlinear: the
    order does not hinge on that symmetry.

    Deliberate breaks (reverted): the sign of Cu flipped in the energy
    scheme makes the four energy-scheme cases blow up (FloatingPointError);
    the same for Cv in the enstrophy scheme fails its four cases; ζ → −ζ in
    the nonlinear q fails the four nonlinear cases (n = 16 h error 17.4 m
    against 8.0 m); Cv × 1.01 in the energy scheme fails the four
    energy-scheme cases (an O(1) error floor); an even (free-slip like)
    ghost in the no-slip wall rule fails the four no-slip cases.

    Bar: every max-norm order ≥ 1.8. Wall time 0.4–0.7 s per case."""
    emax, erms = _mms_errors(nonlinear, walls, pv_scheme)
    orders = np.array([_orders(emax[:, j]) for j in range(3)])  # (u, v, h) × refinements
    assert np.all(orders >= 1.8), (emax, orders, np.array([_orders(erms[:, j]) for j in range(3)]))


def test_manufactured_solution_rectangular_cells():
    """Review Focus 5: Δx ≠ Δy. Every case above has Δx = Δy, so their orders
    cannot see a dx/dy swap. Single terms are checked on Δx ≠ Δy grids
    elsewhere (``test_sw_operators``, ``test_tendency_terms_on_a_known_state``);
    this is the end-to-end check of the whole tendency, run to convergence.

    Nonlinear, no-slip, energy scheme (every term that uses dx or dy: the
    Bernoulli gradient, the mass-flux divergence, the vorticity with its
    no-slip ghost and the viscous terms), same basin, fields and parameters
    as ``test_manufactured_solution_converges`` but nx = ny = n = 16, 32, 64
    (Δx = 93.75, 46.875, 23.4375 km; Δy = 62.5, 31.25, 15.625 km;
    Δx/Δy = 1.5), T = 2 days, Δt = T/37, T/74, T/148 = 4670, 2335, 1168 s.
    Measured max-norm errors at n = 64 and the orders 16→32, 32→64:
    u 1.66e-3 (2.05, 2.01), v 1.37e-3 (2.26, 1.97), h 0.699 m (2.00, 2.01);
    RMS orders 2.01–2.22. (The other seven switch settings give max-norm
    orders 1.91–2.31 on this grid; not kept as tests.)

    Deliberate breaks (reverted), each one dx → dy in a single term, all
    fail: in ∂B/∂x of ``model.tendency`` the max-norm orders fall to
    −0.14–0.52 (n = 16 h error 15.6 m); in ∂U/∂x of ``operators.divergence``
    to 0.04–0.32 (h error 82 m); in ∂v/∂x of ``corner_vorticity`` to
    0.57–1.50.

    Bar: every max-norm order ≥ 1.8. Wall time 0.5 s."""
    emax, erms = _mms_errors(True, "no-slip", "energy", square_cells=False)
    orders = np.array([_orders(emax[:, j]) for j in range(3)])
    assert np.all(orders >= 1.8), (emax, orders, np.array([_orders(erms[:, j]) for j in range(3)]))


# ------------------------------------------------------------------ conservation


def _conservation_params(n=32, **kw):
    """Nonlinear, inviscid, unforced, closed non-square β-plane basin."""
    base = {"Lx": LX, "Ly": LY, "nx": 3 * n // 2, "ny": n, "nonlinear": True, "wind": "none",
            "r": 0.0, "A": 0.0}
    return SWParams(**{**base, **kw})


def _smooth_state(p):
    """Sum of the no-slip and free-slip manufactured velocity patterns and the
    h pattern, at s = 1 (t = 0)."""
    ns, _ = manufactured(dataclasses.replace(p, walls="no-slip"))
    fs, _ = manufactured(dataclasses.replace(p, walls="free-slip"))
    a, b = ns(0.0), fs(0.0)
    return SWState(a.u + b.u, a.v + b.v, a.h)


def test_mass_round_off():
    """Gate item 10 (mass): Σh·ΔxΔy is conserved to round-off.

    Nonlinear, r = A = 0, no wind, nx = 48, ny = 32 non-square basin,
    no-slip walls, the smooth state of ``_smooth_state``, 500 steps of
    0.5·max_stable_dt = 2542 s (~15 days). Measured relative mass change
    1.9e-14 (energy and enstrophy schemes, either wall rule; bar 1e-13).
    Wall time 0.4 s."""
    p = _conservation_params()
    s0 = _smooth_state(p)
    m0 = total_mass(s0, p)
    out = run(s0, p, 0.5 * max_stable_dt(p), 500).state
    rel = abs(total_mass(out, p) - m0) / m0
    assert rel < 1e-13, rel


def test_energy_conserved_to_time_error():
    """Gate item 10 (energy): with the energy-conserving scheme the total
    energy changes only by the RK3 time error.

    Same state and basin as ``test_mass_round_off`` (nonlinear, r = A = 0,
    no wind, energy scheme), T = 2 days at Δt = T/N₀, Δt/2, Δt/4 with
    N₀ = ⌈T/(0.5·max_stable_dt)⌉ = 68 (Δt = 2541, 1271, 635 s). E(0)
    includes the rest state's ½g′H² per cell; the kinetic energy is 3.8% of
    it. Measured |E(T) − E(0)|/E(0) = 9.40e-4, 1.21e-4, 1.53e-5 (orders 2.95,
    2.99; Δt/8 gives 1.91e-6, order 3.00), all losses. Identical with
    free-slip walls: with A = 0 the energy scheme never uses q on a wall
    corner (it multiplies the zero normal mass flux there).

    Deliberate breaks (reverted): Cu in the enstrophy-style product
    avg_y(q)·avg_y(avg_x(V)) gives 8.5e-4, 3.6e-5, 6.9e-5 (no convergence);
    Cv × 1.01 gives orders 2.63, 1.61; the enstrophy scheme itself plateaus
    at ~7e-5. Bar: orders ≥ 2.8. Wall time 0.4 s."""
    p = _conservation_params(pv_scheme="energy")
    s0 = _smooth_state(p)
    e0 = energy(s0, p)
    T = 2 * DAY
    n0 = math.ceil(T / (0.5 * max_stable_dt(p)))
    rel = []
    for m in range(3):
        nsteps = n0 * 2**m
        out = run(s0, p, T / nsteps, nsteps).state
        rel.append(abs(energy(out, p) - e0) / e0)
    assert np.all(_orders(rel) >= 2.8), (rel, _orders(rel))

"""Tendency, SSP-RK3 step and run loop of the shallow-water core (spec §3, §4.5).

    du/dt = Cu − ∂B/∂x + τ_x/(ρ₀ h_u) − r u + Vu
    dv/dt = Cv − ∂B/∂y              − r v + Vv
    dh/dt = −(∂U/∂x + ∂V/∂y)        − γ_h (h − H)

with (Cu, Cv) the PV flux, B the Bernoulli function, (U, V) the mass fluxes
and (Vu, Vv) the viscous terms of ``operators``; h_u is H in linear mode;
plus, from ``p.winds``, Σ T(t) τ/(ρ₀ h_face) on u (τˣ) or v (τʸ), and from
``p.sponges``, −c σ u and −c σ (h − H) with c = √(g′H) (book eq. C.3).
Wall-face tendencies are exactly 0, so the normal velocity on a wall stays 0
at every RK stage.

``run`` checks its arguments and hands ``step`` to the shared run loop
(``climt_fv.driver``). Under JAX, ``p`` and ``forcing`` are static, and the
state, dt, the wind scale and the physical scalars ``SWPhys`` are traced.
Between chunks the host checks that the fields are finite and h > 0 (``run``
says what happens to these checks under ``jax.grad``, ``vmap`` and ``jit``).
"""

import functools
import math

import numpy as np

from climt_fv import driver
from climt_fv._xp import namespace
from climt_fv.integrate import ssp_rk3
from climt_fv.shallow_water.operators import (
    _diff_to_faces,
    bernoulli,
    divergence,
    h_at_u,
    h_at_v,
    mass_fluxes,
    potential_vorticity,
    pv_flux,
    viscous,
)
from climt_fv.shallow_water.params import SWParams, SWPhys, SWState, geometry, resolve_phys


@functools.lru_cache(maxsize=32)
def _geometry(p: SWParams):
    """``geometry(p)``, cached on the hashable ``p``; arrays are shared, never mutate."""
    return geometry(p)


# ------------------------------------------------------------------ tendency


def tendency(state, p, t=0.0, forcing=None, wind_scale=1.0, phys=None):
    """(d/dt of ``state`` as an SWState, mass fluxes (U, V)).

    ``forcing(t) -> SWState`` (e.g. for manufactured solutions) is added to
    the tendency if given; ``wind_scale`` multiplies the wind stress (a
    traced scalar under JAX, so gradients with respect to τ₀ flow through it);
    ``phys`` (an ``SWPhys``; None means ``p.phys()``) supplies g′, H, r, γ_h and A,
    and may hold traced scalars; wall-face tendencies are set to 0 last."""
    g = _geometry(p)
    ph = resolve_phys(p, phys)
    u, v, h = state
    xp = namespace(u, v, h)
    U, V = mass_fluxes(state, p, ph)
    q = potential_vorticity(state, p, g, ph)
    Cu, Cv = pv_flux(q, U, V, p)
    B = bernoulli(state, p, ph)
    Vu, Vv = viscous(u, v, p, g, ph)
    h_u = h_at_u(h, p) if p.nonlinear else ph.H
    du = (Cu - _diff_to_faces(xp, B, -1, p.periodic_x, g.dx)
          + wind_scale * g.tau_u / (p.rho0 * h_u) - ph.r * u + Vu)
    dv = Cv - _diff_to_faces(xp, B, -2, p.periodic_y, g.dy) - ph.r * v + Vv
    dh = -divergence(U, V, p, g) - ph.gamma_h * (h - ph.H)
    if g.tau_terms:
        h_v = h_at_v(h, p) if p.nonlinear else ph.H
        for comp, tau, time, omega in g.tau_terms:
            T = xp.sin(omega * t) if time == "sin" else 1.0
            if comp == "x":
                du = du + wind_scale * T * tau / (p.rho0 * h_u)
            else:
                dv = dv + wind_scale * T * tau / (p.rho0 * h_v)
    if p.sponges:
        c = xp.sqrt(ph.gprime * ph.H)
        du = du - c * g.sponge_u * u
        dh = dh - c * g.sponge_h * (h - ph.H)
    if forcing is not None:
        F = forcing(t)
        du, dv, dh = du + F.u, dv + F.v, dh + F.h
    du = xp.where(g.wall_u[None, :], 0.0, du)
    dv = xp.where(g.wall_v[:, None], 0.0, dv)
    return SWState(du, dv, dh), (U, V)


def step(state, p, dt, t=0.0, forcing=None, wind_scale=1.0, phys=None):
    """One SSP-RK3 step from time ``t``; returns (new state, step flux (U, V)).

    The pytree (state, t) is integrated with dt/dt = 1, so the three stages
    see t, t + dt and t + dt/2. The step flux is the RK3 combination of the
    stage mass fluxes: without forcing, h_new = h − dt·divergence(step flux)."""

    def rhs(y):
        s, tt = y
        tend, flux = tendency(s, p, tt, forcing, wind_scale, phys)
        return (tend, 1.0), flux

    (new, _), flux = ssp_rk3((state, t), rhs, dt)
    return new, flux


# ------------------------------------------------------------------ stability


def max_stable_dt(p, safety=0.9, phys=None):
    """Largest stable RK3 time step, times ``safety``.

    safety · min(√3/ω_max, 2.51/(max(r, γ_h) + 4A(1/dx² + 1/dy²))), with
    ω_max = √(f_max² + 4g′H(1/dx² + 1/dy²)) the fastest C-grid inertia–gravity
    frequency and f_max = max |f| over the basin: RK3's limits on the
    imaginary axis (√3) and on the real axis (≈2.51). The nonlinear advective
    limit is not included; ``run``'s finite/h > 0 guard catches it.

    Taking the smaller of the two limits is a heuristic, not a guarantee:
    an eigenvalue −a + iω that mixes damping and oscillation can leave the
    RK3 region while each part alone is inside it. With a and ω each at
    their limit times 0.9, |1 + z + z²/2 + z³/6| = 1.65 at z = Δt(−a + iω);
    at safety 0.9 the rule fails for such an eigenvalue when
    0.37 < ω/a < 0.89. Safety 0.9 is adequate at the teaching parameters
    (the defaults, Δx = Δy = 20 km, A = 0–2e4 m² s⁻¹, r = 0–4e-6 s⁻¹;
    ω_max/a = 1.16 at A = 2e4 m² s⁻¹):
    the gyre notebook's five experiments run 3.5–6 years
    (3–6·10⁴ steps) at ``max_stable_dt(p)`` without the guard firing, and
    the eigenvalues λ of the linear tendency at Δx = Δy = 20 km (24 × 24
    cells, f = 1.2e-4 s⁻¹, A = 0–5e4 m² s⁻¹, r = 0 or 2e-6 s⁻¹, no-slip,
    and free-slip at A = 2e4 m² s⁻¹; dense, not kept as a test) all give |R(Δt·λ)| ≤ 1. The
    slow gyre tests in ``test_sw_gyres`` run 10⁴–2·10⁵ steps at
    ``max_stable_dt(p)`` with ω_max/(r + 4A(1/dx² + 1/dy²)) = 2.5–76
    in the Munk cases (the Stommel cases have A = 0, so ω_max/r > 10³),
    outside that range.

    r damps u and v, γ_h damps h − H; each acts on its own field, so the
    real-axis rate takes the larger of the two, not their sum. A sponge adds
    c·max(sponge) (c = √(g′H)) to the rate of u and of h − H.

    g′, H, r, γ_h and A come from ``phys`` if given (concrete floats)."""
    g = _geometry(p)
    ph = resolve_phys(p, phys)
    s = 1.0 / g.dx**2 + 1.0 / g.dy**2
    f_max = float(np.max(np.abs(g.f_v)))
    w_max = math.sqrt(f_max**2 + 4.0 * float(ph.gprime) * float(ph.H) * s)
    c = math.sqrt(float(ph.gprime) * float(ph.H))
    sp_u = c * float(np.max(g.sponge_u)) if p.sponges else 0.0
    sp_h = c * float(np.max(g.sponge_h)) if p.sponges else 0.0
    damp = max(float(ph.r) + sp_u, float(ph.gamma_h) + sp_h) + 4.0 * float(ph.A) * s
    limit = math.sqrt(3.0) / w_max
    if damp > 0:
        limit = min(limit, 2.51 / damp)
    return safety * limit


# ------------------------------------------------------------------ run


def _run_step(state, t, dt, traced, static):
    """``step`` in the form ``climt_fv.driver.run`` calls it."""
    wind_scale, phys = traced
    p, forcing = static
    return step(state, p, dt, t, forcing, wind_scale, phys)


def _health(xp, state):
    finite = xp.all(xp.isfinite(state.u)) & xp.all(xp.isfinite(state.v)) & xp.all(xp.isfinite(state.h))
    return finite, xp.min(state.h)


def _guard(n, dt, finite, hmin):
    """Raise FloatingPointError naming step ``n`` unless finite and min h > 0."""
    finite = bool(finite)
    if finite and bool(hmin > 0):
        return
    if not finite:
        what = "u, v or h is no longer finite (NaN or inf)"
    else:
        try:
            what = f"the layer thickness h reached {float(hmin):.3g} m (h must stay > 0)"
        except Exception:  # pragma: no cover - hmin not concrete (traced)
            what = "the layer thickness h reached ≤ 0 m"
    raise FloatingPointError(
        f"step {n}: {what} (t = {n * dt:.6g} s). The run became unstable: "
        "reduce dt or the forcing (tau0), or increase H, r or A."
    )


def _check_args(p, dt, nsteps, save_every, check_every, phys):
    if not isinstance(p, SWParams):
        raise TypeError(f"p must be SWParams, got {type(p).__name__}")
    driver.check_schedule(nsteps, save_every, check_every)
    dt = float(dt)
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt!r}")
    limit = max_stable_dt(p, safety=1.0, phys=phys)
    if dt > limit:
        raise ValueError(
            f"dt = {dt:.6g} s exceeds the stability limit max_stable_dt(p, safety=1.0) = "
            f"{limit:.6g} s; use dt <= max_stable_dt(p) = {max_stable_dt(p, phys=phys):.6g} s."
        )
    return dt


def _concrete_phys(p, phys):
    """``phys`` (or ``p.phys()``) as an SWPhys of Python floats."""
    phys = resolve_phys(p, phys)
    if not isinstance(phys, SWPhys):
        raise TypeError(f"phys must be SWPhys or None, got {type(phys).__name__}")
    try:
        return SWPhys(*(float(x) for x in phys))
    except Exception as err:  # a tracer or a non-scalar
        raise TypeError("phys must hold concrete scalars (Python floats or 0-d arrays); "
                        "it is traced inside run, not passed in traced") from err


def run(state, p, dt, nsteps, *, save_every=None, forcing=None, check_every=200,
        wind_scale=1.0, phys=None, snapshot=None):
    """Advance ``state`` by ``nsteps`` RK3 steps of ``dt`` from t = 0.

    NumPy inputs run a Python loop; JAX inputs run a jitted ``lax.scan`` in
    chunks of at most ``check_every`` steps (``p`` and ``forcing`` are static
    jit arguments: a new ``p`` or a new forcing function compiles anew).
    Snapshots are the states after steps save_every, 2·save_every, … ≤ nsteps.
    ``forcing(t) -> SWState`` must use jax.numpy on the JAX path. ``forcing``
    is static by identity: a function that captures a mutable array and is
    reused after the array changes runs with the stale, compiled-in values,
    so pass a new function instead. ``wind_scale`` multiplies the wind
    stress; under JAX it is traced (changing it neither recompiles nor goes
    stale) and ``jax.grad`` of a function of the result with respect to it
    works, as does ``jax.grad`` with respect to the initial state. With
    jax 0.10: under ``jax.grad`` the guards run, so an unstable run raises;
    under ``jax.vmap`` over ``wind_scale`` the guards after each chunk are
    skipped; ``jax.jit`` of a function that calls ``run``, and ``jax.vmap``
    over the initial state, raise a concretization error at the step-0 guard,
    which needs concrete values.

    ``phys`` (an ``SWPhys`` of concrete scalars; None means ``p.phys()``)
    replaces g′, H, r, γ_h and A of ``p``. Under JAX it is passed to the chunk as
    traced float64 scalars, so runs that differ only in ``phys`` share one
    compiled chunk. ``snapshot(state) -> pytree`` is applied to each saved
    state on the host, and ``RunResult.snapshots`` stacks its outputs
    (default: the whole state).

    Raises ValueError before stepping if ``dt > max_stable_dt(p, safety=1.0)``,
    and FloatingPointError("step n: ...") if a field is non-finite or
    min(h) ≤ 0 at a check (at step 0 and at least every ``check_every``
    steps, so n is at most check_every steps after the failure). A transient
    h ≤ 0 that recovers between two checks goes unseen."""
    phys = _concrete_phys(p, phys)
    dt = _check_args(p, dt, nsteps, save_every, check_every, phys)
    return driver.run(_run_step, SWState(*state), dt, nsteps, health=_health, guard=_guard,
                      traced=(wind_scale, phys), static=(p, forcing), save_every=save_every,
                      check_every=check_every, snapshot=snapshot)

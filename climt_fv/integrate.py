"""Explicit RK3 integrators over array pytrees (spec §5.8).

``rhs(state) -> (tendency, flux)``; each integrator returns the new state and
the step flux, the stage-flux combination such that
uⁿ⁺¹ = uⁿ + Δt·(tendency built from step_flux) exactly."""

from climt_fv._xp import tree_map


def ssp_rk3(state, rhs, dt):
    """Shu–Osher SSP-RK3; step_flux = ⅙F(uⁿ) + ⅙F(u¹) + ⅔F(u²)."""
    L0, F0 = rhs(state)
    u1 = tree_map(lambda u, tend: u + dt * tend, state, L0)
    L1, F1 = rhs(u1)
    u2 = tree_map(lambda u, v, tend: 0.75 * u + 0.25 * (v + dt * tend), state, u1, L1)
    L2, F2 = rhs(u2)
    new = tree_map(lambda u, v, tend: u / 3.0 + (2.0 / 3.0) * (v + dt * tend), state, u2, L2)
    step_flux = tree_map(lambda a, b, c: (a + b) / 6.0 + (2.0 / 3.0) * c, F0, F1, F2)
    return new, step_flux


def ws_rk3(state, rhs, dt):
    """Wicker–Skamarock RK3; step_flux = F(u**)."""
    L0, _ = rhs(state)
    u1 = tree_map(lambda u, tend: u + (dt / 3.0) * tend, state, L0)
    L1, _ = rhs(u1)
    u2 = tree_map(lambda u, tend: u + (dt / 2.0) * tend, state, L1)
    L2, F2 = rhs(u2)
    new = tree_map(lambda u, tend: u + dt * tend, state, L2)
    return new, F2

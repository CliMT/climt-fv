"""Transport operators. Milestone 1: method-of-lines tendency (spec §5.7.1)."""

from climt_fv.flux import flux_divergence, upwind_flux
from climt_fv.integrate import ssp_rk3, ws_rk3
from climt_fv.limiters import apply_limiter
from climt_fv.positivity import renormalise_outflow
from climt_fv.reconstruct import edge_pairs


def mol_tendency(tracer_mass, mass, mass_fluxes, grid, *, axes, scheme, limiter=None, eps=None, p=2):
    """Unsplit method-of-lines tendency of tracer mass.

    q = tracer_mass/mass; for each axis in ``axes`` the face flux is the
    upwind selection of the (limited) edge pair times the face mass flux
    (per second, ``mass_fluxes`` in the order of ``axes``). ``mass`` is held
    fixed over the step. Returns ``(−Σ flux_divergence, fluxes)`` with
    ``fluxes`` a tuple in the order of ``axes``."""
    q = tracer_mass / mass
    tendency = 0.0
    fluxes = []
    for axis, M in zip(axes, mass_fluxes):
        periodic = grid.is_periodic(axis)
        qp = grid.pad(q, axis)
        qL, qR = edge_pairs(qp, scheme, axis=axis, open_cells=grid.open_cells(axis), eps=eps, p=p)
        qL, qR = apply_limiter(qp, qL, qR, limiter, axis=axis)
        F = upwind_flux(qL, qR, M, axis=axis, periodic=periodic)
        fluxes.append(F)
        tendency = tendency - flux_divergence(F, axis=axis, periodic=periodic)
    return tendency, tuple(fluxes)


_INTEGRATORS = {"ssp_rk3": ssp_rk3, "ws_rk3": ws_rk3}


def mol_step(tracer_mass, mass, mass_fluxes, grid, dt, *, axes, scheme, limiter=None,
             integrator="ssp_rk3", positive=False, eps=None, p=2):
    """One method-of-lines step of tracer mass with an RK3 ``integrator``.

    With ``positive=True`` the integrator's step flux is renormalised
    (``positivity.renormalise_outflow``, Skamarock 2006) against the tracer
    mass at the start of the step, and the result is
    old − dt·Σ flux_divergence(renormalised)."""
    def rhs(s):
        return mol_tendency(s, mass, mass_fluxes, grid, axes=axes, scheme=scheme,
                            limiter=limiter, eps=eps, p=p)

    new, step_flux = _INTEGRATORS[integrator](tracer_mass, rhs, dt)
    if not positive:
        return new
    periodic = tuple(grid.is_periodic(a) for a in axes)
    fluxes = renormalise_outflow(tracer_mass, step_flux, dt, axes=axes, periodic=periodic)
    out = tracer_mass
    for F, axis, per in zip(fluxes, axes, periodic):
        out = out - dt * flux_divergence(F, axis=axis, periodic=per)
    return out

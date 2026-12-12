"""Transport operators. Milestone 1: method-of-lines tendency (spec §5.7.1)."""

from climt_fv.flux import flux_divergence, upwind_flux
from climt_fv.limiters import apply_limiter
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

"""Face fluxes from edge pairs and their divergence (spec §5.2, §5.6.1)."""

from climt_fv._xp import namespace


def upwind_flux(qL, qR, mass_flux, *, axis=-1, periodic):
    """Upwind face flux F_k = max(M,0)·qR[k−1] + min(M,0)·qL[k].

    ``qL``/``qR`` are the edge values of the n cells along ``axis``;
    ``mass_flux`` lives on the faces (n on a periodic axis, n+1 on a bounded
    one). On a bounded axis faces 0 and n are walls and carry exactly 0."""
    xp = namespace(qL, qR, mass_flux)
    L = xp.moveaxis(qL, axis, -1)
    R = xp.moveaxis(qR, axis, -1)
    M = xp.moveaxis(mass_flux, axis, -1)
    if periodic:
        up_plus = xp.roll(R, 1, axis=-1)  # qR[k-1], face 0 takes cell n-1
        F = xp.maximum(M, 0.0) * up_plus + xp.minimum(M, 0.0) * L
    else:
        Mi = M[..., 1:-1]
        inner = xp.maximum(Mi, 0.0) * R[..., :-1] + xp.minimum(Mi, 0.0) * L[..., 1:]
        zero = xp.zeros_like(inner[..., :1])
        F = xp.concatenate([zero, inner, zero], axis=-1)
    return xp.moveaxis(F, -1, axis)


def flux_divergence(F, *, axis=-1, periodic):
    """Net outflow F_{i+1} − F_i of each cell along ``axis``."""
    xp = namespace(F)
    Fm = xp.moveaxis(F, axis, -1)
    if periodic:
        d = xp.roll(Fm, -1, axis=-1) - Fm
    else:
        d = Fm[..., 1:] - Fm[..., :-1]
    return xp.moveaxis(d, -1, axis)

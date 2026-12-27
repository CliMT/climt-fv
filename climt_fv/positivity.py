"""Positive-definite flux renormalisation for method of lines (spec §5.5).

Skamarock, W. C., 2006: Positive-definite and monotonic limiters for
unrestricted-time-step transport schemes. Mon. Wea. Rev., 134, 2241–2250,
section on the positive-definite flux renormalisation. Equation numbers not
verified against the original paper (it could not be retrieved)."""

from climt_fv._xp import namespace

_LEAST_OUTFLOW = 1e-150


def _scale_axis(xp, F, r, axis, periodic):
    """Scale F_k > 0 by r_{k−1} and F_k < 0 by r_k along ``axis``."""
    Fm = xp.moveaxis(F, axis, -1)
    rm = xp.moveaxis(r, axis, -1)
    if periodic:
        G = xp.where(Fm > 0.0, Fm * xp.roll(rm, 1, axis=-1), Fm * rm)
    else:
        Fi = Fm[..., 1:-1]
        inner = xp.where(Fi > 0.0, Fi * rm[..., :-1], Fi * rm[..., 1:])
        zero = xp.zeros_like(inner, shape=(*inner.shape[:-1], 1))
        G = xp.concatenate([zero, inner, zero], axis=-1)
    return xp.moveaxis(G, -1, axis)


def _outflow_axis(xp, F, axis, periodic):
    """max(F_{i+1},0) + max(−F_i,0) per cell along ``axis``."""
    Fm = xp.moveaxis(F, axis, -1)
    if periodic:
        right, left = xp.roll(Fm, -1, axis=-1), Fm
    else:
        right, left = Fm[..., 1:], Fm[..., :-1]
    out = xp.maximum(right, 0.0) + xp.maximum(-left, 0.0)
    return xp.moveaxis(out, -1, axis)


def renormalise_outflow(tracer_mass, fluxes, dt, *, axes, periodic, sink=None):
    """Scale each cell's outgoing fluxes so it cannot lose more than it holds.

    ``fluxes`` are tracer fluxes per second, one per axis in ``axes``;
    ``periodic`` is a tuple of bools aligned with ``axes``. Per cell the
    outflow over the step is O_i = dt·Σ_axes[max(F_{i+1},0) + max(−F_i,0)] and
    r_i = min(1, max(tracer_mass_i, 0)/O_i), with r_i = 1 where O_i = 0.
    Clamping the held mass at 0 keeps a round-off residue such as −1e-16
    from giving r < 0, which would reverse flux signs. A flux F_k > 0 leaves
    cell k−1 and is scaled by r_{k−1}; F_k < 0 leaves cell k and is scaled by
    r_k. Each face's flux leaves exactly one cell, so the scaling is unique
    and the update stays conservative. Wall faces on bounded axes stay 0.

    From a cell that is short and would lose less than 1e-150, nothing
    leaves: the gradient of the ratio would not be finite there.

    ``sink`` (>= 0, per second) is a loss inside the cell that shares the
    cut: it counts as outflow, and the result is then (fluxes, sink), both
    scaled.

    What stays can be below 0 by rounding, by about 1e-16 of what the cell
    held. Pass ``(1 - 1e-14) * tracer_mass`` where not even that may happen.

    It triggers on uniform q whenever a cell's total outgoing Courant number
    exceeds 1. The update stays positive and conservative there, but accuracy
    in smooth flow drops for c > 1."""
    xp = namespace(tracer_mass, *fluxes, dt, sink)
    outflow = 0.0 if sink is None else dt * sink
    for F, axis, per in zip(fluxes, axes, periodic):
        outflow = outflow + dt * _outflow_axis(xp, F, axis, per)
    held = xp.maximum(tracer_mass, 0.0)
    short = outflow > held
    # The derivative of held/outflow squares the outflow, which underflows below about 1e-154: nothing leaves then.
    divides = short & (outflow > _LEAST_OUTFLOW)
    r = xp.where(divides, held / xp.where(divides, outflow, 1.0), xp.where(short, 0.0, 1.0))
    scaled = tuple(_scale_axis(xp, F, r, axis, per) for F, axis, per in zip(fluxes, axes, periodic))
    return scaled if sink is None else (scaled, r * sink)

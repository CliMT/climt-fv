"""Transport of a scalar on a latitude-longitude grid that reaches from pole to pole, with flow across the poles.

The transport of ``climt_fv.transport`` ends at the poles. Here a row goes on beyond a pole half way around the globe,
so the faces next to a pole keep their order; the number of columns must be even. The mass fluxes are the caller's, as
``climt_fv.angular_momentum.mass_fluxes`` gives them: eastward through the west faces, (..., rows, columns), and
northward through all row edges, 0 at the poles, (..., rows + 1, columns).
"""

from climt_fv._xp import namespace
from climt_fv.flux import upwind_value
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import HALO, edge_pairs

#: The longest stable step of RK3 (``integrate.ws_rk3``) times the sum of |wind|/spacing over the two directions, for
#: the schemes that the faces take: from the schemes' amplification factors, WENO as the linear scheme it tends to.
COURANT = {"upwind1": 1.25, "upwind3": 1.62, "upwind5": 1.43, "centred2": 1.73, "centred4": 1.26, "centred6": 1.09,
           "weno5z": 1.43}
SCHEMES = tuple(COURANT)
LIMITERS = (None, "monotone", "colella_sekora")

# An outflow below this, in the caller's units, counts as nothing: the slope of 1/outflow would overflow near 1e-154.
_NOTHING = 1e-150


def _value(padded, flux, scheme, limiter, axis):
    left, right = edge_pairs(padded, scheme, axis=axis)
    left, right = apply_limiter(padded, left, right, limiter, axis=axis)
    return upwind_value(left, right, flux, axis=axis, periodic=axis == -1)


def face_x(c, flux, scheme, limiter=None):
    """c on the west faces, upwinded by the sign of ``flux``. ``scheme`` is one of ``SCHEMES`` and ``limiter``
    one of ``LIMITERS``."""
    if c.shape[-1] < HALO:
        raise ValueError(f"the faces of a row need at least {HALO} columns, got {c.shape[-1]}")
    xp = namespace(c, flux)
    return _value(xp.concatenate([c[..., -HALO:], c, c[..., :HALO]], axis=-1), flux, scheme, limiter, -1)


def face_y(c, flux, scheme, limiter=None):
    """c on all row edges, upwinded by the sign of ``flux``; 0 at the poles, through which nothing flows. The poles
    must be edges of rows of equal width, so that the row beyond a pole is as far from it as the last one."""
    if c.shape[-1] % 2:
        raise ValueError("a row goes on half way around beyond a pole, which takes an even number of columns; got "
                         f"{c.shape[-1]}")
    if c.shape[-2] < HALO:
        raise ValueError(f"the faces beside a pole need at least {HALO} rows, got {c.shape[-2]}")
    xp = namespace(c, flux)
    over = xp.roll(c, c.shape[-1] // 2, -1)
    padded = xp.concatenate([over[..., :HALO, :][..., ::-1, :], c, over[..., -HALO:, :][..., ::-1, :]], axis=-2)
    return _value(padded, flux, scheme, limiter, -2)


def no_more_than(room, x, y, down=None):
    """Factors in [0, 1] for the flows of a tracer so that no cell loses more than ``room``: one array for the flows
    ``x`` through the west faces, one for ``y`` through all row edges and, if there are levels, one for ``down`` through
    the interfaces between them, positive towards the next level. Further axes, such as one of tracers, come first.

    Flows and ``room`` have the same unit, such as kg/s. Each flow is scaled by the cell it leaves (Skamarock 2006;
    ``climt_fv.positivity`` for a plain grid), so what one cell loses another still gains. A cell with less than nothing
    gives nothing."""
    xp = namespace(room, x, y, down)
    out = (xp.maximum(xp.roll(x, -1, -1), 0) - xp.minimum(x, 0)
           + xp.maximum(y[..., 1:, :], 0) - xp.minimum(y[..., :-1, :], 0))
    if down is not None:
        ends = xp.zeros_like(room[..., :1, :, :])
        deep = xp.concatenate([ends, down, ends], axis=-3)
        out = out + (xp.maximum(deep[..., 1:, :, :], 0) - xp.minimum(deep[..., :-1, :, :], 0))
    # a hair less than all of it, so that rounding does not leave less than nothing; not below 0, since a cell that
    # nothing leaves must not be short of anything
    room = (1 - 1e-14) * xp.maximum(room, 0)
    short = out > room
    some = short & (out > _NOTHING)
    share = xp.where(some, room / xp.where(some, out, 1.), xp.where(short, 0., 1.))
    pole = xp.ones_like(share[..., :1, :])
    factors = (xp.where(x > 0, xp.roll(share, 1, -1), share),
               xp.where(y > 0, xp.concatenate([pole, share], axis=-2), xp.concatenate([share, pole], axis=-2)))
    return factors if down is None else (*factors, xp.where(down > 0, share[..., :-1, :, :], share[..., 1:, :, :]))


def mending(left):
    """The flow along each row, through the west faces, after which no cell of ``left`` is negative, in its unit.

    ``left`` is what the cells would hold. In a row the cells above 0 pay for those below, in proportion to what they
    hold. If a row owes more than it has, those above 0 give all of it and the debts shrink in proportion. The flow is
    exactly 0 in a row without a negative cell. Rounding of the row's largest amount stays, of either sign."""
    xp = namespace(left)
    whole = xp.sum(left, -1, keepdims=True)
    staying = xp.where(whole < 0, xp.minimum(left, 0), xp.maximum(left, 0))     # the cells that do not end at 0
    size = xp.sum(staying, -1, keepdims=True)
    some = abs(size) > _NOTHING
    kept = xp.where(some, staying * (whole / xp.where(some, size, 1.)), left)
    out = xp.where(xp.any(left < 0, -1, keepdims=True), left - kept, 0.)
    flow = xp.cumsum(out, -1) - out             # the outflow of cell i is flow[i + 1] - flow[i]
    return flow - xp.mean(flow, -1, keepdims=True)

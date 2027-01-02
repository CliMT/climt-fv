"""Velocities carried by the volume fluxes that carry a layer, on a Cartesian C grid.

A layer of thickness h moves with the volume fluxes (U, V) per unit length of face, dh/dt = −∇·(U, V). The water in the
cell around an x-face, half of it from either side, has the thickness h̄ = ``to_faces``(h) and carries h̄u:

    d(h̄u)/dt = −∇·(F u_edge),     dh̄/dt = −∇·F,

with F the fluxes averaged to the edges of that cell: along x to the centres, across to the corners. The second equation
is then the mean of two of the layer's own, exactly, so a uniform velocity stays uniform, and the new velocity is a mean
of old ones around it, however thin the layer. There is no vorticity and no kinetic energy whose parts must cancel, as
in the vector-invariant form, where they do not if the thickness jumps. The same holds for v.

A step works on (h, h̄u, h̄v), which ``integrate.ssp_rk3`` takes as its state::

    def rhs(s):
        h, hu, hv = s
        u, v = to_velocity(h, hu, hv, m, thinnest)
        U, V = ...                       # cut by positivity.renormalise_outflow for the step dt
        Mu, Mv = momentum_tendency(u, v, U, V, m, transport, h=h, dt=dt)
        return (-divergence(U, V, m), Mu + ..., Mv + ...), (U, V)

    (h, hu, hv), flux = ssp_rk3((h, *to_momentum(h, u, v, m)), rhs, dt)

The velocity tendency, for thick layers and other integrators, is (Mu + u·``to_faces``(∇·(U, V)))/h̄.

Coasts and walls: closed faces hold the velocity 0 and return 0; nothing is taken from land. Water that comes from
beside a coast brings the velocity 0. On the sphere ``angular_momentum`` has the terms of the curved grid."""

import numpy as np

from climt_fv._xp import namespace
from climt_fv.cgrid import close_faces, to_centres, to_faces
from climt_fv.flux import flux_divergence, upwind_value
from climt_fv.limiters import apply_limiter
from climt_fv.positivity import _LEAST_OUTFLOW, _outflow_axis
from climt_fv.reconstruct import HALO, edge_pairs
from climt_fv.stencil import open_cells_from_closed
from climt_fv.transport import Transport


def to_momentum(h, u, v, m):
    """(h̄u, h̄v) on the faces, m² s⁻¹: the velocities times the mean thickness of the two cells beside a face."""
    return (to_faces(h, -1, m) * close_faces(u, -1, m), to_faces(h, -2, m) * close_faces(v, -2, m))


def to_velocity(h, hu, hv, m, thinnest):
    """(u, v) from ``h`` and ``to_momentum``'s (h̄u, h̄v); 0 where h̄ is not above ``thinnest`` (> 0, m).

    What is left in a cell that ran dry is rounding, and so is its velocity. Rounding is about 1e-16 of what the cell
    held, so ``thinnest`` should be well above that and well below any thickness that matters."""
    xp = namespace(h, hu, hv, thinnest)

    def divide(momentum, axis):
        depth = to_faces(h, axis, m)
        water = close_faces(depth, axis, m) > thinnest
        return xp.where(water, momentum / xp.where(water, depth, 1.0), 0.0)

    return divide(hu, -1), divide(hv, -2)


def _at_edges(along, other, axis, m):
    """What lies on the faces, ``along`` on those that ``axis`` crosses and ``other`` on the others, averaged to the
    edges of the cells around the former: (at the centres, with 0 beyond walls; at the corners)."""
    xp = namespace(along, other)
    centres = to_centres(along, axis, m)
    if m.periodic_x if axis == -1 else m.periodic_y:
        centres = xp.roll(centres, 1, axis=axis)        # edge k lies between faces k − 1 and k
    else:
        end = xp.zeros_like(centres, shape=tuple(1 if i == centres.ndim + axis else n
                                                 for i, n in enumerate(centres.shape)))
        centres = xp.concatenate([end, centres, end], axis=axis)
    return centres, to_faces(other, axis, m)


def _open_cells(u, v, axis, m):
    """``OpenCells`` along ``axis`` and across it for the cells around the faces along ``axis``: an edge is closed
    where no flux can cross it."""
    faces = [close_faces(np.ones(a.shape[-2:]), ax, m) for a, ax in ((u, -1), (v, -2))]
    along, other = faces if axis == -1 else faces[::-1]
    out = []
    for ax, edges in zip((axis, -3 - axis), _at_edges(along, other, axis, m)):
        closed = np.moveaxis(edges == 0, ax, -1)
        out.append(open_cells_from_closed(closed, periodic=m.periodic_x if ax == -1 else m.periodic_y))
    return out


def _edge_values(a, F, axis, periodic, cells, transport):
    """``a`` at its edges along ``axis``, upwind of the flux ``F``: (by ``transport``, the mean of that cell)."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (HALO, HALO)
    padded = namespace(a).pad(a, pad, mode="wrap" if periodic else "edge")
    qL, qR = edge_pairs(padded, transport.scheme, axis=axis, open_cells=cells)
    qL, qR = apply_limiter(padded, qL, qR, transport.limiter, axis=axis, open_cells=cells)
    return (upwind_value(qL, qR, F, axis=axis, periodic=periodic),
            upwind_value(a, a, F, axis=axis, periodic=periodic))


def _wet_to_faces(c, axis, m):
    """``to_faces`` of ``c`` with 0 on land."""
    return to_faces(c if m.wet is None else namespace(c).where(m.wet, c, 0.0), axis, m)


def _film_share(held, thin):
    """min(1, h̄/thin) from the thickness ``held``, and 1 where ``thin`` is 0 or less."""
    xp = namespace(held, thin)
    held = xp.maximum(held, 0.0)
    short = thin > held
    divides = short & (thin > _LEAST_OUTFLOW)      # the gradient of the ratio would not be finite below
    return xp.where(divides, held / xp.where(divides, thin, 1.0), xp.where(short, 0.0, 1.0))


def momentum_tendency(u, v, U, V, m, transport=Transport(), *, h=None, dt=None, thin=None):
    """(d(h̄u)/dt, d(h̄v)/dt) on the faces, m² s⁻², by the volume fluxes (U, V), m² s⁻¹; see the module docstring.

    ``transport`` gives the values at the edges, as for any other field; its ``positive`` means nothing here, and the
    limiter "positive" is refused. Give the fluxes that change the thickness in the same step.

    With ``h``, the thickness at the start of a step or stage, and its length ``dt``, cells that run dry stay sane. A
    cell that gives away the volume O of its h̄ at the edge values u + δ is left with u − δO/(h̄ − O), which has no
    bound as O nears h̄. So δ is multiplied by min(1, (h̄ − O)/2O): nothing changes until a cell gives away a third of
    what it holds, and at the end it leaves with its own velocity. Then, with a first-order scheme or the limiter
    "monotone", and fluxes that take no more from a cell of the layer than it holds, no forward step gives a velocity
    beyond that of the cell itself and its four neighbours, of which closed faces have 0.

    With ``thin``, a thickness in m that broadcasts to ``h`` and needs it, velocities go upwind in films. Where the
    cell upwind of an edge has h̄ below ``thin``, δ is also multiplied by h̄/thin, with or without ``dt``, so that the
    edge value tends to the cell's own velocity as the cell runs dry. Where ``thin`` is 0 or less nothing changes.

    Momentum is kept on an open grid; walls and coasts take it up. "upwind1" and "stable2" can only take kinetic
    energy, Σ ½h̄u², from the flow, also with ``thin``; other schemes usually take less, but can add some."""
    if m.poles:
        raise ValueError(
            "momentum_tendency has no terms for a curved grid: use climt_fv.angular_momentum on the sphere")
    if transport.limiter == "positive":
        raise ValueError('the limiter "positive" is for what cannot fall below 0, and velocities have both signs')
    if thin is not None and h is None:
        raise ValueError("thin needs h, the thickness that it is compared with")
    if (h is None and dt is not None) or (h is not None and dt is None and thin is None):
        raise ValueError("give both h and dt, or neither")
    xp = namespace(u, v, U, V, h, dt, thin)
    u, U = close_faces(u, -1, m), close_faces(U, -1, m)
    v, V = close_faces(v, -2, m), close_faces(V, -2, m)
    out = []
    for a, along, other, axis in (u, U, V, -1), (v, V, U, -2):
        directions = []  # (axis, periodic, flux over the cell's length, value at the edges, that of the cell)
        for ax, F, cells in zip((axis, -3 - axis), _at_edges(along, other, axis, m), _open_cells(u, v, axis, m)):
            periodic, length = (m.periodic_x, m.dist_u) if ax == -1 else (m.periodic_y, m.dist_v)
            F = F / length
            directions.append((ax, periodic, F, *_edge_values(a, F, ax, periodic, cells, transport)))
        share = None                                # of δ that is kept, in each cell around a face; None is all
        if h is not None:
            held = _wet_to_faces(h, axis, m)
        if dt is not None:
            outflow = dt * sum(_outflow_axis(xp, F, ax, periodic) for ax, periodic, F, _, _ in directions)
            left, twice = xp.maximum(held - outflow, 0.0), 2.0 * outflow
            short = twice > left
            divides = short & (twice > _LEAST_OUTFLOW)
            share = xp.where(divides, left / xp.where(divides, twice, 1.0), xp.where(short, 0.0, 1.0))
        if thin is not None:
            film = _film_share(held, _wet_to_faces(xp.broadcast_to(thin, xp.shape(h)), axis, m))
            share = film if share is None else share * film
        rate = 0.0
        for ax, periodic, F, value, own in directions:
            if share is not None:
                kept = upwind_value(share, share, F, axis=ax, periodic=periodic)
                bent = own + kept * (value - own)
                # own + (value − own) is not value to the last bit: without dt, leave thick cells as they are
                value = bent if dt is not None else xp.where(kept < 1.0, bent, value)
            rate = rate - flux_divergence(F * value, axis=ax, periodic=periodic)
        out.append(close_faces(rate, axis, m))
    return tuple(out)

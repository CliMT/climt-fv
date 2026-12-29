"""Tracers in stacked layers of fixed mass, such as those of an ocean, and their horizontal diffusion.

Both take what crosses whole faces, in the directions of the indices: along longitude face i lies between cells i - 1
and i and the row is periodic, along latitude face j lies between rows j - 1 and j, and faces 0 and nlat are the poles.
A coast is a face where the flux or the conductance is zero. The value on such a face does not matter, and cells without
an open face keep what they hold. The tracer must be finite there all the same, on land too: 0 times NaN is NaN.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv._compiled import layer_kernels, ready
from climt_fv._xp import namespace
from climt_fv.flux import flux_divergence, upwind_value

SCHEMES = ("upwind1", "centred2")


class LayeredTransport(NamedTuple):
    """What the mass fluxes of each process carry; layer 0 is on top."""

    inflow: Any     #: (process, layer, nlat, nlon): net inflow of q times mass per second into each cell
    upward: Any     #: (process, layer - 1, nlat, nlon): kg s-1 upward through the face below each layer but the last


def layered_transport(q, flux_x, flux_y, *, scheme_x="upwind1", scheme_y="centred2"):
    """Transport of ``q`` by the horizontal mass fluxes of several processes in layers that keep their mass.

    ``q`` is ``(layer, nlat, nlon)``, with layer 0 on top. ``flux_x`` is ``(process, layer, nlat, nlon)`` and ``flux_y``
    ``(process, layer, nlat + 1, nlon)``: kg s-1 through the whole face, zero on closed faces and at the poles. Returns
    a ``LayeredTransport``; the rate of change of ``q`` is its ``inflow`` over the mass of the cell.

    Since the layers keep their mass, what leaves one sideways is replaced from below, summed from the top. Therefore
    **the fluxes of each process must cancel over the layers of a column**, and no mass crosses the bottom. NumPy
    input that breaks this by more than 1e-10 of the largest flux is refused; JAX input is not checked.

    ``scheme_x`` and ``scheme_y`` are ``"upwind1"``, the value of the cell the mass comes from, or ``"centred2"``, the
    mean of the two cells. The vertical is upwind, with the upper layer's value where the total does not rise. The value
    on a face is chosen once, by the flux summed over the processes, so that the shares of the processes add up to the
    transport by their sum.

    The content, the sum of ``q`` times mass, is kept to round-off, and a uniform ``q`` stays uniform. ``"centred2"``
    keeps neither the sign nor the bounds of ``q``. With NumPy arrays and numba installed, a compiled kernel does the
    same.
    """
    for name, scheme in (("scheme_x", scheme_x), ("scheme_y", scheme_y)):
        if scheme not in SCHEMES:
            raise ValueError(f"{name} must be one of {SCHEMES}, got {scheme!r}: wider stencils would reach across a "
                             "coast, which this operator does not know")
    xp = namespace(q, flux_x, flux_y)
    _check_shapes(q, flux_x, flux_y)
    if xp is np:
        compiled = layer_kernels()
        if compiled is not None:
            q, flux_x, flux_y = (ready(x, x.shape) for x in (q, flux_x, flux_y))
        _check_fluxes(flux_x, flux_y, compiled)
        if compiled is not None:
            processes, layers, nlat, nlon = flux_x.shape
            out = LayeredTransport(np.empty(flux_x.shape), np.empty((processes, layers - 1, nlat, nlon)))
            compiled.transport(q, flux_x, flux_y, scheme_x == "centred2", scheme_y == "centred2", *out)
            return out

    carried_x = flux_x * _face_value(xp, q, flux_x.sum(axis=0), scheme_x, axis=-1, periodic=True)
    carried_y = flux_y * _face_value(xp, q, flux_y.sum(axis=0), scheme_y, axis=-2, periodic=False)
    # what leaves the layers above the bottom one, which has no face below it
    leaves = (flux_divergence(flux_x[:, :-1], axis=-1, periodic=True)
              + flux_divergence(flux_y[:, :-1], axis=-2, periodic=False))
    upward = xp.cumsum(leaves, axis=1)
    lifted = upward * xp.where(upward.sum(axis=0) > 0, q[1:], q[:-1])
    end = xp.zeros_like(flux_x[:, :1])
    inflow = (xp.concatenate([lifted, end], axis=1) - xp.concatenate([end, lifted], axis=1)
              - flux_divergence(carried_x, axis=-1, periodic=True)
              - flux_divergence(carried_y, axis=-2, periodic=False))
    return LayeredTransport(inflow, upward)


def horizontal_diffusion(q, conductance_x, conductance_y):
    """Net inflow of ``q`` into each cell by diffusion along longitude and latitude.

    ``q`` is ``(..., nlat, nlon)``. ``conductance_x``, ``(..., nlat, nlon)``, and ``conductance_y``, ``(..., nlat + 1,
    nlon)``, are diffusivity times face length over the distance between the cell centres (``len_x / spacing_x`` and
    ``len_y / spacing_y`` of a ``LatLonGrid``), times whatever the storage has beyond the area; not negative, and zero
    on closed faces. That recipe needs a grid without rows on the poles, where both lengths are 0. The three arrays
    broadcast against each other. The rate of change of ``q`` is the inflow over the storage of the cell. The content is
    kept to round-off, and an explicit step up to ``max_stable_dt`` makes no new extremes. Nothing crosses the poles.
    """
    xp = namespace(q, conductance_x, conductance_y)
    _check_conductances(q, conductance_x, conductance_y)
    into_x = conductance_x * (q - xp.roll(q, 1, axis=-1))       # towards the lower index
    into_y = conductance_y[..., 1:-1, :] * (q[..., 1:, :] - q[..., :-1, :])
    pole = xp.zeros_like(into_y, shape=(*into_y.shape[:-2], 1, into_y.shape[-1]))
    return (flux_divergence(into_x, axis=-1, periodic=True)
            + flux_divergence(xp.concatenate([pole, into_y, pole], axis=-2), axis=-2, periodic=False))


def max_stable_dt(storage, conductance_x, conductance_y):
    """The longest explicit step (s) of ``horizontal_diffusion`` in which no cell gives away more than it holds.

    It is the smallest ``storage`` over the sum of the conductances of a cell's four faces, and infinite without an open
    face. The arguments are finite NumPy arrays: the conductances of ``horizontal_diffusion``, and a storage that
    broadcasts to the cells, such as ``cell_measure`` of a ``LatLonGrid``.
    """
    _check_conductances(conductance_x, conductance_x, conductance_y)
    for name, x in (("storage", storage), ("conductance_x", conductance_x), ("conductance_y", conductance_y)):
        if not np.isfinite(x).all():
            raise ValueError(f"{name} must be finite. On a grid with rows on the poles, length over distance is not")
    total = (conductance_x + np.roll(conductance_x, -1, axis=-1)
             + conductance_y[..., 1:, :] + conductance_y[..., :-1, :])
    storage, total = np.broadcast_arrays(storage, total)
    is_open = total > 0
    return float(np.min(storage[is_open] / total[is_open], initial=np.inf))


def _face_value(xp, q, flux, scheme, *, axis, periodic):
    if scheme == "upwind1":
        return upwind_value(q, q, flux, axis=axis, periodic=periodic)
    q = xp.moveaxis(q, axis, -1)
    if periodic:
        value = 0.5 * (xp.roll(q, 1, axis=-1) + q)
    else:
        # The flux through a pole is 0, so its value does not matter.
        value = xp.concatenate([q[..., :1], 0.5 * (q[..., :-1] + q[..., 1:]), q[..., -1:]], axis=-1)
    return xp.moveaxis(value, -1, axis)


def _check_shapes(q, flux_x, flux_y):
    if np.ndim(q) == 3:
        layers, nlat, nlon = q.shape
        processes = np.shape(flux_x)[:1]
        if processes and processes[0] and flux_x.shape == (*processes, layers, nlat, nlon) and (
                np.shape(flux_y) == (*processes, layers, nlat + 1, nlon)):
            return
    raise ValueError("q needs the shape (layer, nlat, nlon), flux_x (process, layer, nlat, nlon) and flux_y (process, "
                     "layer, nlat + 1, nlon), with one process or more; got "
                     f"{np.shape(q)}, {np.shape(flux_x)} and {np.shape(flux_y)}")


def _check_conductances(q, conductance_x, conductance_y):
    nlat, nlon = np.shape(q)[-2:]
    if np.shape(conductance_x)[-2:] != (nlat, nlon) or np.shape(conductance_y)[-2:] != (nlat + 1, nlon):
        raise ValueError(f"with cells of the shape (..., {nlat}, {nlon}), conductance_x needs the shape (..., {nlat}, "
                         f"{nlon}) and conductance_y (..., {nlat + 1}, {nlon}); got {np.shape(conductance_x)} and "
                         f"{np.shape(conductance_y)}")


def _check_fluxes(flux_x, flux_y, compiled):
    if flux_y[..., [0, -1], :].any():
        raise ValueError("flux_y must be 0 at the poles, its first and last row")
    if compiled is None:
        left = np.maximum(*(np.abs(flux.sum(axis=1)).max(axis=(-2, -1)) for flux in (flux_x, flux_y)))
        largest = np.maximum(np.abs(flux_x).max(), np.abs(flux_y).max())
    else:
        left = np.zeros(len(flux_x))
        largest = np.maximum(compiled.sizes(flux_x, left), compiled.sizes(flux_y, left))
    if not np.isfinite(largest):
        raise ValueError("flux_x and flux_y must be finite, on closed faces too: set them to 0 there")
    worst = int(np.argmax(left))
    if left[worst] > 1e-10 * largest:
        raise ValueError(f"the mass fluxes of process {worst} do not cancel over the layers: {left[worst]:.3g} kg s-1 "
                         f"are left on a face, where the largest flux is {largest:.3g} kg s-1. Mass would have to "
                         "cross the bottom")

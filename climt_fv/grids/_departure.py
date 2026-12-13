"""Courant numbers from midpoint-rule departure points (spec §5.6.2).

A sweep's air-mass flux at face k is the mass between the face and its
departure point, under the face-normal wind along the sweep axis. Taking the
swept length as u_k·Δt drops the term ½·u·(∂u/∂x)·Δt² of the departure point
x_d = x_k − u·Δt + ½·u·(∂u/∂x)·Δt² + O(Δt³): an O(Δt²) error per step and so
O(Δt) over a run, whenever the wind varies along the sweep. The midpoint rule

    s_mid = s_k − ½·Δt·w(s_k),    s_d = s_k − Δt·w(s_mid),

with w linear between faces, has an O(Δt³) error per step. The wind is taken
as constant over the step; a time-centred wind (time level n + ½) keeps the
rule second order in time, because s_mid only needs O(Δt²) accuracy.
"""

import numpy as np

from climt_fv._xp import namespace


def midpoint_courant(w, dt, *, axis=-1, periodic):
    """Courant numbers on an axis of equal cells, from midpoint departure points.

    ``w`` is the face-normal wind in cells per unit time, in index direction,
    on the axis's faces (n faces when ``periodic``, n + 1 otherwise; leading
    and trailing dimensions are kept). The result c_k = Δt·w(k − ½Δt·w_k) is
    the distance from face k to its departure point in cells, which on equal
    cells is the swept area over the cell area. On a bounded axis the end
    faces are walls with Courant number 0; the wind given there still enters
    the interpolation for the faces next to them.

    Under JAX the gather indices come from ``floor``, so the result is
    differentiable in ``w`` and ``dt`` away from departure midpoints that land
    exactly on a face."""
    xp = namespace(w, dt)
    W = xp.moveaxis(xp.asarray(w), axis, -1)
    nf = W.shape[-1]
    k = xp.arange(nf, dtype=W.dtype)
    s = k - 0.5 * dt * W  # midpoint position, in face-index units
    if periodic:
        j = xp.floor(s)
        f = s - j
        j0 = j.astype(int) % nf
        j1 = (j0 + 1) % nf
    else:
        s = xp.clip(s, 0.0, nf - 1.0)
        j = xp.minimum(xp.floor(s), nf - 2.0)
        f = s - j
        j0 = j.astype(int)
        j1 = j0 + 1
    w_mid = (1.0 - f) * xp.take_along_axis(W, j0, axis=-1) + f * xp.take_along_axis(W, j1, axis=-1)
    c = dt * w_mid
    if not periodic:
        wall = np.zeros(nf, bool)
        wall[[0, -1]] = True
        c = xp.where(wall, 0.0, c)
    return xp.moveaxis(c, -1, axis)

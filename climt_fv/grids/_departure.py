"""Courant numbers from midpoint-rule departure points (spec §5.6.2).

A sweep's air-mass flux at face k is the mass between the face and its
departure point, under the face-normal wind along the sweep axis. Taking the
swept length as u_k·Δt drops the term ½·u·(∂u/∂x)·Δt² of the departure point
x_d = x_k − u·Δt + ½·u·(∂u/∂x)·Δt² + O(Δt³): an O(Δt²) error per step and so
O(Δt) over a run, whenever the wind varies along the sweep. The midpoint rule

    s_mid = s_k − ½·Δt·w(s_k),    s_d = s_k − Δt·w(s_mid),

has an O(Δt³) error per step if w(s_mid) is exact. The wind between faces is
the cubic through the four faces around s_mid. A straight line between the
two faces bracketing it would err by ½·a(1 − a)·∂²w/∂s² (cells, a the
fraction of a cell from the face to s_mid, ≈ ½·Δt·w): in cells that is
¼·Δt²·W·∂²W/∂x² with W the physical wind, O(Δt²) per step on a fixed grid,
so a split step's air mass drifts at first order in Δt, with a coefficient
∝ Δx. The cubic's error is ≈ a·∂⁴w/∂s⁴/12, a factor ∝ Δx² smaller. The wind
is taken as constant over the step; a time-centred wind (time level n + ½)
keeps the rule second order in time, because s_mid only needs O(Δt²)
accuracy.
"""

import numpy as np

from climt_fv._xp import namespace


def midpoint_courant(w, dt, *, axis=-1, periodic):
    """Courant numbers on an axis of equal cells, from midpoint departure points.

    ``w`` is the face-normal wind in cells per unit time, in index direction,
    on the axis's faces (n faces when ``periodic``, n + 1 otherwise; leading
    and trailing dimensions are kept). The result c_k = Δt·w(k − ½Δt·w_k) is
    the distance from face k to its departure point in cells, which on equal
    cells is the swept area over the cell area; w between faces is the cubic
    through the four faces around the midpoint (linear on a bounded axis of
    fewer than four faces). On a bounded axis the end faces are walls with
    Courant number 0; the wind given there still enters the interpolation for
    the faces near them.

    Under JAX the gather indices come from ``floor``, so the result is
    differentiable in ``w`` and ``dt`` away from departure midpoints that land
    exactly on a face (where it is continuous: the cubics pass through the
    face winds)."""
    xp = namespace(w, dt)
    W = xp.moveaxis(xp.asarray(w), axis, -1)
    nf = W.shape[-1]
    k = xp.arange(nf, dtype=W.dtype)
    s = k - 0.5 * dt * W  # midpoint position, in face-index units
    if not periodic:
        s = xp.clip(s, 0.0, nf - 1.0)
    if not periodic and nf < 4:  # too few faces for the cubic: linear
        j = xp.minimum(xp.floor(s), nf - 2.0)
        f = s - j
        j0 = j.astype(int)
        w_mid = ((1.0 - f) * xp.take_along_axis(W, j0, axis=-1)
                 + f * xp.take_along_axis(W, j0 + 1, axis=-1))
    else:
        # the cubic through faces j − 1, j, j + 1, j + 2, j = floor(s_mid)
        # (shifted to stay on a bounded axis), at t = s_mid − j
        j = xp.floor(s)
        if not periodic:
            j = xp.clip(j, 1.0, nf - 3.0)
        t = s - j
        j0 = j.astype(int)
        idx = [j0 + d for d in (-1, 0, 1, 2)]
        if periodic:
            idx = [i % nf for i in idx]
        lw = (-t * (t - 1.0) * (t - 2.0) / 6.0,
              (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
              -(t + 1.0) * t * (t - 2.0) / 2.0,
              (t + 1.0) * t * (t - 1.0) / 6.0)
        w_mid = sum(l_ * xp.take_along_axis(W, i, axis=-1) for l_, i in zip(lw, idx))
    c = dt * w_mid
    if not periodic:
        wall = np.zeros(nf, bool)
        wall[[0, -1]] = True
        c = xp.where(wall, 0.0, c)
    return xp.moveaxis(c, -1, axis)

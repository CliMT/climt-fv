"""C-grid operators of the shallow-water core (spec §4).

Positions: h and B at centres (ny, nx); u, U and Cu on x-faces (ny, nxu);
v, V and Cv on y-faces (nyv, nx); ζ, q and h_q at corners (nyv, nxu).
Face k lies between cells k − 1 and k on every axis; a bounded axis has
n + 1 faces (0 and n are walls), a periodic one n.

Two two-point averages move fields between centres and faces along one axis:

- ``_to_faces``: face k ← (c[k−1] + c[k])/2. On a bounded axis a wall face
  has one neighbour; the missing one counts as zero (face 0 ← c[0]/2), or,
  with ``existing=True``, the face takes the one cell that exists.
- ``_to_centres``: centre i ← (F[i] + F[i+1])/2, always defined.

With the zero convention the two are adjoint, Σ_faces a·``_to_faces``(b) =
Σ_centres ``_to_centres``(a)·b, which is what makes the energy-conserving PV
flux do no work in a closed basin. This is the symmetry of the averaging
operators, Σ a·avg_x(b) = Σ avg_x(a)·b, that Sadourny (1975, p. 682) uses on a
periodic plane; the zero convention extends it to walls.

Every operator is ``xp``-generic (NumPy or jax.numpy, no in-place writes).
Operators that return u- or v-face tendencies (``pv_flux``, ``viscous``)
return exactly 0 on wall faces, where the normal velocity is held at 0.
"""

import numpy as np

from climt_fv._xp import namespace
from climt_fv.flux import flux_divergence
from climt_fv.shallow_water.params import resolve_phys


# ------------------------------------------------------------------ helpers


def _to_faces(xp, c, axis, periodic, existing=False):
    """Two-point average from centres to faces along ``axis`` (see module doc)."""
    c = xp.moveaxis(c, axis, -1)
    if periodic:
        f = 0.5 * (xp.roll(c, 1, axis=-1) + c)
    else:
        inner = 0.5 * (c[..., :-1] + c[..., 1:])
        w = 1.0 if existing else 0.5
        f = xp.concatenate([w * c[..., :1], inner, w * c[..., -1:]], axis=-1)
    return xp.moveaxis(f, -1, axis)


def _to_centres(xp, f, axis, periodic):
    """Two-point average from faces to centres along ``axis``."""
    f = xp.moveaxis(f, axis, -1)
    if periodic:
        c = 0.5 * (f + xp.roll(f, -1, axis=-1))
    else:
        c = 0.5 * (f[..., :-1] + f[..., 1:])
    return xp.moveaxis(c, -1, axis)


def _diff_to_faces(xp, c, axis, periodic, d):
    """(c[k] − c[k−1])/d on faces; 0 on the wall faces of a bounded axis."""
    c = xp.moveaxis(c, axis, -1)
    if periodic:
        f = (c - xp.roll(c, 1, axis=-1)) / d
    else:
        inner = (c[..., 1:] - c[..., :-1]) / d
        zero = xp.zeros_like(c[..., :1])
        f = xp.concatenate([zero, inner, zero], axis=-1)
    return xp.moveaxis(f, -1, axis)


def _diff_to_faces_ghost(xp, c, axis, periodic, d):
    """(c[k] − c[k−1])/d on faces, with an odd ghost (−c) beyond each wall.

    Wall faces get ±2c/d: face 0 gives 2c[0]/d, face n gives −2c[n−1]/d."""
    c = xp.moveaxis(c, axis, -1)
    if periodic:
        f = (c - xp.roll(c, 1, axis=-1)) / d
    else:
        ext = xp.concatenate([-c[..., :1], c, -c[..., -1:]], axis=-1)
        f = (ext[..., 1:] - ext[..., :-1]) / d
    return xp.moveaxis(f, -1, axis)


def _mask_walls(xp, a, axis, periodic):
    """``a`` with its first and last entries along ``axis`` set to 0 if bounded."""
    if periodic:
        return a
    n = a.shape[axis]
    wall = np.zeros(n, bool)
    wall[[0, -1]] = True
    shape = [1] * a.ndim
    shape[axis] = n
    return xp.where(wall.reshape(shape), 0.0, a)


# ------------------------------------------------------------------ thickness


def h_at_u(h, p):
    """h on x-faces: (h[i−1] + h[i])/2; a wall face takes its one cell."""
    xp = namespace(h)
    return _to_faces(xp, h, -1, p.periodic_x, existing=True)


def h_at_v(h, p):
    """h on y-faces: (h[j−1] + h[j])/2; a wall face takes its one cell."""
    xp = namespace(h)
    return _to_faces(xp, h, -2, p.periodic_y, existing=True)


def h_at_q(h, p):
    """h at corners: mean of the cells that exist around the corner.

    Four cells inside, two on a wall, one in a basin corner. The mean of the
    existing cells is the product of the two one-axis means, each of which
    takes the one existing cell at a wall."""
    xp = namespace(h)
    hx = _to_faces(xp, h, -1, p.periodic_x, existing=True)
    return _to_faces(xp, hx, -2, p.periodic_y, existing=True)


def mass_fluxes(state, p, phys=None):
    """(U, V) = (h_u u, h_v v); h_u = h_v = H when ``p.nonlinear`` is False."""
    if p.nonlinear:
        return h_at_u(state.h, p) * state.u, h_at_v(state.h, p) * state.v
    H = resolve_phys(p, phys).H
    return H * state.u, H * state.v


# ------------------------------------------------------------------ derivatives


def divergence(U, V, p, g):
    """∂U/∂x + ∂V/∂y at centres, (ny, nx), by ``flux_divergence``."""
    return (flux_divergence(U, axis=-1, periodic=p.periodic_x) / g.dx
            + flux_divergence(V, axis=-2, periodic=p.periodic_y) / g.dy)


def corner_vorticity(u, v, p, g):
    """ζ = ∂v/∂x − ∂u/∂y at corners, (nyv, nxu) (spec §4.1).

    Inside, centred differences of the face values. On a wall the derivative
    of the tangential velocity across the wall uses a ghost value:

    - no-slip: the ghost is the adjacent tangential velocity with opposite
      sign (zero tangential velocity on the wall), so ∂v/∂x = 2v[:, 0]/dx on
      the west wall, −2v[:, −1]/dx on the east, ∂u/∂y = 2u[0]/dy on the
      south, −2u[−1]/dy on the north; the other term (the derivative of the
      normal velocity along the wall) is taken from the face values as
      inside;
    - free-slip: ζ = 0 on every wall corner.
    """
    xp = namespace(u, v)
    dvdx = _diff_to_faces_ghost(xp, v, -1, p.periodic_x, g.dx)
    dudy = _diff_to_faces_ghost(xp, u, -2, p.periodic_y, g.dy)
    zeta = dvdx - dudy
    if p.walls == "free-slip":
        zeta = _mask_walls(xp, zeta, -1, p.periodic_x)
        zeta = _mask_walls(xp, zeta, -2, p.periodic_y)
    return zeta


def potential_vorticity(state, p, g, phys=None):
    """q at corners, (nyv, nxu): (f + ζ)/h_q when nonlinear, f/H when linear.

    h_q is ``h_at_q`` (mean of the existing cells around a corner) and ζ is
    ``corner_vorticity`` with the wall rule of ``p.walls``."""
    xp = namespace(state.u, state.v, state.h)
    if p.nonlinear:
        zeta = corner_vorticity(state.u, state.v, p, g)
        return (xp.asarray(g.f_q) + zeta) / h_at_q(state.h, p)
    nyv, nxu = state.v.shape[-2], state.u.shape[-1]
    return xp.broadcast_to(xp.asarray(g.f_q) / resolve_phys(p, phys).H, (nyv, nxu))


def bernoulli(state, p, phys=None):
    """B at centres: g′h + ½(avg_x(u²) + avg_y(v²)) nonlinear, g′h linear.

    Sadourny's (1975, p. 682) H = P + ½(avg_x(u²) + avg_y(v²)), P = g′h."""
    xp = namespace(state.u, state.v, state.h)
    B = resolve_phys(p, phys).gprime * state.h
    if not p.nonlinear:
        return B
    ke = 0.5 * (_to_centres(xp, state.u**2, -1, p.periodic_x)
                + _to_centres(xp, state.v**2, -2, p.periodic_y))
    return B + ke


# ------------------------------------------------------------------ PV flux


def pv_flux(q, U, V, p):
    """PV-flux term (Cu, Cv) on u- and v-faces; du/dt ∋ +Cu, dv/dt ∋ +Cv.

    Sadourny (1975, J. Atmos. Sci. 32, 680–689): the energy-conserving
    scheme is his eq. (3), the potential-enstrophy-conserving scheme his
    eq. (4) (checked against the original, 2026-12-14). With ``avg_x`` and
    ``avg_y`` the two-point averages along x and y between faces/corners and
    centres (zero for a face that does not exist beyond a wall):

        energy, eq. (3):    Cu = + avg_y( q · avg_x(V) )
                            Cv = − avg_x( q · avg_y(U) )
        enstrophy, eq. (4): Cu = + avg_y(q) · avg_y(avg_x(V))
                            Cv = − avg_x(q) · avg_x(avg_y(U))

    His η is our q, his P (the geopotential g′h) our h up to the factor g′,
    and his U = avg_x(P)·u, V = avg_y(P)·v our mass fluxes. He takes f = 0
    on a doubly periodic plane; f in q and the wall rules here are ours.

    In the linear f-plane case q = f/H and (U, V) = H(u, v), so Cu = +f v̄,
    Cv = −f ū: du/dt = +f v, dv/dt = −f u. The energy form does no work,
    Σ U·Cu + Σ V·Cv = 0, because avg_x(V)·q·avg_y(U) appears with opposite
    signs once each average is moved onto the other factor (the averages are
    adjoint). The enstrophy form conserves Σ h_q q²/2 on a doubly periodic
    grid. Wall faces return exactly 0.
    """
    xp = namespace(q, U, V)
    Vq = _to_faces(xp, V, -1, p.periodic_x)  # V at corners
    Uq = _to_faces(xp, U, -2, p.periodic_y)  # U at corners
    if p.pv_scheme == "energy":
        Cu = _to_centres(xp, q * Vq, -2, p.periodic_y)
        Cv = -_to_centres(xp, q * Uq, -1, p.periodic_x)
    else:
        Cu = _to_centres(xp, q, -2, p.periodic_y) * _to_centres(xp, Vq, -2, p.periodic_y)
        Cv = -_to_centres(xp, q, -1, p.periodic_x) * _to_centres(xp, Uq, -1, p.periodic_x)
    Cu = _mask_walls(xp, Cu, -1, p.periodic_x)
    Cv = _mask_walls(xp, Cv, -2, p.periodic_y)
    return Cu, Cv


# ------------------------------------------------------------------ viscosity


def viscous(u, v, p, g, phys=None):
    """Laplacian viscosity A∇²u in vector-invariant form (spec §4.4).

    ∇²u = ∇(∇·u) − k × ∇ζ, as in MITgcm:

        Vu = A(∂D/∂x − ∂ζ/∂y),   Vv = A(∂D/∂y + ∂ζ/∂x),

    D = ∂u/∂x + ∂v/∂y at centres, ζ = ``corner_vorticity`` at corners, so
    the wall condition enters only through ζ on wall corners. Wall faces
    return exactly 0."""
    xp = namespace(u, v)
    D = divergence(u, v, p, g)
    zeta = corner_vorticity(u, v, p, g)
    dDdx = _diff_to_faces(xp, D, -1, p.periodic_x, g.dx)
    dDdy = _diff_to_faces(xp, D, -2, p.periodic_y, g.dy)
    dzdy = flux_divergence(zeta, axis=-2, periodic=p.periodic_y) / g.dy
    dzdx = flux_divergence(zeta, axis=-1, periodic=p.periodic_x) / g.dx
    A = resolve_phys(p, phys).A
    Vu = _mask_walls(xp, A * (dDdx - dzdy), -1, p.periodic_x)
    Vv = _mask_walls(xp, A * (dDdy + dzdx), -2, p.periodic_y)
    return Vu, Vv

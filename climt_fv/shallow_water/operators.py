"""Terms of the shallow-water equations on a C grid (spec §4).

Positions: h and B at centres (ny, nx); u, U and Cu on x-faces (ny, nxu);
v, V and Cv on y-faces (nyv, nx); ζ, q and h_q at corners (nyv, nxu).
Face k lies between cells k − 1 and k on every axis; a bounded axis has
n + 1 faces (0 and n are walls), a periodic one n.

The averages, derivatives, PV flux and viscosity are those of
``climt_fv.cgrid`` on a uniform grid, with the wall rule and PV scheme of
``p``. Its docstrings give the formulas and the wall conventions. Every
function is ``xp``-generic (NumPy or jax.numpy, no in-place writes).
"""

from climt_fv import cgrid
from climt_fv._xp import namespace
from climt_fv.shallow_water.params import _cgrid_metrics, resolve_phys


# ------------------------------------------------------------------ thickness


def h_at_u(h, p):
    """h on x-faces: (h[i−1] + h[i])/2; a wall face takes its one cell."""
    return cgrid.to_faces(h, -1, _cgrid_metrics(p), existing=True)


def h_at_v(h, p):
    """h on y-faces: (h[j−1] + h[j])/2; a wall face takes its one cell."""
    return cgrid.to_faces(h, -2, _cgrid_metrics(p), existing=True)


def h_at_q(h, p):
    """h at corners: mean of the cells that exist around the corner.

    Four cells inside, two on a wall, one in a basin corner. The mean of the
    existing cells is the product of the two one-axis means, each of which
    takes the one existing cell at a wall."""
    return h_at_v(h_at_u(h, p), p)


def mass_fluxes(state, p, phys=None):
    """(U, V) = (h_u u, h_v v); h_u = h_v = H when ``p.nonlinear`` is False."""
    if p.nonlinear:
        return h_at_u(state.h, p) * state.u, h_at_v(state.h, p) * state.v
    H = resolve_phys(p, phys).H
    return H * state.u, H * state.v


# ------------------------------------------------------------------ derivatives


def divergence(U, V, p, g):
    """∂U/∂x + ∂V/∂y at centres, (ny, nx)."""
    return cgrid.divergence(U, V, g.metrics)


def corner_vorticity(u, v, p, g):
    """ζ = ∂v/∂x − ∂u/∂y at corners, (nyv, nxu), with the wall rule of
    ``p.walls`` (spec §4.1, ``cgrid.corner_vorticity``)."""
    return cgrid.corner_vorticity(u, v, g.metrics, walls=p.walls)


def potential_vorticity(state, p, g, phys=None):
    """q at corners, (nyv, nxu): (f + ζ)/h_q when nonlinear, f/H when linear.

    h_q is ``h_at_q`` (mean of the existing cells around a corner) and ζ is
    ``corner_vorticity`` with the wall rule of ``p.walls``."""
    H = resolve_phys(p, phys).H
    xp = namespace(state.u, state.v, state.h, H)
    if p.nonlinear:
        zeta = corner_vorticity(state.u, state.v, p, g)
        return (xp.asarray(g.f_q) + zeta) / h_at_q(state.h, p)
    nyv, nxu = state.v.shape[-2], state.u.shape[-1]
    return xp.broadcast_to(xp.asarray(g.f_q) / H, (nyv, nxu))


def bernoulli(state, p, phys=None):
    """B at centres: g′h + ½(avg_x(u²) + avg_y(v²)) nonlinear, g′h linear.

    Sadourny's (1975, p. 682) H = P + ½(avg_x(u²) + avg_y(v²)), P = g′h."""
    gprime = resolve_phys(p, phys).gprime
    namespace(state.u, state.v, state.h, gprime)  # the float64 check, on the linear path too
    B = gprime * state.h
    if not p.nonlinear:
        return B
    return B + cgrid.kinetic_energy(state.u, state.v, _cgrid_metrics(p))


# ------------------------------------------------------------------ PV flux


def pv_flux(q, U, V, p):
    """PV-flux term (Cu, Cv) on u- and v-faces, with the scheme ``p.pv_scheme``;
    du/dt ∋ +Cu, dv/dt ∋ +Cv (``cgrid.pv_flux``, Sadourny 1975).

    In the linear f-plane case q = f/H and (U, V) = H(u, v), so Cu = +f v̄,
    Cv = −f ū: du/dt = +f v, dv/dt = −f u."""
    return cgrid.pv_flux(q, U, V, _cgrid_metrics(p), p.pv_scheme)


# ------------------------------------------------------------------ viscosity


def viscous(u, v, p, g, phys=None):
    """Laplacian viscosity A∇²u on u- and v-faces, with the wall rule of
    ``p.walls`` (spec §4.4, ``cgrid.laplacian_vector``)."""
    return cgrid.laplacian_vector(u, v, g.metrics, resolve_phys(p, phys).A, walls=p.walls)

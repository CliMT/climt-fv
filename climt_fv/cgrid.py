"""C-grid operators with metrics, for Cartesian and latitude-longitude grids (dycore spec §8).

Positions: scalars at centres (…, ny, nx); u, U and C_u on x-faces (…, ny, nxu); v, V and C_v on y-faces
(…, nyv, nx); ζ and q at corners (…, nyv, nxu). Face k lies between cells k − 1 and k on every axis; a bounded axis
has n + 1 faces (0 and n are walls, or poles), a periodic one n. ``axis`` is −1 (x) or −2 (y).

Velocities are physical: u eastward and v northward on the sphere, toward increasing index on a Cartesian grid. Rows
may run north-first, so every y-difference is multiplied by ``CGridMetrics.sign_y``.

Two two-point averages move fields between centres and faces along one axis:

- ``to_faces``: face k ← (c[k−1] + c[k])/2. On a bounded axis an end face has one neighbour; the missing one counts as
  zero (face 0 ← c[0]/2), or, with ``existing=True``, the face takes the one cell that exists.
- ``to_centres``: centre i ← (F[i] + F[i+1])/2, always defined.

With the zero convention the two are adjoint, Σ_faces a·``to_faces``(b) = Σ_centres ``to_centres``(a)·b, which is what
makes the energy-conserving PV flux do no work in a closed domain. This is the symmetry of the averaging operators,
Σ a·avg_x(b) = Σ avg_x(a)·b, that Sadourny (1975, J. Atmos. Sci. 32, p. 682) uses on a periodic plane; the zero
convention extends it to walls and poles.

``grad_to_faces``, ``pv_flux`` and ``laplacian_vector`` return exactly 0 on wall and polar faces, where the normal
velocity is held at 0; ``to_faces`` returns the averages above there.

Coasts: with ``CGridMetrics.cartesian(..., wet=mask)`` a face beside a land cell is closed, as one in a wall is. The
operators count velocities and fluxes on closed faces as 0, use no value from land, and return 0 on both. So what a
field holds there does not matter, as long as it is finite. The averages ``to_faces`` and ``to_centres`` know nothing of
coasts. ``close_faces`` closes the faces of anything else, such as a stress.

Every operator is ``xp``-generic (NumPy or jax.numpy, no in-place writes).
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv._xp import namespace
from climt_fv.flux import flux_divergence
from climt_fv.stencil import check_wet, open_faces


class CGridMetrics(NamedTuple):
    """Topology, row order, lengths and areas of a C grid; made by ``cartesian`` or ``latlon``.

    Lengths are in m and areas in m² (for a grid of radius 1: per r and per r²). They are scalars or arrays that
    broadcast against the fields at their position, with a leading level axis if the grid has one radius per level.
    The three flags choose code paths, so under ``jax.jit`` they must stay Python bools: build the metrics inside the
    jitted function or close over them; don't pass them as an argument.

    ``area`` is that of a cell. ``len_u`` and ``len_v`` are the lengths of the x-face and of the y-face; ``dist_u``
    and ``dist_v`` the distances between the centres either side of them. ``corner_area`` is the area that the
    circulation of a corner encloses; at a pole it is one cell's share of the polar cap that ends at the first row of
    centres. ``len_v`` and ``dist_v`` are 0 at the poles.

    The last four say where the coasts are, and are None without any: NumPy arrays, constants under ``jax.jit``."""

    periodic_x: bool
    periodic_y: bool
    poles: bool  # the ends of y are poles, not walls
    sign_y: float  # +1 if rows run northward, −1 if they run north-first
    area: Any
    len_u: Any
    len_v: Any
    dist_u: Any
    dist_v: Any
    corner_area: Any
    wet: Any = None  # cells, bool
    open_u: Any = None  # x-faces with wet cells on both sides, bool
    open_v: Any = None  # y-faces, likewise
    wet_corners: Any = None  # how many of the four cells around a corner are wet; those beyond a wall are not

    @classmethod
    def cartesian(cls, dx, dy, periodic_x, periodic_y, wet=None):
        """Metrics of a uniform grid of spacing ``dx``, ``dy``; an axis that is not periodic ends in walls.

        ``wet``, of shape (ny, nx), is True (or 1) for wet cells and False (or 0) for land, the same on all levels."""
        m = cls(periodic_x, periodic_y, False, 1.0, area=dx * dy, len_u=dy, len_v=dx, dist_u=dx, dist_v=dy,
                corner_area=dx * dy)
        if wet is None:
            return m
        wet = check_wet(wet)
        if wet.ndim != 2:
            raise ValueError(f"the mask of wet cells needs two axes, (ny, nx); got the shape {wet.shape}")
        return m._replace(wet=wet, open_u=open_faces(wet, -1, periodic=periodic_x),
                          open_v=open_faces(wet, -2, periodic=periodic_y),
                          wet_corners=_sum_around_corners(wet.astype(float), m).astype(int))

    @classmethod
    def latlon(cls, grid):
        """Metrics of a ``LatLonGrid``. Use the sampling "dh" for models.

        On "gl" ``kinetic_energy`` is wrong by up to a quarter in the row next to each pole, and the errors of its
        gradient and of ``laplacian_vector`` in the rows nearest the poles can grow in proportion to L; their
        docstrings give numbers. "dh", whose polar row is centred midway between the pole and the row's other edge,
        has neither defect.

        Raises ValueError if a row of centres lies on a pole: its zonal spacing is 0, so the zonal gradient and the
        vorticity of the polar cap it bounds are 0/0."""
        cos_c, sin_c = np.cos(grid.lat), np.sin(grid.lat)
        if np.any(cos_c < 1e-12):
            raise ValueError(
                "the C-grid operators need a grid with no row of centres on a pole, where the zonal spacing is 0 "
                '(as with the samplings "mw" and "mwss"); use the sampling "dh" ("gl" is accepted, but inaccurate '
                "next to the poles)")
        r, dlon = grid.radius, 2 * np.pi / grid.nlon
        sign_y = -1.0 if grid.north_first else 1.0
        dphi = np.concatenate([[0.0], np.abs(np.diff(grid.lat)), [0.0]])
        # A corner's circulation ends at the rows of centres either side, or at the pole.
        dsin = np.abs(np.diff(np.concatenate([[-sign_y], sin_c, [sign_y]])))
        return cls(True, False, True, sign_y, area=grid.cell_measure, len_u=grid.len_x, len_v=grid.len_y,
                   dist_u=r * cos_c[:, None] * dlon, dist_v=r * dphi[:, None], corner_area=r**2 * dlon * dsin[:, None])


# ------------------------------------------------------------------ helpers


def _periodic(axis, m):
    if axis not in (-1, -2):
        raise ValueError(f"axis must be -1 (x) or -2 (y), got {axis!r}")
    return m.periodic_x if axis == -1 else m.periodic_y


def _nonzero(xp, d):
    """``d`` with 1 for 0, for dividing results that are masked afterwards: gradients through them stay finite."""
    return xp.where(d == 0.0, 1.0, d)


def _diff_to_faces(xp, c, axis, m, ghost):
    """c[k] − c[k−1] on faces in index order. Beyond the ends of a bounded axis lies ``ghost`` times the end value:
    1 gives 0 on the end faces, −1 gives ±2c, 0 gives ±c."""
    c = xp.moveaxis(c, axis, -1)
    if _periodic(axis, m):
        f = c - xp.roll(c, 1, axis=-1)
    else:
        ext = xp.concatenate([ghost * c[..., :1], c, ghost * c[..., -1:]], axis=-1)
        f = ext[..., 1:] - ext[..., :-1]
    return xp.moveaxis(f, -1, axis)


def _ends(a, axis):
    """Boolean mask of the first and last entries of ``a`` along ``axis``, broadcastable against ``a``."""
    n = a.shape[axis]
    ends = np.zeros(n, bool)
    ends[[0, -1]] = True
    shape = [1] * a.ndim
    shape[axis] = n
    return ends.reshape(shape)


def mask_walls(a, axis, m):
    """``a`` with its first and last entries along ``axis`` set to 0 if the axis is bounded, by walls or poles."""
    if _periodic(axis, m):
        return a
    return namespace(a).where(_ends(a, axis), 0.0, a)


def close_faces(a, axis, m):
    """``a`` on the faces along ``axis``, with 0 on all that are closed: in walls, at poles and beside land."""
    if m.wet is None:
        return mask_walls(a, axis, m)
    _periodic(axis, m)  # the check of the axis
    return namespace(a).where(m.open_u if axis == -1 else m.open_v, a, 0.0)


def _close_coasts(a, axis, m):
    """``close_faces`` if there are coasts; without, ``a`` as it is, whatever it has on the walls."""
    return a if m.wet is None else close_faces(a, axis, m)


# ------------------------------------------------------------------ averages


def to_faces(c, axis, m, existing=False):
    """Two-point average from centres to faces along ``axis``; the module docstring gives the end faces."""
    xp = namespace(c)
    periodic = _periodic(axis, m)
    c = xp.moveaxis(c, axis, -1)
    if periodic:
        f = 0.5 * (xp.roll(c, 1, axis=-1) + c)
    else:
        inner = 0.5 * (c[..., :-1] + c[..., 1:])
        w = 1.0 if existing else 0.5
        f = xp.concatenate([w * c[..., :1], inner, w * c[..., -1:]], axis=-1)
    return xp.moveaxis(f, -1, axis)


def to_centres(f, axis, m):
    """Two-point average from faces to centres along ``axis``."""
    xp = namespace(f)
    periodic = _periodic(axis, m)
    f = xp.moveaxis(f, axis, -1)
    if periodic:
        c = 0.5 * (f + xp.roll(f, -1, axis=-1))
    else:
        c = 0.5 * (f[..., :-1] + f[..., 1:])
    return xp.moveaxis(c, -1, axis)


def _sum_around_corners(c, m):
    """The sum of the four cells around each corner; a cell beyond a wall counts as 0."""
    return 4.0 * to_faces(to_faces(c, -1, m), -2, m)


def to_corners(c, m):
    """The mean of the wet cells around each corner: four inside, two on a straight wall or coast.

    At a corner without any it is 0, so guard a division by it: there all faces around are closed, and what stands at
    the corner does not matter as long as it is finite."""
    if m.wet is None:
        return to_faces(to_faces(c, -1, m, existing=True), -2, m, existing=True)
    return _sum_around_corners(namespace(c).where(m.wet, c, 0.0), m) / np.maximum(m.wet_corners, 1)


# ------------------------------------------------------------------ derivatives


def grad_to_faces(c, axis, m):
    """∂c/∂x (``axis`` −1) or ∂c/∂y (−2) on faces; 0 on closed faces: walls, poles and coasts."""
    xp = namespace(c, *m)
    d = _close_coasts(_diff_to_faces(xp, c, axis, m, ghost=1.0), axis, m)
    if axis == -1:
        return d / m.dist_u
    return m.sign_y * d / _nonzero(xp, m.dist_v)


def divergence(U, V, m):
    """∇·(U, V) at centres: the net outflow through the four faces over the cell area."""
    namespace(U, V, *m)  # the float64 check, before the product with a float64 metric hides a float32 input
    U, V = _close_coasts(U, -1, m), _close_coasts(V, -2, m)
    return (flux_divergence(U * m.len_u, axis=-1, periodic=m.periodic_x)
            + m.sign_y * flux_divergence(V * m.len_v, axis=-2, periodic=m.periodic_y)) / m.area


def corner_vorticity(u, v, m, *, walls="no-slip"):
    """ζ = k·∇×(u, v) at corners: the circulation of (u·dist_u, v·dist_v) around each corner over ``corner_area``.

    On a wall the derivative of the tangential velocity across the wall uses a ghost value:

    - ``walls="no-slip"``: the ghost is the adjacent tangential velocity with opposite sign (zero tangential velocity
      on the wall), so ∂v/∂x = 2v[:, 0]/dx on the west wall, −2v[:, −1]/dx on the east, ∂u/∂y = 2u[0]/dy on the south,
      −2u[−1]/dy on the north; the other term (the derivative of the normal velocity along the wall) is taken from the
      face values as inside;
    - ``walls="free-slip"``: ζ = 0 on every wall corner.

    Beside coasts the same rules hold at every corner that has land around it. ζ there is the circulation of the
    velocities on open faces over ``corner_area``, times 2 with "no-slip" and times 0 with "free-slip". Along a
    straight coast that is the rule above, v − (−v) = 2v. At a headland, with one land cell, both derivatives lack the
    velocity on one side, and both are doubled.

    Neither rule applies at a pole. There ζ is the circulation of the adjacent row's u around the polar cap over the
    cap's area, one value for every corner of the pole: positive for eastward flow at the north pole, negative at the
    south."""
    if walls not in ("no-slip", "free-slip"):
        raise ValueError(f'walls must be "no-slip" or "free-slip", got {walls!r}')
    xp = namespace(u, v, *m)
    if m.wet is not None:
        dv = _diff_to_faces(xp, close_faces(v, -2, m) * m.dist_v, -1, m, ghost=0.0)
        du = _diff_to_faces(xp, close_faces(u, -1, m) * m.dist_u, -2, m, ghost=0.0)
        slip = np.where(m.wet_corners == 4, 1.0, 2.0 if walls == "no-slip" else 0.0)
        return slip * (dv - m.sign_y * du) / m.corner_area
    dv = _diff_to_faces(xp, v * m.dist_v, -1, m, ghost=-1.0)
    du = _diff_to_faces(xp, u * m.dist_u, -2, m, ghost=0.0 if m.poles else -1.0)
    circulation = dv - m.sign_y * du
    if m.poles:
        # Each polar corner has one cell's share of the cap's circulation; the zonal mean gives them all the same.
        cap = xp.mean(circulation, axis=-1, keepdims=True)
        circulation = xp.where(_ends(circulation, -2), cap, circulation)
    zeta = circulation / m.corner_area
    if walls == "free-slip":
        zeta = mask_walls(zeta, -1, m)
        if not m.poles:
            zeta = mask_walls(zeta, -2, m)
    return zeta


# ------------------------------------------------------------------ momentum terms


def kinetic_energy(u, v, m):
    """Kinetic energy per unit mass at centres: ½[avg_x(u²·len_u·dist_u) + avg_y(v²·len_v·dist_v)]/area.

    On a uniform grid this is Sadourny's (1975, p. 682) ½(avg_x(u²) + avg_y(v²)). The metrics are inside the averages
    so that its gradient cancels the kinetic energy that ``divergence`` moves with the mass.

    On a "gl" grid the row next to each pole weights u² by 1.25 and v² by 0.81 at any L, where a consistent average
    has 1. For steady flow over the pole at speed U, whose exact tendency is 0, this gives a spurious du/dt there that
    grows with L: 3.0, 5.9 and 11.7 U²/r at L = 32, 64 and 128, against 0.07, 0.03 and 0.02 U²/r on "dh", where the
    weights are within 1e-3 of 1. Rescaling the "gl" weights to 1 would break the energy conservation."""
    namespace(u, v, *m)  # the float64 check, before the product with a float64 metric hides a float32 input
    u, v = _close_coasts(u, -1, m), _close_coasts(v, -2, m)
    return 0.5 * (to_centres(u**2 * (m.len_u * m.dist_u), -1, m)
                  + to_centres(v**2 * (m.len_v * m.dist_v), -2, m)) / m.area


def pv_flux(q, U, V, m, scheme):
    """PV-flux term (C_u, C_v) on u- and v-faces; du/dt ∋ +C_u, dv/dt ∋ +C_v.

    Sadourny (1975, J. Atmos. Sci. 32, 680–689): the energy-conserving scheme is his eq. (3), the
    potential-enstrophy-conserving scheme his eq. (4) (checked against the original, 2026-12-14). With ``avg_x`` and
    ``avg_y`` the two-point averages along x and y between faces/corners and centres (zero for a face that does not
    exist beyond a wall), and U, V the mass fluxes per unit length of face:

        scheme "energy", eq. (3):    C_u = + avg_y( q · avg_x(V·len_v) ) / dist_u
                                     C_v = − avg_x( q · avg_y(U·len_u) ) / dist_v
        scheme "enstrophy", eq. (4): C_u = + avg_y(q) · avg_y(avg_x(V·len_v)) / dist_u
                                     C_v = − avg_x(q) · avg_x(avg_y(U·len_u)) / dist_v

    His η is our q, his P our mass per unit area up to a constant factor, and his U = avg_x(P)·u, V = avg_y(P)·v our
    mass fluxes. He takes f = 0 on a doubly periodic plane; f in q, the walls and the metrics are ours.

    For uniform q on a uniform grid C_u = +q V̄ and C_v = −q Ū. The energy form does no work,
    Σ len_u·dist_u·U·C_u + Σ len_v·dist_v·V·C_v = 0, because avg_x(V·len_v)·q·avg_y(U·len_u) appears with opposite
    signs once each average is moved onto the other factor (the averages are adjoint). The enstrophy form conserves
    potential enstrophy on a doubly periodic uniform grid. Beside coasts the energy form still does no work; the
    enstrophy form makes no promise there."""
    if scheme not in ("energy", "enstrophy"):
        raise ValueError(f'scheme must be "energy" or "enstrophy", got {scheme!r}')
    xp = namespace(q, U, V, *m)
    U, V = _close_coasts(U, -1, m), _close_coasts(V, -2, m)
    Vq = to_faces(V * m.len_v, -1, m)  # northward transport at corners
    Uq = to_faces(U * m.len_u, -2, m)  # eastward transport at corners
    if scheme == "energy":
        Cu = to_centres(q * Vq, -2, m)
        Cv = -to_centres(q * Uq, -1, m)
    else:
        Cu = to_centres(q, -2, m) * to_centres(Vq, -2, m)
        Cv = -to_centres(q, -1, m) * to_centres(Uq, -1, m)
    return close_faces(Cu / m.dist_u, -1, m), close_faces(Cv / _nonzero(xp, m.dist_v), -2, m)


def laplacian_vector(u, v, m, A, *, walls="no-slip"):
    """A∇²(u, v) on u- and v-faces in vector-invariant form, for a uniform viscosity ``A`` (m² s⁻¹).

    ∇²u is ∇(∇·u) + k × ∇ζ, with k × ∇ζ = (−∂ζ/∂y, ∂ζ/∂x), as in MITgcm. On a sphere this is one of
    several vector Laplacians: it damps solid-body rotation at the rate 2A/r², which a viscosity made from the stress
    tensor leaves alone. In components:

        V_u = A(∂D/∂x − ∂ζ/∂y),   V_v = A(∂D/∂y + ∂ζ/∂x),

    D = ``divergence``(u, v) at centres, ζ = ``corner_vorticity`` at corners, so the wall condition (``walls``) enters
    only through ζ on wall corners and, beside coasts, on corners with land around them. ζ is differenced along each
    face, over ``len_u`` and ``len_v``. On a uniform grid with walls or coasts, this viscosity can only take energy out:
    Σ (u V_u + v V_v) = −A (Σ D² + Σ ζ²/s), with s = 2 on "no-slip" corners and 1 elsewhere.

    On a "gl" grid the error in the rows nearest the poles can grow with L: for the rotational flow of streamfunction
    U r cos²φ cos 2λ it reaches 26, 51 and 102 AU/r² at L = 32, 64 and 128. On "dh" it does not grow (0.46, 0.23 and
    0.11 for that flow), but in the row next to the pole it does not vanish for every flow: it stays at 0.5 AU/r² for
    solid rotation at speed U about an equatorial axis, and at 9.8 AU/r² for the streamfunction U r cos³φ cos 3λ."""
    xp = namespace(u, v, A, *m)
    D = divergence(u, v, m)
    zeta = corner_vorticity(u, v, m, walls=walls)
    dzdy = m.sign_y * flux_divergence(zeta, axis=-2, periodic=m.periodic_y) / m.len_u
    dzdx = flux_divergence(zeta, axis=-1, periodic=m.periodic_x) / _nonzero(xp, m.len_v)
    Vu = close_faces(A * (grad_to_faces(D, -1, m) - dzdy), -1, m)
    Vv = close_faces(A * (grad_to_faces(D, -2, m) + dzdx), -2, m)
    return Vu, Vv

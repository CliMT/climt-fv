"""Advection of mass and momentum on the sphere that conserves angular momentum (docs/sphere_gate.md).

The eastward wind is carried as the angular momentum per unit mass, a = R (u + Omega R), with R = r cos(phi) the
distance from the axis. Everything that changes it is a flux from cell to cell or the caller's pressure, so its sum
over the globe changes by the caller's torque alone.

Positions, for arrays (..., ny, nx) on the rows of a :class:`Rows`, the first one in the south: the mass of a cell and p
at centres; u on the west face of its cell, (..., ny, nx); v on the ny - 1 row edges between the poles. "Mass" is any
amount per cell: of water in one layer, or of air in many. The equations are

    d(mass)/dt     = - outflow(F, G)
    d(mass_u a)/dt = advect(...).angular_momentum + smooth(torque)
    mass_v dv/dt   = advect(...).v_momentum + smooth(advect(...).turning + force)

with mass_u and mass_v the means of two cells, (F, G) = ``mass_fluxes(...)``, (torque, force) = ``push(...)`` and
``smooth`` the polar filter. The filter acts on the winds that carry mass and on mass times acceleration: then its work
cancels, and so does the torque. In space the kinetic energy changes by the work of ``push`` and by minus the sum of
``Advection.removed``, to round-off.

Every operator runs on NumPy and JAX, without in-place writes. The radius may be traced, or one per level (nz, 1, 1).
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv._xp import namespace
from climt_fv.filters import polar_filter


_LEAST_SIZE = 1e-150


class Rows(NamedTuple):
    """The rows of cells of a latitude-longitude grid; made by :meth:`of`.

    ``grid``, ``lat_cut``, ``dphi`` and ``dlam`` are static under ``jit``: build a ``Rows`` inside the jitted function,
    don't pass it as an argument. ``dx`` is the distance between cell centres along a row, ``dy`` that between rows."""

    grid: Any
    lat_cut: float
    dphi: float
    dlam: float
    R: Any          # distance of the row from the axis, m
    dx: Any         # m
    dy: Any         # m
    area: Any       # dx dy, m2

    @classmethod
    def of(cls, grid, radius, lat_cut):
        """The rows of ``grid``, a ``LatLonGrid`` of radius 1, on a planet of ``radius`` m. ``lat_cut`` is where the
        polar filter starts, in radians.

        Raises ValueError unless there are at least 4 rows of equal width, the first one in the south, and at least 4
        columns."""
        namespace(radius)               # refuses single precision, which the products below would hide
        n = grid.nlat
        dphi, dlam = np.pi / n, 2 * np.pi / grid.nlon
        if n < 4 or grid.nlon < 4:
            raise ValueError(f"the grid needs at least 4 rows and 4 columns, got {n} and {grid.nlon}")
        if not np.allclose(grid.lat, (np.arange(n) + .5) * dphi - np.pi / 2, rtol=0, atol=1e-10):
            raise ValueError("the rows of the grid must have equal widths and run from south to north, with centres at "
                             "-90 + (j + 1/2) 180/ny degrees: make it with LatLonGrid.from_latitudes")
        R = radius * np.cos(grid.lat)[:, None]
        dx, dy = R * dlam, radius * dphi
        return cls(grid, lat_cut, dphi, dlam, R, dx, dy, dx * dy)

    def smooth(self, q):
        """The polar filter, for q on the ny rows of cells or on the ny - 1 row edges between the poles."""
        if q.shape[-2] == self.grid.nlat:
            return polar_filter(q, self.grid, lat_cut=self.lat_cut)
        return polar_filter(with_zeros(q), self.grid, lat_cut=self.lat_cut)[..., 1:-1, :]


class Advection(NamedTuple):
    """What the flow brings; ``advect`` makes it."""

    angular_momentum: Any   # rate of change of mass_u a, kg m2/s2
    v_momentum: Any         # rate of change of mass_v v at fixed mass_v, kg m/s2
    turning: Any            # force on v from curvature, rotation and the poles, kg m/s2; filter it with the pressure's
    removed: Any            # kinetic energy that the upwind part removes, per cell, W


# ------------------------------------------------------------------ helpers


def _west(q):
    return namespace(q).roll(q, 1, -1)


def _east(q):
    return namespace(q).roll(q, -1, -1)


def _diff(q):
    """Differences between neighbouring rows."""
    return q[..., 1:, :] - q[..., :-1, :]


def _mean(q):
    """Means of neighbouring rows."""
    return .5 * (q[..., 1:, :] + q[..., :-1, :])


def _ends(q):
    """The first and the last row."""
    return q[..., np.array([0, -1]), :]


def with_zeros(q, rows=1):
    """q with ``rows`` rows of zeros before the first and after the last row: with one, a field on the row edges
    between the poles gets its value at the poles."""
    xp = namespace(q)
    zero = xp.zeros(q.shape[:-2] + (rows, q.shape[-1]))
    return xp.concatenate([zero, q, zero], axis=-2)


def _third_difference(q_2w, q_w, q, q_e):
    """At the face between q_w and q; 0 for a parabola. Times |flux|/12 it is the part of a third-order upwind flux that
    damps (Wicker and Skamarock 2002)."""
    return q_e - q_2w - 3 * (q - q_w)


def _corners_to_cells(q):
    """An amount per corner between the poles, a quarter to each cell around it."""
    q = with_zeros(q)
    q = q[..., 1:, :] + q[..., :-1, :]
    return .25 * (q + _east(q))


# ------------------------------------------------------------------ mass


def u_mass(mass):
    """Mass of the u-cells: the mean of the cells west and east."""
    return .5 * (mass + _west(mass))


def v_mass(mass):
    """Mass of the v-cells between the poles: the mean of the cells south and north."""
    return _mean(mass)


def mass_fluxes(mass, u, v, rows):
    """(F, G) in kg/s, carried by the filtered winds: eastward through the west faces, (..., ny, nx), and northward
    through all ny + 1 row edges, 0 at the poles."""
    F = u_mass(mass) * rows.smooth(u) / rows.dx
    return F, with_zeros(v_mass(mass) * rows.smooth(v) / rows.dy)


def outflow(F, G):
    """Net outflow of each cell, kg/s."""
    return _east(F) - F + _diff(G)


# ------------------------------------------------------------------ momentum


def push(mass, p, rows):
    """(torque, force) of a potential p (J/kg), such as g times the height of a water surface: -mass_u dp/dlambda on
    mass_u a, and -mass_v dp/dy on mass_v v. Filter both."""
    return -u_mass(mass) * (p - _west(p)) / rows.dlam, -v_mass(mass) * _diff(p) / rows.dy


def _advect_a(mass, u, F, G, omega, rows, upwind):
    """(rate of mass_u a, u's share of the turning of v times dy, per cell and unit mass, energy removed)."""
    R, a = rows.R, rows.R * (u + omega * rows.R)
    R1, R2 = R[..., :-1, :], R[..., 1:, :]
    u_mean, R_mean = _mean(u), .5 * (R1 + R2)
    # The face value of a between rows sets the force on v whose work cancels that of this flux.
    carried = R1 * R2 * (u_mean / R_mean + omega)
    turning = (R2 - R1) * (u_mean**2 / R_mean + 2 * omega * u_mean)
    F_c, G_c = .5 * (F + _east(F)), .5 * (G + _west(G))[..., 1:-1, :]
    flux_x, flux_y = F_c * .5 * (a + _east(a)), G_c * carried

    # Flow over a pole must not be pushed in the row next to it. This flux adds no torque and does no work.
    xp = namespace(mass, u, F, G, omega, R)
    polar = np.zeros((rows.grid.nlat, 1))
    polar[[0, -1]] = 1.
    depth = xp.mean(mass, axis=-1, keepdims=True) / rows.area
    flux_x = flux_x - polar * depth * R**2 * (u**2 + u * _east(u) + _east(u)**2) / 6

    removed = xp.zeros(F.shape)
    if upwind:
        spin = u / R                                    # along a row, rigid rotation is a constant spin
        along = _third_difference(_west(spin), spin, _east(spin), _east(_east(spin)))
        d_x = upwind / 12 * abs(F_c) * R**2 * along
        # Between rows spin has no limit at a pole that air crosses. This difference of u is 0 for u = 1, sin(phi) and
        # cos(phi): for rigid rotation about any axis. The edges next to the poles stay centred.
        across = R_mean[..., 1:-1, :] * (u[..., 3:, :] - u[..., :-3, :]
                                         - (1 + 2 * np.cos(rows.dphi)) * (u[..., 2:-1, :] - u[..., 1:-2, :]))
        d_y = with_zeros(upwind / 12 * abs(G_c)[..., 1:-1, :] * across)
        flux_x, flux_y = flux_x + d_x, flux_y + d_y
        removed = -d_x * (_east(spin) - spin) - _corners_to_cells(d_y * _diff(spin))
    rate = -(flux_x - _west(flux_x)) - _diff(with_zeros(flux_y))
    return rate, .5 * (turning + _east(turning)), removed


def _advect_v(mass, v, F, G, upwind):
    """(rate of mass_v v, force on v times -dy per unit mass that the kinetic energy still needs, energy removed)."""
    xp = namespace(mass, v, F, G)
    F_v, G_v = _mean(F), _mean(G)                       # through the west faces and the centres of the v-cells
    step_x, step_y = v - _west(v), with_zeros(_diff(v))
    across_x, across_y = F_v * step_x, G_v * step_y
    rate = -.5 * (across_x + _east(across_x)) - _mean(across_y)
    removed = xp.zeros(F.shape)
    if upwind:
        d_x = upwind / 12 * abs(F_v) * _third_difference(_west(_west(v)), _west(v), v, _east(v))
        d_y = with_zeros(upwind / 12 * abs(G_v)[..., 2:-2, :] * _third_difference(
            v[..., :-3, :], v[..., 1:-2, :], v[..., 2:-1, :], v[..., 3:, :]), 2)
        rate = rate - (_east(d_x) - d_x) - _diff(d_y)
        removed = -_corners_to_cells(d_x * step_x) - d_y * step_y

    half = with_zeros(.5 * v**2)
    left = _diff(_mean(half)) - _mean(with_zeros(_diff(half[..., 1:-1, :])))
    # Next to a pole ``left`` would push steady flow over it. The same work is spread around the pole like the wind that
    # carries the mass, G over mass: then ``size`` is a sum of squares, and the force is never larger than the winds
    # allow. Spread like v, it would divide by 0 where the filtered wind carries mass against v.
    G_1 = _ends(G[..., 1:-1, :])
    carrying = G_1 / _ends(v_mass(mass))
    size = xp.sum(G_1 * carrying, axis=-1, keepdims=True)
    some = size > _LEAST_SIZE                           # not in air at rest; the derivative of the ratio squares it
    ring = xp.where(some, carrying * xp.sum(G_1 * _ends(left), axis=-1, keepdims=True) / xp.where(some, size, 1.), 0.)
    return rate, xp.concatenate([ring[..., :1, :], left[..., 1:-1, :], ring[..., 1:, :]], axis=-2), removed


def advect(mass, u, v, F, G, omega, rows, upwind):
    """The :class:`Advection` of the winds by the mass fluxes (F, G) on a planet that turns at ``omega``.

    ``upwind``, static, scales the part of the face values that damps grid-scale waves: 0 is centred, 1 third-order
    upwind. It does not touch rigid rotation about any axis, nor the edges next to the poles.

    At fixed ``mass`` and its fluxes the sum of ``angular_momentum`` is 0 to round-off, and the kinetic energy lost is
    the sum of ``removed``. That sum is positive near the grid scale; in single cells ``removed`` has either sign."""
    a_rate, turning, removed_u = _advect_a(mass, u, F, G, omega, rows, upwind)
    v_rate, left, removed_v = _advect_v(mass, v, F, G, upwind)
    return Advection(a_rate, v_rate, v_mass(mass) * (turning - left) / rows.dy, removed_u + removed_v)

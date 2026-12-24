"""Two shallow-water schemes on a latitude-longitude C-grid. Evidence for docs/horizontal_grids.md, not library code.

``VectorInvariant`` uses climt_fv's own operators and conserves energy. ``AngularMomentumForm`` conserves energy and
angular momentum. In both, the polar filter acts on the wind before it is multiplied by the mass, and on the force per
unit area. Rows run south to north and lie midway between their edges, as on the "dh" sampling. NumPy only."""

import numpy as np

from climt_fv import cgrid
from climt_fv.filters import polar_filter
from climt_fv.grids import LatLonGrid


def _west(q):
    return .5 * (q + np.roll(q, 1, -1))         # centres to x-faces


def _east(q):
    return .5 * (q + np.roll(q, -1, -1))        # x-faces to centres


def _across(q):
    """Rows to row edges; beyond a pole the value counts as 0."""
    zero = np.zeros_like(q[:1])
    return .5 * (np.concatenate([zero, q]) + np.concatenate([q, zero]))


def _outflow_x(F):
    return np.roll(F, -1, -1) - F


def _outflow_y(F):
    return F[1:] - F[:-1]


class _LatLon:
    """State: h (nlat, nlon), u on x-faces, v on the nlat + 1 row edges and 0 at the poles."""

    def __init__(self, nlat, nlon, r, omega, g, filtered=True):
        self.nlat, self.nlon, self.r, self.omega, self.g = nlat, nlon, r, omega, g
        self.filtered = filtered
        self.dphi, self.dlam = np.pi / nlat, 2 * np.pi / nlon
        self.edges = np.arange(nlat + 1) * self.dphi - np.pi / 2
        self.rows = self.edges[:-1] + self.dphi / 2
        self.lon = np.arange(nlon) * self.dlam
        self.arm = r * np.cos(self.rows)[:, None]
        self.grid = LatLonGrid.from_latitudes(np.degrees(self.rows), nlon, radius=r)
        self.metrics = cgrid.CGridMetrics.latlon(self.grid)

    def filter(self, q):
        return polar_filter(q, self.grid) if self.filtered else q


def _no_pole(v):
    v = v.copy()
    v[[0, -1]] = 0.
    return v


class VectorInvariant(_LatLon):
    """The operators of climt_fv.cgrid (Sadourny's energy scheme). ``weighted_h``: average h to the corners with the
    weights len_u·arm, which makes the planetary torque vanish."""

    def __init__(self, *args, weighted_h=True, correct=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.correct = correct              # as in cgrid_meshes.ShallowWater
        m = self.metrics
        self.lever = m.len_u * self.arm
        self.weighted_h = weighted_h
        self.f = 2 * self.omega * np.sin(self.edges)[:, None]
        # Square of the planetary lever arm: r²cos²φ to second order, summed from the discrete Coriolis force.
        step = -self.f[1:-1] * .5 * (self.lever[1:] + self.lever[:-1]) / (self.omega or 1.)
        self.arm2 = self.arm[:1]**2 + np.concatenate([np.zeros((1, 1)), np.cumsum(step, 0)])

    def _terms(self, h, u, v):
        m = self.metrics
        hu, hv = (cgrid.to_faces(h, axis, m, existing=True) for axis in (-1, -2))
        w = self.lever if self.weighted_h else np.ones_like(self.lever)
        h_corner = np.concatenate([hu[:1], (w[1:] * hu[1:] + w[:-1] * hu[:-1]) / (w[1:] + w[:-1]), hu[-1:]])
        return hu, hv, h_corner, hu * self.filter(u), _no_pole(hv * self.filter(v))

    def _forces(self, h, u, v):
        """dh/dt, and (du/dt, dv/dt) of each part before the filter."""
        m = self.metrics
        hu, hv, h_corner, Fu, Fv = self._terms(h, u, v)
        pressure, kinetic = self.g * h, cgrid.kinetic_energy(u, v, m)
        relative = cgrid.pv_flux(cgrid.corner_vorticity(u, v, m) / h_corner, Fu, Fv, m, "energy")
        return -cgrid.divergence(Fu, Fv, m), {
            "pressure": tuple(-cgrid.grad_to_faces(pressure, axis, m) for axis in (-1, -2)),
            "planetary": cgrid.pv_flux(self.f / h_corner, Fu, Fv, m, "energy"),
            "advection": tuple(relative[k] - cgrid.grad_to_faces(kinetic, axis, m) for k, axis in enumerate((-1, -2)))}

    def torques(self, h, u, v):
        m = self.metrics
        dh, forces = self._forces(h, u, v)
        area = m.len_u * m.dist_u * self.arm
        hu = cgrid.to_faces(h, -1, m, existing=True)
        T = {name: (area * hu * force[0]).sum() for name, force in forces.items()}     # the filter keeps each row's sum
        T["planetary"] += self.omega * (m.area * self.arm2 * dh).sum()
        T["advection"] += (area * u * cgrid.to_faces(dh, -1, m, existing=True)).sum()
        return T

    def tendency(self, h, u, v):
        m = self.metrics
        dh, forces = self._forces(h, u, v)
        du, dv = (sum(force[k] for force in forces.values()) for k in (0, 1))
        hu, hv, _, Fu, Fv = self._terms(h, u, v)
        if self.correct:
            lever = cgrid.to_faces(Fv * m.len_v, -1, m) * cgrid.to_faces(self.lever * hu, -2, m)
            change = -sum(self.torques(h, u, v).values()) * lever / (lever**2).sum()
            extra = cgrid.pv_flux(change, Fu, Fv, m, "energy")
            du, dv = du + extra[0], dv + extra[1]
        return dh, self.filter(hu * du) / hu, _no_pole(self.filter(hv * dv) / hv)

    def energy(self, h, u, v):
        m = self.metrics
        return (m.area * h * cgrid.kinetic_energy(u, v, m)).sum(), .5 * self.g * (m.area * h**2).sum()

    def angular_momentum(self, h, u, v):
        m = self.metrics
        relative = (m.len_u * m.dist_u * self.arm * cgrid.to_faces(h, -1, m, existing=True) * u).sum()
        return relative, self.omega * (m.area * self.arm2 * h).sum()


class AngularMomentumForm(_LatLon):
    """Section 5 of the page: a = R (u + omega R), with R = r cos(phi), and v are carried by averaged mass fluxes.

    ``polar=False`` is the negative control: plain averages of a at the row edges and no closure at the poles. It
    conserves both quantities too, but its error next to the poles grows with resolution."""

    def __init__(self, *args, polar=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.polar = polar

    def _masses(self, h):
        mass = self.metrics.area * h
        mass_v = _across(mass)
        mass_v[[0, -1]] = 1.                     # v is 0 at the poles; any mass but 0 will do
        return mass, _west(mass), mass_v

    def _row_edges(self, u, a):
        """At every row edge: the value of a that the mass carries across, and the matching force on v times dy."""
        R1, R2, u1, u2, omega = self.arm[:-1], self.arm[1:], u[:-1], u[1:], self.omega
        carried, force = np.zeros((self.nlat + 1, self.nlon)), np.zeros((self.nlat + 1, self.nlon))
        if self.polar:
            u_mean, R_mean = .5 * (u1 + u2), .5 * (R1 + R2)
            carried[1:-1] = R1 * R2 * (u_mean / R_mean + omega)
            force[1:-1] = (R2 - R1) * (u_mean**2 / R_mean + 2 * omega * u_mean)
        else:
            carried[1:-1] = .5 * (a[:-1] + a[1:])
            force[1:-1] = (R2**2 - R1**2) * (.5 * u1 * u2 / (R1 * R2) + .5 * omega * (u1 / R1 + u2 / R2))
        return carried, force

    def _polar_rows(self, h, u):
        """What flow across the pole adds to the angular momentum of the first and last row: no torque, no work."""
        extra = np.zeros_like(u)
        for j in (0, -1):
            u1, u2 = u[j], np.roll(u[j], -1)
            face = h[j].mean() * self.arm[j]**2 * (u1**2 + u1 * u2 + u2**2) / 6
            extra[j] = face - np.roll(face, 1)
        return extra

    def _polar_faces(self, v, along):
        """Replaces v - v_pole by one that does the same total work and vanishes for uniform flow over the pole."""
        extra = np.zeros_like(v)
        for edge, row, sign in ((1, 0, 1), (-2, -1, -1)):
            w = v[edge]
            extra[edge] = sign * .5 * (along[row] * w - w * (along[row] @ w**2) / max(w @ w, 1e-300))
        return extra

    def tendency(self, h, u, v):
        S = self.filter
        mass, mass_u, mass_v = self._masses(h)
        dx, dy = self.arm * self.dlam, self.r * self.dphi
        Fu, Fv = mass_u * S(u) / dx, _no_pole(mass_v * S(v) / dy)
        d_mass = -_outflow_x(Fu) - _outflow_y(Fv)
        p = self.g * h
        # Zonal: angular momentum per unit mass, a.
        a = self.arm * (u + self.omega * self.arm)
        a_edge, turning = self._row_edges(u, a)
        flux_x, flux_y = _east(Fu) * _east(a), _west(Fv) * a_edge
        pressure = S(mass_u * (p - np.roll(p, 1, -1))) / self.dlam
        d_momentum = -(flux_x - np.roll(flux_x, 1, -1)) - _outflow_y(flux_y) - pressure
        # Meridional: v carried as a scalar, plus the force that takes back the work of the zonal equation.
        across_u, along_v = _across(Fu), .5 * (Fv[1:] + Fv[:-1])
        carried, inflow = np.zeros_like(v), np.zeros_like(v)
        carried[1:-1] = -(_outflow_x(across_u * _west(v))[1:-1] + np.diff(along_v * .5 * (v[1:] + v[:-1]), axis=0))
        inflow[1:-1] = -(_outflow_x(across_u)[1:-1] + np.diff(along_v, axis=0))
        force = np.zeros_like(v)
        force[1:-1] = mass_v[1:-1] * (_east(turning)[1:-1] - np.diff(p, axis=0)) / dy
        d_v = carried - v * inflow + S(force)
        if self.polar:
            d_momentum, d_v = d_momentum + self._polar_rows(h, u), d_v + self._polar_faces(v, along_v)
        du = (d_momentum - a * _west(d_mass)) / (mass_u * self.arm)
        return d_mass / self.metrics.area, du, _no_pole(d_v / mass_v)

    def energy(self, h, u, v):
        mass, mass_u, mass_v = self._masses(h)
        return .5 * (mass_u * u**2).sum() + .5 * (mass_v * v**2).sum(), .5 * self.g * (mass * h).sum()

    def angular_momentum(self, h, u, v):
        mass_u = self._masses(h)[1]
        return (mass_u * self.arm * u).sum(), self.omega * (mass_u * self.arm**2).sum()

    def pack(self, h, u, v):
        """The state a run steps: angular momentum in place of u, so that Runge-Kutta steps conserve its sum."""
        return h, self._masses(h)[1] * self.arm * (u + self.omega * self.arm), v

    def unpack(self, h, momentum, v):
        return h, momentum / (self._masses(h)[1] * self.arm) - self.omega * self.arm, v

    def packed_tendency(self, h, momentum, v):
        h, u, v = self.unpack(h, momentum, v)
        dh, du, dv = self.tendency(h, u, v)
        a = self.arm * (u + self.omega * self.arm)
        return dh, self._masses(h)[1] * self.arm * du + a * _west(self.metrics.area * dh), dv


def rates(model, state):
    """d/dt of energy and of angular momentum along the model's tendency, each over the sum of the sizes of its parts'
    changes. Both are cubic in the state, so a central difference with a Richardson step is exact but for round-off."""
    tendency = model.tendency(*state)
    step = .1 * min(np.abs(q).max() / np.abs(dq).max() for q, dq in zip(state, tendency))

    def slope(total, s):
        ahead, behind = ([q + sign * s * dq for q, dq in zip(state, tendency)] for sign in (1, -1))
        return (np.array(total(*ahead)) - np.array(total(*behind))) / (2 * s)

    result = []
    for total in (model.energy, model.angular_momentum):
        parts = (4 * slope(total, step) - slope(total, 2 * step)) / 3
        result.append(float(parts.sum() / np.abs(parts).sum()))
    return result

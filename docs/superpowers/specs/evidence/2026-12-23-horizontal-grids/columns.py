"""Section 7 of docs/horizontal_grids.md: layers of a hydrostatic atmosphere on any mesh of cgrid_meshes.py.

    python columns.py        # a second

Mass coordinate, shallow geometry, dry ideal gas, potential temperature as the variable carried. NumPy only."""

import numpy as np

from cgrid_meshes import CGrid, cubed_sphere, icosahedral

CP, KAPPA, P_TOP = 3.5, 2 / 7, .05          # units with g = 1 and reference pressure 1


def _between(q):
    """Differences between neighbouring layers, with 0 at the top and the ground."""
    return np.concatenate([0 * q[:1], np.diff(q, axis=0), 0 * q[:1]])


def check(grid, seed=0, layers=5, relief=.3, consistent=True, crossing=1.):
    """Budgets of a random rough state. Returns dE/dt, the pressure torque minus the mountain torque, and the torque of
    the vertical transport, each relative to the sum of the sizes of its terms.

    ``consistent``: the potential temperature at an edge is mean(m alpha) dp / (mean(m) dPi), in the pressure force and
    in the flux; otherwise it is the plain mean of the two cells. ``crossing`` scales the mass flux between layers."""
    G, rng = grid, np.random.default_rng(seed)
    ground = relief * rng.random(G.n_cells)
    m = .19 * (1 + .3 * rng.random((layers, G.n_cells)))                 # mass per unit area
    theta = 1 + .4 * rng.random(m.shape)
    U = .3 * rng.standard_normal((layers, G.n_edges)) * G.d
    down = np.zeros((layers + 1, G.n_cells))                             # mass flux through the interfaces
    down[1:-1] = .1 * crossing * rng.standard_normal((layers - 1, G.n_cells))

    def mean(q):
        return .5 * (q[..., G.c1] + q[..., G.c2])

    def diff(q):
        return q[..., G.c2] - q[..., G.c1]

    def column(m, theta):
        """Pressure at the interfaces and in the layers, Exner function, thickness, geopotential at the interfaces."""
        p_i = P_TOP + np.concatenate([np.zeros((1, G.n_cells)), np.cumsum(m, 0)])
        p = .5 * (p_i[1:] + p_i[:-1])
        exner = CP * p**KAPPA
        thick = m * theta * KAPPA * exner / p
        return p_i, p, exner, thick, ground + np.concatenate([np.cumsum(thick[::-1], 0)[::-1], 0 * m[:1]])

    def energy(m, heat, U):
        p_i, p, exner, thick, phi = column(m, heat / m)
        kinetic = sum(.5 * U[k] @ G.flux(m[k], U[k]) for k in range(layers))
        internal, potential = heat * exner - p * thick, m * .5 * (phi[1:] + phi[:-1])
        return kinetic + (G.area * (internal + potential)).sum() + P_TOP * G.area @ phi[0]

    p_i, p, exner, thick, phi = column(m, theta)
    middle = .5 * (phi[1:] + phi[:-1])
    m_edge = mean(m)
    theta_edge = mean(thick) * diff(p) / (m_edge * diff(exner)) if consistent else mean(theta)
    theta_i = np.zeros_like(down)                                        # makes vertical transport conserve energy
    theta_i[1:-1] = -np.diff(middle, axis=0) / np.diff(exner, axis=0)

    F = np.array([G.flux(m[k], U[k]) for k in range(layers)])
    outflow = np.array([G.div(f) / G.area for f in F])
    dm = -outflow - np.diff(down, axis=0)
    d_heat = -np.array([G.div(f) / G.area for f in F * theta_edge]) - np.diff(down * theta_i, axis=0)
    pressure = -diff(middle) - theta_edge * diff(exner)
    transport = mean(down) * _between(U)
    vertical = -.5 * (transport[1:] + transport[:-1]) / m_edge
    dU = pressure + vertical
    for k in range(layers):
        vorticity = G.curl(U[k]) / G.corner_area / G.to_corners(m[k])
        dU[k] += G.turn(G.to_pairs(vorticity), F[k]) - G.diff(.5 * G.product(U[k], U[k]) / G.area)

    def slope(s):
        ahead, behind = (energy(m + x * dm, m * theta + x * d_heat, U + x * dU) for x in (s, -s))
        return (ahead - behind) / (2 * s)

    step = 1e-3
    dE = (4 * slope(step) - slope(2 * step)) / 3 / (np.abs(F) * np.abs(dU)).sum()
    L = G.rotation_flux
    torque = L * m_edge * pressure
    mountain = -(L * mean(p_i[-1]) * diff(phi[-1])).sum()
    lifted = L * m_edge * vertical
    vertical_torque = lifted.sum() - (L * U * np.diff(mean(down), axis=0)).sum()
    return dE, (torque.sum() - mountain) / np.abs(torque).sum(), vertical_torque / max(np.abs(lifted).sum(), 1e-300)


if __name__ == "__main__":
    print("relative dE/dt, pressure torque minus mountain torque, torque of the vertical transport")
    for name, mesh in (("hexagonal", icosahedral(2)), ("cubed sphere", cubed_sphere(5))):
        cases = ("consistent", {}), ("plain mean", {"consistent": False}), ("no crossing", {"crossing": 0.})
        for label, options in cases:
            values = check(CGrid(*mesh), **options)
            print(f"{name:14s}{label:13s}" + "".join(f"{v:10.0e}" for v in values))

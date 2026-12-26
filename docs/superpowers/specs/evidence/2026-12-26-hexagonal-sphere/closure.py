"""Do the budgets of climt_fv.dycore.sphere carry over to hexagons? The rates of dry layers with its thermodynamics on
an icosahedral mesh: rough random states over rough ground. Evidence for the design, not library code. NumPy only.

    PYTHONPATH=<repository> python closure.py        # seconds"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-23-horizontal-grids"))
from cgrid_meshes import CGrid, icosahedral                                                    # noqa: E402
from climt_fv.dycore.config import layer_mean, with_ends                                       # noqa: E402
from climt_fv.dycore.motion import by_height, by_mass                                          # noqa: E402
from climt_fv.dycore.thermo import balanced_temperature, enthalpies, gibbs, mixture, sigma     # noqa: E402
from climt_fv.planet import Planet                                                             # noqa: E402

planet = Planet.earth()
NZ, P_TOP, g, om = 6, 5e3, planet.g0, planet.omega
G, rng = CGrid(*icosahedral(3), r=planet.radius), np.random.default_rng(1)
ground, shares, ratio = 2000 * rng.random(G.n_cells), 1 / NZ, G.length / G.d


def each(f, *fields):
    """f, layer by layer."""
    return np.array([f(*layer) for layer in zip(*fields)])


def mean(q):
    return .5 * (q[..., G.c1] + q[..., G.c2])


def diff(q):
    return q[..., G.c2] - q[..., G.c1]


def edge_mass(q, corners):
    """The mass at an edge that belongs to a kinetic energy with the share ``corners`` taken from the corners."""
    at = each(G.to_corners, q)
    return (1 - corners) * mean(q) + corners * .5 * (at[:, G.v1] + at[:, G.v2])


def kinetic(U, corners):
    """Kinetic energy per unit mass in the cells of one layer."""
    e = .25 * ratio * U**2
    cells = np.bincount(G.c1, e, G.n_cells) + np.bincount(G.c2, e, G.n_cells)
    at = (np.bincount(G.v1, e, G.n_corners) + np.bincount(G.v2, e, G.n_corners)) / G.corner_area
    return ((1 - corners) * cells + corners * np.bincount(G.kite_i, G.kite * at[G.kite_v], G.n_cells)) / G.area


def column(m, S):
    p_i = P_TOP + g * np.concatenate([0 * m[:1], np.cumsum(m, 0)])
    p = .5 * (p_i[1:] + p_i[:-1])
    T = balanced_temperature(m, S, (), p, planet)
    depth = mixture(m, (), planet)[0] * T / p * m
    return p_i, p, T, depth, ground + np.concatenate([np.cumsum(depth[::-1], 0)[::-1], 0 * m[:1]])


def energy(m, U, S, corners):
    p_i, p, T, depth, z = column(m, S)
    rest = m * (g * layer_mean(z) + enthalpies(T, planet)[0] - mixture(m, (), planet)[0] * T)
    return .5 * (ratio * edge_mass(m, corners) * U**2).sum() + (rest * G.area).sum() + P_TOP * G.area @ z[0]


def rates(m, U, S, corners, heat_back):
    """((dm, dU, dS), torque of the pressure force less that of the ground, work of the pressure force)."""
    p_i, p, T, depth, z = column(m, S)
    m_e = edge_mass(m, corners)
    F = ratio * U * m_e
    lost = each(G.div, F) / G.area
    down = with_ends(-np.cumsum(lost - shares * lost.sum(0), 0)[:-1])
    s = S / m
    s_e = np.where(F > 0, s[:, G.c1], s[:, G.c2])                   # any face value will do
    s_i = by_height(np.where(down[1:-1] > 0, s[:-1], s[1:]), s, depth, None)
    static = g * layer_mean(z) + gibbs(T, p, planet)[0]
    climb, climb_z = diff(static) + s_e * diff(T), np.diff(static, axis=0) + s_i * np.diff(T, axis=0)
    dS = -each(G.div, F * s_e) / G.area - np.diff(with_ends(down[1:-1] * s_i), axis=0)

    push = mean(p_i) * diff(z)                                      # the core's force: a difference, and the slopes
    force = (diff(p * depth) + push[1:] - push[:-1]) / m_e
    turning = np.zeros_like(U)
    for k in range(NZ):
        q = (G.curl(U[k]) / G.corner_area + 2 * om * G.corners[:, 2]) / G.to_corners(m[k])
        turning[k] = G.turn(G.to_pairs(q), F[k]) - G.diff(kinetic(U[k], corners))
    sinking, jump = edge_mass(down, corners)[1:-1], U[1:] - U[:-1]
    beyond = -.5 * abs(sinking) * jump                              # upwind between the layers
    vertical = (-layer_mean(with_ends(sinking * jump)) - np.diff(with_ends(beyond), axis=0)) / m_e
    unpaid = ratio * layer_mean(with_ends(-beyond * jump)) - F * (climb - force)
    heat = .5 * each(lambda e: np.bincount(G.c1, e, G.n_cells) + np.bincount(G.c2, e, G.n_cells), unpaid) / G.area
    heat = heat - by_mass(down[1:-1] * climb_z, m)
    torque = -G.rotation_flux * m_e * force
    of_ground = -(G.rotation_flux * mean(p_i[-1]) * diff(ground)).sum()
    return ((-lost - np.diff(down, axis=0), turning + vertical - force, dS + heat_back * heat / T),
            (torque.sum() - of_ground) / abs(torque).sum(), abs(F * force).sum())


m = (1e5 - P_TOP) / g / NZ * (1 + .3 * rng.random((NZ, G.n_cells)))
T = np.linspace(210, 290, NZ)[:, None] * (1 + .05 * rng.random(m.shape))
U = 20 * rng.standard_normal((NZ, G.n_edges)) * G.d
p_i = P_TOP + g * np.concatenate([0 * m[:1], np.cumsum(m, 0)])
S = m * sigma(T, .5 * (p_i[1:] + p_i[:-1]), m, (), planet)

for corners in (0., .375):
    for heat_back in (True, False):
        d, torque, work = rates(m, U, S, corners, heat_back)

        def slope(h):
            ahead, behind = (energy(*(q + x * dq for q, dq in zip((m, U, S), d)), corners) for x in (h, -h))
            return (ahead - behind) / (2 * h)

        print(f"corner share {corners:5.3f}, heat returned {heat_back!s:5}: dE/dt over the work of the pressure force "
              f"{(4 * slope(1.) - slope(2.)) / 3 / work:8.0e}, torque less the ground's {torque:7.0e}, "
              f"mass {(G.area * d[0]).sum() / abs(G.area * d[0]).sum():7.0e}")

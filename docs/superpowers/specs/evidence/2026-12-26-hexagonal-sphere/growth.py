"""Growth of small disturbances on rigid rotation that is held exactly steady, for one vertical mode of wave speed c.

    python growth.py LEVEL WIND C DAYS [SEED [FORM]]

Rigid rotation is rest in another frame, so the exact rate is 0. The rates are linearised about it, and its own false
tendency is left out. The norm is the energy of the disturbance in the frame that turns with the air, which the exact
equations keep. Two forms: "layer", in which the mode's depth is the mass of the layer, and "column", (zeta + f) u for
the vorticity flux, as in a column whose layers keep a fixed share of its mass, so that a slow mode hardly changes
them. The method follows the review of the first draft. NumPy only."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-23-horizontal-grids"))
from cgrid_meshes import CGrid, icosahedral     # noqa: E402

level = int(sys.argv[1])
W, c, days = (float(x) for x in sys.argv[2:5])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
a, om, g = 6.371e6, 7.292e-5, 9.81
G, H = CGrid(*icosahedral(level), r=a), c * c / g
f, ratio = 2 * om * G.corners[:, 2], G.length / G.d
U0, h0 = G.rotation / a * W, np.full(G.n_cells, H)
z0, e0 = G.curl(U0) / G.corner_area + f, .5 * ratio * U0
dt = min(.5 * G.d.min() / (c + W), 900. * 2.**(4 - level))


def to_cells(q):
    return np.bincount(G.kite_i, G.kite * q[G.kite_v], G.n_cells) / G.area


def laplacian(U):
    z = G.curl(U) / G.corner_area
    return G.diff(G.div(ratio * U) / G.area) - (z[G.v2] - z[G.v1]) / ratio


x = np.random.default_rng(9).standard_normal(G.n_edges) * G.d
for _ in range(100):
    x = laplacian(x)
    largest = np.sqrt((ratio * x**2).sum())
    x = x / largest


def rates(h, U, form, corners, hours):
    """The linear rates of a disturbance (h, U)."""
    at = G.to_corners(h)
    h_e = (1 - corners) * .5 * (h[G.c1] + h[G.c2]) + corners * .5 * (at[G.v1] + at[G.v2])
    e, z = e0 * U, G.curl(U) / G.corner_area
    K_corner = (np.bincount(G.v1, e, G.n_corners) + np.bincount(G.v2, e, G.n_corners)) / G.corner_area
    K = (1 - corners) * (np.bincount(G.c1, e, G.n_cells) + np.bincount(G.c2, e, G.n_cells)) / G.area
    K = K + corners * to_cells(K_corner)
    F = ratio * (U * H + U0 * h_e)
    if form == "column":
        turning = G.turn(G.to_pairs(z), ratio * U0) + G.turn(G.to_pairs(z0), ratio * U)
    else:
        turning = G.turn(G.to_pairs(z / H - z0 * at / H**2), ratio * U0 * H) + G.turn(G.to_pairs(z0 / H), F)
    dU = turning - G.diff(K + g * h)
    if hours:
        dU = dU - laplacian(laplacian(U)) / (3600 * hours * largest**2)
    return -G.div(F) / G.area, dU


print(f"level {level}, {G.n_cells} cells, wind {W:.0f} m/s, waves {c:g} m/s, step {dt:.0f} s, noise {seed}: "
      "growth per day over the last third of the run")
n = round(86400 / dt)
for form in sys.argv[6:] or ("column", "layer"):
    for corners, hours in ((0, 0), (.375, 0), (.625, 0), (0, 6), (.375, 6), (.375, 3)):
        h, U = 0 * h0, np.random.default_rng(seed).standard_normal(G.n_edges) * G.d
        logs = [0.]
        for _ in range(int(days)):
            for _ in range(n):
                k = [rates(h, U, form, corners, hours)]
                for part in (.5, .5, 1):
                    k.append(rates(h + part * dt * k[-1][0], U + part * dt * k[-1][1], form, corners, hours))
                h, U = (y + dt / 6 * (k[0][m] + 2 * k[1][m] + 2 * k[2][m] + k[3][m]) for m, y in enumerate((h, U)))
            size = np.sqrt(H * (ratio * U**2).sum() + g * (G.area * h**2).sum())
            logs.append(logs[-1] + np.log(size))
            h, U = h / size, U / size
        last = max(int(days) // 3, 1)
        rate = (logs[-1] - logs[-1 - last]) / last
        print(f"  {form:6s} corners {corners:5.3f} filter {hours} h: {rate:6.2f}", flush=True)

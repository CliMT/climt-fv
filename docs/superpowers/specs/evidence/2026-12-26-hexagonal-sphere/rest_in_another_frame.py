"""Rigid rotation is rest, seen from another frame: noise on it must not grow. One vertical mode, a layer of c^2/g.

    python rest_in_another_frame.py LEVEL WIND C DAYS SECONDS_PER_CASE

Depth is uniform and a fixed ground balances the wind, so in the frame that turns with the air this is a sea at rest.
Any growth of the noise belongs to the grid. RK4. The cases differ in
corners: share of the kinetic energy taken from the corners, with the depth at the edges that keeps the energy exact;
ahead:   the potential vorticity at an edge is taken this many steps upstream (does no work);
filter:  biharmonic, on divergence and vorticity alike; time in which it damps the shortest wave, hours."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-23-horizontal-grids"))
from cgrid_meshes import CGrid, icosahedral     # noqa: E402

level = int(sys.argv[1])
W, c, days, budget = (float(x) for x in sys.argv[2:6])
a, om, g = 6.371e6, 7.292e-5, 9.81
G = CGrid(*icosahedral(level), r=a)
ground, f = -(a * om * W + W**2 / 2) * G.x[:, 2]**2 / g, 2 * om * G.corners[:, 2]
U0, ratio, ones = G.rotation / a * W, G.length / G.d, np.ones(len(G.pair_e))
noise = 1e-6 * np.random.default_rng(0).standard_normal(G.n_edges) * G.d
dt = min(.5 * G.d.min() / (c + W), 900. * 2.**(4 - level))


def to_cells(q):
    return np.bincount(G.kite_i, G.kite * q[G.kite_v], G.n_cells) / G.area


def laplacian(U):
    z = G.curl(U) / G.corner_area
    return G.diff(G.div(ratio * U) / G.area) - (z[G.v2] - z[G.v1]) / ratio


x = noise
for _ in range(100):
    x = laplacian(x)
    largest = np.sqrt((ratio * x**2).sum())
    x = x / largest


def rates(h, U, corners, ahead, hours):
    at = G.to_corners(h)
    h_e = (1 - corners) * .5 * (h[G.c1] + h[G.c2]) + corners * .5 * (at[G.v1] + at[G.v2])
    F, e = ratio * U * h_e, .25 * ratio * U**2
    K_corner = (np.bincount(G.v1, e, G.n_corners) + np.bincount(G.v2, e, G.n_corners)) / G.corner_area
    K = (1 - corners) * (np.bincount(G.c1, e, G.n_cells) + np.bincount(G.c2, e, G.n_cells)) / G.area
    K = K + corners * to_cells(K_corner)
    q = (G.curl(U) / G.corner_area + f) / at
    q_e = .5 * (q[G.v1] + q[G.v2])
    if ahead:
        along = G.turn(ones, F) / (h_e * G.d)
        q_e = q_e - ahead * dt * (U / G.d**2 * G.diff(to_cells(q)) + along * (q[G.v2] - q[G.v1]) / G.length)
    dU = G.turn(.5 * (q_e[G.pair_e] + q_e[G.pair_f]), F) - G.diff(K + g * (h + ground))
    if hours:
        dU = dU - laplacian(laplacian(U)) / (3600 * hours * largest**2)
    return -G.div(F) / G.area, dU


print(f"level {level}, {G.n_cells} cells, wind {W:.0f} m/s, waves {c:.0f} m/s, step {dt:.0f} s; noise over its first size, "
      "six times evenly over the run")
for corners, ahead, hours in ((0, 0, 0), (.25, 0, 0), (.375, 0, 0), (.5, 0, 0), (.625, 0, 0), (0, 0, 6), (.375, 0, 6),
                              (.375, .5, 6)):
    states, sizes, t0 = [(np.full(G.n_cells, c * c / g), U0 + s * noise) for s in (0, 1)], [], time.time()
    n = int(days * 86400 / dt)
    for i in range(n + 1):
        if i % (n // 5) == 0:
            sizes.append(np.sqrt(((states[1][1] - states[0][1])**2 / G.d**2).mean()) / 1e-6)
        if time.time() - t0 > budget or not sizes[-1] < 1e4:
            break
        for j, (h, U) in enumerate(states):
            k = [rates(h, U, corners, ahead, hours)]
            for part in (.5, .5, 1):
                k.append(rates(h + part * dt * k[-1][0], U + part * dt * k[-1][1], corners, ahead, hours))
            states[j] = tuple(y + dt / 6 * (k[0][m] + 2 * k[1][m] + 2 * k[2][m] + k[3][m])
                              for m, y in enumerate((h, U)))
    off = np.sqrt(((states[0][1] - U0)**2 / G.d**2).mean())
    print(f"  corners {corners:5.3f} ahead {ahead:3.1f} filter {hours} h: " + " ".join(f"{s:7.3g}" for s in sizes)
          + f"  to day {i * dt / 86400:.1f}; the steady wind is off by {off:.2f} m/s", flush=True)

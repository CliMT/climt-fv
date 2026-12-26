"""Growth of disturbances to air at rest under the sub-steps, per hour; 0 means neutral or damped.

    python rest.py GRID SPACING_KM       GRID: a key of GRIDS

Rows: cell size and sub-step, as the Courant number of sound, 340 m/s x dtau / dx; 1 is the limit of the
forward-backward scheme. Columns: (off-centring, damping). At rest a step is just its
sub-steps, so this is the growth of the model.
"""

import sys

import numpy as np

import amplify as Q


def split(p, i, n):
    return np.concatenate([p[:i + 1], p[i] + (p[i + 1] - p[i]) * np.arange(1, n) / n, p[i + 1:]])


equal = np.linspace(1000., 1e5, 11)
GRIDS = {"equal10": equal, "equal20": np.linspace(1000., 1e5, 21), "climt28": Q.climt(), "top": split(equal, 0, 4),
         "ground": split(equal, 9, 4),
         "extreme14": 100 * np.array([2., 56.7, 94.2, 173.1, 198.6, 247.5, 288.7, 353.8, 405.9, 671.2, 798.3, 925.2,
                                      935.9, 970.9, 1000.])}
CHOICES = [(0., 0.), (.1, 0.), (0., .1), (.1, .1), (.3, .1)]

if __name__ == "__main__":
    grid, dx = sys.argv[1], 1e3 * float(sys.argv[2])
    m = Q.Modes(GRIDS[grid], dx)
    for courant in (.5, .85):
        out = []
        for choice in CHOICES:
            g, cells, frequency = m.at_rest(courant * dx / 340, *choice)
            out.append(f"{g:8.1e} ({cells:4.1f} cells, {frequency:.0e})" if g > 1e-5 else "0")
        print(f"{grid:9s} {dx / 1e3:6.2f} km, Courant {courant}: " + " | ".join(out), flush=True)

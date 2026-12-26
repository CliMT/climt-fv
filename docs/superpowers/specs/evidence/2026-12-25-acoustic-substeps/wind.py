"""Growth per hour of disturbances to a uniform wind under whole split steps; 0 means neutral or damped.

    python wind.py GRID SPACING_KM SCHEME WIND [SECONDS_PER_KM SUB_STEPS]

The step is 6 s per km of spacing with 4 sub-steps unless given. The exact model has no growth by the wind: it only
carries the disturbances along. Columns: (off-centring, damping).
"""

import sys

import amplify as Q
from rest import GRIDS

CHOICES = [(0., 0.), (.1, 0.), (.3, 0.), (.1, .1), (.3, .1)]

if __name__ == "__main__":
    grid, dx, scheme = sys.argv[1], float(sys.argv[2]) * 1e3, sys.argv[3]
    per_km, n = (float(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 5 else (6., 4)
    dt = per_km * dx / 1e3
    wind = float(sys.argv[4])
    m = Q.Modes(GRIDS[grid], dx, wind, scheme=scheme)
    out = []
    for choice in CHOICES:
        g, cells, frequency = m.growth(dt, n, *choice)
        out.append(f"{g:8.1e} ({cells:4.1f} cells, {frequency:.0e})" if g > 1e-5 else "0")
    print(f"{grid:9s} {dx / 1e3:6.2f} km, {scheme}, step {dt:g} s, {n} sub-steps, wind {wind:3.0f} m/s: "
          + " | ".join(out))

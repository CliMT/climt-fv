"""One B5 run through the library's own Courant numbers (midpoint departure
points since 2026-12-13): python l256.py def|sb L. Prints steps and l2."""
import sys
import numpy as np
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[5]  # the climt-fv checkout
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_sphere_transport as T
from climt_fv.grids.latlon import LatLonGrid
which = sys.argv[1]
L = int(sys.argv[2])
grid = LatLonGrid.from_sampling("gl", L)
lon, lat = T._coords(grid)
if which == "def":
    q0 = T.gaussian_hills(lon, lat)
    n = T._steps_for(grid, T.nondivergent_winds)
    m, q = T._run(grid, q0, T.nondivergent_winds, n, limiter=None)
else:
    u0 = 2 * np.pi * grid.radius / T.PERIOD
    n = T._steps_for(grid, T.solid_body_winds(np.pi / 2, u0))
    q0 = T._gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0)
    m, q = T._run(grid, q0, T.solid_body_winds(np.pi / 2, u0), n, limiter=None, steady=True)
print(which, L, n, f"{T._l2(grid, q, q0):.4e}", flush=True)

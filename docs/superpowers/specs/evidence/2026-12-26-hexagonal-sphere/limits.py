"""Spacing of the hexagons and the longest explicit steps, beside latitude-longitude. NumPy only.

    python limits.py        # seconds"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-23-horizontal-grids"))
from cgrid_meshes import CGrid, icosahedral     # noqa: E402

a, sound, root = 6.371e6, 340., 3**.5           # RK3 is stable to sqrt(3) on the imaginary axis
winds = 25., 70.                                # over a pole; the largest anywhere

print("hexagons: cells, edges, spacing least/mean/largest km, shortest edge over the mean, longest step for waves, "
      f"for a wind of {winds[1]:.0f} m/s, both (s)")
for level in (3, 4, 5):
    g = CGrid(*icosahedral(level), r=a)
    x = np.random.default_rng(0).standard_normal(g.n_cells)
    for _ in range(400):
        x = -g.div(g.length / g.d * g.diff(x)) / g.area
        largest = np.abs(x).max()
        x = x / largest
    waves = root / (sound * largest**.5)
    flowing = 0.
    for axis in np.eye(3):
        normal = g.x[g.c2] - g.x[g.c1]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        F = winds[1] * (np.cross(axis, g.crossing) * normal).sum(1) * g.length
        out = np.bincount(g.c1, np.maximum(F, 0), g.n_cells) + np.bincount(g.c2, np.maximum(-F, 0), g.n_cells)
        flowing = max(flowing, 2 * (out / g.area).max())        # 2 x upwind outflow: the largest rate of centred faces
    wind = root / flowing
    print(f"  {g.n_cells:6d} {g.n_edges:6d}  {g.d.min()/1e3:.0f}/{g.d.mean()/1e3:.0f}/{g.d.max()/1e3:.0f}  "
          f"{g.length.min()/g.length.mean():.2f}  {waves:.0f}  {wind:.0f}  {1/(1/waves + 1/wind):.0f}")

print(f"latitude-longitude: rows, cells, spacing km, first row km, waves (filtered from 45 deg), {winds[0]:.0f} m/s "
      f"over the pole, both; {winds[1]:.0f} m/s at 45 deg and waves (s)")
for rows in (32, 64, 128):
    d = np.pi * a / rows
    first, cut = 2 * d * np.cos(np.pi / 2 * (1 - 1 / rows)) / 2, d * np.cos(np.pi / 4)
    waves = root / (2 * sound * (1 / cut**2 + 1 / d**2)**.5)
    pole = root * a * (np.pi / rows)**2 / (2 * winds[0])        # the formula of the hydrostatic sphere's design, 4.7
    print(f"  {rows:4d} {2*rows*rows:6d}  {d/1e3:.0f}  {first/1e3:.1f}  {waves:.0f}  {pole:.0f}  "
          f"{1/(1/waves + 1/pole):.0f}  {1/(1/waves + winds[1]/cut/root):.0f}")

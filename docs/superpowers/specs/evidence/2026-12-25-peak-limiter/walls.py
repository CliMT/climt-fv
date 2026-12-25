"""The limiters tried next to walls, for both choices of ``walls`` of ``mol_step``. python walls.py

First a straight line between walls: the largest error of an interior face, which should be exact. Then a tracer that is
0 in the layer at one wall and 1 elsewhere, in an overturning wind with the scheme upwind3 (the case of
tests/test_walls.py): its lowest and highest value over the run, which should stay between 0 and 1."""
import numpy as np
from limiters_tried import TRIED, use

from climt_fv import CartesianGrid, face_value, mol_step

n = 8
line, column = 3 - 2 * (np.arange(n) + 0.5) / n, CartesianGrid((n,), (1 / n,), (False,))

nz, nx = 16, 32
grid = CartesianGrid((nz, nx), (1 / nz, 2 / nx), (False, True))
z, x = np.arange(nz + 1) / nz, np.arange(nx) * 2 / nx
psi = np.sin(np.pi * z)[:, None] * np.sin(np.pi * x)  # at the corners, 0 on the walls
fluxes = np.roll(psi, -1, axis=-1) - psi, -(psi[1:] - psi[:-1])  # through the faces in z and in x
start = np.ones((nz, nx))
start[0] = 0

for name in ["none", "monotone", *TRIED]:
    use(name)
    for walls in ("lower_order", "extrapolate"):
        worst = 0.0
        for wind in (1.0, -1.0):
            value = face_value(line, np.full(n + 1, wind), column, axis=-1, scheme="centred4",
                               limiter="monotone", walls=walls)
            worst = max(worst, np.abs(value[1:-1] - (3 - 2 * np.arange(1, n) / n)).max())
        q, low, high = start, 0.0, 1.0
        for _ in range(200):
            q = mol_step(q, np.ones_like(q), fluxes, grid, 0.4, axes=(-2, -1), scheme="upwind3", limiter="monotone",
                         walls=walls)
            low, high = min(low, q.min()), max(high, q.max())
        print(f"{name:15s} {walls:12s} straight line: largest face error {worst:.1e}; "
              f"harsh start: {low:.3f} to {high:.3f}")

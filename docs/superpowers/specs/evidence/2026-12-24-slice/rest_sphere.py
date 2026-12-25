"""Isothermal air at rest over a mountain in the 3-D sphere prototype (2026-12-23-discrete-budgets): is its ground pressure right?

``scheme.tendencies`` takes the pressure at the ground as pressure[-1] + dH/dz_ground / area. dH/dz_ground / area is already the
pressure plus half the weight of the lowest layer.

    python rest_sphere.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-23-discrete-budgets"))
import scheme as S  # noqa: E402

p = S.EARTH._replace(deep=False, Omega=0.)
for nx, ny, nz in ((32, 16, 8), (64, 32, 16)):
    g = S.Grid(nx, ny, nz)
    far = (g.phi[:, None] / .5)**2 + ((g.lam - np.pi) / .5)**2
    ground = 1000. * np.exp(-far)
    zero = np.zeros(g.shape)
    A, B, M, Sm, z, b = S.state(zero, zero[:, 1:], zero + 250., 1e5 * np.exp(-p.g0 * ground / (p.Rg * 250.)), ground, g, p)
    slope = S.derivatives(A, B, M, Sm, z, None, g, p)[4][-1] / g.area
    pressure = S.thermo(M, Sm, z, g, p)[0][-1]
    print(f"{nx}x{ny}x{nz}: lowest layer's pressure {float(pressure[0, 0]):.0f}, dH/dz_ground {float(slope[0, 0]):.0f}, true ground pressure 100000 Pa")
    scale = p.g0 * np.abs(np.roll(ground, -1, 1) - ground).max() / (p.a * g.dlam)
    for torque in ("flux", "energy"):
        out = S.tendencies(A, B, M, Sm, z, None, g, p, b, torque=torque)
        M_u = .5 * (M + S.east(M))
        du = np.abs(np.asarray(out["A"]) / (p.a * g.cos)) if out["A"].shape == M.shape else np.nan
        print(f"  torque {torque:7s} largest |du/dt| {np.nanmax(du):.2e} m/s2; g times the slope is {scale:.2e}")
